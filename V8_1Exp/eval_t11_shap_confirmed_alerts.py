# -*- coding: utf-8 -*-
"""Gói B — Real SHAP Comparison on 1,000 Confirmed IDS Alerts (`operational_attack == 1`).

Fixes `REVIEW.md` Section 1.2 without modifying `runtime/` or legacy `T11_XAI_EVAL_4DS_SHAP.json`:
  1. Runs `V8_1_edge_int8/runtime/run.py --precision int8_ptq_mixed --ort-threads 1
     --adaptive-behavior --conformal-eefp` across all 4 `4DS` datasets.
  2. Filters STRICTLY to real IDS alerts (`operational_attack == 1`) with valid
     ground-truth labels (`y_true in {0, 1}`, excluding `255`).
  3. Samples `1,000` confirmed alerts (`250` per dataset, seed `20261225`) stratified
     explicitly into `TP` and `FP`, recording exact inverse-probability sampling weights
     `w_tp = tp_alerts / n_tp` and `w_fp = fp_alerts / n_fp`.
  4. Computes `Top-3 overlap`, `Top-5 overlap`, `Spearman rho`, and faithfulness drops
     under BOTH formulas:
       - `signed_drop  = base_mse - masked_mse` (unclamped)
       - `clamped_drop = max(0.0, base_mse - masked_mse)` (legacy formula)
     and scopes timing explicitly to **attribution-only** (`mse_attr_seconds` vs `shap_attr_seconds`).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import concurrent.futures
import csv
import datetime
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.stats import spearmanr

EXP_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EXP_ROOT.parent
EDGE_ROOT = DATN_ROOT / 'V8_1_edge_int8'
for _p in (EXP_ROOT, EDGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from runtime.io.portable_io import load_portable
from t11_xai_eval_4ds_shap import _make_ort_sess, _mc_shapley_batch, _vae_mse_batch
from t4_feature_extract import extract_pcaps_to_features, load_4ds_specs

DEFAULT_OUT = EXP_ROOT / 'outputs' / 't11_shap_confirmed_alerts'


def _collect_alerts_worker(task: dict) -> dict:
    name = task['name']
    pcaps = [Path(x) for x in task['pcaps']]
    y_u8 = np.load(task['y_npy'])

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f'shap_al_{name}_') as td:
        out_dir = Path(td) / 'run'
        nf = Path(td) / 'nf.json'
        cmd = [
            sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
            '--pcap', *[str(p) for p in pcaps],
            '--precision', 'int8_ptq_mixed',
            '--ort-threads', '1',
            '--adaptive-behavior',
            '--conformal-eefp',
            '--freeze-marker', str(nf),
            '--out', str(out_dir),
        ]
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL)

        tp_idx = []
        fp_idx = []
        total_rows = 0
        total_alerts_all = 0
        unknown_alerts = 0
        with (out_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_op = hdr.index('operational_attack')
            for row in rdr:
                op = int(row[i_op]) == 1
                yt = int(y_u8[total_rows])
                if op:
                    total_alerts_all += 1
                    if yt == 1:
                        tp_idx.append(total_rows)
                    elif yt == 0:
                        fp_idx.append(total_rows)
                    else:
                        unknown_alerts += 1
                total_rows += 1

    if total_rows != len(y_u8):
        raise RuntimeError(f'{name}: row mismatch {total_rows} != {len(y_u8)}')

    return {
        'name': name,
        'pcaps': [str(p) for p in pcaps],
        'total_rows': total_rows,
        'total_alerts_all': total_alerts_all,
        'unknown_alerts': unknown_alerts,
        'tp_idx': tp_idx,
        'fp_idx': fp_idx,
        'wall_seconds': round(time.perf_counter() - t0, 2),
    }


def _summarize_records(recs: list, n_perms: int) -> dict:
    n = len(recs)
    if n == 0:
        return {'samples_evaluated': 0}
    top3 = float(np.mean([r['top3_ov'] for r in recs]))
    top5 = float(np.mean([r['top5_ov'] for r in recs]))
    rhos = [r['rho'] for r in recs if r['rho'] is not None]
    rho_mean = float(np.mean(rhos)) if rhos else 0.0
    base_m = float(np.mean([r['base_mse'] for r in recs]))

    sm_m = float(np.mean([r['signed_drop_mse'] for r in recs]))
    sm_s = float(np.mean([r['signed_drop_shap'] for r in recs]))
    sm_r = float(np.mean([r['signed_drop_rand'] for r in recs]))
    cm_m = float(np.mean([r['clamped_drop_mse'] for r in recs]))
    cm_s = float(np.mean([r['clamped_drop_shap'] for r in recs]))
    cm_r = float(np.mean([r['clamped_drop_rand'] for r in recs]))
    t_m = float(np.sum([r['t_mse'] for r in recs]))
    t_s = float(np.sum([r['t_shap'] for r in recs]))

    return {
        'samples_evaluated': n,
        'mc_shapley_permutations_per_packet': int(n_perms),
        'top3_feature_overlap_mean': round(top3, 4),
        'top5_feature_overlap_mean': round(top5, 4),
        'spearman_rank_corr_mean': round(rho_mean, 4),
        'mean_base_mse_score': round(base_m, 4),
        'signed_drop': {
            'top3_mse_drop_mean': round(sm_m, 4),
            'top3_shap_drop_mean': round(sm_s, 4),
            'random3_drop_mean': round(sm_r, 4),
            'mse_vs_random_ratio': round(sm_m / sm_r, 2) if abs(sm_r) > 1e-9 else None,
            'shap_vs_random_ratio': round(sm_s / sm_r, 2) if abs(sm_r) > 1e-9 else None,
        },
        'clamped_drop': {
            'top3_mse_drop_mean': round(cm_m, 4),
            'top3_shap_drop_mean': round(cm_s, 4),
            'random3_drop_mean': round(cm_r, 4),
            'mse_vs_random_ratio': round(cm_m / cm_r, 2) if cm_r > 1e-9 else None,
            'shap_vs_random_ratio': round(cm_s / cm_r, 2) if cm_r > 1e-9 else None,
        },
        'attribution_only_timing': {
            'mse_attr_seconds': round(t_m, 4),
            'shap_attr_seconds': round(t_s, 4),
            'speedup_attribution_only': round(t_s / max(1e-9, t_m), 1),
            'scope': 'Attribution step only (excludes PCAP parsing, feature extraction, session/AT guards, and full IDS pipeline).',
        },
    }


def _write_md(rep: dict, md_path: Path):
    ov = rep['overall_1000']
    tp = rep['tp_only']
    fp = rep['fp_only']
    lines = [
        '# T11 Đối chứng SHAP trên 1,000 cảnh báo thật (`operational_attack == 1`, `TP` vs `FP`)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **Tổng mẫu:** `{ov['samples_evaluated']:,}` (`TP={tp['samples_evaluated']:,}`, `FP={fp['samples_evaluated']:,}`)",
        '- **Lưu ý phạm vi:** Tốc độ (`speedup_attribution_only`) chỉ đo riêng bước tính đóng góp MSE vs Monte-Carlo Shapley (`n_perms=12`), KHÔNG suy rộng sang toàn bộ IDS.',
        '',
        '| Nhóm | N | Top-3 Overlap | Top-5 Overlap | Spearman r | Signed Ratio (MSE / SHAP) | Clamped Ratio (MSE / SHAP) | Speedup (attr only) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for lbl, d in [('Overall (1,000)', ov), ('TP only', tp), ('FP only', fp)] + [(f"DS: {k}", v['metrics']) for k, v in rep['per_dataset'].items()]:
        lines.append(
            f"| {lbl} | {d['samples_evaluated']:,} | {d['top3_feature_overlap_mean']*100:.2f}% | {d['top5_feature_overlap_mean']*100:.2f}% "
            f"| {d['spearman_rank_corr_mean']:.4f} | {d['signed_drop']['mse_vs_random_ratio']}× / {d['signed_drop']['shap_vs_random_ratio']}× "
            f"| {d['clamped_drop']['mse_vs_random_ratio']}× / {d['clamped_drop']['shap_vs_random_ratio']}× "
            f"| {d['attribution_only_timing']['speedup_attribution_only']:.1f}× |"
        )
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quota-per-ds', type=int, default=250)
    p.add_argument('--n-perms', type=int, default=12)
    p.add_argument('--seed', type=int, default=20261225)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    t_start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_y = args.out / '_tmp_labels'
    tmp_y.mkdir(parents=True, exist_ok=True)

    specs = load_4ds_specs()
    tasks = []
    for ds in specs:
        yp = tmp_y / f"{ds['name']}_y.npy"
        np.save(yp, ds['y_u8'])
        tasks.append({'name': ds['name'], 'pcaps': [str(x) for x in ds['pcaps']], 'y_npy': str(yp)})

    print(f'[SHAP-CONF] Step 1: Collecting real operational_attack==1 alerts across 4DS ({args.workers} workers)...', flush=True)
    collected = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_collect_alerts_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            collected[res['name']] = res
            print(
                f"  [ALERTS] {res['name']:20s} | tp={len(res['tp_idx']):7,d} fp={len(res['fp_idx']):6,d} "
                f"unk={res['unknown_alerts']:4,d} | {res['wall_seconds']:5.1f}s",
                flush=True,
            )
    shutil.rmtree(tmp_y, ignore_errors=True)

    mdl = load_portable(EDGE_ROOT / 'runtime' / 'artifacts' / 'model.pkl')
    norm = mdl['normalizer']
    m_dir = EDGE_ROOT / 'runtime' / 'models' / 'int8_ptq_mixed'
    enc_s = _make_ort_sess(m_dir / 'vae_encoder.onnx')
    dec_s = _make_ort_sess(m_dir / 'vae_decoder.onnx')
    enc_in = enc_s.get_inputs()[0].name
    dec_in = dec_s.get_inputs()[0].name

    rng = np.random.default_rng(args.seed)
    all_recs = []
    tp_recs = []
    fp_recs = []
    per_ds_out = {}
    eval_counter = 0

    for ds in specs:
        dn = ds['name']
        col = collected[dn]
        tp_arr = np.asarray(col['tp_idx'], dtype=np.int64)
        fp_arr = np.asarray(col['fp_idx'], dtype=np.int64)
        n_tp_pop = int(len(tp_arr))
        n_fp_pop = int(len(fp_arr))
        n_tot_pop = n_tp_pop + n_fp_pop

        quota = int(args.quota_per_ds)
        n_fp = min(n_fp_pop, max(25, round(quota * n_fp_pop / max(1, n_tot_pop))))
        n_tp = min(n_tp_pop, quota - n_fp)
        if n_tp + n_fp < quota and n_fp_pop > n_fp:
            n_fp = min(n_fp_pop, quota - n_tp)

        pick_tp = rng.choice(tp_arr, size=n_tp, replace=False) if n_tp > 0 else np.empty(0, dtype=np.int64)
        pick_fp = rng.choice(fp_arr, size=n_fp, replace=False) if n_fp > 0 else np.empty(0, dtype=np.int64)

        # Extract exact 71 features for this dataset (same window_size=1000 contract)
        X_raw, ext_s = extract_pcaps_to_features([Path(p) for p in col['pcaps']], window_size=1000)
        if len(X_raw) != col['total_rows']:
            raise RuntimeError(f'{dn}: feature len {len(X_raw)} != {col["total_rows"]}')

        ds_recs = []
        for cls_name, picks in (('tp', pick_tp), ('fp', pick_fp)):
            for gidx in picks:
                xr = X_raw[int(gidx)]
                x = np.ascontiguousarray(((np.log1p(np.maximum(xr, 0.0)) - norm['center']) / norm['scale']), dtype=np.float32)

                t0 = time.perf_counter()
                mu = enc_s.run(None, {enc_in: x[None, :]})[0]
                rec = dec_s.run(None, {dec_in: mu})[0][0]
                mse_attr = ((rec - x) ** 2).astype(np.float64)
                t_mse = time.perf_counter() - t0
                b_sc = float(np.mean(mse_attr))

                t1 = time.perf_counter()
                shap_raw = _mc_shapley_batch(enc_s, dec_s, enc_in, dec_in, x, n_perms=args.n_perms, seed=args.seed + eval_counter)
                shap_attr = np.maximum(shap_raw, 0.0)
                t_shap = time.perf_counter() - t1

                top3_m = np.argsort(mse_attr)[::-1][:3]
                top3_s = np.argsort(shap_attr)[::-1][:3]
                top5_m = np.argsort(mse_attr)[::-1][:5]
                top5_s = np.argsort(shap_attr)[::-1][:5]
                top3_ov = len(set(top3_m.tolist()) & set(top3_s.tolist())) / 3.0
                top5_ov = len(set(top5_m.tolist()) & set(top5_s.tolist())) / 5.0
                rho = spearmanr(mse_attr, shap_attr).correlation
                rho_v = float(rho) if (rho is not None and np.isfinite(rho)) else None

                x_m = x.copy(); x_m[top3_m] = 0.0
                x_s = x.copy(); x_s[top3_s] = 0.0
                r_idx = rng.choice(len(x), size=3, replace=False)
                x_r = x.copy(); x_r[r_idx] = 0.0
                sc_msr = _vae_mse_batch(enc_s, dec_s, enc_in, dec_in, np.stack([x_m, x_s, x_r], axis=0))

                sd_m = b_sc - float(sc_msr[0])
                sd_s = b_sc - float(sc_msr[1])
                sd_r = b_sc - float(sc_msr[2])
                entry = {
                    'dataset': dn,
                    'class': cls_name,
                    'top3_ov': top3_ov,
                    'top5_ov': top5_ov,
                    'rho': rho_v,
                    'base_mse': b_sc,
                    'signed_drop_mse': sd_m,
                    'signed_drop_shap': sd_s,
                    'signed_drop_rand': sd_r,
                    'clamped_drop_mse': max(0.0, sd_m),
                    'clamped_drop_shap': max(0.0, sd_s),
                    'clamped_drop_rand': max(0.0, sd_r),
                    't_mse': t_mse,
                    't_shap': t_shap,
                }
                ds_recs.append(entry)
                all_recs.append(entry)
                (tp_recs if cls_name == 'tp' else fp_recs).append(entry)
                eval_counter += 1

        ds_met = _summarize_records(ds_recs, args.n_perms)
        per_ds_out[dn] = {
            'population': {
                'total_rows': col['total_rows'],
                'total_alerts_all': col['total_alerts_all'],
                'unknown_alerts_excluded': col['unknown_alerts'],
                'tp_alerts': n_tp_pop,
                'fp_alerts': n_fp_pop,
                'labeled_alerts': n_tot_pop,
            },
            'sampling': {
                'quota_requested': quota,
                'n_tp_sampled': n_tp,
                'n_fp_sampled': n_fp,
                'weight_tp': round(n_tp_pop / float(n_tp), 4) if n_tp > 0 else 0.0,
                'weight_fp': round(n_fp_pop / float(n_fp), 4) if n_fp > 0 else 0.0,
            },
            'metrics': ds_met,
            'tp_metrics': _summarize_records([r for r in ds_recs if r['class'] == 'tp'], args.n_perms),
            'fp_metrics': _summarize_records([r for r in ds_recs if r['class'] == 'fp'], args.n_perms),
            'feature_extract_seconds': round(ext_s, 2),
        }
        print(
            f"  [SHAP] {dn:20s} | n={len(ds_recs)} (tp={n_tp}, fp={n_fp}) | "
            f"Top3={ds_met['top3_feature_overlap_mean']*100:.2f}% Rho={ds_met['spearman_rank_corr_mean']:.4f} "
            f"Signed={ds_met['signed_drop']['mse_vs_random_ratio']}x/{ds_met['signed_drop']['shap_vs_random_ratio']}x",
            flush=True,
        )

    rep = {
        'schema': 't11_shap_confirmed_alerts_v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'precision': 'int8_ptq_mixed',
        'ort_threads': 1,
        'seed': int(args.seed),
        'n_perms': int(args.n_perms),
        'selection_filter': 'operational_attack == 1 AND y_true in {0, 1} (strictly stratified TP vs FP)',
        'baseline_x_ref': 'zero (benign median in normalized log1p space)',
        'overall_1000': _summarize_records(all_recs, args.n_perms),
        'tp_only': _summarize_records(tp_recs, args.n_perms),
        'fp_only': _summarize_records(fp_recs, args.n_perms),
        'per_dataset': per_ds_out,
    }
    jp = args.out / 'T11_SHAP_CONFIRMED_ALERTS.json'
    mp = args.out / 'T11_SHAP_CONFIRMED_ALERTS.md'
    jp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(rep, mp)
    print(f'[SHAP-CONF DONE] Wrote {jp} and {mp} ({rep["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
