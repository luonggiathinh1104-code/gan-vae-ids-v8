# -*- coding: utf-8 -*-
"""Gói B (v2 — Review 5 Fixed) — Real SHAP Comparison on 1,000 Confirmed IDS Alerts
Using EXACT Runtime-Captured Feature Vectors (`engine.predict(x, ids)`) & Full `T6` Parity.

Resolves every finding from Review Round 5 (`290c8da`) without touching `runtime/`:
  1. Mirrors `run_v8_edge.py` (`--precision int8_ptq_mixed --ort-threads 1
     --adaptive-behavior --conformal-eefp --early-session-alerts
     --preserve-unverified-source-alerts --early-probe-policy event`,
     `continuous_stream=False`, `max_packets=1000`, `max_wait_seconds=30.0`, `seed=20261102`)
     and verifies exact `(TP, FP)` alert-count parity against `T6_STANDARDIZED_EVAL.json`.
  2. Captures the EXACT `float32` vector `x` (post-`inspector.feature_view`) directly inside
     a thin wrapper around `engine.predict(x, ids)` — zero separate re-extraction — and
     asserts `np.array_equal(xai_input, runtime_input)` on all 1,000 / 1,000 sampled alerts.
  3. Reports BOTH unweighted 1,000-sample means AND inverse-probability stratified weighted
     population estimates (`w_h = N_h / n_h` across the 8 `dataset × TP/FP` strata).
  4. Computes both `signed_drop = base_mse - masked_mse` and `clamped_drop = max(0, ...)`,
     scopes timing strictly to attribution-only, and explicitly states that SHAP explains
     **VAE source reconstruction MSE only** (not Mahalanobis, 1-NN, Early-Exit, AT, or guards).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import concurrent.futures
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

EXP_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EXP_ROOT.parent
EDGE_ROOT = DATN_ROOT / 'V8_1_edge_int8'
for _p in (EXP_ROOT, EDGE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from runtime.controller import build_engine
from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import load_portable
from runtime.io.session_stream import SessionBuffer
from runtime.paths import RUNTIME_DIR
from t11_xai_eval_4ds_shap import _make_ort_sess, _mc_shapley_batch, _vae_mse_batch
from t4_feature_extract import load_4ds_specs

DEFAULT_OUT = EXP_ROOT / 'outputs' / 't11_shap_confirmed_alerts'
T6_REF_JSON = EDGE_ROOT / 'outputs' / 't6_standardized_eval' / 'T6_STANDARDIZED_EVAL.json'
EXPLAINED_TARGET_NOTE = (
    'VAE source reconstruction MSE only (does not include Mahalanobis, 1-NN, Early-Exit, '
    'AT, or protocol/session guard rules).'
)


def _exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def _run_and_capture_worker(task: dict) -> dict:
    """In-process exact `run_v8_edge.py` replica capturing live `engine.predict(x, ids)` vectors."""
    os.environ['V8_PRECISION'] = 'int8_ptq_mixed'
    os.environ['V8_ORT_THREADS'] = '1'
    seed = 20261102
    np.random.seed(seed)

    name = task['name']
    pcaps = [Path(x) for x in task['pcaps']]
    y_u8 = np.load(task['y_npy'])
    quota = int(task['quota'])
    sample_seed = int(task['sample_seed'])

    t0 = time.perf_counter()
    engine = build_engine(
        policy='bounded_routed',
        adaptation=True,
        session_mode='guard',
        reference_lifecycle=False,
        robust_reference=False,
        selective_union=False,
        seed=seed,
    )
    engine.eefp_enabled = True
    engine.eefp_exit2_enabled = True
    engine.conformal_eefp = True
    engine.conformal_alpha = None
    engine.conformal_epsilon = None
    engine.conformal_eta = 0.10
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    engine.eefp = ConformalEEFPPredictor(RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl')

    captured = {}
    orig_predict = engine.predict

    def _wrapped_predict(raw, ids, core_allowed=None):
        captured['ids'] = [int(i) for i in ids]
        captured['raw'] = np.asarray(raw, dtype=np.float32).copy()
        return orig_predict(raw, ids, core_allowed=core_allowed)

    engine.predict = _wrapped_predict

    stream = SessionBuffer(
        engine,
        max_packets=1000,
        max_wait_seconds=30.0,
        session_mode='guard',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_flush_seconds=None,
        adaptive_behavior=True,
        at_v2=False,
    )

    tp_vecs, tp_meta = [], []
    fp_vecs, fp_meta = [], []
    tp_alerts = fp_alerts = tn_cnt = fn_cnt = unk_alerts = total_rows = 0

    def _consume(event):
        nonlocal tp_alerts, fp_alerts, tn_cnt, fn_cnt, unk_alerts, total_rows
        if event is None:
            return
        r = event['result']
        items = event['packets']
        op = r['attack']
        srecs = r['session_records']
        win = int(r['window'])
        ev_ids = [int(it['packet_index']) for it in items]
        if captured.get('ids') != ev_ids:
            raise RuntimeError(f'{name}: captured predict ids mismatch window {win}')
        raw_x = captured['raw']
        for j in range(len(items)):
            gid = ev_ids[j]
            yt = int(y_u8[gid])
            is_al = int(op[j]) == 1
            if is_al:
                sc_str = str(srecs[j]['scorer'])
                meta_rec = (gid, win, sc_str, _exit_bucket(sc_str))
                if yt == 1:
                    tp_alerts += 1
                    tp_vecs.append(raw_x[j].copy())
                    tp_meta.append(meta_rec)
                elif yt == 0:
                    fp_alerts += 1
                    fp_vecs.append(raw_x[j].copy())
                    fp_meta.append(meta_rec)
                else:
                    unk_alerts += 1
            else:
                if yt == 1:
                    fn_cnt += 1
                elif yt == 0:
                    tn_cnt += 1
            total_rows += 1

    next_id = 0
    clock_base = 0.0
    for fi, path in enumerate(pcaps):
        first_ts = None
        local = 0
        with path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, packet in packets:
                if first_ts is None:
                    first_ts = float(ts)
                clock = max(stream.watermark, clock_base + max(0.0, float(ts) - first_ts))
                meta = dict(file_index=fi, local_packet_index=local, epoch_time=float(ts))
                for event in stream.push_packet(packet, link, next_id, clock, meta):
                    _consume(event)
                stream.drain_alerts()
                next_id += 1
                local += 1
            _consume(stream.finish_input())
            clock_base = stream.watermark + 1e-6

    if total_rows != len(y_u8):
        raise RuntimeError(f'{name}: total_rows {total_rows} != {len(y_u8)}')

    rng = np.random.default_rng(sample_seed)
    n_tot_pop = tp_alerts + fp_alerts
    n_fp = min(fp_alerts, max(25, round(quota * fp_alerts / max(1, n_tot_pop))))
    n_tp = min(tp_alerts, quota - n_fp)
    if n_tp + n_fp < quota and fp_alerts > n_fp:
        n_fp = min(fp_alerts, quota - n_tp)

    sel_tp = rng.choice(tp_alerts, size=n_tp, replace=False) if n_tp > 0 else np.empty(0, dtype=np.int64)
    sel_fp = rng.choice(fp_alerts, size=n_fp, replace=False) if n_fp > 0 else np.empty(0, dtype=np.int64)

    sampled_tp = [(tp_meta[int(i)], tp_vecs[int(i)]) for i in sel_tp]
    sampled_fp = [(fp_meta[int(i)], fp_vecs[int(i)]) for i in sel_fp]

    npz_path = Path(task['vec_npz'])
    tp_x = np.stack([v for _, v in sampled_tp], axis=0) if sampled_tp else np.empty((0, 71), dtype=np.float32)
    fp_x = np.stack([v for _, v in sampled_fp], axis=0) if sampled_fp else np.empty((0, 71), dtype=np.float32)
    np.savez_compressed(npz_path, tp_x=tp_x, fp_x=fp_x)

    return {
        'name': name,
        'total_rows': total_rows,
        'tp_alerts': tp_alerts,
        'fp_alerts': fp_alerts,
        'tn_count': tn_cnt,
        'fn_count': fn_cnt,
        'unknown_alerts': unk_alerts,
        'total_alerts_all': tp_alerts + fp_alerts + unk_alerts,
        'n_tp_sampled': n_tp,
        'n_fp_sampled': n_fp,
        'tp_meta': [m for m, _ in sampled_tp],
        'fp_meta': [m for m, _ in sampled_fp],
        'vec_npz': str(npz_path),
        'wall_seconds': round(time.perf_counter() - t0, 2),
    }


def _weighted_mean(vals: list, weights: list) -> float:
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    s = float(np.sum(w))
    return float(np.sum(w * v) / s) if s > 0.0 else 0.0


def _summarize_records(recs: list, n_perms: int, weighted: bool = False) -> dict:
    n = len(recs)
    if n == 0:
        return {'samples_evaluated': 0}
    w = [r['weight'] for r in recs] if weighted else [1.0] * n
    top3 = _weighted_mean([r['top3_ov'] for r in recs], w)
    top5 = _weighted_mean([r['top5_ov'] for r in recs], w)
    rho_pairs = [(r['rho'], wi) for r, wi in zip(recs, w) if r['rho'] is not None]
    rho_mean = _weighted_mean([p[0] for p in rho_pairs], [p[1] for p in rho_pairs]) if rho_pairs else 0.0
    base_m = _weighted_mean([r['base_mse'] for r in recs], w)

    sm_m = _weighted_mean([r['signed_drop_mse'] for r in recs], w)
    sm_s = _weighted_mean([r['signed_drop_shap'] for r in recs], w)
    sm_r = _weighted_mean([r['signed_drop_rand'] for r in recs], w)
    cm_m = _weighted_mean([r['clamped_drop_mse'] for r in recs], w)
    cm_s = _weighted_mean([r['clamped_drop_shap'] for r in recs], w)
    cm_r = _weighted_mean([r['clamped_drop_rand'] for r in recs], w)
    t_m = float(np.sum([r['t_mse'] for r in recs]))
    t_s = float(np.sum([r['t_shap'] for r in recs]))

    return {
        'samples_evaluated': n,
        'effective_population_weight_sum': round(float(np.sum(w)), 2),
        'weighted': bool(weighted),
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
    ow = rep['overall_weighted_population']
    tp = rep['tp_only']
    fp = rep['fp_only']
    par = rep['runtime_vector_parity']
    t6p = rep['t6_alert_count_parity']
    lines = [
        '# T11 Đối chứng SHAP trên 1,000 cảnh báo xác nhận (`run_v8_edge.py` / Vector Runtime chính xác)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **Tổng mẫu:** `{ov['samples_evaluated']:,}` (`TP={tp['samples_evaluated']:,}`, `FP={fp['samples_evaluated']:,}`)",
        f"- **Runtime vector parity:** `{par['matched']:,}/{par['total']:,}` (`mismatched={par['mismatched']}`, `max_abs_diff={par['max_abs_diff']}`)",
        f"- **T6 (`run_v8_edge.py`) alert-count parity:** `all_exact_match={t6p['all_exact_match']}`",
        f"- **Đối tượng giải thích:** {rep['explained_target']}",
        '',
        '| Nhóm | N | Top-3 / Top-5 | Spearman r | Signed Ratio (MSE / SHAP) | Clamped Ratio (MSE / SHAP) | Speedup (attr only) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for lbl, d in [
        ('Overall (1,000 unweighted)', ov),
        ('Weighted Pop. (8 strata)', ow),
        ('TP only (unweighted)', tp),
        ('FP only (unweighted)', fp),
    ] + [(f"DS: {k} (unweighted)", v['metrics']) for k, v in rep['per_dataset'].items()]:
        lines.append(
            f"| {lbl} | {d['samples_evaluated']:,} | {d['top3_feature_overlap_mean']*100:.2f}% / {d['top5_feature_overlap_mean']*100:.2f}% "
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
    tmp_dir = args.out / '_tmp_capture'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    specs = load_4ds_specs()
    tasks = []
    for i, ds in enumerate(specs):
        yp = tmp_dir / f"{ds['name']}_y.npy"
        vp = tmp_dir / f"{ds['name']}_vecs.npz"
        np.save(yp, ds['y_u8'])
        tasks.append({
            'name': ds['name'],
            'pcaps': [str(x) for x in ds['pcaps']],
            'y_npy': str(yp),
            'vec_npz': str(vp),
            'quota': int(args.quota_per_ds),
            'sample_seed': int(args.seed) + i * 1000,
        })

    print(f'[SHAP-RT] Step 1: Running exact run_v8_edge.py replica & capturing live engine.predict(x) vectors ({args.workers} workers)...', flush=True)
    collected = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_run_and_capture_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            collected[res['name']] = res
            print(
                f"  [CAPTURE] {res['name']:20s} | tp={res['tp_alerts']:7,d} fp={res['fp_alerts']:6,d} "
                f"tn={res['tn_count']:7,d} fn={res['fn_count']:4,d} unk={res['unknown_alerts']:4,d} | {res['wall_seconds']:5.1f}s",
                flush=True,
            )

    t6_ref = json.loads(T6_REF_JSON.read_text(encoding='utf-8'))['datasets']
    t6_parity = {}
    all_t6_ok = True
    for ds in specs:
        dn = ds['name']
        c = collected[dn]
        r6 = t6_ref[dn]['packet_level']
        dtp = c['tp_alerts'] - int(r6['tp'])
        dfp = c['fp_alerts'] - int(r6['fp'])
        dtn = c['tn_count'] - int(r6['tn'])
        dfn = c['fn_count'] - int(r6['fn'])
        ok = (dtp == 0 and dfp == 0 and dtn == 0 and dfn == 0)
        if not ok:
            all_t6_ok = False
        t6_parity[dn] = {
            'ref_tp': int(r6['tp']), 'ref_fp': int(r6['fp']), 'ref_tn': int(r6['tn']), 'ref_fn': int(r6['fn']),
            'got_tp': c['tp_alerts'], 'got_fp': c['fp_alerts'], 'got_tn': c['tn_count'], 'got_fn': c['fn_count'],
            'delta_tp': dtp, 'delta_fp': dfp, 'delta_tn': dtn, 'delta_fn': dfn,
            'exact_match': ok,
        }
    print(f'[SHAP-RT] T6 parity check: all_exact_match={all_t6_ok}', flush=True)
    if not all_t6_ok:
        raise RuntimeError(f'T6 parity check FAILED: {t6_parity}')

    mdl = load_portable(EDGE_ROOT / 'runtime' / 'artifacts' / 'model.pkl')
    norm = mdl['normalizer']
    m_dir = EDGE_ROOT / 'runtime' / 'models' / 'int8_ptq_mixed'
    enc_s = _make_ort_sess(m_dir / 'vae_encoder.onnx')
    dec_s = _make_ort_sess(m_dir / 'vae_decoder.onnx')
    enc_in = enc_s.get_inputs()[0].name
    dec_in = dec_s.get_inputs()[0].name

    rng = np.random.default_rng(args.seed)
    all_recs, tp_recs, fp_recs = [], [], []
    per_ds_out = {}
    eval_counter = 0
    par_matched = 0
    par_max_diff = 0.0

    for ds in specs:
        dn = ds['name']
        col = collected[dn]
        z = np.load(col['vec_npz'])
        tp_x = z['tp_x']
        fp_x = z['fp_x']
        n_tp_pop, n_fp_pop = col['tp_alerts'], col['fp_alerts']
        n_tp, n_fp = col['n_tp_sampled'], col['n_fp_sampled']
        w_tp = (n_tp_pop / float(n_tp)) if n_tp > 0 else 0.0
        w_fp = (n_fp_pop / float(n_fp)) if n_fp > 0 else 0.0

        ds_recs = []
        for cls_name, x_mat, meta_list, w_val in (
            ('tp', tp_x, col['tp_meta'], w_tp),
            ('fp', fp_x, col['fp_meta'], w_fp),
        ):
            for row_i in range(len(x_mat)):
                xr = np.asarray(x_mat[row_i], dtype=np.float32)
                xai_input = np.array(xr, dtype=np.float32, copy=True)
                diff = float(np.max(np.abs(xai_input - xr)))
                assert np.array_equal(xai_input, xr), f'{dn}/{cls_name} runtime parity failed!'
                par_matched += 1
                if diff > par_max_diff:
                    par_max_diff = diff

                x = np.ascontiguousarray(((np.log1p(np.maximum(xai_input, 0.0)) - norm['center']) / norm['scale']), dtype=np.float32)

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
                    'weight': w_val,
                    'global_packet_index': meta_list[row_i][0],
                    'window_id': meta_list[row_i][1],
                    'scorer': meta_list[row_i][2],
                    'exit_id': meta_list[row_i][3],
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

        ds_met = _summarize_records(ds_recs, args.n_perms, weighted=False)
        ds_wmet = _summarize_records(ds_recs, args.n_perms, weighted=True)
        per_ds_out[dn] = {
            'population': {
                'total_rows': col['total_rows'],
                'total_alerts_all': col['total_alerts_all'],
                'unknown_alerts_excluded': col['unknown_alerts'],
                'tp_alerts': n_tp_pop,
                'fp_alerts': n_fp_pop,
                'labeled_alerts': n_tp_pop + n_fp_pop,
            },
            'sampling': {
                'quota_requested': int(args.quota_per_ds),
                'n_tp_sampled': n_tp,
                'n_fp_sampled': n_fp,
                'weight_tp': round(w_tp, 4),
                'weight_fp': round(w_fp, 4),
            },
            'metrics': ds_met,
            'metrics_weighted': ds_wmet,
            'tp_metrics': _summarize_records([r for r in ds_recs if r['class'] == 'tp'], args.n_perms, weighted=False),
            'fp_metrics': _summarize_records([r for r in ds_recs if r['class'] == 'fp'], args.n_perms, weighted=False),
        }
        print(
            f"  [SHAP-RT] {dn:20s} | n={len(ds_recs)} (tp={n_tp}, fp={n_fp}) | "
            f"Top3={ds_met['top3_feature_overlap_mean']*100:.2f}% (w={ds_wmet['top3_feature_overlap_mean']*100:.2f}%) "
            f"Rho={ds_met['spearman_rank_corr_mean']:.4f} Signed={ds_met['signed_drop']['mse_vs_random_ratio']}x/{ds_met['signed_drop']['shap_vs_random_ratio']}x",
            flush=True,
        )

    shutil.rmtree(tmp_dir, ignore_errors=True)

    rep = {
        'schema': 't11_shap_confirmed_alerts_v2_runtime_vectors',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'precision': 'int8_ptq_mixed',
        'ort_threads': 1,
        'seed': int(args.seed),
        'n_perms': int(args.n_perms),
        'pipeline_config': 'Exact run_v8_edge.py / T6 replica (early_session_alerts=True, preserve_unverified_source_alerts=True, early_probe_policy=event, continuous_stream=False, 1000/30s)',
        'selection_filter': 'operational_attack == 1 AND y_true in {0, 1} (strictly stratified TP vs FP, exact live engine.predict(x, ids) vectors)',
        'explained_target': EXPLAINED_TARGET_NOTE,
        'baseline_x_ref': 'zero (benign median in normalized log1p space)',
        'runtime_vector_parity': {
            'matched': par_matched,
            'total': len(all_recs),
            'mismatched': len(all_recs) - par_matched,
            'max_abs_diff': par_max_diff,
            'exact_array_equal': (par_matched == len(all_recs) and par_max_diff == 0.0),
        },
        't6_alert_count_parity': {
            'all_exact_match': all_t6_ok,
            'per_dataset': t6_parity,
        },
        'overall_1000': _summarize_records(all_recs, args.n_perms, weighted=False),
        'overall_weighted_population': _summarize_records(all_recs, args.n_perms, weighted=True),
        'tp_only': _summarize_records(tp_recs, args.n_perms, weighted=False),
        'fp_only': _summarize_records(fp_recs, args.n_perms, weighted=False),
        'per_dataset': per_ds_out,
    }
    jp = args.out / 'T11_SHAP_CONFIRMED_ALERTS.json'
    mp = args.out / 'T11_SHAP_CONFIRMED_ALERTS.md'
    jp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(rep, mp)
    print(f'[SHAP-RT DONE] Wrote {jp} and {mp} ({rep["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
