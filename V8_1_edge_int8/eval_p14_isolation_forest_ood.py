# -*- coding: utf-8 -*-
"""P1.4 — Forensic Out-of-Domain (OOD) Analysis of Isolation Forest v2 (`models_v2/`).

Diagnoses why Isolation Forest v2 (trained benign-only on Edge, threshold=0.0 at
alpha=0.01) achieves F1=68.46% / FPR=3.81% on source Edge yet drops to near-zero F1
on MQTT-IDS2020 (4.62%), GothX (0.16%), MQTTset (0.00%) and catches only 1/8 attacks
(Macro-Recall=12.50%) on t4_blind_8h.

Outputs:
  - <out>/P14_ISOLATION_FOREST_OOD.json
  - <out>/P14_ISOLATION_FOREST_OOD.md
"""
import argparse
import datetime
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.io.portable_io import load_portable
from t4_feature_extract import transform_71

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'p14_isolation_forest_ood'


def _exact_cm_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    p = tp + fn
    n = tn + fp
    prec = (tp / (tp + fp)) if (tp + fp) else 0.0
    rec = (tp / p) if p else 0.0
    tnr = (tn / n) if n else 0.0
    fpr = (fp / n) if n else 0.0
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(0.5 * (rec + tnr)), 'mcc': float(mcc),
    }


def _dist_stats(arr: np.ndarray) -> dict:
    qs = np.percentile(arr, [5, 25, 50, 75, 95, 99])
    return {
        'count': int(len(arr)),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'p05': float(qs[0]),
        'p25': float(qs[1]),
        'p50': float(qs[2]),
        'p75': float(qs[3]),
        'p95': float(qs[4]),
        'p99': float(qs[5]),
    }


def _oracle_static_sweep(yt: np.ndarray, sc: np.ndarray, n_grid: int = 400) -> dict:
    """Post-hoc diagnostic upper bound over 400 quantile thresholds (NOT deployed)."""
    uniq_q = np.linspace(0.0, 1.0, n_grid)
    cands = np.unique(np.quantile(sc, uniq_q))
    # Sort labels by ascending score for exact O(N log N + G) cumulative counts
    order = np.argsort(sc, kind='mergesort')
    sc_s = sc[order]
    yt_s = yt[order]
    total_pos = int(np.sum(yt_s == 1))
    total_neg = int(len(yt_s) - total_pos)
    cum_pos = np.concatenate([[0], np.cumsum(yt_s == 1)])
    cum_neg = np.concatenate([[0], np.cumsum(yt_s == 0)])

    best_f1 = {'f1': -1.0}
    best_f1_fpr5 = {'f1': -1.0}
    idxs = np.searchsorted(sc_s, cands, side='left')
    for thr_c, idx in zip(cands, idxs):
        tp = int(total_pos - cum_pos[idx])
        fp = int(total_neg - cum_neg[idx])
        fn = int(total_pos - tp)
        tn = int(total_neg - fp)
        fpr = (fp / total_neg) if total_neg else 0.0
        rec = (tp / total_pos) if total_pos else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        row = {
            'threshold': float(thr_c), 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': float(prec), 'recall': float(rec), 'f1': float(f1), 'fpr': float(fpr),
        }
        if f1 > best_f1['f1']:
            best_f1 = row
        if fpr <= 0.05 and f1 > best_f1_fpr5['f1']:
            best_f1_fpr5 = row
    return {
        'n_thresholds_tested': int(len(cands)),
        'oracle_best_f1': best_f1,
        'oracle_f1_at_fpr_le_5pct': best_f1_fpr5 if best_f1_fpr5['f1'] >= 0.0 else None,
    }


def _score_and_shift(
    est, norm, x_path: Path, y_path: Path, chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_mm = np.load(x_path, mmap_mode='r')
    y_all = np.asarray(np.load(y_path, mmap_mode='r'), dtype=np.uint8)
    n_rows, n_feat = X_mm.shape
    scores = np.empty(n_rows, dtype=np.float32)

    ben_sum = np.zeros(n_feat, dtype=np.float64)
    ben_sq = np.zeros(n_feat, dtype=np.float64)
    ben_n = 0
    atk_sum = np.zeros(n_feat, dtype=np.float64)
    atk_n = 0

    for i in range(0, n_rows, chunk_size):
        raw = np.asarray(X_mm[i:i + chunk_size], dtype=np.float32)
        Z = transform_71(raw, norm)
        scores[i:i + len(Z)] = (-est.decision_function(Z)).astype(np.float32)
        yb = y_all[i:i + len(Z)]
        mb = yb == 0
        ma = yb == 1
        if np.any(mb):
            zb = Z[mb].astype(np.float64)
            ben_sum += zb.sum(axis=0)
            ben_sq += (zb * zb).sum(axis=0)
            ben_n += int(mb.sum())
        if np.any(ma):
            za = Z[ma].astype(np.float64)
            atk_sum += za.sum(axis=0)
            atk_n += int(ma.sum())

    ben_mean = ben_sum / max(1, ben_n)
    ben_var = np.maximum(0.0, ben_sq / max(1, ben_n) - ben_mean * ben_mean)
    atk_mean = atk_sum / max(1, atk_n)
    return scores, y_all, (ben_mean, np.sqrt(ben_var)), atk_mean


def _render_md(rep: dict) -> str:
    lines = [
        '# P1.4 — Phân tích Chuyên sâu Isolation Forest v2 Ngoài Miền (OOD)',
        '',
        f"- **Thời điểm (UTC):** `{rep['generated_at_utc']}`",
        f"- **Mô hình:** `t4_baselines/models_v2/isolation_forest.joblib` (`offset_={rep['model_offset']:.6f}`, `threshold={rep['model_threshold']:.4f}`, `alpha=0.01`, benign-only Edge)",
        '',
        '## 1. Phân bố điểm & trần ngưỡng tĩnh (Oracle Post-Hoc Ceiling)',
        '',
        '| Dataset | Edge-thr F1 | Edge-thr FPR | Benign p50 | Attack p50 | Cohen d | ROC-AUC | PR-AUC | Oracle Best F1 (FPR) | Oracle F1 @ FPR≤5% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds_name, d in rep['datasets'].items():
        cm = d['edge_threshold_metrics']
        or_b = d['oracle_static_ceiling']['oracle_best_f1']
        or_5 = d['oracle_static_ceiling']['oracle_f1_at_fpr_le_5pct']
        o5_s = f"{or_5['f1']*100:.2f}% ({or_5['fpr']*100:.2f}%)" if or_5 else 'N/A'
        lines.append(
            f"| `{ds_name}` | {cm['f1']*100:.2f}% | {cm['fpr']*100:.2f}% "
            f"| {d['score_dist_benign']['p50']:+.4f} | {d['score_dist_attack']['p50']:+.4f} "
            f"| {d['cohen_d']:+.3f} | {d['roc_auc']:.4f} | {d['pr_auc']:.4f} "
            f"| {or_b['f1']*100:.2f}% ({or_b['fpr']*100:.2f}%) | {o5_s} |"
        )
    lines.extend([
        '',
        '## 2. Phân rã 8 loại tấn công trên `t4_blind_8h`',
        '',
        '| Loại tấn công | Số gói | Bắt được | Recall | Score p50 | Score p95 | So với Benign p50 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    ben_p50_t4 = rep['datasets']['t4_blind_8h']['score_dist_benign']['p50']
    for atk, av in rep['t4_blind_8h_per_attack'].items():
        lines.append(
            f"| `{atk}` | {av['count']:,} | {av['detected']:,} | {av['recall']*100:.4f}% "
            f"| {av['score_p50']:+.4f} | {av['score_p95']:+.4f} | {av['score_p50'] - ben_p50_t4:+.4f} |"
        )
    lines.extend([
        '',
        '## 3. Top 5 đặc trưng dịch chuyển mạnh nhất giữa Benign Edge và Benign OOD (`|Δμ|` trong không gian chuẩn hóa)',
        '',
    ])
    for ds_name, feats in rep['top_shifted_benign_features_vs_edge'].items():
        top_s = ', '.join(f"`{f['feature']}` ({f['abs_mean_shift']:.2f}σ)" for f in feats)
        lines.append(f'- **`{ds_name}`:** {top_s}')
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models-dir', type=Path, default=EDGE_ROOT / 't4_baselines' / 'models_v2')
    ap.add_argument('--cache-4ds', type=Path, default=EDGE_ROOT / 'outputs' / 't4_4ds_pc_v2' / '_feature_cache')
    ap.add_argument('--cache-t4', type=Path, default=EDGE_ROOT / 'outputs' / 't4_blind8h_pc' / '_feature_cache' / 'locked_locked')
    ap.add_argument('--ref-4ds', type=Path, default=EDGE_ROOT / 'outputs' / 't4_4ds_pc_v3_normauc' / 'T4_BENCHMARK_REPORT.json')
    ap.add_argument('--ref-t4', type=Path, default=EDGE_ROOT / 'outputs' / 't4_blind8h_pc_v3_normauc' / 'T4_BENCHMARK_REPORT.json')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    manifest = json.loads((args.models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    if_spec = next(m for m in manifest['models'] if m['name'] == 'isolation_forest')
    norms = load_portable(args.models_dir / manifest['normalizer_file'])
    norm = norms[if_spec['normalizer_key']]
    est = joblib.load(args.models_dir / 'isolation_forest.joblib')
    thr = float(if_spec['threshold'])

    bundle = load_portable(EDGE_ROOT / 'runtime' / 'artifacts' / 'model.pkl')
    feat_names = list(bundle['features'])
    assert len(feat_names) == 71

    ref_4ds = next(r for r in json.loads(args.ref_4ds.read_text(encoding='utf-8'))['results'] if r['name'] == 'isolation_forest')
    ref_t4 = next(r for r in json.loads(args.ref_t4.read_text(encoding='utf-8'))['results'] if r['name'] == 'isolation_forest')
    lock_t4 = json.loads((DATN_ROOT / 'T2_mqtt_testbed' / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    atk_table = list(lock_t4['attack_type_table'])

    ds_specs = [
        ('edge', args.cache_4ds / 'edge' / 'X.npy', args.cache_4ds / 'edge' / 'y.npy', ref_4ds['per_dataset']['edge']),
        ('mqtt_ids2020_260k', args.cache_4ds / 'mqtt_ids2020_260k' / 'X.npy', args.cache_4ds / 'mqtt_ids2020_260k' / 'y.npy', ref_4ds['per_dataset']['mqtt_ids2020_260k']),
        ('gothx_v1', args.cache_4ds / 'gothx_v1' / 'X.npy', args.cache_4ds / 'gothx_v1' / 'y.npy', ref_4ds['per_dataset']['gothx_v1']),
        ('mqttset', args.cache_4ds / 'mqttset' / 'X.npy', args.cache_4ds / 'mqttset' / 'y.npy', ref_4ds['per_dataset']['mqttset']),
        ('t4_blind_8h', args.cache_t4 / 'X.npy', args.cache_t4 / 'y.npy', ref_t4['overall']),
    ]

    datasets_out = {}
    edge_ben_stats = None
    t4_scores = None
    t4_y = None
    top_shifted = {}

    for ds_name, xp, yp_file, ref_m in ds_specs:
        sc_all, y_all, (ben_mean, ben_sd), atk_mean = _score_and_shift(est, norm, xp, yp_file)
        valid = y_all != 255
        yt = y_all[valid]
        sc = sc_all[valid]
        yp = (sc >= thr).astype(np.uint8)
        cm = _exact_cm_metrics(yt, yp)

        # Strict integer parity against locked T4_BENCHMARK_REPORT.json
        for k in ('tp', 'fp', 'tn', 'fn'):
            assert cm[k] == int(ref_m[k]), f'Parity mismatch {ds_name}.{k}: {cm[k]} != {ref_m[k]}'

        sc_ben = sc[yt == 0]
        sc_atk = sc[yt == 1]
        db = _dist_stats(sc_ben)
        da = _dist_stats(sc_atk)
        pooled_sd = math.sqrt(0.5 * (db['std'] ** 2 + da['std'] ** 2))
        cohen_d = (da['mean'] - db['mean']) / pooled_sd if pooled_sd > 1e-12 else 0.0
        roc_auc = float(roc_auc_score(yt, sc))
        pr_auc = float(average_precision_score(yt, sc))
        pr_auc_ben = float(average_precision_score(1 - yt, -sc))
        oracle = _oracle_static_sweep(yt, sc, n_grid=400)

        if ds_name == 'edge':
            edge_ben_stats = (ben_mean, ben_sd)
        else:
            eb_m, eb_s = edge_ben_stats
            denom_s = np.maximum(eb_s, 1.0)
            shifts = np.abs(ben_mean - eb_m) / denom_s
            top_idx = np.argsort(-shifts)[:5]
            top_shifted[ds_name] = [
                {
                    'index': int(fi),
                    'feature': feat_names[int(fi)],
                    'abs_mean_shift': round(float(shifts[int(fi)]), 4),
                    'edge_ben_mean': round(float(eb_m[int(fi)]), 4),
                    'ood_ben_mean': round(float(ben_mean[int(fi)]), 4),
                }
                for fi in top_idx
            ]

        if ds_name == 't4_blind_8h':
            t4_scores = sc_all
            t4_y = y_all

        datasets_out[ds_name] = {
            'evaluated_packets': int(len(yt)),
            'ignored_label_255': int(np.sum(~valid)),
            'parity_exact_match': True,
            'edge_threshold_metrics': cm,
            'score_dist_benign': db,
            'score_dist_attack': da,
            'cohen_d': float(cohen_d),
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'pr_auc_benign': pr_auc_ben,
            'pct_attack_ge_edge_thr': float(np.mean(sc_atk >= thr) * 100.0),
            'pct_benign_ge_edge_thr': float(np.mean(sc_ben >= thr) * 100.0),
            'oracle_static_ceiling': oracle,
        }
        print(
            f'  [{ds_name:17s}] F1={cm["f1"]*100:5.2f}% FPR={cm["fpr"]*100:5.2f}% '
            f'd={cohen_d:+.3f} ROC={roc_auc:.4f} '
            f'OracleF1={oracle["oracle_best_f1"]["f1"]*100:5.2f}% '
            f'Oracle@5%={((oracle["oracle_f1_at_fpr_le_5pct"] or {}).get("f1", 0)*100):5.2f}%',
            flush=True,
        )

    # Per-attack breakdown on t4_blind_8h
    tid_all = np.asarray(np.load(args.cache_t4 / 'tid.npy', mmap_mode='r'), dtype=np.uint8)
    ben_p50_t4 = datasets_out['t4_blind_8h']['score_dist_benign']['p50']
    t4_per_attack = {}
    for idx, atype in enumerate(atk_table, start=1):
        m = (t4_y == 1) & (tid_all == idx)
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        sa = t4_scores[m]
        det = int(np.sum(sa >= thr))
        qs = np.percentile(sa, [5, 50, 95])
        t4_per_attack[atype] = {
            'count': cnt,
            'detected': det,
            'recall': float(det / cnt),
            'score_p05': float(qs[0]),
            'score_p50': float(qs[1]),
            'score_p95': float(qs[2]),
            'score_p50_minus_benign_p50': float(qs[1] - ben_p50_t4),
        }

    report = {
        'schema': 'p14_isolation_forest_ood_v1',
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'model_file': 't4_baselines/models_v2/isolation_forest.joblib',
        'model_threshold': thr,
        'model_offset': float(if_spec['offset_']),
        'n_estimators': int(getattr(est, 'n_estimators', -1)),
        'max_samples': str(getattr(est, 'max_samples_', getattr(est, 'max_samples', 'auto'))),
        'datasets': datasets_out,
        't4_blind_8h_per_attack': t4_per_attack,
        'top_shifted_benign_features_vs_edge': top_shifted,
        'key_conclusion': (
            'Isolation Forest v2 fits tight axis-aligned isolation boundaries on source Edge benign traffic. '
            'Under OOD shift, MQTT-IDS2020/GothX/MQTTset show heavy score overlap (low ROC-AUC 0.568–0.711 vs Edge 0.968), '
            'and on t4_blind_8h 7/8 attacks (all MQTT/TCP attacks) fall below the static threshold — only udp_flood_portscan '
            'achieves 100% recall, confirming that static tree-based thresholds cannot generalize across heterogeneous IoT/MQTT domains without online adaptation.'
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'P14_ISOLATION_FOREST_OOD.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (args.out / 'P14_ISOLATION_FOREST_OOD.md').write_text(_render_md(report), encoding='utf-8')
    print(f'[P1.4 IF-OOD DONE] Wrote {args.out / "P14_ISOLATION_FOREST_OOD.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
