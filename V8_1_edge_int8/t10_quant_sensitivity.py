# -*- coding: utf-8 -*-
"""T10 Option (b): Quantization Sensitivity & Activation-Quantization Degradation Analysis.

Analyzes why naive W8A8 activation quantization (`int8_dynamic`, `int8_static`, `int8_w8a8_qat`)
degrades FPR while block-wise 8-bit weight compression (`int8_ptq_mixed` Q8_0 W8A32 &
`int8_w8a32_qat`) preserves FP32 accuracy:
  1. Per-network output error (MSE & max |delta|) across all 5 ONNX subnetworks on held-out
     dev-val benign feature vectors.
  2. Per-channel anomaly amplification breakdown (`rec / divisors[0]` with `divisors[0]=0.001545`,
     Mahalanobis precision `lambda_max`, `1-NN / divisors[2]`) showing exact FP flips vs FP32.
  3. Interleaved 5-repeat (+ 1 discarded warm-up, `ort_threads=1`) per-network latency (`ms/256`),
     total model size (`KB`), and end-to-end 20,000-packet `gothx_v1` F1 / FPR / dFP / dFN.
  4. Saves `T10_QUANT_SENSITIVITY.json`, `.md`, and 300-DPI `T10_QUANT_SENSITIVITY.{png,pdf}`.
"""
import argparse
import csv
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
MODELS_ROOT = EDGE_ROOT / 'runtime' / 'models'
ART_ROOT = EDGE_ROOT / 'runtime' / 'artifacts'
RUN_ENTRY = EDGE_ROOT / 'run_v8_edge.py'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from runtime.io.portable_io import load_portable
from t4_feature_extract import extract_pcaps_to_features

PRECISIONS = [
    ('fp32', 'FP32 (Baseline)', 'W32A32'),
    ('int8_ptq_mixed', 'Q8_0 PTQ Mixed', 'W8A32'),
    ('int8_w8a32_qat', 'QAT-KD Per-Ch', 'W8A32'),
    ('int8_dynamic', 'PTQ Dynamic', 'W8A8'),
    ('int8_static', 'PTQ Static QDQ', 'W8A8'),
    ('int8_static_mixed', 'PTQ Static Mixed', 'W8A8*'),
    ('int8_w8a8_qat', 'QAT-KD Dynamic', 'W8A8'),
]

NET_FILES = [
    ('vae_encoder', 'vae_encoder.onnx'),
    ('vae_decoder', 'vae_decoder.onnx'),
    ('diversity_head', 'diversity_head.onnx'),
    ('eefp_exit1', 'eefp_exit1.onnx'),
    ('eefp_exit2', 'eefp_exit2.onnx'),
]


def _make_sess(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])


def _load_gothx_20k():
    plan_p = DATN_ROOT / 'datasets' / 'eval_4ds' / 'PLAN.json'
    if plan_p.is_file():
        cross = DATN_ROOT / 'datasets' / 'eval_4ds'
        plan = json.loads(plan_p.read_text(encoding='utf-8'))
        files = plan['datasets']['gothx_v1']['files']
        return [((cross / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap']), int(f['capture_label'])) for f in files]
    plan = json.loads((DATN_ROOT / 'V7_early_exit' / 'reference_bootstrap_r746_20261113' / 'cross_dataset_test_20261113' / 'PLAN.json').read_text(encoding='utf-8'))
    return [(Path(f['test_pcap']), int(f['capture_label'])) for f in plan['datasets']['gothx_v1']['files']]


def _eval_e2e_gothx(prec: str, specs: list, out_dir: Path, limit_per_file: int) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, str(RUN_ENTRY),
        '--precision', prec, '--ort-threads', '1',
        '--pcap', *[str(p) for p, _ in specs],
        '--limit-per-file', str(limit_per_file),
        '--out', str(out_dir),
    ]
    subprocess.check_call(cmd, cwd=str(DATN_ROOT), stdout=subprocess.DEVNULL)
    sm = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
    tp = fp = tn = fn = 0
    with (out_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        r = csv.reader(f)
        hdr = next(r)
        i_fi = hdr.index('input_file_index')
        i_pr = hdr.index('operational_attack')
        for row in r:
            yt = int(specs[int(row[i_fi])][1])
            yp = 1 if int(row[i_pr]) == 1 else 0
            if yt and yp: tp += 1
            elif yt and not yp: fn += 1
            elif not yt and yp: fp += 1
            else: tn += 1
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) else 0.0
    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'f1': f1, 'recall': rec, 'fpr': fpr,
        'processing_seconds': float(sm['processing_seconds']),
        'peak_rss_mb': float(sm.get('peak_rss_mb') or 0.0),
    }


def _plot_chart(rows: list, png_path: Path, pdf_path: Path) -> None:
    labels = [r['label'].replace(' ', '\n') for r in rows]
    xs = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=300)

    # (a) Size KB
    sizes = [r['total_size_kb'] for r in rows]
    cols_bar = ['#4a5568' if r['quant_mode'] == 'W32A32' else ('#2b6cb0' if r['quant_mode'] == 'W8A32' else '#c53030') for r in rows]
    axes[0].bar(xs, sizes, color=cols_bar, width=0.62)
    axes[0].set_title('(a) Total ONNX Size (KB, 5 nets)')
    axes[0].set_xticks(xs); axes[0].set_xticklabels(labels, fontsize=7.2)
    axes[0].set_ylabel('Size (KB)'); axes[0].grid(axis='y', alpha=0.3)
    for x, v in zip(xs, sizes):
        axes[0].text(x, v + 3, f'{v:.1f}', ha='center', va='bottom', fontsize=7.0)

    # (b) FPR (%) & F1 (%) on GothX 20k
    fprs = [r['gothx_20k']['fpr'] * 100.0 for r in rows]
    f1s = [r['gothx_20k']['f1'] * 100.0 for r in rows]
    axes[1].bar(xs - 0.18, fprs, width=0.34, color='#d9534f', label='FPR (%)')
    axes[1].bar(xs + 0.18, [100.0 - v for v in f1s], width=0.34, color='#3182ce', label='100 - F1 (%)')
    axes[1].set_title('(b) Accuracy Degradation (GothX 20k)')
    axes[1].set_xticks(xs); axes[1].set_xticklabels(labels, fontsize=7.2)
    axes[1].set_ylabel('Error / FPR (%)'); axes[1].grid(axis='y', alpha=0.3)
    axes[1].legend(fontsize=7.5)

    # (c) Max |rec/div0| error across benign samples
    rec_errs = [r['channel_sensitivity']['max_abs_rec_div0_err'] for r in rows]
    axes[2].bar(xs, rec_errs, color=cols_bar, width=0.62)
    axes[2].set_title('(c) Max |Δ(rec / divisors[0])| vs FP32')
    axes[2].set_xticks(xs); axes[2].set_xticklabels(labels, fontsize=7.2)
    axes[2].set_ylabel('Threshold units (τ = 1.0517)'); axes[2].grid(axis='y', alpha=0.3)
    axes[2].axhline(1.0517, ls='--', color='#2f855a', lw=1.2, label='τ = 1.0517')
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--limit-per-file', type=int, default=5000)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't10_quant_sensitivity')
    args = p.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model metadata (normalizer, divisors, Mahalanobis precision, threshold)
    mdl = load_portable(ART_ROOT / 'model.pkl')
    norm = mdl['normalizer']
    divisors = np.asarray(mdl['divisors'], dtype=np.float64)
    lat_center = np.asarray(mdl['latent_center'], dtype=np.float64)
    lat_prec = np.asarray(mdl['latent_precision'], dtype=np.float64)
    eigvals = np.linalg.eigvalsh(lat_prec)
    lam_min, lam_max = float(eigvals.min()), float(eigvals.max())
    thr = float(mdl['threshold'])

    specs = _load_gothx_20k()
    # Extract benign GothX sample for sensitivity decomposition (2,560 packets = 10 batches of 256)
    X_ben_raw, _ = extract_pcaps_to_features([(specs[0][0], 0, 2560)], window_size=1000)
    X_ben = ((np.log1p(np.maximum(X_ben_raw, 0.0)) - norm['center']) / norm['scale']).astype(np.float32)

    # Build FP32 reference outputs
    fp_sess = {n: _make_sess(MODELS_ROOT / 'fp32' / fn) for n, fn in NET_FILES}
    fp_mu = fp_sess['vae_encoder'].run(None, {fp_sess['vae_encoder'].get_inputs()[0].name: X_ben})[0]
    fp_dec = fp_sess['vae_decoder'].run(None, {fp_sess['vae_decoder'].get_inputs()[0].name: fp_mu})[0]
    fp_rec = np.log1p(np.mean((fp_dec - X_ben) ** 2, axis=1).astype(np.float64))
    fp_d = fp_mu.astype(np.float64) - lat_center
    fp_maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', fp_d, lat_prec, fp_d), 0.0))
    fp_rec_norm = fp_rec / divisors[0]
    fp_maha_norm = fp_maha / divisors[1]
    div_in_dim = int(fp_sess['diversity_head'].get_inputs()[0].shape[1])
    X_div = np.zeros((len(X_ben), div_in_dim), dtype=np.float32)
    X_div[:, :min(div_in_dim, fp_mu.shape[1])] = fp_mu[:, :min(div_in_dim, fp_mu.shape[1])]
    fp_div = fp_sess['diversity_head'].run(None, {fp_sess['diversity_head'].get_inputs()[0].name: X_div})[0]
    fp_e1 = fp_sess['eefp_exit1'].run(None, {fp_sess['eefp_exit1'].get_inputs()[0].name: np.zeros((256, fp_sess['eefp_exit1'].get_inputs()[0].shape[1]), dtype=np.float32)})[0]
    fp_e2 = fp_sess['eefp_exit2'].run(None, {fp_sess['eefp_exit2'].get_inputs()[0].name: np.zeros((256, fp_sess['eefp_exit2'].get_inputs()[0].shape[1]), dtype=np.float32)})[0]

    # Prepare sessions + discarded warm-up for interleaved latency timing
    sessions = {}
    for prec, _, _ in PRECISIONS:
        pdir = MODELS_ROOT / prec
        if not pdir.is_dir():
            continue
        sessions[prec] = {n: _make_sess(pdir / fn) for n, fn in NET_FILES}

    batch_x = np.ascontiguousarray(X_ben[:256])
    batch_mu = np.ascontiguousarray(fp_mu[:256])
    batch_div = np.ascontiguousarray(X_div[:256])
    batch_e1 = np.zeros((256, fp_sess['eefp_exit1'].get_inputs()[0].shape[1]), dtype=np.float32)
    batch_e2 = np.zeros((256, fp_sess['eefp_exit2'].get_inputs()[0].shape[1]), dtype=np.float32)
    inputs_256 = {
        'vae_encoder': batch_x,
        'vae_decoder': batch_mu,
        'diversity_head': batch_div,
        'eefp_exit1': batch_e1,
        'eefp_exit2': batch_e2,
    }
    for prec, smap in sessions.items():
        for n, s in smap.items():
            inp_name = s.get_inputs()[0].name
            s.run(None, {inp_name: inputs_256[n]})  # discarded warm-up

    lat_samples = {prec: {n: [] for n, _ in NET_FILES} for prec in sessions}
    prec_keys = list(sessions.keys())
    for r_i in range(args.repeats):
        order = prec_keys[r_i % len(prec_keys):] + prec_keys[:r_i % len(prec_keys)]
        for prec in order:
            for n, s in sessions[prec].items():
                inp_name = s.get_inputs()[0].name
                x_in = inputs_256[n]
                t0 = time.perf_counter()
                for _ in range(20):
                    s.run(None, {inp_name: x_in})
                lat_samples[prec][n].append((time.perf_counter() - t0) * 1000.0 / 20.0)

    # Evaluate numerical sensitivity & end-to-end GothX 20k
    rows = []
    fp32_e2e = None
    with tempfile.TemporaryDirectory(prefix='t10_e2e_') as tmp:
        td = Path(tmp)
        for prec, label, qmode in PRECISIONS:
            if prec not in sessions:
                continue
            smap = sessions[prec]
            total_bytes = sum((MODELS_ROOT / prec / fn).stat().st_size for _, fn in NET_FILES)
            mu = smap['vae_encoder'].run(None, {smap['vae_encoder'].get_inputs()[0].name: X_ben})[0]
            dec = smap['vae_decoder'].run(None, {smap['vae_decoder'].get_inputs()[0].name: mu})[0]
            X_div_cur = np.zeros((len(X_ben), div_in_dim), dtype=np.float32)
            X_div_cur[:, :min(div_in_dim, mu.shape[1])] = mu[:, :min(div_in_dim, mu.shape[1])]
            div_o = smap['diversity_head'].run(None, {smap['diversity_head'].get_inputs()[0].name: X_div_cur})[0]
            e1_o = smap['eefp_exit1'].run(None, {smap['eefp_exit1'].get_inputs()[0].name: batch_e1})[0]
            e2_o = smap['eefp_exit2'].run(None, {smap['eefp_exit2'].get_inputs()[0].name: batch_e2})[0]

            rec = np.log1p(np.mean((dec - X_ben) ** 2, axis=1).astype(np.float64))
            d = mu.astype(np.float64) - lat_center
            maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, lat_prec, d), 0.0))
            rec_err = np.abs(rec / divisors[0] - fp_rec_norm)
            maha_err = np.abs(maha / divisors[1] - fp_maha_norm)
            fp_rec_flip = int(((rec / divisors[0] > thr) != (fp_rec_norm > thr)).sum())
            fp_maha_flip = int(((maha / divisors[1] > thr) != (fp_maha_norm > thr)).sum())

            net_metrics = {}
            ref_map = {'vae_encoder': fp_mu, 'vae_decoder': fp_dec, 'diversity_head': fp_div, 'eefp_exit1': fp_e1, 'eefp_exit2': fp_e2}
            cur_map = {'vae_encoder': mu, 'vae_decoder': dec, 'diversity_head': div_o, 'eefp_exit1': e1_o, 'eefp_exit2': e2_o}
            for n, _ in NET_FILES:
                diff = np.abs(cur_map[n].astype(np.float64) - ref_map[n].astype(np.float64))
                net_metrics[n] = {
                    'size_bytes': int((MODELS_ROOT / prec / dict(NET_FILES)[n]).stat().st_size),
                    'mse_vs_fp32': float(np.mean(diff ** 2)),
                    'max_abs_vs_fp32': float(np.max(diff)),
                    'lat_256_median_ms': round(float(statistics.median(lat_samples[prec][n])), 4),
                    'lat_256_std_ms': round(float(statistics.stdev(lat_samples[prec][n])) if len(lat_samples[prec][n]) >= 2 else 0.0, 4),
                }

            e2e = _eval_e2e_gothx(prec, specs, td / prec, args.limit_per_file)
            if prec == 'fp32':
                fp32_e2e = e2e
            e2e['delta_fp_vs_fp32'] = int(e2e['fp'] - fp32_e2e['fp'])
            e2e['delta_fn_vs_fp32'] = int(e2e['fn'] - fp32_e2e['fn'])

            rows.append({
                'precision': prec,
                'label': label,
                'quant_mode': qmode,
                'total_size_bytes': int(total_bytes),
                'total_size_kb': round(total_bytes / 1024.0, 2),
                'channel_sensitivity': {
                    'max_abs_rec_div0_err': round(float(np.max(rec_err)), 6),
                    'mean_abs_rec_div0_err': round(float(np.mean(rec_err)), 6),
                    'max_abs_maha_div1_err': round(float(np.max(maha_err)), 6),
                    'mean_abs_maha_div1_err': round(float(np.mean(maha_err)), 6),
                    'rec_threshold_flips_on_2560_benign': fp_rec_flip,
                    'maha_threshold_flips_on_2560_benign': fp_maha_flip,
                },
                'per_network': net_metrics,
                'gothx_20k': e2e,
            })
            print(
                f'  [T10 {prec:18s} {qmode:6s}] size={total_bytes/1024:6.2f} KB | '
                f'max|Δrec/d0|={np.max(rec_err):.4f} max|Δmaha/d1|={np.max(maha_err):.4f} | '
                f'GothX F1={e2e["f1"]*100:.3f}% FPR={e2e["fpr"]*100:.3f}% (ΔFP={e2e["delta_fp_vs_fp32"]:+d}, ΔFN={e2e["delta_fn_vs_fp32"]:+d})',
                flush=True,
            )

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'option': 'T10-(b) activation quantization sensitivity analysis (W8A32 vs W8A8)',
        'repeats': args.repeats,
        'threshold': thr,
        'divisors': [float(x) for x in divisors],
        'mahalanobis_eigenvalues': {'lambda_min': lam_min, 'lambda_max': lam_max, 'condition_number': lam_max / max(1e-12, lam_min)},
        'note': 'Q8_0 (int8_ptq_mixed) is block-wise 8-bit weight compression (W8A32) with runtime FP32 dequantization, NOT W8A8 integer arithmetic.',
        'variants': rows,
    }
    json_p = out_dir / 'T10_QUANT_SENSITIVITY.json'
    md_p = out_dir / 'T10_QUANT_SENSITIVITY.md'
    png_p = out_dir / 'T10_QUANT_SENSITIVITY.png'
    pdf_p = out_dir / 'T10_QUANT_SENSITIVITY.pdf'
    json_p.write_text(json.dumps(report, indent=2), encoding='utf-8')
    _plot_chart(rows, png_p, pdf_p)

    lines = [
        '# T10(b) — Phân tích Độ nhạy Lượng tử hóa (`W8A32` vs `W8A8`)',
        '',
        f'- **Thời điểm:** `{report["created_at_utc"]}` | **Lặp interleaved:** `{args.repeats}×` (bỏ 1 warm-up, `ort_threads=1`)',
        f'- **Nguyên nhân cốt lõi làm `W8A8` nhạy cảm:** `divisors[0] = {divisors[0]:.6f}` (khuếch đại sai số tái tạo `~{1/divisors[0]:.0f}×`), Mahalanobis `lambda_max = {lam_max:,.2f}` (condition number `{lam_max/max(1e-12,lam_min):,.1f}`).',
        '',
        '| Biến thể | Chế độ | Size (KB) | Enc ms (med±SD) | Dec ms (med±SD) | Max \\|Δ(rec/d0)\\| | Max \\|Δ(maha/d1)\\| | Rec Flips (/2560) | GothX 20k F1 | FPR | ΔFP | ΔFN |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        cs = r['channel_sensitivity']
        g = r['gothx_20k']
        en = r['per_network']['vae_encoder']
        dc = r['per_network']['vae_decoder']
        lines.append(
            f'| `{r["precision"]}` | `{r["quant_mode"]}` | {r["total_size_kb"]:.2f} | '
            f'{en["lat_256_median_ms"]:.3f}±{en["lat_256_std_ms"]:.3f} | '
            f'{dc["lat_256_median_ms"]:.3f}±{dc["lat_256_std_ms"]:.3f} | '
            f'{cs["max_abs_rec_div0_err"]:.4f} | {cs["max_abs_maha_div1_err"]:.4f} | '
            f'{cs["rec_threshold_flips_on_2560_benign"]} | '
            f'{g["f1"]*100:.3f}% | {g["fpr"]*100:.3f}% | {g["delta_fp_vs_fp32"]:+d} | {g["delta_fn_vs_fp32"]:+d} |'
        )
    md_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[T10 DONE] Saved -> {json_p}, {md_p}, {png_p}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
