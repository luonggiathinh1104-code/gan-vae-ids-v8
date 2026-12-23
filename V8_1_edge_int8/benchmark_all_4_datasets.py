# -*- coding: utf-8 -*-
"""Full 4-dataset head-to-head benchmark (1,243,801 packets):
V8.1 Edge INT8 (Torch-free ONNX Runtime) vs locked V8.1 PyTorch FP32 & R7.4.6 FP32.

Runs on the EXACT same PCAP inputs and evaluates with the EXACT same label rules:
  1. mqtt_ids2020_260k (260,000 pkts, audited author labels, unknown=255 excluded)
  2. gothx_v1          (298,561 pkts, capture proxy labels — Dev/Cross-domain; session diagnostic, 0 NN training)
  3. mqttset           (285,240 pkts, capture proxy labels)
  4. edge              (400,000 pkts, capture proxy labels)
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
V8_ROOT = DATN / 'checkpoints' / 'source_v8_eefp'
CROSS_DIR = DATN / 'datasets' / 'eval_4ds'
IDS2020_DIR = CROSS_DIR / 'mqtt_ids2020_260k'
V8_FP32_COMP = V8_ROOT / 'benchmark_vs_r746' / 'COMPARISON_ALL_4_DATASETS.json'


def calc_metrics(tp, fp, fn, tn, unknown=0):
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn, unknown=unknown,
        precision=tp / (tp + fp) if (tp + fp) else None,
        recall=tp / (tp + fn) if (tp + fn) else None,
        f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        fpr=fp / (fp + tn) if (fp + tn) else None,
    )


def run_edge(pcaps, out_dir: Path, precision: str, ort_threads: int, adaptive_behavior: bool = False, continuous_stream: bool = False, conformal_eefp: bool = False, conformal_alpha=None, conformal_epsilon=None):
    if (out_dir / 'summary.json').is_file():
        s = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        if s.get('completed'):
            print(f'[{precision}] Reusing completed run at {out_dir}', flush=True)
            return s
    cmd = [
        sys.executable,
        str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision,
        '--ort-threads', str(ort_threads),
        '--pcap', *[str(p) for p in pcaps],
        '--out', str(out_dir),
    ]
    if adaptive_behavior:
        cmd.append('--adaptive-behavior')
    if continuous_stream:
        cmd.append('--continuous-stream')
    if conformal_eefp:
        cmd.append('--conformal-eefp')
    if conformal_alpha is not None:
        cmd.extend(['--conformal-alpha', str(conformal_alpha)])
    if conformal_epsilon is not None:
        cmd.extend(['--conformal-epsilon', str(conformal_epsilon)])
    print(f'[{precision}] Running {out_dir.name} ({len(pcaps)} file(s))...', flush=True)
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=str(DATN))
    wall = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f'V8.1 {precision} failed on {out_dir.name} (exit={rc})')
    s = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
    s['wall_seconds'] = wall
    print(
        f'[{precision}] Done {out_dir.name}: {s["packets_emitted"]:,} pkts in {s["processing_seconds"]:.1f}s | '
        f'EE={100*s.get("early_exit_packets",0)/max(1,s["packets_emitted"]):.2f}% | '
        f'dec_rows={s.get("decoder_forward_rows_total",0):,} | peak_rss={s.get("peak_rss_mb")} MB',
        flush=True,
    )
    return s


def eval_ids2020(out_dir: Path, m: dict):
    labels = (((IDS2020_DIR / m['pcap']) if not Path(m['pcap']).is_absolute() else Path(m['pcap'])).parent / 'evaluation_labels.u8').read_bytes()
    tp = fp = fn = tn = unk = 0
    phases = {p['phase']: dict(tp=0, fp=0, fn=0, tn=0, unknown=0) for p in m['phases']}
    pi = 0
    with (out_dir / 'predictions.csv').open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            i = int(r['global_packet_index'])
            while i >= m['phases'][pi]['test_end']:
                pi += 1
            ph = m['phases'][pi]['phase']
            y = labels[i]
            a = int(r['operational_attack'])
            k = 'unknown' if y == 255 else ('tp' if y and a else 'fn' if y else 'fp' if a else 'tn')
            phases[ph][k] += 1
            if k == 'unknown':
                unk += 1
            elif k == 'tp':
                tp += 1
            elif k == 'fn':
                fn += 1
            elif k == 'fp':
                fp += 1
            else:
                tn += 1
    return calc_metrics(tp, fp, fn, tn, unk), {k: calc_metrics(**v) for k, v in phases.items()}


def eval_cross(out_dir: Path, case: dict):
    file_labels = {f['input_file_index']: int(f['capture_label']) for f in case['files']}
    file_phases = {f['input_file_index']: f['phase'] for f in case['files']}
    tp = fp = fn = tn = 0
    nb = dict(tp=0, fp=0, fn=0, tn=0)
    na = dict(tp=0, fp=0, fn=0, tn=0)
    with (out_dir / 'predictions.csv').open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fi = int(r['input_file_index'])
            y = file_labels[fi]
            a = int(r['operational_attack'])
            k = 'tp' if y and a else 'fn' if y else 'fp' if a else 'tn'
            if k == 'tp':
                tp += 1
            elif k == 'fn':
                fn += 1
            elif k == 'fp':
                fp += 1
            else:
                tn += 1
            ph = file_phases[fi]
            if ph.startswith('normal_before'):
                nb[k] += 1
            elif ph.startswith('normal_after'):
                na[k] += 1
    return calc_metrics(tp, fp, fn, tn), calc_metrics(**nb), calc_metrics(**na)


def pack_side(total_m, summary_d, packets):
    dec = summary_d.get('decoder_forward_rows_total') or summary_d.get('decoder_forward_rows_flush') or 0
    ee = summary_d.get('early_exit_packets', 0)
    sec = summary_d.get('processing_seconds', 0.0)
    return dict(
        packets=packets,
        **total_m,
        early_exit_packets=ee,
        early_exit_rate=ee / max(1, packets),
        eefp_exit1_total=summary_d.get('eefp_exit1_total', 0),
        eefp_exit2_total=summary_d.get('eefp_exit2_total', 0),
        v8_exit1_packets=summary_d.get('v8_exit1_packets', 0),
        v8_exit2_packets=summary_d.get('v8_exit2_packets', 0),
        v8_exit3_packets=summary_d.get('v8_exit3_packets', 0),
        decoder_rows=dec,
        processing_seconds=sec,
        throughput_pps=packets / sec if sec else None,
        peak_rss_mb=summary_d.get('peak_rss_mb'),
        onnx_model_bytes=summary_d.get('onnx_model_bytes'),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', default='int8_ptq_mixed', choices=['fp32', 'int8_dynamic', 'int8_static', 'int8_static_mixed', 'int8_w8a32_ptq', 'int8_ptq_mixed', 'int8_w8a32_qat', 'int8_w8a8_qat'])
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--out', type=Path, default=None, help='Fresh output directory (required when enabling --adaptive-behavior or --continuous-stream)')
    p.add_argument('--adaptive-behavior', action='store_true', help='Enable V8.5 adaptive behavior mode')
    p.add_argument('--continuous-stream', action='store_true', help='Preserve session state across file boundaries')
    p.add_argument('--conformal-eefp', action='store_true', help='Enable T3 label-free Conformal + LTT EEFP')
    p.add_argument('--conformal-alpha', type=float, default=None)
    p.add_argument('--conformal-epsilon', type=float, default=None)
    args = p.parse_args()

    out_root = args.out.resolve() if args.out is not None else (EDGE_ROOT / f'benchmark_4ds_{args.precision}').resolve()
    locked_dirs = {
        (EDGE_ROOT / 'benchmark_4ds_int8_ptq_mixed').resolve(),
        (EDGE_ROOT / 'benchmark_4ds_fp32').resolve(),
    }
    if (args.adaptive_behavior or args.continuous_stream or args.conformal_eefp) and out_root in locked_dirs:
        raise SystemExit(
            f'[REFUSED] Cannot run opt-in V8.5/T3 modes into locked baseline directory: {out_root}. '
            'Pass a fresh --out directory.'
        )
    out_root.mkdir(parents=True, exist_ok=True)
    ref_all = json.loads(V8_FP32_COMP.read_text(encoding='utf-8'))

    comp = {}
    # 1. MQTT-IDS2020 260k
    m_ids = json.loads((IDS2020_DIR / 'INPUT.json').read_text(encoding='utf-8'))
    d_ids = out_root / 'mqtt_ids2020_260k'
    s_ids = run_edge([(IDS2020_DIR / m_ids['pcap']) if not Path(m_ids['pcap']).is_absolute() else Path(m_ids['pcap'])], d_ids, args.precision, args.ort_threads, args.adaptive_behavior, args.continuous_stream, args.conformal_eefp, args.conformal_alpha, args.conformal_epsilon)
    t_ids, ph_ids = eval_ids2020(d_ids, m_ids)
    comp['mqtt_ids2020_260k'] = dict(
        r746_fp32=ref_all['mqtt_ids2020_260k']['r746'],
        v81_fp32=ref_all['mqtt_ids2020_260k']['v8'],
        v81_int8=pack_side(t_ids, s_ids, m_ids['packets']),
        v81_int8_phases=ph_ids,
    )

    # 2, 3, 4. Cross-dataset suite
    plan = json.loads((CROSS_DIR / 'PLAN.json').read_text(encoding='utf-8'))
    for ds in ['gothx_v1', 'mqttset', 'edge']:
        case = plan['datasets'][ds]
        pcaps = [(CROSS_DIR / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap']) for f in case['files']]
        d_ds = out_root / ds
        s_ds = run_edge(pcaps, d_ds, args.precision, args.ort_threads, args.adaptive_behavior, args.continuous_stream, args.conformal_eefp, args.conformal_alpha, args.conformal_epsilon)
        t_ds, nb_ds, na_ds = eval_cross(d_ds, case)
        comp[ds] = dict(
            r746_fp32=ref_all[ds]['r746'],
            v81_fp32=ref_all[ds]['v8'],
            v81_int8=pack_side(t_ds, s_ds, ref_all[ds]['v8']['packets']),
            v81_int8_normal_before_fpr=nb_ds['fpr'],
            v81_int8_normal_after_fpr=na_ds['fpr'],
        )

    for ds, item in comp.items():
        a, b = item['v81_fp32'], item['v81_int8']
        item['deltas_vs_v81_fp32'] = dict(
            f1_delta_pts=(b['f1'] - a['f1']) * 100.0,
            recall_delta_pts=(b['recall'] - a['recall']) * 100.0,
            fpr_delta_pts=(b['fpr'] - a['fpr']) * 100.0,
            fp_delta=b['fp'] - a['fp'],
            fn_delta=b['fn'] - a['fn'],
            ee_rate_delta_pts=(b['early_exit_rate'] - a['early_exit_rate']) * 100.0,
            decoder_rows_delta=b['decoder_rows'] - a['decoder_rows'],
            time_reduction_pct=(a['processing_seconds'] - b['processing_seconds']) / max(1e-9, a['processing_seconds']) * 100.0,
        )

    base_comp_path = EDGE_ROOT / f'benchmark_4ds_{args.precision}' / 'COMPARISON_INT8_VS_FP32_4DS.json'
    base_comp = json.loads(base_comp_path.read_text(encoding='utf-8')) if (args.adaptive_behavior and base_comp_path.is_file()) else None
    if base_comp is not None:
        v85_lines = [
            f'# Đối chứng cùng codebase ONNX `{args.precision}` (`ort_threads={args.ort_threads}`): V8.1 Mặc định vs. V8.5 `--adaptive-behavior` (1.243.801 gói)',
            '',
            '| Dataset | Gói tin | F1 V8.1 → **V8.5** (Δ) | Recall V8.1 → **V8.5** (Δ) | FPR V8.1 → **V8.5** (Δ) | ΔFP / ΔFN | EE% V8.1 → **V8.5** | Time V8.1 → **V8.5** | Peak RSS |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
            base_m = base_comp[ds]['v81_int8']
            new_m = comp[ds]['v81_int8']
            d_same = dict(
                f1_delta_pts=(new_m['f1'] - base_m['f1']) * 100.0,
                recall_delta_pts=(new_m['recall'] - base_m['recall']) * 100.0,
                fpr_delta_pts=(new_m['fpr'] - base_m['fpr']) * 100.0,
                fp_delta=new_m['fp'] - base_m['fp'],
                fn_delta=new_m['fn'] - base_m['fn'],
                ee_rate_delta_pts=(new_m['early_exit_rate'] - base_m['early_exit_rate']) * 100.0,
                decoder_rows_delta=new_m['decoder_rows'] - base_m['decoder_rows'],
                time_delta_s=new_m['processing_seconds'] - base_m['processing_seconds'],
            )
            comp[ds]['deltas_vs_v81_onnx_same_codebase'] = d_same
            v85_lines.append(
                f'| **{ds}** | {base_m["packets"]:,} | '
                f'{base_m["f1"]*100:.3f}% → **{new_m["f1"]*100:.3f}%** ({d_same["f1_delta_pts"]:+.3f}) | '
                f'{base_m["recall"]*100:.3f}% → **{new_m["recall"]*100:.3f}%** ({d_same["recall_delta_pts"]:+.3f}) | '
                f'{base_m["fpr"]*100:.3f}% → **{new_m["fpr"]*100:.3f}%** ({d_same["fpr_delta_pts"]:+.3f}) | '
                f'{d_same["fp_delta"]:+d} / {d_same["fn_delta"]:+d} | '
                f'{base_m["early_exit_rate"]*100:.2f}% → **{new_m["early_exit_rate"]*100:.2f}%** | '
                f'{base_m["processing_seconds"]:.1f}s → **{new_m["processing_seconds"]:.1f}s** | '
                f'{new_m.get("peak_rss_mb")} MB |'
            )
        (out_root / 'REPORT_V85_VS_V81_SAME_CODEBASE_4DS.md').write_text('\n'.join(v85_lines) + '\n', encoding='utf-8')
        print('\n' + '\n'.join(v85_lines), flush=True)

    v85_comp_path = EDGE_ROOT / f'benchmark_4ds_v85_adaptive_{args.precision}' / 'COMPARISON_INT8_VS_FP32_4DS.json'
    v85_comp = json.loads(v85_comp_path.read_text(encoding='utf-8')) if (args.conformal_eefp and v85_comp_path.is_file()) else None
    if v85_comp is not None:
        t3_lines = [
            f'# Đối chứng EEFP có nhãn (`V8.5`) vs. Conformal EEFP không nhãn (`T3`) — ONNX `{args.precision}` (`ort_threads={args.ort_threads}`)',
            '',
            '| Dataset | Gói tin | F1 V8.5 → **T3** (Δ) | Recall V8.5 → **T3** (Δ) | FPR V8.5 → **T3** (Δ) | `ΔFP / ΔFN` | EE% V8.5 → **T3** | Decoder V8.5 → **T3** | Peak RSS |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
            b_m = v85_comp[ds]['v81_int8']
            n_m = comp[ds]['v81_int8']
            d_t3 = dict(
                f1_delta_pts=(n_m['f1'] - b_m['f1']) * 100.0,
                recall_delta_pts=(n_m['recall'] - b_m['recall']) * 100.0,
                fpr_delta_pts=(n_m['fpr'] - b_m['fpr']) * 100.0,
                fp_delta=n_m['fp'] - b_m['fp'],
                fn_delta=n_m['fn'] - b_m['fn'],
                ee_rate_delta_pts=(n_m['early_exit_rate'] - b_m['early_exit_rate']) * 100.0,
                decoder_rows_delta=n_m['decoder_rows'] - b_m['decoder_rows'],
            )
            comp[ds]['deltas_t3_conformal_vs_v85_supervised'] = d_t3
            t3_lines.append(
                f'| **{ds}** | {b_m["packets"]:,} | '
                f'{b_m["f1"]*100:.3f}% → **{n_m["f1"]*100:.3f}%** ({d_t3["f1_delta_pts"]:+.3f}) | '
                f'{b_m["recall"]*100:.3f}% → **{n_m["recall"]*100:.3f}%** ({d_t3["recall_delta_pts"]:+.3f}) | '
                f'{b_m["fpr"]*100:.3f}% → **{n_m["fpr"]*100:.3f}%** ({d_t3["fpr_delta_pts"]:+.3f}) | '
                f'{d_t3["fp_delta"]:+d} / {d_t3["fn_delta"]:+d} | '
                f'{b_m["early_exit_rate"]*100:.2f}% → **{n_m["early_exit_rate"]*100:.2f}%** | '
                f'{b_m["decoder_rows"]:,} → **{n_m["decoder_rows"]:,}** | '
                f'{n_m.get("peak_rss_mb")} MB |'
            )
        (out_root / 'REPORT_T3_CONFORMAL_VS_V85_4DS.md').write_text('\n'.join(t3_lines) + '\n', encoding='utf-8')
        print('\n' + '\n'.join(t3_lines), flush=True)

    out_json = out_root / 'COMPARISON_INT8_VS_FP32_4DS.json'
    out_json.write_text(json.dumps(comp, indent=2), encoding='utf-8')

    lines = [
        f'# Đối chứng 4 dataset chính thức (1.243.801 gói): V8.1 ONNX `{args.precision}` vs. V8.1 PyTorch FP32',
        '',
        '| Dataset | Gói tin | F1 FP32 → **INT8** (Δ) | Recall FP32 → **INT8** (Δ) | FPR FP32 → **INT8** (Δ) | ΔFP / ΔFN | EE% FP32 → **INT8** | Time FP32 → **INT8** | Peak RSS |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
        it = comp[ds]
        a, b, d = it['v81_fp32'], it['v81_int8'], it['deltas_vs_v81_fp32']
        lines.append(
            f'| **{ds}** | {a["packets"]:,} | '
            f'{a["f1"]*100:.3f}% → **{b["f1"]*100:.3f}%** ({d["f1_delta_pts"]:+.3f}) | '
            f'{a["recall"]*100:.3f}% → **{b["recall"]*100:.3f}%** ({d["recall_delta_pts"]:+.3f}) | '
            f'{a["fpr"]*100:.3f}% → **{b["fpr"]*100:.3f}%** ({d["fpr_delta_pts"]:+.3f}) | '
            f'{d["fp_delta"]:+d} / {d["fn_delta"]:+d} | '
            f'{a["early_exit_rate"]*100:.2f}% → **{b["early_exit_rate"]*100:.2f}%** | '
            f'{a["processing_seconds"]:.1f}s → **{b["processing_seconds"]:.1f}s** | '
            f'{b.get("peak_rss_mb")} MB |'
        )
    (out_root / 'REPORT_INT8_VS_FP32_4DS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\n=== FULL 4-DATASET BENCHMARK ({args.precision}) COMPLETE ===', flush=True)
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
