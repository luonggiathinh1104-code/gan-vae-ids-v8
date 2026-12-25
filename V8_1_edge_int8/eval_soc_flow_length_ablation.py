# -*- coding: utf-8 -*-
"""Step 2.2 — Exact Flow-Length Distribution & SOC Minimum-Alert Threshold Ablation.

Quantifies WHY `CausalSocFlowCorrelator` v2 achieves low Flow Recall on short-flow
DDoS benchmarks (`Edge`: 2.28%, `MQTT IDS2020`: 41.12%) while `suppress_w1_w5_majority`
achieves 99.997% (`Edge`, FN=4) and 100.00% (`IDS2020`, FN=0):
  1. Computes exact flow packet-count histograms (`1, 2, 3..4, 5..9, >=10`; mean, p50,
     p95, %<5, %<10) split by Attack/Benign and TCP/non-TCP across `4DS`, `t4_blind_8h`,
     `exp_1_2b`, and `exp_1_3`.
  2. Streams a single `runtime/run.py --ort-threads 1` pass per dataset into 7 SOC
     threshold configs simultaneously (temp CSV deleted immediately).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import concurrent.futures
import csv
import datetime
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_soc_flow_correlator import (
    DEFAULT_EXP12_LOCK,
    DEFAULT_T4_LOCK,
    FLAGS_V852_Q8,
    FLAGS_V853_Q8,
    _extract_pcap_flow_index,
    _relabel_t4_tol,
)
from evaluate_t2_locked import verify_lock
from label_and_lock import extract_tuple, flow_key_str, open_pcap_any
from soc_flow_correlator import _cm_dict, is_hard_protocol_alert
from t4_feature_extract import _resolve_locked_pcap, load_4ds_specs

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'soc_flow_length_ablation'
DEFAULT_EXP13_LOCK = T2_ROOT / 'exp_1_3_locked'

SOC_CONFIGS = [
    ('majority_vote_raw', None),
    ('suppress_w1_w5_majority', None),
    ('soc_min_tcp1_nontcp1', dict(tcp_hard=1, tcp_neural=1, non_tcp=1, burst=1, ratio=0.50)),
    ('soc_min_tcp2_nontcp5', dict(tcp_hard=1, tcp_neural=2, non_tcp=5, burst=5, ratio=0.50)),
    ('soc_min_tcp3_nontcp5', dict(tcp_hard=2, tcp_neural=3, non_tcp=5, burst=5, ratio=0.50)),
    ('soc_v2_default', dict(tcp_hard=2, tcp_neural=5, non_tcp=10, burst=10, ratio=0.50)),
    ('soc_min_tcp10_nontcp10', dict(tcp_hard=2, tcp_neural=10, non_tcp=10, burst=10, ratio=0.50)),
]


def _length_stats(lengths: list) -> dict:
    n = len(lengths)
    if n == 0:
        return {'total': 0, 'len_1': 0, 'len_2': 0, 'len_3_4': 0, 'len_5_9': 0, 'len_ge_10': 0,
                'mean': 0.0, 'p50': 0.0, 'p95': 0.0, 'pct_lt_5': 0.0, 'pct_lt_10': 0.0}
    arr = np.asarray(lengths, dtype=np.int64)
    l1 = int(np.sum(arr == 1))
    l2 = int(np.sum(arr == 2))
    l34 = int(np.sum((arr >= 3) & (arr <= 4)))
    l59 = int(np.sum((arr >= 5) & (arr <= 9)))
    l10 = int(np.sum(arr >= 10))
    return {
        'total': n,
        'len_1': l1,
        'len_2': l2,
        'len_3_4': l34,
        'len_5_9': l59,
        'len_ge_10': l10,
        'mean': round(float(arr.mean()), 2),
        'p50': round(float(np.quantile(arr, 0.50)), 1),
        'p95': round(float(np.quantile(arr, 0.95)), 1),
        'pct_lt_5': round(float((l1 + l2 + l34) / float(n) * 100.0), 2),
        'pct_lt_10': round(float((l1 + l2 + l34 + l59) / float(n) * 100.0), 2),
    }


def _build_hist_summary(flows: dict) -> dict:
    all_l, atk_l, ben_l = [], [], []
    atk_tcp, atk_non, ben_tcp, ben_non = [], [], [], []
    for st in flows.values():
        t = st['tot']
        all_l.append(t)
        is_tcp = st['proto'] == 'TCP'
        if st['y_true'] == 1:
            atk_l.append(t)
            (atk_tcp if is_tcp else atk_non).append(t)
        else:
            ben_l.append(t)
            (ben_tcp if is_tcp else ben_non).append(t)
    return {
        'all_flows': _length_stats(all_l),
        'attack_flows': _length_stats(atk_l),
        'benign_flows': _length_stats(ben_l),
        'attack_tcp_flows': _length_stats(atk_tcp),
        'attack_non_tcp_flows': _length_stats(atk_non),
        'benign_tcp_flows': _length_stats(ben_tcp),
        'benign_non_tcp_flows': _length_stats(ben_non),
    }


def _eval_thresholds_on_flows(flows: dict) -> dict:
    out = {}
    for cfg_name, params in SOC_CONFIGS:
        tp = fp = tn = fn = 0
        for st in flows.values():
            if cfg_name == 'majority_vote_raw':
                pred = st['al_raw'] > (st['tot'] / 2.0)
            elif cfg_name == 'suppress_w1_w5_majority':
                pred = st['pwu_tot'] > 0 and st['pwu_al'] > (st['pwu_tot'] / 2.0)
            else:
                if st['pwu_tot'] <= 0:
                    pred = False
                else:
                    ratio = st['pwu_al'] / float(st['pwu_tot'])
                    if ratio < params['ratio']:
                        pred = False
                    elif st['proto'] == 'TCP':
                        pred = (st['pwu_hard'] >= params['tcp_hard']) or (st['pwu_al'] >= params['tcp_neural'])
                    else:
                        pred = (st['pwu_al'] >= params['non_tcp']) and (st['peak_burst'] >= params['burst'])
            if st['y_true'] == 1:
                if pred:
                    tp += 1
                else:
                    fn += 1
            else:
                if pred:
                    fp += 1
                else:
                    tn += 1
        out[cfg_name] = _cm_dict(tp, fp, tn, fn)
    return out


def _run_task(task: dict) -> dict:
    from collections import deque
    name = task['name']
    group = task['group']
    pcap_paths = [Path(x) for x in task['pcaps']]
    flags = list(task['flags'])
    idle_split = bool(task.get('idle_split_30s', False))

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f'soclen_{name}_') as td:
        out_dir = Path(td) / 'run'
        nf = Path(td) / 'nf.json'
        cmd = [
            sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
            '--pcap', *[str(p) for p in pcap_paths],
            '--ort-threads', '1',
            '--freeze-marker', str(nf),
            '--out', str(out_dir),
            *flags,
        ]
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL)

        fkeys, protos, _ = _extract_pcap_flow_index(pcap_paths)
        y_u8 = np.load(task['y_npy']) if task.get('y_npy') else None
        flows = {}
        active_seg = {}

        idx = 0
        with (out_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_ts = hdr.index('epoch_time')
            i_w = hdr.index('window')
            i_op = hdr.index('operational_attack')
            i_sc = hdr.index('scorer')
            i_ps = hdr.index('protocol_status')
            for row in rdr:
                ts_f = float(row[i_ts])
                w = int(row[i_w])
                op = int(row[i_op]) == 1
                sc = row[i_sc]
                ps = row[i_ps]
                fk = fkeys[idx]
                pr = (protos[idx] or 'OTHER').upper()

                if idle_split:
                    prev = active_seg.get(fk)
                    if prev is None:
                        eseg = 0
                    elif (ts_f - prev[1]) > 30.0:
                        eseg = prev[0] + 1
                    else:
                        eseg = prev[0]
                    active_seg[fk] = (eseg, ts_f)
                    fk_key = fk if eseg == 0 else f'{fk}#seg{eseg}'
                else:
                    fk_key = fk

                st = flows.get(fk_key)
                if st is None:
                    st = {
                        'proto': pr, 'tot': 0, 'pwu_tot': 0, 'al_raw': 0,
                        'pwu_al': 0, 'pwu_hard': 0, 'recent': deque(), 'peak_burst': 0,
                        'y_true': 0,
                    }
                    flows[fk_key] = st

                st['tot'] += 1
                if op:
                    st['al_raw'] += 1
                if w > 5:
                    st['pwu_tot'] += 1
                    cutoff = ts_f - 10.0
                    if op:
                        st['pwu_al'] += 1
                        if is_hard_protocol_alert(sc, ps):
                            st['pwu_hard'] += 1
                        st['recent'].append(ts_f)
                        while st['recent'] and st['recent'][0] < cutoff:
                            st['recent'].popleft()
                        cb = len(st['recent'])
                        if cb > st['peak_burst']:
                            st['peak_burst'] = cb
                    else:
                        while st['recent'] and st['recent'][0] < cutoff:
                            st['recent'].popleft()
                if y_u8 is not None and int(y_u8[idx]) == 1:
                    st['y_true'] = 1
                idx += 1

        if idx != len(fkeys):
            raise RuntimeError(f'{name}: row mismatch {idx} != {len(fkeys)}')

    views = {}
    if group == 't4_blind_8h':
        lock_dir = Path(task['lock_dir'])
        lbl_a = {}
        with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                lbl_a[r['flow_key']] = int(r['label'])
        for fk, st in flows.items():
            st['y_true'] = lbl_a.get(fk, 0)
        views['locked_tol_0_25s'] = {
            'histograms': _build_hist_summary(flows),
            'rules': _eval_thresholds_on_flows(flows),
        }
        lbl_b, _, _ = _relabel_t4_tol(pcap_paths, Path(task['attack_log']), tol=1.5, ben_file_count=8)
        for fk, st in flows.items():
            st['y_true'] = lbl_b.get(fk, 0)
        views['audit_clock_skew_tol_1_5s'] = {
            'histograms': _build_hist_summary(flows),
            'rules': _eval_thresholds_on_flows(flows),
        }
    elif group == 'exp_1_2b':
        lock_dir = Path(task['lock_dir'])
        lbl = {}
        with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                lbl[r['flow_key']] = int(r['label'])
        for fk, st in flows.items():
            st['y_true'] = lbl.get(fk, 0)
        views['locked_tol_2_0s'] = {
            'histograms': _build_hist_summary(flows),
            'rules': _eval_thresholds_on_flows(flows),
        }
    elif group == 'exp_1_3':
        views['idle_split_30s_tol_1_5s'] = {
            'histograms': _build_hist_summary(flows),
            'rules': _eval_thresholds_on_flows(flows),
        }
    elif group == '4ds':
        views['official_4ds'] = {
            'histograms': _build_hist_summary(flows),
            'rules': _eval_thresholds_on_flows(flows),
        }

    return {
        'name': name,
        'group': group,
        'total_packets': len(fkeys),
        'total_flows': len(flows),
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'views': views,
    }


def _write_md(rep: dict, md_path: Path):
    lines = [
        '# Phân bố độ dài Flow & Ablation ngưỡng cảnh báo tối thiểu `CausalSocFlowCorrelator`',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **Tổng thời gian:** `{rep['total_wall_seconds']:.1f}s`",
        '',
        '## 1. Phân bố số gói trên mỗi Attack Flow (nguyên nhân gốc của Recall thấp trên `Edge`/`IDS2020`)',
        '',
        '| Dataset / View | Attack Flows | Mean | p50 | p95 | 1 pkt | 2 pkt | 3–4 pkt | 5–9 pkt | ≥10 pkt | `<5 pkt %` | `<10 pkt %` |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rep['runs']:
        for vn, vd in r['views'].items():
            h = vd['histograms']['attack_flows']
            lines.append(
                f"| `{r['name']}` / `{vn}` | {h['total']:,} | {h['mean']:.2f} | {h['p50']:.1f} | {h['p95']:.1f} "
                f"| {h['len_1']:,} | {h['len_2']:,} | {h['len_3_4']:,} | {h['len_5_9']:,} | {h['len_ge_10']:,} "
                f"| {h['pct_lt_5']:.2f}% | {h['pct_lt_10']:.2f}% |"
            )
    lines += [
        '',
        '## 2. Đường cong đánh đổi Recall / FPR theo ngưỡng cảnh báo tối thiểu',
        '',
        '| Dataset / View | Rule | TP/FP/TN/FN | Recall | FPR | F1 | MCC |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for r in rep['runs']:
        for vn, vd in r['views'].items():
            for rn, _ in SOC_CONFIGS:
                m = vd['rules'][rn]
                lines.append(
                    f"| `{r['name']}` / `{vn}` | `{rn}` | {m['tp']:,}/{m['fp']:,}/{m['tn']:,}/{m['fn']:,} "
                    f"| {m['recall']*100:.2f}% | {m['fpr']*100:.2f}% | {m['f1']*100:.2f}% | {m['mcc']:.3f} |"
                )
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--t4-lock-dir', type=Path, default=DEFAULT_T4_LOCK)
    p.add_argument('--exp12-lock-dir', type=Path, default=DEFAULT_EXP12_LOCK)
    p.add_argument('--exp13-lock-dir', type=Path, default=DEFAULT_EXP13_LOCK)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    t_start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_y = args.out / '_tmp_labels'
    tmp_y.mkdir(parents=True, exist_ok=True)

    t4_lock = verify_lock(args.t4_lock_dir, None)
    t4_pcaps = [str(_resolve_locked_pcap(args.t4_lock_dir, e)) for e in t4_lock['inputs_pcaps']]
    t4_atk = args.t4_lock_dir.parent / 'pcaps' / 'attack_log.csv'
    if not t4_atk.is_file():
        t4_atk = args.t4_lock_dir / 'attack_log.csv'

    exp12_atk = T2_ROOT / 'exp_1_2b_attack_logs' / 'attack_log.csv'
    exp12_lock = verify_lock(args.exp12_lock_dir, exp12_atk if exp12_atk.is_file() else None)
    exp12_pcaps = [str(Path(e['file'])) for e in exp12_lock['inputs_pcaps']]

    exp13_atk = T2_ROOT / 'exp_1_3_run_logs' / 'attack_log.csv'
    exp13_lock = verify_lock(args.exp13_lock_dir, exp13_atk if exp13_atk.is_file() else None)
    exp13_pcaps = [str(Path(e['file'])) for e in exp13_lock['inputs_pcaps']]
    exp13_y = tmp_y / 'exp_1_3_y.npy'
    np.save(exp13_y, np.frombuffer((args.exp13_lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8))

    tasks = [
        {'name': 't4_v852_t3_q8_0', 'group': 't4_blind_8h', 'pcaps': t4_pcaps, 'flags': FLAGS_V852_Q8, 'lock_dir': str(args.t4_lock_dir), 'attack_log': str(t4_atk)},
        {'name': 'exp12b_v853_q8_0', 'group': 'exp_1_2b', 'pcaps': exp12_pcaps, 'flags': FLAGS_V853_Q8, 'lock_dir': str(args.exp12_lock_dir)},
        {'name': 'exp13_v853_q8_0', 'group': 'exp_1_3', 'pcaps': exp13_pcaps, 'flags': FLAGS_V853_Q8, 'y_npy': str(exp13_y), 'idle_split_30s': True},
    ]
    for ds in load_4ds_specs():
        yp = tmp_y / f"4ds_{ds['name']}_y.npy"
        np.save(yp, ds['y_u8'])
        tasks.append({
            'name': f"4ds_{ds['name']}_q8_0",
            'group': '4ds',
            'pcaps': [str(x) for x in ds['pcaps']],
            'flags': FLAGS_V852_Q8,
            'y_npy': str(yp),
        })

    print(f'[SOC-LEN] Launching {len(tasks)} runs across {args.workers} workers...', flush=True)
    runs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            runs.append(res)
            print(f"  [DONE] {res['name']:26s} | flows={res['total_flows']:7,d} | wall={res['wall_seconds']:5.1f}s", flush=True)

    order_map = {t['name']: i for i, t in enumerate(tasks)}
    runs.sort(key=lambda r: order_map[r['name']])
    shutil.rmtree(tmp_y, ignore_errors=True)

    rep = {
        'schema': 'soc_flow_length_ablation_v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'soc_configs': [{'name': k, 'params': v} for k, v in SOC_CONFIGS],
        'runs': runs,
    }
    jp = args.out / 'SOC_FLOW_LENGTH_ABLATION.json'
    mp = args.out / 'SOC_FLOW_LENGTH_ABLATION.md'
    jp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(rep, mp)
    print(f'[SOC-LEN DONE] Wrote {jp} and {mp} ({rep["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
