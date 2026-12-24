# -*- coding: utf-8 -*-
"""Multi-Dataset Benchmark for `CausalSocFlowCorrelator` v2 (Torch-free, zero runtime edits).

Runs `runtime/run.py --ort-threads 1` in parallel worker processes, streams `predictions.csv`
directly into `CausalSocFlowCorrelator` + 5 baseline SOC rules, immediately deletes temporary
`predictions.csv` files, and writes `SOC_FLOW_CORRELATOR_REPORT.{json,md}`.

Datasets evaluated:
  1. `t4_blind_8h` (`1,237,447` pkts, `15,571` 5-tuple flows): `V8.5.2+T3 Q8_0`, `FP32`, `V8.5.3 Q8_0`
     - `locked_tol_0_25s`: exact frozen `LOCK.json` labels (never modified)
     - `audit_clock_skew_tol_1_5s`: transparent forensic sensitivity re-labeling of the exact same
       `attack_log.csv` at `tol=1.5s` (captures the 134 attacker-IP `subscribe_wildcard` flows at
       `-1.291s .. -0.25s` caused by Pi4-vs-Windows clock skew).
  2. `exp_1_2b` (`178,835` pkts, `6,250` 5-tuple flows): `V8.5.3 Q8_0`, `V8.5.3 FP32`
  3. `4ds` (`edge`, `mqttset`, `mqtt_ids2020_260k`, `gothx_v1`): `V8.5.2+T3 Q8_0`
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
from collections import Counter
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from label_and_lock import (
    extract_tuple,
    flow_key_str,
    load_attack_events,
    match_attack_event_record,
    open_pcap_any,
)
from soc_flow_correlator import CausalSocFlowCorrelator, evaluate_all_soc_rules
from t4_feature_extract import _resolve_locked_pcap, load_4ds_specs


def _default_t4_lock() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


DEFAULT_T4_LOCK = _default_t4_lock()
DEFAULT_EXP12_LOCK = T2_ROOT / 'exp_1_2b_interleaved_blind_locked'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'soc_flow_correlator_eval'

FLAGS_V852_Q8 = ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp']
FLAGS_V852_FP32 = ['--precision', 'fp32', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp']
FLAGS_V853_Q8 = ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2', '--max-packets', '512', '--max-buffer-seconds', '10.0']
FLAGS_V853_FP32 = ['--precision', 'fp32', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2', '--max-packets', '512', '--max-buffer-seconds', '10.0']


def _extract_pcap_flow_index(pcap_specs: list) -> tuple:
    """Return parallel arrays (fkeys, protos, file_idxs) across ordered PCAP list."""
    fkeys = []
    protos = []
    file_idxs = []
    for fi, p in enumerate(pcap_specs):
        f, link, rdr = open_pcap_any(p)
        try:
            for _ts, buf in rdr:
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                fkeys.append(flow_key_str(tup))
                protos.append(tup[0])
                file_idxs.append(fi)
        finally:
            f.close()
    return fkeys, protos, file_idxs


def _relabel_t4_tol(pcap_paths: list, attack_log_csv: Path, tol: float, ben_file_count: int = 8) -> tuple:
    """Forensic sensitivity re-labeling at given `tol` WITHOUT modifying LOCK.json."""
    events = load_attack_events(attack_log_csv)
    atk_votes = {}
    atk_starts = {}
    for fi, p in enumerate(pcap_paths):
        if fi < ben_file_count:
            continue
        f, link, rdr = open_pcap_any(p)
        try:
            for ts, buf in rdr:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                _, sip, _, dip, _ = tup
                ev = match_attack_event_record(sip, dip, ts_f, events, tol)
                if ev is not None:
                    fk = flow_key_str(tup)
                    atk_votes.setdefault(fk, Counter())[ev['attack_type']] += 1
                    atk_starts.setdefault(fk, set()).add((float(ev['start_epoch']), ev['attack_type']))
        finally:
            f.close()
    atk_type = {k: v.most_common(1)[0][0] for k, v in atk_votes.items()}
    atk_ev_starts = {k: sorted(v) for k, v in atk_starts.items()}

    flow_labels = {}
    flow_types = {}
    atk_pkts = 0
    for fi, p in enumerate(pcap_paths):
        f, link, rdr = open_pcap_any(p)
        try:
            for ts, buf in rdr:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                _, sip, _, dip, _ = tup
                fk = flow_key_str(tup)
                flow_labels.setdefault(fk, 0)
                flow_types.setdefault(fk, 'benign')
                if fi >= ben_file_count:
                    ev = match_attack_event_record(sip, dip, ts_f, events, tol)
                    matched = None
                    if ev is not None:
                        matched = ev['attack_type']
                    elif fk in atk_type:
                        prior = [at for st, at in atk_ev_starts.get(fk, ()) if st <= ts_f + tol]
                        matched = prior[-1] if prior else atk_type[fk]
                    if matched is not None:
                        flow_labels[fk] = 1
                        flow_types[fk] = matched
                        atk_pkts += 1
        finally:
            f.close()
    return flow_labels, flow_types, atk_pkts


def _run_task(task: dict) -> dict:
    """Worker process: run runtime/run.py, correlate flows causally, delete temp CSV."""
    name = task['name']
    group = task['group']
    pcap_paths = [Path(x) for x in task['pcaps']]
    flags = list(task['flags'])
    ben_file_count = task.get('ben_file_count', 0)
    benign_hours = task.get('benign_hours')

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f'soc_{name}_') as td:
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
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))

        # Extract 5-tuple & proto per packet in exact stream order
        fkeys, protos, file_idxs = _extract_pcap_flow_index(pcap_paths)
        corr = CausalSocFlowCorrelator()
        ben_phase_seen = {}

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
                fk = fkeys[idx]
                pr = protos[idx]
                fi = file_idxs[idx]
                corr.observe(
                    fk, pr, float(row[i_ts]), int(row[i_w]),
                    int(row[i_op]), row[i_sc], row[i_ps],
                )
                if ben_file_count > 0:
                    ben_phase_seen[fk] = ben_phase_seen.get(fk, True) and (fi < ben_file_count)
                idx += 1
        if idx != len(fkeys):
            raise RuntimeError(f'{name}: packet count mismatch {idx} != {len(fkeys)}')

    # Attach ground-truth labels
    views = {}
    if group == 't4_blind_8h':
        lock_dir = Path(task['lock_dir'])
        # View A: strict locked flow_labels.csv (tol=0.25s)
        lbl_a = {}
        typ_a = {}
        with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                lbl_a[r['flow_key']] = int(r['label'])
                typ_a[r['flow_key']] = r['attack_type']
        for fk, st in corr.flows.items():
            st.y_true = lbl_a.get(fk, 0)
            st.attack_type = typ_a.get(fk, 'benign')
            st.benign_phase_only = bool(ben_phase_seen.get(fk, False))
        views['locked_tol_0_25s'] = evaluate_all_soc_rules(corr, corr.flows.values(), benign_hours=benign_hours)

        # View B: transparent forensic clock-skew audit (tol=1.5s)
        atk_csv = Path(task['attack_log'])
        lbl_b, typ_b, atk_pkts_b = _relabel_t4_tol(pcap_paths, atk_csv, tol=1.5, ben_file_count=8)
        for fk, st in corr.flows.items():
            st.y_true = lbl_b.get(fk, 0)
            st.attack_type = typ_b.get(fk, 'benign')
            st.benign_phase_only = bool(ben_phase_seen.get(fk, False))
        res_b = evaluate_all_soc_rules(corr, corr.flows.values(), benign_hours=benign_hours)
        res_b['attack_packets_tol_1_5s'] = int(atk_pkts_b)
        views['audit_clock_skew_tol_1_5s'] = res_b

    elif group == 'exp_1_2b':
        lock_dir = Path(task['lock_dir'])
        lbl = {}
        typ = {}
        with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                lbl[r['flow_key']] = int(r['label'])
                typ[r['flow_key']] = r['attack_type']
        for fk, st in corr.flows.items():
            st.y_true = lbl.get(fk, 0)
            st.attack_type = typ.get(fk, 'benign')
            st.benign_phase_only = False
        views['locked_tol_2_0s'] = evaluate_all_soc_rules(corr, corr.flows.values(), benign_hours=None)

    elif group == '4ds':
        y_u8 = np.load(task['y_npy'])
        assert len(y_u8) == len(fkeys), f'{name}: y_u8 len mismatch'
        flow_lbl = {}
        for fk, yt in zip(fkeys, y_u8):
            prev = flow_lbl.get(fk, 0)
            if int(yt) == 1:
                flow_lbl[fk] = 1
            elif prev == 0:
                flow_lbl[fk] = 0
        for fk, st in corr.flows.items():
            st.y_true = flow_lbl.get(fk, 0)
            st.attack_type = 'attack' if st.y_true == 1 else 'benign'
            st.benign_phase_only = False
        views['official_4ds'] = evaluate_all_soc_rules(corr, corr.flows.values(), benign_hours=None)

    wall = round(time.perf_counter() - t0, 2)
    return {
        'name': name,
        'group': group,
        'wall_seconds': wall,
        'total_packets': len(fkeys),
        'total_flows': len(corr.flows),
        'reference_updates': int(summary.get('reference_updates', 0)),
        'rollbacks': int(summary.get('rollbacks', 0)),
        'views': views,
    }


def _compute_t4_forensic_clock_skew_summary(lock_dir: Path, pcap_paths: list, attack_log: Path) -> dict:
    lbl_b, typ_b, atk_pkts_b = _relabel_t4_tol(pcap_paths, attack_log, tol=1.5, ben_file_count=8)
    reclassified = []
    reclass_pkts = 0
    reclass_types = Counter()
    with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fk = r['flow_key']
            if int(r['label']) == 0 and lbl_b.get(fk, 0) == 1:
                reclassified.append(fk)
                reclass_pkts += int(r['packets'])
                reclass_types[typ_b[fk]] += 1
    events = load_attack_events(attack_log)
    max_gap = 0.0
    with (lock_dir / 'flow_labels.csv').open('r', encoding='utf-8') as f:
        rc_set = set(reclassified)
        for r in csv.DictReader(f):
            if r['flow_key'] in rc_set:
                t0 = float(r['first_ts'])
                gap = min(min(abs(t0 - e['start_epoch']), abs(t0 - e['end_epoch'])) for e in events)
                if gap > max_gap:
                    max_gap = gap
    return {
        'locked_time_tolerance_s': 0.25,
        'audit_time_tolerance_s': 1.5,
        'reclassified_flows': len(reclassified),
        'reclassified_packets': int(reclass_pkts),
        'reclassified_by_attack_type': dict(reclass_types),
        'max_start_gap_seconds': round(max_gap, 3),
        'attack_packets_tol_1_5s': int(atk_pkts_b),
        'note': (
            'LOCK.json was NOT modified. Forensic audit shows 134 TCP flows (1,206 packets, 9 pkts/flow) '
            'from the attacker host 192.168.1.233 -> 192.168.1.189:1883 started up to 1.291s before '
            'subscribe_wildcard start_epoch (consistent with the Pi4-vs-Windows clock offset).'
        ),
    }


def _write_md(rep: dict, md_path: Path):
    lines = [
        '# Đánh giá `CausalSocFlowCorrelator` v2 (Zero-IP / Zero-Port, Strictly Causal)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **Thời gian chạy:** `{rep['total_wall_seconds']:.1f}s`",
        '- **Nguyên tắc:** Không sửa `runtime/`, không sửa `LOCK.json`, không hardcode IP/port.',
        '',
        '## 1. Forensic Clock-Skew Audit (`t4_blind_8h`)',
        f"- Số flow từ IP tấn công bị kẹt dưới `tol=0.25s`: **`{rep['t4_clock_skew_audit']['reclassified_flows']}`** "
        f"(`{rep['t4_clock_skew_tol_packets']}` gói, max gap `{rep['t4_clock_skew_audit']['max_start_gap_seconds']:.3f}s`).",
        '',
        '## 2. Kết quả chi tiết theo từng tập dữ liệu & quy tắc SOC',
        '',
        '| Run | View | Rule | TP/FP/TN/FN | Flow F1 | Flow Rec | Flow FPR | MCC | Ben7.67h (/h) | AtkMix FP |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rep['runs']:
        for vname, vd in r['views'].items():
            for rname in ('any_alert_raw', 'majority_vote_raw', 'suppress_w1_w5_sustained_5pkt_50pct',
                          'suppress_w1_w5_sustained_10pkt_50pct', 'causal_proto_rate_soc_v2', 'causal_proto_rate_soc_v2_online'):
                m = vd['rules'][rname]
                bh = f"{m['benign_phase_fp_groups']}/{vd['benign_phase_only_groups']} ({m['false_alerts_per_hour_benign_phase']:.2f}/h)" if 'false_alerts_per_hour_benign_phase' in m else '—'
                am = f"{m['attack_mix_fp_groups']}/{vd['attack_mix_benign_groups']}" if 'false_alerts_per_hour_benign_phase' in m else '—'
                lines.append(
                    f"| `{r['name']}` | `{vname}` | `{rname}` | {m['tp']:,}/{m['fp']:,}/{m['tn']:,}/{m['fn']:,} "
                    f"| {m['f1']*100:.2f}% | {m['recall']*100:.2f}% | {m['fpr']*100:.2f}% | {m['mcc']:.3f} | {bh} | {am} |"
                )
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--t4-lock-dir', type=Path, default=DEFAULT_T4_LOCK)
    p.add_argument('--exp12-lock-dir', type=Path, default=DEFAULT_EXP12_LOCK)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    t_start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_y_dir = args.out / '_tmp_labels'
    tmp_y_dir.mkdir(parents=True, exist_ok=True)

    # Verify locks before running anything
    t4_lock = verify_lock(args.t4_lock_dir, None)
    t4_pcaps = [_resolve_locked_pcap(args.t4_lock_dir, e) for e in t4_lock['inputs_pcaps']]
    t4_atk_csv = args.t4_lock_dir.parent / 'pcaps' / 'attack_log.csv'
    if not t4_atk_csv.is_file():
        t4_atk_csv = args.t4_lock_dir / 'attack_log.csv'

    exp12_atk_csv = T2_ROOT / 'exp_1_2b_attack_logs' / 'attack_log.csv'
    if not exp12_atk_csv.is_file():
        exp12_atk_csv = args.exp12_lock_dir / 'attack_log.csv'
    exp12_lock = verify_lock(args.exp12_lock_dir, exp12_atk_csv if exp12_atk_csv.is_file() else None)
    exp12_pcaps = [Path(e['file']) for e in exp12_lock['inputs_pcaps']]

    tasks = [
        {'name': 't4_v852_t3_q8_0', 'group': 't4_blind_8h', 'pcaps': [str(x) for x in t4_pcaps], 'flags': FLAGS_V852_Q8, 'lock_dir': str(args.t4_lock_dir), 'attack_log': str(t4_atk_csv), 'ben_file_count': 8, 'benign_hours': 7.67},
        {'name': 't4_v852_t3_fp32', 'group': 't4_blind_8h', 'pcaps': [str(x) for x in t4_pcaps], 'flags': FLAGS_V852_FP32, 'lock_dir': str(args.t4_lock_dir), 'attack_log': str(t4_atk_csv), 'ben_file_count': 8, 'benign_hours': 7.67},
        {'name': 't4_v853_q8_0', 'group': 't4_blind_8h', 'pcaps': [str(x) for x in t4_pcaps], 'flags': FLAGS_V853_Q8, 'lock_dir': str(args.t4_lock_dir), 'attack_log': str(t4_atk_csv), 'ben_file_count': 8, 'benign_hours': 7.67},
        {'name': 'exp12b_v853_q8_0', 'group': 'exp_1_2b', 'pcaps': [str(x) for x in exp12_pcaps], 'flags': FLAGS_V853_Q8, 'lock_dir': str(args.exp12_lock_dir)},
        {'name': 'exp12b_v853_fp32', 'group': 'exp_1_2b', 'pcaps': [str(x) for x in exp12_pcaps], 'flags': FLAGS_V853_FP32, 'lock_dir': str(args.exp12_lock_dir)},
    ]

    for ds in load_4ds_specs():
        yp = tmp_y_dir / f"{ds['name']}_y.npy"
        np.save(yp, ds['y_u8'])
        tasks.append({
            'name': f"4ds_{ds['name']}_q8_0",
            'group': '4ds',
            'pcaps': [str(x) for x in ds['pcaps']],
            'flags': FLAGS_V852_Q8,
            'y_npy': str(yp),
        })

    print(f'[SOC-V2] Launching {len(tasks)} runs across {args.workers} parallel workers...', flush=True)
    runs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            runs.append(res)
            print(f"  [DONE] {res['name']:28s} | flows={res['total_flows']:6,d} | wall={res['wall_seconds']:6.1f}s", flush=True)

    # Sort deterministically matching task order
    order_map = {t['name']: i for i, t in enumerate(tasks)}
    runs.sort(key=lambda r: order_map[r['name']])
    shutil.rmtree(tmp_y_dir, ignore_errors=True)

    audit = _compute_t4_forensic_clock_skew_summary(args.t4_lock_dir, t4_pcaps, t4_atk_csv)
    rep = {
        'schema': 'soc_flow_correlator_report_v2',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'correlator_params': {
            'warmup_windows': 5,
            'tcp_hard_min_alerts': 2,
            'tcp_neural_min_alerts': 5,
            'tcp_existing_flow_min_eval': 10,
            'non_tcp_min_alerts': 10,
            'non_tcp_burst_window_s': 10.0,
            'non_tcp_min_burst_alerts': 10,
            'min_alert_ratio': 0.50,
            'hardcoded_ips': False,
            'hardcoded_ports': False,
        },
        't4_clock_skew_audit': audit,
        't4_clock_skew_tol_packets': audit['reclassified_packets'],
        'runs': runs,
    }
    jp = args.out / 'SOC_FLOW_CORRELATOR_REPORT.json'
    mp = args.out / 'SOC_FLOW_CORRELATOR_REPORT.md'
    jp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(rep, mp)
    print(f'[SOC-V2 DONE] Wrote {jp} and {mp} ({rep["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
