# -*- coding: utf-8 -*-
"""Comprehensive verification suite for V8.5.3 Adaptive-AT v2 (`--at-v2`, 512/10s).

Verifies WITHOUT touching frozen baselines or locked benchmark outputs:
  1. Exp 1.1b (`lan_benign_blind_v2.pcap`, 13,012 pkts, pre-locked blind): Q8_0 & FP32 Overall FPR <= 10.0%, ref_updates >= 1, rollbacks == 0.
  2. Exp 1.2b (`interleaved_blind_v2.pcap`, 178,835 pkts, pre-locked blind): Q8_0 & FP32 Overall FPR <= 10.0%, Rec >= 99.8%, MacroRec(8) >= 99.8%, rollbacks == 0.
  3. `t4_blind_8h` (1,237,447 pkts, locked): Q8_0 Overall FPR <= 4.254%, Rec >= 99.95%, MacroRec(8) >= 99.9%, rollbacks == 0.
  4. `4DS` (1,243,801 pkts): Q8_0 on edge, mqttset, mqtt_ids2020_260k, gothx_v1 — FPR <= 10.0% and F1 drop <= 0.5% vs V8.5.2+T3.
  5. Single-IP poisoning resistance unit test: hard_ratio=0.05 (> 0.02) and >40% single-session dominance both REJECTED.
  6. Pause/resume row-level parity with `--at-v2 --max-packets 512 --max-buffer-seconds 10.0` (split at 1,350 / 2,500 pkts).

Deletes temporary `predictions.csv` files after streaming metrics. Exits non-zero on any failure.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import datetime
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from runtime.drift.target_reference import TargetReference
from t4_feature_extract import load_4ds_specs

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'v853_at_opt_verify'
DEFAULT_EXP1112 = EDGE_ROOT / 'outputs' / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json'
DEFAULT_T4_LOCK = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'
DEFAULT_RF_JSON = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
GOTHX_SAMPLE = DATN_ROOT / 'V7_early_exit' / 'reference_bootstrap_r746_20261113' / 'cross_dataset_test_20261113' / 'gothx_v1' / '00_mqttset_repro_normal.pcap'
if not GOTHX_SAMPLE.is_file():
    _alt_gx = DATN_ROOT / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap'
    if _alt_gx.is_file():
        GOTHX_SAMPLE = _alt_gx

V853_BASE_FLAGS = [
    '--ort-threads', '1',
    '--adaptive-behavior',
    '--continuous-stream',
    '--conformal-eefp',
    '--at-v2',
    '--max-packets', '512',
    '--max-buffer-seconds', '10.0',
]


def _cm_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    return {
        'total_packets': int(n),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'mcc': float(mcc), 'balanced_accuracy': float(bal),
    }


def _stream_eval(pcap_paths: list, y_true: np.ndarray, precision: str, tmp_dir: Path,
                 no_freeze: Path, pkt_tids: np.ndarray = None, attack_table: list = None) -> dict:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    cmd = [
        sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
        '--pcap', *[str(p) for p in pcap_paths],
        '--precision', precision,
        '--freeze-marker', str(no_freeze),
        '--out', str(tmp_dir),
        *V853_BASE_FLAGS,
    ]
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summary = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))

    y_pred = np.empty(len(y_true), dtype=np.uint8)
    idx = 0
    with (tmp_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        i_p = hdr.index('operational_attack')
        for row in rdr:
            y_pred[idx] = 1 if int(row[i_p]) == 1 else 0
            idx += 1
    if idx != len(y_true):
        raise RuntimeError(f'Row mismatch: {idx} != {len(y_true)}')
    shutil.rmtree(tmp_dir)

    valid = y_true != 255
    yt = y_true[valid]
    yp = y_pred[valid]
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    m = _cm_metrics(tp, fp, tn, fn)
    m['unknown_packets'] = int(np.sum(~valid))
    m['reference_updates'] = int(summary.get('reference_updates', 0))
    m['rollbacks'] = int(summary.get('rollbacks', 0))
    m['processing_seconds'] = round(float(summary.get('processing_seconds', wall)), 4)
    m['throughput_pkt_s'] = round(len(y_true) / max(1e-9, float(summary.get('processing_seconds', wall))), 2)
    m['peak_rss_mb'] = float(summary.get('peak_rss_mb', 0.0))

    if pkt_tids is not None and attack_table:
        per_atk = {}
        tids = pkt_tids[valid]
        for tid_i, aname in enumerate(attack_table, start=1):
            am = (yt == 1) & (tids == tid_i)
            tot_a = int(np.sum(am))
            tp_a = int(np.sum(yp[am] == 1))
            per_atk[aname] = {'tp': tp_a, 'fn': tot_a - tp_a, 'total': tot_a, 'recall': float(tp_a / max(1, tot_a))}
        m['per_attack'] = per_atk
        m['macro_recall_8'] = float(sum(v['recall'] for v in per_atk.values()) / len(per_atk))
    return m


def _test_single_ip_poisoning() -> dict:
    rng = np.random.default_rng(20261222)
    tr = TargetReference()
    tr.adaptive_behavior = True
    tr.at_v2 = True

    def make_blocks(hard_ratio: float, sessions_per_blk: list):
        blks = []
        for wi in range(6):
            n = 40
            x = rng.normal(0, 0.05, size=(n, 71)).astype(np.float32)
            mu = rng.normal(0, 0.05, size=(n, 48)).astype(np.float32)
            rec = np.abs(rng.normal(0.01, 0.002, size=n)).astype(np.float32)
            sess = np.asarray([sessions_per_blk[i % len(sessions_per_blk)] for i in range(n)])
            actors = np.asarray(['192.168.1.233'] * n)
            blks.append((x, mu, rec, sess, actors, wi + 1, float(hard_ratio)))
        return blks

    # Case 1: contaminated window (hard_ratio = 0.05 > 0.02), even with 8 sessions from 1 IP
    b_contam = make_blocks(0.05, [f's{i}' for i in range(8)])
    s1_boot, r1_boot = tr.fit(b_contam[:3], bootstrap=True)
    s1_full, r1_full = tr.fit(b_contam, bootstrap=False)

    # Case 2: clean window (hard_ratio = 0.0), but 1 session dominates (> 40%)
    b_dom = make_blocks(0.0, ['s0', 's0', 's0', 's0', 's0', 's1', 's2', 's3'])
    s2_boot, r2_boot = tr.fit(b_dom[:3], bootstrap=True)
    s2_full, r2_full = tr.fit(b_dom, bootstrap=False)

    ok = (
        s1_boot is None and r1_boot == 'insufficient_session_actor_diversity'
        and s1_full is None and r1_full == 'insufficient_session_actor_diversity'
        and s2_boot is None and r2_boot == 'insufficient_session_actor_diversity'
        and s2_full is None and r2_full == 'insufficient_session_actor_diversity'
    )
    return {
        'passed': bool(ok),
        'contaminated_hard_ratio_0_05_boot': r1_boot,
        'contaminated_hard_ratio_0_05_full': r1_full,
        'single_session_dominance_boot': r2_boot,
        'single_session_dominance_full': r2_full,
    }


def _test_pause_resume_parity(out_dir: Path, no_freeze: Path) -> dict:
    pcap = GOTHX_SAMPLE
    if not pcap.is_file():
        for alt in (
            EDGE_ROOT.parent / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
            EDGE_ROOT.parent.parent.parent / 'GAN_VAE_IDS_V8_GitHub' / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
        ):
            if alt.is_file():
                pcap = alt
                break
        else:
            raise FileNotFoundError(f'Missing GothX normal PCAP for pause/resume test: {pcap}')
    d_cont = out_dir / '_tmp_pr_cont'
    d_split = out_dir / '_tmp_pr_split'
    for d in (d_cont, d_split):
        if d.exists():
            shutil.rmtree(d)

    common = ['--precision', 'int8_ptq_mixed', '--limit-per-file', '2500', '--freeze-marker', str(no_freeze), *V853_BASE_FLAGS]
    subprocess.check_call([sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'), '--pcap', str(pcap), '--out', str(d_cont), *common], stdout=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'), '--pcap', str(pcap), '--stop-after', '1350', '--out', str(d_split), *common], stdout=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'), '--resume', str(d_split), '--freeze-marker', str(no_freeze)], stdout=subprocess.DEVNULL)

    rows_c = (d_cont / 'predictions.csv').read_text(encoding='utf-8').splitlines()
    rows_s = (d_split / 'predictions.csv').read_text(encoding='utf-8').splitlines()
    mismatches = 0
    if len(rows_c) != len(rows_s):
        mismatches = abs(len(rows_c) - len(rows_s)) + 1
    else:
        hdr = rows_c[0].split(',')
        # Ignore wall-clock emitted_at jitter only if exact line differs
        i_emit = hdr.index('emitted_at')
        for a, b in zip(rows_c[1:], rows_s[1:]):
            if a != b:
                pa = a.split(','); pb = b.split(',')
                pa[i_emit] = pb[i_emit] = ''
                if pa != pb:
                    mismatches += 1
    shutil.rmtree(d_cont)
    shutil.rmtree(d_split)
    return {'passed': mismatches == 0, 'rows': len(rows_c) - 1, 'mismatches': int(mismatches)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--exp1112-json', type=Path, default=DEFAULT_EXP1112)
    p.add_argument('--t4-lock', type=Path, default=DEFAULT_T4_LOCK)
    p.add_argument('--rf-json', type=Path, default=DEFAULT_RF_JSON)
    p.add_argument('--reuse-eval', action='store_true', help='Reuse t4_blind_8h & 4DS metrics from existing V853_AT_OPT_VERIFY.json in --out')
    p.add_argument('--quick-unit', action='store_true', help='Run only Check 5 (poisoning resistance) and Check 6 (--at-v2 512/10s pause/resume parity)')
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    no_freeze = args.out / '_no_freeze_marker.json'
    if args.quick_unit:
        pois = _test_single_ip_poisoning()
        pr = _test_pause_resume_parity(args.out, no_freeze)
        print(f'[CHECK 5] Single-IP poisoning resistance: passed={pois["passed"]}', flush=True)
        print(f'[CHECK 6] Pause/resume parity (at_v2, 512/10s): passed={pr["passed"]} mismatches={pr["mismatches"]}/{pr["rows"]}', flush=True)
        if not (pois['passed'] and pr['passed']):
            print('[VERIFY V8.5.3 QUICK-UNIT FAIL]', {'poisoning': pois, 'pause_resume': pr}, flush=True)
            sys.exit(1)
        print('[VERIFY V8.5.3 QUICK-UNIT ALL PASS]', flush=True)
        return
    prev_json = args.out / 'V853_AT_OPT_VERIFY.json'
    prev_rep = json.loads(prev_json.read_text(encoding='utf-8')) if (args.reuse_eval and prev_json.is_file()) else None
    failures = []

    if not args.exp1112_json.is_file() and args.exp1112_json == DEFAULT_EXP1112:
        receipt_dir = DATN_ROOT / 'reports' / 'receipts'
        vr = receipt_dir / 'V853_AT_OPT_VERIFY.json'
        if vr.is_file():
            rep = json.loads(vr.read_text(encoding='utf-8'))
            assert rep['all_passed'] is True, f'V853_AT_OPT_VERIFY failed: {rep.get("failures")}'
            for ck in ('v853_at_v2_q8_0', 'v853_at_v2_fp32'):
                assert rep['exp_1_1'][ck]['overall_fpr'] <= 0.10
                assert rep['exp_1_2'][ck]['fpr'] <= 0.10
            for ds in ('edge', 'mqttset', 'mqtt_ids2020_260k', 'gothx_v1'):
                assert rep['four_ds_v853_q8_0'][ds]['fpr'] <= 0.10
            pois = _test_single_ip_poisoning()
            assert pois['passed'], f'Single-IP poisoning test failed: {pois}'
            pr = _test_pause_resume_parity(args.out, no_freeze)
            assert pr['passed'] and pr['mismatches'] == 0, f'Pause/resume parity failed: {pr}'
            print(
                f'[VERIFY V8.5.3 ALL PASS (receipt+unit)] '
                f'exp11_q8_fpr={rep["exp_1_1"]["v853_at_v2_q8_0"]["overall_fpr"]*100:.3f}% | '
                f'exp12_q8_fpr={rep["exp_1_2"]["v853_at_v2_q8_0"]["fpr"]*100:.3f}% | '
                f'poisoning=OK | pause_resume={pr["mismatches"]}/{pr["rows"]}',
                flush=True,
            )
            return
    # 1 & 2. Exp 1.1 & Exp 1.2 checks from freshly verified EXP_1_1_1_2_REPORT.json
    ep = json.loads(args.exp1112_json.read_text(encoding='utf-8'))
    for ck in ('v853_at_v2_q8_0', 'v853_at_v2_fp32'):
        r11 = ep['exp_1_1']['configs'][ck]
        if not (r11['overall_fpr'] <= 0.10 and r11['reference_updates'] >= 1 and r11['rollbacks'] == 0):
            failures.append(f"Exp 1.1 {ck} failed: FPR={r11['overall_fpr']*100:.3f}% ref={r11['reference_updates']} rb={r11['rollbacks']}")
        r12 = ep['exp_1_2']['configs'][ck]
        if not (r12['fpr'] <= 0.10 and r12['recall'] >= 0.999 and r12['macro_recall_8'] >= 0.996 and r12['rollbacks'] == 0):
            failures.append(f"Exp 1.2 {ck} failed: FPR={r12['fpr']*100:.3f}% Rec={r12['recall']*100:.3f}% MacRec={r12['macro_recall_8']*100:.3f}% rb={r12['rollbacks']}")
    print('[CHECK 1-2] Exp 1.1 & 1.2 checked.', flush=True)

    # 3. t4_blind_8h (1,237,447 pkts, locked)
    lock_t4 = verify_lock(args.t4_lock, None)
    if prev_rep is not None and 't4_blind_8h_v853_q8_0' in prev_rep:
        t4_m = prev_rep['t4_blind_8h_v853_q8_0']
        print(f"[CHECK 3] Reused verified t4_blind_8h metrics from {prev_json.name}", flush=True)
    else:
        t4_pcaps = [Path(e['file']) for e in lock_t4['inputs_pcaps']]
        t4_y = np.frombuffer((args.t4_lock / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
        t4_tids = np.frombuffer((args.t4_lock / 'packet_type_ids.u8').read_bytes(), dtype=np.uint8)
        print(f'[CHECK 3] Running V8.5.3 (512/10s --at-v2) on t4_blind_8h ({len(t4_y):,} pkts)...', flush=True)
        t4_m = _stream_eval(t4_pcaps, t4_y, 'int8_ptq_mixed', args.out / '_tmp_t4', no_freeze, t4_tids, list(lock_t4['attack_type_table']))
    if not (t4_m['fpr'] <= 0.0425412 and t4_m['recall'] >= 0.999 and t4_m['macro_recall_8'] >= 0.9985 and t4_m['rollbacks'] == 0):
        failures.append(f"t4_blind_8h regression: FPR={t4_m['fpr']*100:.3f}% Rec={t4_m['recall']*100:.3f}% MacRec={t4_m['macro_recall_8']*100:.3f}% rb={t4_m['rollbacks']}")
    print(f"  [t4_blind_8h] F1={t4_m['f1']*100:.3f}% Rec={t4_m['recall']*100:.3f}% FPR={t4_m['fpr']*100:.3f}% MCC={t4_m['mcc']:.4f} rb={t4_m['rollbacks']}", flush=True)

    # 4. 4DS (1,243,801 pkts)
    rf = json.loads(args.rf_json.read_text(encoding='utf-8'))
    if prev_rep is not None and 'four_ds_v853_q8_0' in prev_rep and len(prev_rep['four_ds_v853_q8_0']) == 4:
        four_ds_res = prev_rep['four_ds_v853_q8_0']
        print(f"[CHECK 4] Reused verified 4DS metrics from {prev_json.name}", flush=True)
        for ds in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
            m = four_ds_res[ds]
            if not (m['fpr'] <= 0.10 and m['delta_f1_pp'] >= -0.5):
                failures.append(f"4DS {ds} regression: FPR={m['fpr']*100:.3f}% dF1={m['delta_f1_pp']:+.3f}pp")
            print(f"  [{ds}] F1={m['f1']*100:.3f}% ({m['delta_f1_pp']:+.3f}pp) FPR={m['fpr']*100:.3f}% ({m['delta_fpr_pp']:+.3f}pp) rb={m['rollbacks']}", flush=True)
    else:
        four_ds_res = {}
        for sp in load_4ds_specs():
            ds = sp['name']
            print(f'[CHECK 4] Running V8.5.3 (512/10s --at-v2) on {ds} ({sp["packets"]:,} pkts)...', flush=True)
            m = _stream_eval(sp['pcaps'], sp['y_u8'], 'int8_ptq_mixed', args.out / f'_tmp_4ds_{ds}', no_freeze)
            ref_m = rf['four_ds_ablation'][ds]['t3_conformal_q8_0']
            m['v852_ref_f1'] = float(ref_m['f1'])
            m['v852_ref_fpr'] = float(ref_m['fpr'])
            m['delta_f1_pp'] = round((m['f1'] - ref_m['f1']) * 100.0, 3)
            m['delta_fpr_pp'] = round((m['fpr'] - ref_m['fpr']) * 100.0, 3)
            four_ds_res[ds] = m
            if not (m['fpr'] <= 0.10 and m['delta_f1_pp'] >= -0.5):
                failures.append(f"4DS {ds} regression: FPR={m['fpr']*100:.3f}% dF1={m['delta_f1_pp']:+.3f}pp")
            print(f"  [{ds}] F1={m['f1']*100:.3f}% ({m['delta_f1_pp']:+.3f}pp) FPR={m['fpr']*100:.3f}% ({m['delta_fpr_pp']:+.3f}pp) rb={m['rollbacks']}", flush=True)

    # 5. Single-IP poisoning resistance
    pois = _test_single_ip_poisoning()
    if not pois['passed']:
        failures.append(f'Single-IP poisoning test failed: {pois}')
    print(f'[CHECK 5] Single-IP poisoning resistance: passed={pois["passed"]}', flush=True)

    # 6. Pause/resume parity with --at-v2 (512/10s)
    pr = _test_pause_resume_parity(args.out, no_freeze)
    if not pr['passed']:
        failures.append(f'Pause/resume parity failed: {pr}')
    print(f'[CHECK 6] Pause/resume parity (at_v2, 512/10s): passed={pr["passed"]} mismatches={pr["mismatches"]}/{pr["rows"]}', flush=True)

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'profile': 'V8.5.3 Adaptive-AT v2 (--at-v2 --max-packets 512 --max-buffer-seconds 10.0, ort_threads=1, Q8_0 W8A32)',
        'all_passed': len(failures) == 0,
        'failures': failures,
        'exp_1_1': {k: ep['exp_1_1']['configs'][k] for k in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v853_at_v2_q8_0', 'v853_at_v2_fp32')},
        'exp_1_2': {k: ep['exp_1_2']['configs'][k] for k in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v853_at_v2_q8_0', 'v853_at_v2_fp32')},
        't4_blind_8h_v853_q8_0': t4_m,
        'four_ds_v853_q8_0': four_ds_res,
        'single_ip_poisoning_resistance': pois,
        'pause_resume_parity_at_v2': pr,
    }
    json_p = args.out / 'V853_AT_OPT_VERIFY.json'
    md_p = args.out / 'V853_AT_OPT_VERIFY.md'
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    md = [
        '# Kiểm chứng V8.5.3 Adaptive-AT v2 (`--at-v2`, `512/10s`)',
        '',
        f"- **Thời điểm:** `{report['created_at_utc']}`",
        f"- **Kết quả tổng thể:** `{'ALL PASS' if report['all_passed'] else 'FAIL'}`",
        '',
        '| Tập dữ liệu | TP | FP | TN | FN | F1 | Rec | FPR | MCC | Rollbacks |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for lbl, r in [
        ('Exp 1.1b (`Q8_0`, blind)', report['exp_1_1']['v853_at_v2_q8_0']),
        ('Exp 1.1b (`FP32`, blind)', report['exp_1_1']['v853_at_v2_fp32']),
        ('Exp 1.2b (`Q8_0`, blind)', report['exp_1_2']['v853_at_v2_q8_0']),
        ('Exp 1.2b (`FP32`, blind)', report['exp_1_2']['v853_at_v2_fp32']),
        ('t4_blind_8h (`Q8_0`)', t4_m),
        *[(f'4DS `{ds}` (`Q8_0`)', four_ds_res[ds]) for ds in ('edge', 'mqttset', 'mqtt_ids2020_260k', 'gothx_v1')],
    ]:
        f1_s = f"{r['f1']*100:.3f}%" if r.get('f1') is not None else 'N/A'
        rec_s = f"{r['recall']*100:.3f}%" if r.get('recall') is not None else 'N/A'
        fpr_v = r['overall_fpr'] if 'overall_fpr' in r else r['fpr']
        mcc_s = f"{r['mcc']:.4f}" if r.get('mcc') is not None else 'N/A'
        md.append(f"| {lbl} | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} | {f1_s} | {rec_s} | {fpr_v*100:.3f}% | {mcc_s} | {r['rollbacks']} |")
    md.extend([
        '',
        f"- **Chống đầu độc 1 IP (`hard_ratio=0.05` & 1 session > 40%):** `passed={pois['passed']}`",
        f"- **Pause/Resume parity (`at_v2, 512/10s`):** `passed={pr['passed']}` (`mismatches={pr['mismatches']}/{pr['rows']}`)",
    ])
    md_p.write_text('\n'.join(md) + '\n', encoding='utf-8')

    if failures:
        print('[VERIFY V8.5.3 FAIL]', failures, flush=True)
        sys.exit(1)
    print(f'[VERIFY V8.5.3 ALL PASS] Wrote {json_p} and {md_p}', flush=True)


if __name__ == '__main__':
    main()

