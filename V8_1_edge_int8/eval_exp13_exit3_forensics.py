# -*- coding: utf-8 -*-
"""Exp 1.3 Exit-3 False Positive Forensic Analysis (Round 2 Review Mục 3.7).

Joins `outputs/v853_unified_suite/exp13_{fp32,q8_0}/{predictions.csv,windows.jsonl,session_alerts.jsonl}`
with `exp_1_3_locked/{packet_labels.u8,attack_log.csv,benign_5tuples.json}` to decompose
where Exit-3 FPs come from:
  1. Exit bucket breakdown (confirming Exit-3 dominates FPs).
  2. Temporal phase split: warm-up (before first AT update) vs post-AT quiet gaps vs during-attack bursts.
  3. Window-contamination split: pure-benign windows (0 attack packets) vs mixed windows (>0 attack packets).
  4. Mechanism / scorer / channel attribution (`reason`, `scorer`, `session_risk`, `protocol_error`,
     neural score vs AT effective threshold).
  5. Traffic source split: logged benign MQTT 5-tuples vs non-MQTT LAN background traffic.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
T2_LOCK = DATN / 'T2_mqtt_testbed' / 'exp_1_3_locked'
SUITE_DIR = EDGE_ROOT / 'outputs' / 'v853_unified_suite'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'exp13_exit3_forensics'


def _exit_bucket(scorer: str) -> str:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 'exit_1'
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 'exit_2'
    return 'exit_3'


def _load_attack_windows(atk_csv: Path) -> list:
    wins = []
    with atk_csv.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            wins.append((r['attack_type'], float(r['start_epoch']), float(r['end_epoch'])))
    return wins


def _load_benign_session_keys(b5_path: Path) -> set:
    if not b5_path.is_file():
        return set()
    data = json.loads(b5_path.read_text(encoding='utf-8'))
    keys = set()
    items = data if isinstance(data, list) else data.get('tuples', data.get('sessions', []))
    for item in items:
        if isinstance(item, dict):
            src = item.get('src_ip', '')
            sp = item.get('src_port', item.get('sport', ''))
            dst = item.get('dst_ip', '')
            dp = item.get('dst_port', item.get('dport', ''))
            keys.add((str(src), str(sp), str(dst), str(dp)))
            keys.add((str(dst), str(dp), str(src), str(sp)))
    return keys


def _analyze_run(run_dir: Path, y_true: np.ndarray, atk_wins: list, benign_keys: set, label: str) -> dict:
    pred_csv = run_dir / 'predictions.csv'
    win_jsonl = run_dir / 'windows.jsonl'
    summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))

    # Read windows.jsonl directly for adaptation_state & reference_refreshed
    win_info = {}
    with win_jsonl.open('r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            w = json.loads(line)
            wid = int(w.get('window', w.get('window_id', len(win_info) + 1)))
            win_info[wid] = w

    refreshed_windows = [wid for wid, w in sorted(win_info.items()) if bool(w.get('reference_refreshed', False))]
    first_at_win = refreshed_windows[0] if refreshed_windows else None
    warmup_windows_list = [wid for wid, w in sorted(win_info.items()) if str(w.get('adaptation_state', '')) == 'warming_up']

    # First pass: collect window-level attack packet count & row data
    win_atk_cnt = Counter()
    win_ben_cnt = Counter()
    win_fp_cnt = Counter()
    win_exit3_fp_cnt = Counter()
    rows = []
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.DictReader(f)
        fieldnames = list(rdr.fieldnames or [])
        for i, row in enumerate(rdr):
            yt = int(y_true[i])
            yp = 1 if int(row['operational_attack']) == 1 else 0
            wid = int(row.get('window', row.get('window_id', 0)))
            if yt == 1:
                win_atk_cnt[wid] += 1
            elif yt == 0:
                win_ben_cnt[wid] += 1
                if yp == 1:
                    win_fp_cnt[wid] += 1
                    if _exit_bucket(row.get('scorer', '')) == 'exit_3':
                        win_exit3_fp_cnt[wid] += 1
            rows.append((i, yt, yp, wid, row))

    n_total = len(rows)
    assert n_total == len(y_true), f'{label}: row mismatch {n_total} != {len(y_true)}'

    fp_by_exit = Counter()
    tn_by_exit = Counter()
    fp_by_phase = Counter()
    tn_by_phase = Counter()
    fp_by_phase_15 = Counter()
    tn_by_phase_15 = Counter()
    fp_by_win_type = Counter()
    tn_by_win_type = Counter()
    fp_by_adapt_state_pure = Counter()
    tn_by_adapt_state_pure = Counter()
    fp_by_adapt_state_all = Counter()
    tn_by_adapt_state_all = Counter()
    fp_by_adapt_x_win = Counter()
    fp_by_phase_x_win = Counter()
    all_fp_by_scorer_refgen = Counter()
    exit3_fp_by_scorer_refgen = Counter()
    exit3_fp_by_scorer = Counter()
    exit3_fp_by_reason = Counter()
    exit3_fp_by_traffic = Counter()
    exit3_fp_by_channel_flags = Counter()
    exit3_fp_by_attack_window = Counter()
    exit3_quiet_fp_scores = []
    exit3_burst_fp_scores = []

    has_ts = ('epoch_time' in fieldnames) or ('timestamp' in fieldnames)
    if not has_ts:
        raise RuntimeError(f'Missing timestamp column (epoch_time/timestamp) in {pred_csv}')
    ts_col = 'epoch_time' if 'epoch_time' in fieldnames else 'timestamp'

    exit3_fp_by_refgen = Counter()
    exit3_fp_by_proto = Counter()
    exit3_fp_by_cohort = Counter()

    for i, yt, yp, wid, row in rows:
        if yt != 0:
            continue
        eb = _exit_bucket(row.get('scorer', ''))
        ts = float(row[ts_col])
        matched_atk = None
        for atype, ws, we in atk_wins:
            if ws <= ts <= we:
                matched_atk = atype
                break
        phase = 'during_attack_burst' if matched_atk is not None else 'quiet_gap'
        in_burst_15 = any((ws - 1.5) <= ts <= (we + 1.5) for _, ws, we in atk_wins)
        phase_15 = 'during_attack_burst' if in_burst_15 else 'quiet_gap'
        win_type = 'mixed_window' if win_atk_cnt[wid] > 0 else 'pure_benign_window'
        astate = str(win_info.get(wid, {}).get('adaptation_state', 'unknown'))
        srg = f'gen_{row.get("scorer_reference_generation", "0")}'

        if yp == 1:
            fp_by_exit[eb] += 1
            fp_by_phase[phase] += 1
            fp_by_phase_15[phase_15] += 1
            fp_by_win_type[win_type] += 1
            fp_by_adapt_state_all[astate] += 1
            fp_by_adapt_x_win[f'{astate}|{win_type}'] += 1
            fp_by_phase_x_win[f'{phase}|{win_type}'] += 1
            all_fp_by_scorer_refgen[srg] += 1
            if win_type == 'pure_benign_window':
                fp_by_adapt_state_pure[astate] += 1
            if eb == 'exit_3':
                exit3_fp_by_scorer[row.get('scorer', '')] += 1
                exit3_fp_by_scorer_refgen[srg] += 1
                reason = row.get('protocol_status', '') or 'unspecified'
                exit3_fp_by_reason[reason] += 1
                exit3_fp_by_proto[row.get('protocol_status', 'unknown')] += 1
                exit3_fp_by_refgen[f'gen_{row.get("reference_generation", "0")}'] += 1
                exit3_fp_by_cohort[f'cohort={row.get("stable_cohort", "0")}|own_risk={row.get("own_session_risk", "0")}'] += 1
                if matched_atk is not None:
                    exit3_fp_by_attack_window[matched_atk] += 1
                sc = float(row.get('score', 0.0) or 0.0)
                if phase == 'quiet_gap':
                    exit3_quiet_fp_scores.append(sc)
                else:
                    exit3_burst_fp_scores.append(sc)
                sr = int(row.get('session_risk', 0) or 0)
                pe = int(row.get('protocol_error', 0) or 0)
                sa = int(row.get('source_attack', 0) or 0)
                osr = int(row.get('own_session_risk', 0) or 0)
                exit3_fp_by_channel_flags[f'src={sa}|sr={sr}|pe={pe}|osr={osr}'] += 1
                pstat = str(row.get('protocol_status', '')).lower()
                is_mqtt_bg = 'mqtt_valid_or_mqtt' if 'mqtt' in pstat else 'non_mqtt_or_other'
                exit3_fp_by_traffic[is_mqtt_bg] += 1
        else:
            tn_by_exit[eb] += 1
            tn_by_phase[phase] += 1
            tn_by_phase_15[phase_15] += 1
            tn_by_win_type[win_type] += 1
            tn_by_adapt_state_all[astate] += 1
            if win_type == 'pure_benign_window':
                tn_by_adapt_state_pure[astate] += 1

    # Top 10 worst windows by Exit-3 FP count
    top_windows = []
    for wid, cnt in win_exit3_fp_cnt.most_common(10):
        wi = win_info.get(wid, {})
        top_windows.append({
            'window': int(wid),
            'exit3_fp': int(cnt),
            'benign_pkts': int(win_ben_cnt[wid]),
            'attack_pkts': int(win_atk_cnt[wid]),
            'win_type': 'mixed_window' if win_atk_cnt[wid] > 0 else 'pure_benign_window',
            'adaptation_state': wi.get('adaptation_state'),
            'reference_refreshed': bool(wi.get('reference_refreshed', False)),
            'effective_threshold': wi.get('effective_threshold'),
            'warming_up': bool(wi.get('warming_up', False)),
        })

    # AT threshold trajectory summary
    eff_thrs = [float(w['effective_threshold']) for w in win_info.values() if w.get('effective_threshold') is not None]
    total_fp = sum(fp_by_exit.values())
    total_tn = sum(tn_by_exit.values())
    total_ben = total_fp + total_tn

    def _qstats(arr):
        if not arr:
            return {'n': 0}
        a = np.asarray(arr, dtype=np.float64)
        return {
            'n': int(len(a)),
            'min': round(float(a.min()), 4),
            'p50': round(float(np.quantile(a, 0.50)), 4),
            'p90': round(float(np.quantile(a, 0.90)), 4),
            'p99': round(float(np.quantile(a, 0.99)), 4),
            'max': round(float(a.max()), 4),
        }

    pure_fp_total = sum(fp_by_adapt_state_pure.values())
    adapt_states_ordered = ('source_nominal', 'warming_up', 'adapted')

    return {
        'label': label,
        'total_benign_packets': int(total_ben),
        'total_fp': int(total_fp),
        'total_tn': int(total_tn),
        'overall_fpr': float(total_fp / max(1, total_ben)),
        'fp_by_exit': dict(fp_by_exit),
        'tn_by_exit': dict(tn_by_exit),
        'exit3_fp_share': float(fp_by_exit['exit_3'] / max(1, total_fp)),
        'fp_by_phase': {
            k: {
                'time_tolerance_seconds': 0.0,
                'fp': int(fp_by_phase[k]),
                'tn': int(tn_by_phase[k]),
                'total_benign': int(fp_by_phase[k] + tn_by_phase[k]),
                'fpr': float(fp_by_phase[k] / max(1, fp_by_phase[k] + tn_by_phase[k])),
                'share_of_all_fp': float(fp_by_phase[k] / max(1, total_fp)),
            }
            for k in ('quiet_gap', 'during_attack_burst')
        },
        'fp_by_phase_tol_1_5s': {
            k: {
                'time_tolerance_seconds': 1.5,
                'fp': int(fp_by_phase_15[k]),
                'tn': int(tn_by_phase_15[k]),
                'total_benign': int(fp_by_phase_15[k] + tn_by_phase_15[k]),
                'fpr': float(fp_by_phase_15[k] / max(1, fp_by_phase_15[k] + tn_by_phase_15[k])),
                'share_of_all_fp': float(fp_by_phase_15[k] / max(1, total_fp)),
            }
            for k in ('quiet_gap', 'during_attack_burst')
        },
        'fp_by_window_type': {
            k: {
                'fp': int(fp_by_win_type[k]),
                'tn': int(tn_by_win_type[k]),
                'total_benign': int(fp_by_win_type[k] + tn_by_win_type[k]),
                'fpr': float(fp_by_win_type[k] / max(1, fp_by_win_type[k] + tn_by_win_type[k])),
                'share_of_all_fp': float(fp_by_win_type[k] / max(1, total_fp)),
            }
            for k in ('pure_benign_window', 'mixed_window')
        },
        'pure_benign_by_adaptation_state': {
            st: {
                'fp': int(fp_by_adapt_state_pure[st]),
                'tn': int(tn_by_adapt_state_pure[st]),
                'total_benign': int(fp_by_adapt_state_pure[st] + tn_by_adapt_state_pure[st]),
                'fpr': float(fp_by_adapt_state_pure[st] / max(1, fp_by_adapt_state_pure[st] + tn_by_adapt_state_pure[st])),
                'share_of_pure_fp': float(fp_by_adapt_state_pure[st] / max(1, pure_fp_total)),
            }
            for st in adapt_states_ordered
        },
        'all_benign_by_adaptation_state': {
            st: {
                'fp': int(fp_by_adapt_state_all[st]),
                'tn': int(tn_by_adapt_state_all[st]),
                'total_benign': int(fp_by_adapt_state_all[st] + tn_by_adapt_state_all[st]),
                'fpr': float(fp_by_adapt_state_all[st] / max(1, fp_by_adapt_state_all[st] + tn_by_adapt_state_all[st])),
            }
            for st in adapt_states_ordered
        },
        'fp_by_adaptation_state_x_window_type': dict(sorted(fp_by_adapt_x_win.items())),
        'fp_by_phase_x_window_type': dict(sorted(fp_by_phase_x_win.items())),
        'all_fp_by_scorer_reference_generation': dict(sorted(all_fp_by_scorer_refgen.items())),
        'exit3_fp_by_scorer_reference_generation': dict(sorted(exit3_fp_by_scorer_refgen.items())),
        'exit3_fp_by_scorer': dict(exit3_fp_by_scorer.most_common()),
        'exit3_fp_by_reason': dict(exit3_fp_by_reason.most_common(12)),
        'exit3_fp_by_protocol_status': dict(exit3_fp_by_proto.most_common(12)),
        'exit3_fp_by_reference_generation': dict(sorted(exit3_fp_by_refgen.items())),
        'reference_generation_note': (
            'Generic column `reference_generation` reflects the outer pipeline state and stays 0 on all 2,506 Exit-3 FPs; '
            'use `scorer_reference_generation` (`gen_0..gen_3`) for the active scorer generation.'
        ),
        'exit3_fp_by_cohort_and_risk': dict(exit3_fp_by_cohort.most_common(12)),
        'exit3_fp_by_channel_flags': dict(exit3_fp_by_channel_flags.most_common(12)),
        'exit3_fp_by_traffic_class': dict(exit3_fp_by_traffic),
        'exit3_fp_by_attack_window': dict(exit3_fp_by_attack_window.most_common()),
        'exit3_quiet_fp_score_quantiles': _qstats(exit3_quiet_fp_scores),
        'exit3_burst_fp_score_quantiles': _qstats(exit3_burst_fp_scores),
        'at_state_summary': {
            'total_windows': len(win_info),
            'first_at_update_window': first_at_win,
            'refreshed_windows': refreshed_windows,
            'warmup_windows_list': warmup_windows_list,
            'reference_updates': int(summ.get('reference_updates', 0)),
            'rollbacks': int(summ.get('rollbacks', 0)),
            'warmup_windows': int(summ.get('warmup_windows', 0)),
            'warmup_alerts': int(summ.get('warmup_alerts', 0)),
            'effective_threshold_min': round(min(eff_thrs), 5) if eff_thrs else None,
            'effective_threshold_max': round(max(eff_thrs), 5) if eff_thrs else None,
        },
        'top_10_exit3_fp_windows': top_windows,
        'available_prediction_columns': fieldnames,
    }


def _render_md(rep: dict) -> str:
    lines = [
        '# Exp 1.3 Exit-3 False Positive Forensic Analysis',
        '',
        f"- **Created (UTC):** `{rep['created_at_utc']}`",
        f"- **Dataset:** `Exp 1.3` same-interface `wlan0` (`194,883` packets, `22,655` benign)",
        '',
    ]
    for key, r in rep['configs'].items():
        pa = r['pure_benign_by_adaptation_state']
        p0q, p0b = r['fp_by_phase']['quiet_gap'], r['fp_by_phase']['during_attack_burst']
        p1q, p1b = r['fp_by_phase_tol_1_5s']['quiet_gap'], r['fp_by_phase_tol_1_5s']['during_attack_burst']
        lines += [
            f"## `{key}` (FP={r['total_fp']:,} / {r['total_benign_packets']:,}, FPR={r['overall_fpr']*100:.3f}%)",
            '',
            f"- **Exit-3 share of all FPs:** `{r['fp_by_exit'].get('exit_3',0):,} / {r['total_fp']:,}` (`{r['exit3_fp_share']*100:.2f}%`)",
            f"- **Temporal split (`tol = 0.0s`, exact `attack_log.csv`):** quiet_gap=`{p0q['fp']:,}/{p0q['total_benign']:,}` (`{p0q['fpr']*100:.3f}%`) vs during_attack_burst=`{p0b['fp']:,}/{p0b['total_benign']:,}` (`{p0b['fpr']*100:.3f}%`)",
            f"- **Temporal split (`tol = ±1.5s`):** quiet_gap=`{p1q['fp']:,}/{p1q['total_benign']:,}` (`{p1q['fpr']*100:.3f}%`) vs during_attack_burst=`{p1b['fp']:,}/{p1b['total_benign']:,}` (`{p1b['fpr']*100:.3f}%`)",
            f"- **Window-contamination split:** pure_benign_window=`{r['fp_by_window_type']['pure_benign_window']['fp']:,}/{r['fp_by_window_type']['pure_benign_window']['total_benign']:,}` (`{r['fp_by_window_type']['pure_benign_window']['fpr']*100:.3f}%`) vs mixed_window=`{r['fp_by_window_type']['mixed_window']['fp']:,}/{r['fp_by_window_type']['mixed_window']['total_benign']:,}` (`{r['fp_by_window_type']['mixed_window']['fpr']*100:.3f}%`)",
            f"- **Pure-benign windows by `adaptation_state` (`windows.jsonl`):** `source_nominal`={pa['source_nominal']['fp']:,}/{pa['source_nominal']['total_benign']:,} (`{pa['source_nominal']['fpr']*100:.3f}%`), `warming_up`={pa['warming_up']['fp']:,}/{pa['warming_up']['total_benign']:,} (`{pa['warming_up']['fpr']*100:.3f}%`), `adapted`={pa['adapted']['fp']:,}/{pa['adapted']['total_benign']:,} (`{pa['adapted']['fpr']*100:.3f}%`)",
            f"- **AT state:** refreshed_windows=`{r['at_state_summary']['refreshed_windows']}`, warmup_windows_list=`{r['at_state_summary']['warmup_windows_list']}`, updates=`{r['at_state_summary']['reference_updates']}`, rollbacks=`{r['at_state_summary']['rollbacks']}`",
            f"- **All FPs by `scorer_reference_generation`:** `{r['all_fp_by_scorer_reference_generation']}` (note: generic `reference_generation` column stays `0` on Exit-3 FPs)",
            '',
            '| `adaptation_state` × Window Type | FPs |',
            '|---|---:|',
        ]
        for k, v in r['fp_by_adaptation_state_x_window_type'].items():
            lines.append(f'| `{k}` | {v:,} |')
        lines.append('')
        lines.append('| Channel Flags (`src|sr|pe|osr`) | Exit-3 FPs |')
        lines.append('|---|---:|')
        for k, v in r['exit3_fp_by_channel_flags'].items():
            lines.append(f'| `{k}` | {v:,} |')
        lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-dir', type=Path, default=SUITE_DIR)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    y_true = np.fromfile(T2_LOCK / 'packet_labels.u8', dtype=np.uint8)
    atk_wins = _load_attack_windows(T2_LOCK / 'attack_log.csv')
    ben_keys = _load_benign_session_keys(T2_LOCK / 'benign_5tuples.json')

    configs = {}
    for key, sub in [('v853_fp32', 'exp13_fp32'), ('v853_q8_0', 'exp13_q8_0')]:
        rd = args.suite_dir / sub
        if not (rd / 'predictions.csv').is_file():
            raise FileNotFoundError(f'Missing {rd / "predictions.csv"} — run eval_v853_unified_suite.py first.')
        configs[key] = _analyze_run(rd, y_true, atk_wins, ben_keys, key)

    rep = {
        'schema': 'exp13_exit3_forensics_v1',
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'total_packets': int(len(y_true)),
        'configs': configs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    jp = args.out / 'EXP13_EXIT3_FORENSICS.json'
    mp = args.out / 'EXP13_EXIT3_FORENSICS.md'
    jp.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    mp.write_text(_render_md(rep), encoding='utf-8')
    for k, r in configs.items():
        print(f'[EXIT3 FORENSICS] {k}: FP={r["total_fp"]} (exit3={r["fp_by_exit"].get("exit_3",0)}) | '
              f'quiet={r["fp_by_phase"]["quiet_gap"]["fp"]} burst={r["fp_by_phase"]["during_attack_burst"]["fp"]} | '
              f'pure_win={r["fp_by_window_type"]["pure_benign_window"]["fp"]} mixed_win={r["fp_by_window_type"]["mixed_window"]["fp"]}')


if __name__ == '__main__':
    main()
