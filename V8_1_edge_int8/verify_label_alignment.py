# -*- coding: utf-8 -*-
"""Reusable regression verifier for shared multi-PCAP label alignment (`label_alignment.py`).

Uses an independent Python per-file tuple oracle (`per_file_oracle[fi][loc]`) so verification
does NOT share offset arithmetic with `align_predictions_to_labels`.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from label_alignment import (
    align_predictions_to_labels,
    extract_lock_file_packets,
    read_and_align_predictions_csv,
)


def _make_dataset(file_lengths: list[int], special_255=(), seed: int = 42):
    rng = np.random.default_rng(seed)
    per_file_oracle: list[list[tuple[int, int]]] = []
    y_parts, t_parts = [], []
    for fi, n in enumerate(file_lengths):
        # Distinct labels/tids per file so cross-file bleed is immediately detected.
        y = np.asarray((rng.integers(0, 2, size=n)).astype(np.uint8))
        t = np.where(y == 1, np.uint8(fi + 1), np.uint8(0))
        per_file_oracle.append([(int(y[j]), int(t[j])) for j in range(n)])
        y_parts.append(y)
        t_parts.append(t)
    for fi, loc in special_255:
        per_file_oracle[fi][loc] = (255, 99)
        y_parts[fi][loc] = np.uint8(255)
        t_parts[fi][loc] = np.uint8(99)
    y_all = np.concatenate(y_parts) if y_parts else np.empty(0, dtype=np.uint8)
    t_all = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.uint8)
    return y_all, t_all, per_file_oracle


def _write_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    checks = []

    def record(name: str, ok: bool, detail: str = ''):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})
        status = 'PASS' if ok else 'FAIL'
        print(f'[{status}] {name}' + (f' — {detail}' if detail else ''), flush=True)

    def expect_value_error(name: str, fn, needle: str = ''):
        try:
            fn()
        except ValueError as exc:
            msg = str(exc)
            ok = (not needle) or (needle.lower() in msg.lower())
            record(name, ok, f'ValueError: {msg}')
        except Exception as exc:
            record(name, False, f'Unexpected {type(exc).__name__}: {exc}')
        else:
            record(name, False, 'Expected ValueError but call succeeded')

    # --- Positive cases (checked against independent per_file_oracle[fi][loc]) ---
    # 1. Single file full & limited
    y1, t1, orc1 = _make_dataset([17], special_255=[(0, 3), (0, 16)], seed=1)
    for lim in (0, 5):
        n = 17 if lim == 0 else 5
        fis = [0] * n
        locs = list(range(n))
        res = align_predictions_to_labels(fis, locs, y1, [17], pkt_tids=t1, limit_per_file=lim, name='single')
        exp_y = [orc1[fi][loc][0] for fi, loc in zip(fis, locs)]
        exp_t = [orc1[fi][loc][1] for fi, loc in zip(fis, locs)]
        exp_v = [v != 255 for v in exp_y]
        record(
            f'positive_single_file_lim_{lim}',
            res['y_true'].tolist() == exp_y
            and res['pkt_tids'].tolist() == exp_t
            and res['valid_mask'].tolist() == exp_v,
            f'n={n}',
        )

    # 2. Unequal multi-file (includes file shorter than limit=4 and length-0 file) + label 255
    lens = [10, 0, 1, 3, 12]
    y2, t2, orc2 = _make_dataset(lens, special_255=[(0, 2), (2, 0), (3, 1), (4, 3)], seed=2)
    for lim in (0, 4):
        pairs = [(fi, loc) for fi, n in enumerate(lens) for loc in range(min(lim, n) if lim > 0 else n)]
        fis = [p[0] for p in pairs]
        locs = [p[1] for p in pairs]
        res = align_predictions_to_labels(fis, locs, y2, lens, pkt_tids=t2, limit_per_file=lim, num_pcaps=len(lens), name='unequal')
        exp_y = [orc2[fi][loc][0] for fi, loc in pairs]
        exp_t = [orc2[fi][loc][1] for fi, loc in pairs]
        exp_v = [v != 255 for v in exp_y]
        record(
            f'positive_unequal_multifile_lim_{lim}',
            res['y_true'].tolist() == exp_y
            and res['pkt_tids'].tolist() == exp_t
            and res['valid_mask'].tolist() == exp_v,
            f'n={len(pairs)} expected_per_file={res["expected_per_file"]}',
        )

    # 3. Shuffled row order with label 255 & pkt_tids aligned BEFORE filtering 255
    pairs_lim = [(fi, loc) for fi, n in enumerate(lens) for loc in range(min(4, n))]
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(pairs_lim)).tolist()
    shuf = [pairs_lim[i] for i in perm]
    csv_shuf = out / 'shuffled.csv'
    rows = [[1 if orc2[fi][loc][0] == 1 else 0, 'full', fi, loc] for fi, loc in shuf]
    _write_csv(csv_shuf, ['operational_attack', 'scorer', 'input_file_index', 'packet_index_in_file'], rows)
    res_s = read_and_align_predictions_csv(
        csv_shuf, y2, lens, pkt_tids=t2, limit_per_file=4, num_pcaps=len(lens), name='shuffled',
        exit_bucket_fn=lambda sc: 2,
    )
    exp_y = [orc2[fi][loc][0] for fi, loc in shuf]
    exp_t = [orc2[fi][loc][1] for fi, loc in shuf]
    exp_v = [v != 255 for v in exp_y]
    # Verify per-attack recall matches oracle on valid non-255 attack rows.
    oracle_attack_by_tid = {}
    for (fi, loc), pred in zip(shuf, res_s['y_pred'].tolist()):
        yl, tl = orc2[fi][loc]
        if yl == 1:
            oracle_attack_by_tid.setdefault(tl, []).append(pred)
    got_attack_by_tid = {}
    for yl, tl, pred, vm in zip(res_s['y_true'].tolist(), res_s['pkt_tids'].tolist(), res_s['y_pred'].tolist(), res_s['valid_mask'].tolist()):
        if vm and yl == 1:
            got_attack_by_tid.setdefault(tl, []).append(pred)
    record(
        'positive_shuffled_csv_with_255_and_tids',
        res_s['y_true'].tolist() == exp_y
        and res_s['pkt_tids'].tolist() == exp_t
        and res_s['valid_mask'].tolist() == exp_v
        and oracle_attack_by_tid == got_attack_by_tid
        and int(np.sum(~res_s['valid_mask'])) == 4,
        f'rows={len(shuf)} ignored_255={int(np.sum(~res_s["valid_mask"]))}',
    )

    # 4. extract_lock_file_packets positive
    lock_ok = {'inputs_pcaps': [{'packets': 10}, {'packets': 0}, {'packets': 1}, {'packets': 3}, {'packets': 12}]}
    record(
        'positive_extract_lock_file_packets',
        extract_lock_file_packets(lock_ok, expected_total=26, name='ok') == lens,
        str(lens),
    )

    # --- Negative cases (MUST raise ValueError for the right reason) ---
    expect_value_error(
        'negative_missing_file_packets_multifile',
        lambda: align_predictions_to_labels([0, 1], [0, 0], np.zeros(2, dtype=np.uint8), None, num_pcaps=2),
        'missing file_packets',
    )
    expect_value_error(
        'negative_lock_missing_inputs_pcaps',
        lambda: extract_lock_file_packets({}, expected_total=5),
        'inputs_pcaps',
    )
    expect_value_error(
        'negative_lock_missing_packets_field',
        lambda: extract_lock_file_packets({'inputs_pcaps': [{'name': 'a.pcap'}]}),
        'missing packet count',
    )
    expect_value_error(
        'negative_sum_file_packets_mismatch',
        lambda: align_predictions_to_labels([0], [0], np.zeros(5, dtype=np.uint8), [2, 2]),
        'sum(file_packets)',
    )
    expect_value_error(
        'negative_pkt_tids_length_mismatch',
        lambda: align_predictions_to_labels([0, 1], [0, 0], np.zeros(2, dtype=np.uint8), [1, 1], pkt_tids=np.zeros(1, dtype=np.uint8)),
        'pkt_tids',
    )
    expect_value_error(
        'negative_fi_out_of_bounds_high',
        lambda: align_predictions_to_labels([0, 2], [0, 0], np.zeros(2, dtype=np.uint8), [1, 1]),
        'input_file_index',
    )
    expect_value_error(
        'negative_fi_negative',
        lambda: align_predictions_to_labels([-1, 0], [0, 0], np.zeros(2, dtype=np.uint8), [1, 1]),
        'input_file_index',
    )
    expect_value_error(
        'negative_loc_negative',
        lambda: align_predictions_to_labels([0, 1], [-1, 0], np.zeros(2, dtype=np.uint8), [1, 1]),
        'negative packet_index_in_file',
    )
    # CRITICAL: loc=3 on file 0 (len=3) gives offset[0]+3 = 3 < len(y_true)=6, overflowing into file 1!
    expect_value_error(
        'negative_loc_overflow_into_next_file',
        lambda: align_predictions_to_labels([0, 0, 0, 0, 1, 1], [0, 1, 2, 3, 0, 1], np.zeros(6, dtype=np.uint8), [3, 3]),
        'overflows original file boundary',
    )
    expect_value_error(
        'negative_loc_exceeds_limit_per_file',
        lambda: align_predictions_to_labels([0, 0, 1, 1], [0, 2, 0, 1], np.zeros(10, dtype=np.uint8), [5, 5], limit_per_file=2),
        'exceeds limit_per_file',
    )
    expect_value_error(
        'negative_duplicate_fi_loc',
        lambda: align_predictions_to_labels([0, 0, 1, 1], [0, 0, 0, 1], np.zeros(4, dtype=np.uint8), [2, 2]),
        'duplicate',
    )
    expect_value_error(
        'negative_missing_row_per_file',
        lambda: align_predictions_to_labels([0, 1], [0, 0], np.zeros(4, dtype=np.uint8), [2, 2]),
        'row count mismatch',
    )
    csv_bad = out / 'missing_col.csv'
    _write_csv(csv_bad, ['operational_attack', 'scorer', 'input_file_index'], [[0, 'full', 0]])
    expect_value_error(
        'negative_missing_csv_column',
        lambda: read_and_align_predictions_csv(csv_bad, np.zeros(1, dtype=np.uint8), [1]),
        'missing required columns',
    )

    n_pass = sum(1 for c in checks if c['passed'])
    n_fail = len(checks) - n_pass
    rep = {
        'schema': 'label_alignment_verify_v1',
        'total_checks': len(checks),
        'passed': n_pass,
        'failed': n_fail,
        'checks': checks,
    }
    (out / 'LABEL_ALIGNMENT_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    if n_fail:
        print(f'[FAIL] verify_label_alignment.py: {n_fail}/{len(checks)} FAILED', flush=True)
        return 1
    print(f'[PASS] verify_label_alignment.py: {n_pass}/{len(checks)} checks PASSED', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
