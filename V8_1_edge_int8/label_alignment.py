# -*- coding: utf-8 -*-
"""Shared Torch-free multi-PCAP label alignment helper for PC and Raspberry Pi evaluators.

Rules enforced (no silent prefix fallback):
  1. Original per-file packet counts (`file_packets`) follow the exact input order of the
     locked ground-truth arrays (`y_true`, `pkt_tids`). Offsets are NEVER computed from
     limited/truncated packet counts.
  2. For every emitted prediction row, `(fi, loc)` comes from `input_file_index` and
     `packet_index_in_file`. Global index is `offsets[fi] + loc`.
  3. Strict bounds checked BEFORE indexing:
       - `0 <= fi < len(file_packets)`
       - `0 <= loc < file_packets[fi]` (rejects `loc` overflowing into the next file even
         when `offsets[fi] + loc < len(y_true)`!)
       - When `limit_per_file > 0`: `loc < min(limit_per_file, file_packets[fi])`
  4. Rejects duplicate `(fi, loc)` pairs, missing rows, and per-file row counts that do
     not match `file_packets[fi]` (or `min(limit_per_file, file_packets[fi])`).
  5. Aligns BOTH `y_true` and `pkt_tids` with the exact same `global_indices` BEFORE
     filtering label `255`.
"""
import csv
from pathlib import Path
from typing import Callable, Optional, Sequence
import numpy as np


def extract_lock_file_packets(
    lock: dict,
    expected_total: Optional[int] = None,
    name: str = '',
) -> list[int]:
    """Extract original per-file packet counts from a LOCK.json dict strictly."""
    tag = f' ({name})' if name else ''
    if not isinstance(lock, dict):
        raise ValueError(f'LOCK metadata must be a dict{tag}')
    entries = lock.get('inputs_pcaps')
    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError(f'Missing or empty inputs_pcaps in LOCK metadata{tag}')
    counts: list[int] = []
    for idx, ent in enumerate(entries):
        if not isinstance(ent, dict) or 'packets' not in ent or ent['packets'] is None:
            raise ValueError(f'Missing packet count for inputs_pcaps[{idx}]{tag}')
        raw = ent['packets']
        if isinstance(raw, bool):
            raise ValueError(f'Invalid boolean packet count for inputs_pcaps[{idx}]{tag}')
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Non-integer packet count for inputs_pcaps[{idx}]{tag}: {raw!r}') from exc
        if str(raw).strip() != str(val) and not isinstance(raw, int):
            raise ValueError(f'Non-integer packet count for inputs_pcaps[{idx}]{tag}: {raw!r}')
        if val < 0:
            raise ValueError(f'Negative packet count for inputs_pcaps[{idx}]{tag}: {val}')
        counts.append(val)
    if expected_total is not None and int(sum(counts)) != int(expected_total):
        raise ValueError(
            f'sum(file_packets) mismatch{tag}: {sum(counts)} != {expected_total}'
        )
    return counts


def validate_file_packets(
    file_packets: Optional[Sequence[int]],
    y_true_len: int,
    num_pcaps: Optional[int] = None,
    name: str = '',
) -> list[int]:
    """Validate original per-file packet counts without silent fallback."""
    tag = f' ({name})' if name else ''
    if file_packets is None:
        if num_pcaps is not None and int(num_pcaps) == 1:
            return [int(y_true_len)]
        raise ValueError(
            f'Missing file_packets metadata for multi-file label alignment{tag} '
            f'(silent prefix slicing is forbidden)'
        )
    if len(file_packets) == 0:
        raise ValueError(f'file_packets must be non-empty{tag}')
    counts: list[int] = []
    for i, x in enumerate(file_packets):
        if isinstance(x, bool):
            raise ValueError(f'Invalid boolean file_packets[{i}]{tag}')
        xi = int(x)
        if xi < 0:
            raise ValueError(f'Negative file_packets[{i}]{tag}: {xi}')
        counts.append(xi)
    if num_pcaps is not None and len(counts) != int(num_pcaps):
        raise ValueError(f'file_packets length mismatch{tag}: {len(counts)} != {num_pcaps}')
    if int(sum(counts)) != int(y_true_len):
        raise ValueError(f'sum(file_packets) mismatch{tag}: {sum(counts)} != {y_true_len}')
    return counts


def align_predictions_to_labels(
    file_indices: Sequence[int],
    local_indices: Sequence[int],
    y_true: np.ndarray,
    file_packets: Optional[Sequence[int]],
    pkt_tids: Optional[np.ndarray] = None,
    limit_per_file: int = 0,
    num_pcaps: Optional[int] = None,
    name: str = '',
) -> dict:
    """Strictly align emitted `(fi, loc)` prediction rows to locked `y_true` and `pkt_tids`."""
    tag = f' ({name})' if name else ''
    lim = int(limit_per_file)
    if lim < 0:
        raise ValueError(f'limit_per_file must be non-negative{tag}: {lim}')

    y_arr = np.asarray(y_true, dtype=np.uint8)
    if y_arr.ndim != 1:
        raise ValueError(f'y_true must be 1-D{tag}, got shape {y_arr.shape}')
    tid_arr = None
    if pkt_tids is not None:
        tid_arr = np.asarray(pkt_tids, dtype=np.uint8)
        if tid_arr.ndim != 1 or len(tid_arr) != len(y_arr):
            raise ValueError(
                f'pkt_tids length/shape mismatch{tag}: {tid_arr.shape} vs y_true ({len(y_arr)},)'
            )

    counts = validate_file_packets(file_packets, len(y_arr), num_pcaps=num_pcaps, name=name)
    n_files = len(counts)
    counts_arr = np.asarray(counts, dtype=np.int64)
    offsets = np.cumsum([0] + counts[:-1], dtype=np.int64) if n_files > 1 else np.zeros(1, dtype=np.int64)

    fi_arr = np.asarray(file_indices, dtype=np.int64)
    loc_arr = np.asarray(local_indices, dtype=np.int64)
    if fi_arr.ndim != 1 or loc_arr.ndim != 1 or len(fi_arr) != len(loc_arr):
        raise ValueError(f'file_indices and local_indices must be equal-length 1-D sequences{tag}')

    n_em = int(len(fi_arr))
    if n_em > 0:
        if int(fi_arr.min()) < 0 or int(fi_arr.max()) >= n_files:
            bad_pos = int(np.nonzero((fi_arr < 0) | (fi_arr >= n_files))[0][0])
            raise ValueError(
                f'Out-of-bounds input_file_index{tag}: fi={int(fi_arr[bad_pos])} '
                f'at row {bad_pos} for {n_files} files'
            )
        if int(loc_arr.min()) < 0:
            bad_pos = int(np.nonzero(loc_arr < 0)[0][0])
            raise ValueError(
                f'Negative packet_index_in_file{tag}: loc={int(loc_arr[bad_pos])} at row {bad_pos}'
            )
        file_caps = counts_arr[fi_arr]
        overflow = loc_arr >= file_caps
        if bool(np.any(overflow)):
            bad_pos = int(np.nonzero(overflow)[0][0])
            fi_b = int(fi_arr[bad_pos])
            loc_b = int(loc_arr[bad_pos])
            raise ValueError(
                f'packet_index_in_file overflows original file boundary{tag}: '
                f'fi={fi_b}, loc={loc_b} >= file_packets[{fi_b}]={int(counts_arr[fi_b])} '
                f'at row {bad_pos}'
            )
        if lim > 0:
            lim_caps = np.minimum(counts_arr[fi_arr], lim)
            over_lim = loc_arr >= lim_caps
            if bool(np.any(over_lim)):
                bad_pos = int(np.nonzero(over_lim)[0][0])
                fi_b = int(fi_arr[bad_pos])
                loc_b = int(loc_arr[bad_pos])
                raise ValueError(
                    f'packet_index_in_file exceeds limit_per_file{tag}: '
                    f'fi={fi_b}, loc={loc_b} >= limit={int(lim_caps[bad_pos])} at row {bad_pos}'
                )

    global_indices = offsets[fi_arr] + loc_arr if n_em > 0 else np.empty(0, dtype=np.int64)
    if n_em > 0 and (int(global_indices.min()) < 0 or int(global_indices.max()) >= len(y_arr)):
        raise ValueError(f'Computed global_indices out of bounds{tag}')

    # Because 0 <= loc < file_packets[fi], global_indices is a bijection onto (fi, loc).
    if len(np.unique(global_indices)) != n_em:
        raise ValueError(f'Duplicate (input_file_index, packet_index_in_file) pair detected{tag}')

    expected_per_file = [min(lim, c) if lim > 0 else c for c in counts]
    actual_per_file = (
        np.bincount(fi_arr, minlength=n_files).tolist()
        if n_em > 0
        else [0] * n_files
    )
    if actual_per_file != expected_per_file:
        raise ValueError(
            f'Per-file emitted row count mismatch{tag}: '
            f'actual={actual_per_file} != expected={expected_per_file}'
        )

    aligned_y = y_arr[global_indices]
    aligned_tid = tid_arr[global_indices] if tid_arr is not None else None
    valid_mask = aligned_y != 255
    return {
        'global_indices': global_indices,
        'y_true': aligned_y,
        'pkt_tids': aligned_tid,
        'valid_mask': valid_mask,
        'file_packets': counts,
        'expected_per_file': expected_per_file,
        'actual_per_file': actual_per_file,
    }


def read_and_align_predictions_csv(
    pred_csv: Path,
    y_true: np.ndarray,
    file_packets: Optional[Sequence[int]],
    pkt_tids: Optional[np.ndarray] = None,
    limit_per_file: int = 0,
    num_pcaps: Optional[int] = None,
    name: str = '',
    exit_bucket_fn: Optional[Callable[[str], int]] = None,
) -> dict:
    """Read `predictions.csv` and strictly align predictions, scorers, labels, and attack type IDs."""
    tag = f' ({name})' if name else ''
    req_cols = ('operational_attack', 'scorer', 'input_file_index', 'packet_index_in_file')
    preds: list[int] = []
    scorers: list[str] = []
    exits: list[int] = []
    file_indices: list[int] = []
    local_indices: list[int] = []
    with Path(pred_csv).open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr, None)
        if hdr is None:
            raise ValueError(f'Empty predictions CSV{tag}: {pred_csv}')
        missing = [c for c in req_cols if c not in hdr]
        if missing:
            raise ValueError(f'Missing required columns {missing} in predictions CSV{tag}: {pred_csv}')
        i_atk = hdr.index('operational_attack')
        i_sc = hdr.index('scorer')
        i_fi = hdr.index('input_file_index')
        i_loc = hdr.index('packet_index_in_file')
        for row in rdr:
            preds.append(1 if int(row[i_atk]) == 1 else 0)
            sc = row[i_sc]
            scorers.append(sc)
            if exit_bucket_fn is not None:
                exits.append(int(exit_bucket_fn(sc)))
            file_indices.append(int(row[i_fi]))
            local_indices.append(int(row[i_loc]))

    aligned = align_predictions_to_labels(
        file_indices=file_indices,
        local_indices=local_indices,
        y_true=y_true,
        file_packets=file_packets,
        pkt_tids=pkt_tids,
        limit_per_file=limit_per_file,
        num_pcaps=num_pcaps,
        name=name,
    )
    aligned['y_pred'] = np.asarray(preds, dtype=np.uint8)
    aligned['scorers'] = scorers
    if exit_bucket_fn is not None:
        aligned['exits'] = np.asarray(exits, dtype=np.uint8)
    return aligned
