# -*- coding: utf-8 -*-
"""Shared constants, repo-relative paths, runtime loader, math/metric helpers for Dual V5.3.1 handoff."""
import datetime
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SINGLE_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_CBWR": "COMPATIBLE",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def enforce_single_thread_env() -> None:
    for k, v in SINGLE_THREAD_ENV.items():
        os.environ[k] = v


enforce_single_thread_env()

import numpy as np
import onnxruntime as ort

RESEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = RESEARCH_DIR.parent.parent
DUAL_V531_DIR = REPO_ROOT / "dual_v531"
DATASETS_DIR = REPO_ROOT / "datasets"
T2_DIR = REPO_ROOT / "T2_mqtt_testbed"

EXPECTED_MANIFEST_SHA256 = "826257adf768af1ef5bfc0193c72662a20778e1019c320e9d02a1bb5b6f5ba84"
EXPECTED_PREDECESSOR_V53_SEAL_SHA256 = "bc6e66f19bf28c2548fe3016fbebdd03ef997cab7a7ddfa4b767dba7de921839"

# Canonical 10 external full Edge-IIoTset benign PCAPs required to reproduce exact shipped weights
EDGE_FULL_CAPTURE_SPECS: Tuple[dict, ...] = (
    {"file_index": 0, "name": "Distance.pcap", "sha256": "6b16348f1139dcb83c12e6855e7202f7ae5b77bbca8eed467ab0b6aa3ab78922"},
    {"file_index": 1, "name": "Flame_Sensor.pcap", "sha256": "57bf51ae5cd8848c688affee6b71f4b10a6bae4fa297aa18e57cf3ba85cdc2db"},
    {"file_index": 2, "name": "Heart_Rate.pcap", "sha256": "45af68c5dc56f1e135102069ee6d86a62e5d2b14dd23cac0bee39dcc40e832fb"},
    {"file_index": 3, "name": "IR_Receiver.pcap", "sha256": "bcaa33d74dc03e34b7d6ed3f427cc69c6457f2c0ad52b4deab2861526209ec84"},
    {"file_index": 4, "name": "Modbus.pcap", "sha256": "1e9d186b5846402cd52e6048a39423f104cb19d68de501ad0a0ac8dbb2cc63c9"},
    {"file_index": 5, "name": "phValue.pcap", "sha256": "7676af0ae72776ae54fb128adcb55959bbe95729d10313e30b74d96f8c9010f6"},
    {"file_index": 6, "name": "Soil_Moisture.pcap", "sha256": "7d8d1304aa403e0b937eb475e637d8466101999c93c0052164a056f3abef00d1"},
    {"file_index": 7, "name": "Sound_Sensor.pcap", "sha256": "8e33158f8fa935e48852ba4a1a5c760588aacecbf1427cf7a3b6ec90b0ebc276"},
    {"file_index": 8, "name": "Temperature_and_Humidity.pcap", "sha256": "2b37027b1575f1d5bba7ab6cf87503df303ea2c9ab07a69b20f8d0f28696da6f"},
    {"file_index": 9, "name": "Water_Level.pcap", "sha256": "1b76b1881bde98a15d311da6f9be2ac2fdeeee97d60e99e044e097afae6c2b4e"},
)

# Canonical 10 repo-bundled benign Edge slices (5,000 pkts each, 0% overlap with eval_4ds/edge)
EDGE_BUNDLED_CAPTURE_FILES: Tuple[dict, ...] = (
    {"file_index": 0, "name": "edge_distance.pcap"},
    {"file_index": 1, "name": "edge_flame.pcap"},
    {"file_index": 2, "name": "edge_heart.pcap"},
    {"file_index": 3, "name": "edge_ir.pcap"},
    {"file_index": 4, "name": "edge_modbus.pcap"},
    {"file_index": 5, "name": "edge_ph.pcap"},
    {"file_index": 6, "name": "edge_soil.pcap"},
    {"file_index": 7, "name": "edge_sound.pcap"},
    {"file_index": 8, "name": "edge_temp.pcap"},
    {"file_index": 9, "name": "edge_water.pcap"},
)

# Disjoint Edge-only packet index slices:
#   - 'full' matches exact V4.3 / V4.5a / V5.0.1 / V5.2.1 protocol on external full captures (>=124k pkts/file).
#   - 'bundled' uses all 5,000 pkts/file of datasets/train_benign_edge (0% overlap with eval_4ds/edge).
#   - 'smoke' uses fast deterministic subsets of datasets/train_benign_edge for quick verification.
SLICE_PRESETS: Dict[str, Dict[str, Optional[Tuple[int, int]]]] = {
    "full": {
        "eval_excluded": (0, 10000),
        "train": (10000, 34000),
        "dev": (34000, 38000),
        "h6": (70000, 72000),
        "n0": (76000, 96000),
        "n2": (112000, 124000),
    },
    "bundled": {
        "eval_excluded": None,
        "train": (0, 1600),
        "dev": (1600, 2100),
        "h6": (2100, 2900),
        "n0": (2900, 4100),
        "n2": (4100, 5000),
    },
    "smoke": {
        "eval_excluded": None,
        "train": (0, 600),
        "dev": (600, 900),
        "h6": (900, 1700),
        "n0": (1700, 3500),
        "n2": (3500, 5000),
    },
}

ONNX_DEPLOY_FILES: Tuple[str, ...] = ("enc_stage1_exit1.onnx", "enc_tail.onnx", "decoder_fp32.onnx")
COMMON_ARTIFACT_FILES: Tuple[str, ...] = (
    "source_normalizer_v50.npz",
    "sim_metric_v50.npz",
    "f3_flow48_edge_ref_v52.npz",
    "f3_flow_rec_edge_ref_v52.npz",
    "f3_rec_at_1d_ref_v50.npz",
)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for ch in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest().lower()


def write_text_lf(path: Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return p


def write_json(path: Path, obj: dict) -> Path:
    return write_text_lf(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def import_dual_v531_runtime() -> dict:
    """Import deployed runtime primitives directly from dual_v531/ (zero code duplication)."""
    pkg_s = str(DUAL_V531_DIR.resolve())
    if pkg_s not in sys.path:
        sys.path.insert(0, pkg_s)
    names = (
        "artifacts",
        "dual_engine_v51",
        "env_guard",
        "f3_engine_v51",
        "features_v51",
        "packet_io",
        "processor",
    )
    return {nm: importlib.import_module(f"dual_v531_runtime.{nm}") for nm in names}


def make_ort_session(onnx_path: Path, ort_threads: int = 1) -> ort.InferenceSession:
    """Create deterministic single-thread CPU ORT session using byte read (Unicode-path safe)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(ort_threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(Path(onnx_path).read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])


def ort_run_batched(
    sess: ort.InferenceSession,
    x: np.ndarray,
    in_name: str,
    out_names: Sequence[str],
    batch_size: int = 4096,
) -> List[np.ndarray]:
    outs: List[List[np.ndarray]] = [[] for _ in out_names]
    for s in range(0, int(len(x)), int(batch_size)):
        xb = np.ascontiguousarray(x[s : s + int(batch_size)], dtype=np.float32)
        res = sess.run(list(out_names), {in_name: xb})
        for j, r in enumerate(res):
            outs[j].append(r)
    return [np.concatenate(o, axis=0) for o in outs]


def calibrate_tail_threshold(scores: np.ndarray, k_target: int, target_rate: float) -> dict:
    """Exact V5.0.1 / V5.2.1 order-statistic upper-tail threshold calibration."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("Empty or non-finite scores passed to calibrate_tail_threshold")
    s_sorted = np.sort(s)
    n = int(len(s_sorted))
    if k_target <= 0:
        tau = float(s_sorted[-1])
        zero_flag = True
    elif k_target >= n:
        tau = float(s_sorted[0])
        zero_flag = False
    else:
        tau = float(s_sorted[n - k_target - 1])
        zero_flag = False
    obs_rate = float(np.mean(s > tau))
    return {
        "tau": tau,
        "target_rate": float(target_rate),
        "k_target": int(k_target),
        "n_cal": n,
        "observed_rate_cal": obs_rate,
        "repro_abs_err": abs(obs_rate - float(target_rate)),
        "ties_at_tau": int(np.sum(s == tau)),
        "zero_tail_in_cal": zero_flag,
    }


def compute_exact_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    """Compute Precision / Recall / FPR / F1 / MCC strictly from integer TP, FP, TN, FN."""
    tp, fp, tn, fn = int(tp), int(fp), int(tn), int(fn)
    scored = tp + fp + tn + fn
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else (0.0 if fp > 0 else None)
    rec = (tp / float(tp + fn)) if (tp + fn) > 0 else None
    fpr = (fp / float(fp + tn)) if (fp + tn) > 0 else None
    f1 = (2.0 * tp / float(2 * tp + fp + fn)) if (tp + fn) > 0 and (2 * tp + fp + fn) > 0 else None
    den_sq = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / math.sqrt(den_sq)) if den_sq > 0.0 else None
    return {
        "scored": scored,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "f1": f1,
        "mcc": mcc,
    }


def split_edge_windows_balanced(
    x_loc: np.ndarray,
    flow_id: np.ndarray,
    flow_ts: np.ndarray,
    win_sizes: np.ndarray,
    blk_ids: np.ndarray,
    first_frac: float,
) -> Tuple[dict, dict]:
    """Exact V4.5a balanced per-capture window-level split with strict disjointness check."""
    n_win = int(len(win_sizes))
    offs = np.zeros(n_win + 1, dtype=np.int64)
    offs[1:] = np.cumsum(win_sizes, dtype=np.int64)
    per_blk: Dict[int, List[int]] = {}
    for wi in range(n_win):
        s, e = int(offs[wi]), int(offs[wi + 1])
        vals, cnts = np.unique(blk_ids[s:e], return_counts=True)
        per_blk.setdefault(int(vals[int(np.argmax(cnts))]), []).append(wi)

    w_a: List[int] = []
    w_b: List[int] = []
    per_blk_counts = {}
    for b in sorted(per_blk.keys()):
        wl = per_blk[b]
        if len(wl) < 2:
            raise ValueError(f"Capture block {b} has only {len(wl)} window(s); need >= 2 for disjoint split")
        k = max(1, min(len(wl) - 1, int(math.floor(len(wl) * first_frac))))
        w_a.extend(wl[:k])
        w_b.extend(wl[k:])
        per_blk_counts[str(b)] = {
            "total_windows": len(wl),
            "part_a_windows": k,
            "part_b_windows": len(wl) - k,
        }

    def _gather(w_idx: List[int]) -> dict:
        xls, fids, ftss, ws, pidx, blks = [], [], [], [], [], []
        for wi in w_idx:
            s, e = int(offs[wi]), int(offs[wi + 1])
            xls.append(x_loc[s:e])
            fids.append(flow_id[s:e])
            ftss.append(flow_ts[s:e])
            ws.append(e - s)
            pidx.append(np.arange(s, e, dtype=np.int64))
            blks.append(blk_ids[s:e])
        return {
            "x_loc_raw": np.ascontiguousarray(np.concatenate(xls, axis=0), dtype=np.float32),
            "win_flow_id": np.ascontiguousarray(np.concatenate(fids, axis=0), dtype=np.int32),
            "win_flow_mono_ts": np.ascontiguousarray(np.concatenate(ftss, axis=0), dtype=np.float64),
            "win_sizes": np.asarray(ws, dtype=np.int32),
            "orig_win_ids": np.asarray(w_idx, dtype=np.int32),
            "orig_pkt_ids": np.concatenate(pidx, axis=0),
            "blk_ids": np.concatenate(blks, axis=0),
            "per_blk_counts": per_blk_counts,
        }

    da, db = _gather(w_a), _gather(w_b)
    if set(da["orig_pkt_ids"].tolist()) & set(db["orig_pkt_ids"].tolist()):
        raise AssertionError("Packet overlap detected in split_edge_windows_balanced!")
    return da, db


def make_edge_covariate_drift_stream(
    split_dict: dict,
    pc1_loc: np.ndarray,
    scale_amp: float = 0.12,
    shift_amp: float = 0.18,
) -> dict:
    """Exact V5.0.1 Edge-only synthetic covariate drift stream for eig_floor_flow selection."""
    xl = split_dict["x_loc_norm"].astype(np.float64).copy()
    ws = split_dict["win_sizes"].copy()
    vl = np.asarray(pc1_loc, dtype=np.float64).reshape(1, -1)
    vl /= max(float(np.linalg.norm(vl)), 1e-12)
    n_win = int(len(ws))
    off = 0
    for wi, w in enumerate(ws):
        w_i = int(w)
        s_t = float(wi) / max(1.0, float(n_win - 1))
        xl[off : off + w_i] = xl[off : off + w_i] * (1.0 + scale_amp * s_t) + (shift_amp * s_t) * vl
        off += w_i
    return {**split_dict, "x_loc_norm": np.ascontiguousarray(xl, dtype=np.float32)}


def rel_or_name(path: Path) -> str:
    """Return repo-relative POSIX path when inside repo, else filename only (avoid private absolute paths)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name
