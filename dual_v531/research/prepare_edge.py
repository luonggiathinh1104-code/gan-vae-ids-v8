# -*- coding: utf-8 -*-
"""Stage 1 — Prepare strictly disjoint Edge-only benign slices (48D local features + raw 26D for aug).

Ported from Dual V4.3 & V4.5a prepare_r2.
Supports:
  --slice-mode full    : exact original slices on 10 external Edge-IIoTset benign PCAPs (>=124k pkts/file)
  --slice-mode bundled : repo-bundled datasets/train_benign_edge (10 x 5,000 pkts, 0% overlap with eval)
  --slice-mode smoke   : fast deterministic subset of datasets/train_benign_edge for smoke verification
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    DATASETS_DIR,
    EDGE_BUNDLED_CAPTURE_FILES,
    EDGE_FULL_CAPTURE_SPECS,
    SLICE_PRESETS,
    import_dual_v531_runtime,
    rel_or_name,
    sha256_file,
    split_edge_windows_balanced,
    utc_now_iso,
    write_json,
)
import numpy as np


def _pkt_fingerprint(ts: float, pkt: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(int(round(float(ts) * 1e6)).to_bytes(16, "little", signed=True))
    h.update(pkt)
    return h.digest()


def _choose_temporal_window_split(win_sizes: List[int], target_frac: float = 0.70) -> int:
    w_tot = len(win_sizes)
    if w_tot < 2:
        raise ValueError(f"Need >= 2 windows in h6 for temporal fit/cal split, got {w_tot}")
    tot = float(sum(win_sizes))
    cum = np.cumsum(win_sizes, dtype=np.int64)
    return int(min(range(1, w_tot), key=lambda k: (abs((cum[k - 1] / tot) - target_frac), -k)))


def _resolve_captures(edge_dir: Path, slice_mode: str, verify_full_hashes: bool) -> List[dict]:
    if not edge_dir.is_dir():
        raise FileNotFoundError(f"Edge PCAP directory not found: {edge_dir}")
    specs = EDGE_FULL_CAPTURE_SPECS if slice_mode == "full" else EDGE_BUNDLED_CAPTURE_FILES
    out = []
    for sp in specs:
        p = edge_dir / sp["name"]
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing Edge benign PCAP {sp['name']!r} in {edge_dir} (mode={slice_mode})"
            )
        digest = sha256_file(p)
        if slice_mode == "full" and verify_full_hashes:
            exp = sp["sha256"].lower()
            if digest != exp:
                raise AssertionError(f"Full Edge PCAP SHA-256 mismatch for {sp['name']}: {digest} != {exp}")
        out.append({"file_index": int(sp["file_index"]), "name": sp["name"], "path": p, "sha256": digest})
    return out


def _collect_eval_edge_fps(eval_edge_dir: Path, pio) -> Tuple[Set[bytes], int]:
    fps: Set[bytes] = set()
    files_scanned = 0
    if eval_edge_dir.is_dir():
        for p in sorted(eval_edge_dir.glob("0*.pcap")):
            with p.open("rb") as src:
                _, packets, _ = pio.open_capture(src)
                for ts, pkt in packets:
                    fps.add(_pkt_fingerprint(float(ts), pkt))
            files_scanned += 1
    return fps, files_scanned


def _scan_edge_capture(
    spec: dict,
    ranges: Dict[str, Optional[Tuple[int, int]]],
    max_packets_per_window: int,
    max_buffer_seconds: float,
    mods: dict,
) -> dict:
    fmod = mods["features_v51"]
    pio = mods["packet_io"]
    ppath: Path = spec["path"]
    active_roles = ("train", "dev", "h6", "n0", "n2")
    eval_excl = ranges.get("eval_excluded")

    eval_fps: Set[bytes] = set()
    role_fps: Dict[str, Set[bytes]] = {r: set() for r in active_roles}
    st_map = {
        r: {
            "pending": [],
            "first_ts": None,
            "wm": 0.0,
            "locs": [],
            "fids": [],
            "ftss": [],
            "win_sizes": [],
            "n_ok": 0,
            "n_err": 0,
            "raw_all": [],
            "flow_all": [],
            "sender_all": [],
            "ts_all": [],
        }
        for r in active_roles
    }

    def _flush(rname: str) -> None:
        st = st_map[rname]
        if not st["pending"]:
            return
        b = st["pending"]
        st["pending"] = []
        raws = [x[0] for x in b]
        fls = [x[1] for x in b]
        sks = [x[2] for x in b]
        tss = [x[4] for x in b]
        xl, fid, fts = fmod.window_features_v45_local(raws, fls, sks, tss)
        st["locs"].append(xl)
        st["fids"].append(fid)
        st["ftss"].append(fts)
        st["win_sizes"].append(int(len(b)))

    stop_idx = max(rng[1] for rng in ranges.values() if rng is not None)
    with ppath.open("rb") as src:
        link, packets, _ = pio.open_capture(src)
        if link not in (1, 113):
            raise ValueError(f"Unsupported datalink {link} in {ppath.name}")
        for idx, (ts, pkt) in enumerate(packets):
            if idx >= stop_idx:
                break
            ts_f = float(ts)
            if eval_excl is not None and eval_excl[0] <= idx < eval_excl[1]:
                eval_fps.add(_pkt_fingerprint(ts_f, pkt))
                continue
            rname = None
            for r in active_roles:
                rr = ranges[r]
                if rr is not None and rr[0] <= idx < rr[1]:
                    rname = r
                    break
            if rname is None:
                continue
            role_fps[rname].add(_pkt_fingerprint(ts_f, pkt))
            st = st_map[rname]
            if st["first_ts"] is None:
                st["first_ts"] = ts_f
            clk = max(st["wm"], max(0.0, ts_f - st["first_ts"]))
            if st["pending"] and clk >= st["pending"][0][3] + max_buffer_seconds:
                st["wm"] = float(st["pending"][0][3] + max_buffer_seconds)
                _flush(rname)
            st["wm"] = float(clk)
            try:
                raw26, fl, sk = fmod.parse_packet_v45(pkt, link)
            except Exception:
                st["n_err"] += 1
                continue
            st["pending"].append((raw26, fl, sk, float(clk), ts_f))
            if rname in ("train", "dev"):
                st["raw_all"].append(raw26)
                st["flow_all"].append(fl)
                st["sender_all"].append(sk)
                st["ts_all"].append(ts_f)
            st["n_ok"] += 1
            if len(st["pending"]) == max_packets_per_window:
                _flush(rname)
    for rname in active_roles:
        _flush(rname)

    fi = int(spec["file_index"])
    h6_sizes = st_map["h6"]["win_sizes"]
    # If a short capture yields only 1 window in h6 (e.g. tight buffer), split it half/half cleanly
    if len(h6_sizes) < 2:
        raise ValueError(
            f"Capture {spec['name']} produced only {len(h6_sizes)} window(s) in h6; "
            f"increase h6 slice size or reduce --max-packets (currently {max_packets_per_window})."
        )
    k_fit = _choose_temporal_window_split(h6_sizes, 0.70)

    def _cat_role(rname: str, sl=None):
        ls, fs, ts_l = st_map[rname]["locs"], st_map[rname]["fids"], st_map[rname]["ftss"]
        ws = st_map[rname]["win_sizes"]
        if sl is not None:
            ls, fs, ts_l, ws = ls[sl], fs[sl], ts_l[sl], ws[sl]
        return (
            np.ascontiguousarray(np.concatenate(ls, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(fs, axis=0), dtype=np.int32),
            np.ascontiguousarray(np.concatenate(ts_l, axis=0), dtype=np.float64),
            np.asarray(ws, dtype=np.int32),
        )

    tr_l, tr_f, tr_t, tr_w = _cat_role("train")
    dv_l, dv_f, dv_t, dv_w = _cat_role("dev")
    hf_l, hf_f, hf_t, hf_w = _cat_role("h6", slice(0, k_fit))
    hc_l, hc_f, hc_t, hc_w = _cat_role("h6", slice(k_fit, None))
    n0_l, n0_f, n0_t, n0_w = _cat_role("n0")
    n2_l, n2_f, n2_t, n2_w = _cat_role("n2")

    raw_aug = {
        f"tr_raw_{fi}": np.ascontiguousarray(np.asarray(st_map["train"]["raw_all"], dtype=np.float32)),
        f"tr_flow_{fi}": np.asarray(st_map["train"]["flow_all"], dtype="S16"),
        f"tr_sender_{fi}": np.asarray(st_map["train"]["sender_all"], dtype="S16"),
        f"tr_ts_{fi}": np.ascontiguousarray(np.asarray(st_map["train"]["ts_all"], dtype=np.float64)),
        f"dv_raw_{fi}": np.ascontiguousarray(np.asarray(st_map["dev"]["raw_all"], dtype=np.float32)),
        f"dv_flow_{fi}": np.asarray(st_map["dev"]["flow_all"], dtype="S16"),
        f"dv_sender_{fi}": np.asarray(st_map["dev"]["sender_all"], dtype="S16"),
        f"dv_ts_{fi}": np.ascontiguousarray(np.asarray(st_map["dev"]["ts_all"], dtype=np.float64)),
    }

    return {
        "file_index": fi,
        "name": str(spec["name"]),
        "sha256": str(spec["sha256"]),
        "eval_fps": eval_fps,
        "role_fps": role_fps,
        "train": (tr_l, tr_f, tr_t, tr_w),
        "dev": (dv_l, dv_f, dv_t, dv_w),
        "h6_fit": (hf_l, hf_f, hf_t, hf_w),
        "h6_cal": (hc_l, hc_f, hc_t, hc_w),
        "n0": (n0_l, n0_f, n0_t, n0_w, np.full(len(n0_l), fi, dtype=np.int32)),
        "n2": (n2_l, n2_f, n2_t, n2_w, np.full(len(n2_l), fi, dtype=np.int32)),
        "raw_aug": raw_aug,
        "audit": {
            "file_index": fi,
            "name": str(spec["name"]),
            "sha256": str(spec["sha256"]),
            "train_rows": int(len(tr_l)),
            "train_wins": int(len(tr_w)),
            "dev_rows": int(len(dv_l)),
            "dev_wins": int(len(dv_w)),
            "h6_fit_rows": int(len(hf_l)),
            "h6_cal_rows": int(len(hc_l)),
            "h6_fit_wins": int(len(hf_w)),
            "h6_cal_wins": int(len(hc_w)),
            "n0_rows": int(len(n0_l)),
            "n0_wins": int(len(n0_w)),
            "n2_rows": int(len(n2_l)),
            "n2_wins": int(len(n2_w)),
            "errors": {r: int(st_map[r]["n_err"]) for r in active_roles},
        },
    }


def run_prepare_edge(
    edge_dir: Path,
    slice_mode: str,
    out_dir: Path,
    eval_edge_dir: Optional[Path] = None,
    verify_full_hashes: bool = False,
    max_packets: int = 512,
    max_buffer_seconds: float = 10.0,
) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    mods = import_dual_v531_runtime()
    ranges = dict(SLICE_PRESETS[slice_mode])
    win_size = int(max_packets)
    # In bundled/smoke mode with 5,000-pkt captures, ensure >=2 windows in h6/n0/n2 unless caller explicitly chose smaller
    if slice_mode in ("bundled", "smoke") and win_size == 512:
        win_size = 256 if slice_mode == "smoke" else 256

    specs = _resolve_captures(Path(edge_dir), slice_mode, verify_full_hashes=verify_full_hashes)
    caps = [_scan_edge_capture(sp, ranges, win_size, float(max_buffer_seconds), mods) for sp in specs]
    caps.sort(key=lambda d: d["file_index"])

    rnames = ("train", "dev", "h6", "n0", "n2")
    rfps = {r: set().union(*(d["role_fps"][r] for d in caps)) for r in rnames}
    all_eval_fps: Set[bytes] = set().union(*(d["eval_fps"] for d in caps))
    eval_files_scanned = 0
    if eval_edge_dir is not None and slice_mode != "full":
        ext_fps, eval_files_scanned = _collect_eval_edge_fps(Path(eval_edge_dir), mods["packet_io"])
        all_eval_fps |= ext_fps

    overlaps: Dict[str, int] = {}
    if all_eval_fps:
        for r in rnames:
            overlaps[f"eval_vs_{r}"] = len(all_eval_fps & rfps[r])
    for i, r1 in enumerate(rnames):
        for r2 in rnames[i + 1 :]:
            overlaps[f"{r1}_vs_{r2}"] = len(rfps[r1] & rfps[r2])
    if not all(v == 0 for v in overlaps.values()):
        raise AssertionError(f"Edge slice packet overlap detected: {overlaps}")

    edge_slices_dir = out_dir / "edge_slices"
    edge_slices_dir.mkdir(parents=True, exist_ok=True)
    save_td: Dict[str, np.ndarray] = {}
    for role in ("train", "dev", "h6_fit", "h6_cal"):
        save_td[f"{role}_loc"] = np.ascontiguousarray(np.concatenate([d[role][0] for d in caps], axis=0), dtype=np.float32)
        save_td[f"{role}_fid"] = np.ascontiguousarray(np.concatenate([d[role][1] for d in caps], axis=0), dtype=np.int32)
        save_td[f"{role}_fts"] = np.ascontiguousarray(np.concatenate([d[role][2] for d in caps], axis=0), dtype=np.float64)
        save_td[f"{role}_ws"] = np.ascontiguousarray(np.concatenate([d[role][3] for d in caps], axis=0), dtype=np.int32)
    for d in caps:
        save_td.update(d["raw_aug"])
    td_path = edge_slices_dir / "edge_train_dev_h6_v531.npz"
    np.savez_compressed(td_path, **save_td)

    n0_l = np.concatenate([d["n0"][0] for d in caps], axis=0)
    n0_f = np.concatenate([d["n0"][1] for d in caps], axis=0)
    n0_t = np.concatenate([d["n0"][2] for d in caps], axis=0)
    n0_w = np.concatenate([d["n0"][3] for d in caps], axis=0)
    n0_b = np.concatenate([d["n0"][4] for d in caps], axis=0)
    n2_l = np.concatenate([d["n2"][0] for d in caps], axis=0)
    n2_f = np.concatenate([d["n2"][1] for d in caps], axis=0)
    n2_t = np.concatenate([d["n2"][2] for d in caps], axis=0)
    n2_w = np.concatenate([d["n2"][3] for d in caps], axis=0)
    n2_b = np.concatenate([d["n2"][4] for d in caps], axis=0)

    n0_fit, n0_dev = split_edge_windows_balanced(n0_l, n0_f, n0_t, n0_w, n0_b, 0.70)
    n2_cal, n2_ho = split_edge_windows_balanced(n2_l, n2_f, n2_t, n2_w, n2_b, 0.60)

    split_meta = {}
    for nm, d in (("N0_fit", n0_fit), ("N0_dev", n0_dev), ("N2_cal", n2_cal), ("N2_holdout", n2_ho)):
        sp = edge_slices_dir / f"{nm}_v531.npz"
        np.savez_compressed(
            sp,
            x_loc_raw=d["x_loc_raw"],
            win_flow_id=d["win_flow_id"],
            win_flow_mono_ts=d["win_flow_mono_ts"],
            win_sizes=d["win_sizes"],
            orig_win_ids=d["orig_win_ids"],
            orig_pkt_ids=d["orig_pkt_ids"],
            blk_ids=d["blk_ids"],
        )
        split_meta[nm] = {
            "rel_path": f"edge_slices/{sp.name}",
            "sha256": sha256_file(sp),
            "rows": int(len(d["x_loc_raw"])),
            "windows": int(len(d["win_sizes"])),
            "captures_present": sorted(int(b) for b in np.unique(d["blk_ids"])),
        }

    summary = {
        "schema_version": "dual_v531_research_prepare_v1",
        "created_at_utc": utc_now_iso(),
        "slice_mode": slice_mode,
        "edge_source_dir": rel_or_name(Path(edge_dir)),
        "eval_edge_files_checked": int(eval_files_scanned),
        "window_config": {"max_packets": int(win_size), "max_buffer_seconds": float(max_buffer_seconds)},
        "slice_ranges": {k: list(v) if v is not None else None for k, v in ranges.items()},
        "overlaps_ts_us_bytes": overlaps,
        "all_overlaps_zero": True,
        "edge_train_dev_h6_rel_path": f"edge_slices/{td_path.name}",
        "edge_train_dev_h6_sha256": sha256_file(td_path),
        "edge_splits": split_meta,
        "per_capture_audit": [d["audit"] for d in caps],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "PREPARE_SUMMARY.json", summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepare strictly disjoint 48D Edge benign slices for Dual V5.3.1")
    ap.add_argument("--edge-dir", type=Path, default=DATASETS_DIR / "train_benign_edge")
    ap.add_argument("--slice-mode", choices=("full", "bundled", "smoke"), default="bundled")
    ap.add_argument("--eval-edge-dir", type=Path, default=DATASETS_DIR / "eval_4ds" / "edge")
    ap.add_argument("--verify-full-hashes", action="store_true")
    ap.add_argument("--max-packets", type=int, default=512)
    ap.add_argument("--max-buffer-seconds", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    summary = run_prepare_edge(
        edge_dir=args.edge_dir,
        slice_mode=args.slice_mode,
        out_dir=args.out,
        eval_edge_dir=args.eval_edge_dir,
        verify_full_hashes=bool(args.verify_full_hashes),
        max_packets=int(args.max_packets),
        max_buffer_seconds=float(args.max_buffer_seconds),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
