# -*- coding: utf-8 -*-
"""Portable historical PCAP evaluation for Dual V5.3.1 with strict pre-label SHA-256 prediction lock.

Strictly 3-phase protocol:
  1. Predict (ZERO labels opened) for kish-dual-ee-s2, kish-dual-joint (EE off), and optional at-off (EE off).
  2. Seal predictions into <out>/PREDICTIONS_LOCK.json (SHA-256 of every predictions.npz).
  3. Verify prediction hashes, THEN load repo-relative locked labels/masks and compute exact integer metrics
     (TP, FP, TN, FN, Precision, Recall, FPR, F1, MCC, macro_recall, warm-up breakdown, AT OFF vs AT ON deltas).

Note: All 8 bundled datasets are historical development/comparison evidence (NOT blind 24h evaluation).
"""
import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    DATASETS_DIR,
    DUAL_V531_DIR,
    T2_DIR,
    compute_exact_metrics,
    import_dual_v531_runtime,
    rel_or_name,
    sha256_file,
    utc_now_iso,
    write_json,
    write_text_lf,
)
import numpy as np

ALL_DATASETS: Tuple[str, ...] = (
    "edge", "mqttset", "mqtt_ids2020_260k", "gothx_v1",
    "exp_1_1b", "exp_1_2b", "exp_1_3", "t4_blind_8h",
)

LAN_LOCK_DIRS = {
    "exp_1_1b": T2_DIR / "exp_1_1b_lan_benign_blind_locked",
    "exp_1_2b": T2_DIR / "exp_1_2b_interleaved_blind_locked",
    "exp_1_3": T2_DIR / "exp_1_3_locked",
    "t4_blind_8h": T2_DIR / "t4_blind_8h_eval_rpi4",
}

LAN_BUNDLED_PCAPS = {
    "exp_1_1b": DATASETS_DIR / "exp_1_1b" / "lan_benign_blind_v2.pcap",
    "exp_1_2b": DATASETS_DIR / "exp_1_2b" / "interleaved_blind_v2.pcap",
    "exp_1_3": DATASETS_DIR / "exp_1_3" / "exp_1_3_wlan0.pcap",
}


def _safe_extract_tar_gz(tar_path: Path, dst_dir: Path) -> None:
    dst_res = dst_dir.resolve()
    dst_res.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            target = (dst_res / m.name).resolve()
            if not target.is_relative_to(dst_res) or not (m.isfile() or m.isdir()):
                raise ValueError(f"Unsafe tar member path rejected: {m.name}")
        tf.extractall(dst_res)


def _resolve_pcaps_for_dataset(ds: str, t4_tmp_dir: Optional[Path]) -> Tuple[List[Path], dict]:
    """Resolve ordered PCAP paths and verify PCAP SHA-256 ONLY (ZERO labels opened here!)."""
    eval4_dir = DATASETS_DIR / "eval_4ds"
    if ds in ("edge", "mqttset", "gothx_v1"):
        plan = json.loads((eval4_dir / "PLAN.json").read_text(encoding="utf-8"))
        entries = plan["datasets"][ds]["files"]
        paths: List[Path] = []
        for e in entries:
            p = eval4_dir / e["test_pcap"]
            if not p.is_file():
                raise FileNotFoundError(f"Missing PCAP: {p}")
            if sha256_file(p) != str(e["test_sha256"]).lower():
                raise AssertionError(f"PCAP SHA-256 mismatch: {p}")
            paths.append(p)
        return paths, {"label_mode": "capture_phase_proxy"}

    if ds == "mqtt_ids2020_260k":
        ds_dir = eval4_dir / "mqtt_ids2020_260k"
        inp = json.loads((ds_dir / "INPUT.json").read_text(encoding="utf-8"))
        p = ds_dir / inp["pcap"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing PCAP: {p}")
        if sha256_file(p) != str(inp["pcap_sha256"]).lower():
            raise AssertionError(f"PCAP SHA-256 mismatch: {p}")
        return [p], {"label_mode": "packet_level_phase"}

    if ds in LAN_BUNDLED_PCAPS:
        lock = json.loads((LAN_LOCK_DIRS[ds] / "LOCK.json").read_text(encoding="utf-8"))
        p = LAN_BUNDLED_PCAPS[ds]
        if not p.is_file():
            raise FileNotFoundError(f"Missing PCAP: {p}")
        exp_sha = str(lock["inputs_pcaps"][0]["sha256"]).lower()
        if sha256_file(p) != exp_sha:
            raise AssertionError(f"PCAP SHA-256 mismatch: {p}")
        return [p], {"label_mode": "packet_level_attack_type"}

    if ds == "t4_blind_8h":
        assert t4_tmp_dir is not None
        tar_p = DATASETS_DIR / "t4_blind_8h" / "t4_blind_8h_locked_dataset.tar.gz"
        if not tar_p.is_file():
            raise FileNotFoundError(f"Missing archive: {tar_p}")
        if not (t4_tmp_dir / "pcaps").is_dir():
            _safe_extract_tar_gz(tar_p, t4_tmp_dir)
        lock = json.loads((LAN_LOCK_DIRS[ds] / "LOCK.json").read_text(encoding="utf-8"))
        paths = []
        for ent in lock["inputs_pcaps"]:
            nm = ent["name"]
            rel = Path("pcaps") / ("benign" if ent["role"] == "benign" else "") / nm
            p = t4_tmp_dir / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing extracted T4 PCAP: {p}")
            if sha256_file(p) != str(ent["sha256"]).lower():
                raise AssertionError(f"T4 PCAP SHA-256 mismatch: {nm}")
            paths.append(p)
        return paths, {"label_mode": "packet_level_attack_type"}

    raise ValueError(f"Unsupported dataset: {ds}")


def _load_labels_post_seal(ds: str, t4_tmp_dir: Optional[Path]) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[int, str], str]:
    """Post-seal ONLY: load SHA-verified labels and optional phase/type IDs."""
    eval4_dir = DATASETS_DIR / "eval_4ds"
    if ds in ("edge", "mqttset", "gothx_v1"):
        plan = json.loads((eval4_dir / "PLAN.json").read_text(encoding="utf-8"))
        entries = plan["datasets"][ds]["files"]
        ys, pids = [], []
        pnames: Dict[int, str] = {}
        for e in entries:
            cnt = int(e["packets"])
            lbl = int(e["capture_label"])
            fi = int(e["input_file_index"])
            ys.append(np.full(cnt, lbl, dtype=np.uint8))
            pids.append(np.full(cnt, fi, dtype=np.int32))
            pnames[fi] = str(e["phase"])
        return np.concatenate(ys), np.concatenate(pids), pnames, "capture_phase_proxy"

    if ds == "mqtt_ids2020_260k":
        ds_dir = eval4_dir / "mqtt_ids2020_260k"
        inp = json.loads((ds_dir / "INPUT.json").read_text(encoding="utf-8"))
        lbl_p = ds_dir / "evaluation_labels.u8"
        if sha256_file(lbl_p) != str(inp["labels_sha256"]).lower():
            raise AssertionError("IDS2020 evaluation_labels.u8 SHA-256 mismatch")
        y = np.fromfile(lbl_p, dtype=np.uint8)
        pid = np.zeros(len(y), dtype=np.int32)
        pnames: Dict[int, str] = {}
        for idx, ph in enumerate(inp["phases"]):
            pid[int(ph["test_start"]) : int(ph["test_end"])] = idx
            pnames[idx] = str(ph["phase"])
        return y, pid, pnames, "packet_level_phase"

    lock_dir = LAN_LOCK_DIRS[ds]
    lock = json.loads((lock_dir / "LOCK.json").read_text(encoding="utf-8"))
    if ds == "t4_blind_8h":
        assert t4_tmp_dir is not None
        lbl_p = t4_tmp_dir / "locked" / "packet_labels.u8"
        tid_p = t4_tmp_dir / "locked" / "packet_type_ids.u8"
    else:
        lbl_p = lock_dir / "packet_labels.u8"
        tid_p = lock_dir / "packet_type_ids.u8"
    if sha256_file(lbl_p) != str(lock["artifacts"]["packet_labels.u8"]).lower():
        raise AssertionError(f"{ds} packet_labels.u8 SHA-256 mismatch")
    y = np.fromfile(lbl_p, dtype=np.uint8)
    pid = None
    pnames = {}
    if tid_p.is_file():
        if sha256_file(tid_p) != str(lock["artifacts"]["packet_type_ids.u8"]).lower():
            raise AssertionError(f"{ds} packet_type_ids.u8 SHA-256 mismatch")
        pid = np.fromfile(tid_p, dtype=np.uint8).astype(np.int32)
        for idx, name in enumerate(lock.get("attack_type_table") or [], start=1):
            pnames[idx] = str(name)
    return y, pid, pnames, "packet_level_attack_type"


def _run_at_off_on_pcaps(
    pcap_paths: Sequence[Path],
    bundle: dict,
    out_dir: Path,
    mods: dict,
    max_packets: int = 512,
    max_buffer_seconds: float = 10.0,
    limit_packets: int = 0,
) -> dict:
    """Matched causal AT-OFF baseline (EE OFF, frozen Edge refs, identical 512/10s windowing & tau_kjoint)."""
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pm = mods["processor"]
    fmod = mods["features_v51"]
    f3m = mods["f3_engine_v51"]
    dm = mods["dual_engine_v51"]
    pio = mods["packet_io"]

    nc_loc = bundle["norm_center"]
    ns_loc = bundle["norm_scale"]
    sim_m = bundle["sim_metric"]
    ref48 = bundle["ref_flow48"]
    refr = bundle["ref_flow_rec"]
    rec_ref = bundle["rec_ref"]
    f_max = bundle["kish_f_max"]
    tau_kj = float(bundle["tau_kjoint"])
    sess_s1, sess_tail, sess_dec = bundle["sess_s1"], bundle["sess_tail"], bundle["sess_dec"]

    est48 = f3m.GenericF3EstimatorV51("B1", ref48, w0_mode="uniform")
    estr = dm.F3RecAT1DEstimatorV51(refr, enabled=False, w0_mode="uniform")

    pending: List[tuple] = []
    watermark = clock_base = 0.0
    next_id = win_counter = 0
    scored = unscored = dec_rows = 0
    ch_g, ch_w, ch_st, ch_pr, ch_ex, ch_sc = [], [], [], [], [], []
    t0 = time.perf_counter()

    def _flush() -> None:
        nonlocal win_counter, scored, unscored, dec_rows
        if not pending:
            return
        batch = list(pending)
        pending.clear()
        n = len(batch)
        wid = win_counter
        win_counter += 1
        pids_b = np.asarray([it[4] for it in batch], dtype=np.int64)
        st, gi_ok, xl_ok, fid_ok = pm._extract_norm_local_v45(batch, nc_loc, ns_loc)
        pr = np.full(n, pm.PRED_UNSCORED, dtype=np.uint8)
        sc = np.full(n, np.nan, dtype=np.float64)
        ex = np.full(n, pm.EXIT_UNSCORED, dtype=np.uint8)
        if gi_ok.size > 0:
            n_sc = int(gi_ok.size)
            h1, z1 = sess_s1.run(["h1", "z1"], {"input": xl_ok})
            inv_g, n_g, P_gh, fe_g = fmod.compute_pure_neural_flow_graph(z1, fid_ok, sim_m)
            G = len(n_g)
            inv_ng = 1.0 / np.maximum(n_g, 1.0)
            fe_eff = fe_g if f_max is None else np.minimum(fe_g, float(f_max))

            mu = sess_tail.run(["output"], {"h1": h1})[0].astype(np.float64)
            fm_w = np.zeros((G, mu.shape[1]), dtype=np.float64)
            np.add.at(fm_w, inv_g, mu)
            fm_w *= inv_ng[:, None]
            zc = ref48.standardize(P_gh @ fm_w)
            _, dc_w = est48.score_only(zc)
            t2_lat = fe_eff * np.maximum(0.0, dc_w)

            xh = sess_dec.run(["output"], {"input": mu.astype(np.float32)})[0].astype(np.float32)
            dec_rows += n_sc
            ur_pkt = rec_ref.transform_err(rec_ref.compute_norm_err(xh, xl_ok))
            fur_w = np.bincount(inv_g, weights=ur_pkt, minlength=G) * inv_ng
            _, _, d2cr, _ = estr.score_u(P_gh @ fur_w)
            t2_rec = fe_eff * np.maximum(0.0, d2cr)

            s_tot = np.log1p(t2_lat + t2_rec)[inv_g]
            pr[gi_ok] = (s_tot > tau_kj).astype(np.uint8)
            sc[gi_ok] = s_tot
            ex[gi_ok] = pm.EXIT_FULL
            scored += n_sc
        unscored += n - int(gi_ok.size)
        ch_g.append(pids_b)
        ch_w.append(np.full(n, wid, dtype=np.int32))
        ch_st.append(st)
        ch_pr.append(pr)
        ch_ex.append(ex)
        ch_sc.append(sc)

    limit_hit = False
    for fi, pp in enumerate(pcap_paths):
        first_ts = None
        with Path(pp).open("rb") as src:
            link, pkts, _ = pio.open_capture(src)
            for loc, (ts, pkt) in enumerate(pkts):
                if limit_packets and next_id >= limit_packets:
                    limit_hit = True
                    break
                ts_f = float(ts)
                if first_ts is None:
                    first_ts = ts_f
                clk = max(watermark, clock_base + max(0.0, ts_f - first_ts))
                if pending and clk >= pending[0][5] + max_buffer_seconds:
                    watermark = float(pending[0][5] + max_buffer_seconds)
                    _flush()
                watermark = float(clk)
                ok_p = True
                raw = fl = sk = None
                try:
                    raw, fl, sk = fmod.parse_packet_v45(pkt, int(link))
                except Exception:
                    ok_p = False
                pending.append((ok_p, raw, fl, sk, next_id, float(clk), int(fi), int(loc), ts_f))
                if len(pending) == max_packets:
                    _flush()
                next_id += 1
        if limit_hit or fi == len(pcap_paths) - 1:
            _flush()
            break
        clock_base = float(watermark) + 1e-6

    np.savez_compressed(
        out_dir / "predictions.npz",
        global_packet_index=np.concatenate(ch_g) if ch_g else np.empty(0, dtype=np.int64),
        window=np.concatenate(ch_w) if ch_w else np.empty(0, dtype=np.int32),
        packet_status_code=np.concatenate(ch_st) if ch_st else np.empty(0, dtype=np.uint8),
        pred=np.concatenate(ch_pr) if ch_pr else np.empty(0, dtype=np.uint8),
        exit_code=np.concatenate(ch_ex) if ch_ex else np.empty(0, dtype=np.uint8),
        score_d_sq=np.concatenate(ch_sc) if ch_sc else np.empty(0, dtype=np.float64),
    )
    summary = {
        "schema_version": "dual_v531_summary_at_off_v1",
        "precision": bundle["precision"],
        "mode": "at-off",
        "counters": {"accepted": next_id, "emitted": next_id, "scored": scored, "unscored": unscored},
        "early_exit_telemetry": {
            "decoder_rows_executed": dec_rows,
            "decoder_skip_rate": round(1.0 - dec_rows / float(max(1, scored)), 6),
        },
        "window_count": win_counter,
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def _compute_slice_metrics(pr: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    p_m = pr[mask]
    y_m = y[mask]
    return compute_exact_metrics(
        int(np.sum((p_m == 1) & (y_m == 1))),
        int(np.sum((p_m == 1) & (y_m == 0))),
        int(np.sum((p_m == 0) & (y_m == 0))),
        int(np.sum((p_m == 0) & (y_m == 1))),
    )


def run_eval_historical(
    artifacts_dir: Path,
    precision: str,
    modes: Sequence[str],
    include_at_off: bool,
    datasets: Sequence[str],
    out_dir: Path,
    limit_packets: int = 0,
    warmup_windows: int = 5,
    ort_threads: int = 1,
    max_packets: int = 512,
    max_buffer_seconds: float = 10.0,
) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_list = list(ALL_DATASETS) if ("all" in datasets) else list(datasets)
    run_modes = list(modes)
    if include_at_off and "at-off" not in run_modes:
        run_modes.append("at-off")

    mods = import_dual_v531_runtime()
    bundle = mods["artifacts"].load_runtime_bundle(Path(artifacts_dir), precision=precision, ort_threads=int(ort_threads))

    t4_tmp_dir = (out_dir / "_tmp_t4") if ("t4_blind_8h" in ds_list) else None
    sealed_files: Dict[str, dict] = {}
    run_summaries: Dict[str, Dict[str, dict]] = {m: {} for m in run_modes}

    try:
        # Phase 1: PREDICT (ZERO labels read!)
        for ds in ds_list:
            pcaps, _ = _resolve_pcaps_for_dataset(ds, t4_tmp_dir)
            for mode in run_modes:
                pred_out = out_dir / "preds" / mode / ds
                if mode == "at-off":
                    sm = _run_at_off_on_pcaps(
                        pcaps, bundle, pred_out, mods,
                        max_packets=max_packets, max_buffer_seconds=max_buffer_seconds, limit_packets=limit_packets,
                    )
                else:
                    sm = mods["processor"].run_offline_pcaps(
                        pcaps, bundle, pred_out, mode=mode,
                        max_packets=max_packets, max_buffer_seconds=max_buffer_seconds,
                        continuous_stream=True, limit_packets=limit_packets,
                        write_traces=False, save_outputs=True,
                    )
                npz_p = pred_out / "predictions.npz"
                rel = npz_p.relative_to(out_dir).as_posix()
                sealed_files[rel] = {"bytes": int(npz_p.stat().st_size), "sha256": sha256_file(npz_p)}
                run_summaries[mode][ds] = sm

        # Phase 2: SEAL prediction hashes BEFORE loading any label
        lock_p = out_dir / "PREDICTIONS_LOCK.json"
        lock_obj = {
            "schema_version": "dual_v531_eval_predictions_lock_v1",
            "created_at_utc": utc_now_iso(),
            "artifacts_dir": rel_or_name(Path(artifacts_dir)),
            "manifest_sha256": bundle["manifest_sha256"],
            "precision": precision,
            "modes": run_modes,
            "datasets": ds_list,
            "limit_packets": int(limit_packets),
            "predictions_count": len(sealed_files),
            "files": sealed_files,
        }
        write_json(lock_p, lock_obj)
        lock_sha = sha256_file(lock_p)

        # Phase 3: VERIFY seal, THEN load locked labels & compute exact integer metrics
        for rel, meta in sealed_files.items():
            fp = out_dir / rel
            if sha256_file(fp) != meta["sha256"]:
                raise AssertionError(f"Sealed prediction tampered: {rel}")

        results: Dict[str, Dict[str, dict]] = {m: {} for m in run_modes}
        for ds in ds_list:
            y_full, pid_full, pnames, label_mode = _load_labels_post_seal(ds, t4_tmp_dir)
            for mode in run_modes:
                npz_p = out_dir / "preds" / mode / ds / "predictions.npz"
                with np.load(npz_p, allow_pickle=False) as z:
                    pr = z["pred"].astype(np.uint8)
                    win = z["window"].astype(np.int32)
                n_emitted = int(len(pr))
                if n_emitted > len(y_full):
                    raise AssertionError(f"{ds}: emitted {n_emitted} > labels {len(y_full)}")
                y = y_full[:n_emitted]
                pid = pid_full[:n_emitted] if pid_full is not None else None

                mask_valid = (y != 255) & (pr != 255)
                overall = _compute_slice_metrics(pr, y, mask_valid)
                excluded_255 = int(np.sum(y == 255))
                unscored_pred = int(np.sum(pr == 255))

                # Warm-up breakdown
                m_w0 = mask_valid & (win == 0)
                m_wu = mask_valid & (win < int(warmup_windows))
                m_post = mask_valid & (win >= int(warmup_windows))
                warmup_stats = {
                    "warmup_windows": int(warmup_windows),
                    "window_0": _compute_slice_metrics(pr, y, m_w0) if np.any(m_w0) else None,
                    "warmup_slice": _compute_slice_metrics(pr, y, m_wu) if np.any(m_wu) else None,
                    "post_warmup": _compute_slice_metrics(pr, y, m_post) if np.any(m_post) else None,
                }

                # Per-attack / per-phase recall where positives exist
                per_attack = {}
                recalls = []
                if pid is not None:
                    for tid in sorted(int(x) for x in np.unique(pid)):
                        mt = mask_valid & (pid == tid) & (y == 1)
                        n_pos = int(np.sum(mt))
                        if n_pos > 0:
                            tp_t = int(np.sum(pr[mt] == 1))
                            rec_t = tp_t / float(n_pos)
                            recalls.append(rec_t)
                            per_attack[pnames.get(tid, f"id_{tid}")] = {
                                "packets": n_pos, "tp": tp_t, "fn": n_pos - tp_t, "recall": rec_t,
                            }
                macro_recall = float(np.mean(recalls)) if recalls else None

                sm = run_summaries[mode][ds]
                results[mode][ds] = {
                    "label_mode": label_mode,
                    "emitted_packets": n_emitted,
                    "excluded_label_255": excluded_255,
                    "unscored_pred_255": unscored_pred,
                    "overall": overall,
                    "macro_recall": macro_recall,
                    "per_attack_or_phase": per_attack,
                    "warmup": warmup_stats,
                    "decoder_skip_rate": sm["early_exit_telemetry"]["decoder_skip_rate"],
                    "wall_seconds": sm["wall_seconds"],
                }

        # Matched AT-ON (EE off: kish-dual-joint) vs AT-OFF (EE off: at-off) comparison
        at_comparison = {}
        if "kish-dual-joint" in results and "at-off" in results:
            for ds in ds_list:
                on_m = results["kish-dual-joint"][ds]["overall"]
                off_m = results["at-off"][ds]["overall"]
                def _delta(k: str) -> Optional[float]:
                    a, b = on_m[k], off_m[k]
                    return None if (a is None or b is None) else (a - b)
                at_comparison[ds] = {
                    "delta_fp": on_m["fp"] - off_m["fp"],
                    "delta_fn": on_m["fn"] - off_m["fn"],
                    "delta_fpr": _delta("fpr"),
                    "delta_f1": _delta("f1"),
                    "delta_recall": _delta("recall"),
                    "delta_mcc": _delta("mcc"),
                }

        report = {
            "schema_version": "dual_v531_historical_eval_v1",
            "created_at_utc": utc_now_iso(),
            "evaluation_status": "historical_reference_not_blind",
            "artifacts_dir": rel_or_name(Path(artifacts_dir)),
            "manifest_sha256": bundle["manifest_sha256"],
            "predictions_lock_sha256": lock_sha,
            "precision": precision,
            "modes": run_modes,
            "datasets": ds_list,
            "limit_packets": int(limit_packets),
            "results": results,
            "at_on_vs_off_ee_off": at_comparison,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        write_json(out_dir / "EVALUATION_REPORT.json", report)

        # Compact Markdown summary
        lines = [
            "# Dual V5.3.1 Historical Evaluation Report",
            "",
            f"- **Status:** `historical_reference_not_blind` (not blind 24h evaluation)",
            f"- **Precision:** `{precision}` | **Manifest SHA-256:** `{bundle['manifest_sha256']}`",
            f"- **Predictions Lock SHA-256 (sealed pre-label):** `{lock_sha}`",
            "",
            "| Dataset | Mode | Scored | TP | FP | TN | FN | FPR | Recall | F1 | MCC | Dec Skip |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        _pct = lambda v: "N/A" if v is None else f"{v*100:.2f}%"
        _num = lambda v: "N/A" if v is None else f"{v:.5f}"
        for ds in ds_list:
            for mode in run_modes:
                r = results[mode][ds]
                o = r["overall"]
                lines.append(
                    f"| `{ds}` | `{mode}` | {o['scored']:,} | {o['tp']:,} | {o['fp']:,} | {o['tn']:,} | {o['fn']:,} | "
                    f"{_pct(o['fpr'])} | {_pct(o['recall'])} | {_pct(o['f1'])} | {_num(o['mcc'])} | {r['decoder_skip_rate']*100:.2f}% |"
                )
        write_text_lf(out_dir / "EVALUATION_REPORT.md", "\n".join(lines) + "\n")
        return report
    finally:
        if t4_tmp_dir is not None and t4_tmp_dir.exists():
            shutil.rmtree(t4_tmp_dir, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Dual V5.3.1 on repo-relative historical PCAPs with pre-label hash lock")
    ap.add_argument("--artifacts-dir", type=Path, default=DUAL_V531_DIR / "artifacts")
    ap.add_argument("--precision", choices=("q8_0_w8a32", "fp32"), default="q8_0_w8a32")
    ap.add_argument("--modes", nargs="+", choices=("kish-dual-ee-s2", "kish-dual-joint"), default=["kish-dual-ee-s2"])
    ap.add_argument("--include-at-off", action="store_true")
    ap.add_argument("--datasets", nargs="+", choices=(*ALL_DATASETS, "all"), required=True)
    ap.add_argument("--limit-packets", type=int, default=0)
    ap.add_argument("--warmup-windows", type=int, default=5)
    ap.add_argument("--ort-threads", type=int, default=1)
    ap.add_argument("--max-packets", type=int, default=512)
    ap.add_argument("--max-buffer-seconds", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = run_eval_historical(
        artifacts_dir=args.artifacts_dir,
        precision=args.precision,
        modes=args.modes,
        include_at_off=bool(args.include_at_off),
        datasets=args.datasets,
        out_dir=args.out,
        limit_packets=int(args.limit_packets),
        warmup_windows=int(args.warmup_windows),
        ort_threads=int(args.ort_threads),
        max_packets=int(args.max_packets),
        max_buffer_seconds=float(args.max_buffer_seconds),
    )
    print(json.dumps({"passed": True, "predictions_lock_sha256": rep["predictions_lock_sha256"], "out": rel_or_name(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
