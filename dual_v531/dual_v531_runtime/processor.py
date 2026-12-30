# -*- coding: utf-8 -*-
"""Unified causal stream processor for Dual V5.3.1 Deployment Clean.

Deployment-only modes (ZERO refresh schedules, ZERO protocol rules, ZERO supervised heads):
  - 'kish-dual-joint' : Frozen Dual V5.0.1 Clean (EE OFF, 100% Encoder Tail + 100% Decoder)
  - 'kish-dual-ee-s2' : Default Stage-2 mathematical lower-bound Decoder skip
                        (skips Decoder when log(1 + T^2_lat) > tau_kjoint; sets Rec-AT update weight=0
                        for early-exited flows; 2,863,501/2,863,502 agreement with Q8_0 Joint)

Exit codes (`exit_code`, uint8):
  - 3   : Stage-2 lower-bound Attack exit (Decoder SKIPPED)
  - 5   : Full Deep path (Stage 1 + Encoder Tail + Decoder)
  - 255 : Unscored packet
"""
import datetime
import json
import math
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .artifacts import sha256_file
from .checkpoint import load_and_validate_checkpoint, save_checkpoint_atomic
from .dual_engine_v51 import F3RecAT1DEstimatorV51
from .env_guard import get_threadpool_report
from .f3_engine_v51 import GenericF3EstimatorV51
from .features_v51 import (
    N_LOCAL_FEATURES_V45,
    compute_pure_neural_flow_graph,
    parse_packet_v45,
    window_features_v45_local,
)
from .packet_io import open_capture

DEPLOYMENT_MODES = ("kish-dual-joint", "kish-dual-ee-s2")
PRED_UNSCORED = np.uint8(255)
EXIT_UNSCORED = np.uint8(255)
EXIT_S2_LOWER_BOUND_ATTACK = np.uint8(3)
EXIT_FULL = np.uint8(5)
FLUSH_STR_TO_CODE = {"capacity": 0, "timeout": 1, "idle": 2, "file_boundary": 3, "eof": 4, "limit_reached": 5}
PCAP_MAGICS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9),
}


class TruncatedCaptureError(RuntimeError):
    pass


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _write_text_lf(path: Path, text: str) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def get_memory_metrics() -> dict:
    """Measure process current RSS & true peak RSS in MiB accurately on both Linux and Windows."""
    peak_mib: Optional[float] = None
    curr_mib: Optional[float] = None
    ru_maxrss_mib: Optional[float] = None
    source = "unknown"

    if os.name == "nt":
        import ctypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        try:
            k32 = ctypes.windll.kernel32; psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            pmc = PROCESS_MEMORY_COUNTERS(); pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                peak_mib = round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 3)
                curr_mib = round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 3)
                source = "win32_PeakWorkingSetSize"
        except Exception:
            pass
    else:
        # Linux: read true high-water mark (VmHWM) and current RSS (VmRSS) from /proc/self/status
        proc_status = Path("/proc/self/status")
        if proc_status.is_file():
            try:
                for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmHWM:"):
                        peak_mib = round(float(line.split()[1]) / 1024.0, 3)
                        source = "linux_proc_VmHWM"
                    elif line.startswith("VmRSS:"):
                        curr_mib = round(float(line.split()[1]) / 1024.0, 3)
            except Exception:
                pass
        # Cross-check with POSIX resource.getrusage (KiB on Linux, bytes on macOS)
        try:
            import resource
            raw_ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            ru_maxrss_mib = round(raw_ru / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_ru / 1024.0, 3)
            if peak_mib is None:
                peak_mib = ru_maxrss_mib
                source = "posix_ru_maxrss"
        except Exception:
            pass

    if curr_mib is None:
        try:
            import psutil
            mi = psutil.Process(os.getpid()).memory_info()
            curr_mib = round(float(mi.rss) / (1024.0 * 1024.0), 3)
            if peak_mib is None and hasattr(mi, "peak_wset"):
                peak_mib = round(float(mi.peak_wset) / (1024.0 * 1024.0), 3)
                source = "psutil_peak_wset"
        except Exception:
            pass

    return {
        "peak_rss_mib": peak_mib,
        "current_rss_mib": curr_mib,
        "ru_maxrss_mib": ru_maxrss_mib,
        "peak_rss_source": source,
    }


def _extract_norm_local_v45(batch: List[tuple], nc_loc: np.ndarray, ns_loc: np.ndarray):
    n = len(batch)
    st = np.full(n, np.uint8(1), dtype=np.uint8)
    parsed_idx = [i for i, it in enumerate(batch) if it[0] and it[1] is not None and it[2] is not None and it[3] is not None]
    if not parsed_idx:
        return st, np.empty(0, dtype=np.int64), np.empty((0, N_LOCAL_FEATURES_V45), dtype=np.float32), np.empty(0, dtype=np.int32)
    raws = [batch[i][1] for i in parsed_idx]; flows = [batch[i][2] for i in parsed_idx]
    senders = [batch[i][3] for i in parsed_idx]; raw_ts = [batch[i][8] for i in parsed_idx]
    try:
        floc, fid, _ = window_features_v45_local(raws, flows, senders, raw_ts)
        a_loc = np.asarray(floc, dtype=np.float64)
        ok_mask = np.isfinite(a_loc).all(axis=1) & (a_loc >= 0.0).all(axis=1)
        for loc in range(len(parsed_idx)):
            if not ok_mask[loc]:
                st[parsed_idx[loc]] = np.uint8(2)
        v_locs = np.flatnonzero(ok_mask)
        if v_locs.size == 0:
            return st, np.empty(0, dtype=np.int64), np.empty((0, N_LOCAL_FEATURES_V45), dtype=np.float32), np.empty(0, dtype=np.int32)
        raw_ok = np.ascontiguousarray(a_loc[v_locs], dtype=np.float32)
        xl_f32 = ((np.log1p(raw_ok) - nc_loc) / ns_loc).astype(np.float32)
        gi_ok = np.asarray([parsed_idx[int(l)] for l in v_locs], dtype=np.int64)
        st[gi_ok] = np.uint8(0)
        return st, gi_ok, xl_f32, fid[v_locs]
    except Exception:
        gi_l, xl_l, fi_l = [], [], []
        for gi in parsed_idx:
            try:
                f1, _, _ = window_features_v45_local([batch[gi][1]], [batch[gi][2]], [batch[gi][3]], [batch[gi][8]])
                if np.isfinite(f1).all() and (f1 >= 0.0).all():
                    gi_l.append(gi); xl_l.append(((np.log1p(f1[0].astype(np.float32)) - nc_loc) / ns_loc).astype(np.float32))
                    fi_l.append(len(gi_l) - 1); st[gi] = np.uint8(0)
                else:
                    st[gi] = np.uint8(2)
            except Exception:
                st[gi] = np.uint8(2)
        if not gi_l:
            return st, np.empty(0, dtype=np.int64), np.empty((0, N_LOCAL_FEATURES_V45), dtype=np.float32), np.empty(0, dtype=np.int32)
        return st, np.asarray(gi_l, dtype=np.int64), np.asarray(xl_l, dtype=np.float32), np.asarray(fi_l, dtype=np.int32)


class DualV531StreamProcessor:
    def __init__(
        self, bundle: dict, stream_config: dict, input_files: List[dict],
        out_dir: Optional[Path] = None, stream_output: bool = False,
        write_traces: bool = True, save_outputs: bool = True,
    ) -> None:
        self.bundle = bundle
        self.stream_config = dict(stream_config)
        self.input_files = [dict(x) for x in input_files]
        self.out_dir = Path(out_dir).resolve() if out_dir is not None else None
        self.stream_output = bool(stream_output)
        self.write_traces = bool(write_traces and (not self.stream_output))
        self.save_outputs = bool(save_outputs)

        mode = str(stream_config["mode"])
        if mode not in DEPLOYMENT_MODES:
            raise ValueError(f"Mode {mode!r} not allowed; expected one of {DEPLOYMENT_MODES}")
        self.mode = mode
        self.ee_s2_enabled = (mode == "kish-dual-ee-s2")
        self.max_packets = int(stream_config["max_packets"])
        self.max_buffer_seconds = float(stream_config["max_buffer_seconds"])
        self.continuous_stream = bool(stream_config["continuous_stream"])

        self.nc_loc = bundle["norm_center"]; self.ns_loc = bundle["norm_scale"]
        self.sim_metric = bundle["sim_metric"]
        self.ref_flow48 = bundle["ref_flow48"]; self.ref_flow_rec = bundle["ref_flow_rec"]
        self.rec_ref = bundle["rec_ref"]; self.kish_f_max = bundle["kish_f_max"]
        self.sess_s1 = bundle["sess_s1"]; self.sess_tail = bundle["sess_tail"]; self.sess_dec = bundle["sess_dec"]
        self.tau_kjoint = float(bundle["tau_kjoint"])

        self.est_flow48 = GenericF3EstimatorV51("F3", self.ref_flow48, w0_mode="uniform")
        self.est_flow_rec = F3RecAT1DEstimatorV51(self.ref_flow_rec, enabled=True, w0_mode="uniform")

        self.t0_wall = time.perf_counter(); self.t0_cpu = time.process_time(); self.elapsed_prior_seconds = 0.0
        self.cursor: dict = {"file_index": 0, "byte_offset": None, "next_local_packet": 0, "first_timestamp": None, "clock_base": 0.0}
        self.watermark: float = 0.0; self.next_id: int = 0
        self.window_counter: int = 0; self.window_count_total: int = 0; self.windows_updated_total: int = 0
        self.flush_reason_counts: Dict[str, int] = {k: 0 for k in FLUSH_STR_TO_CODE}
        self.accepted_packets = self.emitted_packets = self.scored_packets = self.unscored_packets = 0
        self.parse_errors = self.alerts_positive = 0
        self.stage1_calls = self.tail_calls = self.decoder_calls = 0
        self.stage1_rows = self.tail_rows_executed = self.decoder_rows_executed = 0
        self.exit_counts: Dict[int, int] = {3: 0, 5: 0}

        self.pending: List[tuple] = []
        self.ch_g: List[np.ndarray] = []; self.ch_fi: List[np.ndarray] = []; self.ch_pi: List[np.ndarray] = []
        self.ch_w: List[np.ndarray] = []; self.ch_ep: List[np.ndarray] = []; self.ch_st: List[np.ndarray] = []
        self.ch_pr: List[np.ndarray] = []; self.ch_sc: List[np.ndarray] = []; self.ch_exit: List[np.ndarray] = []
        self._stream_fh = None
        if self.save_outputs and self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self.stream_output:
                self._stream_fh = (self.out_dir / "predictions_stream.jsonl").open("a", encoding="utf-8", newline="\n")

    def close_handles(self) -> None:
        if self._stream_fh is not None:
            self._stream_fh.flush(); self._stream_fh.close(); self._stream_fh = None

    def begin_file(self, file_index: int) -> None:
        if self.cursor["file_index"] != file_index:
            self.cursor["file_index"] = int(file_index); self.cursor["byte_offset"] = None
            self.cursor["next_local_packet"] = 0; self.cursor["first_timestamp"] = None

    def end_file(self) -> None:
        self.cursor["file_index"] = int(self.cursor["file_index"]) + 1
        self.cursor["byte_offset"] = None; self.cursor["next_local_packet"] = 0
        self.cursor["first_timestamp"] = None; self.cursor["clock_base"] = float(self.watermark) + 1e-6

    def push_packet(self, pkt_bytes: bytes, link: int, ts: float, file_index: int, local_packet_index: int) -> None:
        ts_f = float(ts)
        if self.cursor["first_timestamp"] is None:
            self.cursor["first_timestamp"] = ts_f
        clk = max(self.watermark, float(self.cursor["clock_base"]) + max(0.0, ts_f - float(self.cursor["first_timestamp"])))
        if self.pending and clk >= self.pending[0][5] + self.max_buffer_seconds:
            self.watermark = float(self.pending[0][5] + self.max_buffer_seconds)
            self.flush_pending("timeout")
        self.watermark = float(clk)
        ok_p = True; raw = fl = sk = None
        try:
            raw, fl, sk = parse_packet_v45(pkt_bytes, int(link))
        except Exception:
            ok_p = False
        self.pending.append((ok_p, raw, fl, sk, self.next_id, float(clk), int(file_index), int(local_packet_index), ts_f))
        self.accepted_packets += 1
        if len(self.pending) == self.max_packets:
            self.flush_pending("capacity")
        self.next_id += 1; self.cursor["next_local_packet"] = int(local_packet_index) + 1

    def push_parse_error(self, file_index: int, local_packet_index: int) -> None:
        self.parse_errors += 1; clk = float(self.watermark)
        if self.pending and clk >= self.pending[0][5] + self.max_buffer_seconds:
            self.watermark = float(self.pending[0][5] + self.max_buffer_seconds)
            self.flush_pending("timeout")
        self.pending.append((False, None, None, None, self.next_id, clk, int(file_index), int(local_packet_index), float("nan")))
        self.accepted_packets += 1
        if len(self.pending) == self.max_packets:
            self.flush_pending("capacity")
        self.next_id += 1; self.cursor["next_local_packet"] = int(local_packet_index) + 1

    def flush_pending(self, reason_str: str) -> None:
        if not self.pending:
            return
        batch = self.pending; self.pending = []
        n = len(batch); wid = self.window_counter; self.window_counter += 1
        pids_b = np.asarray([it[4] for it in batch], dtype=np.int64)
        fi_b = np.asarray([it[6] for it in batch], dtype=np.int32)
        pi_b = np.asarray([it[7] for it in batch], dtype=np.int64)
        ep_b = np.asarray([it[8] for it in batch], dtype=np.float64)
        st, gi_ok, x_loc_ok, fid_ok = _extract_norm_local_v45(batch, self.nc_loc, self.ns_loc)
        pr = np.full(n, PRED_UNSCORED, dtype=np.uint8)
        sc = np.full(n, np.nan, dtype=np.float64)
        ex = np.full(n, EXIT_UNSCORED, dtype=np.uint8)
        upd_bit = 0

        if gi_ok.size > 0:
            n_sc = int(gi_ok.size)
            h1, z1 = self.sess_s1.run(["h1", "z1"], {"input": x_loc_ok})
            self.stage1_calls += 1; self.stage1_rows += n_sc
            inv_g, n_g, P_gh, fe_g = compute_pure_neural_flow_graph(z1, fid_ok, self.sim_metric)
            G = int(len(n_g)); inv_ng = 1.0 / np.maximum(n_g, 1.0)
            fe_eff = fe_g if self.kish_f_max is None else np.minimum(fe_g, float(self.kish_f_max))

            mu = self.sess_tail.run(["output"], {"h1": h1})[0].astype(np.float64)
            self.tail_calls += 1; self.tail_rows_executed += n_sc
            fm_w = np.zeros((G, mu.shape[1]), dtype=np.float64)
            np.add.at(fm_w, inv_g, mu); fm_w *= inv_ng[:, None]
            coh_w = P_gh @ fm_w
            zf = self.ref_flow48.standardize(fm_w); zc = self.ref_flow48.standardize(coh_w)
            pf_w, df_w = self.est_flow48.score_only(zf); _, dc_w = self.est_flow48.score_only(zc)
            t2_lat = fe_eff * np.maximum(0.0, dc_w)
            s_lat = np.log1p(t2_lat)

            do_s2_skip = self.ee_s2_enabled and self.est_flow48.has_updated
            ex2_g = (s_lat > self.tau_kjoint) if do_s2_skip else np.zeros(G, dtype=bool)
            need_dec_g = ~ex2_g

            if not np.any(ex2_g):
                xhat = self.sess_dec.run(["output"], {"input": mu.astype(np.float32)})[0].astype(np.float32)
                self.decoder_calls += 1; self.decoder_rows_executed += n_sc
                ur_pkt = self.rec_ref.transform_err(self.rec_ref.compute_norm_err(xhat, x_loc_ok))
                fur_w = np.bincount(inv_g, weights=ur_pkt, minlength=G) * inv_ng
                coh_ur = P_gh @ fur_w
                _, _, d2fr, _ = self.est_flow_rec.score_u(fur_w)
                _, _, d2cr, _ = self.est_flow_rec.score_u(coh_ur)
                t2_rec = fe_eff * np.maximum(0.0, d2cr)

                s_tot = np.log1p(t2_lat + t2_rec)[inv_g]
                pr[gi_ok] = (s_tot > self.tau_kjoint).astype(np.uint8)
                sc[gi_ok] = s_tot; ex[gi_ok] = EXIT_FULL

                g_fl = self.est_flow48.f3_inlier_prob(t2_lat) if self.est_flow48.has_updated else None
                self.est_flow48.update_after_score(zf, df_w, pf_w, external_gate=g_fl)
                g_fr = self.est_flow_rec.f3_inlier_prob(t2_rec) if self.est_flow_rec.has_updated else None
                self.est_flow_rec.update_after_score(fur_w, d2fr, external_gate=g_fr)
            else:
                pr_g = np.zeros(G, dtype=np.uint8); sc_g = np.empty(G, dtype=np.float64); ex_g = np.full(G, EXIT_FULL, dtype=np.uint8)
                pr_g[ex2_g] = np.uint8(1); sc_g[ex2_g] = s_lat[ex2_g]; ex_g[ex2_g] = EXIT_S2_LOWER_BOUND_ATTACK
                fur_full = np.full(G, float(self.est_flow_rec.mu_score), dtype=np.float64)
                d2fr_full = np.zeros(G, dtype=np.float64)
                g_fr_full = np.zeros(G, dtype=np.float64)

                if np.any(need_dec_g):
                    dec_ids = np.flatnonzero(need_dec_g)
                    need_dec_sub_g = need_dec_g | np.any(P_gh[need_dec_g] > 1e-6, axis=0)
                    dec_pkt_idx = np.flatnonzero(need_dec_sub_g[inv_g])
                    xhat_sub = self.sess_dec.run(["output"], {"input": np.ascontiguousarray(mu[dec_pkt_idx], dtype=np.float32)})[0].astype(np.float32)
                    self.decoder_calls += 1; self.decoder_rows_executed += int(dec_pkt_idx.size)
                    ur_sub = self.rec_ref.transform_err(self.rec_ref.compute_norm_err(xhat_sub, x_loc_ok[dec_pkt_idx]))
                    fur_w = np.bincount(inv_g[dec_pkt_idx], weights=ur_sub, minlength=G) * inv_ng
                    coh_ur_dec = P_gh[dec_ids] @ fur_w
                    _, _, d2fr_dec, _ = self.est_flow_rec.score_u(fur_w[dec_ids])
                    _, _, d2cr_dec, _ = self.est_flow_rec.score_u(coh_ur_dec)
                    t2_rec_dec = fe_eff[dec_ids] * np.maximum(0.0, d2cr_dec)
                    s_joint_dec = np.log1p(t2_lat[dec_ids] + t2_rec_dec)
                    pr_g[dec_ids] = (s_joint_dec > self.tau_kjoint).astype(np.uint8)
                    sc_g[dec_ids] = s_joint_dec; ex_g[dec_ids] = EXIT_FULL
                    fur_full[dec_ids] = fur_w[dec_ids]; d2fr_full[dec_ids] = d2fr_dec
                    g_fr_full[dec_ids] = self.est_flow_rec.f3_inlier_prob(t2_rec_dec)

                pr[gi_ok] = pr_g[inv_g]; sc[gi_ok] = sc_g[inv_g]; ex[gi_ok] = ex_g[inv_g]
                self.est_flow48.update_after_score(zf, df_w, pf_w, external_gate=self.est_flow48.f3_inlier_prob(t2_lat))
                self.est_flow_rec.update_after_score(fur_full, d2fr_full, external_gate=g_fr_full)

            upd_bit = 1
            ex_ok = ex[gi_ok]
            self.exit_counts[3] += int(np.sum(ex_ok == 3))
            self.exit_counts[5] += int(np.sum(ex_ok == 5))

        self.window_count_total += 1; self.windows_updated_total += int(upd_bit)
        self.flush_reason_counts[reason_str] = self.flush_reason_counts.get(reason_str, 0) + 1
        self.emitted_packets += n; self.scored_packets += int(gi_ok.size); self.unscored_packets += (n - int(gi_ok.size))
        self.alerts_positive += int(np.sum(pr == 1))

        if self.stream_output:
            if self._stream_fh is not None:
                lines = [json.dumps({"packet_id": int(pids_b[j]), "window": int(wid), "status": int(st[j]), "pred": int(pr[j]),
                                     "exit": int(ex[j]), "score": None if not math.isfinite(float(sc[j])) else round(float(sc[j]), 6)}) for j in range(n)]
                self._stream_fh.write("\n".join(lines) + "\n"); self._stream_fh.flush()
            return
        if self.save_outputs:
            self.ch_g.append(pids_b); self.ch_fi.append(fi_b); self.ch_pi.append(pi_b)
            self.ch_w.append(np.full(n, wid, dtype=np.int32)); self.ch_ep.append(ep_b)
            self.ch_st.append(st); self.ch_pr.append(pr); self.ch_sc.append(sc); self.ch_exit.append(ex)

    def save_checkpoint(self, ckpt_dir: Path) -> dict:
        arrays: Dict[str, np.ndarray] = {}
        s48, a48 = self.est_flow48.export_state("estfl48")
        arrays.update(a48)
        eng_meta = {"est_flow48": s48, "est_flow_rec": self.est_flow_rec.export_state()}

        pend_meta = []
        for idx, it in enumerate(self.pending):
            ok_p, raw, fl, sk, pid, clk, fi, lpi, ep = it
            pend_meta.append({
                "ok": bool(ok_p), "flow_hex": fl.hex() if fl is not None else None,
                "sender_hex": sk.hex() if sk is not None else None,
                "pid": int(pid), "clk": float(clk), "fi": int(fi), "lpi": int(lpi),
                "ep_ts": None if not math.isfinite(ep) else float(ep),
            })
            if raw is not None:
                arrays[f"pend_raw_{idx}"] = np.asarray(raw, dtype=np.float32)

        def _cat(lst: List[np.ndarray], dt) -> np.ndarray:
            return np.concatenate(lst) if lst else np.empty(0, dtype=dt)

        for key, lst, dt in (
            ("prior_g", self.ch_g, np.int64), ("prior_fi", self.ch_fi, np.int32),
            ("prior_pi", self.ch_pi, np.int64), ("prior_w", self.ch_w, np.int32),
            ("prior_ep", self.ch_ep, np.float64), ("prior_st", self.ch_st, np.uint8),
            ("prior_pr", self.ch_pr, np.uint8), ("prior_sc", self.ch_sc, np.float64),
            ("prior_exit", self.ch_exit, np.uint8),
        ):
            arrays[key] = _cat(lst, dt)

        meta = {
            "completed": False, "created_at_utc": utc_now_iso(),
            "stream_config": self.stream_config, "artifact_hashes": self.bundle["artifact_hashes"],
            "input_files": self.input_files, "cursor": self.cursor, "watermark": float(self.watermark),
            "next_id": int(self.next_id), "window_counter": int(self.window_counter),
            "counters": {
                "window_count_total": int(self.window_count_total), "windows_updated_total": int(self.windows_updated_total),
                "flush_reason_counts": dict(self.flush_reason_counts),
                "accepted_packets": int(self.accepted_packets), "emitted_packets": int(self.emitted_packets),
                "scored_packets": int(self.scored_packets), "unscored_packets": int(self.unscored_packets),
                "parse_errors": int(self.parse_errors), "alerts_positive": int(self.alerts_positive),
                "stage1_calls": int(self.stage1_calls), "tail_calls": int(self.tail_calls), "decoder_calls": int(self.decoder_calls),
                "stage1_rows": int(self.stage1_rows), "tail_rows_executed": int(self.tail_rows_executed), "decoder_rows_executed": int(self.decoder_rows_executed),
                "exit_counts": {str(k): int(v) for k, v in self.exit_counts.items()},
                "elapsed_prior_seconds": float(self.elapsed_prior_seconds + (time.perf_counter() - self.t0_wall)),
            },
            "engine_meta": eng_meta, "pending_meta": pend_meta,
        }
        return save_checkpoint_atomic(ckpt_dir, meta, arrays)

    def restore_checkpoint(self, ckpt_dir: Path) -> None:
        meta, arrays = load_and_validate_checkpoint(
            ckpt_dir, self.stream_config, self.bundle["artifact_hashes"], self.input_files
        )
        self.cursor = dict(meta["cursor"]); self.watermark = float(meta["watermark"])
        self.next_id = int(meta["next_id"]); self.window_counter = int(meta["window_counter"])
        c = meta["counters"]
        for k in (
            "window_count_total", "windows_updated_total",
            "accepted_packets", "emitted_packets", "scored_packets", "unscored_packets", "parse_errors", "alerts_positive",
            "stage1_calls", "tail_calls", "decoder_calls", "stage1_rows", "tail_rows_executed", "decoder_rows_executed",
        ):
            setattr(self, k, int(c.get(k, 0)))
        self.exit_counts = {int(k): int(v) for k, v in c["exit_counts"].items()}
        self.flush_reason_counts = dict(c["flush_reason_counts"])
        self.elapsed_prior_seconds = float(c["elapsed_prior_seconds"])
        em = meta["engine_meta"]
        self.est_flow48.restore_state(em["est_flow48"], arrays, "estfl48")
        self.est_flow_rec.restore_state(em["est_flow_rec"])
        self.pending = []
        for idx, pm in enumerate(meta["pending_meta"]):
            rf = arrays[f"pend_raw_{idx}"] if f"pend_raw_{idx}" in arrays else None
            fl = bytes.fromhex(pm["flow_hex"]) if pm["flow_hex"] is not None else None
            sk = bytes.fromhex(pm["sender_hex"]) if pm["sender_hex"] is not None else None
            ep = float("nan") if pm["ep_ts"] is None else float(pm["ep_ts"])
            self.pending.append((pm["ok"], rf, fl, sk, pm["pid"], pm["clk"], pm["fi"], pm["lpi"], ep))
        if arrays["prior_g"].size > 0:
            for attr, key in (
                ("ch_g", "prior_g"), ("ch_fi", "prior_fi"), ("ch_pi", "prior_pi"), ("ch_w", "prior_w"),
                ("ch_ep", "prior_ep"), ("ch_st", "prior_st"), ("ch_pr", "prior_pr"), ("ch_sc", "prior_sc"),
                ("ch_exit", "prior_exit"),
            ):
                setattr(self, attr, [arrays[key]])

    def finalize(self, completed: bool = True, termination_reason: str = "eof", capture_error: Optional[str] = None, flush_final_reason: Optional[str] = None) -> dict:
        if self.pending and (completed or flush_final_reason is not None):
            self.flush_pending(flush_final_reason or "eof")
        wall_s = float(time.perf_counter() - self.t0_wall); cpu_s = float(time.process_time() - self.t0_cpu)
        if completed:
            assert len(self.pending) == 0 and self.accepted_packets == self.emitted_packets
        denom = max(1, self.scored_packets)
        mem = get_memory_metrics()
        summary = {
            "schema_version": "dual_v531_summary_v1", "precision": self.bundle["precision"], "mode": self.mode,
            "completed": bool(completed and capture_error is None),
            "termination_reason": str(termination_reason), "capture_error": capture_error,
            "created_at_utc": utc_now_iso(), "manifest_sha256": self.bundle["manifest_sha256"],
            "threadpool_info": get_threadpool_report(), "stream_config": self.stream_config,
            "counters": {
                "accepted": int(self.accepted_packets), "emitted": int(self.emitted_packets),
                "scored": int(self.scored_packets), "unscored": int(self.unscored_packets),
                "pending_remaining": int(len(self.pending)),
            },
            "early_exit_telemetry": {
                "stage1_calls": int(self.stage1_calls), "tail_calls": int(self.tail_calls), "decoder_calls": int(self.decoder_calls),
                "stage1_rows": int(self.stage1_rows), "tail_rows_executed": int(self.tail_rows_executed), "decoder_rows_executed": int(self.decoder_rows_executed),
                "tail_skip_rate": round(1.0 - self.tail_rows_executed / float(denom), 6),
                "decoder_skip_rate": round(1.0 - self.decoder_rows_executed / float(denom), 6),
                "exit_counts": {str(k): int(v) for k, v in self.exit_counts.items()},
                "exit2_lower_bound_attack_rate": round(self.exit_counts[3] / float(denom), 6),
                "full_path_rate": round(self.exit_counts[5] / float(denom), 6),
            },
            "alerts_positive": int(self.alerts_positive), "window_count": int(self.window_count_total),
            "wall_seconds": round(wall_s, 4), "cpu_seconds": round(cpu_s, 4),
            "throughput_pkt_s": round(self.emitted_packets / wall_s, 2) if wall_s > 0 else 0.0,
            "memory_mib": mem,
            "peak_rss_mib": mem["peak_rss_mib"],
            "current_rss_mib": mem["current_rss_mib"],
        }
        if self.save_outputs and self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if not self.stream_output:
                np.savez_compressed(
                    self.out_dir / "predictions.npz",
                    global_packet_index=np.concatenate(self.ch_g) if self.ch_g else np.empty(0, dtype=np.int64),
                    window=np.concatenate(self.ch_w) if self.ch_w else np.empty(0, dtype=np.int32),
                    packet_status_code=np.concatenate(self.ch_st) if self.ch_st else np.empty(0, dtype=np.uint8),
                    pred=np.concatenate(self.ch_pr) if self.ch_pr else np.empty(0, dtype=np.uint8),
                    exit_code=np.concatenate(self.ch_exit) if self.ch_exit else np.empty(0, dtype=np.uint8),
                    score_d_sq=np.concatenate(self.ch_sc) if self.ch_sc else np.empty(0, dtype=np.float64),
                )
            _write_text_lf(self.out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
            ckpt_meta_p = self.out_dir / "checkpoint_meta.json"
            if completed and ckpt_meta_p.is_file():
                cm = json.loads(ckpt_meta_p.read_text(encoding="utf-8")); cm["completed"] = True
                _write_text_lf(ckpt_meta_p, json.dumps(cm, indent=2) + "\n")
        self.close_handles()
        return summary


def run_offline_pcaps(
    pcap_paths: Sequence[Path], bundle: dict, out_dir: Optional[Path], mode: str = "kish-dual-ee-s2",
    max_packets: int = 512, max_buffer_seconds: float = 10.0, continuous_stream: bool = True,
    realtime_profile: bool = False, idle_flush_seconds: float = 0.0, limit_packets: int = 0,
    stop_after: int = 0, resume_dir: Optional[Path] = None, write_traces: bool = True, save_outputs: bool = True,
) -> dict:
    if save_outputs and out_dir is not None and resume_dir is None and Path(out_dir).exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    input_files = [{"file_index": fi, "path": str(Path(pp).resolve()), "bytes": int(Path(pp).stat().st_size), "sha256": sha256_file(Path(pp))} for fi, pp in enumerate(pcap_paths)]
    stream_cfg = {
        "source": "offline_pcap", "precision": bundle["precision"], "mode": mode, "max_packets": int(max_packets),
        "max_buffer_seconds": float(max_buffer_seconds), "continuous_stream": bool(continuous_stream),
        "realtime_profile": bool(realtime_profile), "idle_flush_seconds": float(idle_flush_seconds),
    }
    proc = DualV531StreamProcessor(bundle, stream_cfg, input_files, out_dir, False, write_traces, save_outputs)
    if resume_dir is not None:
        proc.restore_checkpoint(resume_dir)
    start_fi = int(proc.cursor["file_index"]); start_off = proc.cursor["byte_offset"]; start_local = int(proc.cursor["next_local_packet"])
    newly_read = 0; paused = truncated = limit_hit = False
    for fi in range(start_fi, len(input_files)):
        proc.begin_file(fi)
        with Path(input_files[fi]["path"]).open("rb") as src:
            link, packets, fmt = open_capture(src)
            local = 0
            if fi == start_fi and start_local > 0:
                if fmt == "pcap" and start_off is not None and hasattr(packets, "seek"):
                    packets.seek(int(start_off)); local = start_local
                else:
                    it_s = iter(packets)
                    for _ in range(start_local): next(it_s)
                    packets = it_s; local = start_local
            it = iter(packets)
            while True:
                if limit_packets and proc.next_id >= limit_packets: limit_hit = True; break
                if stop_after and newly_read >= stop_after: paused = True; break
                try: ts, pkt = next(it)
                except StopIteration: break
                except ValueError: truncated = True; proc.push_parse_error(fi, local); newly_read += 1; local += 1; break
                proc.push_packet(pkt, link, ts, fi, local); newly_read += 1; local += 1
                if hasattr(packets, "tell"): proc.cursor["byte_offset"] = int(packets.tell())
        if paused:
            assert out_dir is not None
            cm = proc.save_checkpoint(Path(out_dir)); proc.close_handles()
            return {"paused": True, "completed": False, "checkpoint_schema": cm["schema_version"]}
        if truncated or limit_hit:
            proc.flush_pending("file_boundary"); proc.end_file(); break
        if (not continuous_stream) or (fi == len(input_files) - 1):
            proc.flush_pending("file_boundary")
        proc.end_file()
    if truncated:
        raise TruncatedCaptureError("Truncated PCAP record")
    return proc.finalize(completed=True, termination_reason=("limit_reached" if limit_hit else "eof"))


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = stream.read(n - len(buf))
        if not ch: return bytes(buf)
        buf.extend(ch)
    return bytes(buf)


def run_replay_or_live_stream(
    source_kind: str, bundle: dict, out_dir: Path, mode: str = "kish-dual-ee-s2",
    pcap_paths: Optional[Sequence[Path]] = None, max_packets: int = 512, max_buffer_seconds: float = 10.0,
    continuous_stream: bool = True, limit_packets: int = 0,
) -> dict:
    out_dir = Path(out_dir).absolute()
    if out_dir.exists(): raise FileExistsError(f"Exists: {out_dir}")
    is_live = source_kind == "stdin_pcap"
    input_files = [{"file_index": 0, "path": "<stdin>", "bytes": -1, "sha256": "stream"}] if is_live else [
        {"file_index": fi, "path": str(Path(pp).resolve()), "bytes": int(Path(pp).stat().st_size), "sha256": sha256_file(Path(pp))} for fi, pp in enumerate(pcap_paths or [])
    ]
    stream_cfg = {"source": source_kind, "precision": bundle["precision"], "mode": mode, "max_packets": int(max_packets), "max_buffer_seconds": float(max_buffer_seconds), "continuous_stream": bool(continuous_stream), "realtime_profile": False, "idle_flush_seconds": 0.0}
    proc = DualV531StreamProcessor(bundle, stream_cfg, input_files, out_dir, is_live, (not is_live), True)
    q: queue.Queue = queue.Queue(maxsize=32768)
    stop_ev = threading.Event(); done_ev = threading.Event(); st_d = {"limit": False}

    def _put(item):
        while not done_ev.is_set():
            try: q.put(item, timeout=0.1); return
            except queue.Full: continue

    def _replay():
        sent = 0
        for fi, inf in enumerate(input_files):
            with Path(inf["path"]).open("rb") as src:
                link, pkts, _ = open_capture(src)
                _put(("FILE_START", fi, 0.0, None))
                for loc, (ts, pkt) in enumerate(pkts):
                    if stop_ev.is_set() or (limit_packets and sent >= limit_packets): st_d["limit"] = True; break
                    q.put(("PKT", fi, float(ts), (link, loc, pkt))); sent += 1
                _put(("FILE_END", fi, 0.0, "limit_reached" if st_d["limit"] else "normal"))
                if st_d["limit"]: break
        _put(("LIMIT_EOF" if st_d["limit"] else "EOF", 0, 0.0, None))

    def _stdin():
        sent = 0; hdr = _read_exact(sys.stdin.buffer, 24)
        endian, div = PCAP_MAGICS[hdr[:4]]; link = struct.unpack_from(endian + "I", hdr, 20)[0]; loc = 0
        while not stop_ev.is_set():
            if limit_packets and sent >= limit_packets: st_d["limit"] = True; break
            ph = _read_exact(sys.stdin.buffer, 16)
            if len(ph) < 16: break
            sec, frac, cap, _ = struct.unpack(endian + "IIII", ph)
            data = _read_exact(sys.stdin.buffer, cap)
            if len(data) < cap: break
            q.put(("PKT", 0, sec + frac / div, (link, loc, data))); loc += 1; sent += 1
        _put(("LIMIT_EOF" if st_d["limit"] else "EOF", 0, 0.0, None))

    th = threading.Thread(target=(_stdin if is_live else _replay), daemon=True); th.start()
    term = "eof"
    try:
        while True:
            tag, a1, a2, pl = q.get(timeout=1.0)
            if tag in ("EOF", "LIMIT_EOF"): term = "limit_reached" if tag == "LIMIT_EOF" else "eof"; break
            if tag == "FILE_START": proc.begin_file(int(a1))
            elif tag == "FILE_END":
                if pl == "limit_reached" or (not continuous_stream) or int(a1) == len(input_files) - 1: proc.flush_pending("file_boundary")
                proc.end_file()
            elif tag == "PKT":
                proc.push_packet(pl[2], pl[0], float(a2), int(a1), int(pl[1]))
    finally:
        stop_ev.set(); done_ev.set(); th.join(timeout=3.0)
    return proc.finalize(completed=True, termination_reason=term, flush_final_reason=term)
