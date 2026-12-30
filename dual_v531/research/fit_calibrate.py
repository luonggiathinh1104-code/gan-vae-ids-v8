# -*- coding: utf-8 -*-
"""Stage 3 — Fit Dual AT Edge-only references and calibrate tau_kjoint on N2_cal (audit-only N2_holdout).

Ported faithfully from Dual V4.8 (1D packet rec_ref), Dual V5.0.1 Clean (eig_floor_flow selection
with strict N2_cal independence using N0_fit temporary threshold), and Dual V5.2.1 (v52 ref filenames).
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    ONNX_DEPLOY_FILES,
    calibrate_tail_threshold,
    import_dual_v531_runtime,
    make_edge_covariate_drift_stream,
    make_ort_session,
    ort_run_batched,
    sha256_file,
    utc_now_iso,
    write_json,
)
import numpy as np
import scipy.linalg


def _extract_edge_pure(sp: dict, sess_s1, sess_tail, sess_dec, rec_ref, sim_m, fmod) -> dict:
    xl = sp["x_loc_norm"]
    fid = sp["win_flow_id"]
    ws = sp["win_sizes"]
    h1, z1 = ort_run_batched(sess_s1, xl, "input", ["h1", "z1"])
    mu = ort_run_batched(sess_tail, h1, "h1", ["output"])[0].astype(np.float64)
    xh = ort_run_batched(sess_dec, mu.astype(np.float32), "input", ["output"])[0].astype(np.float32)
    ur = rec_ref.transform_err(rec_ref.compute_norm_err(xh, xl))

    n = len(xl)
    flow_mu_pkt = np.empty((n, 48), dtype=np.float64)
    flow_ur_pkt = np.empty(n, dtype=np.float64)
    win_flows = []
    n_units = 0
    off = 0
    for w in ws:
        wi = int(w)
        if wi <= 0:
            continue
        inv_g, n_g, P_gh, fe_g = fmod.compute_pure_neural_flow_graph(z1[off : off + wi], fid[off : off + wi], sim_m)
        G = len(n_g)
        inv_ng = 1.0 / np.maximum(n_g, 1.0)
        fm_w = np.zeros((G, 48), dtype=np.float64)
        np.add.at(fm_w, inv_g, mu[off : off + wi])
        fm_w *= inv_ng[:, None]
        fur_w = np.bincount(inv_g, weights=ur[off : off + wi], minlength=G) * inv_ng
        flow_mu_pkt[off : off + wi] = fm_w[inv_g]
        flow_ur_pkt[off : off + wi] = fur_w[inv_g]
        n_units += G
        win_flows.append((fm_w, P_gh @ fm_w, fur_w, P_gh @ fur_w, inv_g, fe_g, n_g))
        off += wi
    return {
        "xl": xl,
        "u_rec": ur,
        "flow_mu_pkt": flow_mu_pkt,
        "flow_ur_pkt": flow_ur_pkt,
        "win_flows": win_flows,
        "n_packets": int(n),
        "n_windows": int(len(win_flows)),
        "n_flow_window_units": int(n_units),
    }


def _fit_flow48_ref(x_fit: np.ndarray, x_cal: np.ndarray, aw: float, ef: float, n_fit: float, f3m):
    d = int(x_fit.shape[1])
    sc_m = np.mean(x_fit, axis=0)
    sc_s = np.maximum(np.std(x_fit, axis=0), 1e-3)
    zs = (x_fit - sc_m) / sc_s
    cov_raw = np.atleast_2d(np.cov(zs, rowvar=False))
    cov_s = 0.5 * (cov_raw + cov_raw.T)
    cov_r = (1.0 - aw) * cov_s + aw * np.eye(d)
    ev, V = np.linalg.eigh(cov_r)
    W_reg = (V * (1.0 / np.sqrt(np.maximum(ev, 1e-4)))[None, :]) @ V.T
    W_reg = 0.5 * (W_reg + W_reg.T)
    zhf = zs @ W_reg.T
    zhc = ((x_cal - sc_m) / sc_s) @ W_reg.T
    m0 = np.mean(zhf, axis=0)
    cov0_raw = np.atleast_2d(np.cov(zhf, rowvar=False))
    cov0 = 0.5 * (cov0_raw + cov0_raw.T)
    ev0, V0 = np.linalg.eigh(cov0)
    ev0c = np.maximum(ev0, ef)
    tmp = (V0 * ev0c[None, :]) @ V0.T
    cov0 = 0.5 * (tmp + tmp.T)
    L0 = scipy.linalg.cholesky(cov0, lower=True)
    d2_cal = f3m.mahalanobis_sq_cholesky(np.vstack([zhf, zhc]), m0, L0)
    tau0 = max(float(d) + 2.0, float(np.quantile(d2_cal, 0.99)))
    return f3m.GenericEdgeReference(
        sc_m, sc_s, m0, cov0, np.linalg.inv(cov0), tau0, float(n_fit),
        W_reg=W_reg, alpha_whiten=aw, eig_floor=ef,
    )


def _fit_flow_rec_ref(ur_f: np.ndarray, ur_c: np.ndarray, n_fit: float, rec_ref, dm, var_floor: float, var_ceil: float):
    m0_r = float(np.mean(ur_f))
    v0_r = max(float(np.var(ur_f)), float(var_floor))
    d2c_r = ((np.concatenate([ur_f, ur_c]) - m0_r) ** 2) / v0_r
    tau0_r = max(4.0, float(np.quantile(d2c_r, 0.99)))
    return dm.F3RecAT1DReference(
        m0_r, v0_r, tau0_r, float(n_fit),
        var_floor=float(var_floor),
        var_ceil=float(var_ceil),
        eps_rec=rec_ref.eps_rec,
        var_edge_feat=rec_ref.var_edge_feat,
    )


def _replay_edge_joint(
    pc: dict,
    ref_fl48,
    ref_flrec,
    f3m,
    dm,
    f_max: Optional[float] = None,
    burst_shift_sd: float = 0.0,
    sd_mu_ref: Optional[np.ndarray] = None,
) -> dict:
    efl = f3m.GenericF3EstimatorV51("F3", ref_fl48, w0_mode="uniform")
    efr = dm.F3RecAT1DEstimatorV51(ref_flrec, enabled=True, w0_mode="uniform")
    n = int(pc["n_packets"])
    n_w = int(len(pc["win_flows"]))
    u_kjoint = np.empty(n, dtype=np.float64)
    is_burst = np.zeros(n, dtype=np.uint8)
    dir_v = np.ones(48, dtype=np.float64)
    dir_v /= np.linalg.norm(dir_v)

    # Exact V5.0.1 window range [20, 50) on full streams; proportional range on small bundled/smoke streams
    b_lo, b_hi = (20, 50) if n_w >= 50 else (max(1, n_w // 4), max(2, (3 * n_w) // 4))

    off = 0
    for wi, (fm_w, coh_w, fur_w, coh_ur, inv_g, fe_g, _) in enumerate(pc["win_flows"]):
        wl = len(inv_g)
        if burst_shift_sd > 0.0 and sd_mu_ref is not None and b_lo <= wi < b_hi:
            delta = (burst_shift_sd * math.sqrt(48.0)) * (dir_v * sd_mu_ref)[None, :]
            fm_u = fm_w + delta
            coh_u = coh_w + delta
            is_burst[off : off + wl] = 1
        else:
            fm_u = fm_w
            coh_u = coh_w
        fe_eff = fe_g if f_max is None else np.minimum(fe_g, float(f_max))
        zf = ref_fl48.standardize(fm_u)
        zc = ref_fl48.standardize(coh_u)
        pf, df = efl.score_only(zf)
        _, dc = efl.score_only(zc)
        t2_lat = fe_eff * np.maximum(0.0, dc)

        _, _, d2fr, _ = efr.score_u(fur_w)
        _, _, d2cr, _ = efr.score_u(coh_ur)
        t2_rec = fe_eff * np.maximum(0.0, d2cr)
        u_kjoint[off : off + wl] = np.log1p(t2_lat + t2_rec)[inv_g]

        efl.update_after_score(zf, df, pf, external_gate=(efl.f3_inlier_prob(t2_lat) if efl.has_updated else None))
        efr.update_after_score(fur_w, d2fr, external_gate=(efr.f3_inlier_prob(t2_rec) if efr.has_updated else None))
        off += wl
    return {"u_kjoint": u_kjoint, "is_burst": is_burst}


def run_fit_calibrate(
    prepare_dir: Path,
    train_dir: Path,
    out_dir: Path,
    alpha: float = 0.01,
    flow_whiten_alpha: float = 0.05,
    eig_floor_grid: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.35, 0.50),
    flow_rec_var_floor: float = 0.05,
    flow_rec_var_ceil: float = 25.0,
    rec_eps: float = 1e-8,
    kish_f_max: Optional[float] = None,
) -> dict:
    t0 = time.perf_counter()
    prepare_dir = Path(prepare_dir).resolve()
    train_dir = Path(train_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    art_out = out_dir / "artifacts"
    fp32_out = art_out / "fp32"
    fp32_out.mkdir(parents=True, exist_ok=True)

    mods = import_dual_v531_runtime()
    f3m, dm, fmod = mods["f3_engine_v51"], mods["dual_engine_v51"], mods["features_v51"]

    prep = json.loads((prepare_dir / "PREPARE_SUMMARY.json").read_text(encoding="utf-8"))
    tr_sum = json.loads((train_dir / "TRAIN_SUMMARY.json").read_text(encoding="utf-8"))
    tr_art = train_dir / "artifacts"
    for fn, exp_h in tr_sum["artifact_hashes"].items():
        if sha256_file(tr_art / fn) != exp_h:
            raise AssertionError(f"Train artifact SHA-256 mismatch: {fn}")

    # Copy FP32 ONNX models + normalizer + sim_metric strictly from train_dir
    for fn in ONNX_DEPLOY_FILES:
        shutil.copy2(tr_art / fn, fp32_out / fn)
    for fn in ("source_normalizer_v50.npz", "sim_metric_v50.npz"):
        shutil.copy2(tr_art / fn, art_out / fn)

    with np.load(art_out / "source_normalizer_v50.npz", allow_pickle=False) as zn:
        nc_loc = zn["norm_center"].astype(np.float32).copy()
        ns_loc = zn["norm_scale"].astype(np.float32).copy()
        var_edge_loc = zn["var_edge_loc"].astype(np.float64).copy()
    sim_m = fmod.SimilarityMetricV50.load_npz(art_out / "sim_metric_v50.npz")
    sess_s1 = make_ort_session(fp32_out / "enc_stage1_exit1.onnx")
    sess_tail = make_ort_session(fp32_out / "enc_tail.onnx")
    sess_dec = make_ort_session(fp32_out / "decoder_fp32.onnx")

    def _norm(raw: np.ndarray) -> np.ndarray:
        return ((np.log1p(raw) - nc_loc) / ns_loc).astype(np.float32)

    td_p = prepare_dir / prep["edge_train_dev_h6_rel_path"]
    if sha256_file(td_p) != prep["edge_train_dev_h6_sha256"]:
        raise AssertionError("edge_train_dev_h6 SHA-256 mismatch")
    with np.load(td_p, allow_pickle=False) as zd:
        h6f_sp = {"x_loc_norm": _norm(zd["h6_fit_loc"].astype(np.float32)), "win_flow_id": zd["h6_fit_fid"].astype(np.int32), "win_sizes": zd["h6_fit_ws"].astype(np.int32)}
        h6c_sp = {"x_loc_norm": _norm(zd["h6_cal_loc"].astype(np.float32)), "win_flow_id": zd["h6_cal_fid"].astype(np.int32), "win_sizes": zd["h6_cal_ws"].astype(np.int32)}

    esp_raw = {}
    for nm in ("N0_fit", "N0_dev", "N2_cal", "N2_holdout"):
        ent = prep["edge_splits"][nm]
        sp_p = prepare_dir / ent["rel_path"]
        if sha256_file(sp_p) != ent["sha256"]:
            raise AssertionError(f"Split {nm} SHA-256 mismatch")
        with np.load(sp_p, allow_pickle=False) as z:
            esp_raw[nm] = {"x_loc_norm": _norm(z["x_loc_raw"].astype(np.float32)), "win_flow_id": z["win_flow_id"].astype(np.int32), "win_sizes": z["win_sizes"].astype(np.int32)}

    # 1. Fit 1D packet reconstruction reference (Dual V4.8 F3RecAT1DReference) on H6_fit / H6_cal
    def _pkt_u_rec(xl: np.ndarray) -> np.ndarray:
        h1, _ = ort_run_batched(sess_s1, xl, "input", ["h1", "z1"])
        mu = ort_run_batched(sess_tail, h1, "h1", ["output"])[0]
        xh = ort_run_batched(sess_dec, mu, "input", ["output"])[0]
        e_rec = np.mean(((xh.astype(np.float64) - xl.astype(np.float64)) ** 2) / var_edge_loc[None, :], axis=1)
        return np.log(np.maximum(0.0, e_rec) + float(rec_eps))

    u_rec_hf = _pkt_u_rec(h6f_sp["x_loc_norm"])
    u_rec_hc = _pkt_u_rec(h6c_sp["x_loc_norm"])
    mu0_r = float(np.mean(u_rec_hf))
    var0_r = max(float(np.var(u_rec_hf)), 1e-4)
    v_fl_r = max(0.05 * var0_r, 1e-4)
    v_cl_r = max(25.0 * var0_r, 25.0)
    tau0_r = max(2.0, float(np.quantile(((u_rec_hc - mu0_r) ** 2) / var0_r, 0.99)))
    rec_ref = dm.F3RecAT1DReference(
        mu_0=mu0_r, var_0=var0_r, tau_0=tau0_r, n_fit=float(len(u_rec_hf)),
        var_floor=v_fl_r, var_ceil=v_cl_r, eps_rec=float(rec_eps), var_edge_feat=var_edge_loc,
    )
    rec_ref.save_npz(art_out / "f3_rec_at_1d_ref_v50.npz")

    # 2. Extract pure neural flow-graph features on all disjoint Edge splits
    pc_h6f = _extract_edge_pure(h6f_sp, sess_s1, sess_tail, sess_dec, rec_ref, sim_m, fmod)
    pc_h6c = _extract_edge_pure(h6c_sp, sess_s1, sess_tail, sess_dec, rec_ref, sim_m, fmod)
    n_uniq_h6f = int(pc_h6f["n_flow_window_units"])

    pc = {nm: _extract_edge_pure(esp_raw[nm], sess_s1, sess_tail, sess_dec, rec_ref, sim_m, fmod) for nm in ("N0_fit", "N0_dev", "N2_cal", "N2_holdout")}
    xl_c = esp_raw["N0_fit"]["x_loc_norm"].astype(np.float64)
    xl_c -= np.mean(xl_c, axis=0, keepdims=True)
    _, _, Vt_l = np.linalg.svd(xl_c[: min(len(xl_c), 30000)], full_matrices=False)
    sp_dm = make_edge_covariate_drift_stream(esp_raw["N0_dev"], Vt_l[0], 0.12, 0.18)
    pc_dm = _extract_edge_pure(sp_dm, sess_s1, sess_tail, sess_dec, rec_ref, sim_m, fmod)

    # 3. Fit between-flow 1D Rec reference (Dual V5.0.1 / V5.2.1)
    ref_flow_rec = _fit_flow_rec_ref(
        pc_h6f["flow_ur_pkt"], pc_h6c["flow_ur_pkt"], float(n_uniq_h6f), rec_ref, dm,
        var_floor=float(flow_rec_var_floor), var_ceil=float(flow_rec_var_ceil),
    )
    ref_flow_rec.save_npz(art_out / "f3_flow_rec_edge_ref_v52.npz")

    # 4. Select eig_floor_flow strictly on Edge N0_dev using N0_fit temp threshold (N2_cal untouched!)
    sd_mu_h6 = np.maximum(np.std(pc_h6f["flow_mu_pkt"], axis=0), 1e-3)
    sh_vec = (5.0 * sd_mu_h6)[None, :]
    ef_sweep: List[dict] = []
    best_ef = None
    for ef in eig_floor_grid:
        ef_f = float(ef)
        ref_cand = _fit_flow48_ref(pc_h6f["flow_mu_pkt"], pc_h6c["flow_mu_pkt"], float(flow_whiten_alpha), ef_f, float(n_uniq_h6f), f3m)
        r_n0_tmp = _replay_edge_joint(pc["N0_fit"], ref_cand, ref_flow_rec, f3m, dm, kish_f_max)
        tau_c = calibrate_tail_threshold(r_n0_tmp["u_kjoint"], max(1, int(round(alpha * len(r_n0_tmp["u_kjoint"])))), alpha)["tau"]
        r_dev = _replay_edge_joint(pc["N0_dev"], ref_cand, ref_flow_rec, f3m, dm, kish_f_max)
        r_dr = _replay_edge_joint(pc_dm, ref_cand, ref_flow_rec, f3m, dm, kish_f_max)
        r_b0 = _replay_edge_joint(pc["N0_dev"], ref_cand, ref_flow_rec, f3m, dm, kish_f_max, 0.7, sd_mu_h6)
        r_b1 = _replay_edge_joint(pc["N0_dev"], ref_cand, ref_flow_rec, f3m, dm, kish_f_max, 1.0, sd_mu_h6)

        est_sh = f3m.GenericF3EstimatorV51("F3", ref_cand, w0_mode="uniform")
        sh_u = []
        for wi, (fm_w, coh_w, _, _, inv_g, fe_g, _) in enumerate(pc["N0_dev"]["win_flows"][:40]):
            zf = ref_cand.standardize(fm_w + sh_vec)
            zc = ref_cand.standardize(coh_w + sh_vec)
            pf, df = est_sh.score_only(zf)
            _, dc = est_sh.score_only(zc)
            fe_e = fe_g if kish_f_max is None else np.minimum(fe_g, float(kish_f_max))
            t2 = fe_e * np.maximum(0.0, dc)
            if wi >= 2:
                sh_u.append(np.log1p(t2)[inv_g])
            est_sh.update_after_score(zf, df, pf, external_gate=(est_sh.f3_inlier_prob(t2) if est_sh.has_updated else None))
        sh_fpr = float(np.mean(np.concatenate(sh_u) > tau_c)) if sh_u else 0.0
        dev_fpr = float(np.mean(r_dev["u_kjoint"] > tau_c))
        dr_fpr = float(np.mean(r_dr["u_kjoint"] > tau_c))
        m_b0 = r_b0["is_burst"] == 1
        m_b1 = r_b1["is_burst"] == 1
        ret_lo = float(np.mean(r_b0["u_kjoint"][m_b0] > tau_c)) if np.any(m_b0) else 0.0
        ret_hi = float(np.mean(r_b1["u_kjoint"][m_b1] > tau_c)) if np.any(m_b1) else 0.0
        obj = 0.5 * (dev_fpr + dr_fpr) + 0.5 * sh_fpr + 0.5 * (1.0 - ret_lo) + 1.0 * (1.0 - ret_hi)
        row = {
            "eig_floor_flow": ef_f,
            "tau_0_flow48": float(ref_cand.tau_0),
            "temp_tau_kjoint_n0fit": float(tau_c),
            "dev_fpr": dev_fpr,
            "drift_fpr": dr_fpr,
            "perm_5sd_adapt_fpr": sh_fpr,
            "subtle_ret_07sd": ret_lo,
            "subtle_ret_10sd": ret_hi,
            "obj": float(obj),
        }
        ef_sweep.append(row)
        if best_ef is None or obj < best_ef[0]:
            best_ef = (obj, row)

    assert best_ef is not None
    ef_sel = float(best_ef[1]["eig_floor_flow"])
    ref_flow48 = _fit_flow48_ref(pc_h6f["flow_mu_pkt"], pc_h6c["flow_mu_pkt"], float(flow_whiten_alpha), ef_sel, float(n_uniq_h6f), f3m)
    ref_flow48.save_npz(art_out / "f3_flow48_edge_ref_v52.npz")

    # 5. One-shot final calibration of tau_kjoint on N2_cal + audit-only N2_holdout
    r_nc = _replay_edge_joint(pc["N2_cal"], ref_flow48, ref_flow_rec, f3m, dm, kish_f_max)
    r_nh = _replay_edge_joint(pc["N2_holdout"], ref_flow48, ref_flow_rec, f3m, dm, kish_f_max)
    k_t = max(1, int(round(float(alpha) * len(r_nc["u_kjoint"]))))
    cal_kj = calibrate_tail_threshold(r_nc["u_kjoint"], k_t, float(alpha))
    tau_kjoint = float(cal_kj["tau"])
    if not math.isfinite(tau_kjoint):
        raise ValueError(f"Non-finite tau_kjoint={tau_kjoint}")
    ho_fpr = float(np.mean(r_nh["u_kjoint"] > tau_kjoint))

    art_hashes = {}
    for fn in ("source_normalizer_v50.npz", "sim_metric_v50.npz", "f3_flow48_edge_ref_v52.npz", "f3_flow_rec_edge_ref_v52.npz", "f3_rec_at_1d_ref_v50.npz"):
        art_hashes[fn] = sha256_file(art_out / fn)
    for fn in ONNX_DEPLOY_FILES:
        art_hashes[f"fp32/{fn}"] = sha256_file(fp32_out / fn)

    summary = {
        "schema_version": "dual_v531_research_fit_v1",
        "created_at_utc": utc_now_iso(),
        "prepare_slice_mode": prep["slice_mode"],
        "split_independence_contract": {
            "selection_temp_cal_split": "N0_fit",
            "selection_eval_split": "N0_dev",
            "final_cal_split": "N2_cal",
            "final_cal_touch_count": 1,
            "audit_split": "N2_holdout",
            "audit_touch_count": 1,
        },
        "h6_fit_stats": {
            "n_packets": pc_h6f["n_packets"],
            "n_windows": pc_h6f["n_windows"],
            "n_flow_window_units": n_uniq_h6f,
        },
        "flow_whiten_alpha": float(flow_whiten_alpha),
        "eig_floor_flow_sweep": ef_sweep,
        "selected_eig_floor_flow": ef_sel,
        "kish_f_max": None if kish_f_max is None else float(kish_f_max),
        "tau_kjoint": tau_kjoint,
        "cal_kjoint": cal_kj,
        "audit_n2_holdout_fpr": ho_fpr,
        "artifact_hashes": art_hashes,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "FIT_SUMMARY.json", summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fit Dual AT references and calibrate tau_kjoint strictly on Edge")
    ap.add_argument("--prepare-dir", type=Path, required=True)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--flow-whiten-alpha", type=float, default=0.05)
    ap.add_argument("--eig-floor-grid", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25, 0.35, 0.50])
    ap.add_argument("--flow-rec-var-floor", type=float, default=0.05)
    ap.add_argument("--flow-rec-var-ceil", type=float, default=25.0)
    ap.add_argument("--rec-eps", type=float, default=1e-8)
    ap.add_argument("--kish-f-max", type=float, default=None)
    args = ap.parse_args(argv)

    summary = run_fit_calibrate(
        prepare_dir=args.prepare_dir,
        train_dir=args.train_dir,
        out_dir=args.out,
        alpha=args.alpha,
        flow_whiten_alpha=args.flow_whiten_alpha,
        eig_floor_grid=args.eig_floor_grid,
        flow_rec_var_floor=args.flow_rec_var_floor,
        flow_rec_var_ceil=args.flow_rec_var_ceil,
        rec_eps=args.rec_eps,
        kish_f_max=args.kish_f_max,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
