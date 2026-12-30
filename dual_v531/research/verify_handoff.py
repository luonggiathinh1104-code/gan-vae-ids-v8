# -*- coding: utf-8 -*-
"""End-to-end verification harness for Dual V5.3.1 portable full-source handoff.

Verifies:
  1. Shipped deployment package integrity via dual_v531/verify_package.py (hash + LF + AST + deps).
  2. Static portability & scope audit of dual_v531/research/ (no private paths, no binaries/caches, no rules).
  3. Deterministic small Edge-only full-source pipeline smoke run:
       prepare_edge (smoke) -> train_ganvae48 -> fit_calibrate -> quantize_q8_0 -> 2x ids.py bit-exact parity.
  4. Runnable historical evaluation on shipped artifacts with pre-label hash lock:
       - exp_1_1b (exact integer parity: FP=335, TN=12677, scored=13012) + AT OFF vs ON (EE off) + warm-up.
       - mqtt_ids2020_260k (first 60,000 pkts, label 255 mask verified) + AT OFF vs ON (EE off) + warm-up.
"""
import argparse
import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    DATASETS_DIR,
    DUAL_V531_DIR,
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_PREDECESSOR_V53_SEAL_SHA256,
    SINGLE_THREAD_ENV,
    rel_or_name,
    utc_now_iso,
    write_json,
)
import numpy as np

FORBIDDEN_BINARY_SUFFIXES = {".pcap", ".pcapng", ".u8", ".onnx", ".npz", ".pt", ".pth", ".pkl", ".joblib", ".tar", ".gz", ".zip"}
FORBIDDEN_PY_STRINGS = (
    "d:\\", "d:/", "c:\\users", "v8_1_edge_int8/outputs",
    "admin@ras4", "p26_benign_24h", "blind_24h", "capture_24h",
    "behaviorscorer", "definite_attack", "preserve_unverified", "eefp",
)
FORBIDDEN_PORTS = (1883, 8883, 502)


def _static_audit() -> dict:
    py_files = []
    bad_files = []
    violations = []
    for p in sorted(HERE.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        if p.is_file():
            if p.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
                bad_files.append(p.relative_to(HERE).as_posix())
            if p.suffix.lower() == ".py":
                py_files.append(p)
                src = p.read_text(encoding="utf-8")
                low = src.lower()
                # Check raw bytes are LF
                if b"\r\n" in p.read_bytes():
                    violations.append(f"{p.name}: CRLF line ending")
                # Check forbidden strings (skip this verifier file's own constant definitions)
                if p.name != "verify_handoff.py":
                    for tok in FORBIDDEN_PY_STRINGS:
                        if tok in low:
                            violations.append(f"{p.name}: forbidden token {tok!r}")
                tree = ast.parse(src, filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in FORBIDDEN_PORTS:
                        if p.name != "verify_handoff.py":
                            violations.append(f"{p.name}: forbidden port {node.value}")
    assert not bad_files, f"Forbidden binary/cache files in dual_v531/research/: {bad_files}"
    assert not violations, f"Static audit violations: {violations}"
    return {"py_files_checked": len(py_files), "forbidden_binaries": 0, "violations": 0, "passed": True}


def _run_cmd(cmd: list, env: dict, label: str) -> subprocess.CompletedProcess:
    print(f"[RUN {label}] {' '.join(str(x) for x in cmd)}", flush=True)
    proc = subprocess.run([str(x) for x in cmd], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({label}, rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify portable full-source handoff for Dual V5.3.1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Choose a fresh --out directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(SINGLE_THREAD_ENV)
    py = sys.executable

    # 1. Verify shipped deployment package
    vp_cmd = [py, "-B", "-X", "utf8", "dual_v531/verify_package.py"]
    vp_proc = _run_cmd(vp_cmd, env, "verify_package")
    vp_json = json.loads(vp_proc.stdout)
    assert vp_json["passed"] is True and vp_json["ast_violations"] == 0
    assert vp_json["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    lock_json = json.loads((DUAL_V531_DIR / "RELEASE_LOCK.json").read_text(encoding="utf-8"))
    assert lock_json["predecessor_v53_seal_sha256"] == EXPECTED_PREDECESSOR_V53_SEAL_SHA256
    assert "threadpoolctl" in vp_json["dependencies"] and "dpkt" in vp_json["dependencies"]

    # 2. Static audit of dual_v531/research/
    audit_res = _static_audit()

    # 3. Deterministic smoke pipeline (Edge-only disjoint from eval)
    prep_dir = out_dir / "prepare"
    train_dir = out_dir / "train"
    fit_dir = out_dir / "fit"
    quant_dir = out_dir / "quant"
    smoke_r1 = out_dir / "smoke_ids_run1"
    smoke_r2 = out_dir / "smoke_ids_run2"

    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/prepare_edge.py",
        "--edge-dir", "datasets/train_benign_edge",
        "--slice-mode", "smoke",
        "--eval-edge-dir", "datasets/eval_4ds/edge",
        "--out", str(prep_dir),
    ], env, "prepare_edge")
    prep_sum = json.loads((prep_dir / "PREPARE_SUMMARY.json").read_text(encoding="utf-8"))
    assert prep_sum["all_overlaps_zero"] is True

    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/train_ganvae48.py",
        "--prepare-dir", str(prep_dir),
        "--out", str(train_dir),
        "--epochs", "6",
        "--min-epoch", "5",
        "--adv-start-epoch", "2",
        "--kl-warmup-epochs", "4",
        "--patience", "4",
        "--batch-size", "256",
        "--seed", "104",
        "--n-thin-train", "2",
        "--n-view-train", "1",
        "--n-thin-dev", "1",
        "--n-view-dev", "1",
        "--min-active-dims", "16",
    ], env, "train_ganvae48")
    tr_sum = json.loads((train_dir / "TRAIN_SUMMARY.json").read_text(encoding="utf-8"))
    assert tr_sum["onnx_parity"]["parity_ok"] is True
    assert tr_sum["param_update_deltas"]["discriminator_l2_delta"] > 1e-3

    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/fit_calibrate.py",
        "--prepare-dir", str(prep_dir),
        "--train-dir", str(train_dir),
        "--out", str(fit_dir),
        "--eig-floor-grid", "0.10", "0.25",
    ], env, "fit_calibrate")
    fit_sum = json.loads((fit_dir / "FIT_SUMMARY.json").read_text(encoding="utf-8"))
    assert math.isfinite(float(fit_sum["tau_kjoint"]))

    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/quantize_q8_0.py",
        "--fit-dir", str(fit_dir),
        "--out", str(quant_dir),
        "--block-size", "16",
        "--holdout-npz", str(prep_dir / "edge_slices" / "N2_holdout_v531.npz"),
    ], env, "quantize_q8_0")
    q_sum = json.loads((quant_dir / "QUANTIZATION_SUMMARY.json").read_text(encoding="utf-8"))
    assert q_sum["runtime_load_verified"] is True
    assert q_sum["total_compression_ratio"] > 2.0
    assert q_sum["numerical_fidelity"]["mu_48d"]["cosine"] > 0.99

    pcap_smoke = "datasets/exp_1_1b/lan_benign_blind_v2.pcap"
    for od, lbl in ((smoke_r1, "smoke_ids_r1"), (smoke_r2, "smoke_ids_r2")):
        _run_cmd([
            py, "-B", "-X", "utf8", "dual_v531/ids.py",
            "--artifacts-dir", str(quant_dir / "artifacts"),
            "--precision", "q8_0_w8a32",
            "--mode", "kish-dual-ee-s2",
            "--ort-threads", "1",
            "--pcap", pcap_smoke,
            "--limit-packets", "2000",
            "--out", str(od),
            "--no-traces",
        ], env, lbl)

    with np.load(smoke_r1 / "predictions.npz", allow_pickle=False) as z1, \
         np.load(smoke_r2 / "predictions.npz", allow_pickle=False) as z2:
        assert len(z1["pred"]) == 2000
        assert np.array_equal(z1["pred"], z2["pred"]), "Non-deterministic pred"
        assert np.array_equal(z1["exit_code"], z2["exit_code"]), "Non-deterministic exit_code"
        assert np.array_equal(z1["score_d_sq"], z2["score_d_sq"]), "Non-deterministic score_d_sq"

    # 4. Runnable historical evaluation checks using shipped dual_v531/artifacts
    eval_e11 = out_dir / "eval_exp11b"
    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/eval_historical.py",
        "--artifacts-dir", "dual_v531/artifacts",
        "--precision", "q8_0_w8a32",
        "--modes", "kish-dual-ee-s2", "kish-dual-joint",
        "--include-at-off",
        "--datasets", "exp_1_1b",
        "--out", str(eval_e11),
    ], env, "eval_exp11b")
    e11_rep = json.loads((eval_e11 / "EVALUATION_REPORT.json").read_text(encoding="utf-8"))
    assert (eval_e11 / "PREDICTIONS_LOCK.json").is_file()
    e11_s2 = e11_rep["results"]["kish-dual-ee-s2"]["exp_1_1b"]["overall"]
    assert e11_s2["scored"] == 13012 and e11_s2["tp"] == 0 and e11_s2["fp"] == 335 and e11_s2["tn"] == 12677 and e11_s2["fn"] == 0, (
        f"exp_1_1b shipped parity mismatch: {e11_s2}"
    )
    assert "exp_1_1b" in e11_rep["at_on_vs_off_ee_off"]

    eval_ids = out_dir / "eval_ids2020_60k"
    _run_cmd([
        py, "-B", "-X", "utf8", "dual_v531/research/eval_historical.py",
        "--artifacts-dir", "dual_v531/artifacts",
        "--precision", "q8_0_w8a32",
        "--modes", "kish-dual-ee-s2", "kish-dual-joint",
        "--include-at-off",
        "--datasets", "mqtt_ids2020_260k",
        "--limit-packets", "60000",
        "--out", str(eval_ids),
    ], env, "eval_ids2020_60k")
    ids_rep = json.loads((eval_ids / "EVALUATION_REPORT.json").read_text(encoding="utf-8"))
    assert (eval_ids / "PREDICTIONS_LOCK.json").is_file()
    y_ids_60k = np.fromfile(DATASETS_DIR / "eval_4ds" / "mqtt_ids2020_260k" / "evaluation_labels.u8", dtype=np.uint8)[:60000]
    exp_excl = int(np.sum(y_ids_60k == 255))
    ids_s2_res = ids_rep["results"]["kish-dual-ee-s2"]["mqtt_ids2020_260k"]
    assert ids_s2_res["excluded_label_255"] == exp_excl and exp_excl > 0
    for k in ("f1", "fpr", "recall", "mcc"):
        assert ids_s2_res["overall"][k] is not None and math.isfinite(float(ids_s2_res["overall"][k]))
    assert ids_s2_res["warmup"]["window_0"] is not None
    assert "mqtt_ids2020_260k" in ids_rep["at_on_vs_off_ee_off"]

    summary = {
        "schema_version": "dual_v531_verify_handoff_v1",
        "created_at_utc": utc_now_iso(),
        "passed": True,
        "out_dir": rel_or_name(out_dir),
        "verify_package": {
            "passed": vp_json["passed"],
            "files_verified": vp_json["files_verified"],
            "lf_checked_files": vp_json["lf_checked_files"],
            "ast_violations": vp_json["ast_violations"],
            "dependencies": vp_json["dependencies"],
        },
        "static_audit": audit_res,
        "smoke_pipeline": {
            "all_overlaps_zero": prep_sum["all_overlaps_zero"],
            "best_epoch": tr_sum["best_epoch"],
            "discriminator_l2_delta": round(tr_sum["param_update_deltas"]["discriminator_l2_delta"], 4),
            "onnx_split_vs_full_max_abs_diff": tr_sum["onnx_parity"]["stage1_tail_vs_full_max_abs_diff"],
            "selected_eig_floor_flow": fit_sum["selected_eig_floor_flow"],
            "tau_kjoint": fit_sum["tau_kjoint"],
            "q80_compression_ratio": q_sum["total_compression_ratio"],
            "q80_mu_48d_cosine": q_sum["numerical_fidelity"]["mu_48d"]["cosine"],
            "ids_2000_deterministic_bit_exact": True,
        },
        "historical_eval_checks": {
            "exp_1_1b_q80_ee_s2": e11_s2,
            "exp_1_1b_at_on_vs_off_ee_off": e11_rep["at_on_vs_off_ee_off"]["exp_1_1b"],
            "ids2020_60k_q80_ee_s2": ids_s2_res["overall"],
            "ids2020_60k_excluded_255": ids_s2_res["excluded_label_255"],
            "ids2020_60k_at_on_vs_off_ee_off": ids_rep["at_on_vs_off_ee_off"]["mqtt_ids2020_260k"],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "VERIFY_HANDOFF_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
