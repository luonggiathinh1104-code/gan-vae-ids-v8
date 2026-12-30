# -*- coding: utf-8 -*-
"""Stage 4 — Block-wise Q8_0 (W8A32, block_size=16) ONNX quantization & DUAL_V531_MANIFEST.json builder.

Ported faithfully from Dual V5.3 Q8_0 and Dual V5.3.1 Deployment Clean.
Quantization contract:
  8-bit block-wise weight compression (W8A32, block_size=16) with FP32 per-block scales and
  runtime dequantization to FP32 arithmetic (NOT integer W8A8 execution).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    COMMON_ARTIFACT_FILES,
    ONNX_DEPLOY_FILES,
    import_dual_v531_runtime,
    ort_run_batched,
    sha256_file,
    utc_now_iso,
    write_json,
)
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def quantize_weight_q8_0(w: np.ndarray, block_size: int = 16):
    flat = w.astype(np.float32, copy=False).reshape(-1)
    n = int(flat.size)
    rem = n % block_size
    pad = (block_size - rem) if rem else 0
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant", constant_values=0.0)
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q8 = np.clip(np.round(blocks / scales), -127, 127).astype(np.int8)
    return q8, scales, n


def convert_model_to_q8_0_unicode_safe(src_path: Path, dst_path: Path, block_size: int = 16) -> dict:
    model = onnx.load_from_string(Path(src_path).read_bytes())
    graph = model.graph
    new_inits = []
    deq_nodes = []
    replaced = {}
    n_quant_tensors = 0
    n_quant_params = 0

    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.ndim == 2 and arr.dtype == np.float32:
            q8, scales, n_orig = quantize_weight_q8_0(arr, block_size)
            q8_n = f"{init.name}_q8"
            sc_n = f"{init.name}_q8s"
            sh_n = f"{init.name}_orig_shape"
            q8f_n = f"{init.name}_q8f"
            q8m_n = f"{init.name}_q8m"
            deq_n = f"{init.name}_deq"
            new_inits.append(numpy_helper.from_array(q8, name=q8_n))
            new_inits.append(numpy_helper.from_array(scales, name=sc_n))
            new_inits.append(numpy_helper.from_array(np.asarray(arr.shape, dtype=np.int64), name=sh_n))
            deq_nodes.append(helper.make_node("Cast", [q8_n], [q8f_n], name=f"Cast_{init.name}", to=TensorProto.FLOAT))
            deq_nodes.append(helper.make_node("Mul", [q8f_n, sc_n], [q8m_n], name=f"Mul_{init.name}"))
            if int(q8.size) == n_orig:
                deq_nodes.append(helper.make_node("Reshape", [q8m_n, sh_n], [deq_n], name=f"Reshape_{init.name}"))
            else:
                flat_sh = f"{init.name}_flat_shape"
                slice_out = f"{init.name}_q8slice"
                s0, e0 = f"{init.name}_s0", f"{init.name}_e0"
                new_inits.append(numpy_helper.from_array(np.asarray([-1], dtype=np.int64), name=flat_sh))
                new_inits.append(numpy_helper.from_array(np.asarray([0], dtype=np.int64), name=s0))
                new_inits.append(numpy_helper.from_array(np.asarray([n_orig], dtype=np.int64), name=e0))
                deq_nodes.append(helper.make_node("Reshape", [q8m_n, flat_sh], [f"{init.name}_q8flat"], name=f"Flat_{init.name}"))
                deq_nodes.append(helper.make_node("Slice", [f"{init.name}_q8flat", s0, e0], [slice_out], name=f"Slice_{init.name}"))
                deq_nodes.append(helper.make_node("Reshape", [slice_out, sh_n], [deq_n], name=f"Reshape_{init.name}"))
            replaced[init.name] = deq_n
            n_quant_tensors += 1
            n_quant_params += n_orig
        else:
            new_inits.append(init)

    orig_nodes = list(graph.node)
    for node in orig_nodes:
        for i, inp in enumerate(node.input):
            if inp in replaced:
                node.input[i] = replaced[inp]

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    del graph.node[:]
    graph.node.extend(deq_nodes + orig_nodes)
    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(model.SerializeToString())
    return {
        "fp32_bytes": int(src_path.stat().st_size),
        "q80_bytes": int(dst_path.stat().st_size),
        "compression_ratio": round(src_path.stat().st_size / float(dst_path.stat().st_size), 3),
        "quantized_2d_tensors": n_quant_tensors,
        "quantized_params": n_quant_params,
    }


def _err_stats(a: np.ndarray, b: np.ndarray) -> dict:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    d = np.abs(a64 - b64)
    cos = float(np.sum(a64 * b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    return {"max_abs": round(float(np.max(d)), 6), "mean_abs": round(float(np.mean(d)), 6), "cosine": round(cos, 7)}


def run_quantize_q8_0(
    fit_dir: Path,
    out_dir: Path,
    block_size: int = 16,
    holdout_npz: Optional[Path] = None,
) -> dict:
    t0 = time.perf_counter()
    fit_dir = Path(fit_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    art_in = fit_dir / "artifacts"
    art_out = out_dir / "artifacts"
    fp32_out = art_out / "fp32"
    q80_out = art_out / "q8_0_w8a32"
    fp32_out.mkdir(parents=True, exist_ok=True)
    q80_out.mkdir(parents=True, exist_ok=True)

    fit_sum = json.loads((fit_dir / "FIT_SUMMARY.json").read_text(encoding="utf-8"))
    tau_kjoint = float(fit_sum["tau_kjoint"])
    kish_f_max = fit_sum.get("kish_f_max", None)

    for fn in COMMON_ARTIFACT_FILES:
        shutil.copy2(art_in / fn, art_out / fn)
    q80_stats = {}
    tot_fp32 = 0
    tot_q80 = 0
    for fn in ONNX_DEPLOY_FILES:
        src = art_in / "fp32" / fn
        shutil.copy2(src, fp32_out / fn)
        st = convert_model_to_q8_0_unicode_safe(fp32_out / fn, q80_out / fn, block_size=int(block_size))
        q80_stats[fn] = st
        tot_fp32 += st["fp32_bytes"]
        tot_q80 += st["q80_bytes"]

    file_entries = {}
    for fn in COMMON_ARTIFACT_FILES:
        fp = art_out / fn
        file_entries[fn] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}
    for prec in ("fp32", "q8_0_w8a32"):
        for fn in ONNX_DEPLOY_FILES:
            fp = art_out / prec / fn
            file_entries[f"{prec}/{fn}"] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}

    manifest = {
        "schema_version": "dual_v531_deploy_manifest_v1",
        "algorithm_version": "Dual-V5.3.1-Deployment-Clean-Q8_0-W8A32-Stage2-EE",
        "runtime_version": "5.3.1",
        "created_at_utc": utc_now_iso(),
        "quantization_description": (
            f"Block-wise 8-bit weight compression (Q8_0, W8A32, block_size={int(block_size)}) "
            "with FP32 per-block scales and runtime dequantization to FP32 arithmetic (NOT W8A8 integer execution)."
        ),
        "early_exit_description": (
            "Stage-2 mathematical lower-bound Decoder skip (log(1+T^2_lat) > tau_kjoint); "
            "Rec-AT update weight=0 for early-exited flows."
        ),
        "default_precision": "q8_0_w8a32",
        "supported_precisions": ["q8_0_w8a32", "fp32"],
        "default_mode": "kish-dual-ee-s2",
        "supported_modes": ["kish-dual-joint", "kish-dual-ee-s2"],
        "dual_deploy_v531": {"tau_kjoint": tau_kjoint, "kish_f_max": kish_f_max},
        "files": file_entries,
    }
    man_p = art_out / "DUAL_V531_MANIFEST.json"
    write_json(man_p, manifest)

    # Verify both bundles load through the untouched production runtime loader
    mods = import_dual_v531_runtime()
    b_f = mods["artifacts"].load_runtime_bundle(art_out, precision="fp32", ort_threads=1)
    b_q = mods["artifacts"].load_runtime_bundle(art_out, precision="q8_0_w8a32", ort_threads=1)

    if holdout_npz is not None and Path(holdout_npz).is_file():
        with np.load(Path(holdout_npz), allow_pickle=False) as z:
            x_raw = z["x_loc_raw"].astype(np.float32)
        x_in = ((np.log1p(x_raw) - b_f["norm_center"]) / b_f["norm_scale"]).astype(np.float32)
        fid_src = "holdout_npz"
    else:
        rng = np.random.Generator(np.random.PCG64(104))
        x_in = rng.normal(size=(512, 48)).astype(np.float32)
        fid_src = "synthetic_normal_512x48"

    def _run3(b):
        h1, z1 = ort_run_batched(b["sess_s1"], x_in, "input", ["h1", "z1"])
        mu = ort_run_batched(b["sess_tail"], h1, "h1", ["output"])[0]
        xh = ort_run_batched(b["sess_dec"], mu, "input", ["output"])[0]
        return z1, mu, xh

    z1_f, mu_f, xh_f = _run3(b_f)
    z1_q, mu_q, xh_q = _run3(b_q)
    fidelity = {
        "source": fid_src,
        "rows": int(len(x_in)),
        "z1_16d": _err_stats(z1_f, z1_q),
        "mu_48d": _err_stats(mu_f, mu_q),
        "xhat_48d": _err_stats(xh_f, xh_q),
    }

    summary = {
        "schema_version": "dual_v531_research_quant_v1",
        "created_at_utc": utc_now_iso(),
        "block_size": int(block_size),
        "manifest_sha256": sha256_file(man_p),
        "tau_kjoint": tau_kjoint,
        "q80_size_stats": q80_stats,
        "total_fp32_onnx_bytes": tot_fp32,
        "total_q80_onnx_bytes": tot_q80,
        "total_compression_ratio": round(tot_fp32 / float(tot_q80), 3),
        "numerical_fidelity": fidelity,
        "runtime_load_verified": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "QUANTIZATION_SUMMARY.json", summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Quantize Dual V5.3.1 ONNX graphs to Q8_0 (W8A32, block_size=16)")
    ap.add_argument("--fit-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--holdout-npz", type=Path, default=None)
    args = ap.parse_args(argv)

    summary = run_quantize_q8_0(
        fit_dir=args.fit_dir,
        out_dir=args.out,
        block_size=args.block_size,
        holdout_npz=args.holdout_npz,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
