# -*- coding: utf-8 -*-
"""Manifest & multi-precision artifact loader for Dual V5.3.1 Deployment Clean (FP32 & Q8_0 W8A32)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .dual_engine_v51 import F3RecAT1DReference
from .f3_engine_v51 import GenericEdgeReference
from .features_v51 import SimilarityMetricV50

PRECISIONS = ("q8_0_w8a32", "fp32")
COMMON_FILES = (
    "source_normalizer_v50.npz",
    "sim_metric_v50.npz",
    "f3_flow48_edge_ref_v52.npz",
    "f3_flow_rec_edge_ref_v52.npz",
    "f3_rec_at_1d_ref_v50.npz",
)
ONNX_FILES = ("enc_stage1_exit1.onnx", "enc_tail.onnx", "decoder_fp32.onnx")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def make_ort_session(onnx_path: Path, ort_threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(ort_threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(Path(onnx_path).read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])


def load_runtime_bundle(artifacts_dir: Path, precision: str = "q8_0_w8a32", ort_threads: int = 1) -> dict:
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; expected one of {PRECISIONS}")
    ad = Path(artifacts_dir).resolve()
    mp = ad / "DUAL_V531_MANIFEST.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing manifest: {mp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    if man.get("schema_version") != "dual_v531_deploy_manifest_v1":
        raise ValueError(f"Unexpected manifest schema: {man.get('schema_version')!r}")

    files_meta = man["files"]
    hashes = {}
    for fn in COMMON_FILES:
        fp = ad / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing artifact: {fp}")
        act = sha256_file(fp)
        exp = str(files_meta[fn]["sha256"]).lower()
        if act != exp:
            raise ValueError(f"SHA-256 mismatch for {fn}: {act} != {exp}")
        hashes[fn] = act

    for fn in ONNX_FILES:
        rel = f"{precision}/{fn}"
        fp = ad / precision / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing ONNX artifact: {fp}")
        act = sha256_file(fp)
        exp = str(files_meta[rel]["sha256"]).lower()
        if act != exp:
            raise ValueError(f"SHA-256 mismatch for {rel}: {act} != {exp}")
        hashes[rel] = act

    with np.load(ad / "source_normalizer_v50.npz", allow_pickle=False) as zn:
        nc = zn["norm_center"].astype(np.float32).copy()
        ns = zn["norm_scale"].astype(np.float32).copy()

    cfg = man["dual_deploy_v531"]
    return {
        "manifest": man,
        "manifest_sha256": sha256_file(mp),
        "precision": precision,
        "artifact_hashes": hashes,
        "norm_center": nc,
        "norm_scale": ns,
        "sim_metric": SimilarityMetricV50.load_npz(ad / "sim_metric_v50.npz"),
        "ref_flow48": GenericEdgeReference.load_npz(ad / "f3_flow48_edge_ref_v52.npz"),
        "ref_flow_rec": F3RecAT1DReference.load_npz(ad / "f3_flow_rec_edge_ref_v52.npz"),
        "rec_ref": F3RecAT1DReference.load_npz(ad / "f3_rec_at_1d_ref_v50.npz"),
        "sess_s1": make_ort_session(ad / precision / "enc_stage1_exit1.onnx", ort_threads=ort_threads),
        "sess_tail": make_ort_session(ad / precision / "enc_tail.onnx", ort_threads=ort_threads),
        "sess_dec": make_ort_session(ad / precision / "decoder_fp32.onnx", ort_threads=ort_threads),
        "tau_kjoint": float(cfg["tau_kjoint"]),
        "kish_f_max": cfg.get("kish_f_max", None),
    }
