# -*- coding: utf-8 -*-
"""Standalone post-unzip package verifier for Dual V5.3.1 Deployment Clean (PC & Raspberry Pi 4)."""
import ast
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BANNED_TOKENS = (
    "1883", "8883", "502", "mqtt", "modbus", "coap", "ctx.sim_",
    "BehaviorScorer", "definite_attack", "eefp", "preserve_unverified",
    "refresh_stride", "min_deep_W_for_s1",
    "24h", "p26_benign_24h", "blind_24h", "capture_24h", "ras4",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    lock_p = HERE / "RELEASE_LOCK.json"
    assert lock_p.is_file(), f"Missing {lock_p}"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    assert lock.get("schema_version") == "dual_v531_release_lock_v1"

    # 1. Verify EVERY locked package file hash (all .py + artifacts + manifest + requirements)
    checked = 0
    for rel, exp_sha in lock["package_file_hashes"].items():
        fp = HERE / rel
        assert fp.is_file(), f"Missing file: {rel}"
        act = sha256_file(fp)
        assert act == exp_sha, f"SHA-256 mismatch for {rel}: {act} != {exp_sha}"
        checked += 1

    # 2. AST rule-free & schedule-free audit of runtime code
    rt_dir = HERE / "dual_v531_runtime"
    violations = []
    rt_files = sorted(p for p in rt_dir.rglob("*.py") if "__pycache__" not in p.parts)
    for p in rt_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in (1883, 8883, 502):
                violations.append(f"{p.name}: port {node.value}")
        low = src.lower()
        for tok in BANNED_TOKENS:
            if tok in ("mqtt", "ctx.sim_"):
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Name, ast.Attribute)):
                        nm = node.id if isinstance(node, ast.Name) else node.attr
                        if tok.replace(".", "") in nm.lower():
                            violations.append(f"{p.name}: id {nm}")
            elif tok.isdigit():
                continue
            elif tok.lower() in low:
                violations.append(f"{p.name}: tok {tok}")
    assert not violations, f"AST violations: {violations}"

    # 3. Verify runtime loads BOTH fp32 and q8_0_w8a32 bundles + memory metric probe
    from dual_v531_runtime.artifacts import load_runtime_bundle
    from dual_v531_runtime.processor import DEPLOYMENT_MODES, get_memory_metrics

    assert DEPLOYMENT_MODES == ("kish-dual-joint", "kish-dual-ee-s2"), f"Unexpected modes: {DEPLOYMENT_MODES}"
    b_q = load_runtime_bundle(HERE / "artifacts", precision="q8_0_w8a32", ort_threads=1)
    b_f = load_runtime_bundle(HERE / "artifacts", precision="fp32", ort_threads=1)
    mem = get_memory_metrics()
    assert mem["peak_rss_mib"] is not None and mem["peak_rss_mib"] > 0.0
    if os.name != "nt" and Path("/proc/self/status").is_file():
        assert mem["peak_rss_source"] == "linux_proc_VmHWM", f"Expected linux_proc_VmHWM, got {mem['peak_rss_source']}"

    import numpy as np, onnxruntime as ort, scipy
    rep = {
        "schema_version": "dual_v531_verify_package_v1",
        "passed": True,
        "host": {
            "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "onnxruntime": ort.__version__,
        },
        "files_verified": checked,
        "ast_files_checked": len(rt_files),
        "ast_violations": 0,
        "deployment_modes": list(DEPLOYMENT_MODES),
        "manifest_sha256": b_q["manifest_sha256"],
        "tau_kjoint": b_q["tau_kjoint"],
        "memory_probe": mem,
    }
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
