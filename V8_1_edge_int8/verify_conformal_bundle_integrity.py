# -*- coding: utf-8 -*-
"""Reusable regression verifier for Conformal EEFP MANIFEST.json SHA-256 bundle integrity.

Verifies BOTH `V8_1_edge_int8` and `V8_1Exp` (including standalone runtime copies with NO
`reports/` directory):
  1. Valid 2-precision bundle (`fp32` + `int8_ptq_mixed`) under both precisions (4 ONNX verified).
  2. Valid 1-precision Pi-style bundle (`fp32` only) under `fp32` (2 ONNX verified); fails under `int8_ptq_mixed`.
  3. Missing `MANIFEST.json` rejected BEFORE unpickling (`FileNotFoundError`).
  4. Missing `models/` directory rejected (`FileNotFoundError`).
  5. Missing single ONNX head (`eefp_exit2_conformal.onnx`) rejected (`FileNotFoundError`).
  6. Legacy ONNX heads in sibling `models/fp32/` rejected BEFORE `OnnxRunner`/inference (both with and without `MANIFEST.json`).
  7. Swapped Exit-1 <-> Exit-2 ONNX heads rejected (`ValueError`) BEFORE `OnnxRunner`.
  8. Wrong precision ONNX (`int8_ptq_mixed` copied into `models/fp32/`) rejected (`ValueError`) BEFORE `OnnxRunner`.
  9. Uncertified precision (`int8_dynamic`) rejected (`ValueError`) BEFORE `OnnxRunner`.
  10. Tampered `.pkl` bytes rejected (`ValueError`) BEFORE `load_portable` is invoked.
  11. Renamed Strict `.pkl` without `MANIFEST.json` rejected (`FileNotFoundError`, anti-bypass).
  12. Legacy default `eefp_conformal.pkl` remains loadable for backward compatibility.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _copy_valid_bundle(src_dir: Path, dst_dir: Path, precisions=('fp32', 'int8_ptq_mixed')):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / 'eefp_conformal_strict_pure_ai.pkl', dst_dir / 'eefp_conformal_strict_pure_ai.pkl')
    shutil.copy2(src_dir / 'MANIFEST.json', dst_dir / 'MANIFEST.json')
    for prec in precisions:
        p_dst = dst_dir / 'models' / prec
        p_dst.mkdir(parents=True, exist_ok=True)
        for hn in ('eefp_exit1_conformal.onnx', 'eefp_exit2_conformal.onnx'):
            shutil.copy2(src_dir / 'models' / prec / hn, p_dst / hn)


def _run_module_suite(module_root: Path, label: str, work: Path) -> dict:
    """Run all positive/negative checks in a fresh subprocess targeting a standalone copy without reports/."""
    # Copy only runtime/ into a standalone directory so reports/ does not exist anywhere above it.
    standalone = work / f'standalone_{label}'
    if standalone.exists():
        shutil.rmtree(standalone)
    shutil.copytree(module_root / 'runtime', standalone / 'runtime', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    cfg_src = module_root / 'config.yaml'
    if cfg_src.is_file():
        shutil.copy2(cfg_src, standalone / 'config.yaml')
    assert not (standalone / 'reports').exists()

    legacy_models_src = (
        (standalone / 'runtime' / 'models')
        if (standalone / 'runtime' / 'models' / 'fp32' / 'eefp_exit1_conformal.onnx').is_file()
        else (EDGE_ROOT / 'runtime' / 'models')
    )
    driver = f'''
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, r"{standalone}")
os.environ["V8_ORT_THREADS"] = "1"
import runtime.early_exit.conformal_eefp as ce
from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor

src = Path(r"{standalone}") / "runtime" / "artifacts" / "eefp_strict_pure_ai"
legacy_models = Path(r"{legacy_models_src}")
cases_dir = Path(r"{work}") / "cases_{label}"
cases_dir.mkdir(parents=True, exist_ok=True)

orig_load = ce.load_portable
orig_onnx = ce.OnnxRunner
load_calls = 0
onnx_calls = 0
def spy_load(*a, **kw):
    global load_calls
    load_calls += 1
    return orig_load(*a, **kw)
def spy_onnx(*a, **kw):
    global onnx_calls
    onnx_calls += 1
    return orig_onnx(*a, **kw)
ce.load_portable = spy_load
ce.OnnxRunner = spy_onnx

def reset_spies():
    global load_calls, onnx_calls
    load_calls = 0
    onnx_calls = 0

def make_bundle(name, precs=("fp32", "int8_ptq_mixed"), with_manifest=True):
    d = cases_dir / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy2(src / "eefp_conformal_strict_pure_ai.pkl", d / "eefp_conformal_strict_pure_ai.pkl")
    if with_manifest:
        shutil.copy2(src / "MANIFEST.json", d / "MANIFEST.json")
    for p in precs:
        pd = d / "models" / p
        pd.mkdir(parents=True)
        for hn in ("eefp_exit1_conformal.onnx", "eefp_exit2_conformal.onnx"):
            shutil.copy2(src / "models" / p / hn, pd / hn)
    return d

def expect_err(name, fn, exc_cls, needle, require_no_onnx=True, require_no_load=False):
    reset_spies()
    try:
        fn()
    except exc_cls as e:
        ok = needle.lower() in str(e).lower()
        if require_no_onnx and onnx_calls != 0:
            return {{"name": name, "passed": False, "detail": f"OnnxRunner called {{onnx_calls}} times before reject: {{e}}"}}
        if require_no_load and load_calls != 0:
            return {{"name": name, "passed": False, "detail": f"load_portable called {{load_calls}} times before reject: {{e}}"}}
        return {{"name": name, "passed": ok, "detail": f"{{type(e).__name__}}: {{e}}"}}
    except Exception as e:
        return {{"name": name, "passed": False, "detail": f"Wrong exc {{type(e).__name__}}: {{e}}"}}
    return {{"name": name, "passed": False, "detail": "Expected error but succeeded"}}

checks = []
# 1. Valid 2-precision bundle under fp32 and int8_ptq_mixed
b2 = make_bundle("valid_2prec")
for prec in ("fp32", "int8_ptq_mixed"):
    os.environ["V8_PRECISION"] = prec
    reset_spies()
    pred = ConformalEEFPPredictor(b2 / "eefp_conformal_strict_pure_ai.pkl")
    checks.append({{
        "name": f"valid_2prec_{{prec}}",
        "passed": len(pred.verified_onnx_sha256) == 4 and pred.manifest_sha256 is not None,
        "detail": f"verified={{len(pred.verified_onnx_sha256)}} onnx_calls={{onnx_calls}}",
    }})

# 2. Valid 1-precision Pi-style bundle (fp32 only)
b1 = make_bundle("valid_1prec_pi", precs=("fp32",))
os.environ["V8_PRECISION"] = "fp32"
reset_spies()
pred1 = ConformalEEFPPredictor(b1 / "eefp_conformal_strict_pure_ai.pkl")
checks.append({{
    "name": "valid_1prec_pi_fp32",
    "passed": len(pred1.verified_onnx_sha256) == 2 and all(k.startswith("models/fp32/") for k in pred1.verified_onnx_sha256),
    "detail": f"verified={{sorted(pred1.verified_onnx_sha256)}}",
}})
os.environ["V8_PRECISION"] = "int8_ptq_mixed"
checks.append(expect_err(
    "pi_1prec_missing_int8_rejected",
    lambda: ConformalEEFPPredictor(b1 / "eefp_conformal_strict_pure_ai.pkl"),
    FileNotFoundError, "missing required onnx head", require_no_onnx=True, require_no_load=True,
))

# 3. Missing MANIFEST.json (even when models/ exists)
os.environ["V8_PRECISION"] = "fp32"
b_noman = make_bundle("no_manifest", with_manifest=False)
checks.append(expect_err(
    "missing_manifest_rejected_before_unpickle",
    lambda: ConformalEEFPPredictor(b_noman / "eefp_conformal_strict_pure_ai.pkl"),
    FileNotFoundError, "manifest.json", require_no_onnx=True, require_no_load=True,
))

# 4. Missing models/ dir
b_nomod = make_bundle("no_models_dir", precs=())
checks.append(expect_err(
    "missing_models_dir_rejected",
    lambda: ConformalEEFPPredictor(b_nomod / "eefp_conformal_strict_pure_ai.pkl"),
    FileNotFoundError, "models/", require_no_onnx=True, require_no_load=True,
))

# 5. Missing single ONNX head
b_miss2 = make_bundle("missing_exit2")
(b_miss2 / "models" / "fp32" / "eefp_exit2_conformal.onnx").unlink()
checks.append(expect_err(
    "missing_single_head_rejected",
    lambda: ConformalEEFPPredictor(b_miss2 / "eefp_conformal_strict_pure_ai.pkl"),
    FileNotFoundError, "eefp_exit2_conformal.onnx", require_no_onnx=True, require_no_load=True,
))

# 6. Legacy ONNX heads in sibling models/fp32/ (test_matching_models scenario)
b_leg_no_man = make_bundle("legacy_sibling_no_manifest", precs=("fp32",), with_manifest=False)
for hn in ("eefp_exit1_conformal.onnx", "eefp_exit2_conformal.onnx"):
    shutil.copy2(legacy_models / "fp32" / hn, b_leg_no_man / "models" / "fp32" / hn)
checks.append(expect_err(
    "legacy_onnx_no_manifest_rejected",
    lambda: ConformalEEFPPredictor(b_leg_no_man / "eefp_conformal_strict_pure_ai.pkl"),
    FileNotFoundError, "manifest.json", require_no_onnx=True, require_no_load=True,
))
b_leg_man = make_bundle("legacy_sibling_with_manifest", precs=("fp32", "int8_ptq_mixed"), with_manifest=True)
for hn in ("eefp_exit1_conformal.onnx", "eefp_exit2_conformal.onnx"):
    shutil.copy2(legacy_models / "fp32" / hn, b_leg_man / "models" / "fp32" / hn)
checks.append(expect_err(
    "legacy_onnx_with_manifest_rejected_before_onnx",
    lambda: ConformalEEFPPredictor(b_leg_man / "eefp_conformal_strict_pure_ai.pkl"),
    ValueError, "integrity mismatch", require_no_onnx=True, require_no_load=True,
))

# 7. Swapped Exit 1 <-> Exit 2 ONNX
b_swap = make_bundle("swapped_heads")
shutil.copy2(src / "models" / "fp32" / "eefp_exit2_conformal.onnx", b_swap / "models" / "fp32" / "eefp_exit1_conformal.onnx")
shutil.copy2(src / "models" / "fp32" / "eefp_exit1_conformal.onnx", b_swap / "models" / "fp32" / "eefp_exit2_conformal.onnx")
checks.append(expect_err(
    "swapped_exit1_exit2_rejected",
    lambda: ConformalEEFPPredictor(b_swap / "eefp_conformal_strict_pure_ai.pkl"),
    ValueError, "integrity mismatch", require_no_onnx=True, require_no_load=True,
))

# 8. Wrong precision ONNX placed into models/fp32/
b_wprec = make_bundle("wrong_precision_onnx")
shutil.copy2(src / "models" / "int8_ptq_mixed" / "eefp_exit1_conformal.onnx", b_wprec / "models" / "fp32" / "eefp_exit1_conformal.onnx")
checks.append(expect_err(
    "wrong_precision_onnx_rejected",
    lambda: ConformalEEFPPredictor(b_wprec / "eefp_conformal_strict_pure_ai.pkl"),
    ValueError, "integrity mismatch", require_no_onnx=True, require_no_load=True,
))

# 9. Uncertified active precision
os.environ["V8_PRECISION"] = "int8_dynamic"
checks.append(expect_err(
    "uncertified_precision_rejected",
    lambda: ConformalEEFPPredictor(b2 / "eefp_conformal_strict_pure_ai.pkl"),
    ValueError, "not certified", require_no_onnx=True, require_no_load=True,
))
os.environ["V8_PRECISION"] = "fp32"

# 10. Tampered pkl bytes rejected BEFORE load_portable
b_tamp = make_bundle("tampered_pkl")
p_tamp = b_tamp / "eefp_conformal_strict_pure_ai.pkl"
p_tamp.write_bytes(p_tamp.read_bytes() + b"X")
checks.append(expect_err(
    "tampered_pkl_rejected_before_unpickle",
    lambda: ConformalEEFPPredictor(p_tamp),
    ValueError, "before unpickle", require_no_onnx=True, require_no_load=True,
))

# 11. Renamed Strict pkl without MANIFEST.json (anti-bypass)
b_ren = cases_dir / "renamed_no_manifest"
b_ren.mkdir(parents=True)
p_ren = b_ren / "custom_renamed_head.pkl"
shutil.copy2(src / "eefp_conformal_strict_pure_ai.pkl", p_ren)
shutil.copytree(src / "models", b_ren / "models")
checks.append(expect_err(
    "renamed_strict_without_manifest_rejected",
    lambda: ConformalEEFPPredictor(p_ren),
    FileNotFoundError, "manifest.json", require_no_onnx=True, require_no_load=False,
))

# 12. Legacy default eefp_conformal.pkl compatibility
leg_def = Path(r"{standalone}") / "runtime" / "artifacts" / "eefp_conformal.pkl"
if leg_def.is_file():
    reset_spies()
    os.environ["V8_PRECISION"] = "int8_ptq_mixed"
    lp = ConformalEEFPPredictor()
    checks.append({{
        "name": "legacy_default_compatible",
        "passed": lp.manifest_sha256 is None and lp.artifact_version != "",
        "detail": f"version={{lp.artifact_version}}",
    }})

print(json.dumps({{"label": "{label}", "checks": checks}}))
'''
    proc = subprocess.run([sys.executable, '-B', '-c', driver], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Subprocess failed for {label}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    res = json.loads(last_line)
    shutil.rmtree(standalone, ignore_errors=True)
    shutil.rmtree(work / f'cases_{label}', ignore_errors=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    modules = [('edge', EDGE_ROOT)]
    exp_root = REPO_ROOT / 'V8_1Exp'
    if (exp_root / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai' / 'MANIFEST.json').is_file():
        modules.append(('exp', exp_root))

    all_checks = []
    summaries = {}
    for label, mroot in modules:
        res = _run_module_suite(mroot, label, out)
        summaries[label] = res['checks']
        for c in res['checks']:
            tag = f"{label}:{c['name']}"
            all_checks.append({'name': tag, 'passed': c['passed'], 'detail': c['detail']})
            print(f"[{'PASS' if c['passed'] else 'FAIL'}] {tag} — {c['detail']}", flush=True)

    n_pass = sum(1 for c in all_checks if c['passed'])
    n_fail = len(all_checks) - n_pass
    rep = {
        'schema': 'conformal_bundle_integrity_verify_v1',
        'total_checks': len(all_checks),
        'passed': n_pass,
        'failed': n_fail,
        'modules': summaries,
    }
    (out / 'CONFORMAL_BUNDLE_INTEGRITY_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    if n_fail:
        print(f'[FAIL] verify_conformal_bundle_integrity.py: {n_fail}/{len(all_checks)} FAILED', flush=True)
        return 1
    print(f'[PASS] verify_conformal_bundle_integrity.py: {n_pass}/{len(all_checks)} checks PASSED', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
