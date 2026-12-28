# -*- coding: utf-8 -*-
"""Verify GitHub reproducibility pipeline wiring for WinDisjoint 6-Split EEFP.

Checks (deterministic, non-zero exit on failure):
  1. `run_pipeline.py` wires `--stage train-t3` to `train_eefp_strict_pure_ai_clean6.py --install-runtime`,
     asserts loaded runtime SHA-256 against the freshly trained report, preserves `train-t3-legacy`
     separately, and exposes `eval-v853-strict`.
  2. `.github/workflows/full_end_to_end.yml` uploads `eefp_strict_pure_ai/**` and runs `eval-v853-strict`.
  3. `.github/workflows/run_pipeline.yml` exposes `train-t3-legacy` and `eval-v853-strict`.
  4. Live 500-pkt FP32 smoke inference (`run_v8_edge.py`) loads the exact released
     `T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227` artifact whose SHA-256 matches
     `EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json['exported_files']` (pkl + 2 FP32 ONNX heads).
  5. Regression Check A: `T2_mqtt_testbed/exp_1_3_locked/{packet_labels.u8,packet_type_ids.u8,flow_labels.csv}`
     exist and match `LOCK.json['artifacts']` SHA-256, and `datasets/exp_1_3/exp_1_3_wlan0.pcap` exists.
  6. Regression Check B: copying `eefp_conformal_strict_pure_ai.pkl` WITHOUT its sibling `models/`
     directory raises `FileNotFoundError` in `ConformalEEFPPredictor` (no silent ONNX fallback).
  7. Regression Check C: `eval_v853_strict_pure_ai_clean_eefp.py --in-repo-only --limit-per-file 100`
     completes end-to-end, passes `verify_v853_strict_pure_ai_clean_eefp.py`, and produces exact
     per-file `mqttset` ground-truth counts (`tp+fn == 500`, `tn+fp == 200`, `total == 700`).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'verify_pipeline_wiring'
EXP_VER = 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227'


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _find_demo_pcap() -> Path:
    cands = [
        REPO_ROOT / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
        REPO_ROOT / 'V7_early_exit' / 'SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117' / 'dataset' / 'gothx' / 'mqttset_repro_normal.pcapng',
    ]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f'No demo pcap found among: {cands}')


def _find_report() -> Path:
    cands = [
        EDGE_ROOT / 'outputs' / 'eefp_strict_pure_ai_clean6' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json',
        REPO_ROOT / 'reports' / 'receipts' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json',
    ]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f'No WinDisjoint report JSON found among: {cands}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--mode', choices=['release', 'trained'], default='release',
                    help='release: verify released runtime bundle; trained: require explicit --json and --artifact-dir (no auto-discovery or fallback)')
    ap.add_argument('--json', type=Path, default=None)
    ap.add_argument('--artifact-dir', type=Path, default=None)
    args = ap.parse_args()

    if args.mode == 'trained':
        if args.json is None or args.artifact_dir is None:
            print('[FAIL] --mode trained requires BOTH explicit --json and --artifact-dir (no silent fallback to release)', flush=True)
            return 2
        report_path = args.json.resolve()
        artifact_dir = args.artifact_dir.resolve()
    else:
        report_path = _find_report() if args.json is None else args.json.resolve()
        artifact_dir = (EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai') if args.artifact_dir is None else args.artifact_dir.resolve()

    fails, checks = [], 0

    def chk(cond: bool, msg: str):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    # 1-3: Static wiring checks (run when inside GitHub repo layout)
    rp_file = REPO_ROOT / 'run_pipeline.py'
    wf_full = REPO_ROOT / '.github' / 'workflows' / 'full_end_to_end.yml'
    wf_one = REPO_ROOT / '.github' / 'workflows' / 'run_pipeline.yml'
    if rp_file.is_file():
        rp_txt = rp_file.read_text(encoding='utf-8')
        chk('train_eefp_strict_pure_ai_clean6.py' in rp_txt, 'run_pipeline.py missing train_eefp_strict_pure_ai_clean6.py')
        chk('--artifact-mode' in rp_txt, 'run_pipeline.py missing --artifact-mode selector')
        chk('--install-trained-runtime' in rp_txt, 'run_pipeline.py missing opt-in --install-trained-runtime')
        chk('eval_v853_strict_windisjoint_trained' in rp_txt, 'run_pipeline.py missing separate trained eval output dir')
        chk('verify_label_alignment.py' in rp_txt, 'run_pipeline.py missing verify_label_alignment.py in verify-all')
        chk('verify_conformal_bundle_integrity.py' in rp_txt, 'run_pipeline.py missing verify_conformal_bundle_integrity.py in verify-all')
        chk('verify_eval_artifact_mode.py' in rp_txt, 'run_pipeline.py missing verify_eval_artifact_mode.py in verify-all')
        chk('verify_git_locked_bytes.py' in rp_txt, 'run_pipeline.py missing verify_git_locked_bytes.py in verify-all')
        chk('_verify_trained_windisjoint_loaded' in rp_txt, 'run_pipeline.py missing loaded SHA-256 verification')
        chk("'train-t3-legacy'" in rp_txt, 'run_pipeline.py missing separate train-t3-legacy stage')
        chk("'eval-v853-strict'" in rp_txt, 'run_pipeline.py missing eval-v853-strict stage')
    if wf_full.is_file():
        wf_txt = wf_full.read_text(encoding='utf-8')
        chk('eefp_strict_pure_ai/**' in wf_txt, 'full_end_to_end.yml missing eefp_strict_pure_ai/** upload')
        chk('eefp_strict_pure_ai_clean6_trained/**' in wf_txt, 'full_end_to_end.yml missing trained report upload')
        chk('- eval-v853-strict' in wf_txt, 'full_end_to_end.yml missing eval-v853-strict matrix job')
        chk('--stage eval-v853-strict --artifact-mode trained' in wf_txt, 'full_end_to_end.yml missing trained eval-v853-strict step')
        chk('verify_release_vs_trained_split.py' in wf_txt, 'full_end_to_end.yml missing verify_release_vs_trained_split.py step')
    if wf_one.is_file():
        wo_txt = wf_one.read_text(encoding='utf-8')
        chk('- train-t3-legacy' in wo_txt, 'run_pipeline.yml missing train-t3-legacy option')
        chk('- eval-v853-strict' in wo_txt, 'run_pipeline.yml missing eval-v853-strict option')
        chk("inputs.artifact_mode == 'trained'" in wo_txt and 'python run_pipeline.py --stage train-t3' in wo_txt,
            'run_pipeline.yml missing trained EEFP preparation step for artifact_mode=trained')

    # 4: Live 500-pkt FP32 smoke load verifying exact SHA-256 of pkl + 2 FP32 ONNX heads + MANIFEST.json
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    smoke_dir = out / 'smoke'
    no_freeze = out / '_no_freeze_absent.flag'
    pcap = _find_demo_pcap()
    chk(report_path.is_file(), f'Missing report JSON: {report_path}')
    if not report_path.is_file():
        print(f'[FAIL] {fails[-1]}', flush=True)
        return 1
    rep = json.loads(report_path.read_text(encoding='utf-8'))
    exported = rep['exported_files']
    target_pkl = artifact_dir / 'eefp_conformal_strict_pure_ai.pkl'
    chk(target_pkl.is_file(), f'Missing target pkl: {target_pkl}')
    chk((artifact_dir / 'MANIFEST.json').is_file(), f'Missing MANIFEST.json in {artifact_dir}')

    cmd = [
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', 'fp32', '--ort-threads', '1',
        '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
        '--limit-per-file', '500',
        '--freeze-marker', str(no_freeze),
        '--pcap', str(pcap),
        '--out', str(smoke_dir),
    ]
    if args.mode == 'trained':
        cmd.extend(['--eefp-model', str(target_pkl)])
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    summ = json.loads((smoke_dir / 'summary.json').read_text(encoding='utf-8'))
    cfg = json.loads((smoke_dir / 'config.json').read_text(encoding='utf-8'))

    chk(summ.get('eefp_artifact_version') == EXP_VER, f"Bad loaded version: {summ.get('eefp_artifact_version')}")
    chk(summ.get('pure_ai') is True and summ.get('strict_pure_ai') is True, 'Expected pure_ai=True & strict_pure_ai=True')
    loaded_pkl = Path(summ['eefp_artifact_path']).resolve()
    chk(loaded_pkl == target_pkl.resolve(), f'Loaded pkl path mismatch: {loaded_pkl} != {target_pkl.resolve()}')
    chk(loaded_pkl.is_file() and _sha256(loaded_pkl) == exported['eefp_conformal_strict_pure_ai.pkl']['sha256'],
        f'Loaded pkl SHA mismatch: {loaded_pkl}')
    verified_onnx = cfg.get('eefp_verified_onnx_sha256', {})
    for rel_key in ('models/fp32/eefp_exit1_conformal.onnx', 'models/fp32/eefp_exit2_conformal.onnx'):
        chk(verified_onnx.get(rel_key) == exported[rel_key]['sha256'],
            f'Verified ONNX SHA mismatch for {rel_key}: {verified_onnx.get(rel_key)} != {exported[rel_key]["sha256"]}')

    # 5: Regression Check A — exp_1_1b, exp_1_2b, exp_1_3 LOCK completeness & PCAP presence
    for lock_sub, req_arts, pcap_rel in [
        (
            'exp_1_1b_lan_benign_blind_locked',
            ('packet_labels.u8', 'packet_type_ids.u8', 'flow_labels.csv', 'sample_50_flows_audit.csv'),
            'datasets/exp_1_1b/lan_benign_blind_v2.pcap',
        ),
        (
            'exp_1_2b_interleaved_blind_locked',
            ('attack_log.csv', 'packet_labels.u8', 'packet_type_ids.u8', 'flow_labels.csv', 'sample_50_flows_audit.csv'),
            'datasets/exp_1_2b/interleaved_blind_v2.pcap',
        ),
        (
            'exp_1_3_locked',
            ('attack_log.csv', 'benign_5tuples.json', 'packet_labels.u8', 'packet_type_ids.u8', 'flow_labels.csv', 'sample_50_flows_audit.csv'),
            'datasets/exp_1_3/exp_1_3_wlan0.pcap',
        ),
    ]:
        ld = REPO_ROOT / 'T2_mqtt_testbed' / lock_sub
        if (ld / 'LOCK.json').is_file():
            lk = json.loads((ld / 'LOCK.json').read_text(encoding='utf-8'))
            for fn in req_arts:
                fp = ld / fn
                exp_sha = lk.get('artifacts', {}).get(fn)
                chk(fp.is_file() and exp_sha is not None and _sha256(fp) == exp_sha,
                    f'{lock_sub} missing or SHA mismatch: {fn}')
            pp = REPO_ROOT / pcap_rel
            if pp.parent.is_dir():
                exp_p_sha = lk['inputs_pcaps'][0]['sha256']
                chk(pp.is_file() and _sha256(pp) == exp_p_sha, f'Missing or SHA mismatch: {pcap_rel}')

    # 6: Regression Check B — .pkl without sibling models/ must raise FileNotFoundError
    iso_dir = out / 'isolated_pkl_only'
    iso_dir.mkdir(parents=True, exist_ok=True)
    iso_pkl = iso_dir / 'eefp_conformal_strict_pure_ai.pkl'
    shutil.copy2(loaded_pkl, iso_pkl)
    if str(EDGE_ROOT) not in sys.path:
        sys.path.insert(0, str(EDGE_ROOT))
    from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
    raised_fnf = False
    try:
        ConformalEEFPPredictor(iso_pkl)
    except FileNotFoundError:
        raised_fnf = True
    chk(raised_fnf, 'ConformalEEFPPredictor did NOT raise FileNotFoundError when sibling models/ was missing')

    # 7: Regression Check C — --in-repo-only --limit-per-file 100 exact multi-PCAP label alignment
    t4_archive = REPO_ROOT / 'datasets' / 't4_blind_8h' / 't4_blind_8h_locked_dataset.tar.gz'
    t4_extract_dir = REPO_ROOT / 'outputs' / 't4_blind_8h_data'
    extracted_here = False
    if t4_archive.is_file() and (REPO_ROOT / 'datasets' / 'eval_4ds').is_dir():
        try:
            if not (t4_extract_dir / 'locked' / 'LOCK.json').is_file():
                t4_extract_dir.mkdir(parents=True, exist_ok=True)
                with tarfile.open(t4_archive, 'r:gz') as tf:
                    tf.extractall(t4_extract_dir)
                extracted_here = True
            eval_out = out / 'eval_in_repo_100'
            subprocess.check_call([
                sys.executable, str(EDGE_ROOT / 'eval_v853_strict_pure_ai_clean_eefp.py'),
                '--in-repo-only', '--limit-per-file', '100', '--workers', '2',
                '--out', str(eval_out),
            ], stdout=subprocess.DEVNULL)
            eval_json = eval_out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
            subprocess.check_call([
                sys.executable, str(EDGE_ROOT / 'verify_v853_strict_pure_ai_clean_eefp.py'),
                '--json', str(eval_json),
            ])
            ev = json.loads(eval_json.read_text(encoding='utf-8'))
            chk(ev.get('in_repo_only') is True, 'eval JSON missing in_repo_only=True')
            mq = ev['four_ds']['per_dataset']['mqttset']
            chk(int(mq['total_packets']) == 700, f"mqttset limit 100x7 total != 700: {mq['total_packets']}")
            chk(int(mq['tp'] + mq['fn']) == 500, f"mqttset limit 100x7 attack GT != 500: {mq['tp'] + mq['fn']}")
            chk(int(mq['tn'] + mq['fp']) == 200, f"mqttset limit 100x7 benign GT != 200: {mq['tn'] + mq['fp']}")
        finally:
            if extracted_here and t4_extract_dir.exists():
                shutil.rmtree(t4_extract_dir, ignore_errors=True)

    # Clean up smoke output on default temp path
    if out == DEFAULT_OUT.resolve() and not fails:
        shutil.rmtree(out, ignore_errors=True)

    if fails:
        print(f'[FAIL] verify_pipeline_windisjoint_wiring.py: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] verify_pipeline_windisjoint_wiring.py: {checks}/{checks} checks PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
