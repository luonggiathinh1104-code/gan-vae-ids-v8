# -*- coding: utf-8 -*-
"""Deterministic verification contract for T4 baselines.

Checks:
  1. AST zero-attack-label contract on `train_unsupervised_baselines` and Torch-free
     contract on `t4_feature_extract.py` & `t4_eval_baselines.py`.
  2. Manifest SHA-256 integrity, Torch-free ORT execution across all ONNX graphs,
     Q8_0 byte-size reduction vs FP32, and OC-SVM support vector bound (<= 250).
  3. End-to-end synthetic locked PCAP benchmark via `t4_eval_baselines.py --mode locked`
     asserting exact confusion-matrix arithmetic, valid PR/ROC-AUC, throughput, RSS,
     NOT_MEASURED power metadata, Markdown report, and 300-DPI chart creation.
"""
import argparse
import ast
import hashlib
import json
import math
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import dpkt
import joblib
import numpy as np
import onnxruntime as ort

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from t4_feature_extract import N_FEATURES, sha256_file


FORBIDDEN_LABEL_NAMES = {
    'y', 'y_train', 'y_cal', 'y_val', 'y_sup_train', 'y_sup_val',
    'y_true', 'y_u8', 'is_attack', 'label', 'labels',
    'packet_labels', 'evaluation_labels', 'capture_label',
}


def check_ast_contracts():
    train_src = (EDGE_ROOT / 't4_train_baselines.py').read_text(encoding='utf-8')
    tree = ast.parse(train_src)
    found_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'train_unsupervised_baselines':
            found_fn = node
            break
    if found_fn is None:
        raise AssertionError('Missing train_unsupervised_baselines in t4_train_baselines.py')

    arg_names = [a.arg for a in found_fn.args.args + found_fn.args.kwonlyargs]
    bad_args = [a for a in arg_names if a.lower() in FORBIDDEN_LABEL_NAMES]
    if bad_args:
        raise AssertionError(f'Forbidden label arg in train_unsupervised_baselines: {bad_args}')

    used_names = {
        n.id.lower()
        for n in ast.walk(found_fn)
        if isinstance(n, ast.Name)
    }
    leaked = sorted(used_names & FORBIDDEN_LABEL_NAMES)
    if leaked:
        raise AssertionError(f'Forbidden label reference in train_unsupervised_baselines: {leaked}')

    # Confirm t4_feature_extract.py and t4_eval_baselines.py never import torch
    for rel in ('t4_feature_extract.py', 't4_eval_baselines.py'):
        src = (EDGE_ROOT / rel).read_text(encoding='utf-8')
        t = ast.parse(src)
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.split('.')[0] == 'torch':
                        raise AssertionError(f'Torch import forbidden in {rel}')
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split('.')[0] == 'torch':
                    raise AssertionError(f'Torch import forbidden in {rel}')
    print('[PASS] AST zero-label & Torch-free contracts verified')


def check_manifest_and_models(models_dir: Path):
    manifest_path = models_dir / 'T4_MODELS_MANIFEST.json'
    if not manifest_path.is_file():
        raise AssertionError(f'Missing manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    models = {m['name']: m for m in manifest['models']}
    expected_names = {
        'kitnet_fp32', 'qae_q8_0', 'ae_fp32', 'ae_q8_0',
        'vae_fp32', 'vae_q8_0', 'isolation_forest', 'oc_svm',
        'branchynet_ee_fp32', 'random_forest', 'hist_gbt',
    }
    missing = expected_names - set(models.keys())
    if missing:
        raise AssertionError(f'Missing T4 models in manifest: {sorted(missing)}')

    rng = np.random.default_rng(123)
    dummy = rng.normal(0.0, 1.0, size=(8, N_FEATURES)).astype(np.float32)

    for name, spec in models.items():
        for fn, exp_sha in spec['sha256s'].items():
            fp = models_dir / fn
            if not fp.is_file():
                raise AssertionError(f'Missing model file: {fp}')
            act = sha256_file(fp)
            if act != exp_sha:
                raise AssertionError(f'SHA-256 mismatch for {fp}: {act} != {exp_sha}')

        fmt = spec['format']
        if fmt in ('onnx_fp32', 'onnx_q8_0_w8a32'):
            sess = ort.InferenceSession(str(models_dir / spec['files'][0]), providers=['CPUExecutionProvider'])
            inp = sess.get_inputs()[0].name
            out = sess.run(None, {inp: dummy})[0]
            if out.shape[0] != 8 or not np.all(np.isfinite(out)):
                raise AssertionError(f'Invalid ORT output for {name}: shape={out.shape}')
        elif fmt == 'onnx_branchynet_fp32':
            s1 = ort.InferenceSession(str(models_dir / spec['files'][0]), providers=['CPUExecutionProvider'])
            s2 = ort.InferenceSession(str(models_dir / spec['files'][1]), providers=['CPUExecutionProvider'])
            s3 = ort.InferenceSession(str(models_dir / spec['files'][2]), providers=['CPUExecutionProvider'])
            h1, l1 = s1.run(None, {s1.get_inputs()[0].name: dummy})
            h2, l2 = s2.run(None, {s2.get_inputs()[0].name: h1})
            l3 = s3.run(None, {s3.get_inputs()[0].name: h2})[0]
            if l1.shape[0] != 8 or l2.shape[0] != 8 or l3.shape[0] != 8:
                raise AssertionError('Invalid BranchyNet ONNX output shape')
        elif name == 'oc_svm':
            svm = joblib.load(models_dir / spec['files'][0])
            n_sv = len(svm.support_)
            if n_sv > 250:
                raise AssertionError(f'OC-SVM support vector count {n_sv} > 250')
        elif name == 'isolation_forest':
            iforest = joblib.load(models_dir / spec['files'][0])
            sc_check = -iforest.decision_function(dummy)
            if not np.all(np.isfinite(sc_check)):
                raise AssertionError('Isolation Forest returned non-finite scores')
            thr_if = float(spec['threshold'])
            if not (-0.5 <= thr_if <= 0.05):
                raise AssertionError(
                    f'Isolation Forest threshold out of sanity range: {thr_if:.6f} '
                    '(expected <= 0.05; check for sequential benign calibration drift)'
                )

    assert 'torch' not in sys.modules, 'verify_t4_baselines imported torch during Torch-free ORT check!'

    # Q8_0 models must be strictly smaller than FP32 counterparts
    for pair in (('ae_q8_0', 'ae_fp32'), ('vae_q8_0', 'vae_fp32'), ('qae_q8_0', 'ae_fp32')):
        q_sz = models[pair[0]]['total_bytes']
        f_sz = models[pair[1]]['total_bytes']
        if q_sz >= f_sz:
            raise AssertionError(f'Expected {pair[0]} ({q_sz} B) < {pair[1]} ({f_sz} B)')
    print(f'[PASS] Manifest & Torch-free ORT/Q8_0 checks passed ({len(models)} models)')


def _make_mqtt_publish_frame(src_ip: str, sport: int, dst_ip: str, dport: int, payload_len: int, tcp_flags: int = 0x18) -> bytes:
    # Build minimal valid MQTT 3.1.1 PUBLISH if payload_len >= 6
    if payload_len > 0:
        topic = b's/t'
        msg_len = max(6, payload_len)
        rem_len = 2 + len(topic) + max(1, msg_len - 4 - len(topic))
        mqtt = bytes([0x30, rem_len & 0x7F]) + struct.pack('!H', len(topic)) + topic + (b'x' * (rem_len - 2 - len(topic)))
    else:
        mqtt = b''
    tcp = dpkt.tcp.TCP(sport=sport, dport=dport, seq=1, ack=1, flags=tcp_flags, win=8192, data=mqtt)
    ip = dpkt.ip.IP(
        src=socket.inet_aton(src_ip),
        dst=socket.inet_aton(dst_ip),
        p=dpkt.ip.IP_PROTO_TCP,
        ttl=64,
        data=tcp,
    )
    ip.len = len(bytes(ip))
    eth = dpkt.ethernet.Ethernet(src=b'\x02\x00\x00\x00\x00\x01', dst=b'\x02\x00\x00\x00\x00\x02', type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return bytes(eth)


def _is_finite_pos(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0


def validate_throughput_and_rss(r: dict) -> None:
    """Enforce honest throughput/RSS contract:
      - `peak_rss_mb` must always be finite and > 0.
      - Only explicitly marked unmeasured adaptive variants (`*_adapt`,
        `supervision='unsupervised_benign_only_adaptive'`,
        `throughput_status='NOT_MEASURED_AT_COST_UNBENCHMARKED'`) may have `None`
        model/end-to-end throughput, AND must NOT carry fabricated numeric speeds,
        AND must carry a finite positive `base_model_end_to_end_pkt_s_ref`.
      - All other variants (including all 11 measured base models) MUST have finite
        positive `model_only_pkt_s_median` and `end_to_end_pkt_s_median`.
    """
    name = str(r.get('name', '<unknown>'))
    if not _is_finite_pos(r.get('peak_rss_mb')):
        raise AssertionError(f'{name}: invalid peak_rss_mb={r.get("peak_rss_mb")!r}')

    is_unmeasured_adapt = (
        name.endswith('_adapt')
        and r.get('supervision') == 'unsupervised_benign_only_adaptive'
        and r.get('throughput_status') == 'NOT_MEASURED_AT_COST_UNBENCHMARKED'
    )
    if is_unmeasured_adapt:
        if r.get('model_only_pkt_s_median') is not None or r.get('end_to_end_pkt_s_median') is not None:
            raise AssertionError(
                f'{name}: marked NOT_MEASURED_AT_COST_UNBENCHMARKED but contains numeric throughput '
                f'(model={r.get("model_only_pkt_s_median")!r}, e2e={r.get("end_to_end_pkt_s_median")!r})'
            )
        if not _is_finite_pos(r.get('base_model_end_to_end_pkt_s_ref')):
            raise AssertionError(
                f'{name}: invalid base_model_end_to_end_pkt_s_ref={r.get("base_model_end_to_end_pkt_s_ref")!r}'
            )
        return

    if not _is_finite_pos(r.get('model_only_pkt_s_median')):
        raise AssertionError(f'{name}: invalid model_only_pkt_s_median={r.get("model_only_pkt_s_median")!r}')
    if not _is_finite_pos(r.get('end_to_end_pkt_s_median')):
        raise AssertionError(f'{name}: invalid end_to_end_pkt_s_median={r.get("end_to_end_pkt_s_median")!r}')


def check_throughput_validation_contract() -> None:
    """Unit regression tests covering valid & invalid throughput/RSS payloads."""
    good_base = {
        'name': 'ae_q8_0',
        'supervision': 'unsupervised_benign_only',
        'model_only_pkt_s_median': 10000.0,
        'end_to_end_pkt_s_median': 5000.0,
        'peak_rss_mb': 150.0,
    }
    good_adapt = {
        'name': 'ae_q8_0_adapt',
        'supervision': 'unsupervised_benign_only_adaptive',
        'throughput_status': 'NOT_MEASURED_AT_COST_UNBENCHMARKED',
        'model_only_pkt_s_median': None,
        'end_to_end_pkt_s_median': None,
        'base_model_end_to_end_pkt_s_ref': 5000.0,
        'peak_rss_mb': 150.0,
    }
    validate_throughput_and_rss(good_base)
    validate_throughput_and_rss(good_adapt)

    bad_cases = [
        ('base_none_e2e', {**good_base, 'end_to_end_pkt_s_median': None}),
        ('base_zero_e2e', {**good_base, 'end_to_end_pkt_s_median': 0.0}),
        ('base_neg_model', {**good_base, 'model_only_pkt_s_median': -1.0}),
        ('base_nan_e2e', {**good_base, 'end_to_end_pkt_s_median': float('nan')}),
        ('base_inf_model', {**good_base, 'model_only_pkt_s_median': float('inf')}),
        ('adapt_missing_status', {**good_adapt, 'throughput_status': None}),
        ('adapt_wrong_status', {**good_adapt, 'throughput_status': 'MEASURED'}),
        ('adapt_fabricated_e2e', {**good_adapt, 'end_to_end_pkt_s_median': 5000.0}),
        ('adapt_missing_base_ref', {**good_adapt, 'base_model_end_to_end_pkt_s_ref': None}),
        ('base_none_rss', {**good_base, 'peak_rss_mb': None}),
        ('base_zero_rss', {**good_base, 'peak_rss_mb': 0.0}),
    ]
    for label, payload in bad_cases:
        try:
            validate_throughput_and_rss(payload)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Throughput contract failed to reject invalid case: {label}')
    print(f'[PASS] Throughput/NOT_MEASURED contract unit tests passed (2 valid, {len(bad_cases)} invalid rejected)')


def check_synthetic_locked_eval(models_dir: Path):
    with tempfile.TemporaryDirectory(prefix='t4_verify_') as tmp:
        tmp_dir = Path(tmp)
        lock_dir = tmp_dir / 'locked'
        lock_dir.mkdir(parents=True)
        pcap_path = tmp_dir / 'synth.pcap'

        n_ben = 200
        n_atk = 200
        labels = []
        with pcap_path.open('wb') as f:
            writer = dpkt.pcap.Writer(f)
            ts = 1700000000.0
            for i in range(n_ben):
                frame = _make_mqtt_publish_frame('127.0.0.11', 40000 + (i % 4), '127.0.0.1', 1883, 24, 0x18)
                writer.writepkt(frame, ts=ts + i * 0.05)
                labels.append(0)
            for i in range(n_atk):
                # High-burst SYN flood / fuzz-like packets
                frame = _make_mqtt_publish_frame('192.168.1.2', 50000 + (i % 100), '192.168.1.80', 1883, 0 if i % 2 == 0 else 64, 0x02 if i % 2 == 0 else 0x18)
                writer.writepkt(frame, ts=ts + 15.0 + i * 0.001)
                labels.append(1)
            writer.close()

        y_u8 = np.asarray(labels, dtype=np.uint8)
        (lock_dir / 'packet_labels.u8').write_bytes(y_u8.tobytes())
        (lock_dir / 'flow_labels.csv').write_text('flow_key,label\n', encoding='utf-8')
        (lock_dir / 'sample_50_flows_audit.csv').write_text('flow_key,label\n', encoding='utf-8')
        lock_doc = {
            'locked_before_first_model_run': True,
            'total_packets': int(len(y_u8)),
            'inputs_pcaps': [
                {'file': str(pcap_path), 'name': pcap_path.name, 'sha256': sha256_file(pcap_path)}
            ],
            'artifacts': {
                'flow_labels.csv': sha256_file(lock_dir / 'flow_labels.csv'),
                'packet_labels.u8': sha256_file(lock_dir / 'packet_labels.u8'),
                'sample_50_flows_audit.csv': sha256_file(lock_dir / 'sample_50_flows_audit.csv'),
            },
        }
        (lock_dir / 'LOCK.json').write_text(json.dumps(lock_doc, indent=2), encoding='utf-8')

        out_dir = tmp_dir / 'out_eval'
        cmd = [
            sys.executable,
            str(EDGE_ROOT / 't4_eval_baselines.py'),
            '--mode', 'locked',
            '--lock-dir', str(lock_dir),
            '--models-dir', str(models_dir),
            '--repeats', '2',
            '--chunk-size', '128',
            '--ort-threads', '1',
            '--out', str(out_dir),
        ]
        subprocess.check_call(cmd)

        rep_json = out_dir / 'T4_BENCHMARK_REPORT.json'
        rep_md = out_dir / 'T4_BENCHMARK_REPORT.md'
        rep_png = out_dir / 'T4_COMPARISON_CHART.png'
        for artifact in (rep_json, rep_md, rep_png):
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise AssertionError(f'Missing/empty output artifact: {artifact}')

        rep = json.loads(rep_json.read_text(encoding='utf-8'))
        if rep.get('power_measurement', {}).get('status') != 'NOT_MEASURED':
            raise AssertionError('Expected power_measurement.status == NOT_MEASURED')
        if len(rep.get('results', [])) not in (11, 15):
            raise AssertionError(f'Expected 11 (or 15 with adaptive) results, got {len(rep.get("results", []))}')

        for r in rep['results']:
            ov = r['overall']
            tp, fp, tn, fn = ov['tp'], ov['fp'], ov['tn'], ov['fn']
            if tp + fp + tn + fn != len(y_u8):
                raise AssertionError(f'{r["name"]}: CM sum mismatch')
            exp_p = tp / (tp + fp) if (tp + fp) else 0.0
            exp_r = tp / (tp + fn) if (tp + fn) else 0.0
            exp_tnr = tn / (tn + fp) if (tn + fp) else 0.0
            exp_f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            exp_fpr = fp / (fp + tn) if (fp + tn) else 0.0
            exp_bal = 0.5 * (exp_r + exp_tnr)
            mcc_d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
            exp_mcc = ((tp * tn - fp * fn) / mcc_d) if mcc_d > 0 else 0.0
            if not (
                math.isclose(ov['precision'], exp_p, abs_tol=1e-9)
                and math.isclose(ov['recall'], exp_r, abs_tol=1e-9)
                and math.isclose(ov['f1'], exp_f1, abs_tol=1e-9)
                and math.isclose(ov['fpr'], exp_fpr, abs_tol=1e-9)
                and math.isclose(ov['balanced_accuracy'], exp_bal, abs_tol=1e-9)
                and math.isclose(ov['mcc'], exp_mcc, abs_tol=1e-9)
            ):
                raise AssertionError(f'{r["name"]}: CM/MCC/BalAcc metric formula mismatch')
            for auc_k in ('pr_auc', 'pr_auc_benign', 'roc_auc'):
                v = ov[auc_k]
                if v is None or not (0.0 <= v <= 1.0):
                    raise AssertionError(f'{r["name"]}: invalid {auc_k}={v}')
            validate_throughput_and_rss(r)
        print('[PASS] End-to-end synthetic locked evaluation & CM/AUC/power checks passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-dir', type=Path, default=EDGE_ROOT / 't4_baselines' / 'models')
    p.add_argument('--quick-smoke', action='store_true', help='Force synthetic quick-train in temp dir')
    args = p.parse_args()

    check_ast_contracts()
    check_throughput_validation_contract()

    models_dir = args.models_dir.resolve()
    if args.quick_smoke or not (models_dir / 'T4_MODELS_MANIFEST.json').is_file():
        with tempfile.TemporaryDirectory(prefix='t4_smoke_models_') as tmp:
            smoke_dir = Path(tmp) / 'models'
            subprocess.check_call([
                sys.executable,
                str(EDGE_ROOT / 't4_train_baselines.py'),
                '--quick-test',
                '--out-dir', str(smoke_dir),
            ])
            check_manifest_and_models(smoke_dir)
            check_synthetic_locked_eval(smoke_dir)
    else:
        check_manifest_and_models(models_dir)
        check_synthetic_locked_eval(models_dir)
    print('[VERIFY T4 ALL PASS]')


if __name__ == '__main__':
    main()
