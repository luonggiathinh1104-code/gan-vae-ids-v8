# -*- coding: utf-8 -*-
"""Deterministic verification suite for --pure-ai mode (zero attack-detection rules).

Verifies:
  1. Synthetic attack-rule trigger PCAP (malformed MQTT, 15 empty TCP SYN bursts,
     15 stalled CONNECT bursts, wildcard SUBSCRIBE '#'):
       - Default (rules ON) genuinely triggers rule alerts (non-vacuous test).
       - With --adaptive-behavior --conformal-eefp --pure-ai:
         * summary.json completed == True
         * zero rows in predictions.csv have scorer in ('mqtt_behavior_context', 'risk_control_calibrated')
         * every window in windows.jsonl has pure_ai == True,
           mqtt_behavior_alerts == 0, mqtt_behavior_burst_alerts == 0, control_new_alerts == 0.
  2. Unit checks on BenignIDS, FinalIDS, and extract_exit1_signals:
       - pure_ai=True disables constant/envelope unsupported score clamping.
       - pure_ai=True sets definite_attack all-False and zeroes rule flag features in EEFP inputs.
  3. Pause/Resume exact parity (2,500 real PCAP packets, paused at 1,200) under
     --adaptive-behavior --conformal-eefp --pure-ai: 0 mismatches + identical SHA-256.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

_LEGACY_PCAP = DATN / 'V7_early_exit' / 'SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117' / 'dataset' / 'gothx' / 'mqttset_repro_normal.pcapng'
_REPO_PCAP = DATN / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap'
SAMPLE_PCAP = _LEGACY_PCAP if _LEGACY_PCAP.is_file() else _REPO_PCAP


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _ip_checksum(hdr: bytes) -> int:
    if len(hdr) % 2:
        hdr += b'\x00'
    s = sum(struct.unpack('!' + 'H' * (len(hdr) // 2), hdr))
    while s >> 16:
        s = (s & 0xffff) + (s >> 16)
    return (~s) & 0xffff


def _eth_ip_tcp(src_ip: str, dst_ip: str, sport: int, dport: int, seq: int, ack: int, flags: int, payload: bytes = b'') -> bytes:
    eth = b'\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66\x08\x00'
    tcp_len = 20 + len(payload)
    ip_total = 20 + tcp_len
    ip_hdr = struct.pack(
        '!BBHHHBBH4s4s',
        0x45, 0, ip_total, 1, 0, 64, 6, 0,
        socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
    )
    ip_chk = _ip_checksum(ip_hdr)
    ip_hdr = ip_hdr[:10] + struct.pack('!H', ip_chk) + ip_hdr[12:]
    tcp_hdr = struct.pack('!HHLLBBHHH', sport, dport, seq, ack, 0x50, flags, 64240, 0, 0)
    return eth + ip_hdr + tcp_hdr + payload


def _mqtt_connect(client_id: bytes) -> bytes:
    body = b'\x00\x04MQTT\x04\x02\x00\x3c' + struct.pack('!H', len(client_id)) + client_id
    return bytes([0x10, len(body)]) + body


def _mqtt_subscribe_wildcard(pkt_id: int = 1, topic: bytes = b'sensors/#') -> bytes:
    body = struct.pack('!H', pkt_id) + struct.pack('!H', len(topic)) + topic + b'\x00'
    return bytes([0x82, len(body)]) + body


def _write_pcap(path: Path, packets):
    with path.open('wb') as f:
        # Global header: little-endian magic, v2.4, snaplen 65535, linktype 1 (Ethernet)
        f.write(struct.pack('<IHHiIII', 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
        for ts, raw in packets:
            sec = int(ts)
            usec = int(round((ts - sec) * 1_000_000))
            f.write(struct.pack('<IIII', sec, usec, len(raw), len(raw)))
            f.write(raw)


def build_synthetic_rule_pcap(path: Path):
    pkts = []
    t = 1700000000.0
    client = '10.0.0.2'
    broker = '10.0.0.1'

    # (a) Malformed MQTT frame (reserved packet type 0x00 after anchored SYN handshake)
    pkts.append((t, _eth_ip_tcp(client, broker, 40000, 1883, 1000, 0, 0x02))); t += 0.01
    pkts.append((t, _eth_ip_tcp(broker, client, 1883, 40000, 2000, 1001, 0x12))); t += 0.01
    pkts.append((t, _eth_ip_tcp(client, broker, 40000, 1883, 1001, 2001, 0x10))); t += 0.01
    pkts.append((t, _eth_ip_tcp(client, broker, 40000, 1883, 1001, 2001, 0x18, b'\x00\x02\xff\xff'))); t += 0.05

    # (b) 15 empty TCP SYN connections (empty_tcp_burst)
    for i in range(15):
        sp = 41000 + i
        pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 100 + i, 0, 0x02))); t += 0.02
        pkts.append((t, _eth_ip_tcp(broker, client, 1883, sp, 500 + i, 101 + i, 0x12))); t += 0.02
        pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 101 + i, 501 + i, 0x10))); t += 0.02

    # (c) 15 stalled CONNECT sessions (stalled_connect_burst)
    for i in range(15):
        sp = 42000 + i
        c_msg = _mqtt_connect(f'stall_{i:02d}'.encode())
        pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 1000, 0, 0x02))); t += 0.02
        pkts.append((t, _eth_ip_tcp(broker, client, 1883, sp, 2000, 1001, 0x12))); t += 0.02
        pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 1001, 2001, 0x18, c_msg))); t += 0.02

    # (d) Wildcard SUBSCRIBE ('#')
    sp = 43000
    c_msg = _mqtt_connect(b'wild_client')
    sub_msg = _mqtt_subscribe_wildcard(1, b'#')
    pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 3000, 0, 0x02))); t += 0.02
    pkts.append((t, _eth_ip_tcp(broker, client, 1883, sp, 4000, 3001, 0x12))); t += 0.02
    pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 3001, 4001, 0x18, c_msg))); t += 0.02
    pkts.append((t, _eth_ip_tcp(broker, client, 1883, sp, 4001, 3001 + len(c_msg), 0x18, b'\x20\x02\x00\x00'))); t += 0.02
    pkts.append((t, _eth_ip_tcp(client, broker, sp, 1883, 3001 + len(c_msg), 4005, 0x18, sub_msg))); t += 0.02

    _write_pcap(path, pkts)
    return len(pkts)


def run_unit_checks(precision: str):
    os.environ['V8_PRECISION'] = precision
    os.environ['V8_ORT_THREADS'] = '1'
    from runtime.paths import RUNTIME_DIR
    from runtime.core.model import BenignIDS
    from runtime.drift.engine import FinalIDS
    from runtime.early_exit.diversity import DiversityExit
    from runtime.early_exit.eefp_predictor import extract_exit1_signals, extract_exit2_signals, FEATURE_NAMES

    model = BenignIDS(RUNTIME_DIR / 'artifacts' / 'runtime_bundle.pkl')
    b = model.bundle
    tau = float(b['threshold'])
    assert len(b['constant_indices']) > 0, 'Expected constant_indices in bundle'

    # Construct a row and perturb the first constant column so unsupported=True
    rng = np.random.default_rng(42)
    raw = np.zeros((4, 71), dtype=np.float32)
    raw[:, 0] = 60.0
    raw[:, 6] = 1.0
    raw[:, 26] = 1.0
    c0 = int(b['constant_indices'][0])
    raw[:, c0] = float(b['constant_values'][0]) + 5.0  # force unsupported violation

    model.pure_ai = False
    res_rule = model.predict(raw)
    assert bool(res_rule['unsupported'].all()), 'Expected constant column perturbation to trigger unsupported'
    assert bool((res_rule['score'] >= tau + 1.0).all()), 'Default mode must clamp unsupported score >= tau + 1.0'

    model.pure_ai = True
    res_pure = model.predict(raw)
    pure_3ch = (model.channels(raw) / b['divisors']).max(1)
    assert np.allclose(res_pure['score'], pure_3ch, rtol=1e-6, atol=1e-7), (
        f'BenignIDS pure_ai=True must equal raw 3-channel score; got {res_pure["score"]} vs {pure_3ch}'
    )

    # FinalIDS check
    fids = FinalIDS(adaptation=False)
    fids.source = model
    model.pure_ai = True
    r_fids = fids.predict(raw, [0, 1, 2, 3])
    assert np.allclose(r_fids['score'], pure_3ch, rtol=1e-6, atol=1e-7), (
        'FinalIDS pure_ai=True must not clamp unsupported/envelope scores'
    )

    # extract_exit1_signals & extract_exit2_signals check
    div = DiversityExit(model)
    n = len(raw)
    sig_rule = extract_exit1_signals(
        source=model, diversity=div, raw=raw, physical=raw,
        pre_mask=np.zeros(n, bool), pre_score=np.full(n, np.inf),
        permit=np.zeros(n, bool), core_allowed=np.ones(n, bool),
        behavior_bad=np.ones(n, bool), protocol_error=np.ones(n, bool),
        pure_ai=False,
    )
    assert bool(sig_rule['definite_attack'].all()), 'Default extract_exit1_signals must set definite_attack'

    sig_pure = extract_exit1_signals(
        source=model, diversity=div, raw=raw, physical=raw,
        pre_mask=np.zeros(n, bool), pre_score=np.full(n, np.inf),
        permit=np.zeros(n, bool), core_allowed=np.ones(n, bool),
        behavior_bad=np.ones(n, bool), protocol_error=np.ones(n, bool),
        pure_ai=True,
    )
    assert not bool(sig_pure['definite_attack'].any()), 'pure_ai=True must set definite_attack all-False'
    assert sig_pure['pure_ai'] is True
    for fname in ('unsupported', 'behavior_bad', 'protocol_error'):
        ci = FEATURE_NAMES.index(fname)
        assert float(np.abs(sig_pure['features'][:, ci]).max()) == 0.0, f'pure_ai=True must zero feature {fname}'

    ch_src = model.channels(raw)
    ex2_pure = extract_exit2_signals(
        sig_pure, ch_src, model,
        np.zeros(n, bool), np.full(n, np.inf), idx=None,
    )
    assert np.allclose(ex2_pure['score_2'], pure_3ch, rtol=1e-6, atol=1e-7), (
        'extract_exit2_signals pure_ai=True must not clamp score_src on unsupported'
    )

    # Verify ConformalEEFPPredictor refuses missing artifact (NO silent fallback!)
    from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
    raised_missing = False
    try:
        ConformalEEFPPredictor(Path('__definitely_missing_eefp_artifact__.pkl'))
    except FileNotFoundError:
        raised_missing = True
    assert raised_missing, 'ConformalEEFPPredictor silently fell back on missing artifact!'

    # Verify EEFPPredictor also refuses missing explicit artifact (NO silent fallback!)
    from runtime.early_exit.eefp_predictor import EEFPPredictor
    raised_missing_legacy = False
    try:
        EEFPPredictor(Path('__definitely_missing_legacy_eefp__.pkl'))
    except FileNotFoundError:
        raised_missing_legacy = True
    assert raised_missing_legacy, 'EEFPPredictor silently fell back on missing artifact!'

    # Verify rpi4_live_capture_eval.py default points to the Strict Pure-AI WinDisjoint artifact
    live_src = (EDGE_ROOT / 'rpi4_live_capture_eval.py').read_text(encoding='utf-8')
    assert 'eefp_conformal_strict_pure_ai.pkl' in live_src, 'rpi4_live_capture_eval.py missing strict pure-ai artifact path!'
    strict_pkl = RUNTIME_DIR / 'artifacts' / 'eefp_strict_pure_ai' / 'eefp_conformal_strict_pure_ai.pkl'
    live_pred = ConformalEEFPPredictor(strict_pkl)
    assert live_pred.artifact_version == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', (
        f'Unexpected strict EEFP version: {live_pred.artifact_version}'
    )
    return dict(
        passed=True,
        perturbed_const_col=c0,
        tau=round(tau, 6),
        missing_artifact_fails_fast=True,
        missing_legacy_eefp_fails_fast=True,
        live_default_eefp_version=live_pred.artifact_version,
    )


def check_synthetic_pcap(out_root: Path, precision: str):
    syn_pcap = out_root / 'synthetic_rule_triggers.pcap'
    n_pkts = build_synthetic_rule_pcap(syn_pcap)
    rules_dir = out_root / 'syn_rules_on'
    pure_dir = out_root / 'syn_pure_ai'

    # Run WITH --legacy-attack-rules (confirm non-vacuous synthetic PCAP)
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--conformal-eefp', '--legacy-attack-rules',
        '--pcap', str(syn_pcap), '--out', str(rules_dir),
    ], cwd=str(DATN))
    win_rules = [json.loads(line) for line in (rules_dir / 'windows.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    sum_proto_rules = sum(int(w.get('protocol_error_packets', 0)) for w in win_rules)
    sum_beh_rules = sum(int(w.get('mqtt_behavior_alerts', 0)) for w in win_rules)
    sum_burst_rules = sum(int(w.get('mqtt_behavior_burst_alerts', 0)) for w in win_rules)
    assert (sum_proto_rules + sum_beh_rules + sum_burst_rules) > 0, (
        'Synthetic PCAP failed to trigger any rule alerts in rules-ON mode (vacuous test)'
    )

    # Run DEFAULT (NO flags — Strict Pure-AI + Clean-6Split Strict Pure-AI EEFP is now default!)
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--conformal-eefp',
        '--pcap', str(syn_pcap), '--out', str(pure_dir),
    ], cwd=str(DATN))
    summary = json.loads((pure_dir / 'summary.json').read_text(encoding='utf-8'))
    assert summary.get('completed') is True, 'default strict pure-ai synthetic run did not complete'
    assert summary.get('strict_pure_ai') is True, f'Expected default strict_pure_ai=True, got {summary.get("strict_pure_ai")}'
    assert summary.get('eefp_artifact_version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', (
        f'Expected default Clean-6Split WinDisjoint Strict Pure-AI EEFP artifact, got {summary.get("eefp_artifact_version")}'
    )
    rules_summary = json.loads((rules_dir / 'summary.json').read_text(encoding='utf-8'))
    assert rules_summary.get('eefp_artifact_version') != 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', (
        'Expected --legacy-attack-rules to load legacy eefp_conformal.pkl, not strict pure-ai artifact'
    )

    win_pure = [json.loads(line) for line in (pure_dir / 'windows.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(win_pure) >= 1, 'Expected at least 1 window in pure-ai synthetic run'
    for w in win_pure:
        assert w.get('pure_ai') is True, f'Expected pure_ai=True in window {w.get("window")}'
        assert w.get('strict_pure_ai') is True, f'Expected strict_pure_ai=True in window {w.get("window")}'
        assert int(w.get('mqtt_behavior_alerts', -1)) == 0, f'Expected 0 mqtt_behavior_alerts, got {w.get("mqtt_behavior_alerts")}'
        assert int(w.get('mqtt_behavior_burst_alerts', -1)) == 0, f'Expected 0 mqtt_behavior_burst_alerts, got {w.get("mqtt_behavior_burst_alerts")}'
        assert int(w.get('control_new_alerts', -1)) == 0, f'Expected 0 control_new_alerts, got {w.get("control_new_alerts")}'
        assert int(w.get('diversity_mqtt_rechecked', -1)) == 0, f'Expected 0 diversity_mqtt_rechecked, got {w.get("diversity_mqtt_rechecked")}'
        assert int(w.get('diversity_mqtt_suppressed', -1)) == 0, f'Expected 0 diversity_mqtt_suppressed, got {w.get("diversity_mqtt_suppressed")}'

    forbidden_scorers = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
    benign_helpers = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}
    bad_rows = 0
    default_benign_bad = 0
    total_rows = 0
    with (pure_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            total_rows += 1
            sc = row.get('scorer', '')
            if sc in forbidden_scorers:
                bad_rows += 1
            if sc in benign_helpers or (sc.startswith('benign_') and sc.endswith('_profile')):
                default_benign_bad += 1
    assert total_rows == n_pkts, f'Row count mismatch: {total_rows} vs {n_pkts}'
    assert bad_rows == 0, f'Found {bad_rows} rows with forbidden rule scorer under default Strict Pure-AI'
    assert default_benign_bad == 0, f'Found {default_benign_bad} benign-helper rows under default Strict Pure-AI'

    # Also verify explicit --strict-pure-ai matches default identically
    strict_dir = out_root / 'syn_strict_pure_ai'
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--conformal-eefp', '--strict-pure-ai',
        '--pcap', str(syn_pcap), '--out', str(strict_dir),
    ], cwd=str(DATN))
    strict_bad = 0
    with (strict_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            sc = row.get('scorer', '')
            if sc in forbidden_scorers or sc in benign_helpers or (sc.startswith('benign_') and sc.endswith('_profile')):
                strict_bad += 1
    assert strict_bad == 0, f'Found {strict_bad} forbidden scorer rows under --strict-pure-ai'

    # Verify bare --strict-pure-ai (WITHOUT --conformal-eefp) AND --allow-benign-helpers --conformal-eefp
    # BOTH load the exact same WinDisjoint Clean-6Split EEFP artifact!
    bare_strict_dir = out_root / 'syn_bare_strict_no_conformal_flag'
    tier2_dir = out_root / 'syn_tier2_allow_benign'
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--strict-pure-ai',
        '--pcap', str(syn_pcap), '--out', str(bare_strict_dir),
    ], cwd=str(DATN))
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--conformal-eefp', '--allow-benign-helpers',
        '--pcap', str(syn_pcap), '--out', str(tier2_dir),
    ], cwd=str(DATN))
    bare_sum = json.loads((bare_strict_dir / 'summary.json').read_text(encoding='utf-8'))
    t2_sum = json.loads((tier2_dir / 'summary.json').read_text(encoding='utf-8'))
    assert bare_sum.get('eefp_artifact_version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', (
        f'Bare --strict-pure-ai without --conformal-eefp loaded wrong artifact: {bare_sum.get("eefp_artifact_version")}'
    )
    assert t2_sum.get('eefp_artifact_version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', (
        f'--allow-benign-helpers loaded wrong artifact (must match Tier 3!): {t2_sum.get("eefp_artifact_version")}'
    )

    return dict(
        passed=True,
        packets=n_pkts,
        default_eefp_artifact_version=summary.get('eefp_artifact_version'),
        bare_strict_eefp_artifact_version=bare_sum.get('eefp_artifact_version'),
        tier2_allow_benign_eefp_artifact_version=t2_sum.get('eefp_artifact_version'),
        legacy_eefp_artifact_version=rules_summary.get('eefp_artifact_version'),
        rules_on_triggers=dict(protocol_error=sum_proto_rules, behavior=sum_beh_rules, burst=sum_burst_rules),
        pure_ai_forbidden_scorer_rows=bad_rows,
        default_benign_helper_rows=default_benign_bad,
        strict_pure_ai_forbidden_scorer_rows=strict_bad,
        pure_ai_windows=len(win_pure),
    )


def check_resume_parity(out_root: Path, precision: str):
    if not SAMPLE_PCAP.is_file():
        raise FileNotFoundError(f'Missing sample PCAP for pause/resume check: {SAMPLE_PCAP}')
    full_dir = out_root / 'resume_full'
    res_dir = out_root / 'resume_paused'

    common = [
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--conformal-eefp',
        '--pcap', str(SAMPLE_PCAP), '--limit-per-file', '2500',
    ]
    subprocess.check_call(common + ['--out', str(full_dir)], cwd=str(DATN))
    subprocess.check_call(common + ['--stop-after', '1200', '--out', str(res_dir)], cwd=str(DATN))
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--resume', str(res_dir),
    ], cwd=str(DATN))

    p_full = full_dir / 'predictions.csv'
    p_res = res_dir / 'predictions.csv'
    rows_a = list(csv.reader(p_full.open('r', encoding='utf-8')))
    rows_b = list(csv.reader(p_res.open('r', encoding='utf-8')))
    assert len(rows_a) == len(rows_b), f'Resume row count mismatch: {len(rows_a)} vs {len(rows_b)}'
    mismatches = sum(1 for a, b in zip(rows_a, rows_b) if a != b)
    sha_a = sha256_file(p_full)
    sha_b = sha256_file(p_res)
    assert mismatches == 0 and sha_a == sha_b, f'Pause/resume mismatch under --pure-ai: {mismatches} rows, sha {sha_a} vs {sha_b}'
    win_full = [json.loads(line) for line in (full_dir / 'windows.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    for w in win_full:
        assert int(w.get('diversity_mqtt_rechecked', -1)) == 0, f'Expected 0 diversity_mqtt_rechecked in resume check, got {w.get("diversity_mqtt_rechecked")}'
        assert int(w.get('diversity_mqtt_suppressed', -1)) == 0, f'Expected 0 diversity_mqtt_suppressed in resume check, got {w.get("diversity_mqtt_suppressed")}'
    recheck_rows = sum(1 for r in csv.DictReader(p_full.open('r', encoding='utf-8', newline='')) if r.get('scorer', '') == 'diversity_mqtt_recheck')
    assert recheck_rows == 0, f'Found {recheck_rows} diversity_mqtt_recheck rows in resume check under --pure-ai'
    return dict(passed=True, rows=len(rows_a) - 1, mismatches=mismatches, sha256=sha_a, diversity_mqtt_recheck_rows=recheck_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'verify_pure_ai')
    args = p.parse_args()

    out_root = args.out.resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    unit_res = run_unit_checks(args.precision)
    syn_res = check_synthetic_pcap(out_root, args.precision)
    res_res = check_resume_parity(out_root, args.precision)

    report = dict(
        precision=args.precision,
        all_passed=True,
        unit_checks=unit_res,
        synthetic_rule_trigger_check=syn_res,
        pause_resume_parity=res_res,
    )
    (out_root / 'VERIFY_PURE_AI.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('[VERIFY PURE AI PASS]', json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
