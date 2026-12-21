# -*- coding: utf-8 -*-
"""Automated test suite for V8_1Exp (Unit + Parity + FPR + Fair Interleaved Timing + Quantitative XAI & Fidelity)."""
import csv
import json
import pickle
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

EXP_ROOT = Path(__file__).resolve().parent
DATN = EXP_ROOT.parent
DEFAULT_ROOT = DATN / 'V8_1_edge_int8'
DS_DIR = DATN / 'datasets' / 'eval_4ds' / 'gothx_v1'

sys.path.insert(0, str(EXP_ROOT))
from runtime.core.features import FEATURES
from runtime.explain.xai_cluster import FeatureExplainer, OnlineLatentClusterer, infer_attack_family


def calc_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=round(tp / (tp + fp), 6) if (tp + fp) else 0.0,
        recall=round(tp / (tp + fn), 6) if (tp + fn) else 0.0,
        f1=round(2 * tp / (2 * tp + fp + fn), 6) if (2 * tp + fp + fn) else 0.0,
        fpr=round(fp / (fp + tn), 6) if (fp + tn) else 0.0,
    )


def compute_purity(true_labels: list, cluster_ids: list) -> float:
    if not true_labels:
        return 0.0
    buckets = {}
    for y, c in zip(true_labels, cluster_ids):
        b = buckets.setdefault(c, {})
        b[y] = b.get(y, 0) + 1
    correct = sum(max(counts.values()) for counts in buckets.values())
    return float(correct) / float(len(true_labels))


def test_unit():
    print('=== 1. Unit Tests (FeatureExplainer & OnlineLatentClusterer) ===', flush=True)
    exp = FeatureExplainer(top_k=3)
    raw = np.zeros(len(FEATURES), dtype=np.float32)
    raw[10] = 42.0
    raw[25] = 7.5
    x_norm = np.zeros(len(FEATURES), dtype=np.float32)
    x_norm[10] = 3.0
    x_norm[25] = -1.0
    sq_err = np.zeros(len(FEATURES), dtype=np.float32)
    sq_err[25] = 9.0
    sq_err[10] = 1.0

    r_mse = exp.explain_packet(raw, x_norm, sq_err, 'r5_reference', protocol_error=True, behavior_bad=False)
    assert r_mse['attribution_mode'] == 'reconstruction_mse'
    assert len(r_mse['top_features']) == 3
    assert r_mse['top_features'][0]['feature'] == FEATURES[25]
    assert abs(r_mse['top_features'][0]['pct'] - 90.0) < 0.1
    assert 'protocol_error' in r_mse['alert_tags']
    assert r_mse['suggested_family'] == 'MQTT Malformed / Protocol Anomaly'
    assert r_mse['summary'].startswith('[reconstruction_mse]')

    # protocol_error must NOT blindly override strong MQTT Auth / Brute-Force signal
    fam_bf = infer_attack_family(
        [{'feature': 'flow.connack_error_count', 'pct': 65.0},
         {'feature': 'flow.mqtt_connect_count', 'pct': 25.0}],
        'r5_reference',
        score=8.0,
        protocol_error=True,
    )
    assert fam_bf == 'MQTT Auth / Brute-Force Anomaly', f'Unexpected BF family: {fam_bf}'

    # UDP / ICMP flood rule
    fam_udp = infer_attack_family(
        [{'feature': 'protocol.udp', 'pct': 55.0}, {'feature': 'icmp.type', 'pct': 30.0}],
        'r5_reference',
        score=20.0,
    )
    assert fam_udp == 'UDP / ICMP Flood Anomaly', f'Unexpected UDP family: {fam_udp}'

    # Suspected false positive / low-margin drift rule
    fam_fp = infer_attack_family(
        [{'feature': 'ip.len', 'pct': 50.0}, {'feature': 'frame.len', 'pct': 30.0}],
        'physical_reference',
        score=1.15,
        protocol_error=False,
        behavior_bad=False,
        scalar_threshold=1.0517,
    )
    assert fam_fp == 'Suspected False Positive / Low-Margin Drift', f'Unexpected FP family: {fam_fp}'

    r_ex1 = exp.explain_packet(raw, x_norm, None, 'eefp_exit1_attack', protocol_error=False, behavior_bad=True)
    assert r_ex1['attribution_mode'] == 'exit1_input_zscore'
    assert r_ex1['top_features'][0]['feature'] == FEATURES[10]
    assert abs(r_ex1['top_features'][0]['pct'] - 90.0) < 0.1
    assert 'mqtt_behavior' in r_ex1['alert_tags']
    assert bool(r_ex1['suggested_family'])

    # Weighted voting prevents 1 noisy icmp.type packet from overriding dominant MQTT features
    noisy_fam = infer_attack_family(
        [{'feature': 'flow.mqtt_publish_count', 'count': 1411},
         {'feature': 'mqtt.topic_length', 'count': 144},
         {'feature': 'icmp.type', 'count': 1}],
        'mqtt_behavior_context',
        score=35000000.0,
    )
    assert noisy_fam == 'MQTT Session / Behavior Flood', f'Unexpected family: {noisy_fam}'

    # Zero-energy edge case
    r_zero = exp.explain_packet(raw, np.zeros_like(x_norm), np.zeros_like(sq_err), 'r5_reference')
    assert all(f['pct'] == 0.0 for f in r_zero['top_features'])

    # OnlineLatentClusterer tests: ANC_ prefix, overflow without forced assignment, consolidate, pickle round-trip
    center = np.zeros(48, dtype=np.float32)
    cl = OnlineLatentClusterer(center, sim_threshold=0.78, max_clusters=4, merge_threshold=0.90)
    v1 = np.zeros(48, dtype=np.float64); v1[0] = 10.0; v1[1] = 1.0
    v1b = np.zeros(48, dtype=np.float64); v1b[0] = 9.5; v1b[1] = 1.2
    v2 = np.zeros(48, dtype=np.float64); v2[10] = 8.0; v2[11] = 2.0
    v3 = np.zeros(48, dtype=np.float64); v3[20] = 5.0
    v4 = np.zeros(48, dtype=np.float64); v4[30] = 5.0
    v5 = np.zeros(48, dtype=np.float64); v5[40] = 5.0

    a1 = cl.assign(v1, 1, 0, 2.0, 'r5_reference', 'featA')
    a1b = cl.assign(v1b, 2, 0, 2.2, 'r5_reference', 'featA')
    a2 = cl.assign(v2, 3, 1, 3.0, 'mqtt_behavior_context', 'featB')
    assert a1['is_new_cluster'] and a1['cluster_id'] == 'ANC_001'
    assert not a1b['is_new_cluster'] and a1b['cluster_id'] == 'ANC_001'
    assert a2['is_new_cluster'] and a2['cluster_id'] == 'ANC_002'

    cl.assign(v3, 4, 1, 1.5, 'r5', 'featC')
    cl.assign(v4, 5, 1, 1.5, 'r5', 'featD')
    a5 = cl.assign(v5, 6, 1, 1.5, 'r5', 'featE')
    assert len(cl.clusters) == 4, 'max_clusters cap violated'
    assert a5['is_overflow'] and a5['cluster_id'] == 'ANC_OVERFLOW', f'Expected overflow, got {a5}'
    assert cl.overflow['count'] == 1

    # Consolidation test
    cl2 = OnlineLatentClusterer(center, sim_threshold=0.95, max_clusters=4, merge_threshold=0.88)
    u_a = np.zeros(48); u_a[0] = 1.0
    u_b = np.zeros(48); u_b[0] = 0.92; u_b[1] = np.sqrt(1 - 0.92 ** 2)
    cl2.assign(u_a, 1, 0, 2.0, 'r5', 'f1')
    cl2.assign(u_b, 2, 0, 2.0, 'r5', 'f2')
    assert len(cl2.clusters) == 2
    merged = cl2.consolidate()
    assert merged == 1 and len(cl2.clusters) == 1 and cl2.merged_pairs_count == 1

    cl_loaded = pickle.loads(pickle.dumps(cl))
    assert cl_loaded.summary() == cl.summary()
    print('[PASS] Unit tests passed.', flush=True)


def run_single(root_dir: Path, pcaps: list, out_dir: Path, limit_per_file: int = 1500) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    subprocess.check_call(
        [
            sys.executable, str(root_dir / 'run_v8_edge.py'),
            '--precision', 'int8_ptq_mixed', '--ort-threads', '1',
            '--pcap', *[str(p) for p in pcaps],
            '--limit-per-file', str(limit_per_file),
            '--out', str(out_dir),
        ],
        cwd=str(DATN),
        stdout=subprocess.DEVNULL,
    )
    return json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))


def evaluate_fidelity(pcaps: list, explanations: list, limit_per_file: int = 1500, max_samples: int = 500) -> dict:
    from runtime.controller import build_engine
    from runtime.io.packet_io import open_capture
    from runtime.io.session_stream import SessionBuffer
    from runtime.core.model import transform

    feat_to_idx = {name: i for i, name in enumerate(FEATURES)}
    rng = np.random.default_rng(42)
    sample = explanations if len(explanations) <= max_samples else [
        explanations[i] for i in sorted(rng.choice(len(explanations), max_samples, replace=False))
    ]
    need_ids = {int(r['packet_index']): r for r in sample}

    captured_raw = {}
    engine = build_engine(policy='bounded_routed', adaptation=True, session_mode='guard')
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    orig_predict = engine.predict

    def capture_predict(raw_mat, ids, **kwargs):
        for row, pid in zip(raw_mat, ids):
            pid_i = int(pid)
            if pid_i in need_ids:
                captured_raw[pid_i] = row.copy()
        return orig_predict(raw_mat, ids, **kwargs)

    engine.predict = capture_predict
    stream = SessionBuffer(
        engine, max_wait_seconds=30.0, session_mode='guard',
        early_session_alerts=True, early_probe_policy='event', xai_enabled=False,
    )
    next_id = 0
    clock_base = 0.0
    for fi, pcap_path in enumerate(pcaps):
        first_ts = None
        with pcap_path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for local, (ts, packet) in enumerate(packets):
                if local >= limit_per_file:
                    break
                if first_ts is None:
                    first_ts = float(ts)
                clock = max(stream.watermark, clock_base + max(0.0, float(ts) - first_ts))
                stream.push_packet(packet, link, next_id, clock, dict(file_index=fi, local_packet_index=local, epoch_time=float(ts)))
                next_id += 1
        stream.finish_input()
        clock_base = stream.watermark + 1e-6

    source = engine.source
    b = source.bundle
    div0 = float(b['divisors'][0])
    div1 = float(b['divisors'][1])

    def score_from_xnorm(xn: np.ndarray) -> np.ndarray:
        mu = source.vae.encode(xn)
        xh = source.vae.decode(mu)
        rec = np.log1p(np.mean((xh - xn) ** 2, axis=1)) / div0
        d = mu - b['latent_center']
        maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, b['latent_precision'], d), 0.0)) / div1
        return np.maximum(rec, maha)

    rows_raw = []
    top_cols_list = []
    rand_cols_list = []
    all_cols = np.arange(len(FEATURES))
    for pid_i in sorted(captured_raw):
        rec = need_ids[pid_i]
        t_cols = [feat_to_idx[f['feature']] for f in rec['top_features'] if f['feature'] in feat_to_idx][:3]
        if not t_cols:
            continue
        other_cols = np.setdiff1d(all_cols, t_cols)
        r_cols = rng.choice(other_cols, size=len(t_cols), replace=False).tolist()
        rows_raw.append(captured_raw[pid_i])
        top_cols_list.append(t_cols)
        rand_cols_list.append(r_cols)

    x_base = transform(np.stack(rows_raw, axis=0), b['normalizer'])
    x_top = x_base.copy()
    x_rand = x_base.copy()
    for i, (tc, rc) in enumerate(zip(top_cols_list, rand_cols_list)):
        x_top[i, tc] = 0.0
        x_rand[i, rc] = 0.0

    s_base = score_from_xnorm(x_base)
    s_top = score_from_xnorm(x_top)
    s_rand = score_from_xnorm(x_rand)
    top_drop = float(np.mean(s_base - s_top))
    rand_drop = float(np.mean(s_base - s_rand))
    return dict(
        samples_evaluated=len(rows_raw),
        mean_base_score=round(float(np.mean(s_base)), 4),
        top3_masked_score_mean=round(float(np.mean(s_top)), 4),
        rand3_masked_score_mean=round(float(np.mean(s_rand)), 4),
        top3_score_drop_mean=round(top_drop, 4),
        random3_score_drop_mean=round(rand_drop, 4),
        fidelity_ratio=round(top_drop / max(1e-6, rand_drop), 2),
    )


def test_parity_and_clustering():
    print('=== 2. Parity, Fair Interleaved Timing & Quantitative XAI (5,593 pkts) ===', flush=True)
    pcaps = [
        DS_DIR / '00_mqttset_repro_normal.pcap',
        DS_DIR / '01_mqttset_repro_malformed1.pcap',
        DS_DIR / '02_mqttset_repro_flood1.pcap',
        DS_DIR / '03_mqttset_repro_malaria.pcap',
    ]
    file_names = ['normal', 'malformed', 'flood', 'malaria']
    expected_families = {
        'malformed': {'MQTT Malformed / Protocol Anomaly', 'TCP Scan / Connection Reset Anomaly', 'MQTT Session / Behavior Flood', 'MQTT Auth / Brute-Force Anomaly'},
        'flood': {'MQTT Flood / Oversized Payload', 'MQTT Session / Behavior Flood'},
        'malaria': {'MQTT Flood / Oversized Payload', 'MQTT Session / Behavior Flood'},
    }
    for p in pcaps:
        assert p.is_file(), f'Missing test PCAP: {p}'

    out_root = EXP_ROOT / 'outputs' / 'test_parity'
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    out_default = out_root / 'default_v8_1'
    out_exp = out_root / 'exp_v8_1'

    # Warm-up run (discarded from timing)
    print('[TIMING] Warm-up pass (discarded)...', flush=True)
    run_single(DEFAULT_ROOT, pcaps, out_root / '_warmup_def')
    run_single(EXP_ROOT, pcaps, out_root / '_warmup_exp')
    shutil.rmtree(out_root / '_warmup_def', ignore_errors=True)
    shutil.rmtree(out_root / '_warmup_exp', ignore_errors=True)

    # 3 interleaved pairs (alternating order)
    def_times = []
    exp_times = []
    for rep in range(3):
        if rep % 2 == 0:
            s_d = run_single(DEFAULT_ROOT, pcaps, out_default)
            s_e = run_single(EXP_ROOT, pcaps, out_exp)
        else:
            s_e = run_single(EXP_ROOT, pcaps, out_exp)
            s_d = run_single(DEFAULT_ROOT, pcaps, out_default)
        def_times.append(float(s_d['processing_seconds']))
        exp_times.append(float(s_e['processing_seconds']))

    # Exact parity verification on final artifacts
    rows_def = list(csv.reader((out_default / 'predictions.csv').open('r', encoding='utf-8')))
    rows_exp = list(csv.reader((out_exp / 'predictions.csv').open('r', encoding='utf-8')))
    assert len(rows_def) == len(rows_exp), f'Row count mismatch: {len(rows_def)} vs {len(rows_exp)}'
    mismatches = sum(1 for a, b in zip(rows_def, rows_exp) if a != b)
    assert mismatches == 0, f'predictions.csv mismatch count = {mismatches}'

    sum_def = json.loads((out_default / 'summary.json').read_text(encoding='utf-8'))
    sum_exp = json.loads((out_exp / 'summary.json').read_text(encoding='utf-8'))
    assert sum_def['decoder_forward_rows_total'] == sum_exp['decoder_forward_rows_total']

    # Full classification metrics on the 5,593-packet test (including FPR!)
    tp = fp = fn = tn = 0
    pkt_true_file = {}
    with (out_exp / 'predictions.csv').open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fi = int(r['input_file_index'])
            pid = int(r['global_packet_index'])
            pkt_true_file[pid] = file_names[fi]
            y = 0 if fi == 0 else 1
            a = int(r['operational_attack'])
            if y and a:
                tp += 1
            elif y and not a:
                fn += 1
            elif not y and a:
                fp += 1
            else:
                tn += 1
    clf_metrics = calc_metrics(tp, fp, fn, tn)

    exp_lines = (out_exp / 'explanations.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(exp_lines) == sum_exp['operational_alerts'] and len(exp_lines) > 0
    explanations = [json.loads(line) for line in exp_lines]

    for rec in explanations[:5]:
        assert len(rec['top_features']) == 3
        assert rec['cluster_id'].startswith('ANC_')
        assert rec['attribution_mode'] in ('reconstruction_mse', 'exit1_input_zscore')
        assert bool(rec.get('suggested_family'))

    # Quantitative XAI metrics: Family confusion matrix, Attack family accuracy, Cluster Purity/ARI/NMI
    family_cm = {fn_name: {} for fn_name in file_names}
    atk_true = []
    atk_cl = []
    atk_correct_fam = 0
    atk_total = 0
    for rec in explanations:
        src = pkt_true_file[int(rec['packet_index'])]
        fam = rec['suggested_family']
        family_cm[src][fam] = family_cm[src].get(fam, 0) + 1
        if src != 'normal':
            atk_true.append(src)
            atk_cl.append(rec['cluster_id'])
            atk_total += 1
            if fam in expected_families[src]:
                atk_correct_fam += 1

    atk_fam_acc = atk_correct_fam / max(1, atk_total)
    purity = compute_purity(atk_true, atk_cl)
    ari = float(adjusted_rand_score(atk_true, atk_cl))
    nmi = float(normalized_mutual_info_score(atk_true, atk_cl))

    # Fidelity test
    fidelity = evaluate_fidelity(pcaps, explanations, limit_per_file=1500, max_samples=500)
    assert fidelity['top3_score_drop_mean'] > fidelity['random3_score_drop_mean'], f'Fidelity check failed: {fidelity}'

    cl_sum = json.loads((out_exp / 'clusters_summary.json').read_text(encoding='utf-8'))
    assert cl_sum['num_clusters'] >= 2

    def_med = statistics.median(def_times)
    exp_med = statistics.median(exp_times)
    def_std = statistics.stdev(def_times) if len(def_times) > 1 else 0.0
    exp_std = statistics.stdev(exp_times) if len(exp_times) > 1 else 0.0

    report = {
        'packets_tested': sum_exp['packets_emitted'],
        'operational_alerts': sum_exp['operational_alerts'],
        'classification_metrics': clf_metrics,
        'predictions_exact_match': True,
        'decoder_forward_rows_total': sum_exp['decoder_forward_rows_total'],
        'explanations_count': len(exp_lines),
        'num_clusters': cl_sum['num_clusters'],
        'merged_pairs_count': cl_sum.get('merged_pairs_count', 0),
        'overflow_packets': cl_sum.get('overflow_packets', 0),
        'interleaved_timing_3x': {
            'default_runs_s': [round(t, 4) for t in def_times],
            'exp_runs_s': [round(t, 4) for t in exp_times],
            'default_median_s': round(def_med, 4),
            'default_std_s': round(def_std, 4),
            'exp_median_s': round(exp_med, 4),
            'exp_std_s': round(exp_std, 4),
            'overhead_seconds': round(exp_med - def_med, 4),
            'overhead_pct': round(100.0 * (exp_med - def_med) / max(1e-9, def_med), 2),
        },
        'quantitative_xai': {
            'attack_family_match_rate': round(atk_fam_acc, 4),
            'cluster_purity': round(purity, 4),
            'cluster_ari': round(ari, 4),
            'cluster_nmi': round(nmi, 4),
            'family_confusion_by_capture': family_cm,
            'attribution_fidelity': fidelity,
        },
    }
    (EXP_ROOT / 'TEST_REPORT.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[PASS] Parity, FPR, Timing & Quantitative XAI passed:', json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    test_unit()
    test_parity_and_clustering()
