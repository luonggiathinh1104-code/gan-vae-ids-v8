"""Sequential PCAP inference (V8.1 Torch-free ONNX FP32/INT8), bounded buffers and verified checkpoint resume."""
import os
NUMERICAL_ENV = {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
for _name, _value in NUMERICAL_ENV.items():
    os.environ.setdefault(_name, _value)
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import time

_EDGE_ROOT = str(Path(__file__).resolve().parent.parent)
if _EDGE_ROOT not in sys.path:
    sys.path.insert(0, _EDGE_ROOT)

from runtime.paths import RUNTIME_DIR as HERE, PROJECT_ROOT as PROJECT
from runtime.core.onnx_backend import DEFAULT_PRECISION, VALID_PRECISIONS, get_precision, get_ort_threads
from runtime.io.packet_io import open_capture
from runtime.io.stream import save_state, load_state
from runtime.io.session_stream import SessionBuffer
from runtime.controller import build_engine

try:
    import psutil
except ImportError:
    psutil = None

OUTPUTS = ['predictions.csv', 'windows.jsonl', 'buffer_log.jsonl', 'session_alerts.jsonl', 'explanations.jsonl']
ONNX_NAMES = ['vae_encoder.onnx', 'vae_decoder.onnx', 'diversity_head.onnx', 'eefp_exit1.onnx', 'eefp_exit2.onnx']
CONFORMAL_ONNX_NAMES = ['vae_encoder.onnx', 'vae_decoder.onnx', 'diversity_head.onnx', 'eefp_exit1_conformal.onnx', 'eefp_exit2_conformal.onnx']
STRICT_PURE_AI_EEFP_REL = 'artifacts/eefp_strict_pure_ai/eefp_conformal_strict_pure_ai.pkl'


def discover_runtime_sources(precision: str, conformal_eefp: bool = False, strict_eefp_active: bool = False):
    """Deterministically enumerate all runtime code, profiles, artifacts, and ONNX models for SHA256 locking."""
    rels = []
    for fp in sorted(HERE.rglob('*')):
        if not fp.is_file() or '__pycache__' in fp.parts:
            continue
        rel = fp.relative_to(HERE).as_posix()
        if rel.startswith('models/') or rel.startswith('artifacts/eefp_strict_pure_ai/models/'):
            continue
        if fp.suffix in ('.py', '.json', '.pkl'):
            rels.append(rel)
    if conformal_eefp and strict_eefp_active:
        model_rels = [
            f'models/{precision}/vae_encoder.onnx',
            f'models/{precision}/vae_decoder.onnx',
            f'models/{precision}/diversity_head.onnx',
            f'artifacts/eefp_strict_pure_ai/models/{precision}/eefp_exit1_conformal.onnx',
            f'artifacts/eefp_strict_pure_ai/models/{precision}/eefp_exit2_conformal.onnx',
        ]
    else:
        names = CONFORMAL_ONNX_NAMES if conformal_eefp else ONNX_NAMES
        model_rels = [f'models/{precision}/{n}' for n in names]
    return rels + model_rels, model_rels


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _rss_mb():
    if psutil is None:
        return None
    try:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pcap', nargs='+', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--precision', choices=list(VALID_PRECISIONS), default=None,
                   help=f'ONNX quantization precision (default: env V8_PRECISION or {DEFAULT_PRECISION})')
    p.add_argument('--ort-threads', type=int, default=None,
                   help='ONNX Runtime intra-op CPU threads (default: env V8_ORT_THREADS or 1)')
    p.add_argument('--max-packets', type=int, default=None,
                   help='Maximum packets per window batch [1..1000] (default: 1000, or 256 with --realtime-profile)')
    p.add_argument('--max-buffer-seconds', type=float, default=None,
                   help='Maximum buffer wait seconds (default: 30.0, or 5.0 with --realtime-profile)')
    p.add_argument('--adaptive-flush-seconds', type=float, default=None,
                   help='Flush early on protocol/session risk after N seconds (default: None, or 2.0 with --realtime-profile)')
    p.add_argument('--realtime-profile', action='store_true',
                   help='Low-latency edge preset: max_packets=256, max_buffer_seconds=5.0, adaptive_flush_seconds=2.0')
    p.add_argument('--limit-per-file', type=int, default=0)
    p.add_argument('--fixed', action='store_true')
    p.add_argument('--disable-early-exit', action='store_true')
    p.add_argument('--disable-eefp', action='store_true')
    p.add_argument('--disable-eefp-exit2', action='store_true')
    p.add_argument('--pure-ai', action='store_true',
                   help='Default (backward-compatible alias): disable attack-detection rule overrides')
    p.add_argument('--strict-pure-ai', action='store_true',
                   help='Default (backward-compatible alias): disable attack-detection rules AND all 4 benign FP-suppression helpers')
    p.add_argument('--allow-benign-helpers', action='store_true',
                   help='Opt-in Tier-2 comparison: keep 0 attack rules but re-enable the 4 benign FP-suppression helpers')
    p.add_argument('--legacy-attack-rules', action='store_true',
                   help='Opt-in legacy comparison only: re-enable attack-detection rule overrides')
    p.add_argument('--disable-xai', action='store_true')
    p.add_argument('--no-explanations-jsonl', action='store_true')
    p.add_argument('--xai-top-k', type=int, default=3)
    p.add_argument('--xai-sim-threshold', type=float, default=0.78)
    p.add_argument('--xai-max-clusters', type=int, default=32)
    p.add_argument('--eefp-model', type=Path, default=None)
    p.add_argument('--eefp-tau-normal', type=float, default=None)
    p.add_argument('--eefp-tau-attack', type=float, default=None)
    p.add_argument('--conformal-eefp', action='store_true')
    p.add_argument('--legacy-nonconformal-eefp', action='store_true')
    p.add_argument('--conformal-alpha', type=float, default=None)
    p.add_argument('--conformal-epsilon', type=float, default=None)
    p.add_argument('--conformal-delta', type=float, default=None)
    p.add_argument('--conformal-eta', type=float, default=0.10)
    p.add_argument('--stop-after', type=int, default=0)
    p.add_argument('--session-mode', choices=['observe', 'guard'], default='guard')
    p.add_argument('--early-session-alerts', action='store_true')
    p.add_argument('--preserve-unverified-source-alerts', action='store_true')
    p.add_argument('--reference-lifecycle', action='store_true')
    p.add_argument('--robust-reference', action='store_true')
    p.add_argument('--selective-union', action='store_true')
    p.add_argument('--early-probe-policy', choices=['interval', 'event'], default='interval')
    p.add_argument('--policy', choices=['baseline', 'conditional', 'routed', 'cohort_routed', 'coverage_routed',
                                        'bounded_routed', 'causal_routed', 'past_routed', 'historical_routed',
                                        'temporal', 'temporal_balanced'], default='bounded_routed')
    p.add_argument('--freeze-marker', type=Path, default=PROJECT / '.project_checks/FREEZE_REQUESTED.json')
    a = p.parse_args()
    if a.strict_pure_ai and a.legacy_attack_rules:
        p.error('--strict-pure-ai cannot be combined with --legacy-attack-rules')
    if a.strict_pure_ai and a.allow_benign_helpers:
        p.error('--strict-pure-ai cannot be combined with --allow-benign-helpers')
    if a.legacy_attack_rules and a.allow_benign_helpers:
        p.error('--legacy-attack-rules cannot be combined with --allow-benign-helpers')
    pure_ai_enabled = not bool(a.legacy_attack_rules)
    strict_pure_ai_enabled = pure_ai_enabled and (not bool(a.allow_benign_helpers))
    if a.strict_pure_ai:
        pure_ai_enabled = True
        strict_pure_ai_enabled = True

    if a.precision is not None:
        os.environ['V8_PRECISION'] = a.precision
    if a.ort_threads is not None:
        os.environ['V8_ORT_THREADS'] = str(max(1, a.ort_threads))

    precision = get_precision()
    ort_threads = get_ort_threads()
    if a.max_packets is None:
        a.max_packets = 256 if a.realtime_profile else 1000
    if a.max_buffer_seconds is None:
        a.max_buffer_seconds = 5.0 if a.realtime_profile else 30.0
    if a.adaptive_flush_seconds is None and a.realtime_profile:
        a.adaptive_flush_seconds = 2.0
    if not (1 <= a.max_packets <= 1000):
        p.error('--max-packets must be between 1 and 1000')
    if a.stop_after < 0 or a.limit_per_file < 0:
        p.error('Packet limits must be nonnegative')
    if a.freeze_marker.exists():
        raise SystemExit('Quota freeze marker present; no new inference started')

    strict_eefp_path = HERE / STRICT_PURE_AI_EEFP_REL
    conformal_flag = bool(a.conformal_eefp)
    if (
        (not a.resume)
        and pure_ai_enabled
        and (not a.disable_eefp)
        and (a.eefp_model is None)
        and (not a.legacy_nonconformal_eefp)
    ):
        conformal_flag = True
    if conformal_flag and (not a.disable_eefp) and (a.eefp_model is None) and pure_ai_enabled and (not a.resume) and (not a.legacy_nonconformal_eefp):
        if not strict_eefp_path.is_file():
            raise FileNotFoundError(
                f'Missing required Pure-AI Clean-6Split WinDisjoint Conformal EEFP artifact (no silent fallback): {strict_eefp_path}'
            )
    strict_eefp_active = (
        conformal_flag
        and (not a.disable_eefp)
        and (a.eefp_model is None)
        and pure_ai_enabled
        and (not a.legacy_nonconformal_eefp)
        and strict_eefp_path.is_file()
    )
    if a.resume and (a.resume / 'config.json').is_file():
        rcfg = json.loads((a.resume / 'config.json').read_text(encoding='utf-8'))
        conformal_flag = bool(rcfg.get('conformal_eefp', conformal_flag))
        strict_eefp_active = bool(rcfg.get('strict_eefp_active', False))
    all_sources, model_rel_paths = discover_runtime_sources(
        precision, conformal_eefp=conformal_flag, strict_eefp_active=strict_eefp_active
    )
    code_hashes = {n: sha(HERE / n) for n in all_sources}
    onnx_model_bytes = sum((HERE / n).stat().st_size for n in model_rel_paths)

    if a.resume:
        if a.pcap or a.out:
            p.error('--resume cannot be combined with --pcap/--out')
        out = a.resume
        if (out / 'summary.json').exists() and json.loads((out / 'summary.json').read_text()).get('completed'):
            raise SystemExit('Run already completed; nothing to resume')
        meta = json.loads((out / 'checkpoint.json').read_text())
        assert meta['code_hashes'] == code_hashes, 'Runtime artifacts changed since checkpoint'
        assert sha(out / 'state.joblib') == meta['state_sha256'], 'Checkpoint incomplete or modified'
        for f in meta['inputs']:
            assert sha(f['path']) == f['sha256'], 'Input PCAP changed'
        state = load_state(out / 'state.joblib')
        config = state['config']
        for name, size in state['output_offsets'].items():
            path = out / name
            assert path.stat().st_size >= size, 'Committed output is missing'
            with path.open('r+b') as f:
                f.truncate(size)
    else:
        if not a.pcap or not a.out:
            p.error('--pcap and --out are required for a new run')
        out = a.out
        out.mkdir(parents=True, exist_ok=False)
        config = dict(
            version=f'V8.1Exp-Edge-ONNX-{precision}-XAI-20261209',
            precision=precision,
            ort_threads=ort_threads,
            onnx_model_bytes=onnx_model_bytes,
            torch_free=True,
            early_exit=not a.disable_early_exit,
            eefp_enabled=not a.disable_eefp,
            eefp_exit2_enabled=not a.disable_eefp_exit2,
            pure_ai=bool(pure_ai_enabled),
            strict_pure_ai=bool(strict_pure_ai_enabled),
            allow_benign_helpers=bool(a.allow_benign_helpers),
            strict_eefp_active=bool(strict_eefp_active),
            conformal_eefp=bool(conformal_flag),
            legacy_nonconformal_eefp=bool(a.legacy_nonconformal_eefp),
            legacy_attack_rules=bool(a.legacy_attack_rules),
            xai_enabled=not a.disable_xai,
            write_explanations=not a.no_explanations_jsonl,
            xai_top_k=a.xai_top_k,
            xai_sim_threshold=a.xai_sim_threshold,
            xai_max_clusters=a.xai_max_clusters,
            eefp_tau_normal=a.eefp_tau_normal,
            eefp_tau_attack=a.eefp_tau_attack,
            policy=a.policy,
            session_mode=a.session_mode,
            files=[dict(path=str(f.resolve()), sha256=sha(f)) for f in a.pcap],
            numerical_environment=NUMERICAL_ENV,
            early_session_alerts=a.early_session_alerts,
            preserve_unverified_source_alerts=a.preserve_unverified_source_alerts,
            reference_lifecycle=a.reference_lifecycle,
            selective_union=a.selective_union,
            robust_reference=a.robust_reference,
            early_probe_policy=a.early_probe_policy,
            realtime_profile=bool(a.realtime_profile),
            max_packets=a.max_packets,
            max_buffer_seconds=a.max_buffer_seconds,
            adaptive_flush_seconds=a.adaptive_flush_seconds,
            limit_per_file=a.limit_per_file,
            fixed=a.fixed,
            code_hashes=code_hashes,
        )
        (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        engine = build_engine(
            policy=a.policy, adaptation=not a.fixed, session_mode=a.session_mode,
            reference_lifecycle=a.reference_lifecycle, robust_reference=a.robust_reference,
            selective_union=a.selective_union,
        )
        if hasattr(engine, 'eefp_enabled'):
            engine.eefp_enabled = not a.disable_eefp
            engine.eefp_exit2_enabled = not a.disable_eefp_exit2
            engine.eefp_tau_normal = a.eefp_tau_normal
            engine.eefp_tau_attack = a.eefp_tau_attack
            if conformal_flag:
                engine.conformal_eefp = True
                engine.conformal_alpha = a.conformal_alpha
                engine.conformal_epsilon = a.conformal_epsilon
                if a.conformal_delta is not None:
                    engine.conformal_delta = float(a.conformal_delta)
                engine.conformal_eta = float(a.conformal_eta)
                if engine.eefp_enabled:
                    from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
                    conf_path = a.eefp_model if a.eefp_model is not None else (strict_eefp_path if strict_eefp_active else (HERE / 'artifacts' / 'eefp_conformal.pkl'))
                    engine.eefp = ConformalEEFPPredictor(conf_path, alpha=a.conformal_alpha, epsilon=a.conformal_epsilon)
                    config['eefp_artifact_path'] = str(Path(conf_path).resolve())
                    config['eefp_artifact_version'] = str(getattr(engine.eefp, 'artifact_version', 'legacy_t3_conformal'))
                    config['eefp_manifest_sha256'] = getattr(engine.eefp, 'manifest_sha256', None)
                    config['eefp_verified_onnx_sha256'] = dict(getattr(engine.eefp, 'verified_onnx_sha256', {}))
                    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
                else:
                    engine.eefp = None
            elif engine.eefp_enabled and a.eefp_model is not None:
                from runtime.early_exit.eefp_predictor import EEFPPredictor
                engine.eefp = EEFPPredictor(a.eefp_model)
            elif engine.eefp_enabled and engine.eefp is None and (HERE / 'artifacts' / 'eefp_model.pkl').is_file():
                from runtime.early_exit.eefp_predictor import EEFPPredictor
                engine.eefp = EEFPPredictor(HERE / 'artifacts' / 'eefp_model.pkl')
        state = dict(
            config=config,
            stream=SessionBuffer(
                engine, max_packets=a.max_packets, max_wait_seconds=a.max_buffer_seconds, session_mode=a.session_mode,
                early_session_alerts=a.early_session_alerts, early_probe_policy=a.early_probe_policy,
                adaptive_flush_seconds=a.adaptive_flush_seconds,
                xai_enabled=not a.disable_xai, xai_top_k=a.xai_top_k,
                xai_sim_threshold=a.xai_sim_threshold, xai_max_clusters=a.xai_max_clusters,
                write_explanations=not a.no_explanations_jsonl,
                pure_ai=bool(pure_ai_enabled),
                strict_pure_ai=bool(strict_pure_ai_enabled),
            ),
            cursor=dict(file_index=0, byte_offset=None, next_local_packet=0, first_timestamp=None, clock_base=0.),
            next_id=0,
            totals=dict(
                precision=precision, ort_threads=ort_threads, onnx_model_bytes=onnx_model_bytes,
                eefp_artifact_path=config.get('eefp_artifact_path'),
                eefp_artifact_version=config.get('eefp_artifact_version'),
                pure_ai=bool(pure_ai_enabled),
                strict_pure_ai=bool(strict_pure_ai_enabled),
                session_risk_packets=0, protocol_error_packets=0, session_core_excluded=0,
                session_behavior_events=0, packets_read=0, packets_emitted=0, windows=0,
                source_alerts=0, operational_alerts=0, reference_updates=0, effective_threshold_changes=0,
                rollbacks=0, timeouts=0, timeout_bound_exceeded=0, max_buffer_wait_seconds=0.,
                processing_seconds=0., peak_rss_mb=0., per_file=[],
            ),
            output_offsets={},
        )
        state['stream'].engine.preserve_unverified_source_alerts = a.preserve_unverified_source_alerts
        state['stream'].engine.early_exit = not a.disable_early_exit
        with (out / 'predictions.csv').open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow([
                'global_packet_index', 'input_file_index', 'packet_index_in_file', 'epoch_time', 'window',
                'source_attack', 'operational_attack', 'score', 'scalar_threshold', 'reference_generation',
                'session_id', 'protocol_status', 'protocol_error', 'session_risk', 'core_allowed',
                'payload_bytes', 'emitted_at', 'scorer', 'scorer_reference_generation', 'stable_cohort',
                'own_session_risk', 'reassembled_feature',
            ])
        for name in OUTPUTS[1:]:
            (out / name).write_text('', encoding='utf-8')

    stream = state['stream']
    total = state['totals']
    cursor = state['cursor']
    started = time.perf_counter()
    new_packets = 0
    paused = False
    handles = {n: (out / n).open('a', encoding='utf-8', buffering=1024 * 1024, newline='' if n.endswith('.csv') else None) for n in OUTPUTS}
    writer = csv.writer(handles['predictions.csv'])

    def emit(event):
        if event is None:
            return
        r = event['result']
        items = event['packets']
        src_atk = r['source_attack']
        op_atk = r['attack']
        scores = r['score']
        win = r['window']
        tau = r['scalar_threshold']
        ref_gen = r['reference_generation']
        emitted_at = r['emitted_at']
        srecs = r['session_records']
        rows = [
            [
                item['packet_index'], item['metadata']['file_index'], item['metadata']['local_packet_index'],
                item['metadata']['epoch_time'], win, int(src_atk[j]), int(op_atk[j]), float(scores[j]),
                tau, ref_gen, o['session_id'] or '', o['status'], int(o['protocol_error']),
                int(o['session_risk']), int(o['core_allowed']), o['payload_bytes'], emitted_at,
                o['scorer'], o['scorer_reference_generation'], int(o['stable_cohort']),
                int(o['own_session_risk']), int(o['reassembled_feature']),
            ]
            for j, (item, o) in enumerate(zip(items, srecs))
        ]
        writer.writerows(rows)
        handles['windows.jsonl'].write(json.dumps({
            k: v for k, v in r.items() if k not in ['attack', 'source_attack', 'score', 'session_records', 'eefp_exit1_normal_mask', 'explanations']
        }) + '\n')
        for exp_row in r.get('explanations', ()):
            handles['explanations.jsonl'].write(json.dumps(exp_row) + '\n')
        for row in list(stream.engine.buffer)[-r['selected']:]:
            handles['buffer_log.jsonl'].write(json.dumps(row) + '\n')
        total['packets_emitted'] += len(items)
        total['windows'] += 1
        total['source_alerts'] += int((r['source_attack'] == 1).sum())
        total['operational_alerts'] += int(r['attack'].sum())
        for key in [
            'source_decisions_skipped', 'early_exit_packets', 'diversity_accepted', 'diversity_decoder_rows',
            'r743_fallback_packets', 'diversity_mqtt_rechecked', 'diversity_mqtt_suppressed', 'observer_windows',
            'early_audited', 'early_disagreements', 'eefp_exit1_total', 'eefp_exit1_normal', 'eefp_exit1_attack',
            'eefp_exit2_total', 'eefp_exit2_normal', 'eefp_exit2_attack', 'online_ref_exit1_normal',
            'v8_exit1_packets', 'v8_exit2_packets', 'v8_exit3_packets', 'decoder_forward_rows_flush',
            'xai_attack_explained',
        ]:
            total[key] = total.get(key, 0) + r.get(key, 0)
        total['reference_updates'] += int(r['reference_refreshed'])
        total['effective_threshold_changes'] += int(r['effective_thresholds_changed'])
        total['rollbacks'] += int(r['rollback'])
        total['timeouts'] += int(r['flush_reason'] == 'timeout')
        total['adaptive_flushes'] = total.get('adaptive_flushes', 0) + int(r['flush_reason'] == 'adaptive_risk')
        total['warmup_windows'] = total.get('warmup_windows', 0) + int(bool(r.get('warming_up', False)))
        total['warmup_alerts'] = total.get('warmup_alerts', 0) + int(r.get('warmup_alerts', 0))
        total['timeout_bound_exceeded'] += int(r['timeout_bound_exceeded'])
        total['max_buffer_wait_seconds'] = max(total['max_buffer_wait_seconds'], r['max_buffer_wait_seconds'])
        for key in ['session_risk_packets', 'protocol_error_packets', 'session_core_excluded']:
            total[key] += r[key]
        total['session_behavior_events'] += len(r['session_behavior_events'])
        rss = _rss_mb()
        if rss is not None:
            total['peak_rss_mb'] = max(total.get('peak_rss_mb', 0.0), rss)

    def checkpoint(reason):
        for f in handles.values():
            f.flush()
        state['output_offsets'] = {n: (out / n).stat().st_size for n in OUTPUTS}
        total['processing_seconds'] += time.perf_counter() - started
        save_state(out / 'state.joblib', state)
        meta = dict(
            reason=reason, code_hashes=code_hashes, inputs=config['files'],
            state_sha256=sha(out / 'state.joblib'), cursor=cursor,
            packets_read=total['packets_read'], packets_emitted=total['packets_emitted'],
            pending=len(stream.pending), completed=False,
        )
        temp = out / 'checkpoint.json.tmp'
        temp.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        temp.replace(out / 'checkpoint.json')
        (out / 'PAUSED.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    try:
        for fi in range(cursor['file_index'], len(config['files'])):
            path = Path(config['files'][fi]['path'])
            with path.open('rb') as src:
                link, packets, _ = open_capture(src)
                if link not in [1, 113]:
                    raise ValueError('Ethernet or Linux cooked113 capture required')
                if cursor['byte_offset'] is not None:
                    src.seek(cursor['byte_offset'])
                local = cursor['next_local_packet']
                for ts, packet in packets:
                    if config['limit_per_file'] and local >= config['limit_per_file']:
                        break
                    if cursor['first_timestamp'] is None:
                        cursor['first_timestamp'] = float(ts)
                    clock = max(stream.watermark, cursor['clock_base'] + max(0., float(ts) - cursor['first_timestamp']))
                    metadata = dict(file_index=fi, local_packet_index=local, epoch_time=float(ts))
                    for event in stream.push_packet(packet, link, state['next_id'], clock, metadata):
                        emit(event)
                    for alert in stream.drain_alerts():
                        handles['session_alerts.jsonl'].write(json.dumps(alert) + '\n')
                    state['next_id'] += 1
                    local += 1
                    new_packets += 1
                    total['packets_read'] += 1
                    cursor.update(file_index=fi, byte_offset=src.tell(), next_local_packet=local)
                    if a.freeze_marker.exists() or (a.stop_after and new_packets >= a.stop_after):
                        checkpoint('quota_freeze' if a.freeze_marker.exists() else 'controlled_pause')
                        paused = True
                        break
                if paused:
                    break
                emit(stream.finish_input())
                total['per_file'].append(dict(file_index=fi, path=str(path), packets=local))
                cursor.update(file_index=fi + 1, byte_offset=None, next_local_packet=0,
                              first_timestamp=None, clock_base=stream.watermark + 1e-6)
        if not paused:
            total['processing_seconds'] += time.perf_counter() - started
            total['completed'] = True
            total['decoder_forward_rows_total'] = stream.engine.source.vae.decoder.measured_forward_rows
            total['network_model_unchanged'] = all(sha(HERE / n) == code_hashes[n] for n in model_rel_paths)
            rss = _rss_mb()
            if rss is not None:
                total['peak_rss_mb'] = max(total.get('peak_rss_mb', 0.0), rss)
            total['session_inspector'] = stream.inspector.summary()
            total['early_session_alerts'] = dict(stream.early_alerts.stats) if stream.early_alerts is not None else dict(enabled=False)
            if getattr(stream, 'latent_clusterer', None) is not None:
                stream.latent_clusterer.consolidate()
                cluster_summary = stream.latent_clusterer.summary()
            else:
                cluster_summary = dict(enabled=False)
            total['xai_clustering'] = cluster_summary
            (out / 'clusters_summary.json').write_text(json.dumps(cluster_summary, indent=2), encoding='utf-8')
            (out / 'summary.json').write_text(json.dumps(total, indent=2), encoding='utf-8')
            (out / 'buffer_snapshot.json').write_text(json.dumps(list(stream.engine.buffer), indent=2), encoding='utf-8')
            (out / 'PAUSED.json').unlink(missing_ok=True)
            print(json.dumps(total), flush=True)
        else:
            print(json.dumps(dict(
                paused=True, reason=json.loads((out / 'checkpoint.json').read_text())['reason'],
                pending=len(stream.pending), packets_read=total['packets_read'],
            )), flush=True)
    except Exception as exc:
        (out / 'FAILED.json').write_text(json.dumps(dict(completed=False, error=str(exc), totals=total)), encoding='utf-8')
        raise
    finally:
        for f in handles.values():
            f.close()


if __name__ == '__main__':
    main()
