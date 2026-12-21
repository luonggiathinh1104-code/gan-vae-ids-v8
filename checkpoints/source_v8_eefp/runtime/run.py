"""Sequential PCAP inference, bounded buffers and verified checkpoint resume."""
import os
# Apply before NumPy/Torch load in a fresh CLI process. Different BLAS
# dispatch/reduction paths otherwise perturb resumed float32 scores on this
# host even with identical weights and packet state. Keep the arithmetic
# reproducible without rounding scores or changing decision thresholds.
NUMERICAL_ENV={'MKL_CBWR':'COMPATIBLE','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
for _name,_value in NUMERICAL_ENV.items():os.environ[_name]=_value
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time
from features import HERE,PROJECT,record
from engine import FinalIDS
from packet_io import open_capture
from stream import PacketBuffer,save_state,load_state
from session_stream import SessionBuffer
from controller import build_engine

SOURCES_TELEMETRY=['decoder_telemetry.py']
OUTPUTS=['predictions.csv','windows.jsonl','buffer_log.jsonl','session_alerts.jsonl']
SOURCES=['run.py','engine.py','stream.py','session_stream.py','behavior.py','behavior_profile.json','mqtt_session.py','model.py','features.py','signatures.py','packet_io.py','calibrate_windows.py','model.joblib','runtime_bundle.joblib','admission.joblib','window_profiles.json','vendor/edge_clean_pcap_data.py','vendor/edge_ganvae_baseline_v3.py']
SOURCES += ['controller.py','routed.py','temporal.py','engine_r5.py','engine_r7.py']
SOURCES += ['reassembled_view.py','governed.py']
SOURCES += ['early_alerts.py','mqtt_behavior.py','mqtt_behavior.joblib']
SOURCES += ['reference_lifecycle.py']
SOURCES += ['robust_reference.py']
SOURCES += ['robust_reference_v2.py']
SOURCES += ['selective_union.py']
SOURCES += ['midstream_router.py','routed_r2.py','governed_r2.py','engine_r2.py']
SOURCES += ['control_calibration.py','control_profile.json']
SOURCES += ['protocol_reference.py']
SOURCES += ['media_context.py']
SOURCES += ['source_envelope.py','source_media_envelope.json']
SOURCES += ['diversity.py','early_diverse.py','diversity.joblib']
SOURCES += ['transport_application.py','causal_reference.py','stream_observer.py','link_context.py','population_profile.json']
SOURCES += SOURCES_TELEMETRY
SOURCES += ['event_review_profile.json','quality_exit.py','quality_exit.joblib','benign_protocol.py','benign_protocol.joblib','session_quality.py','session_quality.joblib','target_reference.py','media_target.py','eefp_predictor.py','eefp_model.joblib']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pcap',nargs='+',type=Path);p.add_argument('--out',type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--max-buffer-seconds',type=float,default=30.);p.add_argument('--limit-per-file',type=int,default=0);p.add_argument('--fixed',action='store_true')
    p.add_argument('--disable-early-exit',action='store_true',help='Ablation: full diversity teacher with R743 fallback')
    p.add_argument('--disable-eefp',action='store_true',help='V8 ablation: disable EEFP Exit-1/Exit-2 meta-predictors (runs V7 predecoder)')
    p.add_argument('--disable-eefp-exit2',action='store_true',help='V8.1 ablation: disable EEFP Exit-2 meta-predictor (Exit-1 EEFP remains active)')
    p.add_argument('--eefp-model',type=Path,default=None,help='Path to trained eefp_model.joblib')
    p.add_argument('--eefp-tau-normal',type=float,default=None,help='Override EEFP exit threshold for Exit-1 Normal predictions')
    p.add_argument('--eefp-tau-attack',type=float,default=None,help='Override EEFP exit threshold for Exit-1 Attack predictions')
    p.add_argument('--stop-after',type=int,default=0,help='Pause after this many newly read packets, for controlled runs')
    p.add_argument('--session-mode',choices=['observe','guard'],default='guard')
    p.add_argument('--early-session-alerts',action='store_true',help='Separate early session suspicions; final packet decisions remain buffered')
    p.add_argument('--preserve-unverified-source-alerts',action='store_true',help='Retain frozen-source model alerts when inspector has no session evidence')
    p.add_argument('--reference-lifecycle',action='store_true',help='Experimental prior-window fit/holdout/deploy with bounded rollback')
    p.add_argument('--robust-reference',action='store_true',help='Experimental bounded incremental pseudo-reference bank')
    p.add_argument('--selective-union',action='store_true',help='Experimental union of two R2 routes; may add false positives and CPU cost')
    p.add_argument('--early-probe-policy',choices=['interval','event'],default='interval',help='Probe cadence for separate early session suspicions')
    p.add_argument('--policy',choices=['baseline','conditional','routed','cohort_routed','coverage_routed','bounded_routed','causal_routed','past_routed','historical_routed','temporal','temporal_balanced'],default='bounded_routed')
    p.add_argument('--freeze-marker',type=Path,default=PROJECT/'.project_checks/FREEZE_REQUESTED.json');a=p.parse_args()
    if a.stop_after<0 or a.limit_per_file<0:p.error('Packet limits must be nonnegative')
    if a.early_session_alerts and (a.session_mode!='guard' or a.policy!='bounded_routed'):p.error('--early-session-alerts requires bounded_routed and guard')
    if a.preserve_unverified_source_alerts and (a.session_mode!='guard' or a.policy!='bounded_routed'):p.error('--preserve-unverified-source-alerts requires bounded_routed and guard')
    if a.reference_lifecycle and (a.session_mode!='guard' or a.policy!='bounded_routed'):p.error('--reference-lifecycle requires bounded_routed and guard')
    if a.robust_reference and (a.session_mode!='guard' or a.policy!='bounded_routed'):p.error('--robust-reference requires bounded_routed and guard')
    if a.reference_lifecycle and a.robust_reference:p.error('Choose one experimental reference policy')
    if sum([a.reference_lifecycle,a.robust_reference,a.selective_union])>1:p.error('Choose one experimental reference policy')
    if a.selective_union and (a.session_mode!='guard' or a.policy!='bounded_routed'):p.error('--selective-union requires bounded_routed and guard')
    if a.early_probe_policy!='interval' and not a.early_session_alerts:p.error('--early-probe-policy event requires --early-session-alerts')
    if a.freeze_marker.exists():raise SystemExit('Quota freeze marker present; no new inference started')
    code_hashes={n:sha(HERE/n) for n in SOURCES}
    if a.resume:
        if a.pcap or a.out:p.error('--resume cannot be combined with --pcap/--out')
        out=a.resume
        if (out/'summary.json').exists() and json.loads((out/'summary.json').read_text()).get('completed'):raise SystemExit('Run already completed; nothing to resume')
        meta=json.loads((out/'checkpoint.json').read_text());assert meta['code_hashes']==code_hashes,'Runtime artifacts changed since checkpoint'
        assert sha(out/'state.joblib')==meta['state_sha256'],'Checkpoint incomplete or modified'
        for f in meta['inputs']:assert sha(f['path'])==f['sha256'],'Input PCAP changed'
        state=load_state(out/'state.joblib');config=state['config']
        # A crash after an output write but before committing state must not
        # duplicate packet decisions on resume. Only generated log tails move.
        for name,size in state['output_offsets'].items():
            path=out/name;assert path.stat().st_size>=size,'Committed output is missing'
            with path.open('r+b') as f:f.truncate(size)
    else:
        if not a.pcap or not a.out:p.error('--pcap and --out are required for a new run')
        out=a.out;out.mkdir(parents=True,exist_ok=False)
        config=dict(version='V8.1-R746-EEFP-Combo123-20261122',early_exit=not a.disable_early_exit,eefp_enabled=not a.disable_eefp,eefp_exit2_enabled=not a.disable_eefp_exit2,eefp_tau_normal=a.eefp_tau_normal,eefp_tau_attack=a.eefp_tau_attack,policy=a.policy,session_mode=a.session_mode,files=[dict(path=str(f.resolve()),sha256=sha(f)) for f in a.pcap],
            numerical_environment=NUMERICAL_ENV,
            early_session_alerts=a.early_session_alerts,
            preserve_unverified_source_alerts=a.preserve_unverified_source_alerts,
            reference_lifecycle=a.reference_lifecycle,
            selective_union=a.selective_union,
            robust_reference=a.robust_reference,robust_reference_variant='anchored_v2' if a.robust_reference else None,early_probe_policy=a.early_probe_policy,
            max_packets=1000,max_buffer_seconds=a.max_buffer_seconds,limit_per_file=a.limit_per_file,fixed=a.fixed,
            code_hashes=code_hashes,source_only_neural_fit=False,source_backbone_frozen=True,benign_target_exit_head_fit=True,network_weights_frozen=True,no_labels_or_dataset_selector=True,mqtt_diversity_recheck_after_r743=True,mqtt_recheck_is_early_exit=False,
            scalar_policy='Fixed source scalar; reference/divisor updates change effective channel thresholds',
            time_policy='PCAP event-time timeout; live callers must poll the buffer deadline. CPU inference delay is additional.',
            scope='Known-corpus research candidate. Default bounded policy fits current buffer; experimental past/causal policies use prior reference. No independent validation claim.')
        (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        engine=build_engine(policy=a.policy,adaptation=not a.fixed,session_mode=a.session_mode,reference_lifecycle=a.reference_lifecycle,robust_reference=a.robust_reference,selective_union=a.selective_union)
        if hasattr(engine,'eefp_enabled'):
            engine.eefp_enabled=not a.disable_eefp
            engine.eefp_exit2_enabled=not a.disable_eefp_exit2
            engine.eefp_tau_normal=a.eefp_tau_normal
            engine.eefp_tau_attack=a.eefp_tau_attack
            if engine.eefp_enabled and a.eefp_model is not None:
                from eefp_predictor import EEFPPredictor
                engine.eefp=EEFPPredictor(a.eefp_model)
            elif engine.eefp_enabled and engine.eefp is None and (HERE/'eefp_model.joblib').is_file():
                from eefp_predictor import EEFPPredictor
                engine.eefp=EEFPPredictor(HERE/'eefp_model.joblib')
        state=dict(config=config,stream=SessionBuffer(engine,max_wait_seconds=a.max_buffer_seconds,session_mode=a.session_mode,early_session_alerts=a.early_session_alerts,early_probe_policy=a.early_probe_policy),
            cursor=dict(file_index=0,byte_offset=None,next_local_packet=0,first_timestamp=None,clock_base=0.),next_id=0,
            totals=dict(session_risk_packets=0,protocol_error_packets=0,session_core_excluded=0,session_behavior_events=0,packets_read=0,packets_emitted=0,windows=0,source_alerts=0,operational_alerts=0,reference_updates=0,effective_threshold_changes=0,
                rollbacks=0,timeouts=0,timeout_bound_exceeded=0,max_buffer_wait_seconds=0.,processing_seconds=0.,per_file=[]),output_offsets={})
        state['stream'].engine.preserve_unverified_source_alerts=a.preserve_unverified_source_alerts
        state['stream'].engine.early_exit=not a.disable_early_exit
        with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
            csv.writer(f).writerow(['global_packet_index','input_file_index','packet_index_in_file','epoch_time','window','source_attack','operational_attack','score','scalar_threshold','reference_generation','session_id','protocol_status','protocol_error','session_risk','core_allowed','payload_bytes','emitted_at','scorer','scorer_reference_generation','stable_cohort','own_session_risk','reassembled_feature'])
        for name in OUTPUTS[1:]:(out/name).write_text('',encoding='utf-8')
    stream=state['stream'];total=state['totals'];cursor=state['cursor'];started=time.perf_counter();new_packets=0;paused=False
    handles={n:(out/n).open('a',encoding='utf-8',newline='' if n.endswith('.csv') else None) for n in OUTPUTS};writer=csv.writer(handles['predictions.csv'])
    def emit(event):
        if event is None:return
        r=event['result'];items=event['packets']
        for j,item in enumerate(items):
            m=item['metadata'];o=r['session_records'][j];writer.writerow([item['packet_index'],m['file_index'],m['local_packet_index'],m['epoch_time'],r['window'],int(r['source_attack'][j]),int(r['attack'][j]),float(r['score'][j]),r['scalar_threshold'],r['reference_generation'],o['session_id'] or '',o['status'],int(o['protocol_error']),int(o['session_risk']),int(o['core_allowed']),o['payload_bytes'],r['emitted_at'],o['scorer'],o['scorer_reference_generation'],int(o['stable_cohort']),int(o['own_session_risk']),int(o['reassembled_feature'])])
        handles['windows.jsonl'].write(json.dumps({k:v for k,v in r.items() if k not in ['attack','source_attack','score','session_records','eefp_exit1_normal_mask']})+'\n')
        for row in list(stream.engine.buffer)[-r['selected']:]:handles['buffer_log.jsonl'].write(json.dumps(row)+'\n')
        total['packets_emitted']+=len(items);total['windows']+=1;total['source_alerts']+=int((r['source_attack']==1).sum());total['operational_alerts']+=int(r['attack'].sum())
        for key in ['source_decisions_skipped','early_exit_packets','diversity_accepted','diversity_decoder_rows','r743_fallback_packets','diversity_mqtt_rechecked','diversity_mqtt_suppressed','observer_windows','early_audited','early_disagreements','eefp_exit1_total','eefp_exit1_normal','eefp_exit1_attack','eefp_exit2_total','eefp_exit2_normal','eefp_exit2_attack','online_ref_exit1_normal','v8_exit1_packets','v8_exit2_packets','v8_exit3_packets','decoder_forward_rows_flush']:total[key]=total.get(key,0)+r.get(key,0)
        total['reference_updates']+=int(r['reference_refreshed']);total['effective_threshold_changes']+=int(r['effective_thresholds_changed']);total['rollbacks']+=int(r['rollback'])
        total['timeouts']+=int(r['flush_reason']=='timeout');total['timeout_bound_exceeded']+=int(r['timeout_bound_exceeded']);total['max_buffer_wait_seconds']=max(total['max_buffer_wait_seconds'],r['max_buffer_wait_seconds'])
        for key in ['session_risk_packets','protocol_error_packets','session_core_excluded']:total[key]+=r[key]
        total['session_behavior_events']+=len(r['session_behavior_events'])
    def checkpoint(reason):
        for f in handles.values():f.flush()
        state['output_offsets']={n:(out/n).stat().st_size for n in OUTPUTS}
        total['processing_seconds']+=time.perf_counter()-started
        save_state(out/'state.joblib',state)
        meta=dict(reason=reason,code_hashes=code_hashes,inputs=config['files'],state_sha256=sha(out/'state.joblib'),cursor=cursor,
            packets_read=total['packets_read'],packets_emitted=total['packets_emitted'],pending=len(stream.pending),completed=False)
        temp=out/'checkpoint.json.tmp';temp.write_text(json.dumps(meta,indent=2),encoding='utf-8');temp.replace(out/'checkpoint.json')
        (out/'PAUSED.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    try:
        for fi in range(cursor['file_index'],len(config['files'])):
            path=Path(config['files'][fi]['path'])
            with path.open('rb') as src:
                link,packets,_=open_capture(src)
                if link not in [1,113]:raise ValueError('Ethernet or Linux cooked113 capture required')
                if cursor['byte_offset'] is not None:src.seek(cursor['byte_offset'])
                local=cursor['next_local_packet']
                for ts,packet in packets:
                    if config['limit_per_file'] and local>=config['limit_per_file']:break
                    if cursor['first_timestamp'] is None:cursor['first_timestamp']=float(ts)
                    clock=max(stream.watermark,cursor['clock_base']+max(0.,float(ts)-cursor['first_timestamp']))
                    metadata=dict(file_index=fi,local_packet_index=local,epoch_time=float(ts))
                    for event in stream.push_packet(packet,link,state['next_id'],clock,metadata):emit(event)
                    for alert in stream.drain_alerts():handles['session_alerts.jsonl'].write(json.dumps(alert)+'\n')
                    state['next_id']+=1;local+=1;new_packets+=1;total['packets_read']+=1
                    cursor.update(file_index=fi,byte_offset=src.tell(),next_local_packet=local)
                    if a.freeze_marker.exists() or (a.stop_after and new_packets>=a.stop_after):
                        checkpoint('quota_freeze' if a.freeze_marker.exists() else 'controlled_pause');paused=True;break
                if paused:break
                emit(stream.finish_input());total['per_file'].append(dict(file_index=fi,path=str(path),packets=local))
                cursor.update(file_index=fi+1,byte_offset=None,next_local_packet=0,first_timestamp=None,clock_base=stream.watermark+1e-6)
        if not paused:
            total['processing_seconds']+=time.perf_counter()-started;total['completed']=True;total['decoder_forward_rows_total']=stream.engine.source.vae.decoder.measured_forward_rows
            total['network_model_unchanged']=sha(HERE/'model.joblib')==code_hashes['model.joblib']
            total['session_inspector']=stream.inspector.summary()
            total['early_session_alerts']=dict(stream.early_alerts.stats) if stream.early_alerts is not None else dict(enabled=False)
            (out/'summary.json').write_text(json.dumps(total,indent=2),encoding='utf-8')
            (out/'buffer_snapshot.json').write_text(json.dumps(list(stream.engine.buffer),indent=2),encoding='utf-8')
            (out/'PAUSED.json').unlink(missing_ok=True)
            print(json.dumps(total),flush=True)
        else:print(json.dumps(dict(paused=True,reason=json.loads((out/'checkpoint.json').read_text())['reason'],pending=len(stream.pending),packets_read=total['packets_read'])),flush=True)
    except Exception as exc:
        (out/'FAILED.json').write_text(json.dumps(dict(completed=False,error=str(exc),totals=total)),encoding='utf-8');raise
    finally:
        for f in handles.values():f.close()


if __name__=='__main__':main()
