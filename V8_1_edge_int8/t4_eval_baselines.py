# -*- coding: utf-8 -*-
"""T4 Unified Torch-Free Baseline Evaluator & Hardware Benchmark (PC 4DS + Raspberry Pi 4 T2/T3).

Runs entirely Torch-free (ONNX Runtime + scikit-learn + NumPy + psutil + matplotlib)
over cached 71-feature memory-mapped arrays extracted from raw PCAPs.
Each candidate model executes in an isolated subprocess (`--_worker-model`) so
Peak RSS (MB) and single-thread timing (`--ort-threads 1`) are measured cleanly
without cross-model memory pollution.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import datetime
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import psutil
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.io.portable_io import load_portable
from t4_feature_extract import (
    get_or_build_dataset_cache,
    load_4ds_specs,
    sha256_file,
    transform_71,
    verify_and_load_locked_dir,
)

ADAPTIVE_CANDIDATES = ('ae_q8_0', 'vae_q8_0', 'oc_svm', 'isolation_forest')

POWER_NOT_MEASURED = {
    'status': 'NOT_MEASURED',
    'reason': 'No USB power meter (UM25C) or INA219 hardware sensor available',
}


def read_rpi4_telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c = None
    throttled = None
    if vcg:
        try:
            out_t = subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip()
            m = re.search(r'temp=([0-9]+(?:\.[0-9]+)?)', out_t)
            if m:
                temp_c = float(m.group(1))
        except Exception:
            pass
        try:
            out_th = subprocess.check_output([vcg, 'get_throttled'], text=True, stderr=subprocess.DEVNULL).strip()
            if '=' in out_th:
                throttled = out_th.split('=', 1)[1].strip()
        except Exception:
            pass
    return {'temp_c': temp_c, 'throttled': throttled}


def get_peak_rss_mb() -> float:
    rss_psutil = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    try:
        import resource
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # On Linux ru_maxrss is KB; on macOS it is bytes.
        ru_mb = ru / 1024.0 if sys.platform.startswith('linux') else ru / (1024.0 * 1024.0)
        return round(max(rss_psutil, ru_mb), 2)
    except Exception:
        return round(rss_psutil, 2)


def calc_exact_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    pkt_type_ids: np.ndarray = None,
    attack_type_table: list = None,
) -> dict:
    import math
    valid = y_true != 255
    yt = y_true[valid]
    yp = y_pred[valid]
    sc = scores[valid]

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    unknown = int(np.sum(~valid))
    n_eval = tp + fp + tn + fn

    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    tnr = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    bal_acc = 0.5 * (rec + tnr)
    mcc_denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / mcc_denom) if mcc_denom > 0.0 else 0.0
    attack_rate = ((tp + fn) / float(n_eval)) if n_eval > 0 else 0.0

    has_both = (tp + fn) > 0 and (fp + tn) > 0
    pr_auc = float(average_precision_score(yt, sc)) if has_both else None
    pr_auc_benign = float(average_precision_score(1 - yt, -sc)) if has_both else None
    roc_auc = float(roc_auc_score(yt, sc)) if has_both else None

    per_attack_recall = None
    macro_recall = None
    if pkt_type_ids is not None and attack_type_table:
        tids = pkt_type_ids[valid]
        rec_map = {}
        for tid_idx, atype in enumerate(attack_type_table, start=1):
            mask = (yt == 1) & (tids == tid_idx)
            cnt = int(np.sum(mask))
            if cnt > 0:
                rec_map[atype] = float(np.sum(yp[mask] == 1)) / float(cnt)
        if rec_map:
            per_attack_recall = rec_map
            macro_recall = float(sum(rec_map.values()) / len(rec_map))

    out = {
        'evaluated_packets': int(n_eval),
        'unknown': unknown,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'attack_rate': float(attack_rate),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'fpr': float(fpr),
        'mcc': float(mcc),
        'balanced_accuracy': float(bal_acc),
        'pr_auc': pr_auc,
        'pr_auc_random_baseline': float(attack_rate),
        'pr_auc_benign': pr_auc_benign,
        'roc_auc': roc_auc,
    }
    if macro_recall is not None:
        out['macro_recall_by_attack'] = macro_recall
        out['per_attack_recall'] = per_attack_recall
    return out


def apply_causal_adaptive_threshold(
    scores: np.ndarray,
    init_thr: float,
    window: int = 1000,
    warmup_windows: int = 5,
    trim_frac: float = 0.85,
    q: float = 0.99,
    anchor_floor: float = 0.95,
    max_expansion: float = 1.25,
    ema_alpha: float = 0.25,
    return_norm_scores: bool = False,
):
    """Label-free causal rolling-window threshold adapter for unsupervised baselines.

    Uses zero attack labels. Shifts negative/zero thresholds (e.g. IsolationForest) into
    a strictly positive scale (+1.0 offset) so anchor_floor / max_expansion ratios behave
    monotonically across all score families. When `return_norm_scores=True`, also returns
    causal threshold-normalized scores `(sc + shift) / cur_pos` so `norm_sc >= 1.0 <=> y_pred == 1`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    n = len(sc)
    y_pred = np.zeros(n, dtype=np.uint8)
    norm_sc = np.empty(n, dtype=np.float64) if return_norm_scores else None
    shift = 0.0
    if init_thr <= 0.05:
        shift = max(1.0, abs(float(init_thr)) + 1.0)
    anchor_pos = float(init_thr) + shift
    cur_pos = anchor_pos
    lo_pos = anchor_pos * float(anchor_floor)
    hi_pos = anchor_pos * float(max_expansion)
    ref_updates = 0
    pseudo_buf = []

    for w_idx, start in enumerate(range(0, n, window)):
        end = min(n, start + window)
        blk = sc[start:end] + shift
        # Causal prediction using PREVIOUS threshold only
        y_pred[start:end] = (blk >= cur_pos).astype(np.uint8)
        if norm_sc is not None:
            norm_sc[start:end] = blk / max(float(cur_pos), 1e-9)
        # Update pseudo-benign reference from lower trim_frac of current window (label-free)
        if len(blk) >= 20:
            k_cut = np.quantile(blk, float(trim_frac))
            ben_cand = blk[blk <= k_cut]
            if len(ben_cand) >= 10:
                pseudo_buf.append(ben_cand)
                if len(pseudo_buf) > 8:
                    pseudo_buf.pop(0)
                if w_idx + 1 >= int(warmup_windows):
                    pool = np.concatenate(pseudo_buf)
                    q_est = float(np.quantile(pool, float(q)))
                    # First-gen anchor clamp prevents runaway collapse or explosion
                    target_pos = min(max(q_est, lo_pos), hi_pos)
                    cur_pos = (1.0 - float(ema_alpha)) * cur_pos + float(ema_alpha) * target_pos
                    ref_updates += 1
    if return_norm_scores:
        return y_pred, ref_updates, float(cur_pos - shift), norm_sc
    return y_pred, ref_updates, float(cur_pos - shift)


def _make_ort_session(path: Path, ort_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(ort_threads)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _load_predictor(model_spec: dict, models_dir: Path, ort_threads: int):
    fmt = model_spec['format']
    files = [models_dir / fn for fn in model_spec['files']]
    if fmt in ('onnx_fp32', 'onnx_q8_0_w8a32'):
        sess = _make_ort_session(files[0], ort_threads)
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        def _run_chunk(Z_chunk: np.ndarray):
            sc = sess.run([out_name], {inp_name: Z_chunk})[0].reshape(-1).astype(np.float32)
            return sc, len(Z_chunk), 0, 0

        return _run_chunk

    if fmt == 'onnx_branchynet_fp32':
        s1 = _make_ort_session(files[0], ort_threads)
        s2 = _make_ort_session(files[1], ort_threads)
        s3 = _make_ort_session(files[2], ort_threads)
        in1, in2, in3 = s1.get_inputs()[0].name, s2.get_inputs()[0].name, s3.get_inputs()[0].name
        tau_e1 = float(model_spec['tau_e1'])
        tau_e2 = float(model_spec['tau_e2'])

        def _run_chunk(Z_chunk: np.ndarray):
            n = len(Z_chunk)
            scores = np.empty(n, dtype=np.float32)
            h1, l1 = s1.run(None, {in1: Z_chunk})
            p1 = _sigmoid_np(l1.reshape(-1))
            exit1_mask = np.abs(p1 - 0.5) >= tau_e1
            scores[exit1_mask] = p1[exit1_mask]
            e1_n = int(np.sum(exit1_mask))
            e2_n = 0
            e3_n = 0
            rem1 = np.where(~exit1_mask)[0]
            if len(rem1) > 0:
                h2, l2 = s2.run(None, {in2: np.ascontiguousarray(h1[rem1], dtype=np.float32)})
                p2 = _sigmoid_np(l2.reshape(-1))
                exit2_mask = np.abs(p2 - 0.5) >= tau_e2
                idx2 = rem1[exit2_mask]
                scores[idx2] = p2[exit2_mask]
                e2_n = int(len(idx2))
                rem2_local = np.where(~exit2_mask)[0]
                if len(rem2_local) > 0:
                    idx3 = rem1[rem2_local]
                    l3 = s3.run(None, {in3: np.ascontiguousarray(h2[rem2_local], dtype=np.float32)})[0]
                    scores[idx3] = _sigmoid_np(l3.reshape(-1))
                    e3_n = int(len(idx3))
            return scores, e1_n, e2_n, e3_n

        return _run_chunk

    if fmt == 'sklearn_joblib':
        est = joblib.load(files[0])
        is_unsup = model_spec['supervision'] == 'unsupervised_benign_only'

        def _run_chunk(Z_chunk: np.ndarray):
            if is_unsup:
                sc = (-est.decision_function(Z_chunk)).astype(np.float32)
            else:
                sc = est.predict_proba(Z_chunk)[:, 1].astype(np.float32)
            return sc, len(Z_chunk), 0, 0

        return _run_chunk

    raise ValueError(f'Unsupported T4 model format: {fmt}')


def run_worker_model(args):
    models_dir = args.models_dir.resolve()
    manifest = json.loads((models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    spec_map = {m['name']: m for m in manifest['models']}
    if args._worker_model not in spec_map:
        raise SystemExit(f'Unknown model {args._worker_model}')
    model_spec = spec_map[args._worker_model]
    for fn, exp_sha in model_spec['sha256s'].items():
        actual = sha256_file(models_dir / fn)
        if actual != exp_sha:
            raise SystemExit(f'Model file SHA-256 mismatch for {fn}: {actual} != {exp_sha}')

    norms = load_portable(models_dir / manifest['normalizer_file'])
    norm = norms[model_spec['normalizer_key']]
    predictor = _load_predictor(model_spec, models_dir, args.ort_threads)
    thr = float(model_spec['threshold'])

    worker_input = json.loads(Path(args._worker_input).read_text(encoding='utf-8'))
    ds_entries = worker_input['datasets']

    # Open memory-mapped datasets
    loaded_ds = []
    for ds in ds_entries:
        X_mm = np.load(ds['x_path'], mmap_mode='r')
        y_arr = np.load(ds['y_path'], mmap_mode='r')
        loaded_ds.append((ds, X_mm, y_arr))

    # 1 discarded warm-up pass (unless --skip-warmup)
    if not args.skip_warmup and loaded_ds:
        _, X0, _ = loaded_ds[0]
        w_n = min(len(X0), args.chunk_size)
        if w_n > 0:
            Z_w = transform_71(np.asarray(X0[:w_n], dtype=np.float32), norm)
            predictor(Z_w)

    repeat_model_secs = []
    per_ds_times = {ds['name']: [] for ds, _, _ in loaded_ds}
    first_pass_scores = {}
    first_pass_exit_counts = [0, 0, 0]

    for rep in range(args.repeats):
        rep_t0 = time.perf_counter()
        for ds, X_mm, _y_arr in loaded_ds:
            ds_t0 = time.perf_counter()
            n_rows = len(X_mm)
            sc_parts = [] if rep == 0 else None
            for i in range(0, n_rows, args.chunk_size):
                raw_chunk = np.asarray(X_mm[i:i + args.chunk_size], dtype=np.float32)
                Z_chunk = transform_71(raw_chunk, norm)
                sc_chunk, e1_n, e2_n, e3_n = predictor(Z_chunk)
                if rep == 0:
                    sc_parts.append(sc_chunk)
                    first_pass_exit_counts[0] += e1_n
                    first_pass_exit_counts[1] += e2_n
                    first_pass_exit_counts[2] += e3_n
            per_ds_times[ds['name']].append(time.perf_counter() - ds_t0)
            if rep == 0:
                first_pass_scores[ds['name']] = np.concatenate(sc_parts, axis=0) if sc_parts else np.empty(0, dtype=np.float32)
        repeat_model_secs.append(time.perf_counter() - rep_t0)

    # Compute exact metrics on first pass (deterministic model outputs)
    per_ds_metrics = {}
    all_y = []
    all_sc = []
    all_tid = []
    total_extract_sec = 0.0
    total_packets = 0
    attack_type_table = worker_input.get('attack_type_table')
    for ds, _X_mm, y_arr in loaded_ds:
        sc = first_pass_scores[ds['name']]
        yt = np.asarray(y_arr, dtype=np.uint8)
        yp = (sc >= thr).astype(np.uint8)
        tids = np.load(ds['tid_path']) if ds.get('tid_path') else None
        m = calc_exact_metrics(yt, yp, sc, pkt_type_ids=tids, attack_type_table=attack_type_table)
        ds_med = float(statistics.median(per_ds_times[ds['name']]))
        m['model_only_seconds_median'] = ds_med
        m['extract_seconds'] = float(ds['extract_seconds'])
        m['packets'] = int(len(yt))
        per_ds_metrics[ds['name']] = m
        all_y.append(yt)
        all_sc.append(sc)
        if tids is not None:
            all_tid.append(tids)
        total_extract_sec += float(ds['extract_seconds'])
        total_packets += int(len(yt))

    y_concat = np.concatenate(all_y, axis=0)
    sc_concat = np.concatenate(all_sc, axis=0)
    tid_concat = np.concatenate(all_tid, axis=0) if len(all_tid) == len(all_y) else None
    yp_concat = (sc_concat >= thr).astype(np.uint8)
    overall = calc_exact_metrics(y_concat, yp_concat, sc_concat, pkt_type_ids=tid_concat, attack_type_table=attack_type_table)

    med_sec = float(statistics.median(repeat_model_secs))
    mean_sec = float(statistics.mean(repeat_model_secs))
    sd_sec = float(statistics.stdev(repeat_model_secs)) if len(repeat_model_secs) > 1 else 0.0
    model_pps_runs = [total_packets / max(1e-9, t) for t in repeat_model_secs]
    e2e_pps_runs = [total_packets / max(1e-9, total_extract_sec + t) for t in repeat_model_secs]

    is_branchy = model_spec['format'] == 'onnx_branchynet_fp32'
    ee_pkts = (first_pass_exit_counts[0] + first_pass_exit_counts[1]) if is_branchy else 0
    ee_rate = (ee_pkts / max(1, total_packets)) if is_branchy else None

    result = {
        'name': model_spec['name'],
        'display_name': model_spec['display_name'],
        'supervision': model_spec['supervision'],
        'format': model_spec['format'],
        'input_features': '71 shared pkt+win' + (' (note: not AfterImage)' if model_spec['name'] == 'kitnet_fp32' else ''),
        'threshold': thr,
        'model_bytes': int(model_spec['total_bytes']),
        'model_size_kb': round(model_spec['total_bytes'] / 1024.0, 2),
        'total_packets': int(total_packets),
        'extract_seconds': float(total_extract_sec),
        'repeats': int(args.repeats),
        'warmup_discarded': not bool(args.skip_warmup),
        'repeat_model_seconds': [round(t, 6) for t in repeat_model_secs],
        'model_only_seconds_median': med_sec,
        'model_only_seconds_mean': mean_sec,
        'model_only_seconds_sd': sd_sec,
        'model_only_pkt_s_median': float(statistics.median(model_pps_runs)),
        'model_only_pkt_s_mean': float(statistics.mean(model_pps_runs)),
        'model_only_pkt_s_sd': float(statistics.stdev(model_pps_runs)) if len(model_pps_runs) > 1 else 0.0,
        'end_to_end_pkt_s_median': float(statistics.median(e2e_pps_runs)),
        'end_to_end_pkt_s_mean': float(statistics.mean(e2e_pps_runs)),
        'end_to_end_pkt_s_sd': float(statistics.stdev(e2e_pps_runs)) if len(e2e_pps_runs) > 1 else 0.0,
        'early_exit_rate': ee_rate,
        'exit_counts': first_pass_exit_counts if is_branchy else None,
        'peak_rss_mb': get_peak_rss_mb(),
        'telemetry_after': read_rpi4_telemetry(),
        'overall': overall,
        'per_dataset': per_ds_metrics,
        'extra_meta': {k: model_spec[k] for k in ('n_support_vectors', 'note', 'tau_e1', 'tau_e2') if k in model_spec},
    }
    if getattr(args, '_worker_adapt', False) and model_spec['name'] in ADAPTIVE_CANDIDATES:
        adapt_y_all = []
        adapt_sc_all = []
        adapt_per_ds = {}
        total_ref_updates = 0
        final_thr = thr
        for ds, _X_mm, y_arr in loaded_ds:
            sc = first_pass_scores[ds['name']]
            yt = np.asarray(y_arr, dtype=np.uint8)
            yp_a, r_upd, f_thr, norm_sc = apply_causal_adaptive_threshold(
                sc, thr, return_norm_scores=True
            )
            total_ref_updates += r_upd
            final_thr = f_thr
            tids = np.load(ds['tid_path']) if ds.get('tid_path') else None
            am = calc_exact_metrics(yt, yp_a, norm_sc, pkt_type_ids=tids, attack_type_table=attack_type_table)
            am['pr_auc_raw'] = per_ds_metrics[ds['name']].get('pr_auc')
            am['roc_auc_raw'] = per_ds_metrics[ds['name']].get('roc_auc')
            am['auc_score_basis'] = 'causal_threshold_normalized_ratio'
            am['extract_seconds'] = float(ds['extract_seconds'])
            am['packets'] = int(len(yt))
            adapt_per_ds[ds['name']] = am
            adapt_y_all.append(yp_a)
            adapt_sc_all.append(norm_sc)
        yp_a_concat = np.concatenate(adapt_y_all, axis=0)
        norm_sc_concat = np.concatenate(adapt_sc_all, axis=0)
        adapt_overall = calc_exact_metrics(
            y_concat, yp_a_concat, norm_sc_concat, pkt_type_ids=tid_concat, attack_type_table=attack_type_table
        )
        adapt_overall['pr_auc_raw'] = overall.get('pr_auc')
        adapt_overall['roc_auc_raw'] = overall.get('roc_auc')
        adapt_overall['auc_score_basis'] = 'causal_threshold_normalized_ratio'
        result['adaptive_variant'] = {
            'name': f'{model_spec["name"]}_adapt',
            'display_name': f'{model_spec["display_name"]} + AT (rolling)',
            'supervision': 'unsupervised_benign_only_adaptive',
            'auc_score_basis': 'causal_threshold_normalized_ratio',
            'format': model_spec['format'],
            'input_features': result['input_features'],
            'threshold_init': thr,
            'threshold_final': final_thr,
            'ref_updates': int(total_ref_updates),
            'model_bytes': result['model_bytes'],
            'model_size_kb': result['model_size_kb'],
            'total_packets': result['total_packets'],
            'extract_seconds': result['extract_seconds'],
            'repeats': result['repeats'],
            'warmup_discarded': result['warmup_discarded'],
            'model_only_pkt_s_median': None,
            'model_only_pkt_s_sd': None,
            'end_to_end_pkt_s_median': None,
            'end_to_end_pkt_s_sd': None,
            'throughput_status': 'NOT_MEASURED_AT_COST_UNBENCHMARKED',
            'base_model_end_to_end_pkt_s_ref': result['end_to_end_pkt_s_median'],
            'early_exit_rate': None,
            'peak_rss_mb': result['peak_rss_mb'],
            'overall': adapt_overall,
            'per_dataset': adapt_per_ds,
        }
    Path(args._worker_out).write_text(json.dumps(result, indent=2), encoding='utf-8')


def _extract_v8_reference_rows(ref_paths, mode: str):
    """Read verified on-disk V8.5.2/T3 JSON reports as Table 3 reference rows (never fabricated)."""
    rows = []
    for rp in ref_paths or []:
        p = Path(rp)
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding='utf-8'))
        # Case A: 4DS comparison JSON (`benchmark_all_4_datasets.py`)
        if mode == '4ds' and 'mqtt_ids2020_260k' in doc and 'v81_int8' in doc['mqtt_ids2020_260k']:
            tp = fp = tn = fn = unk = pkts = dec_bytes = 0
            sec_sum = 0.0
            rss_max = 0.0
            ee_sum = 0
            for ds in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
                m = doc[ds]['v81_int8']
                tp += int(m['tp'])
                fp += int(m['fp'])
                tn += int(m['tn'])
                fn += int(m['fn'])
                unk += int(m.get('unknown', 0))
                pkts += int(m['packets'])
                ee_sum += int(m.get('early_exit_packets', 0))
                sec_sum += float(m.get('processing_seconds', 0.0))
                rss_max = max(rss_max, float(m.get('peak_rss_mb') or 0.0))
                dec_bytes = max(dec_bytes, int(m.get('onnx_model_bytes') or 0))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
            fpr = fp / max(1, fp + tn)
            rows.append({
                'name': f'ref_{p.parent.name}',
                'display_name': f'Proposed V8.5.2+T3 ({p.parent.name})',
                'supervision': 'proposed_gan_vae_at_eefp',
                'source_report': str(p),
                'model_size_kb': round(dec_bytes / 1024.0, 2) if dec_bytes else None,
                'overall': {
                    'evaluated_packets': tp + fp + tn + fn,
                    'unknown': unk,
                    'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                    'precision': prec, 'recall': rec, 'f1': f1, 'fpr': fpr,
                    'pr_auc': None, 'roc_auc': None,
                },
                'early_exit_rate': ee_sum / max(1, pkts),
                'end_to_end_pkt_s_median': pkts / max(1e-9, sec_sum),
                'peak_rss_mb': rss_max,
            })
        # Case B: T5 ablation JSON (`t5_rpi4_ablation.py`)
        elif mode == 'locked' and 'configs' in doc:
            for cfg_name, cfg in doc['configs'].items():
                if cfg_name not in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v85_supervised_q8_0'):
                    continue
                agg = cfg.get('aggregate', {})
                runs = cfg.get('runs', [])
                cm = runs[0].get('overall', {}) if runs else {}
                onnx_b = runs[0].get('onnx_model_bytes') if runs else None
                rows.append({
                    'name': f'ref_{cfg_name}',
                    'display_name': f'Proposed {cfg.get("label", cfg_name)}',
                    'supervision': 'proposed_gan_vae_at_eefp',
                    'source_report': str(p),
                    'model_size_kb': round(onnx_b / 1024.0, 2) if onnx_b else None,
                    'overall': {
                        'evaluated_packets': int(cm.get('tp', 0) + cm.get('fp', 0) + cm.get('tn', 0) + cm.get('fn', 0)),
                        'tp': cm.get('tp'), 'fp': cm.get('fp'), 'tn': cm.get('tn'), 'fn': cm.get('fn'),
                        'precision': (agg.get('precision') or {}).get('median'),
                        'recall': (agg.get('recall') or {}).get('median'),
                        'f1': (agg.get('f1') or {}).get('median'),
                        'fpr': (agg.get('fpr') or {}).get('median'),
                        'pr_auc': (agg.get('pr_auc') or {}).get('median'),
                        'roc_auc': (agg.get('roc_auc') or {}).get('median'),
                    },
                    'early_exit_rate': (agg.get('early_exit_rate') or {}).get('median'),
                    'end_to_end_pkt_s_median': (agg.get('throughput_pps') or {}).get('median'),
                    'peak_rss_mb': (agg.get('peak_rss_mb') or {}).get('median'),
                })
        # Case C: T2 locked evaluation JSON (`evaluate_t2_locked.py`: `runs` list or legacy `variants` dict)
        elif mode == 'locked' and 'runs' in doc:
            tag = 'V8.5.2+T3' if doc.get('conformal_eefp') else 'V8.5.2'
            for run in doc['runs']:
                prec_name = run.get('precision_mode') or run.get('precision') or 'unknown'
                ov = run.get('overall', {})
                onnx_b = run.get('onnx_model_bytes') or run.get('onnx_bytes') or 0
                tp = int(ov.get('tp') or 0)
                fp = int(ov.get('fp') or 0)
                tn = int(ov.get('tn') or 0)
                fn = int(ov.get('fn') or 0)
                rows.append({
                    'name': f'ref_t2_{prec_name}',
                    'display_name': f'Proposed {tag} ({prec_name})',
                    'supervision': 'proposed_gan_vae_at_eefp',
                    'source_report': str(p),
                    'model_size_kb': round(onnx_b / 1024.0, 2) if onnx_b else None,
                    'overall': {
                        'evaluated_packets': tp + fp + tn + fn,
                        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                        'precision': ov.get('precision'),
                        'recall': ov.get('recall'),
                        'f1': ov.get('f1'),
                        'fpr': ov.get('fpr'),
                        'pr_auc': ov.get('pr_auc'),
                        'roc_auc': ov.get('roc_auc'),
                    },
                    'early_exit_rate': run.get('early_exit_rate'),
                    'end_to_end_pkt_s_median': run.get('throughput_pkt_s') or run.get('throughput_pps'),
                    'peak_rss_mb': run.get('peak_rss_mb'),
                })
        elif mode == 'locked' and 'variants' in doc:
            for prec_name, v in doc['variants'].items():
                ov = v.get('overall', {})
                rows.append({
                    'name': f'ref_t2_{prec_name}',
                    'display_name': f'Proposed V8.5.2 ({prec_name})',
                    'supervision': 'proposed_gan_vae_at_eefp',
                    'source_report': str(p),
                    'model_size_kb': round((v.get('onnx_bytes') or 0) / 1024.0, 2) if v.get('onnx_bytes') else None,
                    'overall': {
                        'evaluated_packets': int((ov.get('tp') or 0) + (ov.get('fp') or 0) + (ov.get('tn') or 0) + (ov.get('fn') or 0)),
                        'tp': ov.get('tp'), 'fp': ov.get('fp'), 'tn': ov.get('tn'), 'fn': ov.get('fn'),
                        'precision': ov.get('precision'),
                        'recall': ov.get('recall'),
                        'f1': ov.get('f1'),
                        'fpr': ov.get('fpr'),
                        'pr_auc': ov.get('pr_auc'),
                        'roc_auc': ov.get('roc_auc'),
                    },
                    'early_exit_rate': ov.get('early_exit_rate'),
                    'end_to_end_pkt_s_median': v.get('throughput_pps'),
                    'peak_rss_mb': v.get('peak_rss_mb'),
                })
    return rows


def _fmt_pct(v):
    return 'N/A' if v is None else f'{v * 100.0:.3f}%'


def _fmt_auc(v):
    return 'N/A' if v is None else f'{v:.4f}'


def _render_chart(results: list, ref_rows: list, out_png: Path, title_suffix: str):
    items = results + ref_rows
    if not items:
        return
    labels = [r['display_name'] for r in items]
    f1s = [((r['overall'].get('f1') or 0.0) * 100.0) for r in items]
    fprs = [((r['overall'].get('fpr') or 0.0) * 100.0) for r in items]
    e2e = [float(r.get('end_to_end_pkt_s_median') or 0.0) for r in items]
    mod = [float(r.get('model_only_pkt_s_median') or 0.0) for r in items]

    colors = []
    for r in items:
        sup = r.get('supervision', '')
        if sup == 'unsupervised_benign_only':
            colors.append('#2b6cb0')
        elif sup == 'supervised_dev_ceiling':
            colors.append('#d69e2e')
        else:
            colors.append('#2f855a')

    y = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5.2, 0.48 * len(labels) + 1.5)), sharey=True)

    bars1 = ax1.barh(y - 0.18, f1s, height=0.35, color=colors, alpha=0.9, label='F1 (%)')
    bars2 = ax1.barh(y + 0.18, fprs, height=0.35, color='#c53030', alpha=0.75, label='FPR (%)')
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel('Percentage (%)')
    ax1.set_xlim(0, 108)
    ax1.set_title(f'Detection Quality ({title_suffix})')
    ax1.grid(axis='x', linestyle='--', alpha=0.4)
    ax1.legend(loc='lower right', fontsize=8)
    for b, val in zip(bars1, f1s):
        ax1.text(min(104, val + 0.8), b.get_y() + b.get_height() / 2, f'{val:.1f}%', va='center', fontsize=7.5)
    for b, val in zip(bars2, fprs):
        ax1.text(min(104, val + 0.8), b.get_y() + b.get_height() / 2, f'{val:.1f}%', va='center', fontsize=7.5, color='#9b2c2c')

    b_e2e = ax2.barh(y + 0.18, e2e, height=0.35, color=colors, alpha=0.9, label='End-to-End pkt/s')
    ax2.barh(y - 0.18, mod, height=0.35, color='#718096', alpha=0.55, label='Model-Only pkt/s')
    ax2.set_xscale('log')
    ax2.set_xlabel('Throughput (pkt/s, log scale)')
    ax2.set_title(f'Runtime Throughput ({title_suffix})')
    ax2.grid(axis='x', linestyle='--', alpha=0.4)
    ax2.legend(loc='lower right', fontsize=8)
    for b, val in zip(b_e2e, e2e):
        if val > 0:
            ax2.text(val * 1.08, b.get_y() + b.get_height() / 2, f'{val:,.0f}', va='center', fontsize=7.5)

    fig.suptitle(
        'T4 Baseline Comparison (Blue=Unsup Benign-Only | Gold=Sup Dev Ceiling | Green=Proposed V8.5.2)',
        fontsize=11,
        fontweight='bold',
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def write_markdown_report(report: dict, out_md: Path):
    lines = [
        f'# T4 — Báo cáo Đối chứng Mô hình Baseline ({report["mode"].upper()}, Cùng Phần Cứng)',
        '',
        f'- **Thời điểm:** `{report["created_at_utc"]}`',
        f'- **Host / Platform:** `{report["platform"]}` (`{report["machine"]}`)',
        f'- **Tổng gói:** `{report["total_packets"]:,}` | **Extract 71-feature time:** `{report["total_extract_seconds"]:.2f}s` (`{report["total_packets"]/max(1e-9,report["total_extract_seconds"]):,.1f} pkt/s`)',
        f'- **Cấu hình đo:** `ort_threads={report["ort_threads"]}`, `repeats={report["repeats"]}`, `warmup_discarded={report["warmup_discarded"]}`, `chunk_size={report["chunk_size"]}`',
        f'- **Đo công suất (`J/pkt`):** `{report["power_measurement"]["status"]}` — {report["power_measurement"]["reason"]}',
        '',
        '## Bảng 3 — Tổng hợp Kết quả T4 (Unsupervised Benign-Only vs. Supervised Dev Ceiling vs. Proposed)',
        '',
        '| Nhóm & Mô hình | Format | Đặc trưng đầu vào | Size (KB) | F1 | Precision | Recall | FPR | MCC | BalAcc | PR-AUC (rnd) | PR-AUC(B) | ROC-AUC | Model-only (pkt/s, med±SD) | End-to-End (pkt/s, med±SD) | Peak RSS (MB) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    all_rows = report['results'] + report['reference_rows']
    for r in all_rows:
        ov = r['overall']
        sup = r['supervision']
        grp = (
            'Unsup' if sup == 'unsupervised_benign_only'
            else ('Unsup+AT' if sup == 'unsupervised_benign_only_adaptive'
            else ('Sup-Ceiling' if sup == 'supervised_dev_ceiling'
            else ('Trivial' if sup == 'trivial_baseline' else 'Proposed')))
        )
        mod_str = (
            f'{r["model_only_pkt_s_median"]:,.1f} ± {r["model_only_pkt_s_sd"]:,.1f}'
            if r.get('model_only_pkt_s_median') is not None else 'N/A (full stateful pipeline)'
        )
        e2e_str = (
            f'{r["end_to_end_pkt_s_median"]:,.1f} ± {r.get("end_to_end_pkt_s_sd", 0.0):,.1f}'
            if r.get('model_only_pkt_s_sd') is not None else (f'{r["end_to_end_pkt_s_median"]:,.1f}' if r.get('end_to_end_pkt_s_median') is not None else 'N/A')
        )
        sz_str = f'{r["model_size_kb"]:.2f}' if r.get('model_size_kb') is not None else 'N/A'
        rss_str = f'{r["peak_rss_mb"]:.2f}' if r.get('peak_rss_mb') is not None else 'N/A'
        fmt_str = r.get('format', 'onnx_runtime_full')
        feat_str = r.get('input_features', '71 shared pkt+win')
        pr_rnd = f' ({ov["pr_auc_random_baseline"]:.2f})' if ov.get('pr_auc_random_baseline') is not None else ''
        lines.append(
            f'| `[{grp}]` {r["display_name"]} | `{fmt_str}` | {feat_str} | {sz_str} | '
            f'{_fmt_pct(ov.get("f1"))} | {_fmt_pct(ov.get("precision"))} | {_fmt_pct(ov.get("recall"))} | {_fmt_pct(ov.get("fpr"))} | '
            f'{_fmt_auc(ov.get("mcc"))} | {_fmt_pct(ov.get("balanced_accuracy"))} | '
            f'{_fmt_auc(ov.get("pr_auc"))}{pr_rnd} | {_fmt_auc(ov.get("pr_auc_benign"))} | {_fmt_auc(ov.get("roc_auc"))} | '
            f'{mod_str} | {e2e_str} | {rss_str} |'
        )
    lines.extend([
        '',
        '*Ghi chú E2E pkt/s:* Với các baseline T4, `End-to-End` bao gồm đọc PCAP + trích 71 đặc trưng cửa sổ + suy luận mô hình (chưa gồm kiểm tra phiên MQTT stateful như hệ đề xuất). '
        '`PR-AUC (rnd)` là mốc ngẫu nhiên bằng tỷ lệ tấn công; `PR-AUC(B)` là PR-AUC của lớp benign. `KitNET` trong bảng này dùng chung 71 đặc trưng gói+cửa sổ (không dùng bộ trích AfterImage gốc).',
    ])

    lines.extend([
        '',
        '## Ma trận nhầm lẫn (Exact Integer TP / FP / TN / FN)',
        '',
        '| Mô hình | TP | FP | TN | FN | Unknown | EE% |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for r in all_rows:
        ov = r['overall']
        ee_str = _fmt_pct(r.get('early_exit_rate')) if r.get('early_exit_rate') is not None else 'N/A'
        lines.append(
            f'| {r["display_name"]} | {ov.get("tp")} | {ov.get("fp")} | {ov.get("tn")} | {ov.get("fn")} | {ov.get("unknown", 0)} | {ee_str} |'
        )

    if len(report['datasets']) > 1:
        lines.extend([
            '',
            '## Chi tiết theo từng Dataset',
            '',
            '| Dataset | Packets | Extract (s) | Mô hình | F1 | Recall | FPR | PR-AUC | ROC-AUC |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|',
        ])
        for r in report['results']:
            for ds_name, dm in r['per_dataset'].items():
                pk_n = dm.get('packets', dm.get('evaluated_packets', 0))
                ex_s = dm.get('extract_seconds', 0.0)
                lines.append(
                    f'| `{ds_name}` | {pk_n:,} | {ex_s:.2f} | {r["display_name"]} | '
                    f'{_fmt_pct(dm["f1"])} | {_fmt_pct(dm["recall"])} | {_fmt_pct(dm["fpr"])} | '
                    f'{_fmt_auc(dm["pr_auc"])} | {_fmt_auc(dm["roc_auc"])} |'
                )

    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['4ds', 'locked'], default='4ds')
    p.add_argument('--lock-dir', type=Path, default=None, help='Required for --mode locked')
    p.add_argument('--models-dir', type=Path, default=EDGE_ROOT / 't4_baselines' / 'models')
    p.add_argument('--models', nargs='*', default=None, help='Subset of model names (default: all)')
    p.add_argument('--cache-dir', type=Path, default=None)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--skip-warmup', action='store_true')
    p.add_argument('--chunk-size', type=int, default=4096)
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--v8-ref-json', nargs='*', default=None, help='Optional verified on-disk V8.5.2/T3 JSON reports')
    p.add_argument('--no-adaptive-baselines', action='store_true', help='Disable rolling-window adaptive unsupervised baselines')
    p.add_argument('--out', type=Path, default=None)
    # Internal worker arguments
    p.add_argument('--_worker-model', default=None)
    p.add_argument('--_worker-input', default=None)
    p.add_argument('--_worker-out', default=None)
    p.add_argument('--_worker-adapt', action='store_true')
    args = p.parse_args()

    if args._worker_model:
        run_worker_model(args)
        return

    if args.out is None:
        raise SystemExit('--out <fresh_directory> is required')
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or (out_dir / '_feature_cache')).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    models_dir = args.models_dir.resolve()
    manifest = json.loads((models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    all_names = [m['name'] for m in manifest['models']]
    selected = args.models if args.models else all_names
    for name in selected:
        if name not in all_names:
            raise SystemExit(f'Unknown T4 model name: {name} (available: {all_names})')

    if args.mode == '4ds':
        ds_specs = load_4ds_specs()
        attack_type_table = None
    else:
        if args.lock_dir is None:
            raise SystemExit('--lock-dir is required for --mode locked')
        lock_resolved = args.lock_dir.resolve()
        ds_specs = [verify_and_load_locked_dir(lock_resolved)]
        lock_doc = json.loads((lock_resolved / 'LOCK.json').read_text(encoding='utf-8'))
        attack_type_table = lock_doc.get('attack_type_table')
        tid_file = lock_resolved / 'packet_type_ids.u8'
        if tid_file.is_file() and attack_type_table:
            ds_specs[0]['tid_u8'] = np.frombuffer(tid_file.read_bytes(), dtype=np.uint8).copy()

    cached_entries = []
    total_packets = 0
    total_extract_sec = 0.0
    for ds in ds_specs:
        x_path, y_path, meta = get_or_build_dataset_cache(
            cache_dir, ds['name'], ds['pcaps'], ds['y_u8'], expected_sha256s=ds['expected_sha256s']
        )
        tid_path = None
        if ds.get('tid_u8') is not None:
            tid_path = Path(y_path).parent / 'tid.npy'
            np.save(tid_path, ds['tid_u8'])
        cached_entries.append({
            'name': ds['name'],
            'x_path': str(x_path),
            'y_path': str(y_path),
            'tid_path': str(tid_path) if tid_path is not None else None,
            'packets': int(meta['packets']),
            'extract_seconds': float(meta['extract_seconds']),
        })
        total_packets += int(meta['packets'])
        total_extract_sec += float(meta['extract_seconds'])
        print(
            f'[T4-CACHE] {ds["name"]:20s}: {meta["packets"]:,} pkts | extract={meta["extract_seconds"]:.2f}s '
            f'({meta["extract_pkt_s"]:,.1f} pkt/s)',
            flush=True,
        )

    worker_input_path = out_dir / '_worker_input.json'
    worker_input_path.write_text(
        json.dumps({'datasets': cached_entries, 'attack_type_table': attack_type_table}, indent=2),
        encoding='utf-8',
    )

    results = []
    adaptive_results = []
    for name in selected:
        w_out = out_dir / f'_worker_{name}.json'
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            '--models-dir', str(models_dir),
            '--repeats', str(args.repeats),
            '--chunk-size', str(args.chunk_size),
            '--ort-threads', str(args.ort_threads),
            '--_worker-model', name,
            '--_worker-input', str(worker_input_path),
            '--_worker-out', str(w_out),
        ]
        if args.skip_warmup:
            cmd.append('--skip-warmup')
        if not args.no_adaptive_baselines and name in ADAPTIVE_CANDIDATES:
            cmd.append('--_worker-adapt')
        print(f'[T4-EVAL] Running {name} (repeats={args.repeats}, warmup={not args.skip_warmup})...', flush=True)
        subprocess.check_call(cmd)
        res = json.loads(w_out.read_text(encoding='utf-8'))
        adapt_v = res.pop('adaptive_variant', None)
        ov = res['overall']
        print(
            f'  -> {name:18s} | F1={ov["f1"]*100:.3f}% FPR={ov["fpr"]*100:.3f}% MCC={ov["mcc"]:.3f} '
            f'PR-AUC={_fmt_auc(ov["pr_auc"])} | mod={res["model_only_pkt_s_median"]:,.1f} pkt/s '
            f'e2e={res["end_to_end_pkt_s_median"]:,.1f} pkt/s | RSS={res["peak_rss_mb"]} MB',
            flush=True,
        )
        results.append(res)
        if adapt_v is not None:
            aov = adapt_v['overall']
            print(
                f'     +AT {adapt_v["name"]:21s} | F1={aov["f1"]*100:.3f}% FPR={aov["fpr"]*100:.3f}% '
                f'MCC={aov["mcc"]:.3f} upd={adapt_v["ref_updates"]}',
                flush=True,
            )
            adaptive_results.append(adapt_v)

    results.extend(adaptive_results)
    ref_rows = _extract_v8_reference_rows(args.v8_ref_json, args.mode)
    # Add trivial Always-Attack baseline from exact label counts
    if results:
        ref_ov = results[0]['overall']
        n_pos = int(ref_ov['tp'] + ref_ov['fn'])
        n_neg = int(ref_ov['fp'] + ref_ov['tn'])
        n_tot = n_pos + n_neg
        atk_rate = n_pos / max(1, n_tot)
        triv_f1 = (2.0 * n_pos) / max(1, 2 * n_pos + n_neg)
        ref_rows.append({
            'name': 'trivial_always_attack',
            'display_name': 'Always-Attack (y_hat=1)',
            'supervision': 'trivial_baseline',
            'format': 'trivial',
            'input_features': 'none',
            'model_size_kb': 0.0,
            'overall': {
                'evaluated_packets': n_tot,
                'unknown': int(ref_ov.get('unknown', 0)),
                'tp': n_pos, 'fp': n_neg, 'tn': 0, 'fn': 0,
                'attack_rate': atk_rate,
                'precision': atk_rate, 'recall': 1.0, 'f1': triv_f1, 'fpr': 1.0,
                'mcc': 0.0, 'balanced_accuracy': 0.5,
                'pr_auc': atk_rate, 'pr_auc_random_baseline': atk_rate,
                'pr_auc_benign': 1.0 - atk_rate, 'roc_auc': 0.5,
            },
            'early_exit_rate': None,
            'end_to_end_pkt_s_median': None,
            'peak_rss_mb': None,
        })
    import platform
    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'mode': args.mode,
        'lock_dir': str(args.lock_dir.resolve()) if args.lock_dir else None,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'total_packets': int(total_packets),
        'total_extract_seconds': float(total_extract_sec),
        'ort_threads': int(args.ort_threads),
        'repeats': int(args.repeats),
        'warmup_discarded': not bool(args.skip_warmup),
        'chunk_size': int(args.chunk_size),
        'power_measurement': POWER_NOT_MEASURED,
        'datasets': cached_entries,
        'results': results,
        'reference_rows': ref_rows,
    }

    out_json = out_dir / 'T4_BENCHMARK_REPORT.json'
    out_md = out_dir / 'T4_BENCHMARK_REPORT.md'
    out_png = out_dir / 'T4_COMPARISON_CHART.png'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_markdown_report(report, out_md)
    _render_chart(results, ref_rows, out_png, f'{args.mode.upper()}, {total_packets:,} pkts')
    print(f'[T4 DONE] Saved {out_json}, {out_md}, and {out_png}', flush=True)


if __name__ == '__main__':
    main()
