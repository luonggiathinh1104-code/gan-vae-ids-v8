# -*- coding: utf-8 -*-
"""Full fresh PC benchmark & EE/Decoder ablation for DEFAULT Strict Pure-AI + Clean-6Split EEFP.

Zero borrowed legacy numbers: runs ALL 8 datasets FRESH under the bare default
`run_v8_edge.py` (`strict_pure_ai=True`, `T3-Clean-6Split-StrictPureAI-20261227`,
`--precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2
--continuous-stream --max-packets 512 --max-buffer-seconds 10.0`):
  - 4DS (`mqtt_ids2020_260k`, `gothx_v1`, `mqttset`, `edge` = 1,243,801 passes)
  - `exp_1_1b` (13,012 benign LAN, locked)
  - `exp_1_2b` (178,835 interleaved LAN, locked)
  - `exp_1_3` (194,883 same-interface wlan0, locked)
  - `t4_blind_8h` (1,237,447 blind 8h LAN, locked)

Also runs a fresh, matched Early-Exit & Decoder ablation on `t4_blind_8h`:
  - `no_ee`: `--disable-early-exit --disable-eefp`
  - `strict_clean_eefp_full`: default (Clean-6Split Strict Pure-AI EEFP Exit-1 + Exit-2)
  - `strict_clean_eefp_no_exit2`: `--disable-eefp-exit2`
"""
import argparse
import collections
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
T2_ROOT = DATN / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'v853_strict_pure_ai_clean_eefp'
ARTIFACT_VER = 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227'
RUNTIME_RUN = EDGE_ROOT / 'runtime' / 'run.py'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from t4_feature_extract import load_4ds_specs
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket
from label_alignment import extract_lock_file_packets, read_and_align_predictions_csv

FORBIDDEN_ATTACK_RULE_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}
BASE_FLAGS = [
    '--precision', 'fp32',
    '--ort-threads', '1',
    '--conformal-eefp',
    '--adaptive-behavior',
    '--at-v2',
    '--continuous-stream',
    '--max-packets', '512',
    '--max-buffer-seconds', '10.0',
]


def _is_benign_helper_scorer(sc: str) -> bool:
    return sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile'))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / d if d else 0.0
    return {
        'scored_packets': int(tp + fp + tn + fn),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(0.5 * (rec + tnr)), 'mcc': float(mcc),
    }


def _resolve_t4_lock() -> tuple:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        DATN / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            lock = json.loads((cand / 'LOCK.json').read_text(encoding='utf-8'))
            base_pcaps = cand.parent / 'pcaps'
            pcaps = []
            for ent in lock['inputs_pcaps']:
                nm = ent['name']
                cands = []
                if ent.get('path'):
                    cands.append(Path(ent['path']))
                if ent.get('role') == 'benign':
                    cands.append(base_pcaps / 'benign' / nm)
                cands.extend([base_pcaps / nm, cand / nm, cand.parent / nm])
                found = next((c for c in cands if c.is_file()), None)
                if found is None:
                    raise FileNotFoundError(f'Missing t4 PCAP {nm} near {cand}')
                pcaps.append(found)
            return cand, lock, pcaps
    raise FileNotFoundError('Could not locate t4_blind_8h locked directory')


def _resolve_eval_artifact(
    artifact_mode: str,
    eefp_model: Path = None,
    eefp_report: Path = None,
) -> dict:
    """Strictly resolve and validate the EEFP artifact bundle before launching evaluation (no silent fallback)."""
    release_pkl = (EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai' / 'eefp_conformal_strict_pure_ai.pkl').resolve()
    fp32_keys = ('models/fp32/eefp_exit1_conformal.onnx', 'models/fp32/eefp_exit2_conformal.onnx')

    if artifact_mode == 'trained':
        if eefp_model is None:
            raise ValueError('--artifact-mode trained requires explicit --eefp-model (no silent fallback to release)')
        pkl_path = Path(eefp_model).resolve()
        if not pkl_path.is_file():
            raise FileNotFoundError(f'Trained EEFP artifact not found (no silent fallback): {pkl_path}')
        report_path = Path(eefp_report).resolve() if eefp_report is not None else None
        if report_path is not None and not report_path.is_file():
            raise FileNotFoundError(f'Trained EEFP report not found: {report_path}')
        pass_cli = True
    elif artifact_mode == 'release':
        if eefp_model is not None:
            raise ValueError('--eefp-model is forbidden with --artifact-mode release; pass --artifact-mode trained')
        pkl_path = release_pkl
        if not pkl_path.is_file():
            raise FileNotFoundError(f'Released EEFP artifact not found: {pkl_path}')
        report_path = Path(eefp_report).resolve() if eefp_report is not None else None
        if report_path is not None and not report_path.is_file():
            raise FileNotFoundError(f'Release EEFP report not found: {report_path}')
        pass_cli = False
    else:
        raise ValueError(f'Unsupported artifact_mode: {artifact_mode!r}')

    man_path = pkl_path.parent / 'MANIFEST.json'
    if not man_path.is_file():
        raise FileNotFoundError(f'Missing required MANIFEST.json next to EEFP artifact: {man_path}')
    man_sha = _sha256(man_path)
    man = json.loads(man_path.read_text(encoding='utf-8'))
    if man.get('schema') != 'eefp_bundle_manifest_v1':
        raise ValueError(f'Invalid MANIFEST.json schema in {man_path}: {man.get("schema")!r}')
    mfiles = man.get('files', {})
    if pkl_path.name not in mfiles:
        raise ValueError(f'{pkl_path.name!r} missing from {man_path}')

    exp_pkl_sha = str(mfiles[pkl_path.name]['sha256']).lower()
    act_pkl_sha = _sha256(pkl_path).lower()
    if act_pkl_sha != exp_pkl_sha:
        raise ValueError(f'EEFP pkl SHA-256 mismatch vs MANIFEST.json ({pkl_path}): {act_pkl_sha} != {exp_pkl_sha}')

    onnx_fp32_sha = {}
    for rk in fp32_keys:
        if rk not in mfiles:
            raise ValueError(f'MANIFEST.json missing {rk}: {man_path}')
        fp = pkl_path.parent / rk
        if not fp.is_file():
            raise FileNotFoundError(f'Missing required FP32 ONNX head: {fp}')
        exp_h = str(mfiles[rk]['sha256']).lower()
        act_h = _sha256(fp).lower()
        if act_h != exp_h:
            raise ValueError(f'ONNX SHA-256 mismatch vs MANIFEST.json ({fp}): {act_h} != {exp_h}')
        onnx_fp32_sha[rk] = act_h

    if report_path is not None:
        rep_data = json.loads(report_path.read_text(encoding='utf-8'))
        exported = rep_data.get('exported_files', {})
        rep_pkl_sha = str(exported.get(pkl_path.name, {}).get('sha256', '')).lower()
        if rep_pkl_sha != act_pkl_sha:
            raise ValueError(
                f'EEFP pkl SHA-256 mismatch vs report {report_path}: actual={act_pkl_sha} != report={rep_pkl_sha}'
            )
        for rk in fp32_keys:
            rep_h = str(exported.get(rk, {}).get('sha256', '')).lower()
            if rep_h != onnx_fp32_sha[rk]:
                raise ValueError(
                    f'ONNX SHA-256 mismatch for {rk} vs report {report_path}: '
                    f'actual={onnx_fp32_sha[rk]} != report={rep_h}'
                )

    return {
        'artifact_mode': artifact_mode,
        'pkl_path': pkl_path,
        'pkl_sha256': act_pkl_sha,
        'manifest_sha256': man_sha,
        'onnx_fp32_sha256': onnx_fp32_sha,
        'report_path': report_path,
        'pass_cli_eefp_model': pass_cli,
    }


def _run_job(name: str, pcaps: list[Path], y_true: np.ndarray, pkt_tids: np.ndarray,
             attack_table: list, run_dir: Path, no_freeze: Path,
             extra_flags: list[str] = None, expect_strict_eefp: bool = True,
             limit_per_file: int = 0, use_direct_runtime: bool = False,
             file_packets: list[int] = None, artifact_meta: dict = None) -> dict:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    eefp_cli = (
        ['--eefp-model', str(artifact_meta['pkl_path'])]
        if (expect_strict_eefp and artifact_meta is not None and artifact_meta.get('pass_cli_eefp_model'))
        else []
    )
    if use_direct_runtime:
        cmd = [
            sys.executable, str(RUNTIME_RUN),
            '--pcap', *[str(p) for p in pcaps],
            *BASE_FLAGS,
            *eefp_cli,
            '--early-session-alerts', '--early-probe-policy', 'event',
            *(extra_flags or []),
            '--freeze-marker', str(no_freeze),
            '--out', str(run_dir),
        ]
    else:
        cmd = [
            sys.executable, str(RUN_V8),
            '--pcap', *[str(p) for p in pcaps],
            *BASE_FLAGS,
            *eefp_cli,
            *(extra_flags or []),
            '--freeze-marker', str(no_freeze),
            '--out', str(run_dir),
        ]
    if limit_per_file > 0:
        cmd.extend(['--limit-per-file', str(limit_per_file)])

    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0

    summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    cfg = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    pred_csv = run_dir / 'predictions.csv'
    pred_sha = _sha256(pred_csv)

    loaded_art_path = None
    loaded_art_sha = None
    loaded_man_sha = cfg.get('eefp_manifest_sha256')
    loaded_onnx_sha = None
    if expect_strict_eefp and artifact_meta is not None:
        raw_loaded = summ.get('eefp_artifact_path')
        if not raw_loaded:
            raise RuntimeError(f'Missing eefp_artifact_path in summary.json for {name}')
        loaded_art_path = Path(raw_loaded).resolve()
        if loaded_art_path != artifact_meta['pkl_path'].resolve():
            raise RuntimeError(
                f'Loaded EEFP path mismatch in {name}: {loaded_art_path} != {artifact_meta["pkl_path"].resolve()}'
            )
        loaded_art_sha = _sha256(loaded_art_path).lower()
        if loaded_art_sha != artifact_meta['pkl_sha256']:
            raise RuntimeError(
                f'Loaded EEFP SHA-256 mismatch in {name}: {loaded_art_sha} != {artifact_meta["pkl_sha256"]}'
            )
        if loaded_man_sha != artifact_meta['manifest_sha256']:
            raise RuntimeError(
                f'Loaded MANIFEST.json SHA-256 mismatch in {name}: {loaded_man_sha} != {artifact_meta["manifest_sha256"]}'
            )
        cfg_onnx = cfg.get('eefp_verified_onnx_sha256') or {}
        loaded_onnx_sha = {}
        for rk, exp_h in artifact_meta['onnx_fp32_sha256'].items():
            act_h = str(cfg_onnx.get(rk, '')).lower()
            if act_h != exp_h:
                raise RuntimeError(
                    f'Loaded ONNX SHA-256 mismatch in {name} for {rk}: {act_h} != {exp_h}'
                )
            loaded_onnx_sha[rk] = act_h

    aligned = read_and_align_predictions_csv(
        pred_csv,
        y_true=y_true,
        file_packets=file_packets,
        pkt_tids=pkt_tids,
        limit_per_file=limit_per_file,
        num_pcaps=len(pcaps),
        name=name,
        exit_bucket_fn=canonical_exit_bucket,
    )
    sc_counts = collections.Counter(aligned['scorers'])
    yp_all = aligned['y_pred']
    ex_all = aligned['exits']
    yt_all = aligned['y_true']
    tid_all = aligned['pkt_tids']
    n_em = len(yp_all)
    valid = aligned['valid_mask']
    yt, yp, ex = yt_all[valid], yp_all[valid], ex_all[valid]
    out = _metrics(
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 0))),
        int(np.sum((yt == 1) & (yp == 0))),
    )
    out['total_packets'] = int(n_em)
    out['ignored_label_255'] = int(n_em - int(np.sum(valid)))

    per_exit = {}
    for b, lbl in [(0, 'exit_1'), (1, 'exit_2'), (2, 'exit_3')]:
        m = (ex == b)
        tot_b = int(np.sum(ex_all == b))
        per_exit[lbl] = {
            'total_packets_all': tot_b,
            'share_all': float(tot_b / max(1, n_em)),
            **_metrics(
                int(np.sum(m & (yt == 1) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 0))),
                int(np.sum(m & (yt == 1) & (yp == 0))),
            ),
        }
    out['per_exit_scorer'] = per_exit

    if tid_all is not None and attack_table:
        per_atk, recs = {}, []
        for idx, atype in enumerate(attack_table, start=1):
            m = valid & (yt_all == 1) & (tid_all == idx)
            cnt = int(np.sum(m))
            if cnt == 0:
                continue
            hit = int(np.sum(yp_all[m] == 1))
            r = float(hit / cnt)
            per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
            recs.append(r)
        out['per_attack_recall'] = per_atk
        out['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None

    n_win = pure_win = strict_win = 0
    with (run_dir / 'windows.jsonl').open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            w = json.loads(line)
            n_win += 1
            if w.get('pure_ai') is True:
                pure_win += 1
            if w.get('strict_pure_ai') is True:
                strict_win += 1

    forbad = sum(sc_counts.get(s, 0) for s in FORBIDDEN_ATTACK_RULE_SCORERS)
    forbid_ben = sum(cnt for sc, cnt in sc_counts.items() if _is_benign_helper_scorer(sc))
    if forbad != 0 or forbid_ben != 0:
        raise RuntimeError(f'Forbidden scorer rows in {name}: atk={forbad}, ben={forbid_ben}')
    if pure_win != n_win or strict_win != n_win or n_win == 0:
        raise RuntimeError(f'Window flag mismatch in {name}: pure={pure_win}/{n_win}, strict={strict_win}/{n_win}')
    if expect_strict_eefp and summ.get('eefp_artifact_version') != ARTIFACT_VER:
        raise RuntimeError(f'Unexpected EEFP version in {name}: {summ.get("eefp_artifact_version")}')

    e1 = int(summ.get('v8_exit1_packets', 0))
    e2 = int(summ.get('v8_exit2_packets', 0))
    e3 = int(summ.get('v8_exit3_packets', 0))
    n_em_s = max(1, int(summ.get('packets_emitted', n_em)))
    out.update({
        'eefp_artifact_version': summ.get('eefp_artifact_version'),
        'eefp_artifact_path': str(loaded_art_path) if loaded_art_path is not None else summ.get('eefp_artifact_path'),
        'eefp_artifact_sha256': loaded_art_sha,
        'eefp_manifest_sha256': loaded_man_sha,
        'eefp_verified_onnx_sha256': loaded_onnx_sha,
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n_em_s),
        'ee_scorer_rate': float(np.sum(ex_all < 2) / max(1, n_em)),
        'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summ.get('reference_updates', 0)),
        'rollbacks': int(summ.get('rollbacks', 0)),
        'windows_total': n_win,
        'windows_pure_ai_true': pure_win,
        'windows_strict_pure_ai_true': strict_win,
        'forbidden_rule_rows': forbad,
        'forbidden_benign_helper_rows': forbid_ben,
        'scorer_counts': dict(sc_counts.most_common()),
        'wall_seconds': round(wall, 3),
        'throughput_pkt_s': round(n_em / max(1e-9, wall), 2),
        'peak_rss_mb': summ.get('peak_rss_mb'),
        'predictions_csv_sha256': pred_sha,
    })
    shutil.rmtree(run_dir, ignore_errors=True)
    return out


def _pool(ds_map: dict) -> dict:
    tp = sum(v['tp'] for v in ds_map.values())
    fp = sum(v['fp'] for v in ds_map.values())
    tn = sum(v['tn'] for v in ds_map.values())
    fn = sum(v['fn'] for v in ds_map.values())
    tot = sum(v['total_packets'] for v in ds_map.values())
    dec = sum(v['decoder_forward_rows_total'] for v in ds_map.values())
    e1 = sum(v['engine_exits']['exit_1'] for v in ds_map.values())
    e2 = sum(v['engine_exits']['exit_2'] for v in ds_map.values())
    e3 = sum(v['engine_exits']['exit_3'] for v in ds_map.values())
    se1 = sum(v['per_exit_scorer']['exit_1']['total_packets_all'] for v in ds_map.values())
    se2 = sum(v['per_exit_scorer']['exit_2']['total_packets_all'] for v in ds_map.values())
    m = _metrics(tp, fp, tn, fn)
    m.update({
        'total_packets': int(tot),
        'decoder_forward_rows_total': int(dec),
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / max(1, tot)),
        'ee_scorer_rate': float((se1 + se2) / max(1, tot)),
    })
    return m


def _render_md(rep: dict) -> str:
    lines = [
        f"# Kết Quả Chính Thức `V8.5.3 FP32 Strict Pure-AI + Clean-6Split EEFP` (`{ARTIFACT_VER}`)",
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}`",
        f"- **Artifact mode:** `{rep.get('artifact_mode', 'release')}` | **PKL SHA-256:** `{(rep.get('eefp_artifact_sha256') or '')[:16]}...`",
        '- **Mặc định mới:** `0` luật tấn công + `0` nhánh phụ giảm báo giả + EEFP huấn luyện lại trên `dev_unlabeled_3exit_strict_pure_ai.npz` (`definite_attack=0`, 6-split rời nhau).',
        '',
        '## 1. Bảng 4DS (`1,243,801` lượt xử lý)',
        '',
        '| Dataset | TP | FP | TN | FN | F1 | Recall | FPR | MCC | EE_eng | Decoder |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        r = rep['four_ds']['per_dataset'][dk]
        lines.append(
            f"| `{dk}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
            f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} |"
        )
    p = rep['four_ds']['pooled']
    lines.append(
        f"| **POOLED** | **{p['tp']:,}** | **{p['fp']:,}** | **{p['tn']:,}** | **{p['fn']:,}** "
        f"| **{p['f1']*100:.3f}%** | **{p['recall']*100:.3f}%** | **{p['fpr']*100:.3f}%** | **{p['mcc']:.4f}** "
        f"| **{p['ee_engine_rate']*100:.2f}%** | **{p['decoder_forward_rows_total']:,}** |"
    )
    lines.extend([
        '',
        '## 2. Bộ LAN Testbed (chạy mới hoàn toàn, không mượn số cũ)',
        '',
        '| Dataset | TP | FP | TN | FN | F1 | Recall | FPR | MCC | MacRec(8) | EE_eng | Decoder |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for name in ('exp_1_1b', 'exp_1_2b', 'exp_1_3', 't4_blind_8h'):
        if name not in rep['lan_suites']:
            continue
        r = rep['lan_suites'][name]
        f1s = f"{r['f1']*100:.3f}%" if (r['tp'] + r['fn']) > 0 else 'N/A (benign)'
        recs = f"{r['recall']*100:.3f}%" if (r['tp'] + r['fn']) > 0 else 'N/A'
        mccs = f"{r['mcc']:.4f}" if (r['tp'] + r['fn']) > 0 else 'N/A'
        mrs = f"{r['macro_recall_by_attack']*100:.2f}%" if r.get('macro_recall_by_attack') is not None else 'N/A'
        lines.append(
            f"| `{name}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {f1s} | {recs} | {r['fpr']*100:.3f}% | {mccs} | {mrs} "
            f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} |"
        )
    lines.extend([
        '',
        '## 3. Ablation Early-Exit & Decoder mới trên `t4_blind_8h` (Strict Pure-AI)',
        '',
        '| Cấu hình | TP/FP/TN/FN | F1 | FPR | EE_eng | Decoder | Giảm Decoder vs `no_ee` | Wall (s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    ab = rep['t4_ee_ablation']
    dec0 = max(1, ab['no_ee']['decoder_forward_rows_total'])
    for k in ('no_ee', 'strict_clean_eefp_full', 'strict_clean_eefp_no_exit2'):
        r = ab[k]
        sav = (1.0 - r['decoder_forward_rows_total'] / float(dec0)) * 100.0
        lines.append(
            f"| `{k}` | {r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {r['ee_engine_rate']*100:.2f}% "
            f"| {r['decoder_forward_rows_total']:,} | {sav:.2f}% | {r['wall_seconds']:.2f} |"
        )
    pa = rep.get('preserve_source_ablation')
    if pa:
        on_r, off_r = pa['exp_1_3_on'], pa['exp_1_3_off']
        on_mr = f"{on_r['macro_recall_by_attack']*100:.2f}%" if on_r.get('macro_recall_by_attack') is not None else 'N/A'
        off_mr = f"{off_r['macro_recall_by_attack']*100:.2f}%" if off_r.get('macro_recall_by_attack') is not None else 'N/A'
        lines.extend([
            '',
            '## 4. Đối chứng `preserve_unverified_source_alerts` ON vs OFF trên `exp_1_3`',
            '',
            '| Cấu hình | TP/FP/TN/FN | F1 | Recall | FPR | MacRec(8) |',
            '|---|---|---:|---:|---:|---:|',
            f"| ON (giữ cảnh báo GAN-VAE nguồn) | {on_r['tp']:,}/{on_r['fp']:,}/{on_r['tn']:,}/{on_r['fn']:,} | {on_r['f1']*100:.3f}% | {on_r['recall']*100:.3f}% | {on_r['fpr']*100:.3f}% | {on_mr} |",
            f"| OFF (tắt bảo lưu nguồn) | {off_r['tp']:,}/{off_r['fp']:,}/{off_r['tn']:,}/{off_r['fn']:,} | {off_r['f1']*100:.3f}% | {off_r['recall']*100:.3f}% | {off_r['fpr']*100:.3f}% | {off_mr} |",
            '',
            f"- **Chênh lệch (OFF − ON):** `ΔFP={pa['delta_fp']:+,}`, `ΔFN={pa['delta_fn']:+,}`, `ΔF1={pa['delta_f1_pp']:+.3f} pp`, `ΔMacro-Recall={pa['delta_macro_recall_pp']:+.2f} pp`.",
        ])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit-per-file', type=int, default=0)
    ap.add_argument('--in-repo-only', action='store_true',
                    help='Skip external-only exp_1_1b/exp_1_2b PCAPs when absent (self-contained GitHub CI/clone reproduction)')
    ap.add_argument('--artifact-mode', choices=['release', 'trained'], default='release',
                    help='release (default): evaluate untouched released bundle; trained: require explicit --eefp-model (no silent fallback)')
    ap.add_argument('--eefp-model', type=Path, default=None,
                    help='Explicit trained EEFP .pkl path (required for --artifact-mode trained; forbidden for --artifact-mode release)')
    ap.add_argument('--eefp-report', type=Path, default=None,
                    help='Optional EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json to cross-check exported_files SHA-256s')
    args = ap.parse_args()

    artifact_meta = _resolve_eval_artifact(args.artifact_mode, args.eefp_model, args.eefp_report)
    print(
        f"[STRICT CLEAN-EEFP] artifact_mode={artifact_meta['artifact_mode']} "
        f"pkl={artifact_meta['pkl_path']} sha256={artifact_meta['pkl_sha256'][:16]}...",
        flush=True,
    )

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'

    specs_4ds = load_4ds_specs()
    jobs = []
    for sp in specs_4ds:
        jobs.append((
            '4ds', sp['name'], [Path(p) for p in sp['pcaps']],
            np.asarray(sp['y_u8'], dtype=np.uint8), None, None, [], True, False,
            [int(x) for x in sp['file_packets']],
        ))

    exp11_candidates = [
        T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'lan_benign_blind_v2.pcap',
        DATN / 'datasets' / 'exp_1_1b' / 'lan_benign_blind_v2.pcap',
    ]
    exp11_pcap = next((p for p in exp11_candidates if p.is_file()), exp11_candidates[0])
    exp12_candidates = [
        T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'interleaved_blind_v2.pcap',
        DATN / 'datasets' / 'exp_1_2b' / 'interleaved_blind_v2.pcap',
    ]
    exp12_pcap = next((p for p in exp12_candidates if p.is_file()), exp12_candidates[0])
    exp13_candidates = [
        T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap',
        DATN / 'datasets' / 'exp_1_3' / 'exp_1_3_wlan0.pcap',
    ]
    exp13_pcap = next((p for p in exp13_candidates if p.is_file()), exp13_candidates[0])

    for name, lock_sub, pcap_p in [
        ('exp_1_1b', 'exp_1_1b_lan_benign_blind_locked', exp11_pcap),
        ('exp_1_2b', 'exp_1_2b_interleaved_blind_locked', exp12_pcap),
        ('exp_1_3', 'exp_1_3_locked', exp13_pcap),
    ]:
        ld = T2_ROOT / lock_sub
        if args.in_repo_only and name in ('exp_1_1b', 'exp_1_2b') and not pcap_p.is_file():
            print(f'[SKIP --in-repo-only] external PCAP absent for {name}: {pcap_p}', flush=True)
            continue
        lock = json.loads((ld / 'LOCK.json').read_text(encoding='utf-8'))
        y_lan = np.fromfile(ld / 'packet_labels.u8', dtype=np.uint8)
        tid_lan = np.fromfile(ld / 'packet_type_ids.u8', dtype=np.uint8)
        jobs.append((
            'lan', name, [pcap_p], y_lan, tid_lan,
            list(lock.get('attack_type_table', [])), [], True, False, [int(len(y_lan))],
        ))
        if name == 'exp_1_3':
            jobs.append((
                'ab', 'exp_1_3_no_preserve', [pcap_p], y_lan, tid_lan,
                list(lock.get('attack_type_table', [])), [], True, True, [int(len(y_lan))],
            ))

    t4_lock_dir, t4_lock, t4_pcaps = _resolve_t4_lock()
    t4_y = np.fromfile(t4_lock_dir / 'packet_labels.u8', dtype=np.uint8)
    t4_tid = np.fromfile(t4_lock_dir / 'packet_type_ids.u8', dtype=np.uint8)
    t4_table = list(t4_lock.get('attack_type_table', []))
    t4_fpkts = extract_lock_file_packets(t4_lock, expected_total=len(t4_y), name='t4_blind_8h')
    jobs.append(('lan', 't4_blind_8h', t4_pcaps, t4_y, t4_tid, t4_table, [], True, False, t4_fpkts))
    jobs.append(('ab', 'no_ee', t4_pcaps, t4_y, t4_tid, t4_table, ['--disable-early-exit', '--disable-eefp'], False, False, t4_fpkts))
    jobs.append(('ab', 'strict_clean_eefp_no_exit2', t4_pcaps, t4_y, t4_tid, t4_table, ['--disable-eefp-exit2'], True, False, t4_fpkts))

    four_ds_map, lan_map, ab_map = {}, {}, {}
    print(f'[STRICT CLEAN-EEFP] Running {len(jobs)} fresh jobs with workers={args.workers}...', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(
                _run_job, j[1], j[2], j[3], j[4], j[5],
                out / f'_tmp_{j[0]}_{j[1]}', no_freeze, j[6], j[7], args.limit_per_file, j[8], j[9], artifact_meta,
            ): (j[0], j[1])
            for j in jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            grp, nm = futs[fut]
            res = fut.result()
            if grp == '4ds':
                four_ds_map[nm] = res
            elif grp == 'lan':
                lan_map[nm] = res
            else:
                ab_map[nm] = res
            print(
                f"[{grp.upper()}] {nm}: n={res['total_packets']:,} TP={res['tp']:,} FP={res['fp']:,} "
                f"FN={res['fn']:,} F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% "
                f"EE={res['ee_engine_rate']*100:.2f}% Dec={res['decoder_forward_rows_total']:,} "
                f"sha={res['predictions_csv_sha256'][:12]}",
                flush=True,
            )

    ab_map['strict_clean_eefp_full'] = lan_map['t4_blind_8h']
    e13_on = lan_map['exp_1_3']
    e13_off = ab_map.pop('exp_1_3_no_preserve')
    preserve_ablation = {
        'exp_1_3_on': e13_on,
        'exp_1_3_off': e13_off,
        'delta_fp': int(e13_off['fp'] - e13_on['fp']),
        'delta_fn': int(e13_off['fn'] - e13_on['fn']),
        'delta_f1_pp': round((e13_off['f1'] - e13_on['f1']) * 100.0, 4),
        'delta_macro_recall_pp': round(((e13_off.get('macro_recall_by_attack') or 0.0) - (e13_on.get('macro_recall_by_attack') or 0.0)) * 100.0, 4),
        'per_attack_delta_pp': {
            k: round((e13_off['per_attack_recall'][k]['recall'] - e13_on['per_attack_recall'][k]['recall']) * 100.0, 2)
            for k in e13_on.get('per_attack_recall', {})
        },
    }
    dec0 = max(1, ab_map['no_ee']['decoder_forward_rows_total'])
    ab_summary = {
        'no_ee_decoder_rows': int(ab_map['no_ee']['decoder_forward_rows_total']),
        'full_decoder_rows': int(ab_map['strict_clean_eefp_full']['decoder_forward_rows_total']),
        'no_exit2_decoder_rows': int(ab_map['strict_clean_eefp_no_exit2']['decoder_forward_rows_total']),
        'full_decoder_saved_pct': round((1.0 - ab_map['strict_clean_eefp_full']['decoder_forward_rows_total'] / float(dec0)) * 100.0, 2),
        'no_exit2_decoder_saved_pct': round((1.0 - ab_map['strict_clean_eefp_no_exit2']['decoder_forward_rows_total'] / float(dec0)) * 100.0, 2),
    }

    rep = {
        'schema': 'v853_strict_pure_ai_clean_eefp_v1',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'mode': 'default_strict_pure_ai_clean6_eefp',
        'artifact_mode': artifact_meta['artifact_mode'],
        'eefp_artifact_version': ARTIFACT_VER,
        'eefp_artifact_path': str(artifact_meta['pkl_path']),
        'eefp_artifact_sha256': artifact_meta['pkl_sha256'],
        'eefp_manifest_sha256': artifact_meta['manifest_sha256'],
        'eefp_verified_onnx_sha256': artifact_meta['onnx_fp32_sha256'],
        'eefp_report_path': str(artifact_meta['report_path']) if artifact_meta['report_path'] else None,
        'flags_fixed': ' '.join(BASE_FLAGS),
        'workers': int(args.workers),
        'limit_per_file': int(args.limit_per_file),
        'in_repo_only': bool(args.in_repo_only),
        'four_ds': {
            'per_dataset': four_ds_map,
            'pooled': _pool(four_ds_map),
        },
        'lan_suites': lan_map,
        't4_ee_ablation': ab_map,
        't4_ee_ablation_summary': ab_summary,
        'preserve_source_ablation': preserve_ablation,
    }
    (out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.md').write_text(_render_md(rep), encoding='utf-8')
    print(f'[STRICT CLEAN-EEFP DONE] Saved {out / "V853_STRICT_PURE_AI_CLEAN_EEFP.json"} and .md', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
