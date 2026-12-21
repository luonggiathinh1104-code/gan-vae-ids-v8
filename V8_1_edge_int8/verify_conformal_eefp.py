# -*- coding: utf-8 -*-
"""Verify T3 Label-Free Split-Conformal + Learn-then-Test EEFP & Plot Figure 2.

Checks enforced:
  1. Zero-attack-label audit on train_conformal_eefp.py (AST + source text) and eefp_conformal.pkl.
  2. Statistical reservation sample size (Serfling-Hoeffding) monotonicity & bounds.
  3. Split-conformal p-value empirical benign FPR <= alpha (up to finite-sample slack) on
     exchangeable held-out nominal benign calibration scores across alpha in {0.01, 0.02, 0.05, 0.10}.
  4. Learn-then-Test empirical disagreement <= epsilon across epsilon in {0.002, 0.005, 0.01, 0.02, 0.05}.
  5. End-to-end PCAP inference (--adaptive-behavior --continuous-stream --conformal-eefp) AND
     checkpoint pause/resume row-level exact parity (0 mismatches).
  6. Generates Figure 2 (T3_CONFORMAL_CURVES.png & T3_CONFORMAL_CURVES.pdf at 300 dpi).
"""
import argparse
import ast
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.early_exit.conformal_eefp import (
    ConformalEEFPPredictor,
    conformal_pvalues,
    consistency_to_uncertainty_score,
    statistical_reserved_count,
)
from runtime.early_exit.eefp_predictor import _sigmoid
from runtime.io.portable_io import load_portable


def check_zero_attack_labels():
    trainer_path = EDGE_ROOT / 'train_conformal_eefp.py'
    src = trainer_path.read_text(encoding='utf-8')
    tree = ast.parse(src, filename=str(trainer_path))
    forbidden_names = {'y_true', 'is_attack', 'evaluation_labels', 'packet_labels'}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            found.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for f in forbidden_names:
                if f in node.value:
                    found.add(f)
    assert not found, f'Forbidden label identifier(s) found in {trainer_path}: {sorted(found)}'
    assert '.u8' not in src, f'Forbidden .u8 label file reference in {trainer_path}'

    art_path = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_conformal.pkl'
    art = load_portable(art_path)
    assert art.get('attack_labels_used') is False, 'Artifact must record attack_labels_used=False'
    assert 'y1==y3' in str(art.get('target_definition', '')), f'Unexpected target: {art.get("target_definition")}'
    return art


def check_statistical_reserved():
    vals = [statistical_reserved_count(n, eta=0.10, delta=0.05) for n in (1, 10, 64, 128, 256, 512, 1000, 5000)]
    assert vals[0] == 1 and all(1 <= v <= n for v, n in zip(vals, (1, 10, 64, 128, 256, 512, 1000, 5000)))
    assert all(a <= b for a, b in zip(vals, vals[1:])), f'Non-monotone reserved counts: {vals}'
    # Tighter eta or delta must require >= as many samples
    assert statistical_reserved_count(1000, eta=0.05, delta=0.05) >= statistical_reserved_count(1000, eta=0.10, delta=0.05)
    assert statistical_reserved_count(1000, eta=0.10, delta=0.01) >= statistical_reserved_count(1000, eta=0.10, delta=0.05)


def check_conformal_and_ltt_curves(art: dict, out_dir: Path):
    npz_path = EDGE_ROOT / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz'
    d = np.load(npz_path, allow_pickle=False)
    is_ben = d['is_benign_cal'].astype(bool)
    sp = d['split_tag'].astype(np.uint8)
    da = d['definite_attack'].astype(bool)
    y1_all = d['y1'].astype(bool)
    y2_all = d['y2'].astype(bool)
    s1 = d['score1'].astype(np.float64)
    s2 = d['score2'].astype(np.float64)

    # 1. Exchangeable benign split-conformal empirical FPR check (nominal pools split 50/50)
    ben_pool_1 = np.flatnonzero((sp >= 1) & is_ben & (~da) & (~y1_all))
    ben_pool_2 = np.flatnonzero((sp >= 1) & is_ben & (~da) & (~y2_all))
    rng = np.random.default_rng(20261217)
    p1_perm = rng.permutation(ben_pool_1)
    p2_perm = rng.permutation(ben_pool_2)
    h1, h2 = len(p1_perm) // 2, len(p2_perm) // 2
    cal1_idx, eval1_idx = p1_perm[:h1], p1_perm[h1:]
    cal2_idx, eval2_idx = p2_perm[:h2], p2_perm[h2:]
    s_cal_1_ex = np.sort(s1[cal1_idx])
    s_cal_2_ex = np.sort(s2[cal2_idx])

    alphas = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15]
    pv1 = conformal_pvalues(s1[eval1_idx], s_cal_1_ex)
    pv2 = conformal_pvalues(s2[eval2_idx], s_cal_2_ex)
    fpr1_ex = [float((pv1 <= a).mean()) for a in alphas]
    fpr2_ex = [float((pv2 <= a).mean()) for a in alphas]
    for a, f1, f2 in zip(alphas, fpr1_ex, fpr2_ex):
        slack1 = 3.0 * np.sqrt(a * (1.0 - a) / max(1, len(eval1_idx))) + 0.003
        slack2 = 3.0 * np.sqrt(a * (1.0 - a) / max(1, len(eval2_idx))) + 0.003
        assert f1 <= a + slack1, f'Exchangeable conformal FPR1={f1:.4f} > alpha+slack={a+slack1:.4f} at alpha={a}'
        assert f2 <= a + slack2, f'Exchangeable conformal FPR2={f2:.4f} > alpha+slack={a+slack2:.4f} at alpha={a}'

    # 2. LTT empirical risk & EE% curve across epsilons on ltt_validation split
    ltt_val = (sp == 2)
    X = d['X'].astype(np.float32)[ltt_val]
    X_hist = np.concatenate([d['X'], d['X2']], axis=1).astype(np.float32)[ltt_val]
    y1_v = y1_all[ltt_val]
    y2_v = y2_all[ltt_val]
    y3 = d['y3'].astype(bool)[ltt_val]
    def_atk = da[ltt_val]
    def_norm = d['definite_normal'].astype(bool)[ltt_val]
    core_ok = d['core_allowed'].astype(bool)[ltt_val]
    media_el = d['media_eligible'].astype(bool)[ltt_val]
    normal_ok = d['normal_ok'].astype(bool)[ltt_val]
    own_risk = d['own_risk'].astype(bool)[ltt_val]
    ex3_res = d['exit3_rescuable'].astype(bool)[ltt_val]

    pred = ConformalEEFPPredictor()
    alp = pred.alpha
    pv1_v = conformal_pvalues(s1[ltt_val], pred.cal_scores_1)
    pv2_v = conformal_pvalues(s2[ltt_val], pred.cal_scores_2)
    p1 = pred.predict_proba(X)
    p2 = pred.predict_proba_exit2(X_hist)
    u1 = consistency_to_uncertainty_score(y1_v, p1)
    u2 = consistency_to_uncertainty_score(y2_v, p2)

    eps_list = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    ltt_curves = []
    at_res = (core_ok | media_el) & (~def_atk)
    for eps in eps_list:
        tl1, th1 = pred._lookup_ltt_bounds(pred.ltt_table_1, eps)
        ex1_n = (~y1_v) & (~def_atk) & ((pv1_v > alp) | def_norm) & (u1 <= tl1)
        ex1_a = y1_v & (~at_res) & ((pv1_v <= alp) | def_atk) & (u1 >= th1)
        ex1 = ex1_n | ex1_a
        dis1 = float(((ex1_n & y3).sum() + (ex1_a & (~y3)).sum()) / len(y3))
        assert dis1 <= eps, f'LTT Exit 1 empirical disagreement {dis1:.5f} > eps={eps}'

        tl2, th2 = pred._lookup_ltt_bounds(pred.ltt_table_2, eps)
        ex2_n = (~ex1) & (~y2_v) & (~def_atk) & (~own_risk) & ((pv2_v > alp) | normal_ok) & (u2 <= tl2)
        ex2_a = (~ex1) & y2_v & (~ex3_res) & ((pv2_v <= alp) | def_atk) & (u2 >= th2)
        ex2 = ex2_n | ex2_a
        tot_ee = float((ex1 | ex2).mean())
        tot_dis = float((((ex1_n | ex2_n) & y3).sum() + ((ex1_a | ex2_a) & (~y3)).sum()) / len(y3))
        ltt_curves.append(dict(
            epsilon=eps,
            tau_low_1=tl1, tau_high_1=th1,
            exit1_rate=float(ex1.mean()), exit1_disagreement=dis1,
            tau_low_2=tl2, tau_high_2=th2,
            total_ee_rate=tot_ee, total_disagreement=tot_dis,
        ))

    # Plot Figure 2 (T3_CONFORMAL_CURVES.png & .pdf, 300 dpi)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    eps_arr = [c['epsilon'] * 100.0 for c in ltt_curves]
    ee1_arr = [c['exit1_rate'] * 100.0 for c in ltt_curves]
    ee_tot_arr = [c['total_ee_rate'] * 100.0 for c in ltt_curves]
    dis1_arr = [c['exit1_disagreement'] * 100.0 for c in ltt_curves]

    ax1.plot(eps_arr, ee_tot_arr, marker='o', lw=2.0, color='#1f77b4', label='Exit 1 + Exit 2 Total EE (%)')
    ax1.plot(eps_arr, ee1_arr, marker='s', lw=1.6, ls='--', color='#2ca02c', label='Exit 1 Encoder-only EE (%)')
    ax1.set_xlabel('LTT Disagreement Risk Bound ε (%)')
    ax1.set_ylabel('Early-Exit Rate (%)')
    ax1.set_title('(a) LTT Early-Exit Rate & Disagreement vs ε')
    ax1.set_ylim(0, 102)
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.plot(eps_arr, dis1_arr, marker='^', lw=1.6, color='#d62728', label='Empirical Exit-1 Disagreement (%)')
    ax1_r.plot([0, max(eps_arr)], [0, max(eps_arr)], ls=':', lw=1.2, color='#555555', label='Bound y = ε')
    ax1_r.set_ylabel('Empirical Disagreement Rate (%)', color='#d62728')
    ax1_r.set_ylim(0, max(eps_arr) * 1.1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=8)

    alp_pct = [a * 100.0 for a in alphas]
    ax2.plot(alp_pct, [v * 100.0 for v in fpr1_ex], marker='o', lw=2.0, color='#1f77b4', label='Exit 1 Empirical Benign FPR')
    ax2.plot(alp_pct, [v * 100.0 for v in fpr2_ex], marker='s', lw=1.8, color='#ff7f0e', label='Exit 2 Empirical Benign FPR')
    ax2.plot([0, max(alp_pct)], [0, max(alp_pct)], ls='--', lw=1.3, color='#2ca02c', label='Target Conformal Bound y = α')
    ax2.set_xlabel('Target Significance Level α (%)')
    ax2.set_ylabel('Empirical Benign FPR (%)')
    ax2.set_title('(b) Split-Conformal Benign FPR vs α')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=8.5)

    fig.tight_layout()
    png_path = out_dir / 'T3_CONFORMAL_CURVES.png'
    pdf_path = out_dir / 'T3_CONFORMAL_CURVES.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)

    return dict(
        n_exchangeable_cal_exit1=int(len(cal1_idx)),
        n_exchangeable_eval_exit1=int(len(eval1_idx)),
        n_exchangeable_cal_exit2=int(len(cal2_idx)),
        n_exchangeable_eval_exit2=int(len(eval2_idx)),
        conformal_benign_audit=[dict(alpha=a, fpr_exit1=f1, fpr_exit2=f2) for a, f1, f2 in zip(alphas, fpr1_ex, fpr2_ex)],
        ltt_curves=ltt_curves,
        figure_png=str(png_path),
        figure_pdf=str(pdf_path),
    )


def check_e2e_and_resume(out_dir: Path, precision: str):
    sample_pcap = DATN / 'V7_early_exit' / 'SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117' / 'dataset' / 'gothx' / 'mqttset_repro_normal.pcapng'
    full_dir = out_dir / 'e2e_full'
    res_dir = out_dir / 'e2e_resume'

    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
        '--pcap', str(sample_pcap), '--limit-per-file', '2500',
        '--out', str(full_dir),
    ], cwd=str(DATN))

    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
        '--pcap', str(sample_pcap), '--limit-per-file', '2500',
        '--stop-after', '1350', '--out', str(res_dir),
    ], cwd=str(DATN))

    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--resume', str(res_dir),
    ], cwd=str(DATN))

    rows_a = list(csv.reader((full_dir / 'predictions.csv').open('r', encoding='utf-8')))
    rows_b = list(csv.reader((res_dir / 'predictions.csv').open('r', encoding='utf-8')))
    assert len(rows_a) == len(rows_b) == 2501, f'Row count mismatch: {len(rows_a)} vs {len(rows_b)}'
    mismatches = sum(1 for a, b in zip(rows_a, rows_b) if a != b)
    assert mismatches == 0, f'Resume mismatch under --conformal-eefp: {mismatches}'

    summary = json.loads((full_dir / 'summary.json').read_text(encoding='utf-8'))
    win_first = json.loads((full_dir / 'windows.jsonl').read_text(encoding='utf-8').splitlines()[0])
    assert win_first.get('conformal_eefp') is True
    assert win_first.get('predecoder_sample_size') == statistical_reserved_count(1000, 0.10, 0.05)
    return dict(
        packets=int(summary['packets_emitted']),
        early_exit_rate=round(summary['early_exit_packets'] / max(1, summary['packets_emitted']), 6),
        resume_exact_match=True,
        mismatches=0,
        reserved_window_1000=int(win_first['predecoder_sample_size']),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'verify_conformal_eefp')
    args = p.parse_args()

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    art = check_zero_attack_labels()
    check_statistical_reserved()
    curves = check_conformal_and_ltt_curves(art, out_dir)
    e2e = check_e2e_and_resume(out_dir, args.precision)

    receipt = dict(precision=args.precision, zero_attack_labels=True, statistical_curves=curves, e2e_resume=e2e)
    (out_dir / 'VERIFY_CONFORMAL_EEFP.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('[PASS] T3 Conformal + LTT EEFP verified:', json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
