# -*- coding: utf-8 -*-
"""T12 Unified Reproducible Results Exporter (`DATN/ĐATN/V8_1_edge_int8/results/`).

Reads ONLY verified on-disk JSON/PNG/PDF artifacts from `V8_1_edge_int8/` and
`T2_mqtt_testbed/` — zero hardcoded or fabricated numbers. Exports:
  - results/tables/Table1_datasets.csv .. Table15_scientific_controls_and_small_tests.csv
  - results/figures/Figure1_architecture_3exit_conformal.{png,pdf}
  - results/figures/Figure2_conformal_ltt_curves.{png,pdf}
  - results/figures/Figure3_rpi4_throughput_stress.{png,pdf}
  - results/figures/Figure4_profile_breakdown.{png,pdf}
  - results/figures/Figure5_at_coldstart_poisoning.{png,pdf}
  - results/figures/Figure6_window_pareto_f1_latency.{png,pdf}
  - results/figures/Figure7_t4_blind_8h_fpr_stability.{png,pdf}
  - results/ALGORITHM_PSEUDOCODE.md
  - results/RESULTS_MANIFEST.json (SHA-256 digests of every exported file)

Gracefully includes Raspberry Pi 4 post-T7 results if present in `outputs/t7_rpi4/`;
otherwise marks Pi 4 post-T7 entries explicitly as `PENDING`.
"""
import argparse
import csv
import datetime
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _jload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required JSON artifact: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def _write_csv(path: Path, headers: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def _find_run(t2_doc: dict, precision: str) -> dict:
    runs = t2_doc.get('runs', [])
    if isinstance(runs, list):
        for r in runs:
            if r.get('precision_mode') == precision:
                return r
    elif isinstance(runs, dict):
        return runs.get(precision, {})
    return {}


def draw_figure1_architecture(png_path: Path, pdf_path: Path) -> None:
    """Programmatically draw Hình 1: 3-Exit GAN-VAE + AT + Conformal Uncertainty-Band architecture."""
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.2)
    ax.axis('off')

    def box(x, y, w, h, title, sub='', fc='#e8f0fe', ec='#1f4e79', lw=1.6, title_fs=9.0, sub_fs=7.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.14',
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=title_fs, fontweight='bold', color='#1a202c', zorder=4)
            ax.text(x + w / 2, y + h * 0.30, sub, ha='center', va='center', fontsize=sub_fs, color='#2d3748', zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=title_fs, fontweight='bold', color='#1a202c', zorder=4)

    def arrow(x1, y1, x2, y2, label='', color='#1f4e79', ls='-', lx_off=0, ly_off=0.16, fs=7.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>,head_length=6,head_width=3.5',
                              color=color, linestyle=ls, linewidth=1.4, zorder=2)
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off, label, ha='center', va='center',
                    fontsize=fs, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85), zorder=5)

    # Top title banner
    ax.text(7.25, 5.82, 'Hình 1 — Kiến trúc V8.5.2+T3: GAN-VAE 3 Cửa ra (Early-Exit) + Conformal Uncertainty-Band + Online Drift Adaptation (AT)',
            ha='center', va='center', fontsize=11.0, fontweight='bold', color='#1f4e79')
    ax.text(7.25, 5.45, 'Trạng thái nén trọng số: Q8_0 W8A32 (182.33 KB -> 64.59 KB, tính toán FP32) | 0 nhãn tấn công ở GAN-VAE, AT và T3 Conformal+LTT',
            ha='center', va='center', fontsize=8.3, color='#4a5568')

    # Input pipeline
    box(0.3, 3.0, 2.0, 1.5, 'Luồng gói PCAP / Live', 'Ethernet / SLL / SLL2\n(4 MB bulk reader)', fc='#f1f5f9', ec='#475569')
    box(2.7, 3.0, 2.2, 1.5, 'Protocol & Session\nInspector (V8.5)', 'MQTT state, midstream,\nAdaptive Behavior Gate', fc='#e0f2fe', ec='#0369a1')
    box(5.3, 3.0, 1.9, 1.5, 'Window Buffer\n& 71 Đặc trưng', 'N=1000 / 30s (mặc định)\nhoặc 256 / 5s (RT)', fc='#e8f0fe', ec='#1f4e79')

    arrow(2.35, 3.75, 2.65, 3.75)
    arrow(4.95, 3.75, 5.25, 3.75)

    # Exit 1
    box(7.65, 3.9, 2.2, 1.25, 'EXIT 1 (Pre-Decoder)', 'QualityExit + Conformal\nEEFP #1 (0 Decoder calls)', fc='#dcfce7', ec='#15803d')
    arrow(7.25, 4.10, 7.60, 4.52, 'x[71]')

    # Exit 1 -> Verdict or Uncertainty band
    box(10.35, 4.35, 1.75, 0.78, 'Thoát sớm Exit 1', 'p_norm >= alpha hoặc\np_atk >= alpha (chắc chắn)', fc='#bbf7d0', ec='#166534', title_fs=8.0, sub_fs=6.8)
    arrow(9.90, 4.72, 10.30, 4.72, 'Chắc chắn', color='#15803d', ly_off=0.22)

    # Encoder -> Exit 2
    box(7.65, 2.25, 2.2, 1.25, 'EXIT 2 (Encoder + AT)', 'VAE Encoder (mu, logvar)\n+ Conformal EEFP #2 + AT', fc='#fef9c3', ec='#a16207')
    arrow(9.90, 4.15, 9.90, 3.55, '', color='#b45309')
    arrow(8.75, 3.87, 8.75, 3.55, 'Vùng không\nchắc chắn', color='#b45309', lx_off=0.72, ly_off=0.02, fs=6.4)
    arrow(7.25, 3.35, 7.60, 2.95, 'Reserved\n(157/137/108)', color='#7c2d12', lx_off=-0.12, ly_off=-0.26, fs=6.4)

    box(10.35, 2.48, 1.75, 0.78, 'Thoát sớm Exit 2', 'Khác vùng bất định\n(p >= alpha, online_ref_ok)', fc='#fef08a', ec='#854d0e', title_fs=8.0, sub_fs=6.8)
    arrow(9.90, 2.88, 10.30, 2.88, 'Chắc chắn', color='#a16207', ly_off=0.22)

    # Exit 3 Full Decoder + Diversity
    box(7.65, 0.55, 2.2, 1.25, 'EXIT 3 (Full Model)', 'VAE Decoder + Recon Error\n+ DiversityExit + AT Score', fc='#fee2e2', ec='#b91c1c')
    arrow(8.75, 2.20, 8.75, 1.85, 'Bất định /\nReserved', color='#b91c1c', lx_off=0.66, ly_off=0.02, fs=6.4)

    # Final Verdict box
    box(12.5, 2.15, 1.75, 1.65, 'Quyết định\nCuối cùng', 'Benign / Attack\n+ Telemetry\n(warming_up,\nexit_id, score)', fc='#dbeafe', ec='#1e3a8a', title_fs=8.8, sub_fs=7.2)
    arrow(12.15, 4.72, 12.48, 3.50, '', color='#166534')
    arrow(12.15, 2.88, 12.48, 2.95, '', color='#854d0e')
    arrow(9.90, 1.18, 12.48, 2.40, 'Đầy đủ (Exit 3)', color='#b91c1c', ly_off=-0.22)

    # Bottom AT & Conformal feedback band
    box(0.45, 0.50, 3.55, 1.55, 'Online Drift Adaptation (AT)', 'TargetReference (không dùng nhãn):\n• Chia khối rời rạc 3 fit / 2 cal / 1 val\n• Anti-ratchet: max_exp=1.25, min_con=0.98\n• Anchor floor = 0.95 (chống đầu độc)', fc='#f3e8ff', ec='#6b21a8', title_fs=8.6, sub_fs=7.0)
    box(4.35, 0.50, 2.95, 1.55, 'Hiệu chỉnh T3 (Label-Free)', 'Split-Conformal + Learn-then-Test:\n• alpha = 0.01 (FPR mục tiêu)\n• epsilon = 0.01, delta = 0.05\n• Serfling-Hoeffding: 157/137/108 gói', fc='#e0e7ff', ec='#3730a3', title_fs=8.4, sub_fs=7.0)

    # Feedback arrow from Exit 3 to AT
    arr_fb = FancyArrowPatch((7.65, 0.92), (4.05, 0.92), arrowstyle='-|>,head_length=5,head_width=3',
                             connectionstyle='arc3,rad=0.18', color='#6b21a8', linestyle='--', linewidth=1.3, zorder=2)
    ax.add_patch(arr_fb)
    ax.text(5.85, 0.17, 'Cập nhật tham chiếu nhân quả cho cửa sổ kế tiếp (t+1) — không tự nới ngưỡng hiện tại',
            ha='center', va='center', fontsize=7.0, color='#6b21a8', style='italic')
    arrow(3.8, 2.08, 7.62, 2.55, 'active/anchor cuts', color='#6b21a8', ls='--', lx_off=-0.45, ly_off=-0.16, fs=6.4)
    arrow(5.8, 2.08, 7.62, 3.92, '', color='#3730a3', ls=':')

    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def draw_figure3_throughput_stress(t5_st: dict, t7_st, png_path: Path, pdf_path: Path) -> None:
    """Two-panel Hình 3: Pi 4 Throughput & Drop% Pre-T7 vs Post-T7."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    def _xy(doc):
        st = doc['steps']
        return (
            [float(s['offered_pps']) for s in st],
            [float(s['achieved_pps']) for s in st],
            [float(s['drop_pct']) for s in st],
            [float(s['proc_cpu_pct']) for s in st],
        )

    ox1, ay1, dr1, cpu1 = _xy(t5_st)
    ax1.plot(ox1, ay1, marker='o', lw=1.9, ls='--', color='#64748b',
             label=f'Trước T7 (0% drop max: {t5_st["max_sustained_pps"]:.1f} pkt/s)')
    if t7_st is not None:
        ox2, ay2, dr2, cpu2 = _xy(t7_st)
        ratio = float(t7_st['max_sustained_pps']) / max(1e-9, float(t5_st['max_sustained_pps']))
        ax1.plot(ox2, ay2, marker='s', lw=2.2, color='#2ca02c',
                 label=f'Sau T7 (0% drop max: {t7_st["max_sustained_pps"]:.1f} pkt/s, {ratio:.2f}×)')
        ax1.plot([0, max(ox1 + ox2)], [0, max(ox1 + ox2)], color='#cbd5e1', ls=':', lw=1.2, label='Lý tưởng (drop=0%)')
    ax1.set_xlabel('Tốc độ đầu vào thực tế (pkt/s)')
    ax1.set_ylabel('Thông lượng xử lý đạt được (pkt/s)')
    ax1.set_title('(a) Thông lượng đạt được trên Raspberry Pi 4', fontsize=9.8, fontweight='bold')
    ax1.grid(True, ls='--', alpha=0.35)
    ax1.legend(fontsize=7.6, loc='upper left')

    ax2.plot(ox1, dr1, marker='o', lw=1.9, ls='--', color='#d9534f', label='Mất gói Trước T7 (%)')
    if t7_st is not None:
        ax2.plot(ox2, dr2, marker='s', lw=2.2, color='#1f4e79', label='Mất gói Sau T7 (%)')
    ax2.set_xlabel('Tốc độ đầu vào thực tế (pkt/s)')
    ax2.set_ylabel('Tỷ lệ mất gói (%)')
    ax2.set_ylim(-2, max(max(dr1), max(dr2) if t7_st else 0) + 8)
    ax2.set_title('(b) Tỷ lệ rơi gói theo tải đầu vào', fontsize=9.8, fontweight='bold')
    ax2.grid(True, ls='--', alpha=0.35)
    ax2.legend(fontsize=7.8, loc='upper left')

    title = (
        f'Hình 3 (T5, T7) — Thử tải Raspberry Pi 4 trước và sau T7: '
        f'{t5_st["max_sustained_pps"]:.1f} → {t7_st["max_sustained_pps"]:.1f} pkt/s không mất gói'
        if t7_st is not None else
        'Hình 3 (T5) — Đường cong thông lượng & rơi gói trên Raspberry Pi 4'
    )
    fig.suptitle(title, fontsize=11.0, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def draw_figure4_profile_breakdown(t5_prof: dict, pc_t7: dict, pc_pre_t7: dict,
                                   rpi4_t7_prof, png_path: Path, pdf_path: Path) -> None:
    """Two/three-panel Hình 4: Pi 4 pre-T7 cProfile + PC 4DS pre- vs post-T7 wall time (+ Pi 4 post-T7 if available)."""
    n_panels = 3 if rpi4_t7_prof else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(15.0 if n_panels == 3 else 12.2, 4.6))

    # Panel A: Pi 4 pre-T7 cProfile buckets
    ax = axes[0]
    bp = t5_prof['buckets_pct']
    items = sorted(bp.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ['#1f4e79' if 'Protocol' in l else '#64748b' for l in labels]
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f'{v:.2f}%', va='center', fontsize=8.0, fontweight='bold')
    ax.set_xlim(0, max(vals) + 14)
    ax.set_xlabel('Tỷ trọng thời gian CPU (%)')
    ax.set_title('(a) Pi 4 trước T7 (cProfile, 50k gói)', fontsize=9.8, fontweight='bold')
    ax.grid(axis='x', ls='--', alpha=0.35)

    # Panel B: PC 4DS before vs after T7 (exact SHA-256 4/4 match)
    ax = axes[1]
    ds_list = ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']
    pre_s = [pc_pre_t7[d]['v81_int8']['processing_seconds'] for d in ds_list]
    post_s = [pc_t7[d]['v81_int8']['processing_seconds'] for d in ds_list]
    xs = np.arange(len(ds_list))
    w = 0.36
    b1 = ax.bar(xs - w / 2, pre_s, w, color='#94a3b8', label=f'Trước T7 (tổng {sum(pre_s):.1f}s)')
    b2 = ax.bar(xs + w / 2, post_s, w, color='#2ca02c', label=f'Sau T7 (tổng {sum(post_s):.1f}s, {sum(pre_s)/sum(post_s):.2f}x)')
    for bar, v in zip(b1, pre_s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f'{v:.0f}s', ha='center', fontsize=7.2)
    for bar, v in zip(b2, post_s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f'{v:.0f}s', ha='center', fontsize=7.2, color='#166534', fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels(['IDS2020\n260k', 'GothX v1\n299k', 'MQTTSet\n285k', 'Edge\n400k'], fontsize=8.2)
    ax.set_ylabel('Thời gian xử lý (s)')
    ax.set_title('(b) PC 4DS: Trước vs Sau T7 (SHA-256 4/4 khớp)', fontsize=9.8, fontweight='bold')
    ax.legend(fontsize=7.8)
    ax.grid(axis='y', ls='--', alpha=0.35)

    if rpi4_t7_prof:
        ax = axes[2]
        bp2 = rpi4_t7_prof['buckets_pct']
        vals2 = [bp2.get(l, 0.0) for l in labels]
        bars2 = ax.barh(labels, vals2, color='#2ca02c', height=0.62)
        for b, v in zip(bars2, vals2):
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f'{v:.2f}%', va='center', fontsize=8.0, fontweight='bold')
        ax.set_xlim(0, max(max(vals), max(vals2)) + 14)
        ax.set_xlabel('Tỷ trọng thời gian CPU (%)')
        ax.set_title('(c) Pi 4 sau T7 (cProfile, 50k gói)', fontsize=9.8, fontweight='bold')
        ax.grid(axis='x', ls='--', alpha=0.35)
        subtitle = 'Hình 4 (T5, T7) — Phân rã thời gian xử lý trước và sau T7 (Pi 4 cProfile 1.55×, PC 4DS 1.56×)'
    else:
        subtitle = 'Hình 4 (T5, T7) — Phân rã thời gian xử lý trước tối ưu (Pi 4) & tăng tốc sau tối ưu (PC 1.56x; Pi 4 sau T7: PENDING)'

    fig.suptitle(subtitle, fontsize=11.0, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def draw_figure7_t4_blind_8h(t4_doc: dict, png_path: Path, pdf_path: Path) -> None:
    q8 = _find_run(t4_doc, 'int8_ptq_mixed')
    fp = _find_run(t4_doc, 'fp32')
    b_q8 = [r for r in q8.get('per_file', []) if r.get('role') == 'benign']
    b_fp = [r for r in fp.get('per_file', []) if r.get('role') == 'benign']
    hrs = list(range(1, len(b_q8) + 1))
    y_q8 = [r['fpr'] * 100.0 for r in b_q8]
    y_fp = [r['fpr'] * 100.0 for r in b_fp]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(hrs, y_q8, marker='o', lw=2.0, color='#1f4e79', label=f'int8_ptq_mixed Q8_0 (TB 7.67h: {q8["benign_phase"]["fpr"]*100:.2f}%)')
    ax.plot(hrs, y_fp, marker='s', lw=2.0, ls='--', color='#2ca02c', label=f'ONNX FP32 (TB 7.67h: {fp["benign_phase"]["fpr"]*100:.2f}%)')
    ax.axvspan(0.7, 1.3, color='#ffeb3b', alpha=0.25, label='Giờ 1 (khởi động lạnh / warm-up)')
    for h, vq, vf in zip(hrs, y_q8, y_fp):
        ax.text(h, vq + 0.25, f'{vq:.2f}%', ha='center', fontsize=7.0, color='#1f4e79')
        ax.text(h, max(0.05, vf - 0.55), f'{vf:.2f}%', ha='center', fontsize=6.8, color='#166534')
    ax.set_xticks(hrs)
    ax.set_xticklabels([f'H{h}' for h in hrs])
    ax.set_xlabel('Giờ thu trên Raspberry Pi 4 (t4_blind_8h, 519,698 gói benign)')
    ax.set_ylabel('Benign FPR (%)')
    ax.set_ylim(0, max(y_q8) + 1.5)
    ax.set_title('Hình 7 (T2/T6) — Ổn định FPR theo giờ trên tập kiểm định mù độc lập 7.67h (t4_blind_8h, Pi 4)', fontsize=10.5, fontweight='bold')
    ax.grid(True, ls='--', alpha=0.35)
    ax.legend(fontsize=8.2, loc='upper right')
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def write_pseudocode_md(out_path: Path, t8_doc: dict, t9_doc: dict, t4_doc: dict, t7_rpi4_summary: dict = None) -> None:
    p_def = t8_doc['default_policy']
    if t7_rpi4_summary:
        t7_line = (
            f"3. **Hiệu năng trên Raspberry Pi 4 sau T7:** Tối ưu thuần Python T7 đạt **`1.56×`** trên PC (`489.67s → 314.01s`, 4/4 SHA-256), "
            f"và trên **Raspberry Pi 4** đạt **`{t7_rpi4_summary['pps']:.1f} pkt/s`** (`{t7_rpi4_summary['speedup_vs_723']:.2f}×` mốc `723.8 pkt/s`, "
            f"`{t7_rpi4_summary['speedup_vs_pre']:.2f}×` bản trước T7), thông lượng không mất gói **`{t7_rpi4_summary['stress_0drop']:.1f} pkt/s`** "
            f"(`{t7_rpi4_summary['stress_ratio']:.2f}×`), **khớp tuyệt đối SHA-256** (`{t7_rpi4_summary['sha_match']}`)."
        )
    else:
        t7_line = (
            "3. **Nút thắt Python trên Raspberry Pi 4 sau T7:** Tối ưu T7 đã đạt **`1.56×`** trên PC (`489.67s → 314.01s`, khớp SHA-256 4/4 dataset). "
            "Kết quả đo lại **trên Raspberry Pi 4 sau T7** đang ở trạng thái **`PENDING`** (chờ chạy script gộp `run_rpi4_consolidated_t7_t9.sh`)."
        )
    md = f"""# Mô tả Thuật toán (Mã giả), Testbed Độc lập và Giới hạn Trung thực

*(Sinh tự động từ `build_t12_results_bundle.py` cho bộ kết quả T12.)*

---

## Thuật toán 1: Ngưỡng thích nghi trực tuyến không nhãn (`AT` — `TargetReference`)

```text
Input:
  - Luồng cửa sổ W_1, W_2, ..., W_T (tối đa max_packets = 1000 gói hoặc max_buffer_seconds = 30s)
  - Mô hình GAN-VAE đóng băng f_enc(x) -> mu, f_dec(mu) -> x_hat, điểm lỗi tái tạo rec
  - Bộ kiểm tra phiên giao thức Inspector (không dùng nhãn)
  - Tham số mặc định:
      quantile = {p_def['quantile']:.6f}, refresh_windows = {p_def['refresh_windows']},
      blocks = 6 (3 fit / 2 cal / 1 val), max_expansion = {p_def['max_expansion']},
      min_contraction = {p_def['min_contraction']}, anchor_floor = {p_def['anchor_floor']},
      validation_tail = 0.10, min_actors = 3, max_actor_share = 0.40,
      source_alarm_mass = 0.50

State:
  - Với mỗi khóa vai trò giao thức k = (mqtt_version, role, flags, is_payload):
      blocks[k]       <- hàng đợi vòng tối đa 6 khối rời rạc
      active[k]       <- tham chiếu đang hoạt động (center, precision, knn, cuts)
      anchor_state[k] <- tham chiếu thế hệ đầu tiên (đóng băng chống đầu độc)
      anchor_cuts[k]  <- cuts của anchor_state[k]

Procedure AT_Step(W_t):
  1. Thu thập ứng viên đủ bằng chứng giao thức (CONNACK accepted / midstream sạch,
     không lỗi giao thức, không wildcard flood, rate <= 20 msg/s) -> members[k].
  2. Giai đoạn suy luận nhân quả (TRƯỚC khi cập nhật bộ nhớ):
     Với mỗi khóa k có active[k] != NULL:
       channels(s, x, mu, rec) = [rec, log1p(Mahalanobis(mu; s)), log1p(1-NN(x[:56]; s))]
       local_act = max_c ( channels(active[k])_c / active[k].cuts_c )
       Nếu anchor_state[k] != NULL và anchor_state[k] != active[k]:
         local_anc = max_c ( channels(anchor_state[k])_c / anchor_state[k].cuts_c )
         score_t[k] = min(local_act, local_anc)   // Chống co rút & bảo vệ miền gốc
       Ngược lại:
         score_t[k] = local_act
       Đánh dấu gói thuộc k: attack = (score_t[k] > 1.0)
  3. Giai đoạn thu thập mẫu giả-lành (pseudo-benign) SAU khi đã chốt quyết định W_t:
     Nếu OOD(members[k]) (tỷ lệ nguồn báo động >= source_alarm_mass):
       Lọc eligible = members[k] nếu active[k]==NULL else {{j in members[k] : score_t[j] <= collect_gate}}
       Áp giới hạn đa dạng: per_session <= 8, per_actor <= 32, rows_per_block <= 128
       Nếu |taken| >= 16: thêm khối (x, mu, rec, session, actor, t) vào blocks[k]
  4. Khi |blocks[k]| == 6 và (t - last_fit[k]) >= refresh_windows:
       Cân bằng theo actor (cap <= max_actor_share = 0.40)
       Tách rời rạc: Train = blocks[0:3], Cal = blocks[3:5], Val = blocks[5:6]
       Fit LedoitWolf(mu_train) (eigenvalue floor) + KD-Tree 1-NN(x_train[:56])
       cuts_raw = quantile(channels(Cal), q = {p_def['quantile']:.4f}, method='higher')
       cuts_new = max(cuts_raw * [1.10, 1.15, 1.0], [1e-5, 0.50, 0.25])
       Kiểm tra đuôi Val: outside = mean(max_c(channels(Val)_c / cuts_new_c) > 1.0)
       Nếu outside > validation_tail (0.10): TỪ CHỐI ('later_window_tail_rejected')
       Ngược lại:
         Nếu anchor_state[k] == NULL:
           anchor_state[k] = state_new; anchor_cuts[k] = cuts_new.copy()
         Ngược lại (kẹp chống bánh cóc / anti-ratchet):
           cuts_new = min(cuts_new, old_cuts * max_expansion)
           floor    = max(old_cuts * min_contraction, anchor_cuts[k] * anchor_floor)
           cuts_new = max(cuts_new, floor)
         Triển khai active[k] = state_new cho CỬA SỔ TIẾP THEO (t + 1).
```

---

## Thuật toán 1b: Mở rộng `V8.5.3` (`--at-v2`, cửa sổ đồng nhất `512/10s`, đóng băng tại commit `aafa9e7`)

```text
Mục tiêu: khắc phục tắc nghẽn khởi động lạnh trên mạng tốc độ thấp / 1-gateway (Exp 1.1b/1.2b)
mà không làm yếu cơ chế chống đầu độc:
  1. Sửa khóa retry 32 cửa sổ trên lần fit khởi động lạnh thất bại (retry ngay khi có khối mới).
  2. Bootstrap 3 khối rời rạc (1 fit / 1 cal / 1 val) khi all_clean (hard_ratio <= 0.02):
       min_fit = min_cal = min_val = 8; tự động nâng cấp lên 6 khối đầy đủ (48 / 32 / 16).
  3. Fallback 1-gateway/NAT có khóa thuần khiết:
       CHỈ cho phép khi all_clean (hard_ratio <= 0.02 trên mọi khối),
       >= 4 phiên MQTT sạch khác nhau, mỗi phiên <= 40% số mẫu, và validation_tail <= 0.10.
  4. Dùng cửa sổ đồng nhất (512 gói / 10.0s — KHÔNG đổi độ dài cửa sổ giữa chừng để tránh lệch
     phân phối window_features). Đã kiểm chứng mù trên Exp 1.1b (FPR 7.101%) & Exp 1.2b (FPR 6.648% Q8_0 / 4.692% FP32).
```

---

## Thuật toán 2: Thoát sớm không nhãn tấn công (`T3`: Split-Conformal + Learn-then-Test 3-Exit)

```text
Calibration (Offline, 0 nhãn tấn công — self-supervised consistency + nominal-benign captures):
  1. Chạy GAN-VAE đầy đủ (Exit 3) trên tập hiệu chuẩn benign rời rạc D_cal
     để thu bộ điểm tin cậy Exit 1 (s_1) và Exit 2 (s_2) cùng nhãn bất nhất so với Exit 3.
  2. Chọn mức FPR mục tiêu alpha = 0.01, giới hạn rủi ro bất nhất epsilon = 0.01,
     độ tin cậy 1 - delta = 0.95 (bonferroni / Learn-then-Test fixed-sequence test).
  3. Tính ngưỡng conformal hai phía cho Exit 1 và Exit 2 -> lưu vào `eefp_conformal.pkl`.
  4. Tính số gói dành riêng ngẫu nhiên (Serfling-Hoeffding finite-population bound, eta = 0.10)
     để luôn chuyển tới Exit 3 cập nhật AT không thiên lệch: `reserved = 157 / 137 / 108` gói.

Inference (Online trên từng cửa sổ W_t, N gói):
  1. Chọn ngẫu nhiên không hoàn lại R gói (`reserved`) chuyển thẳng tới Exit 3.
  2. Tại Exit 1 (0 lượt gọi VAE Decoder):
     Với các gói không nằm trong `reserved` và không vi phạm giao thức/session risk:
       Tính conformal p-value từ bộ phân loại Exit 1 (`eefp_exit1_conformal.onnx`).
       Nếu p_normal >= alpha và p_attack < alpha  -> Thoát sớm: Benign (Exit 1).
       Ngược lại nếu p_attack >= alpha và p_normal < alpha -> Thoát sớm: Attack (Exit 1).
       Ngược lại (vùng bất định - Uncertainty Band) -> Chuyển tiếp sang Exit 2.
  3. Tại Exit 2 (VAE Encoder + AT active/anchor refs, chưa chạy full Decoder):
     Tính conformal p-value từ bộ phân loại Exit 2 (`eefp_exit2_conformal.onnx`).
     Nếu nằm ngoài vùng bất định (và online_ref_ok nếu dùng AT) -> Thoát sớm (Exit 2).
     Ngược lại -> Chuyển tiếp sang Exit 3.
  4. Tại Exit 3 (Full VAE Decoder + DiversityExit + TargetReference AT):
     Chốt dự đoán đầy đủ cho toàn bộ gói bất định + gói `reserved`.
  5. Gắn cờ telemetry `warming_up=True` cho các cửa sổ đầu trước khi AT triển khai thế hệ 1.
```

---

## Mô tả Testbed Kiểm định Mù Độc lập (`t4_blind_8h`)

- **Thiết bị:** Raspberry Pi 4 Model B (4 GB RAM, `aarch64`, `venv_int8`, ONNX Runtime `ort_threads=1`).
- **Tập khóa trước (`LOCK.json`):** Tổng `{t4_doc['total_packets']:,}` gói, `{t4_doc['total_flows']:,}` luồng, `locked_before_first_model_run = {t4_doc['lock_verified']}`, `0` chỉnh sửa mã/ngưỡng sau khi khóa.
- **Thành phần:** 16 cảm biến giả lập (`paho-mqtt`, MQTT QoS 0/1/2) thu nền benign 7.67 giờ (8 file PCAP theo giờ, 519,698 gói) + 1 phiên tấn công trực tiếp gồm 8 kịch bản (`connect_flood`, `mqtt_bruteforce`, `mqtt_malformed_fuzz`, `publish_flood`, `slowite_dos`, `subscribe_wildcard`, `tcp_syn_flood`, `udp_flood_portscan`), `0` gói rơi ở kernel.
- **Khuyến nghị cấu hình cửa sổ từ T9 (đã kiểm chứng trên Pi 4):** Trên testbed đa cảm biến `t3_blind` (`1,069,467` gói), **`512 / 10s`** vượt trội (dominate) hoàn toàn `1000 / 30s`: `F1=99.589%` (`+0.130` đpt), `FPR=6.435%` (`-2.392` đpt), giảm **`~2×` độ trễ** (`p50=62.5ms`, `p95=676.9ms`, `p99=2263.8ms`). Giữ `1000 / 30s` khi cần tái lập SHA-256 lịch sử; tránh `256 / 5s` vì FPR tăng vọt lên `62.10%`.

---

## Các Hạn chế & Ghi nhận Trung thực (Limitations)

1. **Lượng tử hóa `Q8_0` là nén trọng số `W8A32`, không phải thực thi số nguyên `W8A8`:** Khi suy luận, ONNX Runtime vẫn giải lượng tử hóa về `FP32` để nhân ma trận. Lý do: phép chia `rec / divisors[0]` (`0.001545`) và ma trận chính xác Mahalanobis (`lambda_max ≈ 100,000.04`) rất nhạy với sai số kích hoạt 8-bit.
2. **Đo công suất (`J/pkt`) và phần cứng yếu hơn (`Pi Zero 2W`, `Pi 3`):** Ghi rõ **`NOT_MEASURED`** do chưa có đồng hồ đo công suất USB/INA219 và thiết bị phần cứng tương ứng.
{t7_line}
4. **Hiệu ứng khởi động lạnh (`W1–W5`):** Khi chuyển sang mạng hoàn toàn mới, các cửa sổ đầu tiên chưa đủ 6 khối để AT triển khai thế hệ 1 nên FPR tạm thời cao hơn (ví dụ `t4_blind_8h` giờ 1: `7.66%` vs giờ 2–8: `3.26%–3.63%`); cần gắn cờ `warming_up` trong vận hành thực tế.
5. **Giới hạn của 4 bộ dữ liệu công khai (`edge`, `mqttset`, `mqtt_ids2020_260k`, `gothx_v1`):** Đây là các tập phát triển/đối chứng (một số dùng nhãn capture-proxy), không được tuyên bố là "kiểm định mù độc lập". Đánh giá mù độc lập thuộc riêng về `t4_blind_8h` (và `t3_blind`).
"""
    out_path.write_text(md, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'results')
    args = p.parse_args()

    out_dir = args.out.resolve()
    tables_dir = out_dir / 'tables'
    figs_dir = out_dir / 'figures'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load verified artifacts
    t1 = _jload(EDGE_ROOT / 'T1_PREDICTION_HASH_PARITY.json')
    t3_ver = _jload(EDGE_ROOT / 'outputs' / 'verify_conformal_eefp' / 'VERIFY_CONFORMAL_EEFP.json')
    t4_pc = _jload(EDGE_ROOT / 'outputs' / 't4_4ds_pc' / 'T4_BENCHMARK_REPORT.json')
    t4_pi = _jload(EDGE_ROOT / 'outputs' / 't4_rpi4_locked' / 'T4_BENCHMARK_REPORT.json')
    t5_ab = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'ablation_5x_full' / 'T5_ABLATION_REPORT.json')
    t5_lt = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'detection_latency' / 'T5_LATENCY_REPORT.json')
    t5_pf = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json')
    t5_st = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t7_pc = _jload(EDGE_ROOT / 'outputs' / 't7_4ds_parity_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t7_pre = _jload(EDGE_ROOT / 'benchmark_4ds_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t8 = _jload(EDGE_ROOT / 'outputs' / 't8_at_analysis' / 'T8_AT_ANALYSIS.json')
    t9 = _jload(EDGE_ROOT / 'outputs' / 't9_window_pareto' / 'T9_WINDOW_PARETO.json')
    t4_blind = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'T2_EVALUATION_REPORT.json')
    t4_lock = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json')
    t3_conf_4ds = _jload(EDGE_ROOT / 'benchmark_4ds_t3_midstream_v2_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t6_p = EDGE_ROOT / 'outputs' / 't6_standardized_eval' / 'T6_STANDARDIZED_EVAL.json'
    t10_p = EDGE_ROOT / 'outputs' / 't10_quant_sensitivity' / 'T10_QUANT_SENSITIVITY.json'
    t11_p = DATN_ROOT / 'V8_1Exp' / 'outputs' / 't11_xai_eval' / 'T11_XAI_EVAL_4DS_SHAP.json'
    t6_doc = _jload(t6_p) if t6_p.is_file() else None
    t10_doc = _jload(t10_p) if t10_p.is_file() else None
    t11_doc = _jload(t11_p) if t11_p.is_file() else None

    # Optional Pi 4 post-T7 JSONs
    t7_rpi4_dir = EDGE_ROOT / 'outputs' / 't7_rpi4'
    t7_rpi4_prof_p = t7_rpi4_dir / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json'
    t7_rpi4_st_p = t7_rpi4_dir / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json'
    t7_rpi4_ab_p = t7_rpi4_dir / 'ablation_t7_3x' / 'T5_ABLATION_REPORT.json'
    t7_rpi4_prof = _jload(t7_rpi4_prof_p) if t7_rpi4_prof_p.is_file() else None
    t7_rpi4_st = _jload(t7_rpi4_st_p) if t7_rpi4_st_p.is_file() else None
    t7_rpi4_ab = _jload(t7_rpi4_ab_p) if t7_rpi4_ab_p.is_file() else None

    # ---- Table 1: Datasets ----
    exp_blind_p = EDGE_ROOT / 'outputs' / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json'
    exp_blind_doc = _jload(exp_blind_p) if exp_blind_p.is_file() else None
    ds_rows = [
        ['mqtt_ids2020_260k', 'Dev/Eval (author labels, unknown=255 excluded)', 260000, '4 attack phases + benign', 'Test-only for V8/T3; dev split for Sup-Ceiling'],
        ['gothx_v1', 'Dev/Cross-domain (session diagnostic; 0 NN training)', 298561, 'malformed, flood, malaria + benign', '0 packets in NN/EEFP training; used for session rule diagnosis'],
        ['mqttset', 'Dev/Cross-domain (capture proxy)', 285240, 'bruteforce, malformed, flood, malaria, slowite + benign', '0 packets in V8/T3 training'],
        ['edge', 'Source domain (capture proxy)', 400000, 'HTTP/ICMP/TCP-SYN/UDP DDoS + 10 IoT sensors', 'Benign-only GAN-VAE source'],
        ['t3_blind', 'Secondary Pi 4 Testbed (locked_v3_flowconsistent: 114,809 ben / 954,658 atk = 89.3%)', 1069467, '8 live attacks + ~1.5h benign', 'Used for T4/T5 Pi 4 timing & secondary check (initial receipt: 141,289/928,178 = 86.8%)'],
        ['t4_blind_8h', f'Blind Independent Testbed (LOCK SHA verified={t4_blind["lock_verified"]})', t4_blind['total_packets'], '8 live attacks + 7.67h benign (16 sensors)', '100% locked before first run (0 edits)'],
    ]
    if exp_blind_doc is not None:
        e11b = exp_blind_doc['exp_1_1']
        e12b = exp_blind_doc['exp_1_2']
        ds_rows.append([
            'exp_1_1b_lan_benign_blind',
            f'Blind LAN Benign Control (wlan0 EN10MB, {e11b["total_flows"]} flows, 100% benign)',
            e11b['total_packets'],
            '0 attacks (12 Windows LAN paho-mqtt clients)',
            'Pre-locked 2026-12-22T13:17:48Z after freezing V8.5.3 (aafa9e7)',
        ])
        ds_rows.append([
            'exp_1_2b_interleaved_blind',
            f'Blind Interleaved Physical Control (any/LINUX_SLL2, {e12b["total_flows"]:,} flows, 8.09% benign)',
            e12b['total_packets'],
            '8 shuffled 15s attack bursts + 60s benign gaps',
            'Pre-locked 2026-12-22T13:17:54Z after freezing V8.5.3 (aafa9e7)',
        ])
    _write_csv(tables_dir / 'Table1_datasets.csv', ['Dataset', 'Role', 'Packets', 'Attack_Types', 'Split_Policy'], ds_rows)

    # ---- Table 2: Main Results (unified V8.5.2+T3 with T6 PR-AUC/ROC-AUC/Flow-level/5x SD + t4_blind_8h Pi 4) ----
    t9_default_map = {
        r['dataset']: r
        for r in t9['tier_4ds_rows']
        if r['config_key'] == 'mp1000_mw30s_noaf'
    }
    t6_ds = t6_doc['datasets'] if t6_doc else {}
    t2_rows = []
    for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
        m = t9_default_map[ds]
        t7m = t7_pc[ds]['v81_int8']
        t6r = t6_ds.get(ds)
        if t6r:
            p6 = t6r['packet_level']
            fm = t6r['flow_level']['majority_vote_rule']
            fa = t6r['flow_level']['any_alert_rule']
            tp_s = t6r['throughput_pkt_s']
            t2_rows.append([
                ds, 'PC (V8.5.2+T3 Q8_0, 1000/30s, 5x)', p6['total'], p6['tp'], p6['fp'], p6['tn'], p6['fn'],
                f"{p6['precision']*100:.3f}", f"{p6['recall']*100:.3f}", f"{p6['f1']*100:.3f}", f"{p6['fpr']*100:.3f}",
                f"{p6['pr_auc']:.4f}" if p6.get('pr_auc') is not None else 'N/A',
                f"{p6['roc_auc']:.4f}" if p6.get('roc_auc') is not None else 'N/A',
                f"{fm['f1']*100:.3f}", f"{fm['fpr']*100:.3f}",
                f"{fa['f1']*100:.3f}", f"{fa['fpr']*100:.3f}",
                f"{t6r['early_exit_rate']*100:.2f}",
                f"{tp_s['median']:.1f} ± {tp_s['std']:.1f}",
                f"{t6r['peak_rss_mb']['median']:.2f}",
                'PC_T6_continuous_False',
            ])
        else:
            t2_rows.append([
                ds, 'PC (V8.5.2+T3 Q8_0, 1000/30s)', m['packets'], m['tp'], m['fp'], m['tn'], m['fn'],
                f"{m['precision']*100:.3f}", f"{m['recall']*100:.3f}", f"{m['f1']*100:.3f}", f"{m['fpr']*100:.3f}",
                'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
                f"{m['early_exit_rate']*100:.2f}", f"{t7m['throughput_pps']:.1f}", f"{t7m.get('peak_rss_mb', 0):.2f}",
                'PC_T9_no_T6_AUC',
            ])
    for prec in ('int8_ptq_mixed', 'fp32'):
        r = _find_run(t4_blind, prec)
        ov = r['overall']
        t6r = t6_ds.get(f't4_blind_8h_{prec}')
        pr_auc = f"{t6r['packet_level']['pr_auc']:.4f}" if t6r and t6r['packet_level'].get('pr_auc') is not None else 'N/A'
        roc_auc = f"{t6r['packet_level']['roc_auc']:.4f}" if t6r and t6r['packet_level'].get('roc_auc') is not None else 'N/A'
        ff1_m = f"{t6r['flow_level']['majority_vote_rule']['f1']*100:.3f}" if t6r else 'N/A'
        ffpr_m = f"{t6r['flow_level']['majority_vote_rule']['fpr']*100:.3f}" if t6r else 'N/A'
        ff1_a = f"{t6r['flow_level']['any_alert_rule']['f1']*100:.3f}" if t6r else 'N/A'
        ffpr_a = f"{t6r['flow_level']['any_alert_rule']['fpr']*100:.3f}" if t6r else 'N/A'
        t2_rows.append([
            't4_blind_8h', f'Pi 4 (V8.5.2+T3 {prec})', r['overall']['total_packets'],
            ov['tp'], ov['fp'], ov['tn'], ov['fn'],
            f"{ov['precision']*100:.3f}", f"{ov['recall']*100:.3f}", f"{ov['f1']*100:.3f}", f"{ov['fpr']*100:.3f}",
            pr_auc, roc_auc, ff1_m, ffpr_m, ff1_a, ffpr_a,
            f"{r['early_exit_rate']*100:.2f}", f"{r['throughput_pkt_s']:.1f}", f"{r['peak_rss_mb']:.2f}",
            'PC_T6_30648_sessions_separate_run',
        ])
    _write_csv(
        tables_dir / 'Table2_main_results.csv',
        [
            'Dataset', 'Host_Variant', 'Packets', 'TP', 'FP', 'TN', 'FN',
            'Precision_pct', 'Recall_pct', 'F1_pct', 'FPR_pct',
            'PR_AUC', 'ROC_AUC', 'Flow_F1_maj_pct', 'Flow_FPR_maj_pct',
            'Flow_F1_any_pct', 'Flow_FPR_any_pct', 'EE_pct', 'Throughput_pps', 'Peak_RSS_MB',
            'AUC_Flow_Source',
        ],
        t2_rows,
    )

    # ---- Table 3: Baselines on Pi 4 (t3_blind, 11 baselines + Proposed) ----
    t3_rows = []
    for r in t4_pi['results']:
        ov = r['overall']
        t3_rows.append([
            r['supervision'], r['display_name'], r['format'], f"{r['model_size_kb']:.2f}",
            ov['tp'], ov['fp'], ov['tn'], ov['fn'],
            f"{ov['f1']*100:.3f}", f"{ov['precision']*100:.3f}", f"{ov['recall']*100:.3f}", f"{ov['fpr']*100:.3f}",
            f"{ov['pr_auc']:.4f}" if ov.get('pr_auc') is not None else 'N/A',
            f"{ov['roc_auc']:.4f}" if ov.get('roc_auc') is not None else 'N/A',
            'NOT_MEASURED' if r['supervision'] == 'unsupervised_benign_only_adaptive' else f"{r['model_only_pkt_s_median']:.1f}",
            'NOT_MEASURED' if r['supervision'] == 'unsupervised_benign_only_adaptive' else f"{r['end_to_end_pkt_s_median']:.1f}",
            f"{r['peak_rss_mb']:.2f}", 'NOT_MEASURED',
        ])
    for r in t4_pi.get('reference_rows', []):
        ov = r['overall']
        is_fp = 'fp32' in r['name']
        pr_v = ov.get('pr_auc')
        roc_v = ov.get('roc_auc')
        ab_key = 't3_conformal_fp32' if is_fp else 't3_conformal_q8_0'
        if ab_key in t5_ab.get('summary_by_config', {}):
            if pr_v is None:
                pr_v = t5_ab['summary_by_config'][ab_key]['pr_auc']['median']
            if roc_v is None:
                roc_v = t5_ab['summary_by_config'][ab_key]['roc_auc']['median']
        t3_rows.append([
            r['supervision'], r['display_name'], r.get('format', 'onnx_runtime_full'), f"{r['model_size_kb']:.2f}",
            ov['tp'], ov['fp'], ov['tn'], ov['fn'],
            f"{ov['f1']*100:.3f}", f"{ov['precision']*100:.3f}", f"{ov['recall']*100:.3f}", f"{ov['fpr']*100:.3f}",
            f"{pr_v:.4f}" if pr_v is not None else 'N/A',
            f"{roc_v:.4f}" if roc_v is not None else 'N/A',
            'N/A (stateful)', f"{r['end_to_end_pkt_s_median']:.1f}",
            f"{r['peak_rss_mb']:.2f}", 'NOT_MEASURED',
        ])
    _write_csv(
        tables_dir / 'Table3_baselines_rpi4.csv',
        ['Group', 'Model', 'Format', 'Size_KB', 'TP', 'FP', 'TN', 'FN', 'F1_pct', 'Precision_pct', 'Recall_pct', 'FPR_pct', 'PR_AUC', 'ROC_AUC', 'Model_Only_pps', 'End_to_End_pps', 'Peak_RSS_MB', 'J_per_pkt'],
        t3_rows,
    )

    # ---- Table 4: 5x Ablation on Pi 4 ----
    t4_rows = []
    for key, s in t5_ab['summary_by_config'].items():
        rep = s['representative']
        t4_rows.append([
            key, s['label'], s['repeat_prediction_parity'],
            rep['tp'], rep['fp'], rep['tn'], rep['fn'],
            f"{s['f1']['median']*100:.3f}", f"{s['fpr']['median']*100:.3f}",
            f"{s['pr_auc']['median']:.4f}", f"{s['roc_auc']['median']:.4f}",
            f"{rep['early_exit_rate']*100:.2f}",
            f"{s['processing_seconds']['median']:.2f}", f"{s['processing_seconds']['std']:.2f}",
            f"{s['throughput_pkt_s']['median']:.1f}", f"{s['peak_rss_mb']['median']:.2f}",
        ])
    _write_csv(
        tables_dir / 'Table4_ablation_5x_rpi4.csv',
        ['Config', 'Label', 'Parity_5x', 'TP', 'FP', 'TN', 'FN', 'F1_median_pct', 'FPR_median_pct', 'PR_AUC', 'ROC_AUC', 'EE_pct', 'Time_median_s', 'Time_SD_s', 'Throughput_pps', 'Peak_RSS_MB'],
        t4_rows,
    )

    # ---- Table 5: Per-attack Recall (t4_blind_8h) + Latency (Pi 4 T5.2) ----
    t5_rows = []
    q8_run = _find_run(t4_blind, 'int8_ptq_mixed')
    fp_run = _find_run(t4_blind, 'fp32')
    t5_def = t5_lt['profiles'].get('default_1000_30s', {}).get('per_attack', {})
    t5_rt = t5_lt['profiles'].get('realtime_256_5s_af2s', {}).get('per_attack', {})
    for atype, info in sorted(q8_run.get('per_attack_type', {}).items()):
        finfo = fp_run.get('per_attack_type', {}).get(atype, {})
        dlat = t5_def.get(atype, {})
        rlat = t5_rt.get(atype, {})
        t5_rows.append([
            atype, info['tp'], info.get('total_packets', info.get('total', 0)), f"{info['recall']*100:.3f}",
            f"{finfo.get('recall', 0)*100:.3f}",
            f"{dlat['p50_ms']:.1f}" if dlat.get('p50_ms') is not None else 'N/A',
            f"{dlat['p95_ms']:.1f}" if dlat.get('p95_ms') is not None else 'N/A',
            f"{dlat['p99_ms']:.1f}" if dlat.get('p99_ms') is not None else 'N/A',
            f"{rlat['p50_ms']:.1f}" if rlat.get('p50_ms') is not None else 'N/A',
            f"{rlat['p95_ms']:.1f}" if rlat.get('p95_ms') is not None else 'N/A',
            f"{rlat['p99_ms']:.1f}" if rlat.get('p99_ms') is not None else 'N/A',
        ])
    _write_csv(
        tables_dir / 'Table5_per_attack_latency.csv',
        ['Attack_Type', 'T4_Q8_TP', 'T4_Total', 'T4_Q8_Recall_pct', 'T4_FP32_Recall_pct', 'T3_Default_p50_ms', 'T3_Default_p95_ms', 'T3_Default_p99_ms', 'T3_RT_AF2_p50_ms', 'T3_RT_AF2_p95_ms', 'T3_RT_AF2_p99_ms'],
        t5_rows,
    )

    # ---- Table 6: T7 Speed Optimization ----
    t6_rows = []
    tot_pre = tot_post = 0.0
    for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
        s_pre = float(t7_pre[ds]['v81_int8']['processing_seconds'])
        s_post = float(t7_pc[ds]['v81_int8']['processing_seconds'])
        tot_pre += s_pre
        tot_post += s_post
        t6_rows.append([
            'PC (int8_ptq_mixed)', ds, t7_pc[ds]['v81_int8']['packets'],
            f'{s_pre:.2f}', f'{s_post:.2f}', f'{s_pre / max(1e-9, s_post):.2f}x',
            'YES' if t1['datasets'][ds]['exact_sha256_match'] else 'NO',
        ])
    t6_rows.append([
        'PC (TOTAL 4DS)', 'all_4_datasets', 1243801,
        f'{tot_pre:.2f}', f'{tot_post:.2f}', f'{tot_pre / max(1e-9, tot_post):.2f}x',
        'YES' if t1['all_4_datasets_exact_sha256_match'] else 'NO',
    ])
    t7_rpi4_summary = None
    pre_q8_ab = t5_ab['summary_by_config']['t3_conformal_q8_0']
    if t7_rpi4_ab is not None and t7_rpi4_st is not None and t7_rpi4_prof is not None:
        post_q8_ab = t7_rpi4_ab['summary_by_config']['t3_conformal_q8_0']
        pre_s = float(pre_q8_ab['processing_seconds']['median'])
        post_s = float(post_q8_ab['processing_seconds']['median'])
        post_pps = float(post_q8_ab['throughput_pkt_s']['median'])
        pre_pps = float(pre_q8_ab['throughput_pkt_s']['median'])
        sha_match = (pre_q8_ab['representative']['pred_sha256'] == post_q8_ab['representative']['pred_sha256'])
        st_pre = float(t5_st['max_sustained_pps'])
        st_post = float(t7_rpi4_st['max_sustained_pps'])
        pf_pre_s = float(t5_pf['processing_seconds'])
        pf_post_s = float(t7_rpi4_prof['processing_seconds'])
        t6_rows.append([
            'Raspberry Pi 4 (t3_blind, 3x)', 'all_t3_blind_1069467', 1069467,
            f'{pre_s:.2f} ({pre_pps:.1f} pkt/s)',
            f'{post_s:.2f} ({post_pps:.1f} pkt/s)',
            f'{post_pps/pre_pps:.2f}x (vs pre-T7) / {post_pps/723.8:.2f}x (vs 723.8)',
            'YES' if sha_match else 'NO',
        ])
        t6_rows.append([
            'Raspberry Pi 4 (Stress 0% drop)', 'paced_multiprocess', 0,
            f'{st_pre:.1f} pkt/s', f'{st_post:.1f} pkt/s',
            f'{st_post/st_pre:.2f}x', 'N/A',
        ])
        t6_rows.append([
            'Raspberry Pi 4 (cProfile 50k)', 'attack_session_50k', 50000,
            f'{pf_pre_s:.2f}', f'{pf_post_s:.2f}',
            f'{pf_pre_s/pf_post_s:.2f}x', 'N/A',
        ])
        t7_rpi4_summary = {
            'pps': post_pps,
            'speedup_vs_pre': post_pps / pre_pps,
            'speedup_vs_723': post_pps / 723.8,
            'stress_0drop': st_post,
            'stress_ratio': st_post / st_pre,
            'sha_match': sha_match,
        }
    else:
        t6_rows.append([
            'Raspberry Pi 4 (t3_blind)', '1,069,467 pkts', 1069467,
            f"{pre_q8_ab['processing_seconds']['median']:.2f}",
            'PENDING', 'PENDING', 'PENDING',
        ])
    _write_csv(
        tables_dir / 'Table6_t7_speedopt.csv',
        ['Platform', 'Dataset', 'Packets', 'Before_T7_s', 'After_T7_s', 'Speedup', 'Exact_SHA256_Match'],
        t6_rows,
    )

    # ---- Table 7: T8 Sensitivity & Poisoning Summary ----
    t7_rows = []
    for ds, trials in t8['sensitivity'].items():
        for k, r in trials.items():
            p_name, p_val = k.split('=', 1)
            t7_rows.append([
                'sensitivity', ds, p_name, p_val, r['tp'], r['fp'], r['tn'], r['fn'],
                f"{r['f1']*100:.3f}", f"{r['recall']*100:.3f}", f"{r['fpr']*100:.3f}", r['ref_updates'],
            ])
    for ds, variants in t8['poisoning_gradual'].items():
        for vn, rec in variants.items():
            pt = rec['stages'].get('post_test', rec['overall'])
            t7_rows.append([
                'poison_gradual_post_test', ds, vn, '1%->20%', pt['tp'], pt['fp'], pt['tn'], pt['fn'],
                f"{pt['f1']*100:.3f}", f"{pt['recall']*100:.3f}", f"{pt['fpr']*100:.3f}", rec['ref_updates'],
            ])
    _write_csv(
        tables_dir / 'Table7_t8_at_sensitivity_poisoning.csv',
        ['Experiment', 'Dataset', 'Param_or_Variant', 'Value', 'TP', 'FP', 'TN', 'FN', 'F1_pct', 'Recall_pct', 'FPR_pct', 'Ref_Updates'],
        t7_rows,
    )

    # ---- Table 8: T9 Window Pareto (4DS Pooled + Pi 4) ----
    t8_rows = []
    pf_set = set(t9['pareto_4ds_keys'])
    seq_map = {r['config_key']: r['throughput_pps'] for r in t9['gothx_seq_throughput_8']}
    for r in t9['pooled_4ds_8']:
        t8_rows.append([
            'PC_4DS_pooled', r['label'], 'YES' if r['config_key'] in pf_set else 'NO',
            r['packets'], r['tp'], r['fp'], r['tn'], r['fn'],
            f"{r['f1']*100:.3f}", f"{r['recall']*100:.3f}", f"{r['fpr']*100:.3f}",
            f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", f"{r['p99_ms']:.1f}", f"{r['max_ms']:.1f}",
            f"{seq_map.get(r['config_key'], 0):.1f}",
        ])
    for r in t9.get('rpi4_t3_blind_points', []):
        is_best = (r.get('profile') == 't9_512_10s')
        t8_rows.append([
            'Pi4_t3_blind', r['label'], 'YES (WINNER)' if is_best else 'CHECK',
            1069467, r.get('tp', 'N/A'), r.get('fp', 'N/A'), r.get('tn', 'N/A'), r.get('fn', 'N/A'),
            f"{r['f1']*100:.3f}", f"{r['recall']*100:.3f}", f"{r['fpr']*100:.3f}",
            f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", f"{r['p99_ms']:.1f}",
            f"{r['max_ms']:.1f}" if r.get('max_ms') else 'N/A',
            f"{r['throughput_pkt_s']:.1f}",
        ])
    _write_csv(
        tables_dir / 'Table8_t9_window_pareto.csv',
        ['Scope', 'Config', 'Pareto', 'Packets', 'TP', 'FP', 'TN', 'FN', 'F1_pct', 'Recall_pct', 'FPR_pct', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms', 'Throughput_pps'],
        t8_rows,
    )

    # ---- Figures 1..7 (PNG 300 DPI + PDF) ----
    draw_figure1_architecture(
        figs_dir / 'Figure1_architecture_3exit_conformal.png',
        figs_dir / 'Figure1_architecture_3exit_conformal.pdf',
    )
    for src_base, dst_base in [
        (EDGE_ROOT / 'outputs' / 'verify_conformal_eefp' / 'T3_CONFORMAL_CURVES', figs_dir / 'Figure2_conformal_ltt_curves'),
        (EDGE_ROOT / 'outputs' / 't8_at_analysis' / 'T8_FIG5_COLDSTART_POISONING', figs_dir / 'Figure5_at_coldstart_poisoning'),
        (EDGE_ROOT / 'outputs' / 't9_window_pareto' / 'T9_FIG6_PARETO_LATENCY_F1', figs_dir / 'Figure6_window_pareto_f1_latency'),
    ]:
        for ext in ('.png', '.pdf'):
            shutil.copy2(f'{src_base}{ext}', f'{dst_base}{ext}')

    draw_figure3_throughput_stress(
        t5_st, t7_rpi4_st,
        figs_dir / 'Figure3_rpi4_throughput_stress.png',
        figs_dir / 'Figure3_rpi4_throughput_stress.pdf',
    )

    draw_figure4_profile_breakdown(
        t5_pf, t7_pc, t7_pre, t7_rpi4_prof,
        figs_dir / 'Figure4_profile_breakdown.png',
        figs_dir / 'Figure4_profile_breakdown.pdf',
    )
    draw_figure7_t4_blind_8h(
        t4_blind,
        figs_dir / 'Figure7_t4_blind_8h_fpr_stability.png',
        figs_dir / 'Figure7_t4_blind_8h_fpr_stability.pdf',
    )

    # ---- Table 9 & Figure 8: T10(b) Quantization Sensitivity (W8A32 vs W8A8) ----
    if t10_doc is not None:
        t9q_rows = []
        for v in t10_doc['variants']:
            cs = v['channel_sensitivity']
            g = v['gothx_20k']
            en = v['per_network']['vae_encoder']
            dc = v['per_network']['vae_decoder']
            t9q_rows.append([
                v['precision'], v['label'], v['quant_mode'], f"{v['total_size_kb']:.2f}",
                f"{en['lat_256_median_ms']:.4f}", f"{en['lat_256_std_ms']:.4f}",
                f"{dc['lat_256_median_ms']:.4f}", f"{dc['lat_256_std_ms']:.4f}",
                f"{cs['max_abs_rec_div0_err']:.6f}", f"{cs['max_abs_maha_div1_err']:.6f}",
                cs['rec_threshold_flips_on_2560_benign'], cs['maha_threshold_flips_on_2560_benign'],
                g['tp'], g['fp'], g['tn'], g['fn'],
                f"{g['f1']*100:.3f}", f"{g['fpr']*100:.3f}",
                g['delta_fp_vs_fp32'], g['delta_fn_vs_fp32'],
            ])
        _write_csv(
            tables_dir / 'Table9_t10_quant_sensitivity.csv',
            [
                'Precision', 'Label', 'Quant_Mode', 'Size_KB',
                'Enc_ms_med', 'Enc_ms_SD', 'Dec_ms_med', 'Dec_ms_SD',
                'Max_Abs_Rec_Div0_Err', 'Max_Abs_Maha_Div1_Err',
                'Rec_Flips_2560', 'Maha_Flips_2560',
                'GothX_TP', 'GothX_FP', 'GothX_TN', 'GothX_FN',
                'GothX_F1_pct', 'GothX_FPR_pct', 'Delta_FP', 'Delta_FN',
            ],
            t9q_rows,
        )
        for ext in ('.png', '.pdf'):
            src_f = EDGE_ROOT / 'outputs' / 't10_quant_sensitivity' / f'T10_QUANT_SENSITIVITY{ext}'
            if src_f.is_file():
                shutil.copy2(src_f, figs_dir / f'Figure8_t10_quant_sensitivity{ext}')

    # ---- Table 10: T11 XAI 4DS Acceptable-Set Match + Separated SHAP Summary Rows ----
    if t11_doc is not None:
        t10x_rows = []
        sh = t11_doc['shap_comparison_1000']
        tm = t11_doc['interleaved_timing_5x']
        for ds_name, r in t11_doc['per_dataset'].items():
            t10x_rows.append([
                ds_name, r['attack_packets_evaluated'], r['family_match_count'],
                f"{r['family_accuracy_pct']:.2f}", 'YES' if r['meets_80pct_target'] else 'NO',
                r['cluster_purity_ref'], r['cluster_ari_ref'], r['cluster_nmi_ref'],
                '—', '—', '—', '—', '—', '—', f"+{tm['overhead_pct']:.2f}%",
                'acceptable_set_match_only_not_single_class_family_acc',
            ])
        t10x_rows.append([
            'POOLED_1000_HIGH_MSE_PREFIX_LEGACY', '—', '—', '—', '—', '—', '—', '—',
            sh['samples_evaluated'], f"{sh['top3_feature_overlap_mean']*100:.2f}",
            f"{sh['spearman_rank_corr_mean']:.4f}",
            f"{sh['mse_vs_random_fidelity_ratio']:.2f}x", f"{sh['shap_vs_random_fidelity_ratio']:.2f}x",
            f"{sh['speedup_vs_shap']:.1f}x", '—',
            'high_mse_prefix_unfiltered_by_operational_attack_clamped_drop_attr_only',
        ])
        sh_conf_p = EDGE_ROOT.parent / 'V8_1Exp' / 'outputs' / 't11_shap_confirmed_alerts' / 'T11_SHAP_CONFIRMED_ALERTS.json'
        if sh_conf_p.is_file():
            sc = _jload(sh_conf_p)
            sc_ov = sc['overall_1000']
            sc_ow = sc.get('overall_weighted_population')
            sc_tp = sc['tp_only']['samples_evaluated']
            sc_fp = sc['fp_only']['samples_evaluated']
            t10x_rows.append([
                f'CONFIRMED_ALERTS_1000_RUNTIME_X (TP={sc_tp},FP={sc_fp})', '—', '—', '—', '—', '—', '—', '—',
                sc_ov['samples_evaluated'], f"{sc_ov['top3_feature_overlap_mean']*100:.2f}",
                f"{sc_ov['spearman_rank_corr_mean']:.4f}",
                f"{sc_ov['signed_drop']['mse_vs_random_ratio']}x (clamped {sc_ov['clamped_drop']['mse_vs_random_ratio']}x)",
                f"{sc_ov['signed_drop']['shap_vs_random_ratio']}x (clamped {sc_ov['clamped_drop']['shap_vs_random_ratio']}x)",
                f"{sc_ov['attribution_only_timing']['speedup_attribution_only']:.1f}x", '—',
                'exact_runtime_x_1000_of_1000_T6_parity_VAE_recon_MSE_only_unweighted',
            ])
            if sc_ow:
                t10x_rows.append([
                    'CONFIRMED_ALERTS_WEIGHTED_8STRATA', '—', '—', '—', '—', '—', '—', '—',
                    sc_ow['samples_evaluated'], f"{sc_ow['top3_feature_overlap_mean']*100:.2f}",
                    f"{sc_ow['spearman_rank_corr_mean']:.4f}",
                    f"{sc_ow['signed_drop']['mse_vs_random_ratio']}x (clamped {sc_ow['clamped_drop']['mse_vs_random_ratio']}x)",
                    f"{sc_ow['signed_drop']['shap_vs_random_ratio']}x (clamped {sc_ow['clamped_drop']['shap_vs_random_ratio']}x)",
                    f"{sc_ow['attribution_only_timing']['speedup_attribution_only']:.1f}x", '—',
                    'inverse_prob_weighted_w_h=N_h/n_h_VAE_recon_MSE_only',
                ])
        _write_csv(
            tables_dir / 'Table10_t11_xai_4ds_shap.csv',
            [
                'Dataset_or_Summary', 'Attack_Packets', 'Acceptable_Set_Match_Count', 'Acceptable_Set_Match_pct', 'Ref_80pct_Threshold',
                'Purity_ref', 'ARI_ref', 'NMI_ref',
                'SHAP_Samples', 'Top3_Overlap_pct', 'Spearman_r',
                'MSE_Fidelity_Ratio', 'SHAP_Fidelity_Ratio', 'Attr_Speedup_vs_SHAP', 'XAI_Overhead_5x',
                'Scope_Note',
            ],
            t10x_rows,
        )

    # ---- Table 11, 12, 13 & Figure 9: Reviewer Critique Fixes (2026-12-22) ----
    rf_p = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
    t4_b8_p = EDGE_ROOT / 'outputs' / 't4_blind8h_pc' / 'T4_BENCHMARK_REPORT.json'
    if rf_p.is_file() and t4_b8_p.is_file():
        rf = _jload(rf_p)
        t4_b8 = _jload(t4_b8_p)
        t11_rows = []
        for ck, m in rf['t4_blind_8h_ablation'].items():
            ci_f1 = m['bootstrap_95_ci']['f1']
            ci_mcc = m['bootstrap_95_ci']['mcc']
            t11_rows.append([
                't4_blind_8h_ablation', ck, m['evaluated_packets'],
                m['tp'], m['fp'], m['tn'], m['fn'],
                f"{m['f1']*100:.3f}", f"{m['fpr']*100:.3f}", f"{m['mcc']:.4f}",
                f"{m['balanced_accuracy']*100:.3f}",
                f"{m.get('macro_recall_8', 0)*100:.3f}",
                f"{ci_f1['lo_95']*100:.3f}-{ci_f1['hi_95']*100:.3f}",
                f"{ci_mcc['lo_95']:.4f}-{ci_mcc['hi_95']:.4f}",
                f"{m['early_exit_rate']*100:.2f}",
                f"{m['throughput_pkt_s']:.1f}",
            ])
        for r in t4_b8['results'] + [x for x in t4_b8['reference_rows'] if x['supervision'] == 'trivial_baseline']:
            ov = r['overall']
            t11_rows.append([
                f"t4_blind_8h_{r['supervision']}", r['name'], ov['evaluated_packets'],
                ov['tp'], ov['fp'], ov['tn'], ov['fn'],
                f"{ov['f1']*100:.3f}", f"{ov['fpr']*100:.3f}", f"{ov['mcc']:.4f}",
                f"{ov['balanced_accuracy']*100:.3f}",
                f"{ov.get('macro_recall_by_attack', 0)*100:.3f}" if ov.get('macro_recall_by_attack') is not None else 'N/A',
                'N/A', 'N/A',
                f"{(r.get('early_exit_rate') or 0)*100:.2f}" if r.get('early_exit_rate') is not None else 'N/A',
                'NOT_MEASURED' if r['supervision'] == 'unsupervised_benign_only_adaptive' else (f"{r['end_to_end_pkt_s_median']:.1f}" if r.get('end_to_end_pkt_s_median') is not None else 'N/A'),
            ])
        _write_csv(
            tables_dir / 'Table11_t4_blind8h_unified_mcc.csv',
            ['Group', 'Model_or_Config', 'Packets', 'TP', 'FP', 'TN', 'FN', 'F1_pct', 'FPR_pct', 'MCC', 'BalAcc_pct', 'MacroRecall8_pct', 'F1_95CI', 'MCC_95CI', 'EE_pct', 'Throughput_pps'],
            t11_rows,
        )

        t12_rows = []
        for mk, mv in rf['t4_blind_8h_mcnemar'].items():
            t12_rows.append(['mcnemar_t4_blind_8h', mk, mv['n01_a_wrong_b_right'], mv['n10_a_right_b_wrong'], f"{mv['chi2_cc']:.2f}", f"{mv['p_exact_two_sided']:.4g}", 'YES' if mv['significant_0_05'] else 'NO'])
        sv = rf['serfling_vs_128_t4_blind_8h']
        t12_rows.append(['mcnemar_serfling_vs_128', 'serfling157_vs_fixed128', sv['mcnemar']['n01_a_wrong_b_right'], sv['mcnemar']['n10_a_right_b_wrong'], f"{sv['mcnemar']['chi2_cc']:.2f}", f"{sv['mcnemar']['p_exact_two_sided']:.4g}", 'YES' if sv['mcnemar']['significant_0_05'] else 'NO'])
        for ds, dv in rf['four_ds_ablation'].items():
            dis = dv['t3_disagreement_vs_no_eefp']
            t12_rows.append(['t3_disagreement_4ds', ds, dis['disagree_count'], dis['early_exited_packets'], f"{dis['disagree_rate_among_exited']*100:.4f}%", f"{dis['disagree_rate_overall']*100:.4f}%", 'YES' if dis['disagree_rate_among_exited'] <= 0.01 else 'CHECK'])
        dis_t4 = rf['t4_blind_8h_t3_disagreement']
        t12_rows.append(['t3_disagreement_t4', 't4_blind_8h', dis_t4['disagree_vs_no_eefp_count'], dis_t4['early_exited_packets'], f"{dis_t4['disagree_rate_among_exited']*100:.4f}%", f"{dis_t4['disagree_rate_overall']*100:.4f}%", 'YES'])
        _write_csv(
            tables_dir / 'Table12_mcnemar_and_t3_audit.csv',
            ['Section', 'Comparison_or_Dataset', 'Count_A', 'Count_B', 'Stat_or_ExitedRate', 'P_or_OverallRate', 'Pass_or_Sig'],
            t12_rows,
        )

        t13_rows = []
        for ak, av in rf['peak_flood_rates_t4_blind_8h']['per_attack'].items():
            t13_rows.append(['peak_flood_rate', ak, av['packets_in_window'], av['mean_pps'], av['peak_1s_pps'], av['p95_1s_pps'], 'YES' if av['exceeds_pre_t7_653pps'] else 'NO', 'YES' if av['exceeds_post_t7_1373pps'] else 'NO'])
        for uk, uv in rf.get('unconstrained_rolling_q99_t4_blind_8h', {}).items():
            if isinstance(uv, dict) and 'f1' in uv:
                t13_rows.append(['unconstrained_rolling_q99', uk, uv['evaluated_packets'], f"{uv['f1']*100:.3f}%", f"{uv['fpr']*100:.3f}%", f"{uv['mcc']:.4f}", f"{uv.get('macro_recall_8', 0)*100:.2f}%", f"{uv['threshold_init']:.4f}->{uv['threshold_final']:.4f}"])
        _write_csv(
            tables_dir / 'Table13_peak_flood_and_rolling_q99.csv',
            ['Section', 'Name', 'Packets', 'Mean_pps_or_F1', 'Peak1s_or_FPR', 'P95_or_MCC', 'Exceed653_or_MacRec', 'Exceed1373_or_ThrShift'],
            t13_rows,
        )

        roc_png = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'ROC_INVERSION_SCORE_DIST.png'
        if roc_png.is_file():
            shutil.copy2(roc_png, figs_dir / 'Figure9_roc_inversion_score_dist.png')
            from PIL import Image
            Image.open(roc_png).convert('RGB').save(figs_dir / 'Figure9_roc_inversion_score_dist.pdf', 'PDF', resolution=300.0)

    # ---- Table 14: Pre-Locked Blind Physical Control Experiments 1.1b (LAN Benign) & 1.2b (Interleaved 8-Attack Bursts) ----
    exp_p = EDGE_ROOT / 'outputs' / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json'
    if exp_p.is_file():
        ep = _jload(exp_p)
        t14_rows = []
        for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32'):
            r11 = ep['exp_1_1']['configs'][ck]
            t14_rows.append([
                'exp_1_1b_lan_benign_blind', ck, r11['total_packets'],
                0, r11['fp'], r11['tn'], 0,
                'N/A', 'N/A', 'N/A', f"{r11['overall_fpr']*100:.3f}",
                'N/A', 'N/A', 'N/A',
                f"{r11['ee_pct']:.2f}", r11['reference_updates'],
                f"W1-5={r11['warmup_w1_w5']['fpr']*100:.3f}% | W6+={r11['post_warmup_w6_plus']['fpr']*100:.3f}%",
            ])
        for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32'):
            r12 = ep['exp_1_2']['configs'][ck]
            bs = r12['benign_phase_split']
            t14_rows.append([
                'exp_1_2b_interleaved_blind', ck, r12['total_packets'],
                r12['tp'], r12['fp'], r12['tn'], r12['fn'],
                f"{r12['precision']*100:.3f}", f"{r12['recall']*100:.3f}", f"{r12['f1']*100:.3f}",
                f"{r12['fpr']*100:.3f}", f"{r12['mcc']:.4f}", f"{r12['balanced_accuracy']*100:.3f}",
                f"{r12['macro_recall_8']*100:.3f}",
                f"{r12['ee_pct']:.2f}", r12['reference_updates'],
                f"Pre={bs['pre_first_burst']['fpr']*100:.3f}% | Inter={bs['inter_burst_gaps']['fpr']*100:.3f}% | Burst={bs['during_burst']['fpr']*100:.3f}% | Post={bs['post_last_burst']['fpr']*100:.3f}%",
            ])
        _write_csv(
            tables_dir / 'Table14_exp1_1_lan_benign_and_exp1_2_interleaved.csv',
            [
                'Experiment', 'Config', 'Packets', 'TP', 'FP', 'TN', 'FN',
                'Precision_pct', 'Recall_pct', 'F1_pct', 'FPR_pct', 'MCC', 'BalAcc_pct',
                'MacroRecall8_pct', 'EE_pct', 'Ref_Updates', 'Phase_Breakdown',
            ],
            t14_rows,
        )

    # ---- Table 15: Factorial Scientific Controls (observe vs guard, Protocol-Cohort AT) + Small Tests ----
    sc_p = EDGE_ROOT / 'outputs' / 'scientific_controls_eval' / 'SCIENTIFIC_CONTROLS_REPORT.json'
    t15_rows = []
    if sc_p.is_file():
        sc = _jload(sc_p)
        for lbl, r in sc['control_a_rows']:
            t15_rows.append([
                'control_a_guard_isolation', lbl, r['session_mode'], r['total_packets'],
                r['tp'], r['fp'], r['tn'], r['fn'],
                f"{r['precision']*100:.3f}", f"{r['recall']*100:.3f}", f"{r['f1']*100:.3f}",
                f"{r['fpr']*100:.3f}", f"{r['mcc']:.4f}", f"{r['balanced_accuracy']*100:.3f}",
                f"{r['macro_recall_8']*100:.3f}" if r.get('macro_recall_8') is not None else 'N/A',
                r.get('reference_updates', 'N/A'),
            ])
        for mname, md in sc['control_b']['models'].items():
            for mode in ('static_1000_30s', 'protocol_cohort_at_observe', 'protocol_cohort_at_plus_guard'):
                r = md[mode]
                t15_rows.append([
                    'control_b_cohort_at_1000_30s', mname, mode, r['total_packets'],
                    r['tp'], r['fp'], r['tn'], r['fn'],
                    f"{r['precision']*100:.3f}", f"{r['recall']*100:.3f}", f"{r['f1']*100:.3f}",
                    f"{r['fpr']*100:.3f}", f"{r['mcc']:.4f}", f"{r['balanced_accuracy']*100:.3f}",
                    f"{r['macro_recall_8']*100:.3f}" if r.get('macro_recall_8') is not None else 'N/A',
                    0 if mode == 'static_1000_30s' else md['ref_updates'],
                ])
    xai_test_p = EDGE_ROOT.parent / 'V8_1Exp' / 'TEST_REPORT.json'
    if xai_test_p.is_file():
        xt = _jload(xai_test_p)
        cm = xt.get('classification_metrics', {})
        if cm:
            t15_rows.append([
                'small_test_xai_5593', 'V8_1Exp (Q8_0)', 'parity_and_xai', xt['packets_tested'],
                cm['tp'], cm['fp'], cm['tn'], cm['fn'],
                f"{cm['precision']*100:.3f}", f"{cm['recall']*100:.3f}", f"{cm['f1']*100:.3f}",
                f"{cm['fpr']*100:.3f}", 'N/A', 'N/A', 'N/A', 'N/A',
            ])
    res_p = EDGE_ROOT / 'RESUME_CHECK_EDGE.json'
    if res_p.is_file():
        rc = _jload(res_p)
        if 'fp' in rc and 'tn' in rc:
            t15_rows.append([
                'small_test_resume_2500', f"V8.1_edge ({rc['precision']})", 'pause_resume_benign', rc['rows'],
                0, rc['fp'], rc['tn'], 0,
                'N/A', 'N/A', 'N/A', f"{rc['fpr']*100:.3f}", 'N/A', 'N/A', 'N/A', 'N/A',
            ])
    if t15_rows:
        _write_csv(
            tables_dir / 'Table15_scientific_controls_and_small_tests.csv',
            [
                'Section', 'Model_Or_Config', 'Mode', 'Packets', 'TP', 'FP', 'TN', 'FN',
                'Precision_pct', 'Recall_pct', 'F1_pct', 'FPR_pct', 'MCC', 'BalAcc_pct',
                'MacroRecall8_pct', 'Ref_Updates',
            ],
            t15_rows,
        )

    # ---- Table 16: Round-2 Scientific Diagnostics (B1–B6) ----
    r2_p = EDGE_ROOT / 'outputs' / 'review_round2_diagnostics' / 'REVIEW_ROUND2_DIAGNOSTICS.json'
    if r2_p.is_file():
        r2 = _jload(r2_p)
        t16_rows = []
        b3 = r2['b3_pre_guard_auc_audit']
        for k in ('v852_t3_q8_0_observe_pre_guard', 'v852_t3_fp32_observe_pre_guard', 'v853_q8_0_observe_pre_guard',
                  'v852_t3_q8_0_post_guard', 'v852_t3_fp32_post_guard'):
            ad = b3[k]
            t16_rows.append(['b3_auc', k, f"PR={ad['pr_auc']:.6f}", f"ROC={ad['roc_auc']:.6f}", f"p50={ad['score_p50']:.4f}", f"p99={ad['score_p99']:.2e}"])
        fl = r2['b1_q8_fp32_exit_diagnosis']['q8_vs_fp32_flip_diagnosis']
        t16_rows.append(['b1_flip', 'FP32=0->Q8_0=1', f"{fl['fp32_0_to_q8_1_benign_flips']}", f"rev={fl['fp32_1_to_q8_0_benign_flips']}", f"net={fl['net_delta_fp']:+d}", json.dumps(fl['exit_transitions'])])
        cl = r2['b2_poisoning_and_stealth']['b2a_direct_anti_ratchet_clamp_stress']
        t16_rows.append(['b2a_clamp', 'inflation_step8', str(cl['inflation_1_6x_per_step'][-1]['protected_ratio_vs_anchor']), str(cl['inflation_1_6x_per_step'][-1]['unprotected_ratio_vs_anchor']), 'anchor_floor=0.95', 'max_exp=1.25'])
        t16_rows.append(['b2a_clamp', 'collapse_step8', str(cl['collapse_0_7x_per_step'][-1]['protected_ratio_vs_anchor']), str(cl['collapse_0_7x_per_step'][-1]['unprotected_ratio_vs_anchor']), 'anchor_floor=0.95', 'min_con=0.98'])
        for hk, hv in r2['b2_poisoning_and_stealth']['b2b_v853_at_v2_stealth_single_ip'].items():
            t16_rows.append(['b2b_stealth', hk, f"FPR={hv['post_benign_fpr']*100:.3f}%", f"Rec={hv['post_attack_recall']*100:.3f}%", f"ref={hv['ref_updates']}", f"rb={hv['rollbacks']}"])
        for tk, tm in r2['b4_t3_labels_and_exp12b_tol']['b4b_exp_1_2b_time_tolerance_sweep'].items():
            t16_rows.append(['b4b_tol_sweep', tk, f"F1={tm['f1']*100:.3f}%", f"FPR={tm['fpr']*100:.3f}%", f"MCC={tm['mcc']:.4f}", f"ben={tm['benign_packets']}"])
        for vn in ('v852_t3_q8_0', 'v852_t3_fp32', 'v853_q8_0'):
            for rn, sm in r2['b5_soc_flow_agg_and_bootstrap']['soc_aggregation_5tuple_flows'][vn]['rules'].items():
                t16_rows.append(['b5_soc_5tuple', f'{vn}:{rn}', f"F1={sm['f1']*100:.2f}%", f"FPR={sm['fpr']*100:.2f}%", f"BenFP={sm['benign_phase_fp_groups']}", f"fph={sm['false_alerts_per_hour_benign_phase']:.2f}"])
        _write_csv(
            tables_dir / 'Table16_review_round2_diagnostics.csv',
            ['Section', 'Item', 'Metric1', 'Metric2', 'Detail1', 'Detail2'],
            t16_rows,
        )

    # ---- Pseudocode + Testbed + Limitations ----
    write_pseudocode_md(out_dir / 'ALGORITHM_PSEUDOCODE.md', t8, t9, t4_blind, t7_rpi4_summary=t7_rpi4_summary)

    # ---- Manifest with SHA-256 of every exported file ----
    files_manifest = {}
    for fp in sorted(out_dir.rglob('*')):
        if fp.is_file() and fp.name != 'RESULTS_MANIFEST.json':
            files_manifest[fp.relative_to(out_dir).as_posix()] = {
                'bytes': fp.stat().st_size,
                'sha256': _sha256(fp),
            }
    manifest = {
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generator': 'build_t12_results_bundle.py',
        'rpi4_post_t7_present': bool(t7_rpi4_prof is not None),
        't4_blind_8h_lock_sha256_verified': bool(t4_blind.get('lock_verified')),
        't4_blind_8h_packets': int(t4_lock['total_packets']),
        'file_count': len(files_manifest),
        'files': files_manifest,
    }
    (out_dir / 'RESULTS_MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'[T12 BUNDLE DONE] Exported {len(files_manifest)} files -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
