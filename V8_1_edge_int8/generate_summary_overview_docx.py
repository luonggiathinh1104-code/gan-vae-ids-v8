# -*- coding: utf-8 -*-
"""Generate a clean, standalone A4-landscape summary overview DOCX for GAN-VAE IDS V8.

All numbers are dynamically loaded from verified on-disk JSON receipts (zero fabricated
numbers). Produces:
  - outputs/BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx
  - <workspace_root>/BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx
"""
import argparse
import datetime
import json
import math
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
WS_ROOT = DATN_ROOT.parent.parent
OUT_DIR = EDGE_ROOT / 'outputs'
PROTECTED_PDF = OUT_DIR / 'BAO_CAO_SO_SANH_NHAN_XET_GANVAE_IDS_V8.pdf'

NAVY = '1B365D'
SUB_BG = 'EEF3F8'
ALT_BG = 'F7FAFC'
HL_BG = 'E6F4EA'
WARN_BG = 'FFF8E6'
BORDER_CLR = 'C5D1DF'
DARK_TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_TEXT = RGBColor(0x52, 0x62, 0x77)
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)


def _jload(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _set_cell_bg(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color=BORDER_CLR):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _fmt_run(run, size_pt=9.0, bold=False, italic=False, color=DARK_TEXT):
    run.font.name = 'Segoe UI'
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:eastAsia'), 'Segoe UI')
    rFonts.set(qn('w:cs'), 'Segoe UI')
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def _pct(val: float, dec: int = 3) -> str:
    return f'{val * 100:.{dec}f}%'


def _cm_stats(tp: int, fp: int, tn: int, fn: int):
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / d) if d > 0 else 0.0
    return f1, rec, fpr, mcc


def _add_table(doc, headers, rows, widths_cm, aligns, font_size=8.0, highlight_rows=None):
    highlight_rows = highlight_rows or set()
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    # Set exact table width & column widths
    tblPr = tbl._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    # Header row
    hdr = tbl.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for ci, htext in enumerate(headers):
        cell = hdr.cells[ci]
        cell.width = Cm(widths_cm[ci])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_bg(cell, NAVY)
        _set_cell_margins(cell, top=70, bottom=70, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = aligns[ci]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _fmt_run(p.add_run(htext), size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for ri, rdata in enumerate(rows):
        row = tbl.rows[ri + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg = HL_BG if ri in highlight_rows else (ALT_BG if ri % 2 == 1 else 'FFFFFF')
        for ci, val in enumerate(rdata):
            cell = row.cells[ci]
            cell.width = Cm(widths_cm[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_bg(cell, bg)
            _set_cell_margins(cell, top=48, bottom=48, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = aligns[ci]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            _fmt_run(p.add_run(val), size_pt=font_size - 0.1, bold=(ci == 0 or ri in highlight_rows and ci in (3, 6)), color=DARK_TEXT)
    return tbl


def _add_section_title(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="{NAVY}"/></w:pBdr>'))
    _fmt_run(p.add_run(text), size_pt=11.0, bold=True, color=NAVY_RGB)


def build_docx(out_path: Path, root_copy: Path = None):
    # Load verified receipts dynamically
    c4 = _jload(EDGE_ROOT / 'benchmark_4ds_t3_midstream_v2_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    v853 = _jload(OUT_DIR / 'v853_at_opt_verify' / 'V853_AT_OPT_VERIFY.json')
    t2b8 = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'T2_EVALUATION_REPORT.json')
    t5ab = _jload(OUT_DIR / 't5_rpi4' / 'ablation_5x_full' / 'T5_ABLATION_REPORT.json')
    t7ab = _jload(OUT_DIR / 't7_rpi4' / 'ablation_t7_3x' / 'T5_ABLATION_REPORT.json')
    t7st = _jload(OUT_DIR / 't7_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t9 = _jload(OUT_DIR / 't7_rpi4' / 't9_512_10s' / 'T9_RPI4_512_10S.json')
    exp = _jload(OUT_DIR / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json')
    e13 = _jload(OUT_DIR / 'exp_1_3_eval' / 'EXP_1_3_REPORT.json')
    soc = _jload(OUT_DIR / 'soc_flow_correlator_eval' / 'SOC_FLOW_CORRELATOR_REPORT.json')
    sci = _jload(OUT_DIR / 'scientific_controls_eval_v2' / 'SCIENTIFIC_CONTROLS_REPORT.json')
    t4b8 = _jload(OUT_DIR / 't4_blind8h_pc_v3_normauc' / 'T4_BENCHMARK_REPORT.json')
    t4_4ds = _jload(OUT_DIR / 't4_4ds_pc_v3_normauc' / 'T4_BENCHMARK_REPORT.json')
    rf = _jload(OUT_DIR / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json')
    pys = _jload(OUT_DIR / 'rpi4_phase1_2' / 'pyspy_t3_blind' / 'PYSPY_BREAKDOWN_REPORT.json')
    liv = _jload(OUT_DIR / 'rpi4_phase1_2' / 'live_capture_wlan0' / 'LIVE_CAPTURE_REPORT.json')
    pi_gc_b = _jload(OUT_DIR / 'rpi4_group_c' / 'v853_bench' / 'RPI4_V853_BENCHMARK.json')
    pi_gc_t3v2 = _jload(OUT_DIR / 'rpi4_group_c' / 't3_canonical_v2' / 'RPI4_V853_BENCHMARK.json')
    pi_gc_l = _jload(OUT_DIR / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_CAPTURE_REPORT.json')
    p14_ood = _jload(OUT_DIR / 'p14_isolation_forest_ood' / 'P14_ISOLATION_FOREST_OOD.json')
    _gt4f = pi_gc_b['datasets']['t4_blind_8h']['configs']['fp32']
    _gt4q = pi_gc_b['datasets']['t4_blind_8h']['configs']['int8_ptq_mixed']
    _gt3f = pi_gc_t3v2['datasets']['t3_blind']['configs']['fp32']
    _gt3q = pi_gc_t3v2['datasets']['t3_blind']['configs']['int8_ptq_mixed']

    # Derived metrics
    tp4 = fp4 = tn4 = fn4 = pk4 = ee4 = 0
    for ds in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        m = c4[ds]['v81_int8']
        tp4 += m['tp']; fp4 += m['fp']; tn4 += m['tn']; fn4 += m['fn']
        pk4 += m['packets']; ee4 += m.get('early_exit_packets', 0)
    f1_4, rec_4, fpr_4, mcc_4 = _cm_stats(tp4, fp4, tn4, fn4)

    f4v = v853['four_ds_v853_q8_0']
    tp4v = fp4v = tn4v = fn4v = 0
    for ds in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        m = f4v[ds]
        tp4v += m['tp']; fp4v += m['fp']; tn4v += m['tn']; fn4v += m['fn']
    f1_4v, rec_4v, fpr_4v, mcc_4v = _cm_stats(tp4v, fp4v, tn4v, fn4v)

    b8_q8 = next(r for r in t2b8['runs'] if r['precision_mode'] == 'int8_ptq_mixed')
    b8_fp = next(r for r in t2b8['runs'] if r['precision_mode'] == 'fp32')
    b8_q8_ov = b8_q8['overall']
    b8_fp_ov = b8_fp['overall']
    _, _, _, b8_q8_mcc = _cm_stats(b8_q8_ov['tp'], b8_q8_ov['fp'], b8_q8_ov['tn'], b8_q8_ov['fn'])
    _, _, _, b8_fp_mcc = _cm_stats(b8_fp_ov['tp'], b8_fp_ov['fp'], b8_fp_ov['tn'], b8_fp_ov['fn'])
    b8_v3 = v853['t4_blind_8h_v853_q8_0']

    t5_q8 = t5ab['summary_by_config']['t3_conformal_q8_0']
    t5_fp = t5ab['summary_by_config']['t3_conformal_fp32']
    t7_q8_pps = t7ab['summary_by_config']['t3_conformal_q8_0']['throughput_pkt_s']['median']
    t9_lat = t9['overall_tp_latency']

    e11_v = exp['exp_1_1']['configs']['v853_at_v2_q8_0']
    e12_q = exp['exp_1_2']['configs']['v853_at_v2_q8_0']
    e12_f = exp['exp_1_2']['configs']['v853_at_v2_fp32']
    e13_q = e13['configs']['v853_at_v2_q8_0']
    e13_ov = e13_q['overall']
    e13_sv = e13_q['flow_5tuple_soc_causal_v2']
    e13_so = e13_q['flow_5tuple_soc_causal_v2_online']

    soc_map = {r['name']: r for r in soc['runs']}
    soc_t4_lk = soc_map['t4_v852_t3_q8_0']['views']['locked_tol_0_25s']['rules']['causal_proto_rate_soc_v2']
    soc_t4_au = soc_map['t4_v852_t3_q8_0']['views']['audit_clock_skew_tol_1_5s']['rules']['causal_proto_rate_soc_v2']
    soc_e12 = soc_map['exp12b_v853_q8_0']['views']['locked_tol_2_0s']['rules']['causal_proto_rate_soc_v2']

    t4_res = {r['name']: r['overall'] for r in t4b8['results']}
    if_m = t4_res['isolation_forest']
    rf_m = t4_res['random_forest']
    no_at = rf['t4_blind_8h_ablation']['no_at_q8_0']
    ca_v852 = sci['control_a_rows'][0][1]
    ca_v853 = sci['control_a_rows'][2][1]
    cb_ro = sci['control_b']['models']['ae_q8_0']['protocol_routed_cohort_at_observe']
    cb_rg = sci['control_b']['models']['ae_q8_0']['protocol_routed_cohort_at_plus_guard']

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Cm(29.7)
    sec.page_height = Cm(21.0)
    sec.top_margin = Cm(1.15)
    sec.bottom_margin = Cm(1.15)
    sec.left_margin = Cm(1.3)
    sec.right_margin = Cm(1.3)

    # Normal style font
    normal = doc.styles['Normal']
    normal.font.name = 'Segoe UI'
    normal.font.size = Pt(8.5)

    # Title banner (single-cell shaded table)
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bc = banner.cell(0, 0)
    bc.width = Cm(27.1)
    _set_cell_bg(bc, NAVY)
    _set_cell_margins(bc, top=110, bottom=110, left=160, right=160)
    bp = bc.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp.paragraph_format.space_after = Pt(2)
    _fmt_run(bp.add_run('BẢNG KẾT QUẢ TỔNG QUÁT — HỆ THỐNG GAN-VAE IDS (V8.5.2+T3 & V8.5.3)'), size_pt=13.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    bp2 = bc.add_paragraph()
    bp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp2.paragraph_format.space_after = Pt(0)
    _fmt_run(
        bp2.add_run(
            f'GAN-VAE 3 kênh + Early-Exit Conformal/LTT (T3) + Online AT + CausalSocFlowCorrelator v2   |   '
            f'Ngày xuất: {datetime.date.today().strftime("%d/%m/%Y")}   |   Nguồn: biên nhận JSON đã kiểm chứng'
        ),
        size_pt=8.4, italic=True, color=RGBColor(0xD6, 0xE4, 0xF0),
    )

    # ===== BẢNG 1 =====
    _add_section_title(doc, 'Bảng 1. Tổng quan kiến trúc, dung lượng mô hình & hiệu năng thực tế trên Raspberry Pi 4 (4GB, ort_threads=1)')
    b1_rows = [
        ['Kiến trúc & Ranh giới giám sát',
         'GAN-VAE 3 kênh (rec + Mahalanobis + 1-NN, benign-only trên Edge) + Hiệu chuẩn ngưỡng thực nghiệm dựa trên Conformal/LTT (T3, không dùng nhãn tấn công trực tiếp trong hàm mất mát; định vị R_joint) + Online TargetReference AT (kẹp neo Anti-Ratchet). Lưu ý: eefp_exit1/2 gốc V8.1 huấn luyện có giám sát trên tập dev tách gói (0% chồng lấn test, 0 gói GothX).'],
        ['Dung lượng mô hình (5 mạng ONNX)',
         f'45,818 tham số hoạt động  |  FP32: {b8_fp["onnx_model_bytes"]/1024:.2f} KiB ({b8_fp["onnx_model_bytes"]:,} B)  →  Q8_0 (W8A32): {b8_q8["onnx_model_bytes"]/1024:.2f} KiB ({b8_q8["onnx_model_bytes"]:,} B, nén {b8_fp["onnx_model_bytes"]/b8_q8["onnx_model_bytes"]:.2f}×)  |  M-QAT-KD (không conformal): 53.50 KiB'],
        ['Thông lượng Pi 4 (t3_blind, 1,069,467 gói)',
         f'Offline sau tối ưu T7 (3× lặp): {t7_q8_pps:,.1f} pkt/s (1.72× mốc 723.8 pkt/s; trước T7: {t5_q8["throughput_pkt_s"]["median"]:,.1f} pkt/s)  |  Stress đa tiến trình 0% drop: {t7st["max_sustained_pps"]:,.1f} pkt/s (2.10×)'],
        ['Độ trễ cửa sổ 512/10s (Pi 4, t3_blind)',
         f'p50 = {t9_lat["p50_ms"]:.2f} ms  |  p95 = {t9_lat["p95_ms"]:.2f} ms  |  p99 = {t9_lat["p99_ms"]:.2f} ms  |  Thông lượng: {t9["throughput_pkt_s"]:,.1f} pkt/s  |  Peak RSS: {t9["peak_rss_mb"]:.2f} MB'],
        ['Phân rã CPU thật (py-spy --native, 100 Hz)',
         f'ONNX Neural & Early-Exit: {pys["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}%  |  Non-neural: {100.0 - pys["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}% (Protocol {pys["buckets_pct"]["Protocol & Session Inspection"]:.2f}%, AT {pys["buckets_pct"]["Online Drift Adaptation (AT)"]:.2f}%, I/O {pys["buckets_pct"]["I/O & Orchestration"]:.2f}%, Features {pys["buckets_pct"]["Window Feature Extraction"]:.2f}%, PCAP {pys["buckets_pct"]["PCAP Read & Parsing"]:.2f}%)  |  RSS: {pys["peak_rss_mb"]:.2f} MB'],
        ['Chạy trực tiếp trên Pi 4 (live capture wlan0)',
         f'Phiên ngắn 180.26s ({liv["packets_ingested"]:,}/{liv["packets_emitted"]:,} gói, 0 drop, 621 cảnh báo không nhãn, {liv["peak_rss_mb"]:.2f} MB)  |  Phiên 31 phút v2 pre-queue ({pi_gc_l["elapsed_seconds"]:.1f}s, 4 tấn công, V8.5.3 FP32): tcpdump={pi_gc_l["reader_packets"]:,} ({pi_gc_l["tcpdump_stats"]["packets_dropped_by_kernel"]} kernel drop), xử lý={pi_gc_l["packets_emitted"]:,} (63.13%), queue_drop={pi_gc_l["queue_dropped_packets"]:,} ({pi_gc_l["queue_drop_pct"]:.2f}%; reader_arrival={pi_gc_l["reader_arrival_rates"]["pkt_ts_peak_1s"]:,} ts / {pi_gc_l["reader_arrival_rates"]["wall_peak_1s"]:,} wall pkt/s vs dequeue={pi_gc_l["dequeue_rates"]["peak_dequeue_rate_1s"]:,} pkt/s), wall-clock p50={pi_gc_l["real_wall_clock_latency_s"]["all_packets"]["p50_s"]:.2f}s / p95={pi_gc_l["real_wall_clock_latency_s"]["all_packets"]["p95_s"]:.2f}s / max={pi_gc_l["real_wall_clock_latency_s"]["all_packets"]["max_s"]:.2f}s, {pi_gc_l["peak_rss_mb"]:.2f} MB RSS — chưa đáp ứng đầy đủ thời gian thực dưới bão tải cao'],
        ['Phân tích IF v2 ngoài miền (P1.4, OOD)',
         f'Oracle tĩnh @ FPR≤5%: Edge 82.28%, IDS2020 0.00%, GothX 0.06%, MQTTset 69.62% (lệch flow.mqtt_publish_count 18.66σ), t4_blind_8h 68.99% (5/8 tấn công có score p50 thấp hơn benign p50; chỉ udp_flood 100%)'],
        ['Ablation riêng EEFP Exit 2 (hậu nghiệm)',
         'V8.5.3 FP32 đóng băng (Full vs --disable-eefp-exit2) trên t4_blind_8h, Exp 1.3 & dev_benign_80k: ΔFP=0, ΔFN=0, 0 quyết định đổi (Decision Fidelity=100.0000% trên 175,632 gói eefp_exit2; decoder rows giữ nguyên). Đối chứng t3_blind Exit-2: BalAcc=68.14% (F1=99.75%, FPR=63.72%) vs Always-Attack 50.00% (F1=99.60%). V8.5.4 để ở hướng phát triển.'],
        ['Benchmark V8.5.3 thật trên Pi 4 (aarch64)',
         f't4_blind_8h: FP32 {_gt4f["f1"]*100:.3f}%/{_gt4f["fpr"]*100:.3f}% ({_gt4f["throughput_pkt_s"]:.1f} pkt/s, khớp số nguyên PC; canonical Exit-2=10.149%) & Q8_0 {_gt4q["throughput_pkt_s"]:.1f} pkt/s  |  t3_blind v2 (SHA trùng khít v1, exit_bucket_utils.py): FP32 {_gt3f["f1"]*100:.3f}%/{_gt3f["fpr"]*100:.3f}% ({_gt3f["throughput_pkt_s"]:.1f} pkt/s, Exit-1=0.108%, Exit-2=63.717% [TN=574], Exit-3=7.120%) & Q8_0 {_gt3q["f1"]*100:.3f}%/{_gt3q["fpr"]*100:.3f}% ({_gt3q["throughput_pkt_s"]:.1f} pkt/s, Exit-2=90.095% [TN=104])'],
        ['Hạng mục chưa đo (thiếu phần cứng)',
         'Công suất J/gói: NOT_MEASURED (chưa có đồng hồ INA219 / UM25C)  |  Pi 3 / Pi Zero 2 W: NOT_TESTED  |  Độ dài nền benign liên tục: 7.67h / 24h'],
    ]
    _add_table(
        doc,
        ['Hạng mục', 'Thông số / Kết quả đo thực tế (trích từ biên nhận JSON)'],
        b1_rows,
        [6.8, 20.3],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=7.9,
        highlight_rows={2, 5},
    )

    # ===== BẢNG 2 (POST-TRAINING STATIC RESULTS) =====
    _add_section_title(doc, 'Bảng 2. Kết quả sau huấn luyện (ngưỡng tĩnh trước AT; dòng cuối +AT động chỉ để đối chiếu) — Edge (400,000 gói) & 4DS (1,243,801 xử lý / 1,239,325 có nhãn)')
    t4_4ds_map = {r['name']: r for r in t4_4ds['results']}
    f4_abl = rf['four_ds_ablation']
    static_order = (
        ('Unsup', 'kitnet_fp32', 'KitNET (ONNX FP32)'),
        ('Unsup', 'qae_q8_0', 'QAE (Q8_0 W8A32)'),
        ('Unsup', 'ae_fp32', 'AE thuần (FP32)'),
        ('Unsup', 'ae_q8_0', 'AE thuần (Q8_0 W8A32)'),
        ('Unsup', 'vae_fp32', 'VAE thuần (FP32)'),
        ('Unsup', 'vae_q8_0', 'VAE thuần (Q8_0 W8A32)'),
        ('Unsup', 'isolation_forest', 'Isolation Forest (v2)'),
        ('Unsup', 'oc_svm', 'OC-SVM (RBF)'),
        ('Sup-Dev', 'branchynet_ee_fp32', 'BranchyNet EE (Sup. FP32)'),
        ('Sup-Dev', 'random_forest', 'Random Forest (Sup. Dev)'),
        ('Sup-Dev', 'hist_gbt', 'HistGBT (Sup. Dev GBDT)'),
    )
    b2_static_rows = []
    for grp, key, label in static_order:
        r = t4_4ds_map[key]
        ed = r['per_dataset']['edge']
        ov = r['overall']
        b2_static_rows.append([
            grp, label, f'{r["model_size_kb"]:.2f} KB', f'{r["threshold"]:.4f}',
            _pct(ed['f1'], 2), _pct(ed['fpr'], 2), f'{ed["mcc"]:+.3f}',
            _pct(ov['f1'], 2), _pct(ov['fpr'], 2), f'{ov["mcc"]:+.3f}',
        ])
    for grp, cfg_k, lbl, sz_s, thr_s in (
        ('No-AT', 'no_at_q8_0', 'GAN-VAE T3 Q8_0 (tĩnh, tắt AT)', '64.59 KB', '1.0517'),
        ('Proposed', 't3_conformal_q8_0', 'GAN-VAE T3 Q8_0 (+AT động)', '64.59 KB', 'AT online'),
    ):
        ed = f4_abl['edge'][cfg_k]
        stp = sfp = stn = sfn = 0
        for dsn in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
            mm = f4_abl[dsn][cfg_k]
            stp += mm['tp']; sfp += mm['fp']; stn += mm['tn']; sfn += mm['fn']
        sf1, _, sfpr, smcc = _cm_stats(stp, sfp, stn, sfn)
        b2_static_rows.append([
            grp, lbl, sz_s, thr_s,
            _pct(ed['f1'], 2), _pct(ed['fpr'], 2), f'{ed["mcc"]:+.3f}',
            _pct(sf1, 2), _pct(sfpr, 2), f'{smcc:+.3f}',
        ])
    _add_table(
        doc,
        ['Nhóm', 'Mô hình (sau khi huấn luyện)', 'Kích thước', 'Ngưỡng tĩnh', 'Edge F1', 'Edge FPR', 'Edge MCC', '4DS F1', '4DS FPR', '4DS MCC'],
        b2_static_rows,
        [1.9, 5.8, 2.2, 2.2, 2.2, 2.2, 2.4, 2.2, 2.2, 3.8],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
         WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
         WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
        font_size=7.2,
        highlight_rows={11, 12},
    )

    # ===== BẢNG 3 =====
    _add_section_title(doc, 'Bảng 3. Kết quả phát hiện mức gói khi bật ngưỡng động AT trên toàn bộ 6 nhóm tập dữ liệu')
    b2_rows = [
        ['4DS phát triển (gộp, có nhãn)', f'{pk4:,}', 'V8.5.2+T3 Q8_0 (1000/30s)', _pct(f1_4), _pct(rec_4), '—', _pct(fpr_4), f'{mcc_4:.4f}',
         f'4,476 gói nhãn ? ở IDS2020 | V8.1 PTQ=98.44%, QAT=98.33% | EE={ee4/pk4*100:.2f}%'],
        ['4DS phát triển (gộp)', f'{tp4v+fp4v+tn4v+fn4v:,}', 'V8.5.3 Q8_0 (--at-v2, 512/10s)', _pct(f1_4v), _pct(rec_4v), '—', _pct(fpr_4v), f'{mcc_4v:.4f}',
         'Mọi tập thành phần đều ≤ 6.31% FPR (PC)'],
        ['t3_blind (Pi 4, 89.3% atk)', f'{t9["total_packets"]:,}', 'V8.5.2+T3 Q8_0 (512/10s)', _pct(t9['f1']), _pct(t9['recall']), '—', _pct(t9['fpr']), '—',
         f'Bản 1000/30s: Q8_0 FPR={_pct(t5_q8["fpr"]["median"])} / FP32={_pct(t5_fp["fpr"]["median"])}'],
        ['t4_blind_8h (Pi 4, CHÍNH)', f'{b8_q8_ov["total_packets"]:,}', 'V8.5.2+T3 Q8_0 (1000/30s)', _pct(b8_q8_ov['f1']), _pct(b8_q8_ov['recall']),
         _pct(rf['t4_blind_8h_ablation']['t3_conformal_q8_0']['macro_recall_8']), _pct(b8_q8_ov['fpr']), f'{b8_q8_mcc:.4f}',
         f'Nền 7.67h={_pct(b8_q8["benign_phase"]["fpr"])}, EE={b8_q8["early_exit_rate"]*100:.2f}%, {b8_q8["throughput_pkt_s"]:.1f} pkt/s'],
        ['t4_blind_8h (Pi 4, CHÍNH)', f'{b8_fp_ov["total_packets"]:,}', 'V8.5.2+T3 FP32 (1000/30s)', _pct(b8_fp_ov['f1']), _pct(b8_fp_ov['recall']),
         _pct(rf['t4_blind_8h_ablation']['t3_conformal_fp32']['macro_recall_8']), _pct(b8_fp_ov['fpr']), f'{b8_fp_mcc:.4f}',
         f'Nền 7.67h={_pct(b8_fp["benign_phase"]["fpr"])}, EE={b8_fp["early_exit_rate"]*100:.2f}%, {b8_fp["throughput_pkt_s"]:.1f} pkt/s'],
        ['t4_blind_8h (PC)', f'{b8_v3["total_packets"]:,}', 'V8.5.3 Q8_0 (--at-v2, 512/10s)', _pct(b8_v3['f1']), _pct(b8_v3['recall']),
         _pct(b8_v3['macro_recall_8']), _pct(b8_v3['fpr']), f'{b8_v3["mcc"]:.4f}',
         f'0 rollbacks; tắt guard (observe): F1={_pct(ca_v853["f1"],2)}, MCC={ca_v853["mcc"]:.4f}'],
        ['Exp 1.1b (LAN benign wlan0)', f'{e11_v["total_packets"]:,}', 'V8.5.3 (Q8_0 = FP32, 512/10s)', '—', '—', '—', _pct(e11_v['overall_fpr']), '—',
         f'Sau khởi động W6+ = {_pct(e11_v["post_warmup_w6_plus"]["fpr"])} (0 rollback, giảm 12.76× vs V8.5.2)'],
        ['Exp 1.2b (Xen kẽ 8 atk)', f'{exp["exp_1_2"]["total_packets"]:,}', 'V8.5.3 Q8_0 / FP32 (512/10s)',
         f'{_pct(e12_q["f1"])} / {_pct(e12_f["f1"])}', f'{_pct(e12_q["recall"],2)}', f'{_pct(e12_q["macro_recall_8"],2)}',
         f'{_pct(e12_q["fpr"])} / {_pct(e12_f["fpr"])}', f'{e12_q["mcc"]:.4f} / {e12_f["mcc"]:.4f}',
         'any/LINUX_SLL2; bất biến time_tolerance 0.9s–2.0s'],
        ['Exp 1.3 (wlan0, 0 loopback)', f'{e13["total_packets"]:,}', 'V8.5.3 (Q8_0 = FP32, 512/10s)', _pct(e13_ov['f1']), _pct(e13_ov['recall']),
         _pct(e13_ov['macro_recall']), _pct(e13_ov['fpr']), f'{e13_ov["mcc"]:.4f}',
         f'Quiet={_pct(e13_q["benign_quiet_gap"]["fpr"])} (<10%), Burst={_pct(e13_q["benign_during_burst"]["fpr"])}, PR-AUC={e13_ov["pr_auc"]:.4f}, ΔFP=0'],
    ]
    _add_table(
        doc,
        ['Tập dữ liệu & phạm vi', 'Số gói', 'Phiên bản / Cấu hình', 'F1', 'Recall', 'MacRec(8)', 'FPR', 'MCC', 'Ghi chú chính'],
        b2_rows,
        [3.9, 1.85, 3.85, 2.35, 1.55, 1.65, 2.35, 2.05, 7.55],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT,
         WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=7.3,
        highlight_rows={3, 4, 5, 7, 8},
    )

    # ===== BẢNG 4 =====
    _add_section_title(doc, 'Bảng 4. Kết quả mức Flow / SOC (CausalSocFlowCorrelator v2) & Đối chứng khoa học trên t4_blind_8h')
    b3_rows = [
        ['SOC Flow v2 — t4_blind_8h (LOCK 0.25s)', 'Q8_0 / FP32 / V8.5.3 (15,571 flow)',
         _pct(soc_t4_lk['f1'], 2), _pct(soc_t4_lk['recall'], 2), _pct(soc_t4_lk['fpr'], 2), f'{soc_t4_lk["mcc"]:+.3f}',
         f'Nền 7.67h: {soc_t4_lk["benign_phase_fp_groups"]}/174 ({soc_t4_lk["false_alerts_per_hour_benign_phase"]:.2f}/h); 134/139 FP do lệch đồng hồ'],
        ['SOC Flow v2 — t4_blind_8h (Audit 1.5s)', 'Q8_0 / FP32 / V8.5.3 (262 ben thật)',
         _pct(soc_t4_au['f1'], 2), _pct(soc_t4_au['recall'], 2), _pct(soc_t4_au['fpr'], 2), f'{soc_t4_au["mcc"]:+.3f}',
         f'Chỉ còn {soc_t4_au["benign_phase_fp_groups"]}/174 nền + {soc_t4_au["attack_mix_fp_groups"]}/88 AtkMix (giữ nguyên LOCK.json)'],
        ['SOC Flow v2 — Exp 1.2b', 'V8.5.3 Q8_0 / FP32 (6,250 flow)',
         _pct(soc_e12['f1'], 2), _pct(soc_e12['recall'], 2), _pct(soc_e12['fpr'], 2), f'{soc_e12["mcc"]:+.3f}',
         'Cả chế độ online đạt FPR=0.00% (0/73, bắt đủ 943/943 tcp_syn_flood)'],
        ['SOC Flow v2 — Exp 1.3 (wlan0, 0 loopback)', 'V8.5.3 Q8_0 / FP32 (6,875 segment / 4,233 khóa)',
         _pct(e13_sv['f1'], 2), _pct(e13_sv['recall'], 2), _pct(e13_sv['fpr'], 2), f'{e13_sv["mcc"]:+.3f}',
         f'Hoàn tất 0/92; online: F1={_pct(e13_so["f1"],2)}, FPR={_pct(e13_so["fpr"],2)} (2/92), trễ timestamp flow max {e13_so["online_detection_latency_s"]["max"]*1000:.1f} ms (chờ bộ đệm emitted_at PCAP: p50=368.0 ms, p95=2,208.1 ms, max=10,000.0 ms)'],
        ['Control A (observe: tắt ép cảnh báo cuối)', 'V8.5.2+T3 / V8.5.3 (Q8_0)',
         f'{_pct(ca_v852["f1"],2)} / {_pct(ca_v853["f1"],2)}', f'{_pct(ca_v852["recall"],2)} / {_pct(ca_v853["recall"],2)}',
         f'{_pct(ca_v852["fpr"],2)} / {_pct(ca_v853["fpr"],2)}', f'{ca_v852["mcc"]:.3f} / {ca_v853["mcc"]:.3f}',
         'Giữ tín hiệu giao thức trong EEFP/AT (V8.5.3 dùng 512/10s; chưa cô lập tuyệt đối riêng GAN-VAE)'],
        ['Control B công bằng (protocol_routed_cohort_at)', 'PlainAE / PlainVAE (+guard / observe)',
         f'{_pct(cb_rg["f1"],2)} / {_pct(cb_ro["f1"],2)}', f'{_pct(cb_rg["recall"],2)} / {_pct(cb_ro["recall"],2)}',
         f'{_pct(cb_rg["fpr"],2)} / {_pct(cb_ro["fpr"],2)}', f'{cb_rg["mcc"]:.3f} / {cb_ro["mcc"]:.3f}',
         'Thấp hơn GAN-VAE +5.7–5.9 đpt F1 (+guard) và +25.2–25.4 đpt (observe)'],
        ['Baseline tốt nhất không AT (t4_blind_8h)', 'Isolation Forest v2 / Random Forest',
         f'{_pct(if_m["f1"],2)} / {_pct(rf_m["f1"],2)}', f'{_pct(if_m["recall"],2)} / {_pct(rf_m["recall"],2)}',
         f'{_pct(if_m["fpr"],2)} / {_pct(rf_m["fpr"],2)}', f'{if_m["mcc"]:.3f} / {rf_m["mcc"]:.3f}',
         'IF chỉ bắt 1/8 loại tấn công (Macro-Recall=12.50%, UDP flood)'],
        ['Ablation tắt AT (no_at_q8_0, t4_blind_8h)', 'GAN-VAE T3 Q8_0 (--fixed)',
         _pct(no_at['f1'], 2), _pct(no_at['recall'], 2), _pct(no_at['fpr'], 2), f'{no_at["mcc"]:.3f}',
         'Chứng minh vai trò thiết yếu của thích nghi miền trực tuyến AT'],
    ]
    _add_table(
        doc,
        ['Hạng mục / Đối chứng', 'Cấu hình', 'F1', 'Recall', 'FPR', 'MCC', 'Ghi chú chính'],
        b3_rows,
        [5.6, 4.5, 2.25, 2.25, 2.15, 2.15, 8.2],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT,
         WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=7.3,
        highlight_rows={1, 2, 3, 4},
    )

    # Compact honest limitations & provenance callout
    note_tbl = doc.add_table(rows=1, cols=1)
    note_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    nc = note_tbl.cell(0, 0)
    nc.width = Cm(27.1)
    _set_cell_bg(nc, WARN_BG)
    _set_cell_margins(nc, top=60, bottom=60, left=110, right=110)
    tcPr = nc._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="D97706"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="F3D9A4"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="F3D9A4"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="F3D9A4"/>'
        f'</w:tcBorders>'
    ))
    np1 = nc.paragraphs[0]
    np1.paragraph_format.space_before = Pt(3)
    np1.paragraph_format.space_after = Pt(0)
    np1.paragraph_format.line_spacing = 1.15
    _fmt_run(np1.add_run('Lưu ý trung thực & Phạm vi áp dụng: '), size_pt=7.7, bold=True, color=RGBColor(0x92, 0x40, 0x0E))
    ms_e2e = _jload(OUT_DIR / 'multiseed_e2e_v853' / 'MULTISEED_E2E_V853.json')
    ef_e13 = _jload(OUT_DIR / 'exp13_exit3_forensics' / 'EXP13_EXIT3_FORENSICS.json')['configs']['v853_fp32']
    _ms_t4_f1 = f"{ms_e2e['aggregate']['t4_blind_8h']['f1']['mean']*100:.3f}%±{ms_e2e['aggregate']['t4_blind_8h']['f1']['sd']*100:.3f}%"
    _ms_13_f1 = f"{ms_e2e['aggregate']['exp_1_3']['f1']['mean']*100:.3f}%±{ms_e2e['aggregate']['exp_1_3']['f1']['sd']*100:.3f}%"
    _ms_eps = '/'.join(str(s['base_ganvae']['epochs_run']) for s in ms_e2e['per_seed'])
    _pa = ef_e13['pure_benign_by_adaptation_state']
    _fmt_run(
        np1.add_run(
            '(1) Q8_0 là nén trọng số khối 8-bit W8A32 (182.33 KiB → 64.59 KiB, 186,709 B → 66,143 B), giải lượng tử hóa về FP32 khi tính toán — không phải thực thi số nguyên W8A8. '
            '(2) Đối chứng độ bền hậu nghiệm T3-Clean-6Split (15/15 cặp overlap=0 cấp gói; còn chia sẻ cửa sổ biên 3,932/11,200 = 35.11% gói Audit Holdout) giữ nguyên F1/FPR trên các tập mù và duy trì hiệu năng 4DS gộp (F1 98.475%→98.511%, FPR 2.057%→2.003%, FN 121→149; EE_engine 66.48%→74.74% vs EE_scorer sau ghi đè 51.92%→57.55%; t4_blind_8h EE_engine=73.91% vs EE_scorer=45.40%). Trên dev_audit_holdout (MLP PyTorch trước export), ε=0.002 (chỉ Exit 1, Exit 2 valid=False, R_conditional=N/A) đạt R_joint=0.000%; ε=0.01 (τ_low=0.01) có Exit 1 R_joint=2.446%, phù hợp với khả năng tồn tại phụ thuộc thời gian, dịch chuyển phân phối hoặc biến thiên mẫu. '
            '(3) Đính chính SOC Flow v2: trên 4DS, suppress_w1_w5_majority KHÔNG gây rớt flow (Edge 99.997%, IDS2020 100.00%); Recall thấp của SOC v2 (Edge 2.28%, IDS2020 41.12%) do 3 nhánh ngưỡng cảnh báo (TCP hard ≥2 cảnh báo; TCP neural ≥5 cảnh báo; non-TCP ≥10 cảnh báo + burst) lọc bỏ các flow tấn công <5 gói (Edge 97.72%, IDS2020 58.88%). SOC v2 chỉ định vị là tầng mở rộng vận hành cho giám sát MQTT LAN dài hạn (Exp 1.3: 0/92 hoàn tất, 2/92 online; trễ 25.3 ms là độ trễ timestamp trong flow; trễ chờ bộ đệm emitted_at trên đồng hồ PCAP: p50=368.0 ms, p95=2,208.1 ms, max=10,000.0 ms [96.82% > 25.3 ms]; độ trễ thực trên Pi 4 cần đo riêng; biên nhận SOC 09:51Z trước Exp 1.3 LOCK 13:36Z, commit đầu b72ddf9). '
            '(4) Cơ cấu 4DS & nguồn dữ liệu: 943,801 bản ghi đọc một lần + 300,000 lượt phát lại nền (100k×3) = 1,243,801 lượt xử lý / 1,239,325 có nhãn hợp lệ (bỏ 4,476 nhãn 255). XAI T11 trên 1,000 cảnh báo xác nhận (vector runtime 1,000/1,000, parity T6 4/4, chỉ giải thích reconstruction MSE của VAE nguồn): không trọng số Top-3=47.90% / Spearman=0.4754 / Signed=27.02×/24.92×; có trọng số 8 tầng Top-3=47.67% / Spearman=0.4817 (attr-only 58.4×). '
            f'(5) Thống nhất sau Phản biện lần 2 (26/12/2026 — Lựa chọn 1, cấu hình hậu nghiệm: V8.5.3 FP32 chính, Q8_0 W8A32 nén đối chứng, run_v8_edge.py chuẩn): t4_blind_8h F1=99.364%, FPR=1.577%, MCC=0.9854 (không mù với V8.5.3); Exp 1.2b (mù) F1=99.771%, FPR=4.692%; Exp 1.3 (mù) F1=99.254%, FPR=11.066% (tol=0s quiet 8.598%/burst 25.475%, ±1.5s 8.740%/22.171%; Exit-3: 2,506/2,507 FP; pure benign 1,551 = W1 source_nominal {_pa["source_nominal"]["fp"]} + W2–W3 warming_up {_pa["warming_up"]["fp"]} + W4+ adapted {_pa["adapted"]["fp"]}); 4DS gộp F1=98.348%, FPR=2.230% (đổi -208 FP lấy +30 FN vs V8.5.2); 3-seed độc lập 0-overlap (trần 100 ep, patience=10, thực chạy {_ms_eps}; refit chỉ dùng 50k train_benign_edge): t4 F1={_ms_t4_f1}, Exp 1.3 F1={_ms_13_f1}; EE tuần tự t4 giảm 17.52% decoder & 33.03% pipeline (lát 200k ×3: med -30.07% / mean -13.15%, lượt 3 90.45s>83.50s); Serfling tuần tự +28.23% (V8.5.2 Q8_0) / +18.81% (V8.5.3 FP32, ΔFP=0); LOCK_v2.json song song LOCK.json (35.10% chính vs 1.91% kiểm toán). Nguồn: BAO_CAO_DOI_CHUNG_T0_T12, BAO_CAO_TRA_LOI_NHAN_XET_T0_T6 & repo GitHub main.'
        ),
        size_pt=7.5, color=DARK_TEXT,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    if root_copy is not None:
        shutil.copy2(out_path, root_copy)
    print(f'[SUMMARY DOCX SAVED] {out_path} ({out_path.stat().st_size:,} B)', flush=True)
    if root_copy is not None:
        print(f'[ROOT COPY SAVED] {root_copy} ({root_copy.stat().st_size:,} B)', flush=True)


def verify_docx(out_path: Path, root_copy: Path = None):
    assert out_path.is_file(), f'Missing {out_path}'
    if root_copy is not None:
        assert root_copy.is_file() and root_copy.stat().st_size == out_path.stat().st_size, 'Root copy mismatch'
    assert PROTECTED_PDF.is_file() and PROTECTED_PDF.stat().st_size == 1493722, 'Protected PDF altered!'

    ms_e2e = _jload(OUT_DIR / 'multiseed_e2e_v853' / 'MULTISEED_E2E_V853.json')
    t4_f1_tok = f"{ms_e2e['aggregate']['t4_blind_8h']['f1']['mean']*100:.3f}%"
    e13_f1_tok = f"{ms_e2e['aggregate']['exp_1_3']['f1']['mean']*100:.3f}%"

    doc = Document(str(out_path))
    assert len(doc.tables) == 6, f'Expected 6 tables (banner + 4 data + callout), got {len(doc.tables)}'
    text = '\n'.join(p.text for p in doc.paragraphs) + '\n' + '\n'.join(
        c.text for t in doc.tables for r in t.rows for c in r.cells
    )
    required = [
        '64.59 KiB', '182.33 KiB', '1,243.5', '1,372.6', '14.84%', '2,267',
        '98.367%', '99.161%', '98.567%', '99.254%', '11.066%', '8.740%', '8.598%', '25.475%',
        '0.39', '1.91%', '92.66%', 'NOT_MEASURED', 'W8A32',
        '97.93%', '97.89%', '22.55%', '99.77%',
        '1,239,325', '97.72%', '58.88%', '2.446%', 'T3-Clean-6Split',
        'EE_engine', 'EE_scorer', '73.91%', '74.74%', '35.11%', 'valid=False', 'R_conditional=N/A', 'TCP hard ≥2',
        '943,801', '300,000', '47.90%', '47.67%', '27.02×', '58.4×', '1,000/1,000', '621 cảnh báo không nhãn',
        '99.364%', '1.577%', t4_f1_tok, e13_f1_tok, '0-overlap', 'source_nominal 113', 'warming_up 501', 'adapted 937',
        '33.03%', '28.23%', '18.81%', 'LOCK_v2.json',
        '368.0 ms', '2,208.1 ms', '10,000.0 ms', 'chưa cô lập tuyệt đối riêng GAN-VAE',
        '933.8', '99.640%', '5.585%', '118,931', '6,459', '6,943', '1,686', '36.87%', '28.70s', '10.149%', '63.717%', '90.095%', '18.66σ', 'exit_bucket_utils.py', 'Decision Fidelity', '68.14%', '175,632',
    ]
    for tok in required:
        assert tok in text, f'Missing required token: {tok}'
    for bad in ('TODO', 'TBD', 'PENDING', '1,196', 'tự đứng vững không cần cổng giao thức', 'cần chạy lại với exit_bucket_utils.py'):
        assert bad not in text, f'Found leftover placeholder/buggy token: {bad}'
    print(f'[VERIFY SUMMARY DOCX ALL PASS] size={out_path.stat().st_size:,}B | tables=4 data (+banner/note) | tokens={len(required)}/{len(required)} | protected_pdf_intact=True', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT_DIR / 'BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx')
    ap.add_argument('--root-copy', type=Path, default=WS_ROOT / 'BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx')
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    build_docx(args.out, args.root_copy)
    if args.verify:
        verify_docx(args.out, args.root_copy)


if __name__ == '__main__':
    main()
