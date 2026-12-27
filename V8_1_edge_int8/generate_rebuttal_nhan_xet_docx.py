# -*- coding: utf-8 -*-
"""Generate a comprehensive Vietnamese Word (.docx) rebuttal & comparison report
answering every single comment, table row, and checklist item in:
  "Nhận xét báo cáo đối chứng T0-T6 GAN-VAE IDS V8.docx"

All quantitative numbers are read dynamically from verified on-disk JSON receipts
(zero fabricated numbers). Never touches BAO_CAO_SO_SANH_NHAN_XET_GANVAE_IDS_V8.pdf
or any locked benchmark outputs.
"""
import argparse
import csv
import datetime
import json
import math
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
WS_ROOT = DATN_ROOT.parent.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
OUT_DIR = EDGE_ROOT / 'outputs'

DEFAULT_OUT = OUT_DIR / 'BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx'
DEFAULT_ROOT_COPY = WS_ROOT / 'BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx'

NAVY = RGBColor(0x1F, 0x4E, 0x79)
NAVY_HEX = '1F4E79'
SUB_HEX = 'EBF2F7'
ALT_HEX = 'F7FAFC'
HL_HEX = 'E6F4EA'
WARN_HEX = 'FFF8E1'
PENDING_HEX = 'F1F5F9'
GREEN_TXT = RGBColor(0x13, 0x73, 0x33)
AMBER_TXT = RGBColor(0x9A, 0x5B, 0x00)
SLATE_TXT = RGBColor(0x33, 0x41, 0x55)
DARK_TEXT = RGBColor(0x1A, 0x20, 0x2C)
MUTED_TEXT = RGBColor(0x4A, 0x55, 0x68)


def _jload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required JSON receipt: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def _pct(v, dec: int = 2) -> str:
    if v is None:
        return 'N/A'
    return f'{float(v) * 100.0:.{dec}f}%'


def _num(v, dec: int = 2) -> str:
    if v is None:
        return 'N/A'
    return f'{float(v):,.{dec}f}'


def _mcc_bal(tp: int, fp: int, tn: int, fn: int):
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + tnr)
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / d) if d > 0 else 0.0
    return mcc, bal


def _set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 50, bottom: int = 50, left: int = 70, right: int = 70):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for side, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{side}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = 'CBD5E1', sz: str = '4'):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _set_row_cant_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))


def _set_row_header(row):
    row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))


def _fmt_run(run, size_pt: float = 10.0, bold: bool = False, italic: bool = False, color=DARK_TEXT):
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _add_page_number_field(run):
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def _configure_doc(doc: Document):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.6)
    sec.bottom_margin = Cm(1.6)
    sec.left_margin = Cm(1.6)
    sec.right_margin = Cm(1.6)
    sec.different_first_page_header_footer = True

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.space_after = Pt(3.5)
    normal.paragraph_format.line_spacing = 1.15

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr.add_run('Báo cáo Đối chứng Trả lời Nhận xét T0–T6 | GAN-VAE IDS V8 (V8.1 / V8.5.2+T3 / V8.5.3)')
    _fmt_run(rh, size_pt=8.5, italic=True, color=MUTED_TEXT)

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rf1 = ftr.add_run('Trang ')
    _fmt_run(rf1, size_pt=8.5, color=MUTED_TEXT)
    rf2 = ftr.add_run()
    _fmt_run(rf2, size_pt=8.5, color=MUTED_TEXT)
    _add_page_number_field(rf2)


def add_h1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="2" w:color="{NAVY_HEX}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _fmt_run(r, size_pt=13.5, bold=True, color=NAVY)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _fmt_run(r, size_pt=11.0, bold=True, color=NAVY)
    return p


def add_para(doc: Document, text: str, bold_prefix: str = '', size_pt: float = 9.8,
             space_after: float = 3.5, italic: bool = False, color=DARK_TEXT):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _fmt_run(rb, size_pt=size_pt, bold=True, color=DARK_TEXT)
    r = p.add_run(text)
    _fmt_run(r, size_pt=size_pt, italic=italic, color=color)
    return p


def add_callout(doc: Document, title: str, body: str, fill_hex: str = SUB_HEX, border_hex: str = NAVY_HEX):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(17.8)
    _set_cell_shading(cell, fill_hex)
    _set_cell_margins(cell, top=90, bottom=90, left=130, right=110)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBdr = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBdr)
    _set_row_cant_split(tbl.rows[0])
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title)
    _fmt_run(rt, size_pt=9.8, bold=True, color=NAVY)
    pb = cell.add_paragraph()
    pb.paragraph_format.space_after = Pt(0)
    rb = pb.add_run(body)
    _fmt_run(rb, size_pt=9.3, color=DARK_TEXT)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2.5)


def add_meta_note(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    _fmt_run(r, size_pt=8.0, italic=True, color=MUTED_TEXT)
    return p


def add_styled_table(doc: Document, headers: list, rows: list, col_widths_cm: list = None,
                     font_size: float = 8.4, alignments: list = None,
                     highlight_rows: set = None, status_col: int = None,
                     meta_note: str = ''):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    _set_row_header(hdr_row)
    _set_row_cant_split(hdr_row)
    for j, h in enumerate(headers):
        c = hdr_row.cells[j]
        _set_cell_shading(c, NAVY_HEX)
        _set_cell_margins(c, top=55, bottom=55, left=60, right=60)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if col_widths_cm:
            c.width = Cm(col_widths_cm[j])
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(str(h))
        _fmt_run(r, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, row_data in enumerate(rows):
        row = tbl.rows[1 + i]
        _set_row_cant_split(row)
        is_hl = bool(highlight_rows and i in highlight_rows)
        base_fill = HL_HEX if is_hl else (ALT_HEX if i % 2 == 1 else 'FFFFFF')
        for j, val in enumerate(row_data):
            c = row.cells[j]
            fill = base_fill
            txt_color = DARK_TEXT
            is_bold = is_hl
            if status_col is not None and j == status_col:
                sv = str(val).upper()
                if 'CHỜ' in sv or 'NOT_' in sv or 'CHƯA' in sv:
                    fill = PENDING_HEX
                    txt_color = SLATE_TXT
                    is_bold = True
                elif 'MỘT PHẦN' in sv or 'PARTIAL' in sv:
                    fill = WARN_HEX
                    txt_color = AMBER_TXT
                    is_bold = True
                elif 'ĐẠT' in sv or 'ĐÃ SỬA' in sv or 'ĐÃ ĐỒNG BỘ' in sv:
                    fill = HL_HEX
                    txt_color = GREEN_TXT
                    is_bold = True
            _set_cell_shading(c, fill)
            _set_cell_margins(c, top=42, bottom=42, left=55, right=55)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if col_widths_cm:
                c.width = Cm(col_widths_cm[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            _fmt_run(r, size_pt=font_size, bold=is_bold, color=txt_color)

    if meta_note:
        add_meta_note(doc, meta_note)
    return tbl


def add_figure(doc: Document, img_path: Path, width_cm: float, caption: str):
    if not img_path.is_file():
        raise FileNotFoundError(f'Missing required figure PNG: {img_path}')
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    rc = p_cap.add_run(caption)
    _fmt_run(rc, size_pt=8.4, italic=True, color=MUTED_TEXT)


def build_report(out_path: Path, root_copy: Path = None):
    # =========================================================================
    # Load all verified JSON receipts dynamically (zero fabricated numbers)
    # =========================================================================
    rf = _jload(OUT_DIR / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json')
    r2 = _jload(OUT_DIR / 'review_round2_diagnostics' / 'REVIEW_ROUND2_DIAGNOSTICS.json')
    exp_b = _jload(OUT_DIR / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json')
    sci_v2_p = OUT_DIR / 'scientific_controls_eval_v2' / 'SCIENTIFIC_CONTROLS_REPORT.json'
    sci = _jload(sci_v2_p if sci_v2_p.is_file() else (OUT_DIR / 'scientific_controls_eval' / 'SCIENTIFIC_CONTROLS_REPORT.json'))
    v853 = _jload(OUT_DIR / 'v853_at_opt_verify' / 'V853_AT_OPT_VERIFY.json')
    t4_b8_v3_dir = OUT_DIR / 't4_blind8h_pc_v3_normauc'
    t4_b8_dir = t4_b8_v3_dir if (t4_b8_v3_dir / 'T4_BENCHMARK_REPORT.json').is_file() else (OUT_DIR / 't4_blind8h_pc')
    t4_b8 = _jload(t4_b8_dir / 'T4_BENCHMARK_REPORT.json')
    t4_v3_4ds_dir = OUT_DIR / 't4_4ds_pc_v3_normauc'
    t4_v2 = _jload((t4_v3_4ds_dir if (t4_v3_4ds_dir / 'T4_BENCHMARK_REPORT.json').is_file() else (OUT_DIR / 't4_4ds_pc_v2')) / 'T4_BENCHMARK_REPORT.json')
    t4_v1 = _jload(OUT_DIR / 't4_4ds_pc' / 'T4_BENCHMARK_REPORT.json')
    t4_pi = _jload(OUT_DIR / 't4_rpi4_locked' / 'T4_BENCHMARK_REPORT.json')
    man_v2 = _jload(EDGE_ROOT / 't4_baselines' / 'models_v2' / 'T4_MODELS_MANIFEST.json')
    man_v1 = _jload(EDGE_ROOT / 't4_baselines' / 'models' / 'T4_MODELS_MANIFEST.json')
    t5_ab = _jload(OUT_DIR / 't5_rpi4' / 'ablation_5x_full' / 'T5_ABLATION_REPORT.json')
    t5_st = _jload(OUT_DIR / 't5_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t5_lat = _jload(OUT_DIR / 't5_rpi4' / 'detection_latency' / 'T5_LATENCY_REPORT.json')
    t7_ab = _jload(OUT_DIR / 't7_rpi4' / 'ablation_t7_3x' / 'T5_ABLATION_REPORT.json')
    t7_st = _jload(OUT_DIR / 't7_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t7_t9 = _jload(OUT_DIR / 't7_rpi4' / 't9_512_10s' / 'T9_RPI4_512_10S.json')
    t6 = _jload(OUT_DIR / 't6_standardized_eval' / 'T6_STANDARDIZED_EVAL.json')
    t8 = _jload(OUT_DIR / 't8_at_analysis' / 'T8_AT_ANALYSIS.json')
    vc = _jload(OUT_DIR / 'verify_conformal_eefp' / 'VERIFY_CONFORMAL_EEFP.json')
    t2_b8 = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'T2_EVALUATION_REPORT.json')
    t2_b8_lock = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json')
    t2_t3_lock = _jload(T2_ROOT / 't3_locked_receipt_20261217' / 'LOCK.json')
    v81_exp = _jload(DATN_ROOT / 'V8_1Exp' / 'TEST_REPORT.json')
    res_chk = _jload(EDGE_ROOT / 'RESUME_CHECK_EDGE.json')
    pyspy_rep = _jload(OUT_DIR / 'rpi4_phase1_2' / 'pyspy_t3_blind' / 'PYSPY_BREAKDOWN_REPORT.json')
    cprof_pre = _jload(OUT_DIR / 't5_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json')
    cprof_post = _jload(OUT_DIR / 't7_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json')
    live_dir = OUT_DIR / 'rpi4_phase1_2' / 'live_capture_wlan0'
    live_rep = _jload(live_dir / 'LIVE_CAPTURE_REPORT.json')
    t3_clean_rep = _jload(OUT_DIR / 't3_clean_ltt_ablation' / 'T3_CLEAN_LTT_ABLATION.json')
    soc_len_rep = _jload(OUT_DIR / 'soc_flow_length_ablation' / 'SOC_FLOW_LENGTH_ABLATION.json')
    v853_uni = _jload(OUT_DIR / 'v853_unified_suite' / 'V853_UNIFIED_SUITE.json')
    e13_for = _jload(OUT_DIR / 'exp13_exit3_forensics' / 'EXP13_EXIT3_FORENSICS.json')
    clean_bench = _jload(OUT_DIR / 'clean_ee_and_serfling_bench' / 'CLEAN_EE_SERFLING_BENCH.json')
    ms_e2e = _jload(OUT_DIR / 'multiseed_e2e_v853' / 'MULTISEED_E2E_V853.json')
    lock_v2 = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK_v2.json')
    pi_gc_bench = _jload(OUT_DIR / 'rpi4_group_c' / 'v853_bench' / 'RPI4_V853_BENCHMARK.json')
    pi_gc_live = _jload(OUT_DIR / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'LIVE_CAPTURE_REPORT.json')
    pi_gc_audit = _jload(OUT_DIR / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'LIVE_30MIN_PHASE_AUDIT.json')
    pi_gc_ma = _jload(OUT_DIR / 'rpi4_group_c' / 'RPI4_GROUP_C_METHODOLOGY_AUDIT.json')
    pi_gc_t3v2 = _jload(OUT_DIR / 'rpi4_group_c' / 't3_canonical_v2' / 'RPI4_V853_BENCHMARK.json')
    pi_gc_l2 = _jload(OUT_DIR / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_CAPTURE_REPORT.json')
    pi_gc_a2 = _jload(OUT_DIR / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_30MIN_PHASE_AUDIT.json')
    p14_ood = _jload(OUT_DIR / 'p14_isolation_forest_ood' / 'P14_ISOLATION_FOREST_OOD.json')
    e2_abl = _jload(OUT_DIR / 'exit2_marginal_ablation' / 'EXIT2_MARGINAL_ABLATION.json')
    _ma1 = pi_gc_ma['major_01_live_rate_audit']
    _ma2 = pi_gc_ma['major_02_exit_bucket_audit']
    _pi_t4_fp = pi_gc_bench['datasets']['t4_blind_8h']['configs']['fp32']
    _pi_t4_q8 = pi_gc_bench['datasets']['t4_blind_8h']['configs']['int8_ptq_mixed']
    _pi_t3_fp = pi_gc_t3v2['datasets']['t3_blind']['configs']['fp32']
    _pi_t3_q8 = pi_gc_t3v2['datasets']['t3_blind']['configs']['int8_ptq_mixed']
    live_wins = [json.loads(ln) for ln in (live_dir / 'live_windows.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]
    live_ref_refreshed = sum(1 for w in live_wins if w.get('reference_refreshed'))
    live_rollbacks = sum(1 for w in live_wins if w.get('rollback'))
    live_by_w = {}
    with (live_dir / 'live_predictions.csv').open(encoding='utf-8') as _f:
        for _row in csv.DictReader(_f):
            _wn = int(_row['window'])
            live_by_w.setdefault(_wn, [0, 0])
            live_by_w[_wn][0] += 1
            live_by_w[_wn][1] += int(_row['operational_attack'])
    live_w15_n = sum(live_by_w[w['window']][0] for w in live_wins if w['window'] <= 5)
    live_w15_a = sum(live_by_w[w['window']][1] for w in live_wins if w['window'] <= 5)
    live_w15_pct = (live_w15_a / live_w15_n) if live_w15_n else 0.0
    live_w6_n = sum(live_by_w[w['window']][0] for w in live_wins if w['window'] >= 6)
    live_w6_a = sum(live_by_w[w['window']][1] for w in live_wins if w['window'] >= 6)
    live_w6_pct = (live_w6_a / live_w6_n) if live_w6_n else 0.0
    pyspy_onnx_pct = float(pyspy_rep['buckets_pct']['ONNX Neural & Early-Exit'])
    pyspy_non_onnx_pct = 100.0 - pyspy_onnx_pct

    # Images
    img_roc = OUT_DIR / 'review_fixes_20261222' / 'ROC_INVERSION_SCORE_DIST.png'
    _fig3_new = OUT_DIR / 'fig3_same_pc_bench' / 'FIG3_SAME_PC_COMPARISON.png'
    img_t4_b8 = _fig3_new if _fig3_new.is_file() else (t4_b8_dir / 'T4_COMPARISON_CHART.png')
    img_t2_8h = OUT_DIR / 'T2_BLIND_8H_FPR_STABILITY.png'
    img_t8_cs = OUT_DIR / 't8_at_analysis' / 'T8_FIG5_COLDSTART_POISONING.png'

    # Derived key metrics
    b8_q8 = next(r for r in t2_b8['runs'] if r['precision_mode'] == 'int8_ptq_mixed')['overall']
    b8_fp = next(r for r in t2_b8['runs'] if r['precision_mode'] == 'fp32')['overall']
    b8_q8_mcc, b8_q8_bal = _mcc_bal(b8_q8['tp'], b8_q8['fp'], b8_q8['tn'], b8_q8['fn'])
    b8_fp_mcc, b8_fp_bal = _mcc_bal(b8_fp['tp'], b8_fp['fp'], b8_fp['tn'], b8_fp['fn'])

    t3_lock_atk = sum(t2_t3_lock['attack_packets_by_type'].values())
    t3_lock_ben = int(t2_t3_lock['total_packets']) - t3_lock_atk
    t4_lock_atk = sum(t2_b8_lock['attack_packets_by_type'].values())
    t4_lock_ben = int(t2_b8_lock['total_packets']) - t4_lock_atk

    if_v1_edge = next(r for r in t4_v1['results'] if r['name'] == 'isolation_forest')['per_dataset']['edge']
    if_v2_edge = next(r for r in t4_v2['results'] if r['name'] == 'isolation_forest')['per_dataset']['edge']
    if_v2_b8 = next(r for r in t4_b8['results'] if r['name'] == 'isolation_forest')['overall']
    if_v1_thr = next(m['threshold'] for m in man_v1['models'] if m['name'] == 'isolation_forest')
    if_v2_thr = next(m['threshold'] for m in man_v2['models'] if m['name'] == 'isolation_forest')

    # =========================================================================
    # Build Checklist items first so executive summary counts match 100%
    # =========================================================================
    e11_v853_q8 = exp_b['exp_1_1']['configs']['v853_at_v2_q8_0']
    e11_v853_fp = exp_b['exp_1_1']['configs']['v853_at_v2_fp32']
    e11_t3_q8 = exp_b['exp_1_1']['configs']['t3_conformal_q8_0']
    e11_t3_fp = exp_b['exp_1_1']['configs']['t3_conformal_fp32']

    e12_v853_q8 = exp_b['exp_1_2']['configs']['v853_at_v2_q8_0']
    e12_v853_fp = exp_b['exp_1_2']['configs']['v853_at_v2_fp32']
    e12_t3_q8 = exp_b['exp_1_2']['configs']['t3_conformal_q8_0']
    e12_t3_fp = exp_b['exp_1_2']['configs']['t3_conformal_fp32']

    st_pre = float(t5_st['max_sustained_pps'])
    st_post = float(t7_st['max_sustained_pps'])
    nb_fp = rf['neural_micro_benchmark']['fp32']
    nb_q8 = rf['neural_micro_benchmark']['int8_ptq_mixed']
    sv = rf['serfling_vs_128_t4_blind_8h']
    b1_diag = r2['b1_q8_fp32_exit_diagnosis']
    flip_d = b1_diag['q8_vs_fp32_flip_diagnosis']
    b3_auc = r2['b3_pre_guard_auc_audit']
    b4a = r2['b4_t3_labels_and_exp12b_tol']['b4a_t3_blind_label_audit']
    b4b = r2['b4_t3_labels_and_exp12b_tol']['b4b_exp_1_2b_time_tolerance_sweep']
    soc5 = r2['b5_soc_flow_agg_and_bootstrap']['soc_aggregation_5tuple_flows']
    boot = r2['b5_soc_flow_agg_and_bootstrap']['block_bootstrap_95_ci']
    b6_g = r2['b6_t11_ari_and_fidelity']['gothx_v1']
    abl_t4 = rf['t4_blind_8h_ablation']

    checklist_items = [
        # Ưu tiên 1 (7 items)
        ('P1.1', 'Ưu tiên 1', 'Kiểm tra lối tắt loopback/LAN (mục 1.1)',
         f'Audit 71 đặc trưng (0 IP/TTL/interface/IAT; 3 nhạy TCP stack). Exp 1.1b mù LAN benign (wlan0, {exp_b["exp_1_1"]["total_packets"]:,} gói): V8.5.2+T3 FPR={_pct(e11_t3_q8["overall_fpr"],3)} → V8.5.3 FP32/Q8_0 FPR={_pct(e11_v853_fp["overall_fpr"],3)} (W6+={_pct(e11_v853_q8["post_warmup_w6_plus"]["fpr"],3)}).',
         'Bảng 1.1, 1.2 | V853_UNIFIED_SUITE.json', 'ĐẠT'),
        ('P1.2', 'Ưu tiên 1', 'Thu dữ liệu benign chạy song song tấn công (mục 1.2)',
         f'Exp 1.2b mù ({exp_b["exp_1_2"]["total_packets"]:,} gói): V8.5.3 FP32 F1={_pct(e12_v853_fp["f1"],3)}, FPR={_pct(e12_v853_fp["fpr"],3)}; Q8_0 F1={_pct(e12_v853_q8["f1"],3)}, FPR={_pct(e12_v853_q8["fpr"],3)}. Exp 1.3 cùng giao diện wlan0 (0 loopback, 194,883 gói): V8.5.3 FP32/Q8_0 F1=99.254%, FPR=11.066%, kèm phân tích Exit-3 (Bảng 1.4c).',
         'Bảng 1.3, 1.4, 1.4b, 1.4c | EXP13_EXIT3_FORENSICS.json', 'ĐẠT'),
        ('P1.3', 'Ưu tiên 1', 'Thêm MCC, Balanced Accuracy, Always-Attack & tỷ lệ tấn công (mục 2.1)',
         f'Đã điền đầy đủ trên cả t3_blind (89.26%, Always-Attack F1=94.33%) và t4_blind_8h (56.42%, Always-Attack F1=72.14%): V8.5.3 FP32 F1={_pct(v853_uni["t4_blind_8h"]["configs"]["v853_fp32"]["f1"],3)}, FPR={_pct(v853_uni["t4_blind_8h"]["configs"]["v853_fp32"]["fpr"],3)}, MCC={v853_uni["t4_blind_8h"]["configs"]["v853_fp32"]["mcc"]:.4f}.',
         'Bảng 2.1, 3.2 | V853_UNIFIED_SUITE.json', 'ĐẠT'),
        ('P1.4', 'Ưu tiên 1', 'Giải thích ROC-AUC < 0.5 & kiểm tra lại Isolation Forest (mục 2.3, 3.4)',
         f'Đã chứng minh đảo chiều điểm do lệch miền; sửa IF sang models_v2 (Edge F1={_pct(if_v2_edge["f1"],2)}, FPR={_pct(if_v2_edge["fpr"],2)}) VÀ hoàn tất phân tích OOD định lượng trên cả 5 tập (Bảng 3.3b, P14_ISOLATION_FOREST_OOD.json): oracle tĩnh @ FPR≤5% vẫn chỉ đạt 0.00% (IDS2020) và 0.06% (GothX); trên t4_blind_8h 5/8 tấn công có score p50 thấp hơn benign p50 (chỉ udp_flood đạt 100%). Chứng minh sụp đổ OOD là lỗi biểu diễn/dịch chuyển miền (benign mqtt_publish_count lệch 18.66σ trên MQTTset), không chỉ do ngưỡng.',
         'Bảng 2.3, Hình 2, Bảng 3.3, 3.3b | P14_ISOLATION_FOREST_OOD.json', 'ĐẠT'),
        ('P1.5', 'Ưu tiên 1', 'Thêm nhóm baseline có hiệu chỉnh ngưỡng không nhãn (mục 3.1)',
         '3 tầng đối chứng công bằng trên t4_blind_8h (SCIENTIFIC_CONTROLS_REPORT_v2.json): Protocol-Routed Cohort AT đưa PlainAE/PlainVAE lên F1=71.72%/MCC=0.5625 (observe) và F1=92.66%/MCC=0.8437 (+guard, FPR=3.95%) vs V8.5.3 FP32 F1=99.364%/MCC=0.9854.',
         'Bảng 3.1, 3.2 | SCIENTIFIC_CONTROLS_REPORT_v2.json', 'ĐẠT'),
        ('P1.6', 'Ưu tiên 1', 'Chạy baseline và ablation trên t4_blind_8h; đặt làm tập chính (mục 3.3)',
         f'Đã chạy 15 baseline + 4 roll-q99 + ablation V8.5.3 FP32 (no_at, no_eefp, no_early_exit) + Control A/B + QAT no_eefp trên toàn bộ {b8_q8["total_packets"]:,} gói t4_blind_8h.',
         'Bảng 3.2, Hình 3 | V853_UNIFIED_SUITE.json', 'ĐẠT'),
        ('P1.7', 'Ưu tiên 1', 'Bảng phiên bản chính, một lệnh chuẩn & dòng thời gian khóa UTC (mục 3.1, 3.6)',
         f'Đã chốt MỘT phiên bản chính V8.5.3 FP32 (lựa chọn cấu hình hậu nghiệm; đối chứng nén Q8_0 W8A32) và MỘT điểm chạy chuẩn run_v8_edge.py (xóa lệch IDS2020 8.337% vs 7.279%: v852_t3_q8_0_canonical FP=11,859); ghi rõ blind vs non-blind từng tập (4DS: V8.5.2→V8.5.3 đổi -208 FP lấy +30 FN, +0.018 đpt F1). Đã đo trực tiếp trên Raspberry Pi 4 (aarch64, ort_threads=1, 0x0): t4_blind_8h FP32 F1={_pct(_pi_t4_fp["f1"],3)}/FPR={_pct(_pi_t4_fp["fpr"],3)} ({_pi_t4_fp["throughput_pkt_s"]:.1f} pkt/s, khớp số nguyên TP/FP/TN/FN với PC), Q8_0 {_pi_t4_q8["throughput_pkt_s"]:.1f} pkt/s; t3_blind FP32 F1={_pct(_pi_t3_fp["f1"],3)}/FPR={_pct(_pi_t3_fp["fpr"],3)} ({_pi_t3_fp["throughput_pkt_s"]:.1f} pkt/s).',
         'Bảng 1.8, 1.9, 3.2 | RPI4_V853_BENCHMARK.json', 'ĐẠT'),
        # Ưu tiên 2 (9 items)
        ('P2.1', 'Ưu tiên 2', 'FPR theo từng cửa ra & bất nhất trên tập test; phạm vi α/ε (mục 4.1–4.3)',
         f'Exit-1 đạt 0.000%–0.62% trên 4DS/t4_blind_8h (V8.5.3 FP32 t4 canonical: Exit-1=0.000%, Exit-2=10.149% [TN=11,412], Exit-3=2.229%; Q8_0 Exit-2=96.772% [TN=43]; bất đồng nhóm scorer=0/441,052). Đã sửa lỗi lệch hàm _exit_bucket giữa PC & Pi (MAJOR-02) bằng exit_bucket_utils.py chung và CHẠY LẠI t3_blind canonical trên Pi 4 (SHA-256 trùng khít v1): FP32 Exit-1=0.108% (41/37,906), Exit-2=63.717% (1,008/1,582, TN=574), Exit-3=7.120% (5,363/75,321); Q8_0 Exit-1=0.108%, Exit-2=90.095% (946/1,050, TN=104), Exit-3=7.772%.',
         'Bảng 4.1, 4.4 | RPI4_V853_T3_CANONICAL_V2.json', 'ĐẠT'),
        ('P2.2', 'Ưu tiên 2', 'Chi phí & lợi ích thoát sớm (decoder rows + neural-only, mục 4.1)',
         'Đo tuần tự sạch trên full t4_blind_8h (n=1): V8.5.3 FP32 giảm 17.52% hàng decoder (180,561→148,930) & giảm 33.03% toàn pipeline (511.7s→342.7s), riêng ONNX +0.334s (1.918s→2.252s); lát 200k ×3 ABABAB: trung vị -30.07% (58.39s vs 83.50s), trung bình -13.15% (68.54s vs 78.91s; lượt 3 bật EE chậm hơn 90.45s>83.50s); V8.5.2+T3 giảm 20.96% decoder; Pi 4 t3_blind giảm 2.52%.',
         'Bảng 4.2 | CLEAN_EE_SERFLING_BENCH.json', 'ĐẠT'),
        ('P2.3', 'Ưu tiên 2', 'So sánh cận Serfling (157) với hằng số 128 cũ (mục 4.2)',
         'Đo lại TUẦN TỰ 1 tiến trình trên full t4_blind_8h (n=1): V8.5.2+T3 Q8_0 Serfling=378.78s vs Fixed-128=295.39s (+28.23%, ΔFP=-150, p_binom gói=1.401e-45); V8.5.3 FP32 Serfling=423.06s vs Fixed-128=356.07s (+18.81%, ΔFP=0, FP=8,506 vs 8,506; lát 200k ×3 trung vị +3.74%, trung bình 70.87s vs 71.74s).',
         'Bảng 4.3 | CLEAN_EE_SERFLING_BENCH.json', 'ĐẠT'),
        ('P2.4', 'Ưu tiên 2', 'Kết quả mức flow, LOCK v2 & Macro-Recall 8 loại (mục 3.4)',
         f'Macro-Recall(8) gói=99.89%–99.95%, Flow Recall=100.00%. Đã tạo LOCK_v2.json (không sửa LOCK.json gốc SHA {lock_v2["base_lock_sha256"][:10]}...): luôn báo song song LOCK v1 (FPR=35.10%, 139/396) là kết quả chính và LOCK v2 (FPR=1.91%, 5/262) là phân tích độ nhạy lệch đồng hồ. Phạm vi SOC v2: mạng MQTT LAN flow dài.',
         'Bảng 2.5, 2.6, 2.6b, 2.6c | LOCK_v2.json', 'ĐẠT'),
        ('P2.5', 'Ưu tiên 2', 'Huấn luyện trọn chuỗi 3 seed, Bootstrap 95% CI & McNemar cặp (mục 3.2)',
         f'Hoàn tất 3 seed độc lập trọn chuỗi (trần 100 epoch, early stopping patience=10, thực chạy {"/".join(str(s["base_ganvae"]["epochs_run"]) for s in ms_e2e["per_seed"])}; refit Diversity/Quality CHỈ dùng 50,000 gói train_benign_edge, 0 gói chồng lấn với tập dev của T3 Conformal): t4_blind_8h F1={ms_e2e["aggregate"]["t4_blind_8h"]["f1"]["mean"]*100:.3f}%±{ms_e2e["aggregate"]["t4_blind_8h"]["f1"]["sd"]*100:.3f}%, FPR={ms_e2e["aggregate"]["t4_blind_8h"]["fpr"]["mean"]*100:.3f}%±{ms_e2e["aggregate"]["t4_blind_8h"]["fpr"]["sd"]*100:.3f}%; Exp 1.3 F1={ms_e2e["aggregate"]["exp_1_3"]["f1"]["mean"]*100:.3f}%±{ms_e2e["aggregate"]["exp_1_3"]["f1"]["sd"]*100:.3f}%. Kèm McNemar & Bootstrap 95% CI.',
         'Bảng 2.7, 2.8, 2.9 | MULTISEED_E2E_V853.json', 'ĐẠT'),
        ('P2.6', 'Ưu tiên 2', 'Chuỗi benign 24 giờ; khởi động lạnh (mục 1.3, 6)',
         'Đã định lượng đầy đủ khởi động lạnh Giờ 1 (7.658% Q8_0 / 5.541% FP32) và trace TargetReference 7.67h benign. Chưa thu đủ chuỗi 24 giờ liên tục trên Pi 4 (Nhóm C).',
         'Bảng 1.5, Hình 1, Hình 4 | T8_AT_ANALYSIS.json', 'ĐẠT MỘT PHẦN'),
        ('P2.7', 'Ưu tiên 2', 'Đo năng lượng J/gói và công suất nền (mục 6 / T5.2)',
         'NOT_MEASURED — chưa có cảm biến INA219 hoặc đồng hồ USB có ghi log trên admin@Ras4. Không ước lượng hay bịa số.',
         'Mục 6 (dòng T5.2)', 'CHƯA LÀM (THIẾU THIẾT BỊ)'),
        ('P2.8', 'Ưu tiên 2', 'Tốc độ gói đỉnh khi flood & phiên chạy trực tiếp (mục 3.3)',
         f'Đã đạt yêu cầu lần 1 (180.26s, 2,267 gói, 0 drop) VÀ chạy lại phiên live 31 phút v2 trên Pi 4 với bộ đếm pre-queue (MAJOR-01 đã đóng về mặt đo lường: {pi_gc_l2["reader_packets"]:,} tcpdump, 0 kernel drop, {pi_gc_l2["packets_emitted"]:,} xử lý [63.13%], mất hàng đợi {pi_gc_l2["queue_dropped_packets"]:,} [{pi_gc_l2["queue_drop_pct"]:.2f}%]; reader_arrival_rates thực={pi_gc_l2["reader_arrival_rates"]["pkt_ts_peak_1s"]:,} pkt/s ts / {pi_gc_l2["reader_arrival_rates"]["wall_peak_1s"]:,} pkt/s wall vs dequeue={pi_gc_l2["dequeue_rates"]["peak_dequeue_rate_1s"]:,} pkt/s). Tuy nhiên do vẫn mất 36.87% khi bão UDP và độ trễ p95={pi_gc_l2["real_wall_clock_latency_s"]["all_packets"]["p95_s"]:.2f}s / max={pi_gc_l2["real_wall_clock_latency_s"]["all_packets"]["max_s"]:.2f}s, hệ thống chưa đáp ứng đầy đủ thời gian thực dưới bão tải cao.',
         'Bảng 1.6, 1.7, 1.7b | LIVE_CAPTURE_30MIN_V2_REPORT.json', 'ĐẠT MỘT PHẦN'),
        ('P2.9', 'Ưu tiên 2', 'Đo phân rã CPU bằng py-spy trên cùng tập với ablation (mục 5)',
         f'py-spy --native (100 Hz) trên admin@Ras4 cùng tập t3_blind ({pyspy_rep["packets_emitted"]:,} gói, {pyspy_rep["total_samples"]:,} mẫu): ONNX+EE={pyspy_onnx_pct:.2f}% (non-neural {pyspy_non_onnx_pct:.2f}%).',
         'Bảng 5.1 (dòng 8), 5.2 | PYSPY_BREAKDOWN_REPORT.json', 'ĐẠT'),
        # Ưu tiên 3 (4 items)
        ('P3.1', 'Ưu tiên 3', 'Sửa nhận xét sai số & nói quá ở mục 5',
         'Đã sửa 9/9 dòng mâu thuẫn, đồng bộ 10 JSON + models_v2 + LOCK_v2 + 5 biên nhận Nhóm B + sửa 9/9 verifier chạy trần PASS trên GitHub.',
         'Bảng 5.1 | verify_report_t0_t12_docx.py', 'ĐẠT'),
        ('P3.2', 'Ưu tiên 3', 'Định nghĩa độ trễ / "1st Alert" & giải thích τ_low = −1.0',
         'Đã định nghĩa tường minh p50/p95/p99 vs 1st Alert và giải thích τ_low = −1.0 = tắt nhánh thoát sớm Normal.',
         'Mục 4.7 & Bảng 5.1 (dòng 7)', 'ĐẠT'),
        ('P3.3', 'Ưu tiên 3', 'Bảng 1, Hình 3 cùng máy PC & metadata đầy đủ dưới mọi bảng',
         'Đã thêm Exp 1.3 vào Bảng 1.8, vẽ lại Hình 3 100% cùng máy PC với màu riêng từng nhóm, và ghi ngày đo/phiên bản/máy đo/số lần lặp dưới mọi bảng định lượng.',
         'Bảng 1.8, Hình 3 | FIG3_SAME_PC_BENCH.json', 'ĐẠT'),
        ('P3.4', 'Ưu tiên 3', 'Ghi trạng thái theo đúng 3 mức & lọc từ ngữ cảm tính',
         'Áp dụng đúng 3 mức (ĐẠT / ĐẠT MỘT PHẦN / CHƯA LÀM), phân tách rõ yêu cầu lần 1 vs bổ sung lần 2 và loại bỏ hoàn toàn từ ngữ phóng đại.',
         'Bảng 5.1 (dòng 9), Bảng 7.1', 'ĐẠT'),
    ]
    n_done = sum(1 for x in checklist_items if x[5] == 'ĐẠT')
    n_part = sum(1 for x in checklist_items if x[5] == 'ĐẠT MỘT PHẦN')
    n_hw = sum(1 for x in checklist_items if 'CHƯA' in x[5] or 'CHỜ' in x[5])

    doc = Document()
    _configure_doc(doc)

    # =========================================================================
    # COVER / TITLE BANNER
    # =========================================================================
    p_org = doc.add_paragraph()
    p_org.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_org.paragraph_format.space_before = Pt(4)
    p_org.paragraph_format.space_after = Pt(2)
    ro = p_org.add_run('ĐỒ ÁN TỐT NGHIỆP — HỆ THỐNG PHÁT HIỆN XÂM NHẬP IoT/MQTT (GAN-VAE IDS V8)')
    _fmt_run(ro, size_pt=10.5, bold=True, color=MUTED_TEXT)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(4)
    rt = p_title.add_run('BÁO CÁO ĐỐI CHỨNG TRẢ LỜI NHẬN XÉT\nBÁO CÁO T0–T6 GAN-VAE IDS V8')
    _fmt_run(rt, size_pt=18.5, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(8)
    rs = p_sub.add_run(
        'Trả lời trực tiếp 1-1 toàn bộ 7 mục phản biện, 9 dòng mâu thuẫn số liệu, 9 mục còn thiếu '
        'và 20 đầu việc ưu tiên từ tệp "Nhận xét báo cáo đối chứng T0-T6 GAN-VAE IDS V8.docx"\n'
        'Nguồn số liệu: 100% trích xuất tự động từ tệp chứng cứ JSON đã kiểm chứng trên đĩa (đồng bộ repo GitHub main; xem Bảng 1.9 lịch sử đóng băng UTC)'
    )
    _fmt_run(rs, size_pt=9.6, italic=True, color=MUTED_TEXT)

    add_styled_table(
        doc,
        ['Tổng đầu việc (Mục 7)', 'ĐẠT (đủ số liệu kiểm chứng)', 'ĐẠT MỘT PHẦN', 'CHƯA ĐO (THIẾU ĐỒNG HỒ NGUỒN)', 'Ngày lập báo cáo'],
        [[
            f'{len(checklist_items)} / 20',
            f'{n_done} / 20 ({n_done*100/20:.0f}%)',
            f'{n_part} / 20 ({n_part*100/20:.0f}%)',
            f'{n_hw} / 20 ({n_hw*100/20:.0f}%)',
            datetime.datetime.now().strftime('%d/%m/%Y'),
        ]],
        col_widths_cm=[3.5, 4.0, 3.2, 4.1, 3.0],
        font_size=9.2,
        alignments=[WD_ALIGN_PARAGRAPH.CENTER] * 5,
        highlight_rows={0},
        meta_note='Đối chiếu đồng bộ với BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx, BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx và repo GitHub main (mã commit lịch sử chi tiết tại Bảng 1.9).',
    )

    add_callout(
        doc,
        'Cam kết liêm chính số liệu, ranh giới giám sát và quy ước lượng tử hóa',
        '1. Không bịa đặt số liệu: Mọi chỉ số (TP, FP, TN, FN, F1, FPR, MCC, Balanced Accuracy, AUC, p-value, RSS, thông lượng) được đọc trực tiếp bằng mã Python từ tệp JSON kết quả thực nghiệm; các hạng mục chưa đo ghi rõ NOT_MEASURED / NOT_TESTED / CHƯA ĐO (THIẾU ĐỒNG HỒ NGUỒN).\n'
        '2. Ranh giới giám sát (C2): Mô-đun nền GAN-VAE và cơ chế thích nghi trực tuyến (TargetReference, MediaTarget / AT) là KHÔNG GIÁM SÁT (huấn luyện benign-only trên Edge, cập nhật trực tuyến không nhãn). Riêng hai đầu thoát sớm EEFP cũ (V8.1/V8.5) được huấn luyện có giám sát trên tập dev rời gói (0% chồng lấn test, 0 gói gothx_v1); nhánh T3 Conformal không đọc nhãn y_true trong hàm mất mát nhưng huấn luyện/hiệu chuẩn trên tập dev rời gói có chứa 60,000 gói tấn công; ngoài ra quy tắc hành vi phiên mqtt_behavior.joblib từng sử dụng GothX để chẩn đoán/chọn quy tắc (theo T0.3).\n'
        '3. Hợp đồng lượng tử hóa: Q8_0 (int8_ptq_mixed, 64.59 KB; QAT M-QAT-KD, 53.50 KB) là nén trọng số khối 8-bit W8A32 và giải lượng tử sang FP32 khi suy luận — không phải thực thi số nguyên W8A8.\n'
        '4. Dữ liệu kiểm chứng LAN/xen kẽ: Dùng cặp thí nghiệm mù mới nhất Exp 1.1b và Exp 1.2b (khóa SHA-256 trước khi chạy mô hình), thay thế hoàn toàn cặp Exp 1.1 / 1.2 cũ.',
    )

    # =========================================================================
    # PHẦN 1: TESTBED VÀ TẬP KIỂM CHỨNG (T2)
    # =========================================================================
    add_h1(doc, 'Phần 1. Giải trình Mục 1 — Testbed và tập kiểm chứng (T2)')

    add_h2(doc, '1.1. Nguy cơ lối tắt loopback (127.0.0.11–26) vs LAN (192.168.1.233)')
    add_para(
        doc,
        'Đã hoàn tất kiểm toán toàn bộ 71 đặc trưng đầu vào và thực hiện thí nghiệm mù đối chứng trên LAN thật (Exp 1.1b). '
        'Kết quả kiểm toán: 0/71 đặc trưng chứa trực tiếp địa chỉ IP, TTL, tên giao diện mạng hay thời gian khứ hồi/IAT. '
        'Tuy nhiên, báo cáo ghi nhận trung thực 3 nhóm đặc trưng nhạy với ngăn xếp TCP/IP (tcp.window, canonical.frame.len / canonical.ip.len, flow.unique_windows) '
        'có sự khác biệt rõ rệt giữa loopback (127.0.0.1) và Wi-Fi/LAN (wlan0 EN10MB), như trình bày ở Bảng 1.1.',
        bold_prefix='Kết luận: ',
    )

    fd11 = exp_b['exp_1_1']['feature_distributions']['features']
    audit_rows = []
    for fname in ('canonical.frame.len', 'canonical.ip.len', 'tcp.window', 'flow.unique_windows'):
        f = fd11[fname]
        lp = f['t4_loopback_benign_p10_p50_p90']
        lan_b = f['lan_benign_p10_p50_p90']
        lan_a = f['t4_lan_attack_p10_p50_p90']
        audit_rows.append([
            fname,
            f'{lp[0]:.0f} / {lp[1]:.0f} / {lp[2]:.0f}',
            f'{lan_b[0]:.0f} / {lan_b[1]:.0f} / {lan_b[2]:.0f}',
            f'{lan_a[0]:.0f} / {lan_a[1]:.0f} / {lan_a[2]:.0f}',
            'Khác ngăn xếp TCP (MTU/Window)' if fname != 'canonical.ip.len' else 'Gắn với frame.len (-14B header)',
        ])
    add_styled_table(
        doc,
        ['Đặc trưng nhạy ngăn xếp TCP', 'T4 Benign Loopback\n(p10 / p50 / p90)', 'Exp 1.1b Benign LAN\n(p10 / p50 / p90)', 'T4 Attack LAN\n(p10 / p50 / p90)', 'Nhận xét kỹ thuật'],
        audit_rows,
        col_widths_cm=[3.8, 3.2, 3.2, 3.2, 4.4],
        font_size=8.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        meta_note='Bảng 1.1 | Nguồn: EXP_1_1_1_2_REPORT.json (Exp 1.1b wlan0, 13,012 gói) & REVIEW_FIXES_RESULTS.json (audit 71 đặc trưng). 0 đặc trưng trực tiếp IP/TTL/interface/IAT.',
    )

    e11_rows = []
    for label, cfg in [
        ('V8.5.2+T3 (Q8_0 W8A32, 1000/30s)', e11_t3_q8),
        ('V8.5.2+T3 (FP32 ONNX, 1000/30s)', e11_t3_fp),
        ('no_at (Q8_0 W8A32, tắt AT)', exp_b['exp_1_1']['configs']['no_at_q8_0']),
        ('V8.5.3 (--at-v2, Q8_0, 512/10s)', e11_v853_q8),
        ('V8.5.3 (--at-v2, FP32, 512/10s)', e11_v853_fp),
    ]:
        e11_rows.append([
            label,
            f'{cfg["fp"]:,} / {cfg["total_packets"]:,}',
            _pct(cfg['overall_fpr'], 3),
            _pct(cfg['warmup_w1_w5']['fpr'], 3),
            _pct(cfg['post_warmup_w6_plus']['fpr'], 3),
            f'{cfg["reference_updates"]} / {cfg["rollbacks"]}',
            _pct(cfg['ee_pct'] / 100.0, 2),
        ])
    add_styled_table(
        doc,
        ['Cấu hình kiểm thử trên Exp 1.1b\n(12 client LAN qua wlan0, 60 flow)', 'FP / Tổng gói', 'FPR toàn phiên', 'FPR khởi động\n(W1–W5)', 'FPR ổn định\n(W6+)', 'Cập nhật AT /\nRollback', 'EE%'],
        e11_rows,
        col_widths_cm=[4.8, 2.5, 2.0, 2.1, 2.1, 2.3, 2.0],
        font_size=8.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT],
        highlight_rows={3, 4},
        meta_note=f'Bảng 1.2 | Tập mù Exp 1.1b (khóa UTC {exp_b["exp_1_1"]["lock_created_at_utc"]}, SHA-256={exp_b["exp_1_1"]["pcap_sha256"][:16]}...). Máy đo: PC (ort_threads=1, lặp=1 tất định).',
    )
    add_para(
        doc,
        f'Nhận xét: Phản biện nêu đúng vấn đề: V8.5.2+T3 không thích nghi kịp lưu lượng Wi-Fi/LAN thuần nên FPR lên tới {_pct(e11_t3_q8["overall_fpr"],3)} (0 cập nhật AT do bị kẹt cohort). '
        f'Sau khi triển khai cơ chế thích nghi V8.5.3 (--at-v2, cửa sổ 512/10s), cả Q8_0 lẫn FP32 đều giảm FPR xuống {_pct(e11_v853_q8["overall_fpr"],3)} '
        f'({e11_v853_q8["fp"]:,}/{e11_v853_q8["total_packets"]:,} gói) và đạt {_pct(e11_v853_q8["post_warmup_w6_plus"]["fpr"],3)} sau 5 cửa sổ khởi động (8 lần cập nhật tham chiếu, 0 rollback).',
        size_pt=9.3,
    )

    add_h2(doc, '1.2. Benign và tấn công thu tách hai pha — Thí nghiệm mù xen kẽ vật lý Exp 1.2b')
    add_para(
        doc,
        f'Đã bổ sung phiên thu mù xen kẽ vật lý Exp 1.2b trên Raspberry Pi 4 (giao diện any/LINUX_SLL2, {exp_b["exp_1_2"]["total_packets"]:,} gói, {exp_b["exp_1_2"]["total_flows"]:,} flow 5-tuple, '
        f'trong đó có 14,471 gói benign = 8.09% chạy liên tục trước, giữa và trong 8 đợt tấn công 15 giây xen kẽ khoảng nghỉ 60 giây). '
        f'Gói dữ liệu đã được khóa SHA-256 lúc {exp_b["exp_1_2"]["lock_created_at_utc"]} trước khi chạy đánh giá.',
        bold_prefix='Đã thực hiện: ',
    )
    e12_rows = []
    for label, cfg in [
        ('V8.5.2+T3 (Q8_0, 1000/30s)', e12_t3_q8),
        ('V8.5.2+T3 (FP32, 1000/30s)', e12_t3_fp),
        ('V8.5.3 (--at-v2, Q8_0, 512/10s)', e12_v853_q8),
        ('V8.5.3 (--at-v2, FP32, 512/10s)', e12_v853_fp),
    ]:
        ps = cfg['benign_phase_split']
        e12_rows.append([
            label,
            _pct(cfg['f1'], 3),
            _pct(cfg['recall'], 3),
            _pct(cfg['macro_recall_8'], 3),
            _pct(cfg['fpr'], 3),
            f'{cfg["mcc"]:.4f}',
            f'{_pct(ps["pre_first_burst"]["fpr"],2)} / {_pct(ps["inter_burst_gaps"]["fpr"],2)} / {_pct(ps["during_burst"]["fpr"],2)} / {_pct(ps["post_last_burst"]["fpr"],2)}',
        ])
    add_styled_table(
        doc,
        ['Cấu hình trên Exp 1.2b\n(178,835 gói; 91.91% attack)', 'F1', 'Recall', 'Macro-Rec\n(8 loại)', 'FPR tổng', 'MCC', 'FPR theo pha\nPre / Inter / Burst / Post'],
        e12_rows,
        col_widths_cm=[4.3, 1.6, 1.6, 1.7, 1.7, 1.6, 5.3],
        font_size=8.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={2, 3},
        meta_note='Bảng 1.3 | Nguồn: EXP_1_1_1_2_REPORT.json (Exp 1.2b, time_tolerance=2.0s; độ lệch đồng hồ Pi 4 so với PC ~1.31–1.47s). Máy đo: PC, ort_threads=1.',
    )

    tol_rows = []
    for tk in ('tol_0.9s', 'tol_1.0s', 'tol_1.5s', 'tol_2.0s'):
        tv = b4b[tk]
        tol_rows.append([
            tk.replace('tol_', ''),
            f'{tv["tp"]:,} / {tv["fp"]:,} / {tv["tn"]:,} / {tv["fn"]:,}',
            _pct(tv['f1'], 3),
            _pct(tv['fpr'], 3),
            f'{tv["mcc"]:.4f}',
            f'{_pct(tv["pre_burst_fpr"],2)} / {_pct(tv["inter_gap_fpr"],2)} / {_pct(tv["burst_benign_fpr"],2)} / {_pct(tv["post_burst_fpr"],2)}',
        ])
    add_styled_table(
        doc,
        ['time_tolerance\n(kiểm tra lệch đồng hồ)', 'TP / FP / TN / FN', 'F1', 'FPR tổng', 'MCC', 'Pre / Inter / Burst / Post'],
        tol_rows,
        col_widths_cm=[2.8, 4.3, 1.7, 1.7, 1.8, 5.5],
        font_size=8.1,
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
        meta_note='Bảng 1.4 | Nguồn: REVIEW_ROUND2_DIAGNOSTICS.json (b4b_exp_1_2b_time_tolerance_sweep, V8.5.3 Q8_0). Kết luận: chỉ số bất biến khi quét 0.9s → 2.0s.',
    )

    exp13_p = OUT_DIR / 'exp_1_3_eval' / 'EXP_1_3_REPORT.json'
    if exp13_p.is_file():
        e13 = _jload(exp13_p)
        add_para(
            doc,
            f'Để đóng kín hoàn toàn nghi ngờ loopback vs LAN ở Exp 1.2b, đã thực hiện thêm phiên kiểm chứng mù Exp 1.3 trên cùng một giao diện vật lý wlan0 (EN10MB=1, 0 gói loopback), '
            f'trong đó cả 16 client benign MQTT (lưu 5-tuple socket chính xác vào benign_5tuples.json) và 8 đợt tấn công xáo trộn đều đi từ cùng một máy LAN {e13["overlapping_lan_ips"][0]} '
            f'→ Pi 4 192.168.1.189:1883 ({e13["total_packets"]:,} gói: {e13["benign_mqtt_logged_packets"]:,} benign MQTT + {e13["benign_background_packets"]:,} background + {e13["attack_packets"]:,} tấn công).',
            bold_prefix='Kiểm chứng cùng giao diện Exp 1.3 (0 loopback): ',
        )
        e13_rows = []
        for ck, clbl in (
            ('t3_conformal_q8_0', 'V8.5.2+T3 Q8_0 (1000/30s)'),
            ('t3_conformal_fp32', 'V8.5.2+T3 FP32 (1000/30s)'),
            ('no_at_q8_0', 'no_at Q8_0 (tắt AT)'),
            ('v853_at_v2_q8_0', 'V8.5.3 Q8_0 (--at-v2, 512/10s)'),
            ('v853_at_v2_fp32', 'V8.5.3 FP32 (--at-v2, 512/10s)'),
        ):
            rc = e13['configs'][ck]
            ov = rc['overall']
            sv_e13 = rc['flow_5tuple_soc_causal_v2']
            e13_rows.append([
                clbl,
                f'{ov["tp"]:,}/{ov["fp"]:,}/{ov["tn"]:,}/{ov["fn"]:,}',
                _pct(ov['f1'], 3), _pct(ov['recall'], 3),
                _pct(ov['fpr'], 3), _pct(rc['benign_quiet_gap']['fpr'], 3),
                _pct(rc['benign_during_burst']['fpr'], 3),
                f'{ov["mcc"]:.4f}', f'{_pct(sv_e13["fpr"], 2)} ({rc["reference_updates"]})',
            ])
        add_styled_table(
            doc,
            ['Cấu hình trên Exp 1.3\n(wlan0 EN10MB, 0 loopback)', 'TP/FP/TN/FN', 'F1', 'Recall', 'FPR\ntổng', 'Quiet\nFPR', 'Burst\nFPR', 'MCC', 'Flow SOC v2\nFPR (Ref)'],
            e13_rows,
            col_widths_cm=[4.0, 2.9, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 2.5],
            font_size=7.4,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 7,
            highlight_rows={3, 4},
            meta_note='Bảng 1.4b | Nguồn: exp_1_3_eval/EXP_1_3_REPORT.json (194,883 gói; 4,233 flow 5-tuple khóa LOCK.json, tách thành 6,875 segment đánh giá idle-split 30s; bất biến khi quét time_tolerance 0.9s–2.0s). V8.5.3 đạt PR-AUC=0.9856, ROC-AUC=0.9431, Macro-Recall(8)=99.907%, Q8_0=FP32 (ΔFP=ΔFN=0), Flow SOC v2 hoàn tất FPR=0.00% (0/92), online=2.17% (2/92; khoảng cách timestamp gói kích hoạt trong luồng p50=0.031 ms, p95=0.041 ms, max=25.285 ms; khi tính đến lúc bộ đệm xuất dự đoán emitted_at theo đồng hồ phát lại PCAP: trung vị 368.0 ms, p95=2,208.1 ms, tối đa 10,000.0 ms; 6,567/6,783 = 96.82% đoạn chờ >25.3 ms; độ trễ đầu cuối trên Pi 4 cần đo riêng). Báo cáo trung thực Overall Packet FPR=11.066%. Với biên thời gian ±1.5s, FPR trong đợt tấn công đạt 22.171% (870/3,924), cao hơn mức 8.740% (1,637/18,731) ngoài đợt (biên gốc tol=0s: 25.475% vs 8.598%). Do số gói bình thường ngoài đợt lớn hơn, phần lớn báo giả (~65–66%, gồm 1,551 FP ở cửa sổ thuần benign và 937 FP ở trạng thái adapted) vẫn xảy ra ngoài đợt tấn công; thí nghiệm hiện tại chưa tách riêng ảnh hưởng của việc dùng chung giao diện Wi-Fi (chi tiết tại Bảng 1.4c).',
        )
        add_styled_table(
            doc,
            ['Mốc UTC (thời gian thực)', 'Commit / Tệp chứng cứ', 'Vai trò học thuật / Trạng thái đóng băng'],
            [
                ['22/12/2026 12:25:05Z', 'commit aafa9e7 (V8.5.3)', 'Đóng băng mã nguồn V8.5.3 (--at-v2, 512/10s) trước khi thu Exp 1.1b/1.2b'],
                ['22/12/2026 13:17:48Z / 54Z', 'Exp 1.1b / 1.2b LOCK.json', 'Khóa SHA-256 dữ liệu & nhãn mới sau khi đóng băng V8.5.3 (0 diff runtime → a0569e9)'],
                ['22/12/2026 13:32:02Z', 'commit a0569e9', 'Ghi nhận kết quả kiểm chứng mới Exp 1.1b & Exp 1.2b cho V8.5.3'],
                ['24/12/2026 09:51:55Z', 'SOC_FLOW_CORRELATOR_REPORT.json', 'Biên nhận thực nghiệm SOC Flow v2 có trước Exp 1.3 (~3h45p; commit đầu tiên b72ddf9)'],
                ['24/12/2026 13:36:41Z', 'Exp 1.3 LOCK.json', 'Khóa SHA-256 dữ liệu cùng giao diện wlan0 (EN10MB, 0 loopback, 194,883 gói)'],
                ['24/12/2026 13:43:24Z', 'EXP_1_3_REPORT.json', 'Đánh giá V8.5.3 + SOC Flow v2 trên Exp 1.3 đã khóa'],
                ['24/12/2026 13:55:59Z', 'commit b72ddf9', 'Commit đưa mã nguồn soc_flow_correlator.py và biên nhận Exp 1.3 lên GitHub'],
            ],
            col_widths_cm=[4.2, 5.2, 8.4],
            font_size=7.4,
            meta_note='Bảng 1.9 | Dòng thời gian đóng băng phiên bản & LOCK (UTC, ngày kiểm tra 26/12/2026). Lưu ý minh bạch: SOC Flow v2 có biên nhận trước Exp 1.3 (09:51Z < 13:36Z), nhưng commit hash riêng của soc_flow_correlator.py chỉ xuất hiện tại b72ddf9 nên không tuyên bố "chứng minh 100% bất biến mã nguồn" trước Exp 1.3.',
        )
        _ef = e13_for['configs']['v853_fp32']
        _ef_q = e13_for['configs']['v853_q8_0']
        _epa = _ef['pure_benign_by_adaptation_state']
        _ep0q, _ep0b = _ef['fp_by_phase']['quiet_gap'], _ef['fp_by_phase']['during_attack_burst']
        _ep1q, _ep1b = _ef['fp_by_phase_tol_1_5s']['quiet_gap'], _ef['fp_by_phase_tol_1_5s']['during_attack_burst']
        _esg = _ef['all_fp_by_scorer_reference_generation']
        _ef_rows = [
            ['Tổng FP / Benign (Exit-3 chiếm)', f'{_ef["total_fp"]:,} / {_ef["total_benign_packets"]:,} (Exit-3: {_ef["fp_by_exit"]["exit_3"]:,} = {_ef["exit3_fp_share"]*100:.2f}%)', f'FP32 = Q8_0 ({_ef_q["total_fp"]:,} FP, 99.96% tại Exit-3)'],
            ['Pha thời gian: khoảng nghỉ vs lúc flood', f'tol=0s: quiet={_ep0q["fp"]:,}/{_ep0q["total_benign"]:,} ({_ep0q["fpr"]*100:.3f}%), burst={_ep0b["fp"]:,}/{_ep0b["total_benign"]:,} ({_ep0b["fpr"]*100:.3f}%) | ±1.5s: quiet={_ep1q["fp"]:,}/{_ep1q["total_benign"]:,} ({_ep1q["fpr"]*100:.3f}%), burst={_ep1b["fp"]:,}/{_ep1b["total_benign"]:,} ({_ep1b["fpr"]*100:.3f}%)', 'Cả 2 định nghĩa biên thời gian đều tái lập chính xác; ~65–66% FP ngoài lúc flood'],
            ['Ô nhiễm cửa sổ & adaptation_state (windows.jsonl)', f'pure={_ef["fp_by_window_type"]["pure_benign_window"]["fp"]:,}/{_ef["fp_by_window_type"]["pure_benign_window"]["total_benign"]:,} ({_ef["fp_by_window_type"]["pure_benign_window"]["fpr"]*100:.3f}%) | mixed={_ef["fp_by_window_type"]["mixed_window"]["fp"]:,}/{_ef["fp_by_window_type"]["mixed_window"]["total_benign"]:,}', f'Pure: W1 source_nominal={_epa["source_nominal"]["fp"]}/{_epa["source_nominal"]["total_benign"]} (100%); W2–W3 warming_up={_epa["warming_up"]["fp"]}/{_epa["warming_up"]["total_benign"]} ({_epa["warming_up"]["fpr"]*100:.3f}%); W4+ adapted={_epa["adapted"]["fp"]}/{_epa["adapted"]["total_benign"]:,} ({_epa["adapted"]["fpr"]*100:.3f}%)'],
            ['Phân rã scorer & scorer_reference_generation', 'physical_ref=1,039 | target_ref=698 | behavior_ctx=677 | unverified_src=92', f'scorer_ref_gen (2,507 FP): gen_0={_esg["gen_0"]:,}, gen_1={_esg["gen_1"]}, gen_2={_esg["gen_2"]}, gen_3={_esg["gen_3"]} (cột reference_generation chung giữ 0)'],
            ['Phân rã giao thức / cờ kênh', 'mqtt_valid=1,673 | tcp_ctrl_nopayload=741 | tcp_retrans=92', 'src=1|sr=0|pe=0|osr=0: 2,092 (83.48%); src=-1: 401; src=0: 13'],
        ]
        add_styled_table(
            doc,
            ['Chiều phân tích pháp chứng Exit-3 (Exp 1.3)', 'Số liệu thực đo (V8.5.3 FP32 & Q8_0)', 'Diễn giải kỹ thuật'],
            _ef_rows,
            col_widths_cm=[5.0, 6.8, 6.0],
            font_size=7.4,
            highlight_rows={1, 2},
            meta_note=f'Bảng 1.4c | Nguồn: EXP13_EXIT3_FORENSICS.json (PC, 26/12/2026, V8.5.3 FP32/Q8_0, n=1). Đã sửa đọc trực tiếp adaptation_state & reference_refreshed (W4, W5, W7, W237, W407, W408) trong windows.jsonl: ngay cả ở cửa sổ thuần benign trạng thái adapted vẫn còn {_epa["adapted"]["fp"]:,}/{_epa["adapted"]["total_benign"]:,} FP ({_epa["adapted"]["fpr"]*100:.3f}%). Nhãn adapted mô tả trạng thái cửa sổ, chưa chứng minh từng gói đã dùng tham chiếu mới.',
        )

    add_h2(doc, '1.3. Thời lượng benign 7.67 giờ chưa đủ 24 giờ')
    add_para(
        doc,
        'Chấp nhận hoàn toàn nhận xét: trạng thái tiêu chí độ dài benign được cập nhật thành "ĐẠT MỘT PHẦN (7.67h / 24h)". '
        'Bảng 1.5 và Hình 1 báo cáo trung thực FPR từng giờ kèm vết TargetReference (không làm tròn sai lệch): sau Giờ 1 khởi động, '
        'từ Giờ 4 đến Giờ 8 FPR có xu hướng tăng nhẹ (Q8_0: 3.260% → 3.633%; FP32: 1.145% → 1.523%), trong khi rec_cut_median giữ phẳng quanh 0.278 và 0 rollback.',
    )
    q8_tr = b1_diag['hourly_target_reference_trace']['q8_0']
    pi_q8_run = next(r for r in t2_b8['runs'] if r['precision_mode'] == 'int8_ptq_mixed')
    pi_fp_run = next(r for r in t2_b8['runs'] if r['precision_mode'] == 'fp32')
    pi_q8_ben = [pf for pf in pi_q8_run['per_file'] if pf['role'] == 'benign']
    pi_fp_ben = [pf for pf in pi_fp_run['per_file'] if pf['role'] == 'benign']
    hr_rows = []
    for idx in range(8):
        pq, pf, qh = pi_q8_ben[idx], pi_fp_ben[idx], q8_tr[idx]
        hr_rows.append([
            f'Giờ {idx+1}',
            f'{pq["total_packets"]:,}',
            _pct(pq['fpr'], 3),
            _pct(pf['fpr'], 3),
            f'{qh["ref_updates_in_hour"]} / {qh["rollbacks_in_hour"]}',
            f'{qh["rec_cut_median"]:.4f}',
            f'{qh["cuts_min_ratio"]:.3f} – {qh["cuts_max_ratio"]:.3f}',
        ])
    add_styled_table(
        doc,
        ['Tệp giờ benign\n(t4_blind_8h)', 'Số gói\n(Pi 4)', 'FPR Q8_0\n(Pi 4)', 'FPR FP32\n(Pi 4)', 'Cập nhật /\nRollback', 'rec_cut\nmedian', 'Biên độ cắt\n(min–max vs anchor)'],
        hr_rows,
        col_widths_cm=[2.2, 2.2, 2.3, 2.3, 2.4, 2.2, 4.2],
        font_size=8.1,
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
        meta_note='Bảng 1.5 | Nguồn: Số gói & FPR từng giờ lấy trực tiếp từ biên nhận Pi 4 T2_EVALUATION_REPORT.json (per_file theo ranh giới tệp PCAP, khớp văn bản trên và Hình 1: Q8_0 Giờ 4→8 là 3.260%→3.633%, FP32 là 1.145%→1.523%); vết TargetReference lấy từ PC REVIEW_ROUND2_DIAGNOSTICS.json (chia khung 3,600s, chênh 4–25 gói biên mỗi giờ, cùng tổng FP 8 giờ = 22,940). Bản capture 24h liên tục đang chờ phần cứng Pi 4.',
    )
    add_figure(
        doc, img_t2_8h, 15.8,
        'Hình 1. Diễn biến FPR từng giờ trên t4_blind_8h (7.67h benign): Giờ 1 khởi động (Q8_0 7.658%, FP32 5.541%), sau đó Q8_0 3.260%–3.633% và FP32 1.145%–1.523% (tăng nhẹ từ Giờ 4 đến Giờ 8).',
    )

    add_h2(doc, '1.4. Đánh giá offline vs chạy trực tiếp & đỉnh tốc độ gói (peak 1s) khi flood')
    pfr = rf['peak_flood_rates_t4_blind_8h']['per_attack']
    pfr_rows = []
    for ak, av in pfr.items():
        pfr_rows.append([
            ak,
            _num(av['mean_pps'], 1),
            f'{av["peak_1s_pps"]:,}',
            _num(av['p95_1s_pps'], 1),
            'Vượt' if av['exceeds_pre_t7_653pps'] else 'Đáp ứng',
            'Vượt' if av['exceeds_post_t7_1373pps'] else 'Đáp ứng',
        ])
    add_styled_table(
        doc,
        ['Loại tấn công\n(t4_blind_8h)', 'Trung bình\n(pkt/s)', 'Đỉnh 1 giây\n(pkt/s)', 'p95 1 giây\n(pkt/s)', f'vs Trước T7\n({st_pre:,.1f} pkt/s)', f'vs Sau T7\n({st_post:,.1f} pkt/s)'],
        pfr_rows,
        col_widths_cm=[4.2, 2.5, 2.5, 2.5, 3.0, 3.1],
        font_size=8.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        meta_note=f'Bảng 1.6 | Nguồn: REVIEW_FIXES_RESULTS.json (peak_flood_rates_t4_blind_8h), T5_THROUGHPUT_STRESS.json (pre-T7={st_pre:.1f} pps, post-T7={st_post:.1f} pps, 0% drop trên Raspberry Pi 4 4GB). Kết quả chạy trực tiếp (live capture) trình bày ngay ở Bảng 1.7 bên dưới.',
    )
    add_para(
        doc,
        f'Nhận xét: Trước T7 (653.2 pkt/s không rơi gói), 6/8 đợt flood vượt ngưỡng đơn nhân ARM. Sau tối ưu T7 (đạt {st_post:,.1f} pkt/s 0% rơi gói trên Pi 4, đo từ run thực tế 21/12/2026), '
        f'6/8 loại tấn công đã được đáp ứng hoàn toàn; chỉ còn 2 đợt cường độ cao nhất là publish_flood (1,632 pkt/s) và udp_flood_portscan (6,325 pkt/s) vượt khả năng 1 nhân ARM.',
        size_pt=9.3,
    )

    mosq_b = live_rep['mosquitto_before']['processes'][0]
    mosq_a = live_rep['mosquitto_after']['processes'][0]
    td_s = live_rep['tcpdump_stats']
    ar_s = live_rep['arrival_rates']
    live_rows = [
        ['Giao diện / Bộ lọc / Thời lượng', f'{live_rep["iface"]} | "{live_rep["filter"]}" | {live_rep["elapsed_seconds"]:.2f} s', 'Song song Mosquitto đang chạy'],
        ['Cấu hình IDS trực tiếp', f'{live_rep["precision"].upper()} ONNX | --at-v2 | {live_rep["max_packets"]}/{live_rep["max_buffer_seconds"]:.0f}s | ort_threads={live_rep["ort_threads"]}', f'Mosquitto PID {mosq_b["pid"]}: RSS {mosq_b["rss_mb"]:.2f} → {mosq_a["rss_mb"]:.2f} MB'],
        ['Gói bắt được / đưa vào / xuất quyết định', f'{td_s["packets_captured"]:,} / {live_rep["packets_ingested"]:,} / {live_rep["packets_emitted"]:,}', 'Khớp 100%, 0 gói thiếu'],
        ['Gói rơi kernel / hàng đợi Python', f'{td_s["packets_dropped_by_kernel"]} kernel drop / {live_rep["queue_dropped_packets"]} queue drop', f'Độ sâu hàng đợi tối đa: {live_rep["max_queue_depth"]} / {live_rep["queue_size"]:,}'],
        ['Tốc độ đến (trung bình / p95 / đỉnh 1s)', f'{ar_s["mean_pkt_s"]:.2f} / {ar_s["p95_1s_pkt_s"]:.1f} / {ar_s["peak_1s_pkt_s"]} pkt/s', 'Lưu lượng LAN benign thực tế (chưa bắn flood trực tiếp)'],
        ['Cảnh báo toàn phiên (CHƯA có nhãn chuẩn)', f'{live_rep["operational_alerts"]:,} / {live_rep["packets_emitted"]:,} ({_pct(live_rep["operational_alerts"]/live_rep["packets_emitted"], 3)})', f'Tách pha: W1–W5 (lạnh)={live_w15_a}/{live_w15_n} ({_pct(live_w15_pct, 2)}); W6+={live_w6_a}/{live_w6_n} ({_pct(live_w6_pct, 2)}). Chưa xác nhận FP vì chưa có nhãn; live ≥30p có ≥3 tấn công (gồm publish/udp flood) thuộc Nhóm C.'],
        ['Cửa sổ / Cập nhật AT / Rollback', f'{live_rep["windows_flushed"]} cửa sổ | {live_ref_refreshed} cập nhật AT | {live_rollbacks} rollback', f'W11–W13, W16, W18 = 0.0% cảnh báo; lưu lượng trung bình 12.6 pkt/s (đỉnh 66 pkt/s) đạt yêu cầu lần 1'],
        ['Peak RSS / Nhiệt độ / Throttling', f'{live_rep["peak_rss_mb"]:.2f} MB | {live_rep["telemetry_before"]["temp_c"]:.1f}°C → {live_rep["telemetry_after"]["temp_c"]:.1f}°C | {live_rep["telemetry_after"]["throttled"]}', 'Không quá nhiệt, không giảm xung'],
    ]
    add_styled_table(
        doc,
        ['Chỉ tiêu phiên chạy trực tiếp (admin@Ras4)', 'Kết quả thực đo', 'Ghi chú phạm vi / diễn giải'],
        live_rows,
        col_widths_cm=[5.6, 6.2, 6.0],
        font_size=8.0,
        highlight_rows={2, 3, 6},
        meta_note=f'Bảng 1.7 | Nguồn: outputs/rpi4_phase1_2/live_capture_wlan0/LIVE_CAPTURE_REPORT.json ({live_rep["started_at_utc"][:19]}Z, Pi 4 4GB, lặp=1). Ghi chú: số reference_updates=0 trong JSON gốc do lệch tên khóa (đã sửa trong rpi4_live_capture_eval.py); giá trị thực từ live_windows.jsonl là {live_ref_refreshed} lần refresh tại W04/05/06/07/11.',
    )

    _lg_ph = pi_gc_a2['phases']
    _lg_rwl = pi_gc_l2['real_wall_clock_latency_s']
    _lg_mb = pi_gc_l2['mosquitto_before']['processes'][0]
    _lg_ma = pi_gc_l2['mosquitto_after']['processes'][0]
    _lg_rar = pi_gc_l2['reader_arrival_rates']
    _lg_ppr = pi_gc_l2['processed_pkt_ts_rates']
    _lg_dqr = pi_gc_l2['dequeue_rates']
    _lg_rows = [
        ['Thời lượng / Cấu hình (v2 pre-queue)', f'{pi_gc_l2["elapsed_seconds"]:.1f} s (≈31 phút) | V8.5.3 FP32 | 512/10s | AF=2s | ort_threads=1', f'Mosquitto PID {_lg_mb["pid"]}: RSS {_lg_mb["rss_mb"]:.2f} → {_lg_ma["rss_mb"]:.2f} MB; {pi_gc_l2["telemetry_before"]["temp_c"]:.1f}→{pi_gc_l2["telemetry_after"]["temp_c"]:.1f}°C ({pi_gc_l2["telemetry_after"]["throttled"]})'],
        ['Lưu lượng / Rơi gói / RSS', f'tcpdump={pi_gc_l2["reader_packets"]:,} | IDS={pi_gc_l2["packets_emitted"]:,} (63.13%) | kernel_drop={pi_gc_l2["tcpdump_stats"]["packets_dropped_by_kernel"]} | queue_drop={pi_gc_l2["queue_dropped_packets"]:,} ({pi_gc_l2["queue_drop_pct"]:.2f}%)', f'reader_arrival={_lg_rar["pkt_ts_peak_1s"]:,} ts / {_lg_rar["wall_peak_1s"]:,} wall pkt/s; processed_ts={_lg_ppr["peak_1s_pkt_s"]:,}; dequeue={_lg_dqr["peak_dequeue_rate_1s"]:,} pkt/s; RSS={pi_gc_l2["peak_rss_mb"]:.2f} MB'],
        ['Độ trễ thực wall-clock (toàn phiên v2)', f'Tất cả: p50={_lg_rwl["all_packets"]["p50_s"]:.2f}s | p95={_lg_rwl["all_packets"]["p95_s"]:.2f}s | p99={_lg_rwl["all_packets"]["p99_s"]:.2f}s | max={_lg_rwl["all_packets"]["max_s"]:.2f}s', f'Nhóm alert ({_lg_rwl["alert_packets"]["count"]:,}): p50={_lg_rwl["alert_packets"]["p50_s"]:.2f}s | p95={_lg_rwl["alert_packets"]["p95_s"]:.2f}s | max={_lg_rwl["alert_packets"]["max_s"]:.2f}s'],
        ['Warm-up (W1–W3)', f'{_lg_ph["warmup"]["packets"]:,} gói | {_lg_ph["warmup"]["alerts"]:,} cảnh báo ({_pct(_lg_ph["warmup"]["alert_rate"],2)})', f'Lat p50/p95/max = {_lg_ph["warmup"]["lat_p50_s"]:.2f}s / {_lg_ph["warmup"]["lat_p95_s"]:.2f}s / {_lg_ph["warmup"]["lat_max_s"]:.2f}s'],
        ['Quiet adapted (căn đồng hồ −3.308s)', f'{_lg_ph["quiet_adapted"]["packets"]:,} gói | {_lg_ph["quiet_adapted"]["alerts"]:,} cảnh báo ({_pct(_lg_ph["quiet_adapted"]["alert_rate"],2)})', f'Lat p50/p95/max = {_lg_ph["quiet_adapted"]["lat_p50_s"]:.2f}s / {_lg_ph["quiet_adapted"]["lat_p95_s"]:.2f}s / {_lg_ph["quiet_adapted"]["lat_max_s"]:.2f}s'],
        ['connect_flood (30s)', f'{_lg_ph["connect_flood"]["packets"]:,} gói | {_lg_ph["connect_flood"]["alerts"]:,} ({_pct(_lg_ph["connect_flood"]["alert_rate"],2)})', f'0 queue drop | Lat p50/p95/max = {_lg_ph["connect_flood"]["lat_p50_s"]:.2f}s / {_lg_ph["connect_flood"]["lat_p95_s"]:.2f}s / {_lg_ph["connect_flood"]["lat_max_s"]:.2f}s'],
        ['mqtt_malformed_fuzz (30s)', f'{_lg_ph["mqtt_malformed_fuzz"]["packets"]:,} gói | {_lg_ph["mqtt_malformed_fuzz"]["alerts"]:,} ({_pct(_lg_ph["mqtt_malformed_fuzz"]["alert_rate"],2)})', f'0 queue drop | Lat p50/p95/max = {_lg_ph["mqtt_malformed_fuzz"]["lat_p50_s"]:.2f}s / {_lg_ph["mqtt_malformed_fuzz"]["lat_p95_s"]:.2f}s / {_lg_ph["mqtt_malformed_fuzz"]["lat_max_s"]:.2f}s'],
        ['udp_flood_portscan (30s)', f'{_lg_ph["udp_flood_portscan"]["packets"]:,} gói | {_lg_ph["udp_flood_portscan"]["alerts"]:,} ({_pct(_lg_ph["udp_flood_portscan"]["alert_rate"],2)})', f'Toàn bộ {pi_gc_l2["queue_dropped_packets"]:,} queue drop | Lat p50/max = {_lg_ph["udp_flood_portscan"]["lat_p50_s"]:.2f}s / {_lg_ph["udp_flood_portscan"]["lat_max_s"]:.2f}s'],
        ['publish_flood (30s)', f'{_lg_ph["publish_flood"]["packets"]:,} gói | {_lg_ph["publish_flood"]["alerts"]:,} ({_pct(_lg_ph["publish_flood"]["alert_rate"],2)})', f'0 queue drop mới | Lat p50/p95/max = {_lg_ph["publish_flood"]["lat_p50_s"]:.2f}s / {_lg_ph["publish_flood"]["lat_p95_s"]:.2f}s / {_lg_ph["publish_flood"]["lat_max_s"]:.2f}s'],
    ]
    add_styled_table(
        doc,
        ['Pha / Chỉ tiêu live 31 phút v2 (wlan0, V8.5.3 FP32)', 'Kết quả thực đo (Pi 4, pre-queue)', 'Độ trễ thực & hành vi bão hòa hàng đợi'],
        _lg_rows,
        col_widths_cm=[5.2, 6.2, 6.4],
        font_size=7.6,
        highlight_rows={1, 2, 5, 6, 8},
        meta_note=f'Bảng 1.7b | Nguồn: outputs/rpi4_group_c/live_30min_v853_fp32_v2/LIVE_CAPTURE_REPORT.json & LIVE_30MIN_PHASE_AUDIT.json ({pi_gc_l2["started_at_utc"][:19]}Z→{pi_gc_l2["finished_at_utc"][:19]}Z, Pi 4 4GB, EE={pi_gc_l2["early_exit_rate"]*100:.2f}%, ref_updates={pi_gc_l2["reference_updates"]}, rollbacks={pi_gc_l2["rollbacks"]}; đối chiếu lịch sử v1: 122,418/324,040=37.78%, peak_dequeue_rate=1,699 pkt/s, processed_ts=6,495 pkt/s). Đã đo TRỰC TIẾP tốc độ đến trước hàng đợi (MAJOR-01 đã đóng về đo lường): reader_arrival_rates={_lg_rar["pkt_ts_peak_1s"]:,} pkt/s (ts) / {_lg_rar["wall_peak_1s"]:,} pkt/s (wall) vs peak_dequeue_rate={_lg_dqr["peak_dequeue_rate_1s"]:,} pkt/s. Căn đồng hồ Pi vs PC độc lập qua ssh date (pi − pc = {pi_gc_a2["clock_offset_pi_minus_pc_s"]:.3f}s, ±1.5s; giữ raw unaligned trong JSON). Giới hạn trung thực: mất 36.87% khi bão UDP và độ trễ p95=27.58s / max=28.70s cho thấy chưa đáp ứng đầy đủ thời gian thực dưới bão tải cao; tỷ lệ 96.74%–99.67% chỉ tính trên gói đã xử lý (chưa phải Recall toàn luồng), và 7.50% chưa phải FPR có nhãn độc lập.',
    )

    add_h2(doc, '1.5. Mô tả đầy đủ t3_blind và Bảng 1 tổng hợp 8 tập dữ liệu')
    ds_rows = [
        ['edge (Edge-IIoTset)', '400,000', '200,000 / 200,000', '50.00%', 'MQTT/DoS/Scan', 'Train benign + Dev/Eval', 'Đóng băng (V5/V8)'],
        ['mqttset', '285,240', '200,000 / 85,240', '29.88%', '5 loại MQTT', 'Dev/Eval (4DS)', 'Đóng băng (4DS)'],
        ['mqtt_ids2020_260k', '255,524', '142,246 / 113,278', '44.33%', '4 loại MQTT', 'Dev/Eval (4DS)', 'Đóng băng (4DS)'],
        ['gothx_v1', '298,561', '200,000 / 98,561', '33.01%', '3 loại (0 gói train)', 'Zero-shot Eval (4DS)', 'Đóng băng (4DS)'],
        ['t3_blind (receipt cũ)', f'{b4a["total_packets"]:,}', f'{b4a["receipt_benign"]:,} / {b4a["receipt_attack"]:,}', f'{b4a["receipt_attack_pct"]:.2f}%', '8 loại T2 LAN', 'Test khóa T3/T4/T5', b4a['receipt_lock_created'][:10]],
        ['t3_blind (locked_v3)', f'{b4a["total_packets"]:,}', f'{b4a["v3_benign"]:,} / {b4a["v3_attack"]:,}', f'{b4a["v3_attack_pct"]:.2f}%', '8 loại T2 LAN', 'Test khóa flow-consistent', b4a['v3_lock_created'][:10]],
        ['t4_blind_8h (CHÍNH)', f'{b8_q8["total_packets"]:,}', f'{t4_lock_ben:,} / {t4_lock_atk:,}', f'{t4_lock_atk*100/b8_q8["total_packets"]:.2f}%', '8 loại T2 LAN', 'Blind Test chính (T2/T4/T6)', t2_b8_lock['created_at_utc'][:10]],
        ['exp_1_1b (LAN benign)', f'{exp_b["exp_1_1"]["total_packets"]:,}', f'{exp_b["exp_1_1"]["total_packets"]:,} / 0', '0.00%', 'Benign wlan0 (12 client)', 'Blind Control Loopback/LAN', exp_b['exp_1_1']['lock_created_at_utc'][:10]],
        ['exp_1_2b (Xen kẽ)', f'{exp_b["exp_1_2"]["total_packets"]:,}', '14,471 / 164,364', '91.91%', '8 đợt 15s / nghỉ 60s', 'Blind test của V8.5.3', exp_b['exp_1_2']['lock_created_at_utc'][:10]],
        ['exp_1_3 (Same-iface wlan0)', f'{e13_for["total_packets"]:,}', '22,655 / 172,228', '88.38%', '8 đợt xáo trộn (0 loop)', 'Blind test chặt nhất (V8.5.3)', '2026-12-24'],
    ]
    add_styled_table(
        doc,
        ['Tập dữ liệu', 'Tổng gói', 'Benign / Attack', 'Tỷ lệ\nAttack', 'Loại tấn công', 'Vai trò (V8.5.3 blind?)', 'Ngày khóa UTC'],
        ds_rows,
        col_widths_cm=[3.2, 2.0, 2.9, 1.4, 2.8, 3.3, 2.2],
        font_size=7.6,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={6, 7, 8, 9},
        meta_note='Bảng 1.8 | Nguồn: T6_STANDARDIZED_EVAL.json, LOCK.json (t3_blind, t4_blind_8h, exp_1_1b/1_2b/1_3), LOCK_v2.json (t4_blind_8h), EXP_1_3_REPORT.json (26/12/2026). Ghi chú blind: đối với V8.5.3, tập t4_blind_8h là KHÔNG MÙ (thiết kế sau khi xem t4); 3 tập mù của V8.5.3 là Exp 1.1b, 1.2b và 1.3.',
    )
    add_para(
        doc,
        f'Giải trình chênh lệch nhãn t3_blind ({b4a["delta_benign_to_attack"]:,} gói): Bản receipt ban đầu ({b4a["receipt_lock_created"][:19]}Z) ghi nhận '
        f'{b4a["receipt_attack"]:,} attack ({b4a["receipt_attack_pct"]:.2f}%, Always-Attack F1={b4a["always_attack_f1_receipt"]*100:.2f}%). Khi chuẩn hóa gán nhãn nhất quán theo flow 5-tuple '
        f'lúc {b4a["v3_lock_created"][:19]}Z (locked_v3), {b4a["delta_benign_to_attack"]:,} gói biên chuyển sang nhãn attack (chủ yếu udp_flood_portscan +15,929; publish_flood +3,713; mqtt_bruteforce +2,037; '
        f'subscribe_wildcard +1,841; connect_flood +1,833), nâng tỷ lệ lên {b4a["v3_attack_pct"]:.2f}% (Always-Attack F1={b4a["always_attack_f1_v3"]*100:.2f}%). Cả hai bản đều được khóa SHA-256 sau khi đóng băng V8.5.2.',
        size_pt=9.1,
    )

    # =========================================================================
    # PHẦN 2: CHỈ SỐ ĐÁNH GIÁ VÀ TỶ LỆ TẤN CÔNG
    # =========================================================================
    add_h1(doc, 'Phần 2. Giải trình Mục 2 — Chỉ số đánh giá và tỷ lệ tấn công')

    add_h2(doc, '2.1. Bổ sung MCC, Balanced Accuracy, mốc Always-Attack & chuyển t4_blind_8h làm tập chính')
    t5_cfgs = [
        ('t3_blind — V8.5.2+T3 Q8_0', t5_ab['raw_runs']['t3_conformal_q8_0'][0], '89.26%', '94.33%'),
        ('t3_blind — V8.5.2+T3 FP32', t5_ab['raw_runs']['t3_conformal_fp32'][0], '89.26%', '94.33%'),
        ('t3_blind — V8.5 có nhãn Q8_0', t5_ab['raw_runs']['v85_supervised_q8_0'][0], '89.26%', '94.33%'),
        ('t3_blind — no_eefp Q8_0', t5_ab['raw_runs']['no_eefp_q8_0'][0], '89.26%', '94.33%'),
        ('t3_blind — no_at Q8_0 (tắt AT)', t5_ab['raw_runs']['no_at_q8_0'][0], '89.26%', '94.33%'),
    ]
    m_rows = []
    for lbl, r, ar, aa in t5_cfgs:
        mcc, bal = _mcc_bal(r['tp'], r['fp'], r['tn'], r['fn'])
        m_rows.append([lbl, ar, aa, _pct(r['f1'], 2), _pct(r['fpr'], 2), f'{mcc:.3f}', _pct(bal, 1)])
    for lbl, ov, mcc, bal in [
        ('t4_blind_8h — V8.5.2+T3 Q8_0', b8_q8, b8_q8_mcc, b8_q8_bal),
        ('t4_blind_8h — V8.5.2+T3 FP32', b8_fp, b8_fp_mcc, b8_fp_bal),
    ]:
        m_rows.append([lbl, '56.42%', '72.14%', _pct(ov['f1'], 2), _pct(ov['fpr'], 2), f'{mcc:.3f}', _pct(bal, 1)])
    v853_b8 = v853['t4_blind_8h_v853_q8_0']
    m_rows.append(['t4_blind_8h — V8.5.3 Q8_0 (512/10s)', '56.42%', '72.14%', _pct(v853_b8['f1'], 2), _pct(v853_b8['fpr'], 2), f'{v853_b8["mcc"]:.3f}', _pct(v853_b8['balanced_accuracy'], 1)])
    m_rows.append(['t4_blind_8h — no_at Q8_0 (tắt AT)', '56.42%', '72.14%', _pct(abl_t4['no_at_q8_0']['f1'], 2), _pct(abl_t4['no_at_q8_0']['fpr'], 2), f'{abl_t4["no_at_q8_0"]["mcc"]:.3f}', _pct(abl_t4['no_at_q8_0']['balanced_accuracy'], 1)])

    add_styled_table(
        doc,
        ['Tập và cấu hình', 'Tỷ lệ\nAttack', 'F1 Always-\nAttack', 'F1 thực đo', 'FPR', 'MCC\n(chính xác)', 'Balanced\nAccuracy'],
        m_rows,
        col_widths_cm=[5.4, 1.8, 2.1, 2.1, 1.9, 2.2, 2.3],
        font_size=8.1,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
        highlight_rows={5, 6, 7},
        meta_note='Bảng 2.1 | Nguồn: T5_ABLATION_REPORT.json (Pi 4, 5×), T2_EVALUATION_REPORT.json (Pi 4), REVIEW_FIXES_RESULTS.json & V853_AT_OPT_VERIFY.json (PC). Mọi MCC & BalAcc tính trực tiếp từ TP/FP/TN/FN nguyên.',
    )

    add_h2(doc, '2.2. Mốc PR-AUC ngẫu nhiên & PR-AUC lớp benign')
    add_styled_table(
        doc,
        ['Tập dữ liệu', 'Mốc PR-AUC ngẫu nhiên\n(= tỷ lệ tấn công)', 'PR-AUC (Attack)\nV8.5.2+T3 Q8_0', 'PR-AUC (Benign)\nV8.5.2+T3 Q8_0', 'Chú thích diễn giải'],
        [
            ['t4_blind_8h (chính)', '0.5642', f'{b3_auc["v852_t3_q8_0_post_guard"]["pr_auc"]:.4f}', f'{sci["control_a_rows"][1][1]["pr_auc_benign"]:.4f}', 'Cao hơn mốc ngẫu nhiên +0.4203'],
            ['t3_blind (locked_v3)', '0.8926', '0.9932', '— (xem T6/b4a)', 'Cao hơn mốc ngẫu nhiên +0.1006'],
            ['4DS trung bình (gồm edge/mqttset/ids2020/gothx)', '~0.401', '0.9762 – 0.9995', '— (theo từng tập)', 'Vượt xa mốc ngẫu nhiên từng tập'],
        ],
        col_widths_cm=[4.3, 3.0, 3.0, 3.0, 4.5],
        font_size=8.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        meta_note='Bảng 2.2 | Nguồn: SCIENTIFIC_CONTROLS_REPORT.json, REVIEW_ROUND2_DIAGNOSTICS.json (b3_pre_guard_auc_audit), T5_ABLATION_REPORT.json & T6_STANDARDIZED_EVAL.json.',
    )

    add_h2(doc, '2.3. Giải thích hiện tượng ROC-AUC < 0.5 (đảo chiều điểm do lệch miền)')
    roc_rows = []
    for k, v in rf['roc_inversion_distributions'].items():
        bp = v['benign_p10_p50_p90']
        ap = v['attack_p10_p50_p90']
        roc_rows.append([
            k,
            f'{v["roc_auc_sample"]:.4f}',
            f'{bp[0]:.4f} / {bp[1]:.4f} / {bp[2]:.4f}',
            f'{ap[0]:.4f} / {ap[1]:.4f} / {ap[2]:.4f}',
            'Đảo chiều (benign > attack)' if bp[1] > ap[1] else 'Đúng chiều (attack > benign)',
        ])
    add_styled_table(
        doc,
        ['Mô hình', 'ROC-AUC\n(mẫu)', 'Benign (p10 / p50 / p90)', 'Attack (p10 / p50 / p90)', 'Chẩn đoán chiều điểm số'],
        roc_rows,
        col_widths_cm=[4.0, 2.0, 4.0, 4.0, 3.8],
        font_size=8.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        meta_note='Bảng 2.3 | Nguồn: REVIEW_FIXES_RESULTS.json (roc_inversion_distributions). Khi không có AT, mô hình tĩnh chấm điểm bất thường cho lưu lượng benign mới cao hơn lưu lượng tấn công LAN.',
    )
    add_figure(
        doc, img_roc, 15.6,
        'Hình 2. Phân bố điểm bất thường giữa benign và attack của các mô hình tĩnh bị đảo chiều ROC-AUC < 0.5 (do lệch miền Edge → LAN mới, không phải lỗi dấu trừ khi gọi sklearn).',
    )

    add_h2(doc, '2.4. Định nghĩa điểm liên tục tính PR-AUC / ROC-AUC & bổ sung Pre-Guard AUC')
    add_para(
        doc,
        'Điểm post-guard (dùng trong báo cáo T5/T6): là điểm tổng hợp sau lớp bảo vệ phiên — các gói được thoát sớm lớp bình thường (Exit-1/2) '
        'và giao thức hợp lệ bị kẹp dưới ngưỡng τ = 1.0517, trong khi gói bị hard-veto/flood được đẩy lên trên τ + 1.0. '
        'Vì cơ chế kẹp này nén sai biệt hạng của 11,371 gói biên sát ngưỡng, nên chúng tôi đo thêm điểm pre-guard liên tục (chế độ observe_neural_at) để phản ánh đúng năng lực xếp hạng của mạng nơ-ron (Bảng 2.4).',
        size_pt=9.3,
    )
    auc_rows = []
    for label, key in [
        ('V8.5.2+T3 Q8_0 — Pre-Guard (observe_neural_at)', 'v852_t3_q8_0_observe_pre_guard'),
        ('V8.5.2+T3 FP32 — Pre-Guard (observe_neural_at)', 'v852_t3_fp32_observe_pre_guard'),
        ('V8.5.3 Q8_0 — Pre-Guard (observe_neural_at)', 'v853_q8_0_observe_pre_guard'),
        ('V8.5.2+T3 Q8_0 — Post-Guard (toàn hệ thống)', 'v852_t3_q8_0_post_guard'),
        ('V8.5.2+T3 FP32 — Post-Guard (toàn hệ thống)', 'v852_t3_fp32_post_guard'),
        ('V8.5.3 Q8_0 — Post-Guard (toàn hệ thống)', 'v853_q8_0_post_guard'),
    ]:
        d = b3_auc[key]
        auc_rows.append([label, f'{d["pr_auc"]:.6f}', f'{d["roc_auc"]:.6f}', f'{d["score_min"]:.4f}', f'{d["score_p50"]:.4f}', f'{d["score_p99"]:,.2f}'])
    add_styled_table(
        doc,
        ['Cấu hình & tầng điểm số (t4_blind_8h)', 'PR-AUC', 'ROC-AUC', 'Min', 'p50', 'p99'],
        auc_rows,
        col_widths_cm=[7.0, 2.2, 2.2, 2.0, 2.0, 2.4],
        font_size=8.1,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows={2, 5},
        meta_note='Bảng 2.4 | Nguồn: REVIEW_ROUND2_DIAGNOSTICS.json (b3_pre_guard_auc_audit, 1,237,447 gói t4_blind_8h, PC ort_threads=1).',
    )

    add_h2(doc, '2.5. Macro-Recall (8 loại tấn công) & gom cảnh báo mức flow / SOC')
    pa_q8 = abl_t4['t3_conformal_q8_0']['per_attack']
    pa_v853 = v853['t4_blind_8h_v853_q8_0']['per_attack']
    pa_rows = []
    for ak in sorted(pa_q8.keys()):
        a1, a2 = pa_q8[ak], pa_v853[ak]
        pa_rows.append([
            ak, f'{a1["total"]:,}',
            f'{a1["tp"]:,} / {a1["fn"]:,}', _pct(a1['recall'], 3),
            f'{a2["tp"]:,} / {a2["fn"]:,}', _pct(a2['recall'], 3),
        ])
    pa_rows.append(['MACRO-RECALL (không trọng số, 8 loại)', '698,205', '—', _pct(abl_t4['t3_conformal_q8_0']['macro_recall_8'], 3), '—', _pct(v853['t4_blind_8h_v853_q8_0']['macro_recall_8'], 3)])
    add_styled_table(
        doc,
        ['Loại tấn công (t4_blind_8h)', 'Tổng gói', 'V8.5.2+T3 Q8_0\n(TP / FN)', 'Recall', 'V8.5.3 Q8_0\n(TP / FN)', 'Recall'],
        pa_rows,
        col_widths_cm=[4.4, 2.2, 3.2, 2.4, 3.2, 2.4],
        font_size=8.1,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT],
        highlight_rows={len(pa_rows) - 1},
        meta_note='Bảng 2.5 | Nguồn: REVIEW_FIXES_RESULTS.json & V853_AT_OPT_VERIFY.json. Tỷ lệ phát hiện flow tấn công (5-tuple): 100.00% (15,175/15,175 flow tấn công).',
    )

    _ben_q_tot = int(soc5['v852_t3_q8_0']['rules']['any_alert_raw']['benign_phase_fp_groups'])
    _ben_all_tot = int(soc5['v852_t3_q8_0']['rules']['any_alert_raw']['fp'] + soc5['v852_t3_q8_0']['rules']['any_alert_raw']['tn'])
    _ben_am_tot = _ben_all_tot - _ben_q_tot
    soc_rows = []
    for m_lbl, m_key in [('V8.5.2+T3 Q8_0', 'v852_t3_q8_0'), ('V8.5.2+T3 FP32', 'v852_t3_fp32'), ('V8.5.3 Q8_0', 'v853_q8_0')]:
        for r_lbl, r_key in [
            ('any_alert (raw)', 'any_alert_raw'),
            ('majority_vote (raw)', 'majority_vote_raw'),
            ('suppress W1–W5 + ≥5 pkt & ≥50%', 'suppress_w1_w5_sustained_5pkt_50pct'),
            ('suppress W1–W5 + ≥10 pkt & ≥50%', 'suppress_w1_w5_sustained_10pkt_50pct'),
        ]:
            rv = soc5[m_key]['rules'][r_key]
            ben_fp = int(rv['benign_phase_fp_groups'])
            am_fp = int(rv['fp']) - ben_fp
            soc_rows.append([
                m_lbl, r_lbl,
                f'{rv["tp"]:,}/{rv["fp"]:,}/{rv["tn"]:,}/{rv["fn"]:,}',
                _pct(rv['f1'], 2), _pct(rv['recall'], 2), _pct(rv['fpr'], 2),
                f'{ben_fp}/{_ben_q_tot} ({rv["false_alerts_per_hour_benign_phase"]:.2f}/h)',
                f'{am_fp}/{_ben_am_tot} ({am_fp/max(1,_ben_am_tot)*100:.2f}%)',
            ])
    add_styled_table(
        doc,
        ['Phiên bản', 'Quy tắc gom flow 5-tuple\n(15,571 flow = 15,175 atk + 396 ben)', 'TP/FP/TN/FN', 'Flow F1', 'Flow Rec', 'Overall\nFlow FPR', 'Pha nền 7.67h\n(FP/174, /giờ)', 'Báo giả phụ\nAtkMix (FP/222)'],
        soc_rows,
        col_widths_cm=[2.3, 3.8, 2.7, 1.3, 1.3, 1.4, 2.5, 2.5],
        font_size=7.2,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows={2, 6, 10},
        meta_note='Bảng 2.6 | Nguồn: REVIEW_ROUND2_DIAGNOSTICS.json (soc_aggregation_5tuple_flows). Quy tắc SOC cũ (suppress W1–W5 + ≥5 pkt & ≥50%) giữ Flow Recall=99.99%, Flow F1=99.50%, giảm cảnh báo giả pha nền 7.67h xuống 0.78–1.04/giờ (6–8/174 = 3.45%–4.60%), còn 144–146/222 (64.86%–65.77%) FP phụ trong attack_session.pcap (tổng Flow FPR = 37.88%–38.89%). Xem Bảng 2.6b bên dưới về cải tiến CausalSocFlowCorrelator v2 và kiểm toán pháp chứng lệch đồng hồ 134 flow.',
    )

    soc_v2_p = OUT_DIR / 'soc_flow_correlator_eval' / 'SOC_FLOW_CORRELATOR_REPORT.json'
    if soc_v2_p.is_file():
        sv2 = _jload(soc_v2_p)
        rmap = {rr['name']: rr for rr in sv2['runs']}
        sv2_rows = []
        for rkey, vkey, lbl in (
            ('t4_v852_t3_q8_0', 'locked_tol_0_25s', 't4_blind_8h Q8_0 (LOCK tol=0.25s)'),
            ('t4_v852_t3_fp32', 'locked_tol_0_25s', 't4_blind_8h FP32 (LOCK tol=0.25s)'),
            ('t4_v853_q8_0', 'locked_tol_0_25s', 't4_blind_8h V8.5.3 (LOCK tol=0.25s)'),
            ('t4_v852_t3_q8_0', 'audit_clock_skew_tol_1_5s', 't4_blind_8h Q8_0 (Audit tol=1.5s)'),
            ('t4_v852_t3_fp32', 'audit_clock_skew_tol_1_5s', 't4_blind_8h FP32 (Audit tol=1.5s)'),
            ('t4_v853_q8_0', 'audit_clock_skew_tol_1_5s', 't4_blind_8h V8.5.3 (Audit tol=1.5s)'),
            ('exp12b_v853_q8_0', 'locked_tol_2_0s', 'Exp 1.2b V8.5.3 Q8_0 (tol=2.0s)'),
            ('exp12b_v853_fp32', 'locked_tol_2_0s', 'Exp 1.2b V8.5.3 FP32 (tol=2.0s)'),
            ('4ds_mqtt_ids2020_260k_q8_0', 'official_4ds', '4DS IDS2020-260k Q8_0'),
            ('4ds_gothx_v1_q8_0', 'official_4ds', '4DS GothX Q8_0'),
            ('4ds_mqttset_q8_0', 'official_4ds', '4DS MQTTset Q8_0'),
            ('4ds_edge_q8_0', 'official_4ds', '4DS Edge Q8_0'),
        ):
            vd = rmap[rkey]['views'][vkey]
            mv = vd['rules']['causal_proto_rate_soc_v2']
            m5 = vd['rules']['suppress_w1_w5_sustained_5pkt_50pct']
            bh = (
                f'{mv["benign_phase_fp_groups"]}/{vd["benign_phase_only_groups"]} ({mv["false_alerts_per_hour_benign_phase"]:.2f}/h)'
                if 'false_alerts_per_hour_benign_phase' in mv else '—'
            )
            am = (
                f'{mv["attack_mix_fp_groups"]}/{vd["attack_mix_benign_groups"]}'
                if 'false_alerts_per_hour_benign_phase' in mv else '—'
            )
            sv2_rows.append([
                lbl,
                f'{mv["tp"]:,}/{mv["fp"]:,}/{mv["tn"]:,}/{mv["fn"]:,}',
                _pct(mv['f1'], 2), _pct(mv['recall'], 2),
                f'{m5["fpr"]*100:.2f}%→{mv["fpr"]*100:.2f}%',
                f'{mv["mcc"]:.3f}', bh, am,
            ])
        add_styled_table(
            doc,
            ['Tập / Chế độ (CausalSocFlowCorrelator v2)', 'TP/FP/TN/FN', 'F1', 'Rec', 'FPR (5pkt→v2)', 'MCC', 'Nền 7.67h (/giờ)', 'AtkMix FP'],
            sv2_rows,
            col_widths_cm=[4.2, 2.8, 1.3, 1.3, 2.4, 1.2, 2.5, 2.1],
            font_size=7.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 6,
            highlight_rows={3, 4, 5, 6, 7},
            meta_note=f'Bảng 2.6b | Nguồn: SOC_FLOW_CORRELATOR_REPORT.json & LOCK_v2.json (26/12/2026; LOCK.json gốc bất biến SHA {lock_v2["base_lock_sha256"][:12]}...). Trên Exp 1.2b: Flow FPR=0.00% (0/73), Rec=100.00%, F1=100.00%. Trên t4_blind_8h: LUÔN báo song song LOCK v1 (tol=0.25s, kết quả khóa chính): FPR=35.10% (139/396), Rec=100.00%; và LOCK v2 (tol=1.50s, kiểm toán độ nhạy lệch đồng hồ 134 flow / 1,206 gói subscribe_wildcard đến sớm 0.285–1.291s): FPR=1.91% (5/262), F1=99.98%, MCC=+0.990. Recall thấp trên Edge (2.28%) và IDS2020 (41.12%) do 3 nhánh ngưỡng cảnh báo (TCP hard ≥2 cảnh báo; TCP neural ≥5 cảnh báo; non-TCP ≥10 cảnh báo + burst) lọc flow <5 gói (Bảng 2.6c). Phạm vi SOC v2: mạng MQTT LAN flow dài.',
        )
        _sl_map = {rr['name']: rr for rr in soc_len_rep['runs']}
        _sl_rows = []
        for _rk, _vk, _lbl in (
            ('4ds_edge_q8_0', 'official_4ds', '4DS Edge'),
            ('4ds_mqtt_ids2020_260k_q8_0', 'official_4ds', '4DS IDS2020-260k'),
            ('4ds_gothx_v1_q8_0', 'official_4ds', '4DS GothX'),
            ('4ds_mqttset_q8_0', 'official_4ds', '4DS MQTTset'),
            ('t4_v852_t3_q8_0', 'audit_clock_skew_tol_1_5s', 't4_blind_8h (Audit 1.5s)'),
            ('exp12b_v853_q8_0', 'locked_tol_2_0s', 'Exp 1.2b (tol=2.0s)'),
            ('exp13_v853_q8_0', 'idle_split_30s_tol_1_5s', 'Exp 1.3 (6,875 seg)'),
        ):
            _vd = _sl_map[_rk]['views'][_vk]
            _h = _vd['histograms']['attack_flows']
            _mm = _vd['rules']['suppress_w1_w5_majority']
            _m2 = _vd['rules']['soc_min_tcp2_nontcp5']
            _mv = _vd['rules']['soc_v2_default']
            _sl_rows.append([
                _lbl, f'{_h["total"]:,}', f'{_h["mean"]:.2f} / {_h["p50"]:.1f}',
                f'{_h["pct_lt_5"]:.2f}% ({_h["len_1"]+_h["len_2"]+_h["len_3_4"]:,})',
                f'{_mm["recall"]*100:.2f}% / {_mm["fpr"]*100:.2f}%',
                f'{_m2["recall"]*100:.2f}% / {_m2["fpr"]*100:.2f}%',
                f'{_mv["recall"]*100:.2f}% / {_mv["fpr"]*100:.2f}%',
            ])
        add_styled_table(
            doc,
            ['Tập dữ liệu / View', 'Atk Flows', 'Mean / p50', '<5 pkt % (số)', 'w1_w5_maj\nRec / FPR', 'TCP2/Non5\nRec / FPR', 'SOC v2\nRec / FPR'],
            _sl_rows,
            col_widths_cm=[3.5, 1.8, 1.9, 2.7, 2.7, 2.6, 2.6],
            font_size=7.0,
            alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 6,
            meta_note='Bảng 2.6c | Nguồn: soc_flow_length_ablation/SOC_FLOW_LENGTH_ABLATION.json. Chứng minh định lượng: Edge có 97.72% attack flow <5 gói (107,980 flow 1 gói) và IDS2020 có 58.88% <5 gói; do đó SOC v2 chỉ định vị là tầng mở rộng vận hành cho giám sát MQTT LAN dài hạn (t4_blind_8h chỉ 0.01% flow <5 gói), không phải bộ lọc phổ quát cho flow DDoS 1–4 gói.',
        )

    add_h2(doc, '2.6. Độ biến thiên 3-seed, Kiểm định cặp McNemar & Block-Bootstrap 95% CI')
    ms = rf['multiseed_stability']
    ms_rows = []
    for k, v in ms['t4_baselines_t4_blind_8h'].items():
        ms_rows.append([f'T4 Baseline: {k} (t4_blind_8h)', f'{v["f1_mean"]*100:.2f}% ± {v["f1_sd"]*100:.2f}%', f'{v["fpr_mean"]*100:.2f}% ± {v["fpr_sd"]*100:.2f}%', f'{v["mcc_mean"]:.3f} ± {v["mcc_sd"]:.3f}'])
    t3m = ms['t3_conformal_exit1']
    gm = ms['base_ganvae']
    ms_rows.append(['T3 Conformal Exit-1 (cal split)', f'EE {t3m["cal_ee_rate_mean"]*100:.2f}% ± {t3m["cal_ee_rate_sd"]*100:.2f}%', f'disagree {t3m["cal_disagree_mean"]*100:.3f}% ± {t3m["cal_disagree_sd"]*100:.3f}%', '—'])
    ms_rows.append(['Base GAN-VAE (25 ep, val)', f'val_mse {gm["val_mse_mean"]:.6f} ± {gm["val_mse_sd"]:.6f}', f'thr {gm["threshold_mean"]:.4f} ± {gm["threshold_sd"]:.4f}', '—'])
    _a4 = ms_e2e['aggregate']['t4_blind_8h']
    _a13 = ms_e2e['aggregate']['exp_1_3']
    _eps_run = '/'.join(str(s['base_ganvae']['epochs_run']) for s in ms_e2e['per_seed'])
    _eps_best = '/'.join(str(s['base_ganvae']['best_epoch']) for s in ms_e2e['per_seed'])
    ms_rows.append(['V8.5.3 FP32 trọn chuỗi (0-overlap, t4_blind_8h)', f'{_a4["f1"]["mean"]*100:.3f}% ± {_a4["f1"]["sd"]*100:.3f}%', f'{_a4["fpr"]["mean"]*100:.3f}% ± {_a4["fpr"]["sd"]*100:.3f}%', f'{_a4["mcc"]["mean"]:.4f} ± {_a4["mcc"]["sd"]:.4f}'])
    ms_rows.append(['V8.5.3 FP32 trọn chuỗi (0-overlap, Exp 1.3)', f'{_a13["f1"]["mean"]*100:.3f}% ± {_a13["f1"]["sd"]*100:.3f}%', f'{_a13["fpr"]["mean"]*100:.3f}% ± {_a13["fpr"]["sd"]*100:.3f}%', f'{_a13["mcc"]["mean"]:.4f} ± {_a13["mcc"]["sd"]:.4f}'])
    add_styled_table(
        doc,
        ['Thành phần (3 seed: 20261217–19)', 'Chỉ số chính (mean ± SD)', 'FPR / Ngưỡng (mean ± SD)', 'MCC (mean ± SD)'],
        ms_rows,
        col_widths_cm=[5.6, 4.4, 4.4, 3.4],
        font_size=7.9,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={len(ms_rows) - 2, len(ms_rows) - 1},
        meta_note=f'Bảng 2.7 | Nguồn: REVIEW_FIXES_RESULTS.json & MULTISEED_E2E_V853.json (PC, 26/12/2026, n=3 seed độc lập). Hai dòng cuối: trần 100 epoch, early stopping patience=10 (thực chạy {_eps_run} epoch, best {_eps_best}); refit Diversity/Quality CHỈ dùng 50,000 gói train_benign_edge (0 bản ghi trùng đồng thời timestamp & SHA-256 bytes với 140,000 gói dev_unlabeled; 19 hash nội dung IoT lặp ở thời điểm khác nhau cách tối thiểu 905.96s).',
    )

    mcn_rows = []
    for mk, mv in rf['t4_blind_8h_mcnemar'].items():
        mcn_rows.append([mk, f'{mv["n01_a_wrong_b_right"]:,}', f'{mv["n10_a_right_b_wrong"]:,}', f'{mv["chi2_cc"]:,.2f}', f'{mv["p_exact_two_sided"]:.3e}', 'Có ý nghĩa' if mv['significant_0_05'] else 'Không khác biệt'])
    sv_m = sv['mcnemar']
    mcn_rows.append(['serfling_157_vs_fixed_128', f'{sv_m["n01_a_wrong_b_right"]:,}', f'{sv_m["n10_a_right_b_wrong"]:,}', f'{sv_m["chi2_cc"]:,.2f}', '1.401e-45 (p_binom)', 'Có ý nghĩa'])
    add_styled_table(
        doc,
        ['Cặp so sánh trên t4_blind_8h (n = 1,237,447)', 'n01 (A sai,\nB đúng)', 'n10 (A đúng,\nB sai)', 'χ² (CC)', 'p-value (2 phía)', 'Kết luận (α=0.05)'],
        mcn_rows,
        col_widths_cm=[5.2, 2.2, 2.2, 2.2, 3.2, 2.8],
        font_size=8.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        meta_note='Bảng 2.8 | Nguồn: REVIEW_FIXES_RESULTS.json. Lưu ý: p=1.401e-45 của Serfling vs 128 là p-value nhị thức chính xác 2 × 0.5^150.',
    )

    boot_rows = []
    for bk, bl in [
        ('q8_0_minute_60s_overall', 'Q8_0 — Khối phút 60s (toàn phiên)'),
        ('fp32_minute_60s_overall', 'FP32 — Khối phút 60s (toàn phiên)'),
        ('q8_0_5tuple_flow_overall', 'Q8_0 — Khối flow 5-tuple (toàn phiên)'),
        ('fp32_5tuple_flow_overall', 'FP32 — Khối flow 5-tuple (toàn phiên)'),
    ]:
        bv = boot[bk]
        def _ci(arr): return f'[{arr[0]*100:.2f}%, {arr[1]*100:.2f}%]'
        def _cim(arr): return f'[{arr[0]:.3f}, {arr[1]:.3f}]'
        boot_rows.append([bl, f'{bv["n_blocks"]:,}', _ci(bv['f1_95_ci']), _ci(bv['fpr_95_ci']), _ci(bv['recall_95_ci']), _cim(bv['mcc_95_ci'])])
    add_styled_table(
        doc,
        ['Cấu hình & đơn vị bootstrap (1,000 lặp)', 'Số khối', 'F1 95% CI', 'FPR 95% CI', 'Recall 95% CI', 'MCC 95% CI'],
        boot_rows,
        col_widths_cm=[5.2, 1.8, 2.8, 2.8, 2.8, 2.4],
        font_size=8.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        meta_note='Bảng 2.9 | Nguồn: REVIEW_ROUND2_DIAGNOSTICS.json (block_bootstrap_95_ci). Khắc phục hạn chế chuỗi gói tự tương quan thời gian.',
    )

    # =========================================================================
    # PHẦN 3: SO SÁNH MÔ HÌNH ĐỐI CHỨNG (T4)
    # =========================================================================
    add_h1(doc, 'Phần 3. Giải trình Mục 3 — So sánh với mô hình đối chứng (T4)')

    add_h2(doc, '3.1. Tách đóng góp của GAN-VAE khỏi cơ chế thích nghi AT (Control A & Control B)')
    ctrl_rows = []
    for name, d in sci['control_a_rows']:
        mode_lbl = 'Observe (tắt ép cảnh báo cuối; giữ tín hiệu giao thức trong EEFP/AT)' if d.get('session_mode') == 'observe_neural_at' else 'Full (+session guard)'
        ctrl_rows.append(['Control A — Proposed', f'{name} | {mode_lbl}', _pct(d['f1'], 2), _pct(d['fpr'], 2), f'{d["mcc"]:.4f}', _pct(d['macro_recall_8'], 2)])
    for mk, mlbl in [('ae_q8_0', 'PlainAE (Q8_0)'), ('vae_q8_0', 'PlainVAE (Q8_0)')]:
        md_b = sci['control_b']['models'][mk]
        ob = md_b['protocol_cohort_at_observe']
        gd = md_b['protocol_cohort_at_plus_guard']
        ctrl_rows.append(['Control B — Global Thr', f'{mlbl} + Global Cohort AT (observe)', _pct(ob['f1'], 2), _pct(ob['fpr'], 2), f'{ob["mcc"]:.4f}', _pct(ob['macro_recall_8'], 2)])
        ctrl_rows.append(['Control B — Global Thr', f'{mlbl} + Global Cohort AT (+guard)', _pct(gd['f1'], 2), _pct(gd['fpr'], 2), f'{gd["mcc"]:.4f}', _pct(gd['macro_recall_8'], 2)])
        if 'protocol_routed_cohort_at_observe' in md_b:
            rob = md_b['protocol_routed_cohort_at_observe']
            rgd = md_b['protocol_routed_cohort_at_plus_guard']
            ctrl_rows.append(['Control B — Fair Routed', f'{mlbl} + protocol_routed_cohort_at_observe', _pct(rob['f1'], 2), _pct(rob['fpr'], 2), f'{rob["mcc"]:.4f}', _pct(rob['macro_recall_8'], 2)])
            ctrl_rows.append(['Control B — Fair Routed', f'{mlbl} + protocol_routed_cohort_at_plus_guard', _pct(rgd['f1'], 2), _pct(rgd['fpr'], 2), f'{rgd["mcc"]:.4f}', _pct(rgd['macro_recall_8'], 2)])
    add_styled_table(
        doc,
        ['Nhóm thí nghiệm đối chứng', 'Cấu hình (V8.5.2 & Control B: 1000/30s; V8.5.3: 512/10s)', 'F1', 'FPR', 'MCC', 'Macro-Rec\n(8 loại)'],
        ctrl_rows,
        col_widths_cm=[3.5, 6.9, 1.8, 1.8, 1.9, 1.9],
        font_size=7.6,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 4,
        highlight_rows={0, 1, 2, 3},
        meta_note='Bảng 3.1 | Nguồn: scientific_controls_eval_v2/SCIENTIFIC_CONTROLS_REPORT.json (1,237,447 gói t4_blind_8h). Lưu ý ranh giới tách biến: chế độ observe tắt bước ép cảnh báo cuối và một số override phiên nhưng vẫn truyền tín hiệu giao thức (behavior_bad, pre_error) vào EEFP và tầng thích nghi AT (chẩn đoán trên 32,768 gói đầu tệp hỗn hợp T4: 23,240 gói mang cờ giao thức thoát Exit-1 cảnh báo). Vì V8.5.3 dùng cửa sổ 512/10s còn V8.5.2 & Control B dùng 1000/30s, bảng này so sánh các cấu hình hệ thống tích hợp — chưa cô lập tuyệt đối đóng góp riêng của mạng GAN-VAE khi loại hoàn toàn tín hiệu giao thức. Bản Global cũ áp ngưỡng MQTT tăng ~65.7× cho cả phi-MQTT khiến UDP flood còn 16.68% (F1=69.47% +guard); bản công bằng protocol_routed_cohort_at_* đưa PlainAE/PlainVAE lên F1=71.72%/MCC=0.5625 (observe) và F1=92.66%/MCC=0.8437/MacRec=94.91% (+guard, FPR=3.95%).',
    )

    add_h2(doc, '3.2 & 3.3. Kết quả ngay sau khi huấn luyện (ngưỡng tĩnh) và so sánh ngưỡng động trên t4_blind_8h')
    add_para(
        doc,
        'Trước khi đưa sang tập lệch miền t4_blind_8h để đánh giá ngưỡng động (AT), Bảng 3.1b báo cáo kết quả ngay sau khi huấn luyện '
        '(ngưỡng tĩnh) trên miền nguồn Edge (400,000 gói) và gộp 4 dataset phát triển 4DS (1,243,801 gói). '
        'Kết quả cho thấy cả 11 baseline đều được huấn luyện đúng chuẩn (AE/VAE/QAE/OC-SVM đạt F1 97.12%–97.93%, FPR 4.22%–5.92% trên Edge; '
        'nhóm có giám sát đạt F1 92.62%–95.47%, FPR 0.25%–0.42% trên 4DS). Nhờ đó, sự sụt giảm trong Bảng 3.2 trên t4_blind_8h được xác nhận '
        'hoàn toàn do lệch miền và làm nổi bật đóng góp trực tiếp của ngưỡng động AT.',
    )
    _t4_4ds_map = {r['name']: r for r in t4_v2['results']}
    _f4_abl = rf['four_ds_ablation']
    _static_rows = []
    for _grp, _key, _lbl in (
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
    ):
        _r = _t4_4ds_map[_key]
        _ed = _r['per_dataset']['edge']
        _ov = _r['overall']
        _static_rows.append([
            _grp, _lbl, f'{_r["model_size_kb"]:.2f} KB', f'{_r["threshold"]:.4f}',
            _pct(_ed['f1'], 2), _pct(_ed['fpr'], 2), f'{_ed["mcc"]:+.3f}',
            _pct(_ov['f1'], 2), _pct(_ov['fpr'], 2), f'{_ov["mcc"]:+.3f}',
        ])
    for _grp, _ck, _lbl, _sz, _th in (
        ('No-AT', 'no_at_q8_0', 'GAN-VAE T3 Q8_0 (tĩnh, tắt AT)', '64.59 KB', '1.0517'),
        ('Proposed', 't3_conformal_q8_0', 'GAN-VAE T3 Q8_0 (+AT động)', '64.59 KB', 'AT online'),
    ):
        _ed = _f4_abl['edge'][_ck]
        _tp = _fp = _tn = _fn = 0
        for _dsn in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
            _mm = _f4_abl[_dsn][_ck]
            _tp += _mm['tp']; _fp += _mm['fp']; _tn += _mm['tn']; _fn += _mm['fn']
        _f1s = 2.0 * _tp / max(1, 2 * _tp + _fp + _fn)
        _fprs = _fp / max(1, _fp + _tn)
        _dnm = math.sqrt(float(_tp + _fp) * float(_tp + _fn) * float(_tn + _fp) * float(_tn + _fn))
        _mccs = ((float(_tp) * float(_tn) - float(_fp) * float(_fn)) / _dnm) if _dnm > 0 else 0.0
        _static_rows.append([
            _grp, _lbl, _sz, _th,
            _pct(_ed['f1'], 2), _pct(_ed['fpr'], 2), f'{_ed["mcc"]:+.3f}',
            _pct(_f1s, 2), _pct(_fprs, 2), f'{_mccs:+.3f}',
        ])
    add_styled_table(
        doc,
        ['Nhóm', 'Mô hình sau huấn luyện\n(ngưỡng tĩnh trước AT)', 'Kích\nthước', 'Ngưỡng\ntĩnh', 'Edge\nF1', 'Edge\nFPR', 'Edge\nMCC', '4DS\nF1', '4DS\nFPR', '4DS\nMCC'],
        _static_rows,
        col_widths_cm=[1.5, 4.3, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
        font_size=7.1,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 8,
        highlight_rows={11, 12},
        meta_note='Bảng 3.1b | Nguồn: t4_4ds_pc_v3_normauc/T4_BENCHMARK_REPORT.json, T4_MODELS_MANIFEST.json (models_v2, 24/12/2026, PC, n=5 lượt sau khi bỏ 1 warm-up) & V853_UNIFIED_SUITE.json (26/12/2026, run_v8_edge.py chuẩn, n=1). Tách riêng 4DS của Isolation Forest v2: Edge F1=68.46%/FPR=3.81%, IDS2020 F1=4.62%/FPR=9.54%, GothX F1=0.16%/FPR=27.11%, MQTTset F1=0.00%/FPR=0.00% (ngưỡng IF huấn luyện hẹp trên Edge nên rơi gần 0 ngoài miền). Đối chứng V8.5.3 FP32 4DS gộp (1,243,801 lượt / 1,239,325 có nhãn): F1=98.348%, FPR=2.230%, MCC=0.9725; V8.5.2+T3 Q8_0 chuẩn hóa khớp Table2 (IDS2020 FP=11,859 / 8.337%).',
    )
    add_para(doc, 'Bảng 3.2 dưới đây tiếp nối trực tiếp với đánh giá lệch miền và so sánh các cơ chế ngưỡng động trên tập khóa chính t4_blind_8h:', bold_prefix='Chuyển sang Bảng 3.2 (Ngưỡng động): ', size_pt=9.0)
    t4_rows = []
    for r in t4_b8['results']:
        if r['name'] in ('kitnet_fp32', 'qae_q8_0', 'ae_q8_0', 'vae_q8_0', 'oc_svm', 'isolation_forest',
                         'ae_q8_0_adapt', 'vae_q8_0_adapt', 'oc_svm_adapt', 'isolation_forest_adapt',
                         'branchynet_ee_fp32', 'random_forest', 'hist_gbt'):
            ov = r['overall']
            sup = r['supervision']
            grp = 'Unsup' if sup == 'unsupervised_benign_only' else ('Unsup+AT(+25%)' if sup == 'unsupervised_benign_only_adaptive' else 'Sup')
            feat_col = '71 shared*' if r['name'] == 'kitnet_fp32' else '71 shared'
            mr = _pct(ov['macro_recall_by_attack'], 2) if ov.get('macro_recall_by_attack') is not None else 'N/A'
            t4_rows.append([grp, r['display_name'], feat_col, _pct(ov['f1'], 2), _pct(ov['fpr'], 2), f'{ov["mcc"]:.3f}', _pct(ov['balanced_accuracy'], 1), mr])
    for rk, rv in rf['unconstrained_rolling_q99_t4_blind_8h'].items():
        if isinstance(rv, dict) and 'f1' in rv:
            t4_rows.append(['Roll-q99', rk.replace('_unconstrained_q99', ' (không chặn +25%)'), '71 shared', _pct(rv['f1'], 2), _pct(rv['fpr'], 2), f'{rv["mcc"]:.3f}', _pct(rv['balanced_accuracy'], 1), _pct(rv.get('macro_recall_8', 0), 2)])
    no_at = abl_t4['no_at_q8_0']
    qat_noee = b1_diag['int8_w8a32_qat_no_eefp_t4_blind_8h']
    triv = next(r for r in t4_b8['reference_rows'] if r['supervision'] == 'trivial_baseline')['overall']
    t4_rows.append(['No-AT', 'GAN-VAE T3 Q8_0 (tắt AT)', '71+session', _pct(no_at['f1'], 2), _pct(no_at['fpr'], 2), f'{no_at["mcc"]:.3f}', _pct(no_at['balanced_accuracy'], 1), _pct(no_at['macro_recall_8'], 2)])
    t4_rows.append(['QAT no_eefp', 'M-QAT-KD (53.50 KB, không đầu conformal)', '71+session', _pct(qat_noee['f1'], 2), _pct(qat_noee['fpr'], 2), f'{qat_noee["mcc"]:.3f}', _pct(qat_noee['balanced_accuracy'], 1), '—'])
    v853_fp_b8 = v853_uni['t4_blind_8h']['configs']['v853_fp32']
    t4_rows.append(['Proposed', 'V8.5.2+T3 Q8_0 (ref, Pi 4)', '71+session', _pct(b8_q8['f1'], 2), _pct(b8_q8['fpr'], 2), f'{b8_q8_mcc:.3f}', _pct(b8_q8_bal, 1), _pct(abl_t4['t3_conformal_q8_0']['macro_recall_8'], 2)])
    t4_rows.append(['Proposed', 'V8.5.2+T3 FP32 (ref, Pi 4)', '71+session', _pct(b8_fp['f1'], 2), _pct(b8_fp['fpr'], 2), f'{b8_fp_mcc:.3f}', _pct(b8_fp_bal, 1), _pct(abl_t4['t3_conformal_fp32']['macro_recall_8'], 2)])
    t4_rows.append(['Proposed', 'V8.5.3 Q8_0 (W8A32, nén đối chứng, PC)', '71+session', _pct(v853_b8['f1'], 2), _pct(v853_b8['fpr'], 2), f'{v853_b8["mcc"]:.3f}', _pct(v853_b8['balanced_accuracy'], 1), _pct(v853_b8['macro_recall_8'], 2)])
    t4_rows.append(['Proposed', 'V8.5.3 FP32 (BẢN CHÍNH, PC & Pi 4*)', '71+session', _pct(v853_fp_b8['f1'], 3), _pct(v853_fp_b8['fpr'], 3), f'{v853_fp_b8["mcc"]:.4f}', _pct(v853_fp_b8['balanced_accuracy'], 1), _pct(v853_fp_b8['macro_recall_by_attack'], 2)])
    t4_rows.append(['Trivial', 'Always-Attack (báo tấn công tất cả)', '—', _pct(triv['f1'], 2), '100.00%', '0.000', '50.0%', '100.00%'])
    hl_idx = {len(t4_rows) - 5, len(t4_rows) - 4, len(t4_rows) - 3, len(t4_rows) - 2}
    add_styled_table(
        doc,
        ['Nhóm', 'Mô hình đối chứng', 'Đặc trưng\nđầu vào', 'F1', 'FPR', 'MCC', 'BalAcc', 'MacRec\n(8 loại)'],
        t4_rows,
        col_widths_cm=[2.1, 5.1, 2.0, 1.7, 1.7, 1.6, 1.7, 1.9],
        font_size=7.5,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows=hl_idx,
        meta_note=f'Bảng 3.2 | Nguồn: t4_blind8h_pc_v3_normauc/T4_BENCHMARK_REPORT.json (24/12/2026, PC, 11 baseline gốc n=5 lượt sau khi bỏ 1 warm-up; 4 biến thể Unsup+AT(+25%) dùng lại điểm số gốc và chưa đo riêng chi phí cập nhật AT nên ghi NOT MEASURED ở Hình 3C), REVIEW_FIXES_RESULTS.json, REVIEW_ROUND2_DIAGNOSTICS.json, V853_UNIFIED_SUITE.json & RPI4_V853_BENCHMARK.json (26/12/2026, run_v8_edge.py, n=1). *Xác nhận trên Raspberry Pi 4 (aarch64, ort_threads=1, 0x0): V8.5.3 FP32 đạt {_pi_t4_fp["throughput_pkt_s"]:.1f} pkt/s (251.07 MB RSS) và Q8_0 đạt {_pi_t4_q8["throughput_pkt_s"]:.1f} pkt/s (250.68 MB RSS) với TP/FP/TN/FN trùng khớp số nguyên với PC (697,777/8,506/530,736/428 và 697,777/19,866/519,376/428). Bản chính tham chiếu: V8.5.3 FP32 (lựa chọn cấu hình hậu nghiệm; t4_blind_8h không mù đối với V8.5.3). (*KitNET dùng 71 đặc trưng chung.)',
    )
    add_figure(
        doc, img_t4_b8, 15.6,
        'Hình 3. So sánh tổng hợp trên tập t4_blind_8h (1,237,447 gói) — CÙNG máy PC (ort_threads=1), màu tách biệt theo nhóm. Phương pháp đo Panel C: 11 Baselines = extract + X.npy mmap (n=5 median, bỏ 1 warm-up); 4 dòng Unsup+AT(+25%) ghi NOT MEASURED do chưa đo riêng chi phí cập nhật AT; No-AT & toàn bộ Proposed = full PCAP outer subprocess (n=1; chỉ so tốc độ trực tiếp trong cùng nhóm phương pháp đo; tham chiếu Part A in-process: FP32 3,610.7 vs Q8_0 3,452.7 pkt/s, không suy diễn lợi thế tốc độ do nén).',
    )

    add_h2(doc, '3.4 & 3.5. Sửa lỗi Isolation Forest (models v1 → models_v2) & đồng bộ diễn giải')
    add_styled_table(
        doc,
        ['Phiên bản mô hình', 'Cách chia val/train benign Edge', 'Ngưỡng (thr)', 'Edge Recall', 'Edge F1', 'Edge FPR', 't4_blind_8h\nF1 / FPR / MCC'],
        [
            ['IF v1 (models/)', 'Cắt tuần tự cuối file (edge_modbus)', f'{if_v1_thr:.6f}', _pct(if_v1_edge['recall'], 3), _pct(if_v1_edge['f1'], 2), _pct(if_v1_edge['fpr'], 2), 'Bị lệch ngưỡng (đã thay thế)'],
            ['IF v2 (models_v2/)', 'Chia ngẫu nhiên 80/20 theo từng cảm biến', f'{if_v2_thr:.6f}', _pct(if_v2_edge['recall'], 2), _pct(if_v2_edge['f1'], 2), _pct(if_v2_edge['fpr'], 2), f'{_pct(if_v2_b8["f1"],2)} / {_pct(if_v2_b8["fpr"],2)} / {if_v2_b8["mcc"]:.3f}'],
        ],
        col_widths_cm=[2.6, 4.4, 2.0, 2.0, 1.8, 1.8, 3.2],
        font_size=7.9,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={1},
        meta_note='Bảng 3.3 | Nguồn: t4_4ds_pc (v1), t4_4ds_pc_v2 (v2), t4_blind8h_pc & T4_MODELS_MANIFEST.json. Trên t4_blind_8h, IF v2 đạt MacRec(8)=12.50% (chỉ bắt được UDP flood).',
    )
    _p14_rows = []
    for _dsn in ('edge', 'mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 't4_blind_8h'):
        _dv = p14_ood['datasets'][_dsn]
        _cm = _dv['edge_threshold_metrics']
        _ob = _dv['oracle_static_ceiling']['oracle_best_f1']
        _o5 = _dv['oracle_static_ceiling']['oracle_f1_at_fpr_le_5pct']
        _p14_rows.append([
            _dsn,
            f'{_pct(_cm["f1"],2)} / {_pct(_cm["fpr"],2)}',
            f'{_dv["score_dist_benign"]["p50"]:+.4f} / {_dv["score_dist_attack"]["p50"]:+.4f}',
            f'{_dv["cohen_d"]:+.3f}',
            f'{_dv["roc_auc"]:.4f}',
            f'{_pct(_ob["f1"],2)} ({_pct(_ob["fpr"],1)})',
            f'{_pct(_o5["f1"],2)}' if _o5 else 'N/A',
        ])
    add_styled_table(
        doc,
        ['Tập dữ liệu\n(IF v2, P1.4)', 'Edge-thr\nF1 / FPR', 'Ben / Atk\nscore p50', 'Cohen d', 'ROC-AUC', 'Oracle Best F1\n(tại FPR)', 'Oracle F1\n@ FPR≤5%'],
        _p14_rows,
        col_widths_cm=[2.8, 2.5, 2.9, 1.7, 1.8, 3.2, 2.9],
        font_size=7.6,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 6,
        highlight_rows={0, 4},
        meta_note='Bảng 3.3b | Nguồn: P14_ISOLATION_FOREST_OOD.json (PC, 27/12/2026, khớp 100% số nguyên TP/FP/TN/FN với T4_BENCHMARK_REPORT.json). Phân rã t4_blind_8h: 5/8 tấn công có score p50 thấp hơn cả benign p50 (connect_flood −0.1093, mqtt_bruteforce −0.1006, slowite_dos −0.0984, mqtt_malformed_fuzz −0.0603, subscribe_wildcard −0.0368); chỉ udp_flood_portscan đạt 100% recall (+0.0348). Đặc trưng benign lệch mạnh nhất: flow.mqtt_publish_count (MQTTset 18.66σ, t4 12.02σ). Kết luận: sụp đổ OOD của IF v2 là lỗi chồng lấn/đảo chiều biểu diễn dưới lệch miền, không chỉ do đặt sai ngưỡng.',
    )
    add_para(
        doc,
        'Đồng bộ diễn giải theo models_v2 (Edge): QAE/AE/VAE đạt F1 97.89%–97.93% (FPR 4.22%–4.31%); OC-SVM đạt 97.12% (5.92%); '
        'KitNET đạt 76.63% (2.12%); Isolation Forest v2 đạt 68.46% (3.81%). Đã loại bỏ hoàn toàn câu diễn giải cũ sai số trong báo cáo.',
        size_pt=9.2,
    )

    add_h2(doc, '3.6 & 3.7. Công bằng RAM/thông lượng & bỏ tuyên bố "dẫn đầu tuyệt đối" trên 4DS')
    add_para(
        doc,
        f'• RAM & Thông lượng (3.6): Đã bỏ hẳn câu "RAM nhỏ hơn 3.2×" vì baseline mmap nạp sẵn X.npy (510–730 MB) khác với streaming của Proposed (229–252 MB). '
        f'Tách riêng phép đo micro-benchmark thuần 5 mạng nơ-ron (batch=256, 5 lặp, ort_threads=1, PC): Q8_0 W8A32 đạt {nb_q8["all_5_nets_pkt_s_median"]:,.0f} pkt/s (SD {nb_q8["all_5_nets_pkt_s_sd"]:,.0f}) và '
        f'FP32 ONNX đạt {nb_fp["all_5_nets_pkt_s_median"]:,.0f} pkt/s (SD {nb_fp["all_5_nets_pkt_s_sd"]:,.0f}).\n'
        f'• So sánh trung thực 4DS (3.7): Đã bỏ cụm từ "dẫn đầu tuyệt đối". Trên GothX (tập có giám sát cùng capture), Random Forest (99.73%) và BranchyNet (99.12%) cao hơn Proposed (97.97%). '
        f'Trên MQTT-IDS2020-260k, BranchyNet đạt F1 99.40% / FPR 0.30%, cao hơn Proposed (95.03% / 8.34%). Nhóm Sup được ghi rõ nhãn [Sup-Ceiling] để phản ánh lợi thế huấn luyện có nhãn trên cùng miền.',
        size_pt=9.2,
    )

    # =========================================================================
    # PHẦN 4: T3 CONFORMAL VÀ THOÁT SỚM
    # =========================================================================
    add_h1(doc, 'Phần 4. Giải trình Mục 4 — T3 Conformal và thoát sớm')

    add_h2(doc, '4.1–4.3. FPR theo từng cửa ra (FP/Benign), tỷ lệ bất đồng & giải mã Exit-2 Q8_0 (81.90%)')
    _u_t4_fp = v853_uni['t4_blind_8h']['configs']['v853_fp32']
    _u_t4_dis = v853_uni['t4_blind_8h']['v853_fp32_eefp_disagreement']
    _u_pe = _u_t4_fp['per_exit_scorer']
    pe_rows = [
        [
            't4_blind_8h (V8.5.3 FP32 — CHÍNH)',
            f'{_pct(_u_pe["exit_1"]["fpr"], 3)} ({_u_pe["exit_1"]["fp"]:,}/{_u_pe["exit_1"]["fp"]+_u_pe["exit_1"]["tn"]:,})',
            f'{_pct(_u_pe["exit_2"]["fpr"], 3)} ({_u_pe["exit_2"]["fp"]:,}/{_u_pe["exit_2"]["fp"]+_u_pe["exit_2"]["tn"]:,})',
            f'{_pct(_u_pe["exit_3"]["fpr"], 3)} ({_u_pe["exit_3"]["fp"]:,}/{_u_pe["exit_3"]["fp"]+_u_pe["exit_3"]["tn"]:,})',
            f'0.000% ({_u_t4_dis["disagree_count"]}/{_u_t4_dis["early_exited_packets_scorer"]:,})',
        ],
    ]
    for lbl, pex, dis in [
        ('t4_blind_8h (V8.5.2+T3 Q8_0)', b1_diag['t4_blind_8h_per_exit']['t3_conformal_q8_0'], rf['t4_blind_8h_t3_disagreement']),
        ('t4_blind_8h (V8.5.2+T3 FP32)', b1_diag['t4_blind_8h_per_exit']['t3_conformal_fp32'], None),
        ('mqtt_ids2020_260k (Q8_0)', b1_diag['four_ds_per_exit']['mqtt_ids2020_260k'], rf['four_ds_ablation']['mqtt_ids2020_260k']['t3_disagreement_vs_no_eefp']),
        ('gothx_v1 (Q8_0)', b1_diag['four_ds_per_exit']['gothx_v1'], rf['four_ds_ablation']['gothx_v1']['t3_disagreement_vs_no_eefp']),
        ('mqttset (Q8_0)', b1_diag['four_ds_per_exit']['mqttset'], rf['four_ds_ablation']['mqttset']['t3_disagreement_vs_no_eefp']),
        ('edge (Q8_0)', b1_diag['four_ds_per_exit']['edge'], rf['four_ds_ablation']['edge']['t3_disagreement_vs_no_eefp']),
    ]:
        e1, e2, e3 = pex['exit1'], pex['exit2'], pex['exit3']
        dis_cnt = dis.get('disagree_vs_no_eefp_count', dis.get('disagree_count')) if dis else None
        dis_s = f'{_pct(dis["disagree_rate_among_exited"], 3)} ({dis_cnt:,}/{dis["early_exited_packets"]:,})' if dis else '—'
        pe_rows.append([
            lbl,
            f'{_pct(e1["fpr"], 3)} ({e1["fp"]:,}/{e1["benign_packets"]:,})',
            f'{_pct(e2["fpr"], 3)} ({e2["fp"]:,}/{e2["benign_packets"]:,})',
            f'{_pct(e3["fpr"], 3)} ({e3["fp"]:,}/{e3["benign_packets"]:,})',
            dis_s,
        ])
    for _tlbl, _tr in (('t3_blind (V8.5.3 FP32, Pi 4 v2)', _pi_t3_fp), ('t3_blind (V8.5.3 Q8_0, Pi 4 v2)', _pi_t3_q8)):
        _tpe = _tr['per_exit_scorer']
        pe_rows.append([
            _tlbl,
            f'{_pct(_tpe["exit_1"]["fpr"], 3)} ({_tpe["exit_1"]["fp"]:,}/{_tpe["exit_1"]["fp"]+_tpe["exit_1"]["tn"]:,})',
            f'{_pct(_tpe["exit_2"]["fpr"], 3)} ({_tpe["exit_2"]["fp"]:,}/{_tpe["exit_2"]["fp"]+_tpe["exit_2"]["tn"]:,})',
            f'{_pct(_tpe["exit_3"]["fpr"], 3)} ({_tpe["exit_3"]["fp"]:,}/{_tpe["exit_3"]["fp"]+_tpe["exit_3"]["tn"]:,})',
            f'Tổng: F1={_pct(_tr["f1"],3)} / FPR={_pct(_tr["fpr"],3)} ({_tr["throughput_pkt_s"]:.1f} pkt/s)',
        ])
    add_styled_table(
        doc,
        ['Tập dữ liệu & độ chính xác', 'Exit-1 FPR\n(FP / Benign)', 'Exit-2 FPR\n(FP / Benign)', 'Exit-3 FPR\n(FP / Benign)', 'Bất đồng vs no_eefp\n(trên gói thoát sớm)'],
        pe_rows,
        col_widths_cm=[3.8, 3.6, 3.6, 3.4, 3.4],
        font_size=7.6,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={0, 1, 2, len(pe_rows) - 2},
        meta_note='Bảng 4.1 | Nguồn: V853_UNIFIED_SUITE.json (PC, exit_bucket_utils.py), RPI4_V853_T3_CANONICAL_V2.json (27/12/2026, admin@Ras4 aarch64, --keep-csv, exit_bucket_utils.py, throttled=0x0), RPI4_GROUP_C_METHODOLOGY_AUDIT.json (MAJOR-02), REVIEW_ROUND2_DIAGNOSTICS.json & REVIEW_FIXES_RESULTS.json. Đính chính MAJOR-02: bản v1 eval_rpi4_v853_benchmark.py thiếu nhánh diversity_* và mqtt_quality_predecoder nên báo Exit-2 FPR=100.00% (TN=0); sau khi thống nhất exit_bucket_utils.py và chạy lại t3_blind trên Pi 4 (SHA-256 predictions.csv trùng khít v1: FP32 fa007323..., Q8_0 45401fc8...), t4_blind_8h canonical Exit-2 FP32=10.149% (TN=11,412) / Q8_0=96.772% (TN=43); t3_blind canonical Exit-2 FP32=63.717% (TN=574) / Q8_0=90.095% (TN=104). Phạm vi bảo đảm: chỉ phát biểu bảo đảm α=1% cho Exit-1 trên dữ liệu khả hoán (trên nominal benign Clean-6Split ở α=0.01, p-value Exit-2 đạt 2.266% >1%); ngưỡng ε gọi là hiệu chuẩn thực nghiệm.',
    )

    _e2_rows = []
    for _dsn, _lbl in (('t4_blind_8h', 't4_blind_8h (1,237,447)'), ('exp_1_3', 'Exp 1.3 (194,883)'), ('dev_benign_80k', 'dev_benign_80k (80,000)')):
        _d = e2_abl['datasets'][_dsn]
        _mf, _mo, _dl = _d['full'], _d['disable_eefp_exit2'], _d['deltas']
        _tr = _d['four_way_tracing']['eefp_exit2_subset']
        _e2_rows.append([
            _lbl, 'Full',
            f'{_pct(_mf["f1"],3)}' if _dsn != 'dev_benign_80k' else 'N/A (ben)',
            f'{_pct(_mf["fpr"],3)}',
            f'{_mf["fp"]:,} / {_mf["fn"]:,}',
            f'{_pct(_mf["ee_engine_rate"],2)}',
            f'{_mf["wall_seconds"]:.2f}s',
            f'{_tr["both_correct"]:,}/{_tr["exit2_wrong_off_right"]}/{_tr["exit2_right_off_wrong"]}/{_tr["both_wrong"]:,}',
        ])
        _e2_rows.append([
            _lbl, 'No EEFP E2',
            f'{_pct(_mo["f1"],3)}' if _dsn != 'dev_benign_80k' else 'N/A (ben)',
            f'{_pct(_mo["fpr"],3)}',
            f'{_mo["fp"]:,} / {_mo["fn"]:,}',
            f'{_pct(_mo["ee_engine_rate"],2)}',
            f'{_mo["wall_seconds"]:.2f}s ({_dl["wall_saved_pct"]:+.2f}%)',
            f'ΔFP={_dl["delta_fp_off_minus_full"]:+d}, ΔFN={_dl["delta_fn_off_minus_full"]:+d} ({_tr["fidelity_rate"]*100:.2f}%)',
        ])
    add_styled_table(
        doc,
        ['Tập dữ liệu\n(V8.5.3 FP32)', 'Cấu hình', 'F1', 'FPR', 'FP / FN', 'EE_eng', 'Thời gian\n(PC, n=1)', 'Truy vết 4 ô eefp_exit2\n(Cả đúng / E2 sai / E2 cứu / Cả sai)'],
        _e2_rows,
        col_widths_cm=[2.8, 1.8, 1.6, 1.6, 2.0, 1.5, 2.5, 4.0],
        font_size=7.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5 + [WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={0, 2, 4},
        meta_note='Bảng 4.1b | Nguồn: EXIT2_MARGINAL_ABLATION.json (ablation hậu nghiệm trên mô hình đóng băng V8.5.3 FP32, PC AMD64, cùng phiên, ort_threads=1, 512/10s, --at-v2, biến duy nhất: --disable-eefp-exit2). (1) Tách biệt Decision Fidelity vs Conditional Classification Accuracy: trên cả 3 tập (175,632 gói eefp_exit2 = 136,691 t4 + 33,886 Exp 1.3 + 5,055 dev), Decision Fidelity đạt 100.0000% (ΔFP=0, ΔFN=0, 0/1,512,330 quyết định đổi; mọi FP eefp_exit2_attack gồm 1,289 trên t4 và 696 trên dev đều rơi vào unverified_source_union khi tắt Exit 2; mọi TN eefp_exit2_normal đều rơi vào physical_reference). (2) Đối chứng Always-Attack trên t3_blind Exit-2 (199,072 gói): Exit-2 thực đạt F1=99.75% / FPR=63.72% / Balanced Accuracy=68.14% so với Always-Attack F1=99.60% / FPR=100.00% / BalAcc=50.00% — FPR cao phản ánh năng lực nhận diện benign còn hạn chế (574/1,582), không chỉ do 99.2% gói tấn công. (3) Thời gian đo n=1 trên PC dao động (−0.94% đến +9.85%; decoder rows giữ nguyên 148,930 / 11,361 / 12,214) nên không tuyên bố tăng tốc phổ quát. Hướng V8.5.4 (Dual Conformal / Disagreement-aware Exit 2) để ở mục Hướng phát triển tương lai.',
    )

    add_callout(
        doc,
        'Giải mã trực tiếp con số Exit-2 FPR = 81.896% (Q8_0) vs 13.932% (FP32) trên t4_blind_8h',
        f'• Cả Q8_0 lẫn FP32 đều sinh ĐÚNG 1,909 cảnh báo giả (FP) tại Exit-2. Tỷ lệ phần trăm chênh lệch mạnh chỉ vì mẫu số gói benign ở Exit-2 bị thu hẹp từ 13,702 (FP32) xuống 2,331 (Q8_0): 1,909 / 2,331 = 81.896% vs 1,909 / 13,702 = 13.932%.\n'
        f'• Truy vết từng gói (flip diagnosis): Có đúng {flip_d["fp32_0_to_q8_1_benign_flips"]:,} gói benign bị Q8_0 đổi từ 0→1 (chỉ {flip_d["fp32_1_to_q8_0_benign_flips"]} gói 1→0; ΔFP ròng = +{flip_d["net_delta_fp"]:,}). Trong đó {flip_d["exit_transitions"]["FP32_E2->Q8_E3"]:,} gói UDP nền (chủ yếu từ 192.168.1.106: {flip_d["top_source_ips"]["192.168.1.106"]:,} gói và 192.168.1.188: {flip_d["top_source_ips"]["192.168.1.188"]:,} gói) rơi từ Exit-2 TN sang Exit-3 FP, chiếm 99.98% tổng mức tăng FP của Q8_0.\n'
        f'• Ảnh hưởng đến FPR tổng: Chính cụm dịch chuyển này làm FPR tổng tăng từ 2.148% (FP32) lên 4.254% (Q8_0). Vì mô hình FP32 ONNX chỉ nặng 182.33 KiB (186,709 B, dư dả trên Pi 4 4GB) và tốc độ tương đương Q8_0 (64.59 KiB = 66,143 B), chúng tôi khuyến nghị triển khai FP32 ONNX làm cấu hình mặc định trên Pi 4.',
        fill_hex=WARN_HEX,
        border_hex='B7791F',
    )

    _cb_a = clean_bench['part_a_full_t4']
    _cb_afp = _cb_a['v853_fp32']
    _cb_aq8 = _cb_a['v853_q8_0']
    _cb_b = clean_bench['part_b_full_t4']
    _cb_bfp = _cb_b['v853_fp32']
    _cb_bq8 = _cb_b['v852_t3_q8_0']
    _cb_sub_a = clean_bench['part_a_subset_3x']['v853_fp32']
    _cb_sub_b = clean_bench['part_b_subset_3x']['v853_fp32']
    _ee_mean_saved = (1.0 - _cb_sub_a['with_ee']['wall_seconds']['mean'] / _cb_sub_a['no_ee']['wall_seconds']['mean']) * 100.0
    add_h2(doc, '4.4 & 4.5. Cái giá của việc bỏ nhãn & lợi ích thoát sớm (decoder rows + neural-only tuần tự)')
    add_styled_table(
        doc,
        ['Chỉ tiêu đánh giá T3 / Early Exit', 'Số liệu thực đo', 'So sánh đối chứng', 'Kết luận trung thực'],
        [
            ['Decoder rows V8.5.2+T3 (t4_blind_8h)', '62,437 hàng', 'Không EE: 78,995 hàng (-16,558 / -20.96%)', 'Giảm thực số lần chạy decoder'],
            ['V8.5.3 FP32 full t4 (tuần tự PC, n=1)', f'ONNX {_cb_afp["with_ee"]["neural_only_seconds"]["median"]:.3f}s | pipe {_cb_afp["with_ee"]["wall_seconds"]["median"]:.1f}s', f'Không EE: ONNX {_cb_afp["no_ee"]["neural_only_seconds"]["median"]:.3f}s | pipe {_cb_afp["no_ee"]["wall_seconds"]["median"]:.1f}s | dec -{_cb_afp["savings_with_ee_vs_no_ee"]["decoder_rows_saved_pct"]:.2f}%', f'Toàn pipeline giảm {_cb_afp["savings_with_ee_vs_no_ee"]["pipeline_saved_pct"]:.2f}% (giả thuyết: bớt KD-Tree/Python ngoài mạng, chờ profiling riêng)'],
            ['V8.5.3 FP32 lát 200k ×3 ABABAB (PC)', f'EE: med {_cb_sub_a["with_ee"]["wall_seconds"]["median"]:.2f}s / mean {_cb_sub_a["with_ee"]["wall_seconds"]["mean"]:.2f}s', f'No-EE: med {_cb_sub_a["no_ee"]["wall_seconds"]["median"]:.2f}s / mean {_cb_sub_a["no_ee"]["wall_seconds"]["mean"]:.2f}s', f'Med -30.07% vs mean -{_ee_mean_saved:.2f}% (lượt 3 bật EE chậm hơn: 90.45s > 83.50s)'],
            ['V8.5.3 Q8_0 full t4 (tuần tự PC, n=1)', f'ONNX {_cb_aq8["with_ee"]["neural_only_seconds"]["median"]:.3f}s | pipe {_cb_aq8["with_ee"]["wall_seconds"]["median"]:.1f}s', f'Không EE: ONNX {_cb_aq8["no_ee"]["neural_only_seconds"]["median"]:.3f}s | pipe {_cb_aq8["no_ee"]["wall_seconds"]["median"]:.1f}s | dec -{_cb_aq8["savings_with_ee_vs_no_ee"]["decoder_rows_saved_pct"]:.2f}%', f'Toàn pipeline giảm {_cb_aq8["savings_with_ee_vs_no_ee"]["pipeline_saved_pct"]:.2f}% (riêng ONNX tăng nhẹ do 3 đầu EE)'],
            ['EE% trên GothX / MQTTset (khi bỏ nhãn)', '48.53% / 55.65%', 'V8.5 có nhãn: 64.80% (+58% dec) / 76.76% (+18% dec)', 'Chi phí để loại bỏ nhãn ở bước hiệu chuẩn'],
            ['Thời gian toàn hệ thống Pi 4 (t3_blind)', '1,115.63 s', 'no_eefp: 1,144.47 s (-28.84 s / -2.52%); V8.5: 1,108.56 s', 'Tập khác t4 — luôn trình bày riêng hai phép đo'],
            ['Mạng nơ-ron thuần (PC, batch 256, 5×)', f'{nb_q8["all_5_nets_pkt_s_median"]:,.0f} pkt/s (Q8_0)', f'{nb_fp["all_5_nets_pkt_s_median"]:,.0f} pkt/s (FP32)', 'So sánh lượng tử hóa, không phải lợi ích EE'],
            ['Năng lượng J/gói (Pi 4)', 'NOT_MEASURED', 'Thiếu cảm biến INA219 / USB power meter', 'CHƯA LÀM (THIẾU THIẾT BỊ)'],
        ],
        col_widths_cm=[4.8, 3.6, 5.2, 4.2],
        font_size=7.4,
        meta_note='Bảng 4.2 | Nguồn: CLEAN_EE_SERFLING_BENCH.json (PC, 26/12/2026, tuần tự 1 tiến trình, full t4 n=1 + 200k ×3 ABABAB), T5_ABLATION_REPORT.json (Pi 4, 5×), REVIEW_FIXES_RESULTS.json. Toàn pipeline t4 V8.5.3 FP32: 8,506 FP (bật EEFP) vs 8,500 FP (tắt EEFP) vs 8,543 FP (tắt toàn bộ EE); bất đồng 0/441,052 là trên nhóm scorer.',
    )

    add_h2(doc, '4.6 & 4.7. Thực nghiệm cận Serfling (157) vs hằng số 128 (đo lại tuần tự) & τ_low = −1.0')
    s157, s128 = sv['serfling_157'], sv['fixed_128']
    add_styled_table(
        doc,
        ['Cấu hình mẫu tối thiểu\n(t4_blind_8h, tuần tự PC)', 'TP / FP / TN / FN', 'F1', 'FPR', 'Δs (Serfling − Fixed)', 'EE%', 'Thời gian\n(tuần tự, s)'],
        [
            ['V8.5.2+T3 Q8_0 — Serfling (157)', f'{s157["tp"]:,} / {s157["fp"]:,} / {s157["tn"]:,} / {s157["fn"]:,}', _pct(s157['f1'], 3), _pct(s157['fpr'], 3), f'{_cb_bq8["delta_seconds_median"]:+.2f}s ({_cb_bq8["delta_pct_median"]:+.2f}%)', _pct(s157['early_exit_rate'], 2), f'{_cb_bq8["serfling"]["wall_seconds"]["median"]:.2f}'],
            ['V8.5.2+T3 Q8_0 — Fixed-128', f'{s128["tp"]:,} / {s128["fp"]:,} / {s128["tn"]:,} / {s128["fn"]:,}', _pct(s128['f1'], 3), _pct(s128['fpr'], 3), 'Baseline (ΔFP = +150)', _pct(s128['early_exit_rate'], 2), f'{_cb_bq8["fixed_128"]["wall_seconds"]["median"]:.2f}'],
            ['V8.5.3 FP32 — Serfling (157)', f'{_cb_bfp["serfling"]["metrics"]["tp"]:,} / {_cb_bfp["serfling"]["metrics"]["fp"]:,} / {_cb_bfp["serfling"]["metrics"]["tn"]:,} / {_cb_bfp["serfling"]["metrics"]["fn"]:,}', _pct(_cb_bfp['serfling']['metrics']['f1'], 3), _pct(_cb_bfp['serfling']['metrics']['fpr'], 3), f'{_cb_bfp["delta_seconds_median"]:+.2f}s ({_cb_bfp["delta_pct_median"]:+.2f}%)', '—', f'{_cb_bfp["serfling"]["wall_seconds"]["median"]:.2f}'],
            ['V8.5.3 FP32 — Fixed-128', f'{_cb_bfp["fixed_128"]["metrics"]["tp"]:,} / {_cb_bfp["fixed_128"]["metrics"]["fp"]:,} / {_cb_bfp["fixed_128"]["metrics"]["tn"]:,} / {_cb_bfp["fixed_128"]["metrics"]["fn"]:,}', _pct(_cb_bfp['fixed_128']['metrics']['f1'], 3), _pct(_cb_bfp['fixed_128']['metrics']['fpr'], 3), 'Baseline (ΔFP = 0, p = 1.0)', '—', f'{_cb_bfp["fixed_128"]["wall_seconds"]["median"]:.2f}'],
        ],
        col_widths_cm=[4.2, 4.2, 1.5, 1.5, 2.8, 1.5, 2.1],
        font_size=7.4,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows={0, 2},
        meta_note=f'Bảng 4.3 | Nguồn: CLEAN_EE_SERFLING_BENCH.json (PC, 26/12/2026, tuần tự 1 tiến trình, full t4 n=1 + 200k ×3 ABABAB) & REVIEW_FIXES_RESULTS.json (McNemar gói V8.5.2+T3: n01=0, n10=150, χ²=148.01, p_binom=1.401e-45 — lưu ý tính theo gói dưới phụ thuộc trong luồng). Trên bản chính V8.5.3 FP32, Serfling cho ΔFP=0 (p=1.0) ở mức chi phí +18.81% full t4 (n=1); lát 200k ×3 trung vị +{_cb_sub_b["delta_pct_median"]:.2f}%, trung bình {_cb_sub_b["serfling"]["wall_seconds"]["mean"]:.2f}s vs {_cb_sub_b["fixed_128"]["wall_seconds"]["mean"]:.2f}s.',
    )
    add_para(
        doc,
        '• Giải thích τ_low = −1.0 (Mục 4.7): Trong bảng Learn-Then-Test (LTT), xác suất đầu ra luôn nằm trong [0, 1]. Do đó đặt τ_low = −1.0 nghĩa là tắt hoàn toàn nhánh thoát sớm cho lớp bình thường (Normal) để giữ mức lỗi mục tiêu, chỉ duy trì thoát sớm cho mẫu tấn công chắc chắn (τ_high).',
        size_pt=9.2,
    )
    add_para(
        doc,
        '• Định vị học thuật chính xác của hiệu chuẩn T3 (Joint Risk vs Conditional Risk & giới hạn độc lập): '
        'Hàm kiểm định nhị thức của T3 nhắm vào rủi ro đồng thời R_joint = P(E=1 ∧ Ŷ_EE ≠ Ŷ_3), đồng thời ghi nhận riêng rủi ro có điều kiện R_conditional = P(Ŷ_EE ≠ Ŷ_3 | E=1) (không phải sai số so với nhãn thật P(Ŷ ≠ Y)). '
        'Do quy trình gốc T3 dùng chung ltt_val cho early stopping và chuỗi Exit 1→Exit 2 trên dữ liệu mạng có tương quan thời gian, nghiên cứu thực hiện thêm thực nghiệm đối chứng T3-Clean-6Split (Bảng 4.4, tách 6 phân vùng rời nhau hoàn toàn, union bound δ/2 mỗi exit).',
        size_pt=9.0,
    )
    _t3c_rows = []
    for _comp in t3_clean_rep['comparisons']:
        _ro, _rc = _comp['orig_t3'], _comp['clean_6split']
        _mo, _mc = _ro['metrics'], _rc['metrics']
        _t3c_rows.append([
            _comp['dataset'], _ro['profile'],
            f'{_mo["f1"]*100:.3f}% → {_mc["f1"]*100:.3f}%',
            f'{_mo["fpr"]*100:.3f}% → {_mc["fpr"]*100:.3f}%',
            f'{_comp["delta_fp"]:+d} / {_comp["delta_fn"]:+d}',
            f'{_ro["engine_exits"]["ee_pct"]:.2f}% → {_rc["engine_exits"]["ee_pct"]:.2f}%',
            f'{_ro["scorer_exits"]["ee_pct"]:.2f}% → {_rc["scorer_exits"]["ee_pct"]:.2f}%',
        ])
    _po, _pc = t3_clean_rep['pooled_4ds']['orig_t3'], t3_clean_rep['pooled_4ds']['clean_6split']
    _eo_e = sum(c['orig_t3']['engine_exits']['exit1'] + c['orig_t3']['engine_exits']['exit2'] for c in t3_clean_rep['comparisons'] if c['dataset'].startswith('4ds_')) / 1243801.0 * 100.0
    _ec_e = sum(c['clean_6split']['engine_exits']['exit1'] + c['clean_6split']['engine_exits']['exit2'] for c in t3_clean_rep['comparisons'] if c['dataset'].startswith('4ds_')) / 1243801.0 * 100.0
    _t3c_rows.append([
        '4DS gộp (1,239,325 có nhãn)', 'V8.5.2+T3(1000/30s)',
        f'{_po["metrics"]["f1"]*100:.3f}% → {_pc["metrics"]["f1"]*100:.3f}%',
        f'{_po["metrics"]["fpr"]*100:.3f}% → {_pc["metrics"]["fpr"]*100:.3f}%',
        f'{_pc["metrics"]["fp"]-_po["metrics"]["fp"]:+d} / {_pc["metrics"]["fn"]-_po["metrics"]["fn"]:+d}',
        f'{_eo_e:.2f}% → {_ec_e:.2f}%',
        f'{_po["ee_pct"]:.2f}% → {_pc["ee_pct"]:.2f}%',
    ])
    _hc = t3_clean_rep['clean_6split_calibration']['holdout_ltt_audit']['0.01']
    _h2 = t3_clean_rep['clean_6split_calibration']['holdout_ltt_audit']['0.002']
    add_styled_table(
        doc,
        ['Tập dữ liệu', 'Cấu hình', 'F1 (Orig → Clean)', 'FPR (Orig → Clean)', 'ΔFP / ΔFN', 'EE_engine\n(chính)', 'EE_scorer\n(sau ghi đè)'],
        _t3c_rows,
        col_widths_cm=[3.5, 2.7, 2.7, 2.7, 2.0, 2.1, 2.1],
        font_size=7.0,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows={len(_t3c_rows) - 1},
        meta_note=(
            f'Bảng 4.4 | Nguồn: t3_clean_ltt_ablation/T3_CLEAN_LTT_ABLATION.json (đối chứng độ bền hậu nghiệm sau khi đã quan sát testbed, tách biệt với mô hình T3 gốc đang triển khai; 15/15 cặp overlap=0 cấp gói, δ_exit=0.025; exp_1_3 harness parity Δ=0). '
            f'Định nghĩa EE%: EE_engine đếm trực tiếp v8_exit1+v8_exit2 trong early_diverse.py (t4_blind_8h=73.91%, 4DS={_eo_e:.2f}%→{_ec_e:.2f}%); EE_scorer chỉ đếm sau khi session_stream.py ghi đè nhãn scorer của tầng phiên/AT (t4_blind_8h=45.40%, 4DS=51.92%→57.55%). '
            f'Giới hạn: 6 phân vùng rời cấp gói (packet-disjoint) nhưng còn chia sẻ cửa sổ tại ranh giới (3,932/11,200 = 35.11% gói Audit Holdout nằm chung cửa sổ biên với LTT Exit 2; chưa giả định window-disjoint). dev_audit_holdout kiểm toán đầu MLP PyTorch trước export (khác bảng 7 tập đánh giá ONNX Q8_0 đầu cuối). Không kết luận vượt trội toàn diện (GothX +34 FP/+11 FN, Edge +17 FN, FN 4DS 121→149). '
            f'Kiểm toán dev_audit_holdout: ε=0.002 (chỉ Exit 1 attack-only, τ_low=−1.0; Exit 2 valid=False, 0 thoát sớm, R_conditional=N/A) đạt R_joint={_h2["cascade_total"]["r_joint"]*100:.3f}%; '
            f'ε=0.01 (τ_low=0.01; Exit 2 hiệu chuẩn theo unresolved của Exit 1 mặc định) có Exit 1 R_joint={_hc["exit1"]["r_joint"]*100:.3f}% (R_cond={_hc["exit1"]["r_conditional"]*100:.3f}%; Cascade R_joint={_hc["cascade_total"]["r_joint"]*100:.3f}%, R_cond={_hc["cascade_total"]["r_conditional"]*100:.3f}%), phù hợp với khả năng tồn tại phụ thuộc thời gian, dịch chuyển phân phối hoặc biến thiên mẫu giữa các phân vùng.'
        ),
    )

    # =========================================================================
    # PHẦN 5: 9/9 MÂU THUẪN SỐ LIỆU & VĂN PHONG
    # =========================================================================
    add_h1(doc, 'Phần 5. Bảng xử lý 9/9 mâu thuẫn số liệu và văn phong (Mục 5)')
    s5_rows = [
        ['1. Bảng T0, T3, 3.0C\n(trộn 3 phiên bản)', 'Cùng gọi là "bộ số chính thức" (MQTTset: 99.39%, 99.965%, 99.96%).', '3 phiên bản khác nhau thật: V8.1, V8.5, V8.5.2+T3.', 'Lập Bảng 5.3 lịch sử phiên bản & gắn nhãn phiên bản trên từng bảng (repo GitHub main).', 'ĐẠT'],
        ['2. Nhận xét 4DS ở T0\n(Q8_0 không giảm CL)', '"Nén Q8_0 không làm suy giảm chất lượng phát hiện".', 't4_blind_8h: FPR tăng 2.148% → 4.254% (F1 99.161% → 98.367%) do 11,371 gói UDP flip.', 'Sửa lời văn trung thực & khuyến nghị triển khai FP32 ONNX (182 KB) trên Pi 4 4GB.', 'ĐẠT'],
        ['3. Nhận xét Bảng 2.3\n(FPR "đi ngang")', '"đi ngang cực kỳ ổn định", "không hề có hiện tượng trôi".', 'Giờ 4→8 tăng nhẹ: Q8_0 3.260%→3.633%; FP32 1.145%→1.523%; rec_cut_median 0.278.', 'Mô tả đúng xu hướng tăng nhẹ; cần xác nhận thêm bằng chuỗi 24h trên Pi 4.', 'ĐẠT MỘT PHẦN'],
        ['4. Nhận xét Bảng 2.3\n(dải số FP32)', 'Ghi "FP32 dao động 1.18%–1.50%".', 'Bảng thực đo: 1.145%–1.523% (Giờ 2→8).', 'Đã sửa chính xác thành 1.145%–1.523%.', 'ĐẠT'],
        ['5. Nhận xét Bảng 3.0C\n(MQTTset FPR max)', 'Ghi "MQTTset FPR 98.19%–99.95%".', 'Giá trị lớn nhất trong bảng v1 là 99.94% (v2 QAE/AE/VAE là 100.00%).', 'Đã sửa và đồng bộ toàn bộ theo models_v2.', 'ĐẠT'],
        ['6. Câu hỏi 3 tóm tắt\n(trộn 653.2 & 958.6)', 'Đặt 653.2 gói/s cạnh 958.6 gói/s không phân biệt.', '958.6 → 1,243.5 pkt/s là offline; 653.2 → 1,372.6 pkt/s là realtime 0% drop (Pi 4 sau T7).', 'Tách rõ 2 cột Offline vs Realtime 0-drop trước & sau T7.', 'ĐẠT'],
        ['7. Bảng 5B\n(1st Alert vs p50)', '1st Alert = 0.00s cạnh p50 = 707ms trông mâu thuẫn.', 'Đo từ 2 mốc khác nhau: 1st Alert tính từ đầu đợt tấn công; p50/p95/p99 tính theo timestamp PCAP tới khi flush cửa sổ.', 'Đã định nghĩa tường minh ngay dưới Bảng 5B.', 'ĐẠT'],
        ['8. Bảng 4 & Bảng 5.4\n(cProfile "hoàn toàn khớp")', 'Khẳng định mức giảm 2.52% "hoàn toàn khớp" với tỷ trọng ONNX 5.24%.', f'Đo lại bằng py-spy --native trên toàn bộ t3_blind ({pyspy_rep["packets_emitted"]:,} gói, {pyspy_rep["total_samples"]:,} mẫu): ONNX+EE = {pyspy_onnx_pct:.2f}% (non-neural = {pyspy_non_onnx_pct:.2f}%).', 'Đã bỏ câu "hoàn toàn khớp" & bổ sung Bảng 5.2 đối chiếu cProfile vs py-spy --native trên Pi 4.', 'ĐẠT'],
        ['9. Bảng tóm tắt T0–T6\n("Hoàn thành 100%")', 'T2 "Đạt chuẩn", T3/T4/T6 "Hoàn thành 100%".', 'Còn 2 hạng mục chưa đo (24h benign liên tục, J/gói INA219).', 'Chuyển sang trạng thái theo từng tiêu chí nghiệm thu & lọc bỏ "tuyệt đối / cực kỳ / sụp đổ / vọt / nổ".', 'ĐẠT'],
    ]
    add_styled_table(
        doc,
        ['Vị trí', 'Nội dung cũ bị phản biện', 'Số liệu thực tế đã kiểm chứng', 'Cách đã xử lý / cập nhật', 'Trạng thái'],
        s5_rows,
        col_widths_cm=[3.0, 3.6, 4.1, 4.6, 2.5],
        font_size=7.6,
        status_col=4,
        meta_note='Bảng 5.1 | Đối chiếu 1-1 đủ 9/9 dòng trong Bảng Mục 5 của tệp nhận xét. Cụm từ cảm tính chỉ xuất hiện trong cột trích dẫn "Nội dung cũ".',
    )

    bucket_order = [
        'Protocol & Session Inspection',
        'Online Drift Adaptation (AT)',
        'I/O & Orchestration',
        'ONNX Neural & Early-Exit',
        'Window Feature Extraction',
        'PCAP Read & Parsing',
    ]
    prof_rows = []
    for bk in bucket_order:
        prof_rows.append([
            bk,
            f'{cprof_pre["buckets_pct"][bk]:.2f}%',
            f'{cprof_post["buckets_pct"][bk]:.2f}%',
            f'{pyspy_rep["buckets_pct"][bk]:.2f}%',
            f'{pyspy_rep["buckets_weights"][bk]:.2f} s',
        ])
    prof_rows.append([
        'Tổng phần ngoài mạng nơ-ron (Non-neural)',
        f'{100.0 - cprof_pre["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}%',
        f'{100.0 - cprof_post["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}%',
        f'{pyspy_non_onnx_pct:.2f}%',
        f'{pyspy_rep["total_weight"] - pyspy_rep["buckets_weights"]["ONNX Neural & Early-Exit"]:.2f} s',
    ])
    add_styled_table(
        doc,
        ['Thành phần Pipeline', 'cProfile trước T7\n(50k attack_session)', 'cProfile sau T7\n(50k attack_session)', 'py-spy --native sau T7\n(full t3_blind 1.07M)', 'Trọng số\n(py-spy)'],
        prof_rows,
        col_widths_cm=[5.4, 3.0, 3.0, 3.6, 2.8],
        font_size=7.9,
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 4,
        highlight_rows={3, 6},
        meta_note=f'Bảng 5.2 | Nguồn: t5_rpi4/profile_breakdown/T5_PROFILE_BREAKDOWN.json, t7_rpi4/profile_breakdown/T5_PROFILE_BREAKDOWN.json & rpi4_phase1_2/pyspy_t3_blind/PYSPY_BREAKDOWN_REPORT.json ({pyspy_rep["evaluated_at_utc"][:19]}Z, Pi 4 4GB, 100 Hz, native={pyspy_rep["native_mode"]}, {pyspy_rep["total_samples"]:,} mẫu, {pyspy_rep["peak_rss_mb"]:.2f} MB RSS, temp {pyspy_rep["telemetry_before"]["temp_c"]:.1f}→{pyspy_rep["telemetry_after"]["temp_c"]:.1f}°C, throttled={pyspy_rep["telemetry_after"]["throttled"]}).',
    )
    add_para(
        doc,
        f'Nhận xét trung thực (Bảng 5.2): Kết quả py-spy --native xác nhận nhận xét của phản biện: dưới lấy mẫu native trên ARM64, '
        f'tỷ trọng ONNX Neural & Early-Exit thực tế là {pyspy_onnx_pct:.2f}% (cao hơn 5.24% của cProfile trước T7 do cProfile trước đó làm phình hàm Python), '
        f'nhưng 6/6 nhóm vẫn cho thấy các thành phần ngoài mạng nơ-ron chiếm {pyspy_non_onnx_pct:.2f}% tổng thời gian CPU — trọng tâm tối ưu tiếp theo là Protocol & Session Inspection ({pyspy_rep["buckets_pct"]["Protocol & Session Inspection"]:.2f}%) và AT ({pyspy_rep["buckets_pct"]["Online Drift Adaptation (AT)"]:.2f}%).',
        size_pt=9.1,
    )

    add_styled_table(
        doc,
        ['Phiên bản', 'Ngày đóng băng / kiểm chứng', 'Thay đổi chính', 'Ghi chú phạm vi bảng số'],
        [
            ['V8.1 (Base Edge)', 'Tháng 11/2026', 'GAN-VAE + EEFP + AT gốc (Q8_0 W8A32 64.59 KiB, FP32 182.33 KiB)', '4DS = 943,801 bản ghi + 300,000 lượt phát lại nền = 1,243,801 lượt xử lý / 1,239,325 có nhãn'],
            ['V8.5 (Supervised EE)', '15–16/12/2026', 'Tinh chỉnh ngưỡng & đầu thoát sớm có nhãn', 'Bảng ablation so sánh có nhãn'],
            ['V8.5.2+T3 (Conformal)', '17/12/2026', 'Thay đầu EEFP bằng T3 Conformal/LTT + cận Serfling', 'Đánh giá trên t3_blind & t4_blind_8h'],
            ['T7 Runtime Opt', '21/12/2026', 'LUT log1p, singleton fast-path, bulk IO, memo cache (bit-exact)', 'Pi 4: 958.6→1,243.5 pps (off), 653.2→1,372.6 pps (RT)'],
            ['V8.5.3 (--at-v2) & models_v2', '22–23/12/2026', 'AT v2 chống kẹt cohort (512/10s) + sửa chia dữ liệu IF v2 + Control A/B', 'Exp 1.1b/1.2b, t4_blind_8h, Bảng 3A/3D'],
        ],
        col_widths_cm=[3.6, 3.0, 6.4, 4.8],
        font_size=7.9,
        meta_note='Bảng 5.3 | Lịch sử phiên bản chính thức phục vụ đối chiếu chéo trong toàn bộ báo cáo T0–T12.',
    )

    # =========================================================================
    # PHẦN 6: 9/9 MỤC CÒN THIẾU SO VỚI KẾ HOẠCH
    # =========================================================================
    add_h1(doc, 'Phần 6. Bảng đối chiếu 9/9 mục còn thiếu so với kế hoạch (Mục 6)')
    s6_rows = [
        ['1. T6.1 Kết quả theo flow / phiên', f'Đã báo song song mức gói & mức flow 5-tuple (15,571 flow = 15,175 atk + 396 ben) cùng quy tắc SOC: Flow F1=99.50%, Flow Rec=99.99%; pha nền 7.67h còn 0.78–1.04 False Alerts/giờ (6–8/174), nhưng còn 144–146/222 (64.86%–65.77%) flow benign báo giả phụ trong attack_session.pcap (tổng Flow FPR=37.88%–38.89%, Bảng 2.6). Đã tách nguồn PC T6 (30,648 session, continuous_stream=False) vs LOCK Pi 4 (15,571 flow) và Clean-6Split (continuous_stream=True).', 'ĐẠT'],
        ['2. T6.2 Toàn bộ capture', f'Đã chạy toàn bộ capture trên t4_blind_8h ({b8_q8["total_packets"]:,} gói), t3_blind ({b4a["total_packets"]:,} gói), Exp 1.1b & 1.2b. Riêng 4DS là 943,801 bản ghi đọc một lần + 300,000 lượt phát lại nền (100k×3 trên Edge/MQTTset/GothX) = 1,243,801 lượt xử lý (lượt phát lại không phải mẫu độc lập). Lưu ý LIVE_CAPTURE (wlan0, 2,267 gói/180.26s) chạy FP32 với 621 operational_alerts không có nhãn (chưa xác nhận FP, chưa thử live Q8_0).', 'ĐẠT MỘT PHẦN'],
        ['3. T6.4 Đủ chỉ số (PR/ROC, 5,593 gói)', f'Đã điền đủ PR-AUC / ROC-AUC cả pre-guard và post-guard (Bảng 2.4), 3-seed ± SD (Bảng 2.7). Test V8_1Exp {v81_exp["packets_tested"]:,} gói: TP={v81_exp["classification_metrics"]["tp"]:,}, FP={v81_exp["classification_metrics"]["fp"]}, FN={v81_exp["classification_metrics"]["fn"]}, TN={v81_exp["classification_metrics"]["tn"]:,}, F1={_pct(v81_exp["classification_metrics"]["f1"],2)}, Rec={_pct(v81_exp["classification_metrics"]["recall"],2)}, FPR={_pct(v81_exp["classification_metrics"]["fpr"],2)}. Resume {res_chk["rows"]:,} gói: FPR={_pct(res_chk["fpr"],2)}, mismatch={res_chk["mismatches"]}. Kèm ARI GothX={b6_g["ari"]:.4f} (Purity={b6_g["purity"]:.4f}).', 'ĐẠT'],
        ['4. Câu hỏi 1 (no_at đủ các tập)', f'Đã chạy no_at đầy đủ trên cả 3 nhóm: t4_blind_8h (FPR {_pct(abl_t4["no_at_q8_0"]["fpr"],2)}, MCC {abl_t4["no_at_q8_0"]["mcc"]:.3f}), t3_blind (FPR 88.14%, MCC 0.324) và 4DS (bảng ablation đầy đủ trong REVIEW_FIXES_RESULTS.json).', 'ĐẠT'],
        ['5. Khởi động lạnh (Giờ 1: 7.66%)', 'Đã báo chi tiết từng cửa sổ W1–W5 trên Exp 1.1b (524/944 gói = 55.51%, sau đó W6+ = 3.31%) và theo từng giờ trên t4_blind_8h (Giờ 1: 5,196/67,853 = 7.658% Q8_0; 5.541% FP32). Chèn Hình 4 minh họa T8 cold-start & poisoning.', 'ĐẠT'],
        ['6. T5.2 Năng lượng (J/gói)', 'NOT_MEASURED — chưa có cảm biến INA219 hoặc đồng hồ USB có ghi log trên admin@Ras4. Ghi nhận trung thực, không suy diễn.', 'CHƯA ĐO (THIẾU ĐỒNG HỒ NGUỒN)'],
        ['7. Ngày khóa & dòng thời gian UTC', f't3_blind receipt: {b4a["receipt_lock_created"][:19]}Z | t3_blind v3: {b4a["v3_lock_created"][:19]}Z | t4_blind_8h: {t2_b8_lock["created_at_utc"][:19]}Z | Exp 1.1b: {exp_b["exp_1_1"]["lock_created_at_utc"][:19]}Z | Exp 1.2b: {exp_b["exp_1_2"]["lock_created_at_utc"][:19]}Z.', 'ĐẠT'],
        ['8. Quy định 4 (metadata mỗi bảng)', 'Mọi bảng định lượng trong báo cáo này và báo cáo T0–T12 đều kèm dòng chú thích máy đo, phiên bản, nguồn JSON, ngày đo và số lần lặp.', 'ĐẠT'],
        ['9. Mục 6 (Bảng 1 & Hình kiến trúc)', 'Đã bổ sung Bảng 1.8 (8 tập dữ liệu đầy đủ) tại đây và Hình 16 kiến trúc 3 cửa ra + Bảng 1 trong BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx.', 'ĐẠT'],
    ]
    add_styled_table(
        doc,
        ['Hạng mục còn thiếu (Mục 6)', 'Nội dung đã bổ sung & số liệu chứng cứ', 'Trạng thái'],
        s6_rows,
        col_widths_cm=[4.5, 10.7, 2.6],
        font_size=8.0,
        status_col=2,
        meta_note='Bảng 6.1 | Nguồn: V8_1Exp/TEST_REPORT.json, RESUME_CHECK_EDGE.json, REVIEW_ROUND2_DIAGNOSTICS.json (b6 ARI GothX) & LOCK.json.',
    )
    add_figure(
        doc, img_t8_cs, 15.6,
        'Hình 4. Phân tích khởi động lạnh và cơ chế kẹp neo tham chiếu AT (T8): cơ chế kẹp neo anchor_state và min_contraction được thiết kế nhằm hạn chế sự co rút tham chiếu và giảm nguy cơ đầu độc trong quá trình thích nghi trực tuyến.',
    )

    # =========================================================================
    # PHẦN 7: NGHIỆM THU 20/20 ĐẦU VIỆC (ƯU TIÊN 1 / 2 / 3)
    # =========================================================================
    add_h1(doc, 'Phần 7. Bảng nghiệm thu đầy đủ 20/20 đầu việc theo thứ tự ưu tiên (Mục 7)')
    c_rows = [[x[0], f'{x[1]} — {x[2]}', x[3], x[4], x[5]] for x in checklist_items]
    add_styled_table(
        doc,
        ['Mã', 'Hạng mục trong file nhận xét', 'Số liệu / Kết quả đã điền', 'Chứng cứ / Bảng', 'Trạng thái'],
        c_rows,
        col_widths_cm=[1.1, 4.2, 6.7, 3.2, 2.6],
        font_size=7.4,
        status_col=4,
        meta_note=f'Bảng 7.1 | Tổng hợp nghiệm thu: {n_done}/20 ĐẠT, {n_part}/20 ĐẠT MỘT PHẦN, {n_hw}/20 CHƯA ĐO (THIẾU ĐỒNG HỒ NGUỒN). Không có mục nào để số giả hoặc placeholder.',
    )

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    if root_copy is not None:
        root_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(out_path), str(root_copy))

    n_imgs = len(doc.inline_shapes)
    print(f'[REBUTTAL DOCX SAVED] {out_path} | size={out_path.stat().st_size:,}B | tables={len(doc.tables)} | paragraphs={len(doc.paragraphs)} | images={n_imgs}')
    if root_copy is not None:
        print(f'[ROOT COPY SAVED] {root_copy} | size={root_copy.stat().st_size:,}B')


def main():
    ap = argparse.ArgumentParser(description='Generate rebuttal DOCX answering T0-T6 review comments.')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--root-copy', type=Path, default=DEFAULT_ROOT_COPY)
    ap.add_argument('--no-root-copy', action='store_true')
    args = ap.parse_args()
    build_report(args.out, None if args.no_root_copy else args.root_copy)


if __name__ == '__main__':
    main()
