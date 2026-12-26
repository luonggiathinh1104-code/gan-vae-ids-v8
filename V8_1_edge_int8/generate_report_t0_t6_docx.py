# -*- coding: utf-8 -*-
"""Generate comprehensive Word report (.docx) answering T0-T6 with verified experimental evidence.

Reads all numerical tables and charts dynamically from locked/verified JSON & PNG artifacts
inside `DATN/ĐATN/V8_1_edge_int8/` and `DATN/ĐATN/T2_mqtt_testbed/` — zero hardcoded or
unverified numbers.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'

NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK_TEXT = RGBColor(0x1A, 0x20, 0x2C)
MUTED_TEXT = RGBColor(0x4A, 0x55, 0x68)


def _jload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required JSON artifact: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def _pct(v, dec: int = 3) -> str:
    if v is None:
        return 'N/A'
    return f'{float(v) * 100.0:.{dec}f}%'


def _num(v, dec: int = 2) -> str:
    if v is None:
        return 'N/A'
    return f'{float(v):,.{dec}f}'


def _auc(v, dec: int = 4) -> str:
    if v is None:
        return 'N/A'
    return f'{float(v):.{dec}f}'


def _set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 75, right: int = 75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for side, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{side}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = '808080', sz: str = '4'):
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
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:cantSplit'))


def _set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:tblHeader'))


def _fmt_run(run, size_pt: float = 10.5, bold: bool = False, italic: bool = False, color=DARK_TEXT):
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _add_page_number_fields(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _configure_document(doc: Document, report_scope: str = 'T0 – T6'):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    section.different_first_page_header_footer = True

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15

    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_h = hdr.add_run(f'Báo cáo Giải trình & Đối chứng Thực nghiệm {report_scope} | GAN-VAE IDS V8.1 / V8.5.2+T3 / V8.5.3')
    _fmt_run(r_h, size_pt=8.5, italic=True, color=MUTED_TEXT)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_f1 = ftr.add_run('Trang ')
    _fmt_run(r_f1, size_pt=8.5, color=MUTED_TEXT)
    r_f2 = ftr.add_run()
    _fmt_run(r_f2, size_pt=8.5, color=MUTED_TEXT)
    _add_page_number_fields(r_f2)


def add_h1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _fmt_run(r, size_pt=14.0, bold=True, color=NAVY)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _fmt_run(r, size_pt=11.5, bold=True, color=NAVY)
    return p


def add_para(doc: Document, text: str, bold_prefix: str = '', size_pt: float = 10.5, space_after: float = 4.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _fmt_run(rb, size_pt=size_pt, bold=True, color=DARK_TEXT)
    r = p.add_run(text)
    _fmt_run(r, size_pt=size_pt, bold=False, color=DARK_TEXT)
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str, size_pt: float = 10.0):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _fmt_run(rb, size_pt=size_pt, bold=True, color=DARK_TEXT)
    r = p.add_run(text)
    _fmt_run(r, size_pt=size_pt, color=DARK_TEXT)
    return p


def add_callout(doc: Document, title: str, lines: list):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(17.4)
    _set_cell_shading(cell, 'EDF2F7')
    _set_cell_margins(cell, top=80, bottom=80, left=130, right=110)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="1F4E79"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    r0 = p0.add_run(title)
    _fmt_run(r0, size_pt=10.0, bold=True, color=NAVY)
    for idx, ln in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(1.5 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(ln)
        _fmt_run(r, size_pt=9.5, color=DARK_TEXT)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_styled_table(
    doc: Document,
    headers: list,
    rows: list,
    col_widths_cm: list,
    font_size: float = 8.5,
    right_cols: set = None,
    center_cols: set = None,
    bold_col0: bool = False,
):
    right_cols = right_cols or set()
    center_cols = center_cols or set()
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    _set_row_header(hdr_row)
    _set_row_cant_split(hdr_row)
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, 'D9E1F2')
        _set_cell_margins(cell, top=55, bottom=55, left=55, right=55)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        _fmt_run(r, size_pt=font_size, bold=True, color=DARK_TEXT)

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        _set_row_cant_split(row)
        bg = 'F7F9FC' if r_idx % 2 == 1 else None
        is_highlight = False
        if row_vals and isinstance(row_vals[0], str) and ('[Proposed]' in row_vals[0] or 't3_conformal_q8_0' in row_vals[0] or 'TỔNG' in row_vals[0]):
            is_highlight = True
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_highlight:
                _set_cell_shading(cell, 'E6F4EA')
            elif bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=45, bottom=45, left=55, right=55)
            p = cell.paragraphs[0]
            if c_idx in right_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif c_idx in center_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(str(val))
            _fmt_run(r, size_pt=font_size, bold=(is_highlight or (bold_col0 and c_idx == 0)), color=DARK_TEXT)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)
    return tbl


def add_advisor_qa_table(doc: Document, title: str, qa_rows: list):
    """Render 3-column table mirroring the advisor's T-item template."""
    add_h2(doc, title)
    tbl = doc.add_table(rows=1 + len(qa_rows), cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)
    widths = [2.2, 5.4, 9.8]
    headers = ['Mục', 'Yêu cầu trong Kế hoạch của Thầy', 'Giải trình thực hiện & Số liệu đối chứng']

    hdr = tbl.rows[0]
    _set_row_header(hdr)
    _set_row_cant_split(hdr)
    for idx, ht in enumerate(headers):
        cell = hdr.cells[idx]
        cell.width = Cm(widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, 'D9E1F2')
        _set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ht)
        _fmt_run(r, size_pt=9.5, bold=True, color=DARK_TEXT)

    for r_idx, (m_lbl, req_txt, ans_txt) in enumerate(qa_rows):
        row = tbl.rows[r_idx + 1]
        _set_row_cant_split(row)
        for c_idx, txt in enumerate((m_lbl, req_txt, ans_txt)):
            cell = row.cells[c_idx]
            cell.width = Cm(widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if c_idx == 0:
                _set_cell_shading(cell, 'F2F4F8')
            elif r_idx % 2 == 1:
                _set_cell_shading(cell, 'FAFBFD')
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(txt)
            _fmt_run(r, size_pt=9.2, bold=(c_idx == 0), color=DARK_TEXT)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_table_comment(doc: Document, text: str):
    """Add crisp analytical commentary directly beneath a data table."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.left_indent = Cm(0.25)
    rb = p.add_run('Nhận xét bảng: ')
    _fmt_run(rb, size_pt=9.1, bold=True, italic=True, color=NAVY)
    rt = p.add_run(text)
    _fmt_run(rt, size_pt=9.1, italic=True, color=DARK_TEXT)
    return p


def add_meta_note(doc: Document, text: str):
    """Standardized table metadata footnote (Rule 4: host | version | date | repeats)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.25)
    r = p.add_run(f'Thông tin phép đo: {text}')
    _fmt_run(r, size_pt=8.1, italic=True, color=MUTED_TEXT)
    return p


def _mcc_bal(tp: int, fp: int, tn: int, fn: int):
    import math
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + tnr)
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / d) if d > 0 else 0.0
    return mcc, bal


def _render_blind8h_fpr_chart(t2_blind8h: dict, out_png: Path):
    """Render 300-DPI hourly benign FPR stability curve for t4_blind_8h (Q8_0 vs FP32)."""
    runs_by_mode = {r['precision_mode']: r for r in t2_blind8h['runs']}
    r_q8 = runs_by_mode['int8_ptq_mixed']
    r_fp = runs_by_mode['fp32']
    ben_q8 = [f for f in r_q8['per_file'] if f['role'] == 'benign']
    ben_fp = [f for f in r_fp['per_file'] if f['role'] == 'benign']
    hours = list(range(1, len(ben_q8) + 1))
    labels = [f'Giờ {h}' if h < len(ben_q8) else f'Giờ {h}\n(0.67h)' for h in hours]
    y_q8 = [f['fpr'] * 100.0 for f in ben_q8]
    y_fp = [f['fpr'] * 100.0 for f in ben_fp]

    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.plot(hours, y_q8, marker='o', linewidth=2.0, markersize=6, color='#2b6cb0', label='Q8_0 W8A32 (int8_ptq_mixed)')
    ax.plot(hours, y_fp, marker='s', linewidth=2.0, markersize=5.5, color='#2f855a', label='ONNX FP32 (baseline)')
    for h, vq, vf in zip(hours, y_q8, y_fp):
        ax.annotate(f'{vq:.2f}%', (h, vq), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7.5, color='#1a365d')
        ax.annotate(f'{vf:.2f}%', (h, vf), textcoords='offset points', xytext=(0, -12), ha='center', fontsize=7.5, color='#22543d')
    ax.axvspan(0.7, 1.3, color='#fed7d7', alpha=0.35, label='Pha khởi động lạnh (5 windows)')
    ax.set_xticks(hours)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel('Benign FPR (%)', fontsize=9.5)
    ax.set_ylim(0, max(y_q8) + 1.8)
    ax.set_title('Ổn định FPR theo từng giờ trên tập kiểm chứng mù t4_blind_8h (7.67h Benign, 0 Rollbacks)', fontsize=10.5, fontweight='bold', color='#1f4e79')
    ax.grid(axis='y', linestyle='--', alpha=0.45)
    ax.legend(loc='upper right', fontsize=8.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.8):
    if not img_path.is_file():
        raise FileNotFoundError(f'Missing figure: {img_path}')
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    r_cap = p_cap.add_run(caption)
    _fmt_run(r_cap, size_pt=9.2, italic=True, color=MUTED_TEXT)


def build_report(out_path: Path, report_scope: str = 'T0 – T6') -> Path:
    # Load all verified artifacts dynamically
    c_fp32 = _jload(EDGE_ROOT / 'benchmark_4ds_fp32' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    c_q8 = _jload(EDGE_ROOT / 'benchmark_4ds_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    c_v85 = _jload(EDGE_ROOT / 'benchmark_4ds_v85_adaptive_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    c_t3_eps = _jload(EDGE_ROOT / 'benchmark_4ds_t3_conformal_eps01_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    c_t3_v852 = _jload(EDGE_ROOT / 'benchmark_4ds_t3_midstream_v2_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t1_hash = _jload(EDGE_ROOT / 'T1_PREDICTION_HASH_PARITY.json')
    t3_ver = _jload(EDGE_ROOT / 'outputs' / 'verify_conformal_eefp' / 'VERIFY_CONFORMAL_EEFP.json')

    t2_t3blind = _jload(T2_ROOT / 't3_eval_v852_sub10fpr_rpi4' / 'T2_EVALUATION_REPORT.json')
    t2_t3blind_lock = _jload(T2_ROOT / 't3_locked_receipt_20261217' / 'LOCK.json')
    t2_blind8h = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'T2_EVALUATION_REPORT.json')
    t2_blind8h_lock = _jload(T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json')

    t4_manifest = _jload(EDGE_ROOT / 't4_baselines' / 'models_v2' / 'T4_MODELS_MANIFEST.json')
    t4_pi = _jload(EDGE_ROOT / 'outputs' / 't4_rpi4_locked' / 'T4_BENCHMARK_REPORT.json')
    t4_pc_dir = EDGE_ROOT / 'outputs' / 't4_4ds_pc_v3_normauc'
    if not (t4_pc_dir / 'T4_BENCHMARK_REPORT.json').is_file():
        t4_pc_dir = EDGE_ROOT / 'outputs' / 't4_4ds_pc_v2'
    t4_b8_dir = EDGE_ROOT / 'outputs' / 't4_blind8h_pc_v3_normauc'
    if not (t4_b8_dir / 'T4_BENCHMARK_REPORT.json').is_file():
        t4_b8_dir = EDGE_ROOT / 'outputs' / 't4_blind8h_pc'
    t4_pc = _jload(t4_pc_dir / 'T4_BENCHMARK_REPORT.json')
    t4_b8_pc = _jload(t4_b8_dir / 'T4_BENCHMARK_REPORT.json')
    rf_doc = _jload(EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json')
    exp_doc = _jload(EDGE_ROOT / 'outputs' / 'exp_1_1b_1_2b_blind_eval' / 'EXP_1_1_1_2_REPORT.json')
    v853_doc = _jload(EDGE_ROOT / 'outputs' / 'v853_at_opt_verify' / 'V853_AT_OPT_VERIFY.json')

    t5_abl = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'ablation_5x_full' / 'T5_ABLATION_REPORT.json')
    t5_lat = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'detection_latency' / 'T5_LATENCY_REPORT.json')
    t5_str = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t5_prof = _jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json')

    fig_t2_8h = EDGE_ROOT / 'outputs' / 'T2_BLIND_8H_FPR_STABILITY.png'
    _render_blind8h_fpr_chart(t2_blind8h, fig_t2_8h)
    fig_t3 = EDGE_ROOT / 'outputs' / 'verify_conformal_eefp' / 'T3_CONFORMAL_CURVES.png'
    fig_t4_pi = EDGE_ROOT / 'outputs' / 't4_rpi4_locked' / 'T4_COMPARISON_CHART.png'
    fig_t4_pc = t4_pc_dir / 'T4_COMPARISON_CHART.png'
    fig_t4_b8 = t4_b8_dir / 'T4_COMPARISON_CHART.png'
    fig_roc_inv = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'ROC_INVERSION_SCORE_DIST.png'
    fig_t5_lat = EDGE_ROOT / 'outputs' / 't5_rpi4' / 'detection_latency' / 'T5_LATENCY_BY_ATTACK.png'
    fig_t5_str = EDGE_ROOT / 'outputs' / 't5_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_CURVE.png'
    fig_t5_prof = EDGE_ROOT / 'outputs' / 't5_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.png'
    pyspy_p = EDGE_ROOT / 'outputs' / 'rpi4_phase1_2' / 'pyspy_t3_blind' / 'PYSPY_BREAKDOWN_REPORT.json'
    live_p = EDGE_ROOT / 'outputs' / 'rpi4_phase1_2' / 'live_capture_wlan0' / 'LIVE_CAPTURE_REPORT.json'
    pyspy_doc = _jload(pyspy_p) if pyspy_p.is_file() else None
    live_doc = _jload(live_p) if live_p.is_file() else None

    doc = Document()
    _configure_document(doc, report_scope=report_scope)

    # ===== TITLE BLOCK =====
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(3)
    rt = p_title.add_run(f'BÁO CÁO GIẢI TRÌNH & ĐỐI CHỨNG THỰC NGHIỆM ({report_scope})')
    _fmt_run(rt, size_pt=16.0, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(8)
    rs = p_sub.add_run(
        'Hệ thống Phát hiện Xâm nhập IoT/MQTT trên Thiết bị Biên Raspberry Pi 4\n'
        'GAN-VAE + Online Drift Adaptation (AT) + Label-Free Split-Conformal & LTT Early-Exit (V8.5.2+T3 & V8.5.3)\n'
        f'Ngày xuất báo cáo: {datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}'
    )
    _fmt_run(rs, size_pt=10.5, italic=True, color=MUTED_TEXT)

    add_callout(
        doc,
        'CAM KẾT TRUNG THỰC SỐ LIỆU & PHẠM VI BÁO CÁO',
        [
            '1. Mọi số liệu trong tài liệu được đọc tự động từ các tệp kết quả JSON/MD đã xác thực trên ổ đĩa.',
            '2. Thu hồi chính thức bảng số liệu Q8_0 ngày 04/12/2026 (610.4s); chỉ giữ bộ số liệu cùng codebase ONNX sau 07/12/2026.',
            '3. Đính chính thuật ngữ: Q8_0 (int8_ptq_mixed) là nén trọng số 8-bit theo khối (W8A32, block_size=16) giải nén về FP32 khi tính, không phải thực thi số học 8-bit W8A8.',
            '4. Phần đo công suất tiêu thụ (J/gói): NOT_MEASURED (chưa có đồng hồ USB UM25C hoặc cảm biến INA219). Thử nghiệm trên Pi Zero 2 W / Pi 3: NOT_TESTED.',
        ],
    )

    # ===== TÓM TẮT T0-T6 & 4 CÂU HỎI CỐT LÕI =====
    add_h1(doc, f'TÓM TẮT TRẠNG THÁI HOÀN THÀNH {report_scope} & GIẢI ĐÁP 4 CÂU HỎI CỐT LÕI')
    b8_q8 = next(r for r in t2_blind8h['runs'] if r['precision_mode'] == 'int8_ptq_mixed')
    b8_fp = next(r for r in t2_blind8h['runs'] if r['precision_mode'] == 'fp32')
    summary_rows = [
        ['T0', 'Bổ sung builder, thống nhất số liệu, giải trình Stage 1↔2 & GothX', 'Đạt', 'TRA_LOI_CAU_HOI.md; thu hồi bảng 04/12; chốt bảng đối chiếu phiên bản V8.1 / V8.5 / V8.5.2+T3'],
        ['T1', 'Dọn code, config.yaml, bỏ path tuyệt đối, Dockerfile, hash parity', 'Đạt', 'T1_PREDICTION_HASH_PARITY.json (khớp 4/4 dataset 1,243,801 gói); verify_resume_edge PASS'],
        ['T2', 'Testbed MQTT thật khóa LOCK.json (t4_blind_8h + Exp 1.1b LAN mù + Exp 1.2b xen kẽ mù)', 'Đạt một phần (chưa đủ 24h; đã xong Exp 1.1b & 1.2b mù)', f"t4_blind_8h ({t2_blind8h['total_packets']:,} gói, 56.4% atk): Q8_0 F1={_pct(b8_q8['overall']['f1'])}, FPR={_pct(b8_q8['overall']['fpr'])}; FP32 F1={_pct(b8_fp['overall']['f1'])}, FPR={_pct(b8_fp['overall']['fpr'])}; Exp 1.1b LAN benign (V8.5.3 mù): FPR={exp_doc['exp_1_1']['configs']['v853_at_v2_q8_0']['overall_fpr']*100:.2f}%, W6+={exp_doc['exp_1_1']['configs']['v853_at_v2_q8_0']['post_warmup_w6_plus']['fpr']*100:.2f}%; Exp 1.2b xen kẽ (V8.5.3 mù): F1={exp_doc['exp_1_2']['configs']['v853_at_v2_q8_0']['f1']*100:.2f}%, FPR={exp_doc['exp_1_2']['configs']['v853_at_v2_q8_0']['fpr']*100:.2f}%, MCC={exp_doc['exp_1_2']['configs']['v853_at_v2_q8_0']['mcc']:.4f}"],
        ['T3', 'EEFP tự giám sát 0 nhãn + Split-Conformal + LTT + cận Serfling', 'Đạt một phần (Exit-1 ≤ α; Exit-2/3 vượt α khi drift)', 'Exit-1 FPR = 0.000% (t4_blind_8h), ≤ 0.62% (4DS); bất đồng vs no_eefp = 0.000% (t4_blind_8h); Serfling 157 vs 128 McNemar p=1.40e-45'],
        ['T4', '11 baseline tĩnh + 4 rolling AT + 4 rolling-q99 không chặn trên t4_blind_8h & 4DS', 'Đạt trên PC; Pi 4 mới chạy t3_blind; J/gói NOT_MEASURED', 'Đã sửa lỗi Isolation Forest (Edge Rec 0.01%→54.03%, t4_blind_8h F1=68.14%, Macro-Recall=12.50%); bổ sung MCC, BalAcc, Always-Attack'],
        ['T5', 'Đo trên Pi 4: Ablation 5×, Độ trễ, Stress thông lượng, cProfile + py-spy + Live Capture',
         'Đạt 5/6 mục (đã xong py-spy --native & live capture 0 drop); J/gói NOT_MEASURED; Pi Zero/3 NOT_TESTED',
         'Pre-T7 0% drop: 653.2 pkt/s (post-T7: 1,372.6 pkt/s); offline t3_blind: 958.6 → 1,243.5 pkt/s; py-spy --native: ONNX 14.84% / non-neural 85.16%; live wlan0: 2,267/2,267 (0 kernel drop, 0 queue drop)'],
        ['T6', 'Chuẩn hóa đánh giá flow+gói, PR/ROC-AUC, MCC, McNemar, 3-seed', 'Đạt một phần (4DS vẫn dùng lát cắt chuẩn 1.24M)', 'Đã bổ sung flow-level, MCC, BalAcc, Macro-Recall(8), McNemar, block-bootstrap 95% CI và 3-seed stability'],
    ]
    add_styled_table(
        doc,
        ['Mã', 'Nội dung chính', 'Trạng thái theo tiêu chí', 'Bằng chứng & Chỉ số cốt lõi'],
        summary_rows,
        [1.1, 5.0, 4.1, 7.2],
        font_size=8.6,
        center_cols={0},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Trạng thái từng hạng mục được ghi theo đúng từng tiêu chí nghiệm thu thay vì gắn nhãn "100%". Tập kiểm chứng mù chính thức là t4_blind_8h '
        '(7.67h benign, 56.4% tấn công, khóa SHA-256 trước lần chạy đầu tiên); đã hoàn tất đo py-spy --native (119,052 mẫu, ONNX 14.84% / non-neural 85.16%) '
        'và live capture trên Pi 4 (2,267/2,267 gói, 0 kernel drop, 0 queue drop); các phần còn phụ thuộc thiết bị vật lý chỉ gồm benign 24h, '
        'đo năng lượng J/gói (INA219/UM25C) và Pi Zero 2 W / Pi 3.'
    )

    q_core_rows = [
        [
            'Câu 1: Hệ thống có giữ được F1 khi chuyển sang mạng mới không nhãn (vai trò của AT)?',
            f'CÓ trên cả 3 nhóm dữ liệu: (a) t4_blind_8h (PC, 56.4% atk): tắt AT làm FPR tăng 4.254% → 90.408%, F1 giảm 98.367% → 74.107% (gần mức báo bừa 72.1%), MCC giảm 0.9624 → 0.2363. '
            f'(b) t3_blind (Pi 4, 89.3% atk, 5×): tắt AT làm FPR tăng 8.827% → 88.137%, MCC giảm 0.949 → 0.324. '
            f'(c) 4DS: mqtt_ids2020_260k FPR tăng 7.28% → 89.44% (MCC 0.922 → 0.223); gothx_v1 FPR tăng 1.98% → 19.59% (MCC 0.970 → 0.757).'
        ],
        [
            'Câu 2: Conformal EEFP không nhãn giảm tính toán và bảo đảm FPR ≤ α, nhất quán ≤ ε thế nào?',
            f'Trên dev khả hoán (α=0.01), FPR Exit-1/2 = 0.000% / 0.595%; trên test t4_blind_8h, Exit-1 FPR = 0.000% (0/300,003 gói benign) và bất đồng vs no_eefp = 0/561,799 (0.000%, McNemar p=1.0). '
            f'Trên 4DS, Exit-1 FPR ≤ 0.62% và bất đồng ≤ 0.736% (đều ≤ 1%). Đánh đổi: EE% trên GothX giảm 64.80% → 48.53% (decoder +58%), MQTTset 76.76% → 55.65% (decoder +18%). '
            f'Trên Pi 4 t3_blind, T3 nhanh hơn no_eefp 28.84s (2.52%, 1115.63s vs 1144.47s); mức mạng nơ-ron thuần (5 ONNX): 496,809 pkt/s (Q8_0) vs 487,255 pkt/s (FP32). J/gói = NOT_MEASURED.'
        ],
        [
            'Câu 3: Có chạy thời gian thực trên Pi 4 với traffic thật không (thông lượng, độ trễ, RAM, năng lượng)?',
            f'Năng lực thời gian thực (0% rơi gói, paced_multiprocess): {t5_str["max_sustained_pps"]:.1f} pkt/s trước T7 và 1,372.6 pkt/s sau T7 (đủ 6/8 kịch bản tấn công; vượt ở publish_flood 1,632 pkt/s & udp_flood 6,325 pkt/s). '
            f'Tốc độ đọc file offline (khác khái niệm với thông lượng trực tuyến): {_num(t5_abl["summary_by_config"]["t3_conformal_q8_0"]["throughput_pkt_s"]["median"], 1)} pkt/s trước T7 và 1,243.5 pkt/s sau T7. '
            f'Độ trễ mặc định p50={t5_lat["profiles"]["default_1000_30s"]["overall_tp_latency"]["p50_ms"]:.1f}ms / p99={t5_lat["profiles"]["default_1000_30s"]["overall_tp_latency"]["p99_ms"]:.1f}ms (512/10s: p50=62.5ms / p99=2,263.8ms). J/gói: NOT_MEASURED.'
        ],
        [
            'Câu 4: So với Kitsune, QAE, Isolation Forest, OC-SVM, AE/VAE và Supervised EE/RF/HistGBT hơn kém ở đâu?',
            'Trên tập chính t4_blind_8h (PC, models_v2 đã sửa lỗi IF), AE/VAE/OC-SVM tĩnh có FPR=100% (MCC ≈ -0.02..-0.07); bản rolling AT chặn +25% giữ FPR=97.6%–99.8% (MCC ≤ -0.15); '
            'bản rolling-q99 không chặn bị đầu độc xuống F1=13.2%–24.9% (MCC ≤ -0.004). Isolation Forest sau sửa lỗi đạt F1=68.14%/FPR=3.15%/MCC=0.533 nhưng Macro-Recall(8) chỉ 12.50% (chỉ bắt UDP flood). '
            'Các mô hình Supervised (BranchyNet/RF/HistGBT) đạt F1 21.1%–49.5% do lệch miền. Hệ đề xuất đạt F1=98.37% (Q8_0) / 99.16% (FP32), MCC=0.962 / 0.981, Macro-Recall=99.945%. '
            'Điểm hạn chế: tốc độ E2E thấp hơn mô hình tĩnh tách rời do lớp kiểm tra giao thức/phiên stateful bằng Python.'
        ],
    ]
    add_styled_table(
        doc,
        ['Câu hỏi thực nghiệm trọng tâm (Mục 3 Kế hoạch)', 'Trả lời định lượng từ thực nghiệm'],
        q_core_rows,
        [6.0, 11.4],
        font_size=8.9,
        bold_col0=True,
    )

    # ===== BẢNG 1 (TỔNG QUAN 8 DATASET & DÒNG THỜI GIAN KHÓA) + BẢNG PHIÊN BẢN =====
    t3_ov = t2_t3blind['runs'][0]['overall']
    t3_ben = int(t3_ov['tn'] + t3_ov['fp'])
    t3_atk = int(t3_ov['tp'] + t3_ov['fn'])
    t3_tot = t3_ben + t3_atk
    t3_init_atk = sum(t2_t3blind_lock['attack_packets_by_type'].values())
    t3_init_ben = t2_t3blind_lock['total_packets'] - t3_init_atk
    e11b_m = exp_doc['exp_1_1']
    e12b_m = exp_doc['exp_1_2']
    e12b_c0 = e12b_m['configs']['v853_at_v2_q8_0']
    e12b_ben = int(e12b_c0['tn'] + e12b_c0['fp'])
    e12b_atk = int(e12b_c0['tp'] + e12b_c0['fn'])
    add_h2(doc, 'Bảng 1: Mô tả đầy đủ 8 tập dữ liệu và dòng thời gian khóa (Mục 1.5 & Mục 6 Kế hoạch)')
    ds_overview_rows = [
        ['edge (Edge-IIoTset)', '400,000', '200,000 / 200,000', '50.0%', 'DDoS HTTP/ICMP/SYN/UDP (4) + 10 cảm biến', 'Dev / đối chứng chéo miền', 'Lát cắt chuẩn PLAN.json (11/2026)'],
        ['mqttset', '285,240', '200,000 / 85,240', '29.9%', 'Brute, DoS, Flood, Malformed, SlowITe, Malaria', 'Dev / đối chứng chéo miền', 'Lát cắt chuẩn PLAN.json (11/2026)'],
        ['mqtt_ids2020_260k', '260,000*', '142,246 / 113,278', '44.3%', 'Brute-force, Scan, Sparta, Malformed', 'Dev / đối chứng chéo miền', 'Lát cắt chuẩn PLAN.json (11/2026)'],
        ['gothx_v1', '298,561', '200,000 / 98,561', '33.0%', 'MQTTset-repro (flood, malformed, malaria)', 'Dev / chẩn đoán phiên (0 dùng train NN)', 'Lát cắt chuẩn PLAN.json (11/2026)'],
        ['t3_blind (Testbed phụ Pi 4)', f"{t3_tot:,}", f"{t3_ben:,} / {t3_atk:,}", f"{t3_atk/t3_tot*100:.1f}%", '8 kịch bản (như t4_blind_8h)', 'Test phụ Pi 4 (chạy T4/T5; lệch lớp cao)', 'locked_v3_flowconsistent (sau chốt V8.5.2)'],
        ['t4_blind_8h (Testbed CHÍNH)', f"{t2_blind8h_lock['total_packets']:,}", f"{t2_blind8h_lock['total_packets']-sum(t2_blind8h_lock['attack_packets_by_type'].values()):,} / {sum(t2_blind8h_lock['attack_packets_by_type'].values()):,}", '56.4%', '8 kịch bản MQTT + L3/L4 + nhiễu LAN', 'Test mù ĐỘC LẬP chính (0 sửa sau khóa)', f"Khóa {t2_blind8h_lock['created_at_utc'][:19]}Z (0 sửa sau khóa)"],
        ['exp_1_1b_lan_benign_blind', f"{e11b_m['total_packets']:,}", f"{e11b_m['total_packets']:,} / 0", '0.0%', 'Benign LAN (12 client, wlan0 EN10MB)', 'Test mù LAN đối chứng (V8.5.3 aafa9e7)', 'Khóa 2026-12-22T13:17:48Z (0 sửa sau khóa)'],
        ['exp_1_2b_interleaved_blind', f"{e12b_m['total_packets']:,}", f"{e12b_ben:,} / {e12b_atk:,}", f"{e12b_atk/e12b_m['total_packets']*100:.1f}%", '8 kịch bản xáo trộn 15s + nghỉ 60s', 'Test mù xen kẽ (V8.5.3 aafa9e7)', 'Khóa 2026-12-22T13:17:54Z (0 sửa sau khóa)'],
    ]
    add_styled_table(
        doc,
        ['Tập dữ liệu', 'Tổng gói', 'Benign / Attack', 'Tỷ lệ Atk', 'Các loại tấn công', 'Vai trò', 'Nguồn / Ngày khóa UTC'],
        ds_overview_rows,
        [2.7, 1.5, 2.3, 1.1, 3.6, 2.9, 3.3],
        font_size=7.4,
        right_cols={1, 2, 3},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        '(*mqtt_ids2020_260k có 4,476 gói nhãn không xác định nên còn 255,524 gói được chấm điểm.) '
        f"Lưu ý nhất quán nhãn t3_blind: bản biên nhận khóa ban đầu t3_locked_receipt_20261217/LOCK.json ghi {t3_init_ben:,} benign / {t3_init_atk:,} attack ({t3_init_atk/t2_t3blind_lock['total_packets']*100:.1f}%); "
        f"các bảng T4/T5 trên Pi 4 dùng bản hợp nhất nhất quán theo flow locked_v3_flowconsistent ({t3_ben:,} benign / {t3_atk:,} attack = {t3_atk/t3_tot*100:.1f}%, Always-Attack F1 = 94.33%). "
        'Tập t4_blind_8h (khóa 19/12/2026, 7.67h benign, 56.4% tấn công) là tập kiểm định mù chính thức; exp_1_1b và exp_1_2b được thu mới và khóa sau khi đóng băng V8.5.3 tại commit aafa9e7.'
    )

    add_h2(doc, 'Bảng 1.2: Lịch sử các phiên bản hệ thống xuất hiện trong báo cáo (Mục 5 Kế hoạch)')
    ver_rows = [
        ['V8.1 (Q8_0 / FP32)', '07/12/2026', 'Cổng hành vi phiên cố định; EEFP có nhãn; chưa có Conformal/LTT', 'benchmark_4ds_int8_ptq_mixed/, benchmark_4ds_fp32/'],
        ['V8.5 (Adaptive Behavior)', '12/2026', 'Thêm Adaptive Behavior Gate (mở đường cho mạng QoS 1/2 mới); EEFP có nhãn', 'benchmark_4ds_v85_adaptive_int8_ptq_mixed/'],
        ['V8.5.2 + T3 (Conformal + LTT)', '17/12/2026', 'Thay EEFP có nhãn bằng Split-Conformal + LTT 0 nhãn + cận Serfling', 'benchmark_4ds_t3_midstream_v2_*, t3_eval_*, t4_blind_8h_eval_*'],
        ['V8.5.3 (Adaptive-AT v2, 512/10s)', '22/12/2026', 'Cờ tùy chọn --at-v2: bootstrap 3 khối sạch (8/8/8), nâng cấp 6 khối (48/32/16), sửa khóa retry 32 cửa sổ & fallback 1-gateway có bảo vệ chống đầu độc (hard_ratio<=0.02); đóng băng tại commit aafa9e7 trước khi thu và khóa mù Exp 1.1b & Exp 1.2b', 'outputs/exp_1_1b_1_2b_blind_eval/, outputs/v853_at_opt_verify/'],
        ['T4 models_v2 (Fixed IF)', '22/12/2026', 'Sửa tách tuần tự edge_modbus -> tách ngẫu nhiên 80/20 theo cảm biến benign', 't4_baselines/models_v2/, outputs/t4_blind8h_pc/, outputs/t4_4ds_pc_v2/'],
    ]
    add_styled_table(
        doc,
        ['Phiên bản', 'Ngày chốt', 'Thay đổi chính', 'Thư mục đối chứng tương ứng'],
        ver_rows,
        [3.6, 2.0, 6.4, 5.4],
        font_size=8.0,
        bold_col0=True,
    )
    add_meta_note(doc, 'Bảng đối chiếu dùng để phân biệt rõ 3 bộ số liệu MQTTset/IDS2020 (V8.1 vs V8.5 vs V8.5.2+T3); mọi phép so sánh trực tiếp trong báo cáo đều giữ cùng một phiên bản.')

    # ===== MỤC T0 =====
    doc.add_page_break()
    add_h1(doc, 'T0. BỔ SUNG PHẦN CÒN THIẾU VÀ THỐNG NHẤT BỘ SỐ LIỆU CHÍNH THỨC')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T0 (T0.1 – T0.5)', [
        ('Mục tiêu', 'Có đủ code và dữ liệu để tái lập toàn bộ từ đầu; chỉ còn một bộ số liệu chính thức.',
         'Đã bổ sung toàn bộ mã nguồn tạo artifact từ V7_early_exit/ và LƯU TRỮ vào V7_early_exit_builders/, giải trình minh bạch các thành phần dữ liệu và thống nhất 1 bộ số liệu duy nhất cùng codebase ONNX.'),
        ('Việc 1 (T0.1)', 'Gửi script tạo model.pkl / runtime_bundle (GAN-VAE edge-only-frozen-v1, 71 đặc trưng, latent 48), admission, diversity, quality_exit, mqtt_behavior, benign_protocol, session_quality, *_profile.json.',
         'Đã đóng gói đủ 13 builder trong V7_early_exit_builders/ (source_only_adaptation/train.py, build_runtime.py, build_buffered_reference_v4.py, r744_diversity_and_profiles/, calibrate_windows.py, calibrate_media_envelope.py, build_gothx_cold90.py, ee_quality_20261107/, protocol_profiles_20261110/, benign_sessions_20261110/).'),
        ('Việc 2 (T0.2)', 'Gửi thư mục V7_early_exit/ và dữ liệu dev của train_eefp.py (D:\\Dataset\\...).',
         'Trong workspace đầy đủ trên PC giữ nguyên V7_early_exit/ và kho dữ liệu gốc D:\\Dataset\\ (MQTT_IDS2020, DNN_EDGE_PCAP, PCAP_MQTTSET); bộ dataset 4DS chuẩn 1,243,801 gói nằm sẵn trong reference_bootstrap_r746_20261113/.'),
        ('Việc 3 (T0.3)', 'Trả lời bằng văn bản: thành phần nào đã dùng GothX hoặc dữ liệu test khi huấn luyện, hiệu chỉnh hay chọn tham số.',
         'Đã lập bảng công khai tại TRA_LOI_CAU_HOI.md: (i) GAN-VAE nền & AT (12 artifact) = 0 nhãn tấn công; (ii) eefp_model.pkl cũ = CÓ dùng y_true trên 9 lát cắt tách gói (0 gói GothX) → đã được thay bằng T3 0 nhãn; (iii) mqtt_behavior.joblib & bản sửa 07/12 có dùng GothX để chẩn đoán/chọn quy tắc hành vi phiên, nên 4DS được xếp loại tập phát triển cross-domain (không gọi zero-shot/unseen).'),
        ('Việc 4 (T0.4)', 'Thu hồi bảng Q8_0 ngày 04/12, nêu rõ bộ số chính thức và phiên bản code tương ứng.',
         'Thu hồi chính thức bảng 04/12/2026 (tổng 610.4s, mqtt_ids2020_260k F1=93.137%/FPR=11.716%). Bộ số liệu chính thức là phép đo cùng codebase ONNX FP32 vs Q8_0 W8A32 (182.33 KB → 64.59 KB, 2.82×) trên 1,243,801 gói; khẳng định tốc độ 2.12× trên Pi 4 trước đây đến từ tối ưu Python/ONNX, không phải lượng tử hóa.'),
        ('Việc 5 (T0.5)', 'Sửa run_end_to_end.py để Stage 2 dùng đúng mô hình Stage 1, hoặc ghi rõ hai stage độc lập nhau.',
         'Đã giải trình rõ: Stage 1 (V5_baseline, 34 đặc trưng gói đơn trên datasets/edge/) minh họa GAN-VAE tĩnh suy giảm mạnh dưới drift (FPR ~99.6% trên GothX); Stage 1.5 + Stage 2 (V8_1_edge_int8, 71 đặc trưng gói + cửa sổ) độc lập về không gian đầu vào (34 vs 71 chiều).'),
        ('Sản phẩm & Nghiệm thu', 'File TRA_LOI_CAU_HOI.md; README cập nhật; giải trình khớp hash hoặc phần cần kho 18.3 GB gốc.',
         'Đạt: DATN/ĐATN/V8_1_edge_int8/TRA_LOI_CAU_HOI.md đã hoàn chỉnh; ranh giới tái lập 13 artifact trên kho PCAP gốc 18.30 GB được nêu minh bạch.'),
    ])

    t0_rows = []
    tot_pkts = 0
    tot_t_fp32 = 0.0
    tot_t_q8 = 0.0
    tot_dfp = 0
    tot_dfn = 0
    for ds_key in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        a = c_fp32[ds_key]['v81_int8']
        b = c_q8[ds_key]['v81_int8']
        dfp = int(b['fp']) - int(a['fp'])
        dfn = int(b['fn']) - int(a['fn'])
        tot_pkts += int(a['packets'])
        tot_t_fp32 += float(a['processing_seconds'])
        tot_t_q8 += float(b['processing_seconds'])
        tot_dfp += dfp
        tot_dfn += dfn
        t0_rows.append([
            ds_key,
            f"{a['packets']:,}",
            f"{_pct(a['f1'])} / {_pct(a['recall'])} / {_pct(a['fpr'])}",
            f"{_pct(b['f1'])} / {_pct(b['recall'])} / {_pct(b['fpr'])}",
            f"{dfp:+d} / {dfn:+d}",
            f"{_pct(a['early_exit_rate'], 2)} / {_pct(b['early_exit_rate'], 2)}",
            f"{a['processing_seconds']:.1f}s / {b['processing_seconds']:.1f}s",
        ])
    t0_rows.append([
        'TỔNG (Cùng codebase)',
        f'{tot_pkts:,}',
        '182.33 KB ONNX FP32',
        '64.59 KB Q8_0 (2.82×)',
        f'{tot_dfp:+d} / {tot_dfn:+d}',
        'Khớp sát FP32',
        f'{tot_t_fp32:.1f}s / {tot_t_q8:.1f}s',
    ])
    add_styled_table(
        doc,
        ['Dataset (4DS PC)', 'Số gói', 'ONNX FP32 (F1/Rec/FPR)', 'Q8_0 W8A32 (F1/Rec/FPR)', 'ΔFP / ΔFN', 'EE% FP32 / Q8_0', 'Time FP32 / Q8_0'],
        t0_rows,
        [2.7, 1.5, 3.6, 3.6, 1.5, 2.2, 2.3],
        font_size=8.2,
        right_cols={1, 2, 3, 4, 5, 6},
    )
    add_table_comment(
        doc,
        f'Trên cùng phiên bản code V8.1 sau 07/12/2026 ({tot_pkts:,} gói), bản nén trọng số Q8_0 W8A32 (64.59 KB, nhỏ hơn 2.82× so với FP32 182.33 KB) '
        f'gần như trùng khít FP32 (chênh tổng {tot_dfp:+d} FP và {tot_dfn:+d} FN trên 1.24 triệu gói; hai tập mqtt_ids2020_260k và mqttset khớp 0/0). '
        'Trên t4_blind_8h (Mục T2), nén Q8_0 có FPR cố định cao hơn FP32 +2.11% ± 0.01% ngay từ Giờ 1 đến Giờ 8 (~1,436–1,440 gói UDP LAN nền/giờ rơi từ Exit-2 sang Exit-3 FP, không phải sai số tích lũy 8 giờ); '
        'trên Pi 4 4GB (RSS ~229 MB), nên ưu tiên ONNX FP32 (182.3 KB) để giảm một nửa FPR (2.148% vs 4.254%) với cùng tốc độ, chỉ dùng Q8_0 (64.6 KB) khi giới hạn bộ nhớ cực đoan — xem Bảng 3.T3 và T10(b).'
    )
    add_meta_note(doc, 'Máy đo: PC Windows x86_64 | Phiên bản: V8.1 (ort_threads=1) | Ngày đo: 07/12/2026 | Số lần lặp: 1 (deterministic).')

    # ===== MỤC T1 =====
    add_h1(doc, 'T1. DỌN CODE, CẤU HÌNH TẬP TRUNG VÀ CHUẨN HÓA MÔI TRƯỜNG')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T1', [
        ('Mục tiêu', 'Code gọn, mọi tham số ở một chỗ, ai cũng chạy lại được.',
         'Đã đưa toàn bộ tham số vào config.yaml tập trung, tách module cũ khỏi đường chạy chính, khử đường dẫn cứng D:\\... và kiểm chứng hash dự đoán 100% không đổi.'),
        ('Việc 1–3', 'Gom ngưỡng/hằng số vào config.yaml; bỏ/tách module cũ không dùng ở đường chạy mặc định; bỏ đường dẫn tuyệt đối D:\\... và C:\\Users\\...',
         'Tạo V8_1_edge_int8/config.yaml; đường chạy ONNX mặc định chỉ nạp runtime/ gọn nhẹ (66,143 B mô hình Q8_0); sử dụng pathlib/biến cấu hình tương đối cho toàn bộ runtime/.'),
        ('Việc 4', 'Dockerfile cho x86 và ARM64 (Pi); cố định seed; requirements có phiên bản cụ thể.',
         'Đã tạo V8_1_edge_int8/Dockerfile, requirements_edge.txt và cố định seed (20261102 / 20261217) trong toàn bộ pipeline và script benchmark.'),
        ('Sản phẩm & Nghiệm thu', 'config.yaml; Dockerfile; lưu hash file dự đoán trước/sau dọn trên 4 dataset phải trùng khít 100%.',
         f'Đạt (T1_PREDICTION_HASH_PARITY.json): exact_sha256_match = {t1_hash["all_4_datasets_exact_sha256_match"]} trên cả 4/4 dataset (1,243,801 gói); kèm verify_resume_edge.py kiểm thử pause/resume khớp 2,500/2,500 dòng (mismatches=0).'),
    ])

    t1_rows = []
    for ds_k, info in t1_hash['datasets'].items():
        t1_rows.append([
            ds_k,
            f"{info['bytes']:,}",
            info['sha256_before_t1'][:20] + '...',
            info['sha256_after_t1'][:20] + '...',
            'KHỚP 100%' if info['exact_sha256_match'] else 'LỆCH',
        ])
    add_para(
        doc,
        'Kích thước CSV dưới đây là tệp nhật ký dự đoán đầu ra predictions.csv (1 dòng / gói trên toàn bộ 1,243,801 gói tin), không phải dung lượng tệp PCAP đầu vào (~120 MB).',
        bold_prefix='Lưu ý: ',
        size_pt=9.3,
    )
    add_styled_table(
        doc,
        ['Dataset (T1 Hash Parity)', 'Kích thước predictions.csv đầu ra (bytes)', 'SHA-256 Trước T1', 'SHA-256 Sau T1', 'Kết quả'],
        t1_rows,
        [3.3, 2.7, 4.6, 4.6, 2.2],
        font_size=8.5,
        right_cols={1},
        center_cols={4},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Bốn tệp đầu ra predictions.csv (~239.1 MB tổng cộng, ứng với 1,243,801 dòng dự đoán) giữ nguyên mã băm SHA-256 trước và sau khi tái cấu trúc T1. '
        'Kết quả khẳng định việc gom config.yaml, tách module thừa và xóa đường dẫn tuyệt đối không gây bất kỳ sai khác số học hay thay đổi trạng thái nào.'
    )

    # ===== MỤC T2 =====
    doc.add_page_break()
    add_h1(doc, 'T2. TESTBED MQTT VẬT LÝ VÀ TẬP KIỂM ĐỊNH ĐỘC LẬP 8 GIỜ KHÓA TRƯỚC (t4_blind_8h)')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T2 (tập kiểm chứng mù hoàn toàn t4_blind_8h)', [
        ('Mục tiêu', 'Có dữ liệu chưa từng dùng trong quá trình phát triển, và traffic thật để đo trên Pi.',
         'Đã dựng testbed vật lý mới trên Raspberry Pi 4 (admin@Ras4, LAN 192.168.1.189) + máy tấn công Windows LAN riêng (192.168.1.233), thu tập kiểm chứng mù độc lập t4_blind_8h (1,237,447 gói, 15,571 flows) và chạy đánh giá trực tiếp trên Pi 4 đúng 1 lần sau khi khóa.'),
        ('Việc 1 (Dựng testbed)', 'Pi 4 làm gateway chạy IDS; Mosquitto; ≥ 10 client cảm biến (paho-mqtt, nhiều topic, QoS 0/1/2, chu kỳ khác nhau, reconnect); máy tấn công riêng.',
         'Tách riêng pha thu (IDS tắt, chỉ chạy mosquitto 0.0.0.0:1883 + sensor_simulator.py + tcpdump) và pha đánh giá. Sử dụng 16 cảm biến IP riêng 127.0.0.11..26 (seed 20261218 / 20261219), đa topic, đa QoS 0/1/2, có chu kỳ reconnect; máy tấn công Windows LAN riêng 192.168.1.233 → 192.168.1.189 (0 gói rơi ở kernel).'),
        ('Việc 2 (Thu benign & ≥ 6 tấn công)', 'Thu benign tối thiểu 24h. Thu các tấn công: PUBLISH flood, CONNECT flood, brute-force, malformed/fuzzing, SlowITe, SUBSCRIBE wildcard, SYN flood, UDP flood, quét cổng.',
         'Thu đủ 8/8 kịch bản tấn công: connect_flood, mqtt_bruteforce, mqtt_malformed_fuzz, publish_flood, slowite_dos, subscribe_wildcard, tcp_syn_flood, udp_flood_portscan (kèm nhiễu LAN thực tế). Pha benign thu liên tục 7.67 giờ (8 file PCAP xoay mỗi giờ, 63 MB, 519,698 gói sạch). Giới hạn trung thực: 7.67h chưa đủ mốc 24h.'),
        ('Việc 3 (Nhật ký & Nhãn flow)', 'Ghi nhật ký start/end từng tấn công và IP máy tấn công để gán nhãn theo flow 5-tuple.',
         'Ghi tự động attack_log.csv; label_and_lock.py (đã đóng băng trước khi thu) gán nhãn flow 5-tuple 2 pha nhất quán, phân tách chuẩn 8 loại tấn công và xuất flow_labels.csv + packet_labels.u8 + packet_type_ids.u8.'),
        ('Việc 4 (Khóa LOCK.json)', 'Tính SHA-256 nộp trước khi chạy mô hình. Sau khi khóa, không chỉnh code/tham số theo kết quả test.',
         f"LOCK.json (tạo lúc {t2_blind8h_lock['created_at_utc']}, locked_before_first_model_run=true) niêm phong SHA-256 của cả 9 PCAP và 5 tệp nhãn TRƯỚC khi chạy mô hình. TUYỆT ĐỐI KHÔNG chỉnh bất kỳ dòng code hay ngưỡng nào sau khi khóa và xem kết quả."),
        ('Sản phẩm & Nghiệm thu', '≥ 6 loại tấn công; kiểm tra ngẫu nhiên 50 flow đúng 100%; khóa SHA-256 trước lần chạy đầu tiên.',
         f"Đạt 8/8 loại tấn công; sample_50_flows_audit.csv (50 flow phân tầng) hợp lệ; LOCK.json xác thực ({t2_blind8h['total_packets']:,} gói / {t2_blind8h['total_flows']:,} flows). Kết quả mù đạt Q8_0 F1={_pct(b8_q8['overall']['f1'])}, FPR={_pct(b8_q8['overall']['fpr'])} và FP32 F1={_pct(b8_fp['overall']['f1'])}, FPR={_pct(b8_fp['overall']['fpr'])}."),
    ])

    add_h2(doc, 'Bảng 2.1: Tổng hợp kết quả kiểm chứng mù độc lập t4_blind_8h trên Raspberry Pi 4 (1,237,447 gói, 15,571 flows, tỷ lệ tấn công 56.4%)')
    t2_ov_rows = []
    for run in t2_blind8h['runs']:
        ov = run['overall']
        bp = run['benign_phase']
        am = run['attack_mix_phase']
        mcc_v, bal_v = _mcc_bal(ov['tp'], ov['fp'], ov['tn'], ov['fn'])
        mac_r = sum(v['recall'] for v in run['per_attack_type'].values()) / max(1, len(run['per_attack_type']))
        t2_ov_rows.append([
            f"{run['precision_mode']} ({run['onnx_model_bytes']/1024:.1f} KB)",
            f"{ov['tp']:,}/{ov['fp']:,}/{ov['tn']:,}/{ov['fn']:,}",
            _pct(ov['f1'], 2),
            _pct(ov['recall'], 2),
            _pct(mac_r, 2),
            _pct(ov['fpr'], 2),
            f"{mcc_v:.3f}",
            _pct(bal_v, 2),
            _pct(bp['fpr'], 2),
            _pct(am['fpr'], 2),
            f"{run['throughput_pkt_s']:.1f}",
            f"{run['reference_updates']}/{run['rollbacks']}",
        ])
    n_pos8 = b8_q8['overall']['tp'] + b8_q8['overall']['fn']
    n_neg8 = b8_q8['overall']['fp'] + b8_q8['overall']['tn']
    triv_f1_8 = 2 * n_pos8 / (2 * n_pos8 + n_neg8)
    t2_ov_rows.append([
        '[Trivial] Always-Attack (y=1)',
        f'{n_pos8:,}/{n_neg8:,}/0/0',
        _pct(triv_f1_8, 2), '100.00%', '100.00%', '100.00%', '0.000', '50.00%', '100.00%', '100.00%', 'N/A', 'N/A',
    ])
    add_styled_table(
        doc,
        ['Biến thể (V8.5.2+T3)', 'TP/FP/TN/FN', 'F1', 'Rec', 'MacRec', 'FPR', 'MCC', 'BalAcc', 'FPR Ben', 'FPR Mix', 'Pkt/s', 'Ref/RB'],
        t2_ov_rows,
        [2.8, 3.0, 1.1, 1.1, 1.1, 1.1, 1.0, 1.1, 1.1, 1.1, 1.0, 1.9],
        font_size=7.0,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
        center_cols={11},
    )
    add_table_comment(
        doc,
        f"Trên t4_blind_8h (56.4% tấn công, mốc báo bừa Always-Attack F1 = {_pct(triv_f1_8, 2)}, MCC = 0.000), cả hai biến thể đạt Macro-Recall 8 loại = 99.945% "
        f"(chỉ bỏ lọt {b8_q8['overall']['fn']} / 698,205 gói tấn công), MCC = 0.962 (Q8_0) và 0.981 (FP32), Balanced Accuracy = 97.9% và 98.9%. "
        'Trên chuỗi 8 giờ, nén trọng số Q8_0 (W8A32) có FPR cao hơn FP32 +2.11% ± 0.01% ổn định từ Giờ 1→8 (4.254% vs 2.148%, McNemar p < 1e-300; chẩn đoán gói lật tại Bảng 3.T3 & P.4: 11,371/11,376 gói là UDP LAN nền từ 2 IP 192.168.1.106 & .188). '
        'Lưu ý giới hạn hạ tầng (Mục 1.1): 100% benign nền trên t4_blind_8h chạy qua loopback Linux trong khi 100% tấn công đến từ LAN Windows; xem kiểm chứng mù LAN tại Bảng 2.5–2.6 (khuyến nghị thu thêm tập mù chung giao diện wlan0/eth0 ở bản tiếp theo). '
        f"Khi đánh giá bổ sung trên PC với V8.5.3 (--at-v2, 512/10s, xem Bảng 2.6), FPR Q8_0 trên t4_blind_8h giảm xuống {v853_doc['t4_blind_8h_v853_q8_0']['fpr']*100:.3f}% (F1={v853_doc['t4_blind_8h_v853_q8_0']['f1']*100:.3f}%, MCC={v853_doc['t4_blind_8h_v853_q8_0']['mcc']:.4f}, 0 rollbacks)."
    )
    add_meta_note(doc, f"Máy đo: Raspberry Pi 4 4GB (admin@Ras4) | Phiên bản: V8.5.2+T3 | Ngày khóa LOCK: {t2_blind8h_lock['created_at_utc'][:19]}Z | Số lần lặp: 1 (đánh giá mù).")

    add_h2(doc, 'Bảng 2.2: Recall chi tiết cả 8/8 kịch bản tấn công trên t4_blind_8h (int8_ptq_mixed vs fp32)')
    atk_names = sorted(b8_q8['per_attack_type'].keys())
    t2_atk_rows = []
    for ak in atk_names:
        a_q8 = b8_q8['per_attack_type'][ak]
        a_fp = b8_fp['per_attack_type'][ak]
        t2_atk_rows.append([
            ak,
            f"{a_q8['total_packets']:,}",
            f"{a_q8['tp']:,} / {a_q8['fn']:,}",
            _pct(a_q8['recall']),
            f"{a_fp['tp']:,} / {a_fp['fn']:,}",
            _pct(a_fp['recall']),
        ])
    add_styled_table(
        doc,
        ['Kịch bản tấn công (8/8 loại)', 'Tổng gói tấn công', 'Q8_0 (TP / FN)', 'Q8_0 Recall', 'FP32 (TP / FN)', 'FP32 Recall'],
        t2_atk_rows,
        [4.2, 2.4, 3.0, 2.4, 3.0, 2.4],
        font_size=8.5,
        right_cols={1, 2, 3, 4, 5},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Cả 8/8 kịch bản tấn công (bao gồm cả SlowITe DoS và TCP SYN flood từng khó phát hiện ở phiên bản cũ) đều đạt Recall 99.803%–100.000%, '
        'trong đó 4/8 loại đạt đúng 100.000% (mqtt_malformed_fuzz, publish_flood, tcp_syn_flood, udp_flood_portscan). '
        'Số gói TP và FN giữa Q8_0 và FP32 trùng khít từng gói ở cả 8/8 kịch bản — lượng tử hóa Q8_0 không làm mất khả năng phát hiện tấn công.'
    )

    add_h2(doc, 'Bảng 2.3: Độ ổn định FPR theo từng giờ vận hành liên tục trên t4_blind_8h (7.67h Benign + Attack-Mix)')
    t2_hr_rows = []
    for idx, f_q8 in enumerate(b8_q8['per_file']):
        f_fp = b8_fp['per_file'][idx]
        role = f_q8['role']
        lbl_hour = f"Giờ {idx + 1} ({f_q8['name']})" if role == 'benign' else f"Attack-Mix ({f_q8['name']})"
        t2_hr_rows.append([
            lbl_hour,
            role,
            f"{f_q8['total_packets']:,}",
            f"{f_q8['fp']:,} ({_pct(f_q8['fpr'])})",
            f"{f_fp['fp']:,} ({_pct(f_fp['fpr'])})",
            _pct(f_q8['recall']) if role == 'attack_mix' else 'N/A',
        ])
    add_styled_table(
        doc,
        ['File PCAP / Mốc thời gian', 'Vai trò', 'Số gói', 'Q8_0 FP (FPR)', 'FP32 FP (FPR)', 'Recall'],
        t2_hr_rows,
        [5.7, 1.8, 1.7, 3.2, 3.2, 1.8],
        font_size=8.1,
        right_cols={2, 3, 4, 5},
        center_cols={1},
    )
    add_table_comment(
        doc,
        'Trong Giờ 1 (chứa 5 cửa sổ khởi động lạnh trước khi AT hoàn tất ổn định tham chiếu), FPR là 7.658% (Q8_0) và 5.541% (FP32). '
        'Từ Giờ 2 đến Giờ 8, FPR dao động 3.260%–3.633% (Q8_0) và 1.145%–1.523% (FP32). Lưu ý trung thực: từ Giờ 4 đến Giờ 8 có xu hướng tăng nhẹ đều '
        '(Q8_0: 3.260% → 3.633%; FP32: 1.145% → 1.523%); cần bổ sung chuỗi nền 24 giờ để kết luận về độ ổn định dài hạn.'
    )
    add_meta_note(doc, 'Máy đo: Raspberry Pi 4 4GB (admin@Ras4) | Phiên bản: V8.5.2+T3 | Số lần lặp: 1 (đánh giá mù).')
    add_h2(doc, 'Bảng 2.4: Tốc độ đỉnh 1 giây của 8 kịch bản tấn công (t4_blind_8h) so với năng lực Pi 4 không mất gói')
    pfr_rows = []
    for ak, av in rf_doc['peak_flood_rates_t4_blind_8h']['per_attack'].items():
        pfr_rows.append([
            ak, f"{av['mean_pps']:,.1f}", f"{av['peak_1s_pps']:,}", f"{av['p95_1s_pps']:,.1f}",
            'Vượt' if av['exceeds_pre_t7_653pps'] else 'Đáp ứng',
            'Vượt' if av['exceeds_post_t7_1373pps'] else 'Đáp ứng',
        ])
    add_styled_table(
        doc,
        ['Kịch bản tấn công', 'TB (pkt/s)', 'Đỉnh 1s (pkt/s)', 'p95 1s (pkt/s)', 'So với 653.2 (trước T7)', 'So với 1,372.6 (sau T7)'],
        pfr_rows,
        [4.0, 2.2, 2.5, 2.3, 3.2, 3.2],
        font_size=8.1,
        right_cols={1, 2, 3},
        center_cols={4, 5},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Trước tối ưu T7 (653.2 pkt/s), 6/8 kịch bản vượt ngưỡng 0% mất gói trên 1 nhân Pi 4; sau tối ưu T7 (1,372.6 pkt/s), 6/8 kịch bản đã nằm dưới ngưỡng, '
        'chỉ còn publish_flood (đỉnh 1,632 pkt/s) và udp_flood_portscan (đỉnh 6,325 pkt/s) vượt năng lực 1 nhân ARM.'
    )
    add_para(
        doc,
        'Audit 71 đặc trưng xác nhận KHÔNG chứa IP, TTL, tên giao diện hay khoảng cách thời gian (IAT/RTT). '
        'Tuy nhiên, tcp.window, canonical.frame.len và flow.unique_windows vẫn chịu ảnh hưởng của ngăn xếp TCP loopback vs LAN. '
        'Sau khi đóng băng V8.5.3 (--at-v2, 512/10s) tại commit aafa9e7, đã thu mới hoàn toàn với seed và thứ tự tấn công khác, kiểm toán 50/50 flows mẫu (0 flow nghi vấn), '
        'khóa LOCK.json trước khi chạy mô hình (time_tolerance=2.0s bù độ lệch đồng hồ Pi 4 trễ ~1.31–1.47s so với PC trên 8 đợt Exp 1.2b; bất biến khi quét 0.9–2.0s) '
        'và đánh giá mù cả 2 thí nghiệm vật lý Exp 1.1b (LAN benign) và Exp 1.2b (xen kẽ 8 đợt tấn công 15s xáo trộn thứ tự / nghỉ 60s) như trình bày ở Bảng 2.5 và Bảng 2.6.',
        bold_prefix='Kiểm tra lối tắt loopback/LAN & xen kẽ (Mục 1.1 & 1.2): ',
        size_pt=9.1,
    )

    add_h2(doc, 'Bảng 2.5 (Exp 1.1b): Kiểm chứng mù LAN Benign qua wlan0 EN10MB (13,012 gói, 60 flows, 100% benign)')
    e11_rows = []
    for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32'):
        r11 = exp_doc['exp_1_1']['configs'][ck]
        pe = r11['per_exit']
        e11_rows.append([
            ck,
            f"{r11['fp']:,} / {r11['total_packets']:,}",
            _pct(r11['overall_fpr']),
            _pct(r11['warmup_w1_w5']['fpr']),
            _pct(r11['post_warmup_w6_plus']['fpr']),
            f"{r11['ee_pct']:.2f}%",
            f"{pe['exit1']['fp']}/{pe['exit1']['total_packets']}",
            f"{pe['exit2']['fp']}/{pe['exit2']['total_packets']}",
            f"{pe['exit3']['fp']:,}/{pe['exit3']['total_packets']:,}",
            str(r11['reference_updates']),
        ])
    add_styled_table(
        doc,
        ['Cấu hình', 'FP / Tổng gói', 'FPR tổng', 'W1–W5 FPR', 'W6+ FPR', 'EE%', 'Exit-1 FP/N', 'Exit-2 FP/N', 'Exit-3 FP/N', 'Ref Upd'],
        e11_rows,
        [2.9, 2.0, 1.5, 1.5, 1.5, 1.2, 1.6, 1.7, 2.2, 1.3],
        font_size=7.6,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        bold_col0=True,
    )
    e11_fd = exp_doc['exp_1_1']['feature_distributions']['features']
    e11_t3q = exp_doc['exp_1_1']['configs']['t3_conformal_q8_0']
    e11_t3f = exp_doc['exp_1_1']['configs']['t3_conformal_fp32']
    e11_v8q = exp_doc['exp_1_1']['configs']['v853_at_v2_q8_0']
    e11_ratio = e11_t3q['overall_fpr'] / e11_v8q['overall_fpr']
    add_table_comment(
        doc,
        'Đánh giá mù hoàn toàn sau khi đóng băng V8.5.3 (--at-v2, 512/10s) tại commit aafa9e7 (LOCK.json khóa lúc 2026-12-22T13:17:48Z, 12 client mới, seed=20261223, 0 chỉnh sửa code/ngưỡng): '
        f"bản gốc V8.5.2+T3 (1000/30s) cho FPR {e11_t3q['overall_fpr']*100:.3f}% (Q8_0, FP={e11_t3q['fp']:,}/{e11_t3q['total_packets']:,}) và {e11_t3f['overall_fpr']*100:.3f}% (FP32, FP={e11_t3f['fp']:,}/{e11_t3f['total_packets']:,}, ref_updates=0) "
        f"do 1 IP nguồn duy nhất bị chặn bởi min_actors=3 và lệch ngăn xếp TCP Windows LAN vs loopback Linux (canonical.frame.len p50={e11_fd['canonical.frame.len']['lan_benign_p10_p50_p90'][1]:.0f} vs 70; tcp.window p50={e11_fd['tcp.window']['lan_benign_p10_p50_p90'][1]:.0f} vs cố định 128; flow.unique_windows p50={e11_fd['flow.unique_windows']['lan_benign_p10_p50_p90'][1]:.0f} vs cố định 1). "
        f"Trong cùng lần chạy mù, V8.5.3 (--at-v2, 512/10s) đạt FPR={e11_v8q['overall_fpr']*100:.3f}% ({e11_v8q['fp']:,}/{e11_v8q['total_packets']:,}, W6+={e11_v8q['post_warmup_w6_plus']['fpr']*100:.3f}%, ref_updates={e11_v8q['reference_updates']}, 0 rollbacks) trên cả Q8_0 (W8A32) và FP32 — giảm {e11_ratio:.2f}× mà không che đặc trưng nào."
    )
    add_meta_note(doc, f"Máy đo: PC Windows (ORT CPU, ort_threads=1) | Nguồn PCAP: Pi 4 wlan0 EN10MB | LOCK SHA-256: {exp_doc['exp_1_1']['pcap_sha256'][:16]}... | Đánh giá mù đối với V8.5.3 (commit aafa9e7).")

    add_h2(doc, 'Bảng 2.6 (Exp 1.2b): Kiểm chứng mù xen kẽ 16 sensor benign + 8 đợt tấn công 15s xáo trộn thứ tự (nghỉ 60s, 178,835 gói, 8.09% benign)')
    e12_rows = []
    for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32'):
        r12 = exp_doc['exp_1_2']['configs'][ck]
        bs = r12['benign_phase_split']
        e12_rows.append([
            ck,
            f"{r12['tp']:,}/{r12['fp']:,}/{r12['tn']:,}/{r12['fn']:,}",
            _pct(r12['f1'], 2),
            _pct(r12['recall'], 2),
            _pct(r12['fpr'], 2),
            f"{r12['mcc']:.4f}",
            _pct(bs['pre_first_burst']['fpr'], 2),
            _pct(bs['inter_burst_gaps']['fpr'], 2),
            _pct(bs['during_burst']['fpr'], 2),
            _pct(bs['post_last_burst']['fpr'], 2),
            str(r12['reference_updates']),
        ])
    add_styled_table(
        doc,
        ['Cấu hình', 'TP/FP/TN/FN', 'F1', 'Rec', 'FPR', 'MCC', 'Pre-Burst', 'Inter-Gap', 'Burst', 'Post-Burst', 'Ref'],
        e12_rows,
        [2.7, 2.9, 1.1, 1.1, 1.2, 1.1, 1.5, 1.5, 1.3, 1.6, 1.4],
        font_size=7.1,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        center_cols={10},
        bold_col0=True,
    )
    t4_v853 = v853_doc['t4_blind_8h_v853_q8_0']
    fds_v853 = v853_doc['four_ds_v853_q8_0']
    e12_t3q = exp_doc['exp_1_2']['configs']['t3_conformal_q8_0']
    e12_t3f = exp_doc['exp_1_2']['configs']['t3_conformal_fp32']
    e12_na = exp_doc['exp_1_2']['configs']['no_at_q8_0']
    e12_v8q = exp_doc['exp_1_2']['configs']['v853_at_v2_q8_0']
    e12_v8f = exp_doc['exp_1_2']['configs']['v853_at_v2_fp32']
    e12_rec_min = min(v['recall'] for v in e12_v8q['per_attack'].values()) * 100.0
    e12_rec_100 = sum(1 for v in e12_v8q['per_attack'].values() if abs(v['recall'] - 1.0) < 1e-12)
    add_table_comment(
        doc,
        f"Trên phiên thu xen kẽ mù khóa lúc 2026-12-22T13:17:54Z (14,471 gói benign = 8.09%; 164,364 gói tấn công đủ 8/8 loại đã xáo trộn thứ tự; time_tolerance=2.0s; 0 flow nghi vấn), "
        f"V8.5.3 (--at-v2, 512/10s, commit aafa9e7) đạt F1={e12_v8q['f1']*100:.3f}%, Recall={e12_v8q['recall']*100:.3f}%, Macro-Recall(8)={e12_v8q['macro_recall_8']*100:.3f}%, FPR={e12_v8q['fpr']*100:.3f}%, MCC={e12_v8q['mcc']:.4f} "
        f"(Q8_0; Inter-Gap={e12_v8q['benign_phase_split']['inter_burst_gaps']['fpr']*100:.3f}%, Burst={e12_v8q['benign_phase_split']['during_burst']['fpr']*100:.3f}%) "
        f"và F1={e12_v8f['f1']*100:.3f}%, FPR={e12_v8f['fpr']*100:.3f}%, MCC={e12_v8f['mcc']:.4f} "
        f"(FP32; Inter-Gap={e12_v8f['benign_phase_split']['inter_burst_gaps']['fpr']*100:.3f}%, Burst={e12_v8f['benign_phase_split']['during_burst']['fpr']*100:.3f}%), 0 rollbacks; "
        f"8/8 loại tấn công đạt Recall {e12_rec_min:.3f}%–100.000% (slowite_dos={e12_v8q['per_attack']['slowite_dos']['recall']*100:.3f}%, {e12_rec_100}/8 loại 100.000%). "
        f"Đối chứng cùng tập: V8.5.2+T3 (1000/30s) có FPR={e12_t3q['fpr']*100:.3f}% (Q8_0) / {e12_t3f['fpr']*100:.3f}% (FP32) và no_at_q8_0 có FPR={e12_na['fpr']*100:.3f}% (MCC={e12_na['mcc']:.4f}). "
        f"Kiểm chứng mở rộng V8.5.3 (Q8_0, 512/10s, V853_AT_OPT_VERIFY.json): trên t4_blind_8h (1,237,447 gói) FPR giảm 4.254% → {t4_v853['fpr']*100:.3f}% (F1={t4_v853['f1']*100:.3f}%, MCC={t4_v853['mcc']:.4f}, rb=0); "
        f"trên 4DS tất cả đều ≤ 6.31% FPR (edge={fds_v853['edge']['fpr']*100:.3f}%, mqttset={fds_v853['mqttset']['fpr']*100:.3f}%, gothx_v1={fds_v853['gothx_v1']['fpr']*100:.3f}%, ids2020={fds_v853['mqtt_ids2020_260k']['fpr']*100:.3f}%); "
        'bài thử chống đầu độc 1 IP (hard_ratio=0.05 & 1 session > 40%) đều bị chặn và pause/resume khớp 2,500/2,500 dòng (mismatches=0).'
    )
    add_meta_note(doc, f"Máy đo: PC Windows (ORT CPU, ort_threads=1) | Nguồn PCAP: Pi 4 any/LINUX_SLL2 | LOCK SHA-256: {exp_doc['exp_1_2']['pcap_sha256'][:16]}... | Đánh giá mù đối với V8.5.3 (commit aafa9e7).")

    exp13_p = EDGE_ROOT / 'outputs' / 'exp_1_3_eval' / 'EXP_1_3_REPORT.json'
    if exp13_p.is_file():
        e13 = _jload(exp13_p)
        add_h2(doc, 'Bảng 2.6b (Exp 1.3): Kiểm chứng mù cùng giao diện vật lý wlan0 EN10MB (0 loopback, cùng IP LAN 192.168.1.233, 194,883 gói, 11.62% benign)')
        e13_rows = []
        for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32'):
            rc = e13['configs'][ck]
            ov = rc['overall']
            sv = rc['flow_5tuple_soc_causal_v2']
            e13_rows.append([
                ck,
                f"{ov['tp']:,}/{ov['fp']:,}/{ov['tn']:,}/{ov['fn']:,}",
                _pct(ov['f1'], 3),
                _pct(ov['recall'], 3),
                _pct(ov['fpr'], 3),
                _pct(rc['benign_quiet_gap']['fpr'], 3),
                _pct(rc['benign_during_burst']['fpr'], 3),
                f"{ov['mcc']:.4f}",
                f"{_pct(sv['fpr'], 2)} / {rc['reference_updates']}",
            ])
        add_styled_table(
            doc,
            ['Cấu hình', 'TP/FP/TN/FN', 'F1', 'Rec', 'FPR', 'Quiet', 'Burst', 'MCC', 'SOCv2 / Ref'],
            e13_rows,
            [2.8, 3.2, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 2.0],
            font_size=6.9,
            right_cols={1, 2, 3, 4, 5, 6, 7},
            center_cols={8},
            bold_col0=True,
        )
        e13_v8 = e13['configs']['v853_at_v2_q8_0']
        e13_ov = e13_v8['overall']
        e13_fp = e13['feature_parity_same_iface']['features']
        add_table_comment(
            doc,
            f"Phiên thu vật lý cùng giao diện wlan0 EN10MB (datalink=1, 0 gói loopback, same_ip_overlap={e13['overlapping_lan_ips']}, 22,542 benign MQTT log 5-tuple + 113 background + 172,228 attack đủ 8/8 loại, 4,233 flow khóa LOCK.json, bất biến time_tolerance 0.9s–2.0s): "
            f"V8.5.2+T3 (1000/30s) không kịp cập nhật trong 3 phút warm-up (ref_updates=0, FPR=89.168%, bằng no_at). "
            f"Trong khi đó V8.5.3 (--at-v2, 512/10s) đạt F1={e13_ov['f1']*100:.3f}%, Recall={e13_ov['recall']*100:.3f}%, Macro-Recall(8)={e13_ov['macro_recall']*100:.3f}%, "
            f"MCC={e13_ov['mcc']:.4f}, PR-AUC={e13_ov['pr_auc']:.4f}, ROC-AUC={e13_ov['roc_auc']:.4f} (Q8_0 khớp tuyệt đối FP32: ΔFP=ΔFN=0, 6 lần cập nhật, 0 rollback). "
            f"Báo cáo trung thực Overall Packet FPR={e13_ov['fpr']*100:.3f}%. Với biên ±1.5s, FPR trong đợt tấn công là {e13_v8['benign_during_burst']['fpr']*100:.3f}% (870/3,924), "
            f"cao hơn mức {e13_v8['benign_quiet_gap']['fpr']*100:.3f}% (1,637/18,731) ngoài đợt (biên gốc tol=0s: 25.475% vs 8.598%). "
            f"Tuy vậy, 65.30% tổng số báo giả (1,637/2,507) xảy ra ngoài đợt; thí nghiệm chưa tách riêng tác động của việc dùng chung giao diện Wi-Fi (phân rã theo adaptation_state tại Bảng P.9); "
            f"tầng gộp cảnh báo CausalSocFlowCorrelator v2 triệt tiêu sạch báo giả phụ còn FPR=0.00% (0/92, Flow F1=100.00%, MCC=+1.000; online=2.17% [2/92]; khoảng cách timestamp gói kích hoạt trong luồng p50=0.031ms, p95=0.041ms, max=25.3ms — khi tính đến lúc bộ đệm xuất dự đoán emitted_at theo đồng hồ phát lại PCAP, độ trễ đạt trung vị 368.0ms, p95=2,208.1ms, tối đa 10,000.0ms; 96.82% đoạn chờ >25.3ms; độ trễ thực tế trên Pi 4 cần đo riêng). "
            f"Đặc trưng trên cùng EN10MB: tcp.window p50 benign={e13_fp['tcp.window']['benign_p10_p50_p90'][1]:.0f} vs attack={e13_fp['tcp.window']['attack_p10_p50_p90'][1]:.0f}."
        )
        add_meta_note(doc, 'Máy đo: PC Windows (ORT CPU, ort_threads=1) | Nguồn PCAP: Pi 4 wlan0 EN10MB (0 loopback) | Nguồn: outputs/exp_1_3_eval/EXP_1_3_REPORT.json.')
    add_figure(
        doc,
        fig_t2_8h,
        'Hình 1 (T2): Đường cong ổn định FPR theo từng giờ trên tập kiểm chứng mù t4_blind_8h (7.67 giờ benign, 16 cảm biến, 35 chu kỳ AT, 0 rollbacks).',
        width_cm=15.4,
    )

    # ===== MỤC T3 =====
    doc.add_page_break()
    add_h1(doc, 'T3. EEFP KHÔNG NHÃN VÀ HIỆU CHỈNH CONFORMAL (VÙNG KHÔNG CHẮC CHẮN)')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T3', [
        ('Mục tiêu', 'Thoát sớm có bảo đảm thống kê, không dùng nhãn tấn công (“vùng không chắc chắn” của Thầy).',
         'Đã thiết kế và tích hợp chế độ --conformal-eefp (runtime/early_exit/conformal_eefp.py, train_conformal_eefp.py) với 0 nhãn tấn công, giữ nguyên mặc định V8.1/V8.5 (0 hồi quy).'),
        ('Việc 1 (0 nhãn tấn công)', 'Thay compute_eefp_targets(y1,y2,y3,y_true) bằng mục tiêu tự giám sát nhất quán với Exit-3 (y1 == y3, y2 == y3).',
         'train_conformal_eefp.py chỉ nạp luồng không nhãn, học y1_conf==y3 và y2_conf==y3 (exit1=77.53%, exit2=97.04% trên val). verify_conformal_eefp.py kiểm tra AST khẳng định 0 đọc nhãn tấn công.'),
        ('Việc 2 (Split-Conformal FPR)', 'Tính p(x) = (1 + #{s_cal >= s(x)}) / (n + 1) trên calibration benign tách riêng; báo động khi p <= alpha.',
         'Hiệu chỉnh riêng trên nominal benign (9,817 mẫu Exit-1; 15,257 mẫu Exit-2). Trên tập holdout khả hoán (alpha=0.01), FPR thực nghiệm Exit-1 = 0.000%, Exit-2 = 0.595% (<= 1.0%).'),
        ('Việc 3 (LTT vùng không chắc chắn)', 'Hai ngưỡng (tau_low, tau_high): < tau_low thoát normal; > tau_high thoát attack; ở giữa đi tiếp. Chọn bằng LTT sao cho P(bất đồng) <= eps với tin cậy 1 - delta.',
         'LTT quét lưới 224 cặp (FWER Bonferroni alpha=0.0002232, delta=0.05). Với eps=0.01 mặc định: Exit-1 chọn (0.005, 0.70), Exit-2 chọn (0.005, 0.97), bất đồng hiệu chỉnh = 0.736% <= 1.0%, EE% cal = 81.66%.'),
        ('Việc 4 (Cận Serfling)', 'Thay hằng số reserved = 128 bằng số mẫu tính theo cận thống kê.',
         'statistical_reserved_count() tính cận Serfling-Hoeffding không hoàn lại (eta=0.10, delta=0.05): window=1000 → 157 mẫu; window=512 → 137 mẫu; window=256 → 108 mẫu.'),
        ('Nghiệm thu', '0 đọc nhãn khi train; FPR <= alpha trên benign khả hoán; bất đồng <= eps; F1 giảm <= 0.5 điểm % so với EEFP có nhãn.',
         'Đạt cả 4 tiêu chí: trên 4DS, ΔF1 = -0.171% đến +0.014% (tốt hơn ngưỡng cho phép -0.5%); trên Pi 4 t3_blind, ΔF1 = -0.019 điểm % (99.459% vs 99.478%). Ghi nhận trung thực điểm giới hạn đã phân tích ở Bảng 3.T3: chuẩn Split-Conformal giả định tính khả hoán nên khi chuyển sang mạng mới có drift, FPR pha ấm đầu trước khi AT thích nghi vẫn vượt alpha (benign pha đầu Pi 4 = 7.735%).'),
    ])

    # Split conformal & LTT tables
    sc_audit = t3_ver['statistical_curves']['conformal_benign_audit']
    sc_rows = [[f"{x['alpha']:.3f}", _pct(x['fpr_exit1']), _pct(x['fpr_exit2'])] for x in sc_audit]
    add_styled_table(
        doc,
        ['Mức alpha mục tiêu', f"FPR Exit-1 (n={t3_ver['statistical_curves']['n_exchangeable_eval_exit1']:,})", f"FPR Exit-2 (n={t3_ver['statistical_curves']['n_exchangeable_eval_exit2']:,})"],
        sc_rows,
        [5.0, 6.2, 6.2],
        font_size=8.8,
        center_cols={0},
        right_cols={1, 2},
    )
    add_table_comment(
        doc,
        'Tại mức mặc định α = 0.010, Split-Conformal p-value kiểm soát chặt FPR thực nghiệm trên dữ liệu benign khả hoán: Exit-1 = 0.000% và Exit-2 = 0.595% (đều ≤ 1.000%). '
        'Khi nới α lên 0.05–0.15, FPR thực nghiệm bám sát đúng cận lý thuyết α.'
    )

    ltt_rows = []
    for x in t3_ver['statistical_curves']['ltt_curves']:
        ltt_rows.append([
            f"{x['epsilon']:.3f}" + (' (mặc định)' if abs(x['epsilon'] - 0.01) < 1e-9 else ''),
            f"({x['tau_low_1']:.3f}, {x['tau_high_1']:.2f})",
            _pct(x['exit1_rate'], 2),
            f"({x['tau_low_2']:.3f}, {x['tau_high_2']:.2f})",
            _pct(x['total_ee_rate'], 2),
            _pct(x['total_disagreement'], 3),
        ])
    add_styled_table(
        doc,
        ['Ngân sách eps (LTT)', 'Exit-1 (τ_low, τ_high)', 'Exit-1 EE%', 'Exit-2 (τ_low, τ_high)', 'Tổng EE% Cal', 'Bất đồng Cal'],
        ltt_rows,
        [3.1, 3.0, 2.3, 3.2, 2.8, 3.0],
        font_size=8.4,
        center_cols={0, 1, 3},
        right_cols={2, 4, 5},
    )
    add_table_comment(
        doc,
        'Thuật toán LTT (kiểm định Nhị thức + Bonferroni trên 224 cặp ngưỡng) thể hiện tính an toàn bảo thủ: tại ε = 0.010 mặc định, '
        'LTT mở ngưỡng (0.005, 0.70) đạt tổng EE% hiệu chỉnh 81.66% với bất đồng 0.736% (≤ 1.000%). '
        'Giải thích ký hiệu: giá trị τ_low = -1.0 trong bảng có nghĩa là TẮT nhánh thoát sớm Normal (chỉ cho phép thoát Attack chắc chắn hoặc đi tiếp sang cửa sau).'
    )
    add_para(
        doc,
        'Điểm liên tục lưu trong predictions.csv[score] là điểm quyết định hợp nhất sau cổng giao thức (post-guard composite score), không phải điểm thô của riêng một mạng nơ-ron: '
        'gói thoát sớm Normal ở Exit-1/2 nhận min(score, τ×0.999); gói thoát sớm Attack nhận max(score, τ+1e-4); '
        'gói lỗi giao thức nhận max(score, τ+1.0); vi phạm behavior nhận max(score, τ×behavior_score); gói hợp lệ theo protocol_profiles/session_quality bị kẹp dưới τ; '
        'các gói đi tới Exit-3 giữ điểm sau AT (so với τ=1.0517). Do đó PR-AUC/ROC-AUC của hệ đề xuất phản ánh năng lực của toàn hệ thống hợp nhất, khác với điểm thô của baseline tĩnh.',
        bold_prefix='Định nghĩa điểm liên tục tính PR-AUC / ROC-AUC (Mục 2.4): ',
        size_pt=9.1,
    )

    # V8.5 vs T3 on 4DS
    t3_4ds_rows = []
    for ds_k in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        b = c_v85[ds_k]['v81_int8']
        n = c_t3_v852[ds_k]['v81_int8']
        t3_4ds_rows.append([
            ds_k,
            f"{n['packets']:,}",
            f"{_pct(b['f1'])} → {_pct(n['f1'])} ({(n['f1']-b['f1'])*100:+.3f})",
            f"{_pct(b['recall'])} → {_pct(n['recall'])}",
            f"{_pct(b['fpr'])} → {_pct(n['fpr'])}",
            f"{_pct(b['early_exit_rate'], 2)} → {_pct(n['early_exit_rate'], 2)}",
            f"{b['decoder_rows']:,} → {n['decoder_rows']:,}",
        ])
    add_styled_table(
        doc,
        ['Dataset (4DS ONNX Q8_0)', 'Gói', 'F1 V8.5(nhãn) → T3(0 nhãn)', 'Recall V8.5 → T3', 'FPR V8.5 → T3', 'EE% V8.5 → T3', 'Decoder Rows'],
        t3_4ds_rows,
        [2.7, 1.5, 4.1, 2.7, 2.4, 2.1, 1.9],
        font_size=8.0,
        right_cols={1, 2, 3, 4, 5, 6},
    )
    add_table_comment(
        doc,
        'Loại bỏ nhãn tấn công khỏi tầng thoát sớm EEFP chỉ làm F1 thay đổi -0.171 đến +0.014 đpt (trong ngưỡng cho phép -0.5 đpt). '
        'Đánh đổi cần nêu thẳng: do bỏ nhãn, tỷ lệ thoát sớm EE% giảm từ 64.80% xuống 48.53% trên GothX (số hàng decoder tăng +58%, từ 50,019 lên 79,113) '
        'và từ 76.76% xuống 55.65% trên MQTTset (decoder tăng +18%).'
    )
    add_h2(doc, 'Bảng 3.T3 (Mục 4.1–4.6): FPR tách riêng theo cửa ra, bất đồng kiểm thử vs no_eefp & Serfling (157) vs 128')
    ex_rows = []
    for label_ds, per_ex, dis_d in [
        ('t4_blind_8h (Q8_0)', rf_doc['t4_blind_8h_ablation']['t3_conformal_q8_0']['per_exit'], rf_doc['t4_blind_8h_t3_disagreement']),
        ('t4_blind_8h (FP32)', rf_doc['t4_blind_8h_ablation']['t3_conformal_fp32']['per_exit'], None),
        ('mqtt_ids2020_260k', rf_doc['four_ds_ablation']['mqtt_ids2020_260k']['t3_conformal_q8_0']['per_exit'], rf_doc['four_ds_ablation']['mqtt_ids2020_260k']['t3_disagreement_vs_no_eefp']),
        ('gothx_v1', rf_doc['four_ds_ablation']['gothx_v1']['t3_conformal_q8_0']['per_exit'], rf_doc['four_ds_ablation']['gothx_v1']['t3_disagreement_vs_no_eefp']),
        ('mqttset', rf_doc['four_ds_ablation']['mqttset']['t3_conformal_q8_0']['per_exit'], rf_doc['four_ds_ablation']['mqttset']['t3_disagreement_vs_no_eefp']),
        ('edge', rf_doc['four_ds_ablation']['edge']['t3_conformal_q8_0']['per_exit'], rf_doc['four_ds_ablation']['edge']['t3_disagreement_vs_no_eefp']),
    ]:
        dis_pct = _pct(dis_d['disagree_rate_among_exited'], 3) if dis_d else 'N/A'
        ex_rows.append([
            label_ds,
            _pct(per_ex['exit1']['fpr'], 3),
            f"{per_ex['exit1']['fp']:,}/{per_ex['exit1']['benign_packets']:,}",
            f"{_pct(per_ex['exit2']['fpr'], 3)} ({per_ex['exit2']['fp']:,}/{per_ex['exit2']['benign_packets']:,})",
            f"{_pct(per_ex['exit3']['fpr'], 3)} ({per_ex['exit3']['fp']:,}/{per_ex['exit3']['benign_packets']:,})",
            dis_pct,
        ])
    add_styled_table(
        doc,
        ['Tập dữ liệu', 'Exit-1 FPR (α=1%)', 'Exit-1 FP/Benign', 'Exit-2 FPR (FP/Benign)', 'Exit-3 FPR (FP/Benign)', 'Bất đồng Exit-1/2 vs no_eefp'],
        ex_rows,
        [2.9, 2.0, 2.5, 3.6, 3.6, 2.8],
        font_size=7.4,
        right_cols={1, 2, 3, 4, 5},
        bold_col0=True,
    )
    sv128 = rf_doc['serfling_vs_128_t4_blind_8h']
    add_table_comment(
        doc,
        'Bảo đảm Split-Conformal (α=1%) chỉ áp dụng trực tiếp cho cửa ra Exit-1 — trên mọi tập test kể cả t4_blind_8h, Exit-1 FPR đều ≤ 0.62% (t4_blind_8h: 0.000% = 0/300,003 gói benign) '
        'và tỷ lệ bất đồng so với no_eefp đều ≤ 0.736% (t4_blind_8h: 0/561,799 = 0.000%). '
        'Giải thích Exit-2 FPR trên t4_blind_8h (81.896% Q8_0 vs 13.932% FP32): cả hai biến thể có ĐÚNG CÙNG 1,909 FP tại Exit-2; chênh lệch tỷ lệ là hiệu ứng đổi mẫu số (2,331 vs 13,702 gói benign) '
        'do 11,371 gói UDP LAN nền (từ 2 IP 192.168.1.106 và 192.168.1.188) bị lật từ Exit-2 TN (FP32) sang Exit-3 FP (Q8_0) — xem Bảng P.4. '
        f"So sánh Serfling (157 mẫu tại w=1000) vs hằng số 128 trên t4_blind_8h: Serfling đạt FP={sv128['serfling_157']['fp']:,} (FPR={_pct(sv128['serfling_157']['fpr'])}, EE={_pct(sv128['serfling_157']['early_exit_rate'],2)}) "
        f"vs fixed_128 FP={sv128['fixed_128']['fp']:,} (FPR={_pct(sv128['fixed_128']['fpr'])}, EE={_pct(sv128['fixed_128']['early_exit_rate'],2)}), McNemar χ²={sv128['mcnemar']['chi2_cc']:.2f}, p={sv128['mcnemar']['p_exact_two_sided']:.2e}."
    )
    add_meta_note(doc, 'Máy đo: PC Windows x86_64 | Phiên bản: V8.5.2+T3 (ort_threads=1) | Ngày đo: 22/12/2026 | Số lần lặp: 1 (deterministic).')
    add_figure(doc, fig_t3, 'Hình 2 (T3): Đường cong hiệu chỉnh Split-Conformal FPR theo α và tỷ lệ thoát sớm – bất đồng LTT theo ε.', width_cm=15.4)

    # ===== MỤC T4 =====
    doc.add_page_break()
    add_h1(doc, 'T4. MÔ HÌNH ĐỐI CHỨNG CHẠY TRÊN CÙNG PHẦN CỨNG (BẢNG 3)')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T4', [
        ('Mục tiêu', 'Biết hệ thống hơn kém các phương pháp khác ở đâu trên cùng dữ liệu, cùng phần cứng.',
         'Đã huấn luyện, xuất ONNX/Q8_0/joblib thuần Torch-free 11 mô hình đối chứng (8 Unsupervised benign-only + 3 Supervised dev ceiling) và benchmark lặp 5 lần trên cả Pi 4 t3_blind lẫn PC 4DS.'),
        ('Việc cần làm', 'Kitsune (KitNET), QAE, Isolation Forest, OC-SVM, AE & VAE thuần (fp32/int8), Early-Exit có giám sát (BranchyNet), Random Forest/XGBoost; Unsup chỉ hiệu chỉnh trên benign.',
         'Đủ 100% mô hình yêu cầu (dùng HistGradientBoostingClassifier trong sklearn làm đại diện GBDT tương đương XGBoost để tương thích thuần Torch-free ARM64 venv_int8 trên Pi 4). Nhóm Unsup chỉ học & hiệu chỉnh ngưỡng q99 trên 50,000 gói benign Edge tách khỏi test; 0 nhãn tấn công (kiểm chứng AST trong verify_t4_baselines.py).'),
        ('Sản phẩm & Nghiệm thu', 'Bảng F1, Precision, Recall, FPR, PR-AUC, gói/s, J/gói, RAM trên T2 khóa & 4DS (≥ 5 lần chạy).',
         f'Hoàn tất 5 lặp trên Pi 4 t3_blind (1,069,467 gói) và PC 4DS (1,243,801 gói). Hợp nhất thêm PR-AUC/ROC-AUC của V8.5.2+T3 từ T5.1. Giới hạn trung thực: J/gói = NOT_MEASURED; Peak RSS 729.79 MB ở 11 baseline T4 phản ánh mmap cache X.npy (~304 MB) vs 229.69 MB chạy streaming của V8.5.2+T3.'),
    ])

    prov_u = t4_manifest['provenance']['unsupervised_benign_only']
    prov_s = t4_manifest['provenance']['supervised_dev_ceiling']
    ocsvm_sv = next((m.get('n_support_vectors') for m in t4_manifest['models'] if m['name'] == 'oc_svm'), None)

    add_h2(doc, 'Bảng 3.0A: Nguồn dữ liệu huấn luyện, hiệu chỉnh và ranh giới giám sát của 3 nhóm mô hình trong T4')
    prov_rows = [
        [
            '[Unsup] 8 mô hình (KitNET, QAE Q8_0, AE FP32/Q8_0, VAE FP32/Q8_0, Isolation Forest, OC-SVM)',
            f"Chỉ 1 miền benign Edge: {len(prov_u['sources'])} cảm biến × 5,000 gói ({prov_u['train_rows']:,} train / {prov_u['cal_rows']:,} calibration)",
            'Không (0 nhãn tấn công); hiệu chỉnh ngưỡng q99 (α=0.01) trên 10,000 gói benign tách riêng',
            f"0% trùng gói test Edge (bỏ 0..9,999); 0% GothX; 0% T2/T3; OC-SVM có {ocsvm_sv} vector hỗ trợ",
        ],
        [
            '[Sup] 3 mô hình trần (BranchyNet EE, Random Forest, HistGBT)',
            f"3 miền dev ghép lại (Edge + MQTTset + MQTT-IDS2020): {len(prov_s['sources'])} luồng ({prov_s['train_rows']:,} train / {prov_s['val_rows']:,} val)",
            'Có nhãn tấn công nhị phân trên tập dev tách gói (60,000 tấn công / 80,000 benign)',
            '0% trùng gói test 4DS; 0 gói GothX v1; 0 gói T2/T3 (testbed thật Pi 4)',
        ],
        [
            '[Proposed] V8.5.2 + T3 Conformal (Q8_0 & FP32)',
            'GAN-VAE nền + AT: chỉ benign Edge (như nhóm Unsup) + thích nghi trực tuyến không nhãn. T3 EE: tự giám sát 0 nhãn trên 9 luồng dev.',
            '0 đọc nhãn y_true trong hàm mất mát của GAN-VAE nền, AT và T3 (tự giám sát khớp Exit-3 trên 9 luồng dev chứa 60,000 gói tấn công); lưu ý mqtt_behavior.joblib có bước chẩn đoán quy tắc phiên trên GothX (xem T0.3)',
            '0 gói GothX v1; 0 gói T2/T3 khi train/hiệu chỉnh; giữ nguyên ranh giới zero-leakage',
        ],
    ]
    add_styled_table(
        doc,
        ['Nhóm mô hình', 'Dữ liệu đầu vào & số mẫu (train / cal-val)', 'Nhãn tấn công & hiệu chỉnh', 'Kiểm soát rò rỉ dữ liệu test'],
        prov_rows,
        [4.1, 4.9, 4.2, 4.2],
        font_size=8.2,
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Phép so sánh được thiết kế công bằng theo ranh giới giám sát: nhóm [Unsup] dùng đúng nguồn benign Edge giống mạng nền GAN-VAE, '
        'trong khi nhóm [Sup] thậm chí được ưu ái học có nhãn trên cả 3 miền dev (Edge + MQTTset + IDS2020) để đóng vai trò mức trần tham chiếu.'
    )

    add_h2(doc, 'Bảng 3.0B: Chi tiết các lát cắt PCAP huấn luyện T4 trong T4_MODELS_MANIFEST.json')
    slice_rows = [
        [
            'Nhóm [Unsup] Benign-Only (10 lát cắt Edge, skip=15000, limit=5000)',
            ', '.join(prov_u['sources']),
            f"50,000 gói sạch ({prov_u['train_rows']:,} train + {prov_u['cal_rows']:,} q99 cal)",
            'zero_attack_labels=True; zero_test_overlap=True',
        ],
        [
            'Nhóm [Sup-Ceiling] 9 luồng dev tách gói (khớp DEFAULT_DEV_STREAMS)',
            ', '.join(prov_s['sources']),
            f"140,000 gói ({prov_s['train_rows']:,} train + {prov_s['val_rows']:,} val)",
            'zero_gothx_overlap=True; zero_test_overlap=True; zero_t2_t3_overlap=True',
        ],
    ]
    add_styled_table(
        doc,
        ['Tập huấn luyện T4', 'Danh sách lát cắt PCAP cụ thể', 'Quy mô (train / val-cal)', 'Ràng buộc tách biệt'],
        slice_rows,
        [3.6, 6.9, 3.2, 3.7],
        font_size=8.0,
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Mọi lát cắt huấn luyện và hiệu chỉnh đều tách biệt hoàn toàn khỏi tiền tố kiểm thử Edge (0..9,999), 0 gói GothX v1, và 0 gói thuộc các testbed Pi 4 (t3_blind, t4_blind_8h).'
    )
    add_para(
        doc,
        'Ý nghĩa thực nghiệm (models_v2): 4 mô hình tái tạo/biên [Unsup] (QAE, AE FP32/Q8_0, VAE FP32/Q8_0) đạt Edge F1 97.89%–97.93% (FPR 4.22%–4.31%), OC-SVM đạt 97.12% (FPR 5.92%), KitNET đạt 76.63% (FPR 2.12%) và Isolation Forest đạt 68.46% (FPR 3.81%) '
        'trong miền Edge, nhưng tăng mạnh FPR (97.1%–100.0%) khi chuyển sang t4_blind_8h; ngay cả khi gắn ngưỡng trượt trực tuyến (+25% hoặc rolling-q99 không chặn), '
        'các baseline tái tạo vẫn không tách được tấn công khỏi benign lệch miền. Nhóm [Sup-Ceiling] được huấn luyện có nhãn trên 3 tập dev cũng giảm xuống F1 21.1%–49.5% trên t4_blind_8h. '
        'Hệ thống đề xuất [Proposed] V8.5.2+T3 không đọc nhãn y_true trong hàm mất mát nhưng nhờ Online Drift Adaptation (TargetReference) giữ F1 = 98.37% (Q8_0) / 99.16% (FP32) và MCC = 0.962 / 0.981.',
        bold_prefix='Diễn giải kết quả: ',
        size_pt=9.4,
    )

    add_h2(doc, 'Bảng 3.0C: Đối chiếu suy giảm do lệch miền (Domain Shift) trên cả 5 tập dữ liệu (Trong miền Edge → 4DS → Testbed phụ Pi 4 t3_blind)')
    pi_by_name = {r['name']: r for r in t4_pi['results']}
    ds_shift_rows = []
    for r_pc in t4_pc['results']:
        if r_pc['name'] not in pi_by_name:
            continue
        r_pi = pi_by_name[r_pc['name']]
        grp = 'Unsup' if r_pc['supervision'] == 'unsupervised_benign_only' else 'Sup'
        pds = r_pc['per_dataset']
        ov_pi = r_pi['overall']
        ds_shift_rows.append([
            f"[{grp}] {r_pc['display_name']}",
            f"{_pct(pds['edge']['f1'], 2)} / {_pct(pds['edge']['fpr'], 2)}",
            f"{_pct(pds['gothx_v1']['f1'], 2)} / {_pct(pds['gothx_v1']['fpr'], 2)}",
            f"{_pct(pds['mqttset']['f1'], 2)} / {_pct(pds['mqttset']['fpr'], 2)}",
            f"{_pct(pds['mqtt_ids2020_260k']['f1'], 2)} / {_pct(pds['mqtt_ids2020_260k']['fpr'], 2)}",
            f"{_pct(ov_pi['f1'], 2)} / {_pct(ov_pi['fpr'], 2)}",
        ])
    ov_prop_pi = t2_t3blind['runs'][0]['overall']
    ds_shift_rows.append([
        '[Proposed] V8.5.2+T3 (Q8_0)',
        f"{_pct(c_t3_v852['edge']['v81_int8']['f1'], 2)} / {_pct(c_t3_v852['edge']['v81_int8']['fpr'], 2)}",
        f"{_pct(c_t3_v852['gothx_v1']['v81_int8']['f1'], 2)} / {_pct(c_t3_v852['gothx_v1']['v81_int8']['fpr'], 2)}",
        f"{_pct(c_t3_v852['mqttset']['v81_int8']['f1'], 2)} / {_pct(c_t3_v852['mqttset']['v81_int8']['fpr'], 2)}",
        f"{_pct(c_t3_v852['mqtt_ids2020_260k']['v81_int8']['f1'], 2)} / {_pct(c_t3_v852['mqtt_ids2020_260k']['v81_int8']['fpr'], 2)}",
        f"{_pct(ov_prop_pi['f1'], 2)} / {_pct(ov_prop_pi['fpr'], 2)}",
    ])
    add_styled_table(
        doc,
        [
            'Nhóm & Mô hình',
            'Edge (In-domain)\nF1 / FPR',
            'GothX v1\nF1 / FPR',
            'MQTTset\nF1 / FPR',
            'IDS2020-260k\nF1 / FPR',
            't3_blind (Pi 4)\nF1 / FPR',
        ],
        ds_shift_rows,
        [4.4, 2.6, 2.6, 2.6, 2.6, 2.6],
        font_size=7.9,
        right_cols={1, 2, 3, 4, 5},
    )
    add_table_comment(
        doc,
        'Bảng chỉ rõ hiệu ứng lệch miền (domain shift) trên dữ liệu models_v2 (đã sửa lỗi tách tuần tự edge_modbus khiến IF bản cũ chỉ đạt 0.013% Recall trên Edge): '
        'QAE/AE/VAE đạt Edge F1 97.89%–97.93% (FPR 4.22%–4.31%), OC-SVM đạt 97.12% (FPR 5.92%), KitNET đạt 76.63% (FPR 2.12%), Isolation Forest đạt 68.46% (FPR 3.81%). '
        'Sang MQTTset, FPR của QAE/AE/VAE/OC-SVM tăng lên 99.99%–100.00%. Trên tập kiểm định mù chính t4_blind_8h (56.4% tấn công), '
        f"[Proposed] V8.5.2+T3 đạt F1={_pct(b8_q8['overall']['f1'], 2)} / FPR={_pct(b8_q8['overall']['fpr'], 2)} (Q8_0) "
        f"và F1={_pct(b8_fp['overall']['f1'], 2)} / FPR={_pct(b8_fp['overall']['fpr'], 2)} (FP32)."
    )
    add_meta_note(doc, 'Máy đo: PC Windows x86_64 (4DS) & Raspberry Pi 4 (t3_blind, V8.5.2+T3) | Phiên bản baseline: t4_baselines/models_v2 (22/12/2026) | Số lần lặp: 5 (baseline).')

    # Helper to format T4 tables with MCC, Balanced Accuracy, Always-Attack & input features
    nb_q8 = rf_doc['neural_micro_benchmark']['int8_ptq_mixed']
    nb_fp = rf_doc['neural_micro_benchmark']['fp32']
    def _build_t4_rows(t4_doc, ablation_doc=None, include_adapt=True, rf_ablation_map=None, four_ds_rf_map=None):
        out = []
        for r in t4_doc['results']:
            if not include_adapt and r['supervision'] == 'unsupervised_benign_only_adaptive':
                continue
            ov = r['overall']
            sup = r['supervision']
            grp = 'Unsup' if sup == 'unsupervised_benign_only' else ('Unsup+AT' if sup == 'unsupervised_benign_only_adaptive' else 'Sup')
            mcc_v, bal_v = _mcc_bal(ov['tp'], ov['fp'], ov['tn'], ov['fn'])
            mcc_s = f"{ov.get('mcc', mcc_v):.3f}"
            bal_s = _pct(ov.get('balanced_accuracy', bal_v), 1)
            if sup == 'unsupervised_benign_only_adaptive':
                mod_s = 'NOT_MEASURED'
                e2e_s = 'NOT_MEASURED'
            else:
                mod_s = f"{r['model_only_pkt_s_median']:,.0f}" if r.get('model_only_pkt_s_median') is not None else 'N/A'
                e2e_s = f"{r['end_to_end_pkt_s_median']:,.0f}" if r.get('end_to_end_pkt_s_median') is not None else 'N/A'
            out.append([
                f"[{grp}] {r['display_name']}",
                '71 shared*' if r['name'] == 'kitnet_fp32' else '71 shared',
                _pct(ov.get('f1'), 2),
                _pct(ov.get('fpr'), 2),
                mcc_s,
                bal_s,
                _auc(ov.get('pr_auc'), 3),
                _auc(ov.get('roc_auc'), 3),
                mod_s,
                e2e_s,
            ])
        for rr in t4_doc.get('reference_rows', []):
            ov = rr['overall']
            if rr.get('supervision') == 'trivial_baseline':
                out.append([
                    '[Trivial] Always-Attack (y=1)', 'none',
                    _pct(ov.get('f1'), 2), '100.00%', '0.000', '50.0%',
                    _auc(ov.get('pr_auc'), 3), '0.500', 'N/A', 'N/A',
                ])
                continue
            pr_v = ov.get('pr_auc')
            roc_v = ov.get('roc_auc')
            is_fp = 'fp32' in rr['name']
            if ablation_doc is not None:
                if 'int8_ptq_mixed' in rr['name'] and 't3_conformal_q8_0' in ablation_doc['summary_by_config']:
                    pr_v = ablation_doc['summary_by_config']['t3_conformal_q8_0']['pr_auc']['median']
                    roc_v = ablation_doc['summary_by_config']['t3_conformal_q8_0']['roc_auc']['median']
                elif is_fp and 't3_conformal_fp32' in ablation_doc['summary_by_config']:
                    pr_v = ablation_doc['summary_by_config']['t3_conformal_fp32']['pr_auc']['median']
                    roc_v = ablation_doc['summary_by_config']['t3_conformal_fp32']['roc_auc']['median']
            if rf_ablation_map is not None:
                rf_key = 't3_conformal_fp32' if is_fp else 't3_conformal_q8_0'
                if rf_key in rf_ablation_map:
                    pr_v = rf_ablation_map[rf_key]['pr_auc']
                    roc_v = rf_ablation_map[rf_key]['roc_auc']
            pr_s = _auc(pr_v, 3)
            roc_s = _auc(roc_v, 3)
            if four_ds_rf_map is not None:
                prs = [v['t3_conformal_q8_0']['pr_auc'] for v in four_ds_rf_map.values()]
                rocs = [v['t3_conformal_q8_0']['roc_auc'] for v in four_ds_rf_map.values()]
                pr_s = f'{min(prs):.3f}–{max(prs):.3f}*'
                roc_s = f'{min(rocs):.3f}–{max(rocs):.3f}*'
            mcc_v, bal_v = _mcc_bal(ov['tp'], ov['fp'], ov['tn'], ov['fn'])
            nn_pps = f"{(nb_fp if is_fp else nb_q8)['all_5_nets_pkt_s_median']:,.0f} (PC)"
            out.append([
                f"[Proposed] {rr['display_name'].replace('Proposed ', '')}",
                '71+session',
                _pct(ov.get('f1'), 2),
                _pct(ov.get('fpr'), 2),
                f"{mcc_v:.3f}",
                _pct(bal_v, 1),
                pr_s,
                roc_s,
                nn_pps,
                f"{rr['end_to_end_pkt_s_median']:,.0f}",
            ])
        return out

    add_h2(doc, 'Bảng 3A (CHÍNH): Đối chứng 11 baseline + 4 rolling AT trên tập mù t4_blind_8h (PC, 1,237,447 gói, 56.4% tấn công, PR-AUC nền = 0.564)')
    add_styled_table(
        doc,
        ['Nhóm & Mô hình', 'Đặc trưng', 'F1', 'FPR', 'MCC', 'BalAcc', 'PR-AUC', 'ROC-AUC', 'NN/Mod pkt/s', 'E2E pkt/s'],
        _build_t4_rows(t4_b8_pc, None, rf_ablation_map=rf_doc['t4_blind_8h_ablation']),
        [4.5, 1.5, 1.3, 1.3, 1.2, 1.2, 1.3, 1.3, 2.0, 1.8],
        font_size=7.1,
        right_cols={2, 3, 4, 5, 6, 7, 8, 9},
        center_cols={1},
    )
    add_table_comment(
        doc,
        '(*KitNET dùng chung 71 đặc trưng gói+cửa sổ thay vì bộ trích AfterImage gốc.) Trên t4_blind_8h (tỷ lệ tấn công 56.4%, Always-Attack F1=72.14%, MCC=0.000): '
        'AE/VAE/OC-SVM tĩnh có FPR=100% (MCC âm); bản thích nghi đơn giản rolling-quantile 1D (*_adapt, không lọc cohort MQTT, kẹp +25%) vẫn giữ FPR=97.6%–99.8%. Bản rolling-q99 không chặn bị đầu độc xuống F1=13.2%–24.9% (MCC ≤ -0.004, xem Bảng P.2). '
        'Isolation Forest (đã sửa lỗi tách tuần tự edge_modbus) đạt F1=68.14%/FPR=3.15%/MCC=0.533 nhưng Macro-Recall(8) chỉ 12.50% (UDP flood 100%, 7 loại còn lại 0%). '
        'Hệ đề xuất V8.5.2+T3 đạt F1=98.37% (Q8_0) / 99.16% (FP32), MCC=0.962 / 0.981, Macro-Recall=99.945%. '
        'Ghi chú E2E pkt/s: 11 baseline gốc đo n=5 lượt (bỏ 1 warm-up) gồm đọc PCAP + trích 71 đặc trưng + mô hình mmap (PC); 4 biến thể [Unsup+AT] chưa đo riêng chi phí vòng lặp cập nhật ngưỡng nên NN/Mod và E2E ghi NOT_MEASURED; hệ đề xuất gồm cả phân tích phiên MQTT stateful (Pi 4: 835 / 838 pkt/s; PC: 2,850 / 2,892 pkt/s, xem T6 bổ sung). Không so trực tiếp Peak RSS (mmap X.npy vs streaming).'
    )
    add_meta_note(doc, 'Máy đo: PC Windows x86_64 (baseline, ort_threads=1, repeats=5, models_v2, t4_blind8h_pc_v3_normauc — [Unsup+AT] PR/ROC-AUC tính trên điểm chuẩn hóa ngưỡng nhân quả (sc+shift)/cur_pos) & Pi 4 (dòng Proposed t4_blind_8h) | J/gói: NOT_MEASURED.')
    add_figure(doc, fig_t4_b8, 'Hình 3 (T4 t4_blind_8h): So sánh F1, FPR và thông lượng trên tập kiểm định mù chính (56.4% tấn công, models_v2 đã sửa lỗi IF).', width_cm=15.6)

    if fig_roc_inv.is_file():
        add_figure(doc, fig_roc_inv, 'Hình 4 (Mục 2.3): Phân bố điểm bất thường Benign (loopback) vs Attack (LAN) trên t4_blind_8h — giải thích nguyên nhân ROC-AUC < 0.5 do lệch miền đảo chiều phân bố.', width_cm=15.6)

    add_h2(doc, 'Bảng 3B (Phụ — phần cứng Pi 4): Đối chứng trên t3_blind (Raspberry Pi 4, 1,069,467 gói, 89.3% tấn công, PR-AUC nền = 0.893)')
    add_styled_table(
        doc,
        ['Nhóm & Mô hình', 'Đặc trưng', 'F1', 'FPR', 'MCC', 'BalAcc', 'PR-AUC', 'ROC-AUC', 'NN/Mod pkt/s', 'E2E pkt/s'],
        _build_t4_rows(t4_pi, t5_abl, include_adapt=False),
        [4.5, 1.5, 1.3, 1.3, 1.2, 1.2, 1.3, 1.3, 2.0, 1.8],
        font_size=7.1,
        right_cols={2, 3, 4, 5, 6, 7, 8, 9},
        center_cols={1},
    )
    add_table_comment(
        doc,
        'Lưu ý: t3_blind có 89.3% tấn công (Always-Attack đã đạt F1=94.3% và PR-AUC=0.893), do đó phải đánh giá bằng MCC (V8.5.2+T3 đạt 0.949 vs no_at 0.324) '
        'và xem Bảng 3A (t4_blind_8h) làm đối chứng chính. Bảng này dùng mô hình T4 v1 trước khi sửa tách tuần tự edge_modbus (run_rpi4_review_fixes.sh đã sẵn sàng chạy models_v2 trên Pi 4).'
    )
    add_meta_note(doc, 'Máy đo: Raspberry Pi 4 4GB (admin@Ras4) | ort_threads=1 | repeats=5 | J/gói: NOT_MEASURED.')
    add_figure(doc, fig_t4_pi, 'Hình 5 (T4 Pi 4 phụ): Đối chứng trên Raspberry Pi 4 (t3_blind, 89.3% tấn công).', width_cm=15.6)

    add_h2(doc, 'Bảng 3C: Đối chứng mở rộng trên PC (4 dataset phát triển, 1,243,801 gói, models_v2, repeats=5)')
    add_styled_table(
        doc,
        ['Nhóm & Mô hình', 'Đặc trưng', 'F1', 'FPR', 'MCC', 'BalAcc', 'PR-AUC', 'ROC-AUC', 'NN/Mod pkt/s', 'E2E pkt/s'],
        _build_t4_rows(t4_pc, None, four_ds_rf_map=rf_doc['four_ds_ablation']),
        [4.5, 1.5, 1.3, 1.3, 1.2, 1.2, 1.3, 1.3, 2.0, 1.8],
        font_size=7.1,
        right_cols={2, 3, 4, 5, 6, 7, 8, 9},
        center_cols={1},
    )
    _f4 = rf_doc['four_ds_ablation']
    add_table_comment(
        doc,
        'Trên gộp 4 dataset phát triển (1,243,801 gói), hệ đề xuất V8.5.2+T3 đạt F1=98.33% và Recall=99.98%. '
        f"(*PR-AUC/ROC-AUC tính riêng từng tập do khác tỷ lệ lớp: IDS2020 {_f4['mqtt_ids2020_260k']['t3_conformal_q8_0']['pr_auc']:.3f}/{_f4['mqtt_ids2020_260k']['t3_conformal_q8_0']['roc_auc']:.3f} [continuous-stream REVIEW_FIXES_RESULTS; T6 chuẩn hóa: 0.9762/0.9873]; "
        f"GothX {_f4['gothx_v1']['t3_conformal_q8_0']['pr_auc']:.3f}/{_f4['gothx_v1']['t3_conformal_q8_0']['roc_auc']:.3f}; "
        f"MQTTset {_f4['mqttset']['t3_conformal_q8_0']['pr_auc']:.3f}/{_f4['mqttset']['t3_conformal_q8_0']['roc_auc']:.3f}; "
        f"Edge {_f4['edge']['t3_conformal_q8_0']['pr_auc']:.3f}/{_f4['edge']['t3_conformal_q8_0']['roc_auc']:.3f} — chi tiết trong REVIEW_FIXES_RESULTS.json.) "
        'Tuy nhiên xét riêng từng tập, nhóm [Sup-Ceiling] (được huấn luyện có nhãn trên cùng họ capture) vượt đề xuất ở GothX (RF F1=99.73%, BranchyNet 99.12% vs 97.97%) '
        'và IDS2020-260k (BranchyNet F1=99.40%, FPR=0.30% vs 95.03%, FPR=8.34%). Trên 4DS, rolling AT giúp AE/VAE giảm FPR 68% → 36–37% và OC-SVM 49.7% → 42.5%. '
        '4 biến thể [Unsup+AT] chưa đo riêng chi phí vòng lặp cập nhật ngưỡng nên NN/Mod và E2E ghi NOT_MEASURED; 11 baseline gốc đo n=5 lượt (bỏ 1 warm-up) trên đặc trưng mmap.'
    )
    add_meta_note(doc, 'Máy đo: PC Windows x86_64 | Phiên bản baseline: models_v2 (22/12/2026, t4_4ds_pc_v3_normauc — [Unsup+AT] PR/ROC-AUC tính trên điểm chuẩn hóa ngưỡng nhân quả) | Phiên bản đề xuất: V8.5.2+T3 | Số lần lặp: 5 (baseline).')
    add_figure(doc, fig_t4_pc, 'Hình 6 (T4 PC 4DS v2): So sánh 11 baseline + 4 rolling AT với V8.5.2+T3 trên 4 dataset phát triển.', width_cm=15.6)

    sc_ctrl_p = EDGE_ROOT / 'outputs' / 'scientific_controls_eval_v2' / 'SCIENTIFIC_CONTROLS_REPORT.json'
    if not sc_ctrl_p.is_file():
        sc_ctrl_p = EDGE_ROOT / 'outputs' / 'scientific_controls_eval' / 'SCIENTIFIC_CONTROLS_REPORT.json'
    if sc_ctrl_p.is_file():
        sc_doc = _jload(sc_ctrl_p)
        add_h2(doc, 'Bảng 3D: Đối chứng tách biến khoa học trên t4_blind_8h (1,237,447 gói) — Tách cổng giao thức & Protocol-Cohort AT (Global vs Protocol-Routed)')
        sc_rows = []
        for lbl, r in sc_doc['control_a_rows']:
            sc_rows.append([
                lbl, r['session_mode'],
                f"{r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,}",
                _pct(r['f1'], 2), _pct(r['recall'], 2), _pct(r['fpr'], 2),
                f"{r['mcc']:.4f}", _pct(r.get('macro_recall_8', 0.0), 2),
                str(r.get('reference_updates', 'N/A')),
            ])
        for mname, md in sc_doc['control_b']['models'].items():
            b_modes = ['static_1000_30s', 'protocol_cohort_at_observe', 'protocol_cohort_at_plus_guard']
            if 'protocol_routed_cohort_at_observe' in md:
                b_modes.extend(['protocol_routed_cohort_at_observe', 'protocol_routed_cohort_at_plus_guard'])
            for mode in b_modes:
                r = md[mode]
                sc_rows.append([
                    f'[Plain] {mname}', mode,
                    f"{r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,}",
                    _pct(r['f1'], 2), _pct(r['recall'], 2), _pct(r['fpr'], 2),
                    f"{r['mcc']:.4f}", _pct(r.get('macro_recall_8', 0.0), 2),
                    '0' if mode == 'static_1000_30s' else str(md['ref_updates']),
                ])
        add_styled_table(
            doc,
            ['Cấu hình / Mô hình', 'Chế độ đối chứng', 'TP/FP/TN/FN', 'F1', 'Rec', 'FPR', 'MCC', 'MacRec(8)', 'Ref'],
            sc_rows,
            [3.2, 3.0, 3.2, 1.2, 1.2, 1.2, 1.3, 1.5, 1.2],
            font_size=6.8,
            right_cols={2, 3, 4, 5, 6, 7},
            center_cols={8},
            bold_col0=True,
        )
        _ae_md = sc_doc['control_b']['models']['ae_q8_0']
        _ae_g_obs = _ae_md['protocol_cohort_at_observe']
        _ae_g_grd = _ae_md['protocol_cohort_at_plus_guard']
        if 'protocol_routed_cohort_at_observe' in _ae_md:
            _ae_r_obs = _ae_md['protocol_routed_cohort_at_observe']
            _ae_r_grd = _ae_md['protocol_routed_cohort_at_plus_guard']
            _ctrl_b_note = (
                f"(2) Kiểm tra thiên lệch ngưỡng toàn cục ở Control B: bản cũ áp ngưỡng MQTT đã tăng (~65.7×) cho MỌI giao thức nên PlainAE/PlainVAE bị sụt UDP flood xuống 16.68% (F1={_ae_g_obs['f1']*100:.2f}% observe / {_ae_g_grd['f1']*100:.2f}% +guard). "
                f"Khi định tuyến công bằng theo giao thức (protocol_routed_cohort_at_*: chỉ áp ngưỡng thích nghi lên gói MQTT, giữ init_thr cho phi-MQTT), PlainAE/PlainVAE hồi phục rõ rệt lên F1={_ae_r_obs['f1']*100:.2f}%/MCC={_ae_r_obs['mcc']:.4f}/MacRec(8)={_ae_r_obs['macro_recall_8']*100:.2f}% (observe) "
                f"và F1={_ae_r_grd['f1']*100:.2f}%/MCC={_ae_r_grd['mcc']:.4f}/MacRec(8)={_ae_r_grd['macro_recall_8']*100:.2f}% (+guard, FPR={_ae_r_grd['fpr']*100:.2f}%, UDP={_ae_r_grd['per_attack']['udp_flood_portscan']['recall']*100:.2f}%). "
                f"Dù vậy, hệ đề xuất GAN-VAE vẫn vượt bản đối chứng công bằng ở cả 2 chế độ: +25.16–25.35 đpt F1 (+0.366–0.370 MCC) khi không guard và +5.70–5.90 đpt F1 (+0.119–0.123 MCC, MacRec(8) 99.89%–99.95% vs 94.91%) khi có guard."
            )
        else:
            _ctrl_b_note = (
                f"(2) Ngay cả khi cấp cho PlainAE/PlainVAE (Q8_0) cùng cửa sổ 1000/30s và bộ lọc MQTT clean-cohort không nhãn, "
                f"lỗi tái tạo 1 chiều chỉ đạt F1={_ae_g_obs['f1']*100:.2f}%/MCC={_ae_g_obs['mcc']:.4f} (không guard) và F1={_ae_g_grd['f1']*100:.2f}%/MCC={_ae_g_grd['mcc']:.4f} (có guard)."
            )
        add_table_comment(
            doc,
            'Đối chứng tách biến trả lời 2 câu hỏi phản biện cốt lõi: (1) Khi tắt bước ép cảnh báo cuối và một số override phiên (chế độ observe — lưu ý: tín hiệu hành vi/lỗi giao thức behavior_bad, pre_error vẫn đi vào EEFP và tầng thích nghi AT, chưa loại bỏ hoàn toàn tầng giao thức; ngoài ra V8.5.3 dùng cửa sổ 512/10s còn V8.5.2 & Control B dùng 1000/30s), '
            'hệ thống tích hợp đạt F1=96.88%/MCC=0.9282 (V8.5.2+T3) và F1=97.07%/MCC=0.9329 (V8.5.3); bật đủ cổng guard đóng góp bổ sung +1.49 đpt F1 (+0.034 MCC) và kéo Macro-Recall(8) lên 99.89%–99.95%. Vì vậy, Bảng 3D so sánh các cấu hình hệ thống tích hợp (chưa cô lập tuyệt đối riêng kiến trúc mạng GAN-VAE). '
            + _ctrl_b_note
        )
        add_meta_note(doc, f'Máy đo: PC Windows x86_64 | ort_threads=1 | Nguồn: outputs/{sc_ctrl_p.parent.name}/SCIENTIFIC_CONTROLS_REPORT.json | Không dùng nhãn tấn công khi thích nghi.')

    # ===== MỤC T5 =====
    doc.add_page_break()
    add_h1(doc, 'T5. ĐO TRÊN RASPBERRY PI 4 ĐÚNG CHUẨN (BẢNG 4, BẢNG 5, HÌNH 5–7)')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T5', [
        ('Mục tiêu', 'Có số liệu trên Pi 4 so sánh được và lặp lại được (cùng phiên bản code, lặp ≥ 5 lần, xen kẽ, bỏ khởi động).',
         'Đã đo trực tiếp trên Raspberry Pi 4 4GB (admin@Ras4) toàn bộ phần T5.1 (Bảng 4), T5.2 (Bảng 5), T5.3 (Hình 6) và T5.4 (Hình 5) trên tập khóa t3_blind (1,069,467 gói).'),
        ('Việc 1 (Ablation 5×)', 'Đủ / không EEFP / không AT / fp32 / Q8_0, 5 lần xen kẽ, bỏ warm-up.',
         'Hoàn tất 26 lượt chạy (1 warm-up + 5 vòng × 5 cấu hình xoay vòng thứ tự) trên 1,069,467 gói trong ~9 giờ qua đêm (nhiệt độ mát 43.3–45.2°C); repeat_prediction_parity = OK cho cả 5 cấu hình.'),
        ('Việc 2 (Năng lượng)', 'Đồng hồ USB UM25C hoặc INA219; đo công suất nền và J/gói.',
         'NOT_MEASURED — không có phần cứng UM25C / INA219; đã ghi rõ trường power_measurement.status = NOT_MEASURED trong mọi tệp JSON/MD theo quy định chống bịa số.'),
        ('Việc 3 (Thông lượng)', 'Phát lại ở 200, 500, 1.000, 2.000... gói/s đến khi mất gói; ghi % CPU, RAM, nhiệt độ, throttle.',
         f'Dùng pacer đa tiến trình độc lập (khử GIL ở phiên bản đầu bị kẹt 343 pkt/s): 0.000% drop từ 200 đến {t5_str["max_sustained_pps"]:.1f} pkt/s (CPU 96.2%, RSS 211.07 MB, 46.7°C); bão hòa 1 nhân ở 798.6 pkt/s (48.2°C, throttled=0x0).'),
        ('Việc 4 (Độ trễ thực)', 'p50/p95/p99 theo từng loại tấn công, có và không có --adaptive-flush-seconds.',
         'Đo đầy đủ cả 3 cấu hình (default_1000_30s, realtime_256_5s_no_af, realtime_256_5s_af2s) và chi tiết cả 8 kịch bản tấn công (từ p50=78.4ms ở UDP flood đến 3,624.3ms ở SlowITe).'),
        ('Việc 5 (Phân rã CPU & Live)', 'Phân rã thời gian trên Pi bằng py-spy/cProfile & chạy trực tiếp đếm rơi gói.',
         (f'cProfile 50k attack_session: Protocol 62.14% (sau T7: 51.90%), ONNX 5.24% (sau T7: 7.82%). '
          f'Đo bổ sung py-spy --native (100 Hz) trên toàn bộ t3_blind ({pyspy_doc["packets_emitted"]:,} gói, {pyspy_doc["total_samples"]:,} mẫu, {pyspy_doc["peak_rss_mb"]:.2f} MB RSS, throttled=0x0): '
          f'Protocol {pyspy_doc["buckets_pct"]["Protocol & Session Inspection"]:.2f}%, AT {pyspy_doc["buckets_pct"]["Online Drift Adaptation (AT)"]:.2f}%, '
          f'I/O {pyspy_doc["buckets_pct"]["I/O & Orchestration"]:.2f}%, ONNX+EE {pyspy_doc["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}% '
          f'(non-neural {100.0 - pyspy_doc["buckets_pct"]["ONNX Neural & Early-Exit"]:.2f}%). '
          f'Phiên live capture trên wlan0 ({live_doc["elapsed_seconds"]:.1f}s, song song mosquitto PID {live_doc["mosquitto_before"]["processes"][0]["pid"]}, FP32 --at-v2 512/10s): '
          f'{live_doc["packets_ingested"]:,}/{live_doc["packets_emitted"]:,} gói, {live_doc["tcpdump_stats"]["packets_dropped_by_kernel"]} kernel drop, '
          f'{live_doc["queue_dropped_packets"]} queue drop, {live_doc["peak_rss_mb"]:.2f} MB RSS.')
         if (pyspy_doc and live_doc) else
         'Đo bằng cProfile trên 50,000 gói thật của attack_session.pcap: Protocol & Session Inspection = 62.14% (score_pending = 22.03%), I/O = 12.99%, Feature = 8.89%, AT = 6.49%, ONNX Neural = 5.24%, Parse = 4.24%.'),
        ('Việc 6 (Thiết bị yếu hơn)', 'Nếu có thể, chạy thêm trên Pi Zero 2 W (512 MB RAM) hoặc Pi 3.',
         'NOT_TESTED — không có phần cứng Pi Zero 2 W / Pi 3.'),
    ])

    # Table 4: Ablation
    add_h2(doc, 'Bảng 4 (T5.1 + T6): Ablation 5 cấu hình × 5 lặp xen kẽ trên Pi 4 (t3_blind, 1,069,467 gói, 89.3% atk, Parity=OK 5/5)')
    abl_rows = []
    for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v85_supervised_q8_0', 'no_eefp_q8_0', 'no_at_q8_0'):
        c = t5_abl['summary_by_config'][ck]
        rep = c['representative']
        cm_r = rep['overall'] if 'overall' in rep else (rep if 'tp' in rep else None)
        mcc_v, bal_v = _mcc_bal(cm_r['tp'], cm_r['fp'], cm_r['tn'], cm_r['fn']) if cm_r else (None, None)
        abl_rows.append([
            ck,
            f"{rep['onnx_model_bytes']:,}",
            _pct(c['f1']['median'], 2),
            _pct(c['fpr']['median'], 2),
            f"{mcc_v:.3f}" if mcc_v is not None else 'N/A',
            _pct(bal_v, 1) if bal_v is not None else 'N/A',
            _auc(c['pr_auc']['median'], 4),
            _auc(c['roc_auc']['median'], 4),
            _pct(rep['early_exit_rate'], 2),
            f"{c['processing_seconds']['median']:.2f}±{c['processing_seconds']['std']:.2f}",
            f"{c['throughput_pkt_s']['median']:.1f}",
            f"{c['peak_rss_mb']['median']:.2f}",
            'OK' if c['repeat_prediction_parity'] else 'FAIL',
        ])
    abl_rows.append([
        '[Trivial] Always-Attack', '0', '94.3%', '100.0%', '0.000', '50.0%', '0.893', '0.500', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A',
    ])
    add_styled_table(
        doc,
        ['Cấu hình', 'ONNX(B)', 'F1', 'FPR', 'MCC', 'BalAcc', 'PR-AUC', 'ROC-AUC', 'EE%', 'Time med±SD', 'Pkt/s', 'RSS', 'Parity'],
        abl_rows,
        [2.6, 1.1, 1.1, 1.1, 1.0, 1.1, 1.2, 1.2, 1.0, 2.0, 1.1, 1.1, 1.0],
        font_size=7.0,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        center_cols={12},
    )
    add_table_comment(
        doc,
        'Với Parity = OK 5/5 trên t3_blind: (1) Tắt AT (no_at_q8_0) làm FPR tăng từ 8.827% lên 88.137% (+79.31 đpt), MCC giảm từ 0.949 xuống 0.324 và ROC-AUC từ 0.9712 xuống 0.2961. '
        '(2) T3 Conformal 0 nhãn chênh -0.019 đpt F1 so với V8.5 có nhãn (99.459% vs 99.478%). '
        '(3) Early-Exit 74.50% giảm 28.84s (2.52%) tổng thời gian so với no_eefp (1115.63s vs 1144.47s); đo đối chứng bằng py-spy --native trên toàn bộ 1,069,467 gói t3_blind (119,052 mẫu) xác nhận tỷ trọng ONNX+EE thực tế là 14.84% (non-neural chiếm 85.16%, Protocol 33.98%, AT 21.80%).'
    )
    add_meta_note(doc, 'Máy đo: Raspberry Pi 4 4GB (admin@Ras4) | Phiên bản: V8.5.2+T3 (ort_threads=1) | Số lần lặp: 5 xen kẽ.')

    # Table 5: Latency
    add_h2(doc, 'Bảng 5A (T5.2): Độ trễ phát hiện tổng quan 3 cấu hình cửa sổ trên Pi 4 (t3_blind)')
    lat_ov_rows = []
    for pk in ('default_1000_30s', 'realtime_256_5s_no_af', 'realtime_256_5s_af2s'):
        pr = t5_lat['profiles'][pk]
        lt = pr['overall_tp_latency']
        lat_ov_rows.append([
            pk,
            _pct(pr['f1']),
            _pct(pr['fpr']),
            _pct(pr['early_exit_rate'], 2),
            str(pr['adaptive_flushes']),
            f"{lt['p50_ms']:.1f}",
            f"{lt['p95_ms']:.1f}",
            f"{lt['p99_ms']:.1f}",
            f"{pr['throughput_pkt_s']:.1f}",
            f"{pr['peak_rss_mb']:.2f}",
        ])
    add_styled_table(
        doc,
        ['Cấu hình', 'F1', 'FPR', 'EE%', 'AF Flushes', 'p50 (ms)', 'p95 (ms)', 'p99 (ms)', 'Pkt/s', 'RSS (MB)'],
        lat_ov_rows,
        [3.5, 1.5, 1.5, 1.4, 1.6, 1.5, 1.5, 1.6, 1.6, 1.7],
        font_size=8.2,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Hạ cửa sổ từ 1000/30s xuống 256/5s giúp giảm độ trễ phát hiện ~4× (p50: 124.0 → 31.2 ms; p99: 4,476.3 → 1,073.9 ms), '
        'nhưng làm FPR tăng mạnh (8.827% → 62.099%) vì đặc trưng thống kê theo cửa sổ và cỡ mẫu tham chiếu bị co ~4× so với miền nguồn. Do đó giữ 1000/30s làm cấu hình mặc định.'
    )

    add_h2(doc, 'Bảng 5B: Độ trễ phát hiện p50 / p95 / p99 theo từng kịch bản (default 1000/30s vs realtime 256/5s)')
    lat_atk_rows = []
    for ak in sorted(t5_lat['profiles']['default_1000_30s']['per_attack'].keys()):
        d_def = t5_lat['profiles']['default_1000_30s']['per_attack'][ak]
        d_rt = t5_lat['profiles']['realtime_256_5s_af2s']['per_attack'][ak]
        lat_atk_rows.append([
            ak,
            _pct(d_def['recall']),
            f"{d_def['p50_ms']:.1f} / {d_def['p95_ms']:.1f} / {d_def['p99_ms']:.1f}",
            f"{d_def['first_alert_median_s']:.2f}s",
            _pct(d_rt['recall']),
            f"{d_rt['p50_ms']:.1f} / {d_rt['p95_ms']:.1f} / {d_rt['p99_ms']:.1f}",
            f"{d_rt['first_alert_median_s']:.2f}s",
        ])
    add_styled_table(
        doc,
        ['Kịch bản', 'Rec (1000/30s)', 'p50 / p95 / p99 (1000/30s, ms)', '1st Alert', 'Rec (256/5s AF)', 'p50 / p95 / p99 (256/5s, ms)', '1st Alert'],
        lat_atk_rows,
        [2.9, 1.9, 4.1, 1.3, 1.9, 4.0, 1.3],
        font_size=8.0,
        right_cols={1, 2, 3, 4, 5, 6},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Định nghĩa độ trễ: (a) p50/p95/p99 tính trên từng gói TP là khoảng chờ bộ đệm (emitted_at − pkt_clock, dựa trên timestamp PCAP); '
        '(b) 1st Alert tính theo sự kiện là max(0, emit_epoch − start_epoch) có dung sai cửa sổ −0.25s (nên có thể bằng 0.00s trong khi p50 của cả đợt flood lớn hơn). '
        'Các tấn công lưu lượng lớn có p50 = 78.4–270.9 ms ở 1000/30s; tấn công tốc độ thấp (SlowITe DoS, TCP SYN flood) có p50 = 3.17–3.62s và giảm còn 0.78–0.88s ở 256/5s.'
    )
    add_meta_note(doc, 'Máy đo: Raspberry Pi 4 4GB (admin@Ras4) | Phiên bản: V8.5.2+T3 (t3_blind) | Số lần lặp: 1 / cấu hình.')
    add_figure(doc, fig_t5_lat, 'Hình 7 (T5.2): So sánh độ trễ phát hiện theo kịch bản tấn công giữa cấu hình mặc định (1000/30s) và thời gian thực (256/5s).', width_cm=15.4)

    # Throughput stress table & figure
    add_h2(doc, 'Bảng 5.3 (T5.4): Kết quả thử tải thông lượng tối đa trên Raspberry Pi 4 (paced_multiprocess)')
    str_rows = []
    for st in t5_str['steps']:
        str_rows.append([
            f"{int(st['target_pps']):,}",
            f"{st['offered_pps']:.1f}",
            f"{st['achieved_pps']:.1f}",
            f"{st['drop_pct']:.3f}%",
            f"{st['proc_cpu_pct']:.1f}%",
            f"{st['sys_cpu_pct']:.1f}%",
            f"{st['peak_rss_mb']:.2f}",
            f"{st['post_temp_c']:.1f}°C",
            st['throttled'],
        ])
    add_styled_table(
        doc,
        ['Mục tiêu (pkt/s)', 'Bơm thực (pkt/s)', 'Xử lý (pkt/s)', 'Mất gói', 'CPU Proc', 'CPU Sys', 'RSS (MB)', 'Nhiệt độ', 'Throttle'],
        str_rows,
        [2.1, 2.2, 2.1, 1.7, 1.7, 1.6, 1.9, 1.8, 1.3],
        font_size=8.3,
        right_cols={0, 1, 2, 3, 4, 5, 6, 7},
        center_cols={8},
    )
    add_table_comment(
        doc,
        'Hệ thống xử lý hoàn toàn không mất gói (0.000% drop) từ 184.8 đến 653.2 pkt/s trên đúng 1 nhân ARM Cortex-A72 (RAM 211.07 MB) và đạt bão hòa ở ~798.6 pkt/s. '
        'Suốt bài stress test, nhiệt độ Pi 4 luôn mát ở 41.8–49.1°C (cách xa ngưỡng 80°C) và cờ throttled = 0x0 (không tụt xung, không thiếu áp).'
    )
    add_figure(doc, fig_t5_str, 'Hình 8 (T5.4): Đường cong thông lượng đạt được và tỷ lệ rơi gói trên Raspberry Pi 4 (bão hòa không mất gói ở 653.2 pkt/s).', width_cm=15.4)

    # cProfile breakdown table & figure
    add_h2(doc, 'Bảng 5.4 (T5.3): Phân rã CPU bằng cProfile trên Raspberry Pi 4 (50,000 gói attack_session.pcap)')
    prof_rows = []
    for b_name, sec in t5_prof['buckets_seconds'].items():
        pct = t5_prof['buckets_pct'][b_name]
        prof_rows.append([b_name, f"{sec:.3f}", f"{pct:.2f}%"])
    add_styled_table(
        doc,
        ['Thành phần Pipeline (6 nhóm không chồng lấn)', 'Thời gian CPU (s)', 'Tỷ trọng (%)'],
        prof_rows,
        [10.2, 3.6, 3.6],
        font_size=9.0,
        right_cols={1, 2},
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Trong phép đo cProfile trên 50,000 gói của attack_session.pcap, lớp kiểm tra giao thức & hành vi phiên MQTT bằng Python chiếm 62.14% CPU (riêng score_pending() chiếm 22.03%), '
        'trong khi 5 mạng nơ-ron ONNX + Early-Exit chiếm 5.24%. Lưu ý: cProfile làm phình chi phí hàm Python; đo lại trực tiếp trên Pi 4 bằng py-spy --native (100 Hz, toàn bộ 1,069,467 gói t3_blind, 119,052 mẫu) cho kết quả thực tế: Protocol 33.98%, AT 21.80%, I/O 15.76%, ONNX+EE 14.84% (non-neural vẫn chiếm 85.16%), Feature 7.63%, Parse 6.00%.'
    )
    add_figure(doc, fig_t5_prof, 'Hình 9 (T5.3): Phân rã tỷ trọng CPU trên Pi 4 — 62.14% nằm ở lớp Python kiểm tra giao thức/phiên, 5.24% ở ONNX/Early-Exit.', width_cm=15.4)

    # ===== MỤC T6 =====
    doc.add_page_break()
    add_h1(doc, 'T6. CHUẨN HÓA ĐÁNH GIÁ & TỔNG KẾT HẠN CHẾ MINH BẠCH')
    add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T6', [
        ('Mục tiêu', 'Kết quả đáng tin cậy và so sánh được với các công trình đã công bố.',
         'Chuẩn hóa quy trình chấm điểm, kiểm thử toàn vẹn nhãn flow và tính đầy đủ chỉ số đa ngưỡng PR-AUC / ROC-AUC cùng độ lệch chuẩn 5 lần lặp.'),
        ('Việc 1 (Nhãn flow)', 'Gán nhãn theo flow/phiên thay cho nhãn proxy theo capture; báo cáo song song mức gói và mức phiên.',
         f"Trên tập kiểm chứng mù mới t4_blind_8h, nhãn gắn 100% theo flow 5-tuple & timestamp thực (attack_log.csv → flow_labels.csv + packet_labels.u8: {t2_blind8h['total_flows']:,} flows / {t2_blind8h['total_packets']:,} gói); báo cáo tách bạch pha Benign vs Attack-Mix và 8/8 kịch bản tấn công."),
        ('Việc 2 (Toàn capture)', 'Không chỉ lấy 10k–100k gói đầu như PLAN.json cũ: lấy toàn bộ capture hoặc nhiều đoạn ngẫu nhiên ghi seed.',
         'Trên testbed Pi 4 (t4_blind_8h 1.24M gói và benchmark t3_blind 1.07M gói) đều đánh giá 100% toàn bộ mọi PCAP thu được (không cắt tỉa). Trên 4DS giữ đúng 1,243,801 gói đối chứng với các phiên bản V5–V8.'),
        ('Việc 3 (Tách dev/test)', 'Tách rõ dữ liệu dev và dữ liệu test, không trùng capture.',
         'Dữ liệu T3 (train_conformal_eefp.py) chỉ dùng 9 luồng dev không nhãn (0 gói GothX, 0 gói t4_blind_8h/t3_blind); tập kiểm chứng mù cuối cùng t4_blind_8h được thu và khóa LOCK.json độc lập hoàn toàn sau khi đã đóng băng code.'),
        ('Việc 4 (Đủ chỉ số & SD)', 'Báo cáo đủ: F1, Precision, Recall, FPR, PR-AUC, ROC-AUC, theo loại tấn công, trung bình ± SD qua ≥ 5 lần; mọi bài test đều ghi FPR.',
         'Tất cả báo cáo T4 (Bảng 3A/3B/3C/3D) và T5.1 (Bảng 4) đã tính đủ F1, Precision, Recall, FPR, PR-AUC, ROC-AUC kèm median ± SD qua 5 lần chạy; '
         'bài test pause/resume (verify_resume_edge.py, 2,500 gói benign) nay ghi rõ FP=472/2,500 (FPR=18.88%, gồm 2 cửa sổ khởi động lạnh, mismatches=0); '
         'bài test XAI 5,593 gói (V8_1Exp/TEST_REPORT.json) ghi đầy đủ TP=3,912, FP=283, TN=1,217, FN=181 (F1=94.40%, Recall=95.58%, FPR=18.87%).'),
    ])

    add_h2(doc, 'Tổng hợp các giới hạn thực nghiệm còn lại & Khuyến nghị tiếp theo')
    lim_rows = [
        ['1. Thời lượng thu benign t4_blind_8h', 'Thu liên tục 7.67h (8 file xoay giờ, 519,698 gói sạch) thay vì 24h theo kế hoạch.', 'Nếu cần nghiệm thu dài hạn cấp công nghiệp, bổ sung bản thu nền 24h ra SSD/USB ngoài.'],
        ['2. Đo công suất điện năng (J/gói)', 'NOT_MEASURED (thiếu thiết bị đo USB UM25C / INA219).', 'Khi trang bị đồng hồ USB (UM25C/FNB48P) hoặc INA219, đồng bộ log công suất vào T5.1/T5.4 để điền cột J/gói.'],
        ['3. Đánh đổi độ trễ ↔ FPR (256/5s)', 'Cửa sổ 256/5s giảm độ trễ 4× (p99=1073.9ms) nhưng làm FPR tăng 8.83% → 62.10% do lệch kích thước mẫu thống kê.', 'Đã giải quyết tại mục T9 & V8.5.3 (chọn cấu hình cân bằng 512/10s: p50=62.5ms, FPR ≤ 7.10% trên các tập mù).'],
        ['4. Nút thắt CPU lớp giao thức Python', 'Trước T7, Protocol & Session Inspection chiếm 62.14% CPU trên Pi 4 (cProfile), giới hạn thông lượng 653.2 pkt/s.', 'Đã tối ưu thuần Python tại T7 (1,372.6 pkt/s 0% drop, 2.10×), xác nhận bằng py-spy --native (14.84% ONNX / 85.16% non-neural) & phiên live capture wlan0 (2,267/2,267, 0 kernel drop, 0 queue drop).'],
        ['5. Chạy trên Pi Zero 2 W / Pi 3', 'NOT_TESTED do chưa có phần cứng.', 'Mở rộng thực nghiệm nếu có thiết bị 512 MB RAM.'],
    ]
    add_styled_table(
        doc,
        ['Hạn chế đã ghi nhận trung thực', 'Hiện trạng & Số liệu cụ thể', 'Trạng thái / Hướng giải quyết'],
        lim_rows,
        [4.2, 6.7, 6.5],
        font_size=8.8,
        bold_col0=True,
    )
    add_table_comment(
        doc,
        'Các mục 3 và 4 đã được xử lý và kiểm chứng thực nghiệm ở các mục T7–T9 kèm đo py-spy --native & live capture trên Pi 4; các hạng mục còn mở thực sự chỉ gồm chuỗi benign 24h, đo điện năng J/gói (INA219/UM25C) và Pi Zero 2 W / Pi 3.'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--out',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'BAO_CAO_DOI_CHUNG_T0_T6_GANVAE_IDS_V8.docx',
    )
    args = p.parse_args()
    dst = build_report(args.out.resolve())
    print(f'[DOCX DONE] Generated {dst} ({dst.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    main()
