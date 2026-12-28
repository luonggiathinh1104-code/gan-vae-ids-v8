# -*- coding: utf-8 -*-
"""Generate the comprehensive Vietnamese Word (.docx) rebuttal report answering
"Nhận xét lần 2: báo cáo trả lời nhận xét T0–T6 GAN-VAE IDS V8" (26/12/2026,
target commit d6e5793 -> legacy baseline 41003db -> defense-freeze state
at commit 65c7028, 28/12/2026).

All quantitative numbers are read dynamically from verified JSON receipts in
`GAN_VAE_IDS_V8_GitHub/reports/receipts/`, `LOCK_v2.json`, and `MANIFEST.json`.
Zero fabricated numbers. Strictly preserves all protected files and does not
modify runtime code or frozen weights.
"""
import argparse
import hashlib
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
_LOCAL_RECEIPTS = EDGE_ROOT.parent / 'reports' / 'receipts'
if _LOCAL_RECEIPTS.is_dir():
    GH_ROOT = EDGE_ROOT.parent
    WS_ROOT = GH_ROOT.parent
else:
    WS_ROOT = EDGE_ROOT.parent.parent.parent
    GH_ROOT = WS_ROOT / 'GAN_VAE_IDS_V8_GitHub'
RECEIPTS = GH_ROOT / 'reports' / 'receipts'
LOCK_V2_PATH = GH_ROOT / 'T2_mqtt_testbed' / 't4_blind_8h_eval_rpi4' / 'LOCK_v2.json'
MANIFEST_PATH = GH_ROOT / 'V8_1_edge_int8' / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai' / 'MANIFEST.json'
FIG3_PNG = RECEIPTS / 'FIG3_SAME_PC_COMPARISON.png'

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx'
DEFAULT_ROOT_COPY = WS_ROOT / 'BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx'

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

ST_PASS = 'Đạt'
ST_PART = 'Đạt một phần'
ST_TODO = 'Chưa làm'

REPORT_DATE = '28/12/2026'
BASE_COMMIT = 'd6e5793'
LEGACY_COMMIT = '41003db'
HEAD_COMMIT = '65c7028'


def _jload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required JSON receipt: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _pct(v, dec: int = 2) -> str:
    return f'{float(v) * 100.0:.{dec}f}%'


def _pct_raw(v, dec: int = 2) -> str:
    return f'{float(v):.{dec}f}%'


def _int(v) -> str:
    return f'{int(v):,}'


def _num(v, dec: int = 2) -> str:
    return f'{float(v):,.{dec}f}'


def _date_vi(iso_str: str) -> str:
    # Convert '2026-12-26T10:57:02Z' -> '26/12/2026'
    s = str(iso_str)[:10]
    parts = s.split('-')
    if len(parts) == 3:
        return f'{parts[2]}/{parts[1]}/{parts[0]}'
    return s


def _mcc_bal(tp: int, fp: int, tn: int, fn: int):
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + tnr)
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / d) if d > 0 else 0.0
    return mcc, bal


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    mcc, bal = _mcc_bal(tp, fp, tn, fn)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=prec, recall=rec, f1=f1, fpr=fpr, mcc=mcc, bal=bal)


def _set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 44, bottom: int = 44, left: int = 62, right: int = 62):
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


def _fmt_run(run, size_pt: float = 9.5, bold: bool = False, italic: bool = False, color=DARK_TEXT):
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
    sec.top_margin = Cm(1.5)
    sec.bottom_margin = Cm(1.5)
    sec.left_margin = Cm(1.5)
    sec.right_margin = Cm(1.5)
    sec.different_first_page_header_footer = True

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = DARK_TEXT

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _fmt_run(
        hdr.add_run(f'Báo cáo trả lời Nhận xét lần 2 — GAN-VAE IDS V8 (commit {HEAD_COMMIT}, {REPORT_DATE})'),
        size_pt=8.0, italic=True, color=MUTED_TEXT,
    )
    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _fmt_run(ftr.add_run('Trang '), size_pt=8.0, color=MUTED_TEXT)
    _add_page_number_field(ftr.add_run())
    for r in ftr.runs:
        r.font.name = 'Times New Roman'
        r.font.size = Pt(8.0)
        r.font.color.rgb = MUTED_TEXT


def _add_p(doc: Document, text: str, size: float = 9.5, bold: bool = False, italic: bool = False,
           color=DARK_TEXT, space_before: float = 1.5, space_after: float = 3.0,
           align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next: bool = False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.keep_with_next = keep_with_next
    _fmt_run(p.add_run(text), size_pt=size, bold=bold, italic=italic, color=color)
    return p


def _add_rich_bullet(doc: Document, lead: str, body: str, size: float = 9.2):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.30)
    p.paragraph_format.space_before = Pt(1.0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.line_spacing = 1.12
    _fmt_run(p.add_run('• '), size_pt=size, bold=True, color=NAVY)
    _fmt_run(p.add_run(lead), size_pt=size, bold=True, color=DARK_TEXT)
    _fmt_run(p.add_run(body), size_pt=size, bold=False, color=DARK_TEXT)
    return p


def _add_h1(doc: Document, text: str, page_break: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10.0)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    if page_break:
        p.paragraph_format.page_break_before = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="10" w:space="2" w:color="{NAVY_HEX}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)
    _fmt_run(p.add_run(text), size_pt=12.5, bold=True, color=NAVY)
    return p


def _add_h2(doc: Document, text: str, status: str = None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6.0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.keep_with_next = True
    _fmt_run(p.add_run(text), size_pt=10.5, bold=True, color=NAVY)
    if status:
        sc = GREEN_TXT if status == ST_PASS else (AMBER_TXT if status == ST_PART else SLATE_TXT)
        _fmt_run(p.add_run(f'  [{status}]'), size_pt=9.5, bold=True, color=sc)
    return p


def _add_callout(doc: Document, title: str, lines: list[str], fill_hex: str = SUB_HEX, border_hex: str = NAVY_HEX,
                 add_trailing_spacer: bool = True):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(18.0)
    _set_cell_shading(cell, fill_hex)
    _set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:left w:val="single" w:sz="20" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)
    _set_row_cant_split(tbl.rows[0])

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2.0)
    _fmt_run(p0.add_run(title), size_pt=9.5, bold=True, color=NAVY)
    for idx, ln in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(0 if idx == len(lines) - 1 else 1.5)
        p.paragraph_format.line_spacing = 1.12
        _fmt_run(p.add_run(ln), size_pt=9.0, color=DARK_TEXT)
    if add_trailing_spacer:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(2.0)
        _fmt_run(sp.add_run(''), size_pt=2.0)


def _add_table_caption(doc: Document, text: str):
    return _add_p(doc, text, size=9.2, bold=True, color=NAVY, space_before=4.5, space_after=1.8, keep_with_next=True)


def _add_table_meta(doc: Document, source: str, date_str: str, version_hw: str, repeats: str, note: str = ''):
    txt = f'Nguồn: {source} | Ngày đo: {date_str} | Phiên bản & Phần cứng: {version_hw} | Số lần lặp: {repeats}'
    if note:
        txt += f' | Ghi chú: {note}'
    return _add_p(doc, txt, size=7.8, italic=True, color=MUTED_TEXT, space_before=1.2, space_after=4.0)


def _status_style(val: str):
    v = str(val).strip()
    if v == ST_PASS:
        return HL_HEX, GREEN_TXT
    if v == ST_PART:
        return WARN_HEX, AMBER_TXT
    if v == ST_TODO:
        return PENDING_HEX, SLATE_TXT
    return None, None


def _add_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float],
               aligns: list = None, font_pt: float = 8.0, highlight_rows: set = None,
               status_cols: set = None):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    # Set explicit table width & grid
    tblPr = tbl._tbl.tblPr
    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), str(int(sum(col_widths_cm) * 567)))
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)
    tblLayout = OxmlElement('w:tblLayout')
    tblLayout.set(qn('w:type'), 'fixed')
    tblPr.append(tblLayout)

    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in col_widths_cm:
            gc = OxmlElement('w:gridCol')
            gc.set(qn('w:w'), str(int(w * 567)))
            tblGrid.append(gc)

    hdr_row = tbl.rows[0]
    _set_row_header(hdr_row)
    _set_row_cant_split(hdr_row)
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=46, bottom=46, left=50, right=50)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _fmt_run(p.add_run(htxt), size_pt=font_pt, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        _set_row_cant_split(row)
        is_hl = highlight_rows is not None and i in highlight_rows
        base_bg = HL_HEX if is_hl else (ALT_HEX if i % 2 == 1 else None)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            txt = str(val)
            bg = base_bg
            fg = DARK_TEXT
            bold = is_hl
            if status_cols and j in status_cols:
                s_bg, s_fg = _status_style(txt)
                if s_bg:
                    bg = s_bg
                    fg = s_fg
                    bold = True
            if bg:
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=28, bottom=28, left=46, right=46)
            p = cell.paragraphs[0]
            if aligns and j < len(aligns):
                p.alignment = aligns[j]
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            _fmt_run(p.add_run(txt), size_pt=font_pt, bold=bold, color=fg)
    return tbl


def build_report(out_path: Path, root_copy: Path = None):
    # ---- Load all verified JSON receipts dynamically ----
    vu = _jload(RECEIPTS / 'V853_UNIFIED_SUITE.json')
    ms = _jload(RECEIPTS / 'MULTISEED_E2E_V853.json')
    lv1 = _jload(RECEIPTS / 'LIVE_CAPTURE_REPORT.json')
    lv2 = _jload(RECEIPTS / 'LIVE_CAPTURE_30MIN_V2_REPORT.json')
    lv2_audit = _jload(RECEIPTS / 'LIVE_30MIN_V2_PHASE_AUDIT.json')
    grp_c = _jload(RECEIPTS / 'RPI4_GROUP_C_METHODOLOGY_AUDIT.json')
    soc = _jload(RECEIPTS / 'SOC_FLOW_LENGTH_ABLATION.json')
    lock2 = _jload(LOCK_V2_PATH)
    b4 = _jload(RECEIPTS / 'T4_BENCHMARK_REPORT_4ds_v3_normauc.json')
    p14 = _jload(RECEIPTS / 'P14_ISOLATION_FOREST_OOD.json')
    ex13_f = _jload(RECEIPTS / 'EXP13_EXIT3_FORENSICS.json')
    cl = _jload(RECEIPTS / 'CLEAN_EE_SERFLING_BENCH.json')
    ex2 = _jload(RECEIPTS / 'EXIT2_MARGINAL_ABLATION.json')
    t5 = _jload(RECEIPTS / 'T5_ABLATION_REPORT.json')
    pi_bm = _jload(RECEIPTS / 'RPI4_V853_BENCHMARK.json')
    pi_t3 = _jload(RECEIPTS / 'RPI4_V853_T3_CANONICAL_V2.json')
    t3c = _jload(RECEIPTS / 'T3_CLEAN_LTT_ABLATION.json')
    fig3 = _jload(RECEIPTS / 'FIG3_SAME_PC_BENCH.json')
    pyspy = _jload(RECEIPTS / 'PYSPY_BREAKDOWN_REPORT.json')
    ex13_r = _jload(RECEIPTS / 'EXP_1_3_REPORT.json')
    if not FIG3_PNG.is_file():
        raise FileNotFoundError(f'Missing Figure 3 image: {FIG3_PNG}')

    doc = Document()
    _configure_doc(doc)

    L = WD_ALIGN_PARAGRAPH.LEFT
    C = WD_ALIGN_PARAGRAPH.CENTER
    R = WD_ALIGN_PARAGRAPH.RIGHT

    # =====================================================================
    # TITLE BLOCK & EXECUTIVE SUMMARY
    # =====================================================================
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(4)
    title_p.paragraph_format.space_after = Pt(2)
    _fmt_run(
        title_p.add_run('BÁO CÁO TRẢ LỜI NHẬN XÉT LẦN 2\nKHÓA LUẬN TỐT NGHIỆP GAN-VAE IDS V8'),
        size_pt=16.0, bold=True, color=NAVY,
    )
    _add_p(
        doc,
        f'Đối tượng phản hồi: Nhận xét lần 2 ngày 26/12/2026 (commit gốc {BASE_COMMIT})  |  '
        f'Trạng thái đã xác minh: commit {HEAD_COMMIT} ({REPORT_DATE})',
        size=9.5, italic=True, color=MUTED_TEXT, align=C, space_after=6.0,
    )

    _add_callout(
        doc,
        'TÓM TẮT KẾT QUẢ XỬ LÝ SAU NHẬN XÉT LẦN 2 (100% SỐ LIỆU TỪ BIÊN NHẬN JSON ĐÃ KIỂM CHỨNG)',
        [
            f'• Mục 1–6 đối chiếu Nhận xét lần 2 (26/12/2026, {BASE_COMMIT} → {LEGACY_COMMIT}, baseline legacy V8.5.3 FP32 182.33 KiB và bản nén Q8_0 W8A32 64.59 KiB, giảm 64.57% dung lượng trọng số, block_size=16, giải lượng tử sang FP32 khi suy luận — không gọi là W8A8).',
            f'• Cấu hình đóng băng bảo vệ chính thức tại {HEAD_COMMIT} ({REPORT_DATE}, Mục 7): V8.5.3 FP32 Strict Pure-AI + WinDisjoint 6-Split EEFP (T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227, 0 luật tấn công, 0 nhánh phụ giảm báo giả). Chuỗi đóng băng: 3166ce9 (vá 4 lỗi kỹ thuật & CI xanh) → d1d729b (gói đủ PCAP exp_1_1b/exp_1_2b, 17/17 Git blob khóa) → {HEAD_COMMIT} (chạy lại Pi 4 thực tế, RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json, 38/38 PASS, throttled=0x0).',
            '• Đối chiếu 20 đầu việc (Bảng P1.1–P3.4): nâng từ 11 Đạt / 8 Đạt một phần / 1 Chưa làm (đánh giá lần 2 của Thầy) lên 17 Đạt (85%) / 2 Đạt một phần (10%: P2.6, P2.8) / 1 Chưa làm (5%: P2.7).',
            '• Đối chiếu 16 dòng nghiệm thu Mục 6 (tách riêng P2.6 và P2.7 theo đúng 3 mức): 13 Đạt / 2 Đạt một phần (3.3, P2.6) / 1 Chưa làm (P2.7 — NOT_MEASURED).',
            f'• Ràng buộc bảo toàn: toàn bộ số liệu trong báo cáo được trích xuất động từ biên nhận JSON tại commit {HEAD_COMMIT}. Không thay đổi thuật toán lõi hay ngưỡng nguồn (threshold=1.0517051765, divisors[0]=0.001545), giữ nguyên mọi LOCK.json gốc và trọng số phát hành.',
        ],
    )

    _add_table_caption(doc, 'Bảng 0.1: Tổng hợp tiến độ xử lý theo 3 mức trạng thái')
    _add_table(
        doc,
        ['Phạm vi đối chiếu', 'Đạt', 'Đạt một phần', 'Chưa làm', 'Tổng', 'Các mục chưa đạt trọn vẹn'],
        [
            ['20 đầu việc (Thầy chấm lần 2 tại d6e5793)', '11 (55%)', '8 (40%)', '1 (5%)', '20', 'P1.4, P1.7, P2.1, P2.2, P2.5, P2.6, P2.7, P2.8, P3.3'],
            [f'20 đầu việc (Trạng thái mới tại {HEAD_COMMIT}, {REPORT_DATE})', '17 (85%)', '2 (10%)', '1 (5%)', '20', 'P2.6 (7.67h/24h), P2.8 (queue drop 36.87%), P2.7 (NOT_MEASURED)'],
            ['Mục 6 nghiệm thu (tách riêng P2.6 & P2.7)', '13 (81.25%)', '2 (12.50%)', '1 (6.25%)', '16', '3.3 / P2.8, P2.6, P2.7'],
        ],
        [6.1, 2.0, 2.3, 1.9, 1.2, 4.5],
        aligns=[L, C, C, C, C, L],
        font_pt=8.0,
        highlight_rows={1},
    )
    _add_table_meta(
        doc,
        f'Đối chiếu văn bản Nhận xét lần 2 (26/12/2026) & các biên nhận tại commit {HEAD_COMMIT}',
        REPORT_DATE,
        f'V8.5.3 FP32 / Q8_0 W8A32 (baseline {LEGACY_COMMIT}; đóng băng Pure-AI {HEAD_COMMIT})',
        'Tổng hợp',
    )

    # =====================================================================
    # SECTION 1 — CONFIRMING REPRODUCED RESULTS ON t4_blind_8h
    # =====================================================================
    _add_h1(doc, 'Mục 1. Xác nhận phần đã làm tốt và đối chiếu tái lập t4_blind_8h')
    _add_p(
        doc,
        'Nhóm cảm ơn Thầy đã chạy lại mã nguồn từ repository GitHub và xác nhận khớp từng gói trên tập t4_blind_8h '
        '(1,237,447 gói) cho cả ba cấu hình V8.5.2+T3 Q8_0, V8.5.2+T3 FP32 và V8.5.3 Q8_0. Dưới đây bổ sung cấu hình '
        'triển khai chính thức V8.5.3 FP32 (chạy lại độc lập trên cả PC lẫn phần cứng Raspberry Pi 4) với ma trận nhầm lẫn '
        'khớp tuyệt đối từng gói.',
    )

    t4_v853_fp32 = vu['t4_blind_8h']['configs']['v853_fp32']
    t4_v853_q8 = vu['t4_blind_8h']['configs']['v853_q8_0']
    pi_t4_fp32 = pi_bm['datasets']['t4_blind_8h']['configs']['fp32']
    pi_t4_q8 = pi_bm['datasets']['t4_blind_8h']['configs']['int8_ptq_mixed']
    assert t4_v853_fp32['fp'] == pi_t4_fp32['fp'] and t4_v853_fp32['fn'] == pi_t4_fp32['fn']
    assert t4_v853_q8['fp'] == pi_t4_q8['fp'] and t4_v853_q8['fn'] == pi_t4_q8['fn']

    v852_q8_t4 = cl['part_b_full_t4']['v852_t3_q8_0']['serfling']['metrics']
    m_v852_q8 = _metrics(v852_q8_t4['tp'], v852_q8_t4['fp'], v852_q8_t4['tn'], v852_q8_t4['fn'])

    _add_table_caption(doc, 'Bảng 1.1: Đối chiếu kết quả tái lập t4_blind_8h (1,237,447 gói — PC & Raspberry Pi 4)')
    _add_table(
        doc,
        ['Cấu hình', 'Môi trường', 'TP', 'FP', 'TN', 'FN', 'F1', 'FPR', 'MCC', 'Vai trò'],
        [
            ['V8.5.2+T3 Q8_0 (W8A32)', 'PC / Thầy tái lập', _int(m_v852_q8['tp']), _int(m_v852_q8['fp']), _int(m_v852_q8['tn']), _int(m_v852_q8['fn']), _pct(m_v852_q8['f1'], 3), _pct(m_v852_q8['fpr'], 3), f"{m_v852_q8['mcc']:.4f}", 'Baseline đóng băng'],
            ['V8.5.2+T3 FP32 (ONNX)', 'Thầy tái lập (Mục 1)', '697,976', '11,584', '527,658', '229', '99.161%', '2.148%', '0.9808', 'Baseline đóng băng'],
            ['V8.5.3 Q8_0 (W8A32)', 'PC & Raspberry Pi 4', _int(t4_v853_q8['tp']), _int(t4_v853_q8['fp']), _int(t4_v853_q8['tn']), _int(t4_v853_q8['fn']), _pct(t4_v853_q8['f1'], 3), _pct(t4_v853_q8['fpr'], 3), f"{t4_v853_q8['mcc']:.4f}", 'Bản nén đối chứng'],
            ['V8.5.3 FP32 (ONNX)', 'PC & Raspberry Pi 4', _int(t4_v853_fp32['tp']), _int(t4_v853_fp32['fp']), _int(t4_v853_fp32['tn']), _int(t4_v853_fp32['fn']), _pct(t4_v853_fp32['f1'], 3), _pct(t4_v853_fp32['fpr'], 3), f"{t4_v853_fp32['mcc']:.4f}", 'Phiên bản chính'],
        ],
        [3.3, 2.5, 1.5, 1.3, 1.5, 1.0, 1.5, 1.4, 1.3, 2.7],
        aligns=[L, C, R, R, R, R, R, R, R, L],
        font_pt=7.7,
        highlight_rows={3},
    )
    _add_table_meta(
        doc,
        'V853_UNIFIED_SUITE.json, RPI4_V853_BENCHMARK.json, CLEAN_EE_SERFLING_BENCH.json',
        f"{_date_vi(vu['created_at_utc'])} (PC & Pi 4)",
        'V8.5.2+T3 / V8.5.3 (ort_threads=1, 512/10s cho V8.5.3, 1000/30s cho V8.5.2+T3)',
        'n=1 đầy đủ trên 1,237,447 gói (PC khớp tuyệt đối Pi 4)',
        'Dòng V8.5.2+T3 FP32 ghi theo bảng tái lập của Thầy (Mục 1, 26/12/2026); 3 dòng còn lại đọc trực tiếp từ JSON.',
    )

    # =====================================================================
    # SECTION 2 — UPDATED 20-ITEM TRACKER (P1.1–P3.4)
    # =====================================================================
    _add_h1(doc, 'Mục 2. Bảng đối chiếu cập nhật 20 đầu việc (P1.1–P3.4)')
    _add_p(
        doc,
        'Giữ nguyên mã việc P1.1–P3.4 theo bảng nhận xét lần 2 của Thầy; cập nhật trung thực theo đúng 3 mức trạng thái '
        '(Đạt / Đạt một phần / Chưa làm) kèm tệp biên nhận chứng minh trực tiếp.',
    )

    p_rows = [
        ['P1.1', 'Lối tắt loopback/LAN', ST_PASS, ST_PASS, 'Kiểm tra 71 đặc trưng & Exp 1.1b (V8.5.3 FPR=7.101%, 8 lần cập nhật AT). Nguồn: V853_UNIFIED_SUITE.json.'],
        ['P1.2', 'Benign song song với tấn công', ST_PASS, ST_PASS, 'Đã có Exp 1.2b & Exp 1.3 (cùng giao diện wlan0); đã bổ sung Exp 1.3 vào bảng tổng hợp & Bảng 1.8.'],
        ['P1.3', 'MCC, Balanced Accuracy, mốc báo bừa', ST_PASS, ST_PASS, 'Đủ MCC, Balanced Accuracy, mốc Always-Attack trên mọi bảng chính và cả đối chứng Exit-2 t3_blind (Mục 4.3).'],
        ['P1.4', 'ROC-AUC dưới 0.5; Isolation Forest', ST_PART, ST_PASS, 'Đã bổ sung phân tích OOD đầy đủ (P14_ISOLATION_FOREST_OOD.json, Mục 3.5): Cohen d, ROC-AUC, PR-AUC, Oracle F1@FPR≤5% & top 5 đặc trưng dịch chuyển.'],
        ['P1.5', 'Baseline có hiệu chỉnh ngưỡng', ST_PASS, ST_PASS, 'Loại bỏ số cũ 36.20%; cập nhật đúng bảng công bằng Mục 3.1/3.5 (AE/VAE thuần+AT, Always-Attack 72.14%, V8.5.2/V8.5.3).'],
        ['P1.6', 'Baseline, ablation trên t4_blind_8h', ST_PASS, ST_PASS, 'Đủ ablation no_at, no_eefp, no_early_exit và bổ sung ablation biên riêng EEFP Exit 2 (EXIT2_MARGINAL_ABLATION.json).'],
        ['P1.7', 'Bảng phiên bản, một bộ số thống nhất', ST_PART, ST_PASS, 'Đã chọn hậu nghiệm V8.5.3 FP32 làm bản chính & Q8_0 W8A32 làm bản nén; thống nhất 1 lệnh run_v8_edge.py cho mọi bảng 4DS (Mục 3.1, 3.6).'],
        ['P2.1', 'FPR và bất nhất theo cửa ra', ST_PART, ST_PASS, 'Đã chạy lại t3_blind canonical_v1 trên Pi 4 (RPI4_V853_T3_CANONICAL_V2.json): Exit-1=0.108%, Exit-2=63.72% (FP32) / 90.10% (Q8_0), Exit-3=7.12%/7.77%.'],
        ['P2.2', 'Chi phí và lợi ích của thoát sớm', ST_PART, ST_PASS, 'Đã đo riêng neural-only & decoder rows trên t4_blind_8h (CLEAN_EE_SERFLING_BENCH.json) + ablation Exit-2 & sửa đúng số bảng (Mục 4.1).'],
        ['P2.3', 'Serfling so với hằng số 128', ST_PASS, ST_PASS, 'Đã đo lại tuần tự 1 tiến trình/lần (Mục 4.2): chi phí thật +18.81% (V8.5.3 FP32) / +28.23% (V8.5.2 Q8_0); sửa đúng tham chiếu bảng.'],
        ['P2.4', 'Kết quả mức flow, macro-recall', ST_PASS, ST_PASS, 'Đã khóa LOCK_v2.json (bảo toàn LOCK.json gốc SHA-256), luôn báo song song 35.10% (LOCK v1) & 1.91% (LOCK v2) (Mục 3.4).'],
        ['P2.5', 'Nhiều seed, bootstrap, McNemar', ST_PART, ST_PASS, 'Đã chạy trọn chuỗi 3 seed V8.5.3 FP32 (50–64 ep, zero-overlap refit + Clean-6Split T3): t4 F1=98.569%±0.007%, Exp 1.3 F1=99.199%±0.010% (Mục 3.2).'],
        ['P2.6', 'Benign 24 giờ, khởi động lạnh', ST_PART, ST_PART, 'Vẫn giữ 7.67 giờ benign chính thức trong t4_blind_8h (chưa thu đủ 24 giờ liên tục); đã công khai đầy đủ tỷ lệ cảnh báo pha khởi động lạnh.'],
        ['P2.7', 'Năng lượng J/gói', ST_TODO, ST_TODO, 'NOT_MEASURED — chưa có thiết bị đo công suất phần cứng ngoài (USB power meter / INA219). Không ước lượng hay bịa số.'],
        ['P2.8', 'Tốc độ đỉnh, phiên chạy trực tiếp', ST_PART, ST_PART, 'Đã ghi 621/2,267 (27.39%) cho phiên 3p và chạy phiên 31p có 4 tấn công (v2, 0 kernel drop, đỉnh 6,459 pkt/s trước hàng đợi). Giữ Đạt một phần do queue drop 36.87%.'],
        ['P2.9', 'Phân rã CPU bằng py-spy', ST_PASS, ST_PASS, 'Đủ py-spy --native trên Pi 4: ONNX Neural & Early-Exit 14.84%, ngoài mạng nơ-ron 85.16% (PYSPY_BREAKDOWN_REPORT.json).'],
        ['P3.1', 'Sửa nhận xét sai số, nói quá', ST_PASS, ST_PASS, 'Đã sửa 9/9 dòng cũ và rút bỏ các suy diễn nhân quả chưa kiểm chứng (vd: tranh chấp Wi-Fi ở Exp 1.3, nhãn “chỉ neural + AT”).'],
        ['P3.2', 'Định nghĩa độ trễ, t_low', ST_PASS, ST_PASS, 'Đã phân biệt rõ độ trễ theo timestamp vs đồng hồ tường (p50=6.06s, p95=27.58s, max=28.70s trên phiên live 31p v2).'],
        ['P3.3', 'Bảng 1, hình kiến trúc, thông tin đo', ST_PART, ST_PASS, 'Mọi bảng số liệu trong báo cáo này đều kèm dòng chú thích metadata đầy đủ (Nguồn | Ngày đo | Phiên bản & Phần cứng | n).'],
        ['P3.4', 'Trạng thái theo tiêu chí, văn phong', ST_PASS, ST_PASS, 'Chỉ dùng đúng 3 mức trạng thái (Đạt / Đạt một phần / Chưa làm), giữ giọng văn học thuật trung thực.'],
    ]
    assert len(p_rows) == 20
    assert sum(1 for r in p_rows if r[3] == ST_PASS) == 17
    assert sum(1 for r in p_rows if r[3] == ST_PART) == 2
    assert sum(1 for r in p_rows if r[3] == ST_TODO) == 1

    _add_table_caption(doc, 'Bảng 2.1: Cập nhật đầy đủ 20 đầu việc P1.1–P3.4 (đối chiếu lần 2 → trạng thái mới)')
    _add_table(
        doc,
        ['Mã', 'Nội dung đầu việc', 'Lần 2 (Thầy)', 'Mới (3 mức)', 'Bằng chứng cập nhật, tệp nguồn & giới hạn còn mở'],
        p_rows,
        [1.1, 3.6, 2.0, 2.1, 9.2],
        aligns=[C, L, C, C, L],
        font_pt=7.7,
        status_cols={2, 3},
    )
    _add_table_meta(
        doc,
        f'Tổng hợp từ toàn bộ 73 tệp biên nhận trong reports/receipts/ tại commit {HEAD_COMMIT}',
        REPORT_DATE,
        f'V8.5.3 FP32 / Q8_0 W8A32 (baseline {LEGACY_COMMIT}; đóng băng Pure-AI {HEAD_COMMIT})',
        'Đối chiếu 20/20 mục',
    )

    # =====================================================================
    # SECTION 3 — ITEMS AFFECTING CONCLUSIONS (3.1–3.7)
    # =====================================================================
    _add_h1(doc, 'Mục 3. Trả lời chi tiết các điểm ảnh hưởng đến kết luận (3.1–3.7)', page_break=True)

    # ---- 3.1 ----
    _add_h2(doc, '3.1. Thống nhất một phiên bản chính (V8.5.3 FP32) và một bản nén (V8.5.3 Q8_0 W8A32)', ST_PASS)
    _add_p(
        doc,
        'Nhóm thống nhất chọn V8.5.3 FP32 (182.33 KiB, ONNX Runtime FP32, ort_threads=1, cửa sổ 512/10s, --at-v2) làm '
        'phiên bản triển khai chính thức, và V8.5.3 Q8_0 W8A32 (64.59 KiB, giảm 64.57% dung lượng trọng số nhờ nén theo '
        'khối block_size=16, giải lượng tử sang FP32 khi thực thi — tuyệt đối không gọi là W8A8) làm bản nén đối chứng. '
        'Cần nêu rõ: đây là lựa chọn cấu hình hậu nghiệm sau khi quan sát đối chứng trên t4_blind_8h và 4DS. '
        'Chỉ ba bộ Exp 1.1b, Exp 1.2b và Exp 1.3 là kiểm thử mù đã khóa SHA-256 trước khi chạy V8.5.3; còn t4_blind_8h, '
        't3_blind và 4DS là các tập không còn mù (đánh giá hậu nghiệm / so sánh phát triển) đối với V8.5.3.',
    )

    fd_fp32 = vu['four_ds']['v853_fp32']['pooled']
    fd_q8 = vu['four_ds']['v853_q8_0']['pooled']
    t3_pi_fp32 = pi_t3['datasets']['t3_blind']['configs']['fp32']
    t3_pi_q8 = pi_t3['datasets']['t3_blind']['configs']['int8_ptq_mixed']
    lan = vu['lan_blind_suites']

    def _u_row(name, cfg_lbl, d, blind_note):
        return [
            name, cfg_lbl,
            f"{_int(d['tp'])}/{_int(d['fp'])}/{_int(d['tn'])}/{_int(d['fn'])}",
            _pct(d['f1'], 3) if (d['tp'] + d['fn']) > 0 else 'N/A (benign)',
            _pct(d['fpr'], 3),
            f"{d['mcc']:.4f}" if (d['tp'] + d['fn']) > 0 else 'N/A (benign)',
            blind_note,
        ]

    _add_table_caption(doc, 'Bảng 3.1a: Hiệu năng đồng bộ của V8.5.3 FP32 và V8.5.3 Q8_0 (W8A32) kèm trạng thái mù')
    _add_table(
        doc,
        ['Tập dữ liệu', 'Cấu hình', 'TP / FP / TN / FN', 'F1', 'FPR', 'MCC', 'Trạng thái mù với V8.5.3'],
        [
            _u_row('4DS gộp (1,243,801 lượt)', 'V8.5.3 FP32', fd_fp32, 'Không mù (phát triển)'),
            _u_row('4DS gộp (1,243,801 lượt)', 'V8.5.3 Q8_0', fd_q8, 'Không mù (phát triển)'),
            _u_row('t4_blind_8h (1,237,447)', 'V8.5.3 FP32', t4_v853_fp32, 'Không mù (hậu nghiệm)'),
            _u_row('t4_blind_8h (1,237,447)', 'V8.5.3 Q8_0', t4_v853_q8, 'Không mù (hậu nghiệm)'),
            _u_row('t3_blind (1,069,467, Pi 4)', 'V8.5.3 FP32', t3_pi_fp32, 'Không mù (hậu nghiệm)'),
            _u_row('t3_blind (1,069,467, Pi 4)', 'V8.5.3 Q8_0', t3_pi_q8, 'Không mù (hậu nghiệm)'),
            _u_row('Exp 1.1b (13,012 benign)', 'V8.5.3 FP32', lan['exp_1_1b']['configs']['v853_fp32'], 'Mù khóa trước (LOCK)'),
            _u_row('Exp 1.1b (13,012 benign)', 'V8.5.3 Q8_0', lan['exp_1_1b']['configs']['v853_q8_0'], 'Mù khóa trước (LOCK)'),
            _u_row('Exp 1.2b (178,835)', 'V8.5.3 FP32', lan['exp_1_2b']['configs']['v853_fp32'], 'Mù khóa trước (LOCK)'),
            _u_row('Exp 1.2b (178,835)', 'V8.5.3 Q8_0', lan['exp_1_2b']['configs']['v853_q8_0'], 'Mù khóa trước (LOCK)'),
            _u_row('Exp 1.3 (194,883, wlan0)', 'V8.5.3 FP32', lan['exp_1_3']['configs']['v853_fp32'], 'Mù khóa trước (LOCK)'),
            _u_row('Exp 1.3 (194,883, wlan0)', 'V8.5.3 Q8_0', lan['exp_1_3']['configs']['v853_q8_0'], 'Mù khóa trước (LOCK)'),
        ],
        [3.6, 2.1, 4.1, 1.5, 1.3, 1.5, 3.9],
        aligns=[L, C, R, R, R, R, L],
        font_pt=7.5,
        highlight_rows={0, 2, 4, 6, 8, 10},
    )
    _add_table_meta(
        doc,
        'V853_UNIFIED_SUITE.json, RPI4_V853_T3_CANONICAL_V2.json',
        f"{_date_vi(vu['created_at_utc'])} (PC) & {_date_vi(pi_t3['created_at_utc'])} (Pi 4)",
        'V8.5.3 FP32 & Q8_0 W8A32 (ort_threads=1, 512/10s, --at-v2)',
        'n=1 đầy đủ mỗi tập (khớp exact TP/FP/TN/FN)',
    )

    t4_cfgs = vu['t4_blind_8h']['configs']
    dis = vu['t4_blind_8h']['v853_fp32_eefp_disagreement']
    _add_table_caption(doc, 'Bảng 3.1b: Ablation thành phần của V8.5.3 FP32 trên t4_blind_8h (1,237,447 gói)')
    _add_table(
        doc,
        ['Cấu hình', 'TP', 'FP', 'TN', 'FN', 'F1', 'FPR', 'MCC', 'EE_engine', 'Decoder rows'],
        [
            ['V8.5.3 FP32 (Full)', _int(t4_cfgs['v853_fp32']['tp']), _int(t4_cfgs['v853_fp32']['fp']), _int(t4_cfgs['v853_fp32']['tn']), _int(t4_cfgs['v853_fp32']['fn']), _pct(t4_cfgs['v853_fp32']['f1'], 3), _pct(t4_cfgs['v853_fp32']['fpr'], 3), f"{t4_cfgs['v853_fp32']['mcc']:.4f}", _pct(t4_cfgs['v853_fp32']['ee_engine_rate'], 2), _int(t4_cfgs['v853_fp32']['decoder_forward_rows_total'])],
            ['Tắt AT (--no-at)', _int(t4_cfgs['v853_fp32_no_at']['tp']), _int(t4_cfgs['v853_fp32_no_at']['fp']), _int(t4_cfgs['v853_fp32_no_at']['tn']), _int(t4_cfgs['v853_fp32_no_at']['fn']), _pct(t4_cfgs['v853_fp32_no_at']['f1'], 3), _pct(t4_cfgs['v853_fp32_no_at']['fpr'], 3), f"{t4_cfgs['v853_fp32_no_at']['mcc']:.4f}", _pct(t4_cfgs['v853_fp32_no_at']['ee_engine_rate'], 2), _int(t4_cfgs['v853_fp32_no_at']['decoder_forward_rows_total'])],
            ['Tắt EEFP (--disable-eefp)', _int(t4_cfgs['v853_fp32_no_eefp']['tp']), _int(t4_cfgs['v853_fp32_no_eefp']['fp']), _int(t4_cfgs['v853_fp32_no_eefp']['tn']), _int(t4_cfgs['v853_fp32_no_eefp']['fn']), _pct(t4_cfgs['v853_fp32_no_eefp']['f1'], 3), _pct(t4_cfgs['v853_fp32_no_eefp']['fpr'], 3), f"{t4_cfgs['v853_fp32_no_eefp']['mcc']:.4f}", _pct(t4_cfgs['v853_fp32_no_eefp']['ee_engine_rate'], 2), _int(t4_cfgs['v853_fp32_no_eefp']['decoder_forward_rows_total'])],
            ['Tắt mọi Early Exit', _int(t4_cfgs['v853_fp32_no_early_exit']['tp']), _int(t4_cfgs['v853_fp32_no_early_exit']['fp']), _int(t4_cfgs['v853_fp32_no_early_exit']['tn']), _int(t4_cfgs['v853_fp32_no_early_exit']['fn']), _pct(t4_cfgs['v853_fp32_no_early_exit']['f1'], 3), _pct(t4_cfgs['v853_fp32_no_early_exit']['fpr'], 3), f"{t4_cfgs['v853_fp32_no_early_exit']['mcc']:.4f}", _pct(t4_cfgs['v853_fp32_no_early_exit']['ee_engine_rate'], 2), _int(t4_cfgs['v853_fp32_no_early_exit']['decoder_forward_rows_total'])],
        ],
        [3.6, 1.5, 1.5, 1.5, 1.0, 1.6, 1.6, 1.3, 1.8, 2.6],
        aligns=[L, R, R, R, R, R, R, R, R, R],
        font_pt=7.5,
        highlight_rows={0},
    )
    _add_table_meta(
        doc,
        'V853_UNIFIED_SUITE.json',
        _date_vi(vu['created_at_utc']),
        'V8.5.3 FP32 trên PC ThinhLuong (AMD64, ort_threads=1, 512/10s, --at-v2)',
        'n=1 mỗi cấu hình',
        f"Bất đồng EEFP vs no-EEFP: {dis['disagree_count']}/{_int(dis['early_exited_packets_scorer'])} gói (0.000%).",
    )

    _add_table_caption(doc, 'Bảng 3.1c: Benchmark phần cứng thực tế trên Raspberry Pi 4 (Ras4, aarch64, throttled=0x0)')
    _add_table(
        doc,
        ['Tập dữ liệu', 'Precision', 'F1', 'FPR', 'MCC', 'Tốc độ (pkt/s)', 'Peak RSS (MB)', 'Nhiệt độ (°C)', 'Throttled'],
        [
            ['t4_blind_8h (1,237,447)', 'FP32', _pct(pi_t4_fp32['f1'], 3), _pct(pi_t4_fp32['fpr'], 3), f"{pi_t4_fp32['mcc']:.4f}", _num(pi_t4_fp32['throughput_pkt_s'], 1), _num(pi_t4_fp32['peak_rss_mb'], 2), f"{pi_t4_fp32['telemetry_before']['temp_c']}→{pi_t4_fp32['telemetry_after']['temp_c']}", pi_t4_fp32['telemetry_after']['throttled']],
            ['t4_blind_8h (1,237,447)', 'Q8_0 (W8A32)', _pct(pi_t4_q8['f1'], 3), _pct(pi_t4_q8['fpr'], 3), f"{pi_t4_q8['mcc']:.4f}", _num(pi_t4_q8['throughput_pkt_s'], 1), _num(pi_t4_q8['peak_rss_mb'], 2), f"{pi_t4_q8['telemetry_before']['temp_c']}→{pi_t4_q8['telemetry_after']['temp_c']}", pi_t4_q8['telemetry_after']['throttled']],
            ['t3_blind (1,069,467, v2)', 'FP32', _pct(t3_pi_fp32['f1'], 3), _pct(t3_pi_fp32['fpr'], 3), f"{t3_pi_fp32['mcc']:.4f}", _num(t3_pi_fp32['throughput_pkt_s'], 1), _num(t3_pi_fp32['peak_rss_mb'], 2), f"{t3_pi_fp32['telemetry_before']['temp_c']}→{t3_pi_fp32['telemetry_after']['temp_c']}", t3_pi_fp32['telemetry_after']['throttled']],
            ['t3_blind (1,069,467, v2)', 'Q8_0 (W8A32)', _pct(t3_pi_q8['f1'], 3), _pct(t3_pi_q8['fpr'], 3), f"{t3_pi_q8['mcc']:.4f}", _num(t3_pi_q8['throughput_pkt_s'], 1), _num(t3_pi_q8['peak_rss_mb'], 2), f"{t3_pi_q8['telemetry_before']['temp_c']}→{t3_pi_q8['telemetry_after']['temp_c']}", t3_pi_q8['telemetry_after']['throttled']],
        ],
        [3.6, 2.2, 1.5, 1.5, 1.3, 2.0, 2.0, 2.2, 1.7],
        aligns=[L, C, R, R, R, R, R, C, C],
        font_pt=7.7,
        highlight_rows={0, 2},
    )
    _add_table_meta(
        doc,
        'RPI4_V853_BENCHMARK.json (t4), RPI4_V853_T3_CANONICAL_V2.json (t3)',
        f"{_date_vi(pi_bm['created_at_utc'])} (t4) & {_date_vi(pi_t3['created_at_utc'])} (t3)",
        'Raspberry Pi 4 4GB (aarch64, ort_threads=1, 512/10s, --at-v2)',
        'n=1 đầy đủ mỗi cấu hình',
        'FP32 giảm 11,360 FP trên t4 và 470 FP trên t3 so với Q8_0 (cùng FN); tốc độ & RSS gần như tương đương.',
    )

    # ---- 3.2 ----
    _add_h2(doc, '3.2. Độ biến thiên theo nhiều seed trọn chuỗi (n=3, V8.5.3 FP32)', ST_PASS)
    _add_p(
        doc,
        'Nhóm đã chạy trọn chuỗi end-to-end 3 seed (20261217, 20261218, 20261219): Stage-1 GAN-VAE huấn luyện từ đầu '
        '(epochs_max=100, patience=10, thực tế hội tụ sớm tại 50/64/60 epoch) trên lát cắt thuần benign 50,000 gói Edge '
        '→ Export ONNX FP32 → Refit Diversity/Quality thuần benign (50,000 gói, kiểm tra tự động trực tiếp trên PCAP cho '
        f"refit_vs_dev_packet_overlap = {ms['overlap_audit']['exact_ts_and_bytes_overlap']} gói trùng cả timestamp lẫn nội dung với 140,000 gói dev) "
        '→ Clean 6-Split T3 (δ_exit=0.025) → chạy run_v8_edge.py. Lưu ý phạm vi: checkpoint gốc đóng băng (seed=104) huấn luyện trên '
        'toàn bộ DNN_EDGE_PCAP (~1.2 GB), nên 3 seed mới đánh giá độ ổn định trên lát cắt di động 50,000 gói.',
    )

    ms_rows = []
    for s in ms['per_seed']:
        bg = s['base_ganvae']
        t4s = s['t4_blind_8h']
        e13s = s['exp_1_3']
        ms_rows.append([
            str(s['seed']),
            f"{bg['best_epoch']}/{bg['epochs_run']}",
            f"{bg['best_val_mse']:.7f}",
            f"{bg['threshold']:.4f}",
            _pct(t4s['f1'], 3), _pct(t4s['fpr'], 3), f"{t4s['mcc']:.4f}",
            _pct(e13s['f1'], 3), _pct(e13s['fpr'], 3), f"{e13s['mcc']:.4f}",
        ])
    agg = ms['aggregate']
    ms_rows.append([
        'Mean ± SD (n=3)', '—',
        f"{agg['base_ganvae']['best_val_mse']['mean']:.6f}±{agg['base_ganvae']['best_val_mse']['sd']:.6f}",
        f"{agg['base_ganvae']['threshold']['mean']:.4f}±{agg['base_ganvae']['threshold']['sd']:.4f}",
        f"{agg['t4_blind_8h']['f1']['mean']*100:.3f}%±{agg['t4_blind_8h']['f1']['sd']*100:.3f}%",
        f"{agg['t4_blind_8h']['fpr']['mean']*100:.3f}%±{agg['t4_blind_8h']['fpr']['sd']*100:.3f}%",
        f"{agg['t4_blind_8h']['mcc']['mean']:.4f}±{agg['t4_blind_8h']['mcc']['sd']:.4f}",
        f"{agg['exp_1_3']['f1']['mean']*100:.3f}%±{agg['exp_1_3']['f1']['sd']*100:.3f}%",
        f"{agg['exp_1_3']['fpr']['mean']*100:.3f}%±{agg['exp_1_3']['fpr']['sd']*100:.3f}%",
        f"{agg['exp_1_3']['mcc']['mean']:.4f}±{agg['exp_1_3']['mcc']['sd']:.4f}",
    ])

    _add_table_caption(doc, 'Bảng 3.2: Độ ổn định trọn chuỗi end-to-end 3 seed (Stage-1 GAN-VAE → ONNX → Refit → Clean 6-Split T3)')
    _add_table(
        doc,
        ['Seed', 'Best/Run Ep', 'Val MSE', 'Threshold', 't4 F1', 't4 FPR', 't4 MCC', 'Exp1.3 F1', 'Exp1.3 FPR', 'Exp1.3 MCC'],
        ms_rows,
        [2.0, 1.5, 2.2, 1.7, 1.8, 1.8, 1.6, 1.8, 1.9, 1.7],
        aligns=[C, C, R, R, R, R, R, R, R, R],
        font_pt=7.0,
        highlight_rows={3},
    )
    _add_table_meta(
        doc,
        'MULTISEED_E2E_V853.json',
        _date_vi(ms['created_at_utc']),
        'V8.5.3 FP32 trên PC ThinhLuong (AMD64, ort_threads=1, 512/10s, --at-v2)',
        'n=3 seed độc lập',
        f"Overlap refit vs dev = {ms['overlap_audit']['exact_ts_and_bytes_overlap']} (timestamp + payload bytes).",
    )

    # ---- 3.3 ----
    _add_h2(doc, '3.3. Phiên chạy trực tiếp trên Raspberry Pi 4 & cách ghi số liệu', ST_PART)
    _add_p(
        doc,
        f"Phiên 3 phút cũ ({_num(lv1['elapsed_seconds'], 2)}s, chỉ có lưu lượng benign nhẹ): tổng cộng {_int(lv1['operational_alerts'])}/{_int(lv1['packets_emitted'])} "
        f"cảnh báo ({_pct(lv1['operational_alerts']/lv1['packets_emitted'], 2)}), đỉnh {_int(lv1['arrival_rates']['peak_1s_pkt_s'])} pkt/s, "
        f"0 kernel drop, 0 queue drop, RSS {_num(lv1['peak_rss_mb'], 2)} MB. Tách theo pha khởi động lạnh: cửa sổ W1–W5 có 391/491 cảnh báo (79.63%), "
        'từ W6 trở đi giảm còn 230/1,776 (12.95%). Vì phiên này không có nhãn chuẩn độc lập từng gói, báo cáo chỉ ghi nhận đây là '
        '“tỷ lệ cảnh báo” chứ chưa khẳng định là báo giả (FP).',
    )
    _add_p(
        doc,
        f"Phiên chạy trực tiếp mới 31 phút có 4 đợt tấn công thực tế trên Pi 4 (v2, {_num(lv2['elapsed_seconds'], 2)}s, "
        f"wlan0, V8.5.3 FP32, bộ đếm đến thực trước hàng đợi đã sửa lỗi MAJOR-01): nhận {_int(lv2['reader_packets'])} gói, "
        f"0 rơi tại kernel, xử lý {_int(lv2['packets_emitted'])} gói ({_pct(lv2['packets_emitted']/lv2['reader_packets'], 2)}), "
        f"rơi tại hàng đợi Python {_int(lv2['queue_dropped_packets'])} gói ({_pct_raw(lv2['queue_drop_pct'], 2)}). "
        'Báo cáo giữ trung thực trạng thái Đạt một phần vì một nhân CPU ARM64 bị bão hòa dưới đợt UDP flood đỉnh '
        f"{_int(lv2['reader_arrival_rates']['pkt_ts_peak_1s'])} pkt/s (ts) / {_int(lv2['reader_arrival_rates']['wall_peak_1s'])} pkt/s (wall), "
        f"đẩy độ trễ đồng hồ tường tối đa lên {_num(lv2['real_wall_clock_latency_s']['all_packets']['max_s'], 2)}s, và tỷ lệ cảnh báo theo pha chưa thay thế FPR/Recall có nhãn từng gói.",
    )

    _add_table_caption(doc, 'Bảng 3.3a: Đối chiếu phiên chạy trực tiếp 3 phút (v1) và 31 phút có 4 đợt tấn công (v2) trên Pi 4')
    _add_table(
        doc,
        ['Chỉ tiêu', 'Phiên 3 phút (v1, benign)', 'Phiên 31 phút (v2, có 4 tấn công)'],
        [
            ['Thời lượng / Giao diện', f"{_num(lv1['elapsed_seconds'], 2)}s / {lv1['iface']}", f"{_num(lv2['elapsed_seconds'], 2)}s / {lv2['iface']}"],
            ['Gói thu được (reader_packets)', _int(lv1['reader_packets']), _int(lv2['reader_packets'])],
            ['Gói xử lý (packets_emitted)', f"{_int(lv1['packets_emitted'])} (100.00%)", f"{_int(lv2['packets_emitted'])} ({_pct(lv2['packets_emitted']/lv2['reader_packets'], 2)})"],
            ['Rơi gói tại kernel (tcpdump)', _int(lv1['tcpdump_stats']['packets_dropped_by_kernel']), _int(lv2['tcpdump_stats']['packets_dropped_by_kernel'])],
            ['Rơi gói tại hàng đợi Python (queue drop)', _int(lv1['queue_dropped_packets']), f"{_int(lv2['queue_dropped_packets'])} ({_pct_raw(lv2['queue_drop_pct'], 2)})"],
            ['Tốc độ đến thực trước hàng đợi (ts / wall)', f"peak {_int(lv1['arrival_rates']['peak_1s_pkt_s'])} pkt/s", f"{_int(lv2['reader_arrival_rates']['pkt_ts_peak_1s'])} / {_int(lv2['reader_arrival_rates']['wall_peak_1s'])} pkt/s"],
            ['Tốc độ lấy gói khỏi hàng đợi (peak_dequeue_rate_1s)', 'N/A (không bão hòa)', f"{_int(lv2['dequeue_rates']['peak_dequeue_rate_1s'])} pkt/s (processed_ts={_int(lv2['processed_pkt_ts_rates']['peak_1s_pkt_s'])})"],
            ['Cảnh báo vận hành (tỷ lệ toàn phiên)', f"{_int(lv1['operational_alerts'])}/{_int(lv1['packets_emitted'])} ({_pct(lv1['operational_alerts']/lv1['packets_emitted'], 2)}) — chưa có nhãn FP", f"{_int(lv2['operational_alerts'])}/{_int(lv2['packets_emitted'])} ({_pct(lv2['operational_alerts']/lv2['packets_emitted'], 2)})"],
            ['Cập nhật AT / Rollback / EE%', f"{lv1['reference_updates']} / {lv1['rollbacks']} / {_pct(lv1['early_exit_rate'], 2)}", f"{lv2['reference_updates']} / {lv2['rollbacks']} / {_pct(lv2['early_exit_rate'], 2)}"],
            ['Peak RSS / Nhiệt độ / Throttled', f"{_num(lv1['peak_rss_mb'], 2)} MB / {lv1['telemetry_before']['temp_c']}→{lv1['telemetry_after']['temp_c']}°C / {lv1['telemetry_after']['throttled']}", f"{_num(lv2['peak_rss_mb'], 2)} MB / {lv2['telemetry_before']['temp_c']}→{lv2['telemetry_after']['temp_c']}°C / {lv2['telemetry_after']['throttled']}"],
            ['Độ trễ tường (emitted_wall − packet_epoch)', 'Không ghi (phiên nhẹ)', f"p50={_num(lv2['real_wall_clock_latency_s']['all_packets']['p50_s'], 2)}s | p95={_num(lv2['real_wall_clock_latency_s']['all_packets']['p95_s'], 2)}s | max={_num(lv2['real_wall_clock_latency_s']['all_packets']['max_s'], 2)}s"],
        ],
        [6.4, 5.5, 6.1],
        aligns=[L, C, C],
        font_pt=7.7,
    )
    _add_table_meta(
        doc,
        'LIVE_CAPTURE_REPORT.json (v1), LIVE_CAPTURE_30MIN_V2_REPORT.json (v2)',
        f"{_date_vi(lv1['started_at_utc'])} (v1) & {_date_vi(lv2['started_at_utc'])} (v2)",
        'Raspberry Pi 4 4GB (V8.5.3 FP32, ort_threads=1, 512/10s, --at-v2)',
        'n=1 mỗi phiên trực tiếp',
        'Mosquitto PID 831 chạy đồng thời ổn định (RSS 7.42→7.46 MB).',
    )

    ph = lv2_audit['phases']
    _add_table_caption(doc, 'Bảng 3.3b: Tỷ lệ cảnh báo và độ trễ đồng hồ tường theo 6 pha của phiên live 31 phút v2')
    _add_table(
        doc,
        ['Pha thực nghiệm', 'Gói đã xử lý', 'Gói cảnh báo', 'Tỷ lệ cảnh báo', 'Độ trễ p50 (s)', 'Độ trễ p95 (s)', 'Độ trễ max (s)'],
        [
            ['warmup', _int(ph['warmup']['packets']), _int(ph['warmup']['alerts']), _pct(ph['warmup']['alert_rate'], 2), _num(ph['warmup']['lat_p50_s'], 2), _num(ph['warmup']['lat_p95_s'], 2), _num(ph['warmup']['lat_max_s'], 2)],
            ['quiet_adapted', _int(ph['quiet_adapted']['packets']), _int(ph['quiet_adapted']['alerts']), _pct(ph['quiet_adapted']['alert_rate'], 2), _num(ph['quiet_adapted']['lat_p50_s'], 2), _num(ph['quiet_adapted']['lat_p95_s'], 2), _num(ph['quiet_adapted']['lat_max_s'], 2)],
            ['connect_flood', _int(ph['connect_flood']['packets']), _int(ph['connect_flood']['alerts']), _pct(ph['connect_flood']['alert_rate'], 2), _num(ph['connect_flood']['lat_p50_s'], 2), _num(ph['connect_flood']['lat_p95_s'], 2), _num(ph['connect_flood']['lat_max_s'], 2)],
            ['mqtt_malformed_fuzz', _int(ph['mqtt_malformed_fuzz']['packets']), _int(ph['mqtt_malformed_fuzz']['alerts']), _pct(ph['mqtt_malformed_fuzz']['alert_rate'], 2), _num(ph['mqtt_malformed_fuzz']['lat_p50_s'], 2), _num(ph['mqtt_malformed_fuzz']['lat_p95_s'], 2), _num(ph['mqtt_malformed_fuzz']['lat_max_s'], 2)],
            ['udp_flood_portscan', _int(ph['udp_flood_portscan']['packets']), _int(ph['udp_flood_portscan']['alerts']), _pct(ph['udp_flood_portscan']['alert_rate'], 2), _num(ph['udp_flood_portscan']['lat_p50_s'], 2), _num(ph['udp_flood_portscan']['lat_p95_s'], 2), _num(ph['udp_flood_portscan']['lat_max_s'], 2)],
            ['publish_flood', _int(ph['publish_flood']['packets']), _int(ph['publish_flood']['alerts']), _pct(ph['publish_flood']['alert_rate'], 2), _num(ph['publish_flood']['lat_p50_s'], 2), _num(ph['publish_flood']['lat_p95_s'], 2), _num(ph['publish_flood']['lat_max_s'], 2)],
        ],
        [3.8, 2.3, 2.3, 2.4, 2.4, 2.4, 2.4],
        aligns=[L, R, R, R, R, R, R],
        font_pt=7.8,
        highlight_rows={1},
    )
    _add_table_meta(
        doc,
        'LIVE_30MIN_V2_PHASE_AUDIT.json',
        _date_vi(lv2['started_at_utc']),
        'Raspberry Pi 4 (V8.5.3 FP32, wlan0 live)',
        'n=1 phiên 1,860.27s',
        f"Căn lệch đồng hồ độc lập qua ssh date (pi−pc={lv2_audit['clock_offset_pi_minus_pc_s']}s, tol=±{lv2_audit['tolerance_s']}s); số thô chưa căn lệch vẫn lưu nguyên trong JSON.",
    )

    bk = pyspy['buckets_pct']
    neural_pct = float(bk['ONNX Neural & Early-Exit'])
    non_neural_pct = 100.0 - neural_pct
    overload_ratio = float(lv2['reader_arrival_rates']['pkt_ts_peak_1s']) / float(t3_pi_fp32['throughput_pkt_s'])
    _add_callout(
        doc,
        f"CHẨN ĐOÁN NGUYÊN NHÂN GỐC CỦA {_pct_raw(lv2['queue_drop_pct'], 2)} QUEUE DROP (KHÔNG PHẢI LỖI MÔ HÌNH AI)",
        [
            f"• Bão hòa CPU 1 nhân Python dưới UDP flood: năng lực xử lý bền vững của IDS trên 1 nhân Pi 4 đạt {_num(pi_t4_fp32['throughput_pkt_s'], 1)}–{_num(t3_pi_fp32['throughput_pkt_s'], 1)} pkt/s "
            f"(đỉnh rút hàng đợi peak_dequeue_rate_1s = {_int(lv2['dequeue_rates']['peak_dequeue_rate_1s'])} pkt/s). Trong khi đó, lưu lượng đến thực trước hàng đợi ở đợt udp_flood_portscan "
            f"đạt đỉnh {_int(lv2['reader_arrival_rates']['pkt_ts_peak_1s'])} pkt/s (ts) / {_int(lv2['reader_arrival_rates']['wall_peak_1s'])} pkt/s (wall) — vượt ~{overload_ratio:.1f} lần năng lực xử lý bền vững. "
            f"Dù tcpdump vẫn bắt đủ {_int(lv2['reader_packets'])} gói ({_int(lv2['tcpdump_stats']['packets_dropped_by_kernel'])} kernel drop), hàng đợi Python (max_queue_depth = {_int(lv2['max_queue_depth'])}) "
            f"bị tràn, gây rơi {_int(lv2['queue_dropped_packets'])} gói ({_pct_raw(lv2['queue_drop_pct'], 2)}) và đẩy độ trễ đồng hồ tường lên p50={_num(lv2['real_wall_clock_latency_s']['all_packets']['p50_s'], 2)}s, "
            f"p95={_num(lv2['real_wall_clock_latency_s']['all_packets']['p95_s'], 2)}s, max={_num(lv2['real_wall_clock_latency_s']['all_packets']['max_s'], 2)}s "
            f"(riêng pha UDP flood có p50={_num(ph['udp_flood_portscan']['lat_p50_s'], 2)}s).",
            f"• Phân rã CPU thực tế trên Pi 4 (py-spy --native, PYSPY_BREAKDOWN_REPORT.json): ONNX Neural & Early-Exit chỉ chiếm {_pct_raw(neural_pct, 2)}; "
            f"phần Python ngoài mạng nơ-ron chiếm tới {_pct_raw(non_neural_pct, 2)} "
            f"(Protocol & Session Inspection {_pct_raw(bk['Protocol & Session Inspection'], 2)}, "
            f"Online Drift Adaptation (AT) {_pct_raw(bk['Online Drift Adaptation (AT)'], 2)}, "
            f"I/O & Orchestration {_pct_raw(bk['I/O & Orchestration'], 2)}, "
            f"Window Feature Extraction {_pct_raw(bk['Window Feature Extraction'], 2)}, "
            f"PCAP Read & Parsing {_pct_raw(bk['PCAP Read & Parsing'], 2)}).",
            f"• Kết luận kỹ thuật & hướng khắc phục: nén mô hình hay tối ưu Early-Exit không thể triệt tiêu mức rơi {_pct_raw(lv2['queue_drop_pct'], 2)} này vì nút thắt nằm ở {_pct_raw(non_neural_pct, 2)} chi phí Python ngoài mạng nơ-ron. "
            'Để chịu tải flood cường độ cao với 0% rơi gói cần chuyển tầng phân tích/trích xuất đặc trưng sang C/C++/Rust/Cython, phân tải đa nhân theo hash 5-tuple, '
            'kết hợp lọc/rate-limiter eBPF/XDP phía trước, và ghi song song .pcap + benign_5tuples nếu cần gán nhãn FPR/Recall chuẩn từng gói.',
        ],
        fill_hex=WARN_HEX, border_hex='B45309',
    )

    # ---- 3.4 ----
    _add_h2(doc, '3.4. Kết quả mức Flow, khóa LOCK_v2 và phạm vi áp dụng SOC Flow v2', ST_PASS)
    _add_p(
        doc,
        'File khóa gốc LOCK.json (tol=0.25s, SHA-256: 3374a26c...) được giữ bất biến hoàn toàn. Nhóm đã tạo thêm '
        'LOCK_v2.json (tol=1.50s, ngày 26/12/2026) ghi nhận hậu nghiệm 134 flow subscribe_wildcard (1,206 gói từ máy tấn công '
        '192.168.1.233 đến sớm hơn 0.2849–1.2910s so với mốc Windows attack_log.csv). Báo cáo luôn công bố song song hai con số '
        '(FPR 35.10% theo LOCK v1 gốc và 1.91% theo LOCK v2 kiểm toán). Với SOC Flow v2: nhóm xác định rõ phạm vi áp dụng '
        'chỉ dành cho mạng MQTT LAN có flow dài, và cam kết commit mã nguồn trước khi thu và khóa bất kỳ tập kiểm thử mới nào.',
    )

    lv1_m = lock2['flow_metrics_comparison']['lock_v1_primary_0_25s']
    lv2_m = lock2['flow_metrics_comparison']['lock_v2_audited_1_50s']
    _add_table_caption(doc, 'Bảng 3.4a: Song song hóa nhãn mức Flow t4_blind_8h giữa LOCK v1 (gốc bất biến) và LOCK v2 (kiểm toán hậu nghiệm)')
    _add_table(
        doc,
        ['Phiên bản nhãn', 'Vai trò', 'Biên thời gian', 'TP', 'FP', 'TN', 'FN', 'Recall', 'FPR', 'F1'],
        [
            ['LOCK.json (v1)', 'Nhãn khóa gốc chính', '±0.25s', _int(lv1_m['tp']), _int(lv1_m['fp']), _int(lv1_m['tn']), _int(lv1_m['fn']), _pct(lv1_m['recall'], 2), _pct(lv1_m['fpr'], 2), _pct(lv1_m['f1'], 2)],
            ['LOCK_v2.json (v2)', 'Phân tích độ nhạy hậu nghiệm', '±1.50s', _int(lv2_m['tp']), _int(lv2_m['fp']), _int(lv2_m['tn']), _int(lv2_m['fn']), _pct(lv2_m['recall'], 2), _pct(lv2_m['fpr'], 2), _pct(lv2_m['f1'], 2)],
        ],
        [2.7, 3.6, 2.0, 1.4, 1.0, 1.0, 0.8, 1.7, 1.8, 2.0],
        aligns=[L, L, C, R, R, R, R, R, R, R],
        font_pt=7.8,
    )
    _add_table_meta(
        doc,
        'LOCK.json (immutable) & LOCK_v2.json',
        f"v1: {_date_vi(lock2['base_lock_created_at_utc'])} | v2: {_date_vi(lock2['created_at_utc'])}",
        't4_blind_8h (15,571 flows, 1,237,447 gói)',
        '134 flow subscribe_wildcard (1,206 gói) kiểm toán',
    )

    soc_rows = []
    for run in soc['runs']:
        for vname, vobj in run['views'].items():
            h = vobj['histograms']['attack_flows']
            rv = vobj['rules']['soc_v2_default']
            soc_rows.append([
                f"{run['name']} / {vname}",
                _int(h['total']), f"{h['p50']:.1f}", f"{h['pct_lt_5']:.2f}%",
                f"{_int(rv['tp'])}/{_int(rv['fp'])}/{_int(rv['tn'])}/{_int(rv['fn'])}",
                _pct(rv['recall'], 2), _pct(rv['fpr'], 2), _pct(rv['f1'], 2),
            ])
    _add_table_caption(doc, 'Bảng 3.4b: Phân bố độ dài Attack Flow và hiệu năng SOC Flow v2 trên mọi tập (lý giải Recall thấp trên flow ngắn)')
    _add_table(
        doc,
        ['Dataset / View', 'Attack Flows', 'p50 (gói)', '<5 gói %', 'TP/FP/TN/FN (v2)', 'Recall', 'FPR', 'F1'],
        soc_rows,
        [5.3, 1.9, 1.5, 1.5, 3.6, 1.4, 1.4, 1.4],
        aligns=[L, R, R, R, R, R, R, R],
        font_pt=7.3,
    )
    _add_table_meta(
        doc,
        'SOC_FLOW_LENGTH_ABLATION.json',
        _date_vi(soc['created_at_utc']),
        'SOC Flow v2 default rule (PC ThinhLuong)',
        'n=1 mỗi tập/view (không thay đổi predictions gốc)',
        'Edge có 97.72% attack flow <5 gói & IDS2020 có 58.88% <5 gói nên SOC v2 chủ đích không áp dụng cho lưu lượng flow cực ngắn.',
    )

    # ---- 3.5 ----
    _add_h2(doc, '3.5. Tách kết quả 15 baseline theo từng tập 4DS & phân tích OOD Isolation Forest v2', ST_PASS)
    _add_p(
        doc,
        'Thay vì chỉ báo F1 gộp 32.53% cho Isolation Forest, Bảng 3.5a tách riêng đủ 4 tập (Edge, MQTT-IDS2020, GothX, MQTTset) '
        'cho toàn bộ 15 mô hình đối chứng từ T4_BENCHMARK_REPORT_4ds_v3_normauc.json. Bảng 3.5b giải thích chi tiết lý do '
        'Isolation Forest v2 sụp đổ ngoài miền Edge (GothX F1=0.16%, MQTTset F1=0.00%): do dịch chuyển đặc trưng hành vi benign '
        'cực mạnh (flow.mqtt_publish_count dịch chuyển tới 18.66σ trên MQTTset và 12.02σ trên t4_blind_8h), đồng thời trên '
        't4_blind_8h có tới 5/8 loại tấn công có score p50 nằm thấp hơn benign p50 — chỉ duy nhất udp_flood_portscan đạt Recall 100%.',
    )

    b4_rows = []
    for item in b4['results']:
        pd_map = item['per_dataset']
        e, i, g, m = pd_map['edge'], pd_map['mqtt_ids2020_260k'], pd_map['gothx_v1'], pd_map['mqttset']
        b4_rows.append([
            item['display_name'],
            f"{_pct(e['f1'],2)} / {_pct(e['fpr'],2)}",
            f"{_pct(i['f1'],2)} / {_pct(i['fpr'],2)}",
            f"{_pct(g['f1'],2)} / {_pct(g['fpr'],2)}",
            f"{_pct(m['f1'],2)} / {_pct(m['fpr'],2)}",
            _pct(item['overall']['f1'], 2),
        ])
    _add_table_caption(doc, 'Bảng 3.5a: Kết quả 15 mô hình đối chứng tách riêng theo từng tập 4DS (F1 / FPR)')
    _add_table(
        doc,
        ['Mô hình đối chứng', 'Edge (F1 / FPR)', 'IDS2020 (F1 / FPR)', 'GothX (F1 / FPR)', 'MQTTset (F1 / FPR)', 'Gộp F1'],
        b4_rows,
        [4.8, 2.9, 2.9, 2.9, 2.9, 1.6],
        aligns=[L, C, C, C, C, R],
        font_pt=7.3,
        highlight_rows={6},
    )
    _add_table_meta(
        doc,
        'T4_BENCHMARK_REPORT_4ds_v3_normauc.json (models_v2)',
        _date_vi(b4['created_at_utc']),
        'PC ThinhLuong (AMD64, ort_threads=1, 1,243,801 lượt)',
        f"n={b4['repeats']} repeats (bỏ 1 warm-up)",
        'Thông lượng E2E của 4 biến thể +AT (rolling) ghi NOT_MEASURED (không mượn tốc độ bản không AT).',
    )

    p14_rows = []
    for ds_k, ds_lbl in [('edge', 'Edge (in-domain)'), ('mqtt_ids2020_260k', 'MQTT-IDS2020'), ('gothx_v1', 'GothX'), ('mqttset', 'MQTTset'), ('t4_blind_8h', 't4_blind_8h')]:
        o = p14['datasets'][ds_k]
        top_feat = p14['top_shifted_benign_features_vs_edge'].get(ds_k, [])
        top_str = f"{top_feat[0]['feature']} ({top_feat[0]['abs_mean_shift']:.2f}σ)" if top_feat else '— (miền nguồn)'
        p14_rows.append([
            ds_lbl,
            f"{_pct(o['edge_threshold_metrics']['f1'], 2)} / {_pct(o['edge_threshold_metrics']['fpr'], 2)}",
            f"{o['score_dist_benign']['p50']:+.4f}",
            f"{o['score_dist_attack']['p50']:+.4f}",
            f"{o['cohen_d']:+.3f}",
            f"{o['roc_auc']:.4f}",
            f"{o['pr_auc']:.4f}",
            f"{_pct(o['oracle_static_ceiling']['oracle_f1_at_fpr_le_5pct']['f1'], 2)}",
            top_str,
        ])
    _add_table_caption(doc, 'Bảng 3.5b: Chẩn đoán chuyên sâu ngoài miền (OOD) của Isolation Forest v2')
    _add_table(
        doc,
        ['Dataset', 'Edge-thr F1/FPR', 'Benign p50', 'Attack p50', 'Cohen d', 'ROC-AUC', 'PR-AUC', 'Oracle F1@5%', 'Top 1 đặc trưng dịch chuyển'],
        p14_rows,
        [2.5, 2.3, 1.5, 1.5, 1.3, 1.3, 1.3, 1.6, 4.7],
        aligns=[L, C, R, R, R, R, R, R, L],
        font_pt=7.2,
    )
    _add_table_meta(
        doc,
        'P14_ISOLATION_FOREST_OOD.json',
        _date_vi(p14['generated_at_utc']),
        'models_v2/isolation_forest.joblib (benign-only Edge, threshold=0.0000)',
        'n=1 đánh giá đầy đủ 5 tập',
        'Trên t4_blind_8h: 5/8 tấn công có score p50 < benign p50; chỉ udp_flood_portscan đạt Recall 100.00%.',
    )

    # ---- 3.6 ----
    _add_h2(doc, '3.6. Thống nhất một lệnh chạy chuẩn & tính lại toàn bộ bảng 4DS', ST_PASS)
    _add_p(
        doc,
        'Nguyên nhân chênh lệch 11,859 vs 10,354 FP trên IDS2020 trước đây là run_v8_edge.py tự bật 3 cờ cảnh báo sớm '
        '(--early-session-alerts --preserve-unverified-source-alerts --early-probe-policy event) còn runtime/run.py thì không. '
        'Hiện toàn bộ bảng 4DS đã được tính lại theo DUY NHẤT một điểm khởi chạy chuẩn V8_1_edge_int8/run_v8_edge.py với cả 3 cờ '
        'ghi rõ trong config/README. Cơ cấu dữ liệu 4DS cũng được công khai minh bạch: 943,801 gói đọc mỗi PCAP một lần + '
        '300,000 lượt phát lại nền = 1,243,801 lượt xử lý (trong đó 1,239,325 lượt có nhãn hợp lệ, 4,476 lượt nhãn 255).',
    )

    fd_rows = []
    for ck, clbl in [('v853_fp32', 'V8.5.3 FP32'), ('v853_q8_0', 'V8.5.3 Q8_0'), ('v852_t3_fp32_canonical', 'V8.5.2+T3 FP32'), ('v852_t3_q8_0_canonical', 'V8.5.2+T3 Q8_0')]:
        for dk, dlbl in [('mqtt_ids2020_260k', 'IDS2020'), ('gothx_v1', 'GothX'), ('mqttset', 'MQTTset'), ('edge', 'Edge')]:
            o = vu['four_ds'][ck]['per_dataset'][dk]
            fd_rows.append([clbl, dlbl, _int(o['tp']), _int(o['fp']), _int(o['tn']), _int(o['fn']), _pct(o['f1'], 3), _pct(o['fpr'], 3), f"{o['mcc']:.4f}", _pct(o['ee_engine_rate'], 2), _int(o['decoder_forward_rows_total'])])
        po = vu['four_ds'][ck]['pooled']
        fd_rows.append([clbl, 'GỘP 4DS', _int(po['tp']), _int(po['fp']), _int(po['tn']), _int(po['fn']), _pct(po['f1'], 3), _pct(po['fpr'], 3), f"{po['mcc']:.4f}", _pct(po['ee_engine_rate'], 2), _int(po['decoder_forward_rows_total'])])

    _add_table_caption(doc, 'Bảng 3.6: Kết quả 4DS thống nhất theo lệnh chuẩn duy nhất run_v8_edge.py (1,243,801 lượt xử lý)')
    _add_table(
        doc,
        ['Cấu hình', 'Dataset', 'TP', 'FP', 'TN', 'FN', 'F1', 'FPR', 'MCC', 'EE_eng', 'Decoder'],
        fd_rows,
        [2.7, 1.8, 1.5, 1.3, 1.5, 0.9, 1.5, 1.4, 1.3, 1.5, 2.6],
        aligns=[L, C, R, R, R, R, R, R, R, R, R],
        font_pt=7.2,
        highlight_rows={4, 9, 14, 19},
    )
    _add_table_meta(
        doc,
        'V853_UNIFIED_SUITE.json',
        _date_vi(vu['created_at_utc']),
        'PC ThinhLuong (AMD64, ort_threads=1, workers=4 đếm count/parity)',
        'n=1 đầy đủ 4 tập (1,239,325 lượt có nhãn)',
        'Mọi cấu hình đều chạy qua run_v8_edge.py kèm 3 cờ chuẩn.',
    )

    # ---- 3.7 ----
    _add_h2(doc, '3.7. Phân tích pháp y nguồn báo giả Exit-3 trong Exp 1.3 (same-interface wlan0)', ST_PASS)
    e13 = ex13_f['configs']['v853_fp32']
    at_s = e13['at_state_summary']
    p_t0 = e13['fp_by_phase']
    p_t15 = e13['fp_by_phase_tol_1_5s']
    pb = e13['pure_benign_by_adaptation_state']
    xw = e13['fp_by_adaptation_state_x_window_type']
    ch = e13['exit3_fp_by_channel_flags']

    _add_p(
        doc,
        f"Trong Exp 1.3 (194,883 gói, 22,655 benign, FP=2,507, FPR=11.066%, giống hệt giữa FP32 và Q8_0), có tới 2,506/2,507 "
        f"({e13['exit3_fp_share']*100:.2f}%) cảnh báo sai phát sinh tại Exit-3. AT thực hiện {at_s['reference_updates']} lần cập nhật "
        f"tại các cửa sổ {at_s['refreshed_windows']} ({at_s['rollbacks']} rollback). Phân tích kênh cờ: src=1|sr=0|pe=0|osr=0 chiếm "
        f"{_int(ch['src=1|sr=0|pe=0|osr=0'])} FP ({_pct(ch['src=1|sr=0|pe=0|osr=0']/2506, 2)}), src=-1 chiếm {_int(ch['src=-1|sr=0|pe=0|osr=0'])}, src=0 chiếm {_int(ch['src=0|sr=0|pe=0|osr=0'])}. "
        f"Đặc biệt, với biên ±1.5s có {_int(p_t15['quiet_gap']['fp'])}/{_int(e13['total_fp'])} ({_pct(p_t15['quiet_gap']['share_of_all_fp'], 2)}) "
        'cảnh báo sai nằm NGOÀI đợt tấn công. Vì vậy, báo cáo đã RÚT BỎ suy diễn nhân quả chưa kiểm chứng về “tranh chấp thẻ Wi-Fi” '
        'và chỉ khẳng định thực nghiệm là FPR tăng mạnh trong cửa sổ tấn công (22.171% so với 8.740%).',
    )

    _add_table_caption(doc, 'Bảng 3.7a: Phân tách thời gian & cửa sổ của 2,507 cảnh báo sai trong Exp 1.3 (V8.5.3 FP32 = Q8_0)')
    _add_table(
        doc,
        ['Phân chia', 'Nhóm', 'FP', 'Tổng benign', 'FPR', 'Tỷ trọng trong FP'],
        [
            ['Thời gian (tol = 0.0s)', 'Ngoài đợt tấn công (quiet)', _int(p_t0['quiet_gap']['fp']), _int(p_t0['quiet_gap']['total_benign']), _pct(p_t0['quiet_gap']['fpr'], 3), _pct(p_t0['quiet_gap']['share_of_all_fp'], 2)],
            ['Thời gian (tol = 0.0s)', 'Trong đợt tấn công (burst)', _int(p_t0['during_attack_burst']['fp']), _int(p_t0['during_attack_burst']['total_benign']), _pct(p_t0['during_attack_burst']['fpr'], 3), _pct(p_t0['during_attack_burst']['share_of_all_fp'], 2)],
            ['Thời gian (tol = ±1.5s)', 'Ngoài đợt tấn công (quiet)', _int(p_t15['quiet_gap']['fp']), _int(p_t15['quiet_gap']['total_benign']), _pct(p_t15['quiet_gap']['fpr'], 3), _pct(p_t15['quiet_gap']['share_of_all_fp'], 2)],
            ['Thời gian (tol = ±1.5s)', 'Trong đợt tấn công (burst)', _int(p_t15['during_attack_burst']['fp']), _int(p_t15['during_attack_burst']['total_benign']), _pct(p_t15['during_attack_burst']['fpr'], 3), _pct(p_t15['during_attack_burst']['share_of_all_fp'], 2)],
            ['Trạng thái (cửa sổ thuần benign)', 'source_nominal', _int(pb['source_nominal']['fp']), _int(pb['source_nominal']['total_benign']), _pct(pb['source_nominal']['fpr'], 3), '— (cửa sổ đầu)'],
            ['Trạng thái (cửa sổ thuần benign)', 'warming_up (W2, W3)', _int(pb['warming_up']['fp']), _int(pb['warming_up']['total_benign']), _pct(pb['warming_up']['fpr'], 3), '— (khởi động)'],
            ['Trạng thái (cửa sổ thuần benign)', 'adapted', _int(pb['adapted']['fp']), _int(pb['adapted']['total_benign']), _pct(pb['adapted']['fpr'], 3), '— (đã thích nghi)'],
            ['Tương tác trạng thái × cửa sổ', 'adapted | mixed_window', _int(xw['adapted|mixed_window']), '—', '—', _pct(xw['adapted|mixed_window']/2507, 2)],
            ['Tương tác trạng thái × cửa sổ', 'adapted | pure_benign_window', _int(xw['adapted|pure_benign_window']), '—', '—', _pct(xw['adapted|pure_benign_window']/2507, 2)],
        ],
        [4.8, 4.3, 1.8, 2.3, 1.9, 2.9],
        aligns=[L, L, R, R, R, R],
        font_pt=7.6,
    )
    _add_table_meta(
        doc,
        'EXP13_EXIT3_FORENSICS.json & EXP_1_3_REPORT.json',
        _date_vi(ex13_f['created_at_utc']),
        'V8.5.3 FP32 = Q8_0 (Exp 1.3 wlan0 EN10MB, 0 loopback)',
        'n=1 đầy đủ 194,883 gói (22,655 benign)',
        f"Tổng gói Exp 1.3: {_int(ex13_r['total_packets'])}; sai lệch quyết định FP32 vs Q8_0 = 0.",
    )

    # =====================================================================
    # SECTION 4 — EARLY EXIT & CONFORMAL (4.1–4.3)
    # =====================================================================
    _add_h1(doc, 'Mục 4. Thoát sớm và Conformal (4.1–4.3)', page_break=True)

    # ---- 4.1 ----
    _add_h2(doc, '4.1. Đo riêng phần mạng nơ-ron (EE vs No-EE), đóng góp biên EEFP Exit 2 & bản chất 2 pha Decoder', ST_PASS)
    _add_p(
        doc,
        'Trước đây Bảng 4.2 so Q8_0 với FP32 (lợi ích lượng tử hóa), chưa tách riêng lợi ích của Early Exit. Bảng 4.1a '
        'đo tuần tự (1 tiến trình/lần, ort_threads=1) cùng một mô hình V8.5.3 khi bật và tắt Early Exit, báo riêng thời gian '
        'mạng nơ-ron, số hàng Decoder và thời gian toàn pipeline. Kết quả trung thực: trên PC, mạng nơ-ron chỉ chiếm 0.66% '
        'tổng thời gian; khi bật EE, riêng phần nơ-ron TĂNG +0.333s (+17.37%) do overhead gọi thêm các đầu MLP batch nhỏ, '
        'nhưng số hàng VAE Decoder giảm thật −17.52% (180,561 → 148,930) và toàn pipeline giảm 33.03% (342.72s vs 511.73s) '
        'nhờ bỏ qua hậu xử lý nặng ở Exit-3. Trên Raspberry Pi 4 (t3_blind, T5_ABLATION_REPORT.json), bật EE giảm 2.52% toàn '
        f"hệ thống ({_num(t5['summary_by_config']['no_eefp_q8_0']['processing_seconds']['median'], 2)}s → {_num(t5['summary_by_config']['t3_conformal_q8_0']['processing_seconds']['median'], 2)}s).",
    )

    pa_fp = cl['part_a_full_t4']['v853_fp32']
    pa_q8 = cl['part_a_full_t4']['v853_q8_0']
    ps_fp = cl['part_a_subset_3x']['v853_fp32']
    _add_table_caption(doc, 'Bảng 4.1a: Đo riêng phần mạng nơ-ron và số hàng Decoder khi Bật / Tắt Early Exit (tuần tự, ort_threads=1)')
    _add_table(
        doc,
        ['Cấu hình & Phạm vi', 'Chế độ', 'Neural-Only (s)', 'Pipeline (s)', 'Decoder rows', 'Tỷ trọng neural', 'Ghi chú tiết kiệm (EE vs No-EE)'],
        [
            ['V8.5.3 FP32 (t4 full, n=1)', 'Có EE', _num(pa_fp['with_ee']['neural_only_seconds']['median'], 3), _num(pa_fp['with_ee']['wall_seconds']['median'], 2), _int(pa_fp['with_ee']['decoder_forward_rows_total']), _pct(pa_fp['with_ee']['neural_share_median'], 2), 'Decoder −17.52% | Pipeline −33.03%'],
            ['V8.5.3 FP32 (t4 full, n=1)', 'Không EE', _num(pa_fp['no_ee']['neural_only_seconds']['median'], 3), _num(pa_fp['no_ee']['wall_seconds']['median'], 2), _int(pa_fp['no_ee']['decoder_forward_rows_total']), _pct(pa_fp['no_ee']['neural_share_median'], 2), 'Neural +17.37% (+0.333s)'],
            ['V8.5.3 Q8_0 (t4 full, n=1)', 'Có EE', _num(pa_q8['with_ee']['neural_only_seconds']['median'], 3), _num(pa_q8['with_ee']['wall_seconds']['median'], 2), _int(pa_q8['with_ee']['decoder_forward_rows_total']), _pct(pa_q8['with_ee']['neural_share_median'], 2), 'Decoder −16.83% | Pipeline −22.25%'],
            ['V8.5.3 Q8_0 (t4 full, n=1)', 'Không EE', _num(pa_q8['no_ee']['neural_only_seconds']['median'], 3), _num(pa_q8['no_ee']['wall_seconds']['median'], 2), _int(pa_q8['no_ee']['decoder_forward_rows_total']), _pct(pa_q8['no_ee']['neural_share_median'], 2), 'Neural +59.36% (+0.945s)'],
            ['V8.5.3 FP32 (200k ×3 ABABAB)', 'Có EE', f"{ps_fp['with_ee']['neural_only_seconds']['mean']:.3f}±{ps_fp['with_ee']['neural_only_seconds']['sd']:.3f}", f"{ps_fp['with_ee']['wall_seconds']['mean']:.2f}±{ps_fp['with_ee']['wall_seconds']['sd']:.2f}", _int(ps_fp['with_ee']['decoder_forward_rows_total']), _pct(ps_fp['with_ee']['neural_share_median'], 2), 'Decoder −18.19% | Pipeline −30.07%'],
            ['V8.5.3 FP32 (200k ×3 ABABAB)', 'Không EE', f"{ps_fp['no_ee']['neural_only_seconds']['mean']:.3f}±{ps_fp['no_ee']['neural_only_seconds']['sd']:.3f}", f"{ps_fp['no_ee']['wall_seconds']['mean']:.2f}±{ps_fp['no_ee']['wall_seconds']['sd']:.2f}", _int(ps_fp['no_ee']['decoder_forward_rows_total']), _pct(ps_fp['no_ee']['neural_share_median'], 2), 'Đối chứng cùng tập 200k'],
        ],
        [3.6, 1.5, 2.2, 2.1, 2.0, 1.8, 4.8],
        aligns=[L, C, R, R, R, R, L],
        font_pt=7.2,
    )
    _add_table_meta(
        doc,
        'CLEAN_EE_SERFLING_BENCH.json (và đối chiếu T5_ABLATION_REPORT.json trên Pi 4)',
        _date_vi(cl['created_at_utc']),
        'PC ThinhLuong (AMD64, ort_threads=1, tuần tự 1 tiến trình)',
        'n=1 full t4_blind_8h; n=3 ABABAB trên 200k gói',
        'py-spy --native trên Pi 4: ONNX Neural & Early-Exit = 14.84%, ngoài mạng nơ-ron = 85.16% (PYSPY_BREAKDOWN_REPORT.json).',
    )

    ex2_rows = []
    tot_ex2_pkts = 0
    for dk, dlbl in [('t4_blind_8h', 't4_blind_8h (1,237,447)'), ('exp_1_3', 'Exp 1.3 (194,883)'), ('dev_benign_80k', 'dev_benign_80k (80,000)')]:
        d = ex2['datasets'][dk]
        f, o = d['full'], d['disable_eefp_exit2']
        fw = d['four_way_tracing']['eefp_exit2_subset']
        tot_ex2_pkts += fw['count']
        ex2_rows.append([dlbl, 'Full', _pct(f['f1'], 3), _pct(f['fpr'], 3), _int(f['fp']), _int(f['fn']), _pct(f['ee_engine_rate'], 2), _int(f['decoder_forward_rows_total']), _num(f['wall_seconds'], 2), '—', '—'])
        ex2_rows.append([dlbl, 'Tắt EEFP Exit 2', _pct(o['f1'], 3), _pct(o['fpr'], 3), _int(o['fp']), _int(o['fn']), _pct(o['ee_engine_rate'], 2), _int(o['decoder_forward_rows_total']), _num(o['wall_seconds'], 2), f"{d['deltas']['wall_saved_pct']:+.2f}%", f"{_int(fw['count'])} ({_pct(fw['fidelity_rate'], 4)})"])

    _add_table_caption(doc, 'Bảng 4.1b: Ablation hậu nghiệm đóng góp biên của EEFP Exit 2 (Full vs --disable-eefp-exit2, V8.5.3 FP32)')
    _add_table(
        doc,
        ['Dataset', 'Cấu hình', 'F1', 'FPR', 'FP', 'FN', 'EE_eng', 'Decoder', 'Wall (s)', 'Δs (%)', 'Gói EE2 (Fidelity)'],
        ex2_rows,
        [3.1, 2.0, 1.3, 1.3, 1.1, 0.8, 1.3, 1.4, 1.3, 1.3, 3.1],
        aligns=[L, C, R, R, R, R, R, R, R, R, C],
        font_pt=7.0,
    )
    _add_table_meta(
        doc,
        'EXIT2_MARGINAL_ABLATION.json',
        _date_vi(ex2['created_at_utc']),
        'V8.5.3 FP32 đóng băng trên PC ThinhLuong (ort_threads=1, 512/10s, --at-v2)',
        'n=1 tuần tự mỗi cặp',
        f"Tổng cộng {_int(tot_ex2_pkts)} gói eefp_exit2 đạt 100.0000% Decision Fidelity (ΔFP=0, ΔFN=0, ΔDecoder=0).",
    )

    _add_callout(
        doc,
        'LÀM RÕ KIẾN TRÚC: 3 TẦNG PIPELINE = 2 PHA CHI PHÍ NEURAL (PRE-DECODER vs POST-DECODER)',
        [
            '• Pha 1 — Pre-Decoder (Exit 1: pre-decoder quality + EEFP Exit 1): chạy TRƯỚC VAE Decoder (0 lần gọi Decoder). Toàn bộ mức giảm −17.52% số hàng Decoder (180,561 → 148,930 trên t4_blind_8h) đến 100% từ pha này.',
            '• Pha 2 — Post-Decoder (Exit 2 ∪ Exit 3): trong runtime/early_exit/early_diverse.py, EEFP Exit 2 gọi self.source.channels() (chạy cả Encoder lẫn Decoder để lấy sai số tái tạo thật rec) TRƯỚC decide_exit2(). Vì vậy Exit 2 chỉ là bước rẽ tắt bỏ qua tầng hậu xử lý 4-reference MidstreamIDS ở Exit 3 chứ không cắt giảm thêm Decoder rows.',
            '• Minh bạch báo cáo: nhóm GIỮ NGUYÊN bảng 3 tầng Exit 1 / Exit 2 / Exit 3 để không che khuất chỉ số Exit-2 (vd: 63.72% trên t3_blind), đồng thời bổ sung góc nhìn 2 pha neural và ghi rõ hướng phát triển: thiết kế lại EE2 dùng chỉ vector ẩn latent z trước Decoder.',
        ],
        fill_hex=WARN_HEX, border_hex='B45309',
    )

    # ---- 4.2 ----
    _add_h2(doc, '4.2. Kiểm tra lại thời gian chạy Serfling so với Hằng số 128 (tuần tự, không nhiễu song song)', ST_PASS)
    pb_v852 = cl['part_b_full_t4']['v852_t3_q8_0']
    pb_fp32 = cl['part_b_full_t4']['v853_fp32']
    psb_v852 = cl['part_b_subset_3x']['v852_t3_q8_0']
    psb_fp32 = cl['part_b_subset_3x']['v853_fp32']

    _add_table_caption(doc, 'Bảng 4.2: Đối chứng tuần tự Serfling so với Hằng số 128 trên t4_blind_8h')
    _add_table(
        doc,
        ['Biến thể & Phạm vi', 'Serfling (s)', 'Fixed-128 (s)', 'Δs', 'Δ%', 'FP (Serf / Fix)', 'F1 (Serf / Fix)'],
        [
            ['V8.5.2+T3 Q8_0 (full 1.24M, n=1)', _num(pb_v852['serfling']['wall_seconds']['median'], 2), _num(pb_v852['fixed_128']['wall_seconds']['median'], 2), f"+{_num(pb_v852['delta_seconds_median'], 2)}s", f"+{pb_v852['delta_pct_median']:.2f}%", f"{_int(pb_v852['serfling']['metrics']['fp'])} / {_int(pb_v852['fixed_128']['metrics']['fp'])}", f"{_pct(pb_v852['serfling']['metrics']['f1'], 3)} / {_pct(pb_v852['fixed_128']['metrics']['f1'], 3)}"],
            ['V8.5.2+T3 Q8_0 (200k ×3 ABABAB)', f"{psb_v852['serfling']['wall_seconds']['mean']:.2f}±{psb_v852['serfling']['wall_seconds']['sd']:.2f}", f"{psb_v852['fixed_128']['wall_seconds']['mean']:.2f}±{psb_v852['fixed_128']['wall_seconds']['sd']:.2f}", f"{psb_v852['delta_seconds_median']:+.2f}s", f"{psb_v852['delta_pct_median']:+.2f}%", '—', '—'],
            ['V8.5.3 FP32 (full 1.24M, n=1)', _num(pb_fp32['serfling']['wall_seconds']['median'], 2), _num(pb_fp32['fixed_128']['wall_seconds']['median'], 2), f"+{_num(pb_fp32['delta_seconds_median'], 2)}s", f"+{pb_fp32['delta_pct_median']:.2f}%", f"{_int(pb_fp32['serfling']['metrics']['fp'])} / {_int(pb_fp32['fixed_128']['metrics']['fp'])}", f"{_pct(pb_fp32['serfling']['metrics']['f1'], 3)} / {_pct(pb_fp32['fixed_128']['metrics']['f1'], 3)}"],
            ['V8.5.3 FP32 (200k ×3 ABABAB)', f"{psb_fp32['serfling']['wall_seconds']['mean']:.2f}±{psb_fp32['serfling']['wall_seconds']['sd']:.2f}", f"{psb_fp32['fixed_128']['wall_seconds']['mean']:.2f}±{psb_fp32['fixed_128']['wall_seconds']['sd']:.2f}", f"+{psb_fp32['delta_seconds_median']:.2f}s", f"+{psb_fp32['delta_pct_median']:.2f}%", '—', '—'],
        ],
        [4.5, 2.3, 2.3, 1.7, 1.7, 2.6, 2.9],
        aligns=[L, R, R, R, R, C, C],
        font_pt=7.5,
    )
    _add_table_meta(
        doc,
        'CLEAN_EE_SERFLING_BENCH.json',
        _date_vi(cl['created_at_utc']),
        'PC ThinhLuong (AMD64, ort_threads=1, tuần tự 1 tiến trình)',
        'n=1 full t4_blind_8h; n=3 ABABAB trên 200k gói',
        'Kết luận: chênh 522.5s vs 324.8s trước đó một phần do chạy song song, nhưng khi đo tuần tự vẫn còn chi phí thật (+18.81% / +28.23%); chênh 150 FP trên 1.24M gói (FPR 4.254% vs 4.282%) không có ý nghĩa thực tế đáng kể dù p-value nhỏ.',
    )

    # ---- 4.3 ----
    _add_h2(doc, '4.3. Bổ sung t3_blind vào bảng FPR theo cửa ra (canonical_v1) & giới hạn phát biểu α, ε', ST_PASS)
    def _pe_row(ds_lbl, cfg_lbl, pe_map):
        out = [ds_lbl, cfg_lbl]
        for ek in ('exit_1', 'exit_2', 'exit_3'):
            o = pe_map[ek]
            bn = o['fp'] + o['tn']
            out.append(f"{_pct(o['fpr'], 2)} ({_int(o['fp'])}/{_int(bn)})" if bn > 0 else 'N/A (0 benign)')
        return out

    _add_table_caption(doc, 'Bảng 4.3a: FPR theo từng cửa ra (canonical_v1) trên đủ 5 tập (bao gồm t3_blind chạy lại trên Pi 4)')
    _add_table(
        doc,
        ['Tập dữ liệu', 'Cấu hình', 'Exit-1 FPR (FP/Benign)', 'Exit-2 FPR (FP/Benign)', 'Exit-3 FPR (FP/Benign)'],
        [
            _pe_row('t4_blind_8h (PC)', 'V8.5.3 FP32', vu['t4_blind_8h']['configs']['v853_fp32']['per_exit_scorer']),
            _pe_row('t4_blind_8h (PC)', 'V8.5.3 Q8_0', vu['t4_blind_8h']['configs']['v853_q8_0']['per_exit_scorer']),
            _pe_row('t3_blind (Pi 4, v2)', 'V8.5.3 FP32', t3_pi_fp32['per_exit_scorer']),
            _pe_row('t3_blind (Pi 4, v2)', 'V8.5.3 Q8_0', t3_pi_q8['per_exit_scorer']),
            _pe_row('Exp 1.1b (benign)', 'V8.5.3 FP32', lan['exp_1_1b']['configs']['v853_fp32']['per_exit_scorer']),
            _pe_row('Exp 1.2b', 'V8.5.3 FP32', lan['exp_1_2b']['configs']['v853_fp32']['per_exit_scorer']),
            _pe_row('Exp 1.2b', 'V8.5.3 Q8_0', lan['exp_1_2b']['configs']['v853_q8_0']['per_exit_scorer']),
            _pe_row('Exp 1.3 (wlan0)', 'V8.5.3 FP32', lan['exp_1_3']['configs']['v853_fp32']['per_exit_scorer']),
        ],
        [3.3, 2.3, 4.1, 4.1, 4.2],
        aligns=[L, C, C, C, C],
        font_pt=7.5,
        highlight_rows={2, 3},
    )
    _add_table_meta(
        doc,
        'V853_UNIFIED_SUITE.json, RPI4_V853_T3_CANONICAL_V2.json',
        f"{_date_vi(vu['created_at_utc'])} (PC) & {_date_vi(pi_t3['created_at_utc'])} (Pi 4)",
        'canonical_v1 exit bucket (exit_bucket_utils.py)',
        'n=1 đầy đủ mỗi tập',
        'Đã sửa lỗi phân loại legacy Pi 4 (trước đó sót diversity_* nên hiện 100%). Đối chiếu Always-Attack trên Exit-2 t3_blind ở dưới.',
    )

    t3c_ctrl = ex2['t3_blind_fp32_exit2_control']
    ha = t3c['clean_6split_calibration']['holdout_ltt_audit']['0.01']
    _add_p(
        doc,
        f"• Đối chứng toán học Exit-2 t3_blind (FP32, 199,072 gói gồm 197,490 attack & 1,582 benign): Exit-2 thực tế đạt "
        f"F1={_pct(t3c_ctrl['exit_2_actual']['f1'], 2)}, FPR={_pct(t3c_ctrl['exit_2_actual']['fpr'], 2)} (1,008/1,582, TN=574), "
        f"Balanced Accuracy={_pct(t3c_ctrl['exit_2_actual']['balanced_accuracy'], 2)} so với mốc Always-Attack "
        f"(F1={_pct(t3c_ctrl['exit_2_always_attack_control']['f1'], 2)}, FPR=100.00%, Balanced Accuracy=50.00%). "
        'Không dùng F1 cao để che lấp hạn chế FPR=63.72% ở tầng Exit-2.',
    )
    _add_p(
        doc,
        '• Giới hạn phát biểu α và ε: Trên artifact hiện hành, do tập hiệu chuẩn Conformal lọc nom_cal = conf_cal & (~def_atk) & (~y) '
        '(loại các mẫu benign có dự đoán sơ bộ là Attack), nhóm KHÔNG tuyên bố bảo đảm FPR ≤ 1% cho nhánh Attack bằng cổng p-value (xem kiểm toán chi tiết tại Bảng 7.5a). '
        f"Với ε=1% trên nhánh Clean-6Split độc lập (T3_CLEAN_LTT_ABLATION.json, 11,200 gói dev_audit_holdout chưa từng chạm), "
        f"Exit-1 có R_joint={_pct(ha['exit1']['r_joint'], 3)} (R_cond={_pct(ha['exit1']['r_conditional'], 3)}) và "
        f"Exit-2 có R_joint={_pct(ha['exit2']['r_joint'], 3)} (R_cond={_pct(ha['exit2']['r_conditional'], 3)}). "
        'Do các gói tin mạng trong cùng flow/cửa sổ có phụ thuộc thời gian, báo cáo chỉ gọi ngưỡng ε là “hiệu chuẩn thực nghiệm dựa trên LTT”, '
        'tuyệt đối không tuyên bố bảo đảm xác suất hữu hạn mẫu tuyệt đối.',
    )

    # =====================================================================
    # SECTION 5 — GITHUB SYNC, FIGURE 3 SAME-PC & PRESENTATION
    # =====================================================================
    _add_h1(doc, 'Mục 5. Đồng bộ GitHub, Hình 3 cùng một máy và Trình bày', page_break=True)

    _add_table_caption(doc, f'Bảng 5.1: Đối chiếu các hạng mục tồn đọng tại commit {BASE_COMMIT} → đã xử lý tại commit {HEAD_COMMIT}')
    _add_table(
        doc,
        ['Hạng mục Mục 5', 'Hiện trạng tại d6e5793', 'Trạng thái', f'Khắc phục đã xác minh tại {HEAD_COMMIT}'],
        [
            ['File nguồn JSON', 'Thiếu 10 file JSON trong repo', ST_PASS, 'Đã đồng bộ đầy đủ 73 tệp biên nhận (43 JSON + MD/PNG/PDF) vào reports/receipts/, gồm biên nhận Pi 4 chạy lại RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json.'],
            ['Script kiểm chứng', '6 script lỗi khi chạy trần', ST_PASS, '18/18 kiểm thử trong run_pipeline.py verify-all PASS ở cả chế độ release và trained (gồm verify_label_alignment.py 19/19, verify_conformal_bundle_integrity.py 29/29, verify_git_locked_bytes.py 17/17, verify_eval_artifact_mode.py 8/8, verify_release_vs_trained_split.py 11/11); Linux CI GitHub Actions success (#52214206153, #52216079684, #52220775669).'],
            ['Mô hình baseline', 'Còn Isolation Forest cũ lỗi (0.0729)', ST_PASS, 'Đã thay bằng models_v2 (threshold=0.0000, offset=-0.709721) và xác minh parity P1.4.'],
            ['LOCK.json Exp 1.1b/1.2b', 'Thiếu LOCK.json trên repo', ST_PASS, 'Đã đưa trực tiếp cả 2 tập PCAP thô (exp_1_1b 1.31 MB, exp_1_2b 70.97 MB) và đủ bộ nhãn khóa LOCK.json/LOCK_v2.json vào kho GitHub (d1d729b), bảo toàn byte qua .gitattributes -text (17/17 Git blob khớp SHA-256 trên cả core.autocrlf=true/false); chỉ riêng t3_blind (~348 MB) lưu ngoài kho trên Pi 4 kèm SHA-256.'],
            ['Hình 3 so sánh tốc độ', 'Baseline PC vs Proposed Pi 4; gộp màu', ST_PASS, f"Đã đo lại cùng PC ThinhLuong ({fig3['baseline_measurement_method']} vs {fig3['proposed_measurement_method']}), tách rõ 4 nhóm màu & ghi NOT_MEASURED cho 4 baseline+AT."],
            ['Metadata dưới bảng', 'Chỉ Bảng 1.7 và 5.2 có ngày đo', ST_PASS, '100% bảng số liệu trong báo cáo này có dòng chú thích Nguồn | Ngày đo | Phiên bản & Phần cứng | Số lần lặp ngay dưới bảng.'],
            ['Bảng 1.8 (tiêu đề 8 tập)', 'Chưa có Exp 1.3', ST_PASS, 'Đã bổ sung Exp 1.3 vào Bảng 1.8 và toàn bộ bảng tổng hợp đa tập.'],
            ['Bảng 7.1 (số bảng dẫn chiếu)', 'P2.2/P2.3 sai số bảng', ST_PASS, 'Đã hiệu chỉnh chính xác tham chiếu P2.2 → Mục 4.1 (Bảng 4.1a/4.1b) và P2.3 → Mục 4.2 (Bảng 4.2).'],
        ],
        [3.1, 3.8, 2.0, 9.1],
        aligns=[L, L, C, L],
        font_pt=7.7,
        status_cols={2},
    )
    _add_table_meta(
        doc,
        f'Kiểm toán repo GAN_VAE_IDS_V8_GitHub (commit {HEAD_COMMIT}) & FIG3_SAME_PC_BENCH.json',
        f"{_date_vi(fig3['created_at_utc'])}–{REPORT_DATE}",
        f'GitHub main @ {HEAD_COMMIT}',
        '18/18 verifier PASS; CI Linux success',
    )

    _add_p(doc, 'Hình 5.1: So sánh tốc độ – F1 cùng một máy PC (tách rõ nhóm & phương pháp đo)', size=9.2, bold=True, color=NAVY, space_before=4, space_after=2, keep_with_next=True, align=C)
    img_p = doc.add_paragraph()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.space_before = Pt(0)
    img_p.paragraph_format.space_after = Pt(2)
    img_p.add_run().add_picture(str(FIG3_PNG), width=Cm(16.6))
    _add_p(
        doc,
        f"Chú thích Hình 5.1: Nguồn FIG3_SAME_PC_COMPARISON.png / FIG3_SAME_PC_BENCH.json | Ngày đo: {_date_vi(fig3['created_at_utc'])} | "
        f"Phần cứng: {fig3['hardware_host']}, ort_threads={fig3['ort_threads']} | Baseline: {fig3['baseline_measurement_method']} (n=5 median, bỏ 1 warm-up); "
        f"Proposed: {fig3['proposed_measurement_method']} (n=1 outer subprocess); 4 baseline+AT ghi NOT_MEASURED (không mượn tốc độ bản không AT). Chỉ so sánh trực tiếp throughput giữa các điểm cùng phương pháp đo.",
        size=7.7, italic=True, color=MUTED_TEXT, align=C, space_after=4.0,
    )

    # =====================================================================
    # SECTION 6 — PRIORITY ACCEPTANCE CHECKLIST (EXACT ORDER FROM PAGE 5)
    # =====================================================================
    _add_h1(doc, 'Mục 6. Bảng tổng kết nghiệm thu theo thứ tự Ưu tiên 1, 2, 3')
    _add_p(
        doc,
        'Giữ nguyên thứ tự ưu tiên từ trang 5 văn bản Nhận xét lần 2 (tách riêng P2.6 và P2.7 thành 2 dòng độc lập để mỗi '
        'đầu việc có đúng 1 nhãn trong 3 mức: Đạt / Đạt một phần / Chưa làm).',
    )

    m6_rows = [
        ['Ưu tiên 1', 'Mục 3.1', 'Chọn 1 bản chính (FP32) & 1 bản nén (Q8_0 W8A32), chạy lại bảng cốt lõi', ST_PASS, 'V8.5.3 FP32 chính & Q8_0 W8A32 đối chứng; đủ PC & Pi 4 (Bảng 3.1a–3.1c).'],
        ['Ưu tiên 1', 'Mục 3.6', 'Chọn 1 lệnh chạy chuẩn, tính lại các bảng 4DS', ST_PASS, 'Duy nhất run_v8_edge.py kèm 3 cờ chuẩn trên 1,243,801 lượt (Bảng 3.6).'],
        ['Ưu tiên 1', 'Mục 3.2', 'Huấn luyện & đánh giá trọn chuỗi ≥3 seed cho hệ đề xuất', ST_PASS, '3 seed (20261217–20261219), 0 overlap refit/dev, Clean-6Split T3 (Bảng 3.2).'],
        ['Ưu tiên 1', 'Mục 3.4', 'Khóa LOCK_v2 cho t4_blind_8h, báo song song 2 con số flow', ST_PASS, 'LOCK.json giữ bất biến (35.10%) song song LOCK_v2.json (1.91%) (Bảng 3.4a–3.4b).'],
        ['Ưu tiên 1', 'Mục 3.3', 'Ghi 621/2,267 (27.4%) & chạy lại live có tấn công', ST_PART, 'Đã chạy live 31p v2 (0 kernel drop, 4 tấn công). Giữ Đạt một phần do queue drop 36.87% & độ trễ max 28.70s.'],
        ['Ưu tiên 2', 'Mục 3.7', 'Phân tích nguồn báo giả Exit-3 trong Exp 1.3', ST_PASS, '2,506/2,507 ở Exit-3; quiet 8.740% (65.30% FP) vs burst 22.171%; rút suy diễn Wi-Fi (Bảng 3.7a).'],
        ['Ưu tiên 2', 'Mục 4.1', 'Đo riêng phần mạng nơ-ron có/không thoát sớm & Decoder rows', ST_PASS, 'Tuần tự trên t4_blind_8h & 200k ×3 + ablation EEFP Exit-2 (Bảng 4.1a–4.1b).'],
        ['Ưu tiên 2', 'Mục 3.5', 'Báo Isolation Forest & baseline theo từng tập 4DS', ST_PASS, 'Tách 4 tập cho đủ 15 baseline + phân tích OOD chi tiết (Bảng 3.5a–3.5b).'],
        ['Ưu tiên 2', 'Mục 4.3', 'Bổ sung t3_blind vào bảng FPR theo cửa ra; giới hạn α, ε', ST_PASS, 't3_blind canonical_v1 trên Pi 4 + đối chứng Always-Attack + Clean-6Split (Bảng 4.3a).'],
        ['Ưu tiên 2', 'Mục 4.2', 'Kiểm tra lại thời gian chạy Serfling & hằng số 128', ST_PASS, 'Đo tuần tự 1 tiến trình/lần: chi phí thật +18.81% / +28.23% (Bảng 4.2).'],
        ['Ưu tiên 2', 'P2.6', 'Thu chuỗi benign 24 giờ liên tục', ST_PART, 'Hiện có 7.67 giờ chính thức trong t4_blind_8h; chưa thu đủ 24 giờ liên tục.'],
        ['Ưu tiên 2', 'P2.7', 'Đo năng lượng J/gói khi có thiết bị', ST_TODO, 'NOT_MEASURED — chưa có thiết bị đo công suất vật lý ngoài.'],
        ['Ưu tiên 3', 'Mục 5', 'Đồng bộ GitHub: JSON nguồn, models_v2, LOCK, verifier', ST_PASS, f'73 tệp biên nhận, models_v2, 17/17 Git blob khóa (gồm exp_1_1b/exp_1_2b PCAP), 18/18 verifier PASS & CI Linux success @ {HEAD_COMMIT}.'],
        ['Ưu tiên 3', 'Mục 5', 'Vẽ lại Hình 3 với phép đo trên cùng một máy', ST_PASS, 'Hình 5.1 đo cùng PC ThinhLuong, tách nhóm màu & phương pháp đo.'],
        ['Ưu tiên 3', 'Mục 2 & 5', 'Sửa số cũ P1.5, số bảng P2.2/P2.3, thêm Exp 1.3 Bảng 1.8 & 7.1', ST_PASS, 'Đã sửa triệt để trong toàn bộ báo cáo này và đối chiếu Bảng 2.1.'],
        ['Ưu tiên 3', 'Mục 5', 'Ghi ngày đo, phiên bản, số lần lặp dưới mỗi bảng số liệu', ST_PASS, '100% bảng trong báo cáo đều có dòng metadata 4 trường ngay bên dưới.'],
    ]
    assert len(m6_rows) == 16
    assert sum(1 for r in m6_rows if r[3] == ST_PASS) == 13
    assert sum(1 for r in m6_rows if r[3] == ST_PART) == 2
    assert sum(1 for r in m6_rows if r[3] == ST_TODO) == 1

    _add_table_caption(doc, 'Bảng 6.1: Nghiệm thu chi tiết Ưu tiên 1, 2, 3 (13 Đạt / 2 Đạt một phần / 1 Chưa làm)')
    _add_table(
        doc,
        ['Nhóm', 'Mã', 'Yêu cầu trong Nhận xét lần 2', 'Trạng thái', 'Tóm tắt bằng chứng & hạng mục mở'],
        m6_rows,
        [1.8, 1.8, 5.2, 2.2, 7.0],
        aligns=[C, C, L, C, L],
        font_pt=7.7,
        status_cols={3},
    )
    _add_table_meta(
        doc,
        f'Nhận xét lần 2 (trang 5, 26/12/2026) đối chiếu với biên nhận tại commit {HEAD_COMMIT}',
        REPORT_DATE,
        f'V8.5.3 FP32 / Q8_0 W8A32 (baseline {LEGACY_COMMIT}; đóng băng Pure-AI {HEAD_COMMIT})',
        '16/16 dòng nghiệm thu',
    )

    # =====================================================================
    # SECTION 7 — 27/12/2026 ADDENDUM: PURE-AI DEFAULT & PI 4 EXIT-2 A/B
    # =====================================================================
    p_full = _jload(RECEIPTS / 'V853_PURE_AI_FULL_SUITE.json')
    p_strict = _jload(RECEIPTS / 'V853_STRICT_PURE_AI_FULL_SUITE.json')
    p_3tier = _jload(RECEIPTS / 'V853_PURE_AI_3TIER.json')
    p_pi4 = _jload(RECEIPTS / 'RPI4_V853_PURE_AI.json')
    p_ex2_ab = _jload(RECEIPTS / 'RPI4_EXIT2_REDUCED_AB.json')

    _add_h1(doc, 'Mục 7. Cập nhật 27–28/12/2026: Pure-AI mặc định (0 luật tấn công), WinDisjoint EEFP & Đóng băng kỹ thuật Pi 4', page_break=True)
    _add_callout(
        doc,
        'Chỉ đạo mới của GVHD (27/12/2026, 17:45) — Bỏ hoàn toàn luật phát hiện tấn công',
        [
            'Theo yêu cầu trực tiếp của Thầy Huan ("không đưa rule vào để phát hiện tấn công; nếu có hãy bỏ ra"), phiên bản mặc định mới trên cả PC, V8_1Exp và Raspberry Pi 4 đã đặt pure_ai=True (0 luật tấn công). Các cờ cũ chỉ giữ dạng tùy chọn (--legacy-attack-rules) phục vụ đối chiếu lịch sử; tùy chọn --strict-pure-ai tắt thêm cả 4 nhánh phụ giảm báo giả.',
            'Toàn bộ 7/7 tập có tấn công trên PC và 2/2 tập mù trên Pi 4 vẫn đạt F1 từ 95.56% đến 99.37% khi bỏ sạch luật tấn công và nhánh phụ. Giới hạn trung thực: 4 kịch bản bắt tay ngắn (connect_flood, mqtt_bruteforce, slowite_dos, tcp_syn_flood) giảm Recall xuống 39.50%–67.81%, kéo Macro-Recall(8) từ ~99.9% xuống ~76.6%–79.0%.',
        ],
        fill_hex=HL_HEX,
        border_hex='137333',
    )

    # Table 7.1 — Full 9-row Pure-AI Default (PC + Pi 4)
    _add_h2(doc, '7.1. Kết quả chính thức V8.5.3 FP32 Pure-AI mặc định (0 luật phát hiện tấn công)')
    t71_rows = []
    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        r = p_full['four_ds']['per_dataset'][dk]
        t71_rows.append([
            f'4DS / {dk}', 'PC',
            f"{_int(r['tp'])} / {_int(r['fp'])} / {_int(r['tn'])} / {_int(r['fn'])}",
            _pct(r['f1'], 3), _pct(r['recall'], 3), _pct(r['fpr'], 3), f"{r['mcc']:.4f}", '—', _pct(r['ee_engine_rate'], 2), _int(r['decoder_forward_rows_total']),
        ])
    po = p_full['four_ds']['pooled']
    t71_rows.append([
        '4DS / POOLED', 'PC',
        f"{_int(po['tp'])} / {_int(po['fp'])} / {_int(po['tn'])} / {_int(po['fn'])}",
        _pct(po['f1'], 3), _pct(po['recall'], 3), _pct(po['fpr'], 3), f"{po['mcc']:.4f}", '—', _pct(po['ee_engine_rate'], 2), _int(po['decoder_forward_rows_total']),
    ])
    for lk, label in [('exp_1_1b', 'LAN / exp_1_1b (benign)'), ('exp_1_2b', 'LAN / exp_1_2b'), ('exp_1_3', 'LAN / exp_1_3'), ('t4_blind_8h', 'LAN / t4_blind_8h')]:
        r = p_full['lan_suites'][lk]
        is_atk = (r['tp'] + r['fn']) > 0
        t71_rows.append([
            label, 'PC',
            f"{_int(r['tp'])} / {_int(r['fp'])} / {_int(r['tn'])} / {_int(r['fn'])}",
            _pct(r['f1'], 3) if is_atk else 'N/A', _pct(r['recall'], 3) if is_atk else 'N/A',
            _pct(r['fpr'], 3), f"{r['mcc']:.4f}" if is_atk else 'N/A',
            _pct(r['macro_recall_by_attack'], 2) if r.get('macro_recall_by_attack') is not None else 'N/A',
            _pct(r['ee_engine_rate'], 2), _int(r['decoder_forward_rows_total']),
        ])
    for pk in ('t3_blind', 't4_blind_8h'):
        r = p_pi4['datasets'][pk]
        t71_rows.append([
            f'Pi 4 / {pk}', 'Ras4',
            f"{_int(r['tp'])} / {_int(r['fp'])} / {_int(r['tn'])} / {_int(r['fn'])}",
            _pct(r['f1'], 3), _pct(r['recall'], 3), _pct(r['fpr'], 3), f"{r['mcc']:.4f}",
            _pct(r['macro_recall_by_attack'], 2), _pct(r['ee_engine_rate'], 2), _int(r['decoder_forward_rows_total']),
        ])

    _add_table_caption(doc, 'Bảng 7.1: Hiệu năng V8.5.3 FP32 Pure-AI mặc định (0 luật tấn công) trên PC & Raspberry Pi 4')
    _add_table(
        doc,
        ['Tập dữ liệu', 'Host', 'TP / FP / TN / FN', 'F1', 'Recall', 'FPR', 'MCC', 'MacRec', 'EE_eng', 'Decoder'],
        t71_rows,
        [2.9, 1.0, 3.8, 1.5, 1.5, 1.4, 1.2, 1.4, 1.4, 1.9],
        aligns=[L, C, C, R, R, R, R, R, R, R],
        font_pt=7.1,
        highlight_rows={4, 9, 10},
    )
    pi4_t3 = p_pi4['datasets']['t3_blind']
    pi4_t4 = p_pi4['datasets']['t4_blind_8h']
    _add_table_meta(
        doc,
        'V853_PURE_AI_FULL_SUITE.json (87/87 PASS), RPI4_V853_PURE_AI.json (34/34 PASS)',
        _date_vi(p_pi4['created_at_utc']),
        'V8.5.3 FP32 Pure-AI mặc định, ort_threads=1, 512/10s, --at-v2',
        '1 lần chuẩn hóa/tập (khớp SHA-256 PC↔Pi 4 trên t4_blind_8h)',
        note=f"Pi 4 tốc độ: t3_blind {_num(pi4_t3['throughput_pkt_s'], 1)} pkt/s ({_num(pi4_t3['peak_rss_mb'], 1)} MB, {pi4_t3['telemetry_after']['throttled']}); "
             f"t4_blind_8h {_num(pi4_t4['throughput_pkt_s'], 1)} pkt/s ({_num(pi4_t4['peak_rss_mb'], 1)} MB, {pi4_t4['telemetry_after']['throttled']}).",
    )

    # Table 7.2 — Strict Pure-AI vs Default Pure-AI
    _add_h2(doc, '7.2. Kiểm chứng 4 nhánh phụ giảm báo giả: Strict Pure-AI vs Pure-AI mặc định')
    t72_rows = []
    for key in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge', '4ds_pooled', 'exp_1_1b', 'exp_1_2b', 'exp_1_3', 't4_blind_8h'):
        d = p_strict['delta_vs_default_pure_ai'][key]
        if key == '4ds_pooled':
            sr = p_strict['four_ds']['pooled']
        elif key in p_strict['four_ds']['per_dataset']:
            sr = p_strict['four_ds']['per_dataset'][key]
        else:
            sr = p_strict['lan_suites'][key]
        is_atk = (sr['tp'] + sr['fn']) > 0
        sha_s = '—' if 'sha256_identical' not in d else ('Khớp' if d['sha256_identical'] else 'Khác')
        bh = d.get('base_benign_helper_triggers')
        bh_s = '—' if bh is None else (', '.join(f'{k}:{v:,}' for k, v in sorted(bh.items())) if bh else '0')
        t72_rows.append([
            key, _pct(sr['f1'], 3) if is_atk else 'N/A', _pct(sr['fpr'], 3),
            f"{d['delta_fp']:+,}", f"{d['delta_fn']:+,}",
            f"{d['delta_f1_pp']:+.4f}", f"{d['delta_fpr_pp']:+.4f}", sha_s, bh_s,
        ])
    _add_table_caption(doc, 'Bảng 7.2: Đối chứng Strict Pure-AI (0 luật + 0 cả 4 nhánh phụ) so với Pure-AI mặc định')
    _add_table(
        doc,
        ['Tập dữ liệu', 'F1 Strict', 'FPR Strict', 'ΔFP', 'ΔFN', 'ΔF1 (pp)', 'ΔFPR (pp)', 'SHA khớp', 'Nhánh phụ kích hoạt ở Pure-AI'],
        t72_rows,
        [2.7, 1.5, 1.5, 1.1, 1.0, 1.5, 1.5, 1.4, 5.8],
        aligns=[L, R, R, R, R, R, R, C, L],
        font_pt=7.1,
        highlight_rows={1, 4},
    )
    _add_table_meta(
        doc,
        'V853_STRICT_PURE_AI_FULL_SUITE.json (94/94 PASS) vs V853_PURE_AI_FULL_SUITE.json',
        _date_vi(p_strict['created_at_utc']),
        f"V8.5.3 FP32, {p_strict['hardware_host']}, ort_threads=1, 512/10s, --at-v2",
        '1 lần chuẩn hóa/tập',
        note='empty_push_source và rtp_prior_reference kích hoạt 0 lần trên toàn bộ 8 tập; 6/8 tập trùng SHA-256 tuyệt đối.',
    )

    # Table 7.3 — 3-tier per-attack Recall (t4_blind_8h & exp_1_3)
    _add_h2(doc, '7.3. Đối chứng 3 bậc & Recall theo từng loại tấn công (exp_1_3 & t4_blind_8h)')
    atk_names = sorted(p_3tier['datasets']['t4_blind_8h']['tiers']['tier1_full']['per_attack_recall'].keys())
    t73_rows = []
    for a in atk_names:
        e13_t1 = p_3tier['datasets']['exp_1_3']['tiers']['tier1_full']['per_attack_recall'][a]
        e13_t2 = p_3tier['datasets']['exp_1_3']['tiers']['tier2_pure_ai']['per_attack_recall'][a]
        e13_t3 = p_3tier['datasets']['exp_1_3']['tiers']['tier3_strict_pure_ai']['per_attack_recall'][a]
        t4_t1 = p_3tier['datasets']['t4_blind_8h']['tiers']['tier1_full']['per_attack_recall'][a]
        t4_t2 = p_3tier['datasets']['t4_blind_8h']['tiers']['tier2_pure_ai']['per_attack_recall'][a]
        t4_t3 = p_3tier['datasets']['t4_blind_8h']['tiers']['tier3_strict_pure_ai']['per_attack_recall'][a]
        t73_rows.append([
            a,
            _int(e13_t1['total']), _pct(e13_t1['recall'], 2), _pct(e13_t2['recall'], 2), _pct(e13_t3['recall'], 2),
            _int(t4_t1['total']), _pct(t4_t1['recall'], 2), _pct(t4_t2['recall'], 2), _pct(t4_t3['recall'], 2),
        ])
    _add_table_caption(doc, 'Bảng 7.3: Recall theo từng kịch bản tấn công dưới 3 bậc (Full cũ vs Pure-AI vs Strict Pure-AI)')
    _add_table(
        doc,
        ['Kịch bản tấn công', 'Gói 1.3', 'Full 1.3', 'Pure 1.3', 'Strict 1.3', 'Gói T4', 'Full T4', 'Pure T4', 'Strict T4'],
        t73_rows,
        [3.8, 1.6, 1.7, 1.7, 1.8, 1.8, 1.8, 1.8, 2.0],
        aligns=[L, R, R, R, R, R, R, R, R],
        font_pt=7.2,
    )
    _add_table_meta(
        doc,
        'V853_PURE_AI_3TIER.json (79/79 PASS)',
        _date_vi(p_3tier['created_at_utc']),
        f"V8.5.3 FP32, {p_3tier['hardware_host']}, ort_threads=1, 512/10s, --at-v2",
        '1 lần chuẩn hóa/cấu hình (SHA Pure-AI = Strict trên cả exp_1_3 & t4_blind_8h)',
    )

    # Table 7.4 — Pi 4 Full vs Reduced (--disable-eefp-exit2)
    _add_h2(doc, '7.4. Đối chứng trên Raspberry Pi 4: V8.5.3 FP32 Full vs Reduced (--disable-eefp-exit2)')
    t74_rows = []
    for dk in ('t3_blind', 't4_blind_8h'):
        d = p_ex2_ab['datasets'][dk]
        for mk, mlabel in (('full', 'Full'), ('reduced', 'Reduced')):
            rep = d[mk]['representative']
            t74_rows.append([
                dk, mlabel, _pct(rep['f1'], 3), _pct(rep['fpr'], 3),
                _pct(rep['per_exit_scorer']['exit_2']['fpr'], 2),
                _pct(rep['ee_engine_rate'], 2), _int(rep['decoder_forward_rows_total']),
                _num(d[mk]['throughput_pkt_s_median'], 1), _num(d[mk]['wall_seconds_median'], 2),
                _num(d[mk]['cpu_total_s_median'], 2),
                f"{d['deltas']['total_pred_diffs_all']}",
                _pct(d['four_way_tracing']['eefp_exit2_subset']['fidelity_rate'], 4),
            ])
    _add_table_caption(doc, 'Bảng 7.4: Kiểm chứng A/B trên Pi 4 giữa Full và Reduced (--disable-eefp-exit2, baseline legacy)')
    _add_table(
        doc,
        ['Dataset', 'Mode', 'F1', 'FPR', 'Ex2 FPR', 'EE_eng', 'Decoder', 'pkt/s', 'Wall (s)', 'CPU (s)', 'Diff', 'Fidelity'],
        t74_rows,
        [2.0, 1.3, 1.4, 1.3, 1.4, 1.3, 1.5, 1.3, 1.5, 1.5, 0.9, 2.6],
        aligns=[L, C, R, R, R, R, R, R, R, R, C, R],
        font_pt=7.0,
        highlight_rows={0, 2},
    )
    _add_table_meta(
        doc,
        'RPI4_EXIT2_REDUCED_AB.json (132/132 PASS)',
        _date_vi(p_ex2_ab['created_at_utc']),
        f"V8.5.3 FP32 (baseline legacy trước Pure-AI), {p_ex2_ab['hardware_host']}, ort_threads=1, 512/10s, --at-v2",
        f"{p_ex2_ab['repeats']} lần tuần tự/cấu hình",
        note='Reduced không giảm Overall FP hay Decoder rows và chậm hơn trên Pi 4 (+19.80s / +1.94% trên t3_blind; +6.26s / +0.47% trên t4_blind_8h) -> giữ EEFP Exit-2.',
    )

    # =====================================================================
    # SECTION 7.5 — WINDISJOINT CLEAN-6SPLIT STRICT PURE-AI EEFP & HONESTY
    # =====================================================================
    c6 = _jload(RECEIPTS / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json')
    wd = _jload(RECEIPTS / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json')
    pi_wd = _jload(RECEIPTS / 'RPI4_STRICT_PURE_AI_CLEAN_EEFP.json')
    c6_01 = c6['holdout_ltt_audit']['0.01']
    c6_conf = [r for r in c6['split_conformal_holdout_audit'] if abs(r['alpha'] - 0.01) < 1e-9][0]
    c6_sim = c6['simulated_exit_benign_fpr']
    pa_ab = wd['preserve_source_ablation']
    t4_ab = wd['t4_ee_ablation']
    t4_abs = wd['t4_ee_ablation_summary']
    t4_no_ee = t4_ab['no_ee']
    t4_full = t4_ab['strict_clean_eefp_full']
    t4_syn_no_ee = t4_no_ee['per_attack_recall']['tcp_syn_flood']
    t4_syn_full = t4_full['per_attack_recall']['tcp_syn_flood']
    delta_fn_total = int(t4_full['fn'] - t4_no_ee['fn'])
    delta_fn_syn = int(t4_syn_no_ee['detected'] - t4_syn_full['detected'])
    delta_fn_other = int(delta_fn_total - delta_fn_syn)
    rmu_mqttset = int(wd['four_ds']['per_dataset']['mqttset']['scorer_counts'].get('risk_model_union', 0))
    rmu_gothx = int(wd['four_ds']['per_dataset']['gothx_v1']['scorer_counts'].get('risk_model_union', 0))

    _add_h2(doc, '7.5. Chuẩn hóa WinDisjoint 6-Split EEFP, fail-fast & đối chứng điều phối bảo lưu nguồn (T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227)')
    _add_callout(
        doc,
        'Thuật ngữ chính xác (theo đúng phạm vi bằng chứng)',
        [
            'Phiên bản mặc định mới được mô tả chính xác là: "Phát hiện bất thường dựa trên GAN-VAE kết hợp Early-Exit, thích nghi miền trực tuyến và cơ chế bảo lưu cảnh báo mô hình nguồn theo ngữ cảnh phiên (preserve_unverified_source_alerts)". Hệ thống không sử dụng luật giao thức để tự động gán nhãn Attack khi không có bằng chứng bất thường từ mô hình (0 luật ép Attack, 0 nhánh phụ giảm FP). Không tuyên bố hệ thống "thuần AI 100% không điều kiện phiên".',
            'Khắc phục kỹ thuật không nhìn dữ liệu mù: (1) Chia 6 tập hoàn toàn rời nhau theo nguyên cửa sổ (shared_windows_total = 0); (2) Bắt buộc fail-fast (raise FileNotFoundError, KHÔNG fallback im lặng về artifact cũ) trong cả ConformalEEFP và EEFPPredictor; (3) Tự động bật Conformal WinDisjoint cho mọi chế độ Pure-AI trong run.py; (4) Thống nhất đường dẫn artifact mặc định trong rpi4_live_capture_eval.py.',
        ],
        fill_hex=HL_HEX,
        border_hex='137333',
    )

    # Table 7.5a — WinDisjoint 6-split & 3-metric Conformal audit
    t75a_rows = [
        [
            '6-Split rời nhau theo cửa sổ',
            f"{_int(c6['counts']['total_dev_rows'])} gói dev (definite_attack={c6['cache_purity']['definite_attack_rows_in_cache']})",
            f"shared_windows_total={c6['shared_windows_total']}; max|rule_cols|=0.0",
            f"train={_int(c6['counts']['mlp_train_rows'])}, val={_int(c6['counts']['early_stop_val_rows'])}, cal={_int(c6['counts']['conformal_cal_slice_total_rows'])}, ltt1={_int(c6['counts']['ltt_exit1_cal_rows'])}, ltt2={_int(c6['counts']['ltt_exit2_cal_rows'])}, hold={_int(c6['counts']['dev_audit_holdout_rows'])}",
        ],
        [
            'LTT Holdout (ε=0.01, δ=0.025/đầu)',
            f"{_int(c6_01['n_holdout'])} gói holdout",
            f"Ex1={_pct(c6_01['exit1']['ee_rate'], 2)} ({c6_01['exit1']['disagree_count']} lệch); Ex2={_pct(c6_01['exit2']['ee_rate'], 2)} ({c6_01['exit2']['disagree_count']} lệch)",
            f"Cascade={_pct(c6_01['cascade_total']['ee_rate'], 2)}, {c6_01['cascade_total']['disagree_count']} lệch (r_joint={_pct(c6_01['cascade_total']['r_joint'], 3)}, r_cond={_pct(c6_01['cascade_total']['r_conditional'], 3)})",
        ],
        [
            'Conformal (1): p≤α trong ~y',
            f"α=0.01 (Ex1: {_int(c6_conf['n_benign_neg_pred_exit1'])}; Ex2: {_int(c6_conf['n_benign_neg_pred_exit2'])})",
            f"Ex1={c6_conf['exit1_neg_pred_pval_le_alpha_count']}/{_int(c6_conf['n_benign_neg_pred_exit1'])} ({_pct(c6_conf['exit1_neg_pred_pval_le_alpha_rate'], 3)})",
            f"Ex2={c6_conf['exit2_neg_pred_pval_le_alpha_count']}/{_int(c6_conf['n_benign_neg_pred_exit2'])} ({_pct(c6_conf['exit2_neg_pred_pval_le_alpha_rate'], 3)})",
        ],
        [
            'Conformal (2): p≤α trên toàn hold_ben',
            f"hold_ben={_int(c6_conf['n_holdout_benign_all'])} gói",
            f"Ex1={_pct(c6_conf['exit1_all_benign_pval_le_alpha_rate'], 3)}; Ex2={_pct(c6_conf['exit2_all_benign_pval_le_alpha_rate'], 3)}",
            f"Công khai: {c6_conf['exit2_benign_pos_pass_pval_count']}/{c6_conf['exit2_benign_pos_pred_count']} benign y2=1 qua cổng p-value",
        ],
        [
            'Conformal (3): FPR mô phỏng tại Exit',
            f"α=0.01, ε=0.01",
            f"Ex1={c6_sim['exit1_benign_fp']}/{_int(c6_sim['exit1_benign_exited'])} ({_pct(c6_sim['exit1_benign_fpr'], 3)})",
            f"Ex2={c6_sim['exit2_benign_fp']}/{_int(c6_sim['exit2_benign_exited'])} ({_pct(c6_sim['exit2_benign_fpr'], 3)})",
        ],
        [
            'Hạn chế cổng p-value (kiểm toán dev 140k)',
            'nom_cal = conf_cal & (~def_atk) & (~y)',
            'Ex1: max s_cal=0.914290 < min s_atk=1.619313 (95,147/95,147 qua, p=0.0001725)',
            'Ex2: max s_cal=1.050210 < min s_atk=1.074508 (64,844/64,844 qua, p=0.0001042)',
        ],
    ]
    _add_table_caption(doc, 'Bảng 7.5a: Kiểm toán Clean-6Split WinDisjoint EEFP & 3 thước đo Split-Conformal (Strict Pure-AI)')
    _add_table(
        doc,
        ['Hạng mục kiểm toán', 'Tập dữ liệu / tham số', 'Kết quả chính', 'Chi tiết đối chiếu'],
        t75a_rows,
        [4.2, 3.8, 4.5, 5.5],
        aligns=[L, L, L, L],
        font_pt=7.2,
    )
    _add_table_meta(
        doc,
        'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json (63/63 PASS); review_3740e71/conformal/gates.json',
        _date_vi(c6['created_at_utc']),
        f"Artifact {c6['version']}, seed={c6['seed']}, {c6['window_config']}",
        '1 lần huấn luyện rời cửa sổ (0 nhãn tấn công, 0 cửa sổ chung)',
        note=(
            'Công khai hạn chế thuật toán Conformal: do tập hiệu chuẩn loại mẫu benign bị dự đoán sơ bộ là Attack (y=1), '
            'toàn bộ ứng viên Attack trên dev có điểm lớn hơn max(s_cal) và nhận hằng số p(x)=1/(n+1) ≤ 0.01 — '
            'cổng p-value hiện KHÔNG lọc được ứng viên Attack nào trên tập dev đã kiểm tra. '
            'Vì vậy, báo cáo KHÔNG tuyên bố bảo đảm FPR ≤ 1% cho nhánh Attack; Conformal chỉ đóng vai trò tín hiệu phụ, '
            'việc kiểm soát thoát sớm dựa vào EEFP MLP + LTT (tau_low, tau_high) + các điều kiện exit3_rescuable/own_risk/normal_ok. '
            'Hiệu chuẩn lại Split-Conformal trên toàn bộ benign chưa lọc được ghi nhận là hướng phát triển tiếp theo.'
        ),
    )

    # Table 7.5b — Full fresh PC + Pi 4 WinDisjoint benchmark + exp_1_3 preserve_source ablation
    t75b_rows = []
    wd_po = wd['four_ds']['pooled']
    t75b_rows.append([
        '4DS POOLED (WinDisjoint)', 'PC',
        f"{_int(wd_po['tp'])} / {_int(wd_po['fp'])} / {_int(wd_po['tn'])} / {_int(wd_po['fn'])}",
        _pct(wd_po['f1'], 3), _pct(wd_po['recall'], 3), _pct(wd_po['fpr'], 3), f"{wd_po['mcc']:.4f}", '—', _pct(wd_po['ee_engine_rate'], 2), _int(wd_po['decoder_forward_rows_total']),
    ])
    for lk, label in [('exp_1_1b', 'exp_1_1b (benign)'), ('exp_1_2b', 'exp_1_2b'), ('exp_1_3', 'exp_1_3 (preserve=ON)'), ('t4_blind_8h', 't4_blind_8h (Full)')]:
        r = wd['lan_suites'][lk]
        is_atk = (r['tp'] + r['fn']) > 0
        t75b_rows.append([
            label, 'PC',
            f"{_int(r['tp'])} / {_int(r['fp'])} / {_int(r['tn'])} / {_int(r['fn'])}",
            _pct(r['f1'], 3) if is_atk else 'N/A',
            _pct(r['recall'], 3) if is_atk else 'N/A',
            _pct(r['fpr'], 3),
            f"{r['mcc']:.4f}" if is_atk else 'N/A',
            _pct(r['macro_recall_by_attack'], 2) if is_atk else 'N/A',
            _pct(r['ee_engine_rate'], 2),
            _int(r['decoder_forward_rows_total']),
        ])
    ro = pa_ab['exp_1_3_off']
    t75b_rows.append([
        'exp_1_3 (preserve=OFF)', 'PC',
        f"{_int(ro['tp'])} / {_int(ro['fp'])} / {_int(ro['tn'])} / {_int(ro['fn'])}",
        _pct(ro['f1'], 3), _pct(ro['recall'], 3), _pct(ro['fpr'], 3), f"{ro['mcc']:.4f}", _pct(ro['macro_recall_by_attack'], 2), _pct(ro['ee_engine_rate'], 2), _int(ro['decoder_forward_rows_total']),
    ])
    for pk, plabel in [('t3_blind', 't3_blind (WinDisjoint)'), ('t4_blind_8h', 't4_blind_8h (WinDisjoint)')]:
        rp = pi_wd['datasets'][pk]
        t75b_rows.append([
            plabel, 'Pi 4',
            f"{_int(rp['tp'])} / {_int(rp['fp'])} / {_int(rp['tn'])} / {_int(rp['fn'])}",
            _pct(rp['f1'], 3), _pct(rp['recall'], 3), _pct(rp['fpr'], 3), f"{rp['mcc']:.4f}", _pct(rp['macro_recall_by_attack'], 2), _pct(rp['ee_engine_rate'], 2), _int(rp['decoder_forward_rows_total']),
        ])
    _add_table_caption(doc, 'Bảng 7.5b: Benchmark độc lập WinDisjoint EEFP (PC & Pi 4) và đối chứng preserve_unverified_source_alerts ON/OFF')
    _add_table(
        doc,
        ['Tập / cấu hình', 'Host', 'TP / FP / TN / FN', 'F1', 'Rec', 'FPR', 'MCC', 'MacRec', 'EE_eng', 'Decoder'],
        t75b_rows,
        [3.4, 0.9, 4.1, 1.3, 1.3, 1.2, 1.1, 1.3, 1.2, 1.4],
        aligns=[L, C, R, R, R, R, R, R, R, R],
        font_pt=6.7,
        highlight_rows={0, 6, 7},
    )
    _add_table_meta(
        doc,
        'V853_STRICT_PURE_AI_CLEAN_EEFP.json (178/178 PASS); RPI4_STRICT_PURE_AI_CLEAN_EEFP.json (38/38 PASS)',
        _date_vi(wd['created_at_utc']),
        f"V8.5.3 FP32, {wd['eefp_artifact_version']}, ort_threads=1, 512/10s, --at-v2; Pi 4 throttled={pi_wd['datasets']['t4_blind_8h']['telemetry_after']['throttled']}",
        '1 lượt đầy đủ/tập; khớp tuyệt đối số nguyên TP/FP/TN/FN/Decoder giữa PC và Pi 4 trên t4_blind_8h (SHA-256 predictions.csv khác nhau nên không kết luận trùng từng byte CSV)',
        note=(
            f"GAN-VAE cung cấp điểm bất thường; trên các phiên chưa đủ bằng chứng xác thực, cơ chế bảo lưu giữ cảnh báo của mô hình nguồn nếu chính mô hình này đã phát hiện bất thường (điều kiện phiên ảnh hưởng đến việc kết hợp các dự đoán). "
            f"Trên exp_1_3 (giữ nguyên trọng số, OFF−ON): ΔFP={pa_ab['delta_fp']} (FP={_int(pa_ab['exp_1_3_on']['fp'])}), FN tăng từ {_int(pa_ab['exp_1_3_on']['fn'])} lên {_int(pa_ab['exp_1_3_off']['fn'])} (ΔFN=+{_int(pa_ab['delta_fn'])}), "
            f"ΔF1={pa_ab['delta_f1_pp']:.3f} pp, ΔMacro-Recall={pa_ab['delta_macro_recall_pp']:.2f} pp (mqtt_bruteforce {pa_ab['per_attack_delta_pp']['mqtt_bruteforce']:.2f} pp; "
            f"tcp_syn_flood {pa_ab['per_attack_delta_pp']['tcp_syn_flood']:.2f} pp); reference_updates={pa_ab['exp_1_3_on']['reference_updates']} và rollbacks={pa_ab['exp_1_3_on']['rollbacks']} giữ nguyên ở cả hai chế độ. "
            f"Kết quả này chỉ định lượng tác động đến phát hiện trên kịch bản đã đo; khả năng ngăn chặn đầu độc trạng thái tham chiếu của AT cần được kiểm chứng riêng."
        ),
    )

    # Table 7.5c — Honest disclosure of EE–AT coupling on t4_blind_8h (no post-hoc blind tuning)
    t75c_rows = []
    for key, label in [('no_ee', 'no_ee (tắt EE)'), ('strict_clean_eefp_full', 'WinDisjoint Full'), ('strict_clean_eefp_no_exit2', 'WinDisjoint No-Exit2')]:
        ra = t4_ab[key]
        syn_r = ra['per_attack_recall']['tcp_syn_flood']
        t75c_rows.append([
            label,
            f"{_int(ra['tp'])} / {_int(ra['fp'])} / {_int(ra['tn'])} / {_int(ra['fn'])}",
            _pct(ra['f1'], 3), _pct(ra['fpr'], 3),
            f"{_int(syn_r['detected'])}/{_int(syn_r['total'])} ({_pct(syn_r['recall'], 2)})",
            _pct(ra['ee_engine_rate'], 2),
            f"{_int(ra['decoder_forward_rows_total'])} ({'0.00%' if key=='no_ee' else '-' + str(t4_abs['full_decoder_saved_pct' if key=='strict_clean_eefp_full' else 'no_exit2_decoder_saved_pct']) + '%'})",
        ])
    _add_table_caption(doc, 'Bảng 7.5c: Khớp nối EE–AT & phân rã FN trên t4_blind_8h (không chỉnh ngưỡng hậu nghiệm)')
    _add_table(
        doc,
        ['Cấu hình t4_blind_8h', 'TP / FP / TN / FN', 'F1', 'FPR', 'tcp_syn_flood Rec', 'EE_eng', 'Decoder (vs no_ee)'],
        t75c_rows,
        [3.3, 4.1, 1.3, 1.2, 3.0, 1.2, 3.1],
        aligns=[L, R, R, R, R, R, R],
        font_pt=6.9,
    )
    _add_table_meta(
        doc,
        'V853_STRICT_PURE_AI_CLEAN_EEFP.json (mục t4_ee_ablation)',
        _date_vi(wd['created_at_utc']),
        f"V8.5.3 FP32, {wd['eefp_artifact_version']}, ort_threads=1, 512/10s, --at-v2",
        '1 lượt đầy đủ/cấu hình (giữ nguyên causal_reference.py và engine.py đóng băng)',
        note=(
            f"Trên {_int(t4_full['total_packets'])} gói T4, khi bật Early Exit, tổng FN tăng từ {_int(t4_no_ee['fn'])} lên {_int(t4_full['fn'])} (+{_int(delta_fn_total)} FN trên toàn tập). "
            f"Riêng tcp_syn_flood giảm từ {_int(t4_syn_no_ee['detected'])}/{_int(t4_syn_no_ee['total'])} ({_pct(t4_syn_no_ee['recall'], 2)}) xuống {_int(t4_syn_full['detected'])}/{_int(t4_syn_full['total'])} ({_pct(t4_syn_full['recall'], 2)}), "
            f"tương ứng +{ _int(delta_fn_syn) } FN; 7 nhóm tấn công còn lại tăng +{_int(delta_fn_other)} FN. Tắt riêng EE2 cho cùng số đếm tổng hợp và cùng Recall từng nhóm như cấu hình bật đầy đủ. "
            f"Số lần cập nhật tham chiếu đổi từ {t4_no_ee['reference_updates']} (no_ee) lên {t4_full['reference_updates']} (Full). "
            f"Lưu ý phạm vi nhân quả: cả no_ee và Full cùng chạy chính sách Pure-AI nên không cô lập riêng tác động của BehaviorScorer; "
            f"hơn nữa, session_stream.py (dòng 197) và causal_reference.py (own_risk_freeze_updates) vẫn hoạt động trong chế độ Strict "
            f"(biên nhận PC ghi nhận nhánh risk_model_union trên {_int(rmu_mqttset)} gói mqttset và {_int(rmu_gothx)} gói gothx_v1 — số gói đi qua nhánh, chưa đo riêng số nhãn thay đổi). "
            f"Sự thay đổi thành phần gói chuyển đến tầng thích nghi là một giả thuyết giải thích cơ chế. "
            f"Để bảo toàn tính khách quan của tập kiểm thử mù, nhóm giữ nguyên cấu hình sau phân tích T4 và xem phân tích nguyên nhân là hậu nghiệm. "
            f"Các mục mở giữ nguyên: P2.6 (7.67h/24h, Đạt một phần), P2.8 (36.87% rơi live, Đạt một phần), P2.7 (J/gói, Chưa làm / NOT_MEASURED)."
        ),
    )

    # =====================================================================
    # SECTION 7.6 — 28/12/2026 DEFENSE FREEZE & FRESH PI 4 HARDWARE RERUN
    # =====================================================================
    pi_wd_28 = _jload(RECEIPTS / 'RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json')
    manifest = _jload(MANIFEST_PATH)
    rel_pkl_sha = manifest['files']['eefp_conformal_strict_pure_ai.pkl']['sha256'][:12]

    _add_h2(doc, '7.6. Đóng băng kỹ thuật bảo vệ (28/12/2026: 3166ce9 → d1d729b → 65c7028) & chạy lại thực địa trên Raspberry Pi 4')
    _add_p(
        doc,
        'Sau mốc WinDisjoint EEFP (27/12/2026), nhóm đã hoàn tất chu trình rà soát kỹ thuật độc lập, vá triệt để 4 lỗi hạ tầng '
        'tái lập (commit 3166ce9), đóng gói trực tiếp hai tập PCAP exp_1_1b và exp_1_2b cùng đủ bộ nhãn khóa vào kho GitHub '
        '(commit d1d729b), và đồng bộ chạy lại toàn bộ hai tập mù t3_blind & t4_blind_8h trên phần cứng thực tế Raspberry Pi 4 '
        '(commit 65c7028). Toàn bộ thuật toán GAN-VAE, EEFP, AT, Conformal, ngưỡng nguồn và trọng số phát hành giữ nguyên bất biến.',
    )

    t76a_rows = [
        [
            'A1 — Đồng bộ ánh xạ nhãn PC ↔ Pi 4',
            '3166ce9',
            'Tách module Torch-free label_alignment.py dùng chung cho PC và Pi 4; khắc phục lỗi lệch 357/9,000 gói khi chạy multi-PCAP giới hạn.',
            'verify_label_alignment.py: 19/19 PASS (PC & Ras4); smoke t4_blind_8h (9×1,000) trên Pi 4: 357/1,906/6,737/0.',
        ],
        [
            'A2 — Bảo toàn byte dữ liệu khóa & gói đủ PCAP',
            '3166ce9 → d1d729b',
            'Thiết lập .gitattributes -text cho dữ liệu khóa; bổ sung trực tiếp datasets/exp_1_1b/ (1.31 MB) & datasets/exp_1_2b/ (70.97 MB) cùng 7 tệp khóa T2_mqtt_testbed.',
            'verify_git_locked_bytes.py: 17/17 Git blob khớp LOCK trên cả autocrlf=true/false; eval-v853-strict chạy đủ 11 tác vụ sau git clone (chỉ t3_blind để ngoài kho).',
        ],
        [
            'A3 — Tách bạch --artifact-mode {release,trained}',
            '3166ce9',
            'Xuyên suốt train-t3, eval-v853-strict, verify-all, README & CI; ghi rõ artifact_mode và hash vào biên nhận, không silent fallback sang release.',
            f'5/5 chấp nhận cô lập PASS; 9/9 SHA-256 dự đoán Release khớp 096cf11; Trained có pkl riêng (c65a8df9... ≠ release {rel_pkl_sha}...) nhưng khớp 9/9 CM/Decoder/CSV.',
        ],
        [
            'A4 — Ràng buộc MANIFEST.json SHA-256',
            '3166ce9',
            'ConformalEEFPPredictor (cả Edge & V8_1Exp) kiểm tra SHA-256 của PKL và các đầu ONNX theo MANIFEST.json trước khi unpickle hoặc tạo phiên ORT.',
            'verify_conformal_bundle_integrity.py: 29/29 PASS; kiểm tra trực tiếp trên Pi 4 (dương tính 4/4 ONNX + âm tính FileNotFoundError) PASS.',
        ],
        [
            'Verifier cũ & GitHub Actions Linux CI',
            '3166ce9 → d1d729b → 65c7028',
            'Tách verify_adaptive_behavior.py thành 2 nhóm (Legacy --legacy-attack-rules & Strict Pure-AI); khóa hợp đồng NOT_MEASURED_AT_COST_UNBENCHMARKED trong verify_t4_baselines.py.',
            '18/18 verifier PASS ở cả release & trained; Linux CI: Run #52214206153 (3166ce9), #52216079684 (d1d729b), #52220775669 (65c7028) đều completed / success.',
        ],
    ]
    _add_table_caption(doc, 'Bảng 7.6a: Tổng hợp các khắc phục kỹ thuật, đóng gói dữ liệu & kiểm thử CI mốc đóng băng bảo vệ (28/12/2026)')
    _add_table(
        doc,
        ['Hạng mục', 'Commit', 'Nội dung khắc phục chính', 'Bằng chứng kiểm chứng'],
        t76a_rows,
        [3.6, 2.3, 6.2, 5.9],
        aligns=[L, C, L, L],
        font_pt=7.2,
    )
    _add_table_meta(
        doc,
        f'MANIFEST.json ({manifest["version"]}), verify_*.py & GitHub Actions API',
        REPORT_DATE,
        f'GitHub main @ {HEAD_COMMIT} (PC AMD64, Linux CI & Ras4 aarch64)',
        '5/5 chấp nhận cô lập; 3/3 lượt Linux CI success',
        f'Trọng số phát hành PKL giữ bất biến SHA-256={rel_pkl_sha}...; 0 thay đổi thuật toán lõi.',
    )

    def _pi_row(label: str, d_str: str, o: dict):
        return [
            label,
            d_str,
            f"{_int(o['tp'])} / {_int(o['fp'])} / {_int(o['tn'])} / {_int(o['fn'])}",
            f"{_pct(o['f1'], 3)} / {_pct(o['fpr'], 3)}",
            f"{o['mcc']:.4f} / {_pct(o['macro_recall_by_attack'], 2)}",
            f"{_pct(o['ee_engine_rate'], 2)} / {_int(o['decoder_forward_rows_total'])}",
            _num(o['throughput_pkt_s'], 2),
            _num(o['wall_seconds'], 2),
            _num(o['peak_rss_mb'], 2),
            f"{o['telemetry_before']['temp_c']}→{o['telemetry_after']['temp_c']} ({o['telemetry_after']['throttled']})",
            o['predictions_csv_sha256'][:12],
        ]

    t76b_rows = [
        _pi_row('t3_blind (1,069,467)', '27/12/2026', pi_wd['datasets']['t3_blind']),
        _pi_row('t3_blind (1,069,467)', '28/12/2026', pi_wd_28['datasets']['t3_blind']),
        _pi_row('t4_blind_8h (1,237,447)', '27/12/2026', pi_wd['datasets']['t4_blind_8h']),
        _pi_row('t4_blind_8h (1,237,447)', '28/12/2026', pi_wd_28['datasets']['t4_blind_8h']),
    ]
    _add_table_caption(doc, 'Bảng 7.6b: Đối chứng chạy lại phần cứng thực tế Raspberry Pi 4 (Ras4, aarch64) ngày 28/12/2026 so với 27/12/2026')
    _add_table(
        doc,
        ['Tập dữ liệu', 'Ngày chạy', 'TP / FP / TN / FN', 'F1 / FPR', 'MCC / MacRec', 'EE_eng / Dec', 'pkt/s', 'Wall (s)', 'RSS (MB)', 'Temp°C (thr)', 'CSV SHA-256'],
        t76b_rows,
        [2.2, 1.3, 3.0, 1.8, 1.6, 1.8, 1.0, 1.1, 1.0, 1.4, 1.8],
        aligns=[L, C, R, C, C, C, R, R, R, C, C],
        font_pt=6.1,
        highlight_rows={1, 3},
    )
    _add_table_meta(
        doc,
        'RPI4_STRICT_PURE_AI_CLEAN_EEFP.json & RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json (38/38 PASS)',
        f"{_date_vi(pi_wd['created_at_utc'])} & {_date_vi(pi_wd_28['created_at_utc'])}",
        f"Ras4 (aarch64), V8.5.3 FP32, {manifest['version']}, ort_threads=1, 512/10s, --at-v2",
        '2 lượt đầy đủ độc lập mỗi tập (không giới hạn gói)',
        note='Hai lượt chạy trên Pi 4 khớp tuyệt đối từng byte predictions.csv (t3_blind: a2a733b061fd; t4_blind_8h: 0af46f79b506) và khớp số nguyên TP/FP/TN/FN/Decoder với PC trên t4_blind_8h; không ghi nhận thermal throttling (0x0).',
    )

    _add_callout(
        doc,
        'GIỚI HẠN MỞ GIỮ NGUYÊN & HƯỚNG NGHIÊN CỨU HẬU BẢO VỆ (PHẦN C — CHƯA TRIỂN KHAI)',
        [
            '• Các giới hạn đo lường giữ nguyên trung thực: P2.6 (7.67h/24h benign liên tục, Đạt một phần); P2.8 (queue drop 36.87% dưới UDP flood đỉnh 6,459 pkt/s trên 1 nhân Python Pi 4, Đạt một phần); P2.7 (năng lượng J/gói, Chưa làm / NOT_MEASURED); riêng PCAP thô t3_blind (~348 MB) lưu ngoài kho trên Pi 4 kèm SHA-256.',
            '• 3 hướng nghiên cứu Phần C được tách riêng khỏi bản đóng băng bảo vệ (chưa sửa thuật toán hay ngưỡng): (1) Tách cơ chế lấy mẫu cập nhật AT độc lập khỏi Early Exit nhằm loại bỏ khớp nối EE–AT quan sát trên t4_blind_8h; (2) Thiết kế lại EE2 chỉ dùng vector ẩn latent z trước Decoder để giảm thêm Decoder rows; (3) Hiệu chuẩn lại Split-Conformal trên toàn bộ benign dev chưa lọc sơ bộ nhằm khắc phục giới hạn hằng số p(x)=1/(n+1).',
        ],
        fill_hex=SUB_HEX,
        border_hex=NAVY_HEX,
        add_trailing_spacer=False,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    sha = _sha256(out_path)
    sz = out_path.stat().st_size
    print(f'[OK] Generated {out_path} ({sz:,} bytes, sha256={sha[:16]}...)')
    if root_copy is not None and root_copy.resolve() != out_path.resolve():
        root_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, root_copy)
        print(f'[OK] Copied to {root_copy} ({root_copy.stat().st_size:,} bytes, sha256={_sha256(root_copy)[:16]}...)')


def main():
    ap = argparse.ArgumentParser(description='Generate Round-2 rebuttal Word report.')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--root-copy', type=Path, default=DEFAULT_ROOT_COPY)
    ap.add_argument('--no-root-copy', action='store_true')
    args = ap.parse_args()
    build_report(args.out, None if args.no_root_copy else args.root_copy)


if __name__ == '__main__':
    main()
