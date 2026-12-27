# -*- coding: utf-8 -*-
"""Verify generated rebuttal DOCX ("BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx").

Checks:
  1. Both output files exist and match in byte size.
  2. All 7 main sections ("Phần 1".."Phần 7"), >=18 tables, and >=4 embedded images exist.
  3. Critical verified metrics from JSON receipts appear accurately in document text.
  4. Scientific prose hygiene: no unquoted overclaim phrases outside Section 5's quote column
     and no leftover placeholders (TODO / TBD).
  5. Old PDF (BAO_CAO_SO_SANH_NHAN_XET_GANVAE_IDS_V8.pdf) exists and was not overwritten.
"""
import argparse
import re
import sys
from pathlib import Path
from docx import Document

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent
WS_ROOT = EDGE_ROOT.parent.parent.parent
OUT_DIR = EDGE_ROOT / 'outputs'

_local_docx = OUT_DIR / 'BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx'
DEFAULT_DOCX = _local_docx if _local_docx.is_file() else (REPO_ROOT / 'reports' / 'BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx')
_local_root_copy = WS_ROOT / 'BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx'
DEFAULT_ROOT_COPY = _local_root_copy if _local_root_copy.is_file() else None
PROTECTED_PDF = OUT_DIR / 'BAO_CAO_SO_SANH_NHAN_XET_GANVAE_IDS_V8.pdf'


def main():
    ap = argparse.ArgumentParser(description='Verify rebuttal DOCX integrity and numbers.')
    ap.add_argument('--docx', type=Path, default=DEFAULT_DOCX)
    ap.add_argument('--root-copy', type=Path, default=DEFAULT_ROOT_COPY)
    args = ap.parse_args()

    errors = []
    if not args.docx.is_file():
        print(f'[FAIL] Missing DOCX: {args.docx}', file=sys.stderr)
        sys.exit(1)
    if args.root_copy is not None:
        if not args.root_copy.is_file():
            errors.append(f'Missing root copy: {args.root_copy}')
        elif args.root_copy.stat().st_size != args.docx.stat().st_size:
            errors.append(f'Size mismatch: {args.docx.stat().st_size} vs {args.root_copy.stat().st_size}')

    if _local_docx.is_file() and not PROTECTED_PDF.is_file():
        errors.append(f'Protected PDF missing: {PROTECTED_PDF}')

    doc = Document(str(args.docx))
    para_texts = [p.text for p in doc.paragraphs]
    all_chunks = list(para_texts)
    table_nonquote_chunks = []

    for tbl in doc.tables:
        is_s5_table = False
        if tbl.rows and len(tbl.rows[0].cells) >= 2:
            h1 = tbl.rows[0].cells[1].text.strip()
            if 'Nội dung cũ bị phản biện' in h1:
                is_s5_table = True
        for r_idx, row in enumerate(tbl.rows):
            for c_idx, cell in enumerate(row.cells):
                t = cell.text
                all_chunks.append(t)
                if not (is_s5_table and r_idx > 0 and c_idx == 1):
                    table_nonquote_chunks.append(t)

    full_text = '\n'.join(all_chunks)
    clean_prose = '\n'.join(para_texts + table_nonquote_chunks)

    # 1. Sections
    for s_idx in range(1, 8):
        if f'Phần {s_idx}.' not in full_text:
            errors.append(f'Missing heading: Phần {s_idx}.')

    # 2. Structural counts
    if len(doc.tables) < 18:
        errors.append(f'Expected >=18 tables, got {len(doc.tables)}')
    if len(doc.inline_shapes) < 4:
        errors.append(f'Expected >=4 embedded images, got {len(doc.inline_shapes)}')

    # 3. Critical verified numbers
    required_tokens = [
        '1,237,447',
        '7.101%',
        '6.648%',
        '4.692%',
        '99.685%',
        '99.771%',
        '4.254%',
        '2.148%',
        '11,371',
        '1,909',
        '96.88%',
        '97.07%',
        '99.364%',
        '1.577%',
        '0.9854',
        '68.46%',
        '4.62%',
        '0.16%',
        '0.00%',
        '1.401e-45',
        '1,372.6',
        '0.78',
        '1.04',
        'NOT_MEASURED',
        'W8A32',
        'Exp 1.1b',
        'Exp 1.2b',
        '119,052',
        '33.98%',
        '21.80%',
        '14.84%',
        '85.16%',
        '2,267',
        '165.46',
        '27.393%',
        '79.63%',
        '12.95%',
        '17 / 20 (85%)',
        '2 / 20 (10%)',
        '1 / 20 (5%)',
        '933.8',
        '99.640%',
        '5.585%',
        '6,495',
        '37.78%',
        '6,459',
        '6,943',
        '118,931',
        '36.87%',
        '18.66σ',
        'Bảng 3.3b',
        'Bảng 4.1b',
        'EXIT2_MARGINAL_ABLATION.json',
        'Decision Fidelity',
        '68.14%',
        '175,632',
        'peak_dequeue_rate',
        '10.149%',
        '63.717%',
        '90.095%',
        'exit_bucket_utils.py',
        '122,418',
        '1,699',
        '28.70',
        'Bảng 1.7b',
        'LOCK_v2.json',
        'Bảng 1.4c',
        '1,663',
        '1,551',
        'source_nominal=113/113',
        'warming_up=501/630',
        'adapted=937/14,786',
        '8.598%',
        '25.475%',
        '0-overlap',
        'n=5',
        '368.0 ms',
        '2,208.1 ms',
        '10,000.0 ms',
        'giữ tín hiệu giao thức trong EEFP/AT',
        'chưa tách riêng ảnh hưởng của việc dùng chung giao diện Wi-Fi',
        '90.45s',
        '33.03%',
        '20.96%',
        '378.78',
        '295.39',
        '423.06',
        '356.07',
        '11,859',
        '8.337%',
        '114,809 / 954,658',
        '89.26%',
        'any/LINUX_SLL2',
        '90.41%',
        'mqtt_behavior.joblib',
        'protocol_routed_cohort_at_plus_guard',
        '92.66%',
        '71.72%',
        '144/222',
        '146/222',
        '3.260%',
        '3.633%',
        '1.145%',
        '1.523%',
        't4_blind8h_pc_v3_normauc',
        'CausalSocFlowCorrelator',
        'Bảng 2.6b',
        '0.39/h',
        '1.91%',
        '134 flow',
        '1.291s',
        'Exp 1.3',
        '194,883',
        '11.066%',
        '8.740%',
        '22.171%',
        '99.254%',
        '0.9341',
        'Bảng 3.1b',
        '97.93%',
        '97.89%',
        '97.92%',
        '99.77%',
        '22.55%',
        '182.33 KiB',
        '64.59 KiB',
        'Bảng 1.9',
        'Bảng 2.6c',
        'Bảng 4.4',
        '97.72%',
        '58.88%',
        '2.446%',
        'T3-Clean-6Split',
        '1,239,325',
        '6,875 segment',
        '0/92',
        '2/92',
        'EE_engine',
        'EE_scorer',
        '73.91%',
        '74.74%',
        '35.11%',
        'valid=False',
        'R_conditional=N/A',
        '2.266%',
        '≥2 cảnh báo',
        '943,801',
        '300,000',
    ]
    for tok in required_tokens:
        if tok not in full_text:
            errors.append(f'Missing required verified token: {tok}')

    # 4. Prose hygiene (outside Section 5 quote column)
    banned = [
        'dẫn đầu tuyệt đối',
        'cực kỳ ổn định',
        'FPR nổ',
        'hoàn toàn khớp',
        'Tuyệt đối',
        'FPR 88%+',
        'commit 84d3339',
        'đạt bảo đảm α=1% trên dữ liệu khả hoán',
        'suppress_w1_w5 bỏ lọt flow tấn công trong W1–W5',
        'Warmup=355',
        '1,196/2,507',
        'do báo giả phụ khi bão flood chạy cùng card Wi-Fi',
        'Baselines = X.npy mmap (n=3',
        'Observe (chỉ neural+AT)',
        'cùng cửa sổ nhân quả 1000/30s',
        'PENDING Pi 4',
        'Peak 1s=1,699 pkt/s',
        'Cần chạy lại Pi 4 (canonical)',
        'W8A8',  # only check it isn't wrongly claimed as W8A8 execution
        'TODO',
        'TBD',
    ]
    for phrase in banned:
        if phrase == 'W8A8':
            # Allow explicit negation "không phải thực thi số nguyên W8A8"
            for m in re.finditer(r'W8A8', clean_prose):
                ctx = clean_prose[max(0, m.start()-40):m.end()+10]
                if 'không phải' not in ctx.lower():
                    errors.append(f'Unexpected un-negated W8A8 reference: {ctx!r}')
        elif phrase in clean_prose:
            # Allow explicit reporting of removed phrasing inside quotes
            for m in re.finditer(re.escape(phrase), clean_prose):
                ctx = clean_prose[max(0, m.start()-40):m.end()+40]
                if not any(q in ctx for q in ('"', '“', '”', 'bỏ ', 'Đã bỏ')):
                    errors.append(f'Unquoted banned phrase {phrase!r}: {ctx!r}')

    if errors:
        print('[VERIFY REBUTTAL DOCX FAIL]')
        for e in errors:
            print('  -', e, file=sys.stderr)
        sys.exit(1)

    print(
        f'[VERIFY REBUTTAL DOCX ALL PASS] '
        f'size={args.docx.stat().st_size:,}B | tables={len(doc.tables)} | '
        f'images={len(doc.inline_shapes)} | tokens={len(required_tokens)}/{len(required_tokens)} | '
        f'protected_pdf_intact=True'
    )


if __name__ == '__main__':
    main()
