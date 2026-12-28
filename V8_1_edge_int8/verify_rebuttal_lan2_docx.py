# -*- coding: utf-8 -*-
"""Automated verifier for BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx.

Checks:
  1. All required section codes (3.1–3.7, 4.1–4.3, 5, 6, P1.1–P3.4, Ưu tiên 1/2/3).
  2. Dynamic receipt-backed numeric parity against verified JSON files.
  3. Strict 3-level status counts (20-item table: 17 Đạt / 2 Đạt một phần / 1 Chưa làm;
     Mục 6 table: 13 Đạt / 2 Đạt một phần / 1 Chưa làm).
  4. Anti-regression guards (no W8A8 claimed for Q8_0, no 'chỉ neural + AT',
     no borrowed baseline+AT throughput, NOT_MEASURED present, no fabricated J/gói).
  5. Embedded Figure 3 image and metadata caption under every data table.
  6. Protected archive integrity (immutable PDF & legacy handoff ZIP byte sizes).
  7. No unintended None / NaN tokens inside table cells.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

from docx import Document

EDGE_ROOT = Path(__file__).resolve().parent
WS_ROOT = EDGE_ROOT.parent.parent.parent
_LOCAL_RECEIPTS = EDGE_ROOT.parent / 'reports' / 'receipts'
RECEIPTS = _LOCAL_RECEIPTS if _LOCAL_RECEIPTS.is_dir() else (WS_ROOT / 'GAN_VAE_IDS_V8_GitHub' / 'reports' / 'receipts')
_DOCX_LOCAL = EDGE_ROOT / 'outputs' / 'BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx'
_DOCX_REPO = EDGE_ROOT.parent / 'reports' / 'BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx'
DEFAULT_DOCX = _DOCX_LOCAL if _DOCX_LOCAL.is_file() else _DOCX_REPO

PROTECTED_PDF = EDGE_ROOT / 'outputs' / 'BAO_CAO_SO_SANH_NHAN_XET_GANVAE_IDS_V8.pdf'
PROTECTED_PDF_BYTES = 1493722
PROTECTED_ZIP = WS_ROOT / 'GOI_BAN_GIAO_T0_T12_GANVAE_IDS_V8.zip'
PROTECTED_ZIP_BYTES = 13182607

ALLOWED_3LEVEL = {'Đạt', 'Đạt một phần', 'Chưa làm'}


def _all_text(doc: Document) -> str:
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return '\n'.join(parts)


def _jload(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding='utf-8'))


def verify(docx_path: Path) -> int:
    fails = []
    checks = 0

    def chk(cond: bool, msg: str):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    chk(docx_path.is_file(), f'DOCX missing: {docx_path}')
    if not docx_path.is_file():
        print('[FAIL]', fails[-1])
        return 1

    doc = Document(str(docx_path))
    full_txt = _all_text(doc)

    # 1. Required section codes
    for sec in ['Mục 1.', 'Mục 2.', 'Mục 3.', '3.1.', '3.2.', '3.3.', '3.4.', '3.5.', '3.6.', '3.7.',
                'Mục 4.', '4.1.', '4.2.', '4.3.', 'Mục 5.', 'Mục 6.', 'Mục 7.', '7.1.', '7.2.', '7.3.', '7.4.', '7.5.', '7.6.',
                'Ưu tiên 1', 'Ưu tiên 2', 'Ưu tiên 3']:
        chk(sec in full_txt, f'Missing required section marker: {sec}')
    for idx in ('P1.1', 'P1.2', 'P1.3', 'P1.4', 'P1.5', 'P1.6', 'P1.7',
                'P2.1', 'P2.2', 'P2.3', 'P2.4', 'P2.5', 'P2.6', 'P2.7', 'P2.8', 'P2.9',
                'P3.1', 'P3.2', 'P3.3', 'P3.4'):
        chk(idx in full_txt, f'Missing tracker ID: {idx}')

    # 2. Dynamic numeric parity against receipts
    vu = _jload('V853_UNIFIED_SUITE.json')
    t4 = vu['t4_blind_8h']['configs']['v853_fp32']
    pi_t3 = _jload('RPI4_V853_T3_CANONICAL_V2.json')['datasets']['t3_blind']['configs']
    lv2 = _jload('LIVE_CAPTURE_30MIN_V2_REPORT.json')
    lv1 = _jload('LIVE_CAPTURE_REPORT.json')
    ms = _jload('MULTISEED_E2E_V853.json')['aggregate']
    ex2 = _jload('EXIT2_MARGINAL_ABLATION.json')
    cl = _jload('CLEAN_EE_SERFLING_BENCH.json')
    t3c = _jload('T3_CLEAN_LTT_ABLATION.json')['clean_6split_calibration']['holdout_ltt_audit']['0.01']
    pyspy_bk = _jload('PYSPY_BREAKDOWN_REPORT.json')['buckets_pct']
    p_full = _jload('V853_PURE_AI_FULL_SUITE.json')
    p_strict = _jload('V853_STRICT_PURE_AI_FULL_SUITE.json')
    p_pi4 = _jload('RPI4_V853_PURE_AI.json')
    p_ex2_ab = _jload('RPI4_EXIT2_REDUCED_AB.json')
    c6 = _jload('EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json')
    wd = _jload('V853_STRICT_PURE_AI_CLEAN_EEFP.json')
    pi_wd = _jload('RPI4_STRICT_PURE_AI_CLEAN_EEFP.json')
    pi_wd_28 = _jload('RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json')
    c6_01 = c6['holdout_ltt_audit']['0.01']
    c6_conf = [r for r in c6['split_conformal_holdout_audit'] if abs(r['alpha'] - 0.01) < 1e-9][0]
    pa_ab = wd['preserve_source_ablation']
    t4_no_ee = wd['t4_ee_ablation']['no_ee']
    t4_full = wd['t4_ee_ablation']['strict_clean_eefp_full']
    d_fn_tot = int(t4_full['fn'] - t4_no_ee['fn'])
    d_fn_syn = int(t4_no_ee['per_attack_recall']['tcp_syn_flood']['detected'] - t4_full['per_attack_recall']['tcp_syn_flood']['detected'])
    d_fn_oth = int(d_fn_tot - d_fn_syn)
    rmu_mqttset = int(wd['four_ds']['per_dataset']['mqttset']['scorer_counts'].get('risk_model_union', 0))
    rmu_gothx = int(wd['four_ds']['per_dataset']['gothx_v1']['scorer_counts'].get('risk_model_union', 0))

    required_tokens = [
        '65c7028',
        '3166ce9',
        'd1d729b',
        '17/17',
        'label_alignment.py',
        'MANIFEST.json',
        '52220775669',
        'RPI4_STRICT_PURE_AI_CLEAN_EEFP_20261228.json',
        '357/1,906/6,737/0',
        f"{pi_wd_28['datasets']['t3_blind']['throughput_pkt_s']:.2f}",
        f"{pi_wd_28['datasets']['t3_blind']['peak_rss_mb']:.2f}",
        pi_wd_28['datasets']['t3_blind']['predictions_csv_sha256'][:12],
        f"{pi_wd_28['datasets']['t4_blind_8h']['throughput_pkt_s']:.2f}",
        f"{pi_wd_28['datasets']['t4_blind_8h']['peak_rss_mb']:.2f}",
        pi_wd_28['datasets']['t4_blind_8h']['predictions_csv_sha256'][:12],
        c6['version'],
        f"shared_windows_total={c6['shared_windows_total']}",
        f"{c6_01['cascade_total']['ee_rate']*100:.2f}%",
        f"{c6_conf['exit2_benign_pos_pass_pval_count']}/{c6_conf['exit2_benign_pos_pred_count']}",
        f"{wd['four_ds']['pooled']['f1']*100:.3f}%",
        f"{pa_ab['exp_1_3_off']['f1']*100:.3f}%",
        f"+{pa_ab['delta_fn']:,}",
        f"{pa_ab['delta_f1_pp']:.3f} pp",
        f"reference_updates={pa_ab['exp_1_3_on']['reference_updates']}",
        f"{pi_wd['datasets']['t3_blind']['f1']*100:.3f}%",
        f"{pi_wd['datasets']['t4_blind_8h']['f1']*100:.3f}%",
        f"{t4_no_ee['f1']*100:.3f}%",
        f"{d_fn_tot:,}",
        f"{d_fn_syn:,}",
        f"{d_fn_oth:,}",
        f"{t4_no_ee['reference_updates']}",
        f"{t4_full['reference_updates']}",
        f"{rmu_mqttset:,}",
        f"{rmu_gothx:,}",
        'preserve_unverified_source_alerts',
        'own_risk_freeze_updates',
        'giả thuyết',
        'bảo lưu cảnh báo mô hình nguồn theo ngữ cảnh phiên',
        '0.914290',
        '1.050210',
        '95,147',
        '64,844',
        '0.0001725',
        '0.0001042',
        'KHÔNG lọc được',
        'KHÔNG tuyên bố bảo đảm FPR ≤ 1%',
        f"{p_full['four_ds']['pooled']['f1']*100:.3f}%",
        f"{p_strict['four_ds']['pooled']['f1']*100:.3f}%",
        f"{p_pi4['datasets']['t3_blind']['f1']*100:.3f}%",
        f"{p_pi4['datasets']['t4_blind_8h']['f1']*100:.3f}%",
        f"{p_ex2_ab['datasets']['t3_blind']['full']['wall_seconds_median']:,.2f}",
        f"{p_ex2_ab['datasets']['t3_blind']['reduced']['wall_seconds_median']:,.2f}",
        f"{p_ex2_ab['datasets']['t4_blind_8h']['full']['wall_seconds_median']:,.2f}",
        f"{p_ex2_ab['datasets']['t4_blind_8h']['reduced']['wall_seconds_median']:,.2f}",
        f"{t4['f1']*100:.3f}%",
        f"{t4['fpr']*100:.3f}%",
        f"{t4['fp']:,}",
        f"{t4['decoder_forward_rows_total']:,}",
        '180,561',
        '17.52%',
        f"{pi_t3['fp32']['f1']*100:.3f}%",
        f"{pi_t3['fp32']['per_exit_scorer']['exit_2']['fpr']*100:.2f}%",
        f"{pi_t3['int8_ptq_mixed']['per_exit_scorer']['exit_2']['fpr']*100:.2f}%",
        f"{lv2['reader_arrival_rates']['pkt_ts_peak_1s']:,}",
        f"{lv2['queue_drop_pct']:.2f}%",
        f"{lv2['queue_dropped_packets']:,}",
        f"{lv2['max_queue_depth']:,}",
        f"{pyspy_bk['ONNX Neural & Early-Exit']:.2f}%",
        f"{100.0 - pyspy_bk['ONNX Neural & Early-Exit']:.2f}%",
        f"{pyspy_bk['Protocol & Session Inspection']:.2f}%",
        f"{pyspy_bk['Online Drift Adaptation (AT)']:.2f}%",
        f"{pyspy_bk['I/O & Orchestration']:.2f}%",
        f"{pyspy_bk['Window Feature Extraction']:.2f}%",
        f"{pyspy_bk['PCAP Read & Parsing']:.2f}%",
        f"{lv1['operational_alerts']:,}",
        f"{lv1['packets_emitted']:,}",
        f"{ms['t4_blind_8h']['f1']['mean']*100:.3f}%",
        f"{ms['exp_1_3']['fpr']['mean']*100:.3f}%",
        '18.66σ',
        '35.10%',
        '1.91%',
        '100.0000%',
        str(f"{ex2['datasets']['t4_blind_8h']['four_way_tracing']['eefp_exit2_subset']['count'] + ex2['datasets']['exp_1_3']['four_way_tracing']['eefp_exit2_subset']['count'] + ex2['datasets']['dev_benign_80k']['four_way_tracing']['eefp_exit2_subset']['count']:,}"),
        f"{t3c['exit1']['r_joint']*100:.3f}%",
        f"{cl['part_b_full_t4']['v852_t3_q8_0']['serfling']['wall_seconds']['median']:.2f}",
        f"{cl['part_b_full_t4']['v852_t3_q8_0']['fixed_128']['wall_seconds']['median']:.2f}",
        f"{cl['part_b_full_t4']['v853_fp32']['serfling']['wall_seconds']['median']:.2f}",
        f"{cl['part_b_full_t4']['v853_fp32']['fixed_128']['wall_seconds']['median']:.2f}",
        'NOT_MEASURED',
    ]
    for tok in required_tokens:
        chk(tok in full_txt, f'Missing verified receipt number/token: {tok}')

    # 3. Strict 3-level status counts in Table 2.1 (20 rows) and Table 6.1 (16 rows)
    tbl_20 = None
    tbl_m6 = None
    for tbl in doc.tables:
        if len(tbl.rows) == 21 and tbl.rows[0].cells[0].text.strip() == 'Mã':
            tbl_20 = tbl
        if len(tbl.rows) == 17 and tbl.rows[0].cells[0].text.strip() == 'Nhóm':
            tbl_m6 = tbl
    chk(tbl_20 is not None, 'Missing 20-item Table 2.1')
    chk(tbl_m6 is not None, 'Missing 16-item Table 6.1')

    if tbl_20 is not None:
        st_map = {}
        for r in tbl_20.rows[1:]:
            code = r.cells[0].text.strip()
            st = r.cells[3].text.strip()
            chk(st in ALLOWED_3LEVEL, f'Table 2.1 invalid status for {code}: {st}')
            st_map[code] = st
        chk(sum(1 for v in st_map.values() if v == 'Đạt') == 17, f'Table 2.1 Đạt count != 17: {st_map}')
        chk(sorted(k for k, v in st_map.items() if v == 'Đạt một phần') == ['P2.6', 'P2.8'],
            f'Table 2.1 Đạt một phần mismatch: {st_map}')
        chk([k for k, v in st_map.items() if v == 'Chưa làm'] == ['P2.7'],
            f'Table 2.1 Chưa làm mismatch: {st_map}')

    if tbl_m6 is not None:
        counts = {'Đạt': 0, 'Đạt một phần': 0, 'Chưa làm': 0}
        part_ids, todo_ids = [], []
        for r in tbl_m6.rows[1:]:
            code = r.cells[1].text.strip()
            st = r.cells[3].text.strip()
            chk(st in ALLOWED_3LEVEL, f'Table 6.1 invalid status for {code}: {st}')
            if st in counts:
                counts[st] += 1
            if st == 'Đạt một phần':
                part_ids.append(code)
            if st == 'Chưa làm':
                todo_ids.append(code)
        chk(counts == {'Đạt': 13, 'Đạt một phần': 2, 'Chưa làm': 1}, f'Table 6.1 status counts mismatch: {counts}')
        chk(sorted(part_ids) == ['Mục 3.3', 'P2.6'], f'Table 6.1 partial IDs mismatch: {part_ids}')
        chk(todo_ids == ['P2.7'], f'Table 6.1 todo IDs mismatch: {todo_ids}')

    # 4. Anti-regression guards
    chk('chỉ neural + AT' not in full_txt.lower(), 'Forbidden phrase "chỉ neural + AT" found')
    chk('chống đầu độc at' not in full_txt.lower(), 'Overstated phrase "chống đầu độc AT" found')
    chk('mất tín hiệu own_risk_freeze_updates' not in full_txt.lower(), 'Inaccurate causal claim "mất tín hiệu own_risk_freeze_updates" found')
    txt_no_neg_fpr = full_txt.replace('KHÔNG tuyên bố bảo đảm FPR ≤ 1%', '').replace('không tuyên bố bảo đảm FPR ≤ 1%', '')
    chk('bảo đảm fpr ≤ 1%' not in txt_no_neg_fpr.lower() and 'bảo đảm fpr <= 1%' not in txt_no_neg_fpr.lower(),
        'Overstated Conformal Attack-branch FPR <= 1% guarantee claim found')
    chk('thuần ai 100% không điều kiện phiên' not in full_txt.replace('Không tuyên bố hệ thống "thuần AI 100% không điều kiện phiên"', '').lower(),
        'Overstated "thuần AI 100% không điều kiện phiên" claim found')
    # Allow explicit negation "không gọi là W8A8" while forbidding asserting Q8_0 IS W8A8
    txt_clean = full_txt.replace('không gọi là W8A8', '').replace('Không gọi là W8A8', '')
    chk('W8A8' not in txt_clean, 'Forbidden W8A8 claim found outside explicit negation')
    chk('47,717' not in full_txt and '47,272' not in full_txt and '44,773' not in full_txt and '42,095' not in full_txt,
        'Borrowed baseline+AT throughput value found in document')
    chk('J/gói' in full_txt and 'NOT_MEASURED' in full_txt, 'Missing explicit J/gói NOT_MEASURED disclosure')

    # 5. Embedded Figure 3 image & metadata check under every data table
    with zipfile.ZipFile(str(docx_path), 'r') as zf:
        media = [n for n in zf.namelist() if n.startswith('word/media/')]
    chk(len(media) >= 1, f'Expected >=1 embedded image (Figure 3), found {len(media)}')

    # Check every non-callout table (rows >= 2) has a metadata paragraph immediately after it in XML body
    body_children = list(doc.element.body)
    tbl_checked = 0
    for idx, el in enumerate(body_children):
        if el.tag.endswith('}tbl'):
            rows = el.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr')
            if len(rows) >= 2:
                tbl_checked += 1
                next_txt = ''
                if idx + 1 < len(body_children):
                    next_txt = ''.join(body_children[idx + 1].itertext())
                chk('Nguồn:' in next_txt and 'Ngày đo:' in next_txt and 'Số lần lặp:' in next_txt,
                    f'Data table #{tbl_checked} missing metadata caption (got: {next_txt[:80]!r})')
    chk(tbl_checked >= 12, f'Expected >=12 data tables checked for metadata, got {tbl_checked}')

    # 5b. No standalone manual page-break elements (use w:pageBreakBefore on headings to prevent blank pages)
    ns_w = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    manual_breaks = [br for br in doc.element.body.iter(f'{ns_w}br') if br.get(f'{ns_w}type') == 'page']
    chk(len(manual_breaks) == 0, f'Found {len(manual_breaks)} standalone <w:br w:type="page"/> elements (risk of blank pages)')

    # 6. No unintended None / NaN tokens in table cells
    for ti, tbl in enumerate(doc.tables):
        for ri, row in enumerate(tbl.rows):
            for ci, cell in enumerate(row.cells):
                t = cell.text.strip()
                chk('NaN' not in t and t != 'None', f'Unexpected NaN/None in table {ti} ({ri},{ci}): {t!r}')

    # 7. Protected files integrity (verified when running inside full research workspace)
    if not _LOCAL_RECEIPTS.is_dir():
        chk(PROTECTED_PDF.is_file() and PROTECTED_PDF.stat().st_size == PROTECTED_PDF_BYTES,
            f'Protected PDF altered or missing: {PROTECTED_PDF}')
        chk(PROTECTED_ZIP.is_file() and PROTECTED_ZIP.stat().st_size == PROTECTED_ZIP_BYTES,
            f'Protected legacy ZIP altered or missing: {PROTECTED_ZIP}')

    if fails:
        print(f'[FAIL] {docx_path.name}: {len(fails)}/{checks} checks FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {docx_path.name}: {checks}/{checks} checks PASSED (tables_with_meta={tbl_checked}, media={len(media)})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify Round-2 rebuttal Word report.')
    ap.add_argument('--docx', type=Path, default=DEFAULT_DOCX)
    args = ap.parse_args()
    sys.exit(verify(args.docx))


if __name__ == '__main__':
    main()
