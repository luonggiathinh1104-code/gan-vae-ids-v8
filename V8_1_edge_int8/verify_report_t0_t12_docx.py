# -*- coding: utf-8 -*-
"""Verify generated T0-T12 Word report."""
import argparse
from pathlib import Path
from docx import Document

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _default_docx() -> Path:
    local = EDGE_ROOT / 'outputs' / 'BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx'
    if local.is_file():
        return local
    return REPO_ROOT / 'reports' / 'BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--docx', type=Path, default=_default_docx())
    args = p.parse_args()

    path = args.docx.resolve()
    assert path.is_file() and path.stat().st_size > 50_000, f'Missing or too small docx: {path}'
    doc = Document(str(path))
    full_text = '\n'.join(para.text for para in doc.paragraphs)
    all_cells = '\n'.join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    combined = full_text + '\n' + all_cells
    for marker in (
        'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12',
        't4_blind_8h', 'NOT_MEASURED', '1,243.5', '1,372.6', '99.589%', '6.435%',
        'PR-AUC', 'ROC-AUC', 'SHAP',
        'MCC', 'Balanced Accuracy', 'McNemar', 'Serfling', 'τ_low = -1.0', 'Bảng 1',
        'Always-Attack', 'Macro-Recall', '1.145%–1.523%', '97.89%–97.93%',
        'T0 – T12', '114,809 / 954,658', 'Exp 1.1b', 'Exp 1.2b',
        'Table 1–16', 'Figure1 .. Figure9', 'F1=72.11', '0.985', '0.989',
        'Bảng 3D', 'observe_neural_at', 'Protocol-Cohort AT', '5,593', '18.87%', '18.88%', 'post-guard',
        '11,371', '1,909', 'Bảng P.4', 'Bảng P.5', 'time_tolerance', 'False Alerts', 'nhị thức chính xác',
        '14.84%', '85.16%', '119,052', '2,267', '0 kernel drop', '1.31–1.47s',
        'protocol_routed_cohort_at_plus_guard', '92.66%', '71.72%', '144/222', '146/222', '64.86%', '65.77%', 't4_blind8h_pc_v3_normauc',
        'CausalSocFlowCorrelator', 'Bảng P.6', '0.39/h', '1.91%', '134 flow', '1.291s', '100.00%',
        'Exp 1.3', '194,883', '11.066%', '8.740%', '22.171%', '99.254%', '0.9341',
        '182.33 KiB', '64.59 KiB', 'Bảng P.7', 'Bảng P.8', '97.72%', '58.88%', 'T3-Clean-6Split', '2.446%', '1,239,325',
        'EE_engine', 'EE_scorer', '73.91%', '74.74%', '35.11%', 'valid=False', 'R_conditional=N/A', '≥2 cảnh báo',
        'Bảng 11.2', '943,801', '300,000', '47.90%', '47.67%', '27.02×', '58.4×', '1,000/1,000', 'continuous_stream=False',
        'Bảng P.9', '99.364%', '1.577%', '0-overlap', 'LOCK_v2.json', '33.03%', '28.23%', '18.81%', '8.598%', '25.475%',
        'source_nominal=113/113', 'warming_up=501/630', 'adapted=937/14,786', '90.45s',
        '65.30%', 'chưa tách riêng tác động của việc dùng chung giao diện Wi-Fi',
        '368.0ms', '2,208.1ms', '10,000.0ms', 'chưa loại bỏ hoàn toàn tầng giao thức',
        'Bảng P.10', '933.8', '99.640%', '5.585%', '122,418', '1,699', '6,495', '37.78%', '6,459', '6,943', '118,931', '36.87%', '18.66σ', 'peak_dequeue_rate', '10.149%', '63.717%', '90.095%', 'RPI4_V853_T3_CANONICAL_V2.json', 'exit_bucket_utils.py', 'EXIT2_MARGINAL_ABLATION.json', 'Decision Fidelity', '68.14%', '175,632',
    ):
        assert marker in combined, f'Missing required section/marker: {marker}'
    assert 'PENDING' not in combined, 'Found leftover PENDING marker!'
    for banned in (
        'dẫn đầu tuyệt đối', 'cực kỳ ổn định', 'FPR nổ', 'hoàn toàn khớp', '1.18%–1.50%', 'FPR vọt',
        '72.12%', 'Bước tiếp theo (T7)', 'Table 1–10', 'Table 1–14', 'Table 1–15', 'Figure1 .. Figure8', '8 cặp hình',
        'Cross-domain zero-shot', '89.296%', '21.802%', 'hậu kiểm',
        '93.5%', '47.75%', '98.19%', 'Bảng 13', 'báo cáo ở T0.5',
        'ĐÁNH BẠI HOÀN TOÀN', 'thắng hoàn toàn', '+0.740–0.870s', 'chờ py-spy',
        'Q8_0 (W8A32, ΔFP=0) là lựa chọn tối ưu',
        'bỏ qua tấn công khởi phát ngay trong W1–W5 nên Flow Recall thấp ở Edge',
        '355 warm-up + 1,196',
        'tranh chấp trên cùng card Wi-Fi',
        'TẮT toàn bộ cổng giao thức',
        'trễ tối đa 25.3ms',
        'peak_1s=1,699 pkt/s',
        'Exit-2=100.00% (1,008/1,008)',
        'per-exit t3_blind cần chạy lại',
    ):
        assert banned not in combined, f'Found banned overclaim/contradiction phrase: {banned}'
    import re
    assert not re.search(r'±\s*0\.0(?![0-9])', combined), 'Found single-repeat ± 0.0 instead of (n=1)!'
    # Regression guard: Bảng 4 (T5.1) must have numeric MCC/BalAcc (no N/A) for the 5 ablation rows;
    # Bảng 3A/3C [Unsup+AT] rows must show NOT_MEASURED for unbenchmarked throughput.
    n_unsup_at_checked = 0
    for t in doc.tables:
        if len(t.rows) >= 6 and t.rows[0].cells[0].text.strip() == 'Cấu hình' and 'MCC' in t.rows[0].cells[4].text:
            for r in t.rows[1:6]:
                assert r.cells[4].text.strip() != 'N/A', f'Bảng 4 MCC is N/A for {r.cells[0].text}'
                assert r.cells[5].text.strip() != 'N/A', f'Bảng 4 BalAcc is N/A for {r.cells[0].text}'
        if t.rows and len(t.rows[0].cells) == 10 and 'NN/Mod' in t.rows[0].cells[8].text:
            for r in t.rows[1:]:
                if r.cells[0].text.strip().startswith('[Unsup+AT]'):
                    n_unsup_at_checked += 1
                    assert r.cells[8].text.strip() == 'NOT_MEASURED', f'Expected NOT_MEASURED NN/Mod for {r.cells[0].text}'
                    assert r.cells[9].text.strip() == 'NOT_MEASURED', f'Expected NOT_MEASURED E2E for {r.cells[0].text}'
    assert n_unsup_at_checked == 8, f'Expected 8 [Unsup+AT] rows across Bảng 3A & 3C, got {n_unsup_at_checked}'
    # Regression guard: all figure captions (Hình <num>) must be strictly unique
    fig_ids = []
    for para in doc.paragraphs:
        m_fig = re.match(r'^Hình\s+(\d+(?:\.\d+)?)\b', para.text.strip())
        if m_fig and 'Sơ đồ kiến trúc tổng thể' not in para.text:
            fig_ids.append(m_fig.group(1))
    assert len(fig_ids) == len(set(fig_ids)), f'Duplicate figure numbers found: {fig_ids}'
    for para in doc.paragraphs:
        if '610.4' in para.text:
            low = para.text.lower()
            assert ('thu hồi' in low or 'lỗi thời' in low), f'Unexpected non-retraction 610.4 mention: {para.text}'
    comments = sum(1 for para in doc.paragraphs if 'Nhận xét bảng:' in para.text)
    images = sum(1 for rel in doc.part.rels.values() if 'image' in rel.reltype)
    assert comments >= 20, f'Too few table comments: {comments}'
    assert images >= 14, f'Expected >=14 embedded images, got {images}'
    print(f'[VERIFY DOCX T0-T12 PASS] {path.name} | tables={len(doc.tables)} | images={images} | comments={comments}', flush=True)


if __name__ == '__main__':
    main()
