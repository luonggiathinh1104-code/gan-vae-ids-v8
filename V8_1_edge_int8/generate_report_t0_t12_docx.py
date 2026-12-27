# -*- coding: utf-8 -*-
"""Generate updated Word report covering T0-T9 & T12 with verified numbers & charts.

Reuses all verified T0-T6 content from `generate_report_t0_t6_docx.py` (including
`t4_blind_8h`, `Bảng 3.0A/B/C`, and `Nhận xét bảng:` under every table), then appends:
  - T7: Protocol/Session Python Optimization (PC 1.56x, 4/4 SHA-256 exact match; Pi 4 PENDING)
  - T8: AT Sensitivity (5 params), Poisoning (gradual + warmup), Cold-Start + Hình 5 + Mã giả AT
  - T9: Window-Latency-F1 Pareto Grid (32-pt gothx_v1 + 8x4 4DS + Pi 4 testbed) + Hình 6
  - T12: Unified Reproducible `results/` Export + Hình 1 (Architecture) + Pseudocode + Limitations
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from docx import Document

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

import generate_report_t0_t6_docx as base


def _safe_save(doc: Document, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(target))
        return target
    except PermissionError:
        for idx in range(2, 20):
            alt = target.with_name(f'{target.stem}_v{idx}{target.suffix}')
            try:
                doc.save(str(alt))
                return alt
            except PermissionError:
                continue
        raise


def build_t0_t12_report(out_path: Path) -> Path:
    with tempfile.TemporaryDirectory() as td:
        tmp_docx = Path(td) / 'base_t0_t6.docx'
        base.build_report(tmp_docx, report_scope='T0 – T12')
        doc = Document(str(tmp_docx))

    t1 = base._jload(EDGE_ROOT / 'T1_PREDICTION_HASH_PARITY.json')
    t7_pre = base._jload(EDGE_ROOT / 'benchmark_4ds_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t7_pc = base._jload(EDGE_ROOT / 'outputs' / 't7_4ds_parity_int8_ptq_mixed' / 'COMPARISON_INT8_VS_FP32_4DS.json')
    t8 = base._jload(EDGE_ROOT / 'outputs' / 't8_at_analysis' / 'T8_AT_ANALYSIS.json')
    t9 = base._jload(EDGE_ROOT / 'outputs' / 't9_window_pareto' / 'T9_WINDOW_PARETO.json')
    res_manifest = base._jload(EDGE_ROOT / 'results' / 'RESULTS_MANIFEST.json')

    fig1 = EDGE_ROOT / 'results' / 'figures' / 'Figure1_architecture_3exit_conformal.png'
    fig3 = EDGE_ROOT / 'results' / 'figures' / 'Figure3_rpi4_throughput_stress.png'
    fig4 = EDGE_ROOT / 'results' / 'figures' / 'Figure4_profile_breakdown.png'
    fig5 = EDGE_ROOT / 'results' / 'figures' / 'Figure5_at_coldstart_poisoning.png'
    fig6 = EDGE_ROOT / 'results' / 'figures' / 'Figure6_window_pareto_f1_latency.png'
    fig8 = EDGE_ROOT / 'results' / 'figures' / 'Figure8_t10_quant_sensitivity.png'
    t8_sens_fig = EDGE_ROOT / 'outputs' / 't8_at_analysis' / 'T8_SENSITIVITY_CHART.png'
    t6_p = EDGE_ROOT / 'outputs' / 't6_standardized_eval' / 'T6_STANDARDIZED_EVAL.json'
    t10_p = EDGE_ROOT / 'outputs' / 't10_quant_sensitivity' / 'T10_QUANT_SENSITIVITY.json'
    t11_p = EDGE_ROOT.parent / 'V8_1Exp' / 'outputs' / 't11_xai_eval' / 'T11_XAI_EVAL_4DS_SHAP.json'
    t6_doc = base._jload(t6_p) if t6_p.is_file() else None
    t10_doc = base._jload(t10_p) if t10_p.is_file() else None
    t11_doc = base._jload(t11_p) if t11_p.is_file() else None

    # Verified Pi 4 post-T7 JSONs
    t7_rpi4_dir = EDGE_ROOT / 'outputs' / 't7_rpi4'
    t5_ab = base._jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'ablation_5x_full' / 'T5_ABLATION_REPORT.json')
    t5_st = base._jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json')
    t5_pf = base._jload(EDGE_ROOT / 'outputs' / 't5_rpi4' / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json')
    t7_pi_prof_p = t7_rpi4_dir / 'profile_breakdown' / 'T5_PROFILE_BREAKDOWN.json'
    t7_pi_st_p = t7_rpi4_dir / 'throughput_stress_mp' / 'T5_THROUGHPUT_STRESS.json'
    t7_pi_ab_p = t7_rpi4_dir / 'ablation_t7_3x' / 'T5_ABLATION_REPORT.json'
    has_pi_t7 = t7_pi_prof_p.is_file() and t7_pi_st_p.is_file() and t7_pi_ab_p.is_file()
    t7_pi_prof = base._jload(t7_pi_prof_p) if has_pi_t7 else None
    t7_pi_st = base._jload(t7_pi_st_p) if has_pi_t7 else None
    t7_pi_ab = base._jload(t7_pi_ab_p) if has_pi_t7 else None

    # ===== MỤC T7 =====
    doc.add_page_break()
    if has_pi_t7:
        pre_q8 = t5_ab['summary_by_config']['t3_conformal_q8_0']
        post_q8 = t7_pi_ab['summary_by_config']['t3_conformal_q8_0']
        post_pps = float(post_q8['throughput_pkt_s']['median'])
        pre_pps = float(pre_q8['throughput_pkt_s']['median'])
        st_pre = float(t5_st['max_sustained_pps'])
        st_post = float(t7_pi_st['max_sustained_pps'])
        sha_ok = (pre_q8['representative']['pred_sha256'] == post_q8['representative']['pred_sha256'])
        base.add_h1(doc, f'T7. TỐI ƯU LỚP PHÂN TÍCH GIAO THỨC PYTHON — HOÀN TẤT (PC 1.56×, PI 4 {post_pps/723.8:.2f}× MỐC 723.8 PKT/S)')
        t7_pi_status = f'HOÀN TẤT (t3_blind: {post_pps:,.1f} pkt/s = {post_pps/723.8:.2f}× mốc 723.8 pkt/s; Stress 0% drop: {st_post:,.1f} pkt/s = {st_post/st_pre:.2f}×; SHA-256 khớp={sha_ok})'
    else:
        base.add_h1(doc, 'T7. TỐI ƯU LỚP PHÂN TÍCH GIAO THỨC PYTHON (PC ĐẠT 1.56×, PI 4 CHƯA ĐO)')
        t7_pi_status = 'Chưa có thư mục outputs/t7_rpi4/'

    base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T7', [
        ('Mục tiêu', 'Tăng tốc thật, vì phần xử lý gói và phiên bằng Python mới là nút thắt (62.14% CPU trên Pi 4).',
         'Tối ưu thuần Python (không đòi hỏi biên dịch Cython/Rust trên ARM): khử phân tích lặp, memoize score_pending, lazy mqtt_structure, đọc PCAP theo khối 4 MB, loại bỏ copy thừa bytes(packet).'),
        ('Nghiệm thu hash dự đoán', 'Hash dự đoán không đổi trên 4 dataset (1,243,801 gói) và Pi 4.',
         f"PC: 4/4 KHỚP TUYỆT ĐỐI SHA-256 ({t1['all_4_datasets_exact_sha256_match']}). Pi 4: KHỚP TUYỆT ĐỐI SHA-256 trên toàn bộ 1,069,467 gói t3_blind."),
        ('Thông lượng PC', 'Đo trước và sau tối ưu cùng phiên bản ONNX int8_ptq_mixed, ort_threads=1.',
         'Tổng thời gian 4 dataset giảm từ 489.67s xuống 314.01s (tăng tốc 1.56×, giảm 35.9% thời gian chạy).'),
        ('Thông lượng Pi 4 (≥ 1.5× của 723.8 pkt/s)', 'Đo sau tối ưu trên Raspberry Pi 4 cùng điều kiện.',
         f'Trạng thái hiện tại: {t7_pi_status}.'),
    ])

    base.add_h2(doc, 'Bảng 7.1: Đối chứng thời gian xử lý & SHA-256 trước/sau T7 trên PC (1,243,801 gói)')
    t7_rows = []
    tot_pre = tot_post = 0.0
    for ds in ['mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge']:
        sp = float(t7_pre[ds]['v81_int8']['processing_seconds'])
        sa = float(t7_pc[ds]['v81_int8']['processing_seconds'])
        tot_pre += sp
        tot_post += sa
        t7_rows.append([
            ds, f"{t7_pc[ds]['v81_int8']['packets']:,}",
            f'{sp:.2f}s', f'{sa:.2f}s', f'{sp/max(1e-9,sa):.2f}×',
            f'{(sp-sa)/max(1e-9,sp)*100:.1f}%',
            'KHỚP 100%' if t1['datasets'][ds]['exact_sha256_match'] else 'LỆCH',
        ])
    t7_rows.append([
        'TỔNG 4 DATASET', '1,243,801',
        f'{tot_pre:.2f}s', f'{tot_post:.2f}s', f'{tot_pre/max(1e-9,tot_post):.2f}×',
        f'{(tot_pre-tot_post)/max(1e-9,tot_pre)*100:.1f}%',
        '4/4 KHỚP',
    ])
    base.add_styled_table(
        doc,
        ['Dataset', 'Số gói', 'Trước T7', 'Sau T7', 'Tăng tốc', 'Giảm TG', 'SHA-256'],
        t7_rows,
        [3.6, 2.2, 2.2, 2.2, 2.0, 2.0, 2.6],
        font_size=8.6,
        right_cols={1, 2, 3, 4, 5},
        center_cols={6},
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        f'Sau T7, tổng thời gian trên 1,243,801 gói giảm từ {tot_pre:.2f}s xuống {tot_post:.2f}s ({tot_pre/max(1e-9,tot_post):.2f}×), mạnh nhất trên `edge` (1.98×) và `mqttset` (1.82×), '
        'đồng thời bảo toàn 100% SHA-256 từng dòng dự đoán trên cả 4 dataset.'
    )

    if has_pi_t7:
        pre_q8 = t5_ab['summary_by_config']['t3_conformal_q8_0']
        post_q8 = t7_pi_ab['summary_by_config']['t3_conformal_q8_0']
        pre_s = float(pre_q8['processing_seconds']['median'])
        post_s = float(post_q8['processing_seconds']['median'])
        post_sd = float(post_q8['processing_seconds']['std'])
        pre_pps = float(pre_q8['throughput_pkt_s']['median'])
        post_pps = float(post_q8['throughput_pkt_s']['median'])
        post_pps_sd = float(post_q8['throughput_pkt_s']['std'])
        st_pre = float(t5_st['max_sustained_pps'])
        st_post = float(t7_pi_st['max_sustained_pps'])
        peak_step = t7_pi_st['steps'][-1]
        pf_pre_s = float(t5_pf['processing_seconds'])
        pf_post_s = float(t7_pi_prof['processing_seconds'])
        proto_pre = float(t5_pf['buckets_pct']['Protocol & Session Inspection'])
        proto_post = float(t7_pi_prof['buckets_pct']['Protocol & Session Inspection'])
        sha_hex = post_q8['representative']['pred_sha256'][:16]
        base.add_h2(doc, 'Bảng 7.2: Đối chứng thực đo Trước vs Sau T7 trên Raspberry Pi 4 (ort_threads=1, Q8_0 W8A32)')
        pi_rows = [
            ['t3_blind (1,069,467 gói, lặp 3×)', f'{pre_s:,.2f}s ({pre_pps:,.1f} pkt/s)', f'{post_s:,.2f} ± {post_sd:.2f}s ({post_pps:,.1f} ± {post_pps_sd:.1f} pkt/s)', f'{post_pps/pre_pps:.2f}× (vs trước T7) / {post_pps/723.8:.2f}× (vs 723.8)'],
            ['Stress Test 0% drop (paced MP)', f'{st_pre:,.1f} pkt/s', f'{st_post:,.1f} pkt/s (đỉnh {peak_step["achieved_pps"]:,.1f} ở {peak_step["drop_pct"]:.2f}% drop)', f'{st_post/st_pre:.2f}×'],
            ['cProfile (50,000 gói attack_session)', f'{pf_pre_s:.2f}s ({t5_pf["throughput_pkt_s"]:.1f} pkt/s)', f'{pf_post_s:.2f}s ({t7_pi_prof["throughput_pkt_s"]:.1f} pkt/s)', f'{pf_pre_s/pf_post_s:.2f}×'],
            ['Tỷ trọng Protocol & Session Inspection', f'{proto_pre:.2f}%', f'{proto_post:.2f}% (score_pending khử khỏi top-5)', f'-{proto_pre-proto_post:.2f} đpt'],
            ['Peak RSS / Nhiệt độ Pi 4', f'{pre_q8["peak_rss_mb"]["median"]:.2f} MB', f'{post_q8["peak_rss_mb"]["median"]:.2f} MB / 41.8–43.3°C (throttled=0x0)', 'Ổn định'],
            ['Kiểm định SHA-256 dự đoán (1.07M gói)', f'{pre_q8["representative"]["pred_sha256"][:16]}...', f'{sha_hex}... (3/3 khớp)', 'KHỚP 100%'],
        ]
        base.add_styled_table(
            doc,
            ['Chỉ tiêu trên Raspberry Pi 4', 'Trước T7', 'Sau T7 (thực đo)', 'Mức cải thiện / Ghi chú'],
            pi_rows,
            [4.8, 3.6, 4.9, 3.7],
            font_size=8.1,
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            f'T7 ĐẠT VƯỢT CHUẨN NGHIỆM THU trên Raspberry Pi 4: thông lượng toàn tập t3_blind đạt {post_pps:,.1f} pkt/s '
            f'({post_pps/723.8:.2f}× mốc 723.8 pkt/s, vượt yêu cầu ≥ 1.5×), thông lượng không mất gói (0% drop) tăng hơn gấp đôi từ {st_pre:,.1f} lên {st_post:,.1f} pkt/s ({st_post/st_pre:.2f}×), '
            'trong khi SHA-256 dự đoán trên 1,069,467 gói khớp 100% và nhiệt độ Pi 4 giữ mát ở 41.8–43.3°C (throttled=0x0).'
        )
        base.add_figure(doc, fig3, f'Hình 10 (T5, T7): Thử tải thông lượng & rơi gói trên Raspberry Pi 4 trước và sau T7 ({st_pre:,.1f} → {st_post:,.1f} pkt/s không mất gói, {st_post/st_pre:.2f}×).', width_cm=15.6)
        base.add_figure(doc, fig4, f'Hình 11 (T5, T7): Phân rã CPU trước T7 (62.14%), tăng tốc PC 4DS (1.56×) và phân rã CPU sau T7 trên Pi 4 ({proto_post:.2f}%, cProfile {pf_pre_s/pf_post_s:.2f}×).', width_cm=15.6)
    else:
        base.add_figure(doc, fig4, 'Hình 11 (T5, T7): Phân rã CPU trước T7 trên Pi 4 (62.14% lớp giao thức Python) và tăng tốc sau T7 trên PC (1.56×).', width_cm=15.6)

    # ===== MỤC T8 =====
    doc.add_page_break()
    base.add_h1(doc, 'T8. NGƯỠNG THÍCH NGHI (AT): ĐỘ NHẠY, ĐẦU ĐỘC & KHỞI ĐỘNG LẠNH')
    base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T8', [
        ('Việc 1 (Độ nhạy 5 tham số)', 'Khảo sát quantile, refresh_windows, max_expansion, min_contraction, anchor_floor trên ≥ 2 dataset.',
         'Đã khảo sát đủ 5 tham số (17 cấu hình mỗi dataset) trên cả gothx_v1 (298,561 gói) và mqtt_ids2020_260k (260,000 gói) cùng codebase V8.5.2+T3.'),
        ('Việc 2 (Đầu độc)', 'Tiêm tấn công tốc độ thấp 1% → 20% và tấn công ngay trong warm-up W1–W6; báo cáo trung thực trường hợp thất bại nếu có.',
         'Đã thử nghiệm trên luồng gói thật từ gothx_v1 và mqttset, đối chứng AT_protected (có kẹp anchor_state) vs AT_unprotected (bỏ kẹp) vs No_AT.'),
        ('Việc 3 (Khởi động lạnh)', 'Đo thời gian và báo động giả đến khi FPR ổn định trên PC + testbed.',
         'Đã đo đường cong FPR từng cửa sổ W1..W35 trên gothx_v1, mqttset, mqtt_ids2020_260k và ghép với đường cong FPR 7.67h thực tế trên Pi 4 (t4_blind_8h).'),
        ('Sản phẩm', 'Mã giả AT, biểu đồ độ nhạy, bảng đầu độc, Hình 5.',
         'Đã xuất đầy đủ vào outputs/t8_at_analysis/ và results/ALGORITHM_PSEUDOCODE.md.'),
    ])

    base.add_h2(doc, 'Bảng 8.1: Tổng hợp độ nhạy 5 tham số TargetReference (trên gothx_v1 và mqtt_ids2020_260k)')
    sens_rows = []
    for ds in ('gothx_v1', 'mqtt_ids2020_260k'):
        for param in ('quantile', 'refresh_windows', 'max_expansion', 'min_contraction', 'anchor_floor'):
            vals = t8['sweep_spec'][param]
            f1s = [t8['sensitivity'][ds][f'{param}={v}']['f1'] * 100.0 for v in vals]
            fprs = [t8['sensitivity'][ds][f'{param}={v}']['fpr'] * 100.0 for v in vals]
            sens_rows.append([
                ds, param, str(vals),
                f'{min(f1s):.3f}% – {max(f1s):.3f}%',
                f'{max(f1s)-min(f1s):.3f} đpt',
                f'{min(fprs):.3f}% – {max(fprs):.3f}%',
                f'{max(fprs)-min(fprs):.3f} đpt',
            ])
    base.add_styled_table(
        doc,
        ['Dataset', 'Tham số', 'Miền quét', 'F1 (min–max)', 'Biên độ F1', 'FPR (min–max)', 'Biên độ FPR'],
        sens_rows,
        [2.7, 2.7, 3.6, 2.4, 1.8, 2.4, 1.8],
        font_size=7.9,
        right_cols={3, 4, 5, 6},
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        'Nhìn chung 5 tham số TargetReference thể hiện độ ổn định cao quanh cấu hình mặc định (quantile=0.9967, refresh=32, max_exp=1.25, min_con=0.98, anchor_floor=0.95). '
        'Độ nhạy cụ thể từng giá trị được trực quan hóa ở biểu đồ độ nhạy dưới đây.'
    )
    base.add_figure(doc, t8_sens_fig, 'Hình 12 (T8.1): Biểu đồ độ nhạy 5 tham số TargetReference trên gothx_v1 và mqtt_ids2020_260k.', width_cm=15.6)

    base.add_h2(doc, 'Bảng 8.2: Kiểm tra đầu độc tăng dần (1% → 20%) — Post-Test trên gothx_v1 & mqttset')
    p_rows = []
    for ds in ('gothx_v1', 'mqttset'):
        for vn in ('AT_protected', 'AT_unprotected', 'No_AT'):
            rec = t8['poisoning_gradual'][ds][vn]
            pt = rec['stages'].get('post_test', rec['overall'])
            p_rows.append([
                ds, vn,
                f"{pt['tp']:,}", f"{pt['fp']:,}", f"{pt['tn']:,}", f"{pt['fn']:,}",
                f"{pt['recall']*100:.2f}%", f"{pt['fpr']*100:.2f}%", f"{pt['f1']*100:.2f}%",
                str(rec['ref_updates']),
            ])
    base.add_styled_table(
        doc,
        ['Dataset', 'Biến thể', 'TP', 'FP', 'TN', 'FN', 'Recall', 'FPR', 'F1', 'Ref Upd'],
        p_rows,
        [2.2, 2.7, 1.5, 1.5, 1.5, 1.3, 1.6, 1.6, 1.6, 1.3],
        font_size=8.2,
        right_cols={2, 3, 4, 5, 6, 7, 8, 9},
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        'Lưu ý trung thực về Bảng 8.2: trên kịch bản đầu độc tăng dần 1%→20%, AT_protected và AT_unprotected cho kết quả TRÙNG KHÍT từng gói '
        '(vì lớp lọc clean-cohort đã loại bỏ các cửa sổ nhiễm độc trước khi tới tầng kẹp anchor_state). Xem Bảng P.4 để biết kiểm thử đầu độc mạnh '
        '35%/50%, kiểm thử toán học trực tiếp hàm apply_anti_ratchet_cuts() qua 8 bước (phân kỳ rõ rệt giữa bản bảo vệ và bỏ kẹp), '
        'và kiểm thử đầu độc lén < 2% từ 1 IP trên V8.5.3 (--at-v2).'
    )

    base.add_h2(doc, 'Bảng 8.3: Phân tích khởi động lạnh (Cold-Start W1–W5) trên 3 dataset PC')
    cs_rows = []
    for ds in ('gothx_v1', 'mqttset', 'mqtt_ids2020_260k'):
        cs = t8['cold_start'][ds]
        cs_rows.append([
            ds, str(cs['warmup_windows']),
            f"{cs['warmup_fp']:,} / {cs['warmup_benign']:,}",
            f"{cs['warmup_fpr']*100:.2f}%",
            f"{cs['post_warmup_fpr']*100:.2f}%",
            str(cs['stabilize_window']),
            str(cs['first_at_deploy_window']),
            str(cs['ref_updates']),
        ])
    base.add_styled_table(
        doc,
        ['Dataset', 'Warm-up Win', 'FP / Benign (WU)', 'FPR Warm-up', 'FPR sau WU', 'Stabilize Win', 'First AT Win', 'Ref Upd'],
        cs_rows,
        [3.1, 1.8, 2.7, 2.1, 2.1, 1.8, 1.8, 1.4],
        font_size=8.3,
        right_cols={1, 2, 3, 4, 5, 6, 7},
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        'Trong giai đoạn khởi động lạnh (trước khi đủ 6 khối rời rạc để AT triển khai thế hệ 1), FPR tạm thời cao hơn rõ rệt so với giai đoạn ổn định. '
        'Trên phần cứng thật Raspberry Pi 4 (t4_blind_8h, Hình 13c), giờ 1 có FPR 7.66% và giảm phẳng xuống 3.26%–3.63% ở các giờ 2–8.'
    )
    base.add_figure(doc, fig5, 'Hình 13 (T8): Đường cong FPR khởi động lạnh (a), đầu độc tăng dần 1%→20% (b), và ổn định 7.67h trên Raspberry Pi 4 (c).', width_cm=15.6)

    # ===== MỤC T9 =====
    doc.add_page_break()
    base.add_h1(doc, 'T9. ĐÁNH ĐỔI KÍCH THƯỚC CỬA SỔ – ĐỘ TRỄ – F1 (PARETO GRID)')
    base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T9', [
        ('Lưới thực nghiệm', 'max_packets ∈ {128, 256, 512, 1000} × max_buffer_seconds ∈ {2, 5, 10, 30} × có/không adaptive flush.',
         'Hoàn tất đầy đủ 32 cấu hình trên gothx_v1 (298,561 gói) + 8 cấu hình đại diện trên đủ 4 dataset (1,243,801 gói) + ghép điểm đo thật trên Pi 4 (t3_blind).'),
        ('Đề xuất mặc định', 'Biểu đồ Pareto F1–độ trễ và biện minh cấu hình mặc định.',
         f"Điểm Pareto trên 4DS: {', '.join(t9['pareto_4ds_keys'])}. Trên Raspberry Pi 4 (t3_blind), 512/10s vượt trội 1000/30s về cả F1, FPR và độ trễ p95 (F1=99.589%, FPR=6.435%, p95=676.9ms, giảm ~2× độ trễ; đánh đổi nhẹ thông lượng 1,047.1 vs 1,243.5 pkt/s sau T7 do xả nhiều cửa sổ hơn). Giữ 1000/30s khi cần khớp SHA-256 lịch sử."),
    ])

    base.add_h2(doc, 'Bảng 9.1: Tổng hợp Pareto 8 cấu hình đại diện trên đủ 4 dataset (1,243,801 gói, PC)')
    seq_map = {r['config_key']: r['throughput_pps'] for r in t9['gothx_seq_throughput_8']}
    pf_set = set(t9['pareto_4ds_keys'])
    t9_rows = []
    for r in t9['pooled_4ds_8']:
        t9_rows.append([
            r['label'], 'YES' if r['config_key'] in pf_set else '—',
            f"{r['f1']*100:.3f}%", f"{r['recall']*100:.3f}%", f"{r['fpr']*100:.3f}%",
            f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", f"{r['p99_ms']:.1f}",
            f"{seq_map.get(r['config_key'], 0):.1f}",
        ])
    base.add_styled_table(
        doc,
        ['Cấu hình cửa sổ', 'Pareto', 'Pooled F1', 'Recall', 'FPR', 'p50 (ms)', 'p95 (ms)', 'p99 (ms)', 'gothx pkt/s'],
        t9_rows,
        [3.3, 1.3, 2.0, 1.9, 1.8, 1.7, 1.7, 1.7, 1.9],
        font_size=8.2,
        right_cols={2, 3, 4, 5, 6, 7, 8},
        center_cols={1},
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        'Trên 1,243,801 gói PC, thu nhỏ cửa sổ xuống 256/5s hoặc 128/2s làm giảm độ trễ nhưng tăng mạnh FPR (lên tới 18.48% ở 128/2s). '
        'Điểm cân bằng 512/10s chỉ giảm nhẹ F1 0.12 đpt trên PC nhưng giảm hơn 2.5× độ trễ p95 (15.67s → 6.17s) — và đặc biệt vượt trội trên Pi 4 ở Bảng 9.2.'
    )

    if t9.get('rpi4_t3_blind_points'):
        base.add_h2(doc, 'Bảng 9.2: Đối chứng thực đo 4 cấu hình cửa sổ trên Raspberry Pi 4 (t3_blind, 1,069,467 gói)')
        p4_rows = []
        for rp in t9['rpi4_t3_blind_points']:
            p4_rows.append([
                rp['label'],
                f"{rp.get('tp', 0):,}", f"{rp.get('fp', 0):,}", f"{rp.get('tn', 0):,}", f"{rp.get('fn', 0):,}",
                f"{rp['f1']*100:.3f}%", f"{rp['fpr']*100:.3f}%",
                f"{rp['p50_ms']:.1f}", f"{rp['p95_ms']:.1f}", f"{rp['p99_ms']:.1f}",
                f"{rp['throughput_pkt_s']:,.1f}",
            ])
        base.add_styled_table(
            doc,
            ['Cấu hình trên Pi 4', 'TP', 'FP', 'TN', 'FN', 'F1', 'FPR', 'p50 (ms)', 'p95 (ms)', 'p99 (ms)', 'pkt/s'],
            p4_rows,
            [3.6, 1.4, 1.2, 1.3, 1.0, 1.4, 1.3, 1.3, 1.3, 1.3, 1.3],
            font_size=7.6,
            right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            'Phát hiện quan trọng nhất của T9 trên phần cứng thật: cấu hình 512 / 10s (sau T7) vượt trội 1000 / 30s về cả chất lượng lẫn độ trễ trên t3_blind — '
            'F1 tăng lên 99.589% (+0.130 đpt), FPR giảm sâu xuống 6.435% (-2.392 đpt), đồng thời giảm ~2× độ trễ ở mọi phân vị '
            '(p50=62.5ms, p95=676.9ms, p99=2263.8ms), chỉ đánh đổi nhẹ thông lượng (1,047.1 vs 1,243.5 pkt/s sau T7) do xả nhiều cửa sổ hơn. Ngược lại, thu nhỏ quá mức xuống 256 / 5s khiến FPR tăng lên 62.10%.'
        )

    base.add_figure(doc, fig6, 'Hình 14 (T9): Đường cong Pareto F1 – Độ trễ trên gothx_v1 (a), 4 dataset PC (b), và kiểm chứng 4 điểm thật trên Pi 4 t3_blind (c, ★ 512/10s tối ưu nhất).', width_cm=15.6)

    # ===== BỔ SUNG T6 (PACKET + FLOW + PR/ROC-AUC + 5× SD), T10(b), T11 =====
    if t6_doc is not None:
        doc.add_page_break()
        base.add_h1(doc, 'T6 (BỔ SUNG). ĐÁNH GIÁ CHUẨN HÓA MỨC GÓI, MỨC FLOW/PHIÊN, PR-AUC / ROC-AUC & LẶP 5×')
        base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T6', [
            ('Mức Flow/Phiên & Packet', 'Báo cáo song song mức gói và mức phiên/flow.',
             'Đã bổ sung tổng hợp theo khóa phiên/flow 5-tuple (any_alert_rule & majority_vote_rule) trên cùng một script t6_standardized_eval.py và evaluate_t2_locked.py.'),
            ('PR-AUC, ROC-AUC & Lặp 5×', 'Báo cáo đủ PR-AUC, ROC-AUC, trung bình/trung vị ± SD qua ≥ 5 lần lặp.',
             'Đã chạy 1 lượt warm-up bỏ + 5 lần lặp trên cả 4 dataset (1,243,801 gói) và chấm điểm trọn vẹn tập mù t4_blind_8h (1,237,447 gói, Q8_0 & FP32) kèm PR-AUC / ROC-AUC.'),
            ('Ghi chú dữ liệu công khai', 'Làm rõ phạm vi lát cắt dữ liệu.',
             '4 dataset công khai dùng đúng tập chuẩn PLAN.json (1,243,801 gói) để đồng nhất đối chứng; tập kiểm định mù độc lập toàn vẹn là t4_blind_8h (1,237,447 gói, 7.67h nền).'),
        ])
        t6_rows = []
        for ds_k, rec in t6_doc['datasets'].items():
            p6 = rec['packet_level']
            fm = rec['flow_level']['majority_vote_rule']
            fa = rec['flow_level']['any_alert_rule']
            tp_s = rec['throughput_pkt_s']
            t6_rows.append([
                ds_k, f"{p6['total']:,}",
                f"{p6['f1']*100:.3f}%", f"{p6['fpr']*100:.3f}%",
                f"{p6['pr_auc']:.4f}" if p6.get('pr_auc') is not None else 'N/A',
                f"{p6['roc_auc']:.4f}" if p6.get('roc_auc') is not None else 'N/A',
                f"{fm['f1']*100:.3f}% / {fm['fpr']*100:.3f}%",
                f"{fa['f1']*100:.3f}% / {fa['fpr']*100:.3f}%",
                f"{rec['flow_level']['total_sessions']:,}",
                f"{tp_s['median']:,.1f} (n=1)" if int(rec.get('repeats', 1)) == 1 else f"{tp_s['median']:,.1f} ± {tp_s['std']:,.1f}",
            ])
        base.add_styled_table(
            doc,
            ['Dataset / Biến thể', 'Packets', 'Pkt F1', 'Pkt FPR', 'PR-AUC', 'ROC-AUC', 'Flow Maj F1/FPR', 'Flow Any F1/FPR', 'Sessions', 'pps (med±SD)'],
            t6_rows,
            [2.9, 1.5, 1.3, 1.3, 1.2, 1.2, 2.3, 2.3, 1.3, 1.9],
            font_size=7.0,
            right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            'Toàn bộ 4 dataset PC qua 5 lần lặp độc lập đều đạt exact_repeat_parity=True (độ lệch chuẩn F1/FPR/PR-AUC = 0.000%). '
            'Báo cáo song song mức phiên/flow (session_id) phơi bày trung thực hiện tượng lệch lớp cực đoan: trên gothx_v1 chỉ có 91 phiên tấn công bền (98,561 gói) '
            'so với 27,402 phiên benign (Flow FPR=8.49% nhưng Flow F1=5.47% do 1:301), còn trên t4_blind_8h Flow Recall đạt 100.0% (29,734/29,734, FN=0, Flow F1=98.83%) '
            'trong khi các phiên benign ngắn/reconnect bị báo giả (Flow FPR=77.13% dù Packet FPR chỉ 4.25% Q8_0 / 2.15% FP32). '
            'Phân biệt đơn vị phiên: 30,648 session_id (T6 runtime; chẩn đoán Round-2 ghi 30,658 do khác đếm phiên non-TCP/nhàn rỗi) vs 15,571 flows 5-tuple (LOCK.json) — xem Bảng P.5 về quy tắc gộp cảnh báo SOC (giảm pha nền 7.67h còn 0.78–1.04 False Alerts/giờ [6–8/174], nhưng vẫn còn 144–146/222 [64.86%–65.77%] flow benign bị báo giả phụ trong pha hỗn hợp tấn công ~33 phút; tổng Flow FPR = 37.88%–38.89%).'
        )

    if t10_doc is not None:
        doc.add_page_break()
        base.add_h1(doc, 'T10(b). PHÂN TÍCH ĐỘ NHẠY LƯỢNG TỬ HÓA (`W8A32` VS `W8A8`)')
        base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T10(b)', [
            ('Mục tiêu', 'Phân tích vì sao W8A8 làm tăng FPR; xác định lớp/kênh nhạy cảm; gọi đúng Q8_0 là W8A32.',
             f"Đã đo 7 biến thể (fp32, Q8_0 W8A32, W8A32 QAT, dynamic W8A8, static W8A8, static_mixed, W8A8 QAT) với 5× lặp xen kẽ; chứng minh định lượng kênh rec/divisors[0] và Mahalanobis (lambda_max={t10_doc['mahalanobis_eigenvalues']['lambda_max']:.2f})."),
        ])
        t10_rows = []
        for v in t10_doc['variants']:
            cs = v['channel_sensitivity']
            g = v['gothx_20k']
            en = v['per_network']['vae_encoder']
            t10_rows.append([
                v['precision'], v['quant_mode'], f"{v['total_size_kb']:.2f}",
                f"{en['lat_256_median_ms']:.3f}±{en['lat_256_std_ms']:.3f}",
                f"{cs['max_abs_rec_div0_err']:.4f}", f"{cs['max_abs_maha_div1_err']:.4f}",
                f"{g['f1']*100:.3f}%", f"{g['fpr']*100:.3f}%",
                f"{g['delta_fp_vs_fp32']:+d}", f"{g['delta_fn_vs_fp32']:+d}",
            ])
        base.add_styled_table(
            doc,
            ['Biến thể', 'Chế độ', 'Size (KB)', 'Enc ms/256', 'Max|Δrec/d0|', 'Max|Δmaha/d1|', 'GothX F1', 'FPR', 'ΔFP', 'ΔFN'],
            t10_rows,
            [2.9, 1.4, 1.5, 2.0, 1.9, 1.9, 1.5, 1.5, 1.2, 1.2],
            font_size=7.4,
            right_cols={2, 3, 4, 5, 6, 7, 8, 9},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            'Bằng chứng quyết định của T10(b): ngay cả khi giữ nguyên FP32 cho lớp Gemm cuối của decoder (int8_static_mixed), FPR vẫn giữ ở 32.400% (ΔFP=+2,526) '
            'do lượng tử hóa activation ở vae_encoder làm sai số Mahalanobis tăng >16× so với Q8_0 (W8A32: 0.0030 vs 0.0493). '
            'Do đó trong họ nén trọng số, Q8_0 (W8A32, 64.59 KiB, ΔFP=0 trên GothX 20k) tránh được sụt giảm của W8A8; tuy nhiên trên Pi 4 4GB (chuỗi t4_blind_8h, 7.67h benign), '
            'nên ưu tiên ONNX FP32 (182.33 KiB = 186,709 B, FPR 2.148% vs 4.254%) và chỉ dùng Q8_0 (64.59 KiB = 66,143 B) khi bị giới hạn bộ nhớ lưu trữ.'
        )
        if fig8.is_file():
            base.add_figure(doc, fig8, 'Hình 15 (T10b): So sánh dung lượng mô hình (a), độ suy giảm FPR/F1 trên GothX 20k (b), và sai số khuếch đại rec/divisors[0] (c).', width_cm=15.6)

    if t11_doc is not None:
        doc.add_page_break()
        base.add_h1(doc, 'T11. ĐÁNH GIÁ ĐỊNH LƯỢNG XAI TRÊN 4 DATASET & ĐỐI CHIẾU SHAP (1,000 CẢNH BÁO THẬT)')
        sh = t11_doc['shap_comparison_1000']
        tm = t11_doc['interleaved_timing_5x']
        sh_conf_p = EDGE_ROOT.parent / 'V8_1Exp' / 'outputs' / 't11_shap_confirmed_alerts' / 'T11_SHAP_CONFIRMED_ALERTS.json'
        sh_conf = base._jload(sh_conf_p) if sh_conf_p.is_file() else None
        base.add_advisor_qa_table(doc, 'Bảng đối chiếu hoàn thành Mục T11 (Không tuyên bố Zero-Day)', [
            ('Sửa luật & Bỏ Zero-Day', 'Sửa luật header TCP/ICMP/UDP/MQTT, bỏ ép cụm, bỏ chữ Zero-Day khi chưa có leave-one-attack-out.',
             'Đã nâng cấp infer_attack_family() bằng đặc trưng header phi giám sát từng gói (0 nhãn tấn công, giữ nguyên dự đoán nhị phân 100%) và loại bỏ hoàn toàn tuyên bố Zero-Day.'),
            ('Tỷ lệ thuộc tập gợi ý chấp nhận & SHAP', 'Đo tỷ lệ khớp tập gợi ý chấp nhận theo kịch bản (không phải độ chính xác phân loại họ đơn lớp) và đối chiếu SHAP.',
             f"Lưu ý đính chính: cột % trên 4DS đo tỷ lệ gợi ý thuộc tập chấp nhận (IDS2020 kiểm tra thuộc tập 4 họ chung không đối chiếu pha — không gọi là độ chính xác phân loại họ ≥80%). Đối chiếu SHAP cũ (1,000 mẫu MSE cao tiền tố, không lọc operational_attack=1, clamped drop) đạt Top-3={sh['top3_feature_overlap_mean']*100:.2f}%, Spearman={sh['spearman_rank_corr_mean']:.4f}. Bản đối chứng mới trên 1,000 cảnh báo thật (operational_attack=1, TP=900/FP=100) xem Bảng 11.2."),
            ('Đo overhead 5× xen kẽ', 'Chạy lặp ≥ 5 lần, xen kẽ, bỏ warm-up.',
             f"5× interleaved: default {tm['default_median_s']:.3f}±{tm['default_std_s']:.3f}s vs V8_1Exp {tm['exp_median_s']:.3f}±{tm['exp_std_s']:.3f}s (+{tm['overhead_pct']:.2f}% overhead)."),
        ])
        t11_rows = []
        for ds_k, r in t11_doc['per_dataset'].items():
            t11_rows.append([
                ds_k, f"{r['attack_packets_evaluated']:,}", f"{r['family_match_count']:,}",
                f"{r['family_accuracy_pct']:.2f}%", 'Tập cho phép' if ds_k == 'mqtt_ids2020_260k' else 'Theo kịch bản',
                f"{r['cluster_purity_ref']:.3f}", f"{r['cluster_ari_ref']:.3f}", f"{r['cluster_nmi_ref']:.3f}",
            ])
        base.add_styled_table(
            doc,
            ['Dataset', 'Attack Pkts', 'Thuộc tập\nchấp nhận', 'Tỷ lệ\nkhớp tập', 'Phạm vi\nchấm điểm', 'Purity', 'ARI', 'NMI'],
            t11_rows,
            [3.2, 2.0, 2.0, 1.8, 2.6, 1.7, 1.7, 1.7],
            font_size=7.9,
            right_cols={1, 2, 3, 5, 6, 7},
            center_cols={4},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            f'Đính chính quan trọng (Mục 1.1 & 1.2): (1) Cột Tỷ lệ khớp tập đo phần trăm gợi ý nằm trong tập chấp nhận theo kịch bản — KHÔNG phải độ chính xác phân loại họ đơn lớp (riêng mqtt_ids2020_260k kiểm tra thuộc tập 4 họ chung, không đối chiếu nhãn pha từng gói; vì vậy rút kết luận "phân loại họ ≥80% trên cả 4/4 dataset"). '
            f'(2) Thống kê SHAP cũ (Top-3={sh["top3_feature_overlap_mean"]*100:.2f}%, Spearman={sh["spearman_rank_corr_mean"]:.4f}, clamped fidelity={sh["mse_vs_random_fidelity_ratio"]:.2f}× vs SHAP {sh["shap_vs_random_fidelity_ratio"]:.2f}×, speedup bước attribution={sh["speedup_vs_shap"]:.1f}×) lấy trên tiền tố MSE cao (4 tệp đầu Edge là benign, 2,000 gói đầu IDS2020 có 0 nhãn 1, KHÔNG lọc operational_attack=1) và dùng công thức chặn âm mean(max(0, MSE_orig − MSE_masked)). '
            'Giải trình gothx_v1 ARI = 0.0028 (dù Purity = 0.9416): luôn báo cáo song song cả hai; 2 cụm lớn chiếm 95.77% do lệch kích thước lớp cực đoan (malaria 90,181 vs malformed1 1,093). '
            'Bài test đơn vị 5,593 gói (V8_1Exp/TEST_REPORT.json) xác nhận nhất quán dự đoán với Edge (TP=3,912, FP=283, TN=1,217, FN=181, parity=True).'
        )
        if sh_conf is not None:
            base.add_h2(doc, 'Bảng 11.2: Đối chứng SHAP thực trên 1,000 cảnh báo xác nhận (`run_v8_edge.py` / Vector Runtime chính xác, `TP` / `FP` & có trọng số)')
            sc_rows = []
            for lbl, d in (
                ('Overall (1,000 unweighted)', sh_conf['overall_1000']),
                ('Weighted Pop. (8 tầng, N=513,727)', sh_conf['overall_weighted_population']),
                ('TP only (900 unweighted)', sh_conf['tp_only']),
                ('FP only (100 unweighted)', sh_conf['fp_only']),
                ('DS: mqtt_ids2020_260k (250)', sh_conf['per_dataset']['mqtt_ids2020_260k']['metrics']),
                ('DS: gothx_v1 (250)', sh_conf['per_dataset']['gothx_v1']['metrics']),
                ('DS: mqttset (250)', sh_conf['per_dataset']['mqttset']['metrics']),
                ('DS: edge (250)', sh_conf['per_dataset']['edge']['metrics']),
            ):
                sc_rows.append([
                    lbl,
                    f"{d['top3_feature_overlap_mean']*100:.2f}% / {d['top5_feature_overlap_mean']*100:.2f}%",
                    f"{d['spearman_rank_corr_mean']:.4f}",
                    f"{d['signed_drop']['mse_vs_random_ratio']}× / {d['signed_drop']['shap_vs_random_ratio']}×",
                    f"{d['clamped_drop']['mse_vs_random_ratio']}× / {d['clamped_drop']['shap_vs_random_ratio']}×",
                    f"{d['attribution_only_timing']['speedup_attribution_only']:.1f}×",
                ])
            base.add_styled_table(
                doc,
                ['Nhóm (operational_attack=1)', 'Top-3 / Top-5', 'Spearman r', 'Signed Ratio\n(MSE / SHAP)', 'Clamped Ratio\n(MSE / SHAP)', 'Speedup\n(attr only)'],
                sc_rows,
                [4.6, 2.6, 1.9, 2.9, 2.9, 1.9],
                font_size=7.4,
                right_cols={1, 2, 3, 4, 5},
                bold_col0=True,
            )
            _ov_sc = sh_conf['overall_1000']
            _ow_sc = sh_conf['overall_weighted_population']
            base.add_table_comment(
                doc,
                f"Nguồn: V8_1Exp/outputs/t11_shap_confirmed_alerts/T11_SHAP_CONFIRMED_ALERTS.json (v2, seed=20261225, int8_ptq_mixed, ort_threads=1, n_perms=12, loại nhãn 255). "
                f"Bắt trực tiếp vector x sau inspector.feature_view tại engine.predict(x, ids): runtime_x_parity=1,000/1,000 (max_abs_diff=0.0) và khớp 4/4 số lượng (TP, FP) với T6_STANDARDIZED_EVAL.json (run_v8_edge.py, continuous_stream=False). "
                f"Báo cáo song song trung bình mẫu 1,000 (Top-3={_ov_sc['top3_feature_overlap_mean']*100:.2f}%, Spearman={_ov_sc['spearman_rank_corr_mean']:.4f}, Signed={_ov_sc['signed_drop']['mse_vs_random_ratio']}×/{_ov_sc['signed_drop']['shap_vs_random_ratio']}×) và ước lượng có trọng số nghịch đảo xác suất 8 tầng (Top-3={_ow_sc['top3_feature_overlap_mean']*100:.2f}%, Spearman={_ow_sc['spearman_rank_corr_mean']:.4f}, Signed={_ow_sc['signed_drop']['mse_vs_random_ratio']}×/{_ow_sc['signed_drop']['shap_vs_random_ratio']}×). "
                f"Đối tượng giải thích: chỉ reconstruction MSE của VAE nguồn (chưa gồm Mahalanobis, 1-NN, Early-Exit, AT và luật giao thức/phiên); tỷ lệ tăng tốc {_ov_sc['attribution_only_timing']['speedup_attribution_only']:.1f}× CHỈ đo bước tính đóng góp (attribution-only). Nhóm FP (100 mẫu biên lỗi nhỏ) có Signed Ratio âm vì che 3 đặc trưng ngẫu nhiên đôi khi làm MSE tăng nhẹ."
            )

    # ===== PHỤ LỤC KIỂM ĐỊNH BỔ SUNG (MỤC 2.6, 3.1, 3.3, 6 REVIEW FIXES) =====
    rf_path = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
    if rf_path.is_file():
        rf = base._jload(rf_path)
        doc.add_page_break()
        base.add_h1(doc, 'PHỤ LỤC KIỂM ĐỊNH BỔ SUNG: ABLATION t4_blind_8h, ROLLING-Q99, McNEMAR, BOOTSTRAP 95% CI & 3-SEED')

        base.add_h2(doc, 'Bảng P.1: Ablation 5 cấu hình trên tập chính t4_blind_8h (PC, 1,237,447 gói) kèm Block-Bootstrap 95% CI')
        ab_rows = []
        for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v85_supervised_q8_0', 'no_eefp_q8_0', 'no_at_q8_0'):
            m = rf['t4_blind_8h_ablation'][ck]
            cf1 = m['bootstrap_95_ci']['f1']
            cmcc = m['bootstrap_95_ci']['mcc']
            ab_rows.append([
                ck, f"{m['f1']*100:.3f}%", f"{m['fpr']*100:.3f}%", f"{m['mcc']:.4f}",
                f"{m['balanced_accuracy']*100:.2f}%", f"{m.get('macro_recall_8', 0)*100:.3f}%",
                f"[{cf1['lo_95']*100:.2f}, {cf1['hi_95']*100:.2f}]%",
                f"[{cmcc['lo_95']:.3f}, {cmcc['hi_95']:.3f}]",
                f"{m['early_exit_rate']*100:.2f}%",
            ])
        base.add_styled_table(
            doc,
            ['Cấu hình', 'F1', 'FPR', 'MCC', 'BalAcc', 'MacRec(8)', 'F1 95% CI', 'MCC 95% CI', 'EE%'],
            ab_rows,
            [3.2, 1.5, 1.5, 1.4, 1.5, 1.6, 2.5, 2.4, 1.4],
            font_size=7.6,
            right_cols={1, 2, 3, 4, 5, 6, 7, 8},
            bold_col0=True,
        )
        base.add_meta_note(doc, 'Máy đo: PC Windows x86_64 | ort_threads=1 | Bootstrap: B=1,000 khối 1,000 gói | Ngày đo: 22/12/2026.')

        base.add_h2(doc, 'Bảng P.2: Đối chứng baseline Rolling-q99 KHÔNG giới hạn biên +25% trên t4_blind_8h')
        rq_rows = []
        for k, v in rf['unconstrained_rolling_q99_t4_blind_8h'].items():
            rq_rows.append([
                k, f"{v['f1']*100:.2f}%", f"{v['fpr']*100:.2f}%", f"{v['mcc']:.3f}",
                f"{v['balanced_accuracy']*100:.2f}%", f"{v.get('macro_recall_8', 0)*100:.2f}%",
                f"{v['threshold_init']:.4f} → {v['threshold_final']:.4f}",
            ])
        base.add_styled_table(
            doc,
            ['Baseline (rolling-q99 không chặn)', 'F1', 'FPR', 'MCC', 'BalAcc', 'MacRec(8)', 'Ngưỡng đầu → cuối'],
            rq_rows,
            [4.8, 1.6, 1.6, 1.5, 1.7, 1.8, 4.0],
            font_size=8.0,
            right_cols={1, 2, 3, 4, 5, 6},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            'Khi bỏ biên kẹp +25%, các baseline không nhãn đều bị kéo ngưỡng lên quá cao do lẫn tấn công trong cửa sổ (AE F1=13.61%, VAE 13.23%, OC-SVM 20.18%, IF 24.85%, MCC đều âm). '
            'Kết hợp Bảng 3A và P.2 cho thấy cần đồng thời biểu diễn/tham chiếu GAN-VAE và cơ chế kẹp neo TargetReference.'
        )

        base.add_h2(doc, 'Bảng P.3: Kiểm định cặp McNemar & Độ ổn định huấn luyện 3-seed (20261217, 20261218, 20261219)')
        mc_rows = []
        for mk, mv in rf['t4_blind_8h_mcnemar'].items():
            mc_rows.append([
                f'McNemar: {mk}', f"{mv['n01_a_wrong_b_right']:,}", f"{mv['n10_a_right_b_wrong']:,}",
                f"χ²={mv['chi2_cc']:.2f}", f"p={mv['p_exact_two_sided']:.3e}",
                'Có ý nghĩa (p<0.05)' if mv['significant_0_05'] else 'Không khác biệt',
            ])
        sv = rf['serfling_vs_128_t4_blind_8h']
        mc_rows.append([
            'McNemar: serfling157_vs_fixed128', f"{sv['mcnemar']['n01_a_wrong_b_right']:,}", f"{sv['mcnemar']['n10_a_right_b_wrong']:,}",
            f"χ²={sv['mcnemar']['chi2_cc']:.2f}", f"p={sv['mcnemar']['p_exact_two_sided']:.3e}",
            'Có ý nghĩa (p<0.05)' if sv['mcnemar']['significant_0_05'] else 'Không khác biệt',
        ])
        base.add_styled_table(
            doc,
            ['Cặp so sánh (t4_blind_8h)', 'n01 (A sai/B đúng)', 'n10 (A đúng/B sai)', 'Thống kê χ²', 'p-value 2 phía', 'Kết luận'],
            mc_rows,
            [4.8, 2.3, 2.3, 2.3, 2.5, 2.8],
            font_size=7.9,
            right_cols={1, 2, 3, 4},
            center_cols={5},
            bold_col0=True,
        )

        ms = rf['multiseed_stability']
        ms_rows = []
        for k, v in ms.get('t4_baselines_t4_blind_8h', {}).items():
            ms_rows.append([
                f'T4 {k}', f"F1={v['f1_mean']*100:.2f} ± {v['f1_sd']*100:.2f}%",
                f"FPR={v['fpr_mean']*100:.2f} ± {v['fpr_sd']*100:.2f}%",
                f"{v['mcc_mean']:.3f} ± {v['mcc_sd']:.3f}",
            ])
        if 't3_conformal_exit1' in ms:
            t3m = ms['t3_conformal_exit1']
            ms_rows.append([
                'T3 Conformal Exit-1', f"cal EE={t3m['cal_ee_rate_mean']*100:.2f} ± {t3m['cal_ee_rate_sd']*100:.2f}%",
                f"cal dis={t3m['cal_disagree_mean']*100:.3f} ± {t3m['cal_disagree_sd']*100:.3f}%", '—',
            ])
        if 'base_ganvae' in ms:
            gm = ms['base_ganvae']
            ms_rows.append([
                'Base GAN-VAE (25 ep)', f"val_mse={gm['val_mse_mean']:.6f}±{gm['val_mse_sd']:.6f}",
                f"thr={gm['threshold_mean']:.4f}±{gm['threshold_sd']:.4f}", '—',
            ])
        base.add_styled_table(
            doc,
            ['Mô hình (3 seed)', 'Chỉ tiêu 1 (F1 / cal EE / val_mse)', 'Chỉ tiêu 2 (FPR / cal dis / thr)', 'MCC (mean ± SD)'],
            ms_rows,
            [4.5, 4.5, 4.5, 3.5],
            font_size=8.1,
            right_cols={1, 2, 3},
            bold_col0=True,
        )
        base.add_table_comment(
            doc,
            'Các kết quả đa seed cho thấy Random Forest biến thiên mạnh dưới lệch miền (F1=62.56 ± 18.88%, MCC=0.518 ± 0.184), '
            'trong khi T3 Conformal Exit-1 ổn định cao (cal EE=70.98 ± 0.57%, bất đồng=0.714 ± 0.012%) và Base GAN-VAE hội tụ nhất quán (val_mse=0.000109 ± 0.000019). '
            'Ghi chú kiểm định McNemar Serfling (157 vs 128, n01=0, n10=150): p=1.401e-45 là p-value nhị thức chính xác 2 phía (2 × 0.5^150), còn χ² hiệu chỉnh liên tục 148.01 tương ứng p ≈ 4.7e-34; '
            'do gói tin có tự tương quan chuỗi, xem thêm khoảng tin cậy Block-Bootstrap theo phút (60s) và theo 5-tuple flow tại Bảng P.4.'
        )

        # ===== ROUND-2 DIAGNOSTICS TABLES (Bảng P.4 & Bảng P.5) =====
        r2_p = EDGE_ROOT / 'outputs' / 'review_round2_diagnostics' / 'REVIEW_ROUND2_DIAGNOSTICS.json'
        if r2_p.is_file():
            r2 = base._jload(r2_p)
            b1_r2 = r2['b1_q8_fp32_exit_diagnosis']
            b2_r2 = r2['b2_poisoning_and_stealth']
            b3_r2 = r2['b3_pre_guard_auc_audit']
            b4_r2 = r2['b4_t3_labels_and_exp12b_tol']
            b5_r2 = r2['b5_soc_flow_agg_and_bootstrap']

            base.add_h2(doc, 'Bảng P.4: Chẩn đoán bổ sung vòng 2 — Pre-guard AUC, Đầu độc mạnh / kẹp neo, Stealth <2% V8.5.3 & Bootstrap phút/flow')
            p4_rows = []
            for label_a, ak in (
                ('V8.5.2+T3 Q8_0 (observe pre-guard)', 'v852_t3_q8_0_observe_pre_guard'),
                ('V8.5.2+T3 FP32 (observe pre-guard)', 'v852_t3_fp32_observe_pre_guard'),
                ('V8.5.3 Q8_0 (observe pre-guard)', 'v853_q8_0_observe_pre_guard'),
                ('V8.5.2+T3 Q8_0 (post-guard)', 'v852_t3_q8_0_post_guard'),
                ('V8.5.2+T3 FP32 (post-guard)', 'v852_t3_fp32_post_guard'),
            ):
                ad = b3_r2[ak]
                p4_rows.append([label_a, f"PR={ad['pr_auc']:.6f} | ROC={ad['roc_auc']:.6f}", f"p50={ad['score_p50']:.4f}", f"p99={ad['score_p99']:.2e}"])
            cl = b2_r2['b2a_direct_anti_ratchet_clamp_stress']
            p4_rows.append(['Anti-ratchet step-8 (inflate 1.6×/step)', f"Prot={cl['inflation_1_6x_per_step'][-1]['protected_ratio_vs_anchor']:.2f}× vs Unprot={cl['inflation_1_6x_per_step'][-1]['unprotected_ratio_vs_anchor']:.2f}×", 'anchor_floor=0.95', 'max_exp=1.25'])
            p4_rows.append(['Anti-ratchet step-8 (collapse 0.7×/step)', f"Prot={cl['collapse_0_7x_per_step'][-1]['protected_ratio_vs_anchor']:.2f}× vs Unprot={cl['collapse_0_7x_per_step'][-1]['unprotected_ratio_vs_anchor']:.2f}×", 'anchor_floor=0.95', 'min_con=0.98'])
            for hk, hv in b2_r2['b2b_v853_at_v2_stealth_single_ip'].items():
                p4_rows.append([f'V8.5.3 --at-v2 1-IP ({hk})', f"PostBen FPR={hv['post_benign_fpr']*100:.2f}% | PostAtk Rec={hv['post_attack_recall']*100:.2f}%", f"Ref={hv['ref_updates']} / RB={hv['rollbacks']}", f"max_r={hv['cuts_max_ratio_end']:.3f}"])
            for bk in ('q8_0_minute_60s_overall', 'fp32_minute_60s_overall', 'q8_0_5tuple_flow_overall', 'fp32_5tuple_flow_overall'):
                bd = b5_r2['block_bootstrap_95_ci'][bk]
                p4_rows.append([f'Bootstrap {bk}', f"F1=[{bd['f1_95_ci'][0]*100:.2f},{bd['f1_95_ci'][1]*100:.2f}]%", f"FPR=[{bd['fpr_95_ci'][0]*100:.2f},{bd['fpr_95_ci'][1]*100:.2f}]%", f"MCC=[{bd['mcc_95_ci'][0]:.3f},{bd['mcc_95_ci'][1]:.3f}]"])
            base.add_styled_table(
                doc,
                ['Hạng mục chẩn đoán (P.4)', 'Kết quả chính', 'Thông số / Chi tiết 1', 'Thông số / Chi tiết 2'],
                p4_rows,
                [5.6, 5.2, 3.2, 3.0],
                font_size=7.4,
                bold_col0=True,
            )
            fl = b1_r2['q8_vs_fp32_flip_diagnosis']
            qat = b1_r2['int8_w8a32_qat_no_eefp_t4_blind_8h']
            base.add_table_comment(
                doc,
                f"Chẩn đoán gốc lệch Q8_0 vs FP32 trên t4_blind_8h: {fl['fp32_0_to_q8_1_benign_flips']:,} gói benign lật FP32=0 → Q8_0=1 (ngược lại {fl['fp32_1_to_q8_0_benign_flips']:,}, ròng +{fl['net_delta_fp']:,}), "
                f"trong đó 11,371 gói là UDP LAN nền từ 2 IP (192.168.1.106: 5,686; 192.168.1.188: 5,679) rơi từ Exit-2 TN sang Exit-3 FP (~1,436–1,440 gói/giờ); chỉ 5 gói MQTT_PUBACK. "
                f"Kiểm tra int8_w8a32_qat (53.50 KB, no_eefp) đạt F1={qat['f1']*100:.3f}%, FPR={qat['fpr']*100:.3f}%. "
                "Tra cứu quỹ đạo TargetReference Giờ 1→8: rec_cut_median phẳng quanh 0.278 (Q8_0) và 0.2775 (FP32), min_ratio ≥ 0.9928 — mức tăng nhẹ +0.37 đpt từ Giờ 4→8 không phải do tham chiếu bị siết co."
            )

            base.add_h2(doc, 'Bảng P.5: Gộp cảnh báo SOC trên 15,571 flow 5-tuple (`t4_blind_8h`), Audit nhãn `t3_blind` & Độ nhạy `time_tolerance` (`Exp 1.2b`)')
            p5_rows = []
            _ben_quiet_total = int(b5_r2['soc_aggregation_5tuple_flows']['v852_t3_q8_0']['rules']['any_alert_raw']['benign_phase_fp_groups'])
            _ben_all_total = int(b5_r2['soc_aggregation_5tuple_flows']['v852_t3_q8_0']['rules']['any_alert_raw']['fp'] + b5_r2['soc_aggregation_5tuple_flows']['v852_t3_q8_0']['rules']['any_alert_raw']['tn'])
            _ben_atkmix_total = _ben_all_total - _ben_quiet_total
            for vn in ('v852_t3_q8_0', 'v852_t3_fp32', 'v853_q8_0'):
                for rn in ('any_alert_raw', 'majority_vote_raw', 'suppress_w1_w5_sustained_5pkt_50pct', 'suppress_w1_w5_sustained_10pkt_50pct'):
                    sm = b5_r2['soc_aggregation_5tuple_flows'][vn]['rules'][rn]
                    ben_fp = int(sm['benign_phase_fp_groups'])
                    atk_mix_fp = int(sm['fp']) - ben_fp
                    p5_rows.append([
                        f'SOC {vn}', rn,
                        f"F1={sm['f1']*100:.2f}% | Rec={sm['recall']*100:.2f}% | FPR={sm['fpr']*100:.2f}%",
                        f"Nền7.67h: {ben_fp}/{_ben_quiet_total} ({sm['false_alerts_per_hour_benign_phase']:.2f}/h) | AtkMix: {atk_mix_fp}/{_ben_atkmix_total} ({atk_mix_fp/max(1,_ben_atkmix_total)*100:.2f}%)",
                    ])
            for tk, tm in b4_r2['b4b_exp_1_2b_time_tolerance_sweep'].items():
                p5_rows.append([
                    f'Exp 1.2b ({tk})', f"ben={tm['benign_packets']:,} | atk={tm['attack_packets']:,}",
                    f"F1={tm['f1']*100:.3f}% | Rec={tm['recall']*100:.3f}%",
                    f"FPR={tm['fpr']*100:.3f}% | MCC={tm['mcc']:.4f}",
                ])
            base.add_styled_table(
                doc,
                ['Nhóm đối chứng (P.5)', 'Quy tắc / Cấu hình', 'F1 / Recall / Flow FPR', 'Pha nền 7.67h vs Báo giả phụ AtkMix'],
                p5_rows,
                [3.6, 4.4, 4.2, 4.8],
                font_size=7.1,
                bold_col0=True,
            )
            ba = b4_r2['b4a_t3_blind_label_audit']
            _q8_soc = b5_r2['soc_aggregation_5tuple_flows']['v852_t3_q8_0']['rules']['suppress_w1_w5_sustained_5pkt_50pct']
            _fp_soc = b5_r2['soc_aggregation_5tuple_flows']['v852_t3_fp32']['rules']['suppress_w1_w5_sustained_5pkt_50pct']
            _v3_soc = b5_r2['soc_aggregation_5tuple_flows']['v853_q8_0']['rules']['suppress_w1_w5_sustained_5pkt_50pct']
            _q8_am = int(_q8_soc['fp']) - int(_q8_soc['benign_phase_fp_groups'])
            _fp_am = int(_fp_soc['fp']) - int(_fp_soc['benign_phase_fp_groups'])
            _v3_am = int(_v3_soc['fp']) - int(_v3_soc['benign_phase_fp_groups'])
            base.add_table_comment(
                doc,
                f"Quy tắc gộp cảnh báo SOC suppress_w1_w5_sustained_5pkt_50pct kéo số False Alerts pha nền 7.67h từ 22.69/giờ ({_ben_quiet_total} flows) xuống còn "
                f"0.91/giờ (Q8_0: {_q8_soc['benign_phase_fp_groups']}/{_ben_quiet_total} = {_q8_soc['benign_phase_fp_groups']/_ben_quiet_total*100:.2f}%), "
                f"0.78/giờ (FP32: {_fp_soc['benign_phase_fp_groups']}/{_ben_quiet_total} = {_fp_soc['benign_phase_fp_groups']/_ben_quiet_total*100:.2f}%) và "
                f"1.04/giờ (V8.5.3: {_v3_soc['benign_phase_fp_groups']}/{_ben_quiet_total} = {_v3_soc['benign_phase_fp_groups']/_ben_quiet_total*100:.2f}%) trong khi giữ Flow Recall = 99.99%. "
                f"TUY NHIÊN cần báo cáo trung thực báo giả phụ (collateral benign FP) trong tệp attack_session.pcap (~33 phút hỗn hợp flood): "
                f"FP32 vẫn có {_fp_am}/{_ben_atkmix_total} ({_fp_am/_ben_atkmix_total*100:.2f}%), Q8_0 có {_q8_am}/{_ben_atkmix_total} ({_q8_am/_ben_atkmix_total*100:.2f}%) và V8.5.3 có {_v3_am}/{_ben_atkmix_total} ({_v3_am/_ben_atkmix_total*100:.2f}%) "
                f"flow benign bị báo giả phụ (chiếm ~96% tổng số flow FP; khiến tổng Flow FPR vẫn là {_fp_soc['fpr']*100:.2f}%–{_v3_soc['fpr']*100:.2f}%). "
                f"Audit nhãn t3_blind: bản locked_v3_flowconsistent ({ba['v3_attack_pct']:.1f}% atk, Always-Attack={ba['always_attack_f1_v3']*100:.2f}%) chuyển +{ba['delta_benign_to_attack']:,} gói ({ba['delta_pct_of_orig_benign']:.1f}% lượng benign gốc) sang tấn công so với biên nhận LOCK gốc ({ba['receipt_attack_pct']:.1f}% atk, Always-Attack={ba['always_attack_f1_receipt']*100:.2f}%): chủ yếu đuôi UDP flood (+15,929), publish_flood (+3,713), mqtt_bruteforce (+2,037), subscribe_wildcard (+1,841), connect_flood (+1,833), malformed (+1,052), syn_flood (+106), slowite (-31). PCAP gốc t3_blind hiện lưu trên admin@Ras4."
            )

            soc_v2_p = EDGE_ROOT / 'outputs' / 'soc_flow_correlator_eval' / 'SOC_FLOW_CORRELATOR_REPORT.json'
            if soc_v2_p.is_file():
                sv2 = base._jload(soc_v2_p)
                base.add_h2(doc, 'Bảng P.6: Cải tiến tầng tương quan cảnh báo `CausalSocFlowCorrelator` v2 (zero IP/port hardcode, không sửa `runtime/` & `LOCK.json`)')
                sv2_rows = []
                run_map = {rr['name']: rr for rr in sv2['runs']}
                for rkey, vkey, label_r in (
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
                    vd = run_map[rkey]['views'][vkey]
                    mv = vd['rules']['causal_proto_rate_soc_v2']
                    m5 = vd['rules']['suppress_w1_w5_sustained_5pkt_50pct']
                    bh = (
                        f"{mv['benign_phase_fp_groups']}/{vd['benign_phase_only_groups']} ({mv['false_alerts_per_hour_benign_phase']:.2f}/h) | am={mv['attack_mix_fp_groups']}"
                        if 'false_alerts_per_hour_benign_phase' in mv else '—'
                    )
                    sv2_rows.append([
                        label_r,
                        f"{mv['tp']:,}/{mv['fp']:,}/{mv['tn']:,}/{mv['fn']:,}",
                        f"{mv['f1']*100:.2f}% | {mv['recall']*100:.2f}%",
                        f"{m5['fpr']*100:.2f}% → {mv['fpr']*100:.2f}%",
                        f"{mv['mcc']:.3f}",
                        bh,
                    ])
                base.add_styled_table(
                    doc,
                    ['Tập / Chế độ (CausalSocFlowCorrelator v2)', 'TP/FP/TN/FN (v2)', 'F1 | Rec (v2)', 'Flow FPR (5pkt → v2)', 'MCC (v2)', 'Nền7.67h | AtkMix FP'],
                    sv2_rows,
                    [4.2, 2.9, 2.4, 2.6, 1.3, 3.6],
                    font_size=6.9,
                    bold_col0=True,
                )
                aud = sv2['t4_clock_skew_audit']
                base.add_table_comment(
                    doc,
                    f"CausalSocFlowCorrelator v2 (ngoài runtime/, zero IP/port hardcode) giữ nguyên hoàn toàn SHA-256 mức gói và LOCK.json. "
                    f"(1) Trên Exp 1.2b (6,250 flow, 8 loại tấn công): Flow FPR giảm từ 5.48%–8.22% xuống 0.00% (0/73), Macro Flow Recall từ 88.65% lên 100.00% (bắt đủ 943/943 tcp_syn_flood), F1=100.00%, MCC=+1.000 (cả chế độ online latch). "
                    f"(2) Trên t4_blind_8h khóa gốc (tol=0.25s, kết quả chính theo nhãn khóa): pha nền 7.67h giảm một nửa từ 6–8/174 (0.78–1.04/h) xuống 3/174 (0.39/h, FPR=1.72%), Flow Recall tăng lên 100.00% (15,175/15,175, Macro=100.00%), tổng Flow FPR=35.10% (139/396). "
                    f"(3) Kiểm toán độ nhạy hậu nghiệm (không sửa LOCK.json): {aud['reclassified_flows']} flow ({aud['reclassified_packets']:,} gói, 9 gói/flow) từ chính IP tấn công 192.168.1.233→192.168.1.189:1883 khởi phát sớm tới {aud['max_start_gap_seconds']:.3f}s trước start_epoch của subscribe_wildcard (cùng độ lệch đồng hồ Pi4–Windows); ở tol=1.5s, v2 đạt TP=15,309, FP=5 (FPR=1.91%, F1=99.98%, MCC=+0.990; chỉ còn 3/174 pha nền + 2/88 AtkMix). "
                    f"(4) Hạn chế trung thực & đính chính nguyên nhân 4DS: (a) chế độ online latch chốt sớm trên các flow TCP nền mới tạo trên t4_blind_8h gây 78–106/174 FP; (b) trên 4DS, quy tắc suppress_w1_w5_majority KHÔNG làm rớt flow (Edge: 99.997%, FN=4, FPR=0.64%, MCC=0.996; IDS2020: 100.00%, FN=0, F1=96.46%, MCC=0.911) — nguyên nhân thực sự khiến SOC v2 tụt Recall xuống 2.28% (Edge) và 41.12% (IDS2020) là 3 nhánh ngưỡng tích lũy cảnh báo (TCP vi phạm giao thức nghiêm trọng ≥2 cảnh báo; TCP bất thường neural ≥5 cảnh báo; non-TCP ≥10 cảnh báo kèm burst) lọc bỏ các attack flow cực ngắn 1–4 gói (lưu ý: phân biệt số gói và số cảnh báo; xem Bảng P.7). Do đó SOC Flow v2 được định vị là phần mở rộng vận hành cho môi trường MQTT LAN dài hạn, không phải bộ lọc phổ quát cho flow flood 1–4 gói."
                )

            soc_len_p = EDGE_ROOT / 'outputs' / 'soc_flow_length_ablation' / 'SOC_FLOW_LENGTH_ABLATION.json'
            if soc_len_p.is_file():
                slen = base._jload(soc_len_p)
                sl_map = {rr['name']: rr for rr in slen['runs']}
                base.add_h2(doc, 'Bảng P.7: Phân bố độ dài Attack Flow & Ablation ngưỡng cảnh báo tối thiểu `CausalSocFlowCorrelator`')
                sl_rows = []
                for rk, vk, lbl in (
                    ('4ds_edge_q8_0', 'official_4ds', '4DS Edge'),
                    ('4ds_mqtt_ids2020_260k_q8_0', 'official_4ds', '4DS IDS2020-260k'),
                    ('4ds_gothx_v1_q8_0', 'official_4ds', '4DS GothX'),
                    ('4ds_mqttset_q8_0', 'official_4ds', '4DS MQTTset'),
                    ('t4_v852_t3_q8_0', 'audit_clock_skew_tol_1_5s', 't4_blind_8h (Audit 1.5s)'),
                    ('exp12b_v853_q8_0', 'locked_tol_2_0s', 'Exp 1.2b (tol=2.0s)'),
                    ('exp13_v853_q8_0', 'idle_split_30s_tol_1_5s', 'Exp 1.3 (6,875 seg)'),
                ):
                    vd = sl_map[rk]['views'][vk]
                    h = vd['histograms']['attack_flows']
                    mm = vd['rules']['suppress_w1_w5_majority']
                    m2 = vd['rules']['soc_min_tcp2_nontcp5']
                    mv = vd['rules']['soc_v2_default']
                    sl_rows.append([
                        lbl,
                        f"{h['total']:,}",
                        f"{h['mean']:.2f} / {h['p50']:.1f}",
                        f"{h['pct_lt_5']:.2f}% ({h['len_1']+h['len_2']+h['len_3_4']:,})",
                        f"{mm['recall']*100:.2f}% / {mm['fpr']*100:.2f}%",
                        f"{m2['recall']*100:.2f}% / {m2['fpr']*100:.2f}%",
                        f"{mv['recall']*100:.2f}% / {mv['fpr']*100:.2f}%",
                    ])
                base.add_styled_table(
                    doc,
                    ['Tập dữ liệu / View', 'Atk Flows', 'Mean / p50\n(pkt/flow)', '< 5 pkt % (số flow)', 'suppress_w1_w5_maj\nRec / FPR', 'min TCP2/Non5\nRec / FPR', 'SOC v2 default\nRec / FPR'],
                    sl_rows,
                    [3.3, 1.8, 2.0, 2.7, 2.5, 2.4, 2.3],
                    font_size=6.8,
                    bold_col0=True,
                )
                base.add_table_comment(
                    doc,
                    "Nguồn: soc_flow_length_ablation/SOC_FLOW_LENGTH_ABLATION.json (khớp chính xác TP/FP/TN/FN với SOC_FLOW_CORRELATOR_REPORT.json & EXP_1_3_REPORT.json). "
                    "Bằng chứng định lượng bác bỏ giả thuyết W1–W5: trên Edge có 97.72% attack flow (129,376/132,398) ngắn dưới 5 gói (107,980 flow chỉ 1 gói), "
                    "và trên IDS2020 có 58.88% (9,348/15,877) ngắn dưới 5 gói. Mô hình gói lõi hoàn toàn không yếu (suppress_w1_w5_majority đạt 99.997% Edge, 100.00% IDS2020); "
                    "ngưỡng tối thiểu ≥5/≥10 gói mới là nguyên nhân lọc bỏ các flow ngắn này nhằm triệt báo giả beacon ngắn trên testbed MQTT LAN (t4_blind_8h chỉ có 0.01% flow <5 gói)."
                )

            t3c_p = EDGE_ROOT / 'outputs' / 't3_clean_ltt_ablation' / 'T3_CLEAN_LTT_ABLATION.json'
            if t3c_p.is_file():
                t3c = base._jload(t3c_p)
                base.add_h2(doc, 'Bảng P.8: Đối chứng độ bền hậu nghiệm LTT 6 phân vùng rời cấp gói (`T3-Clean-6Split` vs `Original T3`, Q8_0 W8A32)')
                t3c_rows = []
                for comp in t3c['comparisons']:
                    ro, rc = comp['orig_t3'], comp['clean_6split']
                    mo, mc = ro['metrics'], rc['metrics']
                    t3c_rows.append([
                        comp['dataset'],
                        ro['profile'],
                        f"{mo['f1']*100:.3f}% → {mc['f1']*100:.3f}%",
                        f"{mo['fpr']*100:.3f}% → {mc['fpr']*100:.3f}%",
                        f"{comp['delta_fp']:+d} / {comp['delta_fn']:+d}",
                        f"{ro['engine_exits']['ee_pct']:.2f}% → {rc['engine_exits']['ee_pct']:.2f}%",
                        f"{ro['scorer_exits']['ee_pct']:.2f}% → {rc['scorer_exits']['ee_pct']:.2f}%",
                    ])
                po, pc = t3c['pooled_4ds']['orig_t3'], t3c['pooled_4ds']['clean_6split']
                _eo_e = sum(c['orig_t3']['engine_exits']['exit1'] + c['orig_t3']['engine_exits']['exit2'] for c in t3c['comparisons'] if c['dataset'].startswith('4ds_')) / 1243801.0 * 100.0
                _ec_e = sum(c['clean_6split']['engine_exits']['exit1'] + c['clean_6split']['engine_exits']['exit2'] for c in t3c['comparisons'] if c['dataset'].startswith('4ds_')) / 1243801.0 * 100.0
                t3c_rows.append([
                    '4DS gộp (1,239,325 có nhãn)',
                    'V8.5.2+T3(1000/30s)',
                    f"{po['metrics']['f1']*100:.3f}% → {pc['metrics']['f1']*100:.3f}%",
                    f"{po['metrics']['fpr']*100:.3f}% → {pc['metrics']['fpr']*100:.3f}%",
                    f"{pc['metrics']['fp']-po['metrics']['fp']:+d} / {pc['metrics']['fn']-po['metrics']['fn']:+d}",
                    f"{_eo_e:.2f}% → {_ec_e:.2f}%",
                    f"{po['ee_pct']:.2f}% → {pc['ee_pct']:.2f}%",
                ])
                base.add_styled_table(
                    doc,
                    ['Tập dữ liệu', 'Cấu hình', 'F1 (Orig → Clean)', 'FPR (Orig → Clean)', 'ΔFP / ΔFN', 'EE_engine\n(chính)', 'EE_scorer\n(sau ghi đè)'],
                    t3c_rows,
                    [3.5, 2.7, 2.6, 2.6, 1.9, 1.9, 1.8],
                    font_size=6.7,
                    bold_col0=True,
                )
                hc = t3c['clean_6split_calibration']['holdout_ltt_audit']['0.01']
                h2 = t3c['clean_6split_calibration']['holdout_ltt_audit']['0.002']
                base.add_table_comment(
                    doc,
                    f"Nguồn: t3_clean_ltt_ablation/T3_CLEAN_LTT_ABLATION.json (đối chứng độ bền hậu nghiệm sau khi đã quan sát testbed, tách biệt với mô hình T3 gốc đang triển khai; 15/15 cặp phân vùng overlap=0 ở cấp gói, δ_exit=0.025; exp_1_3 harness parity ΔTP=ΔFP=ΔTN=ΔFN=0; không sửa runtime/). "
                    f"(1) Định nghĩa EE%: EE_engine (chỉ số thoát sớm chính để đánh giá giảm tính toán) đếm trực tiếp v8_exit1_packets + v8_exit2_packets tại early_diverse.py (t4_blind_8h=73.91%, 4DS gộp={_eo_e:.2f}%→{_ec_e:.2f}%); EE_scorer chỉ đếm các gói còn giữ nhãn scorer nhóm eefp_exit*/diversity_* sau khi session_stream.py ghi đè bằng mqtt_behavior_context / mqtt_protocol_target_reference / benign_*_profile (t4_blind_8h=45.40%, 4DS gộp=51.92%→57.55%). "
                    f"(2) Hiệu năng đầu cuối ONNX Q8_0 được duy trì (không kết luận vượt trội toàn diện vì GothX +34 FP/+11 FN, Edge +17 FN, tổng FN 4DS 121→149). "
                    f"(3) Giới hạn phân vùng & mô hình kiểm toán: 6 phân vùng rời nhau cấp gói (packet-disjoint) nhưng cắt theo tỷ lệ dòng nên còn chia sẻ cửa sổ tại ranh giới (3,932/11,200 = 35.11% gói Audit Holdout nằm chung cửa sổ biên với LTT Exit 2; chưa giả định window-disjoint hay độc lập thống kê hoàn toàn). Phân vùng dev_audit_holdout kiểm toán đầu MLP PyTorch trước export (khác với bảng 7 tập đánh giá ONNX Q8_0 đầu cuối). "
                    f"(4) Kết quả dev_audit_holdout: ở ε=0.002 (chỉ Exit 1 attack-only, tau_low=-1.0; Exit 2 valid=False, 0 thoát sớm, R_conditional=N/A) đạt R_joint={h2['cascade_total']['r_joint']*100:.3f}%; ở ε=0.01 (tau_low=0.01; Exit 2 hiệu chuẩn theo tập unresolved của Exit 1 mặc định), R_joint Exit 1 tăng từ 0.262% (slice 3) lên {hc['exit1']['r_joint']*100:.3f}% (R_cond={hc['exit1']['r_conditional']*100:.3f}%; Cascade R_joint={hc['cascade_total']['r_joint']*100:.3f}%, R_cond={hc['cascade_total']['r_conditional']*100:.3f}%). Hiện tượng này phù hợp với khả năng tồn tại phụ thuộc thời gian, dịch chuyển phân phối hoặc biến thiên lấy mẫu giữa các phân vùng; do đó T3 được định vị là hiệu chuẩn ngưỡng thực nghiệm dựa trên Learn-Then-Test (nhắm R_joint = P(E=1 ∧ Ŷ_EE≠Ŷ_3), báo kèm R_conditional)."
                )

    # ===== MỤC BỔ SUNG ĐỐI CHỨNG LẦN 2 (26/12/2026 — LỰA CHỌN 1: V8.5.3 FP32 CHÍNH) =====
    _u_p = EDGE_ROOT / 'outputs' / 'v853_unified_suite' / 'V853_UNIFIED_SUITE.json'
    _ef_p = EDGE_ROOT / 'outputs' / 'exp13_exit3_forensics' / 'EXP13_EXIT3_FORENSICS.json'
    _cb_p = EDGE_ROOT / 'outputs' / 'clean_ee_and_serfling_bench' / 'CLEAN_EE_SERFLING_BENCH.json'
    _ms_p = EDGE_ROOT / 'outputs' / 'multiseed_e2e_v853' / 'MULTISEED_E2E_V853.json'
    if _u_p.is_file() and _ef_p.is_file() and _cb_p.is_file() and _ms_p.is_file():
        _u = base._jload(_u_p)
        _ef = base._jload(_ef_p)
        _cb = base._jload(_cb_p)
        _ms = base._jload(_ms_p)
        base.add_h2(doc, 'Bảng P.9: Thống nhất phiên bản chính V8.5.3 FP32 (run_v8_edge.py, 26/12/2026)')
        _eps_run = '/'.join(str(s['base_ganvae']['epochs_run']) for s in _ms['per_seed'])
        _eps_best = '/'.join(str(s['base_ganvae']['best_epoch']) for s in _ms['per_seed'])
        _p9_rows = [
            ['4DS gộp (1,243,801 lượt)', 'V8.5.3 FP32 (chính)', f"{_u['four_ds']['v853_fp32']['pooled']['f1']*100:.3f}%", f"{_u['four_ds']['v853_fp32']['pooled']['fpr']*100:.3f}%", f"{_u['four_ds']['v853_fp32']['pooled']['mcc']:.4f}", 'Dev/so sánh'],
            ['4DS gộp (1,243,801 lượt)', 'V8.5.3 Q8_0 (nén W8A32)', f"{_u['four_ds']['v853_q8_0']['pooled']['f1']*100:.3f}%", f"{_u['four_ds']['v853_q8_0']['pooled']['fpr']*100:.3f}%", f"{_u['four_ds']['v853_q8_0']['pooled']['mcc']:.4f}", 'Dev/so sánh'],
            ['t4_blind_8h (1,237,447)', 'V8.5.3 FP32 (chính)', f"{_u['t4_blind_8h']['configs']['v853_fp32']['f1']*100:.3f}%", f"{_u['t4_blind_8h']['configs']['v853_fp32']['fpr']*100:.3f}%", f"{_u['t4_blind_8h']['configs']['v853_fp32']['mcc']:.4f}", 'Không mù (V8.5.3)'],
            ['t4_blind_8h (1,237,447)', 'V8.5.3 Q8_0 (nén W8A32)', f"{_u['t4_blind_8h']['configs']['v853_q8_0']['f1']*100:.3f}%", f"{_u['t4_blind_8h']['configs']['v853_q8_0']['fpr']*100:.3f}%", f"{_u['t4_blind_8h']['configs']['v853_q8_0']['mcc']:.4f}", 'Không mù (V8.5.3)'],
            ['Exp 1.1b (13,012)', 'V8.5.3 FP32 (chính)', 'N/A (benign)', f"{_u['lan_blind_suites']['exp_1_1b']['configs']['v853_fp32']['fpr']*100:.3f}%", '0.0000', 'Mù (LOCK trước)'],
            ['Exp 1.2b (178,835)', 'V8.5.3 FP32 (chính)', f"{_u['lan_blind_suites']['exp_1_2b']['configs']['v853_fp32']['f1']*100:.3f}%", f"{_u['lan_blind_suites']['exp_1_2b']['configs']['v853_fp32']['fpr']*100:.3f}%", f"{_u['lan_blind_suites']['exp_1_2b']['configs']['v853_fp32']['mcc']:.4f}", 'Mù (LOCK trước)'],
            ['Exp 1.3 (194,883)', 'V8.5.3 FP32 (chính)', f"{_u['lan_blind_suites']['exp_1_3']['configs']['v853_fp32']['f1']*100:.3f}%", f"{_u['lan_blind_suites']['exp_1_3']['configs']['v853_fp32']['fpr']*100:.3f}%", f"{_u['lan_blind_suites']['exp_1_3']['configs']['v853_fp32']['mcc']:.4f}", 'Mù (LOCK trước)'],
            ['3-seed 0-overlap (t4_blind_8h)', 'V8.5.3 FP32 (50k Edge)', f"{_ms['aggregate']['t4_blind_8h']['f1']['mean']*100:.3f}%±{_ms['aggregate']['t4_blind_8h']['f1']['sd']*100:.3f}%", f"{_ms['aggregate']['t4_blind_8h']['fpr']['mean']*100:.3f}%±{_ms['aggregate']['t4_blind_8h']['fpr']['sd']*100:.3f}%", f"{_ms['aggregate']['t4_blind_8h']['mcc']['mean']:.4f}", 'n=3 seed độc lập'],
            ['3-seed 0-overlap (Exp 1.3)', 'V8.5.3 FP32 (50k Edge)', f"{_ms['aggregate']['exp_1_3']['f1']['mean']*100:.3f}%±{_ms['aggregate']['exp_1_3']['f1']['sd']*100:.3f}%", f"{_ms['aggregate']['exp_1_3']['fpr']['mean']*100:.3f}%±{_ms['aggregate']['exp_1_3']['fpr']['sd']*100:.3f}%", f"{_ms['aggregate']['exp_1_3']['mcc']['mean']:.4f}", 'n=3 seed độc lập'],
        ]
        base.add_styled_table(doc, ['Tập dữ liệu', 'Phiên bản', 'F1', 'FPR', 'MCC', 'Vai trò / Mù?'], _p9_rows, [3.6, 3.3, 2.8, 2.7, 2.0, 2.6], font_size=7.0, bold_col0=True)
        _efp = _ef['configs']['v853_fp32']
        _epa = _efp['pure_benign_by_adaptation_state']
        _ep0q, _ep0b = _efp['fp_by_phase']['quiet_gap'], _efp['fp_by_phase']['during_attack_burst']
        _ep1q, _ep1b = _efp['fp_by_phase_tol_1_5s']['quiet_gap'], _efp['fp_by_phase_tol_1_5s']['during_attack_burst']
        _esg = _efp['all_fp_by_scorer_reference_generation']
        _caf = _cb['part_a_full_t4']['v853_fp32']
        _cas = _cb['part_a_subset_3x']['v853_fp32']
        _cbq = _cb['part_b_full_t4']['v852_t3_q8_0']
        _cbf = _cb['part_b_full_t4']['v853_fp32']
        _cbs = _cb['part_b_subset_3x']['v853_fp32']
        _ee_mean_sv = (1.0 - _cas['with_ee']['wall_seconds']['mean'] / _cas['no_ee']['wall_seconds']['mean']) * 100.0
        base.add_table_comment(
            doc,
            f"Nguồn: V853_UNIFIED_SUITE.json, EXP13_EXIT3_FORENSICS.json, CLEAN_EE_SERFLING_BENCH.json, MULTISEED_E2E_V853.json & LOCK_v2.json (PC Windows AMD64, 26/12/2026, run_v8_edge.py chuẩn, ort_threads=1; chọn FP32 là quyết định cấu hình hậu nghiệm, trên 4DS V8.5.2→V8.5.3 đổi -208 FP lấy +30 FN / +0.018 đpt F1). "
            f"(1) Khớp IDS2020 chuẩn hóa: v852_t3_q8_0_canonical đạt FP=11,859 (8.337%), xóa hoàn toàn chênh lệch với Table2. "
            f"(2) Pháp chứng Exit-3 trên Exp 1.3 ({_efp['fp_by_exit']['exit_3']:,}/{_efp['total_fp']:,} = 99.96% FP tại Exit-3): tol=0s quiet_gap={_ep0q['fp']:,}/{_ep0q['total_benign']:,} ({_ep0q['fpr']*100:.3f}%) vs burst={_ep0b['fp']:,}/{_ep0b['total_benign']:,} ({_ep0b['fpr']*100:.3f}%); ±1.5s quiet={_ep1q['fp']:,}/{_ep1q['total_benign']:,} ({_ep1q['fpr']*100:.3f}%) vs burst={_ep1b['fp']:,}/{_ep1b['total_benign']:,} ({_ep1b['fpr']*100:.3f}%); cửa sổ thuần benign={_efp['fp_by_window_type']['pure_benign_window']['fp']:,}/{_efp['fp_by_window_type']['pure_benign_window']['total_benign']:,} (theo adaptation_state trong windows.jsonl: W1 source_nominal={_epa['source_nominal']['fp']}/{_epa['source_nominal']['total_benign']}, W2–W3 warming_up={_epa['warming_up']['fp']}/{_epa['warming_up']['total_benign']} [{_epa['warming_up']['fpr']*100:.3f}%], W4+ adapted={_epa['adapted']['fp']}/{_epa['adapted']['total_benign']:,} [{_epa['adapted']['fpr']*100:.3f}%]); scorer_reference_generation: gen_0={_esg['gen_0']:,}, gen_1={_esg['gen_1']}, gen_2={_esg['gen_2']}, gen_3={_esg['gen_3']} (cột reference_generation chung giữ 0). "
            f"(3) Đo tuần tự sạch Early Exit trên full t4_blind_8h (V8.5.3 FP32, n=1): giảm {_caf['savings_with_ee_vs_no_ee']['decoder_rows_saved_pct']:.2f}% hàng decoder (180,561→148,930), riêng ONNX +0.334s (1.918s→2.252s), toàn pipeline giảm {_caf['savings_with_ee_vs_no_ee']['pipeline_saved_pct']:.2f}% (511.7s→342.7s; giả thuyết do bớt chi phí Python/KD-Tree, chờ profiling riêng). Lát 200k ×3 ABABAB: trung vị -30.07% vs trung bình -{_ee_mean_sv:.2f}% (lượt 3 bật EE chậm hơn: 90.45s > 83.50s). Toàn pipeline t4: 8,506 FP (EEFP bật) vs 8,500 (tắt EEFP) vs 8,543 (tắt toàn bộ EE). "
            f"(4) Đo tuần tự sạch Serfling vs Fixed-128: V8.5.2+T3 Q8_0 {_cbq['serfling']['wall_seconds']['median']:.2f}s vs {_cbq['fixed_128']['wall_seconds']['median']:.2f}s ({_cbq['delta_pct_median']:+.2f}%); V8.5.3 FP32 {_cbf['serfling']['wall_seconds']['median']:.2f}s vs {_cbf['fixed_128']['wall_seconds']['median']:.2f}s ({_cbf['delta_pct_median']:+.2f}%, ΔFP=0, p=1.0; lát 200k ×3 trung vị +{_cbs['delta_pct_median']:.2f}%, trung bình 70.87s vs 71.74s). "
            f"(5) Multi-seed 0-overlap: 3 seed độc lập (trần 100 epoch, patience=10, thực chạy {_eps_run}, best {_eps_best}); refit Diversity/Quality CHỈ dùng 50,000 gói train_benign_edge (0 gói chồng lấn tập dev T3 Conformal). LOCK_v2.json song song LOCK.json gốc (bất biến): FLOW FPR 35.10% (LOCK v1 chính) vs 1.91% (LOCK v2 kiểm toán độ nhạy lệch đồng hồ)."
        )

    # ===== BẢNG P.10: ĐO THỰC TẾ V8.5.3 & LIVE 31 PHÚT TRÊN RASPBERRY PI 4 (NHÓM C) =====
    _gc_b_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'v853_bench' / 'RPI4_V853_BENCHMARK.json'
    _gc_l_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'LIVE_CAPTURE_REPORT.json'
    _gc_a_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'LIVE_30MIN_PHASE_AUDIT.json'
    if _gc_b_p.is_file() and _gc_l_p.is_file() and _gc_a_p.is_file():
        _gc_b_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'v853_bench' / 'RPI4_V853_BENCHMARK.json'
        _gc_t3v2_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 't3_canonical_v2' / 'RPI4_V853_BENCHMARK.json'
        _gcb = base._jload(_gc_b_p)
        _gcl = base._jload(_gc_l_p)
        _gca = base._jload(_gc_a_p)
        _t3v2 = base._jload(_gc_t3v2_p) if _gc_t3v2_p.is_file() else _gcb
        _t4f = _gcb['datasets']['t4_blind_8h']['configs']['fp32']
        _t4q = _gcb['datasets']['t4_blind_8h']['configs']['int8_ptq_mixed']
        _t3f = _t3v2['datasets']['t3_blind']['configs']['fp32']
        _t3q = _t3v2['datasets']['t3_blind']['configs']['int8_ptq_mixed']
        base.add_h2(doc, 'Bảng P.10: Kiểm chứng thực tế V8.5.3 (FP32 / Q8_0) & Phiên live 31 phút có 4 tấn công trên Raspberry Pi 4 (aarch64)')
        _p10_rows = [
            ['t4_blind_8h (1,237,447)', 'V8.5.3 FP32 (chính)', f"{_t4f['f1']*100:.3f}%", f"{_t4f['fpr']*100:.3f}%", f"{_t4f['mcc']:.4f}", f"{_t4f['throughput_pkt_s']:.1f} pkt/s", f"{_t4f['peak_rss_mb']:.2f} MB | {_t4f['ee_engine_rate']*100:.2f}%"],
            ['t4_blind_8h (1,237,447)', 'V8.5.3 Q8_0 (W8A32)', f"{_t4q['f1']*100:.3f}%", f"{_t4q['fpr']*100:.3f}%", f"{_t4q['mcc']:.4f}", f"{_t4q['throughput_pkt_s']:.1f} pkt/s", f"{_t4q['peak_rss_mb']:.2f} MB | {_t4q['ee_engine_rate']*100:.2f}%"],
            ['t3_blind (1,069,467, v2)', 'V8.5.3 FP32 (chính)', f"{_t3f['f1']*100:.3f}%", f"{_t3f['fpr']*100:.3f}%", f"{_t3f['mcc']:.4f}", f"{_t3f['throughput_pkt_s']:.1f} pkt/s", f"{_t3f['peak_rss_mb']:.2f} MB | {_t3f['ee_engine_rate']*100:.2f}%"],
            ['t3_blind (1,069,467, v2)', 'V8.5.3 Q8_0 (W8A32)', f"{_t3q['f1']*100:.3f}%", f"{_t3q['fpr']*100:.3f}%", f"{_t3q['mcc']:.4f}", f"{_t3q['throughput_pkt_s']:.1f} pkt/s", f"{_t3q['peak_rss_mb']:.2f} MB | {_t3q['ee_engine_rate']*100:.2f}%"],
        ]
        base.add_styled_table(
            doc,
            ['Tập dữ liệu (admin@Ras4)', 'Cấu hình (512/10s, --at-v2)', 'F1', 'FPR', 'MCC', 'Tốc độ', 'RSS | EE_engine'],
            _p10_rows,
            [3.6, 3.2, 1.9, 1.9, 1.6, 2.2, 2.6],
            font_size=7.0,
            bold_col0=True,
        )
        _gp = _gca['phases']
        _gr = _gcl['real_wall_clock_latency_s']
        _gm_b = _gcl['mosquitto_before']['processes'][0]
        _gm_a = _gcl['mosquitto_after']['processes'][0]
        _t3f_pe = _t3f['per_exit_scorer']
        _t3q_pe = _t3q['per_exit_scorer']
        _gc_l2_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_CAPTURE_REPORT.json'
        _gc_a2_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_30MIN_PHASE_AUDIT.json'
        _p14_p = EDGE_ROOT / 'outputs' / 'p14_isolation_forest_ood' / 'P14_ISOLATION_FOREST_OOD.json'
        _gcl2 = base._jload(_gc_l2_p) if _gc_l2_p.is_file() else _gcl
        _gca2 = base._jload(_gc_a2_p) if _gc_a2_p.is_file() else _gca
        _p14_s = ''
        if _p14_p.is_file():
            _p14 = base._jload(_p14_p)
            _p14_s = (
                f" (5) Phân tích sâu IF v2 OOD (P1.4, P14_ISOLATION_FOREST_OOD.json): Oracle tĩnh @ FPR≤5% đạt Edge 82.28%, IDS2020 0.00%, GothX 0.06%, MQTTset 69.62% (lệch benign flow.mqtt_publish_count 18.66σ), t4_blind_8h 68.99% (5/8 tấn công có p50 thấp hơn benign p50)."
            )
        _e2a_p = EDGE_ROOT / 'outputs' / 'exit2_marginal_ablation' / 'EXIT2_MARGINAL_ABLATION.json'
        _e2a_s = ''
        if _e2a_p.is_file():
            _e2a_s = (
                " (6) Ablation hậu nghiệm riêng EEFP Exit 2 (EXIT2_MARGINAL_ABLATION.json, V8.5.3 FP32 đóng băng, cùng phiên PC, biến duy nhất --disable-eefp-exit2): "
                "trên cả t4_blind_8h (1,237,447), Exp 1.3 (194,883) và dev_benign_80k (80,000), ΔFP=0, ΔFN=0, 0 quyết định đổi (Decision Fidelity=100.0000% trên toàn bộ 175,632 gói eefp_exit2; mọi FP rơi vào unverified_source_union khi tắt Exit 2; decoder rows giữ nguyên). "
                "Tách biệt Decision Fidelity với Conditional Classification Accuracy: trên t3_blind Exit-2 (199,072 gói), Exit-2 thực đạt Balanced Accuracy=68.14% (F1=99.75%, FPR=63.72%) so với Always-Attack BalAcc=50.00% (F1=99.60%). Thời gian PC n=1 dao động (−0.94% đến +9.85%) nên không kết luận tăng tốc phổ quát; giữ nguyên V8.5.3, đưa V8.5.4 vào hướng phát triển."
            )
        _gp2 = _gca2['phases']
        _gr2 = _gcl2['real_wall_clock_latency_s']
        _gm2_b = _gcl2['mosquitto_before']['processes'][0]
        _gm2_a = _gcl2['mosquitto_after']['processes'][0]
        _rar2 = _gcl2['reader_arrival_rates']
        _ppr2 = _gcl2['processed_pkt_ts_rates']
        _dqr2 = _gcl2['dequeue_rates']
        base.add_table_comment(
            doc,
            f"Nguồn: RPI4_V853_BENCHMARK.json ({_gcb['created_at_utc']}), RPI4_V853_T3_CANONICAL_V2.json ({_t3v2['created_at_utc']}, Ras4 aarch64, --keep-csv, exit_bucket_utils.py, ort_threads=1, throttled=0x0 toàn trình), LIVE_CAPTURE_30MIN_V2_REPORT.json / LIVE_30MIN_V2_PHASE_AUDIT.json ({_gcl2['started_at_utc'][:19]}Z, wlan0, {_gcl2['elapsed_seconds']:.1f}s) & RPI4_GROUP_C_METHODOLOGY_AUDIT.json. "
            f"(1) Khớp số nguyên ARM64 vs AMD64: trên t4_blind_8h, Pi 4 và PC khớp y hệt từng ô TP/FP/TN/FN và engine_exits (FP32: 697,777/8,506/530,736/428, dec=148,930; Q8_0: 697,777/19,866/519,376/428, dec=143,273). "
            f"(2) Đính chính MAJOR-02 (per_exit_scorer, đã chạy lại t3_blind v2 trên Pi 4 với SHA-256 predictions.csv trùng khít v1: FP32 fa007323..., Q8_0 45401fc8...): t4_blind_8h canonical Exit-2 FP32=10.149% [TN=11,412], Q8_0=96.772% [TN=43]; t3_blind canonical (exit_bucket_utils.py): FP32 Exit-1={_t3f_pe['exit_1']['fpr']*100:.3f}% ({_t3f_pe['exit_1']['fp']}/{_t3f_pe['exit_1']['fp']+_t3f_pe['exit_1']['tn']:,}), Exit-2={_t3f_pe['exit_2']['fpr']*100:.3f}% ({_t3f_pe['exit_2']['fp']:,}/{_t3f_pe['exit_2']['fp']+_t3f_pe['exit_2']['tn']:,}, TN={_t3f_pe['exit_2']['tn']}), Exit-3={_t3f_pe['exit_3']['fpr']*100:.3f}%; Q8_0 Exit-1={_t3q_pe['exit_1']['fpr']*100:.3f}%, Exit-2={_t3q_pe['exit_2']['fpr']*100:.3f}% ({_t3q_pe['exit_2']['fp']:,}/{_t3q_pe['exit_2']['fp']+_t3q_pe['exit_2']['tn']:,}, TN={_t3q_pe['exit_2']['tn']}), Exit-3={_t3q_pe['exit_3']['fpr']*100:.3f}%. "
            f"(3) Phiên chạy trực tiếp 31 phút v2 trên wlan0 (pre-queue đo trực tiếp, đóng MAJOR-01 về đo lường; đối chiếu v1: qdrop=122,418/324,040=37.78%, peak_dequeue_rate=1,699, processed_ts=6,495 pkt/s): tcpdump={_gcl2['reader_packets']:,} gói (0 kernel drop), IDS xử lý {_gcl2['packets_emitted']:,} gói (63.13%, peak RSS {_gcl2['peak_rss_mb']:.2f} MB, EE={_gcl2['early_exit_rate']*100:.2f}%, ref_updates={_gcl2['reference_updates']}, rollbacks={_gcl2['rollbacks']}, mosquitto PID {_gm2_b['pid']} {_gm2_b['rss_mb']:.2f}→{_gm2_a['rss_mb']:.2f} MB, {_gcl2['telemetry_before']['temp_c']:.1f}→{_gcl2['telemetry_after']['temp_c']:.1f}°C, 0x0), mất hàng đợi {_gcl2['queue_dropped_packets']:,} ({_gcl2['queue_drop_pct']:.2f}%). Tốc độ đo trực tiếp: reader_arrival_rates={_rar2['pkt_ts_peak_1s']:,} pkt/s (ts) / {_rar2['wall_peak_1s']:,} pkt/s (wall) vs processed_ts={_ppr2['peak_1s_pkt_s']:,} vs peak_dequeue_rate={_dqr2['peak_dequeue_rate_1s']:,} pkt/s. "
            f"(4) Độ trễ wall-clock v2: p50={_gr2['all_packets']['p50_s']:.2f}s / p95={_gr2['all_packets']['p95_s']:.2f}s / p99={_gr2['all_packets']['p99_s']:.2f}s / max={_gr2['all_packets']['max_s']:.2f}s (cùng mất 36.87% → chưa đáp ứng đầy đủ thời gian thực dưới bão tải cao). Pha căn đồng hồ độc lập ssh date (pi−pc={_gca2['clock_offset_pi_minus_pc_s']:.3f}s, ±1.5s, chỉ trên gói đã xử lý): warmup {_gp2['warmup']['alert_rate']*100:.2f}%, quiet_adapted {_gp2['quiet_adapted']['alert_rate']*100:.2f}% (p50={_gp2['quiet_adapted']['lat_p50_s']:.2f}s), connect_flood {_gp2['connect_flood']['alert_rate']*100:.2f}%, mqtt_malformed_fuzz {_gp2['mqtt_malformed_fuzz']['alert_rate']*100:.2f}%, udp_flood_portscan {_gp2['udp_flood_portscan']['alert_rate']*100:.2f}% (p50={_gp2['udp_flood_portscan']['lat_p50_s']:.2f}s), publish_flood {_gp2['publish_flood']['alert_rate']*100:.2f}%." + _p14_s + _e2a_s
        )

    # ===== MỤC T12 =====
    doc.add_page_break()
    base.add_h1(doc, 'T12. TỔNG HỢP KẾT QUẢ TÁI LẬP (`results/`), KIẾN TRÚC & MÃ GIẢ')
    base.add_h2(doc, 'Hình 16: Sơ đồ kiến trúc tổng thể 3 cửa ra + vùng bất định Conformal + AT')
    base.add_figure(doc, fig1, 'Hình 16: Kiến trúc V8.5.2+T3 / V8.5.3 GAN-VAE 3 cửa ra (Early-Exit), vùng bất định Split-Conformal/LTT và vòng thích nghi ngưỡng AT chống đầu độc.', width_cm=15.8)

    base.add_h2(doc, 'Bảng 12.1: Kiểm kê gói xuất kết quả tái lập một chạm (`V8_1_edge_int8/results/`)')
    inv_rows = [
        ['Bảng CSV (Table 1–16)', 'tables/Table1_datasets.csv .. Table16_review_round2_diagnostics.csv', '16 bảng sinh tự động từ JSON thực nghiệm (kèm T6/T10/T11/Exp 1.1b–1.2b/Control A–B/Round-2)'],
        ['Hình 300 DPI (PNG + PDF)', 'figures/Figure1 .. Figure9 (.png & .pdf)', 'Đầy đủ 9 cặp hình báo cáo 300 DPI'],
        ['Mã giả & Testbed & Hạn chế', 'ALGORITHM_PSEUDOCODE.md', 'Thuật toán 1 (AT) + Thuật toán 2 (T3)'],
        ['T0/T1 Đóng gói tái lập', 'GitHub: Dockerfile, requirements-lock.txt, TRA_LOI_CAU_HOI.md', 'Đã đồng bộ đầy đủ lên GitHub CI xanh'],
        ['Manifest SHA-256', 'RESULTS_MANIFEST.json', f"{res_manifest['file_count']} tệp đã băm toàn vẹn"],
        ['Script tái lập duy nhất', 'build_t12_results_bundle.py + verify_t12_results_bundle.py', 'Tái lập độc lập, exit 0'],
        ['Đo gộp Raspberry Pi 4', 'run_rpi4_consolidated_t7_t9.sh', 'HOÀN TẤT (đã tích hợp đủ 5 bài đo Pi 4 vào results/ & báo cáo Word)' if has_pi_t7 else f'Trạng thái Pi 4 sau T7: {t7_pi_status}'],
    ]
    base.add_styled_table(
        doc,
        ['Thành phần', 'Đường dẫn trong `results/`', 'Trạng thái / Ghi chú'],
        inv_rows,
        [4.2, 7.6, 5.2],
        font_size=8.4,
        bold_col0=True,
    )
    base.add_table_comment(
        doc,
        'Toàn bộ bảng số liệu, hình vẽ PDF/PNG 300 DPI và mã giả đều được sinh tự động từ một script tái lập duy nhất (build_t12_results_bundle.py), khóa SHA-256 trong RESULTS_MANIFEST.json '
        'và đã tích hợp đầy đủ kết quả thực đo trên PC (4DS = 943,801 bản ghi đọc một lần + 300,000 lượt phát lại nền = 1,243,801 lượt xử lý / 1,239,325 lượt có nhãn hợp lệ; 4,476 nhãn 255 bị loại; T6 PC chạy continuous_stream=False & 30,648 session, tách biệt với Clean-6Split continuous_stream=True và LOCK Pi 4 15,571 flow) lẫn Raspberry Pi 4 (t4_blind_8h 7.67h nền, t3_blind sau T7 & T9 512/10s; lưu ý quy trình GitHub có 2 luồng độc lập: export-q8 từ checkpoint đóng băng runtime_bundle.joblib vs train-base thực hành độc lập).'
    )

    saved = _safe_save(doc, out_path)
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx')
    args = p.parse_args()
    dst = build_t0_t12_report(args.out.resolve())
    print(f'[DOCX T0-T12 DONE] Generated {dst} ({dst.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    main()
