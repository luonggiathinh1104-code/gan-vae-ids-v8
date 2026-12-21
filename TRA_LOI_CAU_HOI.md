# TÀI LIỆU ĐỐI CHIẾU NGUỒN GỐC ARTIFACT & GIẢI TRÌNH KỸ THUẬT (T0)

Tài liệu này trả lời đầy đủ các yêu cầu mục **T0 (T0.1 – T0.5)** trong *Kế hoạch cải tiến và phân công công việc V8.1*, thống nhất bộ số liệu chính thức sau đợt sửa đổi **07/12 – 15/12/2026**, công khai minh bạch các thành phần đã sử dụng dữ liệu test/GothX hoặc nhãn tấn công, và trình bày 3 điểm phương pháp luận cần thống nhất với Giảng viên hướng dẫn & NCS trước khi triển khai T2–T4.

---

## 1. Bảng nguồn gốc chi tiết toàn bộ Artifact trong `runtime/` (T0.1 & T0.2)

Toàn bộ các script tạo artifact gốc dưới đây đã được đóng gói bổ sung vào thư mục **`V7_early_exit_builders/`** trong gói ZIP (copy nguyên trạng từ `V7_early_exit/` và `Luu_tru_nghien_cuu/2026_11_04/`).

| Artifact (`runtime/`) | Script tạo gốc (trong `V7_early_exit_builders/`) | Dữ liệu đầu vào khi fit/calibrate | Dùng nhãn tấn công? | Dùng GothX? |
|---|---|---|---|---|
| `model.pkl` / `runtime_bundle.joblib` *(GAN-VAE `"edge-only-frozen-v1"`, 71 đặc trưng, latent 48)* | `source_only_adaptation/train.py`, `build_runtime.py`, `prepare_source.py` | Chỉ lưu lượng bình thường miền nguồn `Edge` (`benign_only.npz` từ `Edge-IIoTset`, không mở file tấn công) | **Không** (`no_attack_labels_for_fit_or_selection = True`) | **Không** |
| `admission.joblib` | `project_checks_builders/build_buffered_reference_v4.py` *(copy bởi `bootstrap_v7_final.py`)* | `Edge benign_only.npz` (`train`, `calibration`) | **Không** | **Không** |
| `diversity.joblib` *(3 nhóm + `diversity_head`)* | `r744_diversity_and_profiles/train_r744.py`, `fit_r744_*.py` | `Edge benign_capture.npz` (splits `0..7`; splits `8..9` giữ lại) | **Không** (`no_attack_files_opened = True`) | **Không** |
| `window_profiles.json` | `project_checks_builders/calibrate_windows.py` / `session_behavior_r743/calibrate_windows.py` | `normal_15_calibration.npz` (Edge benign) | **Không** | **Không** |
| `source_media_envelope.json` | `project_checks_builders/calibrate_media_envelope.py` | 10 capture Edge benign (`14.pcap..23.pcap`, 40k gói đầu/file) | **Không** | **Không** |
| `control_profile.json` & `population_profile.json` | `r744_diversity_and_profiles/calibrate_r744_opt90.py` | `normal_15_calibration.npz` (Edge benign) | **Không** | **Không** |
| `event_review_profile.json` | `project_checks_builders/build_calibrated_event_review.py` | Capture sự cố mất kết nối giả lập bình thường (`benign_outage.pcap`) | **Không** | **Không** |
| `mqtt_behavior.joblib` & `behavior_profile.json` | `gothx_cold90_behavior_study/runtime_behavior.py` + `project_checks_builders/build_gothx_cold90.py` | Dữ liệu benign (`PCAP_MQTTSET/capture_1w.pcap:120k`, `19.pcap:80k`, `benign_heldout.pcap`) | **Không** (`attack_labels_used_for_fit = False`) | **Có dùng để chọn/đối chiếu** *(xem Mục 2)* |
| `quality_exit.joblib` | `ee_quality_20261107/research.py`, `build_candidate.py` | Dữ liệu benign (`capture_1w.pcap:120k`, `19.pcap:80k`, `benign_heldout.pcap`) | **Không** | **Không** (`gothx_for_fitting_or_threshold_selection = False`) |
| `benign_protocol.joblib` *(chỉ bật DNS)* | `protocol_profiles_20261110/study.py`, `benign_protocol.py`, `select_dns.py` | 10 capture `DNN_EDGE_PCAP` (benign, chia 3 phần fit/cal/val) | **Không** | Có dùng để chẩn đoán FP sau GothX |
| `session_quality.joblib` | `benign_sessions_20261110/experiment.py`, `early_chain_20261110/experiment.py` | Capture benign nguồn (chia fit/cal/val theo hash phiên) | **Không** | Đánh giá phát triển trên corpus đã biết |
| `eefp_model.pkl` & `eefp_exit1/2.onnx` | `V8_eefp/train_eefp.py` + `V8_1_edge_int8/export_and_quantize.py` | 9 đoạn PCAP tách biệt gói từ `MQTT_IDS2020`, `DNN_EDGE_PCAP`, `PCAP_MQTTSET` | **CÓ** (`compute_eefp_targets` dùng `y_true`) | **Không** (`0` gói GothX) |
| `runtime/models/int8_ptq_mixed/*.onnx` (`Q8_0`) | `V8_1_edge_int8/quantize_q8_0.py` | Chuyển đổi thuần trọng số từ `runtime/models/fp32/*.onnx` (`block_size=16`) | **Không** | **Không** |

> **Lưu ý về khả năng tái tạo khớp hash từng bit:** Do các file `.joblib`/`.json` phụ trợ của R7.4.6 (`14` artifact ở trên) được xây dựng trên toàn bộ kho capture gốc `D:\Dataset\` (`18.30 GB`), gói ZIP gọn (`74.46 MB` chứa tập chuẩn `1.243.801` gói) cung cấp **đầy đủ mã nguồn builder** trong `V7_early_exit_builders/` để kiểm tra, còn việc chạy lại từ đầu toàn bộ các script `R7.4.x` và `train_eefp.py` cần gắn đường dẫn tới kho PCAP gốc `18.30 GB`.

---

## 2. Công khai minh bạch: Thành phần nào đã dùng GothX, dữ liệu test hoặc nhãn tấn công (T0.3)

1. **Ranh giới giám sát của hệ thống V8.1:**
   * **GAN-VAE nền + Bộ thích nghi AT (`TargetReference`, `MediaTarget`):** Học và thích nghi **không dùng nhãn tấn công** (chỉ train benign miền `Edge`, lúc chạy cập nhật tham chiếu bằng lọc bảo thủ không nhãn).
   * **Tầng thoát sớm EEFP (`V8_eefp/train_eefp.py`):** Huấn luyện **có giám sát** dùng `y_true` trong `compute_eefp_targets(y1, y2, y3, y_true)`. Không gộp chung EEFP vào phát biểu "toàn hệ thống không dùng nhãn tấn công".
2. **Dữ liệu `train_eefp.py` vs. tập test:**
   * `DEFAULT_DEV_SPECS` trong `V8_eefp/train_eefp.py` sử dụng `0` gói từ `GothX v1` (cũng loại bỏ các file tấn công nhỏ của `MQTTset` như `malformed`, `flood`, `slowite`, `bruteforce`).
   * Tuy nhiên, các đoạn dev trong `MQTT_IDS2020`, `DNN_EDGE_PCAP`, `PCAP_MQTTSET` dùng chung file capture gốc (chỉ dịch `skip_packets` để `0%` trùng gói với tập test), nên không được tính là capture độc lập hoàn toàn.
3. **Mức độ sử dụng `GothX v1` trong quá trình phát triển:**
   * `GothX v1` **không bao giờ đi vào trọng số mạng neural** (`model.pkl`), `diversity.joblib`, `quality_exit.joblib`, hay `eefp_model.pkl`.
   * Tuy nhiên, ở pha phát triển `R7.4.4.4-cold90` (`build_gothx_cold90.py`), `GothX` được dùng để đánh giá và lựa chọn bộ chuẩn hành vi phiên (`mqtt_behavior.joblib`), và trong bản sửa `07/12` (`V8_1_edge_int8`), kết quả trên 4 dataset (bao gồm `GothX`) được dùng để chẩn đoán hiện tượng co hẹp tham chiếu `normal_after` trước khi sửa `anchor_floor`, `warming_up`, `online_ref_ok`.
   * **Kết luận chuẩn xác:** 4 dataset hiện có (kể cả `GothX v1`) đóng vai trò **bộ kiểm chứng hồi quy & phát triển cross-domain**, **không phải tập kiểm định mù độc lập (`blind independent validation`)**. Thuật ngữ `"zero-shot"`, `"unseen"`, `"zero-day"` đã được thu hồi khỏi tất cả báo cáo.

---

## 3. Thu hồi bảng `Q8_0` ngày 04/12 & Bộ số liệu chính thức duy nhất (T0.4)

* **Thu hồi chính thức:** Bảng kết quả `Q8_0` ngày **04/12/2026** (tổng `610.4s`, `mqtt_ids2020_260k F1=93.137% / FPR=11.716%`) đã lỗi thời và bị loại bỏ hoàn toàn.
* **Đính chính thuật ngữ lượng tử hóa `Q8_0` (`int8_ptq_mixed`):** `Q8_0` là **nén trọng số 8-bit theo khối (`W8A32`, `block_size=16`)** (lưu `int8` + scale `fp32`, giải nén về `fp32` qua node `Cast + Mul + Reshape` rồi nhân ma trận bằng `FP32` — khác với `int8_w8a32_qat` dùng `DequantizeLinear`), giảm kích thước 5 mạng từ `182.33 KB → 64.59 KB` (`2.82×`). Mức tăng tốc `2.12×` trên Pi 4 (`03/12` vs `24/11`) đến từ **tối ưu pipeline Python/ONNX**, không phải từ `Q8_0`.

### Bộ số liệu chính thức trên CÙNG PHIÊN BẢN CODE (sau 07/12/2026, `1.243.801` gói)

| Dataset | Gói tin | `FP32` (F1 / Rec / FPR) | `Q8_0 W8A32` (F1 / Rec / FPR) | ΔFP / ΔFN | `FP32` EE% / Dec | `Q8_0` EE% / Dec | Time `FP32` / `Q8_0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mqtt_ids2020_260k` | 260,000 | 95.279% / 99.978% / 7.872% | **95.279% / 99.978% / 7.872%** | **+0 / +0** | 80.04% / 28,826 | 80.10% / 28,826 | 81.6s / 67.2s |
| `gothx_v1` | 298,561 | 97.935% / 99.851% / 2.002% | **97.930% / 99.844% / 2.003%** | **+3 / +7** | 66.88% / 43,856 | 64.75% / 50,072 | 131.5s / 98.8s |
| `mqttset` | 285,240 | 99.391% / 99.993% / 0.519% | **99.391% / 99.993% / 0.519%** | **+0 / +0** | 74.59% / 26,631 | 74.59% / 26,631 | 155.0s / 126.8s |
| `edge` | 400,000 | 99.777% / 99.987% / 0.435% | **99.776% / 99.987% / 0.436%** | **+3 / +0** | 82.46% / 25,961 | 83.22% / 25,963 | 152.7s / 169.3s |
| **TỔNG** | **1,243,801** | **Chuẩn tham chiếu ONNX** | **Khớp sát 100% FP32** | **+6 / +7** | **76.41% / 125,274** | **76.15% / 131,492** | **520.7s / 462.1s** |

*(Đối chứng độ trễ cửa sổ `T9` trên GothX 68.380 gói: `--realtime-profile` (`max_packets=256, max_buffer_seconds=5.0, adaptive_flush_seconds=2.0`) đạt `F1=97.937%, FPR=2.592%, p50=0.574s, p95=3.155s` so với mặc định `p50=2.329s, p95=12.016s`.)*

---

## 4. Giải trình ranh giới Stage 1 ↔ Stage 2 trong `run_end_to_end.py` (T0.5)

* **Hai Stage độc lập về không gian đặc trưng để minh họa rõ hai mục tiêu:**
  1. **Stage 1 (`V5_baseline`, 34 đặc trưng gói đơn):** Train mới hoàn toàn GAN-VAE trên `datasets/edge/` (`100.000` gói bình thường) và chạy kiểm chứng sụp đổ khi gặp lệch miền (`GothX v1`, FPR tĩnh ~99,6%). Stage 1 chạy nhanh (~54 giây) trên bất kỳ máy nào không cần kho PCAP 18.3 GB gốc.
  2. **Stage 1.5 (`quantize_q8_0.py`) & Stage 2 (`V8_1_edge_int8`, 71 đặc trưng gói + cửa sổ):** Dùng kiến trúc V8.1 đầy đủ (cũng được train benign-only trên `Edge` theo script trong `V7_early_exit_builders/source_only_adaptation/train.py`, đóng băng backbone + 14 artifact R7.4.6 + EEFP, sau đó Stage 1.5 tái nén trực tiếp sang `Q8_0 W8A32` từ ONNX FP32), rồi đánh giá độc lập tác động của **Thích nghi Concept Drift (`AT ON vs --fixed`)** và **Thoát sớm (`EE ON vs OFF`)** trên toàn bộ `1.243.801` gói.
* Lý do không nạp thẳng trọng số Stage 1 (34 chiều) sang Stage 2 (71 chiều): mạng Stage 2 có chiều đầu vào 71 (34 cơ bản + 22 cấu trúc MQTT + 15 thống kê cửa sổ luồng) và gắn liền 14 bộ hiệu chuẩn thống kê benign-only của R7.4.6.

---

## 5. Ba điểm kỹ thuật đề nghị thống nhất với Thầy & NCS trước khi triển khai T2 – T5

1. **Bảo đảm Conformal tĩnh (`FPR ≤ α ở mọi dataset benign`) dưới Concept Drift (Mục T3):**
   - Split Conformal chuẩn chỉ bảo đảm `FPR ≤ α` khi dữ liệu test khả hoán (cùng phân phối) với calibration nguồn. Khi chuyển mạng mới (drift trước khi AT thích nghi), FPR pha khởi động lạnh W1–W2 chắc chắn vượt `α`. Đề xuất dùng **Online/Adaptive Conformal Inference (ACI)** kết hợp tham chiếu AT, hoặc cam kết `FPR ≤ α` trên miền nguồn và sau giai đoạn warm-up AT.
2. **Hiệu chỉnh `τ_high` (thoát sớm nhánh Attack) khi loại bỏ 100% nhãn tấn công (Mục T3.1–T3.3):**
   - Nếu tập calibration của LTT chỉ toàn dữ liệu benign (`y3 ≈ 0`), sẽ không có mẫu tấn công để bảo đảm cận sai khác $P(\text{Exit}_1 \neq \text{Exit}_3) \le \varepsilon$ ở ngưỡng trên `τ_high`. Xin ý kiến thầy giữa 2 phương án: *(a)* chỉ thoát sớm có bảo đảm conformal ở nhánh Normal (`< τ_low`), giữ gói nghi ngờ đi tiếp; hoặc *(b)* dùng tập calibration không nhãn hỗn hợp trên luồng thực tế để đo đồng thuận `y1 == y3`.
3. **Thứ tự ưu tiên theo định luật Amdahl & Phạm vi đo trên Pi 4 (Mục T4, T5, T6.2, T7):**
   - Trên Pi 4, 3 mạng neural chỉ chiếm `< 1%` thời gian xử lý (`~9 µs / 1.380 µs/gói`), còn `> 99%` là xử lý gói/phiên Python. Vì vậy nên làm **T7 (tối ưu Python/Cython trước)** rồi mới đo mức tiết kiệm năng lượng (`J/gói`) của EEFP ở T3/T5. Đồng thời, nếu chưa có sẵn phần cứng đo dòng USB có log (UM25C/INA219) và thời gian chạy hàng chục triệu gói (18.3 GB) × 9 mô hình đối chứng × 5 lần trên Pi 4 vượt khung ĐATN, kính xin thầy khoanh vùng số lượng baseline tiêu biểu (4–5 mô hình) và giới hạn mẫu cố định theo seed cho tập kiểm định ĐATN.
