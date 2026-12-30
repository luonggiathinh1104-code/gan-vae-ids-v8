# GAN-VAE IDS — Dual V5.3.1 Deployment Clean (Edge-only, Không Luật Phát Hiện Tấn Công, Unsupervised Online Domain Adaptation)

[![Run GAN-VAE IDS Pipeline](https://github.com/luonggiathinh1104-code/gan-vae-ids-v8/actions/workflows/run_pipeline.yml/badge.svg)](https://github.com/luonggiathinh1104-code/gan-vae-ids-v8/actions/workflows/run_pipeline.yml)

> **CHỈ DẪN TẢI & SỬ DỤNG CHÍNH THỨC (Tránh tải nhầm bản cũ):**
> - **Phiên bản chính thức mới nhất:** **[`dual_v531/`](dual_v531/)** (tag **`v5.3.1-dual-final`**) — gồm trọn bộ runtime suy luận biên (`dual_v531/ids.py`), trọng số đóng băng ONNX `FP32` & `Q8_0 W8A32` (`dual_v531/artifacts/`), và mã huấn luyện/hiệu chuẩn đầy đủ (`dual_v531/research/`).
> - **Các thư mục `V8_1_edge_int8/`, `training/`, `checkpoints/`, `run_pipeline.py` và các tag `v8.5.3-*` là BẢN CŨ (`DEPRECATED`)** chỉ giữ lại làm đối chứng lịch sử cho báo cáo Nhận xét lần 2 & lần 3 — **KHÔNG dùng để triển khai**.

---

## Phiên bản chính thức mới nhất — `Dual V5.3.1 Deployment Clean` (`dual_v531/`)

Phiên bản triển khai biên độc lập, đóng băng hoàn toàn theo định hướng **Edge-only, không dùng luật phát hiện tấn công viết tay, không dùng parser MQTT/cổng dịch vụ, không dùng đầu thoát sớm có giám sát (`EEFP`)**:

- **Kiến trúc & nén trọng số (`Q8_0 W8A32, block_size=16`):** 48 đặc trưng thống kê tầng L2–L4 độc lập giao thức ứng dụng → `Encoder Stage 1` (`16D`, đồ thị tương đồng luồng Kish) → `Encoder Tail` (`48D`, Latent AT) → **Stage-2 True Early Exit** (bỏ qua toán học `Decoder` khi $\log(1 + T_{\text{lat}}^2) > \tau_{\text{kjoint}} = 7.8431$) → `Decoder` (`Reconstruction AT`). Nén 3 mạng ONNX từ **`151,415 B` → `52,518 B`** (**`2.88×`**, `-65.3%`; giải lượng tử về `FP32` khi suy luận, không phải `W8A8`).
- **Kết quả đối chứng lịch sử trên 8 tập (`2,863,502` gói hợp lệ, `Q8_0 W8A32 + kish-dual-ee-s2`, `--ort-threads 1`):**
  - Tổng hợp: **`MCC = 0.95973`**, **`F1 = 98.1376%`**, **`Recall = 98.8871%`**, **`FPR = 3.0374%`** (`TP=1,514,827`, `FP=40,447`, `TN=1,291,179`, `FN=17,049`), đạt **`FPR < 10%` trên `8/8` tập**, **`IDS2020 Phase 1 Recall = 96.25%`**, bỏ qua **`51.23%`** hàng `Decoder` (`76.70%` trên `Exp 1.3`), đồng thuận **`99.9535%`** với `FP32` và **`2,863,501 / 2,863,502`** với `Q8_0 Joint`.
  - Chi tiết biên nhận đối chứng từng kiểu tấn công (`MCC` & `Macro-recall` từng tập): xem `reports/receipts/dual_v531_rpi4_20261230/V531_PER_ATTACK_METRICS.json` và `reports/BAO_CAO_TRA_LOI_NHAN_XET_LAN3_GANVAE_IDS_V8_v2.docx`.
- **Đo thực tế trên Raspberry Pi 4 (`aarch64`, ARM Cortex-A72, `ORT/BLAS=1`, `throttled=0x0`):**
  - Thông lượng end-to-end (`Exp 1.3`, `194,883` gói, 3 vòng xen kẽ): **`17.5789 s`** (**`11,086.2 pkt/s`**, `VmHWM = 117.08 MiB`, nhanh hơn `-5.17%` so với `Q8_0 Joint` và `-5.49%` so với `FP32 Joint`; riêng khối `Decoder` giảm **`-72.59%`**, `3.65×`; toàn khối 3 mạng ONNX giảm **`-33.44%`**, `1.50×`).
  - Khớp xuyên kiến trúc **ARM64 vs PC x86_64**: **`0 / 207,895`** sai khác nhãn dự đoán và mã thoát (`max |Δscore| ≤ 4.37e-6`), kiểm thử `pause/resume` ARM64 khớp từng bit.
  - **Năng lượng thực tế (KOWSI USB-C Power Meter, 4 vòng `Exp 1.3` = `779,532` gói / `72.11 s`):** nền `3.0–3.4 W`, chạy IDS `5.363 V × 0.848 A = 4.549 W` (`ΔP = 1.149–1.549 W`) → **`0.4208 mJ/gói`** tổng bo mạch (**`0.1063–0.1433 mJ/gói`** phần tăng thêm của IDS).
- **Kiểm chứng nhanh `Dual V5.3.1`:**
  ```bash
  pip install -r dual_v531/requirements_rpi4.txt
  python -B -X utf8 dual_v531/verify_package.py
  python -B -X utf8 dual_v531/ids.py --precision q8_0_w8a32 --mode kish-dual-ee-s2 --ort-threads 1 \
    --pcap datasets/exp_1_3/exp_1_3_wlan0.pcap --out outputs/demo_dual_v531
  # Bộ mã nguồn nghiên cứu 48 đặc trưng đầy đủ (tách biệt hẳn với training/train_base_ganvae.py 71 đặc trưng cũ):
  python -m pip install -r dual_v531/research/requirements.txt
  python -B -X utf8 dual_v531/research/verify_handoff.py --out outputs/hand531_test
  ```
  Xem hướng dẫn đầy đủ, chứng minh nguồn gốc trọng số và lệnh đánh giá lịch sử (`eval_historical.py`) tại [`dual_v531/research/README.md`](dual_v531/research/README.md).
- **Đánh giá tập mù độc lập 24 giờ (`P2.6`, 1 lượt duy nhất trên Raspberry Pi 4, `LOCK.json` khóa SHA-256 trước khi chạy, `50/50` luồng kiểm toán PASS):**
  - Toàn tập (`26` tệp PCAP, `100% EN10MB`, `0` loopback, **`1,628,028` gói** gồm 24h benign + 8 tấn công LAN mới): **`MCC = 0.9651`**, **`Macro-recall (8 tấn công) = 100.00%`** (`0` FN trên cả 8 loại tấn công), **`F1 = 96.98%`**, **`FPR = 1.056%`** (`TP=235,816, FP=14,708, TN=1,377,504, FN=0`; `Always-Attack F1 = 25.30%`). Riêng 24h benign (`1,379,302` gói): **`FPR = 1.006%`** (`0.058%–2.196%` theo giờ; minh bạch khoảng PC sleep `45.2 phút` & reconnect `12` client). Chạy trực tiếp trên Pi 4: `233.62s` (`6,968.7 pkt/s`, `VmHWM = 189.22 MiB`, `39.4→43.3°C`, `throttled=0x0`).
- **Phiên chạy trực tiếp 31.1 phút có 4 đợt flood (`P2.8`, Raspberry Pi 4 `wlan0` live `tcpdump | tee | Dual V5.3.1`):**
  - **`447,033` gói** (`1,868.9s`, `publish_flood 164,950` + `udp_flood 306,100` + `connect_flood 1,878` + `mqtt_malformed_fuzz 2,017`): **`MCC = 0.9601`**, **`Macro-recall = 98.95%`**, **`F1 = 99.57%`**, **`FPR = 5.61%`** (`0.88%` lúc yên tĩnh), độ trễ phát hiện thực tế **`0.13s–1.23s`**, **`0` queue drops** (`max depth 24,874`), **`0 / 447,033` lệch live vs offline**, `VmHWM = 116.80 MiB`, `Decoder skip = 85.44%`, `36.5→45.2°C (0x0)`. Minh bạch vận hành: dưới đỉnh UDP flood `>10k pkt/s` kèm `tee` ra thẻ SD, `tcpdump` ghi nhận `18,270 / 465,319` gói rơi ở kernel (`3.93%`); `ids.py --stdin-pcap` bản đóng băng gặp `_queue.Empty` khi lặng `>1s` nên chạy qua wrapper bọc nguyên `DualV531StreamProcessor`.
- **Độ biến thiên 3 seed huấn luyện trọn chuỗi (`P2.5`, seeds `104, 202, 303`, đủ 40–60 epoch → ONNX → hiệu chuẩn Edge → `Q8_0 W8A32 + EE S2`):**
  - `tau_kjoint = 7.9899 ± 0.2708` (`N2_holdout FPR = 0.95% ± 0.09%`, `3/3` seed đạt `FPR < 10%`): trên `t4_blind_8h` đạt **`MCC = 0.9852 ± 0.0011`**, **`F1 = 99.36% ± 0.05%`**, **`FPR = 1.68% ± 0.12%`**, **`0` FN trên cả 3 seed**; trên `Exp 1.3` đạt **`MCC = 0.9416 ± 0.0121`**, **`Macro-recall = 99.12% ± 0.55%`**, **`F1 = 99.33% ± 0.13%`**, **`FPR = 7.07% ± 3.09%`** (`3.53%–9.24%`).
- **Biên nhận & báo cáo mới nhất:** `reports/BAO_CAO_TRA_LOI_NHAN_XET_LAN3_GANVAE_IDS_V8_v3.docx`, `reports/BAO_CAO_TRA_LOI_NHAN_XET_LAN3_GANVAE_IDS_V8.md`, `reports/receipts/dual_v531_rpi4_20261230/` (PC, Pi 4, KOWSI energy, `P2.5`, `P2.6`, `P2.8`), và `reports/receipts/review_lan_3_ablation/` (Việc 1 & 12 tệp `.csv.gz` Việc 2).

---

## Phiên bản đối chứng lịch sử — GAN-VAE IDS V8.5.2+T3 & V8.5.3 (Self-Contained Release)

Repository cũng lưu giữ đầy đủ **mã nguồn lịch sử V8.5.x, dữ liệu huấn luyện/hiệu chuẩn/kiểm thử (zero hardcoded path), trọng số ONNX FP32 & Q8_0 (W8A32), 11 mô hình đối chứng T4, bộ kiểm định XAI (`V8_1Exp`), bộ công cụ testbed Pi 4 (`T2_mqtt_testbed`), bảng/hình `results/` và các báo cáo Word `T0–T12`**.


>
> - **Thuật ngữ chính xác:** **Phát hiện bất thường dựa trên GAN-VAE kết hợp Early-Exit, thích nghi miền trực tuyến và cơ chế bảo lưu cảnh báo mô hình nguồn theo ngữ cảnh phiên (`preserve_unverified_source_alerts`)**. Hệ thống không sử dụng luật giao thức để tự động gán nhãn Attack khi không có bằng chứng bất thường từ mô hình (`0` luật ép Attack, `0` nhánh phụ giảm FP). *(Không tuyên bố "thuần AI 100% không điều kiện phiên".)*
> - **Chuẩn hóa `WinDisjoint` 6-Split EEFP (`T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227`):** `140,000` gói dev (`definite_attack=0`, `shared_windows_total=0` giữa toàn bộ 6 phân vùng rời nguyên cửa sổ); kiểm toán holdout `8,627` gói (`ε=0.01`, `α=0.01`): `Cascade=78.68%` (`5` lệch, `r_joint=0.058%`, `r_cond=0.074%`); kiểm toán Split-Conformal 3 thước đo (`p≤α` trong `~y`: Ex1 `0.000%`, Ex2 `0.841%`; trên toàn `hold_ben`: công khai `227/227` benign `y2=1` qua cổng p-value; FPR mô phỏng tại Exit: Ex1 `0.000%`, Ex2 `3.827%`). **Công khai hạn chế cổng p-value Conformal:** do tập hiệu chuẩn lọc `nom_cal = conf_cal & (~def_atk) & (~y)`, toàn bộ ứng viên Attack trên `140,000` gói dev vượt `max(s_cal)` (Ex1 `0.914290 < 1.619313`, `95,147/95,147`, `p=0.0001725`; Ex2 `1.050210 < 1.074508`, `64,844/64,844`, `p=0.0001042`) nên cổng p-value **không lọc được ứng viên Attack nào trên dev** — **không** tuyên bố bảo đảm `FPR ≤ 1%` cho nhánh Attack (Conformal chỉ là tín hiệu phụ; kiểm soát thoát sớm dựa vào EEFP MLP + LTT + `exit3_rescuable/own_risk/normal_ok`). Đã bật **fail-fast** (`FileNotFoundError`, không fallback im lặng về artifact cũ hoặc lệch thư mục `models/` đi kèm `.pkl`) trong cả `ConformalEEFP` và `EEFPPredictor`.
> - **Kết quả chính thức `V8.5.3 FP32` + `WinDisjoint EEFP` (`182.33 KiB`):**
>   - PC: `4DS` gộp `F1=97.675%, Recall=99.065%, FPR=2.532%, MCC=0.9611, EE=51.56%`; `Exp 1.1b FPR=7.731%`; `Exp 1.2b F1=96.762%`; `Exp 1.3 (preserve=ON) F1=96.020%, MacRec=76.58%` *(vs `preserve=OFF`: `F1=94.686%, MacRec=68.50%, ΔFP=0, ΔFN=+4,253, ΔF1=-1.334 pp, ΔMacro-Recall=-8.08 pp`; `FP=2,388`, `reference_updates=24`, `rollbacks=2` giữ nguyên — định lượng tác động phát hiện trên kịch bản đã đo, khả năng ngăn chặn đầu độc trạng thái tham chiếu AT cần kiểm chứng riêng)*; `t4_blind_8h F1=95.798%, FPR=1.582%, Dec=147,004 (-18.58% vs no_ee 180,561)`.
>   - Raspberry Pi 4 (`Ras4`, `aarch64`, `throttled=0x0`): `t3_blind F1=96.752%, FPR=5.818%, 989.3 pkt/s, RSS=248.06 MB`; `t4_blind_8h F1=95.798%, FPR=1.582%, 937.1 pkt/s, RSS=244.67 MB` *(khớp tuyệt đối số nguyên `TP=649,739 / FP=8,532 / TN=530,710 / FN=48,466 / Decoder=147,004` với PC; SHA-256 `predictions.csv` khác nhau nên không kết luận trùng từng byte CSV)*.
>   - **Công khai giới hạn & phân rã FN trên `t4_blind_8h`:** Khi bật Early Exit, tổng FN trên `1,237,447` gói T4 tăng từ `43,106` lên `48,466` (**`+5,360` FN toàn tập**). Riêng `tcp_syn_flood` giảm từ `8,799/8,799` (`100.00%`) xuống `3,634/8,799` (`41.30%`, **`+5,165` FN**); 7 nhóm tấn công còn lại tăng **`+195` FN**. Tắt riêng EE2 cho cùng số đếm tổng hợp và cùng Recall từng nhóm như Full; `reference_updates` đổi từ `137` (`no_ee`) lên `154` (`Full`). Cả `no_ee` và `Full` cùng chạy chính sách Pure-AI nên không cô lập riêng `BehaviorScorer`; `session_stream.py` (dòng 197) và `causal_reference.py` (`own_risk_freeze_updates`) vẫn hoạt động trong chế độ Strict (`risk_model_union` ghi nhận `4,147` gói `mqttset` và `108` gói `gothx_v1`). Sự thay đổi thành phần gói chuyển đến tầng thích nghi là một **giả thuyết** giải thích cơ chế; nhóm **không** chỉnh sửa AT hậu nghiệm theo `t4_blind_8h` để bảo toàn tính khách quan của tập kiểm thử mù.
> - **Mốc lịch sử Pure-AI trước khi chuẩn hóa WinDisjoint (`265eff6`):** `4DS` gộp `F1=97.934%` (Pure-AI Tier-2) / `97.859%` (Strict); dùng `--legacy-attack-rules` **chỉ** khi muốn tái lập số liệu trước ngày 27/12/2026.
>   ```bash
>   python V8_1_edge_int8/run_v8_edge.py --precision fp32 --ort-threads 1 \
>     --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream \
>     --max-packets 512 --max-buffer-seconds 10.0 \
>     --pcap datasets/eval_4ds/gothx_v1/00_mqttset_repro_normal.pcap \
>     --out outputs/demo_v853_fp32_pure_ai
>   ```
> - **Đối chứng nén trọng số (`V8.5.3 Q8_0 W8A32`, `64.59 KiB`):** đổi `--precision fp32` → `--precision int8_ptq_mixed`.
> - **Tái lập nhanh & kiểm định toàn bộ báo cáo T0–T12 + Phản biện lần 2:**
>   ```bash
>   python run_pipeline.py --stage quick
>   python run_pipeline.py --stage verify-all
>   ```
> - **Dữ liệu & khóa nhãn:** `t4_blind_8h` giữ nguyên `LOCK.json` gốc bất biến (`tol=0.25s`, Flow FPR `35.10%`) và kèm `LOCK_v2.json` (`tol=1.50s`, kiểm toán độ nhạy lệch đồng hồ `134` flow / `1,206` gói, Flow FPR `1.91%`). `V8_1_edge_int8/t4_baselines/models_v2/` thay thế hoàn toàn `models` v1 (IF lỗi ngưỡng `0.0729`). PCAP thô và đầy đủ nhãn khóa SHA-256 của **`Exp 1.1b`** (`datasets/exp_1_1b/lan_benign_blind_v2.pcap`, `13,012` gói), **`Exp 1.2b`** (`datasets/exp_1_2b/interleaved_blind_v2.pcap`, `178,835` gói) và **`Exp 1.3`** (`datasets/exp_1_3/exp_1_3_wlan0.pcap`, `194,883` gói) đều đã có sẵn trực tiếp trong repo nên `--stage eval-v853-strict` chạy trọn vẹn cả **11 job** ngay sau `git clone`; chỉ PCAP thô của `t3_blind` được lưu trên `admin@Ras4` (xem `datasets/DATASET_MANIFEST.json`).
> - **Ghi chú:** Các nhánh/mô hình đối chứng yếu hơn (`V8.5.2` chưa bật `--at-v2`, 11 baseline `T4`, các script `eval_*`) và toàn bộ lịch sử commit Git được giữ lại **có chủ đích** để tái lập bảng so sánh khoa học và chứng minh mốc đóng băng kiểm thử mù.

---

## 1. Cấu trúc thư mục

| Thư mục / Tệp | Nội dung |
|---|---|
| `datasets/train_benign_edge/` | 10 lát PCAP benign nguồn Edge (`50,000` gói, 0 nhãn tấn công) để train **Stage-1 GAN-VAE** & **T4 Unsupervised** |
| `datasets/dev_unlabeled/` | 9 lát PCAP dev/calibration tách rời hoàn toàn (`140,000` gói, 0 gói GothX) cho **T3 Conformal+LTT**, **Export Q8_0** và **T4 Supervised Ceiling** |
| `datasets/eval_4ds/` | Đầy đủ **4 dataset đánh giá (`1,243,801` gói, `182 MB`)**: `mqtt_ids2020_260k`, `gothx_v1`, `mqttset`, `edge` kèm `INPUT.json` & `PLAN.json` đường dẫn tương đối |
| `datasets/t4_blind_8h/` | Trọn bộ **tập kiểm định mù độc lập `t4_blind_8h` (`1,237,447` gói, 8h benign + 8 tấn công thật, nén `28.6 MB`)** kèm `LOCK.json` & nhãn flow/packet giữ nguyên 100% SHA-256 |
| `datasets/exp_1_1b/` | Tập kiểm chứng mù LAN benign **`Exp 1.1b`** (`lan_benign_blind_v2.pcap`, `13,012` gói, `1.31 MB`, SHA-256 khớp `T2_mqtt_testbed/exp_1_1b_lan_benign_blind_locked/LOCK.json`) |
| `datasets/exp_1_2b/` | Tập kiểm chứng mù LAN xen kẽ 8 tấn công **`Exp 1.2b`** (`interleaved_blind_v2.pcap`, `178,835` gói, `70.97 MB`, SHA-256 khớp `T2_mqtt_testbed/exp_1_2b_interleaved_blind_locked/LOCK.json`) |
| `datasets/exp_1_3/` | Tập kiểm chứng mù cùng giao diện **`Exp 1.3`** (`exp_1_3_wlan0.pcap`, `194,883` gói, `77.73 MB`, `EN10MB`, `0` loopback, SHA-256 khớp 100% `T2_mqtt_testbed/exp_1_3_locked/LOCK.json`) |
| `training/train_base_ganvae.py` | Huấn luyện **Stage-1 GAN-VAE** đúng chuẩn `edge-only-frozen-v1` (`VAE(71, 48)` + `Discriminator`, `seed=104`, `beta=0.001`, `adv=0.01`, `100` epoch / `patience=10`, LedoitWolf Mahalanobis + KD-Tree `prototypes`, xuất `model.joblib` tương thích trực tiếp `BenignIDS`; hỗ trợ `--data-dir` trỏ vào bộ full `DNN_EDGE_PCAP` ~1.2 GB) |
| `checkpoints/source_v8_eefp/` | Teacher artifacts đóng băng (`model.joblib`, `runtime_bundle.joblib`, `eefp_model.joblib`, `dev_eefp_dataset.npz`, ...) phục vụ tái xuất ONNX/Q8_0 |
| `V8_1_edge_int8/` | Runtime Torch-free ONNX (`fp32`, `int8_ptq_mixed` **Q8_0 W8A32**, `int8_w8a32_qat`), đã tối ưu T7, kèm script T3/T4/T5/T8/T9/T12 & `verify_*.py` |
| `V8_1Exp/` | Mô-đun giải thích XAI (`FeatureExplainer`) & gom cụm không gian ẩn (`OnlineLatentClusterer`) |
| `T2_mqtt_testbed/` | Bộ công cụ thu/gán nhãn/khóa SHA-256 `LOCK.json` trên Raspberry Pi 4 + bằng chứng `t4_blind_8h_eval_rpi4/` & `t3_locked_receipt_20261217/` |
| `results/` | Gói tái lập T12 (`Table1..Table16` CSV gồm đối chứng tách biến `observe` vs `guard`, `Protocol-Cohort AT`, chẩn đoán vòng 2 `Q8_0` vs `FP32` / `pre-guard AUC` / `SOC False Alerts/h` / `time_tolerance`, `Figure1..Figure9` PNG/PDF 300 DPI, `ALGORITHM_PSEUDOCODE.md`, `RESULTS_MANIFEST.json`, `35` tệp) |
| `reports/` | Đủ 4 báo cáo Word mới nhất (`BAO_CAO_TRA_LOI_NHAN_XET_LAN2_GANVAE_IDS_V8.docx` gồm Mục 7 Pure-AI 27/12/2026, `BAO_CAO_DOI_CHUNG_T0_T12_GANVAE_IDS_V8.docx`, `BAO_CAO_TRA_LOI_NHAN_XET_T0_T6_GANVAE_IDS_V8.docx`, `BANG_KET_QUA_TONG_QUAT_GANVAE_IDS_V8.docx`) + `receipts/` (`V853_PURE_AI_FULL_SUITE`, `V853_STRICT_PURE_AI_FULL_SUITE`, `V853_PURE_AI_3TIER`, `RPI4_V853_PURE_AI`, `RPI4_EXIT2_REDUCED_AB`, `T3_CLEAN_LTT_ABLATION`, `eefp_conformal_clean.pkl`, `SOC_FLOW_LENGTH_ABLATION`, `T11_SHAP_CONFIRMED_ALERTS`, `EXP_1_3`, `SOC_v2`, `PYSPY`, `LIVE_CAPTURE`, `Control v2`, `v3_normauc`) |

---

## 2. Chạy trực tiếp trên web GitHub (không cần cài đặt)

### Cách 1 — GitHub Actions (1 bấm trên trình duyệt)

Repo có sẵn **2 workflow**:
- **`Run GAN-VAE IDS Pipeline`** (chạy từng giai đoạn riêng lẻ hoặc `quick`/`all`): mở tab **Actions** → **Run GAN-VAE IDS Pipeline** → **Run workflow** → chọn 1 trong **15 stage** (`quick`, `all`, `train-base`, `export-q8`, `train-t3`, `train-t4`, `eval-4ds`, `eval-t4-blind`, `eval-t4-baselines`, `eval-t5`, `eval-t8`, `eval-t9`, `xai`, `t2-verify`, `verify-all`).
- **`Full End-to-End Pipeline (Train -> Export -> Eval)`** (hai luồng **độc lập** để giữ nguyên checkpoint và trọng số phát hành):
  1. **Luồng tái lập & kiểm định từ checkpoint/bộ phát hành:** `export-q8` đọc `checkpoints/source_v8_eefp/runtime/runtime_bundle.joblib` → xuất ONNX FP32/Q8_0 → `train-t3` (xuất riêng vào `outputs/eefp_strict_pure_ai_clean6_trained/artifact/`, không ghi đè bộ phát hành) → `train-t4` → đánh giá song song (`eval-v853-strict` chạy cả `--artifact-mode release` lẫn `--artifact-mode trained` sang 2 thư mục tách biệt) → `verify-all` cho cả `release` và `trained` + `verify_git_locked_bytes.py` + `verify_release_vs_trained_split.py`.
  2. **Luồng thực hành huấn luyện mô hình cơ sở:** `train-base` huấn luyện độc lập và lưu `outputs/base_ganvae_trained/model.joblib` (KHÔNG tự động nạp sang `export-q8` để tránh ghi đè trọng số/ngưỡng lịch sử).

Xem log trực tiếp trên máy Linux của GitHub; khi chạy xong, tải file báo cáo (`.md`, `.json`, `.csv`, `.png`, `.pdf`) tại mục **Artifacts** cuối trang.

> Mỗi lần `git push` hoặc mở Pull Request vào nhánh `main`, CI sẽ tự động chạy `--stage quick` để kiểm chứng toàn luồng.

### Cách 2 — GitHub Codespaces (VS Code trên trình duyệt)

1. Ở trang chính repo, bấm nút **Code** → chuyển sang tab **Codespaces** → bấm **Create codespace on main**.
2. Đợi Codespaces khởi tạo môi trường (tự động cài Python 3.11 + PyTorch CPU + toàn bộ `requirements.txt`).
3. Mở **Terminal** ngay trong trình duyệt và chạy:
   ```bash
   python run_pipeline.py --stage quick
   ```
   hoặc bất kỳ stage nào bên dưới (`train-base`, `eval-4ds`, `eval-t4-blind`, ...).

---

## 3. Cài đặt & Chạy nhanh ngay sau `git clone`

```bash
pip install -r requirements.txt
# Kiểm thử trọn luồng (train base 2 epoch + T7 + pause/resume + inference + XAI + T2 + T12):
python run_pipeline.py --stage quick
```

- **Luồng 1 — Đánh giá & xác minh bộ phát hành (`--artifact-mode release`, mặc định):** giữ nguyên `runtime/artifacts/eefp_strict_pure_ai/` (có `MANIFEST.json` khóa SHA-256 `.pkl` + 4 ONNX). Chạy `python run_pipeline.py --stage eval-v853-strict --artifact-mode release` (xuất `outputs/eval_v853_strict_windisjoint/`) và `python run_pipeline.py --stage verify-all --artifact-mode release` *(không yêu cầu huấn luyện lại)*.
- **Luồng 2 — Huấn luyện, đánh giá & xác minh bộ vừa huấn luyện (`--artifact-mode trained`):**
  - Mặc định `python run_pipeline.py --stage train-t3` lưu trọng số mới + `MANIFEST.json` + báo cáo vào thư mục riêng **`outputs/eefp_strict_pure_ai_clean6_trained/`** (`artifact/`), **KHÔNG** ghi đè `runtime/artifacts/eefp_strict_pure_ai/`, và kiểm tra nạp runtime trực tiếp qua `--eefp-model`.
  - Chỉ truyền thêm **`--install-trained-runtime`** (opt-in) khi chủ đích thay thế bộ runtime phát hành trong cả `V8_1_edge_int8/` & `V8_1Exp/`.
  - Đánh giá bộ vừa huấn luyện: `python run_pipeline.py --stage eval-v853-strict --artifact-mode trained` (bắt buộc truyền tường minh `--eefp-model` & `--eefp-report`, kiểm tra SHA-256 `.pkl`/ONNX thực sự được nạp, **không fallback im lặng về release**, ghi `artifact_mode` + hash vào `outputs/eval_v853_strict_windisjoint_trained/V853_STRICT_PURE_AI_CLEAN_EEFP.json`).
  - Xác minh bộ vừa huấn luyện: `python run_pipeline.py --stage verify-all --artifact-mode trained`.

### Các giai đoạn đầy đủ (từ train tới cuối)

```bash
python run_pipeline.py --stage train-base         # 1. Train GAN-VAE benign-only từ đầu
python run_pipeline.py --stage export-q8          # 2. Xuất ONNX FP32 & nén trọng số Q8_0 (W8A32)
python run_pipeline.py --stage train-t3           # 3. Huấn luyện WinDisjoint 6-Split EEFP vào outputs/eefp_strict_pure_ai_clean6_trained/artifact (opt-in: --install-trained-runtime)
python run_pipeline.py --stage train-t3-legacy    # 3b. (Chỉ lịch sử) Huấn luyện T3 Conformal+LTT 20261217 cũ
python run_pipeline.py --stage train-t4           # 4. Train lại 11 mô hình đối chứng T4
python run_pipeline.py --stage eval-4ds           # 5. Đánh giá 4 dataset (legacy int8_ptq_mixed)
python run_pipeline.py --stage eval-v853-strict --artifact-mode release  # 5b. Đánh giá bộ phát hành -> outputs/eval_v853_strict_windisjoint/
python run_pipeline.py --stage eval-v853-strict --artifact-mode trained  # 5c. Đánh giá bộ vừa train -> outputs/eval_v853_strict_windisjoint_trained/
python run_pipeline.py --stage eval-t4-blind      # 6. Giải nén & đánh giá tập mù độc lập t4_blind_8h (1,237,447 gói, khóa SHA-256)
python run_pipeline.py --stage eval-t4-baselines  # 7. Benchmark 11 mô hình T4 trên cả 4DS & t4_blind_8h
python run_pipeline.py --stage eval-t5            # 8. T5: cProfile breakdown, stress throughput & latency p50/p95/p99
python run_pipeline.py --stage eval-t8            # 9. T8: Độ nhạy AT, đầu độc, khởi động lạnh
python run_pipeline.py --stage eval-t9            # 10. T9: Pareto cửa sổ - độ trễ - F1
python run_pipeline.py --stage xai                # 11. V8_1Exp: Kiểm thử parity & XAI định lượng
python run_pipeline.py --stage t2-verify          # 12. Kiểm thử bộ công cụ Testbed Pi 4
python run_pipeline.py --stage verify-all --artifact-mode release        # 13. Kiểm định toàn bộ + hồi quy (label_alignment, bundle_integrity, eval_artifact_mode, git_locked_bytes; thêm --include-retrain-split-test để chạy cả verify_release_vs_trained_split.py)
python run_pipeline.py --stage all                # 14. Chạy trọn chuỗi từ train -> export -> eval -> verify-all
```

Trên **Raspberry Pi 4** (không cần PyTorch):
```bash
pip install -r requirements-rpi4.txt
python V8_1_edge_int8/run_v8_edge.py --precision int8_ptq_mixed --ort-threads 1   --conformal-eefp --adaptive-behavior --max-packets 512 --max-buffer-seconds 10.0   --pcap datasets/eval_4ds/gothx_v1/00_mqttset_repro_normal.pcap --out outputs/demo_pi4
```

---

## 4. Tóm tắt kết quả chính (đã kiểm chứng trên PC & Raspberry Pi 4)

| Hạng mục | Kết quả |
|---|---|
| **4DS PC (`V8.5.2+T3 Q8_0`, 1000/30s, chuẩn `run_v8_edge.py`)** | `mqtt_ids2020_260k` F1 `95.026%` / FPR `8.337%`; `gothx_v1` `97.972%` / `1.990%`; `mqttset` `99.964%` / `0.028%`; `edge` `99.778%` / `0.436%` (khớp `Table2_main_results.csv` & `V853_UNIFIED_SUITE.json`) |
| **Bản chính tham chiếu (`V8.5.3 FP32`, 512/10s, `--at-v2`)** | `4DS` gộp (`1,243,801` lượt): F1 **`98.348%`** / FPR **`2.230%`** / MCC **`0.9725`**; `t4_blind_8h` PC: F1 **`99.364%`** / FPR **`1.577%`** / MCC **`0.9854`**; `Exp 1.2b`: F1 **`99.771%`** / FPR **`4.692%`**; `Exp 1.3`: F1 **`99.254%`** / FPR **`11.066%`** *(lưu ý: chọn FP32 là quyết định cấu hình hậu nghiệm)* |
| **Tập mù độc lập `t4_blind_8h` (Pi 4, 1.24M gói)** | `V8.5.2+T3`: `Q8_0` F1 **`98.367%`**, Recall **`99.967%`**, FPR **`4.254%`** (giờ 2–8: `3.26%–3.63%`); `FP32` F1 **`99.161%`**, FPR **`2.148%`** |
| **Tập mù `Exp 1.1b / 1.2b` & `t4_blind_8h` (`V8.5.3 --at-v2 512/10s`, đóng băng `aafa9e7`)** | `Exp 1.1b` LAN benign: FPR **`7.101%`** (`W6+ = 3.315%`); `Exp 1.2b` xen kẽ 8 tấn công: `Q8_0` F1 **`99.685%`** / FPR **`6.648%`** / MCC **`0.9604`**, `FP32` F1 **`99.771%`** / FPR **`4.692%`** / MCC **`0.9713`**; `t4_blind_8h` PC `Q8_0`: FPR **`3.684%`** / F1 **`98.567%`** |
| **T7 Tối ưu tốc độ (SHA-256 100% khớp)** | PC 4DS **`1.56×`** (`489.67s → 314.01s`); Pi 4 `t3_blind` **`1,243.5 pkt/s`** (**`1.72×`** mốc `723.8 pkt/s`); Stress 0% drop **`1,372.6 pkt/s`** (**`2.10×`**) |
| **T9 Cửa sổ `512 / 10s` (Pi 4 `t3_blind`)** | F1 **`99.589%`**, FPR **`6.435%`**, `p50=62.55ms`, `p95=676.89ms`, `p99=2,263.83ms`, `1,047.1 pkt/s` (vượt trội `1000/30s`) |

> **Phạm vi tái lập trong clone GitHub tối giản:** Mọi script `verify_*.py`, `verify_t12_results_bundle.py --dir results`, và suy luận `run_v8_edge.py` trên `datasets/exp_1_3/exp_1_3_wlan0.pcap` đều chạy độc lập ngay trong repo này. Các script tổng hợp quy mô đầy đủ (`eval_v853_unified_suite.py`, `eval_multiseed_e2e_v853.py`) cần thêm cây dữ liệu/nhãn ngoài Git (hoặc biến môi trường `GAN_VAE_GH_ROOT` trỏ về thư mục datasets của repo nghiên cứu).

### Cập nhật kiểm chứng mới nhất (27/12/2026 — Pure-AI mặc định & Pi 4 Exit-2 A/B)

- **Chuyển sang `Pure-AI` mặc định (`0` luật phát hiện tấn công, theo chỉ đạo GVHD 27/12/2026):**
  - Toàn bộ runtime (`V8_1_edge_int8/runtime/`, `V8_1Exp/runtime/`, Pi 4) đặt `pure_ai=True` làm mặc định; giữ `--legacy-attack-rules` chỉ để đối chiếu lịch sử và `--strict-pure-ai` để tắt thêm 4 nhánh phụ giảm báo giả.
  - **PC (`V853_PURE_AI_FULL_SUITE.json`, 87/87 PASS):** `4DS` gộp **`F1=97.934% / Recall=99.441% / FPR=2.435%`** (`mqtt_ids2020_260k 95.562%`, `gothx_v1 97.768%`, `mqttset 98.046%`, `edge 99.367%`); `exp_1_1b FPR=7.731%`; `exp_1_2b F1=96.762%`; `exp_1_3 F1=96.020%`; `t4_blind_8h F1=95.798%`.
  - **Strict Pure-AI (`V853_STRICT_PURE_AI_FULL_SUITE.json`, 94/94 PASS):** `4DS` gộp **`F1=97.859% / FPR=2.539%`** (`ΔFP=+774, ΔFN=0` — chỉ `gothx_v1 +746` và `edge +28`; 6/8 tập trùng SHA-256 tuyệt đối).
  - **Raspberry Pi 4 (`RPI4_V853_PURE_AI.json`, 34/34 PASS, `throttled=0x0`):** `t3_blind` **`F1=96.752% / FPR=5.818% / 989.1 pkt/s / 246.38 MB`**, `t4_blind_8h` **`F1=95.798% / FPR=1.582% / 930.1 pkt/s / 244.63 MB`** (khớp chính xác PC).
  - **Đối chứng Pi 4 `Full` vs `Reduced (--disable-eefp-exit2)` (`RPI4_EXIT2_REDUCED_AB.json`, 132/132 PASS):** `0` khác biệt phân loại, `ΔFP=ΔFN=ΔDecoder=0`, nhưng `Reduced` chậm hơn trên Pi 4 (`+19.80s / -1.91%` trên `t3_blind`, `+6.26s / -0.47%` trên `t4_blind_8h`) → giữ `EEFP Exit-2`.
  - **Giới hạn trung thực:** dưới `Pure-AI`, 4 kịch bản bắt tay ngắn (`connect_flood`, `mqtt_bruteforce`, `slowite_dos`, `tcp_syn_flood`) giảm Recall xuống `39.50%–67.81%`, kéo `Macro-Recall(8)` xuống `~76.6%–79.0%` (`V853_PURE_AI_3TIER.json`).

### Cập nhật kiểm chứng trước đó (24–26/12/2026)

- **Pi 4 Phase 1 (`py-spy --native`, 100 Hz, `t3_blind`):** `ONNX Neural & Early-Exit = 14.84%` (`non-neural = 85.16%`: `Protocol 33.98%`, `AT 21.80%`, `I/O 15.76%`, `Features 7.63%`, `PCAP Parse 6.00%`, `253.39 MB` RSS).
- **Pi 4 Phase 2 (`live capture wlan0`, 180.26s, song song `mosquitto`):** `2,267/2,267` gói, **`0` kernel drop**, **`0` queue drop**, `165.46 MB` RSS, `throttled=0x0`.
- **Pi 4 Group C — Benchmark `V8.5.3` thật & Live 31 phút có 4 tấn công (26/12/2026, `aarch64`, `ort_threads=1`, `0x0`):**
  - `t4_blind_8h` (`1,237,447` gói): khớp số nguyên `TP/FP/TN/FN` và `engine_exits` với PC — `FP32` **`F1=99.364%` / `FPR=1.577%` / `933.8 pkt/s` / `251.07 MB` RSS** (canonical `Exit-2 FPR=10.149% [TN=11,412]`); `Q8_0 (W8A32)` **`F1=98.567%` / `FPR=3.684%` / `920.6 pkt/s` / `250.68 MB` RSS** (canonical `Exit-2 FPR=96.772% [TN=43]`).
  - `t3_blind` (`1,069,467` gói, đã chạy lại canonical `v2` kèm `--keep-csv`, SHA-256 `predictions.csv` trùng khít `v1`): `FP32` **`F1=99.640%` / `FPR=5.585%` / `1,023.9 pkt/s`** (`Exit-1=0.108% [41/37,906]`, **`Exit-2=63.717% [1,008/1,582, TN=574]`**, `Exit-3=7.120%`); `Q8_0` **`F1=99.616%` / `FPR=5.994%` / `1,033.4 pkt/s`** (`Exit-1=0.108%`, **`Exit-2=90.095% [946/1,050, TN=104]`**, `Exit-3=7.772%`). Biên nhận canonical: `reports/receipts/RPI4_V853_T3_CANONICAL_V2.json`.
  - **Live 31 phút `wlan0` (`V8.5.3 FP32`, v2 pre-queue `1,860.3s`, 4 tấn công, `mosquitto` ổn định `7.42→7.46 MB`, `0x0`):** `tcpdump=322,538` gói (**`0` kernel drop**), xử lý **`203,607`** gói (**`63.13%`**, `257.84 MB` RSS), mất hàng đợi Python **`118,931` gói (`36.87%`)**. Bộ đếm **trực tiếp trước hàng đợi (`reader_arrival_rates`)**: **`6,459 pkt/s` (ts) / `6,943 pkt/s` (wall)** vs `processed_ts=6,276 pkt/s` vs `peak_dequeue_rate=1,686 pkt/s` *(đã đóng `MAJOR-01` về đo lường; đối chiếu v1: `122,418/324,040=37.78%`, `dequeue=1,699`, `processed_ts=6,495 pkt/s`)*. Độ trễ thực wall-clock: **`p50=6.06s / p95=27.58s / max=28.70s`** → **chưa đáp ứng đầy đủ thời gian thực dưới bão tải cao**; pha căn đồng hồ `ssh date` (`pi−pc=-3.308s`): `quiet_adapted=7.50%`, 4 tấn công `96.74%–99.67%` (chỉ tính trên gói đã xử lý). Biên nhận: `LIVE_CAPTURE_30MIN_V2_REPORT.json`, `LIVE_30MIN_V2_PHASE_AUDIT.json`, `RPI4_GROUP_C_METHODOLOGY_AUDIT.json`, **`P14_ISOLATION_FOREST_OOD.json`** (`P1.4`: Oracle tĩnh `@ FPR≤5%` trên `IDS2020=0.00%`, `GothX=0.06%`, `t4=68.99%`, `MQTTset` lệch `18.66σ`).
  - **Ablation hậu nghiệm riêng EEFP Exit 2 (`V8.5.3 FP32` đóng băng, biến duy nhất `--disable-eefp-exit2`, `EXIT2_MARGINAL_ABLATION.json`):** trên `t4_blind_8h` (`1,237,447`), `Exp 1.3` (`194,883`) và `dev_benign_80k` (`80,000`), **`ΔFP=0`, `ΔFN=0`, `0` quyết định đổi (`Decision Fidelity = 100.0000%` trên `175,632` gói `eefp_exit2`; decoder rows giữ nguyên `148,930 / 11,361 / 12,214`)**. Đối chứng `t3_blind` Exit-2: `Balanced Accuracy = 68.14%` (`F1=99.75%`, `FPR=63.72%`) vs Always-Attack `50.00%` (`F1=99.60%`). Không mở `V8.5.4`; để ở mục Hướng phát triển tương lai.
- **Đối chứng công bằng Control B (`scientific_controls_eval_v2`) & `v3_normauc`:** Khi định tuyến ngưỡng thích nghi theo giao thức (`protocol_routed_cohort_at_*`), `PlainAE/PlainVAE` hồi phục lên `F1=92.66%` / `MCC=0.8437` (`+guard`) và `71.72%` / `0.5625` (`observe`), nhưng `GAN-VAE` vẫn vượt rõ rệt (`98.37%–98.57%` `+guard`, `96.88%–97.07%` `observe`). `T4` `*_adapt` đã chuẩn hóa `PR-AUC / ROC-AUC` theo ngưỡng nhân quả `(sc + shift) / cur_pos`.
- **`CausalSocFlowCorrelator v2` (`soc_flow_correlator.py`, zero IP/port hardcode):**
  - `Exp 1.2b`: Flow FPR **`0.00%` (`0/73`)**, Flow Recall **`100.00%`**, `MCC=+1.000`.
  - `t4_blind_8h`: pha nền giảm còn **`0.39` alert/giờ (`3/174`)**, Flow Recall **`100.00%`**; audit pháp chứng `134` flow lệch đồng hồ (`tol=1.5s`, giữ nguyên `LOCK.json`) đạt Flow FPR **`1.91%` (`5/262`, `MCC=+0.990`)**.
- **Thực nghiệm mù cùng giao diện `Exp 1.3` (`wlan0 EN10MB`, `0` loopback, cùng IP LAN `192.168.1.233`, `194,883` gói):**
  - `V8.5.3 (--at-v2, 512/10s)` Q8_0 = FP32 (`ΔFP=ΔFN=0`): `F1 = 99.254%`, `Recall = 99.952%`, `Macro-Recall(8) = 99.907%`, `MCC = 0.9341`, `PR-AUC = 0.9856`, `ROC-AUC = 0.9431`.
  - `Quiet-Gap FPR = 8.740%` (`< 10%`), `Burst FPR = 22.171%`, `Overall Packet FPR = 11.066%`, `Flow SOC v2 FPR = 0.00%` (`online = 2.17%`, khoảng cách timestamp kích hoạt trong luồng `p50=0.031 ms / p95=0.041 ms / max=25.3 ms`; tính thêm chờ bộ đệm `emitted_at` trên đồng hồ PCAP: `p50=368.0 ms / p95=2,208.1 ms / max=10,000.0 ms`, `96.82% > 25.3 ms`; độ trễ đầu cuối trên Pi 4 cần đo riêng).
  - PCAP gốc nằm tại `datasets/exp_1_3/exp_1_3_wlan0.pcap` (khớp 100% SHA-256 với `T2_mqtt_testbed/exp_1_3_locked/LOCK.json`), biên nhận nằm trong `reports/receipts/`. Tái lập độc lập: `python V8_1_edge_int8/eval_exp_1_3_same_iface.py --pcap datasets/exp_1_3/exp_1_3_wlan0.pcap --benign-5tuples T2_mqtt_testbed/exp_1_3_locked/benign_5tuples.json --attack-log T2_mqtt_testbed/exp_1_3_locked/attack_log.csv --lock-out outputs/exp_1_3_lock --out outputs/exp_1_3_eval`.
  - Cả 2 báo cáo Word mới nhất đã được đồng bộ tại `reports/`.

## 5. Giới hạn trung thực

- **`Q8_0`** là **nén trọng số 8-bit (`W8A32`)**, giải lượng tử hóa về `FP32` khi tính toán (chưa phải `W8A8`).
- **Công suất (`J/gói`):** `NOT_MEASURED` (chưa có đồng hồ USB/INA219). **`Pi Zero 2W / Pi 3`:** `NOT_TESTED`.
- **Testbed `t4_blind_8h`:** thu nền `7.67h` liên tục (chưa phải `24h`).
- **`LIVE_CAPTURE` (`wlan0`, `180.26s`, `2,267` gói):** chạy **FP32 (`AT v2, 512/10s, AF=2s`)** với `621` `operational_alerts` không có nhãn (chưa xác nhận FP, chưa thử live `Q8_0` hoặc đỉnh tải flood).
- **Cơ cấu `4DS`:** `943,801` bản ghi đọc một lần + `300,000` lượt phát lại nền (`100k × 3` trên `Edge`, `MQTTset`, `GothX`) = `1,243,801` lượt xử lý / `1,239,325` lượt tính chỉ số (loại `4,476` nhãn `255`); lượt phát lại không phải mẫu độc lập.
- **Tái lập & dữ liệu ngoài Git:** Repo đóng gói đầy đủ `datasets/eval_4ds/`, `datasets/t4_blind_8h/`, `datasets/exp_1_1b/`, `datasets/exp_1_2b/`, `datasets/exp_1_3/` (kèm đầy đủ nhãn khóa SHA-256) và biên nhận `reports/receipts/`. Các script xác minh có thể gọi trần trực tiếp từ bản clone sạch (`verify_t3_clean_ltt_ablation.py`, `verify_soc_flow_length_ablation.py`, `verify_t11_shap_confirmed_alerts.py`); chỉ PCAP thô `t3_blind` (trên `admin@Ras4`) và cache `dev_unlabeled_3exit.npz` được lưu ngoài Git.
- **Điểm khởi chạy chuẩn (`run_v8_edge.py` vs `runtime/run.py`):** Mọi phân tích cấp `scorer` phải gọi `V8_1_edge_int8/run_v8_edge.py` (tự động chèn `--early-session-alerts --preserve-unverified-source-alerts --early-probe-policy event`). Gọi trần `runtime/run.py` trên `Exp 1.3` vẫn cho cùng dự đoán nhị phân `TP/FP/TN/FN` nhưng khác trường `scorer` ở `39,618` gói.
- **Phạm vi dữ liệu `4DS` / `T4` / `Q8_0`:** Trên `Q8_0` so với `FP32`, `ΔFP` lần lượt là `+168` (`4DS`), `+11,360` (`T4`), `0` (`Exp 1.3`) với `ΔFN = 0` trên cả 3 tập — do đó `FP32` được chọn làm cấu hình chính và `Q8_0` làm đối chứng nén trọng số (không tuyên bố lượng tử hóa bảo toàn hoàn toàn trên mọi môi trường).
- **Ranh giới cô lập `Control A (observe)`:** Chế độ `observe` tắt bước ép cảnh báo cuối và một số override phiên nhưng vẫn truyền tín hiệu giao thức (`behavior_bad`, `pre_error`) vào EEFP và tầng thích nghi AT (`32,768` gói đầu tệp hỗn hợp T4: `23,240` gói mang cờ thoát Exit-1 cảnh báo; đồng thời `V8.5.3` dùng `512/10s` còn `V8.5.2` & `Control B` dùng `1000/30s`). Do đó `Control A vs B` so sánh các cấu hình hệ thống tích hợp, chưa cô lập tuyệt đối riêng kiến trúc mạng GAN-VAE.
- **Phân tách dữ liệu:** 4 bộ dữ liệu công khai trong `datasets/eval_4ds/` là tập phát triển/đối chứng; đánh giá mù độc lập thuộc riêng về các bản thu đã khóa `LOCK.json` trong `T2_mqtt_testbed/`.
