# Triển khai V8.1 GAN-VAE + EEFP (`Q8_0` W8A32 PTQ, Torch-free ONNX) trên Raspberry Pi 4 (4GB)

Gói triển khai độc lập cho **Raspberry Pi 4 (4GB RAM, ARM64 `aarch64`, USB 8GB / microSD)** — **không cần cài `torch` hay `pandas`**, cấu hình mặc định sử dụng biến thể **nén trọng số 8-bit theo khối `Q8_0` (`int8_ptq_mixed`, W8A32: trọng số INT8 + scale FP32, nhân ma trận FP32, `64.59 KB` cho cả 5 mạng, nén `2.82×` so với FP32, 0% huấn luyện lại)** cùng runtime đã tối ưu pipeline Python/ONNX (`723.8 pkt/s` trên Pi 4 — mức tăng tốc đến từ tối ưu pipeline, không phải từ lượng tử hóa). Biến thể nghiên cứu `int8_w8a32_qat` (`53.50 KB`) vẫn được đóng gói kèm.
*(Lưu ý: Bảng số liệu `Q8_0` ngày 04/12 với tổng `610.4s` đã được thu hồi; số liệu chính thức là bản sau cập nhật 07/12.)*

---

## 1. Cài môi trường Python trên Raspberry Pi 4 (tối ưu cho USB 8GB)

SSH vào Pi 4 (`ssh <user>@<hostname>.local`) và chạy:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv python3-dev build-essential libopenblas-dev tcpdump htop
sudo apt clean && sudo apt autoremove -y

mkdir -p ~/datn_ids && cd ~/datn_ids
python3 -m venv venv_int8
source venv_int8/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir onnxruntime numpy scipy scikit-learn joblib dpkt psutil
```

---

## 2. Chép gói triển khai từ PC Windows sang Raspberry Pi 4

Mở PowerShell trên Windows (thay `pi@rpi4-ids.local` bằng user/IP của Pi):

```powershell
scp "D:\DATN(1)\DATN\ĐATN\V8_1_edge_int8\V8_1_RPi4_Deploy.tar.gz" pi@rpi4-ids.local:~/datn_ids/
```

Chép kèm 1–2 file PCAP test nhẹ (ví dụ bộ GothX v1 hoặc MQTTset) để đo hiệu năng thực tế trên Pi:

```powershell
scp "D:\DATN(1)\DATN\ĐATN\V7_early_exit\SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117\dataset\gothx\mqttset_repro_normal.pcapng" `
    "D:\DATN(1)\DATN\ĐATN\V7_early_exit\SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117\dataset\gothx\mqttset_repro_malformed1.pcapng" `
    "D:\DATN(1)\DATN\ĐATN\V7_early_exit\SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117\dataset\gothx\mqttset_repro_flood1.pcapng" `
    "D:\DATN(1)\DATN\ĐATN\V7_early_exit\SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117\dataset\gothx\mqttset_repro_malaria.pcapng" `
    pi@rpi4-ids.local:~/datn_ids/pcaps/
```
*(Nhớ tạo thư mục `mkdir -p ~/datn_ids/pcaps` trên Pi trước khi `scp`.)*

---

## 3. Giải nén & kiểm tra trên Raspberry Pi 4

```bash
cd ~/datn_ids
tar -xzf V8_1_RPi4_Deploy.tar.gz
cd V8_1_RPi4
source ~/datn_ids/venv_int8/bin/activate
```

### 3.1. Chạy suy luận V8.1 `Q8_0` W8A32 (`int8_ptq_mixed` mặc định) trên file PCAP bất kỳ
```bash
python3 run_v8_edge.py \
  --precision int8_ptq_mixed \
  --ort-threads 1 \
  --pcap ~/datn_ids/pcaps/mqttset_repro_normal.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_malformed1.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_flood1.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_malaria.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_normal.pcapng \
  --limit-per-file 20000 \
  --out ~/datn_ids/out_gothx_int8
```
*(Tùy chọn giảm độ trễ cửa sổ: dùng preset `--realtime-profile` tương đương `--max-packets 256 --max-buffer-seconds 5.0 --adaptive-flush-seconds 2.0`, hoặc chỉnh riêng từng tham số `--max-packets [1..1000]` / `--max-buffer-seconds` / `--adaptive-flush-seconds` kèm `--early-session-alerts` để xả sớm cửa sổ khi gặp rủi ro phiên hoặc lỗi giao thức.)*

### 3.2. Chạy giám sát trực tiếp (Live Capture) với trạng thái `[WARMUP]` & xả sớm `2.0s`
```bash
sudo ~/datn_ids/venv_int8/bin/python3 live_ids.py \
  --iface any \
  --filter "not port 22" \
  --max-buffer-seconds 5.0 \
  --adaptive-flush-seconds 2.0 \
  --out ~/datn_ids/live_run
```

### 3.3. Chạy bộ Benchmark hoàn chỉnh trên Pi 4 (đo Latency, Throughput, Peak RAM, CPU Temp, Throttling)
```bash
python3 rpi4_benchmark.py \
  --precisions fp32 int8_ptq_mixed int8_w8a32_qat int8_dynamic \
  --threads 1 2 \
  --pcap ~/datn_ids/pcaps/mqttset_repro_normal.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_malformed1.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_flood1.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_malaria.pcapng \
         ~/datn_ids/pcaps/mqttset_repro_normal.pcapng \
  --limit-per-file 20000 \
  --out ~/datn_ids/rpi4_results
```

Kết quả JSON đầy đủ cho khóa luận sẽ được lưu tại `~/datn_ids/rpi4_results/RPI4_BENCHMARK_REPORT.json`. Bạn có thể lấy ngược về Windows bằng:
```powershell
scp pi@rpi4-ids.local:~/datn_ids/rpi4_results/RPI4_BENCHMARK_REPORT.json "D:\DATN(1)\DATN\ĐATN\V8_1_edge_int8\"
```
