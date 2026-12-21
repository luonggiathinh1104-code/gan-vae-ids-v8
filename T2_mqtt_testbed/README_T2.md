# Hướng dẫn Dựng Testbed MQTT & Tập Kiểm định Độc lập Khóa trước (Mục T2 — 14 giờ)

Thư mục `T2_mqtt_testbed/` cung cấp trọn bộ công cụ thu, gán nhãn theo flow và khóa SHA-256 (`LOCK.json`) cho tập kiểm định độc lập ngoài kho dữ liệu phát triển.

---

## 1. Sơ đồ Testbed

```
[12+ IoT Sensor Clients] ──(MQTT 1883: QoS 0/1/2)──▶ [Pi 4 Gateway + tcpdump] ──▶ [Mosquitto Broker]
[Attacker Machine riêng] ──(8 kịch bản tấn công)──────────▲
```

- **Pi 4 (Gateway / Capture Node):** Chạy `tcpdump` xoay vòng theo giờ (không bật IDS lúc đang thu dữ liệu nền để tách bạch hoàn toàn pha thu và pha chấm).
- **Broker:** `mosquitto -c mosquitto_testbed.conf -v`
- **Benign Clients (`sensor_simulator.py`):** Giả lập 12 cảm biến IoT độc lập (nhiều topic `sensors/...`, QoS 0/1/2, chu kỳ 0.5s–15s, biến thiên tải theo thời gian, có subscriber nhận lại và định kỳ reconnect sạch). Hỗ trợ cả `paho-mqtt` lẫn socket MQTT 3.1.1 thuần Python (không cần cài thêm thư viện).

---

## 2. Quy trình thực hiện (4 bước)

### Bước 1 — Bật Broker & Treo thu Benign mặc định 14 giờ
1. Trên máy chạy Broker (hoặc trực tiếp trên LAN):
   ```bash
   mosquitto -c mosquitto_testbed.conf -v
   ```
2. Trên Raspberry Pi 4 (cửa sổ 1 — thu PCAP xoay vòng mỗi 1 giờ, mặc định **14 giờ**):
   ```bash
   sudo bash capture_benign_14h.sh 14 eth0 ./t2_pcaps/benign
   ```
3. Trên máy giả lập cảm biến (cửa sổ 2 — chạy đúng 14 giờ):
   ```bash
   python3 sensor_simulator.py --broker <IP_BROKER> --port 1883 --clients 12 --hours 14 --seed 20261215 --out ./t2_pcaps/benign_simulator_meta.json
   ```
   *(Có thể đổi `--hours 24` nếu muốn kéo dài 24 giờ.)*

---

### Bước 2 — Thu pha Tấn công trên máy tấn công riêng (ghi nhật ký thời gian thực)
1. Bật `tcpdump` trên Pi 4 vào thư mục pha tấn công:
   ```bash
   sudo tcpdump -i eth0 -s 0 -n -U -w ./t2_pcaps/attack_session.pcap "tcp port 1883 or udp or icmp or tcp"
   ```
2. Để `sensor_simulator.py` vẫn chạy nền bình thường (tạo lưu lượng nền thực tế lẫn vào pha tấn công), đồng thời trên **máy tấn công riêng** chạy:
   ```bash
   python3 attack_runner.py --broker <IP_BROKER> --port 1883 --duration 90 --gap-seconds 60 --out-dir ./t2_attack_logs
   ```
   Script thực thi **8 loại tấn công** (`publish_flood`, `connect_flood`, `mqtt_bruteforce`, `mqtt_malformed_fuzz`, `slowite_dos`, `subscribe_wildcard`, `tcp_syn_flood`, `udp_flood_portscan`) và xuất nhật ký chính xác `(attack_type, attacker_ip, start_epoch, end_epoch)` tại `t2_attack_logs/attack_log.csv`.

---

### Bước 3 — Gán nhãn theo Flow & Khóa tập Test (`LOCK.json`)
Chạy script gán nhãn theo luồng 5-tuple (tự động ghép theo `attacker_ip` và khoảng `[start_epoch, end_epoch]`):
```bash
python3 label_and_lock.py \
  --benign-pcaps ./t2_pcaps/benign/benign_*.pcap \
  --attack-pcap ./t2_pcaps/attack_session.pcap \
  --attack-log ./t2_attack_logs/attack_log.csv \
  --out-dir ./t2_locked_dataset
```
Kết quả sinh ra trong `./t2_locked_dataset/`:
- `flow_labels.csv`: Bảng nhãn cho từng 5-tuple flow (`flow_key, src_ip, dst_ip, proto, sport, dport, first_ts, last_ts, packets, label, attack_type`).
- `packet_labels.u8`: Mảng byte nhãn từng gói phục vụ script benchmark (`0` = benign, `1` = attack).
- `sample_50_flows_audit.csv`: 50 flow lấy mẫu phân tầng để kiểm tra chéo thủ công đạt 100% đúng trước khi chạy mô hình.
- `LOCK.json`: Bảng **SHA-256** của toàn bộ PCAP gốc, `attack_log.csv`, `flow_labels.csv`, `packet_labels.u8` (nộp file này cho NCS/Thầy **trước khi** chạy V8.1 lên tập test).

---

### Bước 4 — Kiểm thử tự động bộ công cụ T2 (Dry-Run không cần LAN)
```bash
python3 verify_t2_toolkit.py
```
Kiểm tra cú pháp toàn bộ script T2, tạo PCAP mẫu hỗn hợp (benign + 6 loại tấn công), chạy `label_and_lock.py` và xác nhận nhãn flow đúng 100% + khớp SHA-256 `LOCK.json`.
