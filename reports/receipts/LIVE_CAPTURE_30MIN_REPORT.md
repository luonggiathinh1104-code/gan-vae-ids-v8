# Báo cáo Phase 2 — Đánh giá Chạy Trực tiếp (`live capture`) trên Raspberry Pi 4

- **Thời điểm:** `2026-12-26T15:44:24.405198+00:00` → `2026-12-26T16:15:25.157023+00:00` (`1860.23s`)
- **Chế độ:** `iface=wlan0 filter=tcp port 1883 or udp`
- **Cấu hình:** `fp32`, `ort_threads=1`, `conformal_eefp=True`, `at_v2=True`, `window=512/10.0s`
- **Mosquitto broker:** `running (pid=839, RSS=7.32 MB)`
- **Telemetry Pi 4:** temp `39.4°C` → `38.9°C`, throttled `0x0`

## 1. Thống kê Gói & Kiểm toán Rơi Gói (Drop Telemetry)

| Chỉ tiêu | Giá trị |
|---|---:|
| Gói đọc từ PCAP/tcpdump (`reader_packets`) | 324,040 |
| Gói đưa vào IDS (`packets_ingested`) | 201,622 |
| Gói xuất quyết định (`packets_emitted`) | 201,622 |
| Gói rơi tại hàng đợi Python (`queue_dropped_packets`) | **122,418** |
| Gói rơi tại kernel (`tcpdump dropped by kernel`) | **0** |
| Gói rơi tại interface (`dropped by interface`) | None |
| Độ sâu hàng đợi tối đa (`max_queue_depth` / `32768`) | 32,768 |

## 2. Lưu lượng & Phản ứng IDS

| Chỉ tiêu | Giá trị |
|---|---:|
| Tốc độ đến trung bình / p95 / đỉnh 1s (pkt/s) | 108.4 / 931.9 / **1,699** |
| Số cửa sổ đã flush | 477 |
| Tổng cảnh báo vận hành (`operational_alerts`) | 159,940 |
| Tỷ lệ thoát sớm (`EE%`) | 63.50% |
| Cập nhật AT / Rollback | 8 / 0 |
| Peak RSS (MB) | 254.49 |

## 2b. Độ trễ đầu cuối theo đồng hồ tường thực (`emitted_wall_epoch − packet_epoch`)

| Tập gói | Số lượng | p50 (s) | p95 (s) | p99 (s) | max (s) |
|---|---:|---:|---:|---:|---:|
| Mọi gói | 201,622 | 7.0908 | 24.5467 | 25.4266 | 25.6098 |
| Gói cảnh báo (`operational_attack=1`) | 159,940 | 7.9432 | 24.7319 | 25.4550 | 25.6098 |

## 3. Log `tcpdump` stderr

```text
tcpdump: listening on wlan0, link-type EN10MB (Ethernet), snapshot length 262144 bytes
324040 packets captured
324040 packets received by filter
0 packets dropped by kernel
```
