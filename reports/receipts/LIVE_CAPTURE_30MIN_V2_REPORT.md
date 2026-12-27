# Báo cáo Phase 2 — Đánh giá Chạy Trực tiếp (`live capture`) trên Raspberry Pi 4

- **Thời điểm:** `2026-12-27T05:02:16.380598+00:00` → `2026-12-27T05:33:17.169851+00:00` (`1860.27s`)
- **Chế độ:** `iface=wlan0 filter=tcp port 1883 or udp`
- **Cấu hình:** `fp32`, `ort_threads=1`, `conformal_eefp=True`, `at_v2=True`, `window=512/10.0s`
- **Mosquitto broker:** `running (pid=831, RSS=7.42 MB)`
- **Telemetry Pi 4:** temp `43.3°C` → `41.3°C`, throttled `0x0`

## 1. Thống kê Gói & Kiểm toán Rơi Gói (Drop Telemetry)

| Chỉ tiêu | Giá trị |
|---|---:|
| Gói đọc từ PCAP/tcpdump (`reader_packets`) | 322,538 |
| Gói đưa vào IDS (`packets_ingested`) | 203,607 |
| Gói xuất quyết định (`packets_emitted`) | 203,607 |
| Gói rơi tại hàng đợi Python (`queue_dropped_packets`) | **118,931 (36.87%)** |
| Gói rơi tại kernel (`tcpdump dropped by kernel`) | **0** |
| Gói rơi tại interface (`dropped by interface`) | None |
| Độ sâu hàng đợi tối đa (`max_queue_depth` / `32768`) | 32,768 |

## 2. Lưu lượng & Phản ứng IDS

| Chỉ tiêu | Giá trị |
|---|---:|
| Tốc độ lấy gói khỏi hàng đợi (`dequeue_rates`, mean / p95 / `peak_dequeue_rate_1s`) | 109.5 / 1010.7 / **1,686** |
| Tốc độ đến thực trước hàng đợi (`reader_arrival_rates`, ts peak / wall peak) | **6,459** / **6,943** pkt/s |
| Đỉnh 1s theo timestamp gói đã xử lý (`processed_pkt_ts_rates`, cận dưới) | **6,276** pkt/s |
| Số cửa sổ đã flush | 482 |
| Tổng cảnh báo vận hành (`operational_alerts`) | 161,788 |
| Tỷ lệ thoát sớm (`EE%`) | 64.07% |
| Cập nhật AT / Rollback | 11 / 0 |
| Peak RSS (MB) | 257.84 |

## 2b. Độ trễ đầu cuối theo đồng hồ tường thực (`emitted_wall_epoch − packet_epoch`)

| Tập gói | Số lượng | p50 (s) | p95 (s) | p99 (s) | max (s) |
|---|---:|---:|---:|---:|---:|
| Mọi gói | 203,607 | 6.0569 | 27.5833 | 28.5261 | 28.6965 |
| Gói cảnh báo (`operational_attack=1`) | 161,788 | 6.1355 | 27.8568 | 28.5721 | 28.6965 |

## 3. Log `tcpdump` stderr

```text
tcpdump: listening on wlan0, link-type EN10MB (Ethernet), snapshot length 262144 bytes
322538 packets captured
322538 packets received by filter
0 packets dropped by kernel
```
