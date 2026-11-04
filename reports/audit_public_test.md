# Báo cáo Audit Run: `submission.jsonl`

- **Tổng số câu hỏi**: 1000
- **Tỉ lệ trả lời thực tế**: 683/1000 (68.3%)
- **Tỉ lệ Abstain**: 317 (31.7%)

## 1. Phân bố Kiểu Đáp án
| Kiểu | Số lượng | Tỷ lệ (%) |
|:---|---:|---:|
| `number` | 419 | 41.9% |
| `abstain` | 317 | 31.7% |
| `percent` | 131 | 13.1% |
| `unanswerable` | 55 | 5.5% |
| `string` | 41 | 4.1% |
| `list` | 23 | 2.3% |
| `date` | 10 | 1.0% |
| `boolean` | 4 | 0.4% |

## 2. Thống kê theo Doanh nghiệp & Date Range
| Business | Lines | Date Range | Trả lời | Abstain | Unanswerable |
|:---|---:|:---|---:|---:|---:|
| `dev_001` | 90,297 | 2025-01-01 .. 2026-07-08 | 72 | 15 | 1 |
| `dev_002` | 84,147 | 2025-01-01 .. 2026-05-24 | 39 | 2 | 0 |
| `dev_003` | 100,210 | 2025-03-01 .. 2026-08-21 | 87 | 42 | 0 |
| `dev_004` | 32,869 | 2025-01-01 .. 2026-06-10 | 69 | 27 | 0 |
| `dev_005` | 75,970 | 2025-01-01 .. 2026-05-10 | 72 | 15 | 1 |
| `dev_006` | 71,061 | None .. None | 24 | 87 | 24 |
| `dev_007` | 119,070 | 2025-02-01 .. 2026-09-19 | 53 | 7 | 0 |
| `dev_008` | 151,392 | 2025-01-01 .. 2026-07-22 | 83 | 16 | 3 |
| `dev_009` | 0 | None .. None | 2 | 19 | 2 |
| `dev_010` | 43,936 | 2025-05-01 .. 2026-09-06 | 50 | 9 | 1 |
| `dev_011` | 6,043 | 2025-06-01 .. 2026-07-31 | 37 | 3 | 1 |
| `dev_012` | 0 | None .. None | 20 | 30 | 20 |
| `dev_013` | 31,987 | 2025-05-01 .. 2026-06-30 | 38 | 19 | 0 |
| `dev_014` | 10,306 | 2025-07-01 .. 2026-09-30 | 37 | 26 | 2 |

## 3. Các Dấu hiệu Bất thường & Cảnh báo
- **(S1) Unanswerable có None..None**: **15 câu**
- **(S2) Unanswerable lộ khóa nội bộ**: **2 câu**
- **(S3) Unanswerable do không khớp thực thể**: **11 câu**
- **(S4) Số lượng giá trị 0**: Number=0: **47/419** (11.2%), Percent=0: **32/131** (24.4%)
- **(S5) Number là float (thập phân)**: **0/419**
- **(S6) Khách lẻ placeholder ('kl')**: **10 câu**, Chuỗi trùng nguyên văn trong câu hỏi: **0 câu**
- **(S7) List sắp xếp theo Alphabet**: **3 câu**, List bị trùng lặp biến thể thực thể: **1 câu**

### Top lý do Unanswerable:
- `kỳ không có dữ liệu`: 11 câu
- `không có dữ liệu doanh thu`: 3 câu
- `kỳ 2026-05-01..2026-05-31 nằm ngoài dữ liệu (None..None)`: 2 câu
- `kỳ 2025-11-01..2025-11-30 nằm ngoài dữ liệu (None..None)`: 2 câu
- `kỳ 2026-02-01..2026-02-28 nằm ngoài dữ liệu (None..None)`: 2 câu
- `kỳ 2025-12-01..2025-12-31 nằm ngoài dữ liệu (None..None)`: 2 câu
- `kỳ 2025-06-01..2025-06-30 nằm ngoài dữ liệu (None..None)`: 2 câu
- `dữ liệu không có thông tin: has_status_col`: 2 câu
- `không đủ dữ liệu cho cả hai kỳ`: 2 câu
- `không tìm thấy mặt hàng`: 2 câu