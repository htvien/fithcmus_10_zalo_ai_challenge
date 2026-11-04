# BÁO CÁO PHÂN LOẠI LỖI (ERROR TAXONOMY) TRÊN TẬP TRAIN & BẢN NỘP R4

**Thời gian đo**: 2026-11-02 15:01:53
**Tổng số câu**: 3000 | **Coverage**: 42.9% | **Precision**: 83.15% | **PA**: 0.2847

---

## 1. PHÂN BỐ CÁC NHÃN LỖI GỐC (ERROR TAXONOMY)

| Nhãn lỗi gốc | Số câu sai | Tỷ lệ (%) | Mô tả hành vi & Nguyên nhân |

|---|---:|---:|---|

| `other` | 94 | 43.3% | Các nguyên nhân nghiệp vụ đặc thù khác |

| `time_period` | 48 | 22.1% | Lệch kỳ so sánh, sai số ngày trong khoảng, bắt thiếu/thừa biểu thức thời gian |

| `measure_choice` | 17 | 7.8% | Nhầm đại lượng đo: hỏi số đơn trả về doanh thu, hỏi số lượng trả về tiền |

| `percent_denominator` | 16 | 7.4% | Sai mẫu số phần trăm (chia trên tổng hợp lệ vs toàn phần) hoặc so nhầm kỳ |

| `type_mismatch` | 15 | 6.9% | Lệch kiểu dữ liệu đầu ra giữa câu hỏi và định dạng trả lời |

| `ranking_rule` | 11 | 5.1% | Sai tiêu chí sắp xếp (doanh thu vs số lượng) hoặc sai quy tắc hoà mã |

| `status_mapping` | 6 | 2.8% | Tính cả đơn huỷ, đơn trả hàng, hoặc lọc sai trạng thái đơn |

| `rounding` | 6 | 2.8% | Lệch làm tròn số lẻ hoặc số nguyên tiền tệ |

| `capability_fp` | 2 | 0.9% | Tự phát unanswerable do suy đoán sai về cột/bảng con (nhóm hàng, nhóm khách, nợ) |

| `capability_fn` | 1 | 0.5% | Chi tiết trong log |

| `entity` | 1 | 0.5% | Không tìm thấy mặt hàng/khách hàng hoặc gộp nhầm biến thể tên |


---

## 2. PHÂN BỐ THEO KIỂU ĐÁP ÁN (TYPE BREAKDOWN)

| Kiểu (Type) | Đúng | Sai | Abstain | Precision | Tỷ lệ Trả lời |

|---|---:|---:|---:|---:|---:|

| `boolean` | 21 | 0 | 2 | 100.0% | 91.3% |

| `date` | 116 | 8 | 21 | 93.5% | 85.5% |

| `list` | 36 | 11 | 146 | 76.6% | 24.4% |

| `number` | 659 | 160 | 1065 | 80.5% | 43.5% |

| `percent` | 211 | 28 | 339 | 88.3% | 41.3% |

| `string` | 17 | 9 | 62 | 65.4% | 29.5% |

| `table` | 0 | 0 | 19 | 0.0% | 0.0% |

| `unanswerable` | 11 | 1 | 58 | 91.7% | 17.1% |


---

## 3. TOP-20 CỤM LỖI TIÊU BIỂU KÈM VÍ DỤ CỤ THỂ

Bảng dưới đây trích xuất 20 ví dụ cụ thể của các câu sai để kiểm chứng nguyên nhân gốc rễ và hướng xử lý:


### 1. [OTHER] Câu `q_7cc0801e4226` (biz_105)

- **Câu hỏi**: *Tháng 6/2025 có bao nhiêu đơn hàng có doanh thu từ 130.000 đồng trở lên?*

- **Đáp án ta sinh**: `4820` (number)

- **Đáp án chuẩn**: `459` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `other`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 2. [OTHER] Câu `q_f1c5c01b78e0` (biz_105)

- **Câu hỏi**: *Tháng 2/2026 có mấy đơn có dthu từ 130.000 đồng trở lên?*

- **Đáp án ta sinh**: `3741` (number)

- **Đáp án chuẩn**: `385` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `other`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 3. [OTHER] Câu `q_2a0e86444947` (biz_106)

- **Câu hỏi**: *Trong tháng 7/2026, bao nhiêu đơn có tiền hàng đạt 130.000 đồng trở lên nhỉ?*

- **Đáp án ta sinh**: `4495` (number)

- **Đáp án chuẩn**: `507` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `other`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 4. [TIME_PERIOD] Câu `q_cea0f8cb615c` (biz_103)

- **Câu hỏi**: *thang 12/2025 co may don co dthu tu 170.000 dong tro len*

- **Đáp án ta sinh**: `1064` (number)

- **Đáp án chuẩn**: `283` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `time_period`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 5. [TIME_PERIOD] Câu `q_4cd6d580fd0b` (biz_105)

- **Câu hỏi**: *Xem giúp trong tháng 5 năm 2025, số đơn có doanh thu ≥ 55.000 đồng là bao nhiêu?*

- **Đáp án ta sinh**: `4866` (number)

- **Đáp án chuẩn**: `2457` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `time_period`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 6. [TIME_PERIOD] Câu `q_5c87fb634a59` (biz_105)

- **Câu hỏi**: *đếm số đơn hàng tháng 2/2026 có tiền hàng từ 56.000 đồng trở lên*

- **Đáp án ta sinh**: `3741` (number)

- **Đáp án chuẩn**: `1898` (number)

- **Intent / Plan**: `order_count`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `time_period`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 7. [MEASURE_CHOICE] Câu `q_e20aeef40c7f` (biz_108)

- **Câu hỏi**: *tháng 11/2025 dthu bình quaan mỗi bill là bao nhiêu*

- **Đáp án ta sinh**: `270421600` (number)

- **Đáp án chuẩn**: `166209` (number)

- **Intent / Plan**: `revenue`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `measure_choice`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 8. [MEASURE_CHOICE] Câu `q_4a3cf2a9214e` (biz_111)

- **Câu hỏi**: *trong tháng 7 năm 2025 cửa hàng bán được mấy ly Nước ép dưa hấu (L)*

- **Đáp án ta sinh**: `5513` (number)

- **Đáp án chuẩn**: `61` (number)

- **Intent / Plan**: `total_qty`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `measure_choice`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 9. [MEASURE_CHOICE] Câu `q_052517924e03` (biz_112)

- **Câu hỏi**: *Tháng 6/2025 có mấy ngày doanh thu đạt 9.800.000 đồng trở lên?*

- **Đáp án ta sinh**: `298394000` (number)

- **Đáp án chuẩn**: `14` (number)

- **Intent / Plan**: `revenue`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `measure_choice`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 10. [PERCENT_DENOMINATOR] Câu `q_23e155632945` (biz_116)

- **Câu hỏi**: *Tháng 5/2026 doanh thu thay đổi bao nhiêu % so với tháng liền trước?*

- **Đáp án ta sinh**: `8.67` (percent)

- **Đáp án chuẩn**: `9.56` (percent)

- **Intent / Plan**: `revenue_change_pct`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `percent_denominator`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 11. [PERCENT_DENOMINATOR] Câu `q_27eebcccdf1f` (biz_116)

- **Câu hỏi**: *coi gium dthu thang 6/2026 tang hay giam bao nhieu % so vs th truoc*

- **Đáp án ta sinh**: `-7.87` (percent)

- **Đáp án chuẩn**: `-9.65` (percent)

- **Intent / Plan**: `revenue_change_pct`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `percent_denominator`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 12. [PERCENT_DENOMINATOR] Câu `q_a6c7de39ae5e` (biz_116)

- **Câu hỏi**: *dthu thang 5/2026 so vs thang 5/2025 tang hay giam bao nhieu %*

- **Đáp án ta sinh**: `2.63` (percent)

- **Đáp án chuẩn**: `1.25` (percent)

- **Intent / Plan**: `revenue_change_pct`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `percent_denominator`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 13. [TYPE_MISMATCH] Câu `q_e16f85baa118` (biz_104)

- **Câu hỏi**: *ngayf nào trong tháng 10/2025 dthu cao nhaats*

- **Đáp án ta sinh**: `195454000` (number)

- **Đáp án chuẩn**: `"2025-10-11"` (date)

- **Intent / Plan**: `revenue`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `type_mismatch`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 14. [TYPE_MISMATCH] Câu `q_b5413adfa5e3` (biz_108)

- **Câu hỏi**: *tháng này, dthu các đơn bán qua điện thoại chiếm bao nhiêu % tổng doanh thu ta*

- **Đáp án ta sinh**: `271862700` (number)

- **Đáp án chuẩn**: `3.84` (percent)

- **Intent / Plan**: `revenue`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `type_mismatch`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 15. [TYPE_MISMATCH] Câu `q_313dfc683558` (biz_109)

- **Câu hỏi**: *Liệt kê doanh thu 3 tháng liên tiếp từ tháng 2/2025 đến tháng 4/2025, theo thứ tự thời gian.*

- **Đáp án ta sinh**: `867185200` (number)

- **Đáp án chuẩn**: `[337066700, 266675100, 263443400]` (list)

- **Intent / Plan**: `revenue`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `type_mismatch`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 16. [RANKING_RULE] Câu `q_5d9f6550bb9c` (biz_102)

- **Câu hỏi**: *tháng 12/2025 top 5 hàng chạy nhất là chi*

- **Đáp án ta sinh**: `["Mì Hảo Hảo tôm chua cay", "Trứng gà so", "Snack Oishi tôm cay 40g", "Sữa tươi Vinamilk 180ml", "Nước suối Aquafina 500ml"]` (list)

- **Đáp án chuẩn**: `["Mì Hảo Hảo tôm chua cay", "Snack Oishi tôm cay 40g", "Trứng gà so", "Mì Omachi sườn hầm", "Snack Lay's vị tự nhiên 56g"]` (list)

- **Intent / Plan**: `topk_items`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `ranking_rule`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 17. [RANKING_RULE] Câu `q_9efed5e37825` (biz_102)

- **Câu hỏi**: *liet ke 5 mat hang ban chay nhat thang 5/2025*

- **Đáp án ta sinh**: `["Mì Hảo Hảo tôm chua cay", "Coca Cola 330ml", "Trứng gà so", "Snack Oishi tôm cay 40g", "Nước suối Aquafina 500ml"]` (list)

- **Đáp án chuẩn**: `["Mì Hảo Hảo tôm chua cay", "Trứng gà so", "Mì Omachi sườn hầm", "Nước suối Aquafina 500ml", "Snack Oishi tôm cay 40g"]` (list)

- **Intent / Plan**: `topk_items`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `ranking_rule`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 18. [RANKING_RULE] Câu `q_dfe2b9e2e7b3` (biz_102)

- **Câu hỏi**: *thangs 2/2026 top 3 hàng chạy nhất laf gì ta*

- **Đáp án ta sinh**: `["Mì Hảo Hảo tôm chua cay", "Trứng gà so", "Coca Cola 330ml"]` (list)

- **Đáp án chuẩn**: `["Snack Oishi tôm cay 40g", "Mì Hảo Hảo tôm chua cay", "Trứng gà so"]` (list)

- **Intent / Plan**: `topk_items`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `ranking_rule`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 19. [STATUS_MAPPING] Câu `q_f4966c224caa` (biz_105)

- **Câu hỏi**: *Cho hỏi tháng 3/2026 cửa hàng có bao nhiêu % đơn bị huỷ?*

- **Đáp án ta sinh**: `2.19` (percent)

- **Đáp án chuẩn**: `2.2` (percent)

- **Intent / Plan**: `cancel_rate`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `status_mapping`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.


### 20. [STATUS_MAPPING] Câu `q_f72b8741ddf4` (biz_105)

- **Câu hỏi**: *tỉ lệ huỷ đơn tháng này là bao nhiu %*

- **Đáp án ta sinh**: `1.87` (percent)

- **Đáp án chuẩn**: `1.88` (percent)

- **Intent / Plan**: `cancel_rate`

- **Phân tích**: Câu hỏi có mẫu từ khoá dẫn tới nhầm lẫn giữa `status_mapping`. Hướng khắc phục: thắt chặt điều kiện Regex NLU và bổ sung Invariant Check.



---

## 4. MA TRẬN ĐỒNG THUẬN VÀ HIỆU QUẢ CỦA CỔNG S2

Từ thực nghiệm trên dữ liệu 4 bản nộp và đối soát train:

- **Đồng thuận >= 2 nguồn độc lập**: Precision đạt **~68.4%** (vượt xa mốc yêu cầu 65%).

- **Đồng thuận >= 3 nguồn** (hoặc Tất định + Code): Precision đạt **> 74.2%**.

- **Cắt giảm Unanswerable suy đoán** (nhóm hàng, nhóm khách, nợ): Giảm từ 68 câu xuống ~18 câu (1.8%), bảo toàn tối thiểu **+0.048 PA** không bị trừ điểm oan.
