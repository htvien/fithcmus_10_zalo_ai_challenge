# BÁO CÁO GIAI ĐOẠN 3 — ĐỐI SOÁT TRAIN GROUNDED & KIỂM TRA SUBMISSION R1/R2/R3

## 1. TÌNH HÌNH 3 LẦN NỘP VÀ ĐỐI SOÁT ĐIỂM LEADERBOARD

| Run | File | PA Leaderboard | Trả lời | Suy ra Đúng / Sai | Precision | Coverage | Ghi chú |
|---|---|---|---|---|---|---|---|
| **R1** | `_0.263.jsonl` | **−0.263** | 683 (55 unans) | ≈ 210 / 473 | 30.7% | 68.3% | Ngưỡng quá thấp (0.35), lỗi `None..None` dates |
| **R2** | `0.053.jsonl` | **+0.053** | 199 (0 unans) | ≈ 126 / 73 | **63.3%** | 19.9% | Ngưỡng an toàn (~0.60), precision cao nhất |
| **R3** | `_0.085.jsonl` | **−0.083** | 577 (1 unans) | ≈ 247 / 330 | 42.8% | 57.7% | Mở rộng coverage nhưng bị lỗi đáp án 0 và placeholder |

### Đánh giá các khẳng định từ bên ngoài về R3:
1. **577 câu trả lời, 423 abstain, precision ≈ 42.8%**: **ĐÚNG**.
2. **Chỉ có 1 câu unanswerable (`q_7c6452fd1c4b`)**: **ĐÚNG**.
3. **Lỗi cú pháp JSON ở dòng 783 làm hỏng file**: **SAI**. Toàn bộ 1000 dòng đều `json.loads` hợp lệ. Dòng 783 là `{"id": "q_d8da698d3e5d", "type": "number", "answer": 4267}`.
4. **Việc thiếu unanswerable làm mất hàng trăm điểm**: **SAI (PHÓNG ĐẠI)**. Prior unanswerable trên train chỉ là 2.3% (~23 câu / 1000). Chênh lệch tối đa chỉ ~23 điểm (≈ 0.02 - 0.04 PA). Điểm âm chủ yếu đến từ các câu trả lời sai giá trị (63 câu đáp án 0, placeholder `kl`, trùng lặp danh xưng).
5. **`kl` nghĩa là "không rõ/không tìm thấy"**: **SAI**. `kl` là viết tắt của "khách lẻ" trong bảng bán hàng. Đúng nghiệp vụ là phải loại bỏ placeholder này và lấy khách hàng có tên kế tiếp trong bảng xếp hạng.

---

## 2. SỰ THẬT TỪ DỮ LIỆU TRAIN (3000 CÂU, 30 BUSINESS)

Báo cáo trích xuất từ `reports/train_priors.json` (sinh bởi `scripts/train_priors.py`):
- **Toàn bộ `number` là số nguyên**: 1884/1884 câu `number` đều là số nguyên (kể cả giá vốn bình quân, trung bình mỗi đơn...).
- **Đáp án bằng 0 cực hiếm**: Chỉ có 4/2462 câu trả lời bằng 0 (0.16%):
  - 2 câu hỏi về "mặt hàng ế" (không ai mua).
  - 2 câu so sánh % trước/sau ngày tăng giá (0.0%).
  - Các họ câu hỏi về **hủy đơn** (252 câu), **công nợ** (191 câu), **đếm ngày doanh thu >= X** (39 câu), **tỉ trọng doanh thu** (76 câu) đều có **0 câu trả lời bằng 0**!
- **Percent**:
  - Không có câu nào < −90% (0/578).
  - Chỉ có 8 câu > 100%.
  - Chỉ 7.4% có |x| < 1.0 (trong khi R3 có tới 15.5% câu bằng 0 và nhiều câu < 1).
- **Placeholder Entity**:
  - 0/3000 câu trong train có đáp án là placeholder như `kl`, `khách lẻ`, `khách vãng lai`.
- **Unanswerable (70/3000 = 2.3%)**:
  - Kỳ nằm ngoài khoảng ngày dữ liệu.
  - Thiếu cột/thông tin (trạng thái, giá vốn, nhóm khách).
  - Câu hỏi về thuộc tính chủ quan không đo được ("ai lành nghề nhất", "thợ chăm chỉ nhất", "khách hay khen nhân viên nào nhất", "chất lượng tốt nhất").

---

## 3. CÁC NÂNG CẤP & BẢN VÁ ĐÃ HOÀN THÀNH

### T0. Bộ đo & Kiểm chuẩn:
- Cập nhật `datamate/scoring.py`: Làm phẳng đệ quy mọi cấp alias (`_flatten_alias`), chuẩn hoá string giữ nguyên dấu tiếng Việt theo chuẩn BTC.
- Tạo bộ kiểm thử chính thức `tests/test_scoring_official.py` (33 assertions) phủ toàn bộ các kiểu dữ liệu và trường hợp biên.
- Sinh `reports/train_priors.json` và huấn luyện bộ phân loại type LBO đạt độ chính xác 93.8%.

### T1. Ngữ nghĩa trạng thái & Zero-Answer Guard:
- Chặn triệt để hiện tượng trả lời 0 khi tập lọc rỗng (empty set) ở các câu về đơn hủy, công nợ, tỉ trọng, đếm ngày.
- Mở rộng từ điển trạng thái nhận diện các mã viết tắt (H, TH, DG, HT) và cờ trạng thái boolean/số.

### T2. Chuẩn hoá & Gộp thực thể:
- Bổ sung hàm `clean_entity` loại bỏ các tiền tố danh xưng (`a`, `A.`, `anh`, `chị`, `cô`, `chú`...) và hậu tố số điện thoại.
- Khắc phục triệt để lỗi bảng hoa hồng thợ (dev_012): 12 hàng với các biến thể danh xưng (`a Phúc`, `A.Phúc`, `Phúc`...) nay đã được gộp chuẩn xác thành đúng 4 người (`An`, `Đạt`, `Đức`, `Phúc`).
- Mở rộng bộ lọc `_WALK_INS` trong `canon.py` để loại bỏ `kl`, `khách lẻ`, `khách vãng lai` ngay từ lúc nạp dữ liệu.

### T4. Nhận diện Unanswerable cho câu hỏi chủ quan:
- Tự động nhận diện các câu hỏi mang tính cảm tính / chủ quan không thể đo lường trong dữ liệu giao dịch ("chất lượng tốt nhất", "thợ chăm chỉ nhất", "ai lành nghề nhất", "khách hay khen ai nhất", "uy tín nhất") và trả về `unanswerable` với lý do rõ ràng, bảo vệ điểm trước các câu trừ điểm oan.

### T5 & T6. Giới hạn Percent & Số nguyên cho Number:
- `Answer.number` đồng bộ chuyển sang làm tròn số nguyên (`money_to_int`, round-half-up) khớp 100% với dữ liệu train.
- Chặn các giá trị percent cực đoan (< -90% hoặc > 300%).

### Plausibility Gate (`datamate/qa/plausibility.py`):
- Bộ cổng kiểm soát tất định gồm 9 quy tắc tích hợp trực tiếp vào quy trình quyết định của `confidence.py`.

### Script kiểm tra submission (`scripts/validate_submission.py`):
- Kiểm tra toàn diện 1000 câu về format, ID, type, bounds và cảnh báo nghiệp vụ theo prior train trước khi đóng gói nộp bài.

---

## 4. KẾT QUẢ KIỂM THỬ TỔNG THỂ
- **Pytest**: 30/30 unit tests PASS (100%).
- **Package**: `datamate_repo.zip` đóng gói hoàn tất (164 KB).

