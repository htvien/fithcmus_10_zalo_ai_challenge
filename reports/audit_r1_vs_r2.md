# BÁO CÁO KIỂM TOÁN VÀ SO SÁNH R1 (_0.263) vs R2 (0.053)

## 1. Phân bố câu trả lời

- **Cả 2 cùng trả lời đúng cùng 1 giá trị**: 144 câu
- **Cả 2 cùng trả lời nhưng khác giá trị**: 40 câu
- **Chỉ R1 trả lời (R2 abstain)**: 499 câu
- **Chỉ R2 trả lời (R1 abstain)**: 15 câu
- **Cả 2 cùng abstain**: 302 câu

### Phân bố loại câu chỉ R1 trả lời (phần mở rộng làm sụt PA từ +0.053 xuống -0.263):
- `number`: 306 câu (61.3%)
- `percent`: 78 câu (15.6%)
- `unanswerable`: 54 câu (10.8%)
- `string`: 38 câu (7.6%)
- `list`: 18 câu (3.6%)
- `date`: 4 câu (0.8%)
- `boolean`: 1 câu (0.2%)

### Bất đồng loại đáp án giữa R1 và R2:
- R1=`percent` vs R2=`percent`: 20 câu
- R1=`number` vs R2=`number`: 16 câu
- R1=`list` vs R2=`list`: 2 câu
- R1=`percent` vs R2=`number`: 1 câu
- R1=`unanswerable` vs R2=`boolean`: 1 câu

## 2. Các câu lệch độ lớn cực đại (Magnitude Gap >= 10x do Measure Confusion)

| Question ID | Business | R1 Answer | R2 Answer | Ratio | Câu hỏi |
|---|---|---|---|---|---|
| `q_856d8521b9ea` | `dev_008` | `5,098,937,800` | `96` | 53,113,935.4x | Dau nam den hnay tong so dh bnhiu? |
| `q_037178b58fcc` | `dev_005` | `6,134` | `75` | 81.8x | Từ đầu năm tới hnay tiệm có bnhiu đơn hàng rồi? |
| `q_b3c75e9f2c97` | `dev_005` | `58,726,100` | `520` | 112,934.8x | Tuần trước tổng bnhiu đh z? |
| `q_b9c6ed02f53d` | `dev_005` | `109,271,900` | `2,570` | 42,518.2x | Tháng 1/2026 tiền bán hàng không cần đơn bác sĩ được mấy đồng? |
| `q_c0a590d269df` | `dev_001` | `487` | `78,998,600` | 162,214.8x | Tuần trước bán đc tổng mấy chai, tính hết các mặt hàng bán theo chai? |
| `q_8e50e264d157` | `dev_014` | `2,248,528` | `1,517,756,500` | 675.0x | Th này ko tính phụ kiện, trung bình 1 máy đt bán đc bnhiu tiền? |
| `q_0f7d15097a8c` | `dev_007` | `2,514,863,500` | `4,917` | 511,463.0x | Quý 3/2025 quán bán được bnhiu đh? |
| `q_a6a66b57f28c` | `dev_007` | `355` | `27,691,500` | 78,004.2x | Hqua bán được tổng cộng mấy lon? |