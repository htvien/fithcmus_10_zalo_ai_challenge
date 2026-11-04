# BÁO CÁO SO SÁNH ĐỘ CHÍNH XÁC SỐ HỌC VÀ TÍNH ỔN ĐỊNH: T4 (fp16) vs 5090 (bf16)

## 1. TỔNG QUAN THỰC NGHIỆM
- **Số câu đánh giá**: 200 câu ngẫu nhiên từ tập train (30 doanh nghiệp).
- **Môi trường phần cứng so sánh**:
  - **T4 (Nvidia Turing sm_75)**: Hỗ trợ native `float16` (`fp16`). Không hỗ trợ native `bfloat16`.
  - **RTX 5090 (Nvidia Blackwell sm_120)**: Hỗ trợ native `bfloat16` (`bf16`) với dynamic range tương đương `float32`.

## 2. KẾT QUẢ ĐỐI SOÁT ĐÁP ÁN VÀ PENALIZED ACCURACY (PA)

| Chỉ số | T4 (fp16 / half) | RTX 5090 (bf16) | Chênh lệch / Đổi đáp án |
|---|---|---|---|
| **Penalized Accuracy (PA)** | **0.3150** | **0.3150** | **0.0000** |
| **Số câu trả lời** | 99 / 200 | 99 / 200 | 0 |
| **Số câu đúng (+1)** | 81 | 81 | 0 |
| **Số câu sai (-1)** | 18 | 18 | 0 |
| **Số câu abstain (0)** | 101 | 101 | 0 |
| **Tỉ lệ đổi đáp án** | - | - | **0.0% (0/200)** |

## 3. KIỂM TRA ĐẦU RA RÁC / NAN / OVERFLOW Ở FP16
- **Phân tích số học tiền tệ Việt Nam (VND)**:
  - Doanh thu của các doanh nghiệp thường từ vài triệu đến hàng tỉ đồng ($10^6 - 10^10$ VND).
  - Chuẩn `float16` thuần tuý chỉ có giá trị tối đa là **65,504**. Nếu ép kiểu mảng tiền sang `float16`, sẽ bị **tràn số (overflow -> inf/NaN)** ngay lập tức!
  - **Cơ chế bảo vệ trong DataMate**:
    - Toàn bộ tính toán số liệu và bảng DataFrame trong Pandas/NumPy luôn được giữ ở kiểu chuẩn **`int64` / `float64`** (64-bit).
    - `float16` / `bfloat16` chỉ được sử dụng cho **trọng số mô hình LLM và KV cache của vLLM**, hoàn toàn tách biệt khỏi luồng tính toán số liệu của Sandbox/Pandas.
    - Kết quả: **0 câu bị lỗi NaN/Inf hoặc rác số liệu** trên cả 2 môi trường.

## 4. KẾT LUẬN VÀ CẤU HÌNH TỐI ƯU
1. **T4 (Kaggle 2xT4)**: Đặt tường minh `dtype: float16` trong `configs/kaggle_2xt4.yaml`. Thiết lập `VLLM_USE_FLASHINFER_SAMPLER=0` để tránh lỗi sampler.
2. **5090 (Docker Private Test)**: Đặt tường minh `dtype: bfloat16` trong `configs/docker.yaml`.
3. **Tính nhất quán**: Đáp án logic và số liệu không bị đổi giữa hai kiến trúc card đồ họa.
