# Hướng Dẫn Huấn Luyện QLoRA & Triển Khai vLLM Trên 4 × NVIDIA L4 (96GB VRAM)

Tài liệu này hướng dẫn chi tiết quy trình tinh chỉnh (Fine-tuning) mô hình **Qwen3-14B** (hoặc Qwen2.5-14B) bằng phương pháp **QLoRA** trên cụm **4 × GPU NVIDIA L4** (24GB mỗi card, tổng 96GB VRAM) cho bài toán DataMate - Zalo AI Challenge.

---

## 1. Yêu Cầu Môi Trường (Dependencies)

Cài đặt các thư viện cần thiết:
```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft bitsandbytes datasets accelerate pyyaml vllm
```

Kiểm tra số lượng GPU L4:
```bash
python -c "import torch; print(f'Số GPU khả dụng: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
```

---

## 2. Bước 1: Tạo Tập Dữ Liệu Huấn Luyện (SFT Dataset)

Chuyển đổi 2.692 mẫu từ `src/datamate/resources/fewshot_pool.jsonl` thành định dạng ChatML tiêu chuẩn:

```bash
python training_code/build_sft_dataset.py
```

* File đầu ra: `training_code/data_generation/sft_dataset.jsonl` (khoảng 12MB).

---

## 3. Bước 2: Huấn Luyện QLoRA 4-bit

Cấu hình huấn luyện được định nghĩa tại `configs/training_l4x4.yaml`:
- **Base model**: `Qwen/Qwen3-14B` (hoặc `Qwen/Qwen2.5-14B-Instruct`)
- **LoRA**: $r=16, \alpha=32$, target tất cả các lớp linear attention & MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Precision**: 4-bit NormalFloat (NF4) + bfloat16 compute.
- **Batch size**: 4 / GPU × 4 GPU = effective batch size 16 (gradient accumulation 2 = 32).
- **Epochs**: 3 epochs.

Chạy lệnh huấn luyện:
```bash
# Cách 1: Chạy trực tiếp qua script (auto device_map)
python training_code/train_qlora_l4x4.py --config configs/training_l4x4.yaml

# Cách 2: Chạy qua Accelerate DDP phân tán trên 4 GPU L4
accelerate launch --num_processes 4 training_code/train_qlora_l4x4.py --config configs/training_l4x4.yaml
```

Kết quả checkpoint LoRA Adapter được lưu tại: `./output/qwen3_14b_lora`.

---

## 4. Bước 3: Gộp (Merge) Trọng Số LoRA - Đảm Bảo Rule 2 (<= 15B Tham Số)

Theo luật **Rule 2** của Zalo AI Challenge: *Tổng số lượng tham số không được vượt quá 15 tỷ*.
Khi merge LoRA ($W_{new} = W_{base} + \frac{\alpha}{r} BA$), kích thước ma trận giữ nguyên 100%, tổng số tham số của mô hình là **14.768.307.200 (~14.77B)**, hoàn toàn tuân thủ luật thi.

Chạy lệnh gộp:
```bash
python training_code/merge_lora.py \
    --base Qwen/Qwen3-14B \
    --lora ./output/qwen3_14b_lora \
    --out ./models/Qwen3-14B-DataMate \
    --dtype bfloat16
```

---

## 5. Bước 4: Khởi Chạy vLLM Tốc Độ Cao Trên 4 × L4

Sử dụng **Tensor Parallelism (TP=4)** để chia mô hình 14.77B bfloat16 đều trên 4 GPU L4 (mỗi GPU chỉ chiếm ~7.5GB VRAM cho weights, còn trống ~16GB VRAM cho KV Cache):

```bash
vllm serve ./models/Qwen3-14B-DataMate \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096 \
    --port 8000
```

---

## 6. Bước 5: Chạy Dự Đoán (Inference)

Chạy pipeline DataMate trên tập test:
```bash
bash predict.sh ./data/test ./result/submission.jsonl
```
