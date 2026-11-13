"""training_code/merge_lora.py
Tự động gộp (merge) trọng số LoRA Adapter vào mô hình nền tảng Qwen3-14B (hoặc Qwen2.5-14B)
thành một checkpoint độc lập duy nhất (chuẩn 14.77B tham số <= 15B cho Rule 2).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora_to_base(base_model_path: str, lora_adapter_path: str, output_path: str, dtype: str = "bfloat16"):
    print("=" * 60)
    print("BẮT ĐẦU GỘP TRỌNG SỐ LORA VÀO MÔ HÌNH NỀN TẢNG (RULE 2)")
    print(f"Base Model:  {base_model_path}")
    print(f"LoRA Path:   {lora_adapter_path}")
    print(f"Output Path: {output_path}")
    print("=" * 60)

    torch_dtype = getattr(torch, dtype, torch.bfloat16)

    print("--> 1/4: Đang tải Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

    print("--> 2/4: Đang nạp mô hình gốc (base model) ở chế độ 16-bit...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map="cpu",  # Nạp trên CPU hoặc RAM để gộp chính xác không bị lượng tử hóa
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    print("--> 3/4: Đang nạp và nhúng (merge) LoRA Adapter...")
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    merged_model = model.merge_and_unload()

    total_params = sum(p.numel() for p in merged_model.parameters())
    print(f"--> Kiểm tra số lượng tham số sau khi gộp: {total_params:,} tham số")
    if total_params > 15_000_000_000:
        raise ValueError(f"CẢNH BÁO VI PHẠM RULE 2: Số tham số ({total_params}) vượt quá 15 tỷ!")
    else:
        print(f"--> [PASS RULE 2]: {total_params:,} <= 15,000,000,000 tham số!")

    print(f"--> 4/4: Đang lưu mô hình hợp nhất vào: {output_path}...")
    Path(output_path).mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    print("=" * 60)
    print(f"✅ HOÀN TẤT! Mô hình mới đã sẵn sàng cho vLLM tại: {output_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA weights into base model")
    parser.add_argument("--base", default="Qwen/Qwen3-14B", help="Path or HuggingFace ID of base model")
    parser.add_argument("--lora", default="./output/qwen3_14b_lora", help="Path to trained LoRA adapter")
    parser.add_argument("--out", default="./models/Qwen3-14B-DataMate", help="Destination path for merged model")
    parser.add_argument("--dtype", default="bfloat16", help="Target dtype: bfloat16 or float16")
    args = parser.parse_args()

    merge_lora_to_base(args.base, args.lora, args.out, args.dtype)


if __name__ == "__main__":
    main()
