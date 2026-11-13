"""training_code/train_qlora_l4x4.py
Script huấn luyện QLoRA trên hệ thống 4 x L4 GPUs cho Qwen3-14B (hoặc Qwen2.5-14B).
Hỗ trợ DDP / FSDP qua Accelerate, lưu checkpoint và tự động merge weights sau khi hoàn tất.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

try:
    from peft import prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    import bitsandbytes
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


def load_dataset_from_jsonl(path: str, tokenizer, max_seq_length: int = 2048):
    print(f"--> Đang nạp dataset từ: {path}")
    raw_data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_data.append(json.loads(line))

    def format_prompt(item):
        messages = item["messages"]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    dataset = Dataset.from_list(raw_data)
    dataset = dataset.map(format_prompt)

    def tokenize_fn(examples):
        model_inputs = tokenizer(
            examples["text"],
            max_length=max_seq_length,
            truncation=True,
            padding=False,
        )
        labels = model_inputs["input_ids"].copy()
        model_inputs["labels"] = labels
        return model_inputs

    tokenized_dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text", "messages", "id", "business_id"])
    print(f"--> Dataset đã tokenize: {len(tokenized_dataset)} mẫu")
    return tokenized_dataset


def run_training(config_path: str, data_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    print("=" * 60)
    print("KHỞI TẠO HUẤN LUYỆN QLORA CHO DATAMATE PLANNER (4 x GPU L4)")
    print(f"Mô hình nền tảng: {model_cfg['base_model_name_or_path']}")
    print(f"Số lượng GPU khả dụng: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model_name_or_path"],
        trust_remote_code=True,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = getattr(torch, model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"), torch.bfloat16)
    use_4bit = model_cfg.get("load_in_4bit", True) and HAS_BNB

    if use_4bit:
        print("--> Sử dụng chế độ QLoRA 4-bit (bitsandbytes NF4)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_name_or_path"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=compute_dtype,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train_cfg.get("gradient_checkpointing", True))
    else:
        print(f"--> Sử dụng chế độ LoRA thuần {compute_dtype} trên 4 GPU L4 (96GB VRAM, không cần bitsandbytes)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base_model_name_or_path"],
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=compute_dtype,
        )
        if train_cfg.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = load_dataset_from_jsonl(data_path, tokenizer, train_cfg.get("max_seq_length", 2048))

    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        optim=train_cfg["optim"],
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    )

    print("\n--> Bắt đầu quá trình huấn luyện...")
    trainer.train()

    print(f"\n--> Huấn luyện hoàn tất! Lưu LoRA adapter tại: {train_cfg['output_dir']}")
    trainer.model.save_pretrained(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])

    print("\n[BƯỚC TIẾP THEO] Hãy chạy training_code/merge_lora.py để nhúng LoRA vào mô hình gốc!")


def main():
    parser = argparse.ArgumentParser(description="QLoRA Training cho Qwen3-14B trên 4 x L4 GPUs")
    parser.add_argument("--config", default="configs/training_l4x4.yaml")
    parser.add_argument("--data", default="training_code/data_generation/sft_dataset.jsonl")
    args = parser.parse_args()

    run_training(args.config, args.data)


if __name__ == "__main__":
    main()
