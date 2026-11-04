"""Bước 3 — SFT bằng QLoRA (4-bit NF4) trên GPU Kaggle (2×T4 / P100: KHÔNG có bf16 -> dùng fp16).
Chỉ tính loss trên phần trả lời của assistant (mask prompt). Lưu adapter vào --out.
Ví dụ:  python -m training.sft_lora --data artifacts/sft/sft_train.jsonl --val artifacts/sft/sft_val.jsonl \
          --base Qwen/Qwen3-8B --out /kaggle/working/lora_r1 --epochs 2 --max-len 6144
"""
from __future__ import annotations

import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--ga", type=int, default=16)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="chỉ khi GPU hỗ trợ (A100/H100/5090); T4/P100 dùng fp16")
    ap.add_argument("--resume-lora", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    dt = torch.bfloat16 if a.bf16 else torch.float16
    attn_impl = "sdpa" if hasattr(torch.nn.functional, "scaled_dot_product_attention") else "eager"
    kw = dict(torch_dtype=dt, trust_remote_code=True, device_map={"": 0}, attn_implementation=attn_impl)
    if not a.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=dt)
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    model.config.use_cache = False
    if not a.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    if a.resume_lora:
        model = PeftModel.from_pretrained(model, a.resume_lora, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    def render(msgs):
        """(ids, labels): mask mọi thứ trừ lượt assistant cuối."""
        try:
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(r_ids) > a.max_len:
            return None
        return {"input_ids": p_ids + r_ids, "labels": [-100] * len(p_ids) + r_ids}

    def load(path):
        rows, skipped = [], 0
        for l in open(path, encoding="utf8"):
            x = render(json.loads(l)["messages"])
            if x is None:
                skipped += 1
            else:
                rows.append(x)
        print(f"{path}: {len(rows)} mẫu, bỏ {skipped} mẫu quá dài (> {a.max_len})")
        random.Random(a.seed).shuffle(rows)
        return Dataset.from_list(rows)

    tr, va = load(a.data), (load(a.val) if a.val else None)

    def collate(b):
        m = max(len(x["input_ids"]) for x in b)
        ids = torch.full((len(b), m), tok.pad_token_id); lab = torch.full((len(b), m), -100); att = torch.zeros((len(b), m), dtype=torch.long)
        for i, x in enumerate(b):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"]); lab[i, :n] = torch.tensor(x["labels"]); att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.ga, learning_rate=a.lr,
                             num_train_epochs=a.epochs, lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=10, save_strategy="epoch",
                             eval_strategy="epoch" if va else "no", per_device_eval_batch_size=1, fp16=not a.bf16, bf16=a.bf16,
                             optim="paged_adamw_8bit" if not a.no_4bit else "adamw_torch", gradient_checkpointing=True,
                             report_to="none", seed=a.seed, remove_unused_columns=False, save_total_limit=2)
    Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=collate).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("đã lưu adapter ->", a.out)


if __name__ == "__main__":
    main()
