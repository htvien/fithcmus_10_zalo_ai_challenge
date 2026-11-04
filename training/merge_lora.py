"""Gộp LoRA vào model gốc -> model bf16 đầy đủ cho vLLM trong Docker (tham số = tham số model gốc, KHÔNG cộng adapter)."""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--lora", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
m = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True, attn_implementation="eager")
m = PeftModel.from_pretrained(m, a.lora).merge_and_unload()
m.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base, trust_remote_code=True).save_pretrained(a.out)
print("merged ->", a.out)
