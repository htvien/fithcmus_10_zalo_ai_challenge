"""GPU discovery and automatic parallel layout for any number of GPUs.

Rules (all decisions are logged in run_info.json):
- GPUs are discovered with nvidia-smi (honouring CUDA_VISIBLE_DEVICES) so CUDA is never initialised in the
  parent process before vLLM spawns its workers.
- Tensor parallel size must divide both num_attention_heads and num_key_value_heads (Qwen3-14B: 40 / 8,
  so TP in {1, 2, 4, 8}) and be <= the number of visible GPUs.
- policy "min" (default): the smallest TP whose per-GPU share of the weights plus a KV-cache reserve fits;
  this keeps NCCL traffic low and is the most reproducible layout. policy "max": the largest valid TP.
- Compute capability < 8.0 (e.g. T4) has no bf16 -> dtype float16.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess


def detect_gpus() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2], "mem_gib": float(parts[3]) / 1024,
                         "cc": float(parts[4])})
        except ValueError:
            continue
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() != "":
        keep = [v.strip() for v in vis.split(",") if v.strip()]
        gpus = [g for g in gpus if str(g["index"]) in keep or g["uuid"] in keep]
    return gpus


def find_model_dir(path: str) -> str:
    """Accept a model directory or any parent (e.g. a Kaggle Models input); return the dir holding config.json."""
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    hits = sorted(glob.glob(os.path.join(path, "**", "config.json"), recursive=True), key=len)
    for h in hits:
        d = os.path.dirname(h)
        if glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin")):
            return d
    raise FileNotFoundError(f"no model (config.json + weights) under {path}")


def model_info(path: str) -> dict:
    d = find_model_dir(path)
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    txt = cfg.get("text_config", cfg)
    qc = cfg.get("quantization_config") or {}
    wbytes = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) or \
        sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.bin")))
    return {"dir": d, "heads": txt.get("num_attention_heads"), "kv_heads": txt.get("num_key_value_heads"),
            "dtype": txt.get("torch_dtype") or cfg.get("torch_dtype"), "quant": qc.get("quant_method"),
            "weight_gib": wbytes / 2**30, "arch": (cfg.get("architectures") or [None])[0]}


def plan_layout(llm_cfg: dict, gpus: list[dict] | None = None) -> dict:
    """Fill tensor_parallel_size / dtype / quantization when set to 'auto'. Returns the updated llm config."""
    out = dict(llm_cfg)
    gpus = detect_gpus() if gpus is None else gpus
    info = model_info(out["path"])
    out["path"] = info["dir"]
    out.setdefault("tokenizer", info["dir"])
    n = len(gpus)
    if n == 0:
        raise RuntimeError("no GPU visible")
    cc = min(g["cc"] for g in gpus)
    mem = min(g["mem_gib"] for g in gpus)
    if out.get("quantization") in (None, "auto"):
        out["quantization"] = info["quant"]          # awq / gptq / fp8 checkpoints declare themselves
    if out.get("dtype") in (None, "auto"):
        out["dtype"] = "bfloat16" if cc >= 8.0 else "float16"
    elif out["dtype"] == "bfloat16" and cc < 8.0:
        out["dtype"] = "float16"
    # weight bytes actually resident: on-the-fly fp8 halves a 16-bit checkpoint
    w = info["weight_gib"] * (0.5 if out.get("quantization") == "fp8" and info["quant"] is None else 1.0)
    util = float(out.get("gpu_memory_utilization", 0.88))
    reserve = float(out.get("kv_reserve_gib", 3.0)) + 1.5  # KV cache + activations/CUDA graphs
    heads, kv = info["heads"] or 1, info["kv_heads"] or info["heads"] or 1
    valid = [t for t in (1, 2, 4, 8, 16) if t <= n and heads % t == 0 and kv % t == 0]
    fits = [t for t in valid if w / t + reserve <= mem * util]
    tp = out.get("tensor_parallel_size", "auto")
    if tp in (None, "auto"):
        if not fits:
            raise RuntimeError(f"model ({w:.1f} GiB) does not fit on {n} x {mem:.0f} GiB GPUs (valid TP {valid})")
        tp = max(fits) if out.get("parallel_policy", "max") == "max" else min(fits)
    out["tensor_parallel_size"] = int(tp)
    out["layout"] = {"gpus": n, "gpu_names": sorted({g["name"] for g in gpus}), "min_cc": cc, "min_mem_gib": round(mem, 1),
                     "weight_gib": round(w, 2), "valid_tp": valid, "fitting_tp": fits, "chosen_tp": int(tp),
                     "model_quant": info["quant"], "arch": info["arch"]}
    return out
