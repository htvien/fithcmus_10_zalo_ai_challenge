# Training Data Generation & Optional QLoRA Pipeline (`training_code/`)

> **Important note:** The official DataMate inference submission uses the **base `Qwen/Qwen3-14B` checkpoint without fine-tuning** (14.77B parameters, Apache-2.0) together with train-derived deterministic resources (`fewshot_pool.jsonl`, `lexicon.txt`, `generic_words.txt`).
>
> This directory contains:
> 1. **Required train-only resource generators (`data_generation/`)** used by `tools/prepare_build.sh` to build the inference assets strictly from the official training split (Rule 6 compliant).
> 2. **Optional / experimental QLoRA fine-tuning scripts** (`build_sft_dataset.py`, `train_qlora_l4x4.py`, `merge_lora.py`) prepared for fine-tuning `Qwen3-14B` on `4 × NVIDIA L4` GPUs.

---

## Part A — Rebuilding Train-Only Inference Resources (Used in Official Submission)

Run from the repository root with the official training split placed at `data/train` (or `training_code/data/train`):

```bash
# 1. Build Vietnamese Telex repair lexicon and generic-word safety list
PYTHONPATH=src python training_code/data_generation/build_lexicons.py --data data/train

# 2. Mine execution-verified few-shot query plans (2,692 plans matching train answers)
PYTHONPATH=src python training_code/data_generation/mine_fewshots.py --data data/train --cache .cache

# 3. Record local paths, sizes, counts, and SHA-256 checksums -> training_code/data_manifest.json
python tools/make_manifest.py
```

Outputs written to `src/datamate/resources/`:
- `fewshot_pool.jsonl` (2,692 verified plans)
- `lexicon.txt` (536 syllables)
- `generic_words.txt` (319 words)

---

## Part B — Optional QLoRA Fine-Tuning on 4 × NVIDIA L4 (96 GB VRAM)

### 1. Environment Setup

Install training dependencies from [`training_code/requirements.txt`](requirements.txt):

```bash
pip install --upgrade pip
pip install -r training_code/requirements.txt
```

Verify available GPUs:

```bash
python -c "import torch; print('GPUs:', torch.cuda.device_count()); [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
```

### 2. Build SFT Dataset (ChatML JSONL)

Converts the 2,692 verified plans in `src/datamate/resources/fewshot_pool.jsonl` into ChatML format:

```bash
python training_code/build_sft_dataset.py
```

Output: `training_code/data_generation/sft_dataset.jsonl` (~12 MB).

### 3. Run QLoRA Training

Training hyperparameters are defined in [`configs/training_l4x4.yaml`](../configs/training_l4x4.yaml):
- **Base model:** `Qwen/Qwen3-14B`
- **LoRA:** `r=16`, `lora_alpha=32`, targeting all attention & MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Precision:** 4-bit NF4 (`bitsandbytes`, if installed) or native `bfloat16` fallback on 4×L4
- **Effective batch size:** `4 × 4 GPUs × 2 grad_accum = 32`, 3 epochs

```bash
# Single-process auto device_map across visible GPUs
python training_code/train_qlora_l4x4.py --config configs/training_l4x4.yaml

# Or distributed via Accelerate
accelerate launch --num_processes 4 training_code/train_qlora_l4x4.py --config configs/training_l4x4.yaml
```

Adapter checkpoint is saved to `./output/qwen3_14b_lora`.

### 4. Merge LoRA Weights (Rule 2: ≤ 15B Parameters)

Merging LoRA ($W_{\text{new}} = W_{\text{base}} + \frac{\alpha}{r}BA$) preserves the exact parameter count (**14,768,307,200 ≈ 14.77B ≤ 15B**):

```bash
python training_code/merge_lora.py \
    --base Qwen/Qwen3-14B \
    --lora ./output/qwen3_14b_lora \
    --out ./models/Qwen3-14B-DataMate \
    --dtype bfloat16
```

### 5. Running Inference with a Merged Checkpoint

DataMate loads the model **in-process via vLLM** (`configs/runtime_config.yaml: llm.backend = vllm`). To run inference with a merged checkpoint locally, point `llm.path` in `configs/runtime_config.yaml` (or a small override YAML appended to `--config`) to `./models/Qwen3-14B-DataMate`, then run:

```bash
PYTHONPATH=src python -m datamate.run \
    --data data/public_test \
    --out runs/public_finetuned \
    --config configs/model_config.yaml,configs/runtime_config.yaml,configs/inference_config.yaml
```

*(Note: `predict.sh` takes **no arguments** and is exclusively the Docker container entry point reading `/data` and writing `/result` using `/code/models/Qwen3-14B`. If you prefer an external OpenAI-compatible `vllm serve` endpoint during development, set `llm.backend: openai` in `configs/runtime_config.yaml`.)*
