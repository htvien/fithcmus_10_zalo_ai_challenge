# DataMate — Zalo AI Challenge 2026 Solution (Team FITHCMUS-10)

A deterministic-execution, neuro-symbolic AI agent for **Zalo AI Challenge 2026 – DataMate**: answering everyday Vietnamese questions directly over raw Vietnamese small-business data (`.csv`, `.xlsx`, `.sqlite` + business `README.md`), returning exact answers or declining (`unanswerable` / `abstain`) when the data cannot support the question.

## Team Information

- **Group:** Group 10 — **Team FITHCMUS-10**
- **Affiliation:** Faculty of Information Technology, University of Science, VNU-HCM (FIT-HCMUS)
- **Competition:** Zalo AI Challenge 2026 — DataMate
- **Repository:** https://github.com/htvien/fithcmus_10_zalo_ai_challenge

| # | Full Name | Student ID |
|---|---|---|
| 1 | Nguyễn Kim Quốc | 23120347 |
| 2 | Ngô Thị Thục Quyên | 23120348 |
| 3 | Cao Quốc Tuấn | 23120390 |
| 4 | Huỳnh Trọng Viên | 23120403 |
| 5 | Lăng Phú Quý | 23120415 |

---

```
/data (read-only) ─► loader ─► canonical semantic layer ─► dual planners (Rules + LLM)
                    (csv/xlsx/   (orders, lines, items,      (typed JSON query plans,
                     sqlite)      customers, stock, debt,     rewrite & verify passes)
                                  lots, price history, …)
                                                                       │
/result ◄─ sanity guard & gate ◄─ fusion & voting ◄─ deterministic rulebook library
(submission.jsonl +                (agreement,         (exact arithmetic, rounding,
 logs/questions.jsonl)              consistency,        tie-breaking, unanswerable)
                                    vote)
```

> **Core design principle:** The LLM only chooses *what* to compute (as a typed JSON query plan). Every numerical calculation, date resolution, aggregation, tie-break, and rounding step is executed deterministically by Python code and logged.

---

## 1. Problem & Evaluation Overview

- **Input (`/data`, mounted read-only):**
  - `data/<business_id>/`: raw `.csv`, `.xlsx`, `.sqlite` files and a shop-specific `README.md` (data dictionary / notes).
  - `rulebook.md`: split-specific business rules and default metric definitions.
  - `calendar.csv`: shared solar–lunar calendar (Tết windows).
  - `questions.jsonl`: one JSON per line (`id`, `business_id`, `question`, `as_of_date`).
- **Output (`/result`):**
  - `submission.jsonl`: one JSON per line with `type` in `{number, percent, string, date, boolean, list, table, unanswerable, abstain}`.
  - `logs/questions.jsonl`: per-question audit log (`id`, `answer`, `elapsed_ms`, `thinking`, `code`, `inputs`, `output`, candidate plans, fusion decision).
- **Metric — Penalized Accuracy (PA):**
  $$\text{PA} = \frac{1}{N} \sum_{i=1}^{N} s_i, \qquad s_i = \begin{cases} +1 & \text{correct} \\ 0 & \text{abstain (or missing)} \\ -1 & \text{wrong} \end{cases}$$
  Wrong answers are penalized at `-1`, so precision over break-even (`> 50%`) and disciplined abstention are critical.
- **Competition Constraints:** total inference parameters `≤ 15B` (Rule 2), 100% offline inference (`--network none`, Rule 3), reference hardware `2 × NVIDIA RTX 5090` within 6 hours (Rule 7), and reproducibility `|PA(uploaded) − PA(re-run)| ≤ 0.03` (Rule 8).

---

## 2. Approach

### 2.1. Data Ingestion & Canonical Semantic Layer
Modules: `src/datamate/loader.py`, `parse.py`, `schema.py`, `canon.py`, `canon_ext.py`, `canon_readme.py`, `lots.py`, `domain.py`.

- **Robust file & table reading:** Reads `.csv`, `.xlsx` (via `python-calamine` with automatic `openpyxl` fallback), and `.sqlite`. Detects real header rows below title banners and drops interleaved subtotal rows (`Tổng ngày…`, `Cộng`).
- **Automatic role inference:** Classifies each table into canonical business roles (sales lines, orders, payments, products, customers, unit conversions, purchases, inventory/stock, price history, lots/expiry, expenses/shifts) using identifier patterns (`ORD…`, `PAY…`, `PN…`, `KH…`, `SP…`) and header synonyms.
- **Rulebook §8 reading rules (applied once in code):**
  - Fill-down of blank order-level columns within multi-line orders;
  - Deduplication of identical lines within the same order;
  - Normalization to 4 canonical order statuses and walk-in customer handling;
  - Missing year inference from sheet metadata;
  - Unit conversions parsed from conversion tables and the business `README.md` (`canon_readme.py`);
  - Lot / expiry tracking (`lots.py`).
- **Vietnamese cell parsing:** Handles `84,000`, `105.000đ`, `1386k`, `3,1tr`, `1tr440`, Excel date serials (numeric or text), `1 thg 3 2025`, and `d/m` + sheet year.

### 2.2. Dual Query Planning (Rules + LLM)
Modules: `nlu.py`, `text.py`, `period.py`, `entities.py`, `planner_rules.py`, `planner_ext.py`, `planner_llm.py`, `rewrite.py`, `llm.py`.

1. **Rule Planner (`A0`):** Normalizes Vietnamese text (accent & Telex repair using `lexicon.txt`, slang/regional dialect normalization), extracts symbolic periods against `as_of_date` and `calendar.csv`, links entities against the business catalogue, and emits a typed query plan (or abstains when uncertain).
2. **LLM Planner (`Qwen3-14B` on vLLM):** Emits the **same typed JSON plan schema** under guided/structured JSON decoding with greedy decoding (`temperature=0`, `seed=0`):
   - Entity mentions are returned as text and resolved deterministically against the shop catalogue.
   - Retrieves `k=6` **execution-verified** few-shot examples by BM25 from `src/datamate/resources/fewshot_pool.jsonl` (2,692 verified train plans; `exclude_same_biz=true` ensures examples from the target business are never retrieved).
   - Prompt includes relevant rows from the split's `rulebook.md`, deterministically parsed date hints, and top-8 nearest catalogue candidates.
   - Post-processing deterministically repairs period/semantic fields from the question text and applies concept guards to veto plans contradicting question vocabulary.
3. **Additional LLM Passes (only for non-agree / unresolved questions, configured in `configs/inference_config.yaml`):**
   - **Pass 2 (Thinking Retry):** Qwen3 thinking mode (`enable_thinking=true`) for questions still lacking an answer after Rules + Pass 1.
   - **Rewrite Pass (`rewrite.py`):** Short guided JSON pass translating noisy/colloquial questions into standard Vietnamese; checked for faithfulness and re-planned with Rules as an independent vote.
   - **Pass 2b (Verification Voting):** Independent thinking-mode plan (reading the faithful rewrite when available) used for execution-based voting.
   - **Pass 3 (Guarded Codegen, `codegen.py`):** Implemented but **disabled by default** (`codegen: false`), as it yielded 0 accepted gains on train while consuming ~60% of GPU time on public test.

### 2.3. Deterministic Rulebook Execution
Modules: `execute.py`, `library.py`, `library_ext.py`.

- Executes typed plans over the canonical tables: revenue variants (gross/net/after-discount), order counts, cancellation rates, AOV, growth %, shares, top/bottom rankings (ties broken by item code ascending), peaks/shifts, debt as-of-date & debt flows, purchases, inventory/stock, lot expiry, selling prices, price-increase impact, and unsold items.
- Uses half-up rounding and formats all outputs strictly per rulebook §9.

### 2.4. Fusion, Consistency, Sanity Guard & Calibration
Modules: `run.py`, `consistency.py`, `sanity.py`, `eval/calibrate.py`.

- **Agreement & consistency (`fuse` + `consistency.py`):** When Rules and LLM produce identical answers (and pass facet consistency checks), the answer is accepted. On disagreements or single-planner answers, facet checks verify that explicit question constraints (thresholds, percentages, yes/no, named months, multi-value requests) are respected.
- **Execution-based voting (`vote`):** When `verify: strict`, the verification pass confirms or switches non-agree answers; unconfirmed single-planner LLM answers abstain.
- **Unanswerable discipline:** Emitted only when the requested period is outside the shop's date range, the question is subjective/requires external knowledge, or the library confirms the shop's schema/README does not record the required concept. Execution errors or unmapped intents always fall back to `abstain`, never `unanswerable`.
- **Post-execution sanity guard (`sanity.py`, `fusion.sanity: true`):** Rejects structurally impossible answers (negative/fractional counts, shares `> 100%`, cancel rate outside `0–100%`, NaN, invalid dates, empty/ragged tables, mismatched series lengths, `> k` items) by turning them into `abstain` (`<decision>+guard`).
- **Optional precision gate (`fusion.gate_table`, default `null`):** Supports offline leave-one-business-type-out calibration via `eval/calibrate.py` to gate `(decision, op)` pairs below the 50% PA break-even threshold.

### 2.5. Per-Question Audit Logging
- Writes `/result/logs/questions.jsonl` (one JSON object per question) containing required fields `id`, `answer`, `elapsed_ms`, `thinking` (verbatim reasoning or `null`), plus `code`, `inputs`, `output` (function execution trace), candidate plans/answers, fusion decision, sanity check notes, and raw LLM outputs.
- Writes `/result/logs/run_info.json` and `/result/logs/gpu_info.txt` recording runtime config, software versions, Excel engines, file load errors, and GPU/NCCL topology.

---

## 3. Models

| Name | Source (Pinned Revision) | Original Release | License | Parameters | Role |
|---|---|---|---|---|---|
| Qwen3-14B | https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18 | 2025-04-27 (HF repo creation) | Apache-2.0 | 14,768,307,200 | Query planner (typed JSON plans), bf16, auto TP |

- **Total inference parameters:** **14.77B (`≤ 15B`)**. No separate embedding, reranker, or classifier models are used.
- **Runtime fallback chain (`configs/runtime_config.yaml` + `predict.sh`):**
  1. `bf16` with automatic tensor parallelism (`src/datamate/gpu.py`: TP=2 on 2×RTX 5090, TP=4 on 4×L4);
  2. Dynamic `FP8` quantization of the **same** checkpoint via vLLM (zero additional parameters);
  3. Deterministic rule planner only (no LLM).
- Model file checksums are verified and recorded in `models/MANIFEST.json` by `tools/download_models.py`.

---

## 4. Data & Training Policy

- **Official inference submission (no fine-tuning):** The submitted inference pipeline uses the unmodified open-source `Qwen/Qwen3-14B` weights. No API-generated data was used.
- **Train-only derived resources (Rule 6 compliant):** Generated strictly from the provided training split (30 businesses, 3,000 questions); public and private test data are never used for training, few-shot mining, or lexicon extraction:
  - `src/datamate/resources/fewshot_pool.jsonl`: 2,692 execution-verified train plans (`training_code/data_generation/mine_fewshots.py`).
  - `src/datamate/resources/lexicon.txt` (536 terms) & `generic_words.txt` (319 terms): word lists for Vietnamese Telex repair and safety checks (`training_code/data_generation/build_lexicons.py`).
- **Optional / experimental QLoRA fine-tuning pipeline:** `training_code/` also includes an optional QLoRA SFT pipeline (`build_sft_dataset.py`, `train_qlora_l4x4.py`, `merge_lora.py`, `configs/training_l4x4.yaml`) for `4 × NVIDIA L4` experiments. See [`training_code/README.md`](training_code/README.md) for details.

---

## 5. Hardware, Environment & Directory Setup

### 5.1. Hardware & Software Requirements

| Mode | Hardware | OS / CUDA / Python | Notes |
|---|---|---|---|
| **Rule Planner only (CPU)** | Any multi-core CPU, ≥ 8 GB RAM | Linux / Windows / macOS, Python 3.12–3.13 | Runs full ingestion + rulebook execution without GPU |
| **Hybrid Inference (Docker — Official)** | **2 × NVIDIA RTX 5090** (64 GB VRAM total) or **4 × NVIDIA L4** (96 GB VRAM), ≥ 64 GB RAM, ~60 GB free disk | Linux `amd64`, NVIDIA Driver ≥ R570, CUDA ≥ 12.8, Docker + NVIDIA Container Toolkit | Base image `vllm/vllm-openai:v0.10.1.1` (Python 3.12, PyTorch 2.7.1+cu128, vLLM 0.10.1.1); auto TP=2 on 2×RTX 5090 or TP=4 on 4×L4 |
| **Hybrid Inference (Kaggle Offline)** | **4 × NVIDIA L4** (96 GB VRAM), Internet OFF | Kaggle Linux image, Python 3.13, `torch==2.11.0+cu130` | Uses offline wheelhouse (`vllm==0.26.0`, see `offline/README.md`) |
| **Optional QLoRA Fine-Tuning** | 4 × NVIDIA L4 (96 GB VRAM) | Linux, CUDA ≥ 12.1, Python 3.12 | Optional experiment only; not required for official inference |

**Pinned dependency files:**
- Inference (Docker / local CPU): [`requirements.txt`](requirements.txt) and [`offline/requirements-docker-py312.lock`](offline/requirements-docker-py312.lock)
- Kaggle offline wheelhouse: [`offline/requirements-kaggle-py313.lock`](offline/requirements-kaggle-py313.lock) and [`offline/torch-stack-py313.lock`](offline/torch-stack-py313.lock)
- Optional QLoRA training & dev tests: [`training_code/requirements.txt`](training_code/requirements.txt)

### 5.2. Where to Place Data and Model Weights

Competition data and large model weights are **not committed to Git**. Place them locally as follows before running preprocessing, training, or Docker builds:

```text
fithcmus_10_zalo_ai_challenge/
├── data/                                # Official competition splits (downloaded from ZAIC portal)
│   ├── train/                           #   data/<biz>/*, rulebook.md, calendar.csv, questions.jsonl, answers.jsonl
│   ├── public_test/                     #   data/<biz>/*, rulebook.md, calendar.csv, questions.jsonl
│   └── private_test/                    #   (mounted to /data inside Docker at scoring time)
└── models/
    ├── Qwen3-14B/                       # Downloaded via `python tools/download_models.py` (HF pinned revision)
    └── MANIFEST.json                    # Auto-generated SHA-256 manifest of model files
```

- **External checkpoint link:** [Qwen/Qwen3-14B @ `40c069824f4251a91eefaf281ebe4c544efd3e18`](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) (Apache-2.0, 14.77B parameters).
- Download automatically with checksum verification:
  ```bash
  pip install huggingface_hub
  python tools/download_models.py --only Qwen/Qwen3-14B --out models
  ```

---

## 6. Reproducing From Scratch (Step-by-Step)

### Step 1 — Environment Setup

```bash
# Local CPU / development environment (Python 3.12+)
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest==8.3.5                 # for running unit tests
```

For GPU inference without Docker, install vLLM matching your CUDA/Python version (or use the offline wheelhouses documented in [`offline/README.md`](offline/README.md)).

### Step 2 — Preprocessing (Build Train-Only Resources)

Regenerates the Vietnamese Telex lexicon, generic-word safety list, execution-verified few-shot pool (`src/datamate/resources/`), and `training_code/data_manifest.json` strictly from `data/train`:

```bash
PYTHONPATH=src python training_code/data_generation/build_lexicons.py --data data/train
PYTHONPATH=src python training_code/data_generation/mine_fewshots.py --data data/train --cache .cache
python tools/make_manifest.py
```

*(Alternatively, `bash tools/prepare_build.sh` runs Step 2, copies `data/train` into `training_code/data/train`, and downloads `models/Qwen3-14B` in one script before building the Docker image.)*

### Step 3 — Training (Optional / Experimental Only)

The official competition submission uses the **unmodified base `Qwen/Qwen3-14B`** checkpoint without fine-tuning. To run the optional QLoRA SFT experiment on `4 × NVIDIA L4`:

```bash
pip install -r training_code/requirements.txt
python training_code/build_sft_dataset.py
python training_code/train_qlora_l4x4.py --config configs/training_l4x4.yaml
python training_code/merge_lora.py \
  --base Qwen/Qwen3-14B \
  --lora ./output/qwen3_14b_lora \
  --out ./models/Qwen3-14B-DataMate \
  --dtype bfloat16
```

See [`training_code/README.md`](training_code/README.md) for full training options and details.

### Step 4 — Inference & Evaluation

**A. Local CPU (Rule Planner) & Evaluation:**

```bash
# Run rule planner locally on train or public_test
PYTHONPATH=src python -m datamate.run \
  --data data/train --out runs/train_rules --planner rules --cache .cache

# Score predictions with official Penalized Accuracy (PA) + breakdowns
python eval/evaluate.py runs/train_rules/submission.jsonl \
  --data data/train --log runs/train_rules/logs/questions.jsonl

# Validate submission & per-question log schema
python tools/validate_submission.py data/train/questions.jsonl runs/train_rules

# Leave-one-business-type-out calibration analysis (optional gate table)
python eval/calibrate.py runs/train_hybrid/logs/questions.jsonl --data data/train --lot

# Run unit, regression, consistency, sanity, and synthetic-business tests
PYTHONPATH=src python -m pytest -q tests/
```

**B. Local GPU (Hybrid Rules + Qwen3-14B):**

```bash
# Set llm.path in configs/runtime_config.yaml to ./models/Qwen3-14B (or /code/models/Qwen3-14B inside Docker)
PYTHONPATH=src python -m datamate.run \
  --data data/public_test \
  --out runs/public_hybrid \
  --config configs/model_config.yaml,configs/runtime_config.yaml,configs/inference_config.yaml
```

**C. Official Offline Docker Submission (`predict.sh`):**

```bash
# 1. Prepare train resources, model weights, and checksum manifests (with internet)
bash tools/prepare_build.sh

# 2. Build the linux/amd64 image (recommended base: vllm/vllm-openai:v0.10.1.1)
docker build --platform linux/amd64 -t zaic2026_datamate_fithcmus_10:final .

# 3. Run offline acceptance check (2 GPUs, --network none, /data read-only)
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g \
  --entrypoint bash \
  -v /path/to/split:/data:ro \
  -v /path/to/result:/result \
  zaic2026_datamate_fithcmus_10:final /code/predict.sh
```

`predict.sh` takes **no arguments**, records GPU/NCCL topology (setting `NCCL_P2P_DISABLE=1` automatically if peer-to-peer read access is unavailable), iterates through the fallback profiles (`0 → 1 → 2`), fsyncs every answer immediately, enforces a 5.5 h deadline guard, and guarantees a complete `/result/submission.jsonl`. End-to-end Docker build, two-run reproducibility check (`|ΔPA| ≤ 0.03`), validation, and `.tar.gz` + `.md5` export are automated in `tools/docker_validate.sh`.

**D. Offline Kaggle Notebook (`4 × L4`, Internet OFF):**

- Package code via `python tools/make_kaggle_zip.py` (or `tools/make_kaggle_zip.sh` / `tools/make_kaggle_zip.ps1`) and run [`zalo-ai-challenge.ipynb`](zalo-ai-challenge.ipynb) with the offline wheelhouse described in [`offline/README.md`](offline/README.md).

---

## 7. Folder Layout

| Path | Description |
|---|---|
| `predict.sh` | Official container entry point (`/data` → `/result/submission.jsonl` & `/result/logs/`) |
| `Dockerfile` | Production offline Docker image based on `vllm/vllm-openai:v0.10.1.1` |
| `requirements.txt` | Inference runtime Python dependencies added on top of the base image |
| `zalo-ai-challenge.ipynb` | Self-contained offline Kaggle inference/benchmark notebook (`4 × NVIDIA L4`) |
| `src/datamate/` | Core inference package: ingestion, canonical layer, NLU, rule/LLM planners, execution library, fusion, sanity guard; `resources/` holds `fewshot_pool.jsonl`, `lexicon.txt`, `generic_words.txt` |
| `configs/` | Fixed inference/runtime configs (`model_config.yaml`, `runtime_config.yaml`, `inference_config.yaml`) and optional QLoRA config (`training_l4x4.yaml`) |
| `eval/` | Offline evaluation & auditing scripts: `evaluate.py`, `replay_llm.py`, `calibrate.py`, `refuse.py`, `cpu_audit.py`, `build_audit_report.py`, `metamorphic_lib.py`, `perturb.py`, `roundtrip.py`, `intents.py`, `offline_pipeline.sh` |
| `tools/` | Build & ops utilities: `prepare_build.sh`, `download_models.py`, `make_manifest.py`, `docker_validate.sh`, `validate_submission.py`, `repro_check.py`, `bench_vllm.py`, `gpu_check.sh`, `nccl_smoke.py`, `build_wheelhouse.sh`, `make_kaggle_zip.*` |
| `offline/` | Offline wheelhouse documentation (`offline/README.md`) and pinned lock files for Docker (py3.12) and Kaggle (py3.13) |
| `training_code/` | Train-only resource generators (`data_generation/build_lexicons.py`, `mine_fewshots.py`), optional QLoRA scripts (`build_sft_dataset.py`, `train_qlora_l4x4.py`, `merge_lora.py`), `requirements.txt`, and `training_code/README.md` |
| `tests/` | Unit, regression, consistency, sanity, fusion, codegen, and synthetic-business test suites |
| `models/` *(build-time)* | Local `Qwen3-14B` weights & `MANIFEST.json` populated by `tools/download_models.py` (not committed to git) |
| `training_code/data/` *(build-time)* | Unmodified copy of the official train split & `training_code/data_manifest.json`, populated by `tools/prepare_build.sh` (not committed to git) |

### Module Map (`src/datamate/`)

The core package uses Python's standard flat `src`-layout (`PYTHONPATH=src`, `python -m datamate.run`), organized conceptually into 5 layers:

| Layer | Modules | Responsibility |
|---|---|---|
| **1. Data Ingestion & Canonicalization** | `loader.py`, `parse.py`, `schema.py`, `canon.py`, `canon_ext.py`, `canon_readme.py`, `lots.py` | CSV/XLSX/SQLite loading, Vietnamese cell parsing, table role inference, rulebook §8 & shop `README.md` canonicalization, lot/expiry tracking |
| **2. Vietnamese NLU & Grounding** | `text.py`, `nlu.py`, `period.py`, `entities.py`, `resources/` | Telex & diacritic repair, slang/dialect normalization, solar–lunar period extraction, catalogue entity linking |
| **3. Dual Planners & LLM Runtime** | `planner_rules.py`, `planner_ext.py`, `domain.py`, `planner_llm.py`, `rewrite.py`, `codegen.py`, `llm.py`, `gpu.py` | Rule planner (`A0`), industry-specific ledgers, guided JSON LLM planner, rewrite/verification passes, optional codegen, vLLM & auto-TP backend |
| **4. Deterministic Execution** | `execute.py`, `library.py`, `library_ext.py` | Rulebook metric execution over canonical tables with exact arithmetic, half-up rounding, and deterministic tie-breaking |
| **5. Orchestration, Guards & Scoring** | `run.py`, `consistency.py`, `sanity.py`, `scoring.py` | End-to-end runner, answer fusion & execution voting, question–plan consistency checks, post-execution sanity guard, PA scoring |

---

## 8. Measured Results & Competition Outcomes

### 8.1. Training Benchmark & Ablations (3,000 Questions, 30 Shops)

> **Note:** Rule-planner metrics on Train are **in-sample** (rules were iteratively refined while diagnosing training errors). LLM few-shot retrieval strictly excludes the target shop (`exclude_same_biz=true`).

| Setting | PA | Correct / Wrong / Abstain | Rates (C / W / A) | Notes |
|---|---|---|---|---|
| Initial rule baseline (v1) | 0.363 | 1,915 / 827 / 258 | 63.83% / 27.57% / 8.60% | Before intent guards & subtotal row filtering |
| Intermediate rules (10 Nov) | 0.923 | 2,779 / 10 / 211 | 92.63% / 0.33% / 7.03% | Historical pre-domain-ledger checkpoint |
| Hybrid, non-schema-ordered few-shots | 0.932 | 2,854 / 59 / 87 | 95.13% / 1.97% / 2.90% | Prior to XGrammar property-order fix |
| Hybrid, schema key order fixed + replay guards | 0.953 | 2,873 / 15 / 112 | 95.77% / 0.50% / 3.73% | Offline replay (`eval/replay_llm.py`) |
| **Final Rules only (CPU)** | **0.972** | 2,919 / 3 / 78 | 97.30% / 0.10% / 2.60% | Frozen final code |
| **Final LLM only (`Qwen3-14B`, `4 × L4`)** | **0.935** | 2,825 / 20 / 155 | 94.17% / 0.67% / 5.17% | Cross-business BM25 few-shots (`exclude_same_biz=true`) |
| **Final Hybrid (Rules + LLM + Verify + Sanity)** | **0.988** | **2,966 / 2 / 32** | **98.87% / 0.07% / 1.07%** | 98.9% coverage, 99.93% precision on answered queries |

- **Robustness & Determinism:** `0` errors across ~14,600 label-preserving Vietnamese perturbations (8 families), `0` query-partitioning invariant violations across all 44 Train + Public shops, and `0` answer flips on re-runs.

### 8.2. Official Leaderboard Results (`Team FITHCMUS-10`)

| Split | Questions (Shops) | Official PA | Outcome / Notes |
|---|---|---|---|
| **Public Test** | 1,000 (14) | **0.930** | **Rank #159** (submitted `16/11/2026 14:19`; progressed from `0.390` → `0.913` → `0.930`; 998 answered, 2 abstained) |
| **Private Test 1** | 500 (14) | **-0.08200** | Domain shift to unseen non-retail verticals (grade books, pawn shops, bank statements), private rulebook drift, and container `pandas` version mismatch |
| **Private Test 2 (`private_test_v2`)** | 500 (17) | **0.00000** | Uncaught `KeyError: 'date'` in `library.py::Engine.__init__()` / `run.py::execute_plan()` on unseen tables lacking a `date` column triggered `main()`'s fail-safe `abstain` loop |
