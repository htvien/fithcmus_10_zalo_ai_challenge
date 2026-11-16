# DataMate: Zalo AI Challenge 2026 solution

The solution answers Vietnamese questions over a shop's CSV / Excel / SQLite files with a **canonical semantic layer + typed query plans + a deterministic rulebook library**. A small LLM only chooses *what* to compute. Every number is computed by code and logged.

```
/data (read-only) ─► loader ─► canonical layer ─► planner(s) ─► executor + rulebook library ─► fusion ─► /result
                    (csv/xlsx/   (orders, lines,    rules (A0)    (exact arithmetic,          (agree /
                     sqlite)      products, debt,   + LLM plan     rounding, ties,             precision
                                  stock, …)          (JSON)         unanswerable gates)         order)
```

## 1. Approach

1. **Reading data** (`src/datamate/loader.py`, `canon.py`, `canon_ext.py`)
   - Every file and sheet is read with its header row detected below title rows. Interleaved subtotal rows ("Tổng ngày…", "Cộng") are dropped.
   - Each table gets a **role** (sales lines, orders, payments, products, customers, conversions, purchases, stock, price history, lots, …). Roles come from identifier value patterns (`ORD…`, `PAY…`, `PN…`, `KH…`, `SP…`) and role-specific header synonyms.
   - **Reading rules** from rulebook §8 are applied once, in code:
     - fill-down of blank order-level cells within an order;
     - identical lines of the same order count once;
     - 4 canonical statuses;
     - walk-in customers;
     - a year missing from a date is taken from the sheet;
     - unit conversions from tables or the README.
   - Cells are parsed individually: `84,000`, `105.000đ`, `1386k`, `3,1tr`, `1tr440`, Excel serials (also as text), `1 thg 3 2025`, `d/m` plus the sheet year.
2. **Planning**
   - **A0, the rule planner** (`planner_rules.py`, `planner_ext.py`): accent and Telex repair, slang and dialect, symbolic periods, and catalogue entity linking. It emits a typed plan, or nothing when unsure.
   - **The LLM planner** (`planner_llm.py`, `llm.py`): Qwen3-14B on vLLM emits the *same* plan format as JSON, under a JSON schema, with greedy decoding.
     - Entity mentions in the plan are text and are resolved deterministically.
     - Few-shot examples come from 2,692 **execution-verified** train plans retrieved by BM25. Examples from the business being answered are never used.
     - The prompt also carries the relevant rows of the split's rulebook, the deterministically extracted periods, and the 8 catalogue names nearest to the question.
   - **Pass 2:** Qwen3 *thinking* mode, only for questions still without an answer.
   - LLM plans are post-processed deterministically: periods are repaired from the question text, and concept guards veto plans that contradict the question's vocabulary (ID-17). Few-shot examples are written in the schema's key order, because guided decoding only accepts that order.
   - **Pass 3 (off by default):** guarded **code generation** (`codegen.py`). It gave no accepted answer on train.
3. **Executing** (`execute.py`, `library.py`, `library_ext.py`)
   - The plan is run by the rulebook library: revenue variants, orders, cancellations, AOV, growth, share, rankings (ties broken by code), peaks, shifts, debt as of a date, purchases, stock, selling price, price-increase effect and unsold items.
   - Rounding is half-up. Output formats follow rulebook §9.
4. **Choosing the answer** (`run.py::fuse`)
   - If the rule and LLM answers agree, that answer is given.
   - Otherwise the precision-ordered policy in `configs/inference_config.yaml` applies.
   - **Unanswerable** is emitted only when:
     - the period is fully outside the data range;
     - the question is subjective or needs external knowledge; or
     - the needed concept does not appear in any raw column or the README.
   - Execution errors and unmapped concepts lead to **abstain**, never to "unanswerable".
5. **Logs** (`/result/logs/questions.jsonl`, one JSON record per question)
   - `id`, `answer`, `elapsed_ms`, `thinking`.
     - `thinking` is the model reasoning exactly as generated; it is `null` in the default non-thinking mode, or when no model was called.
   - `code`: the library entry point that ran.
   - `inputs`: the data directory, `as_of_date` and the executed plan.
   - `output`: an execution trace listing each library function with its inputs and output.
   - Also logged: both candidate plans and answers, the fusion decision, and the raw LLM output.
   - `run_info.json` and `gpu_info.txt` record the run configuration and the hardware.

## 2. Models

| Name | Source (fixed revision) | Original release | Licence | Parameters | Use |
|---|---|---|---|---|---|
| Qwen3-14B | https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18 | 2025-04-27 (HF repo creation) | Apache-2.0 | 14,768,307,200 | query planner (JSON plans), bf16, tensor parallel 2 |

- **Total inference parameters: 14.77 B (≤ 15 B).** No embedding, reranker or classifier models are used.
- **Runtime fallback:** the *same* checkpoint, quantised to FP8 on the fly by vLLM on one GPU. If that also fails, the rule planner runs alone with no model.
- File checksums are in `models/MANIFEST.json`, written by `tools/download_models.py`.

## 3. Data

- **Sources:** the provided train split (3,000 questions, 30 businesses), copied unmodified to `training_code/data/train`.
- **Public and private test data are never used** for training, few-shot pools or rule mining (Rule 6). The public test was only run to check for crashes and coverage; it has no labels.
- **Generated data (from train only):**
  - `src/datamate/resources/fewshot_pool.jsonl`: 2,692 plans whose executed answers match the train answers.
  - `lexicon.txt` and `generic_words.txt`: word lists for Telex repair and the safety check.
  - Generators are in `training_code/data_generation/`; checksums are in `training_code/data_manifest.json`.
- **No model training or fine-tuning was performed.** No API-generated data was used.

## 4. Running

```bash
bash /code/predict.sh        # no arguments; reads /data, writes /result/submission.jsonl and /result/logs/
```

`predict.sh` does the following:

1. Records GPU and topology information.
2. Sets `NCCL_P2P_DISABLE=1` only if some GPU pair reports no peer-to-peer access.
3. Runs `python -m datamate.run` with fixed configs (`configs/*.yaml`), trying profiles in order:
   1. bf16, tensor parallel chosen automatically for the visible GPUs (`src/datamate/gpu.py`; the largest valid TP: TP=2 on 2×RTX 5090, TP=4 on 4×L4);
   2. FP8 using the same weights;
   3. rules only.
4. Always leaves a submission file covering every question.

Each answer is written and fsync'ed immediately. A 5.5 h guard writes abstains for anything left.

**Development and evaluation:**

```bash
PYTHONPATH=src python -m datamate.run --data data/train --out runs/train --planner rules --cache .cache
python eval/evaluate.py runs/train/submission.jsonl --log runs/train/logs/questions.jsonl   # official PA + breakdowns
python -m pytest -q tests/                                                                   # unit, property, metamorphic
```

**Offline installation** (no internet, e.g. Kaggle competition notebooks): see `offline/README.md`. It covers the wheel bundles, the lock files and the exact `pip install --no-index` commands.

## 5. Folder layout

| Path | Content |
|---|---|
| `/code/predict.sh` | entry point |
| `/code/src/datamate/` | inference code; `resources/` holds the few-shot pool and word lists |
| `/code/configs/` | `model_config.yaml`, `runtime_config.yaml`, `inference_config.yaml` (all defaults fixed) |
| `/code/models/` | Qwen3-14B weights, tokenizer, config; `MANIFEST.json` |
| `/code/training_code/` | data-generation code, train data, logs, `data_manifest.json`, README |
| `/code/tools/` | model download, build preparation, GPU / NCCL checks, vLLM benchmark, validation, reproducibility check |
| `/code/tests/` | unit, property, metamorphic and synthetic-business tests |

## 6. Measured results (as of 2026-11-10)

| Setting | PA | Correct / wrong / abstain | Note |
|---|---|---|---|
| Train, rule planner only (CPU) | **0.923** | 2779 / 10 / 211 | **In-sample**: rules were developed on train, so this overstates generalisation. Identical in Python 3.13 / pandas 3.1 without calamine |
| Public, rule planner only (CPU) | not scorable locally | 70% answered | coverage drop shows the business-type shift |
| Train, hybrid, Qwen3-14B (4×L4, Kaggle run) | 0.932 | 2854 / 59 / 87 | few-shots never from the same business (EXP-KAGGLE-03) |
| Train, hybrid, same recorded LLM texts + new post-processing (ID-17) | **0.953** | 2873 / 15 / 112 | `eval/replay_llm.py`; guards are in-sample. The schema-order fix needs a GPU rerun |
| Public, hybrid (replayed) | not scorable locally | 85% answered | `submissions/public_hybrid_replay_20261110.jsonl` |
| 2×RTX 5090 timing / determinism | not yet measured | — | `tools/docker_validate.sh`, `tools/bench_vllm.py` |

## 7. Upgrade ID-28: answer guard and calibration (added after the numbers in §6)

The §6 table is historical (earlier code state). Changes since then:

- `src/datamate/sanity.py`, called from `run.py::solve_business` after fusion and voting. An answer that cannot be right
  (negative / fractional count, share above 100 %, cancel rate outside 0-100, NaN, impossible date, empty or ragged
  table, series length different from its periods, more items than `k`) becomes an abstain, decision label `<decision>+guard`,
  reasons in `logs/questions.jsonl` under `sanity`. Switch: `fusion.sanity` (default `true`).
- `fusion.gate_table`: path to a JSON `{"abstain": [["rules_only", "value"], ...]}`. Every answer whose decision (label before
  `+`) and plan op match a pair is turned into an abstain. Default `null` (nothing gated). The gate can only remove answers.
- `eval/calibrate.py`: per (decision, op) right / wrong / precision from a scored run, a gate table for the pairs below
  break-even (0.5 + margin, at least `--min-n` answers), and `--lot` = leave-one-**type**-out estimate of the gate's value
  (gate chosen on the other business types, applied to the held-out one). Break-even is 50 %: an answered question below it
  costs points.
- `tests/test_sanity.py`: unit tests, calibrate end to end, and a real `run.main` run with and without a gate table.

Recommended loop: run train with the rule planner and with the hybrid planner, run `eval/calibrate.py ... --types types.json --lot`,
look at the leave-one-type-out line, and only then set `fusion.gate_table`.
