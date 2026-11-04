# DataMate — Zalo AI Challenge 2026 (agent hỏi-đáp tiếng Việt trên dữ liệu bảng)

Agent nhận *(gói dữ liệu doanh nghiệp, câu hỏi, as-of date)* → trả `number | percent | string | date | boolean | list | table | unanswerable | abstain`.
Chấm điểm **+1 đúng / −1 sai / 0 bỏ** ⇒ hệ thống được thiết kế quanh nguyên tắc **"chỉ nói khi chắc"** (đáp khi P(đúng) > 0.5, thực tế ngưỡng ≈ 0.6).

## Kiến trúc

```
questions.jsonl ─┐
data/<biz>/      ├─► ingest (đọc xlsx/csv/sqlite, dò header, bỏ dòng tổng, gộp sheet) ─► Canon (bảng `lines`/`orders` chuẩn + caps)
README.md        │        schema/ (tagger cột, status 4 giá trị, quy đổi đơn vị, thẻ schema ≤1.5k token)
rulebook.md      │
calendar.csv  ───┘
                          ┌─ (A) NLU luật  ──► QueryPlan ─┐
 câu hỏi + as_of ─────────┼─ (B) NLU LLM (JSON-guided) ──►├─► executor tất định theo rulebook ─► ứng viên "rule"/"plan"
                          └─ (C) Code-gen: LLM viết pandas trên `dm` (N mẫu + 1 vòng sửa lỗi) ─► sandbox ─► ứng viên "code"
                                                                                  │
            bỏ phiếu (đồng thuận có trọng số) ─► đặc trưng ─► Calibrator (logistic) ─► đáp án | unanswerable | abstain
```
* **timeparse.py** giải thời gian TẤT ĐỊNH (tuần T2–CN, "tháng này" cùng-số-ngày, Tết 23 Chạp–mùng 10, N ngày gần nhất…) rồi đưa vào prompt ⇒ LLM không tự tính lịch.
* **`dm` (qa/dm_env.py)**: API nhỏ, đúng rulebook (đơn hợp lệ, kỳ, tìm tên, xếp hạng tie-break theo mã, builder đáp án). LLM chỉ viết 5–25 dòng.
* **confidence.py**: đồng thuận giữa nguồn (luật/plan/N mẫu code), tỉ lệ chạy được, khớp type, cờ đáng ngờ → P(đúng). Ngưỡng riêng cho `unanswerable` (hiếm ~2%, cần đồng thuận cao).
* **Học**: RFT (tự sinh code, chạy, so đáp án train, giữ chương trình đúng) → SFT QLoRA → hiệu chỉnh confidence trên doanh nghiệp giữ-out → few-shot truy hồi TF-IDF (không dùng model nhúng).

## Cấu trúc repo
| Thư mục | Nội dung |
|---|---|
| `datamate/ingest, schema, engine, timeparse.py, scoring.py, answer.py` | lõi dữ liệu + metric + chấm điểm cục bộ (đã có sẵn từ trước) |
| `datamate/qa/` | `rule_nlu`, **`nlu_llm`**, **`codegen`**, **`prompts`**, **`dm_env`**, **`confidence`**, `sandbox`, `retrieval` |
| `datamate/pipeline.py`, `cli.py`, `config.py` | điều phối, CLI (`predict/eval/check/schema/params`), cấu hình YAML |
| `training/` | `rft_sample`, `build_fewshot`, `build_sft`, `sft_lora`, `merge_lora`, `calibrate` |
| `notebooks/` | 1 Colab (dev/suy luận) + 3 Kaggle (RFT, SFT, calibrate/export) — sinh bởi `scripts/make_notebooks.py` |
| `docker/`, `predict.sh` | Dockerfile, `predict.sh`, hướng dẫn build/test |
| `AGENT_PROMPTS.md` | prompt giao việc cho coding-agent để hoàn thiện/nâng cấp từng phần |
| `KNOWN_FAILURES.md` | lỗi đã biết, số đo hiện có, hướng sửa |
| `tests/` | 16 test (mock LLM, sandbox, confidence, chuỗi huấn luyện) — `python -m pytest -q` |

## Chạy nhanh
```bash
pip install -r requirements.txt
export DM_DATA=/path/to/dir_containing_train_and_public_test
python -m pytest -q                                                     # kiểm tra môi trường
python -m datamate predict --split $DM_DATA/train --out out/rules --config configs/rules_only.yaml --biz biz_101 --eval   # chỉ-luật, CPU
python -m datamate predict --split $DM_DATA/public_test --out out/pub --config configs/colab_t4.yaml                      # có LLM
python -m datamate check --pred out/pub/submission.jsonl --split $DM_DATA/public_test
```

## Chọn nền tảng: **Kaggle để huấn luyện, Colab để dev**
| | Colab (free) | Kaggle |
|---|---|---|
| GPU | 1×T4, phiên ngắt bất định | **2×T4 hoặc P100**, 30 GPU-giờ/tuần, phiên ≤ 12h, lưu output |
| Phù hợp | vòng lặp dev ngắn, sinh submission nhỏ, debug prompt | RFT nhiều giờ, QLoRA, calibrate (cần chạy lâu, ổn định) |
Quy trình: `01` (Colab, ngày thường) → `02` RFT → `03` SFT → `04` merge+calibrate+export (Kaggle) → build Docker ở máy có 2×5090/CUDA 12.8.
Lưu ý T4/P100 **không có bf16** (dùng fp16) và có thể không chạy vLLM mới nhất → `colab_t4_hf.yaml` là đường dự phòng.

## Khai báo mô hình (Rule 2 — bắt buộc ghi trong README)
| Vai trò | Model | Tham số | Ghi chú |
|---|---|---|---|
| LLM duy nhất (NLU + code-gen) | **Qwen/Qwen3-8B** (mặc định) + LoRA SFT đã **merge** | **≈ 8.2B** | Apache-2.0, công bố 04/2025 (trước 01/10/2026) |
| (tuỳ chọn thay thế) | Qwen/Qwen3-14B + LoRA merge | ≈ 14.8B | sát trần 15B — chỉ dùng nếu đủ thời gian 6h |
| Truy hồi few-shot/rulebook | TF-IDF (scikit-learn) | 0 (không phải neural) | không cần model nhúng/reranker |

**Tổng tham số lúc suy luận: ≈ 8.2B ≤ 15B** (kiểm bằng `python -m datamate params models/datamate-sft`). Không gọi API ngoài, không tải gì lúc chạy (`HF_HUB_OFFLINE=1`, `--network none`).
> Nếu đổi model: phải công bố trọng số **trước 01/10/2026**, giấy phép cho phép, tổng ≤ 15B (MoE tính đủ). Cập nhật bảng trên.

## Tuân thủ luật
* Không hard-code đáp án/ID doanh nghiệp: logic chỉ dựa vào schema/README/rulebook của split (rulebook đọc lại theo từng split).
* Không dùng public/private test để huấn luyện hay few-shot; dev-biz giữ-out khỏi SFT/few-shot/calibration-fit-leak (xem notebook 02–04).
* Log từng câu: `/result/logs/questions.jsonl` (id, đáp án, thời gian, ứng viên, code sinh ra, đặc trưng confidence).
* Thời gian: `time_budget_s=19800` (5h30) — hết giờ thì các câu còn lại ghi `abstain`; submission ghi tăng dần theo từng lô.
* Tái lập (|ΔPA| ≤ 0.03): seed cố định, mẫu đầu T=0, bỏ phiếu đa số; mẫu T>0 dùng seed cố định.
