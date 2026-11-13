"""training_code/build_sft_dataset.py
Tạo tập dữ liệu SFT (Instruction Tuning) từ fewshot_pool.jsonl và tập train
chuẩn bị cho quá trình huấn luyện LoRA trên GPU 4 x L4.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from datamate.planner_llm import SYSTEM, order_plan


def build_sft_records(fewshot_path: Path, out_path: Path, max_samples: int | None = None) -> int:
    print(f"--> Đang đọc dữ liệu từ: {fewshot_path}")
    count = 0
    records = []

    with open(fewshot_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            question = item.get("question", "")
            as_of = item.get("as_of_date", "")
            plan = item.get("plan", {})

            if not question or not plan:
                continue

            target_json = json.dumps(order_plan(plan), ensure_ascii=False)

            user_content = f"Hôm nay: {as_of}\nCâu hỏi: {question}"
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": target_json}
            ]

            records.append({
                "id": item.get("id", f"sample_{count}"),
                "business_id": item.get("business_id", ""),
                "messages": messages
            })
            count += 1
            if max_samples and count >= max_samples:
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"--> Đã tạo thành công {len(records)} mẫu huấn luyện tại: {out_path}")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Tạo SFT Dataset cho DataMate Planner")
    parser.add_argument("--input", default=str(ROOT / "src/datamate/resources/fewshot_pool.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "training_code/data_generation/sft_dataset.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    build_sft_records(Path(args.input), Path(args.output), args.limit)


if __name__ == "__main__":
    main()
