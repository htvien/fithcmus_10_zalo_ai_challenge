"""Bước 2b — verified.jsonl -> sft.jsonl (messages). Prompt dựng bằng ĐÚNG hàm lúc suy luận (không lệch phân phối).
Few-shot ngẫu nhiên 0..2 ví dụ để model vừa học API `dm` vừa biết dùng ví dụ. Chia train/val THEO DOANH NGHIỆP."""
from __future__ import annotations

import argparse
import json
import random
from datetime import date
from pathlib import Path

from datamate.qa.prompts import build_codegen_messages
from datamate.qa.retrieval import FewShotIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", nargs="+", required=True)
    ap.add_argument("--cards", nargs="+", required=True)
    ap.add_argument("--fewshot", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-biz", nargs="*", default=[])
    ap.add_argument("--max-shots", type=int, default=2)
    ap.add_argument("--per-question", type=int, default=2)
    a = ap.parse_args()
    cards = {}
    for p in a.cards:
        cards.update(json.loads(Path(p).read_text(encoding="utf8")))
    idx = FewShotIndex.from_jsonl(a.fewshot) if a.fewshot else None
    rng = random.Random(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ftr, fva = open(out / "sft_train.jsonl", "w", encoding="utf8"), open(out / "sft_val.jsonl", "w", encoding="utf8")
    cnt, per = [0, 0], {}
    for p in a.verified:
        for l in open(p, encoding="utf8"):
            r = json.loads(l)
            if r["business_id"] not in cards or per.get(r["id"], 0) >= a.per_question:
                continue
            per[r["id"]] = per.get(r["id"], 0) + 1
            k = rng.randint(0, a.max_shots) if idx else 0
            shots = [s for s in idx.search(r["question"], k + 2, exclude_business=r["business_id"]) if s["code"] != r["code"]][:k] if idx else []
            msgs = build_codegen_messages(r["question"], date.fromisoformat(r["as_of"]), cards[r["business_id"]], r["rule_rows"], shots, r["hints"])
            msgs.append({"role": "assistant", "content": f"```python\n{r['code'].strip()}\n```"})
            isval = r["business_id"] in a.val_biz
            (fva if isval else ftr).write(json.dumps({"messages": msgs, "id": r["id"], "business_id": r["business_id"]}, ensure_ascii=False) + "\n")
            cnt[int(isval)] += 1
    print(f"train {cnt[0]} | val {cnt[1]} -> {out}")


if __name__ == "__main__":
    main()
