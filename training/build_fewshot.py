"""Bước 2a — Dựng thư viện few-shot (câu hỏi -> code đã xác minh) cho truy hồi TF-IDF lúc suy luận.
Chọn tối đa --per-template ví dụ cho mỗi 'khuôn' câu hỏi (che số/ngày) và ưu tiên đa dạng doanh nghiệp, code ngắn."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from datamate.qa.retrieval import mask_question


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", nargs="+", required=True)
    ap.add_argument("--out", default="artifacts/fewshot.jsonl")
    ap.add_argument("--per-template", type=int, default=6)
    ap.add_argument("--exclude-biz", nargs="*", default=[])
    a = ap.parse_args()
    groups = defaultdict(list)
    for p in a.verified:
        for l in open(p, encoding="utf8"):
            r = json.loads(l)
            if r["business_id"] in a.exclude_biz or len(r["code"]) > 1200:
                continue
            groups[mask_question(r["question"])].append(r)
    out = []
    for k, rs in groups.items():
        rs.sort(key=lambda r: len(r["code"]))
        seen_b, pick = set(), []
        for r in rs:                       # đa dạng doanh nghiệp trước
            if r["business_id"] not in seen_b:
                seen_b.add(r["business_id"]); pick.append(r)
        out += pick[:a.per_template]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf8") as f:
        for r in out:
            f.write(json.dumps({k: r[k] for k in ("question", "code", "business_id", "type")}, ensure_ascii=False) + "\n")
    print(f"{len(out)} ví dụ từ {len(groups)} khuôn câu hỏi -> {a.out}")


if __name__ == "__main__":
    main()
