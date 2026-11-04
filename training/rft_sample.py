"""Bước 1 — Rejection-sampling Fine-Tuning (RFT / STaR): lấy mẫu code từ model, CHẠY, so với đáp án train, giữ chương trình đúng.

Đây là cách duy nhất có "nhãn code" vì train chỉ có đáp án cuối. Đầu ra (thư mục --out):
  verified.jsonl   {id, business_id, question, as_of, rule_rows, hints, code, type}   (<=2 chương trình khác nhau / câu)
  cards.json       {business_id: schema_card}            (để build_sft dựng lại prompt, không phải lưu prompt dài)
  rft_stats.jsonl  {id, business_id, n_code, n_pass, gold_type}   (tỉ lệ pass theo câu = độ khó)
Chạy lặp: vòng 1 dùng model gốc; vòng 2 dùng model đã SFT + --fewshot từ vòng 1, chỉ cần --only-failed.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from datamate.config import PipelineConfig
from datamate.pipeline import Pipeline, read_questions
from datamate.qa.prompts import time_hints
from datamate.qa.retrieval import RulebookIndex
from datamate.schema.card import schema_card
from datamate.scoring import is_correct
from datamate.timeparse import Calendar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="thư mục train/ (có data/, questions.jsonl, answers.jsonl, calendar.csv, rulebook.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--dev-biz", nargs="*", default=[], help="doanh nghiệp giữ-out (KHÔNG dùng để huấn luyện/few-shot)")
    ap.add_argument("--biz", nargs="*", default=None)
    ap.add_argument("--only-failed-from", default=None, help="rft_stats.jsonl của vòng trước: chỉ chạy câu chưa có chương trình đúng")
    ap.add_argument("--fewshot", default=None)
    ap.add_argument("--max-per-biz", type=int, default=None)
    ap.add_argument("--keep", type=int, default=2)
    a = ap.parse_args()

    cfg = PipelineConfig.load(a.config, n_samples=a.n, temperature=a.temp)
    cfg.use_rules = False        # RFT chỉ cần ứng viên code-gen
    cfg.use_plan = False
    cfg.max_repair = 1
    if a.model:
        cfg.llm = {**cfg.llm, "backend": cfg.llm.get("backend", "vllm"), "model": a.model}
    if a.lora:
        cfg.llm = {**cfg.llm, "enable_lora": True, "lora_path": a.lora}
    if a.fewshot:
        cfg.fewshot = a.fewshot
    pl = Pipeline(cfg)
    tr = Path(a.train)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cal = Calendar.from_csv(tr / "calendar.csv")
    rb_md = (tr / "rulebook.md").read_text(encoding="utf8")
    rb = RulebookIndex(rb_md)
    refs = {json.loads(l)["id"]: json.loads(l) for l in (tr / "answers.jsonl").read_text(encoding="utf8").splitlines() if l.strip()}
    done_ok = set()
    if a.only_failed_from and Path(a.only_failed_from).exists():
        done_ok = {json.loads(l)["id"] for l in open(a.only_failed_from) if json.loads(l)["n_pass"] > 0}
    if (out / "rft_stats.jsonl").exists():          # resume: bỏ câu đã xử lý trong phiên trước (Kaggle ngắt giữa chừng)
        done_ok |= {json.loads(l)["id"] for l in open(out / "rft_stats.jsonl", encoding="utf8") if l.strip()}
    qs = [q for q in read_questions(tr / "questions.jsonl") if q.business_id not in set(a.dev_biz) and q.id in refs and q.id not in done_ok]
    if a.biz:
        qs = [q for q in qs if q.business_id in set(a.biz)]
    by = defaultdict(list)
    for q in qs:
        by[q.business_id].append(q)
    cards, rng = {}, random.Random(0)
    vf, sf = open(out / "verified.jsonl", "a", encoding="utf8"), open(out / "rft_stats.jsonl", "a", encoding="utf8")
    for bid, items in sorted(by.items()):
        if a.max_per_biz:
            rng.shuffle(items); items = items[:a.max_per_biz]
        canon = Pipeline.load_canon(tr / "data", bid)
        cards[bid] = schema_card(canon)
        for i in range(0, len(items), cfg.chunk):
            chunk = items[i:i + cfg.chunk]
            res = pl.candidates(canon, cal, rb_md, chunk)
            for it in chunk:
                ref = refs[it.id]
                codes = [c for c in res[it.id]["cands"] if c.source in ("code", "repair") and c.code]
                good, seen = [], set()
                for c in codes:
                    if c.answer is None:
                        continue
                    ok = is_correct(c.answer.to_row(it.id), ref)
                    if ok and c.code not in seen:
                        seen.add(c.code); good.append(c)
                good.sort(key=lambda c: len(c.code))
                for c in good[:a.keep]:
                    vf.write(json.dumps({"id": it.id, "business_id": bid, "question": it.question, "as_of": str(it.as_of),
                                         "rule_rows": rb.search(it.question, cfg.n_rules), "hints": time_hints(it.question, it.as_of, cal),
                                         "code": c.code, "type": ref["type"]}, ensure_ascii=False) + "\n")
                sf.write(json.dumps({"id": it.id, "business_id": bid, "n_code": len(codes), "n_pass": len(good), "gold_type": ref["type"]}) + "\n")
            vf.flush(); sf.flush()
        print(f"[{bid}] xong {len(items)} câu", flush=True)
    old = json.loads((out / "cards.json").read_text()) if (out / "cards.json").exists() else {}
    old.update(cards)
    (out / "cards.json").write_text(json.dumps(old, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
