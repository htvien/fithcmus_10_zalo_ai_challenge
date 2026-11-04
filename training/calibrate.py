"""Bước 4 — Hiệu chỉnh confidence trên doanh nghiệp GIỮ-OUT (--dev-biz, có đáp án, KHÔNG nằm trong dữ liệu SFT/few-shot).
Fit hồi quy logistic: đặc trưng đồng thuận -> P(đúng). Chọn ngưỡng tối đa hoá PA (+ biên an toàn), ghi artifacts/calibration.json.
Dùng chính pipeline.candidates() nên đặc trưng khớp 100% lúc suy luận."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from datamate.config import PipelineConfig
from datamate.pipeline import Pipeline, read_questions
from datamate.qa.confidence import DEFAULT_W, FEATURES, Calibrator, features
from datamate.scoring import is_correct
from datamate.timeparse import Calendar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev-biz", nargs="+", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--fewshot", default=None)
    ap.add_argument("--out", default="artifacts/calibration.json")
    ap.add_argument("--rows-out", default=None, help="lưu đặc trưng thô (jsonl) để phân tích")
    ap.add_argument("--margin", type=float, default=0.03)
    a = ap.parse_args()
    cfg = PipelineConfig.load(a.config)
    if a.model:
        cfg.llm = {**cfg.llm, "backend": cfg.llm.get("backend", "vllm"), "model": a.model}
    if a.lora:
        cfg.llm = {**cfg.llm, "enable_lora": True, "lora_path": a.lora}
    if a.fewshot:
        cfg.fewshot = a.fewshot
    cfg.fewshot_exclude_biz = a.dev_biz
    pl = Pipeline(cfg)
    tr = Path(a.train)
    cal = Calendar.from_csv(tr / "calendar.csv")
    rb_md = (tr / "rulebook.md").read_text(encoding="utf8")
    refs = {json.loads(l)["id"]: json.loads(l) for l in open(tr / "answers.jsonl", encoding="utf8")}
    qs = [q for q in read_questions(tr / "questions.jsonl") if q.business_id in set(a.dev_biz)]
    by = defaultdict(list)
    for q in qs:
        by[q.business_id].append(q)
    X, y, meta = [], [], []
    for bid, items in by.items():
        canon = Pipeline.load_canon(tr / "data", bid)
        for i in range(0, len(items), cfg.chunk):
            chunk = items[i:i + cfg.chunk]
            res = pl.candidates(canon, cal, rb_md, chunk)
            for it in chunk:
                ans, f = features(it.question, res[it.id]["cands"])
                if ans is None:
                    meta.append({"id": it.id, "answered": False}); continue
                ok = is_correct(ans.to_row(it.id), refs[it.id])
                X.append([f.get(k, 0.0) for k in FEATURES]); y.append(int(ok)); meta.append({"id": it.id, "answered": True, "ok": ok, "f": f})
    X, y = np.array(X), np.array(y)
    n_all = len(qs)
    print(f"{len(y)}/{n_all} câu có ứng viên; đúng {y.sum()} ({y.mean():.1%})")
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=2.0, max_iter=2000).fit(X, y)
    w = {k: float(c) for k, c in zip(FEATURES, clf.coef_[0])}
    w["bias"] = float(clf.intercept_[0])
    p = clf.predict_proba(X)[:, 1]
    best_t, best_pa = 0.5, -9
    for t in np.arange(0.5, 0.96, 0.01):
        s = ((p >= t) * (2 * y - 1)).sum() / n_all
        if s > best_pa:
            best_pa, best_t = s, float(t)
    thr = min(0.95, best_t + a.margin)
    # unanswerable: ngưỡng riêng (câu unanswerable hiếm ~2% -> cần đồng thuận cao)
    ui = [i for i, m in enumerate(x for x in meta if x["answered"]) if m["f"]["is_unans"] == 1]
    ut = 0.75
    if len(ui) >= 8:
        for t in np.arange(0.6, 0.96, 0.01):
            s = sum((2 * y[i] - 1) for i in ui if p[i] >= t)
            if s > 0:
                ut = float(t); break
    Calibrator(w, thr, ut).save(a.out)
    print(f"PA@dev(ngưỡng {best_t:.2f}) = {best_pa:.3f}; lưu ngưỡng {thr:.2f} (+margin), unans {ut:.2f} -> {a.out}")
    print("trọng số:", json.dumps({k: round(v, 2) for k, v in w.items()}))
    if a.rows_out:
        Path(a.rows_out).write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in meta), encoding="utf8")


if __name__ == "__main__":
    main()
