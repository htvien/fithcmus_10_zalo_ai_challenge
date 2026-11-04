"""Bộ chấm điểm cục bộ — mô phỏng ĐÚNG luật chấm trong đề (mục 2) để đánh giá trên tập train.

  đúng +1 | sai -1 | abstain/thiếu 0.   PA = trung bình.
  Mọi câu trả lời cho câu `unanswerable` đều SAI (trừ khi chính là unanswerable).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Optional

from .text import norm_answer


def _num_eq(p: Any, r: Any) -> bool:
    try:
        if isinstance(p, bool) or isinstance(r, bool):
            return False
        p, r = float(p), float(r)
    except (TypeError, ValueError):
        return False
    if math.isnan(p) or math.isnan(r):
        return False
    # tham chiếu là số nguyên hoặc đã làm tròn 2 chữ số -> so sau khi làm tròn 2 chữ số, bỏ sai số dấu phẩy động
    return abs(round(p, 2) - round(r, 2)) < 1e-6


def _flatten_alias(alias: Any) -> list[str]:
    res: list[str] = []
    if isinstance(alias, (list, tuple, set)):
        for item in alias:
            res.extend(_flatten_alias(item))
    elif isinstance(alias, (str, int, float)) and not isinstance(alias, bool):
        res.append(str(alias))
    return res


def _accepted_forms(ref_value: Any, alias: Any) -> set[str]:
    forms = {norm_answer(ref_value)}
    if alias:
        for a in _flatten_alias(alias):
            forms.add(norm_answer(a))
    return forms


def _str_eq(p: Any, ref_value: Any, alias: Any) -> bool:
    return norm_answer(p) in _accepted_forms(ref_value, alias)


def _cell_eq(p: Any, r: Any, alias: Any = None) -> bool:
    if isinstance(r, (int, float)) and not isinstance(r, bool):
        return _num_eq(p, r)
    return _str_eq(p, r, alias)


def is_correct(pred: dict, ref: dict) -> bool:
    """pred/ref là các dòng JSON (type, answer, alias?). Giả định pred.type != 'abstain'."""
    pt, rt = pred.get("type"), ref.get("type")
    if pt != rt:
        return False
    if rt == "unanswerable":
        return True
    pa, ra, al = pred.get("answer"), ref.get("answer"), ref.get("alias")
    if rt in ("number", "percent"):
        return _num_eq(pa, ra)
    if rt == "string":
        return _str_eq(pa, ra, al)
    if rt == "date":
        return isinstance(pa, str) and pa.strip() == str(ra).strip()
    if rt == "boolean":
        return isinstance(pa, bool) and pa == ra
    if rt == "list":
        if not isinstance(pa, list) or len(pa) != len(ra):
            return False
        for i, (p, r) in enumerate(zip(pa, ra)):
            a_i = al[i] if isinstance(al, list) and i < len(al) else None
            if not _cell_eq(p, r, a_i):
                return False
        return True
    if rt == "table":
        if not isinstance(pa, dict) or "rows" not in pa or "columns" not in pa:
            return False
        rc, pc = ra["columns"], pa["columns"]
        if len(pc) != len(rc):
            return False
        # cột so theo tên đã chuẩn hoá; không khớp thì theo vị trí
        rn = [norm_answer(c) for c in rc]
        pn = [norm_answer(c) for c in pc]
        order = [pn.index(n) for n in rn] if sorted(rn) == sorted(pn) and len(set(rn)) == len(rn) else list(range(len(rc)))
        prow = [[row[j] for j in order] for row in pa["rows"] if len(row) == len(pc)]
        rrows = ra["rows"]
        if len(prow) != len(rrows):
            return False
        used = [False] * len(prow)
        for ri, rr in enumerate(rrows):
            a_i = al[ri] if isinstance(al, list) and ri < len(al) else None
            hit = False
            for pi, pr in enumerate(prow):
                if used[pi]:
                    continue
                if all(_cell_eq(pr[c], rr[c], a_i if c == 0 else None) for c in range(len(rr))):
                    used[pi], hit = True, True
                    break
            if not hit:
                return False
        return True
    return False


def score_one(pred: Optional[dict], ref: dict) -> int:
    if pred is None or pred.get("type") == "abstain":
        return 0
    return 1 if is_correct(pred, ref) else -1


def penalized_accuracy(preds: dict[str, dict], refs: dict[str, dict]) -> dict:
    """Trả PA tổng + chi tiết theo type tham chiếu."""
    tot = 0
    by = defaultdict(lambda: {"n": 0, "correct": 0, "wrong": 0, "abstain": 0})
    for qid, ref in refs.items():
        s = score_one(preds.get(qid), ref)
        tot += s
        b = by[ref["type"]]
        b["n"] += 1
        b["correct" if s == 1 else "wrong" if s == -1 else "abstain"] += 1
    n = max(1, len(refs))
    return {"PA": tot / n, "n": len(refs), "answered": sum(v["correct"] + v["wrong"] for v in by.values()),
            "correct": sum(v["correct"] for v in by.values()), "wrong": sum(v["wrong"] for v in by.values()),
            "abstain": sum(v["abstain"] for v in by.values()), "by_type": dict(by)}


def break_even_confidence() -> float:
    """Đúng +1 / sai -1 / bỏ 0 => chỉ nên trả lời khi P(đúng) > 0.5."""
    return 0.5
