"""Official per-question scoring (rubric, Evaluation section) and PA.

score() returns +1 correct, 0 abstain, -1 wrong. It is deliberately strict about types:
a number written as a string is wrong, exactly as the rulebook §9 says."""
from __future__ import annotations

import math
from collections import Counter

from .text import norm_answer

VALUE_TYPES = {"number", "percent", "string", "date", "boolean", "list", "table"}


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _num_eq(a, b) -> bool:
    return _isnum(a) and _isnum(b) and abs(round(float(a), 2) - round(float(b), 2)) < 1e-9


def _str_eq(a, b, aliases=()) -> bool:
    if not isinstance(a, str):
        return False
    na = norm_answer(a)
    return na == norm_answer(b) or any(na == norm_answer(x) for x in aliases or ())


def _elem_eq(a, b, aliases=()) -> bool:
    if _isnum(b):
        return _num_eq(a, b)
    return _str_eq(a, b, aliases)


def match(pred_type, pred, ref_type, ref, alias=None) -> bool:
    if pred_type != ref_type:
        return False
    if ref_type == "number":
        return _num_eq(pred, ref)
    if ref_type == "percent":
        return _num_eq(pred, ref)
    if ref_type == "string":
        return _str_eq(pred, ref, alias or [])
    if ref_type == "date":
        return isinstance(pred, str) and pred == ref
    if ref_type == "boolean":
        return isinstance(pred, bool) and pred == ref
    if ref_type == "list":
        if not isinstance(pred, list) or len(pred) != len(ref):
            return False
        al = alias or [[] for _ in ref]
        return all(_elem_eq(p, r, al[i] if i < len(al) and isinstance(al[i], list) else []) for i, (p, r) in enumerate(zip(pred, ref)))
    if ref_type == "table":
        if not isinstance(pred, dict) or not isinstance(pred.get("rows"), list):
            return False
        rc, pc = ref.get("columns", []), pred.get("columns", [])
        if len(rc) != len(pc):
            return False
        # columns by normalised name, else by position
        idx = []
        names = [norm_answer(c) for c in pc]
        if sorted(names) == sorted(norm_answer(c) for c in rc):
            idx = [names.index(norm_answer(c)) for c in rc]
        else:
            idx = list(range(len(rc)))
        rows_r = ref.get("rows", [])
        rows_p = pred["rows"]
        if len(rows_r) != len(rows_p):
            return False
        used = [False] * len(rows_p)
        ral = (alias or {}).get("rows") if isinstance(alias, dict) else None
        for i, rr in enumerate(rows_r):
            ok = False
            for j, pr in enumerate(rows_p):
                if used[j] or not isinstance(pr, list) or len(pr) != len(rr):
                    continue
                cells = []
                for ci, rv in enumerate(rr):
                    pv = pr[idx[ci]]
                    al = []
                    if ral and i < len(ral) and isinstance(ral[i], list) and ci < len(ral[i]):
                        al = ral[i][ci] if isinstance(ral[i][ci], list) else []
                    cells.append(_elem_eq(pv, rv, al))
                if all(cells):
                    used[j] = ok = True
                    break
            if not ok:
                return False
        return True
    return False


def score(pred: dict | None, ref: dict) -> int:
    if pred is None or pred.get("type") in (None, "abstain"):
        return 0
    if ref["type"] == "unanswerable":
        return 1 if pred["type"] == "unanswerable" else -1
    if pred["type"] == "unanswerable":
        return -1
    return 1 if match(pred["type"], pred.get("answer"), ref["type"], ref.get("answer"), ref.get("alias")) else -1


def pa(preds: dict, refs: dict) -> dict:
    """preds/refs: id -> record. Missing preds count as abstain."""
    c = Counter()
    for qid, ref in refs.items():
        c[score(preds.get(qid), ref)] += 1
    n = sum(c.values())
    return {"n": n, "correct": c[1], "wrong": c[-1], "abstain": c[0],
            "pa": (c[1] - c[-1]) / n if n else 0.0, "acc_answered": c[1] / max(1, c[1] + c[-1]),
            "coverage": (c[1] + c[-1]) / n if n else 0.0}
