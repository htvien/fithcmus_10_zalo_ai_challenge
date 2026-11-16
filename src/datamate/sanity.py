"""Last line of defence before an answer is written (ID-28).

A wrong answer costs as much as a right one earns, so an answer that cannot be right is turned into an abstain.
Two independent mechanisms, both switchable in configs/inference_config.yaml (fusion.sanity, fusion.gate_table):

1. `implausible(ans, ir)`: structural / arithmetic impossibilities (a negative count, a share above 100 %, a
   table whose rows do not match its columns, an unparsable date, NaN, an empty series ...). These never occurred
   in a correct answer on train, so the gate is safe to leave on.
2. `GateTable`: a JSON list of (decision, op) pairs measured to lose points (precision below break-even) on held-out
   businesses by eval/calibrate.py. Empty / absent by default: it only ever removes answers, never adds one.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

_COUNT_OPS = {"count_days", "count_orders_threshold", "count_products_orders"}
_COUNT_METRICS = {"orders", "qty", "customers", "cancel_orders"}
_DATE_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_MONTH = re.compile(r"^\d{4}-\d{2}$")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _scalar_ok(x) -> bool:
    return x is not None and (not isinstance(x, float) or math.isfinite(x))


def implausible(ans: dict | None, ir: dict | None = None) -> list[str]:
    """Reasons why `ans` cannot be a correct answer; [] when nothing is wrong (or nothing can be judged)."""
    if not ans or ans.get("type") in (None, "abstain", "unanswerable"):
        return []
    t, a = ans.get("type"), ans.get("answer")
    ir = ir or {}
    op = ir.get("op")
    why: list[str] = []
    if t in ("number", "percent"):
        if not _finite(a):
            return ["not a finite number"]
        if op in _COUNT_OPS or (op == "count_customers" and t == "number") or \
                (op == "value" and ir.get("metric") in _COUNT_METRICS):
            if a < 0 or abs(a - round(a)) > 1e-9:
                why.append("count is negative or fractional")
        if t == "percent":
            if op == "share" and a < 0:
                why.append("share below 0 %")
            if op == "share" and a > 100.0 + 1e-9 and not ir.get("den_filters"):
                why.append("share above 100 % of the whole")
            if op == "count_customers" and not 0 <= a <= 100:
                why.append("customer percentage outside 0-100")
            if op == "value" and ir.get("metric") == "cancel_rate" and not 0 <= a <= 100:
                why.append("cancel rate outside 0-100")
    elif t == "string":
        if not isinstance(a, str) or not a.strip():
            why.append("empty string")
    elif t == "boolean":
        if not isinstance(a, bool):
            why.append("boolean expected")
    elif t == "date":
        if not isinstance(a, str) or not (_DATE_DAY.match(a) or _DATE_MONTH.match(a)):
            why.append("date format")
        elif _DATE_DAY.match(a):
            try:
                dt.date.fromisoformat(a)
            except ValueError:
                why.append("impossible calendar date")
    elif t == "list":
        if not isinstance(a, list):
            why.append("list expected")
        else:
            if op in ("series", "multi") and not a:
                why.append("empty series")
            if any(not _scalar_ok(x) for x in a):
                why.append("null / NaN element")
            if op == "series" and ir.get("periods") and len(a) != len(ir["periods"]):
                why.append("series length differs from periods")
            if op == "multi" and ir.get("parts") and len(a) != len(ir["parts"]):
                why.append("multi length differs from parts")
            if op == "top" and ir.get("k") and len(a) > int(ir["k"]):
                why.append("more items than asked")
    elif t == "table":
        if not isinstance(a, dict) or not isinstance(a.get("rows"), list) or not isinstance(a.get("columns"), list):
            why.append("table shape")
        else:
            if not a["rows"]:
                why.append("empty table")
            if any(not isinstance(r, list) or len(r) != len(a["columns"]) for r in a["rows"]):
                why.append("row width differs from columns")
            if any(not _scalar_ok(c) for r in a["rows"] if isinstance(r, list) for c in r):
                why.append("null / NaN cell")
    else:
        why.append(f"unknown answer type {t!r}")
    return why


def used_plan(ans: dict, a0, ir0, a1, ir1, a3=None, ir3=None, a0r=None, ir0r=None):
    """The plan whose answer was written (the first candidate with an identical answer), else None."""
    for a, ir in ((a0, ir0), (a1, ir1), (a3, ir3), (a0r, ir0r)):
        if a is not None and ir is not None and a.get("type") == ans.get("type") \
                and json.dumps(a.get("answer"), sort_keys=True, default=str) == json.dumps(ans.get("answer"), sort_keys=True, default=str):
            return ir
    return None


class GateTable:
    """(decision, op) pairs to abstain on. File: {"abstain": [["rules_only", "value"], ["llm_only", "*"], ...]}.
    `decision` is compared with the label before any '+' suffix; '*' matches every op."""

    def __init__(self, path: str | None = None, pairs=None):
        self.pairs: set[tuple[str, str]] = set()
        if path:
            with open(path, encoding="utf-8") as f:
                pairs = json.load(f).get("abstain", [])
        for d, o in pairs or []:
            self.pairs.add((str(d), str(o)))

    def blocks(self, decision: str, op: str | None) -> bool:
        d = decision.split("+")[0]
        return (d, op or "?") in self.pairs or (d, "*") in self.pairs

    def __bool__(self):
        return bool(self.pairs)


def guard(ans: dict, decision: str, ir: dict | None, policy: dict, gate: GateTable | None):
    """-> (answer, decision, reasons). Turns an answer into an abstain when it is implausible or gated."""
    if ans.get("type") in ("abstain", None):
        return ans, decision, []
    reasons = []
    if policy.get("sanity", True):
        reasons += implausible(ans, ir)
    if gate and gate.blocks(decision, (ir or {}).get("op")):
        reasons.append(f"gate table: {decision.split('+')[0]} / {(ir or {}).get('op')}")
    if reasons:
        return {"type": "abstain"}, decision + "+guard", reasons
    return ans, decision, []
