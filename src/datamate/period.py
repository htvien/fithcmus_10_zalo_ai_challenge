"""Symbolic period -> concrete inclusive date range, following rulebook §2.

A period is a dict, e.g. {"kind": "month", "y": 2025, "m": 6}. The planner (rule-based or LLM)
only emits symbols; all date arithmetic happens here and is unit-tested."""
from __future__ import annotations

import calendar as _cal
import csv
import datetime as dt
import os

D = dt.date


def month_end(y: int, m: int) -> D:
    return D(y, m, _cal.monthrange(y, m)[1])


def add_months(y: int, m: int, k: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


class Calendar:
    def __init__(self, path: str | None):
        self.lunar = {}   # (lunar_year, lunar_month, lunar_day, leap) -> solar date
        self.rows = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    d = D.fromisoformat(r["date"])
                    leap = str(r.get("lunar_leap", "")).lower() == "true"
                    self.lunar[(int(r["lunar_year"]), int(r["lunar_month"]), int(r["lunar_day"]), leap)] = d
                    self.rows[d] = r

    def tet_window(self, y: int):
        a = self.lunar.get((y - 1, 12, 23, False))
        b = self.lunar.get((y, 1, 10, False))
        return a, b


def resolve(p: dict, today: D, cal: Calendar | None = None) -> tuple[D, D]:
    """Return (start, end) inclusive. 'end' is NOT clamped to today here; callers clamp."""
    k = p["kind"]
    if k == "day":
        d = D.fromisoformat(p["date"]) if "date" in p else D(p["y"], p["m"], p["d"])
        return d, d
    if k == "today":
        return today, today
    if k == "yesterday":
        d = today - dt.timedelta(days=1)
        return d, d
    if k == "days_ago":
        d = today - dt.timedelta(days=p["n"])
        return d, d
    if k == "range":
        return D.fromisoformat(p["start"]), D.fromisoformat(p["end"])
    if k == "month":
        y, m = p.get("y"), p["m"]
        if y is None:  # RB §2: this year unless that month is after today
            y = today.year if D(today.year, m, 1) <= today else today.year - 1
        return D(y, m, 1), month_end(y, m)
    if k == "quarter":
        y, q = p.get("y"), p["q"]
        if y is None:
            y = today.year if D(today.year, 3 * q - 2, 1) <= today else today.year - 1
        return D(y, 3 * q - 2, 1), month_end(y, 3 * q)
    if k == "year":
        return D(p["y"], 1, 1), D(p["y"], 12, 31)
    if k == "this_month":
        return D(today.year, today.month, 1), today
    if k == "last_month":
        y, m = add_months(today.year, today.month, -1)
        return D(y, m, 1), month_end(y, m)
    if k == "this_week":
        return today - dt.timedelta(days=today.weekday()), today
    if k == "last_week":
        mon = today - dt.timedelta(days=today.weekday() + 7)
        return mon, mon + dt.timedelta(days=6)
    if k == "last_n_days":
        return today - dt.timedelta(days=p["n"] - 1), today
    if k == "ytd":
        return D(today.year, 1, 1), today
    if k == "this_year":
        return D(today.year, 1, 1), today
    if k == "last_year":
        return D(today.year - 1, 1, 1), D(today.year - 1, 12, 31)
    if k == "this_quarter":
        q = (today.month - 1) // 3 + 1
        return D(today.year, 3 * q - 2, 1), today
    if k == "last_quarter":
        q = (today.month - 1) // 3 + 1
        y, m = add_months(today.year, 3 * q - 2, -3)
        return D(y, m, 1), month_end(y, m + 2)
    if k == "tet":
        y = p.get("y") if p.get("y") is not None else today.year + int(p.get("rel", 0))
        a, b = (cal or Calendar(None)).tet_window(y)
        if a is None or b is None:
            raise ValueError("tet window not in calendar")
        return a, b
    if k == "before_tet":
        a, b = (cal or Calendar(None)).tet_window(p["y"])
        n = (b - a).days + 1
        return a - dt.timedelta(days=n), a - dt.timedelta(days=1)
    if k == "since":
        return D.fromisoformat(p["start"]), today
    if k == "until":  # state at end of day X: from the beginning of the data
        return D(1900, 1, 1), D.fromisoformat(p["date"]) if "date" in p else today
    raise ValueError(f"unknown period kind {k}")


def previous(p: dict, today: D, cal: Calendar | None = None) -> dict:
    """The comparison period 'kỳ trước' for a period (RB §1, §2)."""
    k = p["kind"]
    a, b = resolve(p, today, cal)
    if k == "this_month":
        # same number of days of the previous month (to the end of it if that day does not exist)
        y, m = add_months(a.year, a.month, -1)
        end = min(today.day, _cal.monthrange(y, m)[1])
        return {"kind": "range", "start": D(y, m, 1).isoformat(), "end": D(y, m, end).isoformat()}
    if k in ("month", "last_month"):
        y, m = add_months(a.year, a.month, -1)
        return {"kind": "month", "y": y, "m": m}
    if k in ("quarter", "last_quarter"):
        y, m = add_months(a.year, a.month, -3)
        return {"kind": "quarter", "y": y, "q": (m - 1) // 3 + 1}
    if k == "this_quarter":
        y, m = add_months(a.year, a.month, -3)
        n = (b - a).days
        return {"kind": "range", "start": D(y, m, 1).isoformat(),
                "end": min(D(y, m, 1) + dt.timedelta(days=n), month_end(*add_months(y, m, 2))).isoformat()}
    if k in ("this_week", "last_week", "last_n_days", "range", "day", "today", "yesterday", "days_ago"):
        n = (b - a).days + 1
        return {"kind": "range", "start": (a - dt.timedelta(days=n)).isoformat(),
                "end": (a - dt.timedelta(days=1)).isoformat()}
    if k == "year":
        return {"kind": "year", "y": a.year - 1}
    if k in ("ytd", "this_year"):
        return {"kind": "range", "start": D(a.year - 1, 1, 1).isoformat(),
                "end": D(a.year - 1, b.month, min(b.day, _cal.monthrange(a.year - 1, b.month)[1])).isoformat()}
    if k == "tet":
        return {"kind": "before_tet", "y": p["y"]}
    raise ValueError(f"no previous period for {k}")


def same_period_last_year(p: dict, today: D, cal=None) -> dict:
    a, b = resolve(p, today, cal)
    if p["kind"] in ("month", "last_month"):
        return {"kind": "month", "y": a.year - 1, "m": a.month}
    if p["kind"] in ("quarter",):
        return {"kind": "quarter", "y": a.year - 1, "q": (a.month - 1) // 3 + 1}
    def shift(d):
        return D(d.year - 1, d.month, min(d.day, _cal.monthrange(d.year - 1, d.month)[1]))
    return {"kind": "range", "start": shift(a).isoformat(), "end": shift(b).isoformat()}
