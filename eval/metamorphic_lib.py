"""Label-free metamorphic test of the execution library (ID-28).

Query partitioning (Ternary Logic Partitioning, Rigger & Su, OOPSLA 2020): a measure over a period must equal the sum
of the same measure over any partition of that period or of its orders. A violation is a library or data-layer bug
that the rule and LLM planners share (it hides inside "agree" answers), found without any label.

Relations, per business and per month with data:
  R1 revenue(month)            == sum of revenue(day) over the month's days
  R2 revenue(month)            == sum over pay methods / channels / categories (+ the rows with none)
  R3 orders(month)             == count_orders_threshold(>= t) + count_orders_threshold(< t)
  R4 share(category c)         == 100 * revenue(c) / revenue(month)
  R5 aov(month)                == round(revenue / orders)
  R6 compare(pct, M vs M-1)    == 100 * (rev(M) - rev(M-1)) / rev(M-1)
  R7 top-1 product by revenue  == argmax of revenue(product)

usage: PYTHONPATH=src python eval/metamorphic_lib.py [--data data/public_test] [--months 4]"""
import argparse
import calendar
import collections
import datetime as dt
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.execute import run as run_plan  # noqa: E402
from datamate.library import Engine  # noqa: E402
from datamate.period import Calendar  # noqa: E402
from datamate.run import load_biz  # noqa: E402


def val(ir, B, today, cal):
    try:
        E = Engine(B, today, cal)
        a = run_plan(ir, E)
        return a.get("answer") if a and a.get("type") != "unanswerable" else None
    except Exception:
        return None


def close(a, b, tol=1.0):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/public_test")
    ap.add_argument("--months", type=int, default=4)
    a = ap.parse_args()
    cal = Calendar(os.path.join(a.data, "calendar.csv"))
    fails = collections.Counter()
    checks = collections.Counter()
    examples = []
    for biz in sorted(os.listdir(os.path.join(a.data, "data"))):
        B = load_biz(a.data, biz, ".cache")
        if B.lines is None or B.data_end is None:
            continue
        today = B.data_end
        rng = random.Random(biz)
        E0 = Engine(B, today, cal)   # adds the parsed day / validity columns
        L = E0._lines()
        months = sorted({(d.year, d.month) for d in L["_d"].dropna()})[:-1]
        for (y, m) in rng.sample(months, min(a.months, len(months))):
            P = {"kind": "month", "y": y, "m": m}
            rev = val({"op": "value", "metric": "revenue", "period": P, "filters": {}}, B, today, cal)
            orders = val({"op": "value", "metric": "orders", "period": P, "filters": {}}, B, today, cal)
            if rev is None:
                continue
            # R1
            days = [dt.date(y, m, d) for d in range(1, calendar.monthrange(y, m)[1] + 1)]
            s = sum(val({"op": "value", "metric": "revenue", "period": {"kind": "day", "date": d.isoformat()}, "filters": {}}, B, today, cal) or 0
                    for d in days)
            checks["R1 days"] += 1
            if not close(s, rev):
                fails["R1 days"] += 1
                examples.append((biz, "R1", P, rev, s))
            # R2
            for k, col in (("pay", "_pay"), ("channel", "channel"), ("category", "category")):
                if col not in L or L[col].isna().all():
                    continue
                vals = [v for v in L[col].dropna().unique()]
                tot = 0
                for v in vals:
                    f = {k: v} if k != "channel" else {k: [__import__("datamate.text", fromlist=["key"]).key(v)]}
                    tot += val({"op": "value", "metric": "revenue", "period": P, "filters": f}, B, today, cal) or 0
                Lm = L[(L["_d"].dt.year == y) & (L["_d"].dt.month == m) & L["valid"]]
                none = float(Lm.loc[Lm[col].isna(), "line_amount"].sum()) if "line_amount" in Lm else 0.0
                checks[f"R2 {k}"] += 1
                if not close(tot + none, rev, tol=1.0 + 1e-6 * rev):
                    fails[f"R2 {k}"] += 1
                    examples.append((biz, f"R2 {k}", P, rev, tot + none))
            # R3
            if orders:
                t = 200000
                hi = val({"op": "count_orders_threshold", "period": P, "cmp": ">=", "threshold": t}, B, today, cal)
                lo = val({"op": "count_orders_threshold", "period": P, "cmp": "<", "threshold": t}, B, today, cal)
                checks["R3 threshold"] += 1
                if hi is None or lo is None or hi + lo != orders:
                    fails["R3 threshold"] += 1
                    examples.append((biz, "R3", P, orders, (hi, lo)))
                # R5
                aov = val({"op": "value", "metric": "aov", "period": P, "filters": {}}, B, today, cal)
                checks["R5 aov"] += 1
                if not close(aov, rev / orders, tol=0.51):
                    fails["R5 aov"] += 1
                    examples.append((biz, "R5", P, aov, rev / orders))
            # R4
            if "category" in L and L["category"].notna().any():
                c = rng.choice(sorted(L["category"].dropna().unique()))
                sh = val({"op": "share", "metric": "revenue", "period": P, "filters": {"category": c}, "den_filters": {}}, B, today, cal)
                vc = val({"op": "value", "metric": "revenue", "period": P, "filters": {"category": c}}, B, today, cal)
                checks["R4 share"] += 1
                if sh is None or vc is None or abs(sh - 100 * vc / rev) > 0.006:
                    fails["R4 share"] += 1
                    examples.append((biz, "R4", P, sh, 100 * vc / rev if vc is not None else None))
            # R6
            pm = {"kind": "month", "y": y if m > 1 else y - 1, "m": m - 1 if m > 1 else 12}
            prev = val({"op": "value", "metric": "revenue", "period": pm, "filters": {}}, B, today, cal)
            if prev:
                pct = val({"op": "compare", "metric": "revenue", "period": P, "base": pm, "how": "pct", "filters": {}}, B, today, cal)
                checks["R6 compare"] += 1
                if pct is None or abs(pct - 100 * (rev - prev) / prev) > 0.006:
                    fails["R6 compare"] += 1
                    examples.append((biz, "R6", P, pct, 100 * (rev - prev) / prev))
            # R7
            top = val({"op": "top", "entity": "product", "metric": "revenue", "period": P, "k": 1, "order": "desc", "single": True}, B, today, cal)
            Lm = L[(L["_d"].dt.year == y) & (L["_d"].dt.month == m) & L["valid"]]
            if "line_amount" in Lm and len(Lm):
                Lm = Lm[~Lm["prod_name"].astype(str).str.lower().str.contains("phí phục vụ|phi phuc vu")]
                best = Lm.groupby("prod_key")["line_amount"].sum().sort_values(ascending=False)
                if len(best):
                    disp = B.extra.get("prod_display", {})
                    exp = disp.get(best.index[0]) or str(best.index[0]).replace("name:", "")
                    checks["R7 top"] += 1
                    tie = len(best) > 1 and abs(best.iloc[0] - best.iloc[1]) < 1
                    if not tie and str(top).lower() != str(exp).lower():
                        fails["R7 top"] += 1
                        examples.append((biz, "R7", P, top, exp))
    for k in sorted(checks):
        print(f"{k:14s} checks {checks[k]:4d}  violations {fails[k]:3d}")
    for e in examples[:25]:
        print("VIOLATION", e)


if __name__ == "__main__":
    main()
