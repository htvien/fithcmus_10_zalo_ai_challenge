"""Plan (IR) executor: IR dict -> submission answer dict. Uses only library.Engine for numbers.

IR ops
  value    {metric, period, filters}                          -> number / percent
  compare  {metric, period, base, how: pct|diff, filters, base_filters}
  share    {metric, period, filters, den_filters}             -> percent
  top      {entity, metric, period, k, order, filters, single, values}
  argtime  {grain, metric, period, filters, order, candidates?}
  series   {metric, periods, filters}                         -> list
  trend    {metric, periods, direction}                       -> boolean
  multi    {parts: [IR...]}                                   -> list of scalars in order
  count_days {metric, period, cmp, threshold}                 -> number
  count_orders_threshold {period, cmp, threshold, field}      -> number
  count_customers {period, cmp, n, pct}                       -> number / percent
  unanswerable {reason}
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .library import Engine, NotSupported, Unanswerable, money, num, r0, r2

MONEY_METRICS = {"revenue", "aov", "gross_profit", "avg_per_day", "net_profit", "purchase_value", "debt"}
PCT_METRICS = {"cancel_rate"}


def fmt_scalar(metric: str, v: float):
    if metric.startswith("avg_per_weekday:"):
        base = metric.split(":")[1]
        return ("number", money(v)) if base == "revenue" else ("number", r2(v))
    if metric in PCT_METRICS:
        return "percent", r2(v)
    if metric in MONEY_METRICS:
        return "number", money(v)
    return "number", num(v)


def pct_change(cur: float, base: float) -> float:
    if base == 0:
        raise NotSupported("Kỳ so sánh bằng 0")
    return r2((cur - base) / base * 100.0)


def _cmp(v, op, t):
    return {">=": v >= t, ">": v > t, "<=": v <= t, "<": v < t, "==": v == t}[op]


def run(ir: dict, E: Engine) -> dict:
    op = ir["op"]
    if op == "unanswerable":
        return {"type": "unanswerable", "reason": ir.get("reason", "")}
    if op == "value":
        v = E.value(ir["metric"], ir["period"], ir.get("filters"))
        t, x = fmt_scalar(ir["metric"], v)
        return {"type": t, "answer": x}
    if op == "compare":
        cur = E.value(ir["metric"], ir["period"], ir.get("filters"))
        base = E.value(ir["metric"], ir["base"], ir.get("base_filters", ir.get("filters")))
        if ir.get("how", "pct") == "pct":
            return {"type": "percent", "answer": pct_change(cur, base)}
        t, x = fmt_scalar(ir["metric"], cur - base)
        return {"type": t if t != "percent" else "number", "answer": x}
    if op == "share":
        part = E.value(ir["metric"], ir["period"], ir.get("filters"))
        whole = E.value(ir["metric"], ir["period"], ir.get("den_filters"))
        if whole == 0:
            raise NotSupported("Mẫu số bằng 0")
        return {"type": "percent", "answer": r2(part / whole * 100.0)}
    if op == "top":
        items = E.ranked(ir["entity"], ir["metric"], ir["period"], ir.get("filters"), ir.get("order", "desc"),
                         ir.get("min_orders"))
        if not items:
            raise NotSupported("Không có dữ liệu trong kỳ")
        k = ir.get("k") or 1
        sel = items[:k]
        names = [E.display(ir["entity"], kk) for kk, _ in sel]
        if ir.get("values"):
            col = ir.get("columns") or ["ten", "gia_tri"]
            rows = [[n, fmt_scalar(ir["metric"], v)[1]] for n, (_, v) in zip(names, sel)]
            return {"type": "table", "answer": {"columns": col, "rows": rows}}
        if ir.get("single"):
            return {"type": "string", "answer": names[0]}
        return {"type": "list", "answer": names}
    if op == "argtime":
        if ir.get("candidates"):
            vals = []
            for p in ir["candidates"]:
                vals.append((E.value(ir["metric"], p, ir.get("filters")), p))
            sign = -1 if ir.get("order", "desc") == "desc" else 1
            vals.sort(key=lambda x: sign * x[0])
            a, b = E.period(vals[0][1])
            return {"type": "date", "answer": a.strftime("%Y-%m") if vals[0][1]["kind"] == "month" else a.isoformat()}
        items = E.by_time(ir["grain"], ir["metric"], ir["period"], ir.get("filters"))
        if not items:
            raise NotSupported("Không có dữ liệu trong kỳ")
        if ir.get("order", "desc") == "asc":
            items = sorted(items, key=lambda kv: (kv[1], str(kv[0])))
        top = items[0][0]
        if ir["grain"] == "day":
            return {"type": "date", "answer": top.isoformat() if hasattr(top, "isoformat") else str(top)}
        if ir["grain"] == "month":
            return {"type": "date", "answer": str(top)}
        if ir["grain"] == "hour":
            return {"type": "number", "answer": int(top)}
        if ir["grain"] == "weekday":
            names = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]
            return {"type": "string", "answer": names[int(top)]}
    if op == "series":
        out = [fmt_scalar(ir["metric"], E.value(ir["metric"], p, ir.get("filters")))[1] for p in ir["periods"]]
        return {"type": "list", "answer": out}
    if op == "trend":
        vals = [E.value(ir["metric"], p, ir.get("filters")) for p in ir["periods"]]
        up = all(b > a for a, b in zip(vals, vals[1:]))
        down = all(b < a for a, b in zip(vals, vals[1:]))
        return {"type": "boolean", "answer": up if ir.get("direction", "up") == "up" else down}
    if op == "multi":
        out = []
        for part in ir["parts"]:
            r = run(part, E)
            if r["type"] not in ("number", "percent"):
                raise NotSupported("multi part not scalar")
            out.append(r["answer"])
        return {"type": "list", "answer": out}
    if op == "count_days":
        a, b = E.period(ir["period"])
        df = E.frame(a, b, ir.get("filters"))
        g = df.groupby(df["_d"].dt.date)
        s = g["line_amount"].sum() if "line_amount" in df else g["goods"].sum()
        n = int(sum(1 for v in s.values if _cmp(v, ir["cmp"], ir["threshold"])))
        E.trace.append({"fn": "execute.count_days", "inputs": {"start": str(a), "end": str(b), "cmp": ir["cmp"],
                        "threshold": ir["threshold"]}, "output": n})
        return {"type": "number", "answer": n}
    if op == "count_orders_threshold":
        a, b = E.period(ir["period"])
        df = E.frame(a, b, ir.get("filters"))
        s = df.groupby("order_id")["line_amount"].sum() if "line_amount" in df else df.groupby("order_id")["goods"].sum()
        n = int(sum(1 for v in s.values if _cmp(v, ir["cmp"], ir["threshold"])))
        E.trace.append({"fn": "execute.count_orders_threshold", "inputs": {"start": str(a), "end": str(b),
                        "cmp": ir["cmp"], "threshold": ir["threshold"]}, "output": n})
        return {"type": "number", "answer": n}
    if op == "count_products_orders":
        a, b = E.period(ir["period"])
        df = E.frame(a, b, ir.get("filters"))
        from .text import fold
        df = df[~df["prod_name"].map(lambda s: isinstance(s, str) and "phi phuc vu" in fold(s))]   # RB §3: not an item
        s = df.groupby("prod_key")["order_id"].nunique()
        n = int(sum(1 for v in s.values if _cmp(v, ir["cmp"], ir["n"])))
        E.trace.append({"fn": "execute.count_products_orders", "inputs": {"start": str(a), "end": str(b), "cmp": ir["cmp"],
                        "n": ir["n"]}, "output": n})
        return {"type": "number", "answer": n}
    if op == "count_customers":
        a, b = E.period(ir["period"])
        if E.B.lines is not None and ("cust_key" not in E.B.lines or E.B.lines["cust_key"].isna().all()) and \
                (E.B.orders is None or "cust_key" not in E.B.orders or E.B.orders["cust_key"].isna().all()):
            E.absent("customer", "Dữ liệu không ghi khách hàng")
        df = E.frame(a, b, ir.get("filters"))
        df = df[df["cust_key"].notna()]
        s = df.groupby("cust_key")["order_id"].nunique()
        n = int(sum(1 for v in s.values if _cmp(v, ir["cmp"], ir["n"])))
        if ir.get("pct"):
            if len(s) == 0:
                raise NotSupported("Không có khách trong kỳ")
            return {"type": "percent", "answer": r2(100.0 * n / len(s))}
        return {"type": "number", "answer": n}
    if op in EXT_OPS:
        return EXT_OPS[op](ir, E)
    raise NotSupported(f"op {op}")


# ------------------------------------------------------------------------------- ext ops
from . import library_ext as X  # noqa: E402


def _d(s):
    return dt.date.fromisoformat(s)


def _op_debt(ir, E):
    D = min(_d(ir["date"]), E.today)
    if E.B.data_start and D < E.B.data_start:
        raise Unanswerable("Ngày hỏi trước khoảng dữ liệu")
    mode = ir["mode"]
    if mode == "total":
        return {"type": "number", "answer": money(X.debt_total(E, D, ir.get("min_age"), ir.get("max_age")))}
    if mode == "buckets":
        out = [money(X.debt_total(E, D, a, b)) for a, b in ir["buckets"]]
        return {"type": "list", "answer": out}
    if mode == "n_customers":
        return {"type": "number", "answer": len(X.debt_by_customer(E, D))}
    if mode == "customer":
        items = dict(X.debt_by_customer(E, D))
        return {"type": "number", "answer": money(sum(items.get(c, 0.0) for c in ir["customers"]))}
    if mode == "top":
        items = X.debt_by_customer(E, D)
        if not items:
            raise NotSupported("Không có khách nợ")
        sel = items[: ir.get("k", 1)]
        names = [E.display("customer", k) for k, _ in sel]
        if ir.get("table"):
            return {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"],
                                                "rows": [[nm, money(v)] for nm, (_, v) in zip(names, sel)]}}
        if ir.get("single"):
            return {"type": "string", "answer": names[0]}
        return {"type": "list", "answer": names}
    raise NotSupported(mode)


def _op_debt_flow(ir, E):
    a, b = E.period(ir["period"])
    new, rep = X.new_debt_and_repaid(E, a, b, ir.get("customers"))
    vals = {"new": money(new), "repaid": money(rep)}
    if len(ir["parts"]) == 1:
        return {"type": "number", "answer": vals[ir["parts"][0]]}
    return {"type": "list", "answer": [vals[p] for p in ir["parts"]]}


def _op_pur_value(ir, E):
    a, b = E.period(ir["period"])
    return {"type": "number", "answer": money(X.purchase_value(E, a, b))}


def _op_top_supplier(ir, E):
    a, b = E.period(ir["period"])
    items = X.purchase_value(E, a, b, by_supplier=True, count=ir.get("count", False))
    if not items:
        raise NotSupported("Không có phiếu nhập trong kỳ")
    return {"type": "string", "answer": items[0][0]}


def _op_avg_pur_price(ir, E):
    a, b = E.period(ir["period"])
    return {"type": "number", "answer": money(X.avg_purchase_price(E, a, b, ir["products"], ir.get("unit")))}


def _op_pur_minus_sales(ir, E):
    a, b = E.period(ir["period"])
    return {"type": "number", "answer": num(X.purchase_minus_sales(E, a, b, ir["products"], ir.get("unit")))}


def _op_pur_qty(ir, E):
    a, b = E.period(ir["period"])
    return {"type": "number", "answer": num(X.purchase_quantity(E, a, b, ir["products"], ir.get("unit")))}


def _op_price_on(ir, E):
    D = _d(ir["date"])
    if D > E.today:
        raise NotSupported("Ngày hỏi sau hôm nay")
    return {"type": "number", "answer": money(X.price_on(E, D, ir["products"], ir.get("unit")))}


def _op_price_effect(ir, E):
    return {"type": "percent", "answer": r2(X.price_effect(E, ir["products"], _d(ir["date"]), int(ir["n"])))}


def _op_unsold(ir, E):
    a, b = E.period(ir["period"])
    items = X.unsold_items(E, a, b, ir.get("active_only", False))
    if ir.get("mode") == "list":
        return {"type": "list", "answer": [E.display("product", k) for k in items]}
    return {"type": "number", "answer": len(items)}


def _op_stock(ir, E):
    D = min(_d(ir["date"]), E.today)
    mode = ir["mode"]
    if mode == "value":
        st = X.stock_at(E, D)
        P = E.B.products
        if P is None or "cost" not in P:
            E.absent("cost", "Dữ liệu không ghi giá vốn")
        cost = {str(c).strip(): v for c, v in zip(P.get("prod_code", []), P["cost"]) if v is not None}
        tot = sum(q * cost.get(k, 0.0) for k, q in st.items() if q > 0)
        if not cost:
            E.absent("cost", "Dữ liệu không ghi giá vốn")
        return {"type": "number", "answer": money(tot)}
    if mode in ("out_count", "out_list"):
        # RB §5 "Mặt hàng hết hàng cuối ngày": an item bought for resale (it has a stock record) whose stock at the
        # end of that day is 0; one that ran out during the day but was restocked before the end is not counted
        st = X.stock_at(E, D)
        if not st:
            raise NotSupported("no stock records")
        out = sorted((k for k, q in st.items() if q <= 0.5), key=lambda k: str(k))
        E.trace.append({"fn": "execute.stock.out_of_stock", "inputs": {"date": str(D)}, "output": len(out)})
        if mode == "out_list":
            return {"type": "list", "answer": [E.display("product", k) for k in out]}
        return {"type": "number", "answer": len(out)}
    st = X.stock_at(E, D, ir["products"])
    if not st:
        raise NotSupported("Không có tồn kho của mặt hàng")
    k = ir["products"][0]
    q = sum(st.values())
    if mode == "split":
        f = X.factor_for(E, k, ir["big"])
        if not f:
            raise NotSupported("no factor for big unit")
        rest = q - (q // f) * f
        if ir.get("small"):   # "mấy hộp nguyên và mấy vỉ lẻ": the remainder in the unit the question names
            g = X.factor_for(E, k, ir["small"])
            if not g:
                raise NotSupported("no factor for small unit")
            rest = rest / g
        return {"type": "list", "answer": [int(q // f), num(rest)]}
    u = ir.get("unit")
    f = X.factor_for(E, k, u) if u else 1.0
    if f is None:
        f = 1.0
    return {"type": "number", "answer": num(q / f)}


EXT_OPS = {"debt": _op_debt, "debt_flow": _op_debt_flow, "pur_value": _op_pur_value, "top_supplier": _op_top_supplier,
           "avg_pur_price": _op_avg_pur_price, "pur_minus_sales": _op_pur_minus_sales, "price_on": _op_price_on,
           "price_effect": _op_price_effect, "unsold": _op_unsold, "stock": _op_stock, "pur_qty": _op_pur_qty}


def _op_lots(ir, E):
    from .lots import lots_op
    return lots_op(ir, E)


EXT_OPS["lots"] = _op_lots


def _domain(name):
    def op(ir, E):
        from . import domain
        return getattr(domain, f"{name}_op")(ir, E)
    return op


# rulebook §6 industry ledgers (src/datamate/domain.py)
for _n in ("tradein", "instalments", "warranty", "phones", "deliveries", "adjust", "members", "repairs", "catalog",
           "debt_due"):
    EXT_OPS[_n] = _domain(_n)
