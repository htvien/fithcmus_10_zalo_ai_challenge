"""Rulebook library, part 2: debt (§4), purchases/stock/cost (§5), selling price and price-increase
effect (§5), unsold items (§5). Functions take a library.Engine and return plain numbers / lists."""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

from .library import Engine, NotSupported, Unanswerable, canon_pay
from .text import fold, key

MARKETPLACE = r"shopee|lazada|tiki|tiktok|san tmdt|marketplace|sendo"


# =============================================================================== debt (§4)
def _order_totals(E: Engine) -> pd.DataFrame:
    O = E.B.orders
    if O is None:
        E.absent("orders", "Cửa hàng không có dữ liệu đơn hàng")
    O = O.copy()
    if "total" in O and O["total"].notna().any():
        tot = O["total"]
    elif "goods" in O:
        tot = O["goods"].fillna(0) - O.get("order_disc", 0).fillna(0) + O.get("shipping", 0).fillna(0)
    else:
        tot = O.get("line_goods")
        if "trade_in" in O:   # phone shops: what the customer owes is after the order discount and the trade-in
            tot = tot.fillna(0) - O.get("order_disc", pd.Series(0.0, index=O.index)).fillna(0) - O["trade_in"].fillna(0)
    O["_total"] = pd.to_numeric(tot, errors="coerce")
    return O


def _debt_orders(E: Engine) -> pd.DataFrame:
    O = _order_totals(E)
    keep = O["status"] != "cancelled"
    if "_pay" in O:
        keep &= O["_pay"] != "cod"
    if "channel" in O:
        keep &= ~O["channel"].map(lambda v: bool(re.search(MARKETPLACE, fold(v))) if isinstance(v, str) else False)
    return O[keep]


def debt_by_order(E: Engine, X: dt.date) -> pd.DataFrame:
    """Outstanding amount of every debt-eligible order at the end of day X (RB §4)."""
    from .domain import debt_at
    R = debt_at(E.B, X)
    if R is not None:   # debt book + instalment contracts (RB §6: debt questions include instalments)
        return R
    O = _debt_orders(E)
    O = O[O["_d"] <= pd.Timestamp(X)]
    P = E.B.payments
    if P is not None and "pay_ts" in P and P["pay_ts"].notna().any():
        Pd = P[pd.to_datetime(P["pay_ts"]).dt.normalize() <= pd.Timestamp(X)]
        paid = Pd.groupby("order_id")["amount"].sum()
        O = O.assign(_paid=O["order_id"].map(paid).fillna(0.0))
    elif "debt" in O and O["debt"].notna().any():
        end = min(E.B.data_end or E.today, E.today)
        if X < end:
            raise NotSupported("debt as of a past day without dated payments")
        O = O.assign(_paid=O["_total"] - pd.to_numeric(O["debt"], errors="coerce").fillna(0))
    elif "paid" in O:
        end = min(E.B.data_end or E.today, E.today)
        if X < end:
            raise NotSupported("debt as of a past day without dated payments")
        O = O.assign(_paid=pd.to_numeric(O["paid"], errors="coerce").fillna(0))
    else:
        E.absent("debt", "Dữ liệu không ghi công nợ")
    O = O.assign(_debt=(O["_total"] - O["_paid"]).round(6))
    return O[O["_debt"] > 0.5]


def debt_total(E, X, min_age=None, max_age=None):
    D = debt_by_order(E, X)
    if min_age is not None or max_age is not None:
        age = (pd.Timestamp(X) - D["_d"]).dt.days
        m = pd.Series(True, index=D.index)
        if min_age is not None:
            m &= age >= min_age
        if max_age is not None:
            m &= age <= max_age
        D = D[m]
    v = float(D["_debt"].sum())
    E.trace.append({"fn": "library_ext.debt_total", "inputs": {"date": str(X), "min_age": min_age, "max_age": max_age},
                    "output": v})
    return v


def debt_by_customer(E, X):
    D = debt_by_order(E, X)
    D = D[D["cust_key"].notna()]
    s = D.groupby("cust_key")["_debt"].sum()
    items = sorted(((k, float(v)) for k, v in s.items() if v > 0.5), key=lambda kv: (-kv[1], str(kv[0])))
    E.trace.append({"fn": "library_ext.debt_by_customer", "inputs": {"date": str(X)},
                    "output": [[E.display("customer", k), v] for k, v in items[:10]]})
    return items


def new_debt_and_repaid(E, a, b, customers=None):
    """Nợ thêm / trả nợ in [a, b] (RB §4). Only orders recorded as 'ghi nợ'."""
    from .domain import debt_flow
    r = debt_flow(E.B, a, b, customers)
    if r is not None:
        E.trace.append({"fn": "domain.debt_flow", "inputs": {"start": str(a), "end": str(b)}, "output": list(r)})
        return r
    O = _order_totals(E)
    O = O[O["status"] != "cancelled"]
    if "_pay" in O and (O["_pay"] == "debt").any():
        O = O[O["_pay"] == "debt"]
    else:
        raise NotSupported("cannot identify debt orders")
    if customers:
        O = O[O["cust_key"].isin(customers)]
    P = E.B.payments
    if P is None or "pay_ts" not in P:
        raise NotSupported("no dated payments")
    P = P[P["order_id"].isin(O["order_id"])].copy()
    P["_pd"] = pd.to_datetime(P["pay_ts"]).dt.normalize()
    od = O.set_index("order_id")["_d"]
    P["_od"] = P["order_id"].map(od)
    same_day = P[P["_pd"] == P["_od"]].groupby("order_id")["amount"].sum()
    inper = O[(O["_d"] >= pd.Timestamp(a)) & (O["_d"] <= pd.Timestamp(b))]
    new = float((inper["_total"] - inper["order_id"].map(same_day).fillna(0)).clip(lower=0).sum())
    rep = P[(P["_pd"] > P["_od"]) & (P["_pd"] >= pd.Timestamp(a)) & (P["_pd"] <= pd.Timestamp(b))]
    repaid = float(rep["amount"].sum())
    E.trace.append({"fn": "library_ext.new_debt_and_repaid", "inputs": {"start": str(a), "end": str(b)},
                    "output": [new, repaid]})
    return new, repaid


# =============================================================================== purchases (§5)
def _pur(E):
    PL = E.B.extra.get("pur_lines")
    H = E.B.extra.get("pur_heads")
    if PL is None and H is None:
        E.absent("purchase", "Dữ liệu không ghi nhập hàng")
    return PL, H


def purchase_value(E, a, b, by_supplier=False, count=False):
    PL, H = _pur(E)
    if H is not None and "total" in H and H["total"].notna().any() and not count:
        df = H[~H["cancelled"]]
        df = df[[d is not None and a <= d <= b for d in df["date"]]]
        col = "total"
    elif PL is not None:
        df = PL[~PL["cancelled"]]
        df = df[[d is not None and a <= d <= b for d in df["date"]]]
        col = "amount"
    else:
        df = H[~H["cancelled"]]
        df = df[[d is not None and a <= d <= b for d in df["date"]]]
        col = None
    if by_supplier:
        if "supplier_name" not in df or df["supplier_name"].isna().all():
            if H is not None and "supplier_name" in H and PL is not None and "pur_id" in PL:
                pass
            E.absent("purchase", "Dữ liệu không ghi nhà cung cấp")
        if count:
            s = df.groupby("supplier_name")["pur_id"].nunique() if "pur_id" in df else df.groupby("supplier_name").size()
        else:
            s = df.groupby("supplier_name")[col].sum()
        items = sorted(((k, float(v)) for k, v in s.items()), key=lambda kv: (-kv[1], str(kv[0])))
        E.trace.append({"fn": "library_ext.purchase_value", "inputs": {"start": str(a), "end": str(b), "by": "supplier"},
                        "output": items[:5]})
        return items
    v = float(df[col].fillna(0).sum())
    E.trace.append({"fn": "library_ext.purchase_value", "inputs": {"start": str(a), "end": str(b)}, "output": v})
    return v


def avg_purchase_price(E, a, b, products, unit=None):
    PL, _ = _pur(E)
    if PL is None:
        E.absent("purchase", "Dữ liệu không ghi chi tiết nhập hàng")
    df = PL[(~PL["cancelled"]) & PL["prod_key"].isin(products)]
    df = df[[d is not None and a <= d <= b for d in df["date"]]]
    if unit and "unit" in df:
        du = df[df["unit"].map(lambda u: fold(u) == fold(unit) if isinstance(u, str) else False)]
        if len(du):
            df = du
    if df.empty or df["qty"].fillna(0).sum() == 0:
        raise NotSupported("Không có phiếu nhập mặt hàng này trong kỳ")
    v = float(df["amount"].fillna(0).sum() / df["qty"].fillna(0).sum())
    E.trace.append({"fn": "library_ext.avg_purchase_price", "inputs": {"start": str(a), "end": str(b),
                    "products": list(products), "unit": unit}, "output": v})
    return v


def factor_for(E, prod_key, unit):
    if not unit:
        return 1.0
    fac = E.B.extra.get("factors", {})
    f = fac.get((prod_key, fold(unit)))
    if f:
        return f
    bu = E.B.extra.get("base_unit", {}).get(prod_key)
    if bu and fold(bu) == fold(unit):
        return 1.0
    return None


def purchase_minus_sales(E, a, b, products, unit=None):
    PL, _ = _pur(E)
    if PL is None:
        E.absent("purchase", "Dữ liệu không ghi chi tiết nhập hàng")
    df = PL[(~PL["cancelled"]) & PL["prod_key"].isin(products)]
    df = df[[d is not None and a <= d <= b for d in df["date"]]]
    pin = float(df["qty_base"].fillna(0).sum())
    sold = E.frame(a, b, {"products": list(products)})
    pout = float(sold["qty_base"].fillna(0).sum())
    f = factor_for(E, list(products)[0], unit) or 1.0
    v = (pin - pout) / f
    E.trace.append({"fn": "library_ext.purchase_minus_sales", "inputs": {"start": str(a), "end": str(b),
                    "products": list(products), "unit": unit}, "output": v})
    return v


def purchase_quantity(E, a, b, products, unit=None):
    PL, _ = _pur(E)
    if PL is None:
        E.absent("purchase", "Dữ liệu không ghi chi tiết nhập hàng")
    df = PL[(~PL["cancelled"]) & PL["prod_key"].isin(products)]
    df = df[[d is not None and a <= d <= b for d in df["date"]]]
    if "qty_base" not in df:
        raise NotSupported("Không có số lượng nhập quy đổi")
    total = 0.0
    for product in products:
        factor = factor_for(E, product, unit)
        if factor is None:
            raise NotSupported("Không có quy đổi đơn vị nhập được hỏi")
        total += float(df.loc[df["prod_key"] == product, "qty_base"].fillna(0).sum()) / factor
    E.trace.append({"fn": "library_ext.purchase_quantity", "inputs": {"start": str(a), "end": str(b),
                    "products": list(products), "unit": unit}, "output": total})
    return total


# =============================================================================== price (§5)
def price_on(E, D, products, unit=None):
    """Unit price per *base unit* written on sales lines of day D, before line discount, all statuses."""
    L = E._lines()
    m = (L["_d"] == pd.Timestamp(D)) & L["prod_key"].isin(products)
    df = L[m]
    if df.empty or "unit_price" not in df:
        PH = E.B.extra.get("price_history")
        if PH is not None:
            h = PH[PH["prod_key"].isin(products) & PH["date"].map(lambda d: d is not None and d <= D)]
            if len(h):
                return float(h.sort_values("date").iloc[-1]["new"])
        raise NotSupported("Không có dòng bán mặt hàng này trong ngày")
    vals = []
    for p, u, k in zip(df["unit_price"], df.get("unit", [None] * len(df)), df["prod_key"]):
        if p is None or (isinstance(p, float) and np.isnan(p)):
            continue
        f = factor_for(E, k, u) or 1.0
        vals.append(p / f)
    if not vals:
        raise NotSupported("Không có đơn giá")
    v = float(pd.Series(vals).mode().iloc[0])
    f_ask = factor_for(E, list(products)[0], unit) if unit else 1.0
    if f_ask and f_ask != 1.0:
        v = v * f_ask
    E.trace.append({"fn": "library_ext.price_on", "inputs": {"date": str(D), "products": list(products), "unit": unit},
                    "output": v})
    return v


def price_effect(E, products, D, N):
    """Quantity (base unit) in N days from D vs N days before D (RB §5), valid orders, % change."""
    a1, b1 = D, D + dt.timedelta(days=N - 1)
    a0, b0 = D - dt.timedelta(days=N), D - dt.timedelta(days=1)
    b1 = min(b1, E.today)
    q1 = float(E.frame(a1, b1, {"products": list(products)})["qty_base"].fillna(0).sum())
    q0 = float(E.frame(a0, b0, {"products": list(products)})["qty_base"].fillna(0).sum())
    E.trace.append({"fn": "library_ext.price_effect", "inputs": {"products": list(products), "date": str(D), "n": N},
                    "output": [q1, q0]})
    if q0 == 0:
        raise NotSupported("Kỳ trước không bán được")
    return (q1 - q0) / q0 * 100.0


def first_increase_date(E, products, new_price=None):
    PH = E.B.extra.get("price_history")
    if PH is None:
        return None
    h = PH[PH["prod_key"].isin(products)].sort_values("date")
    prev = None
    for d, new, old in zip(h["date"], h["new"], h.get("old", [None] * len(h))):
        base = old if old is not None and not (isinstance(old, float) and np.isnan(old)) else prev
        if base is not None and new is not None and new > base and (new_price is None or abs(new - new_price) < 1):
            return d
        prev = new
    return None


_NEWPRICE = re.compile(r"\b(?:len gia|tang gia|doi gia|gia)\b[^0-9]{0,20}?(\d[\d.,]*)\s*(k|nghin|ngan|trieu|d|dong)?\b"
                       r"|\blen (\d[\d.,]*)\s*(k|nghin|ngan|trieu|d|dong)?\b")


def stated_new_price(norm: str) -> float | None:
    """The new price written in a price-increase question ("lên giá 3.200đ", "đổi giá từ 99.000đ lên 104.000đ")."""
    from .canon_readme import _money
    m = re.search(r"\blen (?:gia )?(\d[\d.,]*)\s*(k|nghin|ngan|trieu|d|dong)?\b", norm or "") or _NEWPRICE.search(norm or "")
    if not m:
        return None
    g = [x for x in m.groups() if x is not None]
    return _money(g[0] + (g[1] if len(g) > 1 else ""))


def price_change_date(B, products, price: float) -> dt.date | None:
    """Day the price of `products` changed to `price` (per base unit, or per any of the product's units)."""
    PH = B.extra.get("price_history")
    if PH is None or price is None:
        return None
    fac = B.extra.get("factors", {})
    cands = {price} | {price / f for (k, _u), f in fac.items() if k in products and f}
    h = PH[PH["prod_key"].isin(products)].sort_values("date")
    hits, prev = [], None
    for d, new in zip(h["date"], h["new"]):
        if new is not None and d is not None and any(abs(new - c) < 0.5 for c in cands):
            hits.append((prev is not None and new > prev, d))
        prev = new if new is not None else prev
    if not hits:
        return None
    ups = [d for up, d in hits if up]
    return min(ups) if ups else min(d for _, d in hits)


# =============================================================================== unsold (§5)
def unsold_items(E, a, b, active_only=False):
    L = E._lines()
    valid = L[L["valid"]]
    before = set(valid.loc[valid["_d"] < pd.Timestamp(a), "prod_key"].dropna())
    inper = set(valid.loc[(valid["_d"] >= pd.Timestamp(a)) & (valid["_d"] <= pd.Timestamp(b)), "prod_key"].dropna())
    names = dict(zip(L["prod_key"], L.get("prod_name", L["prod_key"])))
    out = sorted(k for k in before - inper if not (isinstance(names.get(k), str) and "phi phuc vu" in fold(names[k])))
    if active_only and E.B.products is not None and "active" in E.B.products:
        P = E.B.products
        act = {str(c).strip() for c, a_ in zip(P.get("prod_code", []), P["active"]) if str(a_).lower() in ("true", "1", "co")}
        if act:
            out = [k for k in out if k in act]
    E.trace.append({"fn": "library_ext.unsold_items", "inputs": {"start": str(a), "end": str(b)},
                    "output": [E.display("product", k) for k in out]})
    return out


# =============================================================================== stock (§5)
def stock_at(E, X, products=None):
    """Stock (base units) at end of day X per product: snapshot at data end rolled back by later movements."""
    LG = E.B.extra.get("stock_ledger")
    if LG is not None:  # exact: balance on the last movement up to the end of day X
        G = LG[LG["ts"] < pd.Timestamp(X) + pd.Timedelta(days=1)]
        last = G.groupby(["prod_key", "branch"], dropna=False).tail(1).groupby("prod_key")["bal"].sum()
        keys = products or sorted(set(LG["prod_key"]))
        res = {k: float(last.get(k, 0.0)) for k in keys if k in set(LG["prod_key"])}
        E.trace.append({"fn": "library_ext.stock_at(ledger)", "inputs": {"date": str(X), "products": products},
                        "output": {E.display("product", k): v for k, v in list(res.items())[:10]}})
        return res
    ST = E.B.extra.get("stock_snapshot")
    if ST is None:
        from . import lots as _lots
        if _lots.lot_book(E.B) is not None:
            # no stock table, but every purchase line is a lot (pharmacies): stock = what the lots still hold
            R = _lots.remaining(E.B, X).groupby("prod_key")["left"].sum()
            keys = products or list(R.index)
            res = {k: float(R[k]) for k in keys if k in R.index}
            E.trace.append({"fn": "library_ext.stock_at(lots)", "inputs": {"date": str(X), "products": products},
                            "output": {E.display("product", k): v for k, v in list(res.items())[:10]}})
            return res
        E.absent("stock", "Dữ liệu không ghi tồn kho")
    snap = ST.groupby("prod_key")["stock"].sum()
    end = E.B.data_end
    res = {}
    keys = products or list(snap.index)
    PL = E.B.extra.get("pur_lines")
    L = E._lines()
    for k in keys:
        if k not in snap:
            continue
        s = float(snap[k])
        if end and X < end:
            sold = L[(L["prod_key"] == k) & L["valid"] & (L["_d"] > pd.Timestamp(X)) & (L["_d"] <= pd.Timestamp(end))]
            s += float(sold["qty_base"].fillna(0).sum())
            if PL is not None:
                p = PL[(PL["prod_key"] == k) & (~PL["cancelled"])]
                p = p[[d is not None and X < d <= end for d in p["date"]]]
                s -= float(p["qty_base"].fillna(0).sum())
        res[k] = s
    E.trace.append({"fn": "library_ext.stock_at", "inputs": {"date": str(X), "products": products},
                    "output": {E.display("product", k): v for k, v in list(res.items())[:10]}})
    return res
