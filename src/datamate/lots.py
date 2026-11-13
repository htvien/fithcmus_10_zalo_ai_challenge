"""Lots and expiry dates (rulebook "Hàng hết hạn trong N ngày tới", "Lô gần hết hạn nhất của một thuốc").

A lot is one purchase line with a lot code and an expiry date (README: "mỗi dòng nhập là một lô"). Its stock at the
end of day D is the quantity received (base units) minus what orders dated <= D took from it (order-lot table), plus
what customers returned to it ("hàng khách trả về lại lô đã bán"). Its capital is that remainder at the lot's own
purchase cost per base unit, not at the average cost.

The book is checked against the shop's own stock figure (ledger or snapshot) at the last data day: when the lot
remainders do not add up to the recorded stock, the lot operations are not used (NotSupported) instead of guessing.
"""
from __future__ import annotations

import datetime as dt
import re

import pandas as pd

from . import schema as S
from .parse import to_number


def _col(cols, *pats):
    for p in pats:
        for c in cols:
            if re.search(p, S.colkey(c)):
                return c
    return None


def _lot_master(B) -> pd.DataFrame | None:
    LT = B.extra.get("lot_table")
    PL = B.extra.get("pur_lines")
    src = LT if LT is not None and "expiry" in LT else PL
    if src is None or "lot" not in src or "expiry" not in src:
        return None
    M = src[src["lot"].notna() & src["expiry"].notna()].copy()
    if M.empty:
        return None
    M["lot"] = M["lot"].astype(str).str.strip()
    # money paid for each lot's purchase line (keyed by lot code, else by purchase id + product); divided by the
    # lot's base quantity it gives the lot's own cost per base unit
    money = {}
    if PL is not None:
        amt = pd.to_numeric(PL["amount"], errors="coerce") if "amount" in PL else pd.Series([float("nan")] * len(PL), index=PL.index)
        if "price" in PL and "qty" in PL:
            amt = amt.fillna(pd.to_numeric(PL["price"], errors="coerce") * pd.to_numeric(PL["qty"], errors="coerce"))
        for lot, pid, pk, a_ in zip(PL.get("lot", [None] * len(PL)), PL.get("pur_id", [None] * len(PL)), PL["prod_key"], amt):
            if pd.isna(a_) or a_ <= 0:
                continue
            if isinstance(lot, str) and lot.strip():
                money.setdefault(lot.strip(), float(a_))
            money.setdefault((pid, pk), float(a_))
    # a lot can appear twice (purchase line in purchase units + lot row in base units): merge per lot code
    num = lambda c: pd.to_numeric(M[c], errors="coerce") if c in M else pd.Series([float("nan")] * len(M), index=M.index)  # noqa: E731
    M = M.assign(_qb=num("qty_base"), _amt=num("amount"), _pr=num("price"),
                 _nounit=M["unit"].isna() if "unit" in M else True)
    g = M.groupby("lot", sort=False)
    A = pd.DataFrame({"prod_key": g["prod_key"].first(), "expiry": g["expiry"].first(), "qty_in": g["_qb"].max(),
                      "amt": g["_amt"].max(), "pid": g["pur_id"].first() if "pur_id" in M else None})
    base_price = M[M["_nounit"] & M["_pr"].notna()].groupby("lot")["_pr"].first()   # lot rows price base units
    def uc(lot, a_, q, pid, pk):
        a_ = a_ if pd.notna(a_) else money.get(lot, money.get((pid, pk)))
        if a_ is not None and q and q > 0:
            return a_ / q
        return base_price.get(lot)
    A["unit_cost"] = [uc(*x) for x in zip(A.index, A["amt"], A["qty_in"], A["pid"], A["prod_key"])]
    A["qty_in"] = A["qty_in"].fillna(0.0)
    M = A.reset_index()
    return M[["lot", "prod_key", "expiry", "qty_in", "unit_cost"]].reset_index(drop=True)


def _lot_moves(B) -> pd.DataFrame | None:
    parts = []
    for t in B.extra.get("order_lots", []) or []:
        cols = list(t.df.columns)
        oc = _col(cols, r"^ma (hoa don|don|hd)$", r"hoa don$", r"^ma don hang$")
        lc = _col(cols, r"^ma lo$", r"^lo$", r"^so lo$")
        rq = _col(cols, r"\btra\b")
        qc = next((c for c in cols if c not in (rq,) and re.search(r"quy doi|quy ra|co ban|^sl|so luong", S.colkey(c))), None)
        if not (oc and lc and qc):
            continue
        parts.append(pd.DataFrame({"order_id": t.df[oc].astype(str).str.strip(), "lot": t.df[lc].astype(str).str.strip(),
                                   "out": [to_number(v) or 0.0 for v in t.df[qc]],
                                   "back": [to_number(v) or 0.0 for v in t.df[rq]] if rq else 0.0}))
    if not parts:
        return None
    MV = pd.concat(parts, ignore_index=True)
    O = B.orders
    if O is None or "order_id" not in O:
        return None
    dates = dict(zip(O["order_id"].astype(str), pd.to_datetime(O["date"], errors="coerce")))
    MV["_d"] = MV["order_id"].map(dates)
    st = dict(zip(O["order_id"].astype(str), O["status"])) if "status" in O else {}
    MV["cancelled"] = MV["order_id"].map(lambda o: st.get(o) == "cancelled")
    return MV


def lot_book(B):
    """(lots, moves) cached on the business, or None when the shop has no usable lot records."""
    if "_lot_book" in B.extra:
        return B.extra["_lot_book"]
    out = None
    M, MV = _lot_master(B), _lot_moves(B)
    if M is not None and MV is not None:
        out = (M, MV[~MV["cancelled"]])
    B.extra["_lot_book"] = out
    return out


def remaining(B, X: dt.date) -> pd.DataFrame:
    book = lot_book(B)
    if book is None:
        raise ValueError("no lot book")
    M, MV = book
    mv = MV[MV["_d"] <= pd.Timestamp(X)]
    net = (mv.groupby("lot")["out"].sum() - mv.groupby("lot")["back"].sum()).reindex(M["lot"]).fillna(0.0).values
    R = M.copy()
    R["left"] = R["qty_in"] - net
    return R


def check_against_stock(E) -> float | None:
    """Share of products whose lot remainders at the last data day equal the recorded stock (None: no stock)."""
    from .library_ext import stock_at
    B = E.B
    if B.data_end is None:
        return None
    try:
        st = stock_at(E, B.data_end)
    except Exception:
        return None
    R = remaining(B, B.data_end).groupby("prod_key")["left"].sum()
    keys = [k for k in st if k in R.index]
    if not keys:
        return None
    return sum(abs(st[k] - R[k]) < 0.5 for k in keys) / len(keys)


def _book_or_raise(E):
    from .library import NotSupported
    if lot_book(E.B) is None:
        E.absent("lots", "Dữ liệu không ghi lô, hạn dùng")
    share = check_against_stock(E)
    if share is not None and share < 0.95:
        raise NotSupported(f"lot remainders do not match recorded stock ({share:.2f})")


def lots_op(ir: dict, E) -> dict:
    """op "lots": mode earliest | list | n_products | n_lots | value; date = the day D the stock is taken;
    start / end = expiry window (inclusive), or n = days ahead (D .. D + n)."""
    from .library import NotSupported
    from .library import money
    _book_or_raise(E)
    D = min(dt.date.fromisoformat(ir["date"]), E.today) if ir.get("date") else E.today
    R = remaining(E.B, D)
    R = R[R["left"] > 0.5]
    mode = ir.get("mode", "list")
    if mode == "earliest":
        prods = ir.get("products") or []
        S_ = R[R["prod_key"].isin(prods) & R["expiry"].map(lambda d: d is not None and d >= D)]
        if S_.empty:
            raise NotSupported("Mặt hàng không còn lô chưa hết hạn")
        out = min(S_["expiry"]).isoformat()
        E.trace.append({"fn": "lots.earliest", "inputs": {"date": str(D), "products": prods}, "output": out})
        return {"type": "date", "answer": out}
    a = dt.date.fromisoformat(ir["start"]) if ir.get("start") else D
    b = dt.date.fromisoformat(ir["end"]) if ir.get("end") else (D + dt.timedelta(days=int(ir["n"])) if ir.get("n") else None)
    if b is None:
        raise NotSupported("no expiry window")
    W = R[R["expiry"].map(lambda d: d is not None and a <= d <= b)]
    if ir.get("products"):
        W = W[W["prod_key"].isin(ir["products"])]
    E.trace.append({"fn": "lots.window", "inputs": {"date": str(D), "start": str(a), "end": str(b), "mode": mode},
                    "output": {"lots": len(W), "products": W["prod_key"].nunique()}})
    if mode == "n_lots":
        return {"type": "number", "answer": int(len(W))}
    if mode == "n_products":
        return {"type": "number", "answer": int(W["prod_key"].nunique())}
    if mode == "value":
        if W["unit_cost"].isna().any():
            raise NotSupported("lot cost missing")
        return {"type": "number", "answer": money(float((W["left"] * W["unit_cost"]).sum()))}
    first = W.groupby("prod_key")["expiry"].min().reset_index().sort_values(["expiry", "prod_key"])
    return {"type": "list", "answer": [E.display("product", k) for k in first["prod_key"]]}
