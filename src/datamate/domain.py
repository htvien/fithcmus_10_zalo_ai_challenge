"""Industry ledgers of the rulebook §6 (phone shops, repair shops, mother-and-baby shops, building materials):
trade-ins, what the customer pays, instalment contracts, the debt book, warranty visits, phones by brand and model
line, repair jobs and plates, delivery trips, voucher / points / shipping, new members, net profit.

`prepare(B)` turns the side tables the canonical layer already classified (roles tradein, debt_book, instalments,
warranty, deliveries, expenses ...) into small frames on B.extra. It runs after the sales layer and never changes
it. Each frame is checked against the shop's own figures where the files allow it (trade-in: "Khách trả" =
goods - discount - trade-in), and the result is kept in B.extra["checks"].

Operations (registered in execute.EXT_OPS): tradein, instalments, warranty, phones, deliveries, adjust, members,
repairs. Every one reads only data and the rulebook definition; no question or business identifier is used.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re

import pandas as pd

from . import schema as S
from .parse import is_blank, to_date, to_number
from .text import fold, key


# =============================================================================== helpers
def _oid(v) -> str | None:
    """Order reference as written anywhere ('30', '30.0', 'STT 30', 'HĐ 0030') -> '30'."""
    if is_blank(v):
        return None
    s = str(v).strip()
    m = re.search(r"(\d+(?:\.0+)?)\s*$", s) or re.search(r"(\d+)", s)
    if not m:
        return fold(s)
    t = m.group(1)
    t = t.split(".")[0] if re.fullmatch(r"\d+\.0+", t) else t
    return t.lstrip("0") or "0"


def _order_index(B) -> dict:
    O = B.orders
    if O is None or "order_id" not in O:
        return {}
    return {_oid(o): o for o in O["order_id"]}


def _col(df, *pats):
    for p in pats:
        for c in df.columns:
            if re.search(p, S.colkey(c)):
                return c
    return None


def _ffill_group(df, head_col):
    """Rows of one record: the head row has `head_col`, continuation rows leave it blank."""
    g, cur = [], -1
    for v in df[head_col]:
        if not is_blank(v):
            cur += 1
        g.append(cur)
    return g


def _name_key(name):
    from .canon import is_walkin, strip_phone
    if is_walkin(name):
        return None
    return "name:" + key(strip_phone(name))


def _year_hint(B):
    return (B.data_end or dt.date.today()).year


def _d(v, B):
    return to_date(v, _year_hint(B))


def _absent(E, what):
    from .library import Unanswerable
    raise Unanswerable(f"Dữ liệu không ghi {what}")


# =============================================================================== prepare
def prepare(B) -> None:
    B.extra.setdefault("checks", {})
    for f in (_tradein, _debt_records, _warranty, _deliveries, _members, _catalogue_attrs, _repairs, _debt_terms):
        try:
            f(B)
        except Exception as e:  # a side ledger must never break the sales layer
            B.warnings.append(f"domain.{f.__name__} failed: {e!r}")


def _tradein(B):
    """Order-level trade-in amount: a column of the sales book, or a trade-in book that names the order."""
    O, L = B.orders, B.lines
    if O is None:
        return
    amt = {}
    if L is not None and "trade_in" in L and L["trade_in"].notna().any():
        for o, v in zip(L["order_id"], L["trade_in"]):
            x = to_number(v)
            if x is not None and o not in amt:
                amt[o] = abs(x)
    idx = _order_index(B)
    book = {}
    for t in B.extra.get("tradein", []) or []:
        df = t.df
        a = _col(df, r"^gia thu$", r"gia thu", r"tien thu", r"^gia$", r"thanh tien")
        r = _col(df, r"tru vao", r"stt so ban", r"so don", r"ma don", r"^stt$", r"don ban")
        if a is None or r is None:
            continue
        for ref, v in zip(df[r], df[a]):
            o, x = idx.get(_oid(ref)), to_number(v)
            if o is not None and x is not None:
                book[o] = book.get(o, 0.0) + abs(x)
    amt = amt or book   # the sales-book column wins; the trade-in book is used when the sales book has none
    if not amt:
        return
    O["trade_in"] = O["order_id"].map(amt).fillna(0.0)
    B.caps.add("trade_in")
    # the shop's own figure: what the customer paid = goods - order discount - trade-in (README of phone shops)
    if "paid" in O and "line_goods" in O:
        pay = O["line_goods"].fillna(0) - O.get("order_disc", pd.Series(0.0, index=O.index)).fillna(0) - O["trade_in"]
        ok = (pay - pd.to_numeric(O["paid"], errors="coerce")).abs() < 0.5
        B.extra["checks"]["tradein_paid_match"] = float(ok.mean())


def _debt_records(B):
    """Debt book + instalment contracts -> records (one per order owing money) and dated payments."""
    recs, pays = [], []
    idx = _order_index(B)
    O = B.orders
    ocust = dict(zip(O["order_id"], O["cust_key"])) if O is not None and "cust_key" in O else {}
    odate = dict(zip(O["order_id"], O["date"])) if O is not None and "date" in O else {}
    for t in B.extra.get("debt_book", []) or []:
        df = t.df.reset_index(drop=True)
        dcol = _col(df, r"^ngay( mua| ban| ghi)?$")
        owe = _col(df, r"^no$", r"so no", r"con no", r"tien no")
        pc = _col(df, r"da tra", r"tien tra", r"so tien tra")
        pd_ = _col(df, r"ngay tra")
        cc = _col(df, r"^khach", r"ten khach")
        note = _col(df, r"ghi chu", r"stt", r"so don", r"ma don")
        if dcol is None or owe is None:
            continue
        g = _ffill_group(df, dcol)
        for gi in sorted(set(g)):
            if gi < 0:
                continue
            rows = df[[x == gi for x in g]]
            h = rows.iloc[0]
            o = idx.get(_oid(h[note])) if note else None
            rid = f"debt:{t.name}:{gi}"
            recs.append({"rid": rid, "kind": "debt", "order_id": o, "date": _d(h[dcol], B) or odate.get(o),
                         "cust_key": ocust.get(o) or _name_key(h[cc] if cc else None),
                         "cust_disp": None if cc is None or is_blank(h[cc]) else str(h[cc]).strip(),
                         "owed": to_number(h[owe]) or 0.0})
            if pc:
                for _, r in rows.iterrows():
                    x, d = to_number(r[pc]), _d(r[pd_], B) if pd_ else None
                    if x:
                        pays.append({"rid": rid, "date": d, "amount": float(x)})
    contracts = []
    for t in B.extra.get("instalments", []) or []:
        df = t.df.reset_index(drop=True)
        dcol = _col(df, r"^ngay( mua)?$")
        ref = _col(df, r"^stt$", r"so don", r"ma don", r"stt so ban")
        price = _col(df, r"^gia$", r"gia ban", r"tong tien", r"gia may")
        pre = _col(df, r"tra truoc")
        nk = _col(df, r"so ky")
        mon = _col(df, r"gop thang", r"gop moi thang", r"tien gop")
        due = _col(df, r"han gop", r"ngay han")
        pdc = _col(df, r"ngay gop")
        pa = _col(df, r"da gop", r"so tien gop")
        cc = _col(df, r"^khach", r"ten khach")
        if None in (dcol, price, nk, mon):
            continue
        g = _ffill_group(df, dcol)
        for gi in sorted(set(g)):
            if gi < 0:
                continue
            rows = df[[x == gi for x in g]]
            h = rows.iloc[0]
            o = idx.get(_oid(h[ref])) if ref else None
            rid = f"inst:{t.name}:{gi}"
            pr, pp = to_number(h[price]) or 0.0, (to_number(h[pre]) or 0.0) if pre else 0.0
            c = {"rid": rid, "kind": "instalment", "order_id": o, "date": _d(h[dcol], B) or odate.get(o),
                 "cust_key": ocust.get(o) or _name_key(h[cc] if cc else None),
                 "cust_disp": None if cc is None or is_blank(h[cc]) else str(h[cc]).strip(),
                 "owed": pr - pp, "n": int(to_number(h[nk]) or 0), "monthly": to_number(h[mon]) or 0.0,
                 "due_day": int(to_number(h[due]) or 0) if due else 0}
            recs.append({k: c[k] for k in ("rid", "kind", "order_id", "date", "cust_key", "cust_disp", "owed")})
            contracts.append(c)
            if pa:
                for _, r in rows.iterrows():
                    x, d = to_number(r[pa]), _d(r[pdc], B) if pdc else None
                    if x:
                        pays.append({"rid": rid, "date": d, "amount": float(x)})
    if recs:
        R = pd.DataFrame(recs)
        st = dict(zip(O["order_id"], O["status"])) if O is not None else {}
        R = R[R["order_id"].map(lambda o: st.get(o) != "cancelled")]   # RB §4: cancelled orders never owe
        B.extra["debt_records"] = R.reset_index(drop=True)
        B.extra["debt_payments"] = pd.DataFrame(pays, columns=["rid", "date", "amount"])
        B.caps.add("debt_records")
    if contracts:
        B.extra["instalment_contracts"] = pd.DataFrame(contracts)


def _warranty(B):
    rows = []
    for t in B.extra.get("warranty", []) or []:
        df = t.df
        dc = _col(df, r"^ngay nhan$", r"ngay nhan", r"^ngay$")
        mc = _col(df, r"^may$", r"dong may", r"ten may")
        ic = _col(df, r"imei")
        if dc is None:
            continue
        for _, r in df.iterrows():
            d = _d(r[dc], B)
            if d is None:
                continue
            rows.append({"date": d, "line": None if mc is None or is_blank(r[mc]) else str(r[mc]).strip(),
                         "imei": None if ic is None or is_blank(r[ic]) else re.sub(r"\D", "", str(r[ic]))})
    if rows:
        B.extra["warranty_visits"] = pd.DataFrame(rows)
        B.caps.add("warranty")


def _deliveries(B):
    rows = []
    idx = _order_index(B)
    for t in B.extra.get("deliveries", []) or []:
        df = t.df
        oc = _col(df, r"^so don$", r"ma don", r"so don", r"^don$")
        tc = _col(df, r"luot giao", r"lan giao", r"^dot")
        dc = _col(df, r"thoi gian giao", r"ngay giao", r"^ngay$", r"thoi gian")
        qc = _col(df, r"so luong giao", r"sl giao", r"so luong")
        pc = _col(df, r"hang hoa", r"ten hang", r"^hang$", r"san pham")
        if oc is None or dc is None:
            continue
        for _, r in df.iterrows():
            rows.append({"order_id": idx.get(_oid(r[oc])), "trip": None if tc is None else _oid(r[tc]),
                         "date": _d(r[dc], B), "qty": to_number(r[qc]) if qc else None,
                         "prod": None if pc is None or is_blank(r[pc]) else str(r[pc]).strip()})
    if rows:
        D = pd.DataFrame(rows)
        D = D[D["order_id"].notna() & D["date"].notna()]
        B.extra["delivery_rows"] = D.reset_index(drop=True)
        B.caps.add("deliveries")


def _debt_terms(B):
    """Due-date book of credit sales ("Ngày phải trả", "Kỳ hạn" days from the order day; README of hardware shops)."""
    rows = []
    idx = _order_index(B)
    O = B.orders
    od = dict(zip(O["order_id"], O["_d"])) if O is not None and "_d" in O else {}
    for t in B.extra.get("debt_terms", []) or []:
        df = t.df
        oc = _col(df, r"ma don", r"so don", r"so hoa don", r"^don$", r"hoa don")
        dc = _col(df, r"ngay phai tra", r"han thanh toan", r"han tra", r"ngay den han")
        kc = _col(df, r"ky han", r"so ngay duoc no", r"han no")
        if oc is None or (dc is None and kc is None):
            continue
        for _, r in df.iterrows():
            o = idx.get(_oid(r[oc]))
            if o is None:
                continue
            due = _d(r[dc], B) if dc is not None else None
            if due is None and kc is not None and to_number(r[kc]) is not None and o in od and pd.notna(od[o]):
                due = (od[o] + pd.Timedelta(days=int(to_number(r[kc])))).date()
            if due is not None:
                rows.append({"order_id": o, "due": due})
    if rows:
        B.extra["due_rows"] = pd.DataFrame(rows).drop_duplicates("order_id").reset_index(drop=True)
        B.caps.add("debt_terms")


def debt_due_op(ir, E) -> dict:
    """Credit orders by due date, among orders placed (not cancelled) up to today: mode in_period (due date inside
    the period) | after (due date later than today; due today does not count) | by (due up to today)."""
    D = E.B.extra.get("due_rows")
    if D is None:
        _absent(E, "ngày phải trả")
    O = E.B.orders
    od = dict(zip(O["order_id"], O["_d"]))
    st = dict(zip(O["order_id"], O["status"]))
    X = pd.Timestamp(E.today)
    D = D[D["order_id"].map(lambda o: o in od and od[o] <= X and st.get(o) != "cancelled")]
    mode = ir.get("mode", "in_period")
    if mode == "in_period":
        from .period import resolve
        a, b = resolve(ir["period"], E.today, E.cal)   # a due-date window may lie after today
        n = int(D["due"].map(lambda d: a <= d <= b).sum())
    elif mode == "after":
        n = int(D["due"].map(lambda d: d > E.today).sum())
    elif mode == "by":
        n = int(D["due"].map(lambda d: d <= E.today).sum())
    else:
        from .library import NotSupported
        raise NotSupported(mode)
    E.trace.append({"fn": "domain.debt_due", "inputs": {"mode": mode, "today": str(E.today), "period": ir.get("period")},
                    "output": n})
    return {"type": "number", "answer": n}


def _members(B):
    """Registration day of member customers (customer list with 'Ngày đăng ký')."""
    C = B.customers
    if C is not None and "reg_date" in C and C["reg_date"].notna().any():
        M = pd.DataFrame({"name": C.get("cust_name"), "reg": [_d(v, B) for v in C["reg_date"]]})
        B.extra["members"] = M[M["reg"].notna()].reset_index(drop=True)
        B.caps.add("members")
        return
    for t in B.extra.get("customers", []) or []:
        df = t.df
        rc = _col(df, r"ngay dang ky", r"ngay tham gia", r"ngay lam the", r"ngay dang ki")
        nc = _col(df, r"^ten( kh| khach| khach hang)?$", r"ho ten", r"khach")
        if rc is None:
            continue
        rows = [{"name": None if nc is None else r[nc], "reg": _d(r[rc], B)} for _, r in df.iterrows()]
        M = pd.DataFrame(rows)
        B.extra["members"] = M[M["reg"].notna()].reset_index(drop=True)
        B.caps.add("members")
        return


def _repairs(B):
    """Repair slips (one row = one slip, rulebook §6 Sửa xe) with plate, model line and the "Làm gì" cell, and
    the mechanics' commission rates."""
    if not B.extra.get("service_ledger"):
        return
    rows = []
    for t in B.extra.get("lines", []) or []:
        df = t.df
        jc, pc, lc = _col(df, r"cong viec", r"lam gi"), _col(df, r"^bks$", r"bien so"), _col(df, r"dong xe")
        if jc is None:
            continue
        dc, ac, sc, nc = _col(df, r"^ngay$"), _col(df, r"thanh tien", r"^tien$"), _col(df, r"nhan vien", r"^tho$"), _col(df, r"ghi chu")
        for _, r in df.iterrows():
            d = _d(r[dc], B) if dc else None
            if d is None:
                continue
            rows.append({"date": d, "amount": to_number(r[ac]) if ac else None, "staff": None if sc is None else r[sc],
                         "note": None if nc is None else r[nc], "plate": None if pc is None else r[pc],
                         "car_line": None if lc is None else r[lc], "job": r[jc]})
    if not rows:
        return
    R = pd.DataFrame(rows)
    R["_d"] = pd.to_datetime(R["date"])
    R["_warr"] = [is_warranty_slip(n, x) for n, x in zip(R["note"], R["amount"])]
    B.extra["repair_slips"] = R
    rates = {}
    for t in B.extra.get("staff", []) or []:
        df = t.df
        nc, hc = _col(df, r"^ho ten$", r"ho va ten", r"^ten"), _col(df, r"hoa hong", r"phan tram")
        if nc is None or hc is None:
            continue
        for nm, v in zip(df[nc], df[hc]):
            x = to_number(v)
            if not is_blank(nm) and x is not None:
                rates[str(nm).strip()] = x / 100.0 if x > 1 else x
    if rates:
        B.extra["commission_rate"] = rates


def _catalogue_attrs(B):
    """Brand and number / size of the item list (mother-and-baby shops), keyed by the item key of the lines."""
    P = B.products
    if P is None or "prod_name" not in P:
        return
    code = "prod_code" in P and P["prod_code"].notna().any()
    for col, name in (("brand", "brand_of"), ("size", "size_of")):
        if col not in P or P[col].isna().all():
            continue
        mp = {}
        for c, nm, v in zip(P["prod_code"] if code else [None] * len(P), P["prod_name"], P[col]):
            if is_blank(v):
                continue
            k = c if code and not is_blank(c) else ("name:" + key(nm) if not is_blank(nm) else None)
            if k:
                mp[k] = str(v).strip()
        if mp:
            B.extra[name] = mp
            B.caps.add(col)


# =============================================================================== debt (debt book + instalments)
def debt_at(B, X: dt.date, kinds=("debt", "instalment")) -> pd.DataFrame | None:
    """Outstanding per record at the end of day X: columns order_id, cust_key, _d (Timestamp), _debt, kind."""
    R = B.extra.get("debt_records")
    if R is None:
        return None
    P = B.extra.get("debt_payments")
    R = R[R["kind"].isin(kinds) & R["date"].map(lambda d: d is not None and d <= X)]
    paid = P[P["date"].map(lambda d: d is not None and d <= X)].groupby("rid")["amount"].sum() if P is not None and len(P) else {}
    out = R.assign(_debt=(R["owed"] - R["rid"].map(paid).fillna(0.0)).round(6),
                   _d=pd.to_datetime(R["date"]))
    return out[out["_debt"] > 0.5]


def debt_flow(B, a, b, customers=None):
    """Nợ thêm / trả nợ in [a, b] from the debt book and instalment contracts (RB §4, §6 trả góp)."""
    R, P = B.extra.get("debt_records"), B.extra.get("debt_payments")
    if R is None:
        return None
    if customers:
        R = R[R["cust_key"].isin(customers)]
    P = P[P["rid"].isin(R["rid"])].copy() if P is not None else pd.DataFrame(columns=["rid", "date", "amount"])
    od = dict(zip(R["rid"], R["date"]))
    P["_od"] = P["rid"].map(od)
    same = P[P["date"] == P["_od"]].groupby("rid")["amount"].sum()
    inper = R[R["date"].map(lambda d: d is not None and a <= d <= b)]
    new = float((inper["owed"] - inper["rid"].map(same).fillna(0.0)).clip(lower=0).sum())
    rep = P[P["date"].map(lambda d: d is not None and a <= d <= b) & (P["date"] != P["_od"])]
    return new, float(rep["amount"].sum())


# =============================================================================== instalments
def _add_month(d: dt.date, k: int, day: int) -> dt.date:
    y, m = divmod(d.month - 1 + k, 12)
    y, m = d.year + y, m + 1
    return dt.date(y, m, min(max(day, 1), calendar.monthrange(y, m)[1]))


def schedule(c) -> list[tuple[dt.date, float]]:
    """(due date, amount) of every period: period 1 is due on day `due_day` of the month after the purchase."""
    n = int(c["n"] or 0)
    if n <= 0 or c["date"] is None:
        return []
    day = c["due_day"] or c["date"].day
    amts = [float(c["monthly"])] * n
    rest = float(c["owed"]) - float(c["monthly"]) * (n - 1)
    if abs(rest - c["monthly"]) > 0.5 and rest > 0:
        amts[-1] = rest   # the last period takes the rounding remainder
    return [(_add_month(c["date"], k + 1, day), amts[k]) for k in range(n)]


def instalments_op(ir, E) -> dict:
    """mode remaining | overdue | n_overdue_customers | n_due | n_customers at day `date` (default today)."""
    from .library import NotSupported, money
    B = E.B
    C = B.extra.get("instalment_contracts")
    if C is None:
        _absent(E, "sổ trả góp")
    X = min(dt.date.fromisoformat(ir["date"]), E.today) if ir.get("date") else E.today
    C = C[C["date"].map(lambda d: d is not None and d <= X)]
    R = B.extra.get("debt_records")
    C = C[C["rid"].isin(R["rid"])]   # cancelled orders dropped
    if ir.get("customers"):
        C = C[C["cust_key"].isin(ir["customers"])]
        if C.empty:
            raise NotSupported("customer has no instalment contract")
    P = B.extra.get("debt_payments")
    P = P[P["date"].map(lambda d: d is not None and d <= X)]
    paid = P.groupby("rid")["amount"].sum()
    mode = ir.get("mode", "remaining")
    per = []
    for _, c in C.iterrows():
        sch = schedule(c)
        pd_ = float(paid.get(c["rid"], 0.0))
        due_before = sum(a for d, a in sch if d < X)          # RB: due strictly before the day asked is overdue
        per.append({"cust": c["cust_key"], "remaining": max(0.0, float(c["owed"]) - pd_),
                    "overdue": max(0.0, due_before - pd_), "n_due": sum(1 for d, _ in sch if d <= X)})
    T = pd.DataFrame(per, columns=["cust", "remaining", "overdue", "n_due"])
    E.trace.append({"fn": "domain.instalments", "inputs": {"date": str(X), "mode": mode, "contracts": len(T)},
                    "output": {"remaining": float(T["remaining"].sum()), "overdue": float(T["overdue"].sum())}})
    if mode == "remaining":
        return {"type": "number", "answer": money(T["remaining"].sum())}
    if mode == "overdue":
        return {"type": "number", "answer": money(T["overdue"].sum())}
    if mode == "n_overdue_customers":
        return {"type": "number", "answer": int(T.loc[T["overdue"] > 0.5, "cust"].nunique())}
    if mode == "n_customers":
        return {"type": "number", "answer": int(T.loc[T["remaining"] > 0.5, "cust"].nunique())}
    if mode == "n_due":
        return {"type": "number", "answer": int(T["n_due"].sum())}
    raise NotSupported(mode)


# =============================================================================== trade-in / customer pays
def tradein_op(ir, E) -> dict:
    """mode total | n_orders | share_orders | pays_total | pays_avg over valid orders of the period (RB §6)."""
    from .library import NotSupported, money, r2
    B = E.B
    O = B.orders
    if O is None or "trade_in" not in O:
        _absent(E, "tiền thu máy cũ")
    a, b = E.period(ir["period"])
    chk = B.extra.get("checks", {}).get("tradein_paid_match")
    if chk is not None and chk < 0.95:
        raise NotSupported(f"trade-in does not reconcile with the paid amounts ({chk:.2f})")
    m = (O["_d"] >= pd.Timestamp(a)) & (O["_d"] <= pd.Timestamp(b)) & O["valid"]
    W = O[m]
    if ir.get("customers"):
        W = W[W["cust_key"].isin(ir["customers"])]
    mode = ir.get("mode", "total")
    ti = W["trade_in"].fillna(0.0)
    pays = W["line_goods"].fillna(0) - W.get("order_disc", pd.Series(0.0, index=W.index)).fillna(0) - ti
    E.trace.append({"fn": "domain.tradein", "inputs": {"start": str(a), "end": str(b), "mode": mode},
                    "output": {"orders": len(W), "tradein": float(ti.sum()), "pays": float(pays.sum())}})
    if mode == "total":
        return {"type": "number", "answer": money(ti.sum())}
    if mode == "n_orders":
        return {"type": "number", "answer": int((ti > 0).sum())}
    if mode == "share_orders":
        if len(W) == 0:
            raise NotSupported("no orders")
        return {"type": "percent", "answer": r2(100.0 * (ti > 0).sum() / len(W))}
    if mode == "pays_total":
        return {"type": "number", "answer": money(pays.sum())}
    if mode == "pays_avg":
        if len(W) == 0:
            raise NotSupported("no orders")
        return {"type": "number", "answer": money(pays.sum() / len(W))}
    raise NotSupported(mode)


# =============================================================================== phones
def is_machine(cat) -> bool:
    f = fold(cat) if isinstance(cat, str) else ""
    return bool(re.search(r"\bmay\b", f)) and "phu kien" not in f


def model_line(name: str) -> str:
    """RB: dòng máy = the part of the item name before the capacity '…GB'; no capacity: the whole name."""
    s = str(name).strip()
    m = re.search(r"\s+\d+\s*(gb|tb)\b", s, flags=re.I)
    return s[:m.start()].strip() if m else s


def expand_model_line(prods, B, norm: str):
    """RB §6 (phone shops): "<dòng máy>" without a capacity names every item of that line (new and used, every
    colour). A plan that picked only some of them gets the whole line. -> new product list or None."""
    if not prods or not norm or re.search(r"\b\d+\s*(gb|tb)\b", norm):
        return None
    disp = B.extra.get("prod_display", {}) or {}
    names = {p: (disp.get(p) or (str(p)[5:] if str(p).startswith("name:") else str(p))) for p in prods}
    lines = {model_line(n) for n in names.values()}
    if len(lines) != 1:
        return None
    line = next(iter(lines))
    if line == next(iter(names.values())) and len(names) == 1 and not re.search(r"\d+\s*(gb|tb)", line, re.I):
        return None   # the item has no capacity part: it is its own line
    if not re.search(r"(?<![a-z0-9])" + re.escape(fold(line)) + r"(?![a-z0-9])", fold(norm)):
        return None
    pool = set(disp) | set(B.lines["prod_key"].dropna().unique()) if B.lines is not None else set(disp)
    full = sorted(k for k in pool if model_line(disp.get(k) or (str(k)[5:] if str(k).startswith("name:") else str(k))) == line)
    return full if len(full) > len(prods) else None


def brand(name: str) -> str:
    w = str(name).strip().split()
    if not w:
        return ""
    return "Apple" if fold(w[0]).startswith("iphone") else w[0]


def _machines(E, a, b):
    from .library import NotSupported
    L = E.frame(a, b, None)
    if "category" not in L or not L["category"].map(is_machine).any():
        raise NotSupported("no phone categories")
    M = L[L["category"].map(is_machine)].copy()
    M["_line"] = M["prod_name"].map(model_line)
    M["_brand"] = M["prod_name"].map(brand)
    return L, M


def phones_op(ir, E) -> dict:
    """mode qty | share_brand | top_lines | avg_price | share_rev; filters: brand, line, used (True/False)."""
    from .library import NotSupported, money, num, r2
    a, b = E.period(ir["period"])
    L, M = _machines(E, a, b)
    W = M
    if ir.get("used") is not None:
        W = W[W["category"].map(lambda c: ("cu" in fold(c).split()) == bool(ir["used"]))]
    if ir.get("brand"):
        W = W[W["_brand"].map(fold) == fold(ir["brand"])]
    if ir.get("line"):
        W = W[W["_line"].map(fold) == fold(ir["line"])]
    q = W["qty_base"] if "qty_base" in W else W["qty"]
    mode = ir.get("mode", "qty")
    E.trace.append({"fn": "domain.phones", "inputs": {"start": str(a), "end": str(b), **{k: ir.get(k) for k in ("mode", "brand", "line", "used")}},
                    "output": {"machines": float(q.sum())}})
    if mode == "qty":
        return {"type": "number", "answer": num(q.sum())}
    if mode == "share_brand":
        tot = (M["qty_base"] if "qty_base" in M else M["qty"]).sum()
        if not tot:
            raise NotSupported("no machines sold")
        return {"type": "percent", "answer": r2(100.0 * q.sum() / tot)}
    if mode == "share_rev":
        tot = M["line_amount"].sum()
        if not tot:
            raise NotSupported("no machine revenue")
        return {"type": "percent", "answer": r2(100.0 * W["line_amount"].sum() / tot)}
    if mode == "avg_price":
        if not q.sum():
            raise NotSupported("no machines sold")
        return {"type": "number", "answer": money(W["line_amount"].sum() / q.sum())}
    if mode == "top_lines":
        g = W.groupby("_line")[q.name].sum()
        items = sorted(g.items(), key=lambda kv: (-kv[1], fold(kv[0])))
        k = int(ir.get("k", 1))
        names = [n for n, _ in items[:k]]
        return {"type": "string", "answer": names[0]} if ir.get("single") else {"type": "list", "answer": names}
    raise NotSupported(mode)


# =============================================================================== warranty
def warranty_op(ir, E) -> dict:
    """mode count | rate | top_line | sold_returned (machines sold in the period that came back by `date`)."""
    from .library import NotSupported, r2
    B = E.B
    W = B.extra.get("warranty_visits")
    if W is None:
        if B.extra.get("service_ledger"):
            return repairs_op({**ir, "mode": {"count": "warranty", "rate": "warranty_rate"}.get(ir.get("mode"), ir.get("mode"))}, E)
        _absent(E, "bảo hành")
    a, b = E.period(ir["period"])
    V = W[W["date"].map(lambda d: a <= d <= b)]
    mode = ir.get("mode", "count")
    E.trace.append({"fn": "domain.warranty", "inputs": {"start": str(a), "end": str(b), "mode": mode}, "output": len(V)})
    if mode == "count":
        return {"type": "number", "answer": int(len(V))}
    if mode == "rate":
        _, M = _machines(E, a, b)
        sold = (M["qty_base"] if "qty_base" in M else M["qty"]).sum()
        if not sold:
            raise NotSupported("no machines sold")
        return {"type": "percent", "answer": r2(100.0 * len(V) / sold)}
    if mode == "top_line":
        if V.empty or V["line"].isna().all():
            raise NotSupported("no warranty visits")
        g = V.groupby("line").size()
        items = sorted(g.items(), key=lambda kv: (-kv[1], fold(kv[0])))
        return {"type": "string", "answer": items[0][0]}
    if mode == "sold_returned":
        X = min(dt.date.fromisoformat(ir["date"]), E.today) if ir.get("date") else E.today
        _, M = _machines(E, a, b)
        if "imei" not in M:
            raise NotSupported("no IMEI on sales")
        sold = {re.sub(r"\D", "", s) for v in M["imei"].dropna() for s in str(v).split("/") if re.sub(r"\D", "", s)}
        back = {i for i, d in zip(W["imei"], W["date"]) if i and d <= X}
        return {"type": "number", "answer": len(sold & back)}
    raise NotSupported(mode)


# =============================================================================== deliveries (building materials)
def deliveries_op(ir, E) -> dict:
    """mode trips (trips dated in the period) | orders_min_trips (orders of the period with >= n trips by today) |
    qty (base units delivered by today for orders of the period, products filter)."""
    from .library import NotSupported, num
    D = E.B.extra.get("delivery_rows")
    if D is None:
        _absent(E, "giao hàng")
    a, b = E.period(ir["period"])
    X = E.today
    D = D[D["date"].map(lambda d: d <= X)]
    mode = ir.get("mode", "trips")
    if mode == "trips":
        T = D[D["date"].map(lambda d: a <= d <= b)]
        n = T.drop_duplicates(["order_id", "trip"] if T["trip"].notna().any() else ["order_id", "date"])
        E.trace.append({"fn": "domain.deliveries.trips", "inputs": {"start": str(a), "end": str(b)}, "output": len(n)})
        return {"type": "number", "answer": int(len(n))}
    O = E.B.orders
    od = dict(zip(O["order_id"], O["_d"]))
    st = dict(zip(O["order_id"], O["status"]))
    D = D[D["order_id"].map(lambda o: o in od and pd.Timestamp(a) <= od[o] <= pd.Timestamp(b) and st.get(o) != "cancelled")]
    if mode == "orders_min_trips":
        k = D.drop_duplicates(["order_id", "trip"]).groupby("order_id").size()
        n = int(ir.get("n", 2))
        return {"type": "number", "answer": int((k >= n).sum())}
    if mode == "qty":
        if ir.get("products"):
            names = {key(E.display("product", p)) for p in ir["products"]}
            D = D[D["prod"].map(lambda s: key(s) in names if isinstance(s, str) else False)]
        if D["qty"].isna().all():
            raise NotSupported("no delivered quantity")
        return {"type": "number", "answer": num(D["qty"].fillna(0).sum())}
    raise NotSupported(mode)


# =============================================================================== voucher / points / shipping
def adjust_op(ir, E) -> dict:
    """kind voucher | points | shipping: positive sums by invoice date, invoices not cancelled, not returned."""
    from .library import money
    O = E.B.orders
    col = {"voucher": "voucher", "points": "points", "shipping": "shipping"}[ir["kind"]]
    if O is None or col not in O or not O[col].fillna(0).any():
        _absent(E, {"voucher": "voucher", "points": "điểm thành viên", "shipping": "phí ship"}[ir["kind"]])
    a, b = E.period(ir["period"])
    W = O[(O["_d"] >= pd.Timestamp(a)) & (O["_d"] <= pd.Timestamp(b)) & O["valid"]]
    v = float(W[col].fillna(0).abs().sum())
    E.trace.append({"fn": "domain.adjust", "inputs": {"start": str(a), "end": str(b), "kind": col}, "output": v})
    return {"type": "number", "answer": money(v)}


def members_op(ir, E) -> dict:
    M = E.B.extra.get("members")
    if M is None:
        _absent(E, "ngày đăng ký thành viên")
    a, b = E.period(ir["period"])
    n = int(M["reg"].map(lambda d: a <= d <= b).sum())
    E.trace.append({"fn": "domain.members", "inputs": {"start": str(a), "end": str(b)}, "output": n})
    return {"type": "number", "answer": n}


# =============================================================================== repair shops
def job_classes(text: str) -> set:
    """Jobs in a folded "Làm gì" cell (or in a question): each comma / plus separated item gets one class."""
    out = set()
    for it in re.split(r"[,+;/]| va (?=thay|lam|sua|va|ve|rua|bao)", fold(text or "")):
        it = it.strip()
        if not it:
            continue
        if re.search(r"\b(lap|hop so)\b", it):
            out.add("nhot lap")
        elif re.search(r"\b(nhot|castrol|motul|shell|dau may)\b", it):
            out.add("nhot may")
        elif re.search(r"(^|\s)va(\s|$)", it):
            out.add("va ruot")
        elif re.search(r"\bruot\b|\bsam\b", it):
            out.add("thay ruot")
        elif re.search(r"\b(bong den|den pha|den xi nhan|\bden\b)", it) and not re.search(r"sua dien|lam dien", it):
            out.add("bong den")
        elif re.search(r"\b(ac quy|binh)\b", it) and not re.search(r"sua dien|lam dien", it):
            out.add("ac quy")
        elif re.search(r"\b(sua dien|lam dien|dien)\b", it):
            out.add("sua dien")
        elif re.search(r"\b(bao duong|bd|bdtq)\b", it):
            out.add("bao duong")
        elif re.search(r"\bkim phun\b", it):
            out.add("kim phun")
        elif re.search(r"\bnoi\b", it):
            out.add("noi")
        elif re.search(r"\brua\b", it):
            out.add("rua xe")
        elif re.search(r"\b(ma phanh|bo thang|phanh|thang)\b", it):
            out.add("phanh")
        elif re.search(r"\bbu ?gi\b", it):
            out.add("bugi")
        elif re.search(r"\bloc gio\b", it):
            out.add("loc gio")
        elif re.search(r"\b(nhong xich|xich|sen)\b", it):
            out.add("xich")
        elif re.search(r"\bcu ?roa\b", it):
            out.add("curoa")
        elif re.search(r"\b(vo|lop)\b", it):
            out.add("vo")
        elif re.search(r"\bnuoc mat\b", it):
            out.add("nuoc mat")
    return out


_ASKED_JOBS = [  # explicit job phrases of a question (a month word "tháng" is not the job "bố thắng")
    ("nhot lap", r"\b(dau|nhot) (lap|hop so)\b|\bthay lap\b"),
    ("nhot may", r"\b(thay )?nhot( may)?\b(?! (lap|hop so))|\bdau may\b"),
    ("va ruot", r"\bva (ruot|xe|sam|lop|vo)\b"),
    ("thay ruot", r"\bthay (ruot|sam)\b"),
    ("sua dien", r"\b(sua|lam) dien\b"),
    ("bong den", r"\bbong den\b|\bthay den\b"),
    ("ac quy", r"\bac quy\b|\bthay binh\b"),
    ("bao duong", r"\bbao duong\b"),
    ("kim phun", r"\bkim phun\b"),
    ("noi", r"\b(ve sinh|lam|vs) noi\b"),
    ("rua xe", r"\brua xe\b"),
    ("phanh", r"\bma phanh\b|\bbo thang\b|\bthay phanh\b"),
    ("bugi", r"\bbu ?gi\b"),
    ("loc gio", r"\bloc gio\b"),
    ("xich", r"\bnhong xich\b|\b(chinh|cang|tang) sen\b"),
    ("curoa", r"\bcu ?roa\b"),
    ("vo", r"\bthay (vo|lop)\b"),
]


def asked_jobs(n: str) -> set:
    return {j for j, p in _ASKED_JOBS if re.search(p, n)}


def is_warranty_slip(note, amount) -> bool:
    return bool(re.search(r"bao hanh", fold(note) if isinstance(note, str) else "")) and not (amount or 0) > 0


def line_groups(lines) -> dict:
    """Model lines that differ only in case / spacing or are abbreviations of one another -> one group
    (RB §6 Sửa xe: "ghi tắt là cùng một dòng"). Returns {spelling key: display of the group}."""
    ks = {}
    for s in lines:
        if isinstance(s, str) and s.strip():
            k = _line_key(s)
            ks.setdefault(k, []).append(s.strip())
    keys = sorted(ks, key=lambda k: -len(ks[k]))
    words = {k: fold(ks[k][0]).replace("α", "alpha").split() for k in keys}
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def abbrev(a, b):   # a is a short form of b
        wa, wb = words[a], words[b]
        if a == b:
            return True
        if len(a) < len(b) and (set(wa) <= set(wb) and len(wa) < len(wb)):
            return True
        ini = "".join(w[0] for w in wb)
        if len(wb) >= 2 and a == ini:
            return True
        if len(wa) == 1 and len(wb) == 1 and len(a) >= 2 and wb[0].startswith(wa[0]) and len(a) < len(b):
            return True
        return False

    for a in keys:
        for b in keys:
            if a != b and abbrev(a, b):
                parent[find(a)] = find(b)
    groups = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    disp = {}
    for g, mem in groups.items():
        best = max(mem, key=lambda k: (len(ks[k]), len(k)))
        for k in mem:
            disp[k] = ks[best][0]
    return disp


def repairs_op(ir, E) -> dict:
    """mode slips | job | plates | repeat_cars | warranty | warranty_rate | top_line | commission | avg_paid;
    filters: staff (names), line (model line), job (class name, see job_classes)."""
    from .library import NotSupported, money, r2
    R = E.B.extra.get("repair_slips")
    if R is None:
        raise NotSupported("no repair ledger")
    a, b = E.period(ir["period"])
    W = R[(R["_d"] >= pd.Timestamp(a)) & (R["_d"] <= pd.Timestamp(b))]
    if ir.get("staff"):
        W = W[W["staff"].astype(str).isin(ir["staff"])]
    groups = line_groups(R["car_line"])
    W = W.assign(_line=W["car_line"].map(lambda s: groups.get(_line_key(s)) if isinstance(s, str) else None))
    if ir.get("line"):
        want = _line_key(ir["line"])
        hit = {g for k, g in groups.items() if k == want or groups.get(want) == g}
        if not hit:   # the question's spelling is an abbreviation / long form of a recorded spelling
            hit = {g for k, g in groups.items() if k.startswith(want) or want.startswith(k)}
        if not hit:
            raise NotSupported(f"model line {ir['line']} not recorded")
        W = W[W["_line"].isin(hit)]
    mode = ir.get("mode", "slips")
    paid = ~W["_warr"] & (W["amount"].fillna(0) > 0)
    E.trace.append({"fn": "domain.repairs", "inputs": {"start": str(a), "end": str(b), **{k: ir.get(k) for k in ("mode", "job", "line", "staff")}},
                    "output": {"slips": len(W), "warranty": int(W["_warr"].sum())}})
    if mode == "slips":
        return {"type": "number", "answer": int(len(W))}
    if mode == "warranty":
        return {"type": "number", "answer": int(W["_warr"].sum())}
    if mode == "warranty_rate":
        if not paid.sum():
            raise NotSupported("no paid slips")
        return {"type": "percent", "answer": r2(100.0 * W["_warr"].sum() / paid.sum())}
    if mode == "avg_paid":
        if not paid.sum():
            raise NotSupported("no paid slips")
        return {"type": "number", "answer": money(W.loc[paid, "amount"].sum() / paid.sum())}
    if mode == "job":
        j = ir.get("job")
        hit = W["job"].map(lambda s: j in job_classes(s)) & ~W["_warr"]   # RB: a warranty slip is not that job
        return {"type": "number", "answer": int(hit.sum())}
    if mode == "plates":
        return {"type": "number", "answer": int(W["plate"].dropna().map(_plate_key).nunique())}
    if mode == "repeat_cars":
        c = W.loc[paid, "plate"].dropna().map(_plate_key).value_counts()
        return {"type": "number", "answer": int((c >= int(ir.get("n", 2))).sum())}
    if mode == "top_line":
        g = W.groupby("_line")["amount"].sum()
        items = sorted(g.items(), key=lambda kv: (-kv[1], fold(kv[0])))
        if not items:
            raise NotSupported("no slips")
        return {"type": "string", "answer": items[0][0]}
    if mode == "commission":
        rates = E.B.extra.get("commission_rate")
        if not rates:
            _absent(E, "phần trăm hoa hồng")
        g = W.groupby(W["staff"].astype(str))["amount"].sum()
        items = sorted(((n, money(g.get(n, 0.0) * r)) for n, r in rates.items()), key=lambda kv: (-kv[1], kv[0]))
        if ir.get("staff"):
            return {"type": "number", "answer": sum(v for n, v in items if n in ir["staff"])}
        if ir.get("table"):
            return {"type": "table", "answer": {"columns": ["tho", "hoa_hong"], "rows": [[n, v] for n, v in items]}}
        return {"type": "string", "answer": items[0][0]}
    raise NotSupported(mode)


def _plate_key(s):
    return re.sub(r"[^0-9a-z]", "", fold(str(s)))


def _line_key(s):
    return re.sub(r"[^0-9a-z]", "", fold(str(s))) if isinstance(s, str) else None


def _same_line(s, want):
    if not isinstance(s, str) or not want:
        return False
    a, b = _line_key(s), re.sub(r"[^0-9a-z]", "", want)
    return a == b or a.startswith(b) or b.startswith(a)


# =============================================================================== rule planner (A0) for these ledgers
_K = {"hai": 2, "ba": 3, "bon": 4, "nam": 5}


def _state_day(n, ctx):
    from .planner_ext import state_date
    return state_date(n, ctx).isoformat()


def _customers(n, ctx):
    from .planner_rules import filters_from
    return filters_from(n, ctx, allow=("customers",)).get("customers")


def _staff(n, ctx):
    from .planner_rules import filters_from
    return filters_from(n, ctx, allow=("staff",)).get("staff")


def plan_domain(n: str, ps, ctx) -> dict | None:
    """IR for a question about one of the industry ledgers this shop has, else None."""
    B = ctx.B
    P = ps[0][0] if ps else None
    ex = B.extra
    pct = bool(re.search(r"phan tram|\bti le\b|\bty le\b|\bchiem\b", n))

    # ---------------------------------------------------------------- out of stock at the end of a day (RB §5)
    if re.search(r"\b(het hang|dut hang|chay hang|khong con hang)\b", n) and \
            (ex.get("stock_ledger") is not None or ex.get("stock_snapshot") is not None) and \
            re.search(r"\b(mat hang|san pham|mon|loai|hang)\b", n):
        lst = re.search(r"\b(nhung|liet ke|ke ten|ke giup|mat hang nao|san pham nao|mon nao|la gi)\b", n)
        if lst or re.search(r"\b(may|bao nhieu|mi|bn)\b", n):
            return {"op": "stock", "mode": "out_list" if lst else "out_count", "date": _state_day(n, ctx)}

    # ---------------------------------------------------------------- due dates of credit sales
    if ex.get("due_rows") is not None and re.search(r"ngay phai tra|han (thanh toan|tra no|tra)\b|ngay (den|toi) han", n) \
            and re.search(r"\b(may|bao nhieu|mi|bn) don\b|\bdon\b.*\b(may|bao nhieu)\b", n):
        if re.search(r"muon hon (ngay )?hom nay|sau (ngay )?hom nay|con sau|chua (toi|den) han|tre hon hom nay", n):
            return {"op": "debt_due", "mode": "after"}
        per = [p for p, _ in ps if p["kind"] not in ("today", "day")]
        if per:
            return {"op": "debt_due", "mode": "in_period", "period": per[0]}
        return None

    # ---------------------------------------------------------------- instalments
    if ex.get("instalment_contracts") is not None and re.search(
            r"\b(tra gop|ky gop|tien gop|gop thang|chua gop|cham gop|gop toi han|qua han gop|hop dong)\b|\bgop\b.*\bky\b|\bky\b.*\bgop\b", n):
        ir = {"op": "instalments", "date": _state_day(n, ctx)}
        cu = _customers(n, ctx)
        if cu:
            ir["customers"] = cu
        if re.search(r"\b(may|bao nhieu|mi) ky\b", n) and re.search(r"toi han|den han|han", n):
            ir["mode"] = "n_due"
        elif re.search(r"\b(may|bao nhieu|mi) (khach|nguoi|ngui)\b", n):
            ir["mode"] = "n_overdue_customers" if re.search(r"qua han|cham|tre han", n) else "n_customers"
        elif re.search(r"qua han|cham gop|tre han", n):
            ir["mode"] = "overdue"
        elif re.search(r"con lai|chua gop|con thieu|con no|chua tra|chua dong", n):
            ir["mode"] = "remaining"
        else:
            return None
        return ir

    # ---------------------------------------------------------------- trade-in / what the customer pays
    if "trade_in" in (B.orders.columns if B.orders is not None else []) and P is not None:
        tin = re.search(r"\bthu (mua |lai )?may cu\b|\bmay cu thu lai\b|\btien may cu\b", n)
        pays = re.search(r"\bkhach (phai|can) tra\b", n)
        if pays:
            avg = re.search(r"trung binh|binh quan|moi don|1 don|mot don", n)
            return {"op": "tradein", "period": P, "mode": "pays_avg" if avg else "pays_total"}
        if tin:
            if pct and re.search(r"\bdon\b|\bdh\b|don hang", n):
                return {"op": "tradein", "period": P, "mode": "share_orders"}
            if re.search(r"\b(may|bao nhieu|mi) don\b", n):
                return {"op": "tradein", "period": P, "mode": "n_orders"}
            if re.search(r"\btien\b|\bcong\b|\btong\b|bao nhieu", n):
                return {"op": "tradein", "period": P, "mode": "total"}

    # ---------------------------------------------------------------- warranty
    if re.search(r"\bbao hanh\b", n) and P is not None and (ex.get("warranty_visits") is not None or ex.get("repair_slips") is not None):
        if ex.get("repair_slips") is not None:
            if pct:
                return {"op": "repairs", "period": P, "mode": "warranty_rate"}
            if re.search(r"khong tinh|\bbo\b|\btru\b", n):
                if re.search(r"binh quan|trung binh|moi phieu|1 phieu|mot phieu", n):
                    return {"op": "repairs", "period": P, "mode": "avg_paid"}   # RB: per slip that was paid
                return None
            return {"op": "repairs", "period": P, "mode": "warranty"}
        if pct:
            return {"op": "warranty", "period": P, "mode": "rate"}
        if re.search(r"\b(dong may|may|dong) (nao|mo)\b", n):
            return {"op": "warranty", "period": P, "mode": "top_line"}
        if re.search(r"\bmay ban\b|\bban (ra )?thang\b|\bmay da\b", n) and re.search(r"\b(da|duoc) (mang|dem)\b|it nhat|\bmang lai\b|\bmang toi\b", n):
            months = [p for p, _ in ps if p["kind"] in ("month", "quarter")]
            if months:
                return {"op": "warranty", "period": months[0], "mode": "sold_returned", "date": _state_day(n, ctx)}
            return None
        if re.search(r"\b(may|bao nhieu|mi) (luot|lan)\b|\bluot\b", n):
            return {"op": "warranty", "period": P, "mode": "count"}
        return None

    # ---------------------------------------------------------------- repair shops
    if ex.get("repair_slips") is not None and P is not None:
        months = [p for p, _ in ps if p["kind"] == "month" and p.get("y")]
        if len(months) == 2 and re.search(r"\b(den|toi) (het )?thang", n):   # "th9 đến hết th11": the whole range
            a_, b_ = months
            P = {"kind": "range", "start": dt.date(a_["y"], a_["m"], 1).isoformat(),
                 "end": dt.date(b_["y"], b_["m"], calendar.monthrange(b_["y"], b_["m"])[1]).isoformat()}
        st = _staff(n, ctx)
        if re.search(r"\b(hoa hong|hue hong)\b", n):
            ir = {"op": "repairs", "period": P, "mode": "commission"}
            if st and not re.search(r"\b(tung|moi|cac) tho\b|\bbang\b", n):
                ir["staff"] = st
            elif re.search(r"\bbang\b|\b(tung|moi|cac) tho\b|\bxep\b", n):
                ir["table"] = True
            elif not re.search(r"\btho (nao|mo)\b|\bai\b", n):
                return None
            return ir
        if re.search(r"\bdong xe (nao|mo)\b", n) and re.search(r"tien|doanh thu", n):
            return {"op": "repairs", "period": P, "mode": "top_line"}
        lines = [s for s in ex["repair_slips"]["car_line"].dropna().unique()]
        groups = line_groups(lines)
        hit = None
        texts = [n, " ".join(fold(getattr(ctx, "qraw", "") or "").split())]   # raw text: "air" is not Telex for "ai"
        for s in sorted(lines, key=len, reverse=True):
            if len(fold(s)) >= 4 and any(re.search(rf"\b{re.escape(fold(s))}\b", t.replace("α", "alpha")) for t in texts):
                hit = s
                break
        if hit is not None:
            hit = groups.get(_line_key(hit), hit)
        if re.search(r"\b(tu|it nhat) (\d+|hai|ba) lan\b|\bkhach quen\b|\bquay lai\b(?!.*bao hanh)", n) and re.search(r"\bxe\b", n):
            m = re.search(r"\b(?:tu|it nhat) (\d+|hai|ba) lan", n)
            k = int(m.group(1)) if m and m.group(1).isdigit() else _K.get(m.group(1), 2) if m else 2
            return {"op": "repairs", "period": P, "mode": "repeat_cars", "n": k}
        if re.search(r"\bkhac nhau\b|\bchiec xe\b|\bmoi xe tinh mot lan\b|\bbao nhieu xe\b|\bmay xe\b", n):
            if hit is None and re.search(r"\b(chiec|xe) (?!khach|vo|zo|vao|duoc|khac|toi|den)[a-z]{2,}( [a-z0-9]+)? (khac nhau|duoc mang|vao|zo|vo)\b", n):
                return None   # a model line is named but not recorded under any spelling
            ir = {"op": "repairs", "period": P, "mode": "plates"}
            if hit:
                ir["line"] = hit
            return ir
        jobs = asked_jobs(n) if re.search(r"\b(luot|phieu|xe)\b", n) else set()
        if len(jobs) == 1 and re.search(r"\b(may|bao nhieu|mi|bn)\b", n):
            ir = {"op": "repairs", "period": P, "mode": "job", "job": jobs.pop()}
            if st:
                ir["staff"] = st
            return ir
        if not jobs and re.search(r"\b(may|bao nhieu|mi|bn|nhieu) (luot xe|luot|phieu|nuot xe|nuot)\b|\bduoc may phieu\b", n) \
                and not re.search(r"trung binh|binh quan|\bnhat\b|\bnao\b|\bmo\b|\bthu (hai|ba|tu|nam|sau|bay|\d)\b|\btien\b", n):
            ir = {"op": "repairs", "period": P, "mode": "slips"}   # RB: every slip counts, warranty slips too
            if st:
                ir["staff"] = st
            return ir
        return None

    # ---------------------------------------------------------------- deliveries (trips)
    if ex.get("delivery_rows") is not None and P is not None and re.search(r"\bdot\b|\bgiao\b|\b(da|duoc) cho\b", n):
        # "tới hôm nay, đơn đặt tháng 3": the period is the order month; "hôm nay" is only the cut-off day
        P = next((p for p, _ in ps if p["kind"] not in ("today", "yesterday", "day")), P)
        if re.search(r"\b(tu|it nhat) (\d+) dot\b|\b(\d+) dot tro len\b", n) and re.search(r"\bdon\b", n):
            m = re.search(r"\b(?:tu|it nhat) (\d+) dot\b|\b(\d+) dot tro len\b", n)
            return {"op": "deliveries", "period": P, "mode": "orders_min_trips", "n": int(m.group(1) or m.group(2))}
        if re.search(r"\b(may|bao nhieu|mi) dot\b|\bdot (giao|hang)\b", n):
            return {"op": "deliveries", "period": P, "mode": "trips"}
        if re.search(r"\b(da|duoc) (giao|cho|chuyen)( di)?\b|\bxe da giao\b|\bgiao (duoc|tong cong)\b", n):
            from .planner_rules import filters_from
            pr = filters_from(n, ctx, allow=("products",)).get("products")
            if pr:
                return {"op": "deliveries", "period": P, "mode": "qty", "products": pr}
        return None

    # ---------------------------------------------------------------- voucher / points / shipping, new members
    if P is not None and B.orders is not None:
        O = B.orders
        if re.search(r"\b(voucher|vau cho|vou cho)\b", n) and "voucher" in O:
            return {"op": "adjust", "period": P, "kind": "voucher"}
        if re.search(r"\bdiem\b", n) and re.search(r"\b(dung|tru|doi)\b", n) and "points" in O:
            return {"op": "adjust", "period": P, "kind": "points"}
        if re.search(r"\b(phi|tien) (ship|giao hang|van chuyen)\b", n) and "shipping" in O and O["shipping"].fillna(0).any():
            return {"op": "adjust", "period": P, "kind": "shipping"}
        if re.search(r"\bthanh vien\b", n) and re.search(r"\bmoi\b|dang ky", n) and ex.get("members") is not None:
            return {"op": "members", "period": P}

    # ---------------------------------------------------------------- catalogue number / size / brand (mother and baby)
    if P is not None and (ex.get("size_of") or ex.get("brand_of")) and B.lines is not None:
        ir = _plan_catalog(n, P, ctx, pct)
        if ir is not None:
            return ir

    # ---------------------------------------------------------------- phones by brand / model line
    L = B.lines
    if P is not None and L is not None and "category" in L and L["category"].map(is_machine).any():
        if re.search(r"\bdong may\b", n) and re.search(r"nhieu may|ban (duoc )?nhieu|ban chay", n):
            m = re.search(r"\btop (\d+)\b|\b(\d+) dong may\b", n)
            k = int(m.group(1) or m.group(2)) if m else 1
            return {"op": "phones", "period": P, "mode": "top_lines", "k": k, "single": k == 1}
        used = None
        both = re.search(r"\bmay moi\b.*\bmay cu\b|\bmay cu\b.*\bmay moi\b", n)
        if not both:
            if re.search(r"\b(may|dien thoai) cu\b", n):
                used = True
            elif re.search(r"\bmay moi\b", n):
                used = False
        if re.search(r"trung binh|binh quan", n) and re.search(r"\b(moi|1|mot) (may|chiec)\b", n):
            ir = {"op": "phones", "period": P, "mode": "avg_price"}
            if used is not None:
                ir["used"] = used
            return ir
        brands = {fold(brand(s)): brand(s) for s in L.loc[L["category"].map(is_machine), "prod_name"].dropna().unique()}
        bh = next((brands[b] for b in sorted(brands, key=len, reverse=True)
                   if re.search(rf"\b(may |hang )?{re.escape(b)}\b(?! \w*\d)", n) and len(b) >= 3), None)
        if pct and bh and re.search(r"\bso may\b|\bmay ban\b|\btong so\b", n):
            return {"op": "phones", "period": P, "mode": "share_brand", "brand": bh}
        if pct and re.search(r"\bmay moi\b", n) and re.search(r"(doanh thu|tien ban) may\b", n):
            return {"op": "phones", "period": P, "mode": "share_rev", "used": False}
        if re.search(r"\b(may|bao nhieu|mi|bn) (may|chiec|dien thoai)\b", n) and (
                both or used is not None or re.search(r"phu kien|dien thoai\b", n)) and not re.search(r"\btien\b|doanh thu", n):
            ir = {"op": "phones", "period": P, "mode": "qty"}
            if used is not None:
                ir["used"] = used
            return ir
    return None


def _plan_catalog(n, P, ctx, pct):
    B = ctx.B
    L = B.lines
    sizes = {re.sub(r"^(so|size)\s*", "", fold(v)).strip() for v in (B.extra.get("size_of") or {}).values()}
    brands = {fold(v): v for v in (B.extra.get("brand_of") or {}).values()}
    cats = {fold(c): c for c in L["category"].dropna().unique()} if "category" in L else {}
    f = {}
    m = re.search(r"\bsize ([a-z0-9]{1,4})\b", n) or re.search(r"\bso (\d)\b(?! (ngay|thang|don|lon|hop|bich|cai))", n)
    if m and m.group(1) in sizes:
        f["size"] = m.group(1).upper()
    bh = next((brands[b] for b in sorted(brands, key=len, reverse=True) if re.search(rf"\b{re.escape(b)}\b", n)), None)
    if bh:
        f["brand"] = bh
    cat = None
    for c in sorted(cats, key=len, reverse=True):
        head = c.split()[0]
        if re.search(rf"\b{re.escape(c)}\b", n) or (head in ("bim", "ta") and re.search(r"\bbim\b|\bta (dan|quan)\b", n) and "bim" in c):
            cat = cats[c]
            break
    if not f:
        return None
    if cat:
        f["category"] = cat
    unit = re.search(r"\b(bich|lon|hop|goi|cai|chai|thung)\b", n)
    metric = "revenue" if re.search(r"\btien\b|doanh thu", n) and not unit else "qty"
    if re.search(r"\bhang nao\b", n):
        return {"op": "catalog", "period": P, "mode": "top_brand", "metric": metric, "filters": {k: v for k, v in f.items() if k != "brand"}}
    if pct:
        if not cat:
            return None
        return {"op": "catalog", "period": P, "mode": "share", "metric": metric, "filters": f, "den_filters": {"category": cat}}
    if re.search(r"\b(bao nhieu|may|mi|bn)\b", n):
        return {"op": "catalog", "period": P, "mode": "value", "metric": metric, "filters": f}
    return None


def catalog_op(ir, E) -> dict:
    """Sales by catalogue number / size / brand (RB §6 Mẹ và bé): value | share (of den_filters) | top_brand."""
    from .library import NotSupported, money, num, r2
    a, b = E.period(ir["period"])
    metric = ir.get("metric", "qty")
    W = E.frame(a, b, ir.get("filters"))
    fmt = money if metric == "revenue" else num
    mode = ir.get("mode", "value")
    if mode == "value":
        return {"type": "number", "answer": fmt(E.metric_on(metric, W))}
    if mode == "share":
        den = E.metric_on(metric, E.frame(a, b, ir.get("den_filters")))
        if not den:
            raise NotSupported("empty denominator")
        return {"type": "percent", "answer": r2(100.0 * E.metric_on(metric, W) / den)}
    if mode == "top_brand":
        bo = E.B.extra.get("brand_of") or {}
        W = W.assign(_b=W["prod_key"].map(bo))
        col = "qty_base" if metric == "qty" else "line_amount"
        g = W.dropna(subset=["_b"]).groupby("_b")[col].sum()
        items = sorted(g.items(), key=lambda kv: (-kv[1], fold(kv[0])))
        if not items:
            raise NotSupported("no brand")
        return {"type": "string", "answer": items[0][0]}
    raise NotSupported(mode)
