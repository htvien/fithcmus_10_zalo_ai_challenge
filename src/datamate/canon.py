"""Canonical semantic layer: raw tables -> typed canonical tables for one business.

Canonical tables (pandas DataFrames, missing ones are None):
  lines      one row per sold line (order_id, date, ts, status, cust_key, prod_key, qty, qty_base, amount, ...)
  orders     one row per order (order_id, date, ts, status, valid, goods, total, paid, debt, ...)
  products   prod_key, prod_code, prod_name, category, base_unit, cost, price, active, ...
  customers  cust_key, cust_code, cust_name, cust_group, gender, ...
  conversions prod_key, unit, factor
  payments   order_id, pay_ts, amount, pay_method
  plus raw-ish tables for less common concepts (purchases, stock, price_history, lots, ...)
Rules from the rulebook that concern *reading* the files (RB §8: fill-down, duplicates, statuses,
walk-in customers, year of sheet) are applied here, once, in code."""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import schema as S
from .canon_readme import (apply_aliases, attach_adjustments, debt_from_note, extract_non_goods, order_like_line_no,
                           prose_factors, split_combined_items)
from .loader import RawTable, load_business
from .parse import is_blank, to_bool, to_date, to_datetime, to_number, to_qty, to_time
from .text import fold, key

WALKIN = {"khach le", "le", "kl", "khach vang lai", "vang lai", "walk in", "khach", "khachle", "-", "k l"}
LINE_ORDER_LEVEL = ["date", "ts", "status", "cust_code", "cust_name", "phone", "staff", "channel", "pay_method",
                    "note", "cust_group", "branch", "goods", "order_disc", "shipping", "vat", "total", "paid", "debt",
                    "table_no", "area", "guests", "promo", "gender", "address"]
MONEY = ["unit_price", "line_disc", "line_amount", "cost_unit", "goods", "order_disc", "shipping", "vat", "total",
         "paid", "debt", "trade_in"]


def canon_status(v):
    if is_blank(v):
        return None
    f = fold(v)
    if re.search(r"\bhuy\b|cancel|khong giao duoc|giao (khong )?that bai|khach bo|bom hang|khong nhan", f):
        return "cancelled"
    # "kiểm tra lại" (check again) is not a return
    if re.search(r"tra hang|(?<!kiem )tra lai|hoan tra|hang tra|return|doi tra|hoan hang|bi tra|^khach tra$|(?<!kiem )tra ve", f):
        return "returned"
    if re.search(r"dang giao|shipping|delivering|dang van chuyen|dang ship|dang chuyen|dang gui|cho giao|dang xu ly|cho lay", f):
        return "delivering"
    return "completed"


def status_from_note(v):
    """Ledger without a status column: status is written in the note (public RB §8)."""
    if is_blank(v):
        return "completed"
    s = canon_status(v)
    f = fold(v)
    if s == "cancelled" or s == "returned":
        return s
    if re.search(r"dang giao|chua giao", f):
        return "delivering"
    return "completed"


def strip_phone(name):
    if is_blank(name):
        return None
    s = str(name).strip()
    s = re.sub(r"\s*[\(\-–,]?\s*\(?\+?0[\d .]{8,13}\)?\s*$", "", s).strip(" -–,(")
    return s or None


def is_walkin(name) -> bool:
    if is_blank(name):
        return True
    return key(name) in WALKIN


# --------------------------------------------------------------------------- roles
def _has(keys, *pats):
    return any(re.search(p, k) for k in keys for p in pats)


def classify(t: RawTable) -> tuple[str, dict]:
    df = t.df
    if df is None or df.empty:
        return "empty", {}
    keys = [S.colkey(c) for c in df.columns]
    kinds = {}
    for c in df.columns:
        k, share = S.id_kind(df[c])
        if k and share >= 0.8:
            kinds.setdefault(k, []).append(c)
    has = set(kinds)
    # "Hạng" (a customer rank) folds to "hang" like "Hàng": on a customer list it is no product-name column
    qtyish = any(k in S.LINE["qty"] + S.LINE["qty_base"] for k in keys)
    amountish = any(k in S.LINE["line_amount"] + S.LINE["unit_price"] for k in keys)
    custish = ("customer" in has or any(k in S.LINE["cust_name"] or k in ("ten kh", "ten_kh") for k in keys)) \
        and not qtyish and not amountish
    prodname = any(k in S.LINE["prod_name"] for k in keys if not (custish and k == "hang"))
    # "Giá bán theo đơn vị quy đổi" belongs to a conversion table; it
    # contains the words "bán theo đơn" but is not a prescription flag.
    if _has(keys, r"^hoat chat$", r"thanh phan chinh", r"^(thuoc )?ke don$", r"^ban theo don$"):
        return "drug", kinds
    if _has(keys, r"^ghi tat$"):
        return "aliases", kinds
    if _has(keys, r"lam gi") and _has(keys, r"^xe$|bien so"):
        return "repairs", kinds
    if _has(keys, r"gop thang|^so ky$|da gop"):
        return "instalments", kinds
    if _has(keys, r"^ngay nhan$") and _has(keys, r"^loi$"):
        return "warranty", kinds
    if _has(keys, r"may thu|gia thu"):
        return "tradein", kinds
    if _has(keys, r"chuong trinh") and _has(keys, r"tu ngay"):
        return "promos", kinds
    if _has(keys, r"^ca$") and _has(keys, r"tien mat"):
        return "shift_report", kinds
    if _has(keys, r"ngay chi|tien chi") or (_has(keys, r"^muc$") and _has(keys, r"so tien")):
        return "expenses", kinds
    if "stock_move" in has:
        return "stock_moves", kinds
    if "purchase" in has:
        if "lot" in has and not _has(keys, r"gia nhap|don gia|thanh tien"):
            return ("lots" if "order" not in has else "order_lots"), kinds
        if "product" in has or prodname:
            return "purchase_lines", kinds
        return "purchases", kinds
    if "order" in has:
        if "payment" in has or _has(keys, r"thoi gian thu|so tien thu|ngay thu|tien thu|ngay gio thu"):
            return "payments", kinds
        if "lot" in has:
            return "order_lots", kinds
        if "return" in has:
            return "returns", kinds
        if _has(keys, r"lan giao|luot giao|bien so xe|so luong giao|sl thuc giao"):
            return "deliveries", kinds
        if _has(keys, r"han thanh toan|so ngay duoc no|han no|han tra|ky han|ngay phai tra"):
            return "debt_terms", kinds
        if _has(keys, r"phong ban|^ban$") and _has(keys, r"so khach") and not prodname:
            return "order_tables", kinds
        if ("product" in has or prodname) and (qtyish or amountish):
            return "lines", kinds
        return "orders", kinds
    if "customer" in has and not ("product" in has or prodname) and df[kinds["customer"][0]].nunique() >= 0.9 * len(df):
        return "customers", kinds
    if "supplier" in has and len(has) == 1:
        return "suppliers", kinds
    if "staff" in has and _has(keys, r"chuc vu|ngay nhan viec"):
        return "staff", kinds
    if _has(keys, r"ngay vao lam|hoa hong"):
        return "staff", kinds
    if "branch" in has and len(df) < 20 and not prodname:
        return "branches", kinds
    if _has(keys, r"ti le quy doi|ty le quy doi|he so|^quy doi$|^bang$"):
        if _has(keys, r"ten goi khac|so size|hang$") and _has(keys, r"^nhom$"):
            return "products", kinds
        return "conversions", kinds
    if _has(keys, r"gia moi|gia cu|ngay ap dung"):
        return "price_history", kinds
    if _has(keys, r"^ton cuoi|ton thuc|^ton kho$") and not _has(keys, r"nhom|gia ban|gia von|^gia$"):
        return "stock", kinds
    if ("product" in has or prodname) and qtyish and amountish and _has(keys, r"ngay|date|thoi gian"):
        return "lines", kinds
    if "product" in has or prodname:
        return "products", kinds
    if "customer" in has or _has(keys, r"ngay dang ky"):
        return "customers", kinds
    if _has(keys, r"^khach$") and _has(keys, r"^no$") and _has(keys, r"da tra"):
        return "debt_book", kinds
    return "unknown", kinds


# --------------------------------------------------------------------------- business
@dataclass
class Business:
    biz_id: str
    readme: str = ""
    lines: pd.DataFrame | None = None
    orders: pd.DataFrame | None = None
    products: pd.DataFrame | None = None
    customers: pd.DataFrame | None = None
    conversions: pd.DataFrame | None = None
    payments: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)       # role -> list[RawTable]
    roles: dict = field(default_factory=dict)       # table name -> role
    mapping: dict = field(default_factory=dict)     # table name -> {field: column}
    caps: set = field(default_factory=set)
    data_start: dt.date | None = None
    data_end: dt.date | None = None
    has_cust_codes: bool = False
    has_prod_codes: bool = False
    warnings: list = field(default_factory=list)

    def info(self) -> dict:
        return {"biz": self.biz_id, "roles": self.roles, "caps": sorted(self.caps),
                "range": [str(self.data_start), str(self.data_end)],
                "n_lines": None if self.lines is None else len(self.lines),
                "n_orders": None if self.orders is None else len(self.orders), "warnings": self.warnings}


def _typed_lines(t: RawTable, m: dict) -> pd.DataFrame:
    df = t.df
    n = len(df)
    out = pd.DataFrame(index=range(n))
    raw = {f: df[c].tolist() for f, c in m.items()}
    for f, vals in raw.items():
        out[f] = vals
    out["__src"] = t.name
    # order id: strip, fill down inside grouped sheets
    if "order_id" in out:
        oid = out["order_id"].map(lambda v: None if is_blank(v) else str(v).strip())
        if oid.isna().any() and oid.notna().any():
            oid = oid.ffill()
        out["order_id"] = oid
        grp = out["order_id"]
        for f in LINE_ORDER_LEVEL:
            if f in out:
                col = out[f].map(lambda v: None if is_blank(v) else v)
                out[f] = col.groupby(grp, sort=False).ffill() if col.isna().any() else col
    return out


def _finish_lines(L: pd.DataFrame, t_hints: dict) -> pd.DataFrame:
    yh = L["__src"].map(lambda s: t_hints.get(s))
    if "date" in L:
        L["date"] = [to_date(v, y) for v, y in zip(L["date"], yh)]
    if "ts" in L:
        tsv = []
        for v, d in zip(L["ts"], L.get("date", [None] * len(L))):
            x = to_datetime(v)
            if x is None or (x.year < 1990):
                tm = to_time(v)
                x = dt.datetime.combine(d, dt.time(*tm)) if (tm and d) else None
            tsv.append(x)
        L["ts"] = tsv
        if "date" not in L or L["date"].isna().all():
            L["date"] = [x.date() if x else None for x in L["ts"]]
        else:
            L["date"] = [d if d is not None else (x.date() if x else None) for d, x in zip(L["date"], L["ts"])]
    if "qty" in L:
        q = [to_qty(v) for v in L["qty"]]
        L["qty"] = [a for a, _ in q]
        units_txt = [u for _, u in q]
        if "unit" not in L:
            L["unit"] = units_txt
        else:
            L["unit"] = [u if not is_blank(u) else ut for u, ut in zip(L["unit"], units_txt)]
    if "qty_base" in L:
        L["qty_base"] = [to_qty(v)[0] for v in L["qty_base"]]
    for f in MONEY:
        if f in L:
            L[f] = [to_number(v) for v in L[f]]
    if "unit" in L:
        L["unit"] = [None if is_blank(u) else str(u).strip() for u in L["unit"]]
    return L


def _strip_codes(s: pd.Series) -> pd.Series:
    return s.map(lambda v: None if is_blank(v) else str(v).strip())


def build_business(biz_dir: str, biz_id: str) -> Business:
    tables, readme = load_business(biz_dir)
    B = Business(biz_id, readme)
    by_role = defaultdict(list)
    for t in tables:
        role, kinds = classify(t)
        B.roles[t.name] = role
        by_role[role].append((t, kinds))
    if by_role.get("repairs"):  # one row = one slip (rulebook "Lượt xe, phiếu"): read as sales lines
        import dataclasses
        from .canon_readme import service_slips_as_lines
        names = []
        for t, _ in by_role.get("staff", []):
            c = next((c for c in t.df.columns if S.colkey(c) in ("ho ten", "ho va ten", "ten tho", "ten nhan vien", "ten")), None)
            if c:
                names += t.df[c].tolist()
        for t, _ in by_role.pop("repairs"):
            df = service_slips_as_lines(t, names, B.warnings)
            if df is None:
                by_role["repairs"].append((t, {}))
                continue
            t2 = dataclasses.replace(t, df=df.astype(object))
            role2, kinds2 = classify(t2)
            B.roles[t.name] = role2
            by_role[role2].append((t2, kinds2))
    B.extra = {r: [t for t, _ in v] for r, v in by_role.items()}
    B.extra["service_ledger"] = any(r == "lines" and n.startswith(tuple(t.name for t, _ in by_role.get("lines", [])))
                                    for n, r in B.roles.items()) and any("service slips" in w for w in B.warnings)

    # ---------------- products / conversions / customers (catalogues first: lines need them)
    prods = []
    for t, kinds in by_role.get("products", []):
        m = S.assign(list(t.df.columns), [S.PRODUCT])
        if "product" in kinds:  # value pattern beats name
            m["prod_code"] = kinds["product"][0]
        B.mapping[t.name] = m
        p = pd.DataFrame({f: t.df[c].tolist() for f, c in m.items()})
        prods.append(p)
    if prods:
        P = pd.concat(prods, ignore_index=True)
        if "prod_code" in P:
            P["prod_code"] = _strip_codes(P["prod_code"])
        for f in ("price", "cost"):
            if f in P:
                P[f] = [to_number(v) for v in P[f]]
        B.products = P

    convs = []
    for t, kinds in by_role.get("conversions", []):
        m = S.assign(list(t.df.columns), [S.CONVERSION])
        if "product" in kinds:
            m["prod_code"] = kinds["product"][0]
        B.mapping[t.name] = m
        c = pd.DataFrame({f: t.df[col].tolist() for f, col in m.items()})
        if "factor" in c:
            # 'Quy đổi = 1 thùng = 6 bịch' style
            fac, unit2, via = [], [], []
            for v, u in zip(c["factor"], c.get("unit", [None] * len(c))):
                x = to_number(v)
                w = None
                if x is None and isinstance(v, str):
                    mm = re.match(r"\s*1\s*(\S+)\s*=\s*(\d+)\s*(\S+)", v)
                    mv = re.match(r"\s*([\d.,]+)\s*([^\d\s=][^=]*)$", v)
                    if mm:
                        x, u = float(mm.group(2)), mm.group(1)
                    elif mv and to_number(mv.group(1)):  # '15 vỉ': stated in the unit just below
                        w = (to_number(mv.group(1)), mv.group(2).strip())
                fac.append(x)
                unit2.append(u)
                via.append(w)
            c["factor"], c["unit"], c["factor_via"] = fac, unit2, via
        convs.append(c)
    # a catalogue column holding '1 thùng = 4 bịch'
    for t, kinds in by_role.get("products", []):
        used = set(B.mapping.get(t.name, {}).values())
        for col in t.df.columns:
            if col in used:
                continue
            vals = [v for v in t.df[col] if not is_blank(v)]
            rx = re.compile(r"^\s*1\s+(\S+)\s*=\s*([\d.,]+)\s*(\S+)\s*$")
            if not vals or sum(1 for v in vals if isinstance(v, str) and rx.match(v)) < 0.8 * len(vals):
                continue
            pm = B.mapping[t.name]
            rows = []
            for i, v in enumerate(t.df[col]):
                mm = rx.match(v) if isinstance(v, str) else None
                if not mm:
                    continue
                rows.append({"prod_code": t.df[pm["prod_code"]].iloc[i] if "prod_code" in pm else None,
                             "prod_name": t.df[pm["prod_name"]].iloc[i] if "prod_name" in pm else None,
                             "unit": mm.group(1), "factor": to_number(mm.group(2)), "base_unit": mm.group(3)})
            if rows:
                convs.append(pd.DataFrame(rows))
                B.warnings.append(f"unit factors from catalogue column {t.name}:{col} ({len(rows)})")
    if convs:
        B.conversions = pd.concat(convs, ignore_index=True)

    custs = []
    for t, kinds in by_role.get("customers", []):
        m = S.assign(list(t.df.columns), [S.CUSTOMER])
        if "customer" in kinds:
            m["cust_code"] = kinds["customer"][0]
        B.mapping[t.name] = m
        custs.append(pd.DataFrame({f: t.df[c].tolist() for f, c in m.items()}))
    if custs:
        C = pd.concat(custs, ignore_index=True)
        if "cust_code" in C:
            C["cust_code"] = _strip_codes(C["cust_code"])
        B.customers = C

    # ---------------- lines
    parts, hints = [], {}
    for t, kinds in by_role.get("lines", []):
        cols = list(t.df.columns)
        pre = {}
        if "order" in kinds:
            pre["order_id"] = kinds["order"][0]
        if "product" in kinds:
            pre["prod_code"] = kinds["product"][0]
        if "customer" in kinds:
            pre["cust_code"] = kinds["customer"][0]
        if "staff" in kinds:
            pre["staff"] = kinds["staff"][0]
        m = dict(pre)
        m.update(S.assign(cols, [S.LINE], taken=set(pre.values())) | {})
        for k, v in pre.items():
            m[k] = v
        # pattern fallback for quantity: an unmapped 'số lượng …' / 'SL …' column with quantity-like values
        if "qty" not in m:
            for c in cols:
                if c in m.values():
                    continue
                ck = S.colkey(c)
                if re.match(r"^(so luong|sl)\b", ck) and not re.search(r"quy doi|le|co ban|tra|giao", ck):
                    vals = [v for v in t.df[c].head(200) if not is_blank(v)]
                    if vals and sum(1 for v in vals if to_qty(v)[0] is not None) >= 0.9 * len(vals):
                        m["qty"] = c
                        B.warnings.append(f"qty mapped by pattern: {t.name}:{c}")
                        break
        # order-level money columns on a denormalised line table
        rest = S.assign(cols, [S.ORDER], taken=set(m.values()))
        for k, v in rest.items():
            m.setdefault(k, v)
        if "order_id" not in m and "line_no" in m and order_like_line_no(t.df[m["line_no"]], readme, m["line_no"]):
            m["order_id"] = m.pop("line_no")  # 'STT' numbers the orders of a hand-kept ledger
            B.warnings.append(f"order id from order-numbering column: {t.name}:{m['order_id']}")
        if "status" not in m and "note" in m:
            m["__status_from_note"] = m["note"]
        B.mapping[t.name] = m
        L = _typed_lines(t, {k: v for k, v in m.items() if not k.startswith("__")})
        if "__status_from_note" in m:
            L["status"] = [status_from_note(v) for v in t.df[m["__status_from_note"]]]
        hints[t.name] = t.year_hint
        parts.append(L)

    if parts:
        L = pd.concat(parts, ignore_index=True)
        # same-order identical lines are an export bug: count once (RB §8). Non-order ledgers keep all rows.
        if "order_id" in L and L["order_id"].notna().any():
            cols = [c for c in L.columns if c != "__src"]
            L = L.loc[~L.astype(str).duplicated(subset=cols)].reset_index(drop=True)
        L = _finish_lines(L, hints)
        L = apply_aliases(L, B.extra.get("aliases", []), B.warnings)
        L, adj = extract_non_goods(L, readme, B.warnings)
        L = split_combined_items(L, B.warnings)
        B.extra["order_adjust"] = adj
        B.lines = L

    # ---------------- order headers
    oparts = []
    for t, kinds in by_role.get("orders", []):
        cols = list(t.df.columns)
        pre = {"order_id": kinds["order"][0]}
        if "customer" in kinds:
            pre["cust_code"] = kinds["customer"][0]
        if "staff" in kinds:
            pre["staff"] = kinds["staff"][0]
        m = dict(pre)
        m.update({k: v for k, v in S.assign(cols, [S.ORDER, S.LINE], taken=set(pre.values())).items()
                  if k not in pre and k not in ("prod_name", "prod_code", "qty", "qty_base", "unit_price",
                                                 "line_amount", "line_disc", "unit", "line_no", "cost_unit")})
        B.mapping[t.name] = m
        o = pd.DataFrame({f: t.df[c].tolist() for f, c in m.items()})
        o["__src"] = t.name
        hints[t.name] = t.year_hint
        oparts.append(o)
    if oparts:
        O = pd.concat(oparts, ignore_index=True)
        O["order_id"] = _strip_codes(O["order_id"])
        O = O.loc[~O.astype(str).duplicated(subset=[c for c in O.columns if c != "__src"])]
        O = O.drop_duplicates("order_id").reset_index(drop=True)
        O = _finish_lines(O, hints)
        B.orders = O

    _merge_orders(B)
    attach_adjustments(B.orders, B.extra.get("order_adjust"))
    debt_from_note(B.orders, B.readme, B.warnings)
    _attach_catalogues(B)
    _payments(B, by_role)
    _returns(B, by_role)
    _finalise(B)
    from .canon_ext import build_ext
    try:
        build_ext(B)
    except Exception as e:  # secondary tables must never break the sales layer
        B.warnings.append(f"build_ext failed: {e!r}")
    from .domain import prepare
    prepare(B)
    return B


def _merge_orders(B: Business):
    L, O = B.lines, B.orders
    if L is None and O is None:
        return
    if L is not None and "order_id" not in L:
        L["order_id"] = [f"__row{i}" for i in range(len(L))]  # ledger not kept by order: each row is one record
        B.warnings.append("lines have no order id: each row treated as its own order")
    if L is not None and O is not None:
        fill = [f for f in LINE_ORDER_LEVEL if f in O.columns]
        Oi = O.set_index("order_id")
        for f in fill:
            mp = Oi[f].to_dict()
            if f not in L or L[f].isna().all():
                L[f] = L["order_id"].map(mp)
            else:
                L[f] = [a if not is_blank(a) else mp.get(o) for a, o in zip(L[f], L["order_id"])]
    if O is None and L is not None:
        agg = {f: "first" for f in LINE_ORDER_LEVEL if f in L.columns}
        O = L.groupby("order_id", sort=False).agg(agg).reset_index()
        B.orders = O
    # statuses
    for df in (B.lines, B.orders):
        if df is not None:
            if "status" in df:
                df["status"] = [s if s in ("completed", "cancelled", "returned", "delivering") else canon_status(s)
                                for s in df["status"]]
                df["status"] = df["status"].fillna("completed")
            else:
                df["status"] = "completed"


def _attach_catalogues(B: Business):
    L, P, C = B.lines, B.products, B.customers
    # ---------- products
    name2code, code2name, code2cat, code2unit, code2cost = {}, {}, {}, {}, {}
    if P is not None:
        for _, r in P.iterrows():
            code = r.get("prod_code")
            nm = r.get("prod_name")
            if not is_blank(code):
                if not is_blank(nm):
                    code2name[code] = str(nm).strip()
                    name2code.setdefault(key(nm), code)
                if not is_blank(r.get("category")):
                    code2cat[code] = str(r["category"]).strip()
                if not is_blank(r.get("unit")):
                    code2unit[code] = str(r["unit"]).strip()
    B.has_prod_codes = bool(code2name) or (L is not None and "prod_code" in L and L["prod_code"].notna().any())
    if L is not None:
        if "prod_code" in L:
            L["prod_code"] = _strip_codes(L["prod_code"])
        names = L["prod_name"] if "prod_name" in L else pd.Series([None] * len(L))
        codes = L["prod_code"] if "prod_code" in L else pd.Series([None] * len(L))
        # name -> code via catalogue (exact key, else catalogue name is a truncated prefix)
        cat_keys = sorted(name2code.items(), key=lambda kv: -len(kv[0]))
        cache = {}

        def link(nm):
            if is_blank(nm):
                return None
            k = key(nm)
            if k in cache:
                return cache[k]
            c = name2code.get(k)
            if c is None:
                for ck, cc in cat_keys:
                    if len(ck) >= 8 and (k.startswith(ck) or ck.startswith(k)):
                        c = cc
                        break
            cache[k] = c
            return c

        pc = [c if not is_blank(c) else link(n) for c, n in zip(codes, names)]
        L["prod_code"] = pc
        L["prod_key"] = [c if c else ("name:" + key(n) if not is_blank(n) else None) for c, n in zip(pc, names)]
        # display name: most frequent spelling in the lines, else catalogue
        disp = {}
        if "prod_name" in L:
            cnt = Counter(zip(L["prod_key"], L["prod_name"].map(lambda v: None if is_blank(v) else str(v).strip())))
            for (k, nm), _ in cnt.most_common():
                if k and nm and k not in disp:
                    disp[k] = nm
        for c, nm in code2name.items():
            disp.setdefault(c, nm)
        B.extra["prod_display"] = disp
        if "category" not in L or L["category"].isna().all():
            L["category"] = L["prod_code"].map(lambda c: code2cat.get(c) if c else None)
        else:
            L["category"] = [a if not is_blank(a) else code2cat.get(c) for a, c in zip(L["category"], L["prod_code"])]
        # a catalogue without item codes ("sổ không có mã hàng: nối qua tên hàng") links by the item name
        if P is not None and not code2name and "prod_name" in P and "category" in P:
            n2c = {"name:" + key(nm): str(c).strip() for nm, c in zip(P["prod_name"], P["category"])
                   if not is_blank(nm) and not is_blank(c)}
            if n2c:
                L["category"] = [a if not is_blank(a) else n2c.get(k) for a, k in zip(L["category"], L["prod_key"])]
        if "prod_name" not in L:
            L["prod_name"] = L["prod_key"].map(disp)
    # ---------- conversions -> qty_base
    if L is not None:
        fac = {}
        base_unit = dict(code2unit)
        CV = B.conversions
        pending = []

        def conv_key(r):
            pk = r.get("prod_code")
            pk = str(pk).strip() if not is_blank(pk) else None
            if pk is None and not is_blank(r.get("prod_name")):
                k = key(r["prod_name"])
                pk = name2code.get(k)
                if pk is None:  # match against line names (catalogue names may be truncated)
                    cands = [x for x in L["prod_key"].dropna().unique() if x.startswith("name:") and
                             (x[5:] == k or (len(k) >= 8 and x[5:].startswith(k)))]
                    pk = cands[0] if cands else "name:" + k
            return pk

        if CV is not None:
            for _, r in CV.iterrows():
                f = r.get("factor")
                if is_blank(f) or (isinstance(f, float) and np.isnan(f)):
                    if isinstance(r.get("factor_via"), tuple):
                        pending.append(r)
                    continue
                pk = conv_key(r)
                if not is_blank(r.get("unit")):
                    fac[(pk, fold(r["unit"]))] = float(f)
                if not is_blank(r.get("base_unit")):
                    base_unit.setdefault(pk, str(r["base_unit"]).strip())
            # 'hộp = 15 vỉ' with 'vỉ = 12 viên': the factor of a bigger unit is stated in the unit just below
            for _ in range(3):
                for r in pending:
                    pk = conv_key(r)
                    n, sub = r["factor_via"]
                    if is_blank(r.get("unit")) or (pk, fold(r["unit"])) in fac:
                        continue
                    below = 1.0 if fold(sub) == fold(base_unit.get(pk) or r.get("base_unit") or "") else fac.get((pk, fold(sub)))
                    if below is not None:
                        fac[(pk, fold(r["unit"]))] = float(n) * below
                        if not is_blank(r.get("base_unit")):
                            base_unit.setdefault(pk, str(r["base_unit"]).strip())
        # conversions written in the README: '- Coca Cola 330ml: 1 thùng = 24 lon'
        for mm in re.finditer(r"^\s*[-*]\s*(.+?):\s*1\s+([^\s=]+(?:\s+\d+\s*\w+)?)\s*=\s*([\d.,]+)\s*([^\s,;]+)", B.readme or "", re.M):
            nm, big, n, small = mm.group(1).strip(), mm.group(2).strip(), to_number(mm.group(3)), mm.group(4).strip()
            if not n:
                continue
            k = key(nm)
            pk = name2code.get(k)
            if pk is None:
                cands = [x for x in L["prod_key"].dropna().unique() if x.startswith("name:") and
                         (x[5:] == k or (len(k) >= 8 and x[5:].startswith(k)))]
                pk = cands[0] if cands else "name:" + k
            fac.setdefault((pk, fold(big)), float(n))
            base_unit.setdefault(pk, small)
        # the same stated in a sentence: 'Ống A, Ống B bán theo bó, 1 bó = 10 cây'
        pn = {k: c for k, c in name2code.items()}
        for pk in L["prod_key"].dropna().unique():
            if str(pk).startswith("name:"):
                pn.setdefault(pk[5:], pk)
        for pk, big, n, small in prose_factors(B.readme, pn):
            fac.setdefault((pk, fold(big)), n)
            base_unit.setdefault(pk, small)
        B.extra["factors"] = fac
        if "qty" not in L:
            if "qty_base" in L:
                L["qty"] = L["qty_base"]
            else:  # never invent quantities: quantity questions will abstain
                L["qty"] = None
                B.warnings.append("no quantity column in sales lines")
        units = L["unit"] if "unit" in L else pd.Series([None] * len(L))
        computed = [q * fac.get((k, fold(u or "")), 1.0) if (q is not None and not (isinstance(q, float) and np.isnan(q))) else None
                    for q, k, u in zip(L["qty"], L["prod_key"], units)]
        if "qty_base" in L:
            L["qty_base"] = [b if b is not None and not (isinstance(b, float) and np.isnan(b)) else c
                             for b, c in zip(L["qty_base"], computed)]
        else:
            L["qty_base"] = computed
        # base unit per product: catalogue/conversion, else the unit of lines where qty == qty_base
        bu = dict(base_unit)
        for k, u, q, qb in zip(L["prod_key"], units, L["qty"], L["qty_base"]):
            if k and k not in bu and u and q is not None and qb is not None and q == qb:
                bu[k] = str(u).strip()
        B.extra["base_unit"] = bu
    # ---------- customers
    code2cust, code2group, code2gender = {}, {}, {}
    if C is not None:
        for _, r in C.iterrows():
            c = r.get("cust_code")
            if is_blank(c):
                continue
            if not is_blank(r.get("cust_name")):
                code2cust[c] = strip_phone(r["cust_name"])
            if not is_blank(r.get("cust_group")):
                code2group[c] = str(r["cust_group"]).strip()
            if not is_blank(r.get("gender")):
                code2gender[c] = str(r["gender"]).strip()
    name_key = _customer_name_keys(B)
    for df in (B.lines, B.orders):
        if df is None:
            continue
        codes = _strip_codes(df["cust_code"]) if "cust_code" in df else pd.Series([None] * len(df), index=df.index)
        names = df["cust_name"] if "cust_name" in df else pd.Series([None] * len(df), index=df.index)
        has_codes = codes.notna().mean() > 0.2
        B.has_cust_codes = B.has_cust_codes or has_codes
        if has_codes:
            df["cust_key"] = codes
            df["cust_disp"] = [code2cust.get(c) or (strip_phone(n) if not is_walkin(n) else None) if c else None
                               for c, n in zip(codes, names)]
        else:
            df["cust_key"] = [None if is_walkin(n) else name_key.get(str(n).strip()) or "name:" + key(strip_phone(n)) for n in names]
            df["cust_disp"] = [None if is_walkin(n) else strip_phone(n) for n in names]
        if "cust_group" not in df or df["cust_group"].isna().all():
            df["cust_group"] = codes.map(lambda c: code2group.get(c) if c else None)
        if code2gender:
            df["gender"] = codes.map(lambda c: code2gender.get(c) if c else None)


def _customer_name_keys(B: Business) -> dict:
    """RB §3, shop without customer codes: two names that differ only in how they are written (case, spacing,
    punctuation, phone formatting, typed without diacritics) are one customer; names with different letters
    ("Đoàn" / "Doãn") or different numbers (another phone) are two. Raw name -> key. The plain folded key is kept
    whenever no split is needed, so other ledgers that link by name still match (ID-27)."""
    import unicodedata
    raw = set()
    for df in (B.lines, B.orders):
        if df is not None and "cust_name" in df:
            raw |= {str(n).strip() for n in df["cust_name"].dropna().unique() if not is_walkin(n)}
    def soft(n):
        t = unicodedata.normalize("NFC", strip_phone(n) or "").lower()
        return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", t)).strip()
    def phone(n):
        d = re.sub(r"\D", "", str(n))
        return d[-9:] if len(d) >= 9 else None
    groups = {}
    for n in raw:
        groups.setdefault(key(strip_phone(n)), []).append(n)
    out = {}
    for k0, names in groups.items():
        if not k0:
            continue
        acc = Counter(soft(n) for n in names if soft(n) != fold(soft(n)))
        phones = Counter(phone(n) for n in names if phone(n))
        top_acc = acc.most_common(1)[0][0] if acc else None
        top_ph = phones.most_common(1)[0][0] if phones else None
        for n in names:
            k = "name:" + k0
            if len(acc) >= 2:
                v = soft(n)
                k += "|" + (v if v != fold(v) else top_acc)
            if len(phones) >= 2:
                k += "#" + (phone(n) or top_ph)
            out[n] = k
    return out


def _payments(B: Business, by_role):
    parts = []
    for t, kinds in by_role.get("payments", []):
        m = S.assign(list(t.df.columns), [S.PAYMENT])
        if "order" in kinds:
            m["order_id"] = kinds["order"][0]
        B.mapping[t.name] = m
        p = pd.DataFrame({f: t.df[c].tolist() for f, c in m.items()})
        if "order_id" in p:
            p["order_id"] = _strip_codes(p["order_id"])
        if "pay_ts" in p:
            p["pay_ts"] = [to_datetime(v) for v in p["pay_ts"]]
        if "amount" in p:
            p["amount"] = [to_number(v) for v in p["amount"]]
        parts.append(p)
    if parts:
        B.payments = pd.concat(parts, ignore_index=True)


def _returns(B: Business, by_role):
    """Orders with any returned item (RB §1): status, a return slip, or a returned quantity on order-lot lines."""
    ret = set()
    for t, kinds in by_role.get("returns", []):
        ret |= set(_strip_codes(t.df[kinds["order"][0]]).dropna())
    for t, kinds in by_role.get("order_lots", []):
        if "order" not in kinds:
            continue
        rq = [c for c in t.df.columns if re.search(r"tra", S.colkey(c))]
        if rq:
            q = t.df[rq[0]].map(lambda v: to_number(v) or 0)
            ret |= set(_strip_codes(t.df.loc[q > 0, kinds["order"][0]]).dropna())
    B.extra["returned_orders"] = ret


def _finalise(B: Business):
    L, O = B.lines, B.orders
    # RB §1: an order belongs to the period of its ORDER date. Some ledgers add a return line dated on the
    # return day; every line takes its order's earliest date (and creation time).
    if L is not None and "date" in L and "order_id" in L:
        real = ~L["order_id"].astype(str).str.startswith("__row")
        if real.any():
            dmin = L.loc[real].groupby("order_id")["date"].transform(lambda s: min((d for d in s if d is not None), default=None))
            L.loc[real, "date"] = dmin
            if "ts" in L and L["ts"].notna().any():
                tmin = L.loc[real].groupby("order_id")["ts"].transform(lambda s: min((t for t in s if t is not None), default=None))
                L.loc[real, "ts"] = tmin
            if O is not None and "date" in O:
                od = L.loc[real].groupby("order_id")["date"].first()
                O["date"] = [d if d is not None else od.get(o) for d, o in zip(O["date"], O["order_id"])]
    ret = B.extra.get("returned_orders", set())
    for df in (L, O):
        if df is None:
            continue
        df["order_id"] = df["order_id"].astype(object)
        st = df["status"].tolist()
        df["status"] = ["returned" if (o in ret and s != "cancelled") else s for o, s in zip(df["order_id"], st)]
        df["valid"] = ~df["status"].isin(["cancelled", "returned"])
    # an order is returned/cancelled as a whole: propagate the worst status across its lines
    if L is not None and O is not None:
        ost = O.set_index("order_id")["status"].to_dict()
        lst = L.groupby("order_id")["status"].agg(lambda s: "cancelled" if (s == "cancelled").any() else
                                                  ("returned" if (s == "returned").any() else s.iloc[0])).to_dict()
        for o, s in lst.items():
            if s in ("cancelled", "returned"):
                ost[o] = s
        O["status"] = O["order_id"].map(ost).fillna(O["status"])
        O["valid"] = ~O["status"].isin(["cancelled", "returned"])
        L["status"] = L["order_id"].map(ost).fillna(L["status"])
        L["valid"] = ~L["status"].isin(["cancelled", "returned"])
        # goods total from lines when the header has none
        if L is not None and "line_amount" in L:
            g = L.groupby("order_id")["line_amount"].sum(min_count=1)
            O["line_goods"] = O["order_id"].map(g)
    # data range
    ds = []
    for df in (L, O):
        if df is not None and "date" in df:
            ds += [d for d in df["date"] if d is not None]
    if ds:
        B.data_start, B.data_end = min(ds), max(ds)
    m = re.search(r"(?:đến hết|den het|tới|đến)\s*(?:ngày\s*)?(\d{1,2})/(\d{1,2})/(\d{4})", B.readme or "")
    if m:
        try:
            B.extra["readme_end"] = dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    caps = set()
    if L is not None:
        caps.add("lines")
        for f in ("prod_key", "category", "staff", "channel", "pay_method", "cust_key", "cust_group", "ts",
                  "cost_unit", "line_disc", "unit", "gender", "table_no", "area"):
            if f in L and L[f].notna().any():
                caps.add(f)
    if O is not None:
        caps.add("orders")
        for f in ("goods", "total", "paid", "debt", "pay_method", "channel", "staff", "shipping", "order_disc", "ts"):
            if f in O and O[f].notna().any():
                caps.add(f)
    for r in B.extra:
        if B.extra[r] and r not in ("prod_display", "factors", "base_unit", "returned_orders", "readme_end", "order_adjust"):
            caps.add("role:" + r)
    if B.payments is not None:
        caps.add("payments")
    if B.extra.get("returned_orders"):
        caps.add("returns")
    B.caps = caps


def raw_evidence(B: Business) -> str:
    """All raw column names (normalised) + README, used to tell 'not recorded' from 'not mapped'."""
    if "raw_text" not in B.extra:
        cols = []
        for tabs in B.extra.values():
            if isinstance(tabs, list):
                for t in tabs:
                    if hasattr(t, "df") and t.df is not None:
                        # Export templates retain columns such as gender/address
                        # even when the shop never records a single value.
                        cols += [S.colkey(c) for c in t.df.columns if not t.df[c].map(is_blank).all()]
        # README: only the names it puts in bold (column names, ledger terms), not its free text — a sentence such
        # as "khách lẻ nếu không lưu" or "không ghi nợ" is no evidence that the shop records stock or debt (ID-25)
        bold = re.findall(r"\*\*([^*]{1,60})\*\*", B.readme or "")
        cols = [c for c in cols if not re.search(_NORM_COLS, c)]
        B.extra["raw_text"] = " | ".join(sorted(set(cols))) + " || " + " | ".join(sorted({fold(b).strip() for b in bold}))
    return B.extra["raw_text"]


# stock norms of a product list ("Tồn lớn nhất", "Định mức tồn tối thiểu") are no stock figure
_NORM_COLS = r"dinh muc|\bton (lon|nho) nhat\b|\bton toi (thieu|da)\b|\bton (min|max)\b"


CONCEPT_EVIDENCE = {
    "category": r"nhom|danh muc|phan loai|loai hang|loai san pham",
    "staff": r"nhan vien|nguoi ban|\bnv\b|\btho\b|thu ngan",
    "pay": r"thanh toan|pttt|httt|tra bang|hinh thuc|phuong thuc",
    "channel": r"kenh|nguon|ban qua|loai ban",
    "cust_group": r"nhom khach|loai khach|loai hinh khach|kieu khach|hang (khach|thanh vien|the)|(^|\| )hang( \||$)",
    "ts": r"\bgio\b|thoi gian tao|thoi gian lap|gio tao|gio ban",
    "orders": r"don|hoa don|ban|ngay",
    "cost": r"gia von",
    "stock": r"\bton\b|kho",
    "purchase": r"nhap",
    "debt": r"\bno\b|cong no|da tra|con lai|chua tra|mua chiu",
    "customer": r"khach",
    "rx": r"ke don|theo don",
    "ingredient": r"hoat chat|thanh phan",
    "gender": r"gioi tinh|nam nu",
    "address": r"dia chi|addr|\bduong\b|\bphuong\b|\bquan huyen\b",
    "expense": r"chi phi|ngay chi|tien chi",
    "reason": r"ly do|li do|nguyen nhan|reason|\bvi sao\b",
}


def concept_recorded(B: Business, concept: str) -> bool:
    pat = CONCEPT_EVIDENCE.get(concept)
    return bool(pat and re.search(pat, raw_evidence(B)))
