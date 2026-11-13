"""Canonical tables for the less frequent concepts: purchases, stock snapshots, price history,
lots/expiry, drug info, staff and supplier names, expenses. Kept separate from canon.py so the
core sales layer stays small and stable."""
from __future__ import annotations

import re

import pandas as pd

from . import schema as S
from .parse import is_blank, to_bool, to_date, to_datetime, to_number, to_qty
from .text import key

PURCHASE = {
    "pur_id": ["so phieu", "ma nhap hang", "ma phieu nhap", "ma don nhap", "ma phieu", "so phieu nhap"],
    "date": ["ngay nhap", "ngay nhap kho", "ngay phieu", "thoi gian", "ngay"],
    "supplier": ["nha cung cap", "ma ncc", "ma nha cung cap", "ncc"],
    "total": ["can tra ncc", "tong tien phieu", "tong gia tri nhap", "tong tien"],
    "status": ["trang thai phieu", "trang thai", "tinh trang"],
    "note": ["ghi chu", "ghi chu", "note", "luu y", "noi dung", "dien giai", "mo ta"],
    "prod_code": S.LINE["prod_code"], "prod_name": S.LINE["prod_name"],
    "unit": ["dvt nhap", "dvt", "don vi tinh", "don vi"],
    "qty_base": ["so luong dvt co ban", "sl nhap dvt co ban", "sl nhap quy doi", "so luong quy doi"],
    "qty": ["sl nhap", "so luong nhap", "so luong", "sl"],
    "price": ["gia nhap", "don gia nhap", "don gia"],
    "amount": ["thanh tien"],
    "lot": ["ma lo", "lo"], "expiry": ["han su dung", "hsd"],
}
STOCK = {"prod_code": S.LINE["prod_code"], "prod_name": S.LINE["prod_name"] + ["ten san pham"],
         "unit": ["dvt", "don vi tinh", "don vi", "dv goc"],
         "stock": ["ton cuoi ky", "ton cuoi", "ton thuc", "ton kho"]}
PRICE = {"prod_code": S.LINE["prod_code"], "prod_name": S.LINE["prod_name"] + ["dien giai", "ten hang", "item"],
         "date": ["ngay ap dung"], "new": ["gia moi", "gia ban le", "gia"], "old": ["gia cu"]}
DRUG = {"prod_code": S.LINE["prod_code"], "ingredient": ["hoat chat", "thanh phan chinh"],
        "rx": ["thuoc ke don", "ke don", "ban theo don"]}
LOTS = {"pur_id": PURCHASE["pur_id"], "prod_code": S.LINE["prod_code"], "lot": ["ma lo", "lo"],
        "expiry": ["han su dung", "hsd"], "qty_base": ["so luong dvt co ban", "sl nhap dvt co ban", "sl nhap quy doi",
                                                       "so luong nhap", "sl nhap"], "price": ["don gia nhap", "gia nhap"]}
EXPENSE = {"date": ["ngay chi", "ngay mua", "ngay"], "amount": ["so tien", "tien chi", "tien"],
           "kind": ["muc", "nhom", "loai"], "note": ["ghi chu", "luu y"]}


def _frame(t, spec, kinds=None, pre=None):
    m = dict(pre or {})
    m.update({k: v for k, v in S.assign(list(t.df.columns), [spec], taken=set(m.values())).items() if k not in m})
    if kinds:
        if "product" in kinds and "prod_code" in spec:
            m["prod_code"] = kinds["product"][0]
        if "purchase" in kinds and "pur_id" in spec:
            m["pur_id"] = kinds["purchase"][0]
        if "supplier" in kinds and "supplier" in spec:
            m["supplier"] = kinds["supplier"][0]
        if "lot" in kinds and "lot" in spec:
            m["lot"] = kinds["lot"][0]
    df = pd.DataFrame({f: t.df[c].tolist() for f, c in m.items()})
    df["__src"] = t.name
    return df, m


def _prod_key_fn(B):
    """name/code -> prod_key using the same keys as the sales lines."""
    L = B.lines
    name2key = {}
    if L is not None and "prod_key" in L:
        for pk, nm in set(zip(L["prod_key"], L.get("prod_name", L["prod_key"]))):
            if pk and isinstance(nm, str):
                name2key.setdefault(key(nm), pk)
    for pk, nm in B.extra.get("prod_display", {}).items():
        name2key.setdefault(key(nm), pk)
    if B.products is not None and "prod_name" in B.products and "prod_code" in B.products:
        for c, nm in zip(B.products["prod_code"], B.products["prod_name"]):
            if isinstance(nm, str) and isinstance(c, str):
                name2key.setdefault(key(nm), c.strip())
    keys_sorted = sorted(name2key.items(), key=lambda kv: -len(kv[0]))

    def f(code, name):
        if not is_blank(code):
            return str(code).strip()
        if is_blank(name):
            return None
        k = key(name)
        if k in name2key:
            return name2key[k]
        for nk, pk in keys_sorted:
            if len(k) >= 8 and (nk.startswith(k) or k.startswith(nk)) and len(nk) >= 8:
                return pk
        return "name:" + k
    return f


def build_ext(B):
    roles = B.extra
    pk = _prod_key_fn(B)
    fac = B.extra.get("factors", {})
    from .text import fold

    # ---------------- names of suppliers / staff
    sup = {}
    for t in roles.get("suppliers", []):
        df, m = _frame(t, {"code": ["ma nha cung cap", "ma ncc"], "name": ["ten goi", "ten nha cung cap", "ten"]})
        if "code" in df and "name" in df:
            sup.update({str(a).strip(): str(b).strip() for a, b in zip(df["code"], df["name"]) if not is_blank(a)})
    B.extra["supplier_names"] = sup
    staff = {}
    for t in roles.get("staff", []):
        df, m = _frame(t, {"code": ["ma nhan vien", "ma nv"], "name": ["ten goi", "ho ten", "ten nhan vien", "ten"]})
        if "code" in df and "name" in df:
            staff.update({str(a).strip(): str(b).strip() for a, b in zip(df["code"], df["name"]) if not is_blank(a)})
        elif "name" in df:
            staff.update({str(b).strip(): str(b).strip() for b in df["name"] if not is_blank(b)})
    B.extra["staff_names"] = staff
    B.extra["staff_by_name"] = {key(v): k for k, v in staff.items()}

    # ---------------- drug info
    rx, ing = {}, {}
    for t in roles.get("drug", []):
        kinds = {}
        k, share = S.id_kind(t.df[t.df.columns[0]])
        df, m = _frame(t, DRUG)
        for c in t.df.columns:
            kk, sh = S.id_kind(t.df[c])
            if kk == "product" and sh > 0.8:
                df["prod_code"] = t.df[c].tolist()
        for _, r in df.iterrows():
            code = r.get("prod_code")
            if is_blank(code):
                continue
            code = str(code).strip()
            if "rx" in df and not is_blank(r.get("rx")):
                b = to_bool(r["rx"])
                if b is not None:
                    rx[code] = b
            if "ingredient" in df and not is_blank(r.get("ingredient")):
                ing[code] = str(r["ingredient"]).strip()
    if rx:
        B.extra["rx"] = rx
    if ing:
        B.extra["ingredient"] = ing

    # ---------------- purchases
    heads, lines = [], []
    for t in roles.get("purchases", []):
        df, m = _frame(t, PURCHASE, _kinds(t))
        heads.append(df)
    for t in roles.get("purchase_lines", []):
        df, m = _frame(t, PURCHASE, _kinds(t))
        lines.append(df)
    H = pd.concat(heads, ignore_index=True) if heads else None
    PL = pd.concat(lines, ignore_index=True) if lines else None
    if PL is not None:
        if "pur_id" in PL:
            PL["pur_id"] = PL["pur_id"].map(lambda v: None if is_blank(v) else str(v).strip())
        if H is not None and "pur_id" in H and "pur_id" in PL:
            H["pur_id"] = H["pur_id"].map(lambda v: None if is_blank(v) else str(v).strip())
            Hi = H.drop_duplicates("pur_id").set_index("pur_id")
            for f in ("date", "supplier", "status", "note", "total"):
                if f in Hi and (f not in PL or PL[f].isna().all()):
                    PL[f] = PL["pur_id"].map(Hi[f].to_dict())
        PL["date"] = [to_date(v) for v in PL["date"]] if "date" in PL else None
        PL["prod_key"] = [pk(c, n) for c, n in zip(PL.get("prod_code", [None] * len(PL)), PL.get("prod_name", [None] * len(PL)))]
        for f in ("price", "amount", "total"):
            if f in PL:
                PL[f] = [to_number(v) for v in PL[f]]
        if "qty" in PL:
            q = [to_qty(v) for v in PL["qty"]]
            PL["qty"] = [a for a, _ in q]
            if "unit" not in PL:
                PL["unit"] = [u for _, u in q]
        if "qty_base" in PL:
            PL["qty_base"] = [to_qty(v)[0] for v in PL["qty_base"]]
        else:
            PL["qty_base"] = [q * fac.get((k, fold(u or "")), 1.0) if q is not None else None
                              for q, k, u in zip(PL.get("qty", [None] * len(PL)), PL["prod_key"], PL.get("unit", [None] * len(PL)))]
        if "amount" not in PL or PL["amount"].isna().all():
            if "price" in PL and "qty" in PL:
                PL["amount"] = [p * q if p is not None and q is not None else None for p, q in zip(PL["price"], PL["qty"])]
        PL["cancelled"] = [bool(re.search(r"\bhuy\b|cancel", fold(s))) if isinstance(s, str) else False for s in PL.get("status", [None] * len(PL))]
        PL["supplier_name"] = [sup.get(str(s).strip(), str(s).strip()) if not is_blank(s) else None for s in PL.get("supplier", [None] * len(PL))]
        if "expiry" in PL:
            PL["expiry"] = [to_date(v) for v in PL["expiry"]]
        B.extra["pur_lines"] = PL
    if H is not None:
        H["date"] = [to_date(v) for v in H["date"]] if "date" in H else None
        if "total" in H:
            H["total"] = [to_number(v) for v in H["total"]]
        H["cancelled"] = [bool(re.search(r"\bhuy\b|cancel", fold(s))) if isinstance(s, str) else False for s in H.get("status", [None] * len(H))]
        H["supplier_name"] = [sup.get(str(s).strip(), str(s).strip()) if not is_blank(s) else None for s in H.get("supplier", [None] * len(H))]
        B.extra["pur_heads"] = H

    # ---------------- lots
    lots = []
    for t in roles.get("lots", []):
        df, m = _frame(t, LOTS, _kinds(t))
        lots.append(df)
    if lots:
        LT = pd.concat(lots, ignore_index=True)
        LT["prod_key"] = [pk(c, None) for c in LT.get("prod_code", [None] * len(LT))]
        if "expiry" in LT:
            LT["expiry"] = [to_date(v) for v in LT["expiry"]]
        if "qty_base" in LT:
            LT["qty_base"] = [to_number(v) for v in LT["qty_base"]]
        B.extra["lot_table"] = LT

    # ---------------- stock snapshots
    snaps = []
    for t in roles.get("stock", []):
        df, m = _frame(t, STOCK, _kinds(t))
        snaps.append(df)
    if B.products is not None and "stock" in B.products:
        P = B.products
        snaps.append(pd.DataFrame({"prod_code": P.get("prod_code"), "prod_name": P.get("prod_name"),
                                   "unit": P.get("unit"), "stock": P["stock"]}))
    # stock-movement ledger with a running balance ("the_kho.TonCuoi"): the stock at a moment is the balance on the
    # product's last movement up to that moment (README convention); the end-of-data balance is the snapshot.
    led = []
    for t in roles.get("stock_moves", []):
        cols = list(t.df.columns)
        bal = S.find_cols(cols, r"^ton cuoi$", r"^ton sau", r"^so du$", r"^ton con lai$")
        ts = S.find_cols(cols, r"^ngay gio", r"^thoi gian", r"^ngay phat sinh", r"^ngay$")
        kinds = _kinds(t)
        code = kinds["product"][0] if "product" in kinds else next(iter(S.find_cols(cols, r"^ma (hang|hang hoa|sp|san pham)$")), None)
        if bal and ts and code:
            br = next(iter(S.find_cols(cols, r"^ma chi nhanh$", r"^chi nhanh$")), None)
            led.append(pd.DataFrame({"prod_key": [pk(c, None) for c in t.df[code]],
                                     "ts": pd.to_datetime(t.df[ts[0]], errors="coerce"),
                                     "branch": t.df[br].tolist() if br else None,
                                     "bal": [to_number(v) for v in t.df[bal[0]]], "__seq": range(len(t.df))}))
    if led:
        LG = pd.concat(led, ignore_index=True).dropna(subset=["prod_key", "ts"]).sort_values(["ts", "__seq"], kind="stable")
        B.extra["stock_ledger"] = LG
        last = LG.groupby(["prod_key", "branch"], dropna=False).tail(1)
        snaps.append(pd.DataFrame({"prod_code": last["prod_key"].tolist(), "prod_name": None, "unit": None,
                                   "stock": last["bal"].tolist()}))
        B.warnings.append(f"stock from movement ledger ({len(LG)} rows)")
    if snaps:
        ST = pd.concat(snaps, ignore_index=True)
        ST["prod_key"] = [pk(c, n) for c, n in zip(ST.get("prod_code", [None] * len(ST)), ST.get("prod_name", [None] * len(ST)))]
        ST["stock"] = [to_number(v) for v in ST["stock"]]
        B.extra["stock_snapshot"] = ST

    # ---------------- price history
    ph = []
    for t in roles.get("price_history", []):
        df, m = _frame(t, PRICE, _kinds(t))
        ph.append(df)
    if ph:
        PH = pd.concat(ph, ignore_index=True)
        PH["prod_key"] = [pk(c, n) for c, n in zip(PH.get("prod_code", [None] * len(PH)), PH.get("prod_name", [None] * len(PH)))]
        PH["date"] = [to_date(v) for v in PH["date"]]
        for f in ("new", "old"):
            if f in PH:
                PH[f] = [to_number(v) for v in PH[f]]
        B.extra["price_history"] = PH

    # ---------------- expenses
    ex = []
    for t in roles.get("expenses", []):
        df, m = _frame(t, EXPENSE)
        ex.append(df)
    if ex:
        EX = pd.concat(ex, ignore_index=True)
        EX["date"] = [to_date(v) for v in EX["date"]]
        EX["amount"] = [to_number(v) for v in EX["amount"]]
        B.extra["expenses"] = EX
    for name in ("pur_lines", "pur_heads", "stock_snapshot", "stock_ledger", "price_history", "lot_table", "expenses"):
        if name in B.extra:
            B.caps.add(name)
    if "rx" in B.extra:
        B.caps.add("rx")
    if "ingredient" in B.extra:
        B.caps.add("ingredient")


def _kinds(t):
    kinds = {}
    for c in t.df.columns:
        k, share = S.id_kind(t.df[c])
        if k and share >= 0.8:
            kinds.setdefault(k, []).append(c)
    return kinds
