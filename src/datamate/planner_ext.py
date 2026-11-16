"""A0 rules for debt, purchases, stock, selling price, price-increase effect and unsold items.
Returns an IR dict, or None when the question is not of these kinds (or cannot be planned safely)."""
from __future__ import annotations

import datetime as dt
import re

from .planner_rules import UNIT_WORDS, filters_from

_DAYRX = r"(3[01]|[12]\d|0?[1-9])\s*/\s*(1[0-2]|0?[1-9])\s*/\s*(20\d{2})"


def _day(m):
    return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))


def state_date(n: str, ctx) -> dt.date:
    """'đến hết ngày X', 'cuối ngày X', 'hết hôm nay' -> X (default today)."""
    m = re.search(rf"(?:den het|toi het|het|cuoi|tinh den|den) (?:ngay )?{_DAYRX}", n) or re.search(_DAYRX, n)
    if m:
        return _day(m)
    if re.search(r"hom qua", n):
        return ctx.today - dt.timedelta(days=1)
    return ctx.today


def _prod(n, ctx):
    f = filters_from(n, ctx, allow=("products",))
    return f.get("products")


def _unit(n):
    m = re.search(rf"(?:mot|1|moi|bao nhieu|may|so) ({UNIT_WORDS})\b", n)
    return m.group(1) if m else None


def plan_ext(n: str, ps, ctx):
    P = ps[0][0] if ps else None

    # ------------------------------------------------------------------ price increase effect
    if re.search(r"doi gia|tang gia|len gia", n) and re.search(r"phan tram|%", n):
        prods = _prod(n, ctx)
        mN = re.search(r"(\d+) ngay (?:ke tu|tinh tu|tu)", n) or re.search(r"(\d+) ngay", n)
        days = [p for p, _ in ps if p["kind"] == "day"]
        if prods and mN:
            if days:
                D = dt.date.fromisoformat(days[0]["date"])
            else:  # no day written: the day the price became the stated new price (price history)
                from .library_ext import price_change_date, stated_new_price
                D = price_change_date(ctx.B, set(prods), stated_new_price(n))
                if D is None:
                    return None
            return {"op": "price_effect", "products": prods, "date": D.isoformat(), "n": int(mN.group(1))}
        return None

    # ------------------------------------------------------------------ selling price on a day
    if re.search(r"gia ban|don gia|gia bao nhieu|gia mot|ban .* gia", n) and not re.search(r"nhap|binh quan|tang gia|doi gia", n):
        days = [p for p, _ in ps if p["kind"] == "day"]
        prods = _prod(n, ctx)
        if days and prods:
            return {"op": "price_on", "date": days[0]["date"], "products": prods, "unit": _unit(n)}
        return None

    # ------------------------------------------------------------------ purchases
    if re.search(r"\bnhap\b|nha cung cap|phieu nhap|\bncc\b", n):
        if re.search(r"nhap(?: (?:vo|vao|ve|zia|z ia))? tru (?:tong |so )?(?:\w+ )?ban|chenh (lech )?nhap va ban|nhap tru di ban|so nhap tru so ban", n) and P:
            prods = _prod(n, ctx)
            if prods:
                return {"op": "pur_minus_sales", "period": P, "products": prods, "unit": _unit(n)}
            return None
        if re.search(r"binh quan|trung binh", n) and P:
            prods = _prod(n, ctx)
            if prods:
                return {"op": "avg_pur_price", "period": P, "products": prods, "unit": _unit(n)}
            return None
        if P and re.search(rf"(?:bao nhieu|may|so) ({UNIT_WORDS})\b", n) and not re.search(r"\bban\b|tien|gia tri", n):
            prods = _prod(n, ctx)
            if prods:
                return {"op": "pur_qty", "period": P, "products": prods, "unit": _unit(n)}
        if re.search(r"nha cung cap|\bncc\b", n) and P:
            if re.search(r"(?:nha cung cap|ncc)?\s*(?:chinh|chu luc)|nhieu phieu|nhieu lan", n):
                return {"op": "top_supplier", "period": P, "count": True}
            if re.search(r"nhieu (tien )?nhat|cao nhat|lon nhat", n):
                return {"op": "top_supplier", "period": P, "count": False}
            return {"op": "top_supplier", "period": P, "count": True}
        if P and re.search(r"tien|gia tri|bao nhieu", n) and not _prod(n, ctx):
            return {"op": "pur_value", "period": P}
        return None

    # ------------------------------------------------------------------ debt
    if re.search(r"\bno\b|cong no|con thieu|mua chiu|ghi no|tra no|thu no|tuoi no", n):
        if re.search(r"tra gop|gop thang|ky gop|qua han", n):
            return None
        if re.search(r"no them|ghi no them|mua chiu them|tra (no )?(duoc|dc)|tra no|thu no|thu duoc|tra bot|thu hoi", n) and P and P["kind"] not in ("day",):
            cust = filters_from(n, ctx, allow=("customers",)).get("customers")
            # "khách <Tên>" that cannot be linked: not the whole shop. "khách trả nợ", "khách mua chịu": the whole shop
            mk = re.search(r"\bkhach (?:hang )?([a-z]+)", n)
            if mk and not cust and mk.group(1) not in ("tra", "no", "mua", "con", "da", "ghi", "thanh", "dong", "gop",
                                                        "cho", "duoc", "dc", "le", "quen", "si", "thieu", "chi", "noi"):
                return None
            parts = []
            for m in re.finditer(r"no them|mua chiu them|tra (?:no )?(?:duoc|dc)|tra bot(?: no)?|tra no|thu (?:duoc )?no|thu no|thu hoi", n):
                w = "new" if ("them" in m.group(0)) else "repaid"
                if w not in parts:
                    parts.append(w)
            if not parts:
                return None
            return {"op": "debt_flow", "period": P, "customers": cust, "parts": parts}
        X = state_date(n, ctx).isoformat()
        if re.search(r"(bao nhieu|may|so|dem) (khach|nguoi)|(bao nhieu|may|nhieu|mi) (nguoi|ngui)\b", n):
            return {"op": "debt", "mode": "n_customers", "date": X}
        km = re.search(r"(?:top )?(\d{1,2}) (?:khach|nguoi)", n)
        if km or re.search(r"khach nao .*nhieu nhat|ai no nhieu nhat|no nhieu nhat", n):
            k = int(km.group(1)) if km else 1
            table = bool(re.search(r"kem|moi nguoi|tung nguoi|so tien|so no|bang", n))
            return {"op": "debt", "mode": "top", "date": X, "k": k, "table": table, "single": km is None and not table}
        b = re.findall(r"(\d+)\s*(?:–|-|den)\s*(\d+) ngay", n)
        if b:
            buckets = [(int(x), int(y)) for x, y in b]
            mo = re.search(r"(?:tren|qua|hon) (\d+) ngay", n)
            if mo:
                buckets.append((int(mo.group(1)) + 1, None))
            return {"op": "debt", "mode": "buckets", "date": X, "buckets": buckets}
        mo = re.search(r"(?:tren|qua|hon) (\d+) ngay", n)
        if mo:
            return {"op": "debt", "mode": "total", "date": X, "min_age": int(mo.group(1)) + 1}
        mo = re.search(r"tu (\d+) ngay tro len", n)
        if mo:
            return {"op": "debt", "mode": "total", "date": X, "min_age": int(mo.group(1))}
        cust = filters_from(n, ctx, allow=("customers",)).get("customers")
        if cust:
            return {"op": "debt", "mode": "customer", "date": X, "customers": cust}
        if re.search(r"\bkhach\b(?! (con|hang con|dang))", n) and re.search(r"khach [a-z]+ [a-z]+ [a-z]+ (con )?no", n):
            return None  # names a customer we could not link
        return {"op": "debt", "mode": "total", "date": X}

    # ------------------------------------------------------------------ unsold
    if re.search(r"\b(bi|mon|hang|mat hang|san pham|sp) e\b|khong ban duoc|chua ban|khong ai mua|ban khong duoc|khong ban (ra|duoc)|khong co don nao", n) and P:
        if re.search(r"liet ke|nhung mat hang nao|mat hang nao|ke ten", n):
            return {"op": "unsold", "period": P, "mode": "list", "active_only": bool(re.search(r"van dang ban|dang kinh doanh", n))}
        return {"op": "unsold", "period": P, "mode": "count", "active_only": bool(re.search(r"van dang ban|dang kinh doanh", n))}

    # ------------------------------------------------------------------ lots / expiry (rulebook "Hàng hết hạn trong N
    # ngày tới", "Lô gần hết hạn nhất"); D is the stock day, the window is on the expiry date
    if re.search(r"het han|han dung|han su dung|\bhsd\b|can date", n):
        days = [_day(m) for m in re.finditer(_DAYRX, n)]
        if re.search(r"(gan|sap|som) het han nhat|can date nhat|het han (som|truoc) nhat|gan date nhat", n):
            prods = _prod(n, ctx)
            if not prods or len(prods) != 1:
                return None
            D = days[0] if days else ctx.today
            return {"op": "lots", "mode": "earliest", "date": D.isoformat(), "products": prods}
        mN = re.search(r"\b(\d+) ngay (?:toi|nua|sap toi|tiep theo)\b", n)
        rng = re.search(rf"tu (?:ngay )?{_DAYRX} (?:den|toi) (?:het )?(?:ngay )?{_DAYRX}", n)
        ir = None
        if rng:
            a = dt.date(int(rng.group(3)), int(rng.group(2)), int(rng.group(1)))
            b = dt.date(int(rng.group(6)), int(rng.group(5)), int(rng.group(4)))
            st = re.search(rf"(?:ton kho|tinh tai|tinh den het|tinh den|den het|tai) (?:ngay )?{_DAYRX}", n)
            D = _day(st) if st and _day(st) != b else a
            ir = {"op": "lots", "date": D.isoformat(), "start": a.isoformat(), "end": b.isoformat()}
        elif re.search(rf"tu (?:nay|hom nay|bay gio) (?:den|toi) (?:het )?(?:ngay )?{_DAYRX}", n):
            m2 = re.search(rf"tu (?:nay|hom nay|bay gio) (?:den|toi) (?:het )?(?:ngay )?{_DAYRX}", n)
            b = dt.date(int(m2.group(3)), int(m2.group(2)), int(m2.group(1)))
            st = [d for d in days if d != b]
            D = st[0] if st else ctx.today
            ir = {"op": "lots", "date": D.isoformat(), "start": D.isoformat(), "end": b.isoformat()}
        elif mN:
            D = state_date(n, ctx)
            ir = {"op": "lots", "date": D.isoformat(), "n": int(mN.group(1))}
        if ir is None:
            return None
        if re.search(r"tien von|von|gia tri|bao nhieu tien|dong", n):
            ir["mode"] = "value"
        elif re.search(r"(may|bao nhieu|so) lo\b", n):
            ir["mode"] = "n_lots"
        elif re.search(r"(may|bao nhieu|so) (mat hang|san pham|sp|thuoc|loai|mon)", n):
            ir["mode"] = "n_products"
        elif re.search(r"\bnao\b|nhung|liet ke|\bke\b|danh sach|gom", n):
            ir["mode"] = "list"
        else:
            return None
        prods = _prod(n, ctx)
        if prods:
            ir["products"] = prods
        return ir

    # ------------------------------------------------------------------ stock
    # an item name with "kho" in it ("rau củ kho quẹt", "khô mực") is no stock cue
    _pk, _ptxt = ctx.linker.products(getattr(ctx, "qraw", n))
    n_s = n.replace(_ptxt, " ") if _pk and _ptxt and _ptxt in n else n
    if re.search(r"\bkho\b|ton cuoi|het hang|con hang|\bcon (lai )?(may|bao nhieu)|\bton\b(?= (bao|may|duoc|kho|cuoi|nhieu|lai))", n_s):
        if re.search(r"het han|han dung|han su dung", n):
            return None
        X = state_date(n, ctx).isoformat()
        if re.search(r"gia von|gia tri|tien hang", n) and re.search(r"kho|ton", n):
            return {"op": "stock", "mode": "value", "date": X}
        prods = _prod(n, ctx)
        if not prods:
            return None
        split = re.search(rf"(?:may|bao nhieu) ({UNIT_WORDS})(?: [0-9a-z]+)? (?:chan|nguyen)", n)
        if not split and re.search(r"\b(chan|nguyen)\b", n) and re.search(r"\ble\b", n):
            # "bao nhiêu hộp <tên hàng có '20 viên'> nguyên và bao nhiêu vỉ lẻ": the unit asked first is the big one
            split = re.search(rf"(?:may|bao nhieu|duoc) ({UNIT_WORDS})\b", n) or re.search(rf"\b({UNIT_WORDS}) (?:chan|nguyen)\b", n)
        if split:
            ir = {"op": "stock", "mode": "split", "date": X, "products": prods, "big": split.group(1)}
            sm = re.search(rf"(?:may|bao nhieu) ({UNIT_WORDS}) le\b", n)
            if sm and sm.group(1) != split.group(1):
                ir["small"] = sm.group(1)
            return ir
        return {"op": "stock", "mode": "qty", "date": X, "products": prods, "unit": _unit(n)}
    return None
