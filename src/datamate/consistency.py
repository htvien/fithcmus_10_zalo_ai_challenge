"""Question-plan consistency: does a plan cover what the question explicitly asks for?

The rule planner was written on the train phrasings. On new phrasings it often drops a clause and still answers:
"mấy đơn doanh thu từ 180.000đ trở lên" becomes a plain order count, "lên hay xuống bao nhiêu %" a revenue total,
"doanh thu tháng 5, 6, 7 lần lượt" a two-month series. Each facet below is a surface cue in the normalised question
(generic Vietnamese, also present in the train questions) and a test on the plan or the answer type. A plan that
misses a facet is an incomplete reading of the question.

`violations()` is used by fusion (run.fuse) to pick between two disagreeing plans and to abstain on a single plan
that misses a facet. It never changes an answer. Rationale and measurements: research/implementation_decisions.md ID-19.
"""
from __future__ import annotations

import re

from .text import fold

_NUM = r"\d[\d.,]*"
_THRESH = re.compile(r"\btro (len|xuong)\b|\bit nhat\b|\btoi thieu\b|\b(tren|duoi|vuot) (?!1 (don|dh)\b)" + _NUM)
_PCT = re.compile(r"\b(bao nhieu|may|nhieu|nhiu|bn)\s*%|phan tram|tang truong|\bty le\b|\bti le\b")  # "0,9%" in a product name is not a question about percent
_WHICH = re.compile(r"\b(nao|ai|gi)\b")
_MULTI = re.compile(r"\blan (luot|nuot)\b|\btung (thang|ngay|tuan|quy|nam|ben|nhom|loai|kenh|ca)\b|\bmoi nhom\b"
                    r"|\b(tach|chia) theo\b|\bbao nhieu\b[^?]*(\bva\b|\bvoi\b|,)[^?]*\bbao nhieu\b"
                    r"|\bmoi (loai|ben|kenh|nhom|hinh thuc|ca)\s+(la\s+)?(bao nhieu|bn|nhieu|nhiu|may|duoc|ra sao)\b|\bcac don\b[^?]*\b(va|voi)\b[^?]*\bcac don\b"
                    r"|\btop (\d+|hai|ba|bon|nam|sau|bay|tam|chin|muoi)\b"
                    r"|\b([2-9]|hai|ba|bon|nam) (khach|mon|mat hang|san pham|nhan vien|nha cung cap|ncc)\b[^?]*\bnhat\b")
_COUNTWORD = re.compile(r"\b(bao nhieu|may|nhieu|nhiu)\b")
_BOOL = re.compile(r"(\bphai (khong|ko|k)|\bdung (khong|ko)|\bkhong|\bko|\bhong|\bha|\bko nhi|\bkhong nhi)\s*\??\s*$")
_WHEN = re.compile(r"\b(thang|ngay|thu|tuan|quy|hom|bua|khung gio|gio) ?nao\b|(?<!doanh )(?<!tien )\bthu may\b(?! (cu|dong|tien))")
_DAYS = re.compile(r"\b(may|bao nhieu) (bua|ngay|hom)\b")
_LASTN = re.compile(r"\b([2-9]|[1-9]\d) (ngay|tuan) (qua|gan (nhat|day)|vua qua)\b")
_TO_TODAY = re.compile(r"\bdau (thang|nam|tuan|quy)\b.*\b(den|toi)\b.*\b(hom nay|nay|gio)\b")
_MONTH_YEAR = re.compile(r"(?<![\d/])(?:thang\s*)?(\d{1,2})\s*[/-]\s*(\d{4}|\d{2})(?![\d/])")
_MONTH_LIST = re.compile(r"\bthang\s*(\d{1,2}(?:\s*(?:,|va|\bthang\b)\s*(?:thang\s*)?\d{1,2})*)(?!\s*[/-]?\s*\d)(?:\s*nam\s*(\d{4}))?")
_RANGE = re.compile(r"\btu\b.*\b(den|toi)\b")
_ASK = re.compile(r"\b(bao nhieu|may|nhieu|nhiu|bn)\b")
_AOV = re.compile(r"\b(binh quan|trung binh|bq|tb)\b[^?]*\b(moi|1|mot|tren)\b[^?]*\b(don|dh|hoa don|o do|lan mua|phieu|luot)\b"
                  r"|\bgia tri (trung binh|binh quan)\b|\b(moi|1|mot) (don|dh|hoa don|phieu)\b[^?]*\b(binh quan|trung binh|bq)\b")
_AOV_LOOSE = re.compile(r"\b(binh quan|trung bi\w*|bq|tb|gia tri|sop)\b|\b(moi|1|mot|tren) (don|dh|hoa don|o do)\b")
_ORDERS_ASK = re.compile(r"\b(bao nhieu|may|mi|nhieu|nhiu|bn) (don|dh|hoa don|o do|phieu|luot xe|luot)\b")
_TIME_ASK = re.compile(r"\w*nao\b|(?<!doanh )(?<!tien )\bthu may\b(?! (cu|dong|tien|may))|\bmay gio\b")
_TREND = re.compile(r"\b(thang|tuan|ngay|nam|quy) sau\b.*\b(thang|tuan|ngay|nam|quy) truoc\b")
_WHICH_ENTITY = re.compile(r"\b(khach|ncc|nha cung cap|mon|mat hang|san pham|nhan vien|nhom hang|loai hang|kenh|mau|dong may)( hang)? ?nao\b"
                           r"|\bai (la|mua|ban|chi|no)\b")
_MONEY = re.compile(r"\b(may|bao nhieu|nhieu|nhiu) (dong|tien)\b|\btien (ban|hang)\b|\bdoanh thu\b|\brevenue\b")
_QTY_ASK = re.compile(r"\b(may|bao nhieu|nhieu|nhiu|bn) (?!(don|dh|hoa don|tien|dong|phan tram|ngay|bua|khach|lan|luot|nhom|thang|tuan)\b)[a-z]+")
_PURCHASE = re.compile(r"\b(nhap hang|nhap ve|nhap them|cat hang|lay hang ve|mua vao|tien nhap|nhap cua)\b")
# Money concepts the operation set cannot express (no metric for discounts, points, shipping, trade-ins, warranty,
# deposits): any plan that answers them is a guess.
_UNSUPPORTED = re.compile(r"\b(voucher|vau cho|vou cho|giam gia|chiet khau|dung diem|tru diem|phi ship|tien ship|phi giao hang"
                          r"|thu (mua |lai )?may cu|bao hanh|tien coc|dat coc|hoan tien|hoa hong|hue hong)\b")
_DEBT = re.compile(r"\bqua han\b|\b(con|dang) no\b|\bno (qua|tren)\b|\btuoi no\b")
_MANY_ORDERS = re.compile(r"\bnhieu ?(don|dh|hoa don|lan mua|phieu|luot xe|luot)\b")
_SO_VOI = re.compile(r"\bso\s*(voi|vs|sv|voi lai)?\s*(cung ky |cung thang |thang |th )?")
_TO_DATE = re.compile(r"\b(toi|den) (gio|nay|het hom nay|hom nay)\b|\bcung ky\b|\btu dau\b")

# Superlatives and evaluative words: a ranking criterion is defined only if it is quantitative or written in the
# rulebook ("khách trung thành nhất" = most purchase days, "khách sộp nhất" = highest order value, ...). The
# rulebook of the split is read at run time (set_rulebook), so a private rulebook that defines new ones is honoured.
_QUANT = {"nhieu", "nhiu", "it", "cao", "thap", "lon", "nho", "chay", "loi", "lai", "dat", "re", "manh", "som", "muon",
          "gan", "xa", "moi", "cu", "dau", "cuoi", "hot", "dong", "nhanh", "tot", "kha", "nang", "nhe", "dai", "ngan",
          "tang", "giam", "tien", "don", "luot", "lan", "ngay", "so", "luong", "tong", "doanh", "thu", "gia", "tri"}
_EVAL = re.compile(r"\b(uy tin|dang tin( cay)?|tin cay|trung thuc|than thien|nhiet tinh|chat luong|tiem nang|hai long"
                   r"|vui ve|chu dao|de thuong|xin xo|sang chanh|dang gia)\b")
_RB = {"text": ""}


def _unit_ask(q: str) -> bool:
    """'bao nhiêu máy / chiếc / ly / hộp ...': a count in a unit word of the shop's vocabulary."""
    from .planner_rules import UNIT_WORDS
    return bool(re.search(rf"\b(bao nhieu|may|bn) (?:{UNIT_WORDS}|may|chiec|cai|con)\b(?! tram)", q))


def set_rulebook(text: str | None):
    _RB["text"] = " ".join(fold(text or "").split())


def _undefined_superlative(q: str) -> str | None:
    rb = _RB["text"]
    if not rb:
        return None
    for m in re.finditer(r"((?:\w+ ){0,3})nh[au]t\b", q):
        ws = m.group(1).split()
        if not ws or any(w in _QUANT for w in ws):
            continue
        if not any(" ".join(ws[i:]) + " nhat" in rb for i in range(len(ws))):
            return " ".join(ws) + " nhat"
    m = _EVAL.search(q)
    if m and m.group(0) not in rb:
        return m.group(0)
    return None


_ANS_PCT = ("percent",)
_ANS_MULTI = ("list", "table")


def _walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


def _has_key(ir, keys) -> bool:
    return any(any(d.get(k) is not None for k in keys) for d in _walk(ir))


def _year(s: str) -> int:
    y = int(s)
    return y + 2000 if y < 100 else y


def months_asked(norm: str) -> list[tuple[int, int | None]]:
    """Months named in the question, in order; "từ A đến B" with exactly two months expands to the whole range."""
    found = []
    for m in _MONTH_YEAR.finditer(norm):
        mm = int(m.group(1))
        if 1 <= mm <= 12:
            found.append((m.start(), mm, _year(m.group(2))))
    taken = [(m.start(), m.end()) for m in _MONTH_YEAR.finditer(norm)]
    for m in _MONTH_LIST.finditer(norm):
        if any(a <= m.start() < b for a, b in taken):
            continue
        y = int(m.group(2)) if m.group(2) else None
        for n in re.findall(r"\d{1,2}", m.group(1)):
            if 1 <= int(n) <= 12:
                found.append((m.start(), int(n), y))
    found.sort()
    nxt = None
    for i in range(len(found) - 1, -1, -1):  # "tháng 5, 6, 7/2025": the year written last applies to the list
        if found[i][2] is None and nxt is not None:
            found[i] = (found[i][0], found[i][1], nxt)
        nxt = found[i][2] if found[i][2] is not None else nxt
    out = []
    for _, mm, y in found:  # a month named twice ("tháng 10 cao hơn tháng 9 ...") counts once
        if (mm, y) not in out:
            out.append((mm, y))
    if len(out) == 2 and all(y for _, y in out) and _RANGE.search(norm):
        (m1, y1), (m2, y2) = out
        a, b = y1 * 12 + m1 - 1, y2 * 12 + m2 - 1
        if 0 < b - a <= 12:
            out = [((i % 12) + 1, i // 12) for i in range(a, b + 1)]
    return out


def _plan_months(ir: dict) -> list[tuple[int, int | None]] | None:
    ps = ir.get("periods") or ir.get("candidates")
    if not ps:
        return None
    out = []
    for p in ps:
        if not isinstance(p, dict) or p.get("kind") != "month":
            return None
        out.append((p.get("m"), p.get("y")))
    return out


def _main_kind(ir: dict) -> str | None:
    p = ir.get("period")
    return p.get("kind") if isinstance(p, dict) else None


def violations(norm: str | None, ir: dict | None, ans: dict | None) -> list[str]:
    """Facets of the question that the plan ir (and its answer) do not cover."""
    if not norm or not ir or not ans or ans.get("type") in ("unanswerable", "abstain"):
        return []
    q, t, op = norm.strip(), ans.get("type"), ir.get("op")
    q = re.sub(r"\d\s*(%|phan tram)", " ", q)  # "Efticol 0,9%" is part of a product name
    v = []
    # One matching item is existential membership, already expressed by the line filter.
    threshold_q = re.sub(r"\bit nhat (mot|1) (mat hang|san pham|mon)\b", "", q)
    if _THRESH.search(threshold_q) and not _has_key(ir, ("threshold", "min_age", "buckets", "min_orders", "cmp")) \
            and op in ("value", "series", "compare", "top", "share"):
        v.append("threshold")
    if _PCT.search(q) and not _WHICH.search(q) and t not in _ANS_PCT and t not in _ANS_MULTI and t != "boolean":
        v.append("percent")
    if _MULTI.search(q) and t not in _ANS_MULTI:
        v.append("several values")
    if _BOOL.search(q) and not _COUNTWORD.search(q) and not _WHICH.search(q) and t != "boolean":
        v.append("yes/no")
    if _WHEN.search(q) and t not in ("date", "string", "list", "table"):
        v.append("which time")
    if _DAYS.search(q) and op == "value":
        v.append("number of days")
    if (_LASTN.search(q) or _TO_TODAY.search(q)) and _main_kind(ir) in ("today", "yesterday", "day"):
        v.append("window")
    metrics = {d.get("metric") for d in _walk(ir) if isinstance(d.get("metric"), str)}
    if _AOV.search(q) and "aov" not in metrics and not any(m.startswith("avg_per_weekday:") for m in metrics) \
            and op in ("value", "compare", "series", "top", "argtime"):
        v.append("per order")
    if "aov" in metrics and not _AOV.search(q) and not _AOV_LOOSE.search(q):
        v.append("per order not asked")
    if _ORDERS_ASK.search(q) and op == "value" and ir.get("metric") in ("revenue", "qty"):
        v.append("orders")
    u = _undefined_superlative(q)
    if u:
        v.append(f"criterion not in rulebook: {u}")
    if re.search(r"\b(nha cung cap|ncc) chinh\b", q) and op == "top_supplier" and not ir.get("count"):
        v.append("main supplier = most purchase slips")
    if metrics & {"cancel_orders", "cancel_rate"} and not re.search(r"\b(huy|doi y|bom hang|hoan don|bi tra)\b", q):
        v.append("cancellation not asked")
    if op in ("avg_pur_price", "pur_value", "top_supplier", "pur_minus_sales") \
            and not re.search(r"\b(nhap|ncc|nha cung cap|cat hang|lay hang|mua vao|von|lay ve)\b", q):
        v.append("purchases not asked")
    if _main_kind(ir) == "day" and months_asked(q) and not re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\bngay \d|\bmung \d|\bhom \d", q):
        v.append("month read as a day")
    if re.search(r"\b(het han|han dung|han su dung|hsd|can date)\b", q) and op not in ("lots", "debt_due", "instalments"):
        v.append("expiry window not in plan")
    if re.search(r"\btrung binh\b[^?]*\b(1|mot|moi) ngay\b|\bmoi (ngay )?thu (hai|ba|tu|nam|sau|bay|\d)\b|\bcac ngay thu\b", q) \
            and op == "value" and ir.get("metric") in ("orders", "revenue", "qty", "customers"):
        v.append("average per day")
    if re.search(r"\b(bao nhieu|may|mi|bn) (don|dh|hoa don|o do|phieu|luot xe|luot)\b", q) and t in ("string", "list") \
            and not _WHICH.search(q):
        v.append("count asked")
    if _TREND.search(q) and t != "boolean" and op != "series":
        v.append("yes/no trend")
    if _WHICH_ENTITY.search(q) and t in ("number", "percent") and not _ASK.search(q):
        v.append("which entity")
    if _MONEY.search(q) and op in ("value", "compare") and ir.get("metric") in ("orders", "qty", "customers") \
            and not _ORDERS_ASK.search(q) and not _QTY_ASK.search(q):
        v.append("money")
    if _unit_ask(q) and not _MONEY.search(q) and not re.search(r"\b(tien|dong|doanh thu|thu ve|gia|phan tram)\b", q) \
            and op in ("value", "compare", "series") and ir.get("metric") == "revenue":
        v.append("quantity asked")
    if _PURCHASE.search(q) and op in ("value", "compare", "series") and ir.get("metric") == "revenue":
        v.append("purchases")
    if _UNSUPPORTED.search(q) and op in ("value", "compare", "share", "series", "multi", "top", "argtime"):
        v.append("unsupported concept")
    if _DEBT.search(q) and op not in ("debt", "debt_flow", "instalments"):
        v.append("debt")
    if _MANY_ORDERS.search(q) and op == "top" and ir.get("entity") in ("customer", "staff") and ir.get("metric") not in ("orders",):
        v.append("ranked by orders")
    if op == "value" and _main_kind(ir) == "month" and len({m for m, _ in months_asked(q)}) >= 2 \
            and not re.search(r"\b(tong|cong|ca)\b", q):
        v.append("months")
    if op == "argtime" and not _TIME_ASK.search(q):
        v.append("no time asked")
    if op == "multi" and not _MULTI.search(q) and len(_ASK.findall(q)) <= 1 and len({m for m, _ in months_asked(q)}) < 2:
        v.append("one value asked")
    if op == "share" and ans.get("answer") in (100, 100.0) and not ir.get("filters"):
        v.append("share of everything")
    if op == "compare":
        v.extend(_compare_periods(q, ir))
    v.extend(_domain_facets(q, ir, ans, op, t, metrics))
    if op in ("series", "argtime", "trend"):
        want, got = months_asked(q), _plan_months(ir)
        if len(want) >= 3 and got is not None:
            same = (want == got) if op == "series" else (sorted(m for m, _ in want) == sorted(m for m, _ in got))
            yrs = all(not y or not gy or y == gy for (_, y), (_, gy) in zip(sorted(want, key=str), sorted(got, key=str)))
            if not same or (op == "series" and not yrs):
                v.append("months")
    return v


def _month_of(p) -> tuple | None:
    return (p.get("m"), p.get("y")) if isinstance(p, dict) and p.get("kind") == "month" else None


def _compare_periods(q: str, ir: dict) -> list[str]:
    """The base is the month written right after "so (với)"; a month named in the question is not replaced by a
    period relative to today; "từ đầu tháng tới giờ / cùng kỳ" compares equal elapsed windows."""
    v = []
    per, base = ir.get("period") or {}, ir.get("base") or {}
    named = [(m.start(), int(m.group(1)), _year(m.group(2))) for m in _MONTH_YEAR.finditer(q) if 1 <= int(m.group(1)) <= 12]
    if named:
        if base.get("kind") == "month" and base.get("y") is None or per.get("kind") == "month" and per.get("y") is None:
            v.append("year missing")
        elif per.get("kind") in ("last_month", "last_year", "this_month", "last_quarter") and len(named) == 1:
            v.append("named month replaced")
        elif per.get("kind") == "month" and base.get("kind") in ("last_month", "last_year", "last_quarter"):
            v.append("base relative to today")
        so = _SO_VOI.search(q)
        if so and len(named) == 2:
            after = [x for x in named if 0 <= x[0] - so.end() <= 2]
            if after and _month_of(base) and _month_of(base) != after[0][1:]:
                v.append("base swapped")
    # rulebook §2: "tháng này so với tháng trước" always takes the same number of days of last month
    if per.get("kind") == "this_month" and base.get("kind") == "last_month" or \
            per.get("kind") in ("this_week", "this_year") and base.get("kind") in ("last_week", "last_year") and _TO_DATE.search(q):
        v.append("full period vs to-date")
    return v


# Facets of the public rulebook's ledger concepts (§4-§6): the plan must use the operation that reads that ledger.
_NET = re.compile(r"\b(lai|loi|loi nhuan|tien loi) (rong|that|thuc)\b|\btru (het |xong |di )?(cac )?chi phi\b|\bsau (khi )?(tru )?chi phi\b")
_TRIPS = re.compile(r"\b(dot|chuyen) (giao|hang|xe|cho)\b|\bmay dot\b|\bbao nhieu dot\b|\b\d+ dot\b|\bdot giao\b|\bxe (da )?(giao|cho)\b")
_TRADEIN = re.compile(r"\bthu (mua |lai )?may cu\b|\bmay cu (thu|khach (dua|doi|ban))\b|\btien may cu\b|\bdoi may cu\b")
_PAYS = re.compile(r"\bkhach (phai|can) tra\b")
_INSTAL = re.compile(r"\b(tra gop|ky gop|tien gop|chua gop|cham gop|qua han gop|hop dong (tra )?gop|gop (du|het (tien|ky|no)|tien|ky))\b|(?<!lai )(?<!loi )\bgop thang\b|(?<!lai )(?<!loi )\bgop\b[^?]*\bky\b")
_WARRANTY = re.compile(r"\bbao hanh\b")
_GENDER = re.compile(r"\bkhach (hang )?(nu\b|nam\b(?! (nay|ngoai|truoc|roi|\d)))")
_CATEGORY = re.compile(r"\bnhom (hang )?(?!khach|tuoi|no\b|nao|hang nao|thuoc nao)([a-z]+( [a-z]+)?)")
_REASON = re.compile(r"\b(huy|tra( lai)?|bo|doi tra)\b[^?]*\bvi\b(?! (sao|gi|li do|ly do)\b)|\bly do\b|\bli do\b|\bvi sao\b|\bnguyen nhan\b")
_STOCKOUT = re.compile(r"\b(het hang|dut hang|chay hang|khong con hang)\b")
_ALL_KINDS = re.compile(r"\b(gop|tinh|ke|tong|cong) (het |ca |luon |tat ca |moi |cac )*(cac )?(hang|size|so|loai|mau|dong)\b"
                        r"|\b(moi|tat ca cac|tat ca|cac) (hang|size)\b|\bca may moi (lan|va|voi) may cu\b|\bmay moi (lan|va|voi) may cu\b")
_WHICH2 = re.compile(r"\b(khach|ncc|nha cung cap|mon|mat hang|san pham|nhan vien|tho|nhom hang|loai hang|kenh|mau|dong may|dong xe"
                     r"|hang|xe|size|ngay|thang)( hang)? (nao|mo)\b")
_PCT_WORDS = re.compile(r"phan tram|%|\bty (le|trong)\b|\bti (le|trong)\b|\bchiem\b|tang truong|\bpt\b")
_JOB = re.compile(r"\b(luot|phieu|xe)\b[^?]*\b(thay|va|sua dien|lam|bao duong|ve sinh|chinh|do|cang)\b(?! (gi|nhieu|duoc nhieu))"
                  r"|\b(thay|va|sua dien|bao duong|ve sinh)\b[^?]*\b(luot|phieu|xe)\b")


def _domain_facets(q, ir, ans, op, t, metrics) -> list[str]:
    v = []
    if _NET.search(q) and "net_profit" not in metrics:
        v.append("net profit = gross profit minus expenses")
    if re.search(r"\b(da|duoc) (giao|cho|chuyen)( di)?\b|\bxe da giao\b", q) and re.search(r"\btoi hom nay|den hom nay|tinh toi\b", q) \
            and op in ("value", "compare") and ir.get("metric") == "qty":
        v.append("delivered quantity, not sold quantity")
    if _TRIPS.search(q) and op != "deliveries":
        v.append("delivery trips")
    if (_TRADEIN.search(q) or _PAYS.search(q)) and op != "tradein":
        v.append("trade-in / customer pays")
    if _INSTAL.search(q) and not (op == "debt" and ir.get("source") in ("instalments", "all")) and op != "instalments":
        v.append("instalments")
    if _WARRANTY.search(q) and op != "warranty" and not (op == "repairs" and str(ir.get("mode", "")).startswith("warranty")):
        v.append("warranty")
    if op in ("avg_pur_price", "pur_value", "pur_minus_sales", "top_supplier") and \
            not re.search(r"\bnhap\b|nha cung cap|\bncc\b|mua vao|mua ve|lay hang|\bcat\b", q):
        v.append("purchase plan for a question about sales")
    if re.search(r"\bsize (nb|xs|s|m|l|xl|xxl|\d)\b|\bsua( bot)?\b[^?]{0,12}\bso \d\b", q) and not _has_key(ir, ("size",)) \
            and op in ("value", "share", "top", "compare", "series", "catalog"):
        v.append("a size / milk stage is named but not filtered")
    if _GENDER.search(q) and not _has_key(ir, ("gender",)):
        v.append("gender")
    if _CATEGORY.search(q) and op in ("value", "share", "top", "compare", "series", "count_orders_threshold") \
            and not _has_key(ir, ("category", "cust_group", "products", "rx", "ingredient", "brand", "size")):
        v.append("category named but not filtered")
    if _REASON.search(q) and metrics & {"cancel_orders", "cancel_rate", "return_orders"}:
        v.append("a reason is asked; the plan counts every order")
    if op == "share":
        f = ir.get("filters") if isinstance(ir.get("filters"), dict) else {}
        den = ir.get("den_filters") if isinstance(ir.get("den_filters"), dict) else {}
        cat = f.get("category") if isinstance(f.get("category"), str) else None
        head = fold(cat).split()[0] if cat else None
        # "chiếm bao nhiêu % số bịch bỉm / tiền bán máy": the denominator is that group, not the whole shop
        if head and not den and re.search(rf"\b(tong|so|luong|tien ban|doanh thu|tong doanh thu)( so)?( [a-z]+)? {re.escape(head)}\b", q) \
                and re.search(rf"\b{re.escape(head)}\b.*\b{re.escape(head)}\b|\b(tong|so|luong)( so)?( [a-z]+)? {re.escape(head)}\b", q):
            v.append("share of a group: the denominator is the group")
        if not den and re.search(r"\b(tien ban|doanh thu|tong doanh thu) may\b(?! (moi|cu))", q):
            v.append("share of machine revenue: accessories are not in the denominator")
    if _STOCKOUT.search(q) and op == "unsold":
        v.append("out of stock is not unsold")
    if _unit_ask(q) and op in ("value", "compare", "series") and ir.get("metric") == "qty" \
            and not _has_key(ir, ("products", "base_unit", "category", "size", "brand", "rx", "ingredient")) \
            and not re.search(r"\b(may|bao nhieu|bn) (may|chiec|con)\b", q):
        v.append("unit count: only items whose base unit is that unit")   # RB §3 "Bán được bao nhiêu <đơn vị>"
    if t == "percent" and not _PCT_WORDS.search(q):
        v.append("percent not asked")
    if _ALL_KINDS.search(re.sub(r"\btong so (?!(?:[1-4])\b)", "so ", q)):
        for d in _walk(ir):
            f = d.get("filters") if isinstance(d.get("filters"), dict) else {}
            if isinstance(f.get("products"), list) and len(f["products"]) == 1 and op in ("share", "value", "compare"):
                v.append("all brands / sizes asked, one product planned")
                break
            if isinstance(f.get("category"), str) and re.search(r"\bmay moi\b.*\bmay cu\b|\bmay cu\b.*\bmay moi\b", q):
                v.append("both new and used phones asked")
                break
    if _WHICH2.search(q) and t in ("number", "percent") and not re.search(r"\b(bao nhieu|may|bn|mi|nhieu %|chiem)\b", q):
        v.append("which entity")
    if re.search(r"\b(bao nhieu|may|mi|bn) ky\b", q) and t in ("string", "list", "table"):
        v.append("count asked")
    job_q = re.sub(r"\blam cong lai\b", "", q)
    if _JOB.search(job_q) and op in ("value", "share", "top", "compare") and not _has_key(ir, ("job",)) \
            and re.search(r"\b(luot xe|phieu sua|sua xe|phieu)\b", q):
        v.append("repair job not in plan")
    if (_PURCHASE.search(q) or re.search(r"\bnhap (vo|vao)\b", q)) and (op in ("stock", "unsold") or (
            op in ("value", "compare", "series") and ir.get("metric") == "qty" and not re.search(r"\bban (ra|duoc)\b", q))):
        v.append("purchases")
    return v
