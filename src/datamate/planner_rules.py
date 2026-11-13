"""A0: rule-based planner. question -> IR (or None = cannot plan -> abstain / LLM).

The rules encode the *rulebook vocabulary* (what 'bán chạy', 'tháng này', 'tỉ lệ huỷ' mean) and
common Vietnamese phrasings. They never look at question or business ids. Business-specific
facts (product names, categories, channels) come from the canonical layer via the Linker."""
from __future__ import annotations

import os
import re

from .entities import Linker, find_channels, find_pay
from .nlu import extract_periods, normalize
from .text import fold, fold_q

UNIT_WORDS = ("ly|lon|chai|bao|cay|hop|cai|vien|goi|thung|m3|kg|bich|dia|phan|vi|tuyp|cuon|tam|bo|binh|khoi|"
              "met|m|tan|lit|can|chiec|qua|trai|suat|xuat|khong|loc|lo|ong|cap|doi|soi|tui|mieng|banh|xe|ket|noi")


def _money(s: str):
    """'55.000 dong' / '9.800.000' / '3tr7' / '1,5 trieu' / '200k' -> float"""
    s = s.strip()
    m = re.fullmatch(r"(\d+)\s*tr\s*(\d{1,3})", s)
    if m:
        return float(m[1] + "." + m[2]) * 1e6
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(trieu|tr|cu)", s)
    if m:
        return float(m[1].replace(",", ".")) * 1e6
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(k|nghin|ngan)", s)
    if m:
        return float(m[1].replace(",", ".")) * 1e3
    m = re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+|\d+", s)
    if m:
        return float(re.sub(r"[.,]", "", s))
    return None


MONEY_RX = r"(\d+\s*tr\s*\d{1,3}|\d+(?:[.,]\d+)?\s*(?:trieu|tr|k|nghin|ngan|cu)\b|\d{1,3}(?:[.,]\d{3})+|\d{4,})"


def threshold(n: str):
    """Find (cmp, value) for 'tu X dong tro len', '>= X', 'it nhat X', 'tren X', 'duoi X'."""
    pats = [
        (rf"(?:≥|>=)\s*{MONEY_RX}", ">="), (rf"tu\s*{MONEY_RX}\s*(?:dong|d|vnd)?\s*tro len", ">="),
        (rf"(?:it nhat|toi thieu|tu)\s*{MONEY_RX}", ">="), (rf"{MONEY_RX}\s*(?:dong|d)?\s*tro len", ">="),
        (rf"(?:tren|hon|qua|vuot)\s*{MONEY_RX}", ">"), (rf"(?:duoi|it hon|chua toi|chua den)\s*{MONEY_RX}", "<"),
        (rf"(?:toi da|khong qua|khong vuot qua)\s*{MONEY_RX}", "<="), (rf"(?:≤|<=)\s*{MONEY_RX}", "<="),
        (rf"(?:>)\s*{MONEY_RX}", ">"), (rf"(?:<)\s*{MONEY_RX}", "<"),
    ]
    for p, c in pats:
        m = re.search(p, n)
        if m:
            v = _money(m.group(1))
            if v is not None:
                return c, v
    return None


def count_threshold(n: str, noun: str = "don"):
    """'tu 4 don tro len', 'it nhat 14 don', 'tren 3 don' -> (cmp, n)"""
    for p, c in [(rf"(?:≥|>=)\s*(\d+) {noun}", ">="), (rf"(?:≤|<=)\s*(\d+) {noun}", "<="), (rf"tu (\d+) {noun}\w* tro len", ">="), (rf"(?:it nhat|toi thieu) (\d+) {noun}", ">="),
                 (rf"tu (\d+) {noun}", ">="), (rf"(\d+) {noun}\w* tro len", ">="), (rf"(?:tren|hon|qua) (\d+) {noun}", ">"),
                 (rf"duoi (\d+) {noun}", "<"), (rf"(?:dung|chi) (\d+) {noun}", "==")]:
        m = re.search(p, n)
        if m:
            return c, int(m.group(1))
    return None


# Intents the library does not implement yet: never let them fall through to 'revenue'.
GUARDS = [
    ("debt", r"\bno\b|cong no|mua chiu|ghi no|tra no|thu no|tuoi no|tra gop|(?<!lai )(?<!loi )\bgop thang|ky gop|da gop|con thieu|chua tra|thieu tien"),
    ("purchase", r"\bnhap\b|nha cung cap|phieu nhap|\bncc\b"),
    ("price_effect", r"\b(tang|doi|len) gia\b|giam gia tu|\bha gia\b"),
    ("price", r"gia ban|\bdon gia\b(?! tri)|(?<!tri )gia bao nhieu|gia mot\b|gia 1\b|ban gia"),
    ("stock", r"\bkho\b|ton cuoi|het hang|con hang|\bcon (lai )?(may|bao nhieu)|\bton\b(?= (bao|may|duoc|kho|cuoi|nhieu|lai))"),
    ("expiry", r"het han|han dung|han su dung|\blo\b|date"),
    # gross profit ("lãi gộp", "lời nhiều nhất") and net profit are planned above; other profit / cost words are not
    ("profit", r"(?<!cong )(?<!quay )(?<!con )(?<!tra )(?<!gop )\blai\b(?! gop)|\bloi\b(?! (gop|nhat|nhieu))|chi phi|gia von"),
    ("delivery", r"giao hang|dot giao|chuyen hang|\bdot\b|xe cho|lai xe|nguoi giao"),
    ("unsold", r"\b(bi|mon|hang|mat hang|san pham|sp) e\b|khong ban duoc|chua ban|khong ai mua|ban khong duoc|khong ban (ra|duoc)|khong co don nao"),
]


class Ctx:
    def __init__(self, B, today, cal):
        self.B, self.today, self.cal = B, today, cal
        self.linker = Linker(B)


def _is_month_range(ps, n) -> bool:
    """'từ <month A> đến/tới <month B>', whatever the date format of each end ('T8/2025', '10-2025', 'th6/25')."""
    ms = [(p, sp) for p, sp in ps if p["kind"] == "month"]
    if len(ms) != 2 or not all(isinstance(sp, tuple) for _, sp in ms):
        return bool(len(ms) == 2 and re.search(r"tu thang .{1,12} (?:den|toi|qua) (?:het )?thang", n))
    (_, s1), (_, s2) = ms
    return bool(re.search(r"\btu\s+(thang\s+)?$", n[:s1[0]]) and
                re.fullmatch(r"\s*,?\s*(den|toi|qua|sang)\s+(het\s+)?(thang\s+)?", n[s1[1]:s2[0]]))


def _month_range(ps, n, ctx):
    """'từ tháng A đến tháng B' -> every month A..B (inclusive); else the explicit months in order."""
    from .period import add_months, resolve
    months = [p for p, _ in ps if p["kind"] == "month"]
    if len(months) == 2 and (_is_month_range(ps, n) or re.search(r"tu thang .{1,12} (?:den|toi|qua) (?:het )?thang", n)):
        a, _ = resolve(months[0], ctx.today)
        b, _ = resolve(months[1], ctx.today)
        seq, (y, mm) = [], (a.year, a.month)
        while (y, mm) <= (b.year, b.month) and len(seq) < 24:
            seq.append({"kind": "month", "y": y, "m": mm})
            y, mm = add_months(y, mm, 1)
        return seq
    return months


def _main_periods(n: str):
    ps = extract_periods(n)
    kinds = [p["kind"] for p, _ in ps]
    # "từ đầu năm đến hết hôm nay", "từ đầu tháng đến hết hôm nay": drop the trailing 'today'
    if len(ps) > 1 and "today" in kinds and any(k in kinds for k in ("ytd", "this_month", "this_week", "this_quarter", "range", "since")):
        ps = [x for x in ps if x[0]["kind"] != "today"]
    # 1/1 .. today in "tu 1/1 den het hom nay"
    if re.search(r"tu (?:ngay )?1/1(?: nam nay)? (?:den|toi) het hom nay", n):
        ps = [({"kind": "ytd"}, (0, 0))]
    # de-duplicate identical periods
    out, seen = [], set()
    for p, sp in ps:
        k = str(sorted(p.items()))
        if k in seen:
            continue
        seen.add(k)
        out.append((p, sp))
    return out


def _base_period(n, ps, ctx):
    """The comparison period for 'so với ...'."""
    from .period import previous, same_period_last_year
    cur = None
    tets = [p for p, _ in ps if p["kind"] == "tet"]
    if len(tets) >= 2:
        ordered = sorted(tets, key=lambda p: (p.get("y") or ctx.today.year + p.get("rel", 0)), reverse=True)
        return ordered[0], ordered[1]
    if len(tets) == 1 and re.search(r"truoc tet", n):
        return tets[0], {"kind": "before_tet", "y": tets[0].get("y") or ctx.today.year + tets[0].get("rel", 0)}
    if re.search(r"cung ky nam (truoc|ngoai|roi)|so voi nam (truoc|ngoai)|cung thang nam (truoc|ngoai)|nam ngoai", n):
        main = [p for p, _ in ps if p["kind"] not in ("last_year",)]
        if not main:
            return None, None
        cur = main[0]
        return cur, same_period_last_year(cur, ctx.today, ctx.cal)
    if len(ps) >= 2 and all(p["kind"] not in ("last_month", "last_week", "last_quarter") for p, _ in ps[:2]):
        # explicit pair: base is the one introduced by 'so voi' / 'voi' / 'so'
        (p1, s1), (p2, s2) = ps[0], ps[1]
        pre1 = n[max(0, s1[0] - 10): s1[0]]
        if re.search(r"(so voi|voi|so|hon|kem|chenh)\s*$", pre1):
            return p2, p1
        return p1, p2
    main = [p for p, _ in ps if p["kind"] not in ("last_month",) or len(ps) == 1]
    if re.search(r"cung ky thang (truoc|roi)|cung ky", n) and any(p["kind"] == "this_month" for p, _ in ps):
        cur = {"kind": "this_month"}
        return cur, previous(cur, ctx.today, ctx.cal)
    if not main:
        return None, None
    cur = main[0]
    if len(ps) >= 2 and ps[1][0]["kind"] in ("last_month", "last_week", "last_quarter") and cur["kind"] not in ("this_month", "this_week", "this_quarter"):
        return cur, previous(cur, ctx.today, ctx.cal)  # "thang 5/2026 ... so voi thang truoc" = month before it
    if len(ps) >= 2 and ps[0][0]["kind"] in ("last_month",) and ps[1][0]["kind"] not in ("last_month",):
        cur = ps[1][0]
    return cur, previous(cur, ctx.today, ctx.cal)


def filters_from(n: str, ctx: Ctx, allow=("products", "category", "pay", "channel", "cust_group", "shift", "size",
                                         "rx", "ingredient", "staff", "customers", "base_unit", "gender")):
    f = {}
    lk = ctx.linker
    if "rx" in allow:
        if re.search(r"khong ke don|khong can don|khong theo don|khong can toa|otc|"
                     r"(tru|ngoai|bo|khong tinh|khong ke) (cac )?(thuoc )?ke don", n):
            f["rx"] = False
        elif re.search(r"ke don|theo don|can don|thuoc theo toa|ke toa", n):
            f["rx"] = True
    if "ingredient" in allow and re.search(r"hoat chat", n):
        ings = {fold(v): v for v in (ctx.B.extra.get("ingredient") or {}).values()}
        hit = None
        for ik in sorted(ings, key=len, reverse=True):
            if re.search(rf"hoat chat {re.escape(ik)}(?![a-z0-9+])(?! \+)", n):
                hit = ings[ik]
                break
        if hit:
            f["ingredient"] = hit
        elif not ings:
            f["ingredient"] = "?"  # library raises absent('ingredient')
    if "shift" in allow:
        if re.search(r"ca sang", n) and not re.search(r"ca chieu", n):
            f["shift"] = "morning"
        elif re.search(r"ca chieu", n) and not re.search(r"ca sang", n):
            f["shift"] = "afternoon"
    if "size" in allow:
        m = re.search(r"size (m|l)\b", n)
        if m:
            f["size"] = m.group(1).upper()
    if "pay" in allow:
        pays = find_pay(n)
        if len(pays) == 1 and re.search(r"tra bang|thanh toan|hinh thuc|bang tien|qua (the|vi)|tien mat|chuyen khoan|\bcod\b|vi dien tu", n):
            f["pay"] = pays[0]
    if "channel" in allow:
        ch = find_channels(n)
        if len(ch) == 1 and re.search(r"ban qua|qua kenh|kenh|ban tai|don tai|tai quay|online|zalo|facebook|shopee|grab", n):
            vals = lk.channel_values(ch[0])
            if vals:
                f["channel"] = vals
    if "cust_group" in allow and re.search(r"nhom|khach (si|le|vip|than thiet|thuong|moi)", n):
        groups = {}
        for df in (ctx.B.lines, ctx.B.orders):
            if df is not None and "cust_group" in df:
                for g in df["cust_group"].dropna().unique():
                    groups[fold(g)] = g
        hit = None
        for gk in sorted(groups, key=len, reverse=True):
            if re.search(rf"(?:nhom|khach|khach hang|thuoc nhom) {re.escape(gk)}\b", n):
                hit = groups[gk]
                break
        if hit:
            f["cust_group"] = hit
        elif re.search(r"khach (?:hang )?(?:thuoc )?nhom ([a-z]+)", n) and not groups:
            f["cust_group"] = re.search(r"khach (?:hang )?(?:thuoc )?nhom ([a-z]+)", n).group(1)  # -> absent() check
    if "gender" in allow:
        m = re.search(r"khach (?:hang )?(nam|nu)\b|\b(nam|nu) gioi\b|gioi tinh (nam|nu)", n)
        if m:
            f["gender"] = next(g for g in m.groups() if g)
    raw = getattr(ctx, "qraw", n)
    if "category" in allow and "cust_group" not in f:
        if re.search(r"\bnhom\b|danh muc|loai hang|cac mon|cac mat hang", n):
            c = lk.category(raw) or lk.category(n)
            if c:
                f["category"] = c
            elif not _has_categories(ctx.B):
                m = re.search(r"\bnhom (?:hang |mon )?([a-z][a-z ]{1,20}?)(?= co | ban | chiem | trong | thang | duoc |$)", n)
                if m and not re.search(r"^khach", m.group(1)):
                    f["category"] = m.group(1).strip()   # the shop records no item group: library -> unanswerable (RB §7)
    if "products" in allow and "category" not in f and "ingredient" not in f:
        pk, txt = lk.products(raw)
        if not pk:
            pk, txt = lk.products(n)
        if pk:
            f["products"] = sorted(pk)
            f["__prod_text"] = txt
    if "staff" in allow:
        s = lk.staff_member(n)
        # a full name (two words or more) of the staff list is the staff member even without "nhân viên / thợ"
        if s and (re.search(r"nhan vien|\btho\b|nguoi ban|thu ngan", n) or len(str(lk.last_staff_key or "").split()) >= 2
                  or re.fullmatch(r"[a-z]{1,4} ?\d{1,5}", str(lk.last_staff_key or ""))):   # a staff code (NV001)
            f["staff"] = [s]
    if "customers" in allow:
        ck, txt = lk.customer(raw)
        if ck and (re.search(r"\bkhach\b", n) or len((txt or "").split()) >= 3):
            f["customers"] = sorted(ck)
    return f


def _has_categories(B) -> bool:
    for df in (B.lines, B.products):
        if df is not None and "category" in df and df["category"].notna().any():
            return True
    return False


def _has_address(B) -> bool:
    for df in (B.lines, B.orders, B.customers):
        if df is not None and "address" in df and df["address"].notna().any():
            return True
    return False


def clean(f):
    return {k: v for k, v in f.items() if not k.startswith("__")}


_GEN_PATH = os.path.join(os.path.dirname(__file__), "resources", "generic_words.txt")
GENERIC = set()
if os.path.exists(_GEN_PATH):
    with open(_GEN_PATH, encoding="utf-8") as _f:
        GENERIC = {w.strip() for w in _f if w.strip()}
ENTITY_FILTERS = ("products", "category", "customers", "staff", "ingredient", "channel", "pay", "cust_group", "rx",
                  "size", "base_unit", "shift", "gender")


def leftover_content(n: str, notes: dict) -> list[str]:
    """Words of the question that are neither generic question vocabulary nor part of a period."""
    s = n
    for p, (a, b) in sorted(notes.get("spans", []), key=lambda x: -x[1][0]):
        s = s[:a] + " " + s[b:]
    toks = re.findall(r"[a-z0-9]+", s)
    out = []
    for t in toks:
        if t in GENERIC or t.isdigit() or len(t) < 2:
            continue
        if re.fullmatch(r"\d+(?:[.,]\d+)?(?:d|k|tr|dong|vnd|m|l|kg|g|ml)?", t):
            continue
        out.append(t)
    return out


def _has_entity(ir: dict) -> bool:
    if ir.get("products") or ir.get("customers"):
        return True
    for k in ("filters", "base_filters", "den_filters"):
        # a unit word ("mấy nồi") is not an entity: the rest of the question must still be read
        if any(x in (ir.get(k) or {}) for x in ENTITY_FILTERS if x != "base_unit"):
            return True
    return any(_has_entity(p) for p in ir.get("parts", []) if isinstance(p, dict))


def plan(question: str, ctx: Ctx):
    ctx.qraw = fold_q(question)
    ir, notes = _plan(question, ctx)
    # industry-ledger intents (domain.plan_domain) are keyed on explicit ledger words; the leftover-word check
    # of the generic intents does not apply to them
    if ir is not None and ir["op"] not in ("unanswerable", "tradein", "instalments", "warranty", "phones", "deliveries",
                                           "adjust", "members", "repairs", "catalog", "top_supplier", "debt_due") \
            and not (ir["op"] == "argtime" and ir.get("grain") in ("hour", "day", "weekday")) \
            and not (ir["op"] == "top" and ir.get("entity") in ("customer", "product", "staff") and ir.get("single")) \
            and ir.get("mode") not in ("out_count", "out_list") and not _has_entity(ir):
        left = leftover_content(notes["norm"], notes)
        notes["leftover"] = left
        strong = [t for t in left if re.search(r"\d", t) and re.search(r"[a-z]", t)] or (left if len(left) >= 2 else [])
        if strong:
            notes["safety"] = "unlinked content words: " + " ".join(left)
            return None, notes
    return ir, notes


def _plan(question: str, ctx: Ctx):
    n = normalize(question)
    ps = _main_periods(n)
    P = ps[0][0] if ps else None
    notes = {"norm": n, "periods": [p for p, _ in ps], "spans": ps}

    def done(ir):
        return ir, notes

    # ---------------------------------------------------------------- unanswerable by nature
    if re.search(r"lanh nghe|tay nghe|lich su nhat|de thuong|vui ve|than thien nhat|nhiet tinh nhat|dep trai|xinh|"
                 r"chu dao|khen|phuc vu tot|tan tam|cham chi nhat ve thai do|uy tin nhat|tot bung", n):
        return done({"op": "unanswerable", "reason": "Câu hỏi mang tính chủ quan, dữ liệu không ghi"})
    if re.search(r"lieu dung|uong may vien|cach dung|tac dung phu|chong chi dinh", n):
        return done({"op": "unanswerable", "reason": "Cần kiến thức bên ngoài dữ liệu"})

    # ---------------------------------------------------------------- information the shop does not record (RB §7)
    from .canon import concept_recorded
    if re.search(r"\bkhach (hang )?(nha |o |nha o |tai |song o |song tai |dia chi )?(o )?(duong|pho) [a-z]|\bdia chi\b", n) or \
            re.search(r"[Kk]hách (hàng )?(nhà |sống )?ở [A-ZĐ][a-zà-ỹ]+ [A-ZĐ]", question):
        if not _has_address(ctx.B) and not concept_recorded(ctx.B, "address"):
            return done({"op": "unanswerable", "reason": "Dữ liệu không ghi địa chỉ khách"})
        return None, notes
    if re.search(r"\b(huy|tra (hang|lai|mon|do|ve))\b", n) and re.search(
            r"\bvi (sao|ly do|li do|bi|mon|hang|giao|goi|mua|khach|loi|nham|chat|het|doi|san pham|sp|dat)\b|\bly do\b|\bli do\b|\bnguyen nhan\b", n):
        if not concept_recorded(ctx.B, "reason"):
            return done({"op": "unanswerable", "reason": "Dữ liệu không ghi lý do huỷ, trả hàng"})
        return None, notes

    # ---------------------------------------------------------------- net profit of a month (RB §5), peak hour (RB §3)
    if re.search(r"lai rong|loi rong|loi that|lai that|(tru|tru het|tru xong) (het )?chi phi", n) and P is not None \
            and not re.search(r"\bmon\b|mat hang|san pham|\bnao\b", n):
        return done({"op": "value", "metric": "net_profit", "period": P})
    if re.search(r"gio cao diem|(dong khach|dat khach|nhieu don) nhat (vao |la |luc )?(may|khung) gio|(may|khung) gio .*(dong khach|dat khach|nhieu don) nhat", n) and P is not None:
        return done({"op": "argtime", "metric": "orders", "grain": "hour", "mode": "peak_hour", "period": P, "order": "desc"})

    from .domain import plan_domain
    try:
        ir_dom = plan_domain(n, ps, ctx)
    except Exception:   # never let a side ledger break the planner
        ir_dom = None
    if ir_dom is not None:
        return done(ir_dom)

    from .planner_ext import plan_ext
    if P is None:
        # lot / expiry questions name a stock day, not a period ("lô X gần hết hạn nhất")
        if re.search(r"het han|han dung|han su dung|\bhsd\b|can date", n):
            ir_ext = plan_ext(n, ps, ctx)
            if ir_ext is not None and ir_ext.get("op") == "lots":
                return done(ir_ext)
        return None, notes

    ir_ext = plan_ext(n, ps, ctx)
    if ir_ext is not None:
        return done(ir_ext)
    # a word of an item name ("rau củ kho quẹt", "khô mực") is no stock / profit cue
    _pk, _ptxt = ctx.linker.products(getattr(ctx, "qraw", n))
    n_g = n.replace(_ptxt, " ") if _pk and _ptxt and _ptxt in n else n
    for name, rx in GUARDS:
        if re.search(rx, n_g):
            notes["guard"] = name
            return None, notes

    shift_cmp = bool(re.search(r"ca chieu", n) and re.search(r"ca sang", n))
    is_pct = bool(re.search(r"phan tram|ti le|ty le|ti trong|ty trong", n))
    comparing = bool(re.search(r"tang hay giam|thay doi|hon hay kem|chenh|so voi|so vs|tang giam|tang/giam|tang bao nhieu|giam bao nhieu|nhieu hay it hon|cung ky", n))

    # ---------------------------------------------------------------- cancellations & returns
    if re.search(r"\bhuy\b", n) and not re.search(r"nhieu don huy nhat|hay doi y", n):
        if is_pct:
            return done({"op": "value", "metric": "cancel_rate", "period": P})
        if re.search(r"don|bill|hoa don", n):
            return done({"op": "value", "metric": "cancel_orders", "period": P})
    if re.search(r"tra don|don tra|hoan don|tra hang|bi tra", n):
        if re.search(r"don|bill|hoa don|may|bao nhieu|so", n):
            return done({"op": "value", "metric": "return_orders", "period": P})

    # ---------------------------------------------------------------- shift comparison
    if shift_cmp and is_pct:
        metric = "orders" if re.search(r"so don|\bdon\b", n) and not re.search(r"doanh thu|tien", n) else "revenue"
        f = clean(filters_from(n, ctx, allow=("products", "category")))
        return done({"op": "compare", "metric": metric, "period": P, "base": P, "how": "pct",
                     "filters": {**f, "shift": "afternoon"}, "base_filters": {**f, "shift": "morning"}})

    # ---------------------------------------------------------------- trend / series / candidates
    if re.search(r"tang lien tuc|giam lien tuc|tang deu|giam deu|luon cao hon|luon thap hon|luon tang|luon giam|"
                 r"xu huong|co phai .*cao hon|co phai .*thap hon", n) and len(ps) >= 2:
        seq = _month_range(ps, n, ctx)
        if len(seq) >= 2:
            return done({"op": "trend", "metric": "revenue", "periods": seq,
                         "direction": "down" if re.search(r"giam|thap hon", n) else "up"})
    m3 = re.search(r"(\d+) thang lien (?:nhau|tiep|tuc)", n)
    if m3 and "doanh thu" in n:
        k = int(m3.group(1))
        months = [p for p, _ in ps if p["kind"] == "month"]
        if months:
            from .period import add_months, resolve
            if re.search(r"ket thuc|den thang|(tinh|tinh tu|tinh den|tinh toi) (toi|den)?\s*(thang )?\d|\b(toi|den) (het )?(thang )?\d{1,2}\s*[/-]", n) and len(months) == 1:
                last = months[0]
                a, _ = resolve(last, ctx.today)
                seq = [add_months(a.year, a.month, -i) for i in range(k - 1, -1, -1)]
            else:
                a, _ = resolve(months[0], ctx.today)
                seq = [add_months(a.year, a.month, i) for i in range(k)]
            return done({"op": "series", "metric": "revenue", "periods": [{"kind": "month", "y": y, "m": mm} for y, mm in seq]})
    if re.search(r"thang nao", n) and len(ps) >= 2 and all(p["kind"] == "month" for p, _ in ps):
        cands = [p for p, _ in ps]
        if re.search(r"tu thang .* (den|toi) thang", n) and len(cands) == 2:
            from .period import add_months, resolve
            a, _ = resolve(cands[0], ctx.today)
            b, _ = resolve(cands[1], ctx.today)
            cands, (y, mm) = [], (a.year, a.month)
            while (y, mm) <= (b.year, b.month):
                cands.append({"kind": "month", "y": y, "m": mm})
                y, mm = add_months(y, mm, 1)
        metric = "orders" if re.search(r"nhieu don|so don", n) else "revenue"
        return done({"op": "argtime", "grain": "month", "metric": metric, "period": cands[0], "candidates": cands,
                     "order": "asc" if re.search(r"thap nhat|it nhat|kem nhat", n) else "desc"})
    if re.search(r"lan luot|theo thu tu|moi thang|tung thang", n) and len(ps) >= 2 and "doanh thu" in n:
        seq = _month_range(ps, n, ctx)
        if len(seq) >= 2:
            return done({"op": "series", "metric": "revenue", "periods": seq})

    # ---------------------------------------------------------------- multi (two payment methods / channels)
    pays = find_pay(n)
    chans = find_channels(n)
    if re.search(r"moi loai|lan luot|moi ben|la bao nhieu, .* la bao nhieu|va doanh thu|va cac don", n):
        if len(pays) >= 2 and "doanh thu" in n:
            return done({"op": "multi", "parts": [{"op": "value", "metric": "revenue", "period": P, "filters": {"pay": p}} for p in pays]})
        if len(chans) >= 2 and "doanh thu" in n:
            parts = []
            for c in chans:
                vals = ctx.linker.channel_values(c)
                if not vals:
                    return None, notes
                parts.append({"op": "value", "metric": "revenue", "period": P, "filters": {"channel": vals}})
            return done({"op": "multi", "parts": parts})

    # ---------------------------------------------------------------- orders that contain an item of a group
    if re.search(r"\b(may|bao nhieu) (don|hoa don|bill)\b.{0,30}\bco (it nhat )?(mot|1|mat hang|mon|san pham|hang)\b", n) \
            and re.search(r"\bnhom\b", n) and not threshold(n):
        f = clean(filters_from(n, ctx, allow=("category",)))
        if f.get("category"):
            return done({"op": "value", "metric": "orders", "period": P, "filters": f})

    # ---------------------------------------------------------------- counts with thresholds
    if re.search(r"(may|bao nhieu|nhieu|so) ngay", n) and re.search(r"doanh thu|ban duoc", n):
        th = threshold(n)
        if th:
            return done({"op": "count_days", "metric": "revenue", "period": P, "cmp": th[0], "threshold": th[1]})
    if re.search(r"\b(don|bill|hoa don)\b(?: hang)?\b.{0,30}\b(co|dat) (doanh thu|tien hang|gia tri)", n):
        th = threshold(n)
        if th:
            return done({"op": "count_orders_threshold", "period": P, "cmp": th[0], "threshold": th[1]})
    if re.search(r"mat hang|san pham|\bmon\b|\bsp\b|\bhang\b", n) and re.search(r"xuat hien|co mat|nam trong|co trong|ban duoc|co|dat", n) and re.search(r"\d+ don", n):
        ct = count_threshold(n)
        if ct:
            return done({"op": "count_products_orders", "period": P, "cmp": ct[0], "n": ct[1]})
    if re.search(r"\bkhach\b", n) and re.search(r"\d+ don", n) and not re.search(r"nhieu don nhat", n):
        ct = count_threshold(n)
        if ct:
            return done({"op": "count_customers", "period": P, "cmp": ct[0], "n": ct[1], "pct": is_pct})

    # ---------------------------------------------------------------- argmax over time
    if re.search(r"ngay nao|hom nao", n) and not re.search(r"het han|han dung", n):
        metric = "orders" if re.search(r"nhieu don|dat khach|dong khach|so don", n) else "revenue"
        f = clean(filters_from(n, ctx, allow=("products", "category", "pay", "channel")))
        return done({"op": "argtime", "grain": "day", "metric": metric, "period": P, "filters": f,
                     "order": "asc" if re.search(r"thap nhat|it nhat|e nhat|vang nhat", n) else "desc"})
    if re.search(r"gio cao diem|khung gio|gio nao|thoi diem cao diem|khung thoi gian cao diem|(?:gio|khung gio|thoi gian) (?:ban )?(?:duoc )?(?:nhieu don|dat khach|dong khach)", n):
        return done({"op": "argtime", "grain": "hour", "metric": "orders", "period": P})
    if re.search(r"thu may(?! cu)|thu nao trong tuan", n):
        return done({"op": "argtime", "grain": "weekday", "metric": "revenue", "period": P})

    # ---------------------------------------------------------------- rulebook vocabulary (definitional superlatives)
    if re.search(r"khach (?:hang )?(?:trung thanh|than thiet)(?: nhat)?|ai la khach (?:hang )?(?:trung thanh|than thiet)|khach (?:hang )?(?:den )?mua nhieu ngay nhat", n):
        return done({"op": "top", "entity": "customer", "metric": "days", "period": P, "k": 1, "order": "desc", "single": True})
    if re.search(r"khach (?:hang )?sop(?: nhat)?|ai la khach (?:hang )?sop|khach (?:hang )?sop la ai|khach (?:hang )?chi tieu (?:manh|bao|lon) nhat|khach (?:hang )?(?:co )?(?:aov|gia tri trung binh|gia tri binh quan)(?: moi)? don cao nhat", n):
        return done({"op": "top", "entity": "customer", "metric": "aov", "period": P, "k": 1, "order": "desc",
                     "single": True, "min_orders": 3})
    if re.search(r"khach (hang )?hay doi y nhat|doi y nhieu nhat", n):
        return done({"op": "top", "entity": "customer", "metric": "cancel_orders", "period": P, "k": 1, "order": "desc",
                     "single": True})
    if re.search(r"(?:nhan vien|\btho\b|nguoi) (?:nao )?cham chi(?: nhat)?|ai la (?:nhan vien|\btho\b) cham chi(?: nhat)?|(?:nhan vien|\btho\b) (?:di )?lam nhieu ngay nhat", n):
        return done({"op": "top", "entity": "staff", "metric": "days", "period": P, "k": 1, "order": "desc", "single": True})
    if re.search(r"(?:mat hang|san pham|mon|hang|sp) (?:nao )?(?:duoc )?(?:ua chuong|ua thich|pho bien)(?: nhat)?|(?:mat hang|san pham|mon|hang|sp) (?:xuat hien|co mat) trong nhieu don(?: hang)? nhat", n):
        return done({"op": "top", "entity": "product", "metric": "orders", "period": P, "k": 1, "order": "desc", "single": True})
    if re.search(r"(?:nha cung cap|ncc) (?:chinh|chu luc|nhieu phieu|nhieu lan)", n) and P:
        return done({"op": "top_supplier", "period": P, "count": True})
    if re.search(r"ngay (nao )?(dat khach|dong khach) nhat|ngay dat khach nhat", n):
        return done({"op": "argtime", "grain": "day", "metric": "orders", "period": P, "order": "desc"})
    wdm = re.search(r"(?:trung binh|binh quan).{0,15}?(?:ngay )?(thu (?:hai|ba|tu|nam|sau|bay|[2-7])|chu nhat)|(thu (?:hai|ba|tu|nam|sau|bay|[2-7])|chu nhat).{0,15}?(?:trung binh|binh quan)", n)
    if wdm:
        raw_m = wdm.group(1) or wdm.group(2)
        WD = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tu": 2, "4": 2, "nam": 3, "5": 3, "sau": 4, "6": 4, "bay": 5, "7": 5}
        sub = raw_m.replace("thu ", "").strip()
        wd = 6 if "chu nhat" in raw_m else WD.get(sub, 0)
        base = "orders" if re.search(r"bao nhieu don|may don|so don", n) else "revenue"
        f = clean(filters_from(n, ctx, allow=("products", "category", "pay", "channel")))
        return done({"op": "value", "metric": f"avg_per_weekday:{base}:{wd}", "period": P, "filters": f})

    # ---------------------------------------------------------------- rankings
    km = re.search(r"top (\d{1,2})\b|(?<![\d/.,])(\d{1,2}) (?:mat hang|san pham|mon|hang|khach|nguoi|nhan vien|loai|sp)\b", n)
    k = int(km.group(1) or km.group(2)) if km else None
    superl = bool(re.search(r"(?<!gan )(?<!moi )nhat\b", n))
    asc = bool(re.search(r"ban cham|ban it nhat|it nhat|thap nhat|e nhat|kem nhat", n))
    if (superl or k) and (re.search(r"\bkhach\b", n) or re.search(r"\bai\b.*\bmua\b|\bmua\b.*\bai\b", n)) and re.search(r"mua|chi tieu|tien|don", n):
        metric = "orders" if re.search(r"nhieu don|so don", n) and not re.search(r"tien", n) else "revenue"
        if re.search(r"nhieu ngay", n):
            metric = "days"
        ir = {"op": "top", "entity": "customer", "metric": metric, "period": P, "k": k or 1,
              "order": "asc" if asc else "desc", "single": k is None}
        return done(ir)
    if (superl or k) and re.search(r"nhan vien|nguoi ban|\btho\b", n):
        # RB: "thợ làm nhiều nhất" = most slips (lượt xe), "chăm chỉ nhất" = most working days
        metric = "orders" if re.search(r"nhieu don|so don|nhieu phieu|nhieu (luot|nuot)|(lam|sua|nhan) nhieu (xe|phieu|luot)", n) \
            else ("days" if re.search(r"nhieu ngay|cham chi", n) else "revenue")
        return done({"op": "top", "entity": "staff", "metric": metric, "period": P, "k": k or 1, "order": "desc",
                     "single": k is None})
    if (superl or k) and re.search(r"mat hang|san pham|\bhang\b|\bmon\b|\bsp\b|\bthuoc\b|\bloai\b|\bmon an\b|\bdo uong\b", n) and \
            re.search(r"ban chay|chay nhat|ban (duoc )?nhieu|hot|ban cham|ban it|loi nhat|lai nhat|loi nhieu|lai nhieu|cho loi|lai gop|loi gop|doanh thu|thu ve|ua chuong|nhieu don|nhieu tien|ban dat", n):
        if re.search(r"loi nhat|lai nhat|lai gop|loi gop", n) and not re.search(r"ban (duoc )?nhieu|chay nhat|ban chay", n):
            metric = "gross_profit"
        elif re.search(r"doanh thu|nhieu tien|thu ve", n):
            metric = "revenue"
        elif re.search(r"ua chuong|nhieu don", n):
            metric = "orders"
        else:
            metric = "qty"
        f = clean(filters_from(n, ctx, allow=("category", "pay", "channel", "shift", "size")))
        return done({"op": "top", "entity": "product", "metric": metric, "period": P, "k": k or 1,
                     "order": "asc" if asc else "desc", "single": k is None, "filters": f})

    # ---------------------------------------------------------------- share
    if is_pct and re.search(r"chiem|ti trong|ty trong|bang bao nhieu phan tram|phan cua|tren tong|trong tong|dong gop|ca cua hang", n) and not comparing:
        f = clean(filters_from(n, ctx))
        if not f:
            return None, notes
        metric = "orders" if re.search(r"so don", n) and "doanh thu" not in n else "revenue"
        return done({"op": "share", "metric": metric, "period": P, "filters": f, "den_filters": {}})

    # ---------------------------------------------------------------- metric selection
    if re.search(r"trung binh|binh quan", n) and re.search(r"\bdon\b|\bbill\b|hoa don|moi lan|\border\b", n):
        metric = "aov"
    elif re.search(r"lai gop|loi gop|lai gop", n):
        metric = "gross_profit"
    elif re.search(r"(so|may|bao nhieu) (don|bill|hoa don)|ban duoc (may|bao nhieu) don|co (may|bao nhieu) don|so luong don", n) or \
            re.search(r"\bdon hang\b", n) and re.search(r"bao nhieu|may", n) and not re.search(r"tien|doanh thu", n):
        metric = "orders"
    elif re.search(r"(so|may|bao nhieu) khach|so luong khach|luot khach", n) and not re.search(r"tien|doanh thu", n):
        metric = "customers"
    elif re.search(rf"(?:bao nhieu|nhieu|may) ({UNIT_WORDS}|to|noi)\b|(?:so) ({UNIT_WORDS})\b(?! hang)|ban ra bao nhieu|ban ra (may|bao nhieu)", n) \
            and not re.search(r"bao nhieu tien|doanh thu|thu ve|ban duoc bao nhieu tien", n):
        metric = "qty"
    elif re.search(r"doanh thu|tien|thu ve|ban duoc|revenue|thu duoc", n):
        metric = "revenue"
    else:
        return None, notes

    f = filters_from(n, ctx)
    if metric == "qty":
        um = re.search(rf"(?:bao nhieu|nhieu|may) ({UNIT_WORDS}|to|noi)\b|(?:so) ({UNIT_WORDS})\b", n)
        unit = (um.group(1) or um.group(2)) if um else None
        if "products" not in f and "category" not in f and unit and "size" not in f:
            f["base_unit"] = unit
        elif "products" not in f and unit and "size" in f:
            f["base_unit"] = unit
    f = clean(f)

    if comparing and (is_pct or re.search(r"chenh|hon|kem|tang|giam", n)):
        cur, base = _base_period(n, ps, ctx)
        if cur is None:
            return None, notes
        how = "pct" if is_pct else "diff"
        return done({"op": "compare", "metric": metric, "period": cur, "base": base, "how": how, "filters": f})

    return done({"op": "value", "metric": metric, "period": P, "filters": f})
