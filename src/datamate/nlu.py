"""Question normalisation and symbolic period extraction (deterministic, no model).

normalize(q) -> folded text with slang/dialect expanded.
extract_periods(text) -> list of (period dict, span) in order of appearance.
"""
from __future__ import annotations

import os
import re

from .text import fold, fold_q

# order matters: longer / more specific first. All patterns work on folded (accent-free) text.
SLANG = [
    (r"\bdthu\b|\bd thu\b|\bdoanh so\b", "doanh thu"),
    # Telex "w" for "qu" and glued words of hurried typing ("wán mik", "nhiềuđơn"; ID-25)
    (r"\bq\s*([1-4])(?=\s*([/-]|nam|\s20\d\d|$|\s))", r"quy \1"),
    # "tháng ba" = March; "tháng tư" only at a clause end or before "năm" ("tháng từ 02/2025 ..." is "from")
    (r"\bthang (mot|hai|ba|bon|bay|tam|chin|muoi mot|muoi hai|muoi|gieng|tu(?=\s*($|,|\.|nam\b|nay\b|roi\b|vua\b|co\b|ban\b|doanh\b)))\b(?! (ngay|tuan|thang|lan)\b)(?!\s*(th|thang|t)?\s*\d)",
     lambda m: "thang " + str({"mot": 1, "gieng": 1, "hai": 2, "ba": 3, "bon": 4, "tu": 4, "bay": 7, "tam": 8, "chin": 9,
                               "muoi": 10, "muoi mot": 11, "muoi hai": 12}[m.group(1)])),
    (r"\bwan\b", "quan"), (r"\bwa\b", "qua"), (r"\bnhieu(don|tien|lan|nhat|ngay)\b", r"nhieu \1"),
    (r"\bnhut\b|\bnhứt\b", "nhat"), (r"\bhok\b|\bhem\b", "khong"), (r"\bj\b(?=\s*(\?|$|z|vay|the|ha|do))", "gi"),
    (r"\bchong\b(?= (quy|thang|tuan|nam|ngay|\d|it nhat|ky|hom|tat ca))", "trong"),
    (r"\btieng\b(?=\s*\??\s*$)", "tien"), (r"\bdzay\b|\bdzậy\b|\bzay\b|\bzị\b|\bzi\b(?=\s*\??\s*$)", " "),
    (r"\bmo\b(?= (lam|ban|co|duoc|mua|nhieu|it|sua|dem|cho|lai)\b)", "nao"),
    # Central "mô" (= nào) right after the noun it asks about ("nhà cung cấp mô", "hàng mô hết hạn")
    (r"\b(hang|mon|cap|ncc|khach|vien|tho|ngay|thang|xe|may|loai|nhom|sp|pham|dong|hieu|ben|kenh|ca) mo\b", r"\1 nao"),
    (r"\bcko\b", "cho"), (r"\bkac\b", "cac"), (r"\bxua\b|\bxửa\b", "sua"), (r"\bnuot\b(?= xe)", "luot"),
    (r"\bcat hang\b", "nhap hang"), (r"\bcan date\b", "gan het han"), (r"\bbq\b", "binh quan"),
    (r"\bbnhiu\b|\bbnhieu\b|\bbao nhiu\b|\bbao nhieu\b|\bbn\b|\bbaonhieu\b|\bbao nhjeu\b|\bbao nhieeu\b", "bao nhieu"),
    (r"\bnhiu\b|\bnhieeu\b|\bnhjeu\b", "nhieu"),
    (r"\bhqua\b|\bhom wa\b|\bbua qua\b|\bbua hom qua\b|\bhom qa\b|\bhum qua\b", "hom qua"),
    (r"\bhnay\b|\bhom ni\b|\bbua nay\b|\bbua ni\b|\bhum nay\b", "hom nay"),
    (r"\b(may|bao nhieu|nhieu|bn|mi) bua\b", r"\1 ngay"), (r"\bbua nao\b", "ngay nao"),
    (r"\bthang ni\b", "thang nay"), (r"\btuan ni\b", "tuan nay"), (r"\bnam ni\b", "nam nay"),
    (r"\bquy ni\b", "quy nay"),
    (r"\bdc\b|\bdk\b|\bđc\b|\bduoc\b", "duoc"),
    (r"\bsp\b", "san pham"), (r"\bmh\b", "mat hang"),
    (r"\btrc\b|\btruoc\b", "truoc"), (r"\bvs\b|\bvoi\b", "voi"),
    # "hông" = không only at the end or before a verb/particle: "hoa hồng", the colour "Hồng" and the given name
    # "Hồng" fold to the same letters
    (r"\bko\b|\bk\b|\bkhong\b|(?<!hoa )(?<!hue )(?<!mau )(?<!mui )\bhong\b(?=\s*$|\s+(?:biet|co|duoc|phai|nhi|ta|ha|vay|z|ban|tang|giam|nhe|ne|ah?|ke|can|tinh|ban|lay|mua|con|bi|dung|thay)\b)"
     r"|\bkg\b|\bhok\b|\bhk\b|\bkhg\b|\bhem\b", "khong"),
    (r"\bdh\b|\bđh\b|\bo do\b|\border\b", "don hang"), (r"\bkh\b", "khach hang"), (r"\bnv\b", "nhan vien"),
    (r"\bbin quan\b|\bbinh quan\b", "binh quan"), (r"\btb\b", "trung binh"),
    (r"\bmo\b(?=\s*(?:\?|$|nhat|vay|ri|rua))", "nao"), (r"\bthang mo\b", "thang nao"), (r"\bngay mo\b", "ngay nao"),
    (r"\bcai chi\b|\bchi\b(?=\s*(?:\?|$))", "gi"),
    (r"\bnhat\b", "nhat"), (r"\bsl\b", "so luong"),
    (r"\bth\s*(?=\d{1,2}\s*[/-]\s*\d{2,4})", "thang "), (r"\bt(?=\d{1,2}\s*[/-]\s*\d{4})", "thang "),
    # "th5 năm 2026", "t5 năm 2026", "th5" alone: a month (ID-28, found by the metamorphic test)
    (r"\b(?:th|t)\s?(\d{1,2})(?=\s+nam\s+20\d\d\b)", r"thang \1"), (r"\bth(\d{1,2})\b", r"thang \1"),
    (r"\bth\b", "thang"),
    (r"\bz\b|\bv\b(?=\s*$)|\bvay\b|\bta\b(?=\s*$)|\bha\b(?=\s*$)|\bnhi\b|\bnhe\b|\bri\b(?=\s*$)|\brua\b|\bdo\b(?=\s*$)", " "),
    (r"\b(bang|tra|tra bang|thanh toan|thanh toan bang|don) tm\b", r"\1 tien mat"), (r"\bck\b(?= (va|voi|,|moi|$))", "chuyen khoan"),
    (r"\bpt\b", "phan tram"), (r"%", " phan tram "),
    # "mình" = the speaker / the shop only at the start or after shop words; inside a name ("Bình Minh", "Văn Minh") it stays
    (r"^minh\b", "mik"), (r"\b(shop|quan|tiem|ben|cho|cua|hoi|giup|gium|xem|nha|ma) minh\b", r"\1 mik"),
    (r"\bcty\b", "cong ty"), (r"\bmik\b|\bad\b|\bshop\b|(?<!binh )\bquan\b(?=\s)", " cua hang "),
]
_SL = [(re.compile(a), b) for a, b in SLANG]

_LEX_PATH = os.path.join(os.path.dirname(__file__), "resources", "lexicon.txt")
LEXICON: set[str] = set()
if os.path.exists(_LEX_PATH):
    with open(_LEX_PATH, encoding="utf-8") as _f:
        LEXICON = {w.strip() for w in _f if w.strip()}


def add_lexicon(text: str):
    """Extend the lexicon with words of the split's rulebook (read at run time)."""
    for w in re.findall(r"[a-z]+", fold_q(text)):
        if not re.search(r"[sfrxj]$", w) or len(w) <= 2:
            LEXICON.add(w)


def _telex_token(t: str) -> str:
    """Undo Telex typing in one accent-free token: 'cuwar'->'cua', 'nhaats'->'nhat', 'tawng'->'tang'."""
    if t in LEXICON or len(t) < 2 or not t.isalpha():
        return t
    if t.endswith("x") and not re.search(r"aa|aw|ee|oo|ow|uw|dd", t):
        return t   # "max", "box", "mix": a Latin word of an item name, not a ngã typed as x
    c = t.replace("uwow", "uo").replace("uow", "uo").replace("uw", "u").replace("ow", "o").replace("aw", "a")
    c = re.sub(r"aa", "a", c)
    c = re.sub(r"ee", "e", c)
    c = re.sub(r"oo", "o", c)
    c = c.replace("dd", "d")
    for cand in (c, c[:-1] if c[-1] in "sfrxj" else None):
        if cand and cand in LEXICON:
            return cand
    # tone letter typed before the final consonant: 'tieesng' -> 'tieng'
    m = re.fullmatch(r"([a-z]*?[aeiouy])([sfrxj])([cmnptgh]{1,2})", c)
    if m and (m.group(1) + m.group(3)) in LEXICON:
        return m.group(1) + m.group(3)
    # syllable grammar (ID-28): the token is no Vietnamese syllable but its decoding is one ("xichs", "gaoj", "trets")
    # ("x" = ngã is left out: Latin words of item names end in x — "Pro Max", "box", "mix")
    if not is_syllable(t) and not t.endswith("x"):
        for cand in ((c[:-1] if c[-1] in "sfrj" else None), c, (m.group(1) + m.group(3)) if m and m.group(2) != "x" else None):
            if cand and cand != t and is_syllable(cand):
                return cand
    return t


_INIT = r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?"
_RHYME = (r"(a|ai|ao|au|ay|e|eo|eu|i|ia|ieu|ie|iu|o|oa|oai|oay|oao|oe|oeo|oi|oo|u|ua|uay|uai|ue|ui|uo|uoi|uou|uu|uy|uya|uye|uyu|y|ye|yeu)"
          r"(c|ch|m|n|ng|nh|p|t)?")
_SYL = re.compile("^" + _INIT + _RHYME + "$")


def is_syllable(t: str) -> bool:
    """Accent-free Vietnamese syllable: initial consonant + vowel nucleus + final consonant ("xich", "gao", "nuoc")."""
    if not t.isalpha() or len(t) > 7:
        return False
    m = _SYL.match(t)
    if not m:
        return False
    fin = m.group(m.lastindex) if m.lastindex else None
    # the finals ch / nh only follow a, e, i, y; c / ng never follow i, e alone ... keep the grammar loose but sane
    return not (fin in ("ch", "nh") and not re.search(r"[aeiy](ch|nh)$", t))


def normalize(q: str) -> str:
    # a capitalised "Hồng" inside the sentence is a name or a colour, never the slang "hông" (= không)
    q = re.sub(r"(?<=\S)(\s+)H[ồôo]ng\b", r"\1hongname", q or "")
    # teen spelling "kó", "kòn", "kũng" = có, còn, cũng: a toned k-vowel is never the slang "ko" (= không)
    q = re.sub(r"\b([kK])(?=[óòỏõọốồổỗộớờởỡợũủúùụ])", lambda m: "c" if m.group(1) == "k" else "C", q)
    s = fold_q(q)
    s = re.sub(r"[a-z]+", lambda m: _telex_token(m.group()), s)
    s = s.replace("?", " ").replace("!", " ").replace(";", " ; ").replace("  ", " ")
    for rx, rep in _SL:
        s = rx.sub(rep, s)
    s = s.replace("hongname", "hong")
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------------- periods
_M = r"(1[0-2]|0?[1-9])"
_Y = r"(20\d{2}|\d{2})"
_D = r"(3[01]|[12]\d|0?[1-9])"


def _y(s):
    y = int(s)
    return y + 2000 if y < 100 else y


PERIOD_PATTERNS = [
    # explicit ranges first
    (rf"tu (?:ngay )?{_D}\s*/\s*{_M}\s*/\s*{_Y} (?:den|toi|-|cho den) (?:het )?(?:ngay )?{_D}\s*/\s*{_M}\s*/\s*{_Y}",
     lambda m: {"kind": "range", "start": f"{_y(m[3]):04d}-{int(m[2]):02d}-{int(m[1]):02d}",
                "end": f"{_y(m[6]):04d}-{int(m[5]):02d}-{int(m[4]):02d}"}),
    (rf"tu (?:ngay )?{_D}\s*/\s*{_M} (?:den|toi|-) (?:het )?(?:ngay )?{_D}\s*/\s*{_M}\s*/\s*{_Y}",
     lambda m: {"kind": "range", "start": f"{_y(m[5]):04d}-{int(m[2]):02d}-{int(m[1]):02d}",
                "end": f"{_y(m[5]):04d}-{int(m[4]):02d}-{int(m[3]):02d}"}),
    (r"tu dau thang nay (?:den|toi) (?:het )?(?:hom nay|nay)|tu dau thang (?:den|toi) (?:nay|hom nay|gio)|thang nay|thang hien tai|trong thang nay",
     lambda m: {"kind": "this_month"}),
    (r"tet nam (?:nay|ni)|dip tet nam (?:nay|ni)", lambda m: {"kind": "tet", "rel": 0}),
    (r"tet nam (?:truoc|ngoai|roi)|dip tet nam (?:truoc|ngoai|roi)", lambda m: {"kind": "tet", "rel": -1}),
    (r"(?:tu )?dau nam (?:den|toi) (?:nay|hom nay|gio|bay gio|chu|bay chu)|tu dau nam(?: nay)?|nam nay", lambda m: {"kind": "ytd"}),
    (r"tu dau quy (?:den|toi) (?:nay|hom nay)|quy nay", lambda m: {"kind": "this_quarter"}),
    (r"quy truoc|quy roi", lambda m: {"kind": "last_quarter"}),
    (r"thang truoc|thang roi|thang vua roi", lambda m: {"kind": "last_month"}),
    (r"tu dau tuan (?:den|toi) (?:nay|hom nay)|tuan nay", lambda m: {"kind": "this_week"}),
    (r"tuan truoc|tuan roi|tuan vua roi|tuan qua", lambda m: {"kind": "last_week"}),
    (r"(\d{1,3}) ngay (?:gan (?:day|nhat)|qua|vua qua|vua roi|gan nhat|cuoi)", lambda m: {"kind": "last_n_days", "n": int(m[1])}),
    (r"nam (?:ngoai|truoc|roi)", lambda m: {"kind": "last_year"}),
    (rf"(?:het |cuoi |trong |vao |hom |ngay )?(?:ngay )?{_D}\s*[/-]\s*{_M}\s*[/-]\s*{_Y}",
     lambda m: {"kind": "day", "date": f"{_y(m[3]):04d}-{int(m[2]):02d}-{int(m[1]):02d}"}),
    (rf"ngay {_D} thang {_M} nam {_Y}", lambda m: {"kind": "day", "date": f"{_y(m[3]):04d}-{int(m[2]):02d}-{int(m[1]):02d}"}),
    (rf"quy (1|2|3|4|i|ii|iii|iv)\s*(?:/|nam|-)?\s*{_Y}?",
     lambda m: {"kind": "quarter", "q": {"i": 1, "ii": 2, "iii": 3, "iv": 4}.get(m[1], None) or int(m[1]),
                "y": _y(m[2]) if m[2] else None}),
    (rf"thang {_M}\s*(?:/|-|nam|\.)\s*{_Y}\b", lambda m: {"kind": "month", "m": int(m[1]), "y": _y(m[2])}),
    (rf"\bt{_M}\s*[/-]\s*(20\d{{2}})\b", lambda m: {"kind": "month", "m": int(m[1]), "y": _y(m[2])}),
    (rf"(?<![\d/]){_M}\s*/\s*(20\d{{2}})\b", lambda m: {"kind": "month", "m": int(m[1]), "y": _y(m[2])}),
    (rf"(?<![\d/-]){_M}-(20\d{{2}})\b", lambda m: {"kind": "month", "m": int(m[1]), "y": _y(m[2])}),
    # "7/25", "12-25": the second number cannot be a month (> 12), so it is a two-digit year (m/yy), never a day
    (rf"(?<![\d/.,-]){_M}\s*[/-]\s*(2[3-9])\b(?!\s*[/.,-]\s*\d)", lambda m: {"kind": "month", "m": int(m[1]), "y": _y(m[2])}),
    (rf"thang {_M}\b(?!\s*/)", lambda m: {"kind": "month", "m": int(m[1]), "y": None}),
    (r"nam (20\d{2})", lambda m: {"kind": "year", "y": int(m[1])}),
    (r"hom nay|ngay hom nay|trong ngay|nay ban", lambda m: {"kind": "today"}),
    (r"hom qua|ngay qua", lambda m: {"kind": "yesterday"}),
    (r"hom kia", lambda m: {"kind": "days_ago", "n": 2}),
    (r"tet (?:am lich |nguyen dan |co truyen |ta )?(?:nam )?(20\d{2})|(20\d{2}).{0,12}tet", lambda m: {"kind": "tet", "y": int(m[1] or m[2])}),
]
_PP = [(re.compile(p), f) for p, f in PERIOD_PATTERNS]


def extract_periods(text: str):
    """Greedy left-to-right non-overlapping extraction. Returns [(period, (start, end))]."""
    found = []
    taken = [False] * (len(text) + 1)
    for rx, fn in _PP:
        for m in rx.finditer(text):
            a, b = m.span()
            if any(taken[a:b]):
                continue
            try:
                p = fn(m)
            except (ValueError, TypeError):
                continue
            if p.get("kind") == "month" and not (1 <= p["m"] <= 12):
                continue
            for i in range(a, b):
                taken[i] = True
            found.append((p, (a, b)))
    found.sort(key=lambda x: x[1][0])
    return found
