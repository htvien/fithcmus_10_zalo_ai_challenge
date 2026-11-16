"""Entity linking: find catalogue products, categories, customers, staff, payment methods,
channels and customer groups mentioned in a (normalised) question. Deterministic."""
from __future__ import annotations

import re
from collections import defaultdict

from .canon import Business
from .text import fold, key

PAY_WORDS = [("cod", r"\bcod\b|thu ho"), ("transfer", r"chuyen khoan|\bck\b|transfer"),
             ("ewallet", r"vi dien tu|vi momo|momo|e wallet|ewallet|zalopay|\bvi\b"),
             ("card", r"quet the|the ngan hang|\bthe\b|\bpos\b"), ("cash", r"tien mat|\btm\b|tien tuoi|cash"),
             ("debt", r"ghi no|mua chiu|tra sau")]
CHANNEL_WORDS = [("store", r"tai quay|tai cua hang|tai tiem|truc tiep|tai cho|\bstore\b|offline"),
                 ("zalo", r"zalo"), ("phone", r"dien thoai|goi dien|qua phone"), ("facebook", r"facebook|\bfb\b"),
                 ("shopee", r"shopee"), ("grab", r"grab"), ("tiktok", r"tiktok"), ("lazada", r"lazada"),
                 ("website", r"website|web\b")]
CHANNEL_WORDS.append(("marketplace", r"san (thuong mai dien tu|tmdt)|marketplace"))


class Linker:
    def __init__(self, B: Business):
        self.B = B
        L = B.lines
        # ---- products: every spelling -> prod_key
        self.prod_names = defaultdict(set)   # key(name) -> {prod_key}
        disp = B.extra.get("prod_display", {})
        if L is not None and "prod_key" in L:
            for pk, nm in set(zip(L["prod_key"], L.get("prod_name", L["prod_key"]))):
                if pk and isinstance(nm, str):
                    self.prod_names[key(nm)].add(pk)
        for pk, nm in disp.items():
            self.prod_names[key(nm)].add(pk)
        if B.products is not None and "prod_name" in B.products:
            for pc, nm in zip(B.products.get("prod_code", [None] * len(B.products)), B.products["prod_name"]):
                if isinstance(nm, str) and isinstance(pc, str):
                    self.prod_names[key(nm)].add(pc)
        for pk in list(disp):
            if isinstance(pk, str) and not pk.startswith("name:"):
                self.prod_names[key(pk)].add(pk)  # the code itself
        # ---- model lines (rulebook "Dòng máy" = the name before the capacity "…GB"): "Xiaomi Redmi Note 14" names
        # every SKU of that line; never shadows a real item name
        lines = defaultdict(set)
        for nk, pks in list(self.prod_names.items()):
            m = re.match(r"^(.*?[a-z].*?)\s+\d+\s*(gb|tb)\b", nk)
            if m and len(m.group(1)) >= 4:
                lines[m.group(1).strip()] |= pks
        for lk, pks in lines.items():
            if lk not in self.prod_names:
                self.prod_names[lk] = set(pks)
        self._prod_sorted = sorted(self.prod_names.items(), key=lambda kv: -len(kv[0]))
        # ---- categories
        self.categories = {}
        if L is not None and "category" in L:
            for c in L["category"].dropna().unique():
                self.categories[key(c)] = c
        # ---- customers
        self.cust_names = defaultdict(set)
        for df in (B.orders, B.lines):
            if df is not None and "cust_disp" in df:
                for ck, nm in set(zip(df["cust_key"], df["cust_disp"])):
                    if ck and isinstance(nm, str):
                        self.cust_names[key(nm)].add(ck)
        # ---- staff codes / names
        self.staff = {}
        if L is not None and "staff" in L:
            for s in L["staff"].dropna().unique():
                self.staff[key(s)] = s

    # -------------------------------------------------------------- candidates for the LLM prompt
    def candidates(self, q: str, k: int = 8) -> dict:
        """Catalogue names most similar to the question (IDF-weighted token overlap), shown to the LLM so it
        copies an exact data spelling instead of inventing one."""
        import math
        from .planner_rules import GENERIC
        qt = {t for t in key(q).split() if t not in GENERIC and len(t) > 1}
        out = {}
        disp = self.B.extra.get("prod_display", {})
        names = {}
        for nk, pks in self.prod_names.items():
            pk = sorted(pks)[0]
            names.setdefault(pk, disp.get(pk) or nk)
        groups = [("product", list(names.values()))]
        if self.categories:
            groups.append(("category", list(self.categories.values())))
        if re.search(r"\bkhach\b", fold(q)) and self.cust_names:
            disp_c = {}
            for df_ in (self.B.orders, self.B.lines):
                if df_ is not None and "cust_disp" in df_:
                    for ck, nm in zip(df_["cust_key"], df_["cust_disp"]):
                        if ck and isinstance(nm, str):
                            disp_c.setdefault(ck, nm)
            groups.append(("customer", sorted(set(disp_c.values()))))
        for kind, vals in groups:
            df = {}
            toks = [(v, set(key(v).split())) for v in vals if isinstance(v, str)]
            for _, ts in toks:
                for t in ts:
                    df[t] = df.get(t, 0) + 1
            n = max(1, len(toks))
            scored = []
            for v, ts in toks:
                sc = sum(math.log(1 + n / df[t]) for t in ts & qt)
                if sc > 0:
                    scored.append((-sc, v))
            scored.sort()
            if scored:
                out[kind] = [v for _, v in scored[:k]]
        return out

    # -------------------------------------------------------------- products
    def products(self, q: str):
        """Return (set of prod_keys, matched text) for the longest catalogue name in the question. When nothing
        matches, the question is retried with Northern / Southern names of the same food swapped (ID-25)."""
        r = self._products(q)
        if r[0] or not q:
            return r
        qk = " " + key(q) + " "
        for a, b in _REGIONAL:
            for x, y in ((a, b), (b, a)):
                if (" " + x + " ") in qk:
                    r = self._products(qk.replace(" " + x + " ", " " + y + " ").strip())
                    if r[0]:
                        return r
        for x, y in ((0, 1), (1, 0)):   # several regional words in one name ("đậu phụ rán" = "đậu hũ chiên")
            q2 = qk
            for pair in _REGIONAL:
                q2 = q2.replace(" " + pair[x] + " ", " " + pair[y] + " ")
            if q2 != qk:
                r = self._products(q2.strip())
                if r[0]:
                    return r
        return None, None

    def _products(self, q: str):
        qk = " " + key(q) + " "
        for nk, pks in self._prod_sorted:
            if len(nk) >= 3 and (" " + nk + " ") in qk:
                return set(pks), nk
        # partial: question contains a long prefix of a catalogue name (>= 2 tokens, >= 8 chars)
        best = None
        for nk, pks in self._prod_sorted:
            toks = nk.split()
            for n in range(len(toks) - 1, 1, -1):
                pre = " ".join(toks[:n])
                if len(pre) >= 8 and (" " + pre + " ") in qk:
                    if best is None or len(pre) > len(best[1]):
                        best = (set(pks), pre)
                    break
        if best:
            # ambiguous prefix shared by several different products -> union is wrong; require uniqueness
            same = [pk for nk, pks in self._prod_sorted if (" " + best[1]) in (" " + nk) for pk in pks]
            if len(set(same)) == len(best[0]):
                return best
        return None, None

    def category(self, q: str):
        qk = " " + key(q) + " "
        best = None
        for ck, c in self.categories.items():
            if ck and (" " + ck + " ") in qk and (best is None or len(ck) > len(best[0])):
                best = (ck, c)
        return best[1] if best else None

    def customer(self, q: str):
        qk = " " + key(q) + " "
        for nk in sorted(self.cust_names, key=len, reverse=True):
            if len(nk) >= 5 and (" " + nk + " ") in qk:
                return self.cust_names[nk], nk
        return None, None

    last_staff_key = None

    def staff_member(self, q: str):
        qk = " " + key(q) + " "
        self.last_staff_key = None
        for sk, s in sorted(self.staff.items(), key=lambda kv: -len(kv[0])):
            if sk and (" " + sk + " ") in qk:
                self.last_staff_key = sk
                return s
        # staff names from a staff table
        names = self.B.extra.get("staff_by_name", {})
        for nk, code in sorted(names.items(), key=lambda kv: -len(kv[0])):
            if (" " + nk + " ") in qk:
                self.last_staff_key = nk
                return code
        return None

    def channel_values(self, word: str):
        """Data values of the channel column that match a channel concept."""
        L = self.B.lines if self.B.lines is not None else self.B.orders
        if L is None or "channel" not in L:
            return None
        vals = [v for v in L["channel"].dropna().unique()]
        out = []
        for v in vals:
            f = fold(v)
            for name, pat in CHANNEL_WORDS:
                if name == word and (re.search(pat, f) or name in f.replace("_", " ")):
                    out.append(key(v))
        return out or None


def find_pay(q: str):
    out = []
    for name, pat in PAY_WORDS:
        for m in re.finditer(pat, q):
            out.append((m.start(), name))
    out.sort()
    seen, res = set(), []
    for _, n in out:
        if n not in seen:
            seen.add(n)
            res.append(n)
    return res


def find_channels(q: str):
    out = []
    for name, pat in CHANNEL_WORDS:
        m = re.search(pat, q)
        if m:
            out.append((m.start(), name))
    return [n for _, n in sorted(out)]


# the same food named in the North and in the South ("lạc" / "đậu phộng", "má lợn" / "má heo", "rán" / "chiên")
_REGIONAL = [("lon", "heo"), ("lac", "dau phong"), ("dau phu", "dau hu"), ("ran", "chien"), ("ngo", "bap"),
             ("dua", "thom"), ("vung", "me"), ("mi chinh", "bot ngot"), ("hoa qua", "trai cay"), ("sua chua", "da ua"),
             ("bat", "chen"), ("san", "khoai mi"), ("qua", "trai"), ("coc sac", "cu sac"), ("coc", "ly"),
             ("gang tay", "bao tay"), ("tat chan", "bao chan")]
