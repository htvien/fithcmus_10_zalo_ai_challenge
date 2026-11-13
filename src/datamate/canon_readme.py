"""Conventions a business README documents for its sales ledger, applied generically.

Each helper is gated twice: the data must show the pattern, and either the README states it or the
numbers reconcile. Nothing here is keyed on a business id; the conventions come from the README text
and the file contents only.

  order_like_line_no   a 'STT' column that numbers orders, not lines (filled down or repeated)
  split_combined_items 'Món + 2 Topping (14.000đ)' in one cell -> one line per item
  extract_non_goods    'Voucher', 'Dùng 50 điểm', 'Phí ship' rows in the item list -> order adjustments
  apply_aliases        an abbreviation sheet ('Ghi tắt' -> 'Tên hàng', 'Loại')
  prose_factors        '..., X, Y bán theo bó, 1 bó = 10 cây' written as prose in the README
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from . import schema as S
from .parse import is_blank, to_number
from .text import fold, key


# --------------------------------------------------------------------------- README helpers
def column_note(readme: str, col: str) -> str:
    """Folded README description of column `col` ('- **STT**: số thứ tự đơn ...'), '' if none."""
    for m in re.finditer(r"^\s*[-*]\s*\*\*(.+?)\*\*\s*:\s*(.+)$", readme or "", re.M):
        if key(m.group(1)) == key(col):
            return fold(m.group(2))
    return ""


def _readme_says_order(readme: str, col: str) -> bool:
    note = column_note(readme, col)
    if note and not re.search(r"\bdong\b", note) and re.search(r"\b(don|hoa don|phieu)\b", note):
        return True
    # '- **Đơn**: các dòng cùng **STT** là một đơn'
    pat = r"cac dong cung \**\s*" + re.escape(fold(col)) + r"\s*\**\s*la (mot|1) (don|hoa don)"
    return re.search(pat, fold(readme or "")) is not None


# --------------------------------------------------------------------------- 1. STT numbers orders
def order_like_line_no(values: pd.Series, readme: str, col: str) -> bool:
    """True when a column mapped as a line number actually identifies the order.

    Line numbers restart in every order; an order number grows through the ledger and is either repeated
    on every line of the order or written on the first line only. Both shapes are checked on the data;
    the README statement alone is enough when it says so explicitly."""
    if _readme_says_order(readme, col):
        return True
    nums = [to_number(v) for v in values]
    present = [x for x in nums if x is not None]
    if len(present) < 20:
        return False
    steps = [b - a for a, b in zip(present, present[1:])]
    monotone = sum(1 for s in steps if s >= 0) >= 0.98 * len(steps)
    repeated = 1 - len(set(present)) / len(present)
    blank = 1 - len(present) / len(nums)
    return monotone and (repeated >= 0.05 or blank >= 0.05) and len(set(present)) > 1


# --------------------------------------------------------------------------- 2. items joined in one cell
_PART = re.compile(r"^\s*(?:(\d+)\s+)?(.+?)\s*\(\s*([\d.,]+)\s*(?:đ|d|vnd|vnđ|k)?\s*\)\s*$", re.I)


def _money(s: str) -> float | None:
    s = s.strip().lower()
    mult = 1000.0 if s.endswith("k") else 1.0
    x = to_number(s.rstrip("k"))
    return None if x is None else x * mult


def _resolve_item(name: str, names: Counter) -> str:
    """The spelling of an add-on item that is also sold on its own line ('Topping Trân châu đen')."""
    k = key(name)
    exact = [(c, n) for n, c in names.items() if key(n) == k]
    if exact:
        return max(exact)[1]
    longer = [(c, n) for n, c in names.items() if key(n).endswith(" " + k) and len(key(n).split()) - len(k.split()) <= 1]
    return max(longer)[1] if longer else name.strip()


def split_combined_items(L: pd.DataFrame, warnings: list | None = None) -> pd.DataFrame:
    """'Trà đào (M) + 2 Thạch cà phê (14.000đ)': the line is the main item; each add-on is its own line with
    quantity = its number of portions and amount = the money in brackets (already in the line amount).
    A row is split only when its amount reconciles: amount = qty * price - line discount + add-on money."""
    need = {"prod_name", "line_amount", "qty", "unit_price"}
    if L is None or not need <= set(L.columns):
        return L
    cand = L["prod_name"].map(lambda s: isinstance(s, str) and " + " in s)
    if not cand.any():
        return L
    names = Counter(n.strip() for n in L.loc[~cand, "prod_name"] if isinstance(n, str))
    disc = L["line_disc"] if "line_disc" in L else pd.Series([None] * len(L), index=L.index)
    units = L["unit"] if "unit" in L else pd.Series([None] * len(L), index=L.index)
    unit_of = {}
    for n, u in zip(L.loc[~cand, "prod_name"], units[~cand]):
        if isinstance(n, str) and not is_blank(u):
            unit_of.setdefault(key(n), Counter())[str(u)] += 1
    new_rows, edits, tried, ok = [], {}, 0, 0
    for i in L.index[cand]:
        parts = L.at[i, "prod_name"].split(" + ")
        extras = [_PART.match(p) for p in parts[1:]]
        if not all(extras):
            continue
        tried += 1
        q, p, a = L.at[i, "qty"], L.at[i, "unit_price"], L.at[i, "line_amount"]
        if any(x is None or (isinstance(x, float) and x != x) for x in (q, p, a)):
            continue
        d = disc.at[i]
        d = 0.0 if is_blank(d) or (isinstance(d, float) and d != d) else float(d)
        money = [_money(m.group(3)) for m in extras]
        if any(x is None for x in money) or abs(q * p - d + sum(money) - a) > 1.0:
            continue
        ok += 1
        edits[i] = (parts[0].strip(), a - sum(money))
        for m, x in zip(extras, money):
            n = float(m.group(1)) if m.group(1) else 1.0
            nm = _resolve_item(m.group(2), names)
            r = L.loc[i].to_dict()
            r.update(prod_name=nm, qty=n, unit_price=x / n, line_amount=x)
            if "line_disc" in r:
                r["line_disc"] = None
            if "qty_base" in r:
                r["qty_base"] = None
            if "unit" in r:
                u = unit_of.get(key(nm))
                r["unit"] = u.most_common(1)[0][0] if u else None
            for c in ("prod_code",):
                if c in r:
                    r[c] = None
            new_rows.append(r)
    if not ok or ok < 0.8 * tried:
        return L
    L = L.copy()
    for i, (nm, amt) in edits.items():
        L.at[i, "prod_name"] = nm
        L.at[i, "line_amount"] = amt
    L = pd.concat([L, pd.DataFrame(new_rows)], ignore_index=True)
    if warnings is not None:
        warnings.append(f"split {ok} combined item cells into {len(new_rows)} add-on lines")
    return L


# --------------------------------------------------------------------------- 3. non-goods rows
_DEFAULT_NON_GOODS = r"^(voucher\b.*|ma giam gia\b.*|giam gia don\b.*|dung \d+ diem\b.*|phi ship\b.*|phi giao hang\b.*|phi van chuyen\b.*)$"


def _readme_non_goods(readme: str) -> list[str]:
    """'dòng không phải hàng ghi Voucher, Dùng <n> điểm hoặc Phí ship' -> folded regexes."""
    out = []
    for m in re.finditer(r"dong khong phai (?:hang|mat hang|mon)[^.;\n]*?(?:ghi|la)\s+([^.;\n)]+)", fold(readme or "")):
        for tok in re.split(r",|\bhoac\b|\bva\b", m.group(1)):
            tok = tok.strip(" `*\"'")
            if not tok or len(tok) > 30:
                continue
            rx = re.escape(tok).replace(re.escape("<n>"), r"\d+").replace(re.escape("<so>"), r"\d+")
            out.append("^" + rx + r"\b")
    return out


def non_goods_kind(name: str) -> str:
    f = fold(name)
    if "diem" in f:
        return "points"
    if re.search(r"ship|giao|van chuyen", f):
        return "shipping"
    return "voucher"


def extract_non_goods(L: pd.DataFrame, readme: str, warnings: list | None = None):
    """Rows of the item list that are not goods. The README rule matches by name; the default list also
    needs an empty quantity, so a product that happens to be called 'Phí ...' with a quantity is kept.
    Returns (lines without those rows, adjustment records)."""
    if L is None or "prod_name" not in L:
        return L, []
    pats = _readme_non_goods(readme)
    names = L["prod_name"].map(lambda s: fold(s) if isinstance(s, str) else "")
    qty_blank = L["qty"].map(lambda v: v is None or (isinstance(v, float) and v != v)) if "qty" in L else pd.Series(True, index=L.index)
    by_readme = names.map(lambda f: any(re.search(p, f) for p in pats)) if pats else pd.Series(False, index=L.index)
    by_default = names.str.match(_DEFAULT_NON_GOODS) & qty_blank
    m = by_readme | by_default
    if not m.any():
        return L, []
    amt = L["line_amount"] if "line_amount" in L else pd.Series([None] * len(L), index=L.index)
    adj = [{"order_id": o, "kind": non_goods_kind(n), "amount": None if a is None else abs(float(a))}
           for o, n, a in zip(L.loc[m, "order_id"] if "order_id" in L else [None] * int(m.sum()), L.loc[m, "prod_name"], amt[m])]
    if warnings is not None:
        warnings.append(f"moved {int(m.sum())} non-goods rows (voucher / points / shipping) out of the sales lines")
    return L.loc[~m].reset_index(drop=True), adj


def attach_adjustments(O: pd.DataFrame, adj: list) -> None:
    """Order-level voucher / points discount and shipping fee, as positive amounts."""
    if O is None or not adj:
        return
    tot, kinds = {}, {}
    for r in adj:
        if r["order_id"] is None or r["amount"] is None:
            continue
        col = "shipping" if r["kind"] == "shipping" else "order_disc"
        tot.setdefault(col, {}).setdefault(r["order_id"], 0.0)
        tot[col][r["order_id"]] += r["amount"]
        if r["kind"] in ("voucher", "points"):   # kept apart too: rulebook asks voucher and points separately
            kinds.setdefault(r["kind"], {}).setdefault(r["order_id"], 0.0)
            kinds[r["kind"]][r["order_id"]] += r["amount"]
    for col, mp in kinds.items():
        O[col] = O["order_id"].map(mp).fillna(0.0)
    for col, mp in tot.items():
        if col in O and O[col].notna().any():
            continue
        O[col] = O["order_id"].map(mp).fillna(0.0)


# --------------------------------------------------------------------------- 4. abbreviation sheet
def alias_map(tables) -> tuple[dict, dict]:
    """{key(any spelling): full name}, {key(full name): type} from 'Ghi tắt' style sheets."""
    full, typ = {}, {}
    for t in tables:
        df = t.df
        cols = {key(c): c for c in df.columns}
        ab = next((c for k, c in cols.items() if re.search(r"ghi tat|viet tat", k)), None)
        nm = next((c for k, c in cols.items() if re.search(r"^ten( hang| day du| sp| san pham)?$", k)), None)
        ty = next((c for k, c in cols.items() if re.search(r"^(loai|loai hang|nhom|nhom hang)$", k)), None)
        if ab is None or nm is None:
            continue
        for a, n, y in zip(df[ab], df[nm], df[ty] if ty else [None] * len(df)):
            if is_blank(a) or is_blank(n):
                continue
            n = str(n).strip()
            full[key(a)] = n
            full.setdefault(key(n), n)
            if not is_blank(y):
                typ[key(n)] = str(y).strip()
    return full, typ


def apply_aliases(L: pd.DataFrame, tables, warnings: list | None = None) -> pd.DataFrame:
    if L is None or "prod_name" not in L or not tables:
        return L
    full, typ = alias_map(tables)
    if not full:
        return L
    names = L["prod_name"]
    mapped = [full.get(key(n)) if isinstance(n, str) else None for n in names]
    hit = sum(1 for x in mapped if x)
    if hit < 0.5 * len(L):
        return L
    L = L.copy()
    L["prod_name"] = [x if x else n for x, n in zip(mapped, names)]
    if typ and ("category" not in L or L["category"].isna().all()):
        L["category"] = [typ.get(key(n)) if isinstance(n, str) else None for n in L["prod_name"]]
    if warnings is not None:
        warnings.append(f"abbreviation sheet resolved {hit}/{len(L)} item names")
    return L


# --------------------------------------------------------------------------- 5. prose unit factors
def prose_factors(readme: str, prod_names: dict) -> list:
    """Unit factors stated in a README sentence that names the products, e.g.
    'Ống A, Ống B bán theo bó, 1 bó = 10 cây'. prod_names: {key(name): prod_key}.
    Only products whose full name occurs in the same line are matched. -> [(prod_key, big, n, small)]"""
    out = []
    for line in (readme or "").splitlines():
        for m in re.finditer(r"\b1\s+([^\W\d_]+)\s*=\s*([\d.,]+)\s*([^\W\d_]+)", line):
            n = to_number(m.group(2))
            if not n:
                continue
            head = " " + key(line[:m.start()]) + " "
            for k, pk in prod_names.items():
                if len(k) >= 6 and (" " + k + " ") in head:
                    out.append((pk, m.group(1), float(n), m.group(3)))
    return out


# ------------------------------------------------------------------ debt written in the order note
_PAID_OFF = re.compile(r"\b(da tra|tra) (du|het|xong)\b|\b(ck|chuyen khoan|thanh toan) (du|het)\b|\bkhach tra het\b|\bdu roi\b|\bhet roi\b")
_OWED = re.compile(r"(?:con thieu|thieu lai|con lai|con no|ghi no|ghi so|\bno)\s*(\d[\d.,]*\s*(?:k|nghin|ngan|tr\d*|trieu|d|dong)?)")
_PAID = re.compile(r"(?:dua truoc|da dua|tra truoc|\btra|\bck|chuyen khoan|dua)\s*(\d[\d.,]*\s*(?:k|nghin|ngan|tr\d*|trieu|d|dong)?)")


def _money(s: str) -> float | None:
    s = s.strip().replace(" ", "")
    m = re.fullmatch(r"(\d+)tr(\d*)", s)
    if m:
        return int(m.group(1)) * 1e6 + (int(m.group(2).ljust(3, "0")[:3]) * 1e3 if m.group(2) else 0)
    m = re.fullmatch(r"([\d.,]+)(k|nghin|ngan|trieu|d|dong)?", s)
    if not m:
        return None
    n = to_number(m.group(1))
    if n is None:
        return None
    return n * {"k": 1e3, "nghin": 1e3, "ngan": 1e3, "trieu": 1e6}.get(m.group(2) or "", 1)


def note_debt(note, total) -> float | None:
    """Outstanding amount of a debt order from its note ('còn thiếu 73 nghìn', 'nợ, đã trả đủ', 'đưa trước 236k,
    còn lại ghi sổ', 'nợ cả đơn'). None when the note says nothing parseable."""
    if not isinstance(note, str) or not note.strip():
        return None
    f = fold(note)
    if _PAID_OFF.search(f):
        return 0.0
    if re.search(r"\bno ca don\b|\bchua tra\b(?!.*\d)", f):
        return total
    m = _OWED.search(f)
    if m:
        v = _money(m.group(1))
        if v is not None:
            return v
    m = _PAID.search(f)
    if m and total is not None and re.search(r"con lai|ghi so|ghi no|\bno\b", f):
        v = _money(m.group(1))
        if v is not None:
            return max(total - v, 0.0)
    if re.search(r"\b(ghi no|ghi so|no)\b", f):
        return total
    return None


def debt_from_note(O: pd.DataFrame, readme: str, warnings: list | None = None) -> None:
    """README says the order note records what a debt order still owes (as of the last data day): fill O['debt'].
    Gated on the README sentence and on the orders marked as debt by their payment method."""
    if O is None or "note" not in O or ("debt" in O and O["debt"].notna().any()):
        return
    r = fold(readme or "")
    if not re.search(r"(ghi chu|note)[^\n]{0,80}\b(no|thieu|con no)\b|\bno\b[^\n]{0,40}\b(ghi chu|note)\b", r):
        return
    pay = O["pay_method"].map(lambda v: fold(v) if isinstance(v, str) else "") if "pay_method" in O else None
    tot = pd.to_numeric(O.get("total"), errors="coerce") if "total" in O else pd.Series([None] * len(O), index=O.index)
    debt, n = [], 0
    for i, (nt, t) in enumerate(zip(O["note"], tot)):
        is_debt = pay is not None and re.search(r"\b(debt|ghi no|no)\b", pay.iloc[i] or "")
        d = note_debt(nt, None if pd.isna(t) else float(t)) if is_debt else None
        if is_debt and d is None:
            d = None if pd.isna(t) else float(t)
        n += d is not None
        debt.append(0.0 if d is None else d)
    if n:
        O["debt"] = debt
        if warnings is not None:
            warnings.append(f"debt from order notes ({n} debt orders)")


# ------------------------------------------------------------------ one-row-per-slip service ledgers (repair shops)
_PLATE = re.compile(r"\b(\d{2}[A-Z]{1,2}\d?\s*-\s*\d{3}\.?\d{2})\b", re.I)


def staff_resolver(full_names):
    """Nickname written in a ledger ('a Đức', 'A.Đức', 'anh Phúc') -> the one full name ending with that given name."""
    fn = [str(n).strip() for n in full_names if isinstance(n, str) and n.strip()]

    def res(v):
        if not isinstance(v, str) or not v.strip():
            return None
        f = fold(v).replace(".", " ").split()
        f = [w for w in f if w not in ("a", "anh", "chi", "c", "em", "e", "tho", "bac", "chu", "co")]
        if not f:
            return v.strip()
        whole = " ".join(f)
        hits = [n for n in fn if fold(n) == whole] or [n for n in fn if fold(n).split()[-len(f):] == f]
        return hits[0] if len(hits) == 1 else v.strip()
    return res


def service_slips_as_lines(t, staff_names, warnings=None):
    """README/rulebook: each row of a repair ledger is one slip (a 'lượt xe'), money is the whole slip. Rewrite it as
    one sales line per slip with standard column names so the sales layer reads it: slip id, day, staff (full name),
    amount, note, vehicle model and plate, jobs. Quantity 1; the item is the slip itself."""
    df = t.df
    cols = {S.colkey(c): c for c in df.columns}
    day = cols.get("ngay") or next((c for k, c in cols.items() if k.startswith("ngay")), None)
    amt = cols.get("tien") or cols.get("thanh tien") or cols.get("tong tien")
    if day is None or amt is None:
        return None
    veh, jobs, who, note = cols.get("xe"), cols.get("lam gi"), cols.get("tho"), cols.get("ghi chu")
    res = staff_resolver(staff_names)
    out = pd.DataFrame({
        "Mã HĐ": [f"HD{t.sheet}-{i:05d}" for i in range(len(df))],
        "Ngày": df[day].tolist(),
        "Tên hàng": ["Phiếu sửa xe"] * len(df),
        "SL": [1] * len(df),
        "Thành tiền": df[amt].tolist(),
        "Nhân viên": [res(v) for v in df[who]] if who else None,
        "Ghi chú": df[note].tolist() if note else None,
    })
    if veh:
        plates, models = [], []
        for v in df[veh]:
            s = str(v) if isinstance(v, str) else ""
            m = _PLATE.search(s)
            plates.append(re.sub(r"\s", "", m.group(1)).upper() if m else None)
            models.append(fold(s[:m.start()] if m else s).strip() or None)
        out["BKS"], out["Dòng xe"] = plates, models
    if jobs:
        out["Công việc"] = df[jobs].tolist()
    out = out[[d is not None and not (isinstance(d, float) and pd.isna(d)) for d in out["Ngày"]]]
    if warnings is not None:
        warnings.append(f"service slips read as one order per row: {t.name} ({len(out)})")
    return out.reset_index(drop=True)
