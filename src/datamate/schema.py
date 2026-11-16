"""Column -> canonical-field mapping and table-role detection (deterministic).

Evidence used, in order of strength:
1. value patterns of identifier columns (ORD…, PAY…, PN…, KH…, SP…, NV…, NCC…, lot codes);
2. column names, normalised with colkey() and matched against role-specific synonym lists;
3. arithmetic identities, checked later by the canonical builder.
The synonym lists were collected from the 30 train + 14 public businesses' *column headers*
(no labels involved); unseen names fall through to 'unmapped' and the capability registry
reports the concept as missing rather than guessing."""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .parse import is_blank, to_datetime, to_number
from .text import fold


def split_camel(s: str) -> str:
    """'MaHoaDon' -> 'Ma Hoa Don', 'SLQuyDoi' -> 'SL Quy Doi'; all-caps words ('ĐVT', 'SKU') stay whole."""
    out = []
    for i, ch in enumerate(s):
        if i > 0 and ch.isupper():
            prev, nxt = s[i - 1], s[i + 1] if i + 1 < len(s) else ""
            if prev.islower() or prev.isdigit() or (prev.isupper() and nxt.islower()):
                out.append(" ")
        out.append(ch)
    return "".join(out)


def colkey(name: str) -> str:
    s = re.sub(r"__\d+$", "", str(name))
    s = fold(split_camel(s))
    return re.sub(r"[^0-9a-z]+", " ", s).strip()


# --------------------------------------------------------------------------- id patterns
_ID = re.compile(r"^\s*([A-Z]{1,4})[-_]?(\d{2,})\s*$")
_LOT = re.compile(r"^\s*[A-Z]\d{6,8}\s*$")
_PLATE = re.compile(r"\d{2}[A-Z]\d?-?\s?\d{3}\.?\d{2}")
ID_KIND = {"ORD": "order", "HD": "order", "DH": "order", "PAY": "payment", "PT": "payment",
           "PN": "purchase", "KH": "customer", "SP": "product", "NV": "staff", "NCC": "supplier",
           "TH": "return", "MV": "stock_move", "CA": "shift", "KM": "promo", "CN": "branch"}


def id_kind(series: pd.Series) -> tuple[str | None, float]:
    vals = [v for v in series.head(400) if not is_blank(v)]
    if not vals:
        return None, 0.0
    c = Counter()
    for v in vals:
        s = str(v)
        if _LOT.match(s):
            c["lot"] += 1
            continue
        m = _ID.match(s)
        if m:
            c[ID_KIND.get(m.group(1), "code:" + m.group(1))] += 1
    if not c:
        return None, 0.0
    k, n = c.most_common(1)[0]
    return k, n / len(vals)


def value_profile(series: pd.Series) -> dict:
    vals = [v for v in series.head(300) if not is_blank(v)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "num": 0, "date": 0, "text": 0, "distinct": 0}
    num = sum(1 for v in vals if to_number(v) is not None)
    date = sum(1 for v in vals if not isinstance(v, (int, float)) and to_datetime(v) is not None)
    date += sum(1 for v in vals if hasattr(v, "year"))
    return {"n": n, "num": num / n, "date": min(1, date / n), "text": 1 - num / n,
            "distinct": len(set(map(str, vals))) / n}


# --------------------------------------------------------------------------- synonyms
# Lists are ordered by priority: the first matching column wins a field.
LINE = {
    "order_id": ["ma don hang", "ma don", "ma hoa don", "ma bill", "so phieu", "so ct", "ma chung tu", "order id",
                 "don so", "ma gd", "ma giao dich", "so hd", "hd", "bill", "so don", "so hoa don", "ma phieu", "ma dh"],
    "line_no": ["stt", "so thu tu", "tt dong", "no", "dong", "thu tu", "so dong"],
    "date": ["ngay dat hang", "ngay ban", "ngay lap", "ngay hd", "ngay giao dich", "ngay mua", "ngay xuat",
             "ngay thang", "ngay", "thoi gian", "date", "ngay ban hang"],
    "ts": ["thoi gian lap", "gio tao don", "thoi gian tao", "gio ban", "gio tao", "gio"],
    "status": ["trang thai don hang", "trang thai don", "tinh trang don", "trang thai xu ly", "trang thai",
               "tinh trang", "ket qua", "status", "ghi chu tt", "xu ly", "tien do", "tt don", "trang thai giao"],
    "cust_code": ["ma kh", "ma khach hang", "so kh", "customer id", "ma khach mua", "ma khach", "ma kh mua",
                  "ma nguoi mua", "ma the", "ma khach le si"],
    "cust_name": ["ten khach hang", "khach hang ten", "ho ten khach", "khach hang mua", "khach hang", "ten kh",
                  "doi tac", "ben mua", "khach le si", "khach", "kh"],
    "phone": ["sdt", "so dt", "dien thoai", "phone", "so dien thoai", "di dong"],
    "prod_code": ["ma hang", "ma sp", "id sp", "sku", "ma sku", "ma hang hoa", "ma mat hang", "ma hang ban",
                  "ma h hoa", "ma san pham ban", "ma san pham", "ma hh", "ma mon", "ma vach", "barcode"],
    "prod_name": ["ten san pham", "ten hang hoa", "ten hang", "ten mat hang", "ten mon", "ten sp", "hang ban",
                  "mat hang", "san pham", "hang hoa", "chi tiet hang", "product", "item", "hang", "mon", "noi dung"],
    "unit": ["don vi tinh", "dvt", "don vi", "dv tinh", "d vi", "unit", "dv"],
    "qty": ["so luong san pham", "so luong", "sl ban", "so luong ban", "so luong hang", "sl hang", "so luong mua",
            "sl mua", "so luong xuat", "sl xuat", "sluong", "slg", "s l", "sl"],
    "qty_base": ["quy ra dv le", "so luong quy doi", "sl quy doi", "sl co ban", "sl dv co ban", "so luong le",
                 "sl le", "sl quy ra le"],
    "unit_price": ["gia san pham", "don gia ban", "don gia", "gia 1 dv", "gia don vi", "gia ban le", "gia ban",
                   "gia le", "gia niem yet", "don gia d", "price", "gia", "dg"],
    "line_disc": ["giam gia", "giam d", "khuyen mai", "chiet khau", "ck", "tien giam"],
    "line_amount": ["thanh tien", "thanh tien d", "tri gia", "t tien", "tien ban", "amount", "cong", "tong tien",
                    "tong", "tien", "tt"],
    "cost_unit": ["gia von luc ban", "gia von"],
    "category": ["nhom hang", "nhom hang hoa", "nhom hang 3 cap", "phan loai", "loai san pham", "loai hang",
                 "danh muc", "nhom"],
    "staff": ["nguoi ban", "ma nv ban", "nhan vien ban", "ma nhan vien", "nhan vien", "ma nv", "tho"],
    "channel": ["kenh ban", "ban qua", "nguon don", "nguon", "loai ban", "kenh dat", "kenh ban hang", "kenh"],
    "pay_method": ["phuong thuc thanh toan", "phuong thuc tt", "hinh thuc thanh toan", "thanh toan bang", "tra bang",
                   "pttt", "httt", "loai tt", "phuong thuc"],
    "cust_group": ["nhom khach hang", "nhom kh", "loai khach hang", "kieu khach", "loai khach", "hang"],
    "note": ["ghi chu", "dien giai", "note", "luu y", "noi dung"],
    "branch": ["ma chi nhanh", "chi nhanh"],
    "shift_id": ["ma ca lam"],
    "promo": ["ma khuyen mai"],
    "table_no": ["ban", "phong ban"],
    "area": ["khu vuc"],
    "guests": ["so khach"],
    "gender": ["gioi tinh", "nam nu"],
    "address": ["dia chi", "addr", "dia chi lien he"],
    "imei": ["imei"],
    "trade_in": ["thu may cu"],
}
ORDER = {
    "goods": ["tong tien hang", "tien hang truoc giam", "tien hang", "gia tri hang"],
    "order_disc": ["giam gia hd", "giam gia", "tien giam", "chiet khau", "ck", "bot"],
    "shipping": ["phi ship", "phi van chuyen"],
    "vat": ["thue gtgt", "vat"],
    "total": ["tong sau giam gia", "tong thanh toan", "tong bill", "tong don", "tong tien", "tong phieu", "phai thu",
              "thanh toan", "thanh tien", "tong"],
    "paid": ["khach da tra", "da tra", "khach tra", "da thu", "thanh toan"],
    "debt": ["con no", "chua tra", "con lai", "du no", "cong no", "con phai thu", "no"],
}
PAYMENT = {
    "pay_id": ["ma phieu thu", "ma phieu", "phieu thu", "ma thanh toan", "ma gd", "ma tt"],
    "order_id": ["ma hoa don", "ma bill", "so hd", "so ct", "ma don", "ma giao dich", "ma don hang", "ma dh"],
    "pay_ts": ["ngay gio thu", "thoi gian thu", "thoi gian", "ngay thu", "ngay tt", "thoi diem", "ngay"],
    "amount": ["so tien thu", "tien thu", "gia tri", "so tien", "tien"],
    "pay_method": ["phuong thuc thanh toan", "phuong thuc", "pttt", "httt", "loai tt"],
}
PRODUCT = {
    # a catalogue's generic name column ("TenGoi", "Tên") is the item name
    "prod_code": LINE["prod_code"], "prod_name": LINE["prod_name"] + ["ten goi", "ten day du", "ten thuoc", "ten", "name"],
    "unit": ["don vi co ban", "dvt", "don vi tinh",
    "don vi co so", "don vi", "dv goc"], "category": LINE["category"],
    "price": ["gia ban le", "gia ban", "gia hien tai", "gia niem yet", "gia le", "gia"],
    "cost": ["gia von hien tai", "gia von hang", "gia von"],
    "active": ["dang kinh doanh", "con kinh doanh"],
    "item_type": ["loai hang hoa"],
    "brand": ["hang", "thuong hieu"],
    "size": ["so size"],
    "alias": ["ten goi khac"],
    "stock": ["ton cuoi", "ton thuc", "ton kho", "ton cuoi ky"],
}
CUSTOMER = {
    "cust_code": LINE["cust_code"] + ["customer id", "ma khach hang"],
    "cust_name": ["ten khach hang", "khach hang ten", "ten kh", "khach le si", "khach hang mua", "khach hang",
                  "ten goi", "kh", "khach"],
    "cust_group": ["nhom khach hang", "nhom", "loai khach hang", "kieu khach", "loai khach", "hang"],
    "gender": ["gioi tinh", "nam nu"], "phone": LINE["phone"], "address": ["dia chi", "addr", "dia chi lien he"],
    "reg_date": ["ngay dang ky", "ngay tao", "tao luc"], "birthday": ["ngay sinh", "sinh nhat"],
}
CONVERSION = {
    "prod_code": LINE["prod_code"], "prod_name": ["ten san pham", "ten mon", "hang", "ten hang"],
    "unit": ["don vi quy doi", "dv lon", "dv nhap", "loai dv", "don vi tinh", "dvt", "don vi", "quy cach"],
    "factor": ["ti le quy doi", "ty le quy doi", "he so quy doi", "he so qd", "he so", "quy doi", "bang"],
    "base_unit": ["don vi co ban", "dv goc", "dv nho", "don vi goc"],
    "price": ["gia ban theo don vi quy doi", "gia don vi", "gia ban"],
}

ROLE_FIELDS = {"lines": LINE, "orders": {**LINE, **ORDER}, "payments": PAYMENT, "products": PRODUCT,
               "customers": CUSTOMER, "conversions": CONVERSION}


def assign(columns: list[str], dicts: list[dict], taken: set | None = None) -> dict:
    """Greedy assignment: for each field in dict order, take the first synonym that names a free column."""
    keys = {c: colkey(c) for c in columns}
    taken = set(taken or ())
    out = {}
    for d in dicts:
        for fld, syns in d.items():
            if fld in out:
                continue
            for s in syns:
                hit = next((c for c in columns if c not in taken and keys[c] == s), None)
                if hit:
                    out[fld] = hit
                    taken.add(hit)
                    break
    return out


def find_cols(columns, *patterns) -> list[str]:
    """Columns whose colkey matches any regex."""
    return [c for c in columns if any(re.search(p, colkey(c)) for p in patterns)]
