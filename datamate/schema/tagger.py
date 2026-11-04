"""Gán nhãn ngữ nghĩa cho cột (-> trường chuẩn) và nhận diện vai trò của bảng.

Thứ tự tin cậy:  mô tả trong README  >  tên cột  >  kiểm tra giá trị.
Mọi pattern đều ở dạng ĐÃ `fold` (không dấu, lower). Đây là baseline tất định; khi độ tin cậy thấp,
`schema/llm_mapper.py` (TODO cho agent) sẽ nhờ LLM xác nhận/sửa dựa trên mẫu giá trị.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from ..ingest.clean import parse_datetime, parse_number
from ..ingest.loaders import RawTable
from ..text import fold
from .readme import ReadmeInfo


def split_header(c: str) -> str:
    """'MaHoaDon' -> 'Ma Hoa Don'; 'SLQuyDoi' -> 'SL Quy Doi'; 'so_luong' -> 'so luong'.
    Chỉ tách ở ranh giới thường->HOA và HOA->HOA+thường (dùng isupper/islower, an toàn với tiếng Việt)."""
    c = str(c).replace("_", " ")
    out = []
    for i, ch in enumerate(c):
        if i > 0:
            prev = c[i - 1]
            nxt = c[i + 1] if i + 1 < len(c) else ""
            if prev.islower() and ch.isupper():
                out.append(" ")
            elif prev.isupper() and ch.isupper() and nxt.islower():
                out.append(" ")
        out.append(ch)
    return "".join(out)


# trường chuẩn -> list pattern (đã fold). Pattern dài hơn thắng pattern ngắn.
LEXICON: dict[str, list[str]] = {
    # ---- đơn / dòng bán
    "order_id": ["ma don hang", "ma don", "ma hoa don", "so hoa don", "so phieu", "so ct", "don so", "ma don ban", "ma hd",
                 "order id", "order_id", "ma giao dich ban", "so bill", "ma bill", "ma don hang ban", "ma hoa don", "order id", "ma giao dich", "ma phieu ban",
                 "stt don", "so thu tu don", "stt so ban", "stt"],
    "order_date": ["ngay ban", "ngay dat hang", "ngay dat", "ngay hd", "ngay hoa don", "ngay giao dich", "ngay thang",
                   "ngay tao don", "ngay xuat", "ngay chung tu", "ngay", "ngay lap", "ngay ban hang",
                   "thoi gian", "thoi gian tao", "thoi gian lap", "thoi gian hd", "thoi gian ban", "ngay tao", "ngay ct", "created at", "order date", "ngay gio lap"],
    "order_ts": ["thoi diem dat don", "gio tao don", "gio dat don", "gio dat", "gio ban", "gio giao dich", "gio", "thoi gian lap",
                 "thoi gian", "thoi gian tao", "gio lap", "created at"],
    "status": ["trang thai don hang", "trang thai don", "tinh trang don", "trang thai", "status", "ket qua", "tinh trang"],
    "item_name": ["ten hang hoa", "ten san pham", "ten mat hang", "ten hang", "ten mon", "hang hoa", "san pham", "mat hang",
                  "noi dung", "product", "ten thuoc", "ten sp", "ten goi", "chi tiet hang", "hang ban", "ten", "lam gi", "dich vu", "ten dich vu",
                  "hang", "may thu", "may"],
    "item_code": ["ma hang ban", "ma hang hoa", "ma san pham", "ma hang", "ma sp", "ma hh", "ma thuoc", "barcode", "sku"],
    "qty": ["so luong san pham", "so luong ban", "so luong", "so_luong", "sl", "s l", "s.l", "slg", "sl ban"],
    "qty_base": ["so luong quy doi", "quy ra dv le", "so luong da doi ra don vi co ban", "sl dv co ban", "sl quy doi", "slquydoi",
                 "sl (dv co ban)", "sl co ban", "sl le", "so luong le", "sl quy doi"],
    "unit": ["don vi tinh", "dv tinh", "dvt", "don vi", "unit", "dv", "d vi", "dv"],
    "unit_price": ["don gia", "gia ban", "gia 1 dv", "gia 1 don vi", "gia le", "gia san pham", "gia san pham", "gia don vi", "gia niem yet", "don gia ban"],
    "line_amount": ["thanh tien sau giam", "thanh tien", "tri gia", "trigia", "tien ban", "tien hang dong", "tien dong", "tt dong", "tong tien"],
    "line_discount": ["giam gia dong", "giam gia", "giam (d)", "tien giam dong", "khuyen mai", "chiet khau dong"],
    "line_cost": ["gia von luc ban", "giavonlucban", "gia von dong"],
    "customer_name": ["ten khach hang", "ten khach", "khach hang (ten)", "khach hang", "khach", "doi tac", "ten kh", "customer"],
    "customer_id": ["ma khach hang", "ma khach mua", "ma khach", "ma kh", "ma khach le si", "ma doi tac"],
    "customer_group": ["nhom khach"],
    "payment_method": ["hinh thuc thanh toan", "pttt", "phuong thuc thanh toan", "hinh thuc tt", "phuong thuc tt", "pt thanh toan"],
    "order_total": ["tong tien don", "tong thanh toan", "tong bill", "phai thu", "khach can tra", "khach tra", "tong sau giam gia",
                    "tong don", "tong tien", "tong cong", "tong gia tri", "tong gia tri don"],
    "order_goods_total": ["tien hang truoc giam", "tong tien hang", "tien hang cua don"],
    "order_discount": ["giam gia cua don", "tien giam", "giam gia don", "chiet khau"],
    "shipping": ["phi ship", "phi giao hang", "phi van chuyen"],
    "paid": ["da thanh toan", "da tra", "thanh toan"],
    "debt": ["con no", "cong no", "du no", "chua tra", "con phai thu", "con thieu"],
    "staff": ["ma nhan vien ban", "ma nv ban", "ma nv", "nhan vien", "tho"],
    "channel": ["kenh ban", "nguon", "kenh"],
    "note": ["ghi chu", "ghi chu don", "luu y", "note"],
    "line_no": ["so thu tu dong", "tt dong", "dong"],
    # ---- danh mục
    "item_group": ["nhom hang hoa", "nhom hang", "nhom san pham", "nhom mon", "loai hang", "nhom", "danh muc"],
    "base_unit": ["don vi co ban", "don vi goc", "don vi nho nhat", "don vi co so"],
    "unit_cost": ["gia von", "gia von dvcb", "gia nhap don vi co ban", "gia von hang"],
    "list_price": ["gia ban hien tai", "gia ban le"],
    "is_rx": ["thuoc ke don", "ke don", "bantheodon"],
    "active_ingredient": ["hoat chat"],
    # ---- nhập hàng
    "pur_id": ["ma phieu nhap", "so phieu nhap", "so phieu"],
    "pur_date": ["ngay nhap", "ngay phieu", "ngay nhap hang"],
    "pur_qty": ["so luong nhap", "sl nhap"],
    "pur_unit": ["don vi nhap", "dvt nhap", "dv nhap"],
    "pur_price": ["gia nhap mot don vi", "gia nhap", "don gia nhap"],
    "pur_amount": ["tien nhap cua ca dong", "tien nhap", "thanh tien nhap"],
    "pur_total": ["tong tien phieu nhap", "tong tien phieu", "can tra ncc"],
    "supplier": ["nha cung cap", "ncc"],
    "lot": ["so lo", "ma lo"],
    "expiry": ["han su dung", "han dung", "hsd"],
    # ---- thanh toán / công nợ
    "pay_amount": ["so tien thu", "so tien", "tien thu", "gia tri", "tien"],
    "pay_ts": ["thoi diem thu", "ngay tt", "ngay thanh toan", "ngay tra"],
    "pay_order": ["ma giao dich", "ma don thanh toan"],
    # ---- khác
    "price_date": ["ngay ap dung", "ngay bat dau ap dung gia", "ngay ap dung gia"],
    "price_new": ["gia moi", "gia ban ap dung tu ngay do", "gia ban le"],
    "price_old": ["gia cu", "gia truoc lan doi"],
    "unit_factor": ["he so", "ti le quy doi", "ty le quy doi"],
    "unit_big": ["don vi quy doi", "don vi lon", "dv nhap"],
    "stock_qty": ["ton cuoi", "ton kho", "ton thuc", "ton"],
    "exp_amount": ["tien chi", "so tien chi", "chi phi"],
    "exp_date": ["ngay mua", "ngay chi"],
    "exp_cat": ["nhom chi phi", "loai chi phi", "nhom"],
    "delivery_date": ["ngay giao hang", "ngay giao"],
    "delivery_trip": ["lan giao", "dot giao"],
    "delivery_qty": ["so luong giao"],
}

_FIELD_ORDER = list(LEXICON)

MONEY_FIELDS = {"unit_price", "line_amount", "line_discount", "line_cost", "order_total", "order_goods_total", "order_discount",
                "shipping", "paid", "debt", "pur_price", "pur_amount", "pur_total", "pay_amount", "price_new", "price_old",
                "exp_amount", "unit_cost", "list_price"}
DATE_FIELDS = {"order_date", "order_ts", "pur_date", "pay_ts", "price_date", "exp_date", "delivery_date", "expiry"}
NUM_FIELDS = MONEY_FIELDS | {"qty", "qty_base", "pur_qty", "unit_factor", "stock_qty", "delivery_qty", "line_no", "delivery_trip"}


def _match_score(text: str, pats: list[str], is_doc: bool) -> float:
    best = 0.0
    for p in pats:
        if is_doc:
            ok = text == p or text.startswith(p + " ") or text.startswith(p + "(")
            base = 3.0
        else:
            ok = text == p or text.startswith(p + " ") or text.endswith(" " + p) or (len(p) >= 6 and p in text)
            base = 2.0 if text == p else 1.2
        if ok:
            best = max(best, base + 0.01 * len(p))
    return best


def _value_ok(series: pd.Series, field_: str, n: int = 300) -> float:
    """Tỉ lệ giá trị đọc được đúng kiểu mong đợi của trường (0..1)."""
    s = series.dropna().astype(object)
    if s.empty:
        return 0.0
    s = s.head(n)
    if field_ in DATE_FIELDS:
        return float(sum(pd.notna(parse_datetime(v, 2000)) for v in s) / len(s))
    if field_ in NUM_FIELDS:
        from ..ingest.clean import parse_quantity
        if field_ in ("qty", "qty_base", "pur_qty", "delivery_qty"):
            return float(sum(pd.notna(parse_quantity(v)[0]) for v in s) / len(s))
        return float(sum(pd.notna(parse_number(v)) for v in s) / len(s))
    return 1.0


@dataclass
class TableTags:
    table: str
    fields: dict[str, str] = field(default_factory=dict)      # trường chuẩn -> tên cột nguồn
    scores: dict[str, float] = field(default_factory=dict)
    role: str = "other"
    role_conf: float = 0.0


def tag_table(t: RawTable, readme: ReadmeInfo, df: Optional[pd.DataFrame] = None) -> TableTags:
    df = t.df if df is None else df
    cols = [c for c in df.columns if not c.startswith("__")]
    cand: dict[str, list[tuple[float, str]]] = {}
    for c in cols:
        doc = readme.doc_for(t.name, c)
        fdoc, fhdr = (fold(doc) if doc else ""), fold(split_header(c))
        # mô tả "cột trống, không có dữ liệu" -> bỏ qua cột
        if fdoc.startswith("cot trong"):
            continue
        # Không gán item_name/item_code cho cột cửa hàng / kho hàng (ví dụ: IDCuaHang)
        store_match = any(x in fhdr for x in ("cua hang", "kho hang", "nha hang"))
        # mỗi cột chỉ nhận 1 trường: trường có điểm cao nhất (pattern dài hơn thắng)
        best_f, best_s = None, 0.0
        for f_, pats in LEXICON.items():
            if store_match and f_ in ("item_name", "item_code"):
                continue
            s = 0.0
            if fdoc:
                s = max(s, _match_score(fdoc, pats, True))
            s = max(s, _match_score(fhdr, pats, False))
            if s > best_s:
                best_f, best_s = f_, s
        if best_f and best_s > 0:
            vok = _value_ok(df[c], best_f)
            if vok < 0.6:
                continue
            cand.setdefault(best_f, []).append((best_s * (0.5 + 0.5 * vok), c))
    tags = TableTags(t.name)
    for f_, lst in cand.items():
        lst.sort(key=lambda x: -x[0])
        tags.fields[f_] = lst[0][1]
        tags.scores[f_] = lst[0][0]
    tags.role, tags.role_conf = infer_role(tags.fields)
    return tags


def infer_role(f: dict[str, str]) -> tuple[str, float]:
    has = set(f)
    item = bool(has & {"item_name", "item_code"})
    if item and "qty" in has and has & {"line_amount", "unit_price"} and not has & {"pur_qty", "pur_price"}:
        return "sales_lines", 0.9 if "order_id" in has else 0.7
    # Nhật ký dịch vụ / doanh thu không có cột số lượng (mỗi dòng là 1 dịch vụ / khoản thu)
    if (has & {"order_date", "order_ts"} and "line_amount" in has and not has & {"pur_qty", "pur_price"}
            and not has & {"pay_amount", "exp_amount"} and "order_total" not in has):
        return "sales_lines", 0.75
    if "pay_amount" in has and ("pay_order" in has or "order_id" in has) and has & {"pay_ts", "payment_method"}:
        return "payments", 0.8
    # Bảng đơn hàng: có order_id, có ngày/giờ, không có số lượng dòng, và có thuộc tính cấp đơn
    order_attrs = {"order_total", "order_goods_total", "order_discount", "status", "payment_method",
                   "customer_id", "customer_name", "customer_group", "paid", "debt", "shipping", "staff", "channel", "note"}
    if "order_id" in has and has & {"order_date", "order_ts"} and "qty" not in has and (has & order_attrs or not item):
        return "orders", 0.8
    if has & {"pur_qty", "pur_price", "pur_amount"} and has & {"pur_date", "pur_id"}:
        return "purchases", 0.8
    if has & {"price_new"} and "price_date" in has and item:
        return "price_history", 0.8
    if has & {"unit_factor", "unit_big"} and item:
        return "units", 0.7
    if "exp_amount" in has:
        return "expenses", 0.7
    if "delivery_date" in has:
        return "deliveries", 0.7
    if item and has & {"item_group", "base_unit", "unit_cost", "list_price", "is_rx"} and "qty" not in has and "order_id" not in has:
        return "items", 0.8
    if has & {"customer_id", "customer_name"} and has & {"customer_group"} and "order_id" not in has:
        return "customers", 0.7
    if "stock_qty" in has and item:
        return "inventory", 0.7
    return "other", 0.0
