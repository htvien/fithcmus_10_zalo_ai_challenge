"""NLU bằng luật -> QueryPlan. Cố ý BẢO THỦ: câu nào có từ khoá ngoài phạm vi (kênh, ca, nhóm khách, hoạt chất, ...)
thì trả None để pipeline chuyển sang LLM/code-gen — vì sai là -1 còn bỏ là 0.
"""
from __future__ import annotations

import re
from typing import Optional

from ..engine.core import Ctx
from ..engine.executor import QueryPlan, resolve_item
from ..text import normalize_question
from ..timeparse import extract_time_specs

# Từ khoá cho thấy câu cần logic chưa có trong executor -> nhường LLM/code-gen
OUT_OF_SCOPE = re.compile(
    r"quay|zalo|online|tmdt|san |kenh|tien mat|chuyen khoan|\bcod\b|vi dien tu|ghi no|ca sang|ca chieu|\bca\b|khach|nhom|"
    r"hoat chat|ke don|nhan vien|\btho\b|nha cung cap|\bncc\b|nhap|ton |con lai|het han|gia von|\bgia\b|tang gia|"
    r"cong no|\bno\b|giao|ship|voucher|diem|bao hanh|\bsua\b|tet|cung ky|mon |size|gio cao diem|dong thoi|va |roi |"
    r"thang nao|quy nao|ngay nao.*(nhieu don|dong khach)|bao nhieu ngay|so ngay|ngay co|ngay dat|trung binh moi ngay|moi ngay"
)


def _k(n: str) -> int:
    m = (re.search(r"top (\d{1,2})\b", n) or re.search(r"(?<![\d/])(\d{1,2}) (?:mat hang|san pham|mon|best seller|hang)\b", n)
         or re.search(r"(?<![\d/])(\d{1,2}) (?:thuoc|sp)\b", n))
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 50 else 1


def plan_from_rules(question: str, ctx: Optional[Ctx] = None) -> Optional[QueryPlan]:
    n = normalize_question(question)
    specs = [f for f in extract_time_specs(question)]
    markers = [f["spec"]["kind"] for f in specs if f["spec"]["kind"] in ("same_period_last_year", "compare_prev")]
    times = [f["spec"] for f in specs if f["spec"]["kind"] not in ("same_period_last_year", "compare_prev", "asof")]
    if not times:
        return None

    entity = None
    if ctx is not None:
        from ..engine.executor import display_names
        key = resolve_item(ctx, question)
        if key is not None:
            entity = display_names(ctx).get(key)

    # ---- câu so sánh / xu hướng (có nhiều tháng) -> xử lý trước vì chứa nhiều spec
    months = [t for t in times if t["kind"] == "month"]
    if re.search(r"tang lien tuc|luon cao hon|lien tuc tang|tang deu", n) and len(months) >= 2:
        ms = sorted(months, key=lambda t: (t["year"] or 0, t["month"]))
        return QueryPlan("revenue_monotonic_increase",
                         time={"kind": "month_range", "from": ms[0], "to": ms[-1]}, out_type="boolean")
    if re.search(r"tang lien tuc|luon cao hon", n):
        for t in times:
            if t["kind"] in ("month_range", "months_ending"):
                return QueryPlan("revenue_monotonic_increase", time=t, out_type="boolean")
    if OUT_OF_SCOPE.search(n) and not re.search(r"cung ky", n):
        return None
    # ngưỡng số ("từ 170.000 đồng trở lên", "đạt 130k", ">= 55.000") -> cần logic lọc riêng: nhường code-gen
    if re.search(r"[><=≥≤]", question) or \
       re.search(r"(tu|tren|duoi|it nhat|nhieu hon|toi thieu|toi da|hon|ngang|dat)\s*\d[\d.,]*\s?(k|nghin|ngan|trieu|dong|d|don|lan|mon)?\b", n) or \
       re.search(r"\d[\d.,]*\s?(k|nghin|ngan|trieu|dong|d)\s*(tro len|tro xuong|do len)\b", n):
        return None
    t0 = times[0]
    # doanh thu BÌNH QUÂN / MỖI ĐƠN (kể cả gõ sai chính tả) -> avg_order_value, không phải revenue
    if re.search(r"(trung binh|binh qu\w*|\btb\b)|((moi|mot|1|tren moi|tren) don\b)", n) and re.search(r"don\b", n) \
            and re.search(r"tien|doanh thu|dthu|gia tri|mang ve|thu ve|ban", n) and not re.search(r"bao nhieu don|so don|may don", n):
        return QueryPlan("avg_order_value", time=t0, out_type="number")
    if t0["kind"] in ("months_ending", "month_range") and re.search(r"moi thang|tung thang|bao nhieu moi", n):
        return QueryPlan("monthly_revenue_list", time=t0, out_type="list")
    if len(times) > 1 and not (len(times) == 2 and re.search(r"so voi|voi", n)):
        return None

    pct = re.search(r"%|phan tram|ti le", n)
    if re.search(r"huy", n) and pct:
        return QueryPlan("cancel_rate", time=t0, out_type="percent")
    if re.search(r"so voi|tang hay giam|thay doi|tang giam|tang/giam|tang bao|giam bao|hon hay kem|hon kem|tang khong|giam khong", n) and pct and re.search(r"doanh thu|ban", n):
        pl = QueryPlan("revenue_change_pct", time=t0, out_type="percent")
        if "same_period_last_year" in markers:
            pl.compare = "same_period_last_year"
        elif len(times) == 2:
            if times[1]["kind"] not in ("month", "quarter", "year", "month_range", "last_month", "last_week", "tet"):
                return None
            pl.compare_time = times[1]
        else:
            pl.compare = "prev"
        return pl
    if re.search(r"ngay nao", n) and re.search(r"doanh thu|nhieu tien|ban duoc nhieu|cao nhat", n):
        return QueryPlan("best_day", time=t0, by="revenue", out_type="date")
    if re.search(r"hang nao|mat hang nao|san pham nao|ban chay|ban nhieu nhat|best seller|top \d+", n) and not pct:
        by = "profit" if re.search(r"loi nhat|lai nhat|loi gop", n) else ("revenue" if re.search(r"nhieu tien|doanh thu", n) else "qty")
        k = _k(n)
        return QueryPlan("topk_items", time=t0, k=k, by=by, out_type="string" if k == 1 else "list")
    if re.search(r"trung binh|binh quan", n) and re.search(r"don|bill|order", n):
        return QueryPlan("avg_order_value", time=t0, out_type="number")

    # Đếm số đơn (hỗ trợ viết tắt dh, đh, bnhiu dh, tong so dh,...)
    order_kw = (r"bao nhieu don|may don|so don|so luong don|bao nhieu hoa don|bao nhieu bill|"
                r"bnhiu don|bnhiu dh|tong so dh|may dh|bao nhieu dh|\bdh bnhiu\b|\bdon bnhiu\b|"
                r"bao nhieu order|co bnhiu don|co bao nhieu don|co bnhiu dh|co bao nhieu dh")
    if re.search(order_kw, n) and not re.search(r"huy|tra", n):
        return QueryPlan("order_count", time=t0, out_type="number")

    # Giá trung bình một sản phẩm/món
    if re.search(r"(?:trung binh|binh quan)\s*(?:1|mot)?\s*(?:may|san pham|mat hang|mon|cai|chiec|dien thoai|thuoc)?\s*(?:ban duoc)?\s*(?:bao nhieu|bnhiu|may)\s*(?:tien|dong)\b", n):
        return QueryPlan("avg_price", time=t0, entity=entity, out_type="number")

    # Số lượng theo mặt hàng cụ thể
    if entity and re.search(r"bao nhieu (?!tien|dong)\w+|so luong|may (cai|hop|lon|chai|goi|vien|ly|kg|bao|cay|vi)", n) \
            and not re.search(r"tien|doanh thu|thu ve|dong\b|kho|\bcon\b", n):
        return QueryPlan("item_qty", time=t0, entity=entity, out_type="number")

    # Số lượng theo đơn vị tính chung (vd mấy chai, mấy lon, mấy ly, bao nhiêu cái)
    m_unit = re.search(r"(?:tong|tong cong|ban duoc)?\s*(?:bao nhieu|may|bnhiu)\s+(chai|lon|ly|cai|hop|goi|vien|kg|chiec|to|thung|bao)\b", n)
    if m_unit and not re.search(r"tien|doanh thu|thu ve|dong\b|kho|\bcon\b", n):
        unit_val = m_unit.group(1)
        return QueryPlan("total_qty", time=t0, entity=entity, filters={"unit": unit_val}, out_type="number")

    if entity:
        return None   # có mặt hàng nhưng không rõ hỏi tiền hay số lượng -> nhường LLM

    if re.search(r"doanh thu|ban duoc bao nhieu tien|ban duoc tong|thu ve|tien ban|ban bao nhieu tien|tong cong ban|duoc may dong|duoc bnhiu dong|duoc bao nhieu dong", n) \
            and not re.search(r"(bao nhieu|may|bnhiu)\s+(cai|chiec|hop|lon|chai|goi|vien|ly|kg|bao|don|dh|bill|hoa don|ngay)", n) \
            and not re.search(r"\bso ngay\b|\bso don\b|\bmay ngay\b", n):
        return QueryPlan("revenue", time=t0, entity=entity, out_type="number")
    return None
