"""scripts/build_fewshot_library.py — Dựng thư viện fewshot.jsonl chuẩn mực cho tất cả 8 types trong train.
Bao gồm: number, percent, string, list, table, date, boolean, unanswerable.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_FILE = Path("artifacts/fewshot.jsonl")

FEWSHOT_EXAMPLES = [
    # -------------------------------------------------------------
    # 1. TABLE (Top khách nợ & số tiền nợ)
    # -------------------------------------------------------------
    {
        "type": "table",
        "question": "Cho bảng 3 khách còn nợ nhiều nhất tính đến hết ngày 28/07/2026, kèm số tiền còn nợ.",
        "business_id": "biz_train",
        "code": """p = dm.period("tính đến hết ngày 28/07/2026")
orders = dm.orders
if orders is None or "customer_name" not in orders.columns:
    ANSWER = dm.abstain("không có thông tin khách hàng để tính nợ")
else:
    o = orders[orders["order_date"] <= p.end] if "order_date" in orders.columns else orders
    if "debt" in o.columns:
        debt_s = o.groupby("customer_name")["debt"].sum()
    elif "paid" in o.columns and "revenue" in o.columns:
        debt_s = o.groupby("customer_name")["revenue"].sum() - o.groupby("customer_name")["paid"].sum()
    else:
        debt_s = None
    if debt_s is None or debt_s.empty:
        ANSWER = dm.abstain("không có thông tin nợ")
    else:
        top_custs = dm.rank(debt_s, k=3, exclude_walkin=True)
        rows = [[c, int(round(debt_s[c]))] for c in top_custs if c in debt_s and debt_s[c] > 0]
        ANSWER = dm.table(["khach_hang", "so_tien_no"], rows)"""
    },
    {
        "type": "table",
        "question": "Top 5 khách hàng có công nợ lớn nhất đến hết ngày 14/08/2026 và số nợ của từng người?",
        "business_id": "biz_train",
        "code": """p = dm.period("tính đến hết ngày 14/08/2026")
orders = dm.orders
if orders is None or "customer_name" not in orders.columns:
    ANSWER = dm.abstain("không có thông tin khách hàng để tính nợ")
else:
    o = orders[orders["order_date"] <= p.end] if "order_date" in orders.columns else orders
    debt_s = o.groupby("customer_name")["debt"].sum() if "debt" in o.columns else (o.groupby("customer_name")["revenue"].sum() - o.groupby("customer_name")["paid"].sum() if "paid" in o.columns else None)
    if debt_s is None:
        ANSWER = dm.abstain("không có thông tin nợ")
    else:
        top_custs = dm.rank(debt_s, k=5, exclude_walkin=True)
        rows = [[c, int(round(debt_s[c]))] for c in top_custs if c in debt_s and debt_s[c] > 0]
        ANSWER = dm.table(["khach_hang", "so_tien_no"], rows)"""
    },

    # -------------------------------------------------------------
    # 2. UNANSWERABLE (Thuộc tính chủ quan / thiếu dữ liệu / ngoài kỳ)
    # -------------------------------------------------------------
    {
        "type": "unanswerable",
        "question": "Mặt hàng có chất lượng tốt nhất tháng 10/2025 là gì?",
        "business_id": "biz_train",
        "code": """# Thuộc tính 'chất lượng tốt nhất' là cảm tính chủ quan, không có trong dữ liệu bán hàng
ANSWER = dm.unanswerable("dữ liệu không có thông tin đánh giá chất lượng mặt hàng")"""
    },
    {
        "type": "unanswerable",
        "question": "Trong tháng 9/2025, ai là thợ chăm chỉ nhất?",
        "business_id": "biz_train",
        "code": """# Thuộc tính 'chăm chỉ nhất' là chủ quan, không thể đo lường trong sổ bán hàng
ANSWER = dm.unanswerable("dữ liệu không có thông tin đo lường mức độ chăm chỉ của thợ")"""
    },
    {
        "type": "unanswerable",
        "question": "Xem giúp mình tháng 11/2025, nhà cung cấp uy tín của cửa hàng là ai?",
        "business_id": "biz_train",
        "code": """# Uy tín là thuộc tính chủ quan không đo lường được trong dữ liệu giao dịch
ANSWER = dm.unanswerable("dữ liệu không có thông tin đánh giá độ uy tín nhà cung cấp")"""
    },
    {
        "type": "unanswerable",
        "question": "Tháng 2/2025 doanh thu của cửa hàng là bao nhiêu?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 2/2025")
cov = dm.covered(p)
if cov == "none":
    ANSWER = dm.unanswerable(f"kỳ {p.start}..{p.end} nằm ngoài dữ liệu ({dm.data_start}..{dm.data_end})")
else:
    v = dm.valid(p)
    ANSWER = dm.number(v["line_amount"].sum())"""
    },

    # -------------------------------------------------------------
    # 3. STRING (Mặt hàng / Khách hàng / Nhân viên bán giỏi nhất)
    # -------------------------------------------------------------
    {
        "type": "string",
        "question": "Mặt hàng nào bán chạy nhất về số lượng trong tháng 5/2025?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 5/2025")
v = dm.valid(p, include_fee=False)
qty_c = "qty_base" if "qty_base" in v.columns and v["qty_base"].notna().any() else "qty"
qty_by_item = v.groupby("item_name")[qty_c].sum()
top = dm.rank(qty_by_item, k=1)
ANSWER = dm.string(top[0]) if top else dm.abstain("không có mặt hàng")"""
    },
    {
        "type": "string",
        "question": "Th3/2025 khách nào mua nhiều đơn nhất ha?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 3/2025")
v = dm.valid(p)
# Loại bỏ khách lẻ / vãng lai khi xếp hạng khách hàng
orders_by_cust = v.groupby("customer_name")["order_id"].nunique()
top = dm.rank(orders_by_cust, k=1, exclude_walkin=True)
ANSWER = dm.string(top[0]) if top else dm.abstain("không có khách")"""
    },
    {
        "type": "string",
        "question": "Nhân viên bán giỏi nhất tháng 12/2025 là ai?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 12/2025")
v = dm.valid(p)
if "staff" not in v.columns or v["staff"].isna().all():
    ANSWER = dm.unanswerable("không có thông tin nhân viên")
else:
    rev_by_staff = v.groupby("staff")["line_amount"].sum()
    top = dm.rank(rev_by_staff, k=1)
    ANSWER = dm.string(top[0]) if top else dm.abstain("không có nhân viên")"""
    },

    # -------------------------------------------------------------
    # 4. LIST (Top-K mặt hàng / Khách hàng / Bảng thợ)
    # -------------------------------------------------------------
    {
        "type": "list",
        "question": "Top 5 khách hàng mua nhiều tiền nhất tuần rồi là ai?",
        "business_id": "biz_train",
        "code": """p = dm.period("tuần rồi")
v = dm.valid(p)
rev_by_cust = v.groupby("customer_name")["line_amount"].sum()
# dm.rank tự động loại bỏ khách lẻ ("kl", "khách lẻ", "lẻ")
top5 = dm.rank(rev_by_cust, k=5, exclude_walkin=True)
ANSWER = dm.list(top5) if top5 else dm.abstain("không có khách")"""
    },
    {
        "type": "list",
        "question": "Top 3 mặt hàng có doanh thu cao nhất tháng 6/2025 là gì?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 6/2025")
v = dm.valid(p, include_fee=False)
rev_by_item = v.groupby("item_name")["line_amount"].sum()
top3 = dm.rank(rev_by_item, k=3)
ANSWER = dm.list(top3) if top3 else dm.abstain("không có mặt hàng")"""
    },
    {
        "type": "list",
        "question": "Bảng hoa hồng thợ th7/2026, ai nhiều tiền thì xếp lên trên nghe.",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 7/2026")
v = dm.valid(p)
if "staff" not in v.columns:
    ANSWER = dm.unanswerable("không có thông tin thợ")
else:
    # Nhân viên đã được gộp chuẩn hoá danh xưng
    rev_by_staff = v.groupby("staff")["line_amount"].sum()
    top_staff = dm.rank(rev_by_staff, k=len(rev_by_staff))
    ANSWER = dm.list(top_staff) if top_staff else dm.abstain("không có thợ")"""
    },

    # -------------------------------------------------------------
    # 5. NUMBER (Doanh thu, Đơn hàng, Số lượng, Giá bình quân)
    # -------------------------------------------------------------
    {
        "type": "number",
        "question": "Doanh thu tháng 7/2025 của cửa hàng là bao nhiêu?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 7/2025")
v = dm.valid(p)
ANSWER = dm.number(v["line_amount"].sum())"""
    },
    {
        "type": "number",
        "question": "Đầu năm đến hôm nay tổng số đơn hàng là bao nhiêu?",
        "business_id": "biz_train",
        "code": """p = dm.period("từ đầu năm tới nay")
v = dm.valid(p)
ANSWER = dm.number(v["order_id"].nunique())"""
    },
    {
        "type": "number",
        "question": "Tháng 5/2025 trung bình mỗi đơn là bao nhiêu tiền hàng?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 5/2025")
v = dm.valid(p)
orders = v["order_id"].nunique()
if orders == 0:
    ANSWER = dm.abstain("không có đơn")
else:
    # Mọi số tiền bình quân đều làm tròn thành số nguyên đồng
    ANSWER = dm.number(v["line_amount"].sum() / orders)"""
    },

    # -------------------------------------------------------------
    # 6. PERCENT (Tăng trưởng, Huỷ đơn, Tỉ trọng)
    # -------------------------------------------------------------
    {
        "type": "percent",
        "question": "Doanh thu tháng 8/2025 so với tháng 7/2025 tăng hay giảm bao nhiêu %?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 8/2025")
q = dm.prev(p)
r_p = dm.valid(p)["line_amount"].sum()
r_q = dm.valid(q)["line_amount"].sum()
if r_q == 0:
    ANSWER = dm.abstain("kỳ trước không có doanh thu")
else:
    pct = (r_p - r_q) / r_q * 100
    ANSWER = dm.percent(pct)"""
    },
    {
        "type": "percent",
        "question": "Tỉ lệ huỷ đơn trong tháng 4 năm 2026 là bao nhiêu %?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 4/2026")
if not dm.caps.get("has_status_col"):
    ANSWER = dm.unanswerable("dữ liệu không có thông tin trạng thái đơn hàng")
else:
    L = dm.lines
    in_p = L[(L["order_date"] >= pd.Timestamp(p.start)) & (L["order_date"] <= pd.Timestamp(p.end))].drop_duplicates("order_id")
    if in_p.empty:
        ANSWER = dm.abstain("không có đơn trong kỳ")
    else:
        cancel_cnt = (in_p["status"] == "cancelled").sum()
        if cancel_cnt == 0:
            ANSWER = dm.abstain("không chắc chắn về đơn huỷ")
        else:
            ANSWER = dm.percent(cancel_cnt / len(in_p) * 100)"""
    },
    {
        "type": "percent",
        "question": "Tháng 6/2025, doanh thu từ nhóm nước giải khát chiếm bao nhiêu phần trăm tổng doanh thu?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 6/2025")
v = dm.valid(p)
tot = v["line_amount"].sum()
if tot == 0:
    ANSWER = dm.abstain("không có doanh thu")
else:
    # Lọc nhóm theo cột nhóm hàng (category/group), không substring trên tên sản phẩm
    grp_c = next((c for c in v.columns if any(k in dm.fold(c) for k in ["nhom", "danh muc", "loai"])), None)
    if not grp_c:
        ANSWER = dm.abstain("không tìm thấy cột nhóm hàng")
    else:
        grp_v = v[v[grp_c].astype(str).map(dm.fold).str.contains("nuoc giai khat", na=False)]
        grp_tot = grp_v["line_amount"].sum()
        if grp_tot == 0:
            ANSWER = dm.abstain("không tìm thấy nhóm")
        else:
            ANSWER = dm.percent(grp_tot / tot * 100)"""
    },

    # -------------------------------------------------------------
    # 7. DATE (Ngày cao nhất)
    # -------------------------------------------------------------
    {
        "type": "date",
        "question": "Trong tháng 5/2025, ngày nào có doanh thu cao nhất?",
        "business_id": "biz_train",
        "code": """p = dm.period("tháng 5/2025")
v = dm.valid(p)
if v.empty:
    ANSWER = dm.abstain("không có giao dịch")
else:
    rev_by_day = v.groupby("order_date")["line_amount"].sum()
    top_day = dm.rank(rev_by_day, k=1)
    ANSWER = dm.date(top_day[0]) if top_day else dm.abstain("không có ngày")"""
    },

    # -------------------------------------------------------------
    # 8. BOOLEAN (Tăng liên tục / đúng sai)
    # -------------------------------------------------------------
    {
        "type": "boolean",
        "question": "Doanh thu tháng 1, 2, 3 năm 2026 có tăng liên tục không?",
        "business_id": "biz_train",
        "code": """p1 = dm.period("tháng 1/2026")
p2 = dm.period("tháng 2/2026")
p3 = dm.period("tháng 3/2026")
r1 = dm.valid(p1)["line_amount"].sum()
r2 = dm.valid(p2)["line_amount"].sum()
r3 = dm.valid(p3)["line_amount"].sum()
ANSWER = dm.boolean(r1 < r2 < r3)"""
    }
]


def build():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for ex in FEWSHOT_EXAMPLES:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Đã tạo {len(FEWSHOT_EXAMPLES)} ví dụ few-shot chuẩn cho 8 types -> {OUT_FILE}")


if __name__ == "__main__":
    build()

