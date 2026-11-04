"""QueryPlan (đầu ra của NLU) và bộ thực thi tất định theo rulebook.

Quy trình: câu hỏi --NLU--> QueryPlan(JSON) --executor--> Answer.
Mỗi intent là 1 hàm đăng ký bằng @intent("tên"). Thêm intent mới = thêm 1 hàm; intent chưa có -> NotImplementedIntent
và pipeline tự rơi sang code-gen (qa/codegen.py).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Callable, Optional

import pandas as pd

from ..answer import Answer
from ..text import fold
from ..timeparse import Period, previous_period, resolve, same_period_last_year
from .core import VALID, Ctx, avg_order_value, covered, in_period, order_count, pct_change, revenue, valid_lines


class NotImplementedIntent(Exception):
    pass


@dataclass
class QueryPlan:
    intent: str
    time: Optional[dict] = None             # TimeSpec chính (xem timeparse.py)
    compare: Optional[str] = None           # None | "prev" | "same_period_last_year" | TimeSpec riêng ở compare_time
    compare_time: Optional[dict] = None
    k: Optional[int] = None                 # top-k
    by: Optional[str] = None                # "qty" | "revenue" | "profit" | "orders" ...
    entity: Optional[str] = None            # tên mặt hàng/khách/nhóm được nhắc trong câu hỏi
    filters: dict = field(default_factory=dict)   # {"channel": "...", "payment": "cash", "shift": "morning", ...}
    out_type: Optional[str] = None          # gợi ý type đáp án (number|percent|string|list|table|date|boolean)
    months: Optional[list] = None           # cho câu "tăng liên tục", "mỗi tháng"
    confidence: float = 1.0
    notes: str = ""

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, {}, [])}

    @staticmethod
    def from_json(d: dict) -> "QueryPlan":
        allowed = {f for f in QueryPlan.__dataclass_fields__}
        return QueryPlan(**{k: v for k, v in d.items() if k in allowed})


INTENTS: dict[str, Callable[[Ctx, QueryPlan], Answer]] = {}


def intent(name: str):
    def deco(fn):
        INTENTS[name] = fn
        return fn
    return deco


# ----------------------------------------------------------------------------- helpers
def display_names(ctx: Ctx) -> dict:
    """item_key -> tên hiển thị (cách viết phổ biến nhất trong dữ liệu)."""
    L = ctx.canon.lines
    if "item_name" not in L.columns:
        return {}
    c = L.dropna(subset=["item_key", "item_name"]).groupby(["item_key", "item_name"]).size().reset_index(name="n")
    c = c.sort_values(["item_key", "n"], ascending=[True, False]).drop_duplicates("item_key")
    return dict(zip(c["item_key"], c["item_name"]))


def resolve_item(ctx: Ctx, text: str) -> Optional[str]:
    """Tìm item_key có tên DÀI NHẤT xuất hiện trong `text` (so khớp sau fold). None nếu không có."""
    ft = " " + fold(text) + " "
    names = display_names(ctx)
    best, blen = None, 0
    for key, nm in names.items():
        f = fold(nm)
        if f and (" " + f + " ") in ft and len(f) > blen:
            best, blen = key, len(f)
    return best


def _period(ctx: Ctx, spec: Optional[dict]) -> Period:
    if not spec:
        raise ValueError("plan thiếu time")
    return resolve(spec, ctx.as_of, ctx.cal)


CAP_DESCRIPTIONS = {
    "has_sales": "không có dữ liệu bán hàng",
    "has_order_id": "không có mã đơn hàng",
    "has_status_col": "không có thông tin trạng thái đơn hàng",
    "has_customer": "không có thông tin khách hàng",
    "has_item_cost": "không có thông tin giá vốn",
    "has_payment_method": "không có thông tin phương thức thanh toán",
    "has_purchases": "không có dữ liệu nhập hàng",
    "has_payments": "không có dữ liệu thanh toán và công nợ",
    "has_expenses": "không có dữ liệu chi phí",
    "has_inventory": "không có dữ liệu tồn kho",
    "has_staff": "không có thông tin nhân viên",
    "has_hour": "không có thông tin giờ bán hàng",
}


def _gate(ctx: Ctx, p: Period, need: tuple[str, ...] = ()) -> Optional[Answer]:
    """Rulebook §7: thiếu loại thông tin hoặc kỳ nằm HOÀN TOÀN ngoài dữ liệu => unanswerable (không phải 0)."""
    caps = ctx.canon.caps
    if caps.get("ingest_uncertain", False):
        return Answer.abstain("chưa xác định được khoảng thời gian dữ liệu")
    for n in need:
        if not caps.get(n, False):
            desc = CAP_DESCRIPTIONS.get(n, f"không có thông tin {n}")
            return Answer.unanswerable(f"dữ liệu {desc}")
    cov = covered(ctx, p)
    if cov == "unknown":
        return Answer.abstain("chưa xác định được khoảng thời gian dữ liệu")
    if cov == "none":
        return Answer.unanswerable(f"kỳ {p.start}..{p.end} nằm ngoài dữ liệu ({ctx.canon.data_start}..{ctx.canon.data_end})")
    return None


def _qty_col(L: pd.DataFrame) -> str:
    return "qty_base" if "qty_base" in L.columns and L["qty_base"].notna().any() else "qty"


# ----------------------------------------------------------------------------- intents
@intent("revenue")
def _revenue(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    if pl.entity:
        key = resolve_item(ctx, pl.entity)
        if key is None:
            raise NotImplementedIntent("entity not resolved")
        v = valid_lines(ctx, p)
        return Answer.number(float(v[v["item_key"] == key]["line_amount"].sum()))
    return Answer.number(revenue(ctx, p))


@intent("total_qty")
def _total_qty(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    v = valid_lines(ctx, p, include_fee=False)
    if pl.entity:
        key = resolve_item(ctx, pl.entity)
        if key is not None:
            v = v[v["item_key"] == key]
    if pl.filters and pl.filters.get("unit") and "unit" in v.columns:
        u_target = fold(pl.filters["unit"])
        v = v[v["unit"].astype(str).map(fold).str.contains(u_target, na=False)]
    if v.empty:
        return Answer.abstain("không có dòng hàng phù hợp trong kỳ")
    qty_c = _qty_col(v)
    return Answer.number(float(v[qty_c].sum()), money=False)


@intent("avg_price")
def _avg_price(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    v = valid_lines(ctx, p, include_fee=False)
    if pl.entity:
        key = resolve_item(ctx, pl.entity)
        if key is not None:
            v = v[v["item_key"] == key]
    qty_c = _qty_col(v)
    tot_qty = float(v[qty_c].sum())
    tot_rev = float(v["line_amount"].sum())
    if not tot_qty or tot_qty <= 0:
        return Answer.abstain("không có số lượng bán để tính giá trung bình")
    return Answer.number(tot_rev / tot_qty, money=True)


@intent("item_qty")
def _item_qty(ctx: Ctx, pl: QueryPlan) -> Answer:
    """§3: số lượng quy về đơn vị cơ bản của mặt hàng (đơn tính vào doanh thu)."""
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    key = resolve_item(ctx, pl.entity or "")
    if key is None:
        raise NotImplementedIntent("entity not resolved")
    v = valid_lines(ctx, p, include_fee=False)
    v = v[v["item_key"] == key]
    return Answer.number(float(v[_qty_col(v)].sum()), money=False)


@intent("order_count")
def _order_count(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p, ("has_order_id",))
    return g or Answer.number(order_count(ctx, p), money=False)


@intent("avg_order_value")
def _aov(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p, ("has_order_id",))
    if g:
        return g
    v = avg_order_value(ctx, p)
    return Answer.abstain("no orders") if v != v else Answer.number(v)   # tiền trung bình -> về đồng (§9)


def _compare_period(ctx: Ctx, pl: QueryPlan, p: Period) -> Period:
    if pl.compare_time:
        return _period(ctx, pl.compare_time)
    if pl.compare == "same_period_last_year":
        return same_period_last_year(p, ctx.cal)
    return previous_period(p, ctx.cal)


@intent("revenue_change_pct")
def _rev_change(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    q = _compare_period(ctx, pl, p)
    for per in (p, q):
        g = _gate(ctx, per)
        if g:
            return g
    old = revenue(ctx, q)
    if not old:
        return Answer.abstain("kỳ so sánh không có doanh thu")
    return Answer.percent(pct_change(revenue(ctx, p), old))


@intent("order_count_change_pct")
def _cnt_change(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    q = _compare_period(ctx, pl, p)
    for per in (p, q):
        g = _gate(ctx, per, ("has_order_id",))
        if g:
            return g
    old = order_count(ctx, q)
    return Answer.percent(pct_change(order_count(ctx, p), old)) if old else Answer.abstain("kỳ so sánh không có đơn")


@intent("cancel_rate")
def _cancel_rate(ctx: Ctx, pl: QueryPlan) -> Answer:
    """§1: % đơn huỷ trong MỌI đơn đặt trong kỳ (mọi trạng thái)."""
    p = _period(ctx, pl.time)
    g = _gate(ctx, p, ("has_order_id", "has_status_col"))
    if g:
        return g
    L = ctx.canon.lines
    o = L[in_period(L["order_date"], p)].drop_duplicates("order_id")
    return Answer.percent((o["status"] == "cancelled").mean() * 100) if len(o) else Answer.abstain("không có đơn")


@intent("topk_items")
def _topk(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    v = valid_lines(ctx, p, include_fee=False)
    by = pl.by or "qty"
    if by == "revenue":
        s = v.groupby("item_key")["line_amount"].sum()
    elif by == "orders":
        s = v.groupby("item_key")["order_id"].nunique()
    elif by == "profit":
        if not ctx.canon.caps.get("has_item_cost") or "line_cost" not in v.columns:
            return Answer.unanswerable("dữ liệu không có giá vốn")
        s = (v["line_amount"] - v["qty"] * v["line_cost"]).groupby(v["item_key"]).sum()
    else:
        s = v.groupby("item_key")[_qty_col(v)].sum()
    # §9: bằng nhau thì theo mã tăng dần
    r = s.reset_index()
    r.columns = ["key", "val"]
    r = r.sort_values(["val", "key"], ascending=[False, True]).reset_index(drop=True)
    k = pl.k or 1
    if len(r) > k and k >= 1 and r.loc[k - 1, "val"] == r.loc[k, "val"]:
        return Answer.abstain("tie at rank boundary")      # BTC loại các câu hoà ở biên; nếu gặp -> không chắc
    names = display_names(ctx)
    top = [names.get(x, x) for x in r["key"].head(k)]
    return Answer.string(top[0]) if (k == 1 and pl.out_type != "list") else Answer.list_(top)


@intent("best_day")
def _best_day(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    v = valid_lines(ctx, p)
    key = "line_amount" if (pl.by or "revenue") == "revenue" else "order_id"
    s = v.groupby("order_date")[key].sum() if key == "line_amount" else v.groupby("order_date")["order_id"].nunique()
    r = s.reset_index()
    r.columns = ["d", "val"]
    r = r.sort_values(["val", "d"], ascending=[False, True])
    if len(r) > 1 and r.iloc[0]["val"] == r.iloc[1]["val"]:
        return Answer.abstain("tie")
    return Answer.date_(r.iloc[0]["d"].date())


@intent("monthly_revenue_list")
def _monthly_list(ctx: Ctx, pl: QueryPlan) -> Answer:
    p = _period(ctx, pl.time)
    g = _gate(ctx, p)
    if g:
        return g
    out, cur = [], p.start.replace(day=1)
    while cur <= p.end:
        nxt = (cur.replace(day=28) + pd.Timedelta(days=4)).replace(day=1)
        mp = Period(cur, (nxt - pd.Timedelta(days=1)), "month")
        out.append(revenue(ctx, mp))
        cur = nxt
    return Answer.list_([round(x) for x in out])


@intent("revenue_monotonic_increase")
def _mono(ctx: Ctx, pl: QueryPlan) -> Answer:
    a = _monthly_list(ctx, pl)
    if a.type != "list":
        return a
    xs = a.value
    return Answer.boolean(all(xs[i] < xs[i + 1] for i in range(len(xs) - 1)))


def execute(ctx: Ctx, plan: QueryPlan) -> Answer:
    fn = INTENTS.get(plan.intent)
    if fn is None:
        raise NotImplementedIntent(plan.intent)
    ans = fn(ctx, plan)
    ans.meta["plan"] = plan.to_json()
    return ans
