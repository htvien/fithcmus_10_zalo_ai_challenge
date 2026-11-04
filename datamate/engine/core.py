"""Metric lõi theo rulebook §1–§3. Mọi hàm nhận `Ctx` + `Period` và trả số/Series thô; việc làm tròn/đóng gói
thành `Answer` do `engine/executor.py` làm. Bổ sung metric mới = thêm hàm + đăng ký vào `registry.py`."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

import pandas as pd

from ..schema.canon import Canon
from ..timeparse import Calendar, Period

VALID = ("completed", "delivering")     # §1: đơn tính vào doanh thu = không huỷ, không trả (đang giao vẫn tính)


@dataclass
class Ctx:
    canon: Canon
    as_of: date
    cal: Optional[Calendar] = None


def in_period(s: pd.Series, p: Period) -> pd.Series:
    return (s >= pd.Timestamp(p.start)) & (s <= pd.Timestamp(p.end))


def valid_lines(ctx: Ctx, p: Optional[Period] = None, include_fee: bool = True) -> pd.DataFrame:
    L = ctx.canon.lines
    m = L["status"].isin(VALID)
    if p is not None:
        m &= in_period(L["order_date"], p)
    if not include_fee:
        m &= ~L["is_fee"]
    return L[m].copy()


def revenue(ctx: Ctx, p: Period) -> float:
    return float(valid_lines(ctx, p)["line_amount"].sum())


def order_count(ctx: Ctx, p: Period) -> int:
    return int(valid_lines(ctx, p)["order_id"].nunique())


def avg_order_value(ctx: Ctx, p: Period) -> float:
    n = order_count(ctx, p)
    return revenue(ctx, p) / n if n else float("nan")


def pct_change(new: float, old: float) -> float:
    return (new - old) / old * 100.0 if old else float("nan")


def covered(ctx: Ctx, p: Period) -> str:
    """'none' | 'partial' | 'full' | 'unknown' — theo rulebook §7: kỳ nằm hoàn toàn ngoài khoảng dữ liệu => unanswerable."""
    s, e = ctx.canon.data_start, ctx.canon.data_end
    if s is None or e is None or ctx.canon.caps.get("ingest_uncertain", False):
        return "unknown"
    if p.end < s or p.start > e:
        return "none"
    return "full" if (p.start >= s and p.end <= e) else "partial"
