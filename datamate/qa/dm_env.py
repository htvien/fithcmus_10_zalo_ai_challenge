"""Môi trường `dm` mà code do LLM sinh ra được dùng (an toàn, giàu helper, đúng rulebook).

Mục tiêu thiết kế: LLM chỉ phải viết 5–25 dòng pandas NGẮN trên các primitive đã đúng rulebook
(đơn hợp lệ, kỳ thời gian, đơn vị cơ bản...), thay vì tự dựng lại toàn bộ logic => ít lỗi hơn, ít token hơn.
"""
from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..answer import Answer
from ..engine.core import Ctx, covered, in_period, order_count, revenue, valid_lines
from ..engine.executor import display_names, resolve_item
from ..ingest.clean import money_to_int, round2
from ..text import fold, norm_answer
from ..timeparse import Period, extract_time_specs, previous_period, resolve, same_period_last_year

DM_API_DOC = """\
Biến có sẵn: `dm` (đối tượng), `pd`, `np`. Bạn PHẢI kết thúc bằng gán `ANSWER = dm.<hàm trả lời>(...)`.
THỜI GIAN
  dm.today                      -> date của "hôm nay" (as_of_date)
  dm.period("tháng 5/2025")     -> Period(start,end) theo ĐÚNG rulebook (tuần, tháng này, Tết, quý, N ngày gần nhất...). Có .start .end (date)
  dm.periods(question)          -> list Period đã giải sẵn theo thứ tự xuất hiện trong câu hỏi
  dm.prev(p) / dm.same_last_year(p) -> kỳ trước / cùng kỳ năm ngoái của Period p
  dm.covered(p)                 -> 'none'|'partial'|'full' (kỳ so với khoảng ngày có dữ liệu; 'none' => unanswerable)
  dm.data_start, dm.data_end    -> khoảng ngày có dữ liệu bán hàng
BẢNG CHUẨN (có thể None nếu không dựng được -> dùng dm.tables)
  dm.lines   -> mỗi dòng hàng: order_id, order_date(Timestamp), order_ts, item_key, item_name, qty, qty_base, unit, unit_price,
                line_amount, line_cost, customer_key, customer_name, payment_method, status, is_fee, ... (xem thẻ schema)
                status ∈ {completed, cancelled, returned, delivering}
  dm.orders  -> mỗi đơn một dòng (nếu có)
  dm.valid(p=None, include_fee=False) -> dm.lines đã lọc: đơn KHÔNG huỷ & KHÔNG trả hàng, trong kỳ p, bỏ dòng phí (is_fee)
  dm.revenue(p) / dm.n_orders(p)      -> doanh thu / số đơn hợp lệ trong kỳ (§1)
  dm.tables  -> dict tên-bảng -> DataFrame thô (mọi cột là chuỗi/object; dùng dm.num(series), dm.dt(series) để ép kiểu)
  dm.caps    -> dict năng lực dữ liệu (has_item_cost, has_customer, ...). Thiếu thông tin => dm.unanswerable(...)
TÌM TÊN
  dm.find_item(text)   -> (item_key, tên hiển thị) hoặc (None, None); khớp mờ không dấu
  dm.item_name(key)    -> tên hiển thị
  dm.fold(s)           -> bỏ dấu + lower;  dm.num(series) -> số;  dm.dt(series) -> datetime
TRẢ LỜI (chọn đúng type theo câu hỏi; chỉ GIÁ TRỊ, không đơn vị)
  dm.number(v, money=True)  tiền/đếm -> làm tròn đồng; money=False cho số lẻ (2 chữ số)
  dm.percent(v)             phần trăm, ví dụ 12.4
  dm.string(s)  dm.date(d)  ('YYYY-MM-DD' hoặc 'YYYY-MM' nếu hỏi theo tháng)  dm.boolean(b)
  dm.list([...])            có thứ tự; dm.table(columns, rows)  cột đầu = tên đối tượng
  dm.unanswerable("lý do")  khi dữ liệu HOÀN TOÀN KHÔNG CÓ loại thông tin cần thiết hoặc kỳ hoàn toàn ngoài khoảng dữ liệu
  dm.abstain("lý do")       khi không chắc chắn, không tìm thấy thực thể hoặc mẫu số = 0
Xếp hạng: giảm dần theo tiêu chí, bằng nhau thì theo mã tăng dần -> dm.rank(series, k) làm sẵn việc đó (tự loại bỏ khách lẻ/kl).
"""


class DM:
    def __init__(self, ctx: Ctx, question: str = ""):
        self._ctx = ctx
        cn = ctx.canon
        self.today: date = ctx.as_of
        self.lines: Optional[pd.DataFrame] = cn.lines.copy() if cn.lines is not None else None
        self.orders: Optional[pd.DataFrame] = cn.orders.copy() if cn.orders is not None else None
        self.tables: dict = {k: v.copy() for k, v in cn.logical.items()}
        self.caps: dict = cn.caps
        self.data_start, self.data_end = cn.data_start, cn.data_end
        self.question = question
        self.pd, self.np = pd, np

    # ------------------------------------------------------------------ thời gian
    def period(self, text: str) -> Period:
        specs = [f["spec"] for f in extract_time_specs(text)
                 if f["spec"]["kind"] not in ("same_period_last_year", "compare_prev", "asof")]
        if not specs:
            raise ValueError(f"không nhận ra biểu thức thời gian trong: {text!r}")
        return resolve(specs[0], self.today, self._ctx.cal)

    def periods(self, text: Optional[str] = None) -> list[Period]:
        out = []
        for f in extract_time_specs(text or self.question):
            if f["spec"]["kind"] in ("same_period_last_year", "compare_prev", "asof"):
                continue
            try:
                out.append(resolve(f["spec"], self.today, self._ctx.cal))
            except Exception:
                pass
        return out

    def prev(self, p: Period) -> Period:
        return previous_period(p, self._ctx.cal)

    def same_last_year(self, p: Period) -> Period:
        return same_period_last_year(p, self._ctx.cal)

    def covered(self, p: Period) -> str:
        return covered(self._ctx, p)

    def between(self, start, end) -> Period:
        return Period(pd.Timestamp(start).date(), pd.Timestamp(end).date(), "range")

    # ------------------------------------------------------------------ dữ liệu
    def valid(self, p: Optional[Period] = None, include_fee: bool = False) -> pd.DataFrame:
        if self.lines is None:
            raise ValueError("không có bảng chuẩn dm.lines; dùng dm.tables")
        return valid_lines(self._ctx, p, include_fee=include_fee)

    def revenue(self, p: Period) -> float:
        return revenue(self._ctx, p)

    def n_orders(self, p: Period) -> int:
        return order_count(self._ctx, p)

    def in_period(self, s: pd.Series, p: Period) -> pd.Series:
        return in_period(s, p)

    # ------------------------------------------------------------------ tên
    def find_item(self, text: str):
        key = resolve_item(self._ctx, text)
        return (key, display_names(self._ctx).get(key)) if key is not None else (None, None)

    def item_name(self, key) -> str:
        return display_names(self._ctx).get(key, key)

    @staticmethod
    def fold(s) -> str:
        return fold(s)

    @staticmethod
    def num(s):
        from ..ingest.clean import parse_number, to_number_series
        return to_number_series(s) if isinstance(s, pd.Series) else parse_number(s)

    @staticmethod
    def dt(s):
        from ..ingest.clean import to_datetime_series
        return to_datetime_series(s)

    @staticmethod
    def rank(s: pd.Series, k: int = 1, exclude_walkin: bool = True) -> list:
        """Index của Series xếp giảm dần theo giá trị; bằng nhau -> index tăng dần (rulebook §9).
        Tự động loại bỏ khách lẻ/khách vãng lai ('kl', 'khach le', 'khách lẻ', 'lẻ') khỏi xếp hạng khách hàng."""
        if s is None or s.empty:
            return []
        r = s.copy()
        if exclude_walkin:
            walk_ins = {"khach le", "le", "kl", "khach vang lai", "khach le (kl)", "khach", ""}
            r = r[~r.index.map(lambda x: fold(str(x)) in walk_ins if pd.notna(x) else True)]
        if r.empty:
            return []
        df_r = r.reset_index()
        df_r.columns = ["key", "val"]
        df_r = df_r.sort_values(["val", "key"], ascending=[False, True])
        return list(df_r["key"].head(k))

    # --- Các hàm helper chuẩn theo public_test/rulebook.md ---
    def loyal_customer(self, p: Period) -> str:
        """Rulebook §3: Khách có nhiều NGÀY CÓ MUA nhất trong kỳ p."""
        v = self.valid(p)
        if v.empty or "customer_name" not in v.columns:
            return ""
        s = v.dropna(subset=["customer_name"]).groupby("customer_name")["order_date"].nunique()
        res = self.rank(s, 1)
        return res[0] if res else ""

    def big_spender(self, p: Period) -> str:
        """Rulebook §3: Khách có AOV cao nhất trong kỳ p, chỉ xét khách có từ 3 đơn trở lên."""
        v = self.valid(p)
        if v.empty or "customer_name" not in v.columns or "order_id" not in v.columns:
            return ""
        o = v.groupby(["customer_name", "order_id"])["line_amount"].sum().reset_index()
        counts = o.groupby("customer_name")["order_id"].count()
        qual = counts[counts >= 3].index
        if qual.empty:
            return ""
        aov = o[o["customer_name"].isin(qual)].groupby("customer_name")["line_amount"].mean()
        res = self.rank(aov, 1)
        return res[0] if res else ""

    def peak_hour(self, p: Period) -> Optional[int]:
        """Rulebook §3: Giờ cao điểm: khung 1 giờ tròn có nhiều đơn nhất. Trả giờ bắt đầu (int)."""
        L = self._ctx.canon.lines
        if L is None or "order_ts" not in L.columns:
            return None
        mask = self.in_period(L["order_date"], p)
        sub = L[mask].copy()
        sub = sub.dropna(subset=["order_ts", "order_id"])
        if sub.empty:
            return None
        sub["hour"] = pd.to_datetime(sub["order_ts"].astype(str), errors="coerce").dt.hour
        sub = sub.dropna(subset=["hour"])
        if sub.empty:
            return None
        hr_orders = sub.groupby("hour")["order_id"].nunique()
        df_h = hr_orders.reset_index()
        df_h.columns = ["hour", "n_orders"]
        df_h = df_h.sort_values(["n_orders", "hour"], ascending=[False, True])
        return int(df_h.iloc[0]["hour"])

    def count_weekdays(self, p: Period, weekday_idx: int) -> int:
        """Rulebook §2: Đếm tổng số ngày thứ X (0=T2, ..., 6=CN) trong kỳ p, kể cả ngày không bán."""
        cur = p.start
        cnt = 0
        while cur <= p.end:
            if cur.weekday() == weekday_idx:
                cnt += 1
            cur += timedelta(days=1)
        return cnt

    # ------------------------------------------------------------------ đáp án (dict -> answer_from_obj)
    @staticmethod
    def number(v, money: Optional[bool] = None):
        return {"type": "number", "value": v, "money": money}

    @staticmethod
    def percent(v):
        return {"type": "percent", "value": v}

    @staticmethod
    def string(s):
        return {"type": "string", "value": s}

    @staticmethod
    def date(d):
        return {"type": "date", "value": d}

    @staticmethod
    def boolean(b):
        return {"type": "boolean", "value": b}

    @staticmethod
    def list(items):
        return {"type": "list", "value": list(items)}

    @staticmethod
    def table(columns, rows):
        return {"type": "table", "value": {"columns": list(columns), "rows": [list(r) for r in rows]}}

    @staticmethod
    def unanswerable(reason: str = ""):
        return {"type": "unanswerable", "reason": reason}

    @staticmethod
    def abstain(reason: str = ""):
        return {"type": "abstain", "reason": reason}


def answer_from_obj(obj: Any, hint: Optional[str] = None) -> Answer:
    """Chuyển ANSWER (dict từ dm.* hoặc giá trị thuần) -> Answer đã chuẩn hoá. Không hợp lệ -> abstain."""
    try:
        if isinstance(obj, Answer):
            return obj
        if isinstance(obj, dict) and "type" in obj:
            t, v = obj["type"], obj.get("value")
            if t == "unanswerable":
                reason = str(obj.get("reason") or "")
                f_reason = fold(reason)
                # Lỗi không tìm thấy thực thể hoặc phân vân kỳ không nên trả unanswerable
                if any(kw in f_reason for kw in ("khong tim thay", "khong thay mat hang", "khong thay san pham", "khong tim thay thuoc")):
                    return Answer.abstain(f"entity lookup uncertain: {reason}")
                if "None" in reason or "none none" in f_reason:
                    return Answer.abstain("date range uncertain")
                # S1: Chính sách unanswerable thận trọng (chặn các unanswerable suy đoán sai)
                if any(kw in f_reason for kw in ("nhom hang", "nhom khach", "cong no", "thong tin no", "thong tin can thiet")):
                    return Answer.abstain(f"unverified unanswerable blocked: {reason}")
                for k, v in {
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
                }.items():
                    reason = reason.replace(k, v)
                return Answer.unanswerable(reason)
            if t == "abstain":
                return Answer.abstain(str(obj.get("reason") or ""))
            if t == "number":
                return Answer.number(float(v), money=obj.get("money"))
            if t == "percent":
                return Answer.percent(float(v))
            if t == "string":
                return Answer.string(str(v)) if str(v).strip() else Answer.abstain("empty string")
            if t == "date":
                return Answer.date_(v)
            if t == "boolean":
                return Answer.boolean(bool(v))
            if t == "list":
                return Answer.list_(list(v))
            if t == "table":
                return Answer.table(v["columns"], v["rows"])
        # giá trị thuần: suy type theo hint
        if isinstance(obj, (bool, np.bool_)):
            return Answer.boolean(bool(obj))
        if isinstance(obj, (int, float, np.integer, np.floating)):
            return Answer.percent(float(obj)) if hint == "percent" else Answer.number(float(obj))
        if isinstance(obj, (date, pd.Timestamp)):
            return Answer.date_(obj)
        if type(obj).__name__ == "Period" or hasattr(obj, "strftime"):
            return Answer.date_(str(obj)[:10]) if hint == "date" else Answer.string(str(obj))
        if isinstance(obj, str):
            return Answer.string(obj)
        if isinstance(obj, (list, tuple)):
            return Answer.list_(list(obj))
    except Exception as e:  # noqa
        return Answer.abstain(f"bad ANSWER: {type(e).__name__}: {e}")
    return Answer.abstain("ANSWER không hợp lệ")
