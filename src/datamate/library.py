"""Deterministic rulebook library: executes a typed plan (IR dict) on a canonical Business.

All arithmetic lives here. Each public op returns (answer_type, value). Exceptions:
  Unanswerable  the data cannot support the question (RB §7) -> {"type": "unanswerable"}
  NotSupported  the plan needs something this library does not implement -> abstain
"""
from __future__ import annotations

import datetime as dt
import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from .canon import Business
from .period import Calendar, add_months, previous, resolve, same_period_last_year
from .text import fold, key


class Unanswerable(Exception):
    pass


class NotSupported(Exception):
    pass


def r2(x) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def r0(x) -> int:
    return int(Decimal(repr(float(x))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def money(x):
    return r0(x)


def num(x):
    """Counts/quantities: int when integral, else 2 decimals."""
    x = float(x)
    return int(round(x)) if abs(x - round(x)) < 1e-9 else r2(x)


PAY_CANON = [("cod", r"\bcod\b|thu ho"), ("debt", r"ghi no|cong no|\bno\b|tra sau|mua chiu"),
             ("transfer", r"chuyen khoan|transfer|\bck\b|bank|ngan hang"),
             ("ewallet", r"vi dien tu|ewallet|e-wallet|momo|zalopay|vnpay|\bvi\b"),
             ("card", r"the|card|pos|quet the"), ("cash", r"tien mat|cash|\btm\b")]


def canon_pay(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    f = fold(v)
    for k, p in PAY_CANON:
        if re.search(p, f):
            return k
    return f


def _extract_hour(x):
    if x is None or pd.isna(x):
        return None
    if hasattr(x, "hour"):
        return int(x.hour)
    if isinstance(x, (int, np.integer)):
        if 0 <= x <= 23:
            return int(x)
    if isinstance(x, (float, np.floating)):
        if 0 <= x <= 23 and float(x).is_integer():
            return int(x)
    if isinstance(x, str):
        x = x.strip()
        m = re.search(r"(?:^|[^\d])(\d{1,2})(?:[:hH]|\s*$)", x)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 23:
                return val
    return None


class Engine:
    def absent(self, concept: str, msg: str):
        """The canonical layer lacks `concept`. Unanswerable only if the raw files show no trace of it."""
        from .canon import concept_recorded
        if concept_recorded(self.B, concept):
            raise NotSupported(f"{concept} present in raw files but not mapped")
        raise Unanswerable(msg)

    def __init__(self, B: Business, today: dt.date, cal: Calendar | None = None):
        self.B, self.today, self.cal = B, today, cal
        self.trace = []  # list of {"fn":..., "inputs":..., "output":...}
        L = B.lines
        if L is not None:
            if "_d" not in L:
                L["_d"] = pd.to_datetime(pd.Series(L["date"], index=L.index), errors="coerce")
            if "_h" not in L:
                if "ts" in L:
                    L["_h"] = [_extract_hour(x) for x in L["ts"]]
                elif "_d" in L and hasattr(L["_d"], "dt") and (L["_d"].dt.hour > 0).any():
                    L["_h"] = [_extract_hour(x) for x in L["_d"]]
            if "_pay" not in L and "pay_method" in L:
                L["_pay"] = [canon_pay(v) for v in L["pay_method"]]
        O = B.orders
        if O is not None:
            if "_d" not in O:
                O["_d"] = pd.to_datetime(pd.Series(O["date"], index=O.index), errors="coerce")
            if "_pay" not in O and "pay_method" in O:
                O["_pay"] = [canon_pay(v) for v in O["pay_method"]]
            if "_h" not in O:
                if "ts" in O:
                    O["_h"] = [_extract_hour(x) for x in O["ts"]]
                elif "_d" in O and hasattr(O["_d"], "dt") and (O["_d"].dt.hour > 0).any():
                    O["_h"] = [_extract_hour(x) for x in O["_d"]]

    # ------------------------------------------------------------------ periods
    def period(self, p: dict) -> tuple[dt.date, dt.date]:
        a, b = resolve(p, self.today, self.cal)
        b = min(b, self.today)  # records after today have not happened yet
        B = self.B
        if B.data_start is not None:
            end = min(B.data_end or self.today, self.today)
            if a > end or b < B.data_start:
                raise Unanswerable("Kỳ hỏi nằm ngoài khoảng ngày có dữ liệu của cửa hàng")
        if a > b:
            raise NotSupported("Kỳ hỏi chưa diễn ra")
        return a, b

    # ------------------------------------------------------------------ frames
    def _lines(self):
        if self.B.lines is None:
            raise NotSupported("no line table")
        return self.B.lines

    def frame(self, a, b, filters: dict | None, valid_only=True, level="lines"):
        """Lines (or orders) with order date in [a, b], filters applied."""
        filters = filters or {}
        if level == "orders" or (self.B.lines is None):
            df = self.B.orders
            if df is None:
                self.absent("orders", "Cửa hàng không có dữ liệu đơn hàng")
        else:
            df = self._lines()
        m = (df["_d"] >= pd.Timestamp(a)) & (df["_d"] <= pd.Timestamp(b))
        if valid_only:
            if "valid" in df:
                m &= df["valid"]
            elif "status" in df:
                m &= ~df["status"].isin(["cancelled", "returned"])
        df = df[m]
        return self.apply_filters(df, filters)

    def apply_filters(self, df, filters):
        for k, v in filters.items():
            if v is None:
                continue
            if k in ("products", "base_unit", "size", "rx", "ingredient", "not_service") and "prod_key" not in df:
                raise NotSupported(f"filter {k} needs line items")
            if k == "products":
                df = df[df["prod_key"].isin(v)]
            elif k == "category":
                if "category" not in df or df["category"].isna().all():
                    self.absent("category", "Dữ liệu không ghi nhóm hàng")
                df = df[df["category"].map(lambda x: key(x) if isinstance(x, str) else None) == key(v)]
            elif k == "customers":
                df = df[df["cust_key"].isin(v)]
            elif k == "staff":
                if "staff" not in df or df["staff"].isna().all():
                    self.absent("staff", "Dữ liệu không ghi nhân viên bán")
                df = df[df["staff"].astype(str).isin(v)]
            elif k == "pay":
                if "_pay" not in df:
                    self.absent("pay", "Dữ liệu không ghi hình thức thanh toán")
                df = df[df["_pay"] == v]
            elif k == "channel":
                if "channel" not in df or df["channel"].isna().all():
                    self.absent("channel", "Dữ liệu không ghi kênh bán")
                df = df[df["channel"].map(lambda x: key(x) if isinstance(x, str) else None).isin(v if isinstance(v, list) else [key(v)])]
            elif k == "cust_group":
                if "cust_group" not in df or df["cust_group"].isna().all():
                    self.absent("cust_group", "Dữ liệu không ghi nhóm khách")
                df = df[df["cust_key"].notna() & (df["cust_group"].map(lambda x: key(x) if isinstance(x, str) else None) == key(v))]
            elif k == "shift":
                if "_h" not in df or pd.isna(pd.Series(df["_h"])).all():
                    self.absent("ts", "Dữ liệu không ghi giờ tạo đơn")
                lo, hi = (6, 13) if v == "morning" else (14, 21)
                h = pd.Series(df["_h"], index=df.index)
                df = df[(h >= lo) & (h <= hi)]
            elif k == "hour":
                h = pd.Series(df["_h"], index=df.index)
                df = df[h == v]
            elif k == "size":
                so = self.B.extra.get("size_of")
                if so:   # RB Mẹ và bé: the number / size column of the catalogue, never the item name
                    want = re.sub(r"^(so|size)\s*", "", fold(str(v)).strip())
                    df = df[df["prod_key"].map(lambda p: re.sub(r"^(so|size)\s*", "", fold(so.get(p, "")).strip()) == want and p in so)]
                else:
                    df = df[df["prod_name"].map(lambda s: isinstance(s, str) and s.strip().lower().endswith(f"({v.lower()})"))]
            elif k == "brand":
                bo = self.B.extra.get("brand_of")
                if bo:
                    df = df[df["prod_key"].map(lambda p: fold(bo.get(p, "")) == fold(str(v)))]
                else:
                    from .domain import brand as _brand
                    df = df[df["prod_name"].map(lambda s: isinstance(s, str) and fold(_brand(s)) == fold(str(v)))]
            elif k == "base_unit":
                bu = self.B.extra.get("base_unit", {})
                df = df[df["prod_key"].map(lambda p: fold(bu.get(p, "")) == fold(v))]
            elif k == "weekday":
                df = df[df["_d"].dt.weekday == v]
            elif k == "dates":
                df = df[df["_d"].isin([pd.Timestamp(x) for x in v])]
            elif k == "rx":
                rx = self.B.extra.get("rx")
                if rx is None:
                    self.absent("rx", "Dữ liệu không ghi thuốc kê đơn")
                df = df[df["prod_key"].map(lambda p: rx.get(p) is (v is True))]
            elif k == "ingredient":
                ing = self.B.extra.get("ingredient")
                if ing is None:
                    self.absent("ingredient", "Dữ liệu không ghi hoạt chất")
                df = df[df["prod_key"].map(lambda p: key(ing.get(p, "")) == key(v))]
            elif k == "gender":
                if "gender" not in df or df["gender"].isna().all():
                    self.absent("gender", "Dữ liệu không ghi giới tính khách")
                g = fold(v)
                df = df[df["gender"].map(lambda x: isinstance(x, str) and fold(x).startswith(g))]
            elif k == "not_service":
                df = df[~df["prod_name"].map(lambda s: isinstance(s, str) and "phi phuc vu" in fold(s))]
            else:
                raise NotSupported(f"filter {k}")
        return df

    # ------------------------------------------------------------------ metrics on a frame
    def metric_on(self, metric: str, df) -> float:
        B = self.B
        if metric == "revenue":
            if B.lines is not None and "line_amount" in df:
                return float(df["line_amount"].fillna(0).sum())
            col = "goods" if "goods" in df and df["goods"].notna().any() else "total"
            if col not in df:
                raise NotSupported("no amount column")
            return float(df[col].fillna(0).sum())
        if metric == "orders":
            return float(df["order_id"].nunique())
        if metric == "qty":
            if "qty_base" not in df or df["qty_base"].isna().all():
                raise NotSupported("no quantity")
            return float(df["qty_base"].fillna(0).sum())
        if metric == "qty_sold_unit":
            return float(df["qty"].fillna(0).sum())
        if metric == "customers":
            if "cust_key" not in df or self.B.lines is not None and self.B.lines["cust_key"].isna().all():
                self.absent("customer", "Dữ liệu không ghi khách hàng")
            return float(df["cust_key"].dropna().nunique())
        if metric == "lines":
            return float(len(df))
        if metric == "gross_profit":
            if "cost_unit" not in df or df["cost_unit"].isna().all():
                self.absent("cost", "Dữ liệu không ghi giá vốn")
            rev = float(df["line_amount"].fillna(0).sum())
            cost = float((df["qty"].fillna(0) * df["cost_unit"].fillna(0)).sum())
            return rev - cost
        if metric == "days":
            return float(df["_d"].nunique())
        raise NotSupported(f"metric {metric}")

    def value(self, metric: str, p: dict, filters=None) -> float:
        a, b = self.period(p)
        if metric in ("cancel_orders", "cancel_rate", "all_orders", "return_orders"):
            df = self.frame(a, b, filters, valid_only=False)
            all_o = df["order_id"].nunique()
            canc = df.loc[df["status"] == "cancelled", "order_id"].nunique()
            if metric == "cancel_orders":
                out = canc
            elif metric == "return_orders":
                out = df.loc[df["status"] == "returned", "order_id"].nunique()
            elif metric == "all_orders":
                out = all_o
            else:
                if all_o == 0:
                    raise NotSupported("Không có đơn trong kỳ")
                out = 100.0 * canc / all_o
        elif metric == "aov":
            df = self.frame(a, b, filters)
            if self.B.extra.get("service_ledger"):  # rulebook: average per slip over slips that took money
                df = df[df["line_amount"].fillna(0) > 0]
            n = df["order_id"].nunique()
            if n == 0:
                raise NotSupported("Không có đơn trong kỳ")
            out = self.metric_on("revenue", df) / n
        elif metric == "avg_per_day":
            df = self.frame(a, b, filters)
            out = self.metric_on("revenue", df) / ((b - a).days + 1)
        elif metric == "net_profit":
            # RB §5 "Lãi ròng một tháng": gross profit of the month minus every entry of the expense book of that month
            EX = self.B.extra.get("expenses")
            if EX is None:
                self.absent("expense", "Dữ liệu không ghi chi phí")
            if p.get("kind") not in ("month", "this_month", "last_month") and not (a.day == 1 and (b + dt.timedelta(days=1)).day == 1):
                raise NotSupported("net profit is defined per month")
            df = self.frame(a, b, filters)
            ex = EX[[d is not None and a <= d <= b for d in EX["date"]]]["amount"].fillna(0).sum()
            out = self.metric_on("gross_profit", df) - float(ex)
        elif metric.startswith("avg_per_weekday:"):
            # RB (public) "Trung bình mỗi ngày thứ X của kỳ": divide by the number of weekday-X days in the period
            base, wd = metric.split(":")[1], int(metric.split(":")[2])
            ndays = sum(1 for i in range((b - a).days + 1) if (a + dt.timedelta(days=i)).weekday() == wd)
            if ndays == 0:
                raise NotSupported("no such weekday in period")
            f2 = dict(filters or {}, weekday=wd)
            df = self.frame(a, b, f2)
            out = self.metric_on(base, df) / ndays
        else:
            df = self.frame(a, b, filters)
            out = self.metric_on(metric, df)
        self.trace.append({"fn": "library.value", "inputs": {"metric": metric, "start": str(a), "end": str(b),
                                                             "filters": _jsonable(filters)}, "output": out})
        return out

    # ------------------------------------------------------------------ ranking
    def ranked(self, entity: str, metric: str, p: dict, filters=None, order="desc", min_orders=None):
        a, b = self.period(p)
        if metric == "cancel_orders":
            df = self.frame(a, b, filters, valid_only=False)
            df = df[df["status"] == "cancelled"]
            metric = "orders"
        else:
            df = self.frame(a, b, filters)
        if entity == "customer" and ("cust_key" not in df or (self.B.lines is not None and self.B.lines["cust_key"].isna().all())):
            self.absent("customer", "Dữ liệu không ghi khách hàng")
        col = {"product": "prod_key", "customer": "cust_key", "staff": "staff", "category": "category",
               "pay": "_pay", "channel": "channel"}[entity]
        if col not in df or df[col].isna().all():
            self.absent({"product": "orders", "customer": "customer", "staff": "staff", "category": "category", "pay": "pay", "channel": "channel"}[entity], f"Dữ liệu không ghi {entity}")
        if entity == "product":
            df = df[~df["prod_name"].map(lambda s: isinstance(s, str) and "phi phuc vu" in fold(s))]
        df = df[df[col].notna()]
        if metric == "revenue":
            s = df.groupby(col)["line_amount" if "line_amount" in df else "goods"].sum()
        elif metric == "qty":
            if df["qty_base"].isna().all():
                raise NotSupported("no quantity")
            s = df.groupby(col)["qty_base"].sum()
        elif metric == "orders":
            s = df.groupby(col)["order_id"].nunique()
        elif metric == "days":
            df = df.assign(_cal_d=df["_d"].dt.date if hasattr(df["_d"], "dt") else df["_d"])
            s = df.groupby(col)["_cal_d"].nunique()
        elif metric == "gross_profit":
            if "cost_unit" not in df or df["cost_unit"].isna().all():
                self.absent("cost", "Dữ liệu không ghi giá vốn")
            g = df.assign(_gp=df["line_amount"].fillna(0) - df["qty"].fillna(0) * df["cost_unit"].fillna(0))
            s = g.groupby(col)["_gp"].sum()
        elif metric == "aov":
            rev = df.groupby(col)["line_amount"].sum()
            n = df.groupby(col)["order_id"].nunique()
            s = rev / n
        else:
            raise NotSupported(f"rank metric {metric}")
        if min_orders:
            n_ord = df.groupby(col)["order_id"].nunique()
            s = s[n_ord.reindex(s.index).fillna(0) >= min_orders]
        items = [(k, float(v)) for k, v in s.items()]
        sign = -1 if order == "desc" else 1
        items.sort(key=lambda kv: (sign * kv[1], self.sort_code(entity, kv[0])))
        self.trace.append({"fn": "library.ranked", "inputs": {"entity": entity, "metric": metric, "start": str(a),
                           "end": str(b), "order": order, "filters": _jsonable(filters)},
                           "output": [[self.display(entity, k), v] for k, v in items[:10]]})
        return items

    def sort_code(self, entity, k):
        if entity == "product":
            return k if not str(k).startswith("name:") else "~" + str(k)
        return str(k)

    def display(self, entity, k):
        B = self.B
        if entity == "product":
            return B.extra.get("prod_display", {}).get(k) or (k[5:] if str(k).startswith("name:") else k)
        if entity == "customer":
            disp = B.extra.get("cust_display")
            if disp is None:
                disp = {}
                for df in (B.orders, B.lines):
                    if df is not None and "cust_disp" in df:
                        for ck, nm in zip(df["cust_key"], df["cust_disp"]):
                            if ck and nm and ck not in disp:
                                disp[ck] = nm
                B.extra["cust_display"] = disp
            return disp.get(k) or (k[5:] if str(k).startswith("name:") else k)
        if entity == "staff":
            return B.extra.get("staff_names", {}).get(k, k)
        return k

    # ------------------------------------------------------------------ time argmax
    def by_time(self, grain: str, metric: str, p: dict, filters=None):
        a, b = self.period(p)
        valid_only = metric not in ("cancel_orders",)
        df = self.frame(a, b, filters, valid_only=valid_only)
        if metric == "cancel_orders":
            df = df[df["status"] == "cancelled"]
            metric = "orders"
        if grain == "day":
            g = df["_d"].dt.date
        elif grain == "month":
            g = df["_d"].dt.strftime("%Y-%m")
        elif grain == "hour":
            if "_h" not in df or pd.isna(pd.Series(df["_h"])).all():
                self.absent("ts", "Dữ liệu không ghi giờ tạo đơn")
            g = pd.Series(df["_h"], index=df.index)
        elif grain == "weekday":
            g = df["_d"].dt.weekday
        else:
            raise NotSupported(grain)
        df = df.assign(_g=g)
        if metric == "revenue":
            s = df.groupby("_g")["line_amount" if "line_amount" in df else "goods"].sum()
        elif metric == "orders":
            s = df.groupby("_g")["order_id"].nunique()
        elif metric == "qty":
            s = df.groupby("_g")["qty_base"].sum()
        elif metric == "customers":
            s = df.groupby("_g")["cust_key"].nunique()
        else:
            raise NotSupported(metric)
        if grain == "hour":
            items = sorted(((int(k), float(v)) for k, v in s.items() if pd.notna(k)), key=lambda kv: (-kv[1], kv[0]))
        else:
            items = sorted(((k, float(v)) for k, v in s.items()), key=lambda kv: (-kv[1], str(kv[0])))
        self.trace.append({"fn": "library.by_time", "inputs": {"grain": grain, "metric": metric, "start": str(a),
                           "end": str(b), "filters": _jsonable(filters)}, "output": [[str(k), v] for k, v in items[:5]]})
        return items


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (dt.date, dt.datetime)):
        return x.isoformat()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x
