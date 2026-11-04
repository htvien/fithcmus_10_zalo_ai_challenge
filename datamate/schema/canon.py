"""Dựng `Canon` — mô hình chuẩn hoá của MỘT doanh nghiệp, dùng chung cho engine metric.

Bảng chuẩn (cột tối thiểu):
  lines : order_id, line_idx, order_date, order_ts, item_key, item_name, qty, qty_base, unit, unit_price,
          line_amount, line_cost, customer_key, customer_name, payment_method, status, is_fee, ...
  orders: order_id, order_date, order_ts, status, customer_key, customer_name, payment_method, revenue, ...
`caps` (ma trận năng lực) cho biết dữ liệu CÓ/KHÔNG có thông tin gì -> cơ sở cho câu `unanswerable`
(rulebook §7: thông tin file không ghi thì không suy ra).
Đây là BASELINE tất định (~77% doanh nghiệp nhận đủ trường lõi). Phần còn lại: `schema/llm_mapper.py` (TODO).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from ..ingest.clean import parse_datetime, parse_quantity, to_number_series
from ..ingest.loaders import Business, RawTable, union_same_schema
from ..text import fold
from .readme import ReadmeInfo, parse_readme
from .status import PRIORITY, classify_status
from .tagger import DATE_FIELDS, MONEY_FIELDS, TableTags, tag_table

ORDER_LEVEL = ["order_date", "order_ts", "status", "customer_name", "customer_id", "payment_method", "note", "order_total",
               "customer_group", "staff", "channel", "shipping", "order_discount", "paid", "debt"]


@dataclass
class Canon:
    biz_id: str
    readme: ReadmeInfo
    lines: Optional[pd.DataFrame] = None
    orders: Optional[pd.DataFrame] = None
    tags: dict = field(default_factory=dict)         # {tên bảng logic: TableTags}
    logical: dict = field(default_factory=dict)      # {tên bảng logic: DataFrame thô} (cho code-gen)
    caps: dict = field(default_factory=dict)
    data_start: Optional[date] = None
    data_end: Optional[date] = None
    warnings: list = field(default_factory=list)


def _parse_dates(df: pd.DataFrame, col: str) -> pd.Series:
    """Parse theo cặp (giá trị, năm-của-sheet) để xử lý ngày không ghi năm (§8)."""
    yrs = df["__year"] if "__year" in df.columns else pd.Series([None] * len(df), index=df.index)
    key = list(zip(df[col].astype(object).tolist(), yrs.tolist()))
    uniq = {k: parse_datetime(k[0], None if (k[1] is None or pd.isna(k[1])) else int(k[1])) for k in set(
        (v if not isinstance(v, float) or v == v else None, y) for v, y in key)}
    out = [uniq.get((v if not isinstance(v, float) or v == v else None, y), pd.NaT) for v, y in key]
    return pd.to_datetime(pd.Series(out, index=df.index), errors="coerce")


def _std(df: pd.DataFrame, fields: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for f_, c in fields.items():
        s = df[c]
        if f_ in DATE_FIELDS:
            out[f_] = _parse_dates(df, c)
        elif f_ in ("qty", "qty_base", "pur_qty", "delivery_qty"):
            u = pd.unique(s.astype(object))
            mp = {k: parse_quantity(k)[0] for k in u}
            out[f_] = s.astype(object).map(mp).astype(float)
            if f_ == "qty":
                mu = {k: parse_quantity(k)[1] for k in u}
                if any(v for v in mu.values()) and "unit" not in fields:
                    out["unit"] = s.astype(object).map(mu)
        elif f_ in MONEY_FIELDS or f_ in ("unit_factor", "stock_qty", "line_no"):
            out[f_] = to_number_series(s)
        else:
            out[f_] = s.astype(object).map(lambda x: str(x).strip() if pd.notna(x) else None)
    return out


def build_canon(biz: Business) -> Canon:
    ri = parse_readme(biz.readme)
    cn = Canon(biz.id, ri)
    logical = union_same_schema(biz)
    cn.logical = logical
    for name, df in logical.items():
        cols = [c for c in df.columns if not c.startswith("__")]
        base = next((t for t in biz.tables.values() if t.df.columns.tolist() == cols), None)
        rt = RawTable(name=base.name if base else name, file=base.file if base else name,
                      sheet=base.sheet if base else None, df=df[cols])
        cn.tags[name] = tag_table(rt, ri, df)

    sl = [(n, t) for n, t in cn.tags.items() if t.role == "sales_lines"]
    ot = [(n, t) for n, t in cn.tags.items() if t.role == "orders"]
    if not sl and not ot:
        cn.warnings.append("no sales_lines or orders table detected")
        cn.caps = {"has_sales": False, "ingest_uncertain": True}
        return cn

    if sl:
        ln, lt = max(sl, key=lambda x: (len(x[1].fields), len(logical[x[0]])))
        raw = logical[ln]
        lines = _std(raw, lt.fields)
        for k in ("__year",):
            if k in raw.columns:
                lines[k] = raw[k]
        has_oid = "order_id" in lt.fields
        # --- dedupe lỗi xuất file (§8): 2 dòng giống nhau ở MỌI ô trong CÙNG đơn -> 1 dòng
        if has_oid:
            raw_cols = [c for c in raw.columns if not c.startswith("__")]
            dup = raw.duplicated(subset=raw_cols + (["__sheet"] if "__sheet" in raw.columns else []), keep="first")
            # ô trống của đơn nhiều dòng KHÔNG được coi là trùng nếu khác nhau ở order_id; dedupe chỉ khi cả order_id có giá trị
            dup &= raw[lt.fields["order_id"]].notna()
            lines = lines[~dup.values].reset_index(drop=True)
            raw = raw[~dup.values].reset_index(drop=True)
        # --- bảng orders riêng (nếu có) -> join các trường cấp đơn
        ot_cand = [(n, t) for n, t in cn.tags.items() if t.role == "orders" and "order_id" in t.fields]
        if ot_cand and has_oid:
            on, otg = max(ot_cand, key=lambda x: len(x[1].fields))
            oraw = logical[on]
            ostd = _std(oraw, otg.fields)
            ostd["order_id"] = ostd["order_id"].astype(str).str.strip()
            lines["order_id"] = lines["order_id"].astype(str).str.strip()
            ostd = ostd.drop_duplicates("order_id")
            extra = [c for c in ostd.columns if c != "order_id"]
            lines = lines.drop(columns=[c for c in extra if c in lines.columns and lines[c].isna().all()], errors="ignore")
            keep = [c for c in extra if c not in lines.columns]
            lines = lines.merge(ostd[["order_id"] + keep], on="order_id", how="left")
    else:
        # Cửa hàng chỉ có bảng đơn hàng (không tách bảng chi tiết dòng, vd dev_009, biz_110)
        on, otg = max(ot, key=lambda x: (len(x[1].fields), len(logical[x[0]])))
        raw = logical[on]
        lines = _std(raw, otg.fields)
        for k in ("__year",):
            if k in raw.columns:
                lines[k] = raw[k]
        has_oid = "order_id" in otg.fields
        lt = otg
        if "line_amount" not in lines.columns:
            for amt_col in ("order_total", "paid", "order_goods_total", "debt"):
                if amt_col in lines.columns:
                    lines["line_amount"] = lines[amt_col]
                    break
        if "qty" not in lines.columns:
            lines["qty"] = 1.0
        if "item_name" not in lines.columns:
            lines["item_name"] = "Don hang"

    # Fallback: nếu lines chưa có order_date / order_ts thì join từ bảng bất kỳ có order_id và ngày
    if ("order_date" not in lines.columns or lines["order_date"].isna().all()) and has_oid:
        for other_n, other_t in cn.tags.items():
            if "order_id" in other_t.fields and ("order_date" in other_t.fields or "order_ts" in other_t.fields):
                date_f = "order_date" if "order_date" in other_t.fields else "order_ts"
                other_std = _std(logical[other_n], {date_f: other_t.fields[date_f], "order_id": other_t.fields["order_id"]})
                other_std["order_id"] = other_std["order_id"].astype(str).str.strip()
                other_std = other_std.dropna(subset=[date_f]).drop_duplicates("order_id")
                if not other_std.empty:
                    if "order_date" in lines.columns:
                        lines = lines.drop(columns=["order_date"])
                    lines = lines.merge(other_std[["order_id", date_f]].rename(columns={date_f: "order_date"}), on="order_id", how="left")
                    break
    # --- order_id tổng hợp nếu thiếu
    if not has_oid:
        lines["order_id"] = ["ROW%07d" % i for i in range(len(lines))]
    else:
        # chỉ fill-down mã đơn cho dòng CÓ hàng (dòng trống/tổng phụ không được nhập vào đơn trước)
        if "item_name" in lines.columns:
            has_item = lines["item_name"].notna()
        elif "item_code" in lines.columns:
            has_item = lines["item_code"].notna()
        else:
            has_item = pd.Series(True, index=lines.index)
        lines["order_id"] = lines["order_id"].astype(object)
        lines.loc[~has_item & lines["order_id"].isna(), "order_id"] = None
        filled = lines["order_id"].ffill()
        lines["order_id"] = lines["order_id"].where(lines["order_id"].notna() | ~has_item, filled)
        lines = lines[lines["order_id"].notna()].reset_index(drop=True)
        lines["order_id"] = lines["order_id"].astype(str).str.strip()
    # --- fill-down ô trống cấp đơn (§8)
    if has_oid:
        for f_ in ORDER_LEVEL:
            if f_ in lines.columns:
                lines[f_] = lines.groupby("order_id", sort=False)[f_].ffill()
    # --- ngày: ưu tiên order_date, fallback order_ts
    if "order_date" not in lines.columns and "order_ts" in lines.columns:
        lines["order_date"] = lines["order_ts"]
    if "order_date" in lines.columns:
        lines["order_date"] = pd.to_datetime(lines["order_date"]).dt.normalize()
    # --- trạng thái (§8): ưu tiên cột status; thiếu thì thử cột ghi chú
    status_col = "status" if "status" in lines.columns else ("note" if "note" in lines.columns else None)
    if status_col:
        u = lines[status_col].dropna().astype(str).unique()
        mp = {k: classify_status(k) for k in u}
        lines["status_line"] = lines[status_col].map(lambda x: mp.get(str(x)) if pd.notna(x) else None)
        unknown = sorted(k for k, v in mp.items() if v is None)
        if unknown:
            cn.warnings.append(f"status values not classified: {unknown[:10]}")
        if status_col == "note" and not any(v for v in mp.values()):
            status_col = None
    if status_col is None:
        lines["status_line"] = None
    # dòng số lượng âm = dòng trả hàng khi README nói vậy
    neg_rule = bool(re.search(r"số lượng âm|so luong am", ri.raw, re.I))
    if neg_rule and "qty" in lines.columns:
        lines.loc[lines["qty"] < 0, "status_line"] = "returned"
    # ô trạng thái trống -> hoàn thành (không có nghĩa là thiếu dữ liệu) chỉ khi có cột trạng thái
    lines["_prio"] = lines["status_line"].map(PRIORITY).fillna(0).astype(int)
    order_prio = lines.groupby("order_id")["_prio"].transform("max")
    inv = {v: k for k, v in PRIORITY.items()}
    lines["status"] = order_prio.map(inv) if status_col else "completed"
    # --- số lượng & tiền dòng
    if "qty" not in lines.columns:
        lines["qty"] = 1.0
    if "line_amount" not in lines.columns:
        if {"qty", "unit_price"} <= set(lines.columns):
            lines["line_amount"] = lines["qty"] * lines["unit_price"] - lines.get("line_discount", 0).fillna(0)
            cn.warnings.append("line_amount derived = qty*unit_price - discount")
        elif "order_total" in lines.columns:
            lines["line_amount"] = lines["order_total"]
    # --- khoá hàng & khách
    lines["item_name"] = lines.get("item_name", pd.Series([None] * len(lines)))
    if "item_code" in lines.columns and lines["item_code"].notna().mean() > 0.5:
        lines["item_key"] = lines["item_code"]
    else:
        lines["item_key"] = lines["item_name"].map(lambda x: fold(x) if x else None)
    lines["is_fee"] = lines["item_name"].map(lambda x: fold(x) in ("phi phuc vu",) if x else False)
    if "customer_id" in lines.columns and lines["customer_id"].notna().any():
        lines["customer_key"] = lines["customer_id"]
    elif "customer_name" in lines.columns:
        lines["customer_key"] = lines["customer_name"].map(lambda x: fold(x) if x else None)
    else:
        lines["customer_key"] = None
    if "customer_name" in lines.columns:
        _WALK_INS = {"khach le", "le", "kl", "khach vang lai", "khach le kl", "khach", "khach le k l", "walk in", "guest", "vang lai", ""}
        wc = lines["customer_name"].map(lambda x: fold(x) in _WALK_INS if x else True)
        lines.loc[wc, "customer_key"] = None
        lines.loc[wc, "customer_name"] = None

    if "staff" in lines.columns:
        from ..qa.plausibility import clean_entity
        lines["staff"] = lines["staff"].map(lambda x: clean_entity(str(x)) if pd.notna(x) and str(x).strip() else None)

    cn.lines = lines.drop(columns=["_prio"])
    # --- orders (gộp từ lines)
    g = lines.groupby("order_id", sort=False)
    agg = {"order_date": "min"} if "order_date" in lines.columns else {}
    for c in ("order_ts", "status", "customer_key", "customer_name", "payment_method", "order_total", "shipping", "paid", "debt", "staff"):
        if c in lines.columns:
            agg[c] = "first"
    o = g.agg(agg).reset_index() if agg else pd.DataFrame({"order_id": lines["order_id"].unique()})
    if "line_amount" in lines.columns:
        o["revenue"] = g["line_amount"].sum().values  # gồm cả dòng phí phục vụ (§3)
    cn.orders = o
    # --- năng lực dữ liệu
    allf = set().union(*[set(t.fields) for t in cn.tags.values()])
    cn.caps = {
        "has_sales": True, "has_order_id": has_oid, "has_status_col": bool(status_col),
        "has_customer": "customer_key" in lines.columns and lines["customer_key"].notna().any(),
        "has_item_cost": "line_cost" in allf or "unit_cost" in allf,
        "has_payment_method": "payment_method" in allf,
        "has_purchases": any(t.role == "purchases" for t in cn.tags.values()),
        "has_payments": any(t.role == "payments" for t in cn.tags.values()) or "paid" in allf or "debt" in allf,
        "has_expenses": any(t.role == "expenses" for t in cn.tags.values()),
        "has_inventory": any(t.role in ("inventory",) for t in cn.tags.values()),
        "has_staff": "staff" in allf, "has_hour": "order_ts" in lines.columns,
    }
    if "order_date" in lines.columns and lines["order_date"].notna().any():
        cn.data_start, cn.data_end = lines["order_date"].min().date(), lines["order_date"].max().date()
    elif cn.orders is not None and "order_date" in cn.orders.columns and cn.orders["order_date"].notna().any():
        cn.data_start, cn.data_end = cn.orders["order_date"].min().date(), cn.orders["order_date"].max().date()
    else:
        cn.caps["ingest_uncertain"] = True
    return cn
