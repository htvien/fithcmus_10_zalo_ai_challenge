"""Guarded code-generation fallback (architecture A3): for questions no typed plan can express, the LLM writes a
short pandas snippet over the canonical tables (and raw tables of unmapped vertical ledgers). The snippet runs in a
restricted namespace with a time limit; the value is formatted to the declared answer type. Logged verbatim
(guideline §3.3: `code` = the generated code actually executed, `output` = its return value)."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import signal
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from .period import resolve

SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list", "map",
    "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception",
    "ValueError", "KeyError", "TypeError", "ZeroDivisionError")}
FORBIDDEN = re.compile(r"\b(import|open|exec|eval|compile|__\w+__|globals|locals|getattr|setattr|delattr|os|sys|"
                       r"subprocess|socket|shutil|pathlib|input|breakpoint|to_csv|to_excel|to_pickle|read_\w+)\b")

CODE_SCHEMA = {"type": "object", "properties": {
    "answer_type": {"type": "string", "enum": ["number", "percent", "string", "date", "boolean", "list", "table",
                                               "unanswerable", "cannot_answer"]},
    "unit": {"type": ["string", "null"], "enum": ["money", "count", "decimal", None]},
    "code": {"type": "string", "maxLength": 2500}, "reason": {"type": ["string", "null"]}},
    "required": ["answer_type", "code"], "additionalProperties": False}

SYSTEM_CODE = """Bạn viết code Python (pandas) ngắn để trả lời câu hỏi về dữ liệu bán hàng của một cửa hàng.
Biến có sẵn (pandas DataFrame, có thể None): lines (mỗi dòng hàng bán), orders (mỗi đơn), products, customers, payments,
purchases (dòng phiếu nhập), stock (tồn kho chụp cuối dữ liệu), price_history, expenses, raw (dict tên bảng -> DataFrame gốc).
Cột quan trọng của lines/orders: order_id, date (datetime.date), _d (pandas Timestamp), ts, status (completed|cancelled|returned|delivering),
valid (True = đơn tính doanh thu: không huỷ, không trả), cust_key, cust_disp (tên khách), prod_key, prod_name, category, qty, qty_base,
unit_price, line_amount (thành tiền dòng sau giảm), staff, channel, _pay (cash|transfer|ewallet|card|cod|debt), total, paid, debt.
Hàm có sẵn: period(kind=..., y=..., m=..., q=..., n=..., date=..., start=..., end=...) -> (start_date, end_date) theo rulebook
(kind như: month, quarter, year, this_month, last_month, this_week, last_week, last_n_days, ytd, today, yesterday, day, range);
TODAY (datetime.date) là ngày hỏi; pd, np, dt, math, re.
Luật mặc định: doanh thu = tổng line_amount của dòng có valid=True; số đơn = số order_id khác nhau có valid=True; không tính bản ghi sau TODAY;
xếp hạng giảm dần, bằng nhau thì theo mã tăng dần. Áp dụng thêm các luật rulebook được đưa kèm câu hỏi.
YÊU CẦU: gán kết quả cuối vào biến result (số, chuỗi, list, dict {"columns": [...], "rows": [...]}, bool, date).
Không import, không đọc/ghi file. Nếu dữ liệu không có thông tin cần thiết: answer_type="unanswerable". Nếu không chắc: answer_type="cannot_answer".
Trả về JSON {"answer_type": ..., "unit": "money|count|decimal|null", "code": "...", "reason": ...}."""


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def table_card(name, df, n=3, max_cols=40) -> str:
    if df is None or len(df) == 0:
        return ""
    cols = [c for c in df.columns if not str(c).startswith("__")][:max_cols]
    head = df[cols].head(n)
    rows = []
    for _, r in head.iterrows():
        rows.append(", ".join(f"{c}={str(r[c])[:24]}" for c in cols if not (isinstance(r[c], float) and math.isnan(r[c]))))
    return f"[{name}] {len(df)} dòng; cột: {', '.join(map(str, cols))}\n  ví dụ: " + "\n  ví dụ: ".join(rows)


def env_tables(B):
    if B is None:
        return {k: None for k in ("lines", "orders", "products", "customers", "payments", "purchases", "stock",
                                  "price_history", "expenses")} | {"raw": {}}
    ex = B.extra
    raw = {}
    for role in ("repairs", "instalments", "warranty", "tradein", "debt_book", "unknown", "deliveries", "debt_terms",
                 "shift_report", "promos", "aliases", "staff", "order_tables", "returns"):
        for t in ex.get(role, []) or []:
            if hasattr(t, "df") and t.df is not None and len(t.df):
                raw[f"{role}:{t.name}"] = t.df
    return {"lines": B.lines, "orders": B.orders, "products": B.products, "customers": B.customers,
            "payments": B.payments, "purchases": ex.get("pur_lines"), "stock": ex.get("stock_snapshot"),
            "price_history": ex.get("price_history"), "expenses": ex.get("expenses"), "raw": raw}


def build_messages(q: dict, B, rules_text: str = "") -> list[dict]:
    T = env_tables(B)
    cards = [table_card(k, v) for k, v in T.items() if k != "raw" and isinstance(v, pd.DataFrame)]
    cards += [table_card(f"raw['{k}']", v) for k, v in list(T["raw"].items())[:8]]
    ctx = "\n".join(c for c in cards if c)
    user = f"Hôm nay (TODAY): {q['as_of_date']}\nDữ liệu từ {B.data_start} đến {B.data_end}\n{ctx}\n"
    if rules_text:
        user += f"\nLuật liên quan trong rulebook:\n{rules_text}\n"
    user += f"\nCâu hỏi: {q['question']}"
    return [{"role": "system", "content": SYSTEM_CODE}, {"role": "user", "content": user}]


def _r(x, nd):
    return float(Decimal(repr(float(x))).quantize(Decimal("1") if nd == 0 else Decimal("0.01"), rounding=ROUND_HALF_UP))


def _scalar(v, unit):
    if isinstance(v, (np.integer,)):
        v = int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"not a finite number: {v!r}")
    if unit in ("money", "count"):
        return int(_r(v, 0))
    return int(v) if float(v).is_integer() else _r(v, 2)


def _date(v):
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        return v.date().isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    s = str(v)
    if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", s):
        return s
    raise ValueError(f"not a date: {v!r}")


def format_result(v, answer_type, unit):
    if isinstance(v, pd.Series):
        v = v.tolist()
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if answer_type == "number":
        return {"type": "number", "answer": _scalar(v, unit)}
    if answer_type == "percent":
        return {"type": "percent", "answer": _r(_scalar(v, "decimal"), 2)}
    if answer_type == "string":
        if not isinstance(v, str) or not v.strip():
            raise ValueError("empty string")
        return {"type": "string", "answer": v.strip()}
    if answer_type == "date":
        return {"type": "date", "answer": _date(v)}
    if answer_type == "boolean":
        if isinstance(v, (bool, np.bool_)):
            return {"type": "boolean", "answer": bool(v)}
        raise ValueError("not a boolean")
    if answer_type == "list":
        if not isinstance(v, (list, tuple)) or not v:
            raise ValueError("empty list")
        return {"type": "list", "answer": [e if isinstance(e, str) else _scalar(e, unit) for e in v]}
    if answer_type == "table":
        if isinstance(v, pd.DataFrame):
            v = {"columns": [str(c) for c in v.columns], "rows": v.values.tolist()}
        if not isinstance(v, dict) or "rows" not in v:
            raise ValueError("not a table")
        rows = [[c if isinstance(c, str) else _scalar(c, unit) for c in r] for r in v["rows"]]
        return {"type": "table", "answer": {"columns": [str(c) for c in v["columns"]], "rows": rows}}
    raise ValueError(f"answer_type {answer_type}")


def run_code(code: str, B, today: dt.date, cal=None, timeout_s: int = 10):
    """Execute generated code in a restricted namespace. Returns the raw `result` value."""
    if FORBIDDEN.search(code):
        raise PermissionError("forbidden construct in generated code")
    env = env_tables(B)
    # work on copies so generated code can never mutate the shared canonical tables
    env = {k: (v.copy() if isinstance(v, pd.DataFrame) else ({kk: vv.copy() for kk, vv in v.items()} if k == "raw" else v))
           for k, v in env.items()}
    env.update({"pd": pd, "np": np, "dt": dt, "math": math, "re": re, "TODAY": today,
                "period": lambda **p: resolve({k: v for k, v in p.items() if v is not None}, today, cal),
                "__builtins__": SAFE_BUILTINS})
    if env["lines"] is not None and "_d" not in env["lines"]:
        env["lines"]["_d"] = pd.to_datetime(pd.Series(env["lines"]["date"], index=env["lines"].index), errors="coerce")
    if env["orders"] is not None and "_d" not in env["orders"]:
        env["orders"]["_d"] = pd.to_datetime(pd.Series(env["orders"]["date"], index=env["orders"].index), errors="coerce")
    has_alarm = hasattr(signal, "SIGALRM")
    old = None
    if has_alarm:
        try:
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(timeout_s)
        except ValueError:  # not in main thread: no alarm available
            old = None
    try:
        exec(compile(code, "<generated>", "exec"), env)  # noqa: S102 - restricted namespace, see FORBIDDEN
    finally:
        if has_alarm and old is not None:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    if "result" not in env:
        raise ValueError("code did not set `result`")
    return env["result"]


def parse(text: str):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None
