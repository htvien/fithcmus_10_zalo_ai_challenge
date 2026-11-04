"""Parser số tiền / ngày tháng / số lượng cho dữ liệu "bẩn" kiểu Việt Nam.

Các dạng thật đã gặp trong dataset:
  tiền : '55.000đ', '39k', '1,500.0000', '-53.500đ', '84,000', '2.5tr', 42000, 1500.0
  ngày : datetime, serial Excel 45717, '01/02/2025', '2025-03-01 06:02:07', '1 thg 3 2025',
         '01/02' (+năm của sheet, rulebook §8)
Có bản vectorised dùng unique-mapping để nhanh với ~300k dòng.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

_NUM_DOT_THOUSANDS = re.compile(r"^-?\d{1,3}(\.\d{3})+$")
_NUM_COMMA_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
_NUM_PLAIN = re.compile(r"^-?\d+([.,]\d+)?$")


def parse_number(x: Any) -> float:
    """Trả float (NaN nếu không đọc được). Xử lý hậu tố k/tr, 'đ', '%', phân tách nghìn '.' hoặc ','."""
    if x is None:
        return float("nan")
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().lower()
    if not s or s in {"nan", "none", "null", "-", "n/a"}:
        return float("nan")
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1]
    s = (s.replace("\u00a0", " ").replace("₫", "").replace("vnđ", "").replace("vnd", "")
          .replace("đ", "").replace("%", "").replace(" ", ""))
    m = re.fullmatch(r"(-?[\d.,]+)(k|tr|triệu|trieu|tỷ|ty)?", s)
    if not m:
        return float("nan")
    body, suf = m.group(1), m.group(2)
    mult = {"k": 1e3, "tr": 1e6, "triệu": 1e6, "trieu": 1e6, "tỷ": 1e9, "ty": 1e9}.get(suf, 1.0)
    if suf and ("," in body) != ("." in body):
        body = body.replace(",", ".")          # '11,067tr' / '2.5tr': có hậu tố k/tr/tỷ => dấu phân cách là THẬP PHÂN
    elif _NUM_DOT_THOUSANDS.match(body):
        body = body.replace(".", "")
    elif _NUM_COMMA_THOUSANDS.match(body):
        body = body.replace(",", "")
    elif _NUM_PLAIN.match(body):
        body = body.replace(",", ".")
    else:  # dạng lẫn '1.234,56' (VN) hoặc '1,234.56' (US)
        if body.rfind(",") > body.rfind("."):
            body = body.replace(".", "").replace(",", ".")
        else:
            body = body.replace(",", "")
    try:
        v = float(body) * mult
    except ValueError:
        return float("nan")
    return -v if neg else v


def to_number_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    u = pd.unique(s.astype(object))
    mp = {k: parse_number(k) for k in u}
    return s.map(mp).astype(float)


_EXCEL_EPOCH = datetime(1899, 12, 30)
_RX_DMY = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
_RX_YMD = re.compile(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?")
_RX_VN = re.compile(r"^(\d{1,2})\s*(?:thg|thang|tháng)\s*(\d{1,2})[\s,]+(\d{4})$", re.I)
_RX_DM = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})$")


def parse_datetime(x: Any, year_hint: int | None = None) -> pd.Timestamp:
    """Trả Timestamp (giữ giờ nếu nguồn có giờ) hoặc NaT."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return pd.NaT
    if isinstance(x, (pd.Timestamp, datetime)):
        return pd.Timestamp(x)
    if isinstance(x, date):
        return pd.Timestamp(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
        if 20000 < v < 80000:  # serial Excel
            return pd.Timestamp(_EXCEL_EPOCH + timedelta(days=v))
        return pd.NaT
    s = str(x).strip()
    if not s or s.lower() in {"nan", "nat", "none"}:
        return pd.NaT
    if re.fullmatch(r"\d{5}(\.\d+)?", s):
        return parse_datetime(float(s))
    m = _RX_YMD.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh, mi, ss = (int(m.group(4) or 0), int(m.group(5) or 0), int(m.group(6) or 0))
        try:
            return pd.Timestamp(y, mo, d, hh, mi, ss)
        except ValueError:
            return pd.NaT
    m = _RX_DMY.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        hh, mi, ss = (int(m.group(4) or 0), int(m.group(5) or 0), int(m.group(6) or 0))
        try:
            return pd.Timestamp(y, mo, d, hh, mi, ss)
        except ValueError:
            return pd.NaT
    m = _RX_VN.match(s)
    if m:
        try:
            return pd.Timestamp(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return pd.NaT
    m = _RX_DM.match(s)
    if m and year_hint:  # rulebook §8: ngày không ghi năm -> năm của sheet
        try:
            return pd.Timestamp(year_hint, int(m.group(2)), int(m.group(1)))
        except ValueError:
            return pd.NaT
    return pd.NaT


def to_datetime_series(s: pd.Series, year_hint: int | None = None) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    u = pd.unique(s.astype(object))
    mp = {k: parse_datetime(k, year_hint) for k in u}
    return pd.to_datetime(s.map(mp), errors="coerce")


def money_to_int(v: float) -> int:
    """Làm tròn tiền về đồng, nửa đồng làm tròn LÊN (rulebook §3, §9)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        raise ValueError("NaN money")
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def round2(v: float) -> float:
    """Làm tròn 2 chữ số thập phân (half-up), đối xứng với số âm."""
    q = math.floor(abs(v) * 100 + 0.5 + 1e-9) / 100
    return q if v >= 0 else -q


_QTY_RX = re.compile(r"^\s*(-?[\d.,]+)\s*([^\d\s].*)?$")


def parse_quantity(x: Any) -> tuple[float, str | None]:
    """'1 lon' -> (1.0, 'lon'); '2,5 kg' -> (2.5, 'kg'); 3 -> (3.0, None)."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x), None
    s = str(x).strip() if x is not None else ""
    m = _QTY_RX.match(s)
    if not m:
        return float("nan"), None
    num = parse_number(m.group(1))
    unit = m.group(2).strip() if m.group(2) else None
    return num, unit
