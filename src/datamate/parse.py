"""Per-cell value parsers. Every function returns None when the cell cannot be parsed;
callers decide whether that is acceptable. No function raises on bad input."""
from __future__ import annotations

import datetime as dt
import math
import re

from .text import fold

_EXCEL_EPOCH = dt.date(1899, 12, 30)
SERIAL_LO, SERIAL_HI = 36000, 55000  # Excel serial range we accept as dates (1998..2050)


def is_blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() in ("", "nan", "NaN", "None", "NaT"):
        return True
    try:
        import pandas as pd
        if v is pd.NaT:
            return True
    except Exception:  # pragma: no cover
        pass
    return False


# ---------------------------------------------------------------- numbers / money
_TR = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(tr|trieu|m)\s*(\d*)$")
_K = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(k|nghin|ngan)$")
_PLAIN = re.compile(r"^-?[\d.,\s]+$")


def _plain_number(s: str):
    s = s.replace(" ", "")
    if not s or s in "-.,":
        return None
    neg = s.startswith("-")
    s = s.lstrip("-")
    if "," in s and "." in s:  # both separators: the last one is the decimal point
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        parts = s.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0] not in ("", "0")):
            # thousands separator(s): 84,000 / 105.000 / 1.234.567
            if all(len(p) == 3 for p in parts[1:]):
                s = "".join(parts)
            else:
                return None
        else:
            s = parts[0] + "." + parts[1]
    try:
        x = float(s)
    except ValueError:
        return None
    return -x if neg else x


def to_number(v):
    """Parse money / numbers: 84,000  105.000  7.000đ  1386k  3,1tr  1tr440  19tr990  129 000  10,000.0000."""
    if is_blank(v):
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    s = fold(v).replace("vnd", "").replace("dong", "").strip()
    s = re.sub(r"(?<=\d)\s*d$", "", s).strip()  # 7.000đ -> folded 'd'
    if not s:
        return None
    m = _TR.match(s)
    if m:
        num, _, tail = m.groups()
        if tail:  # 1tr440 = 1.440.000 ; 3tr7 = 3.700.000
            if "." in num or "," in num:
                return None
            return float(num + "." + tail) * 1e6
        return float(num.replace(",", ".")) * 1e6
    m = _K.match(s)
    if m:
        return float(m.group(1).replace(",", ".")) * 1e3
    if _PLAIN.match(s):
        return _plain_number(s)
    return None


_QTY = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*([^\d\s].*)?$")


def to_qty(v):
    """'2 cái' -> (2.0, 'cái'); 3 -> (3.0, None)."""
    if is_blank(v):
        return None, None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v), None
    s = str(v).strip()
    m = _QTY.match(s)
    if not m:
        return None, None
    n = m.group(1).replace(",", ".")
    try:
        x = float(n)
    except ValueError:
        return None, None
    unit = m.group(2).strip() if m.group(2) else None
    return x, unit


# ---------------------------------------------------------------- dates
_VN = re.compile(r"^(\d{1,2})\s*thg\s*(\d{1,2})(?:\s*,?\s*(\d{4}))?$")
_DMY = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
_YMD = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?)?$")
_DM = re.compile(r"^(\d{1,2})[/-](\d{1,2})$")
_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")


def _mk(y, m, d, H=0, M=0, S=0):
    try:
        y = int(y)
        if y < 100:
            y += 2000
        return dt.datetime(y, int(m), int(d), int(H or 0), int(M or 0), int(S or 0))
    except (ValueError, TypeError):
        return None


def to_datetime(v, year_hint: int | None = None):
    """Parse any of the observed date encodings to datetime (time 00:00 if absent)."""
    if is_blank(v):
        return None
    if isinstance(v, dt.datetime):
        return v.replace(tzinfo=None) if v.tzinfo else v
    if isinstance(v, dt.date):
        return dt.datetime(v.year, v.month, v.day)
    if hasattr(v, "to_pydatetime"):
        try:
            return v.to_pydatetime()
        except Exception:
            return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if SERIAL_LO <= v <= SERIAL_HI:
            d = dt.datetime.combine(_EXCEL_EPOCH, dt.time()) + dt.timedelta(days=float(v))
            return d.replace(microsecond=0)
        return None
    s = str(v).strip()
    f = fold(s)
    m = _YMD.match(f)
    if m:
        return _mk(*m.groups())
    m = _DMY.match(f)
    if m:
        d, mo, y, H, M, S = m.groups()
        return _mk(y, mo, d, H, M, S)
    m = _VN.match(f)
    if m:
        d, mo, y = m.groups()
        if y is None and year_hint is None:
            return None
        return _mk(y or year_hint, mo, d)
    m = _DM.match(f)
    if m and year_hint:
        return _mk(year_hint, m.group(2), m.group(1))
    if re.fullmatch(r"\d{5}(\.\d+)?", f):
        return to_datetime(float(f))
    return None


def to_date(v, year_hint: int | None = None):
    x = to_datetime(v, year_hint)
    return x.date() if x else None


def to_time(v):
    """Return (hour, minute) from a time-like or datetime-like cell."""
    if is_blank(v):
        return None
    if isinstance(v, dt.datetime):
        return v.hour, v.minute
    if isinstance(v, dt.time):
        return v.hour, v.minute
    s = str(v).strip()
    m = _TIME.match(s)
    if m:
        return int(m.group(1)), int(m.group(2))
    x = to_datetime(v)
    if x is not None and (x.hour or x.minute or x.second):
        return x.hour, x.minute
    return None


def to_bool(v):
    if is_blank(v):
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    f = fold(v)
    if f in ("true", "1", "co", "x", "yes", "ke don", "y"):
        return True
    if f in ("false", "0", "khong", "no", "n"):
        return False
    return None
