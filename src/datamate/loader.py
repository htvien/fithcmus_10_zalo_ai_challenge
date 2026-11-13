"""Read every data file of a business (csv / xlsx / sqlite) into raw tables.

Each raw table keeps its cells as Python objects (no type coercion here) and records
provenance (file, sheet) and a year/month hint taken from the sheet or file name, which
RB §8 needs for dates written without a year."""
from __future__ import annotations

import os
import re
import sqlite3
import warnings
from dataclasses import dataclass, field

import pandas as pd

from .parse import is_blank, to_datetime, to_number
from .text import fold

warnings.filterwarnings("ignore")


@dataclass
class RawTable:
    name: str            # "<file>:<sheet>"
    file: str
    sheet: str
    df: pd.DataFrame     # header applied, object dtype
    year_hint: int | None = None
    month_hint: int | None = None
    header_row: int = 0
    meta: dict = field(default_factory=dict)


def _period_hint(*names: str):
    y = m = None
    for n in names:
        f = fold(n)
        my = re.search(r"(?<!\d)(\d{1,2})[._\- ](20\d{2})(?!\d)", f) or re.search(r"(?:t|thang|th)\s*(\d{1,2})[._\- ]?(20\d{2})", f)
        if my:
            m, y = int(my.group(1)), int(my.group(2))
            if 1 <= m <= 12:
                return y, m
        yy = re.search(r"(?<!\d)(20\d{2})(?!\d)", f)
        if yy and y is None:
            y = int(yy.group(1))
    return y, None


def _cell_kind(v) -> str:
    if is_blank(v):
        return "blank"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return "num"
    if not isinstance(v, str):
        return "other"
    s = v.strip()
    if to_number(s) is not None or to_datetime(s) is not None:
        return "num"
    if len(s) > 60:
        return "long"
    return "text"


def find_header(rows: list[list], scan: int = 12) -> int:
    best, bi = None, 0
    for i, r in enumerate(rows[:scan]):
        kinds = [_cell_kind(c) for c in r]
        txt = kinds.count("text")
        num = kinds.count("num") + kinds.count("other")
        score = txt - 2 * num
        if txt >= 2 and (best is None or score > best):
            best, bi = score, i
    return bi


_TOTAL = re.compile(r"^(tong cong|tong ngay|tong thang|tong so|tong ky|tong tuan|tong|cong|total|subtotal|sum)"
                    r"(\s+(ngay|thang|tuan|\d|cong|ky|nam)|\s*$|\s*:)")


def is_total_row(r) -> bool:
    """Interleaved subtotal rows of report exports ('Tổng ngày 01/04', 'Tổng tháng 10/2025', 'Cộng')."""
    cells = [c for c in r if not is_blank(c)]
    if not cells or len(cells) > max(3, len(r) // 3):
        return False
    return any(isinstance(c, str) and _TOTAL.match(fold(c)) for c in cells)


def _frame_from_rows(rows: list[list], header_idx: int) -> pd.DataFrame:
    hdr = rows[header_idx] if rows else []
    width = max([len(r) for r in rows[header_idx: header_idx + 200]] + [len(hdr)]) if rows else 0
    names, seen = [], {}
    for j in range(width):
        h = hdr[j] if j < len(hdr) else None
        n = str(h).strip() if not is_blank(h) else f"_col{j}"
        if n in seen:
            seen[n] += 1
            n = f"{n}__{seen[n]}"
        else:
            seen[n] = 0
        names.append(n)
    body = []
    hdr_f = [fold(x) for x in names]
    for r in rows[header_idx + 1:]:
        r = list(r) + [None] * (width - len(r))
        if all(is_blank(c) for c in r):
            continue
        # repeated header row inside the sheet
        same = sum(1 for a, b in zip(r, hdr_f) if not is_blank(a) and fold(a) == b)
        if same >= max(2, len(hdr_f) // 2):
            continue
        if is_total_row(r):
            continue
        body.append(r[:width])
    df = pd.DataFrame(body, columns=names, dtype=object)
    # drop fully empty unnamed columns
    drop = [c for c in df.columns if c.startswith("_col") and df[c].map(is_blank).all()]
    return df.drop(columns=drop)


def _read_csv(path: str) -> list[list]:
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding=enc,
                             sep=None, engine="python")
            return df.values.tolist()
        except UnicodeDecodeError:
            continue
        except Exception:
            try:
                df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding=enc)
                return df.values.tolist()
            except Exception:
                continue
    return []


LOAD_ERRORS: list[str] = []      # file-level read errors of this process (reported in run_info.json)
EXCEL_ENGINE: dict = {"used": set()}


def _read_excel(path: str) -> dict:
    """{sheet: list of rows}. python-calamine when available (fast), else openpyxl (pure Python).
    A missing optional engine must never silently drop a workbook."""
    try:
        import python_calamine  # noqa: F401
        sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object, engine="calamine")
        EXCEL_ENGINE["used"].add("calamine")
        return {sh: raw.where(pd.notna(raw), None).values.tolist() for sh, raw in sheets.items()}
    except ImportError:
        pass
    except Exception as e:  # corrupt for calamine -> try openpyxl before giving up
        LOAD_ERRORS.append(f"calamine failed on {os.path.basename(path)}: {e!r}; retrying with openpyxl")
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = {}
    try:
        for ws in wb.worksheets:
            out[ws.title] = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()
    EXCEL_ENGINE["used"].add("openpyxl")
    return out


def load_business(biz_dir: str) -> tuple[list[RawTable], str]:
    """Return (tables, readme_text)."""
    tables: list[RawTable] = []
    readme = ""
    for fn in sorted(os.listdir(biz_dir)):
        path = os.path.join(biz_dir, fn)
        low = fn.lower()
        if low.endswith(".md"):
            with open(path, encoding="utf-8", errors="replace") as f:
                readme += f.read() + "\n"
            continue
        try:
            if low.endswith(".csv"):
                rows = _read_csv(path)
                h = find_header(rows)
                y, m = _period_hint(fn)
                tables.append(RawTable(f"{fn}:", fn, "", _frame_from_rows(rows, h), y, m, h))
            elif low.endswith((".xlsx", ".xlsm", ".xls")):
                for sh, rows in _read_excel(path).items():
                    if not rows:
                        continue
                    h = find_header(rows)
                    y, m = _period_hint(str(sh), fn)
                    tables.append(RawTable(f"{fn}:{sh}", fn, str(sh), _frame_from_rows(rows, h), y, m, h,
                                           {"preamble": [[c for c in r if not is_blank(c)] for r in rows[:h]]}))
            elif low.endswith((".sqlite", ".db", ".sqlite3")):
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    names = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
                    for t in names:
                        cur = con.execute(f'select * from "{t}"')
                        cols = [d[0] for d in cur.description]
                        df = pd.DataFrame(cur.fetchall(), columns=cols, dtype=object)
                        tables.append(RawTable(f"{fn}:{t}", fn, t, df))
                finally:
                    con.close()
        except Exception as e:  # a broken file must not stop the business, but it must be visible
            LOAD_ERRORS.append(f"{os.path.basename(biz_dir)}/{fn}: {e!r}")
            tables.append(RawTable(f"{fn}:ERROR", fn, "", pd.DataFrame(), meta={"error": repr(e)}))
    return tables, readme
