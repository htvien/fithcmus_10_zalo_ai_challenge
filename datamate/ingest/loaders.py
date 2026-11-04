"""Nạp dữ liệu thô của MỘT doanh nghiệp -> `Business` (các `RawTable` toàn chuỗi, chưa ép kiểu).

Xử lý các bẩn đã thấy trong dataset:
  * file có dòng tiêu đề phụ ("SỔ CHI PHÍ CỬA HÀNG", "Kỳ báo cáo: ...") trước header thật
  * header 2 tầng (hàng nhóm "Hàng | Tiền | Đơn" rồi mới tới tên cột)
  * 1 file xlsx = nhiều sheet theo tháng ("Thang 02 2025") -> năm của sheet (rulebook §8)
  * csv nhiều encoding; sqlite nhiều bảng
  * dòng tổng cộng ở cuối sheet
KHÔNG ép kiểu ở đây: việc đó thuộc schema/canon.py (cần biết vai trò từng cột).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from ..text import fold
from .clean import parse_number, parse_datetime

try:  # nhanh gấp ~12 lần openpyxl
    import python_calamine  # noqa: F401
    _XL_ENGINE = "calamine"
except Exception:  # pragma: no cover
    _XL_ENGINE = "openpyxl"


@dataclass
class RawTable:
    name: str                       # "file.xlsx::sheet" | "file.csv" | "pos.sqlite::table"
    file: str
    sheet: Optional[str]
    df: pd.DataFrame                # dtype=object, cột là str duy nhất
    year_hint: Optional[int] = None
    header_row: int = 0
    group_labels: dict = field(default_factory=dict)   # {tên cột: nhãn nhóm} nếu header 2 tầng
    notes: list = field(default_factory=list)          # dòng tiêu đề phụ đã bỏ

    @property
    def columns(self) -> list[str]:
        return list(self.df.columns)


@dataclass
class Business:
    id: str
    root: Path
    readme: str
    tables: dict[str, RawTable]

    def summary(self) -> str:
        lines = [f"{self.id}: {len(self.tables)} bảng"]
        for n, t in self.tables.items():
            lines.append(f"  - {n} [{len(t.df)}x{t.df.shape[1]}] year={t.year_hint} hdr@{t.header_row}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- header
def _is_texty(v) -> bool:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return False
    s = str(v).strip()
    if not s:
        return False
    if pd.notna(parse_number(s)):
        return False
    if pd.notna(parse_datetime(s)):
        return False
    return True


def detect_header(raw: pd.DataFrame, scan: int = 25) -> int:
    """Chỉ số dòng header thật = dòng ĐẦU TIÊN gần như đủ ô và toàn là chữ (không phải số/ngày)."""
    head = raw.iloc[:scan]
    nn = head.notna().sum(axis=1).tolist()
    maxw = max(nn) if nn else 0
    if maxw == 0:
        return 0
    for i, w in enumerate(nn):
        if w >= max(2, 0.6 * maxw):
            row = head.iloc[i]
            cells = [c for c in row if pd.notna(c) and str(c).strip() != ""]
            if cells and all(_is_texty(c) for c in cells):
                # dòng kế tiếp phải có dữ liệu (không phải thêm 1 dòng chữ y hệt)
                return i
    return int(next((i for i, w in enumerate(nn) if w == maxw), 0))


def _dedupe(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for j, c in enumerate(cols):
        c = (c or "").strip() or f"col_{j}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        out.append(c)
    return out


_TOTAL_RX = re.compile(r"^(tong|cong|total|subtotal|tong cong)\b")


def subtotal_mask(body: pd.DataFrame) -> pd.Series:
    """Dòng TỔNG PHỤ ("Tổng ngày 01/04", "TỔNG NGÀY 01/02", "Tổng tháng 6/2026", "Tổng cộng") xen giữa dữ liệu.
    Bẫy thật của dataset: nếu giữ lại (hoặc fill-down mã đơn) doanh thu bị phình 2-3 lần.
    Quy tắc: BẤT KỲ ô chữ nào (so khớp sau `fold`, nên 'ổ'/'ô' hay hoa/thường đều bắt được) bắt đầu bằng
    'tổng/cộng/total' và dòng có ít ô dữ liệu (<= 40% số cột, tối thiểu 3)."""
    few = body.notna().sum(axis=1) <= max(3, 0.4 * body.shape[1])
    hit = pd.Series(False, index=body.index)
    for c in body.columns:
        col = body[c]
        if col.dtype != object:
            continue
        u = [v for v in pd.unique(col.dropna()) if isinstance(v, str) and len(v) <= 40]
        bad = {v for v in u if _TOTAL_RX.match(fold(v))}
        if bad:
            hit |= col.isin(bad)
    return hit & few


def frame_from_raw(raw: pd.DataFrame, name: str, file: str, sheet: str | None) -> RawTable:
    raw = raw.dropna(how="all").dropna(how="all", axis=1).reset_index(drop=True)
    if raw.empty:
        return RawTable(name, file, sheet, pd.DataFrame(), None, 0)
    h = detect_header(raw)
    notes = [" | ".join(str(c) for c in raw.iloc[i] if pd.notna(c)) for i in range(h)]
    # header 2 tầng: dòng ngay trên header thưa (nhãn nhóm), header đầy đủ
    group_labels: dict = {}
    if h >= 1:
        above = raw.iloc[h - 1]
        if (above.notna().sum() <= 0.5 * raw.iloc[h].notna().sum() and above.notna().sum() >= 2
                and not any(":" in str(v) for v in above if pd.notna(v))):
            cur = None
            for j, v in enumerate(above):
                if pd.notna(v):
                    cur = str(v).strip()
                group_labels[j] = cur
            notes = notes[:-1]
    cols = _dedupe([str(c).strip() if pd.notna(c) else "" for c in raw.iloc[h]])
    body = raw.iloc[h + 1:].copy()
    body.columns = cols
    body = body.dropna(how="all")
    n_sub = int(subtotal_mask(body).sum())
    body = body[~subtotal_mask(body)].reset_index(drop=True)
    if n_sub:
        notes.append(f"dropped {n_sub} subtotal rows")
    gl = {cols[j]: g for j, g in group_labels.items() if j < len(cols) and g}
    ym = re.search(r"(20\d{2})", f"{sheet or ''} {Path(file).stem}")
    return RawTable(name, file, sheet, body, int(ym.group(1)) if ym else None, h, gl, notes)


# ----------------------------------------------------------------------------- readers
def _read_csv(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                first = f.readline()
            sep = max([",", ";", "\t", "|"], key=first.count)
            return pd.read_csv(path, header=None, dtype=object, encoding=enc, sep=sep, keep_default_na=False,
                               na_values=[""], on_bad_lines="skip")
        except Exception as e:  # noqa
            last = e
    raise last  # type: ignore[misc]


def load_file(path: Path) -> list[RawTable]:
    ext = path.suffix.lower()
    out: list[RawTable] = []
    if ext == ".csv":
        out.append(frame_from_raw(_read_csv(path), path.name, path.name, None))
    elif ext in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object, engine=_XL_ENGINE)
        for sh, raw in sheets.items():
            out.append(frame_from_raw(raw, f"{path.name}::{sh}", path.name, str(sh)))
    elif ext in (".sqlite", ".db", ".sqlite3"):
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        names = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
        for n in names:
            df = pd.read_sql_query(f'select * from "{n}"', con).astype(object)
            df.columns = [str(c) for c in df.columns]
            out.append(RawTable(f"{path.name}::{n}", path.name, n, df, None, 0))
        con.close()
    return [t for t in out if not t.df.empty]


def load_business(root: str | Path, business_id: str | None = None) -> Business:
    root = Path(root)
    readme = ""
    rp = root / "README.md"
    if rp.exists():
        readme = rp.read_text(encoding="utf8", errors="ignore")
    tables: dict[str, RawTable] = {}
    for p in sorted(root.iterdir()):
        if p.name.lower() == "readme.md" or p.is_dir():
            continue
        for t in load_file(p):
            tables[t.name] = t
    return Business(business_id or root.name, root, readme, tables)


# ----------------------------------------------------------------------------- hợp nhất bảng cùng schema
def union_same_schema(biz: Business) -> dict[str, pd.DataFrame]:
    """Gộp các sheet/file có CÙNG tập cột (vd 12 sheet tháng, SoBanHang_1 + SoBanHang_2026) thành 1 bảng logic.
    Thêm cột `__sheet`, `__year` (năm của sheet — dùng cho ngày không ghi năm) và `__file`."""
    groups: dict[tuple, list[RawTable]] = {}
    for t in biz.tables.values():
        groups.setdefault(tuple(sorted(fold(c) for c in t.columns)), []).append(t)
    out: dict[str, pd.DataFrame] = {}
    for key, ts in groups.items():
        base = ts[0]
        parts = []
        for t in ts:
            d = t.df.copy()
            d["__file"], d["__sheet"], d["__year"] = t.file, t.sheet, t.year_hint
            parts.append(d)
        name = base.name if len(ts) == 1 else f"{Path(base.file).stem}+{len(ts)}parts"
        out[name] = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return out
