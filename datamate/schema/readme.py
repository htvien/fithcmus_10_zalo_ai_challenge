"""Đọc README.md của doanh nghiệp thành dữ liệu có cấu trúc.

README có chất lượng rất khác nhau (từ từ điển dữ liệu đầy đủ đến gần như trống) nên mọi trường
đều là TÙY CHỌN; mọi thứ thiếu sẽ do heuristic/LLM bù ở bước sau.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from ..text import fold


@dataclass
class ReadmeInfo:
    raw: str = ""
    # {tên_file_hoặc_bảng (fold): {tên_cột (fold): mô tả gốc}}
    column_docs: dict = field(default_factory=dict)
    # [(tên_hàng, đơn_vị_lớn, hệ_số, đơn_vị_cơ_bản|None)]
    conversions: list = field(default_factory=list)
    data_until: Optional[date] = None
    notes: list = field(default_factory=list)      # các gạch đầu dòng mục "Quy ước" (giữ nguyên cho LLM đọc)

    def doc_for(self, table_name: str, col: str) -> str | None:
        """Tra mô tả cột. table_name dạng 'file.xlsx::sheet' hoặc 'file.csv'."""
        fcol = fold(col)
        keys = {fold(table_name.split("::")[0]), fold(table_name), fold(table_name.split("::")[-1])}
        for k in keys:
            d = self.column_docs.get(k)
            if d and fcol in d:
                return d[fcol]
        # README đôi khi dùng `bang.cot` (sqlite): tra theo bảng đã gộp
        for k, d in self.column_docs.items():
            if fcol in d and any(k.startswith(x) or x.startswith(k) for x in keys if x):
                return d[fcol]
        return None


_HDR = re.compile(r"^#{2,3}\s*(.+)$")
_COLDOC = re.compile(r"^\s*-\s+\*\*(.+?)\*\*\s*:\s*(.+)$")
_CONV = re.compile(r"^\s*-\s+(.+?):\s*1\s+(.+?)\s*=\s*(\d+(?:[.,]\d+)?)\s+(.+?)\s*$")
_UNTIL = re.compile(r"(?:đến hết|den het|đến|den)\s+(\d{1,2})/(\d{1,2})/(20\d{2})", re.I)


def parse_readme(text: str) -> ReadmeInfo:
    info = ReadmeInfo(raw=text or "")
    if not text:
        return info
    cur_table: str | None = None
    in_notes = False
    for line in text.splitlines():
        h = _HDR.match(line)
        if h:
            title = h.group(1)
            m = re.search(r"Cột trong\s+`?([^`]+)`?", title, re.I)
            cur_table = fold(m.group(1)) if m else None
            in_notes = bool(re.search(r"quy ước|quy uoc|lưu ý|ghi chú", title, re.I))
            continue
        m = _CONV.match(line)
        if m and "=" in line:
            try:
                info.conversions.append((m.group(1).strip(), m.group(2).strip(), float(m.group(3).replace(",", ".")),
                                         m.group(4).strip()))
            except ValueError:
                pass
            continue
        m = _COLDOC.match(line)
        if m and cur_table:
            info.column_docs.setdefault(cur_table, {})[fold(m.group(1))] = m.group(2).strip()
            continue
        if in_notes and line.strip().startswith("-"):
            info.notes.append(line.strip("- ").strip())
        u = _UNTIL.search(line)
        if u and info.data_until is None and ("dữ liệu" in line.lower() or "du lieu" in fold(line)):
            try:
                info.data_until = date(int(u.group(3)), int(u.group(2)), int(u.group(1)))
            except ValueError:
                pass
    return info
