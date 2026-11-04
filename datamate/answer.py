"""Kiểu đáp án và định dạng dòng submission.

Rulebook §9: "Mỗi type có một format duy nhất; sai format là sai" — nên mọi đáp án đi qua
`Answer.to_row()` / `validate_row()` TRƯỚC khi ghi ra submission.jsonl.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

import numpy as np

from .ingest.clean import money_to_int, round2

TYPES = ("number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain")


@dataclass
class Answer:
    type: str
    value: Any = None
    reason: Optional[str] = None
    confidence: Optional[float] = None          # dùng cho abstain/hiệu chỉnh, KHÔNG ghi ra submission
    meta: dict = field(default_factory=dict)    # nhật ký (plan, code, ...) -> /result/logs

    # ---- factory
    @staticmethod
    def number(v: float, money: Optional[bool] = None) -> "Answer":
        """Mọi number trong dữ liệu chuẩn đều là số nguyên (half-up) kể cả bình quân/trung bình (Rulebook §3, §9)."""
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            return Answer("abstain", reason="NaN/inf")
        v = float(v)
        return Answer("number", money_to_int(v))

    @staticmethod
    def percent(v: float) -> "Answer":
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            return Answer("abstain", reason="NaN/inf percent")
        val = float(v)
        # Sửa lỗi phổ biến: code-gen ra tỉ lệ thô dạng ratio [0, 1) nhưng quên nhân 100
        # (vd: (b-a)/a = -0.0315 -> mong đợi là -3.15%). Trong tập train, tỉ lệ % nhỏ nhất > 0 là 0.11.
        if 0 < abs(val) < 0.10:
            val *= 100.0
        return Answer("percent", round2(val))

    @staticmethod
    def string(s: str) -> "Answer":
        return Answer("string", str(s))

    @staticmethod
    def date_(d) -> "Answer":
        if isinstance(d, str):
            return Answer("date", d)  # đã 'YYYY-MM-DD' hoặc 'YYYY-MM'
        return Answer("date", d.isoformat() if isinstance(d, date) else str(d)[:10])

    @staticmethod
    def boolean(b: bool) -> "Answer":
        return Answer("boolean", bool(b))

    @staticmethod
    def list_(items: list) -> "Answer":
        return Answer("list", [_py_cell(x) for x in items])

    @staticmethod
    def table(columns: list[str], rows: list[list]) -> "Answer":
        clean_rows = []
        for r in rows:
            if isinstance(r, (list, tuple)):
                clean_rows.append([_py_cell(c) for c in r])
        return Answer("table", {"columns": [str(c) for c in columns], "rows": clean_rows})

    @staticmethod
    def unanswerable(reason: str = "") -> "Answer":
        return Answer("unanswerable", reason=reason or None)

    @staticmethod
    def abstain(reason: str = "") -> "Answer":
        return Answer("abstain", reason=reason or None)

    # ---- ghi submission
    def to_row(self, qid: str) -> dict:
        if self.type == "abstain":
            return {"id": qid, "type": "abstain"}
        if self.type == "unanswerable":
            row = {"id": qid, "type": "unanswerable"}
            if self.reason:
                row["reason"] = str(self.reason)  # reason PHẢI là chuỗi (rulebook §7)
            return row
        if self.type == "table":
            val = self.value if isinstance(self.value, dict) else {}
            cols = [str(c) for c in val.get("columns", [])]
            rows = [[_py_cell(c) for c in r] for r in val.get("rows", [])]
            return {"id": qid, "type": "table", "answer": {"columns": cols, "rows": rows}}
        if self.type == "list":
            val = self.value if isinstance(self.value, (list, tuple)) else []
            return {"id": qid, "type": "list", "answer": [_py_cell(x) for x in val]}
        return {"id": qid, "type": self.type, "answer": _py(self.value)}


def _py_cell(c: Any) -> Any:
    """Ép kiểu ô trong table/list thành giá trị nguyên thuỷ (primitive: int/float/str/bool),
    bóc tách triệt để các wrapper nội bộ như Answer, dict {'type': ..., 'value': ...}."""
    if c is None:
        return ""
    if isinstance(c, Answer):
        c = c.value
    if isinstance(c, dict):
        if "value" in c:
            c = c["value"]
        elif "answer" in c:
            c = c["answer"]
        else:
            # Nếu là dict rỗng hoặc dict khác
            c = str(c)
    if isinstance(c, (np.integer,)):
        return int(c)
    if isinstance(c, (np.floating, float)):
        c = float(c)
        if math.isnan(c) or math.isinf(c):
            return 0
        return int(c) if c.is_integer() else round2(c)
    if isinstance(c, (np.bool_, bool)):
        return bool(c)
    if hasattr(c, "isoformat"):
        return c.isoformat()[:10]
    if type(c).__name__ == "Period" or hasattr(c, "strftime"):
        return str(c)
    return c


def _py(x):
    """numpy/pandas -> python thuần, số nguyên-hoá nếu là số nguyên."""
    if isinstance(x, Answer):
        return _py(x.value)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return int(x) if x.is_integer() else x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (list, tuple)):
        return [_py(i) for i in x]
    if isinstance(x, dict):
        if "type" in x and "value" in x:
            return _py_cell(x)
        return {k: _py(v) for k, v in x.items()}
    if hasattr(x, "isoformat"):
        return x.isoformat()[:10]
    if type(x).__name__ == "Period" or hasattr(x, "strftime"):
        return str(x)
    return x


def validate_row(row: dict) -> list[str]:
    """Trả danh sách lỗi format (rỗng = hợp lệ). Dùng trong CI và trước khi nộp."""
    errs: list[str] = []
    t = row.get("type")
    if t not in TYPES:
        return [f"type không hợp lệ: {t}"]
    if t == "abstain":
        return errs
    if t == "unanswerable":
        if "reason" in row and not isinstance(row["reason"], str):
            errs.append("reason phải là chuỗi")
        return errs
    a = row.get("answer", None)
    if t in ("number", "percent"):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            errs.append(f"{t} phải là JSON number, nhận {type(a).__name__}")
        elif isinstance(a, float) and (math.isnan(a) or math.isinf(a)):
            errs.append("NaN/inf")
    elif t == "string":
        if not isinstance(a, str) or not a.strip():
            errs.append("string rỗng/không phải chuỗi")
    elif t == "date":
        import re
        if not (isinstance(a, str) and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", a)):
            errs.append("date phải 'YYYY-MM-DD' hoặc 'YYYY-MM'")
    elif t == "boolean":
        if not isinstance(a, bool):
            errs.append("boolean phải true/false")
    elif t == "list":
        if not isinstance(a, list):
            errs.append("list phải là mảng JSON")
        elif any(isinstance(i, (list, dict)) for i in a):
            errs.append("phần tử list phải là số hoặc chuỗi")
    elif t == "table":
        if not (isinstance(a, dict) and isinstance(a.get("columns"), list) and isinstance(a.get("rows"), list)):
            errs.append("table phải {'columns': [...], 'rows': [[...]]}")
        else:
            n = len(a["columns"])
            for r in a["rows"]:
                if (not isinstance(r, list)) or len(r) != n:
                    errs.append("mỗi dòng của table phải là mảng có đúng số cột")
                    break
                if any(isinstance(c, (dict, list)) for c in r):
                    errs.append("mỗi ô trong dòng table phải là giá trị nguyên thuỷ (không được là object hoặc mảng)")
                    break
    return errs


def validate_answer(type_name: str, value: Any) -> tuple[bool, str]:
    """Kiểm tra cấu trúc và tính hợp lệ của đáp án ứng viên ngay khi tạo.
    Trả về (is_valid, error_reason)."""
    import re
    if type_name not in TYPES:
        return False, f"loại không hợp lệ: {type_name}"
    if type_name in ("abstain", "unanswerable"):
        return True, ""
    if value is None:
        return False, "giá trị rỗng (None)"
    if type_name in ("number", "percent"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"{type_name} không phải là số"
        if math.isnan(value) or math.isinf(value):
            return False, "giá trị NaN/inf"
        return True, ""
    if type_name == "string":
        if not isinstance(value, str) or not value.strip():
            return False, "chuỗi rỗng hoặc không phải str"
        return True, ""
    if type_name == "boolean":
        return isinstance(value, bool), "không phải boolean"
    if type_name == "date":
        if not (isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", value.strip())):
            return False, "định dạng ngày không hợp lệ"
        return True, ""
    if type_name == "list":
        if not isinstance(value, (list, tuple)):
            return False, "list không phải mảng"
        if any(isinstance(x, (dict, list)) for x in value):
            return False, "phần tử list chứa dict/list lồng"
        return True, ""
    if type_name == "table":
        if not isinstance(value, dict):
            return False, "table không phải dictionary"
        cols = value.get("columns")
        rows = value.get("rows")
        if not isinstance(cols, (list, tuple)) or len(cols) == 0:
            return False, "columns rỗng hoặc không phải list"
        if not isinstance(rows, (list, tuple)):
            return False, "rows không phải list"
        n_cols = len(cols)
        for r_idx, r in enumerate(rows):
            if not isinstance(r, (list, tuple)) or len(r) != n_cols:
                return False, f"hàng {r_idx} độ dài {len(r) if isinstance(r, (list, tuple)) else 'non-list'} != {n_cols}"
            for c_idx, c in enumerate(r):
                if isinstance(c, (dict, list)):
                    return False, f"ô ({r_idx}, {c_idx}) là {type(c).__name__} (không phải primitive)"
                if isinstance(c, float) and (math.isnan(c) or math.isinf(c)):
                    return False, f"ô ({r_idx}, {c_idx}) là NaN/inf"
        return True, ""
    return True, ""
