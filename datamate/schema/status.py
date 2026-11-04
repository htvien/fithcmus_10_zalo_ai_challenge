"""Phân loại trạng thái đơn về đúng 4 giá trị của rulebook §8: completed | cancelled | returned | delivering."""
from __future__ import annotations

import re
from typing import Optional

from ..text import fold

_RX = [
    ("cancelled", re.compile(r"\b(huy|da huy|cancel\w*|void|bi huy|huy don)\b")),
    ("returned", re.compile(r"\b(tra hang|tra lai|hoan tra|doi tra|tra ve|hang tra|return\w*|refund\w*|hoan hang|khach tra)\b")),
    ("delivering", re.compile(r"\b(dang giao|chua giao|cho giao|dang van chuyen|dang ship|shipping|in transit|pending|dang xu ly|dang chuan bi|giao dang)\b")),
    ("completed", re.compile(r"\b(hoan thanh|xong|ok|da lay|da giao|done|completed?|thanh cong|da thanh toan|paid|da ban|da xu ly)\b")),
]


def classify_status(v) -> Optional[str]:
    """None nếu không nhận ra (-> chuyển cho LLM xác nhận ở schema/llm_mapper.py)."""
    if v is None:
        return None
    s = fold(v)
    if not s:
        return None
    for label, rx in _RX:
        if rx.search(s):
            return label
    return None


def classify_series(s):
    u = s.dropna().astype(str).unique()
    mp = {k: classify_status(k) for k in u}
    return s.astype(object).map(lambda x: mp.get(str(x)) if x == x and x is not None else None), mp


PRIORITY = {"cancelled": 3, "returned": 2, "delivering": 1, "completed": 0}
