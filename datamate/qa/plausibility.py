"""datamate/qa/plausibility.py — Cổng kiểm tra tính hợp lý (Plausibility Gate).
Hậu xử lý tất định chặn các đáp án vô lý trước khi ghi ra submission theo Phụ lục GĐ3.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

from ..answer import Answer
from ..text import fold, norm_answer

_PLACEHOLDERS = {"kl", "le", "khach le", "khach vang lai", "vang lai", "n/a", "none", "null", "khach", ""}
_DEAD_STOCK_KEYWORDS = ["mat hang e", "hang e", "ko ai mua", "khong ai mua", "ban ko duoc", "ban khong duoc", "ko ban dc"]
_ZERO_SENSITIVE_FAMILIES = ["huy", "no", "cong no", "tra hang", "chiem", "ti trong", "phan tram tong", "ngay"]

_HONORIFICS_RE = re.compile(
    r"^(?:a[\.\s]|anh[\.\s]|c[\.\s]|chị[\.\s]|chi[\.\s]|cô[\.\s]|co[\.\s]|chú[\.\s]|chu[\.\s]|bác[\.\s]|bac[\.\s]|em[\.\s])\s*",
    re.I
)
_PHONE_OR_NOTE_RE = re.compile(r"\s*[-–—/]\s*(?:\d[\d\s\.\-]{7,}|khách lẻ|khách quen).*$", re.I)


def clean_entity(name: str) -> str:
    if not name or not isinstance(name, str):
        return ""
    s = name.strip()
    s = _PHONE_OR_NOTE_RE.sub("", s).strip()
    s = _HONORIFICS_RE.sub("", s).strip()
    return s


class PlausibilityGate:
    def __init__(self, priors: Optional[dict] = None):
        self.priors = priors or {}

    def check(self, question: str, ans: Answer, cands: Optional[list] = None) -> tuple[Answer, str, str, dict]:
        """
        Kiểm tra và hiệu chỉnh đáp án.
        Trả về: (final_answer, action, reason, flags)
          action: 'pass' | 'modified' | 'block'
        """
        flags: dict[str, Any] = {
            "zero_blocked": False,
            "extreme_pct_blocked": False,
            "small_pct_penalized": False,
            "placeholder_removed": False,
            "entity_merged": False,
            "type_mismatch_blocked": False,
        }
        if ans is None or ans.type == "abstain":
            return ans or Answer.abstain("none"), "pass", "abstain", flags

        f_q = fold(question)

        # -------------------------------------------------------------
        # 0. Unanswerable Gate (S1 - Chính sách Unanswerable thận trọng)
        # -------------------------------------------------------------
        if ans.type == "unanswerable":
            r_str = str(ans.reason or "")
            f_r = fold(r_str)
            # Chặn các unanswerable suy đoán chưa kiểm chứng (nhóm hàng, nhóm khách, nợ)
            if any(kw in f_r for kw in ("nhom hang", "nhom khach", "cong no", "thong tin no", "thong tin can thiet", "khong tim thay", "none..none")):
                flags["unverified_unans_blocked"] = True
                return Answer.abstain(f"unverified unanswerable blocked: {r_str}"), "block", "unverified_unanswerable", flags

        # -------------------------------------------------------------
        # 1. Zero-Answer Block (L1, T1)
        # -------------------------------------------------------------
        if ans.type in ("number", "percent") and (ans.value == 0 or ans.value == 0.0):
            # Ngoại lệ có kiểm chứng: mặt hàng ế
            is_dead_stock = any(kw in f_q for kw in _DEAD_STOCK_KEYWORDS)
            # Ngoại lệ: so sánh kỳ trước/sau tăng giá
            is_price_change_compare = (ans.type == "percent" and any(kw in f_q for kw in ["tang gia", "giam gia", "so sanh", "so voi"]))

            if not (is_dead_stock or is_price_change_compare):
                # Các họ nhạy cảm với 0: hủy đơn, công nợ, trả hàng, chiếm %, đếm ngày
                if any(fam in f_q for fam in _ZERO_SENSITIVE_FAMILIES):
                    flags["zero_blocked"] = True
                    return Answer.abstain(f"zero answer blocked for family in question: {ans.value}"), "block", "zero_answer_blocked", flags
                # Nới lỏng: KHÔNG chặn tất cả number==0 nữa.
                # prior train 0.1% là 0 nhưng có những doanh nghiệp thực sự có doanh thu=0 trong kỳ.
                # Chỉ đánh dấu cờ để calibrator phạt nhẹ (zero=-0.8 trong DEFAULT_W).
                # (Trước đây chặn cứng → gây abstain quá mức cho câu hỏi doanh thu = 0 hợp lệ)

        # -------------------------------------------------------------
        # 3. Percent Bounds Block (L5, T5)
        # -------------------------------------------------------------
        if ans.type == "percent" and isinstance(ans.value, (int, float)):
            val = float(ans.value)
            if val < -90.0 or val > 300.0:
                flags["extreme_pct_blocked"] = True
                return Answer.abstain(f"extreme percent blocked: {val}%"), "block", "extreme_percent", flags
            if 0 < abs(val) < 1.0:
                flags["small_pct_penalized"] = True
            # Chuẩn hoá -0.0 -> 0.0
            if val == 0.0 and str(ans.value) == "-0.0":
                ans.value = 0.0

        # -------------------------------------------------------------
        # 4. Placeholder Customer in String / List (L3, T2)
        # -------------------------------------------------------------
        if ans.type == "string":
            if fold(str(ans.value)) in _PLACEHOLDERS:
                flags["placeholder_removed"] = True
                # Thử tìm ứng viên khác không phải placeholder trong cands
                cand_found = None
                if cands:
                    for c in cands:
                        if c.answer and c.answer.type == "string" and fold(str(c.answer.value)) not in _PLACEHOLDERS:
                            cand_found = c.answer.value
                            break
                        if c.answer and c.answer.type == "list":
                            for item in c.answer.value:
                                if fold(str(item)) not in _PLACEHOLDERS:
                                    cand_found = str(item)
                                    break
                            if cand_found:
                                break
                if cand_found:
                    return Answer.string(clean_entity(cand_found)), "modified", "placeholder_replaced", flags
                return Answer.abstain(f"placeholder entity blocked: {ans.value}"), "block", "placeholder_string", flags

        if ans.type == "list" and isinstance(ans.value, list):
            # Lọc bỏ placeholder khỏi list
            cleaned_list = []
            seen_norm = set()
            modified = False
            for x in ans.value:
                str_x = str(x)
                if fold(str_x) in _PLACEHOLDERS:
                    modified = True
                    flags["placeholder_removed"] = True
                    continue
                # Gộp biến thể danh xưng
                c_name = clean_entity(str_x)
                norm_key = norm_answer(c_name)
                if norm_key in seen_norm:
                    modified = True
                    flags["entity_merged"] = True
                    continue
                seen_norm.add(norm_key)
                cleaned_list.append(c_name if isinstance(x, str) else x)

            if len(cleaned_list) != len(ans.value):
                modified = True
            if not cleaned_list:
                return Answer.abstain("list empty after placeholder and duplicate removal"), "block", "empty_list", flags
            if modified:
                return Answer.list_(cleaned_list), "modified", "list_cleaned", flags

        # -------------------------------------------------------------
        # 5. Entity Deduplication in Table (L2)
        # -------------------------------------------------------------
        if ans.type == "table" and isinstance(ans.value, dict):
            rows = ans.value.get("rows", [])
            cols = ans.value.get("columns", [])
            if rows and len(rows) > 1 and cols:
                # Kiểm tra trùng ở cột 0
                cleaned_rows = []
                seen_ents = set()
                tbl_mod = False
                for r in rows:
                    if not r:
                        continue
                    c0 = clean_entity(str(r[0]))
                    norm_k = norm_answer(c0)
                    if norm_k in seen_ents:
                        tbl_mod = True
                        flags["entity_merged"] = True
                        continue
                    seen_ents.add(norm_k)
                    new_r = list(r)
                    new_r[0] = c0
                    cleaned_rows.append(new_r)
                if tbl_mod:
                    return Answer.table(cols, cleaned_rows), "modified", "table_deduplicated", flags

        # -------------------------------------------------------------
        # 6. Type Mismatch Guard for Counting Questions (K6)
        # -------------------------------------------------------------
        is_counting = bool(re.search(r"\bco may\b|\bmay (mat hang|don|san pham|khach|mon|loai|nhom|hoa don|dh|chai|lon|ly|cai|hop|goi)\b|\bbao nhieu\b|\bbnhiu\b|\bbn\b|\bdem\b|\bso luong\b|\btong so\b|\bso don\b|\bso dh\b|\bdh bnhiu\b|\bdon bnhiu\b", f_q))
        is_listing = bool(re.search(r"\btop \d+|liet ke|danh sach|nhung (mat hang|khach|san pham)", f_q))
        is_percent_q = bool(re.search(r"%|phan tram|ti le|ty le", f_q))
        if is_counting and not is_listing and not is_percent_q:
            if ans.type in ("string", "list", "table"):
                flags["type_mismatch_blocked"] = True
                # Thử tìm ứng viên number trong cands
                if cands:
                    num_cands = [c for c in cands if c.answer and c.answer.type == "number" and isinstance(c.answer.value, (int, float)) and not math.isnan(c.answer.value)]
                    if num_cands:
                        from collections import Counter
                        vals = Counter(c.answer.value for c in num_cands)
                        best_val, cnt = vals.most_common(1)[0]
                        if cnt >= 2 or len(cands) <= 2:
                            return Answer.number(best_val), "modified", "repaired_counting_type", flags
                return Answer.abstain(f"guard:type_mismatch (counting requires number, got {ans.type})"), "block", "guard:type_mismatch", flags

        return ans, "pass", "ok", flags


_GLOBAL_GATE = PlausibilityGate()


def apply_plausibility_gate(question: str, ans: Answer, cands: Optional[list] = None) -> tuple[Answer, str, str, dict]:
    return _GLOBAL_GATE.check(question, ans, cands)
