#!/usr/bin/env python3
"""Linter kiểm tra file submission.jsonl trước khi nộp.
Bảo đảm tính hợp lệ về mặt định dạng theo Rulebook §9 và phát hiện các bẫy/dấu hiệu bất thường.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VALID_TYPES = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain"}
INTERNAL_KEYS = {"has_status_col", "has_sales", "has_order_id", "has_customer", "has_item_cost",
                 "has_payment_method", "has_purchases", "has_payments", "has_expenses", "has_inventory", "has_staff", "has_hour"}
DATE_RX = re.compile(r"^\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?$")


def lint_submission(sub_path: str | Path, questions_path: str | Path | None = None) -> tuple[int, int]:
    """Trả về (errors_count, warnings_count). Exit code != 0 nếu errors_count > 0."""
    sub_path = Path(sub_path)
    if not sub_path.exists():
        print(f"[ERROR] File không tồn tại: {sub_path}")
        return 1, 0

    qmap = {}
    if questions_path and Path(questions_path).exists():
        with open(questions_path, encoding="utf8") as f:
            for line in f:
                line = line.strip()
                if line:
                    q = json.loads(line)
                    qmap[q["id"]] = q

    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    type_counts = Counter()
    zero_count = 0
    percent_zero_count = 0

    with open(sub_path, encoding="utf8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                errors.append(f"Dòng {line_no}: JSON không hợp lệ ({e})")
                continue

            qid = row.get("id")
            if not qid:
                errors.append(f"Dòng {line_no}: Thiếu trường 'id'")
                continue
            if qid in seen_ids:
                errors.append(f"Dòng {line_no}: Trùng lặp id '{qid}'")
            seen_ids.add(qid)

            t = row.get("type")
            if not t or t not in VALID_TYPES:
                errors.append(f"[{qid}] Type không hợp lệ: '{t}'. Cho phép: {VALID_TYPES}")
                continue
            type_counts[t] += 1

            # 1. unanswerable
            if t == "unanswerable":
                reason = row.get("reason")
                if reason is not None:
                    if not isinstance(reason, str):
                        errors.append(f"[{qid}] reason của unanswerable phải là string, nhận được: {type(reason)}")
                    else:
                        # Fail cứng nếu lý do rò rỉ None hoặc khóa nội bộ
                        if "None" in reason or "none" in reason.lower().split():
                            errors.append(f"[{qid}] unanswerable rò rỉ 'None' trong reason: '{reason}'")
                        for k in INTERNAL_KEYS:
                            if k in reason:
                                errors.append(f"[{qid}] unanswerable rò rỉ khóa nội bộ '{k}' trong reason: '{reason}'")

            # 2. abstain
            elif t == "abstain":
                if "answer" in row:
                    warnings.append(f"[{qid}] abstain có kèm 'answer' thừa")

            # 3. number
            elif t == "number":
                ans = row.get("answer")
                if ans is None or isinstance(ans, bool) or not isinstance(ans, (int, float)):
                    errors.append(f"[{qid}] number answer không phải số: {ans!r}")
                else:
                    if math.isnan(ans) or math.isinf(ans):
                        errors.append(f"[{qid}] number answer là NaN/Inf: {ans}")
                    elif isinstance(ans, float):
                        # kiểm tra tối đa 2 chữ số thập phân
                        s = f"{ans:.6f}".rstrip("0")
                        dec = len(s.split(".")[1]) if "." in s else 0
                        if dec > 2:
                            errors.append(f"[{qid}] number có nhiều hơn 2 chữ số thập phân: {ans}")
                    if ans == 0:
                        zero_count += 1

            # 4. percent
            elif t == "percent":
                ans = row.get("answer")
                if ans is None or isinstance(ans, bool) or not isinstance(ans, (int, float)):
                    errors.append(f"[{qid}] percent answer không phải số: {ans!r}")
                else:
                    if math.isnan(ans) or math.isinf(ans):
                        errors.append(f"[{qid}] percent answer là NaN/Inf: {ans}")
                    if str(ans).strip() in ("-0.0", "-0"):
                        errors.append(f"[{qid}] percent mang dấu âm vô lý: -0.0")
                    if ans == 0 or ans == 0.0:
                        percent_zero_count += 1

            # 5. string
            elif t == "string":
                ans = row.get("answer")
                if not isinstance(ans, str) or not ans.strip():
                    errors.append(f"[{qid}] string answer rỗng hoặc không phải chuỗi: {ans!r}")

            # 6. date
            elif t == "date":
                ans = row.get("answer")
                if not isinstance(ans, str) or not DATE_RX.match(ans):
                    errors.append(f"[{qid}] date answer không đúng định dạng YYYY-MM-DD hoặc YYYY-MM: {ans!r}")

            # 7. boolean
            elif t == "boolean":
                ans = row.get("answer")
                if not isinstance(ans, bool):
                    errors.append(f"[{qid}] boolean answer không phải true/false boolean: {ans!r}")

            # 8. list
            elif t == "list":
                ans = row.get("answer")
                if not isinstance(ans, list):
                    errors.append(f"[{qid}] list answer không phải list: {ans!r}")
                else:
                    from datamate.text import norm_answer
                    normed = [norm_answer(x) for x in ans]
                    if len(set(normed)) < len(normed):
                        warnings.append(f"[{qid}] list có phần tử trùng lặp sau chuẩn hóa: {ans}")

            # 9. table
            elif t == "table":
                ans = row.get("answer")
                if not isinstance(ans, dict) or "columns" not in ans or "rows" not in ans:
                    errors.append(f"[{qid}] table answer phải có dict với 'columns' và 'rows': {ans!r}")
                else:
                    cols = ans["columns"]
                    rows = ans["rows"]
                    if not isinstance(cols, list) or not isinstance(rows, list):
                        errors.append(f"[{qid}] table 'columns' và 'rows' phải là list")
                    else:
                        ncols = len(cols)
                        for r_idx, r in enumerate(rows):
                            if not isinstance(r, list) or len(r) != ncols:
                                errors.append(f"[{qid}] table row {r_idx} có số cột ({len(r)}) khác len(columns) ({ncols})")

    # Tổng kết cảnh báo tỉ lệ
    total_q = len(seen_ids)
    print(f"=== KẾT QUẢ LINT SUBMISSION: {sub_path.name} ({total_q} câu) ===")
    print("Phân bố type:", dict(type_counts))

    if type_counts["number"] > 0 and (zero_count / type_counts["number"]) > 0.10:
        warnings.append(f"Cảnh báo: Tỉ lệ number = 0 cao bất thường ({zero_count}/{type_counts['number']} = {zero_count/type_counts['number']:.1%})")
    if type_counts["percent"] > 0 and (percent_zero_count / type_counts["percent"]) > 0.15:
        warnings.append(f"Cảnh báo: Tỉ lệ percent = 0 cao bất thường ({percent_zero_count}/{type_counts['percent']} = {percent_zero_count/type_counts['percent']:.1%})")
    if total_q > 0 and (type_counts["unanswerable"] / total_q) > 0.05:
        warnings.append(f"Cảnh báo: Tỉ lệ unanswerable cao ({type_counts['unanswerable']}/{total_q} = {type_counts['unanswerable']/total_q:.1%}), prior thực tế ~2%")

    if errors:
        print(f"\n[FAIL] Phát hiện {len(errors)} lỗi định dạng cứng:")
        for e in errors[:15]:
            print(f"  - {e}")
        if len(errors) > 15:
            print(f"  ... và {len(errors) - 15} lỗi khác.")
    else:
        print("\n[PASS] Không có lỗi định dạng cứng nào!")

    if warnings:
        print(f"\n[WARNING] {len(warnings)} cảnh báo:")
        for w in warnings[:10]:
            print(f"  - {w}")
        if len(warnings) > 10:
            print(f"  ... và {len(warnings) - 10} cảnh báo khác.")

    return len(errors), len(warnings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lint submission file")
    parser.add_argument("submission", type=str, help="Đường dẫn tới file submission.jsonl")
    parser.add_argument("--questions", type=str, default=None, help="Đường dẫn tới questions.jsonl")
    args = parser.parse_args()

    n_err, n_warn = lint_submission(args.submission, args.questions)
    sys.exit(1 if n_err > 0 else 0)
