#!/usr/bin/env python3
"""scripts/validate_submission.py — Kiểm tra tính hợp lệ và chuẩn hoá của file submission.jsonl.
Bắt buộc chạy trước mọi lần nộp bài và trong predict.sh theo Quy định BTC & Phụ lục GĐ3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

# Thêm root vào path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datamate.text import fold, norm_answer

VALID_TYPES = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain"}
PLACEHOLDERS = {"kl", "le", "khach le", "khach vang lai", "vang lai", "n/a", "none", "null", ""}
DATE_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")


def validate_submission(sub_file: str | Path, q_file: str | Path, summary_out: str | Path | None = None) -> bool:
    sub_path = Path(sub_file)
    q_path = Path(q_file)

    if not sub_path.exists():
        print(f"[FATAL] Submission file không tồn tại: {sub_path}")
        return False
    if not q_path.exists():
        print(f"[FATAL] Questions file không tồn tại: {q_path}")
        return False

    # 1. Đọc questions
    expected_ids = []
    with open(q_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            expected_ids.append(row["id"])

    expected_set = set(expected_ids)
    if len(expected_set) != len(expected_ids):
        print(f"[WARN] File questions có ID trùng lặp ({len(expected_ids)} dòng, {len(expected_set)} unique)")

    # 2. Đọc và kiểm tra submission
    hard_errors: list[str] = []
    warnings: list[str] = []

    sub_ids = []
    sub_rows = []
    with open(sub_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                hard_errors.append(f"Dòng {line_idx}: Cú pháp JSON lỗi: {e}")
                continue

            if not isinstance(row, dict):
                hard_errors.append(f"Dòng {line_idx}: Dòng không phải là JSON object")
                continue

            qid = row.get("id")
            qtype = row.get("type")
            if not qid:
                hard_errors.append(f"Dòng {line_idx}: Thiếu trường 'id'")
                continue
            if not qtype:
                hard_errors.append(f"[{qid}] Thiếu trường 'type'")
                continue

            sub_ids.append(qid)
            sub_rows.append(row)

            # Rule 3: Type hợp lệ
            if qtype not in VALID_TYPES:
                hard_errors.append(f"[{qid}] Type '{qtype}' không nằm trong tập hợp lệ")
                continue

            # Rule 5: Không có alias trong submission
            if "alias" in row:
                hard_errors.append(f"[{qid}] Submission chứa trường 'alias' (không được phép)")

            # Rule 4: Format của answer theo type
            ans = row.get("answer")
            if qtype in ("abstain", "unanswerable"):
                if qtype == "unanswerable":
                    reason = str(row.get("reason", ""))
                    if "None..None" in reason or "None" in reason:
                        hard_errors.append(f"[{qid}] unanswerable rò rỉ 'None' trong reason: {reason!r}")
                    if "has_status_col" in reason:
                        hard_errors.append(f"[{qid}] unanswerable rò rỉ khóa nội bộ 'has_status_col'")
            else:
                if ans is None:
                    hard_errors.append(f"[{qid}] Type '{qtype}' nhưng trường 'answer' bị thiếu/None")
                    continue

                if qtype == "number":
                    if isinstance(ans, bool) or not isinstance(ans, (int, float)):
                        hard_errors.append(f"[{qid}] number answer không phải số hữu hạn: {ans!r}")
                    elif math.isnan(ans) or math.isinf(ans):
                        hard_errors.append(f"[{qid}] number answer là NaN/inf")
                    elif str(ans) == "-0.0":
                        hard_errors.append(f"[{qid}] number answer là -0.0")

                elif qtype == "percent":
                    if isinstance(ans, bool) or not isinstance(ans, (int, float)):
                        hard_errors.append(f"[{qid}] percent answer không phải số: {ans!r}")
                    elif math.isnan(ans) or math.isinf(ans):
                        hard_errors.append(f"[{qid}] percent answer là NaN/inf")

                elif qtype == "string":
                    if not isinstance(ans, str) or not ans.strip():
                        hard_errors.append(f"[{qid}] string answer rỗng hoặc không phải str")
                    elif fold(ans) in PLACEHOLDERS:
                        warnings.append(f"[{qid}] string answer là placeholder '{ans}'")

                elif qtype == "date":
                    if not isinstance(ans, str) or not DATE_RE.match(ans):
                        hard_errors.append(f"[{qid}] date answer không đúng định dạng YYYY-MM-DD: {ans!r}")
                    else:
                        parts = ans.split("-")
                        try:
                            if len(parts) == 3:
                                date(int(parts[0]), int(parts[1]), int(parts[2]))
                            elif len(parts) == 2:
                                date(int(parts[0]), int(parts[1]), 1)
                        except ValueError as ve:
                            hard_errors.append(f"[{qid}] date answer không phải ngày hợp lệ: {ans!r} ({ve})")

                elif qtype == "boolean":
                    if not isinstance(ans, bool):
                        hard_errors.append(f"[{qid}] boolean answer không phải bool: {ans!r}")

                elif qtype == "list":
                    if not isinstance(ans, list):
                        hard_errors.append(f"[{qid}] list answer không phải list: {ans!r}")
                    else:
                        # Kiểm tra placeholder trong list
                        for item in ans:
                            if fold(str(item)) in PLACEHOLDERS:
                                warnings.append(f"[{qid}] list chứa placeholder '{item}'")
                        # Kiểm tra trùng khoá chuẩn hoá
                        norm_items = [norm_answer(str(x)) for x in ans]
                        if len(norm_items) != len(set(norm_items)):
                            warnings.append(f"[{qid}] list có phần tử trùng lặp sau chuẩn hóa: {ans}")

                elif qtype == "table":
                    if not isinstance(ans, dict) or "columns" not in ans or "rows" not in ans:
                        hard_errors.append(f"[{qid}] table answer thiếu 'columns' hoặc 'rows'")
                    else:
                        cols = ans.get("columns", [])
                        rows = ans.get("rows", [])
                        if not isinstance(cols, list) or not isinstance(rows, list):
                            hard_errors.append(f"[{qid}] table 'columns' hoặc 'rows' không phải list")
                        else:
                            for r_idx, r in enumerate(rows):
                                if not isinstance(r, list) or len(r) != len(cols):
                                    hard_errors.append(f"[{qid}] table hàng {r_idx} độ dài {len(r) if isinstance(r, list) else 'non-list'} != {len(cols)}")
                                    break
                                for c_idx, cell in enumerate(r):
                                    if isinstance(cell, (dict, list)):
                                        hard_errors.append(f"[{qid}] table hàng {r_idx} cột {c_idx} là {type(cell).__name__} (không phải primitive)")
                                        break
                            # Kiểm tra trùng entity ở cột 0
                            if rows and len(rows) > 1:
                                ent_norm = [norm_answer(str(r[0])) for r in rows if r]
                                if len(ent_norm) != len(set(ent_norm)):
                                    warnings.append(f"[{qid}] table có 2 hàng cùng entity: {ent_norm}")

    # Rule 2: So khớp tập ID
    sub_set = set(sub_ids)
    if len(sub_ids) != len(sub_set):
        dups = [k for k, v in Counter(sub_ids).items() if v > 1]
        hard_errors.append(f"Submission có {len(dups)} ID bị trùng lặp: {dups[:5]}")

    missing_ids = expected_set - sub_set
    if missing_ids:
        hard_errors.append(f"Submission thiếu {len(missing_ids)} ID: {list(missing_ids)[:5]}")

    extra_ids = sub_set - expected_set
    if extra_ids:
        hard_errors.append(f"Submission thừa {len(extra_ids)} ID: {list(extra_ids)[:5]}")

    # Thống kê cảnh báo nghiệp vụ theo Prior Train
    type_counts = Counter(r.get("type") for r in sub_rows)
    total_rows = len(sub_rows)

    num_rows = [r["answer"] for r in sub_rows if r.get("type") == "number"]
    pct_rows = [r["answer"] for r in sub_rows if r.get("type") == "percent"]

    zero_num = sum(1 for v in num_rows if v == 0)
    zero_pct = sum(1 for v in pct_rows if v == 0.0)
    extreme_pct = [v for v in pct_rows if isinstance(v, (int, float)) and (v < -90 or v > 300)]
    abs_small_pct = [v for v in pct_rows if isinstance(v, (int, float)) and abs(v) < 1.0]

    if num_rows and (zero_num / len(num_rows)) > 0.01:
        warnings.append(f"Cảnh báo: Tỉ lệ number = 0 cao bất thường ({zero_num}/{len(num_rows)} = {zero_num/len(num_rows):.1%}, prior train: 0.1%)")

    if pct_rows and (zero_pct / len(pct_rows)) > 0.01:
        warnings.append(f"Cảnh báo: Tỉ lệ percent = 0 cao bất thường ({zero_pct}/{len(pct_rows)} = {zero_pct/len(pct_rows):.1%}, prior train: 0.3%)")

    if extreme_pct:
        warnings.append(f"Cảnh báo: Có {len(extreme_pct)} percent ngoài khoảng [-90, 300]: {extreme_pct[:5]}")

    if pct_rows and (len(abs_small_pct) / len(pct_rows)) > 0.12:
        warnings.append(f"Cảnh báo: Tỉ lệ percent |x| < 1 cao ({len(abs_small_pct)}/{len(pct_rows)} = {len(abs_small_pct)/len(pct_rows):.1%}, prior train: 7.4%)")

    # Hash chuỗi ID
    id_hash = hashlib.sha256("".join(sub_ids).encode("utf-8")).hexdigest()

    summary = {
        "submission_file": str(sub_path),
        "total_lines": total_rows,
        "id_hash": id_hash,
        "type_counts": dict(type_counts),
        "hard_errors_count": len(hard_errors),
        "warnings_count": len(warnings),
        "hard_errors": hard_errors[:20],
        "warnings": warnings[:20]
    }

    if summary_out:
        Path(summary_out).parent.mkdir(parents=True, exist_ok=True)
        with open(summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print(f"KẾT QUẢ XÁC MINH SUBMISSION: {sub_path.name}")
    print(f"Tổng số dòng: {total_rows} / {len(expected_ids)} yêu cầu | ID Hash: {id_hash[:12]}")
    print("Phân bố type:", dict(type_counts))
    print("=" * 60)

    if hard_errors:
        print(f"\n[FAIL] PHÁT HIỆN {len(hard_errors)} LỖI ĐỊNH DẠNG CỨNG:")
        for err in hard_errors[:15]:
            print(f"  ❌ {err}")
        if len(hard_errors) > 15:
            print(f"  ... và {len(hard_errors) - 15} lỗi khác.")
        return False

    print("\n[PASS] Không có lỗi định dạng cứng nào!")
    if warnings:
        print(f"\n[WARNING] Có {len(warnings)} cảnh báo:")
        for w in warnings[:10]:
            print(f"  ⚠️  {w}")
        if len(warnings) > 10:
            print(f"  ... và {len(warnings) - 10} cảnh báo khác.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate submission file")
    parser.add_argument("submission", help="Path to submission.jsonl")
    parser.add_argument("questions", help="Path to questions.jsonl of split")
    parser.add_argument("--summary", default=None, help="Output summary json path")
    args = parser.parse_args()

    ok = validate_submission(args.submission, args.questions, args.summary)
    sys.exit(0 if ok else 1)

