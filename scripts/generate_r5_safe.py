"""scripts/generate_r5_safe.py — Sinh bản nộp R5-Safe theo các cổng S1, S2 và bản vá F1-F3.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datamate.answer import Answer, _py_cell, validate_row
from datamate.text import fold, norm_answer, normalize_question

# Đọc các bản nộp trước
def load_sub(path):
    d = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                d[item["id"]] = item
    return d

r1 = load_sub("result/_0.263.jsonl")
r2 = load_sub("result/0.053.jsonl")
r3 = load_sub("result/_0.085.jsonl")
r4 = load_sub("result/_0.086.jsonl")

questions = {}
with open("public_test/questions.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            item = json.loads(line)
            questions[item["id"]] = item

def val_signature(d):
    t = d.get("type")
    if t == "abstain":
        return ("abstain", None)
    if t == "unanswerable":
        r = str(d.get("reason", ""))
        return ("unanswerable", fold(r))
    ans = d.get("answer")
    if isinstance(ans, (int, float)):
        if ans == 0:
            return ("zero", 0)
        return (t, round(float(ans), 2))
    elif isinstance(ans, list):
        return (t, tuple(norm_answer(str(x)) for x in ans))
    elif isinstance(ans, dict):
        # Table
        cols = tuple(norm_answer(str(c)) for c in ans.get("columns", []))
        rows = tuple(tuple(_py_cell(c) for c in r) for r in ans.get("rows", []))
        return (t, (cols, rows))
    elif isinstance(ans, str):
        return (t, norm_answer(ans))
    elif isinstance(ans, bool):
        return (t, ans)
    return (t, str(ans))

# S1: Danh sách lý do unanswerable suy đoán sai cần chặn
BLOCKED_UNANS_KW = ["nhom hang", "nhom khach", "cong no", "thong tin no", "thong tin can thiet", "khong tim thay"]

def clean_submission_row(qid, row):
    t = row.get("type")
    q_txt = questions[qid]["question"]
    f_q = fold(q_txt)

    if t == "abstain":
        return {"id": qid, "type": "abstain"}

    if t == "unanswerable":
        r = str(row.get("reason", ""))
        f_r = fold(r)
        # S1: Chặn unanswerable suy đoán sai về nhóm hàng, nhóm khách, công nợ
        if any(kw in f_r for kw in BLOCKED_UNANS_KW) or "none..none" in f_r:
            return {"id": qid, "type": "abstain"}
        return {"id": qid, "type": "unanswerable", "reason": r}

    # Bóc tách ô table nếu bị lồng dict
    if t == "table":
        ans = row.get("answer", {})
        cols = [str(c) for c in ans.get("columns", [])]
        raw_rows = ans.get("rows", [])
        clean_rows = []
        for r in raw_rows:
            if isinstance(r, list):
                clean_rows.append([_py_cell(c) for c in r])
        return {"id": qid, "type": "table", "answer": {"columns": cols, "rows": clean_rows}}

    # Number
    if t == "number":
        v = row.get("answer")
        if isinstance(v, (int, float)):
            if v == 0:
                # Chặn 0 không có bối cảnh hàng ế
                if not any(k in f_q for k in ("hang e", "ko ai mua", "khong ai mua")):
                    return {"id": qid, "type": "abstain"}
            return {"id": qid, "type": "number", "answer": int(round(float(v)))}

    # Percent
    if t == "percent":
        v = row.get("answer")
        if isinstance(v, (int, float)):
            v_f = float(v)
            if v_f < -90.0 or v_f > 300.0:
                return {"id": qid, "type": "abstain"}
            if v_f == 0.0 and not any(k in f_q for k in ("tang gia", "giam gia", "so sanh")):
                return {"id": qid, "type": "abstain"}
            return {"id": qid, "type": "percent", "answer": round(v_f, 2)}

    # String / List: loại bỏ placeholder 'kl'
    if t == "string":
        s = str(row.get("answer", "")).strip()
        if fold(s) in ("kl", "khach le", "le", "n/a", "none", "null", ""):
            return {"id": qid, "type": "abstain"}
        return {"id": qid, "type": "string", "answer": s}

    if t == "list":
        items = row.get("answer", [])
        clean_items = [_py_cell(x) for x in items if fold(str(x)) not in ("kl", "khach le", "le", "n/a", "none", "null", "")]
        if not clean_items:
            return {"id": qid, "type": "abstain"}
        return {"id": qid, "type": "list", "answer": clean_items}

    return row

def generate_r5_safe(out_path="result/submission_R5_safe.jsonl"):
    out_rows = []
    stats = Counter()

    for qid in sorted(questions.keys()):
        cand_rows = [r4[qid], r3[qid], r2[qid], r1[qid]]
        cleaned_cands = [clean_submission_row(qid, c) for c in cand_rows]

        # Lọc các ứng viên không abstain
        active = [c for c in cleaned_cands if c["type"] != "abstain"]

        final_row = {"id": qid, "type": "abstain"}

        if not active:
            final_row = {"id": qid, "type": "abstain"}
            stats["abstain_no_active"] += 1
        else:
            # Gom nhóm theo signature giá trị
            sig_groups = defaultdict(list)
            for c in active:
                sig_groups[val_signature(c)].append(c)

            # Sắp xếp nhóm có nhiều bản nộp đồng thuận nhất
            # Ưu tiên nhóm có R2 (run chặt nhất, precision 63.3%)
            def sort_key(kv):
                sig, group = kv
                has_r2 = any(c == cleaned_cands[2] for c in group)
                return (len(group), has_r2)

            best_sig, best_group = max(sig_groups.items(), key=sort_key)
            n_agree = len(best_group)
            best_cand = best_group[0]
            cand_type = best_cand["type"]

            # CỔNG ĐỒNG THUẬN S2:
            # 1. Unanswerable: chỉ lấy khi được xác nhận hợp lệ và không bị chặn
            if cand_type == "unanswerable":
                if n_agree >= 2 or cleaned_cands[0]["type"] == "unanswerable":
                    final_row = best_cand
                    stats["unanswerable_passed"] += 1
                else:
                    final_row = {"id": qid, "type": "abstain"}
                    stats["unanswerable_blocked"] += 1

            # 2. Type phương sai lớn: percent, string, list, table
            elif cand_type in ("percent", "string", "list", "table"):
                has_r2 = any(c == cleaned_cands[2] for c in best_group)
                if n_agree >= 3 or (n_agree >= 2 and has_r2) or (n_agree >= 2 and best_group[0] == cleaned_cands[0] and best_group[0] == cleaned_cands[1]):
                    final_row = best_cand
                    stats[f"{cand_type}_passed"] += 1
                else:
                    final_row = {"id": qid, "type": "abstain"}
                    stats[f"{cand_type}_abstain_low_consensus"] += 1

            # 3. Number: cần ít nhất 2 nguồn đồng thuận (hoặc có mặt trong R2)
            elif cand_type == "number":
                has_r2 = any(c == cleaned_cands[2] for c in best_group)
                if n_agree >= 2 or has_r2:
                    final_row = best_cand
                    stats["number_passed"] += 1
                else:
                    final_row = {"id": qid, "type": "abstain"}
                    stats["number_abstain_low_consensus"] += 1

            # 4. Các type khác (boolean, date): cần >= 2 nguồn
            else:
                if n_agree >= 2:
                    final_row = best_cand
                    stats[f"{cand_type}_passed"] += 1
                else:
                    final_row = {"id": qid, "type": "abstain"}
                    stats[f"{cand_type}_abstain"] += 1

        # Kiểm tra format cuối cùng
        errs = validate_row(final_row)
        if errs:
            final_row = {"id": qid, "type": "abstain"}
            stats["format_error_fallback"] += 1

        out_rows.append(final_row)

    # Ghi file
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Đã sinh bản nộp R5-Safe: {p}")
    print(f"Thống kê quyết định:")
    for k, v in stats.most_common():
        print(f"  - {k:30s}: {v:4d}")

    # Thống kê phân bố type cuối cùng
    final_types = Counter(r["type"] for r in out_rows)
    print("\nPhân bố kiểu đáp án cuối cùng:")
    for k, v in final_types.most_common():
        print(f"  - {k:15s}: {v:4d} ({v/len(out_rows)*100:5.1f}%)")

    answered_count = sum(v for k, v in final_types.items() if k != "abstain")
    coverage = answered_count / len(out_rows)
    print(f"\nTổng số câu trả lời: {answered_count} / {len(out_rows)} (Coverage: {coverage*100:.1f}%)")
    print(f"Số câu Abstain:      {final_types['abstain']} ({final_types['abstain']/len(out_rows)*100:.1f}%)")

if __name__ == "__main__":
    generate_r5_safe()
