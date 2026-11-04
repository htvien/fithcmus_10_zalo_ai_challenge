"""Công cụ audit một lần chạy submission / logs (P0.1).
Chạy được cả khi không có đáp án (public/private test) và khi có đáp án (train).

Sử dụng:
  python scripts/audit_run.py --pred submission/submission.jsonl --split public_test --out reports/audit_public_test.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamate.pipeline import Pipeline
from datamate.scoring import penalized_accuracy


def _read_jsonl(p: Path | str) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip()]


def audit(pred_path: Path, split_path: Path, logs_path: Path | None, out_path: Path | None) -> dict:
    preds = {r["id"]: r for r in _read_jsonl(pred_path)}
    qs = {q["id"]: q for q in _read_jsonl(split_path / "questions.jsonl")}
    refs = {r["id"]: r for r in _read_jsonl(split_path / "answers.jsonl")} if (split_path / "answers.jsonl").exists() else None
    logs = {l["id"]: l for l in _read_jsonl(logs_path)} if logs_path and logs_path.exists() else {}

    # 1. Phân bố kiểu đáp án
    type_counts = Counter(r.get("type", "missing") for r in preds.values())
    total_q = len(qs) if qs else len(preds)

    # 2. Kiểm tra date_range của từng business trong split
    data_dir = split_path / "data"
    biz_dates = {}
    biz_lines = {}
    if data_dir.exists():
        for b in sorted(data_dir.iterdir()):
            if not b.is_dir():
                continue
            try:
                cn = Pipeline.load_canon(data_dir, b.name)
                biz_dates[b.name] = (str(cn.data_start), str(cn.data_end))
                biz_lines[b.name] = len(cn.lines) if cn.lines is not None else 0
            except Exception as e:
                biz_dates[b.name] = ("ERROR", str(e))
                biz_lines[b.name] = 0

    # 3. Phân tích chi tiết theo Business
    by_biz = defaultdict(lambda: Counter())
    by_biz_ans = defaultdict(lambda: Counter())
    for qid, q in qs.items():
        bid = q.get("business_id", "unknown")
        p = preds.get(qid, {"type": "missing"})
        ptype = p.get("type", "missing")
        by_biz[bid][ptype] += 1
        if refs and qid in refs:
            ref = refs[qid]
            # Chấm nhanh đúng/sai
            is_ok = p.get("type") == ref.get("type") and p.get("answer") == ref.get("answer")
            if ptype == "abstain":
                by_biz_ans[bid]["abstain"] += 1
            elif is_ok:
                by_biz_ans[bid]["correct"] += 1
            else:
                by_biz_ans[bid]["wrong"] += 1

    # 4. Phân tích unanswerable (S1, S2, S3)
    unans_rows = [p for p in preds.values() if p.get("type") == "unanswerable"]
    unans_reasons = Counter(r.get("reason", "no_reason") for r in unans_rows)
    none_date_unans = [r for r in unans_rows if "None..None" in str(r.get("reason", ""))]
    internal_key_unans = [r for r in unans_rows if re.search(r"\bhas_[a-z_]+", str(r.get("reason", "")))]
    entity_unans = [r for r in unans_rows if re.search(r"không tìm thấy|không có thông tin về|không có dữ liệu về", str(r.get("reason", "")), re.IGNORECASE)]

    # 5. Phân tích 0 và 100 (S4)
    number_vals = [p.get("answer") for p in preds.values() if p.get("type") == "number"]
    percent_vals = [p.get("answer") for p in preds.values() if p.get("type") == "percent"]
    number_zeros = sum(1 for v in number_vals if v == 0)
    percent_zeros = sum(1 for v in percent_vals if v == 0)
    percent_hundreds = sum(1 for v in percent_vals if v == 100)

    # 6. Phân tích float trong number (S5)
    number_floats = sum(1 for v in number_vals if isinstance(v, float) and not v.is_integer())

    # 7. Phân tích String & Mention verbatim trong câu hỏi (S6)
    verbatim_strings = []
    kl_answers = []
    for qid, p in preds.items():
        if p.get("type") == "string":
            ans_str = str(p.get("answer", "")).strip().lower()
            if ans_str in ("kl", "khách lẻ", "khach le"):
                kl_answers.append(qid)
            q_text = qs.get(qid, {}).get("question", "").lower()
            if len(ans_str) >= 2 and ans_str in q_text:
                verbatim_strings.append((qid, ans_str, qs.get(qid, {}).get("question", "")))

    # 8. Phân tích List (S7)
    list_rows = [p for p in preds.values() if p.get("type") == "list"]
    sorted_alpha_lists = []
    duplicate_entity_lists = []
    for p in list_rows:
        val = p.get("answer", [])
        if isinstance(val, list) and len(val) >= 3:
            s_val = [str(x) for x in val]
            if s_val == sorted(s_val):
                sorted_alpha_lists.append(p.get("id"))
            # Kiểm tra gộp khách lẻ
            kl_count = sum(1 for x in s_val if str(x).lower() in ("kl", "khách lẻ", "khach le", "lẻ", "le"))
            if kl_count > 1:
                duplicate_entity_lists.append((p.get("id"), val))

    report = {
        "total_questions": total_q,
        "type_counts": dict(type_counts),
        "unanswerable_count": len(unans_rows),
        "none_date_unans_count": len(none_date_unans),
        "internal_key_unans_count": len(internal_key_unans),
        "entity_unans_count": len(entity_unans),
        "number_zeros": number_zeros,
        "percent_zeros": percent_zeros,
        "percent_hundreds": percent_hundreds,
        "number_floats": number_floats,
        "kl_string_count": len(kl_answers),
        "verbatim_string_count": len(verbatim_strings),
        "sorted_alpha_lists_count": len(sorted_alpha_lists),
        "duplicate_entity_lists_count": len(duplicate_entity_lists),
    }

    # Xuất Markdown
    md = []
    md.append(f"# Báo cáo Audit Run: `{pred_path.name}`")
    md.append(f"\n- **Tổng số câu hỏi**: {total_q}")
    md.append(f"- **Tỉ lệ trả lời thực tế**: {total_q - type_counts.get('abstain', 0)}/{total_q} ({(1 - type_counts.get('abstain', 0)/max(1, total_q))*100:.1f}%)")
    md.append(f"- **Tỉ lệ Abstain**: {type_counts.get('abstain', 0)} ({type_counts.get('abstain', 0)/max(1, total_q)*100:.1f}%)")

    if refs:
        pa_res = penalized_accuracy(preds, refs)
        md.append(f"\n### Kết quả Chấm điểm (Train)")
        md.append(f"- **PA (Penalized Accuracy)**: {pa_res['PA']:.4f}")
        md.append(f"- **Đúng**: {pa_res['correct']} | **Sai**: {pa_res['wrong']} | **Abstain**: {pa_res['abstain']}")

    md.append("\n## 1. Phân bố Kiểu Đáp án")
    md.append("| Kiểu | Số lượng | Tỷ lệ (%) |")
    md.append("|:---|---:|---:|")
    for t, c in type_counts.most_common():
        md.append(f"| `{t}` | {c} | {c/max(1, total_q)*100:.1f}% |")

    md.append("\n## 2. Thống kê theo Doanh nghiệp & Date Range")
    md.append("| Business | Lines | Date Range | Trả lời | Abstain | Unanswerable |")
    md.append("|:---|---:|:---|---:|---:|---:|")
    for bid, cnts in sorted(by_biz.items()):
        d_str = f"{biz_dates.get(bid, ('?', '?'))[0]} .. {biz_dates.get(bid, ('?', '?'))[1]}"
        ans_count = sum(cnts[t] for t in cnts if t != "abstain")
        md.append(f"| `{bid}` | {biz_lines.get(bid, 0):,d} | {d_str} | {ans_count} | {cnts['abstain']} | {cnts['unanswerable']} |")

    md.append("\n## 3. Các Dấu hiệu Bất thường & Cảnh báo")
    md.append(f"- **(S1) Unanswerable có None..None**: **{len(none_date_unans)} câu**")
    md.append(f"- **(S2) Unanswerable lộ khóa nội bộ**: **{len(internal_key_unans)} câu**")
    md.append(f"- **(S3) Unanswerable do không khớp thực thể**: **{len(entity_unans)} câu**")
    md.append(f"- **(S4) Số lượng giá trị 0**: Number=0: **{number_zeros}/{type_counts.get('number', 0)}** ({number_zeros/max(1, type_counts.get('number', 0))*100:.1f}%), Percent=0: **{percent_zeros}/{type_counts.get('percent', 0)}** ({percent_zeros/max(1, type_counts.get('percent', 0))*100:.1f}%)")
    md.append(f"- **(S5) Number là float (thập phân)**: **{number_floats}/{type_counts.get('number', 0)}**")
    md.append(f"- **(S6) Khách lẻ placeholder ('kl')**: **{len(kl_answers)} câu**, Chuỗi trùng nguyên văn trong câu hỏi: **{len(verbatim_strings)} câu**")
    md.append(f"- **(S7) List sắp xếp theo Alphabet**: **{len(sorted_alpha_lists)} câu**, List bị trùng lặp biến thể thực thể: **{len(duplicate_entity_lists)} câu**")

    md.append("\n### Top lý do Unanswerable:")
    for r, count in unans_reasons.most_common(10):
        md.append(f"- `{r}`: {count} câu")

    content = "\n".join(md)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf8")
        json_path = out_path.with_suffix(".json")
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        print(f"Đã ghi báo cáo: {out_path} và {json_path}")
    return report


def main():
    ap = argparse.ArgumentParser(description="Audit submission / logs")
    ap.add_argument("--pred", required=True, help="Đường dẫn submission.jsonl")
    ap.add_argument("--split", required=True, help="Thư mục split (chứa data/, questions.jsonl)")
    ap.add_argument("--logs", help="Đường dẫn logs/questions.jsonl (tuỳ chọn)")
    ap.add_argument("--out", help="Đường dẫn file markdown xuất ra (vd reports/audit.md)")
    args = ap.parse_args()

    audit(Path(args.pred), Path(args.split), Path(args.logs) if args.logs else None, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
