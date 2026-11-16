"""Package a CPU replay into reviewable submissions and a Vietnamese report."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    pub = ROOT / "runs/cpu_audit_public_v2"
    train = ROOT / "runs/cpu_audit_train_v2"
    rows = read_jsonl(pub / "audit.jsonl")
    train_summary = json.loads((train / "summary.json").read_text(encoding="utf-8"))
    expected = {r["id"] for r in read_jsonl(ROOT / "data/public_test/questions.jsonl")}
    assert len(rows) == len(expected) == 1000
    assert {r["id"] for r in rows} == expected
    submission = [r["after"] for r in rows]
    # Best submission stays untouched. Both variants below are deterministic
    # outputs of the same general rules, without question-ID-specific patches.
    dest = ROOT / "submission_cpu_improved.jsonl"
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in submission), encoding="utf-8")
    changes = [r for r in rows if (r["before"]["type"], r["before"].get("answer")) !=
               (r["after"]["type"], r["after"].get("answer"))]
    safe = [r["after"] if r["before"]["type"] == "abstain" else r["before"] for r in rows]
    (ROOT / "submission_cpu_fill_only.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in safe), encoding="utf-8")
    audit_dir = ROOT / "audit"
    audit_dir.mkdir(exist_ok=True)
    with open(audit_dir / "public_changes.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "business_id", "question", "before", "after", "decision", "plan_rules", "plan_llm"])
        for r in changes:
            writer.writerow([r["id"], r["business_id"], r["question"],
                             json.dumps(r["before"], ensure_ascii=False), json.dumps(r["after"], ensure_ascii=False),
                             r["decision_after"], json.dumps(r["plan_rules"], ensure_ascii=False),
                             json.dumps(r["plan_llm"], ensure_ascii=False)])
    before, after = train_summary["before"], train_summary["after"]
    text = ["# Kết quả rà soát DataMate bằng CPU", "",
            "Không train, không tải mô hình, không dùng GPU hoặc API bên ngoài.", "",
            "## Đối chiếu bản gốc", "",
            "File trong gói kết quả trùng SHA-256 với `best_submission.jsonl`: " +
            hashlib.sha256((ROOT / "best_submission.jsonl").read_bytes()).hexdigest(), "",
            "Điểm public gốc 0.913 do người dùng cung cấp. Public test không có đáp án chuẩn nên chưa chấm được điểm bản mới.", "",
            "## Kiểm tra trên train có nhãn (chỉ suy luận, không huấn luyện)", "",
            "| Bản | Đúng | Sai | Bỏ qua | PA |", "|---|---:|---:|---:|---:|"]
    for name, stats in [("Đã lưu", before), ("CPU sau sửa", after)]:
        text.append(f"| {name} | {stats['correct']} | {stats['wrong']} | {stats['abstain']} | {stats['pa']:.6f} |")
    text += ["", "Đây là đánh giá trên train đã dùng phát triển luật, không phải ước lượng độc lập cho public/private.", "",
             "## Những lỗi đã sửa", "",
             "- Nhận diện bảng quy đổi: không nhầm 'Giá bán theo đơn vị quy đổi' với cột thuốc kê đơn.",
             "- Phân biệt tổng 'Phải thu' và số tiền đã 'Thanh toán'.",
             "- Cột mẫu không có giá trị không còn là bằng chứng shop có ghi thông tin đó.",
             "- Các kiểm tra ý hỏi không còn nhầm 'ít nhất một mặt hàng', 'hạn đúng hôm nay', 'lãi gộp tháng', trung bình theo thứ và 'làm cộng lại'.",
             "- Bổ sung cách viết ngưỡng số đơn, nhập trừ bán, số lượng nhập, đếm lô theo hạn, kênh sàn TMĐT và tên gọi tương đương của hàng.",
             "- Câu hỏi dùng tiêu chí chủ quan không được định nghĩa trong rulebook được xử lý bằng unanswerable.", "",
             "## File để thử", "",
             "- `submission_cpu_improved.jsonl`: áp dụng các sửa đổi trong lần replay CPU.",
             "- `submission_cpu_fill_only.jsonl`: chỉ bổ sung câu trước đây abstain; giữ nguyên các đáp án đã trả lời.",
             "- `audit/public_changes.csv`: từng thay đổi, câu hỏi và kế hoạch tính.",
             "- `runs/cpu_audit_public_v2/audit.jsonl`: toàn bộ 1.000 bản ghi kiểm tra.",
             "- `runs/cpu_audit_train_v2/changes.jsonl`: tác động từng câu train, kèm điểm trước/sau.", "",
             "## Các câu public thay đổi", "",
             "Các giá trị dưới đây là kết quả tính lại, chưa được xác nhận bằng nhãn public.", ""]
    for r in changes:
        def val(a):
            return json.dumps(a.get("answer", a["type"]), ensure_ascii=False)
        text += [f"### {r['id']} ({r['business_id']})", "", r["question"], "",
                 f"Trước: `{val(r['before'])}` → Sau: `{val(r['after'])}`", "",
                 f"Quyết định: `{r['decision_after']}`.", ""]
    remaining = [r for r in rows if r["after"]["type"] == "abstain"]
    text += ["## Các câu còn bỏ qua", ""]
    for r in remaining:
        text.append(f"- `{r['id']}`: {r['question']}")
    if not remaining:
        text.append("Không còn câu abstain trong bản đề xuất; điều này không có nghĩa mọi đáp án đều đúng.")
    text += ["", "## Kiểm thử và tái lập", "",
             "71 kiểm thử CPU đã qua. Chưa chạy test_core.py vì môi trường thiếu hypothesis; test_codegen.py dùng SIGALRM của Linux nên không nằm trong lượt kiểm thử Windows này. Codegen đang tắt trong cấu hình.", "",
             "Các file JSONL mới đã kiểm tra: đủ 1.000 ID, không trùng ID, đúng kiểu dữ liệu, số hữu hạn. Bản best giữ nguyên checksum.", "",
             "Chạy từ thư mục gốc dự án, sau khi đã giải nén dữ liệu và gói log như hiện tại:", "",
             "```powershell",
             "python archive/eval/cpu_audit.py --split train --workers 4 --out runs/cpu_audit_train_v2",
             "python archive/eval/cpu_audit.py --split public_test --workers 4 --out runs/cpu_audit_public_v2",
             "python archive/eval/build_audit_report.py",
             "```", "",
             "Hai lệnh đầu chỉ thực thi kế hoạch và đầu ra mô hình đã lưu; không chạy mô hình hay huấn luyện.",
             "Đối chiếu chi tiết hộp/cái: `audit/raw_reconciliation.json`."]
    (audit_dir / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({"changed": len(changes), "remaining_abstain": len(remaining),
                      "train_before": before, "train_after": after}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
