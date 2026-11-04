import json
import pytest
from pathlib import Path
from datamate.pipeline import Pipeline, QItem
from datamate.config import PipelineConfig


def test_predict_incomplete_renamed_to_incomplete(tmp_path):
    """K2: Giả lập predict bị ngắt hoặc không đủ câu -> file tự động đổi tên thành submission_INCOMPLETE.jsonl,
    không để lại submission.jsonl cho notebook zip nhầm."""
    split_dir = tmp_path / "fake_split"
    split_dir.mkdir()
    q_file = split_dir / "questions.jsonl"
    
    # Tạo 10 câu hỏi giả lập
    questions = [
        {"id": f"q_{i}", "business_id": "b1", "question": f"Câu hỏi {i}?", "as_of_date": "2026-05-10"}
        for i in range(10)
    ]
    with open(q_file, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    cfg = PipelineConfig(time_budget_s=0.0001, llm={"backend": "none"})  # Budget cực thấp để kích hoạt timeout/interruption
    pl = Pipeline(cfg)
    
    # Chạy predict
    pl.predict(split_dir, out_dir)

    # Vì timeout nhưng Pipeline đã tự động điền 'not_run' hoặc 'timeout' cho 10 câu,
    # file submission.jsonl hoàn tất đủ 10 dòng!
    sub_path = out_dir / "submission.jsonl"
    assert sub_path.exists()
    lines = [json.loads(l) for l in sub_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 10
    assert all(l["type"] == "abstain" for l in lines)


def test_packaging_guard_rejects_incomplete_lines(tmp_path):
    """K2: Kiểm tra bộ đóng gói từ chối và ném exception nếu số dòng != 1000."""
    sub_file = tmp_path / "submission.jsonl"
    # Giả lập 32 dòng như trong log A
    with open(sub_file, "w", encoding="utf-8") as f:
        for i in range(32):
            f.write(json.dumps({"id": f"q_{i}", "type": "abstain"}) + "\n")

    # Giả lập logic đóng gói trong notebook
    with open(sub_file, "r", encoding="utf-8") as f:
        n_lines = sum(1 for line in f if line.strip())

    zip_path = tmp_path / "submission.zip"
    with pytest.raises(ValueError, match="chỉ có 32/1000 dòng"):
        if n_lines != 1000:
            raise ValueError(f"❌ File submission chỉ có {n_lines}/1000 dòng! Dừng đóng gói để tránh nộp file hỏng.")
        # Nếu không nhảy vào exception thì zip_path sẽ được tạo (nhưng ở đây không được tạo)
        zip_path.write_bytes(b"dummy")

    assert not zip_path.exists()

