import argparse
import hashlib
import json
import pytest
from pathlib import Path
from datamate.cli import cmd_predict, cmd_replay
from datamate.pipeline import Pipeline, read_questions
from datamate.config import PipelineConfig


def test_replay_determinism(tmp_path):
    """K4: Kiểm tra tính tất định 100% của cơ chế Replay.
    Chạy predict trên split mẫu -> sinh cands.jsonl và submission.jsonl.
    Chạy replay từ cands.jsonl -> kết quả submission.jsonl phải trùng khớp từng byte."""
    split_dir = Path("train")
    if not split_dir.exists():
        pytest.skip("Thư mục train không tồn tại")

    out_predict = tmp_path / "out_predict"
    out_replay = tmp_path / "out_replay"
    out_predict.mkdir()
    out_replay.mkdir()

    cfg = PipelineConfig(n_samples=2, time_budget_s=100.0, llm={"backend": "none"})
    pl = Pipeline(cfg)

    # Chạy predict trên 5 câu của dev_001
    pl.predict(split_dir, out_predict, biz=["dev_001"], limit=5)

    sub1 = out_predict / "submission.jsonl"
    cands_file = out_predict / "cands.jsonl"
    assert sub1.exists()
    assert cands_file.exists()

    # Chạy replay vào out_replay
    args = argparse.Namespace(
        cands=str(cands_file),
        config="configs/rules_only.yaml",
        out=str(out_replay),
        split=str(split_dir),
        threshold=None
    )
    cmd_replay(args)

    sub2 = out_replay / "submission.jsonl"
    assert sub2.exists()

    # So sánh hash SHA256 và nội dung từng byte
    h1 = hashlib.sha256(sub1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(sub2.read_bytes()).hexdigest()
    assert h1 == h2, f"Hash không khớp: {h1} != {h2}"

    lines1 = sub1.read_text(encoding="utf-8").splitlines()
    lines2 = sub2.read_text(encoding="utf-8").splitlines()
    assert lines1 == lines2

