import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_fewshot_and_sft_build(tmp_path):
    ver = tmp_path / "verified.jsonl"
    rows = [{"id": f"q{i}", "business_id": f"biz_{i % 3}", "question": f"Doanh thu tháng {i + 1}/2026 là bao nhiêu?", "as_of": "2026-08-01",
             "rule_rows": ["[§1] doanh thu — không huỷ"], "hints": "- x", "code": "p = dm.period('tháng 5/2026')\nANSWER = dm.number(dm.revenue(p))",
             "type": "number"} for i in range(9)]
    ver.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf8")
    cards = tmp_path / "cards.json"
    cards.write_text(json.dumps({f"biz_{i}": f"CARD {i}" for i in range(3)}), encoding="utf8")
    run("-m", "training.build_fewshot", "--verified", str(ver), "--out", str(tmp_path / "fs.jsonl"))
    out = run("-m", "training.build_sft", "--verified", str(ver), "--cards", str(cards), "--fewshot", str(tmp_path / "fs.jsonl"),
              "--out", str(tmp_path / "sft"), "--val-biz", "biz_2")
    tr = [json.loads(l) for l in open(tmp_path / "sft" / "sft_train.jsonl")]
    va = [json.loads(l) for l in open(tmp_path / "sft" / "sft_val.jsonl")]
    assert tr and va and all(r["business_id"] != "biz_2" for r in tr)       # tách theo doanh nghiệp
    assert tr[0]["messages"][-1]["role"] == "assistant" and "```python" in tr[0]["messages"][-1]["content"]
    assert "CARD" in tr[0]["messages"][0]["content"]


def test_rft_runs_without_llm(split, tmp_path):
    train = Path(split)
    (train / "answers.jsonl").write_text("\n".join(json.dumps({"id": q, "type": "number", "answer": 1, "alias": []}) for q in ("q1", "q2", "q3")))
    run("-m", "training.rft_sample", "--train", str(train), "--out", str(tmp_path / "rft"), "--n", "2")
    assert (tmp_path / "rft" / "rft_stats.jsonl").exists() and (tmp_path / "rft" / "cards.json").exists()
