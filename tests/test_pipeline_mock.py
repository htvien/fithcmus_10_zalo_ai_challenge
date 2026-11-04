import json

from datamate.config import PipelineConfig
from datamate.pipeline import Pipeline
from datamate.qa.prompts import build_codegen_messages
from datamate.timeparse import Calendar
from conftest import ScriptedLLM

REV = "```python\np = dm.period('tháng 5/2026')\nANSWER = dm.number(dm.revenue(p))\n```"
UNANS = "```python\nANSWER = dm.unanswerable('không có giá vốn')\n```"
BAD = "```python\nANSWER = dm.nonexistent()\n```"


def llm_fn(msgs, p, i):
    last = msgs[-1]["content"]
    if "intent" in msgs[0]["content"][:200]:                       # NLU
        return json.dumps({"intent": "none"})
    if "Lợi nhuận" in last:
        return UNANS
    if "sửa" in last.lower() and "lỗi" in last.lower():
        return REV
    return BAD if (i == 0 and "Doanh thu" in last and False) else REV


def test_no_llm_rules_only(split, tmp_path):
    rows = Pipeline(PipelineConfig(llm={"backend": "none"})).predict(split, tmp_path)
    assert rows["q1"]["type"] == "number" and rows["q3"]["type"] == "abstain"
    assert (tmp_path / "submission.jsonl").exists() and (tmp_path / "logs" / "questions.jsonl").exists()


def test_codegen_vote_and_unanswerable(split, tmp_path):
    cfg = PipelineConfig(n_samples=3, use_plan=False, workers=2, max_repair=1)
    rows = Pipeline(cfg, llm=ScriptedLLM(llm_fn)).predict(split, tmp_path)
    assert rows["q1"]["type"] == "number"
    assert rows["q3"]["type"] == "unanswerable"
    log = [json.loads(l) for l in open(tmp_path / "logs" / "questions.jsonl")]
    assert all("elapsed_s" in l and "final" in l for l in log)
    assert any(c["source"] == "code" and c["code"] for l in log for c in l["candidates"])


def test_repair_loop(split, tmp_path):
    state = {"n": 0}
    def fn(msgs, p, i):
        last = msgs[-1]["content"]
        if "Code trên cho kết quả lỗi" in last:
            return REV
        return BAD
    cfg = PipelineConfig(n_samples=2, use_plan=False, use_rules=False, workers=2, max_repair=1, threshold=0.5)
    rows = Pipeline(cfg, llm=ScriptedLLM(fn)).predict(split, tmp_path, biz=["biz_900"], limit=1)
    log = json.loads(open(tmp_path / "logs" / "questions.jsonl").readline())
    assert any(c["source"] == "repair" and c["ok"] for c in log["candidates"])


def test_time_budget_abstains(split, tmp_path):
    rows = Pipeline(PipelineConfig(time_budget_s=-1)).predict(split, tmp_path)
    assert all(r["type"] == "abstain" for r in rows.values())


def test_prompt_contains_time_hints_and_rules():
    cal = None
    from datetime import date
    from datamate.qa.prompts import time_hints
    h = time_hints("doanh thu tuần rồi", date(2026, 3, 4), cal)
    assert "2026-02-23..2026-03-01" in h
    m = build_codegen_messages("q", date(2026, 3, 4), "SCHEMA", ["rule A"], [], h)
    assert "SCHEMA" in m[0]["content"] and "rule A" in m[1]["content"]
