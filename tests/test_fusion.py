"""Fusion policy, LLM JSON parsing and rule binder (no model needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.planner_llm import PLAN_SCHEMA, RuleBinder, parse_json  # noqa: E402
from datamate.run import fuse  # noqa: E402

N1 = {"type": "number", "answer": 1}
N2 = {"type": "number", "answer": 2}
U = {"type": "unanswerable", "reason": "x"}


def test_fuse_agreement_and_preferences():
    assert fuse(N1, N1, {"op": "value"}, [], {})[1] == "agree"
    assert fuse(N1, None, None, [], {}) == (N1, "rules_only")
    assert fuse(None, N2, {"op": "value"}, [], {}) == (N2, "llm_only")
    assert fuse(None, N2, {"op": "value"}, ["product 'x' not found"], {})[0]["type"] == "abstain"
    assert fuse(None, N2, {"op": "weird"}, [], {})[0]["type"] == "abstain"
    assert fuse(N1, N2, {"op": "value"}, [], {"on_disagreement": "rules"})[0] == N1
    assert fuse(N1, N2, {"op": "value"}, [], {"on_disagreement": "abstain"})[0]["type"] == "abstain"


def test_llm_unanswerable_only_when_subjective():
    assert fuse(None, U, {"op": "unanswerable", "reason": "Câu hỏi chủ quan"}, [], {})[1] == "llm_unanswerable"
    assert fuse(None, U, {"op": "unanswerable", "reason": "không có dữ liệu"}, [], {})[0]["type"] == "abstain"


def test_parse_json_variants():
    assert parse_json('{"op": "value"}') == {"op": "value"}
    assert parse_json('Here: {"op": "top", "k": 3} done') == {"op": "top", "k": 3}
    assert parse_json("not json") is None


def test_schema_is_closed():
    assert PLAN_SCHEMA["additionalProperties"] is False and "op" in PLAN_SCHEMA["required"]


def test_rule_binder():
    rb = RuleBinder("## 3. Xếp hạng\n| Luật | Mặc định |\n|---|---|\n| Khách sộp nhất | khách có AOV cao nhất, từ 3 đơn |\n"
                    "| Tháng này | từ ngày 1 đến hết hôm nay |\n")
    assert [r["term"] for r in rb.top("khach sop nhat thang 3/2026 la ai")][0] == "Khách sộp nhất"
    assert rb.top("doanh thu thang 3/2026") == []
