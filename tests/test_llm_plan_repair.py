"""LLM plan post-processing: schema key order (guided decoding), period repair, concept guards."""
import json
import os

from datamate.planner_llm import PLAN_SCHEMA, concept_guard, order_plan, repair_periods

POOL = os.path.join(os.path.dirname(__file__), "..", "src", "datamate", "resources", "fewshot_pool.jsonl")


def _keys_in_schema_order(obj, props):
    idx = [list(props).index(k) for k in obj if k in props]
    return idx == sorted(idx)


def test_fewshot_plans_are_serialised_in_schema_order():
    # xgrammar accepts object properties only in schema order; few-shots must show that order
    period_props = PLAN_SCHEMA["properties"]["period"]["anyOf"][0]["properties"]
    for line in open(POOL, encoding="utf-8"):
        plan = order_plan(json.loads(line)["plan"])
        assert _keys_in_schema_order(plan, PLAN_SCHEMA["properties"])
        for k in ("period", "base"):
            if isinstance(plan.get(k), dict):
                assert _keys_in_schema_order(plan[k], period_props)
        assert order_plan(plan) == plan  # idempotent, content unchanged


def test_order_plan_keeps_content():
    p = {"op": "argtime", "grain": "day", "metric": "revenue", "period": {"kind": "month", "m": 5, "y": 2026}}
    o = order_plan(p)
    assert o == p and list(o) == ["op", "metric", "period", "grain"] and list(o["period"]) == ["kind", "y", "m"]


def test_repair_year_in_wrong_field_and_from_hint():
    hints = {"periods": [{"kind": "month", "m": 7, "y": 2025}]}
    tp = {"op": "value", "period": {"kind": "month", "m": 7, "n": 2025}}
    repair_periods(tp, None)
    assert tp["period"] == {"kind": "month", "m": 7, "y": 2025}
    tp = {"op": "value", "period": {"kind": "month", "m": 7, "q": 3, "date": None}}
    repair_periods(tp, hints)
    assert tp["period"] == {"kind": "month", "m": 7, "y": 2025}
    tp = {"op": "value", "period": {"kind": "month", "m": 1, "date": "2026"}}
    repair_periods(tp, None)
    assert tp["period"] == {"kind": "month", "m": 1, "y": 2026}


def test_repair_leaves_ambiguous_and_other_kinds_alone():
    hints = {"periods": [{"kind": "month", "m": 1, "y": 2025}, {"kind": "month", "m": 1, "y": 2026}]}
    tp = {"op": "compare", "period": {"kind": "month", "m": 1}, "base": {"kind": "range", "start": "2026-01-01",
                                                                         "end": "2026-01-17"}}
    repair_periods(tp, hints)
    assert tp["period"] == {"kind": "month", "m": 1}          # two candidate years: not guessed
    assert tp["base"]["start"] == "2026-01-01"               # range untouched


def test_concept_guard():
    assert concept_guard("thang 7/2025 cua hang lai rong duoc bao nhieu tien", {"op": "value", "metric": "gross_profit"})
    assert concept_guard("thang 6/2025 thu duoc bao nhieu tien khach tra no", {"op": "value", "metric": "revenue"})
    assert concept_guard("thang 6/2025 thu duoc bao nhieu tien khach tra no", {"op": "debt_flow"}) is None
    assert concept_guard("trong thang 9/2025 xe cho duoc bao nhieu dot hang", {"op": "value", "metric": "orders"})
    assert concept_guard("con may xe 4m3 chan, le bao nhieu m3", {"op": "stock", "mode": "qty"})
    assert concept_guard("con may xe 4m3 chan, le bao nhieu m3", {"op": "stock", "mode": "split"}) is None
    assert concept_guard("doanh thu thang 5/2025 la bao nhieu", {"op": "value", "metric": "revenue"}) is None
