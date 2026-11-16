"""ID-28: sanity gates, gate table and the calibration tool (no model, no data directory needed)."""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.sanity import GateTable, guard, implausible, used_plan  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def N(x):
    return {"type": "number", "answer": x}


def test_valid_answers_pass():
    assert implausible(N(1234567), {"op": "value", "metric": "revenue"}) == []
    assert implausible(N(-5), {"op": "value", "metric": "revenue"}) == []          # a negative revenue can be real
    assert implausible({"type": "percent", "answer": 37.5}, {"op": "share"}) == []
    assert implausible({"type": "date", "answer": "2026-03-07"}) == []
    assert implausible({"type": "date", "answer": "2026-03"}) == []
    assert implausible({"type": "table", "answer": {"columns": ["a", "b"], "rows": [["x", 1]]}}) == []
    assert implausible({"type": "list", "answer": []}, {"op": "unsold"}) == []     # "no unsold item" is an answer
    assert implausible({"type": "unanswerable", "reason": "x"}) == []
    assert implausible({"type": "abstain"}) == []


def test_impossible_answers_are_caught():
    assert implausible(N(float("nan")))
    assert implausible(N(-3), {"op": "count_days"})
    assert implausible(N(2.5), {"op": "count_orders_threshold"})
    assert implausible(N(-1), {"op": "value", "metric": "orders"})
    assert implausible({"type": "percent", "answer": 140}, {"op": "share"})
    assert implausible({"type": "percent", "answer": 140}, {"op": "share", "den_filters": {"x": 1}}) == []
    assert implausible({"type": "percent", "answer": -2}, {"op": "share", "den_filters": {"x": 1}})
    assert implausible({"type": "percent", "answer": 101}, {"op": "value", "metric": "cancel_rate"})
    assert implausible({"type": "date", "answer": "2026-02-30"})
    assert implausible({"type": "date", "answer": "03/2026"})
    assert implausible({"type": "string", "answer": "  "})
    assert implausible({"type": "list", "answer": []}, {"op": "series", "periods": [1, 2]})
    assert implausible({"type": "list", "answer": [1, None]}, {"op": "multi"})
    assert implausible({"type": "list", "answer": [1]}, {"op": "series", "periods": [1, 2]})
    assert implausible({"type": "list", "answer": ["a", "b", "c"]}, {"op": "top", "k": 2})
    assert implausible({"type": "table", "answer": {"columns": ["a", "b"], "rows": [["x"]]}})
    assert implausible({"type": "table", "answer": {"columns": ["a"], "rows": []}})
    assert implausible({"type": "weird", "answer": 1})


def test_guard_and_gate_table():
    gate = GateTable(pairs=[["rules_only", "value"], ["llm_only", "*"]])
    ans, dec, why = guard(N(5), "rules_only", {"op": "value"}, {"sanity": True}, gate)
    assert ans["type"] == "abstain" and dec == "rules_only+guard" and why
    assert guard(N(5), "rules_only+confirmed", {"op": "value"}, {}, gate)[0]["type"] == "abstain"
    assert guard(N(5), "rules_only", {"op": "top"}, {}, gate)[0] == N(5)
    assert guard(N(5), "llm_only", {"op": "debt"}, {}, gate)[0]["type"] == "abstain"
    assert guard(N(5), "agree", {"op": "value"}, {}, gate)[0] == N(5)
    # sanity off: only the gate table acts
    assert guard(N(-1), "agree", {"op": "count_days"}, {"sanity": False}, None)[0] == N(-1)
    assert guard(N(-1), "agree", {"op": "count_days"}, {"sanity": True}, None)[0]["type"] == "abstain"
    # abstain and unanswerable pass through untouched
    assert guard({"type": "abstain"}, "none", None, {}, gate)[2] == []
    assert guard({"type": "unanswerable", "reason": "r"}, "llm_unanswerable", None, {}, None)[0]["type"] == "unanswerable"


def test_used_plan_picks_the_plan_that_produced_the_answer():
    ir0, ir1 = {"op": "value"}, {"op": "compare"}
    assert used_plan(N(1), N(1), ir0, N(2), ir1) is ir0
    assert used_plan(N(2), N(1), ir0, N(2), ir1) is ir1
    assert used_plan(N(9), N(1), ir0, N(2), ir1) is None


def test_gate_file_roundtrip(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"abstain": [["disagree_rules", "top"]]}))
    g = GateTable(str(p))
    assert g and g.blocks("disagree_rules+confirmed", "top") and not g.blocks("disagree_rules", "value")
    assert not GateTable(None)


def test_calibrate_end_to_end(tmp_path):
    data = tmp_path / "train"
    data.mkdir()
    refs, logs = [], []

    def add(i, biz, decision, plan, ans, ref):
        refs.append({"id": i, "type": "number", "answer": ref})
        logs.append({"id": i, "business_id": biz, "decision": decision, "plan_rules": plan, "plan_llm": plan,
                     "answer": {"id": i, "type": "number", "answer": ans}})

    n = 0
    for biz in ("b1", "b2", "b3", "b4"):
        for _ in range(10):      # llm_only/top: always wrong; agree/value: always right
            n += 1
            add(f"q{n}", biz, "llm_only", {"op": "top"}, 1, 2)
            n += 1
            add(f"q{n}", biz, "agree", {"op": "value"}, 3, 3)
    (data / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in refs))
    log = tmp_path / "q.jsonl"
    log.write_text("\n".join(json.dumps(l) for l in logs))
    types = tmp_path / "t.json"
    types.write_text(json.dumps({"b1": "A", "b2": "A", "b3": "B", "b4": "B"}))
    out = tmp_path / "gate.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "eval", "calibrate.py"), str(log), "--data", str(data),
                        "--types", str(types), "--lot", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["abstain"] == [["llm_only", "top"]]
    assert "leave-one-type-out: with gate" in r.stdout
    pa_lines = [x for x in r.stdout.splitlines() if x.startswith("leave-one-type-out")]
    cur, gated = (float(x.split("PA=")[1].split()[0]) for x in pa_lines)
    assert gated > cur          # 0 -> +0.5 : the loss-making pair is removed on unseen types too


def _synthetic_run(tmp_path, gate=None):
    """Real run.main (rule planner, no model) over a synthetic shop; returns (submission, log) records."""
    import datetime as dt
    sys.path.insert(0, os.path.dirname(__file__))
    from test_synthetic import ORD, write_business
    from datamate.run import main
    data = tmp_path / "data_root"
    write_business(str(data / "data" / "syn"), ORD)
    (data / "questions.jsonl").write_text(json.dumps(
        {"id": "q1", "business_id": "syn", "as_of_date": "2025-04-14",
         "question": "Doanh thu tháng 3/2025 là bao nhiêu?"}, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("planner: rules\nfusion:\n  sanity: true\n" + (f"  gate_table: {gate}\n" if gate else ""))
    out = tmp_path / "out" if not gate else tmp_path / "out_gated"
    main(["--data", str(data), "--out", str(out), "--config", str(cfg)])
    sub = [json.loads(l) for l in open(out / "submission.jsonl", encoding="utf-8")]
    log = [json.loads(l) for l in open(out / "logs" / "questions.jsonl", encoding="utf-8")]
    return sub, log


def test_run_end_to_end_and_gate_table(tmp_path):
    sub, log = _synthetic_run(tmp_path)
    assert sub[0]["type"] == "number" and log[0]["decision"] == "rules" and "sanity" not in log[0]
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"abstain": [["rules", "value"]]}))
    sub2, log2 = _synthetic_run(tmp_path, gate=str(gate))
    assert sub2[0]["type"] == "abstain" and log2[0]["decision"] == "rules+guard"
    assert log2[0]["sanity"] == ["gate table: rules / value"]
