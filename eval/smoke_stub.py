"""Plumbing smoke test of every LLM pass (plan, thinking retry, rewrite, verification) with a stub backend, no GPU.
usage: PYTHONPATH=src python eval/smoke_stub.py [business_id]"""
import json
import sys

import yaml

sys.path.insert(0, "src")
from datamate.period import Calendar  # noqa: E402
from datamate.planner_llm import FewShot  # noqa: E402
from datamate.run import Solver, load_biz  # noqa: E402


class Stub:
    def generate(self, batch, schema, max_tokens, thinking=False):
        out = []
        for m in batch:
            u = m[-1]["content"]
            if schema is not None and "cau_hoi" in json.dumps(schema):
                q = u.split("Câu hỏi:", 1)[1].strip()
                out.append({"text": json.dumps({"cau_hoi": q}, ensure_ascii=False), "reasoning": None})
            else:
                out.append({"text": json.dumps({"op": "value", "metric": "orders", "period": {"kind": "today"}, "filters": {}}),
                            "reasoning": "stub" if thinking else None})
        return out


biz = sys.argv[1] if len(sys.argv) > 1 else "dev_009"
cfg = yaml.safe_load(open("configs/inference_config.yaml"))
cal = Calendar("data/public_test/calendar.csv")
S = Solver({**cfg, "planner": "rules"}, cal)
S.mode, S.backend = "hybrid", Stub()
S.fewshot = FewShot("src/datamate/resources/fewshot_pool.jsonl")
qs = [q for q in map(json.loads, open("data/public_test/questions.jsonl")) if q["business_id"] == biz][:12]
B = load_biz("data/public_test", biz, ".cache")
for rec, log, ms in S.solve_business(qs, B, None):
    print(log["decision"], rec.get("type"), "| rw:", log.get("rw_q"), "|", log.get("status_rules_rw"), "| llm3 input:", log.get("llm3_input"))
