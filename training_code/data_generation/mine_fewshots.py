"""Build the execution-verified few-shot pool for the LLM planner (training data only).

For every TRAIN question, the rule planner's plan is executed; the plan is kept only if its
answer matches the official train answer (score +1). Plans are converted to the text-mention
form the LLM emits (product/customer names instead of internal keys).
No public/private test data is read.  Output: src/datamate/resources/fewshot_pool.jsonl

usage: python training_code/data_generation/mine_fewshots.py --data data/train --cache .cache
"""
import argparse, collections, datetime as dt, json, os, sys
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from datamate.library import Engine                     # noqa: E402
from datamate.nlu import add_lexicon                     # noqa: E402
from datamate.period import Calendar                     # noqa: E402
from datamate.planner_llm import to_text_plan            # noqa: E402
from datamate.planner_rules import Ctx, plan             # noqa: E402
from datamate.run import execute_plan, load_biz          # noqa: E402
from datamate.scoring import score                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train")
ap.add_argument("--cache", default=".cache")
ap.add_argument("--out", default=os.path.join(ROOT, "src", "datamate", "resources", "fewshot_pool.jsonl"))
a = ap.parse_args()
assert os.path.exists(os.path.join(a.data, "answers.jsonl")), "few-shot mining needs TRAIN answers"
cal = Calendar(os.path.join(a.data, "calendar.csv"))
add_lexicon(open(os.path.join(a.data, "rulebook.md"), encoding="utf-8").read())
Q = [json.loads(l) for l in open(os.path.join(a.data, "questions.jsonl"), encoding="utf-8")]
R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, "answers.jsonl"), encoding="utf-8")}
by = collections.defaultdict(list)
for q in Q:
    by[q["business_id"]].append(q)
kept, stats = [], collections.Counter()
for biz in sorted(by):
    B = load_biz(a.data, biz, a.cache)
    for q in by[biz]:
        today = dt.date.fromisoformat(q["as_of_date"])
        ir, notes = plan(q["question"], Ctx(B, today, cal))
        if ir is None:
            stats["no_plan"] += 1
            continue
        ans, st, _ = execute_plan(ir, B, today, cal)
        if ans is None or score(ans, R[q["id"]]) != 1:
            stats["not_verified"] += 1
            continue
        tp = to_text_plan(ir, Engine(B, today, cal)) if ir["op"] != "unanswerable" else ir
        kept.append({"id": q["id"], "business_id": biz, "question": q["question"], "norm": notes["norm"],
                     "as_of_date": q["as_of_date"], "plan": tp})
        stats["kept"] += 1
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for k in kept:
        f.write(json.dumps(k, ensure_ascii=False, default=str) + "\n")
print(json.dumps(dict(stats)), "->", a.out)
