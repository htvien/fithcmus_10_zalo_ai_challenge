"""Oracle test of the LLM path: feed each verified text plan back through resolve_plan + execute.
Measures how often a *perfect* LLM plan reproduces the train answer (upper bound of the LLM path)."""
import collections, datetime as dt, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.period import Calendar
from datamate.planner_llm import resolve_plan
from datamate.run import execute_plan, load_biz
from datamate.scoring import score
data = sys.argv[1] if len(sys.argv) > 1 else "data/train"
cal = Calendar(os.path.join(data, "calendar.csv"))
R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(data, "answers.jsonl"))}
pool = [json.loads(l) for l in open("src/datamate/resources/fewshot_pool.jsonl")]
c, bad = collections.Counter(), collections.Counter()
cur = None
for it in pool:
    if cur != it["business_id"]:
        B = load_biz(data, it["business_id"], ".cache"); cur = it["business_id"]
    today = dt.date.fromisoformat(it["as_of_date"])
    if it["plan"]["op"] == "unanswerable":
        c[1] += 1; continue
    ir, probs = resolve_plan(it["plan"], B, today)
    if probs:
        c["unresolved"] += 1; bad[(it["plan"]["op"], probs[0][:40])] += 1; continue
    ans, st, _ = execute_plan(ir, B, today, cal)
    s = score(ans, R[it["id"]]) if ans else 0
    c[s] += 1
    if s != 1: bad[(it["plan"]["op"], st[:40])] += 1
print(dict(c)); print(bad.most_common(15))
