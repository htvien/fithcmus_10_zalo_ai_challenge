"""Offline re-scoring of fusion policies from one recorded run (logs contain answer_rules / answer_llm).
usage: python eval/refuse.py runs/<run>/logs/questions.jsonl [--data data/train]"""
import argparse, collections, itertools, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.run import fuse
from datamate.scoring import pa
ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("--data", default="data/train")
a = ap.parse_args()
R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, "answers.jsonl"))}
L = [json.loads(l) for l in open(a.log)]
def run(policy, only=None):
    P = {}
    for l in L:
        a0, a1, a2 = l.get("answer_rules"), l.get("answer_llm"), l.get("answer_codegen")
        if policy.get("codegen_single"):
            a2 = a2 or l.get("answer_codegen_single")
        if only == "rules": a1 = a2 = None
        if only == "llm": a0 = None
        ir1 = l.get("plan_llm2") or l.get("plan_llm") or ({"op": "unanswerable", "reason": (a1 or {}).get("reason")}
                                                       if (a1 or {}).get("type") == "unanswerable" else None)
        ans, _ = fuse(a0, a1, ir1, l.get("llm_problems") or [], policy)
        if ans["type"] == "abstain" and a2 is not None:
            if a2["type"] != "unanswerable" and policy.get("accept_codegen"):
                ans = a2
            elif a2["type"] == "unanswerable" and policy.get("accept_codegen_unanswerable"):
                ans = a2
        P[l["id"]] = ans
    return pa(P, {k: v for k, v in R.items() if k in {l["id"] for l in L}})
print("rules only ", run({}, "rules"))
print("llm only   ", run({}, "llm"))
best = None
for dis, only, unans, cg, cg1 in itertools.product(["rules", "llm", "abstain"], [True, False], [False, True],
                                                   [False, True], [False, True]):
    if cg1 and not cg:
        continue
    pol = {"on_disagreement": dis, "accept_llm_only": only, "accept_llm_unanswerable": unans,
           "accept_codegen": cg, "codegen_single": cg1}
    r = run(pol)
    print(f"hybrid {json.dumps(pol)} -> PA={r['pa']:.4f} +{r['correct']} -{r['wrong']} 0:{r['abstain']}")
    if best is None or r["pa"] > best[1]["pa"]:
        best = (pol, r)
print("BEST", json.dumps(best[0]), json.dumps(best[1]))
