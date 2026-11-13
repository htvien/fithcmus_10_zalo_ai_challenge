"""Re-score a recorded hybrid run after changing the deterministic post-processing (no GPU needed).

The LLM texts logged in questions.jsonl (llm_raw = pass 1, llm2_raw = pass 2) are re-parsed, period-repaired,
resolved and executed with the CURRENT code, then fused with the logged rule answer. The model is not re-run, so
changes to prompts or the grammar are not measured here, only changes to parsing / repair / resolution / execution.

usage: python eval/replay_llm.py <run_dir> [--data data/train] [--cache .cache] [--no-repair] [--rules-log <fresh rules run>/logs/questions.jsonl]"""
import argparse
import collections as C
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import yaml  # noqa: E402

from datamate import planner_llm  # noqa: E402
from datamate.period import Calendar  # noqa: E402
from datamate.run import fuse, load_biz, plan_from_text, vote  # noqa: E402
from datamate.scoring import pa, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--data", default="data/train")
ap.add_argument("--cache", default=".cache")
ap.add_argument("--no-repair", action="store_true")
ap.add_argument("--rules-log", default=None, help="questions.jsonl of a fresh rules run: use its answer_rules (after data-layer changes)")
ap.add_argument("--out", default=None, help="write the re-fused submission.jsonl here")
ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "inference_config.yaml"))
a = ap.parse_args()
ap2 = os.environ.get("NO_GUARD")
if a.no_repair:
    planner_llm.repair_periods = lambda tp, hints: []
if ap2:
    planner_llm.concept_guard = lambda q, ir: None
pol = (yaml.safe_load(open(a.config)) or {}).get("fusion", {})
if os.environ.get("VERIFY") is not None:
    pol["verify"] = os.environ["VERIFY"]
if os.environ.get("CONSISTENCY") is not None:
    pol["consistency"] = os.environ["CONSISTENCY"] == "1"
cal = Calendar(os.path.join(a.data, "calendar.csv"))
_rb = os.path.join(a.data, "rulebook.md")
if os.path.exists(_rb):  # same start-up as run.py: lexicon + rulebook-dependent checks
    from datamate.nlu import add_lexicon
    _t = open(_rb, encoding="utf-8").read()
    add_lexicon(_t)
    planner_llm.set_rulebook(_t)
_ans = os.path.join(a.data, "answers.jsonl")
R = {json.loads(l)["id"]: json.loads(l) for l in open(_ans)} if os.path.exists(_ans) else {}  # public: no labels
L = [json.loads(l) for l in open(os.path.join(a.run, "logs", "questions.jsonl"))]
if a.rules_log:
    RL = {e["id"]: e for e in map(json.loads, open(a.rules_log))}
    for e in L:
        e["answer_rules"] = RL[e["id"]].get("answer_rules", RL[e["id"]].get("answer"))
        e["plan_rules"] = RL[e["id"]].get("plan_rules", e.get("plan_rules"))
        e["norm"] = RL[e["id"]].get("norm") or e.get("norm")  # normaliser changes reach the LLM-side checks too
P, dec, old, DEC, LL = {}, C.defaultdict(C.Counter), {}, {}, {}
B, cur = None, None
for e in L:
    if e["business_id"] != cur:
        cur = e["business_id"]
        B = load_biz(a.data, cur, a.cache)
    today = dt.date.fromisoformat(e["as_of_date"])
    hints = {"periods": e.get("periods_hint") or []}
    log = {"norm": e.get("norm")}
    a1, ir1, p1 = plan_from_text(e.get("llm_raw"), {}, B, today, log, "llm", cal, hints)
    if e.get("llm2_raw") is not None:
        a2, ir2, p2 = plan_from_text(e.get("llm2_raw"), {}, B, today, log, "llm2", cal, hints)
        if (a1 is None or a1["type"] == "unanswerable") and a2 is not None and a2["type"] != "unanswerable":
            a1, ir1, p1 = a2, ir2, p2
    ans, d = fuse(e.get("answer_rules"), a1, ir1, p1, pol, norm=e.get("norm"), ir0=e.get("plan_rules"))
    if e.get("llm3_raw") is not None:   # ID-23 verification plan (third voter)
        a3, ir3, p3 = plan_from_text(e.get("llm3_raw"), {}, B, today, log, "llm3", cal, hints)
        if not p3:
            ans, d = vote(ans, d, e.get("answer_rules"), a1, a3, pol, norm=e.get("norm"), ir0=e.get("plan_rules"), ir1=ir1, ir3=ir3)
    if e.get("rw_raw") is not None:     # ID-26 rewrite voter: the rule planner on the logged rewrite
        from datamate.rewrite import rw_vote
        from datamate.run import rules_on_rewrite
        a0r, ir0r = rules_on_rewrite({"id": e["id"], "question": e["question"], "as_of_date": e["as_of_date"],
                                      "business_id": e["business_id"]}, e["rw_raw"], B, cal, log)
        ans, d = rw_vote(ans, d, a0r, ir0r, a1, a3 if e.get("llm3_raw") is not None and not p3 else None,
                         e.get("norm"), pol)
    ac = e.get("answer_codegen")
    if ans["type"] == "abstain" and ac is not None and ac["type"] != "unanswerable" and pol.get("accept_codegen"):
        ans, d = ac, "codegen"
    P[e["id"]] = {"id": e["id"], **ans}
    DEC[e["id"]] = d
    LL[e["id"]] = (a1, ir1, p1, log.get("status_llm"))
    old[e["id"]] = e["answer"]
    ref = R.get(e["id"])
    dec[d][score(ans, ref) if ref else "n"] += 1
    dec["_llm_alone"][(score(a1, ref) if a1 is not None else 0) if ref else ("n" if a1 is not None else 0)] += 1
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for e in L:
            f.write(json.dumps(P[e["id"]], ensure_ascii=False) + "\n")
    print("wrote", a.out, len(P))
if R:
    Rk = {k: R[k] for k in P}
    print("before", json.dumps(pa(old, Rk)))
    print("after ", json.dumps(pa(P, Rk)))
print("types", dict(C.Counter(p["type"] for p in P.values())), "| before", dict(C.Counter(v["type"] for v in old.values())))
for d, c in sorted(dec.items(), key=lambda x: -sum(x[1].values())):
    print(f"  {d:28s} {dict(c)}")
if os.environ.get("DUMP"):
    with open(os.environ["DUMP"], "w") as f:
        for e in L:
            f.write(json.dumps({"id": e["id"], "q": e["question"], "biz": e["business_id"], "sub": P[e["id"]], "decision": DEC[e["id"]],
                                "ref": R.get(e["id"]), "s": score(P[e["id"]], R[e["id"]]) if R else None, "rules": e.get("answer_rules"),
                                "plan_rules": e.get("plan_rules"), "llm_raw": e.get("llm_raw"),
                                "llm": LL[e["id"]][0], "plan_llm": LL[e["id"]][1], "llm_status": LL[e["id"]][3], "norm": e.get("norm"),
                                "llm2_raw": e.get("llm2_raw"), "hint": e.get("periods_hint")}, ensure_ascii=False, default=str) + "\n")
