"""Replay saved plans and audit deterministic fixes without loading any model.

Run from the workspace root:
  python archive/eval/cpu_audit.py --split public_test --workers 4
  python archive/eval/cpu_audit.py --split train --workers 4

Saved model generations are evidence only. This command never trains a model or
uses a network/backend. Question IDs are used solely to join and report records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

# These optional accelerators in the local Anaconda installation were compiled
# against NumPy 1. Pandas works with its own CPU implementation without them.
sys.modules["numexpr"] = None
sys.modules["bottleneck"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def process_business(task):
    split, biz, entries, cache, out_dir = task
    from datamate import planner_llm
    from datamate.nlu import add_lexicon
    from datamate.period import Calendar
    from datamate.run import execute_plan, fuse, load_biz, rules_row, vote, plan_from_text
    from datamate.rewrite import rw_vote
    from datamate.consistency import violations
    from datamate.entities import Linker
    import yaml

    data = Path("data") / split
    rb = (data / "rulebook.md").read_text(encoding="utf-8")
    add_lexicon(rb)
    planner_llm.set_rulebook(rb)
    cal = Calendar(str(data / "calendar.csv"))
    policy = yaml.safe_load(Path("archive/configs/inference_config.yaml").read_text(encoding="utf-8"))["fusion"]
    B = load_biz(str(data), biz, cache)
    # Reuse the business's catalogue index across saved generations. The
    # canonical business is immutable during this replay.
    linker = Linker(B)
    result = []
    for entry in entries:
        e = dict(entry)
        today = dt.date.fromisoformat(e["as_of_date"])
        old = e["answer"]
        ir0, ir1, ir3 = e.get("plan_rules"), e.get("plan_llm"), e.get("plan_llm3")

        def execute_if(plan, previous):
            # Do not resurrect an LLM plan rejected by the semantic guards.
            if plan is None or previous is None:
                return previous
            return execute_plan(plan, B, today, cal)[0]

        a0 = execute_if(ir0, e.get("answer_rules"))
        llm_log = {"norm": e.get("norm")}
        hints = {"periods": e.get("periods_hint") or []}
        a1, ir1, problems = plan_from_text(e.get("llm_raw"), {}, B, today, llm_log, "llm", cal, hints, linker=linker)
        if e.get("llm2_raw") is not None:
            a2, ir2, p2 = plan_from_text(e["llm2_raw"], {}, B, today, llm_log, "llm2", cal, hints, linker=linker)
            if (a1 is None or a1["type"] == "unanswerable") and a2 is not None and a2["type"] != "unanswerable":
                a1, ir1, problems = a2, ir2, p2
        a3, ir3, p3 = (None, None, [])
        if e.get("llm3_raw") is not None:
            a3, ir3, p3 = plan_from_text(e["llm3_raw"], {}, B, today, llm_log, "llm3", cal, hints, linker=linker)
            if p3:
                a3 = None
        rule_log = {}
        # New deterministic coverage is tried for abstentions only. Existing
        # successful plans are replayed, so model prompt changes are irrelevant.
        if old["type"] == "abstain":
            row = rules_row(e, B, None, cal)
            rule_log = row[3]
            ir0, a0 = rule_log.get("plan_rules"), row[2]

        ans, decision = fuse(a0, a1, ir1, problems, policy,
                             norm=e.get("norm"), ir0=ir0)
        if a3 is not None and not e.get("problems_llm3"):
            ans, decision = vote(ans, decision, a0, a1, a3, policy,
                                 norm=e.get("norm"), ir0=ir0, ir1=ir1, ir3=ir3)
        # Replay the logged rewrite plan rather than generating another rewrite.
        rw_plan = e.get("plan_rules_rw")
        rw_answer = execute_if(rw_plan, e.get("answer_rules_rw"))
        if e.get("rw_raw") is not None:
            ans, decision = rw_vote(ans, decision, rw_answer, rw_plan, a1, a3,
                                    e.get("norm"), policy)
        if ans["type"] == "abstain" and e.get("answer_codegen") is not None:
            ans = e["answer_codegen"]
        rec = {"id": e["id"], **ans}
        result.append({"id": e["id"], "business_id": biz, "question": e["question"],
                       "before": old, "after": rec, "decision_before": e["decision"],
                       "decision_after": decision, "plan_rules": ir0, "plan_llm": ir1,
                       "answer_rules": a0, "answer_llm": a1,
                       "violations_rules": violations(e.get("norm"), ir0, a0),
                       "violations_llm": violations(e.get("norm"), ir1, a1),
                       "new_rule_log": rule_log})
    write_jsonl(Path(out_dir) / f"{biz}.jsonl", result)
    return biz, len(result), B.warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["train", "public_test"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-biz")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true", help="reuse completed business audit files in --out")
    args = ap.parse_args()
    run_name = "hybrid" if args.split == "train" else "public_hybrid"
    entries = read_jsonl(f"runs/uploaded/runs/{run_name}/logs/questions.jsonl")
    by_biz = defaultdict(list)
    for e in entries:
        if not args.only_biz or e["business_id"] in args.only_biz.split(","):
            by_biz[e["business_id"]].append(e)
    out = Path(args.out or f"runs/cpu_audit_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    cache = f"runs/cache_{'train' if args.split == 'train' else 'public'}"
    tasks = [(args.split, b, es, cache, str(out)) for b, es in by_biz.items()
             if not args.resume or not (out / f"{b}.jsonl").exists()]
    warnings = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(process_business, t) for t in tasks]):
            biz, n, warns = fut.result()
            warnings[biz] = warns
            print(biz, n, "done", warns, flush=True)
    all_rows = [r for b in by_biz for r in read_jsonl(out / f"{b}.jsonl")]
    write_jsonl(out / "audit.jsonl", all_rows)
    write_jsonl(out / "submission.jsonl", [r["after"] for r in all_rows])

    def value(a):
        return a.get("type"), a.get("answer")

    changes = [r for r in all_rows if value(r["before"]) != value(r["after"])]
    write_jsonl(out / "changes.jsonl", changes)
    report = {"split": args.split, "n": len(all_rows), "changed": len(changes),
              "types": dict(Counter(r["after"]["type"] for r in all_rows)),
              "warnings": warnings,
              "best_submission_sha256": hashlib.sha256(Path("best_submission.jsonl").read_bytes()).hexdigest()}
    if args.split == "train":
        from datamate.scoring import pa, score
        refs = {r["id"]: r for r in read_jsonl("data/train/answers.jsonl")}
        refs = {r["id"]: refs[r["id"]] for r in all_rows}
        report["before"] = pa({r["id"]: r["before"] for r in all_rows}, refs)
        report["after"] = pa({r["id"]: r["after"] for r in all_rows}, refs)
        for r in changes:
            r["score_before"] = score(r["before"], refs[r["id"]])
            r["score_after"] = score(r["after"], refs[r["id"]])
        write_jsonl(out / "changes.jsonl", changes)
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
