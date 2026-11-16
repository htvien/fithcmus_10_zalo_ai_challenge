"""Where does the system lose points?  Per (decision, op) precision from one scored run, a gate table to switch the
losing pairs off, and a leave-one-TYPE-out estimate of what that gate is worth on businesses of an unseen type.

usage:
  python eval/calibrate.py runs/x/logs/questions.jsonl --data data/train
        [--types types.json]       {"biz_101": "phone_shop", ...}  (default: one type per business)
        [--min-n 8] [--margin 0.10] [--out configs/gate_table.json] [--lot]

A pair is gated when it answered at least --min-n questions and its precision is below 0.5 + margin (break-even is
0.5: +1 for right, -1 for wrong). With --lot every type is held out in turn: the gate is chosen on the other types
only and applied to the held-out one, so the printed PA is an honest estimate for a business type never seen.
Use the gate table only with logs from a run whose train questions were NOT answered by in-sample rules, otherwise
the table inherits their optimism (see README, Measured results)."""
import argparse
import collections as C
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.scoring import pa, score  # noqa: E402

RULE_DECISIONS = ("rules", "rules_only", "agree", "disagree_rules", "vote_switch_rules")


def used_op(l: dict):
    d = (l.get("decision") or "").split("+")[0]
    if d.startswith("rw_"):
        ir = l.get("plan_rules_rw")
    elif d in RULE_DECISIONS:
        ir = l.get("plan_rules")
    else:
        ir = l.get("plan_llm2") if l.get("llm_pass") == 2 else l.get("plan_llm")
    return (ir or {}).get("op") or "?"


def load(log, data):
    refs = {}
    for ln in open(os.path.join(data, "answers.jsonl"), encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            refs[r["id"]] = r
    rows = []
    for ln in open(log, encoding="utf-8"):
        if not ln.strip():
            continue
        l = json.loads(ln)
        if l["id"] in refs:
            rows.append((l, refs[l["id"]]))
    return rows


def pair_stats(rows):
    st = C.defaultdict(lambda: [0, 0])   # (decision, op) -> [right, wrong]
    for l, ref in rows:
        a = l["answer"]
        if a.get("type") in (None, "abstain"):
            continue
        k = ((l.get("decision") or "?").split("+")[0], used_op(l))
        sc = score(a, ref)
        if sc > 0:
            st[k][0] += 1
        elif sc < 0:
            st[k][1] += 1
    return st


def choose(st, min_n, margin):
    return sorted(k for k, (r, w) in st.items() if r + w >= min_n and r / (r + w) < 0.5 + margin)


def apply(rows, gate):
    P, R = {}, {}
    g = set(gate)
    for l, ref in rows:
        a = l["answer"]
        k = ((l.get("decision") or "?").split("+")[0], used_op(l))
        if a.get("type") not in (None, "abstain") and (k in g or (k[0], "*") in g):
            a = {"type": "abstain"}
        P[l["id"]], R[l["id"]] = a, ref
    return pa(P, R)


def show(r, tag):
    print(f"{tag:<34} PA={r['pa']:+.4f}  +{r['correct']} -{r['wrong']} 0:{r['abstain']}  "
          f"acc_answered={r['acc_answered']:.3f}  coverage={r['coverage']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--types", default=None)
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lot", action="store_true")
    a = ap.parse_args()
    rows = load(a.log, a.data)
    types = json.load(open(a.types, encoding="utf-8")) if a.types else {}
    ty = lambda l: types.get(l.get("business_id"), l.get("business_id"))  # noqa: E731
    st = pair_stats(rows)
    print(f"{'decision':<26}{'op':<24}{'n':>5}{'right':>7}{'wrong':>7}{'prec':>7}{'net':>6}")
    for (d, o), (r, w) in sorted(st.items(), key=lambda kv: kv[1][0] - kv[1][1]):
        print(f"{d:<26}{o:<24}{r + w:>5}{r:>7}{w:>7}{r / max(1, r + w):>7.2f}{r - w:>6}")
    gate = choose(st, a.min_n, a.margin)
    print("\ngate (in-sample):", gate or "none")
    show(apply(rows, []), "current")
    show(apply(rows, gate), "with gate (in-sample, optimistic)")
    if a.lot:
        tys = sorted({ty(l) for l, _ in rows})
        base_P, lot_P, R = {}, {}, {}
        for t in tys:
            tr = [(l, r) for l, r in rows if ty(l) != t]
            te = [(l, r) for l, r in rows if ty(l) == t]
            g = set(choose(pair_stats(tr), a.min_n, a.margin))
            for l, ref in te:
                an = l["answer"]
                k = ((l.get("decision") or "?").split("+")[0], used_op(l))
                R[l["id"]], base_P[l["id"]] = ref, an
                lot_P[l["id"]] = {"type": "abstain"} if an.get("type") not in (None, "abstain") and k in g else an
        print()
        show(pa(base_P, R), "leave-one-type-out: current")
        show(pa(lot_P, R), "leave-one-type-out: with gate")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"abstain": [list(k) for k in gate], "min_n": a.min_n, "margin": a.margin}, f, ensure_ascii=False, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
