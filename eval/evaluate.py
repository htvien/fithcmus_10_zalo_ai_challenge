"""Score a submission against train answers and print PA with breakdowns.

usage: python eval/evaluate.py <submission.jsonl> [--log logs/questions.jsonl] [--errors out.tsv] [--biz a,b]"""
import argparse
import collections as C
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "experiments"))
from datamate.scoring import pa, score  # noqa: E402

try:
    from intents import tag  # coarse intent tag, for reporting only
except Exception:  # pragma: no cover
    def tag(q):
        return "?"

ap = argparse.ArgumentParser()
ap.add_argument("sub")
ap.add_argument("--data", default="data/train")
ap.add_argument("--log", default=None)
ap.add_argument("--errors", default=None)
ap.add_argument("--biz", default=None)
a = ap.parse_args()

Q = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, "questions.jsonl"))}
R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, "answers.jsonl"))}
P = {}
for l in open(a.sub):
    if l.strip():
        r = json.loads(l)
        P[r["id"]] = r
LOG = {}
if a.log and os.path.exists(a.log):
    for l in open(a.log):
        r = json.loads(l)
        LOG[r["id"]] = r
if a.biz:
    keep = set(a.biz.split(","))
    R = {k: v for k, v in R.items() if Q[k]["business_id"] in keep}
res = pa(P, R)
print("OVERALL", json.dumps(res))
by_t, by_b, by_rt = C.defaultdict(C.Counter), C.defaultdict(C.Counter), C.defaultdict(C.Counter)
rows = []
for qid, ref in R.items():
    s = score(P.get(qid), ref)
    q = Q[qid]
    t = tag(q["question"])
    by_t[t][s] += 1
    by_b[q["business_id"]][s] += 1
    by_rt[ref["type"]][s] += 1
    if s <= 0:
        lg = LOG.get(qid, {})
        rows.append((t, s, q["business_id"], qid, q["question"], json.dumps(P.get(qid), ensure_ascii=False)[:150],
                     json.dumps({k: ref.get(k) for k in ("type", "answer")}, ensure_ascii=False)[:150],
                     lg.get("status"), json.dumps(lg.get("plan"), ensure_ascii=False)[:300], lg.get("norm")))


def line(name, c):
    n = sum(c.values())
    return f"{name:24s} n={n:4d}  +{c[1]:4d} -{c[-1]:4d} 0:{c[0]:4d}  PA={(c[1]-c[-1])/n:+.3f}"


print("\n-- by intent (coarse tag)")
for k, c in sorted(by_t.items(), key=lambda kv: -sum(kv[1].values())):
    print(line(k, c))
print("\n-- by reference type")
for k, c in sorted(by_rt.items(), key=lambda kv: -sum(kv[1].values())):
    print(line(k, c))
print("\n-- by business")
for k, c in sorted(by_b.items()):
    print(line(k, c))
if a.errors:
    with open(a.errors, "w") as f:
        for r in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
            f.write("\t".join(str(x) for x in r) + "\n")
