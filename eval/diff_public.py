"""Answers that differ between two offline public replays (DUMP files of eval/replay_llm.py).
usage: python eval/diff_public.py <old pub_dump.jsonl> <new pub_dump.jsonl>"""
import json
import sys

A = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
B = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[2])}


def s(x):
    return json.dumps(x.get("answer", x["type"]), ensure_ascii=False)[:90]


n = 0
for k in A:
    if s(A[k]["sub"]) != s(B[k]["sub"]):
        n += 1
        print(f"{B[k]['biz']} {k} {B[k]['q'][:110]}\n   {s(A[k]['sub'])} [{A[k]['decision']}] -> {s(B[k]['sub'])} [{B[k]['decision']}]")
print("changed", n)
