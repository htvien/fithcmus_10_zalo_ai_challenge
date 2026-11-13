"""Compare two submission.jsonl files (same input): exact agreement and, with answers, |PA1 - PA2| (Rule 8).
usage: python tools/repro_check.py run1/submission.jsonl run2/submission.jsonl [--answers data/train/answers.jsonl]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.scoring import pa
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--answers")
x = ap.parse_args()
A = {json.loads(l)["id"]: json.loads(l) for l in open(x.a) if l.strip()}
B = {json.loads(l)["id"]: json.loads(l) for l in open(x.b) if l.strip()}
diff = [k for k in A if A[k] != B.get(k)]
out = {"n": len(A), "identical": len(A) - len(diff), "flips": len(diff), "examples": diff[:10]}
if x.answers:
    R = {json.loads(l)["id"]: json.loads(l) for l in open(x.answers)}
    R = {k: v for k, v in R.items() if k in A}
    p1, p2 = pa(A, R)["pa"], pa(B, R)["pa"]
    out.update({"pa_a": p1, "pa_b": p2, "abs_diff": abs(p1 - p2), "within_0.03": abs(p1 - p2) <= 0.03})
print(json.dumps(out, indent=1))
