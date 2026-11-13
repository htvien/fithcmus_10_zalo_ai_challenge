"""Validate submission.jsonl + logs against the official format (rubric §Submission, guideline §3).
usage: python tools/validate_submission.py <questions.jsonl> <result_dir>"""
import json, math, os, sys
qpath, res = sys.argv[1], sys.argv[2]
ids = [json.loads(l)["id"] for l in open(qpath) if l.strip()]
sub = [json.loads(l) for l in open(os.path.join(res, "submission.jsonl")) if l.strip()]
logs = {}
lp = os.path.join(res, "logs", "questions.jsonl")
if os.path.exists(lp):
    for l in open(lp):
        r = json.loads(l); logs[r["id"]] = r
errs = []
def isnum(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
seen = set()
for r in sub:
    t, a = r.get("type"), r.get("answer")
    if r.get("id") in seen: errs.append(("duplicate id", r.get("id")))
    seen.add(r.get("id"))
    ok = {"number": isnum(a), "percent": isnum(a), "string": isinstance(a, str), "boolean": isinstance(a, bool),
          "date": isinstance(a, str) and len(a) in (7, 10) and a[4] == "-",
          "list": isinstance(a, list) and all(isnum(e) or isinstance(e, str) for e in a),
          "table": isinstance(a, dict) and isinstance(a.get("columns"), list) and isinstance(a.get("rows"), list),
          "unanswerable": "reason" not in r or isinstance(r["reason"], str), "abstain": True}.get(t, False)
    if not ok: errs.append(("bad record", r))
missing = [i for i in ids if i not in seen]
log_missing = [i for i in ids if i not in logs]
log_bad = [i for i, l in logs.items() if not all(k in l for k in ("id", "answer", "elapsed_ms", "thinking"))
           or not isinstance(l["elapsed_ms"], int) or l["elapsed_ms"] < 0]
print(json.dumps({"questions": len(ids), "records": len(sub), "missing": len(missing), "format_errors": len(errs),
                  "logs": len(logs), "logs_missing": len(log_missing), "logs_bad_fields": len(log_bad),
                  "examples": errs[:3]}, ensure_ascii=False, indent=1))
sys.exit(1 if errs or missing or log_missing or log_bad else 0)
