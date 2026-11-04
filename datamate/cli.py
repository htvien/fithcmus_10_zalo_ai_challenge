"""CLI:  python -m datamate <lệnh>
  predict  chạy pipeline trên một split (có questions.jsonl) -> submission.jsonl + logs/
  eval     chấm submission với answers.jsonl (mô phỏng đúng luật chấm của BTC)
  check    kiểm tra định dạng submission.jsonl
  schema   in thẻ schema của một doanh nghiệp (debug prompt)
  params   đếm tham số model (ràng buộc <= 15B)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf8").splitlines() if l.strip()]


def cmd_predict(a):
    from .config import PipelineConfig
    from .pipeline import Pipeline
    cfg = PipelineConfig.load(a.config, n_samples=a.n_samples, time_budget_s=a.time_budget, threshold=getattr(a, "threshold", None))
    if a.no_llm:
        cfg.llm = {"backend": "none"}
    if a.model:
        cfg.llm = {**cfg.llm, "model": a.model}
    pl = Pipeline(cfg)
    rows = pl.predict(a.split, a.out, biz=a.biz, limit=a.limit)
    print(f"đã ghi {len(rows)} dòng -> {Path(a.out) / 'submission.jsonl'}")
    if a.eval and (Path(a.split) / "answers.jsonl").exists():
        a.pred = str(Path(a.out) / "submission.jsonl")
        cmd_eval(a)


def cmd_eval(a):
    from .scoring import penalized_accuracy
    refs = {r["id"]: r for r in _read_jsonl(Path(a.split) / "answers.jsonl")}
    preds = {r["id"]: r for r in _read_jsonl(a.pred)}
    if getattr(a, "biz", None):
        qs = {q["id"] for q in _read_jsonl(Path(a.split) / "questions.jsonl") if q["business_id"] in a.biz}
        refs = {k: v for k, v in refs.items() if k in qs}
    res = penalized_accuracy(preds, refs)
    print(json.dumps({k: v for k, v in res.items() if k != "by_type"}, indent=1))
    for t, b in sorted(res["by_type"].items()):
        print(f"  {t:13s} {b}")


def cmd_replay(a):
    import hashlib
    from collections import Counter
    from .config import PipelineConfig
    from .answer import Answer, validate_row
    from .qa.confidence import Calibrator, decide, normalize_abstain_reason
    from .qa.codegen import Candidate

    cfg = PipelineConfig.load(a.config) if a.config else PipelineConfig()
    cal = Calibrator.load(cfg.resolve(cfg.calibration))
    if getattr(a, "threshold", None) is not None:
        cal.threshold = a.threshold
    elif cfg.threshold is not None:
        cal.threshold = cfg.threshold
    if cfg.unans_threshold is not None:
        cal.unans_threshold = cfg.unans_threshold

    cands_path = Path(a.cands)
    out_dir = Path(a.out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / "submission.jsonl"
    log_path = out_dir / "logs" / "questions.jsonl"

    items = _read_jsonl(cands_path)
    sub_f = open(sub_path, "w", encoding="utf8")
    log_f = open(log_path, "w", encoding="utf8")
    type_counts: Counter = Counter()
    abstain_stats: Counter = Counter()

    for item in items:
        qid = item["id"]
        q_text = item["question"]
        cands_raw = item.get("candidates", [])
        parsed_cands = []
        for c in cands_raw:
            ans = None
            if c.get("ok") and c.get("type"):
                t = c["type"]
                val = c.get("value")
                if t == "number":
                    ans = Answer.number(val)
                elif t == "percent":
                    ans = Answer.percent(val)
                elif t == "string":
                    ans = Answer.string(val)
                elif t == "date":
                    ans = Answer.date_(val)
                elif t == "boolean":
                    ans = Answer.boolean(val)
                elif t == "list":
                    ans = Answer.list_(val)
                elif t == "table":
                    ans = Answer.table(val.get("columns", []), val.get("rows", []))
                elif t == "unanswerable":
                    ans = Answer.unanswerable(c.get("reason", ""))
                elif t == "abstain":
                    ans = Answer.abstain(c.get("reason", ""))
            parsed_cands.append(Candidate(
                source=c.get("source", "code"),
                answer=ans,
                code=c.get("code", ""),
                error=c.get("error", ""),
                weight=float(c.get("w", 1.0)),
                warnings=c.get("warnings", [])
            ))
        d = decide(q_text, parsed_cands, cal)
        row = d.answer.to_row(qid)
        errs = validate_row(row)
        if errs:
            row = {"id": qid, "type": "abstain"}
        type_counts[row["type"]] += 1
        if row["type"] == "abstain":
            norm_r = normalize_abstain_reason(d.info.get("abstain_reason") or d.answer.reason or "low_conf")
            abstain_stats[norm_r] += 1
        sub_f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        log_entry = {
            "id": qid,
            "business_id": item.get("business_id"),
            "question": q_text,
            "as_of": item.get("as_of"),
            "final": row,
            "confidence": round(d.confidence, 4),
            "decision": d.info,
            "rule_plan": item.get("rule_plan"),
            "candidates": cands_raw
        }
        log_f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")

    sub_f.close()
    log_f.close()
    sha256 = hashlib.sha256(sub_path.read_bytes()).hexdigest()
    print(f"=== REPLAY COMPLETED ===")
    print(f"File:       {sub_path} ({len(items)} câu)")
    print(f"SHA256:     {sha256}")
    print(f"Phân bố:    {dict(type_counts)}")
    print(f"Abstain:    {dict(abstain_stats)}")


def cmd_check(a):
    try:
        from scripts.validate_submission import validate_submission
    except ImportError:
        root_dir = str(Path(__file__).resolve().parents[1])
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
        from scripts.validate_submission import validate_submission

    pred_path = Path(a.pred)
    q_path = None
    if a.split:
        q_path = Path(a.split) / "questions.jsonl"
    elif hasattr(a, "questions") and a.questions:
        q_path = Path(a.questions)

    if q_path and q_path.exists():
        ok = validate_submission(pred_path, q_path)
        sys.exit(0 if ok else 1)
    else:
        from .answer import validate_row
        bad = 0
        ids = set()
        for r in _read_jsonl(a.pred):
            e = validate_row(r)
            if r["id"] in ids:
                e.append("trùng id")
            ids.add(r["id"])
            if e:
                bad += 1
                print(r["id"], e)
        print("OK" if not bad else f"{bad} dòng lỗi")
        sys.exit(1 if bad else 0)


def cmd_schema(a):
    from .pipeline import Pipeline
    from .schema.card import schema_card
    print(schema_card(Pipeline.load_canon(Path(a.split) / "data", a.biz[0])))


def cmd_params(a):
    from .llm.params import count_params
    print(json.dumps(count_params(a.models), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="datamate")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("predict"); p.add_argument("--split", required=True); p.add_argument("--out", required=True)
    p.add_argument("--config"); p.add_argument("--biz", nargs="*"); p.add_argument("--limit", type=int)
    p.add_argument("--n-samples", type=int); p.add_argument("--time-budget", type=float); p.add_argument("--no-llm", action="store_true")
    p.add_argument("--threshold", type=float); p.add_argument("--model"); p.add_argument("--eval", action="store_true"); p.set_defaults(fn=cmd_predict)
    p = sp.add_parser("eval"); p.add_argument("--split", required=True); p.add_argument("--pred", required=True); p.add_argument("--biz", nargs="*")
    p.set_defaults(fn=cmd_eval)
    p = sp.add_parser("check"); p.add_argument("--pred", required=True); p.add_argument("--split"); p.add_argument("--questions"); p.set_defaults(fn=cmd_check)
    p = sp.add_parser("replay"); p.add_argument("--cands", required=True); p.add_argument("--config"); p.add_argument("--out", required=True)
    p.add_argument("--split"); p.add_argument("--threshold", type=float); p.set_defaults(fn=cmd_replay)
    p = sp.add_parser("schema"); p.add_argument("--split", required=True); p.add_argument("--biz", nargs=1, required=True); p.set_defaults(fn=cmd_schema)
    p = sp.add_parser("params"); p.add_argument("models", nargs="+"); p.set_defaults(fn=cmd_params)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
