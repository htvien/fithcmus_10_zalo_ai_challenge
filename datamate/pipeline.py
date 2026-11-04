"""Pipeline: (rule NLU | LLM NLU -> executor) + (code-gen x N mẫu) -> bỏ phiếu -> confidence -> đáp án | abstain | unanswerable.

Xử lý theo từng doanh nghiệp: nạp + chuẩn hoá dữ liệu một lần, gom toàn bộ prompt thành batch lớn cho vLLM,
ghi submission/log tăng dần (an toàn nếu hết giờ: câu chưa làm = abstain, luật cuộc thi chấm 0).
"""
from __future__ import annotations

import hashlib
import json
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Optional

from .answer import Answer, validate_answer, validate_row
from .config import PipelineConfig
from .engine.core import Ctx
from .engine.executor import NotImplementedIntent, execute
from .ingest.loaders import load_business
from .llm.client import LLM, NullLLM, make_llm
from .qa.codegen import Candidate, CodegenEngine, Job
from .qa.confidence import Calibrator, Decision, decide, normalize_abstain_reason
from .qa.nlu_llm import llm_plans
from .qa.retrieval import FewShotIndex, RulebookIndex
from .qa.rule_nlu import plan_from_rules
from .schema.canon import Canon, build_canon
from .schema.card import schema_card
from .timeparse import Calendar


@dataclass
class QItem:
    id: str
    business_id: str
    question: str
    as_of: date


def read_questions(path: str | Path) -> list[QItem]:
    out = []
    for l in Path(path).read_text(encoding="utf8").splitlines():
        if l.strip():
            d = json.loads(l)
            out.append(QItem(d["id"], d["business_id"], d["question"], date.fromisoformat(str(d["as_of_date"])[:10])))
    return out


class Pipeline:
    def __init__(self, cfg: PipelineConfig, llm: Optional[LLM] = None):
        self.cfg = cfg
        self.llm = llm if llm is not None else make_llm(cfg.llm)
        self.cal = Calibrator.load(cfg.resolve(cfg.calibration))
        if cfg.threshold is not None:
            self.cal.threshold = cfg.threshold
        if cfg.unans_threshold is not None:
            self.cal.unans_threshold = cfg.unans_threshold
        self.fewshot = FewShotIndex.from_jsonl(cfg.resolve(cfg.fewshot))
        self.engine = CodegenEngine(self.llm, n_samples=cfg.n_samples, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
                                    max_repair=cfg.max_repair, workers=cfg.workers, exec_timeout=cfg.exec_timeout,
                                    seed=cfg.seed, mem_gb=cfg.exec_mem_gb)
        self._null = isinstance(self.llm, NullLLM)

    # ------------------------------------------------------------------ nạp dữ liệu
    @staticmethod
    def load_canon(data_dir: Path, biz: str) -> Canon:
        return build_canon(load_business(data_dir / biz, biz))

    # ------------------------------------------------------------------ lõi: ứng viên cho 1 doanh nghiệp
    def candidates(self, canon: Canon, cal: Optional[Calendar], rulebook_md: str, items: list[QItem]) -> dict[str, dict]:
        """Trả {qid: {'cands': [...], 'rule_plan': ..., 'msgs': ...}}. Dùng chung cho predict và training (RFT/calibrate)."""
        cfg = self.cfg
        res = {it.id: {"cands": [], "plan": None, "msgs": None} for it in items}
        ctx_of_q = {it.id: Ctx(canon, it.as_of, cal) for it in items}

        # 1) luật -> executor
        if cfg.use_rules and canon.lines is not None:
            for it in items:
                ctx = ctx_of_q[it.id]
                try:
                    pl = plan_from_rules(it.question, ctx)
                    if pl is None:
                        continue
                    a = execute(ctx, pl)
                    res[it.id]["plan"] = pl.to_json()
                    if a.type != "abstain":
                        ok, val_err = validate_answer(a.type, a.value)
                        if ok:
                            res[it.id]["cands"].append(Candidate("rule", a, "", "", cfg.weight_rule))
                        else:
                            res[it.id]["cands"].append(Candidate("rule", None, "", f"rule answer invalid: {val_err}", 0.0))
                    else:
                        res[it.id]["cands"].append(Candidate("rule", None, "", a.reason or "", cfg.weight_rule))
                except NotImplementedIntent:
                    pass
                except Exception as e:  # noqa
                    res[it.id]["cands"].append(Candidate("rule", None, "", f"{type(e).__name__}: {e}", 0.0))

        card = ""
        try:
            card = schema_card(canon)
        except Exception as e:  # noqa
            card = f"(không dựng được thẻ schema: {e})\nBảng thô: " + ", ".join(canon.logical.keys())

        # 2) LLM NLU -> QueryPlan -> executor
        if cfg.use_plan and not self._null and canon.lines is not None:
            try:
                plans = llm_plans(self.llm, [(it.question, it.as_of) for it in items], card, cal, cfg.seed)
            except Exception:
                plans = [None] * len(items)
            for it, pl in zip(items, plans):
                if pl is None:
                    continue
                try:
                    a = execute(ctx_of_q[it.id], pl)
                    if a.type != "abstain":
                        ok, val_err = validate_answer(a.type, a.value)
                        if ok:
                            res[it.id]["cands"].append(Candidate("plan", a, json.dumps(pl.to_json(), ensure_ascii=False), "", cfg.weight_plan))
                except Exception:
                    pass

        # 3) code-gen
        if cfg.use_codegen and not self._null:
            rb = RulebookIndex(rulebook_md) if rulebook_md else None
            jobs = []
            for it in items:
                shots = self.fewshot.search(it.question, cfg.n_shots, exclude_business=it.business_id)
                rows = rb.search(it.question, cfg.n_rules) if rb else []
                msgs = self.engine.make_messages(it.question, it.as_of, card, rows, shots, cal)
                res[it.id]["msgs"] = msgs
                jobs.append(Job(it.id, it.question, it.as_of, msgs))
            self.engine.run(jobs, lambda j: ctx_of_q[j.qid])
            for j in jobs:
                res[j.qid]["cands"].extend(j.cands)
        return res

    # ------------------------------------------------------------------ predict
    def predict(self, split_dir: str | Path, out_dir: str | Path, *, biz: Optional[list[str]] = None, limit: Optional[int] = None,
                questions_file: str = "questions.jsonl", on_row: Optional[Callable] = None) -> dict[str, dict]:
        t_start = time.time()
        split, out = Path(split_dir), Path(out_dir)
        (out / "logs").mkdir(parents=True, exist_ok=True)
        qs = read_questions(split / questions_file)
        if biz:
            qs = [q for q in qs if q.business_id in set(biz)]
        if limit:
            qs = qs[:limit]
        total_qs = len(qs)
        cal = Calendar.from_csv(split / "calendar.csv") if (split / "calendar.csv").exists() else None
        rb_md = (split / "rulebook.md").read_text(encoding="utf8") if (split / "rulebook.md").exists() else ""
        rows: dict[str, dict] = {}
        by_biz: dict[str, list[QItem]] = defaultdict(list)
        for q in qs:
            by_biz[q.business_id].append(q)
        sub_path, log_path, cands_path = out / "submission.jsonl", out / "logs" / "questions.jsonl", out / "cands.jsonl"
        sub_f = open(sub_path, "w", encoding="utf8")
        log_f = open(log_path, "w", encoding="utf8")
        cands_f = open(cands_path, "w", encoding="utf8")
        abstain_stats: Counter = Counter()

        def emit(it: QItem, row: dict, log: dict):
            errs = validate_row(row)
            if errs:
                log["format_errors"] = errs
                row = {"id": it.id, "type": "abstain"}
            if row.get("type") == "abstain":
                raw_r = log.get("abstain_reason") or log.get("note") or log.get("error") or "low_conf"
                norm_r = normalize_abstain_reason(raw_r)
                log["abstain_reason"] = norm_r
                abstain_stats[norm_r] += 1
            rows[it.id] = row
            sub_f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            runtime_meta = getattr(getattr(self.engine, "llm", None), "runtime_meta", {})
            log.update({
                "id": it.id, "business_id": it.business_id, "question": it.question,
                "as_of": str(it.as_of), "final": row, "env_meta": runtime_meta
            })
            log_f.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")
            if on_row:
                on_row(it, row, log)

        completed_ok = False
        try:
            for bid, items in sorted(by_biz.items(), key=lambda kv: -len(kv[1])):
                elapsed = time.time() - t_start
                # Adaptive budget controller (K3)
                if elapsed > self.cfg.time_budget_s:
                    for it in items:
                        emit(it, {"id": it.id, "type": "abstain"}, {"abstain_reason": "timeout", "elapsed_s": 0})
                    continue
                t_b = time.time()
                try:
                    canon = self.load_canon(split / "data", bid)
                except Exception as e:
                    for it in items:
                        emit(it, {"id": it.id, "type": "abstain"}, {"abstain_reason": f"error:{type(e).__name__}", "error": str(e), "elapsed_s": 0})
                    continue

                for i in range(0, len(items), self.cfg.chunk):
                    chunk = items[i:i + self.cfg.chunk]
                    elapsed = time.time() - t_start
                    remaining_qs = total_qs - len(rows)
                    # Adaptive throttling
                    if elapsed > 0.85 * self.cfg.time_budget_s and remaining_qs > 0.15 * total_qs:
                        if getattr(self.engine, "n", 0) > 2 or getattr(self.engine, "max_repair", 0) > 0:
                            print(f"[BUDGET] Sát trần ({elapsed:.0f}s/{self.cfg.time_budget_s:.0f}s), còn {remaining_qs} câu -> hạ n_samples=2, max_repair=0", flush=True)
                            self.engine.n = 2
                            self.engine.max_repair = 0
                    if elapsed > 0.95 * self.cfg.time_budget_s:
                        for it in chunk:
                            emit(it, {"id": it.id, "type": "abstain"}, {"abstain_reason": "timeout", "elapsed_s": 0})
                        continue

                    t_c = time.time()
                    try:
                        cand = self.candidates(canon, cal, rb_md, chunk)
                    except Exception:
                        tb = traceback.format_exc()[-800:]
                        for it in chunk:
                            emit(it, {"id": it.id, "type": "abstain"}, {"abstain_reason": "error:chunk_failure", "error": tb, "elapsed_s": 0})
                        continue
                    per_q = (time.time() - t_c) / max(1, len(chunk))
                    for it in chunk:
                        c = cand.get(it.id, {"cands": [], "plan": None})
                        # Ghi nhận cands.jsonl độc lập (K4) - an toàn với mọi kiểu dữ liệu (Period, Timestamp, v.v.)
                        try:
                            cands_f.write(json.dumps({
                                "id": it.id, "business_id": it.business_id, "question": it.question,
                                "as_of": str(it.as_of), "rule_plan": c.get("plan"),
                                "candidates": [x.log() for x in c.get("cands", [])]
                            }, ensure_ascii=False, default=str) + "\n")
                        except Exception as ce:
                            cands_f.write(json.dumps({
                                "id": it.id, "business_id": it.business_id, "question": it.question,
                                "as_of": str(it.as_of), "error": f"cands_log_error:{type(ce).__name__}"
                            }, ensure_ascii=False, default=str) + "\n")
                        # Cô lập lỗi theo câu (K1)
                        try:
                            d: Decision = decide(it.question, c["cands"], self.cal)
                            log_entry = {
                                "confidence": round(d.confidence, 4),
                                "decision": d.info,
                                "rule_plan": c.get("plan"),
                                "candidates": [x.log() for x in c.get("cands", [])],
                                "elapsed_s": round(per_q, 3),
                                "abstain_reason": d.info.get("abstain_reason") if d.answer.type == "abstain" else None
                            }
                            emit(it, d.answer.to_row(it.id), log_entry)
                        except Exception as e:
                            tb = traceback.format_exc()[-800:]
                            err_type = type(e).__name__
                            emit(it, {"id": it.id, "type": "abstain"}, {
                                "abstain_reason": f"error:{err_type}",
                                "error": tb,
                                "elapsed_s": round(per_q, 3),
                                "candidates": [x.log() for x in c.get("cands", [])]
                            })
                    sub_f.flush(); log_f.flush(); cands_f.flush()
                print(f"[{bid}] {len(items)} câu, {time.time() - t_b:.0f}s", flush=True)

            # Đảm bảo đủ 100% câu hỏi (điền not_run nếu còn thiếu) (K3)
            for it in qs:
                if it.id not in rows:
                    emit(it, {"id": it.id, "type": "abstain"}, {"abstain_reason": "not_run", "elapsed_s": 0})
            completed_ok = (len(rows) == total_qs)
        finally:
            sub_f.close(); log_f.close(); cands_f.close()
            # Bảo vệ file nộp: Nếu không xong đủ câu, đổi tên thành submission_INCOMPLETE.jsonl (K2)
            if not completed_ok and sub_path.exists():
                incomplete_path = out / "submission_INCOMPLETE.jsonl"
                if incomplete_path.exists():
                    incomplete_path.unlink()
                sub_path.rename(incomplete_path)
                print(f"❌ [FAIL-FAST] Pipeline chưa hoàn tất đầy đủ ({len(rows)}/{total_qs} câu)! Đã đổi tên -> {incomplete_path}", flush=True)
            elif completed_ok and sub_path.exists():
                h = hashlib.sha256(sub_path.read_bytes()).hexdigest()
                type_counts = Counter(r.get("type") for r in rows.values())
                print(f"=== XÁC MINH SUBMISSION (K2/K3) ===", flush=True)
                print(f"File:       {sub_path} ({len(rows)}/{total_qs} dòng)", flush=True)
                print(f"SHA256:     {h}", flush=True)
                print(f"Phân bố:    {dict(type_counts)}", flush=True)
                print(f"Abstain:    {dict(abstain_stats)}", flush=True)
        return rows
