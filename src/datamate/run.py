"""End-to-end runner: /data -> /result/submission.jsonl + /result/logs/.

Planner modes (configs/inference_config.yaml: planner):
  rules   A0 rule planner only (no model; also the last-resort fallback)
  llm     LLM planner only
  hybrid  both; answers fused by `fuse()` (agreement first, then precision-ordered preferences)

Order of work is deterministic: businesses sorted by id, questions in file order within a business,
one LLM batch per business. Each answer is appended and fsync'ed immediately. A global deadline
writes abstains for the remaining questions before the 6 h limit."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from collections import OrderedDict

from . import execute
from .canon import build_business
from .library import Engine, NotSupported, Unanswerable
from .nlu import add_lexicon
from .period import Calendar
from .planner_rules import Ctx, plan as rule_plan

_SRC = os.path.dirname(__file__)


def code_hash() -> str:
    h = hashlib.sha256()
    for fn in ("loader.py", "parse.py", "schema.py", "canon.py", "canon_ext.py", "canon_readme.py", "text.py"):
        with open(os.path.join(_SRC, fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def load_biz(data_root: str, biz: str, cache_dir: str | None):
    path = os.path.join(data_root, "data", biz)
    cp = None
    if cache_dir:
        cp = os.path.join(cache_dir, f"{biz}_{code_hash()}.pkl")
        if os.path.exists(cp):
            with open(cp, "rb") as f:
                return pickle.load(f)
    B = build_business(path, biz)
    if cp:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cp, "wb") as f:
            pickle.dump(B, f)
    return B


def execute_plan(ir, B, today, cal):
    """-> (answer dict | None, status, trace)"""
    E = Engine(B, today, cal)
    try:
        ans = execute.run(ir, E)
        return ans, "answered", E.trace
    except Unanswerable as e:
        return {"type": "unanswerable", "reason": str(e)}, "unanswerable", E.trace
    except NotSupported as e:
        return None, f"not_supported: {e}", E.trace
    except Exception as e:  # an execution error is never evidence of unanswerability
        return None, f"error: {e!r}", E.trace


def same_answer(a, b) -> bool:
    if a is None or b is None or a.get("type") != b.get("type"):
        return False
    if a["type"] == "unanswerable":
        return True
    return json.dumps(a.get("answer"), sort_keys=True, ensure_ascii=False) == \
        json.dumps(b.get("answer"), sort_keys=True, ensure_ascii=False)


# Ops whose LLM-only plans are accepted before calibration data exist (implementation_decisions.md ID-07).
LLM_TRUSTED_OPS = {"value", "compare", "share", "top", "argtime", "series", "trend", "count_days",
                   "count_orders_threshold", "count_customers", "pur_value", "top_supplier", "avg_pur_price",
                   "price_on", "price_effect", "unsold", "debt", "debt_flow", "stock", "pur_minus_sales"}
_DECISION_USES_RULES = ("rules", "rules_only", "agree", "disagree_rules", "vote_switch_rules")  # disagree_llm_consistent uses the LLM plan


def _subjective(reason: str) -> bool:
    from .text import fold
    r = fold(reason or "")
    return any(w in r for w in ("chu quan", "subjective", "kien thuc", "ben ngoai", "external", "tay nghe", "thai do"))


def fuse(a0, a1, ir1, probs1, policy: dict, norm: str | None = None, ir0: dict | None = None) -> tuple[dict, str]:
    """Combine the rule answer a0 and the LLM answer a1 -> (answer, decision label).

    With policy consistency=true (ID-19), a plan that misses an explicit facet of the question (threshold, percent,
    several values, yes/no, named months, ...; see consistency.py) loses a disagreement to a plan that covers it,
    and a single plan that misses a facet abstains."""
    vr = vl = []
    if policy.get("consistency", False) and norm:
        from .consistency import violations
        vr = violations(norm, ir0, a0) if a0 is not None else []
        vl = violations(norm, ir1, a1) if a1 is not None else []
    if a0 is not None and a1 is not None and same_answer(a0, a1):
        return ({"type": "abstain"}, "agree_inconsistent") if (vr and vl) else (a0, "agree")
    if a0 is not None and a1 is None:
        return ({"type": "abstain"}, "rules_inconsistent") if vr else (a0, "rules_only")
    if a0 is None and a1 is not None:
        if a1["type"] == "unanswerable":
            # the model declaring "unanswerable" is not trusted; the library finding that the shop does not record
            # what a (consistent) plan needs is (RB §7: the shop's files lack that kind of information)
            data_unans = (ir1 or {}).get("op") not in (None, "unanswerable") and not vl \
                and str(a1.get("reason", "")).startswith("Dữ liệu không ghi")   # schema absence, not a period guess
            ok = policy.get("accept_llm_unanswerable", False) or (
                (ir1 or {}).get("op") == "unanswerable" and policy.get("accept_llm_subjective", True)
                and _subjective((ir1 or {}).get("reason", ""))) or (
                data_unans and policy.get("accept_data_unanswerable", True))
            if ok and data_unans:
                return a1, "llm_data_unanswerable"
            return (a1, "llm_unanswerable") if ok else ({"type": "abstain"}, "llm_unanswerable_rejected")
        if probs1:
            return {"type": "abstain"}, "llm_unresolved"
        if vl:
            return {"type": "abstain"}, "llm_inconsistent"
        if (ir1 or {}).get("op") in LLM_TRUSTED_OPS and policy.get("accept_llm_only", True):
            return a1, "llm_only"
        return {"type": "abstain"}, "llm_untrusted_op"
    if a0 is not None and a1 is not None:
        if vr and not vl and a1["type"] != "unanswerable":
            return a1, "disagree_llm_consistent"
        if vr and vl:
            return {"type": "abstain"}, "disagree_both_inconsistent"
        if vl and not vr:
            return a0, "disagree_rules"
        pref = policy.get("on_disagreement", "rules")
        if pref == "rules":
            return a0, "disagree_rules"
        if pref == "llm":
            return a1, "disagree_llm"
        return {"type": "abstain"}, "disagree_abstain"
    return {"type": "abstain"}, "none"


_same = same_answer


def vote(ans, decision, a0, a1, a3, policy: dict, norm=None, ir0=None, ir1=None, ir3=None):
    """Third, independent plan (thinking mode) on the questions without agreement (execution-based voting:
    the answer two of the three planners reach wins; ID-23).

    policy["verify"]: "off" | "switch" (a confirmed alternative replaces the choice) | "strict" (also abstain on a
    single-planner LLM answer the third plan does not confirm)."""
    mode = policy.get("verify", "off")
    if mode == "off" or a3 is None or a3.get("type") in ("unanswerable", "abstain") or decision == "agree":
        return ans, decision

    def same_answer(x, y):   # a one-element list names the same entity as the string (for the vote only)
        def one(a):
            if a and a.get("type") == "list" and isinstance(a.get("answer"), list) and len(a["answer"]) == 1 \
                    and isinstance(a["answer"][0], str):
                return {"type": "string", "answer": a["answer"][0]}
            return a
        return _same(one(x), one(y))
    from .consistency import violations
    if norm and violations(norm, ir3, a3):
        return ans, decision
    chosen = ans if ans.get("type") != "abstain" else None
    if chosen is not None and same_answer(chosen, a3):
        return ans, decision + "+confirmed"
    for other, ir in ((a0, ir0), (a1, ir1)):
        if other is None or other.get("type") in ("unanswerable", "abstain") or (chosen is not None and same_answer(other, chosen)):
            continue
        if same_answer(other, a3) and not (norm and violations(norm, ir, other)):
            return other, "vote_switch_rules" if other is a0 else "vote_switch_llm"
    if mode == "strict" and decision in ("llm_only", "disagree_llm_consistent"):
        return {"type": "abstain"}, decision + "+unconfirmed"
    return ans, decision


def sanitize_answer(ans: dict, decision: str, q_norm: str | None) -> tuple[dict, str]:
    """Post-execution semantic sanity checks (AlphaCodium / Flow Engineering):
    Under Penalized Accuracy (PA: Correct=+1, Wrong=-1, Abstain=0),
    filtering out physically or business-wise impossible answers yields strictly positive expected value.
    """
    if not ans or ans.get("type") in ("abstain", "unanswerable"):
        return ans, decision

    import re
    t = ans.get("type")
    val = ans.get("answer")
    q = q_norm or ""

    # 1. Negative Number Guard: counts, revenues, stock, debt cannot be negative
    # unless question explicitly asks for change/comparison/difference
    if t == "number" and isinstance(val, (int, float)) and val < 0:
        is_cmp = bool(re.search(r"tang hay giam|thay doi|hon hay kem|chenh|tang giam|tang/giam|tang bao nhieu|giam bao nhieu|nhieu hay it hon|cung ky", q))
        if not is_cmp:
            return {"type": "abstain"}, decision + "+sanity_negative"

    # 2. Percentage Range Guard: Shares and standard rates must be within [0, 100]%
    if t == "percent" and isinstance(val, (int, float)):
        is_growth = bool(re.search(r"tang|giam|thay doi|so voi|cung ky|tang truong", q))
        if not is_growth and (val < 0 or val > 100.0):
            return {"type": "abstain"}, decision + "+sanity_percent"

    # 3. Unit vs Money Mismatch Guard
    # If explicitly asking for item count (mấy ly, bao nhiêu lon/hộp/gói/cái) and NOT asking for money/revenue:
    if t == "number" and isinstance(val, (int, float)) and val >= 50000:
        has_qty_unit = bool(re.search(r"\b(bao nhieu|may|bn) (ly|chai|lon|hop|vi|cai|chiec|mon|goi|to|noi|bat|binh|cuon|kg|gam|lit)\b", q))
        has_money_word = bool(re.search(r"\b(tien|dong|doanh thu|thu ve|gia|vnd|k|trieu|cu)\b", q))
        if has_qty_unit and not has_money_word:
            return {"type": "abstain"}, decision + "+sanity_unit_mismatch"

    # 4. Tiny Revenue Guard: A retail shop's revenue/money cannot be 1 to 50 VND
    if t == "number" and isinstance(val, (int, float)) and 0 < val <= 50:
        is_pure_money = bool(re.search(r"\b(doanh thu|thu ve|thu duoc|tien ban|tong tien|bao nhieu tien|may dong)\b", q))
        has_count_word = bool(re.search(r"\b(don|dh|hoa don|phieu|luot|khach|ly|mon|mat hang|ngay)\b", q))
        if is_pure_money and not has_count_word:
            return {"type": "abstain"}, decision + "+sanity_tiny_money"

    return ans, decision


def rules_row(q, B, load_err, cal):
    """Rule planner for one question: [q, as_of_date, answer or None, log, seconds]."""
    t0 = time.time()
    today = dt.date.fromisoformat(q["as_of_date"])
    log = {"plan_rules": None, "status_rules": None, "plan_llm": None, "status_llm": None, "thinking": None}
    a0 = None
    if B is None:
        log["status_rules"] = f"business failed to load: {load_err}"
    else:
        try:
            ctx = Ctx(B, today, cal)
            ir0, notes = rule_plan(q["question"], ctx)
            log["norm"] = notes.get("norm")
            log["periods_hint"] = notes.get("periods")
            for k in ("guard", "safety"):
                if notes.get(k):
                    log[k] = notes[k]
            log["plan_rules"] = ir0
            if ir0 is None:
                log["status_rules"] = "no_plan"
            else:
                a0, st, tr = execute_plan(ir0, B, today, cal)
                log["status_rules"], log["trace_rules"] = st, tr
        except Exception as e:
            log["status_rules"] = f"error: {e!r}"
            log["traceback"] = traceback.format_exc(limit=3)
    return [q, today, a0, log, time.time() - t0]


def rules_on_rewrite(q, text, B, cal, log):
    """Rule planner on the LLM's standard-Vietnamese rewrite of the question (ID-26) -> (answer, plan)."""
    from .rewrite import faithful, parse
    rq = parse(text)
    log["rw_q"] = rq
    if rq and not faithful(q["question"], rq):
        log["status_rules_rw"] = "rewrite rejected: not faithful"
        return None, None
    if not rq or B is None:
        return None, None
    r = rules_row(dict(q, question=rq), B, None, cal)
    log["plan_rules_rw"], log["status_rules_rw"] = r[3].get("plan_rules"), r[3].get("status_rules")
    log["trace_rules_rw"], log["answer_rules_rw"] = r[3].get("trace_rules"), r[2]
    return r[2], r[3].get("plan_rules")


# ---------------------------------------------------------------------- CPU stage, parallel over businesses
_PRE: dict = {}   # set in the parent before the worker processes fork (calendar, cache dir, data root)


def _prework(task):
    """Load one business and run the rule planner on its questions (CPU only, no model).
    Runs in a forked worker. The rulebook lexicon is already loaded in the parent and is inherited.
    No other module state changes between businesses, so results equal the sequential run."""
    biz, qs = task
    from . import loader as _ld
    n_err = len(_ld.LOAD_ERRORS)
    t0 = time.time()
    try:
        B, load_err = load_biz(_PRE["data"], biz, _PRE["cache"]), None
    except Exception as e:
        B, load_err = None, repr(e)
    load_ms = int((time.time() - t0) * 1000)
    rows = [rules_row(q, B, load_err, _PRE["cal"]) for q in qs]
    return {"biz": biz, "B": B, "load_err": load_err, "load_ms": load_ms, "rows": rows,
            "load_errors": _ld.LOAD_ERRORS[n_err:], "engines": sorted(_ld.EXCEL_ENGINE["used"])}


def n_workers(setting, n_biz: int) -> int:
    if setting in (None, "auto"):
        return max(1, min(os.cpu_count() or 1, n_biz, 16))
    return max(1, min(int(setting), n_biz))


_FILTERED_OPS = ("value", "compare", "share", "series", "trend", "argtime", "count_days", "count_orders_threshold", "top")


from .nlu import normalize  # noqa: E402


def plan_from_text(text, g, B, today, log, tag, cal, hints=None):
    """Shared by the runner and eval/replay_llm.py (re-scores logged LLM outputs without a GPU)."""
    from .planner_llm import concept_guard, parse_json, repair_periods, repair_semantics, resolve_plan
    g = g or {}
    tp = parse_json(text)
    if tp is None:
        log[f"status_{tag}"] = f"bad_json: {g.get('error') or g.get('finish')}"
        return None, None, []
    if isinstance(tp, dict) and tp.get("op") not in ("cannot_plan", "unanswerable"):
        fixes = repair_periods(tp, hints) + repair_semantics(tp, log.get("norm"))
        if fixes:
            log[f"repairs_{tag}"] = fixes
    if tp.get("op") == "cannot_plan":
        log[f"status_{tag}"] = "cannot_plan"
        return None, tp, []
    if tp.get("op") == "unanswerable":
        log[f"status_{tag}"] = "unanswerable"
        return {"type": "unanswerable", "reason": tp.get("reason") or "Dữ liệu không đủ để trả lời"}, tp, []
    try:
        ir, probs = resolve_plan(tp, B, today)
    except Exception as e:
        log[f"status_{tag}"] = f"error: {e!r}"
        return None, None, []
    if isinstance(ir, dict) and ir.get("op") in _FILTERED_OPS:
        # the model sometimes puts the item / customer list next to the filters: it is a filter of the measure
        for k in ("products", "customers"):
            if ir.get(k) and not (ir.get("filters") or {}).get(k):
                ir.setdefault("filters", {})
                ir["filters"] = dict(ir["filters"] or {}, **{k: ir.pop(k)})
                log.setdefault(f"repairs_{tag}", []).append(f"{k} moved into filters")
    if isinstance(ir, dict) and B is not None and B.lines is not None:
        # RB §6 phone shops: a model line without capacity covers every item of the line (ID-27)
        from .domain import expand_model_line
        for holder in [ir] + [ir.get("filters")] if isinstance(ir.get("filters"), dict) else [ir]:
            if isinstance(holder, dict) and holder.get("products"):
                full = expand_model_line(holder["products"], B, log.get("norm"))
                if full:
                    holder["products"] = full
                    log.setdefault(f"repairs_{tag}", []).append("model line -> every item of the line")
    log[f"plan_{tag}"], log[f"problems_{tag}"] = ir, probs
    if probs:
        log[f"status_{tag}"] = "unresolved"
        return None, ir, probs
    if ir.get("op") == "price_effect" and ir.get("products"):
        # the increase day comes from the question or from the price history, never from the model's guess
        import re as _re
        from .library_ext import price_change_date, stated_new_price
        nq = log.get("norm") or ""
        if not _re.search(r"\b\d{1,2}/\d{1,2}(/\d{2,4})?\b|\bngay \d", nq):
            D = price_change_date(B, set(ir["products"]), stated_new_price(nq))
            if D is None:
                log[f"status_{tag}"] = "unresolved: price change day"
                return None, ir, ["price change day not found"]
            if ir.get("date") != D.isoformat():
                log.setdefault(f"repairs_{tag}", []).append(f"price_effect date {ir.get('date')} -> {D}")
                ir["date"] = D.isoformat()
    guard = concept_guard(log.get("norm"), ir)
    if guard:
        log[f"status_{tag}"] = f"guard: {guard}"
        return None, ir, [f"guard: {guard}"]
    a, st, tr = execute_plan(ir, B, today, cal)
    log[f"status_{tag}"], log[f"trace_{tag}"] = st, tr
    return a, ir, probs


class Solver:
    def __init__(self, cfg: dict, cal: Calendar):
        self.cfg, self.cal = cfg, cal
        self.mode = cfg.get("planner", "rules")
        self.backend, self.fewshot, self.model_load_s = None, None, 0.0
        if self.mode in ("llm", "hybrid"):
            from .llm import make_backend
            from .planner_llm import FewShot
            t0 = time.time()
            try:
                self.backend = make_backend(cfg.get("llm"))
            except Exception as e:  # model failed to load
                print(f"[datamate] LLM backend failed: {e!r}", file=sys.stderr)
                if cfg.get("strict_llm"):
                    raise SystemExit(3)  # predict.sh tries the next pre-approved profile (same model, AWQ)
                self.backend, self.mode = None, "rules"
            self.model_load_s = time.time() - t0
            pool = cfg.get("fewshot_pool") or os.path.join(_SRC, "resources", "fewshot_pool.jsonl")
            self.fewshot = FewShot(pool)

    def _rules(self, q, B, load_err):
        return rules_row(q, B, load_err, self.cal)

    # ------------------------------------------------------------------ LLM helpers
    def _batched(self, msgs, schema, max_tokens, thinking=False):
        bs = int(self.cfg.get("llm_batch", 64))
        out = []
        for j in range(0, len(msgs), bs):
            out += self.backend.generate(msgs[j:j + bs], schema, max_tokens, thinking)
        return out

    def _plan_from_text(self, g, B, today, log, tag, hints=None):
        """LLM text -> (answer, ir, problems); fills log[status_<tag>], log[plan_<tag>], log[trace_<tag>]."""
        return plan_from_text(g.get("text"), g, B, today, log, tag, self.cal, hints)


    def _run_codegen(self, CG, g, B, today, log, tag):
        spec = CG.parse(g.get("text"))
        log[f"{tag}_raw"] = g.get("text")
        if not spec or not spec.get("code") or spec.get("answer_type") == "cannot_answer":
            log[f"status_{tag}"] = "no_code" if not spec else spec.get("answer_type")
            return None
        if spec.get("answer_type") == "unanswerable":
            log[f"status_{tag}"] = "unanswerable"
            return {"type": "unanswerable", "reason": spec.get("reason") or "Dữ liệu không đủ để trả lời"}
        try:
            val = CG.run_code(spec["code"], B, today, self.cal, int(self.cfg.get("codegen_timeout_s", 10)))
            ans = CG.format_result(val, spec["answer_type"], spec.get("unit"))
            log[f"status_{tag}"] = "answered"
            if tag == "cg" or "codegen_code" not in log:
                log["codegen_code"], log["codegen_output"] = spec["code"], str(val)[:2000]
            log[f"{tag}_code"] = spec["code"]
            return ans
        except Exception as e:
            log[f"status_{tag}"] = f"error: {type(e).__name__}: {str(e)[:200]}"
            log[f"{tag}_code"] = spec.get("code")
            return None

    def solve_business(self, qs, B, load_err, rows=None):
        rows = rows if rows is not None else [self._rules(q, B, load_err) for q in qs]
        n = len(rows)
        A1, IR1, P1 = [None] * n, [None] * n, [[] for _ in range(n)]
        A2 = [None] * n                       # code-generation answers
        think = [[] for _ in range(n)]        # generated reasoning, in call order
        shared_s = [0.0] * n                  # time of the shared batches each question was part of
        use_llm = self.mode in ("llm", "hybrid") and self.backend is not None and B is not None
        if use_llm:
            from .entities import Linker
            from .planner_llm import PLAN_SCHEMA, build_messages
            linker = Linker(B)
            hints = []
            for r in rows:
                q = r[0]
                hints.append({"periods": r[3].get("periods_hint") or [],
                              "candidates": linker.candidates(q["question"], int(self.cfg.get("candidates_k", 8)))})
            # ---- pass 1: guided JSON plan for every question (agreement signal + coverage)
            todo = [i for i, r in enumerate(rows) if self.mode == "llm" or self.cfg.get("llm_on_all", True) or r[2] is None]
            msgs = []
            for i in todo:
                q = rows[i][0]
                shots = self.fewshot.top(rows[i][3].get("norm") or q["question"], k=int(self.cfg.get("fewshot_k", 6)),
                                         exclude_biz=q["business_id"] if self.cfg.get("exclude_same_biz", True) else None)
                msgs.append(build_messages(q, B, shots, hints[i]))
            t1 = time.time()
            gen = self._batched(msgs, PLAN_SCHEMA, int(self.cfg.get("max_tokens", 400)))
            dt1 = time.time() - t1
            for i, g in zip(todo, gen):
                q, today, a0, log, _ = rows[i]
                shared_s[i] += dt1
                log["llm_raw"] = g.get("text")
                if g.get("reasoning"):
                    think[i].append(g["reasoning"])
                A1[i], IR1[i], P1[i] = self._plan_from_text(g, B, today, log, "llm", hints[i])
            # ---- pass 2: thinking retry where nothing usable exists yet
            if self.cfg.get("thinking_retry", True):
                todo2 = [i for i in range(n) if rows[i][2] is None and (A1[i] is None or A1[i]["type"] == "unanswerable")]
                if todo2:
                    msgs2 = []
                    for i in todo2:
                        q = rows[i][0]
                        shots = self.fewshot.top(rows[i][3].get("norm") or q["question"], k=int(self.cfg.get("fewshot_k", 6)),
                                                 exclude_biz=q["business_id"] if self.cfg.get("exclude_same_biz", True) else None)
                        m = build_messages(q, B, shots, hints[i])
                        m[-1]["content"] += "\nSuy nghĩ ngắn gọn rồi trả về DUY NHẤT một đối tượng JSON theo đúng các trường đã mô tả."
                        msgs2.append(m)
                    t2 = time.time()
                    gen2 = self._batched(msgs2, PLAN_SCHEMA, int(self.cfg.get("thinking_max_tokens", 2048)), thinking=True)
                    dt2 = time.time() - t2
                    for i, g in zip(todo2, gen2):
                        q, today, a0, log, _ = rows[i]
                        shared_s[i] += dt2
                        log["llm2_raw"] = g.get("text")
                        if g.get("reasoning"):
                            think[i].append(g["reasoning"])
                        a, ir, pr = self._plan_from_text(g, B, today, log, "llm2", hints[i])
                        if a is not None and a["type"] != "unanswerable":
                            A1[i], IR1[i], P1[i] = a, ir, pr
                            log["llm_pass"] = 2
            pol0 = self.cfg.get("fusion", {})
            # ---- pass R: standard-Vietnamese rewrite, planned by the rule planner, as a fourth voter (ID-26)
            A0R, IR0R = [None] * n, [None] * n
            if self.cfg.get("rewrite_pass", False) and pol0.get("rewrite", "off") != "off":
                from . import rewrite as RW
                todo_r = [i for i in range(n) if not (rows[i][2] is not None and A1[i] is not None and same_answer(rows[i][2], A1[i]))]
                if todo_r:
                    tr = time.time()
                    genr = self._batched([RW.build_messages(rows[i][0]["question"]) for i in todo_r], RW.REWRITE_SCHEMA,
                                         int(self.cfg.get("rewrite_max_tokens", 200)))
                    dtr = time.time() - tr
                    for i, g in zip(todo_r, genr):
                        shared_s[i] += dtr
                        rows[i][3]["rw_raw"] = g.get("text")
                        try:
                            A0R[i], IR0R[i] = rules_on_rewrite(rows[i][0], g.get("text"), B, self.cal, rows[i][3])
                        except Exception as e:
                            rows[i][3]["status_rules_rw"] = f"error: {e!r}"
            # ---- pass 2b: independent thinking-mode plan where the rule and LLM answers do not agree (ID-23)
            A3, IR3 = [None] * n, [None] * n
            if self.cfg.get("verify_pass", False) and pol0.get("verify", "off") != "off":
                todo4 = [i for i in range(n) if not (rows[i][2] is not None and A1[i] is not None and same_answer(rows[i][2], A1[i]))
                         and (rows[i][2] is not None or A1[i] is not None)]
                if todo4:
                    msgs4 = []
                    from .rewrite import faithful
                    for i in todo4:
                        q = rows[i][0]
                        # decorrelated third plan (ID-27): the faithful standard-Vietnamese rewrite as input, which also
                        # retrieves different few-shot neighbours (prompt / paraphrase diversity, DIVERSE ACL 2023)
                        rq = rows[i][3].get("rw_q")
                        if self.cfg.get("verify_input", "rewrite") == "rewrite" and rq and faithful(q["question"], rq):
                            q = dict(q, question=rq)
                            rows[i][3]["llm3_input"] = "rewrite"
                        shots = self.fewshot.top(normalize(q["question"]) if rows[i][3].get("llm3_input") else
                                                 (rows[i][3].get("norm") or q["question"]), k=int(self.cfg.get("fewshot_k", 6)),
                                                 exclude_biz=q["business_id"] if self.cfg.get("exclude_same_biz", True) else None)
                        m = build_messages(q, B, shots, hints[i])
                        m[-1]["content"] += "\nĐọc kỹ từng chi tiết của câu hỏi (kỳ, ngưỡng, đối tượng, đơn vị) rồi trả về DUY NHẤT một đối tượng JSON."
                        msgs4.append(m)
                    t4 = time.time()
                    gen4 = self._batched(msgs4, PLAN_SCHEMA, int(self.cfg.get("thinking_max_tokens", 2048)), thinking=True)
                    dt4 = time.time() - t4
                    for i, g in zip(todo4, gen4):
                        q, today, a0, log, _ = rows[i]
                        shared_s[i] += dt4
                        log["llm3_raw"] = g.get("text")
                        if g.get("reasoning"):
                            think[i].append(g["reasoning"])
                        a, ir, pr = self._plan_from_text(g, B, today, log, "llm3", hints[i])
                        if not pr:
                            A3[i], IR3[i] = a, ir
            # ---- pass 3: guarded code generation where no plan answered
            if self.cfg.get("codegen", False):
                from . import codegen as CG
                from .planner_llm import rules_text_for
                todo3 = [i for i in range(n) if rows[i][2] is None and A1[i] is None]
                if todo3:
                    msgs3 = [CG.build_messages(rows[i][0], B, rules_text_for(rows[i][0]["question"])) for i in todo3]
                    variants = [("cg", False)]
                    if self.cfg.get("codegen_agreement", True):
                        variants.append(("cg2", True))   # second, independent deterministic variant (thinking)
                    results = {}
                    for tag, thk in variants:
                        t3 = time.time()
                        gen3 = self._batched(msgs3, None if thk else CG.CODE_SCHEMA,
                                             int(self.cfg.get("codegen_max_tokens", 1200)) * (3 if thk else 1), thinking=thk)
                        dt3 = time.time() - t3
                        for i, g in zip(todo3, gen3):
                            shared_s[i] += dt3
                            if g.get("reasoning"):
                                think[i].append(g["reasoning"])
                            results.setdefault(i, {})[tag] = self._run_codegen(CG, g, B, rows[i][1], rows[i][3], tag)
                    for i in todo3:
                        r = results.get(i, {})
                        a = r.get("cg")
                        if len(variants) == 2:
                            b = r.get("cg2")
                            if a is not None and b is not None and same_answer(a, b):
                                A2[i] = a
                                rows[i][3]["codegen_agree"] = True
                            else:
                                rows[i][3]["codegen_agree"] = False
                                rows[i][3]["answer_codegen_single"] = a or b
                        else:
                            A2[i] = a
        out = []
        pol = self.cfg.get("fusion", {})
        if not use_llm:
            A0R = IR0R = A3 = [None] * n
        for i, (q, today, a0, log, t_own) in enumerate(rows):
            if not use_llm:
                ans, decision = (a0, "rules") if a0 is not None else ({"type": "abstain"}, "rules_none")
            else:
                ans, decision = fuse(None if self.mode == "llm" else a0, A1[i], IR1[i], P1[i], pol,
                                     norm=log.get("norm"), ir0=log.get("plan_rules"))
                ans, decision = vote(ans, decision, None if self.mode == "llm" else a0, A1[i], A3[i], pol,
                                     norm=log.get("norm"), ir0=log.get("plan_rules"), ir1=IR1[i], ir3=IR3[i])
                from .rewrite import rw_vote
                ans, decision = rw_vote(ans, decision, None if self.mode == "llm" else A0R[i], IR0R[i], A1[i], A3[i],
                                        log.get("norm"), pol)
                log["answer_llm3"] = A3[i]
                if ans["type"] == "abstain" and A2[i] is not None:
                    if A2[i]["type"] == "unanswerable":
                        if pol.get("accept_codegen_unanswerable", False):
                            ans, decision = A2[i], "codegen_unanswerable"
                    elif pol.get("accept_codegen", False):
                        ans, decision = A2[i], "codegen"
            ans, decision = sanitize_answer(ans, decision, log.get("norm") or q["question"])
            rec = {"id": q["id"], **ans}
            log["thinking"] = think[i] or None
            log["decision"] = decision
            log["answer_rules"], log["answer_llm"], log["answer_codegen"] = a0, A1[i], A2[i]
            log["llm_problems"] = P1[i]
            via_rules = decision.split("+")[0] in _DECISION_USES_RULES
            if decision.startswith("codegen"):
                log["code"], log["output"] = log.get("codegen_code"), log.get("codegen_output")
                log["inputs"] = {"data_dir": f"/data/data/{q['business_id']}", "as_of_date": q["as_of_date"],
                                 "namespace": "src/datamate/codegen.py::env_tables"}
            else:
                via_rw = decision.startswith("rw_")
                if via_rw:
                    via_rules = False
                used = log.get("trace_rules_rw") if via_rw else log.get("trace_rules") if via_rules else (log.get("trace_llm2") if log.get("llm_pass") == 2 else log.get("trace_llm"))
                log["code"] = "src/datamate/execute.py::run -> src/datamate/library.py::Engine, library_ext.py" if used else None
                log["inputs"] = {"data_dir": f"/data/data/{q['business_id']}", "as_of_date": q["as_of_date"],
                                 "plan": log.get("plan_rules_rw") if via_rw else log["plan_rules"] if via_rules else (log.get("plan_llm2") if log.get("llm_pass") == 2 else log.get("plan_llm"))}
                log["output"] = used
            out.append((rec, log, int((t_own + shared_s[i]) * 1000)))
        return out


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _versions() -> dict:
    import importlib
    import platform
    v = {"python": platform.python_version()}
    for m in ("pandas", "numpy", "python_calamine", "openpyxl", "yaml", "torch", "vllm", "transformers"):
        try:
            v[m] = getattr(importlib.import_module(m), "__version__", "present")
        except Exception:
            v[m] = None
    return v


def load_cfg(paths: str | None, profile: int | None = None) -> dict:
    """Merge comma-separated yaml files in order; then apply fallback_chain[profile] if given."""
    cfg = {"planner": "rules"}
    if paths:
        import yaml
        for p in paths.split(","):
            if p and os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    cfg = _merge(cfg, yaml.safe_load(f) or {})
    if profile is not None:
        chain = cfg.get("fallback_chain") or []
        if profile >= len(chain):
            raise SystemExit(4)
        step = chain[profile]
        if step.get("planner") == "rules":
            cfg["planner"] = "rules"
        else:
            cfg["llm"] = _merge(cfg.get("llm", {}), step)
        cfg["profile"] = profile
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data")
    ap.add_argument("--out", default="/result")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--config", default=None, help="comma-separated yaml files, merged in order")
    ap.add_argument("--profile", type=int, default=None, help="index into runtime fallback_chain")
    ap.add_argument("--strict-llm", action="store_true", help="exit 3 if the model cannot be loaded")
    ap.add_argument("--planner", default=None, help="override planner mode")
    ap.add_argument("--deadline-s", type=float, default=None)
    ap.add_argument("--only-biz", default=None)
    args = ap.parse_args(argv)
    t_start = time.time()
    cfg = load_cfg(args.config, args.profile)
    if args.strict_llm:
        cfg["strict_llm"] = True
    if args.planner:
        cfg["planner"] = args.planner
    for k, v in (cfg.get("env") or {}).items():
        os.environ.setdefault(str(k), str(v))
    deadline = args.deadline_s or float(cfg.get("deadline_seconds", 5.5 * 3600))
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    sub_path = os.path.join(args.out, "submission.jsonl")
    log_path = os.path.join(args.out, "logs", "questions.jsonl")
    cal = Calendar(os.path.join(args.data, "calendar.csv"))
    rb = os.path.join(args.data, "rulebook.md")
    if os.path.exists(rb):
        with open(rb, encoding="utf-8") as f:
            rb_text = f.read()
        add_lexicon(rb_text)
        from .planner_llm import set_rulebook
        set_rulebook(rb_text)
    qs = []
    with open(os.path.join(args.data, "questions.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line))
    by_biz = OrderedDict()
    for q in qs:
        by_biz.setdefault(q["business_id"], []).append(q)
    order = [b for b in sorted(by_biz) if not args.only_biz or b in args.only_biz.split(",")]
    # CPU stage (load + canonicalise + rule planner) runs in worker processes, one business per task.
    # The pool is forked BEFORE the model is loaded, so no CUDA state is ever forked. imap keeps business order.
    _PRE.update(data=args.data, cache=args.cache, cal=cal)
    workers = n_workers(cfg.get("cpu_workers", "auto"), len(order))
    pool = None
    tasks = [(b, by_biz[b]) for b in order]
    if workers > 1 and sys.platform.startswith("linux"):
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers)
        pre_iter = pool.imap(_prework, tasks, chunksize=1)
    else:
        workers = 1
        pre_iter = map(_prework, tasks)
    try:
        solver = Solver(cfg, cal)
    except BaseException:
        if pool is not None:
            pool.terminate()
        raise
    from . import loader as _loader
    run_info = {"start": dt.datetime.now().isoformat(timespec="seconds"), "planner": solver.mode,
                "llm_backend": getattr(solver.backend, "name", None), "model_load_s": round(solver.model_load_s, 1),
                "llm_layout": (getattr(solver.backend, "cfg", None) or {}).get("layout") if solver.backend else None,
                "runtime_env": (getattr(solver.backend, "cfg", None) or {}).get("runtime_env") if solver.backend else None,
                "cpu_workers": workers, "config": cfg, "questions": len(qs), "versions": _versions()}

    def dump_info():
        with open(os.path.join(args.out, "logs", "run_info.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, ensure_ascii=False, indent=1, default=str)
    dump_info()
    done = set()
    engines, file_errors = set(), []
    fs = open(sub_path, "w", encoding="utf-8")
    fl = open(log_path, "w", encoding="utf-8")
    try:
        for pre in pre_iter:
            biz = pre["biz"]
            engines.update(pre["engines"])
            file_errors.extend(pre["load_errors"])
            if time.time() - t_start > deadline:
                results = [({"id": q["id"], "type": "abstain"}, {"decision": "deadline"}, 0) for q in by_biz[biz]]
                load_ms, load_err = 0, "deadline"
            else:
                load_ms, load_err = pre["load_ms"], pre["load_err"]
                results = solver.solve_business(by_biz[biz], pre["B"], load_err, rows=pre["rows"])
            pre.clear()   # free the business tables as soon as they are answered
            for q, (rec, log, elapsed) in zip(by_biz[biz], results):
                fs.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fs.flush()
                os.fsync(fs.fileno())
                thinking = log.pop("thinking", None)
                entry = {"id": q["id"], "answer": rec, "elapsed_ms": max(0, int(elapsed)), "thinking": thinking,
                         "business_id": biz, "question": q["question"], "as_of_date": q["as_of_date"],
                         "business_load_ms": load_ms, "load_error": load_err, **log}
                fl.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
                fl.flush()
                done.add(q["id"])
    finally:
        # always leave a complete submission, even if something above raised
        if not args.only_biz:
            for q in qs:
                if q["id"] not in done:
                    fs.write(json.dumps({"id": q["id"], "type": "abstain"}) + "\n")
        fs.close()
        fl.close()
        if pool is not None:
            pool.terminate()
    engines.update(_loader.EXCEL_ENGINE["used"])
    file_errors.extend(_loader.LOAD_ERRORS)
    run_info.update({"end": dt.datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t_start, 1),
                     "excel_engines": sorted(engines), "file_load_errors": file_errors[:200]})
    if file_errors:
        print(f"[datamate] WARNING {len(file_errors)} file read errors, see logs/run_info.json", file=sys.stderr)
    dump_info()
    print(json.dumps({"questions": len(qs), "seconds": round(time.time() - t_start, 1)}), file=sys.stderr)


if __name__ == "__main__":
    main()
