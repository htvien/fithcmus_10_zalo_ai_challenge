"""Code-gen: LLM viết code pandas trên `dm` -> chạy trong sandbox -> Candidate. Có vòng sửa lỗi (repair)."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from ..answer import Answer, validate_answer
from ..engine.core import Ctx
from ..llm.client import LLM, GenParams
from ..llm.jsonio import extract_code
from .dm_env import DM, answer_from_obj
from .prompts import build_codegen_messages, build_repair_messages, time_hints
from .sandbox import run_code


def _sanitize_log_val(val: Any) -> Any:
    if val is None or isinstance(val, (int, float, str, bool)):
        return val
    if hasattr(val, "isoformat"):
        return val.isoformat()
    if type(val).__name__ == "Period" or hasattr(val, "strftime"):
        return str(val)
    if isinstance(val, (list, tuple)):
        return [_sanitize_log_val(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_log_val(v) for k, v in val.items()}
    return str(val)


@dataclass
class Candidate:
    source: str                       # 'rule' | 'plan' | 'code' | 'repair'
    answer: Optional[Answer] = None   # None = lỗi thực thi
    code: str = ""
    error: str = ""
    weight: float = 1.0
    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def log(self) -> dict:
        a = self.answer
        return {"source": self.source, "ok": a is not None, "type": a.type if a else None,
                "value": _sanitize_log_val(a.value if a else None), "reason": (str(a.reason) if a and a.reason else None), "error": self.error[:400],
                "code": self.code[:2500], "w": self.weight, "warnings": self.warnings}


@dataclass
class Job:
    qid: str
    question: str
    as_of: date
    msgs: list = field(default_factory=list)
    cands: list = field(default_factory=list)


def exec_code(code: str, ctx: Ctx, question: str, timeout: float = 45.0, mem_gb: float = 24.0) -> tuple[Optional[Answer], str, list[str]]:
    t0 = time.time()
    dm = DM(ctx, question)
    status, res, warn_msgs = run_code(code, {"dm": dm, "pd": dm.pd, "np": dm.np}, timeout=timeout, mem_gb=mem_gb, return_warnings=True)
    if status != "ok":
        return None, f"{status}: {res}" if res else status, warn_msgs
    if res is None:
        return None, "ANSWER chưa được gán", warn_msgs
    a = answer_from_obj(res)
    if a.type == "abstain":
        return None, f"ANSWER không hợp lệ: {a.reason}", warn_msgs
    ok, val_err = validate_answer(a.type, a.value)
    if not ok:
        return None, f"validate_answer thất bại: {val_err}", warn_msgs
    return a, "", warn_msgs


class CodegenEngine:
    def __init__(self, llm: LLM, *, n_samples: int = 4, temperature: float = 0.6, max_tokens: int = 700,
                 max_repair: int = 1, workers: int = 4, exec_timeout: float = 45.0, seed: int = 0, mem_gb: float = 24.0):
        self.llm, self.n, self.temp, self.max_tokens = llm, n_samples, temperature, max_tokens
        self.max_repair, self.workers, self.timeout, self.seed, self.mem_gb = max_repair, workers, exec_timeout, seed, mem_gb

    def make_messages(self, question, as_of, schema_card, rule_rows, shots, cal) -> list[dict]:
        return build_codegen_messages(question, as_of, schema_card, rule_rows, shots, time_hints(question, as_of, cal))

    def _gen(self, msgs_list: list, n: int, temp: float, seed: int) -> list[list[str]]:
        if not msgs_list or n <= 0:
            return [[] for _ in msgs_list]
        return self.llm.chat(msgs_list, GenParams(temperature=temp, max_tokens=self.max_tokens, n=n, seed=seed, top_p=0.95 if temp else 1.0))

    def _run_all(self, jobs: list[Job], codes: list[list[str]], ctx_of, source: str, weight: float) -> None:
        tasks = [(j, c) for j, cs in zip(jobs, codes) for c in cs]
        def one(t):
            j, raw = t
            code = extract_code(raw)
            t0 = time.time()
            a, err, warn_msgs = exec_code(code, ctx_of(j), j.question, self.timeout, self.mem_gb)
            return j, Candidate(source, a, code, err, weight, time.time() - t0, warnings=warn_msgs)
        with ThreadPoolExecutor(self.workers) as ex:
            for j, c in ex.map(one, tasks):
                j.cands.append(c)

    def run(self, jobs: list[Job], ctx_of) -> None:
        """Điền job.cands. 1 mẫu tham lam (T=0) + (n-1) mẫu lấy mẫu; sau đó sửa lỗi cho các ứng viên lỗi."""
        if not jobs:
            return
        msgs = [j.msgs for j in jobs]
        greedy = self._gen(msgs, 1, 0.0, self.seed)
        self._run_all(jobs, greedy, ctx_of, "code", 1.0)
        if self.n > 1:
            samp = self._gen(msgs, self.n - 1, self.temp, self.seed + 1)
            self._run_all(jobs, samp, ctx_of, "code", 1.0)
        for r in range(self.max_repair):
            todo = [(j, c) for j in jobs for c in j.cands if c.answer is None and c.source in ("code", "repair") and c.code and not c.error.startswith("timeout")][: 4 * len(jobs)]
            # mỗi job chỉ sửa tối đa 2 ứng viên lỗi mỗi vòng
            per, picked = {}, []
            for j, c in todo:
                if per.get(j.qid, 0) < 2:
                    per[j.qid] = per.get(j.qid, 0) + 1
                    picked.append((j, c))
            if not picked:
                break
            rmsgs = [build_repair_messages(j.msgs, c.code, c.error) for j, c in picked]
            outs = self._gen(rmsgs, 1, 0.0, self.seed + 10 + r)
            fixed_jobs = [Job(j.qid, j.question, j.as_of) for j, _ in picked]
            self._run_all(fixed_jobs, outs, ctx_of, "repair", 0.8)
            for fj, (j, c) in zip(fixed_jobs, picked):
                j.cands.extend(fj.cands)
                c.weight = 0.0         # ứng viên lỗi đã được thay thế -> không tính phiếu "lỗi" hai lần
