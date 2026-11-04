"""NLU bằng LLM: câu hỏi -> QueryPlan JSON (guided decoding) -> bộ thực thi tất định.
Đường này CHÍNH XÁC hơn code-gen với các intent đã có trong executor (không có lỗi cú pháp/logic tự do),
nên pipeline cho nó trọng số bỏ phiếu cao hơn một mẫu code-gen."""
from __future__ import annotations

from datetime import date
from typing import Optional

from ..engine.executor import INTENTS, QueryPlan
from ..llm.client import LLM, GenParams
from ..llm.jsonio import extract_json
from ..timeparse import Calendar
from .prompts import INTENT_DOC, build_nlu_messages, nlu_schema, time_hints


def plan_messages(question: str, as_of: date, schema_card: str, cal: Optional[Calendar]) -> list[dict]:
    intents = {k: INTENT_DOC.get(k, "") for k in INTENTS}
    return build_nlu_messages(question, as_of, schema_card, time_hints(question, as_of, cal), intents)


def parse_plan(text: str) -> Optional[QueryPlan]:
    d = extract_json(text)
    if not isinstance(d, dict) or d.get("intent") in (None, "none") or d["intent"] not in INTENTS:
        return None
    try:
        return QueryPlan.from_json(d)
    except Exception:
        return None


def llm_plans(llm: LLM, items: list[tuple[str, date]], schema_card: str, cal: Optional[Calendar], seed: int = 0) -> list[Optional[QueryPlan]]:
    """items: [(question, as_of)]. Một lần gọi batch cho cả doanh nghiệp."""
    if not items:
        return []
    msgs = [plan_messages(q, d, schema_card, cal) for q, d in items]
    outs = llm.chat(msgs, GenParams(temperature=0.0, max_tokens=300, seed=seed, json_schema=nlu_schema(list(INTENTS))))
    return [parse_plan(o[0]) if o else None for o in outs]
