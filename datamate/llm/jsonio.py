"""Rút JSON từ đầu ra LLM (chịu được ```json fences, văn bản thừa, dấu phẩy thừa)."""
from __future__ import annotations

import json
import re
from typing import Any, Optional


def strip_think(text: str) -> str:
    if not text:
        return ""
    # Strip complete <think>...</think>
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    # If unclosed <think> remains:
    if "<think>" in t:
        m = re.search(r"```(?:python|json)?\s*(.*)", t, re.S)
        if m:
            t = m.group(0)
        else:
            t = re.sub(r"<think>.*$", "", t, flags=re.S)
    return t.strip()


def extract_json(text: str) -> Optional[Any]:
    if not text:
        return None
    t = strip_think(text)
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        if not cand:
            continue
        for fix in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                return json.loads(fix)
            except Exception:
                pass
    return None


def extract_code(text: str) -> str:
    t = strip_think(text or "")
    m = re.search(r"```(?:python)?\s*(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip()
