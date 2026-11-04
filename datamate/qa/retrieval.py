"""Truy hồi nhẹ bằng TF-IDF (KHÔNG dùng model nhúng => không tốn ngân sách 15B tham số).
  * FewShotIndex : tìm các (câu hỏi -> plan/code đã được XÁC MINH đúng) giống câu hỏi mới nhất.
  * RulebookIndex: tách rulebook.md theo từng dòng luật và trả về những dòng liên quan nhất (giữ prompt ngắn).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..text import fold, normalize_question


def mask_question(q: str) -> str:
    """Che số/ngày để các câu cùng 'khuôn' gần nhau: 'tháng 5/2025' ~ 'tháng 9/2026'."""
    s = normalize_question(q)
    s = re.sub(r"\d+([./-]\d+)*", "N", s)
    return s


class FewShotIndex:
    def __init__(self, records: list[dict]):
        """records: [{"question":..., "plan": {...}|None, "code": str|None, "business_id":..., "type":...}]"""
        self.records = records
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.X = self.vec.fit_transform([mask_question(r["question"]) for r in records]) if records else None

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "FewShotIndex":
        p = Path(path)
        recs = [json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip()] if p.exists() else []
        return cls(recs)

    def search(self, question: str, k: int = 6, exclude_business: Optional[str] = None) -> list[dict]:
        if self.X is None:
            return []
        sims = (self.X @ self.vec.transform([mask_question(question)]).T).toarray().ravel()
        order = np.argsort(-sims)
        out, seen = [], set()
        for i in order:
            r = self.records[i]
            if exclude_business and r.get("business_id") == exclude_business:
                continue
            key = json.dumps(r.get("plan") or r.get("code"), sort_keys=True, ensure_ascii=False)[:200]
            if key in seen:      # tránh 6 ví dụ y hệt nhau: ưu tiên đa dạng
                continue
            seen.add(key)
            out.append(r)
            if len(out) >= k:
                break
        return out


class RulebookIndex:
    def __init__(self, rulebook_md: str):
        self.rows: list[str] = []
        head = ""
        for line in rulebook_md.splitlines():
            if line.startswith("#"):
                head = line.strip("# ").strip()
            elif line.startswith("|") and not re.match(r"^\|[\s\-|]+\|$", line) and "Luật" not in line.split("|")[1]:
                self.rows.append(f"[{head}] " + re.sub(r"\s*\|\s*", " — ", line.strip("| ")))
            elif line.strip() and not line.startswith("|") and head and len(line) > 40:
                self.rows.append(f"[{head}] {line.strip()}")
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.X = self.vec.fit_transform([fold(r) for r in self.rows]) if self.rows else None

    def search(self, question: str, k: int = 10) -> list[str]:
        if self.X is None:
            return []
        sims = (self.X @ self.vec.transform([normalize_question(question)]).T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        return [self.rows[i] for i in sorted(idx) if sims[i] > 0]
