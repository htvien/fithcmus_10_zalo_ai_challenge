"""Question rewriting as an extra, decorrelated voter (ID-26).

The rule planner (A0) is precise but brittle on informal shop-owner phrasing (teen code, regional words, typos,
glued words): most questions it cannot plan are planned by the LLM alone, and the LLM's second opinion (the ID-23
third plan) repeats its own errors. Here the LLM does a much simpler task, rewriting the question in standard
Vietnamese without answering it, and the *rule planner* plans the rewrite. Agreement between "rules on the rewrite"
and the LLM plan is evidence from two different planners; a rewrite that changes the meaning is caught by the
consistency facets, which are always computed on the ORIGINAL question.

Literature: inference-time question rewriting to remove failure-prone features (SQLSpace, arXiv 2510.27532);
paraphrase variation for parser robustness (Saparina & Lapata, arXiv 2402.08666); rewriting can change the
intended meaning (survey arXiv 2505.23838), hence the rewrite only votes and never answers past the facets.
"""
from __future__ import annotations

import json
import re

REWRITE_SCHEMA = {"type": "object", "properties": {"cau_hoi": {"type": "string"}}, "required": ["cau_hoi"]}

SYSTEM = (
    "Bạn chuẩn hoá câu hỏi của chủ cửa hàng nhỏ ở Việt Nam thành tiếng Việt phổ thông, có dấu, viết đầy đủ. "
    "KHÔNG trả lời câu hỏi, KHÔNG thêm hay bớt ý.\n"
    "Quy tắc:\n"
    "- Giữ nguyên MỌI con số, ngày tháng, ngưỡng tiền, số đơn, tên mặt hàng, tên khách, tên nhân viên, tên nhóm hàng.\n"
    "- Giữ nguyên các mốc thời gian tương đối (hôm nay, hôm qua, tháng này, tháng trước, tuần trước, 7 ngày gần nhất, "
    "từ đầu năm tới nay, cùng kỳ...).\n"
    "- Viết đầy đủ viết tắt và từ lóng: dthu → doanh thu, bnhiu/bn → bao nhiêu, đh/o đờ → đơn hàng, th3 → tháng 3, "
    "sp → sản phẩm, ncc → nhà cung cấp, nv → nhân viên, ko/hông → không, z/zị/dzậy → bỏ, mik/wán → quán, "
    "củ → triệu, k → nghìn, 1tr2 → 1.200.000 đồng.\n"
    "- Từ địa phương → phổ thông: mô → nào, rứa → vậy, chi → gì, răng → sao, ni → này, chừ → bây giờ, bữa → ngày, "
    "nhứt → nhất, mần → làm.\n"
    "- T5/2025, th5/2025, Th 6/25, 5/25, 5-2025 đều là THÁNG (tháng 5/2025, tháng 6/2025), không bao giờ là thứ hay tuần. "
    "Q1/2026 là quý 1/2026.\n"
    "- Giữ nguyên số ngày (30 ngày vẫn là 30 ngày), đơn vị (ly, lon, đợt, lô, phiếu, lượt xe...) và mọi điều kiện của câu.\n"
    "- Sửa lỗi gõ (chữ dính liền, gõ Telex sai) nhưng không đổi nghĩa.\n"
    "Trả về JSON {\"cau_hoi\": \"...\"}."
)


def build_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Câu hỏi: th3/2026 wán mik bn đh dthu từ 1tr2 trở lên z"},
            {"role": "assistant", "content": json.dumps({"cau_hoi": "Tháng 3/2026 quán có bao nhiêu đơn hàng doanh thu từ 1.200.000 đồng trở lên?"}, ensure_ascii=False)},
            {"role": "user", "content": "Câu hỏi: 3/26 thợ mô làm nhiều lượt xe nhứt rứa?"},
            {"role": "assistant", "content": json.dumps({"cau_hoi": "Tháng 3/2026 thợ nào làm nhiều lượt xe nhất?"}, ensure_ascii=False)},
            {"role": "user", "content": "Câu hỏi: T5/25 trung binh 1 don gia tri bnhiu, 30 ngay gan nhat ban dc may ly"},
            {"role": "assistant", "content": json.dumps({"cau_hoi": "Tháng 5/2025 trung bình một đơn giá trị bao nhiêu, 30 ngày gần nhất bán được mấy ly?"}, ensure_ascii=False)},
            {"role": "user", "content": f"Câu hỏi: {question}"}]


def parse(text: str | None) -> str | None:
    if not text:
        return None
    try:
        v = json.loads(text)
        if isinstance(v, str):
            v = json.loads(v)
        q = (v or {}).get("cau_hoi")
    except Exception:
        return None
    q = (q or "").strip()
    return q if 3 <= len(q) <= 400 else None


def _numbers(text: str) -> set:
    """Numbers a question states, in every form its rewrite may use: 25 / 2025, 190k / 190000, 1tr2 / 1200000."""
    from .text import fold
    t = fold(text or "")
    out = set()
    for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*(k|nghin|ngan|tr|trieu|cu)?(\d*)", t):
        raw, mult, tail = m.group(1), m.group(2), m.group(3)
        digits = raw.replace(".", "").replace(",", "")
        out.add(digits.lstrip("0") or "0")
        if len(digits) == 2:
            out.add("20" + digits)
        try:
            v = float(raw.replace(".", "").replace(",", "."))
        except ValueError:
            continue
        if mult in ("k", "nghin", "ngan"):
            out.add(str(int(v * 1000)))
        elif mult in ("tr", "trieu", "cu"):
            out.add(str(int(round((v + (float("0." + tail) if tail else 0)) * 1_000_000))))
    return out


def faithful(original: str, rewrite: str) -> bool:
    """A rewrite may only standardise words: every number it states comes from the question, and it adds no
    weekday, week or new unit the question did not have ("T5/2025" is tháng 5, never thứ 5; ID-27)."""
    from .text import fold
    o, r = fold(original or ""), fold(rewrite or "")
    have = _numbers(original)
    for m in re.finditer(r"\d+(?:[.,]\d+)*", r):
        d = m.group(0).replace(".", "").replace(",", "").lstrip("0") or "0"
        if d not in have:
            return False
    for w in (r"(?<!doanh )(?<!tien )(?<!duoc )\bthu (hai|ba|tu|nam|sau|bay|\d)\b", r"\btuan\b", r"\blit\b", r"\bdot\b", r"\bquy\b"):
        if re.search(w, r) and not re.search(w, o) and not (w == r"\bquy\b" and re.search(r"\bq\s*[1-4]\b", o)):
            return False
    return True


def rw_vote(ans: dict, decision: str, a0r, ir0r, a1, a3, norm: str | None, policy: dict):
    """Fold the rules-on-rewrite answer a0r into the fused answer.

    policy["rewrite"]: "off" | "confirm" (only fill an abstention when an LLM plan agrees) |
    "fill" (also fill an abstention alone) ; policy["rewrite_conflict"]: "keep" | "abstain" (single-planner LLM
    answer the rewrite contradicts)."""
    from .run import same_answer
    mode = policy.get("rewrite", "off")
    if mode == "off" or a0r is None or a0r.get("type") in ("abstain", "unanswerable"):
        return ans, decision
    if norm:
        from .consistency import violations
        if violations(norm, ir0r, a0r):
            return ans, decision
    if ans.get("type") == "abstain":
        if any(x is not None and x.get("type") not in ("abstain", "unanswerable") and same_answer(a0r, x) for x in (a1, a3)):
            return a0r, "rw_confirmed"
        if mode == "fill":
            return a0r, "rw_only"
        return ans, decision
    if same_answer(ans, a0r):
        return ans, decision + "+rw"
    base = decision.split("+")[0]
    if base in ("llm_only", "disagree_llm_consistent", "vote_switch_llm"):
        if a3 is not None and same_answer(a0r, a3):
            return a0r, "rw_switch"
        if policy.get("rewrite_conflict", "keep") == "abstain":
            return {"type": "abstain"}, decision + "+rw_conflict"
    return ans, decision
