"""LLM planner (A2/A3): question + business schema card + retrieved examples -> typed plan (JSON).

The LLM never computes numbers. It only chooses an operation, a metric, a symbolic period and
filters written as *text mentions*; deterministic code resolves mentions to catalogue keys
(entities.Linker) and executes the plan (execute.run). Output is constrained by a JSON schema
(vLLM guided decoding), decoded greedily."""
from __future__ import annotations

import calendar
import datetime as dt
import json
import math
import os
import re
from collections import Counter

from .entities import Linker
from .nlu import normalize
from .text import fold, key

OPS = ["value", "compare", "share", "top", "argtime", "series", "trend", "multi", "count_days",
       "count_orders_threshold", "count_customers", "debt", "debt_flow", "pur_value", "top_supplier", "avg_pur_price",
       "pur_minus_sales", "price_on", "price_effect", "unsold", "stock", "unanswerable", "cannot_plan"]
METRICS = ["revenue", "orders", "cancel_orders", "cancel_rate", "aov", "qty", "customers", "gross_profit", "days"]
PERIOD_KINDS = ["day", "today", "yesterday", "days_ago", "range", "month", "quarter", "year", "this_month",
                "last_month", "this_week", "last_week", "last_n_days", "ytd", "this_year", "last_year", "this_quarter",
                "last_quarter", "tet", "before_tet", "since"]

_PERIOD = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": PERIOD_KINDS},
    "y": {"type": ["integer", "null"]}, "m": {"type": ["integer", "null"]}, "q": {"type": ["integer", "null"]},
    "n": {"type": ["integer", "null"]}, "date": {"type": ["string", "null"]},
    "start": {"type": ["string", "null"]}, "end": {"type": ["string", "null"]}},
    "required": ["kind"], "additionalProperties": False}
_FILTERS = {"type": "object", "properties": {
    "product": {"type": ["string", "null"]}, "category": {"type": ["string", "null"]},
    "customer": {"type": ["string", "null"]}, "staff": {"type": ["string", "null"]},
    "pay": {"type": ["string", "null"], "enum": ["cash", "transfer", "ewallet", "card", "cod", "debt", None]},
    "channel": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                          {"type": "null"}]},
    "cust_group": {"type": ["string", "null"]},
    "shift": {"type": ["string", "null"], "enum": ["morning", "afternoon", None]},
    "size": {"type": ["string", "null"], "enum": ["M", "L", None]}, "rx": {"type": ["boolean", "null"]},
    "ingredient": {"type": ["string", "null"]}, "base_unit": {"type": ["string", "null"]}},
    "additionalProperties": False}

# one part of a "multi" plan: a plain value query (no nesting)
_SUBPLAN = {"type": "object", "properties": {
    "op": {"type": "string", "enum": ["value"]},
    "metric": {"type": ["string", "null"], "enum": METRICS + [None]},
    "period": {"anyOf": [_PERIOD, {"type": "null"}]},
    "filters": {"anyOf": [_FILTERS, {"type": "null"}]}},
    "required": ["op"], "additionalProperties": False}

PLAN_SCHEMA = {"type": "object", "properties": {
    "op": {"type": "string", "enum": OPS},
    "metric": {"type": ["string", "null"], "enum": METRICS + [None]},
    "period": {"anyOf": [_PERIOD, {"type": "null"}]},
    "base": {"anyOf": [_PERIOD, {"type": "null"}]},
    "periods": {"type": ["array", "null"], "items": _PERIOD, "maxItems": 12},
    "how": {"type": ["string", "null"], "enum": ["pct", "diff", None]},
    "filters": {"anyOf": [_FILTERS, {"type": "null"}]},
    "base_filters": {"anyOf": [_FILTERS, {"type": "null"}]},
    "entity": {"type": ["string", "null"], "enum": ["product", "customer", "staff", "category", None]},
    "k": {"type": ["integer", "null"]}, "order": {"type": ["string", "null"], "enum": ["desc", "asc", None]},
    "single": {"type": ["boolean", "null"]}, "values": {"type": ["boolean", "null"]},
    "grain": {"type": ["string", "null"], "enum": ["day", "month", "hour", "weekday", None]},
    "cmp": {"type": ["string", "null"], "enum": [">=", ">", "<=", "<", "==", None]},
    "threshold": {"type": ["number", "null"]}, "n": {"type": ["integer", "null"]},
    "pct": {"type": ["boolean", "null"]}, "direction": {"type": ["string", "null"], "enum": ["up", "down", None]},
    "mode": {"type": ["string", "null"]}, "date": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]}, "customer": {"type": ["string", "null"]},
    "unit": {"type": ["string", "null"]}, "big": {"type": ["string", "null"]},
    "count": {"type": ["boolean", "null"]}, "active_only": {"type": ["boolean", "null"]},
    "min_age": {"type": ["integer", "null"]}, "min_orders": {"type": ["integer", "null"]},
    "buckets": {"type": ["array", "null"], "items": {"type": "array", "items": {"type": ["integer", "null"]},
                                                     "minItems": 2, "maxItems": 2}, "maxItems": 6},
    "table": {"type": ["boolean", "null"]},
    "parts": {"type": ["array", "null"], "items": {"anyOf": [{"type": "string"}, _SUBPLAN]}, "maxItems": 6},
    "reason": {"type": ["string", "null"], "maxLength": 200}},
    "required": ["op"], "additionalProperties": False}

SYSTEM = """Bạn là bộ lập kế hoạch truy vấn cho trợ lý dữ liệu bán hàng. Bạn KHÔNG tính toán số liệu.
Nhiệm vụ: đọc câu hỏi tiếng Việt (có thể viết tắt, không dấu, gõ Telex sai) và trả về MỘT đối tượng JSON mô tả phép tính.
Mã nguồn sẽ thực thi phép tính đó theo rulebook. Chỉ dùng các trường dưới đây.

op (phép tính):
- value: một số. metric + period + filters.
- compare: so sánh period với base. how=pct (phần trăm thay đổi) hoặc diff (chênh lệch số). Bỏ trống base để dùng "kỳ trước" mặc định; với "cùng kỳ năm trước" ghi base rõ ràng.
- share: tỉ trọng (%) của filters trên toàn cửa hàng cùng kỳ.
- top: xếp hạng entity (product|customer|staff|category) theo metric; k = số phần tử, order desc/asc; single=true nếu hỏi "nhất" một đối tượng; values=true nếu cần bảng kèm số.
- argtime: ngày/tháng/giờ/thứ (grain) có metric cao nhất (order desc) hoặc thấp nhất (asc). Với "trong các tháng A, B, C tháng nào..." dùng periods.
- series: danh sách giá trị metric theo periods (đúng thứ tự câu hỏi). trend: metric tăng (up)/giảm (down) liên tục qua periods -> true/false.
- multi: hai số trở lên trong cùng câu (ví dụ doanh thu theo 2 hình thức thanh toán, 2 kênh bán) -> parts là danh sách ĐỐI TƯỢNG JSON {"op": "value", "metric", "period", "filters"}, đúng thứ tự câu hỏi (không viết thành chuỗi).
- count_days: số ngày có doanh thu cmp threshold. count_orders_threshold: số đơn có giá trị cmp threshold. count_customers: số khách có số đơn cmp n (pct=true nếu hỏi phần trăm).
- debt: công nợ tại ngày date. mode=total|n_customers|top|customer|buckets; min_age cho "nợ quá N ngày" (min_age=N+1); buckets=[[0,7],[8,15],[16,null]] cho nhóm tuổi nợ.
- debt_flow: nợ thêm (new) / trả nợ (repaid) trong period; parts theo thứ tự câu hỏi, ví dụ ["new","repaid"].
- pur_value: tổng tiền nhập hàng trong period. top_supplier: nhà cung cấp nhập nhiều tiền nhất (count=true nếu theo số phiếu).
- avg_pur_price: giá nhập bình quân của product trong period theo unit. pur_minus_sales: số nhập trừ số bán của product.
- price_on: giá bán một unit của product vào ngày date. price_effect: so sánh số lượng bán n ngày kể từ ngày tăng giá date với n ngày ngay trước.
- unsold: mặt hàng đã từng bán nhưng không bán được trong period (mode=count|list). stock: tồn kho cuối ngày date (mode=qty|split|value).
- unanswerable: câu hỏi chủ quan (khen, tay nghề, thái độ) hoặc cần kiến thức ngoài dữ liệu, hoặc cửa hàng KHÔNG ghi loại thông tin cần (xem thẻ dữ liệu). Ghi reason ngắn (dưới 20 từ). Với các op khác không cần reason.
- cannot_plan: không chắc chắn hoặc phép tính không có trong danh sách. Dùng khi nghi ngờ: trả lời sai bị trừ điểm.

metric: revenue (doanh thu, tiền bán, bán được bao nhiêu tiền), orders (số đơn), cancel_orders, cancel_rate (tỉ lệ huỷ %), aov (giá trị trung bình một đơn), qty (số lượng bán theo đơn vị cơ bản), customers (số khách), gross_profit (lãi gộp), days.
period.kind: day(date), today, yesterday, range(start,end), month(y,m; y=null nếu không ghi năm), quarter(y,q), year(y), this_month, last_month, this_week, last_week, last_n_days(n), ytd, last_year, this_quarter, last_quarter, tet(y), before_tet(y).
filters: product/category/customer/staff/channel/cust_group/ingredient là CHUỖI chép từ câu hỏi (hoặc tên trong thẻ dữ liệu); pay ∈ cash|transfer|ewallet|card|cod|debt; shift ∈ morning(ca sáng)|afternoon(ca chiều); size ∈ M|L; rx=true thuốc kê đơn, false không kê đơn; base_unit khi hỏi "bán được bao nhiêu <đơn vị>" mà không nêu mặt hàng.
Ngày ghi YYYY-MM-DD. Không tự quy đổi ngày tương đối: dùng kind tương ứng (hôm qua -> yesterday).
Chỉ trả về JSON."""


# ----------------------------------------------------------------------------- business card
def schema_card(B, max_products=25) -> str:
    L = B.lines
    lines = [f"Mã cửa hàng: {B.biz_id}", f"Dữ liệu từ {B.data_start} đến {B.data_end}"]
    caps = sorted(c for c in B.caps if not c.startswith("role:"))
    lines.append("Có dữ liệu: " + ", ".join(caps))
    if L is not None:
        if "category" in L and L["category"].notna().any():
            lines.append("Nhóm hàng: " + "; ".join(sorted(map(str, L["category"].dropna().unique()))[:40]))
        if "channel" in L and L["channel"].notna().any():
            lines.append("Kênh bán: " + "; ".join(sorted(map(str, L["channel"].dropna().unique()))[:15]))
        if "cust_group" in L and L["cust_group"].notna().any():
            lines.append("Nhóm khách: " + "; ".join(sorted(map(str, L["cust_group"].dropna().unique()))[:15]))
        if "staff" in L and L["staff"].notna().any():
            lines.append("Nhân viên: " + "; ".join(sorted(map(str, L["staff"].dropna().unique()))[:15]))
        if "prod_name" in L:
            top = Counter(L["prod_name"].dropna().map(str)).most_common(max_products)
            lines.append("Mặt hàng (ví dụ): " + "; ".join(n for n, _ in top))
    if B.extra.get("rx"):
        lines.append("Có danh mục thuốc kê đơn / hoạt chất")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- retrieval
def _toks(s: str):
    return [re.sub(r"\d+", "#", t) for t in re.findall(r"[a-z0-9]+", s)]


class FewShot:
    def __init__(self, path: str | None):
        self.items = []
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.items = [json.loads(l) for l in f if l.strip()]
        self.docs = [_toks(it["norm"]) for it in self.items]
        self.df = Counter(t for d in self.docs for t in set(d))
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))

    def top(self, norm: str, k: int = 6, exclude_biz: str | None = None):
        q = _toks(norm)
        N = len(self.docs)
        scores = []
        for i, d in enumerate(self.docs):
            if exclude_biz and self.items[i].get("business_id") == exclude_biz:
                continue
            tf = Counter(d)
            s = 0.0
            for t in set(q):
                if t in tf:
                    idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / self.avg))
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        out, seen = [], set()
        for s, i in scores:
            sig = json.dumps(self.items[i]["plan"], sort_keys=True)[:120]
            if sig in seen:
                continue
            seen.add(sig)
            out.append(self.items[i])
            if len(out) >= k:
                break
        return out


class RuleBinder:
    """Retrieves the rulebook rows (split-specific rulebook.md) most relevant to a question, so the planner
    sees definitions that exist only in the private rulebook (e.g. 'khách sộp nhất')."""

    def __init__(self, rulebook_text: str | None):
        self.rows = []
        section = ""
        for line in (rulebook_text or "").splitlines():
            if line.startswith("#"):
                section = line.strip("# ").strip()
            elif line.startswith("|") and not re.match(r"^\|\s*-", line) and "Mặc định" not in line and "Cách nói" not in line:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 2 and cells[0]:
                    self.rows.append({"section": section, "term": cells[0], "rule": cells[1], "toks": set(_toks(fold(cells[0])))})

    def top(self, question_norm: str, k: int = 3):
        q = set(_toks(question_norm))
        scored = []
        for i, r in enumerate(self.rows):
            shared = len(q & r["toks"])
            ov = shared / max(1, len(r["toks"]))
            if ov >= 0.5 and shared >= min(2, len(r["toks"])):
                scored.append((ov, -i, r))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [r for _, _, r in scored[:k]]


_BINDER = None


def set_rulebook(text: str | None):
    global _BINDER
    _BINDER = RuleBinder(text)
    from .consistency import set_rulebook as _cs
    _cs(text)


def _order(obj, schema):
    """Re-serialise a plan with keys in the schema's property order, recursively.

    Guided decoding (xgrammar) only accepts object properties in the order the schema declares them.
    Few-shot plans written in another order (e.g. {"kind": "month", "m": 6, "y": 2025} while the schema lists
    y before m) teach the model a key order the grammar forbids. The model then had to skip "y" (losing the
    year) or put "metric"/"period" after "grain" where they are no longer allowed (EXP-KAGGLE-03)."""
    if isinstance(obj, list):
        item = (schema or {}).get("items") or {}
        return [_order(v, item) for v in obj]
    if not isinstance(obj, dict):
        return obj
    alts = [schema] if "properties" in (schema or {}) else [a for a in (schema or {}).get("anyOf", []) if "properties" in a]
    sch = alts[0] if alts else {}
    props = sch.get("properties", {})
    keys = [k for k in props if k in obj] + [k for k in obj if k not in props]
    return {k: _order(obj[k], _object_schema(props.get(k))) for k in keys}


def _object_schema(s):
    """The object (or array) alternative of a property schema, for recursion."""
    if not s:
        return {}
    if "properties" in s or s.get("type") == "array" or "items" in s:
        return s
    for a in s.get("anyOf", []):
        if "properties" in a or a.get("type") == "array":
            return a
    return s


def order_plan(plan: dict) -> dict:
    return _order(plan, PLAN_SCHEMA)


def hint_text(hints: dict | None) -> str:
    if not hints:
        return ""
    parts = []
    if hints.get("periods"):
        parts.append("Kỳ thời gian nhận diện được (dùng đúng các giá trị này nếu phù hợp): " +
                     "; ".join(json.dumps(_order(p, _PERIOD), ensure_ascii=False) for p in hints["periods"][:4]))
    for kind, label in (("product", "Mặt hàng"), ("category", "Nhóm hàng"), ("customer", "Khách")):
        if hints.get("candidates", {}).get(kind):
            parts.append(f"{label} gần nhất trong dữ liệu (chép NGUYÊN tên nếu câu hỏi nhắc tới): " +
                         " | ".join(hints["candidates"][kind]))
    return ("\n" + "\n".join(parts)) if parts else ""


def build_messages(q: dict, B, shots, hints: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM + "\n\nTHẺ DỮ LIỆU CỬA HÀNG\n" + schema_card(B)}]
    for s in shots:
        msgs.append({"role": "user", "content": f"Hôm nay: {s['as_of_date']}\nCâu hỏi: {s['question']}"})
        msgs.append({"role": "assistant", "content": json.dumps(order_plan(s["plan"]), ensure_ascii=False)})
    rules = _BINDER.top(normalize(q["question"])) if _BINDER else []
    extra = ""
    if rules:
        extra = "\nLuật liên quan trong rulebook:\n" + "\n".join(f"- [{r['section']}] {r['term']}: {r['rule']}" for r in rules)
    msgs.append({"role": "user", "content": f"Hôm nay: {q['as_of_date']}\nCâu hỏi: {q['question']}{extra}{hint_text(hints)}"})
    return msgs


def rules_text_for(question: str) -> str:
    rules = _BINDER.top(normalize(question), k=4) if _BINDER else []
    return "\n".join(f"- [{r['section']}] {r['term']}: {r['rule']}" for r in rules)


# ----------------------------------------------------------------------------- text plan <-> executable plan
def _clean_period(p):
    if not isinstance(p, dict):
        return None
    return {k: v for k, v in p.items() if v is not None}


_PERIOD_KEYS = {"month": ("kind", "m", "y"), "quarter": ("kind", "q", "y"), "year": ("kind", "y"),
                "tet": ("kind", "y"), "before_tet": ("kind", "y", "n")}


def _year_like(v):
    if isinstance(v, int) and 1990 <= v <= 2100:
        return v
    if isinstance(v, str) and re.match(r"^(19|20)\d\d(\b|-)", v):
        return int(v[:4])
    return None


def repair_periods(tp: dict, hints: dict | None) -> list[str]:
    """Deterministic clean-up of LLM periods (in place). Returns what changed.

    - month / quarter / year / tet periods keep only their own fields; a year the model put in another field
      ("n": 2025, "q": 2026, "date": "2025-07-01") is moved to "y";
    - a month / quarter still without a year takes it from the period extracted from the question text, when
      exactly one extracted period has the same month / quarter."""
    fixes = []
    hp = [h for h in (hints or {}).get("periods") or [] if isinstance(h, dict)]

    def fix(p, where):
        if not isinstance(p, dict) or p.get("kind") not in _PERIOD_KEYS:
            return
        kind = p["kind"]
        keep = _PERIOD_KEYS[kind]
        if p.get("y") is None:
            for k in ("n", "q", "date", "start", "end", "m"):
                if k in keep and k != "y" and not (k == "n" and kind == "before_tet"):
                    continue
                y = _year_like(p.get(k))
                if y is not None:
                    p["y"] = y
                    fixes.append(f"{where}: {k}->y")
                    break
        if kind in ("month", "quarter") and p.get("y") is None:
            key = "m" if kind == "month" else "q"
            years = {h["y"] for h in hp if h.get("kind") == kind and h.get(key) == p.get(key) and h.get("y")}
            if len(years) == 1:
                p["y"] = years.pop()
                fixes.append(f"{where}: y from hint")
        extra = [k for k in p if k not in keep and p[k] is not None]
        for k in list(p):
            if k not in keep:
                p.pop(k)
        if extra:
            fixes.append(f"{where}: dropped {','.join(extra)}")

    for k in ("period", "base"):
        fix(tp.get(k), k)
    for i, p in enumerate(tp.get("periods") or []):
        fix(p, f"periods[{i}]")
    for i, part in enumerate(tp.get("parts") or []):
        if isinstance(part, dict):
            fix(part.get("period"), f"parts[{i}].period")
    return fixes


_MYY = re.compile(r"(?<![\d/.,-])(1[0-2]|0?[1-9])\s*[/-]\s*(2[3-9])\b(?!\s*[/.,-]\s*\d)")


def _repair_month_yy(tp: dict, q: str) -> list[str]:
    """"7/25" in the question is month 7 of 2025 (25 cannot be a month). A model that read it as the day 25/07
    produced a day (or a range bound) whose day number equals the two-digit year: turn it back into the month."""
    asked = {(int(m[1]), 2000 + int(m[2])) for m in _MYY.finditer(q or "")}
    if not asked:
        return []
    fixes = []

    def as_date(s):
        try:
            return dt.date.fromisoformat(str(s))
        except (TypeError, ValueError):
            return None

    def misread(d):
        return d is not None and (d.month, 2000 + d.day) in asked and d.day >= 23

    def fix(p, where):
        if not isinstance(p, dict):
            return p
        if p.get("kind") == "day" and misread(as_date(p.get("date"))):
            d = as_date(p["date"])
            fixes.append(f"{where}: day {d} -> month {d.month}/{2000 + d.day}")
            return {"kind": "month", "m": d.month, "y": 2000 + d.day}
        if p.get("kind") == "range":
            a, b = as_date(p.get("start")), as_date(p.get("end"))
            if misread(a) or misread(b):
                if misread(a):
                    a = dt.date(2000 + a.day, a.month, 1)
                if misread(b):
                    y, m = 2000 + b.day, b.month
                    b = dt.date(y, m, calendar.monthrange(y, m)[1])
                fixes.append(f"{where}: range bounds read as m/yy months")
                return {"kind": "range", "start": a.isoformat(), "end": b.isoformat()}
        return p

    for k in ("period", "base"):
        if k in tp:
            tp[k] = fix(tp[k], k)
    if isinstance(tp.get("periods"), list):
        tp["periods"] = [fix(p, f"periods[{i}]") for i, p in enumerate(tp["periods"])]
    for i, part in enumerate(tp.get("parts") or []):
        if isinstance(part, dict) and "period" in part:
            part["period"] = fix(part["period"], f"parts[{i}].period")
    return fixes


def _repair_months_and_rank(tp: dict, q: str) -> list[str]:
    """Deterministic readings the model often gets wrong on new phrasings:
    - a money threshold written in the question ("từ 10 củ trở lên") on a day / order count;
    - the months of a trend or series question ("từ 12/25 đến 2/26", "tháng 5, 6, 7/2025") and the trend direction;
    - "mặt hàng nào ... nhất" answered with a value table; ranking by money when the question asks money."""
    from .consistency import months_asked
    from .planner_rules import MONEY_RX, threshold
    fixes, op = [], tp.get("op")
    if op in ("count_days", "count_orders_threshold") and re.search(MONEY_RX, q) and re.search(r"\b(cu|trieu|tr|k|nghin|ngan|dong|d)\b|\d\s*(k|tr|d)\b|\d{4,}", q):
        th = threshold(q)
        if th and th[1] >= 1000 and (tp.get("threshold") != th[1] or tp.get("metric") not in (None, "revenue")):
            tp["threshold"], tp["cmp"] = th[1], th[0]
            if op == "count_days":
                tp["metric"] = "revenue"
            fixes.append(f"money threshold {th} from the question")
    if op in ("trend", "series"):
        want = months_asked(q)
        if op == "trend":   # a trend runs in calendar order, whatever order the months are named in
            want = sorted(set(want), key=lambda my: (my[1] or 0, my[0]))
        if len(want) >= 2 and all(y for _, y in want):
            got = [(p.get("m"), p.get("y")) if isinstance(p, dict) and p.get("kind") == "month" else None
                   for p in tp.get("periods") or []]
            if got != want:
                tp["periods"] = [{"kind": "month", "m": m, "y": y} for m, y in want]
                tp.pop("period", None)
                fixes.append(f"{op} months -> {want}")
        if op == "trend":
            d = "up" if re.search(r"\b(cao hon|tang|hon thang truoc|nhieu hon)\b", q) else (
                "down" if re.search(r"\b(thap hon|giam|it hon|kem hon)\b", q) else None)
            if d and tp.get("direction") != d:
                tp["direction"] = d
                fixes.append(f"trend direction -> {d}")
    if op == "top" and (tp.get("k") in (None, 1)) and tp.get("values") and not re.search(
            r"\b(bao nhieu|may|bn|kem|tung nguoi|moi nguoi|so tien|la bao nhieu|gia tri)\b", q):
        tp["values"], tp["single"], tp["k"] = False, True, 1
        fixes.append("one entity asked: name only")
    if op == "top" and tp.get("metric") in ("qty", "orders") and re.search(r"\bnhieu tien\b|\btien nhieu\b|\bdoanh thu\b|\bra tien\b", q) \
            and not re.search(r"\b(luot|phieu|don|ly|cai|chiec|hop|lon|bich|so luong|lan)\b", q):
        tp["metric"] = "revenue"
        fixes.append("ranking by money (asked)")
    return fixes


def repair_semantics(tp: dict, norm_question: str | None) -> list[str]:
    """Deterministic fixes (in place) for three systematic LLM plan errors seen on train and on new phrasings.

    - compare of a named month with "tháng trước / năm trước": the base is relative to that month, not to today;
    - customer / product ranking by order value (aov) when the question never says "bình quân / trung bình / mỗi đơn":
      rank by the number of orders if it says "nhiều đơn", otherwise by money spent;
    - "đơn huỷ chiếm bao nhiêu %" planned as a share of cancelled orders in all cancelled orders (always 100%):
      it is the cancellation rate."""
    from .consistency import _AOV, _AOV_LOOSE
    fixes, q = [], norm_question or ""
    per, base = tp.get("period"), tp.get("base")
    if tp.get("op") == "compare" and isinstance(per, dict) and isinstance(base, dict) and per.get("y"):
        if per.get("kind") == "month" and per.get("m") and base.get("kind") in ("last_month", "last_year"):
            m, y = per["m"], per["y"]
            tp["base"] = {"kind": "month", "m": 12 if m == 1 else m - 1, "y": y - 1 if m == 1 else y} \
                if base["kind"] == "last_month" else {"kind": "month", "m": m, "y": y - 1}
            fixes.append(f"base {base['kind']} -> relative to the named month")
        elif per.get("kind") == "quarter" and per.get("q") and base.get("kind") in ("last_quarter", "last_year"):
            qq, y = per["q"], per["y"]
            tp["base"] = {"kind": "quarter", "q": 4 if qq == 1 else qq - 1, "y": y - 1 if qq == 1 else y} \
                if base["kind"] == "last_quarter" else {"kind": "quarter", "q": qq, "y": y - 1}
            fixes.append(f"base {base['kind']} -> relative to the named quarter")
    if tp.get("op") == "top" and tp.get("metric") == "aov" and q and not _AOV.search(q) and not _AOV_LOOSE.search(q):
        tp["metric"] = "orders" if re.search(r"\b(nhieu|it|so) ?(don|dh|hoa don|lan mua)\b", q) else "revenue"
        tp.pop("min_orders", None)
        fixes.append(f"metric aov -> {tp['metric']} (order value not asked)")
    if tp.get("op") == "top" and tp.get("entity") == "customer" and q:
        if re.search(r"\b(trung thanh|than thiet)\b", q) and tp.get("metric") != "days":
            tp["metric"] = "days"
            fixes.append("loyal customer -> metric days (rulebook)")
        elif re.search(r"\bsop\b", q) and tp.get("metric") != "aov":
            tp["metric"] = "aov"
            tp["min_orders"] = 3
            fixes.append("big spender -> metric aov with min_orders=3 (rulebook)")
    if tp.get("op") == "top" and tp.get("entity") == "product" and q:
        if re.search(r"\b(ua chuong|ua thich|pho bien)\b", q) and tp.get("metric") != "orders":
            tp["metric"] = "orders"
            fixes.append("popular product -> metric orders (rulebook)")
    if q and re.search(r"\b(gio cao diem|khung gio cao diem)\b", q) and (tp.get("op") != "argtime" or tp.get("grain") != "hour"):
        tp["op"] = "argtime"
        tp["grain"] = "hour"
        tp["metric"] = "orders"
        fixes.append("peak hour -> argtime grain hour metric orders (rulebook)")
    if tp.get("op") == "top_supplier" and re.search(r"\b(nha cung cap|ncc) (chinh|chu luc)\b", q) and not tp.get("count"):
        tp["count"] = True
        fixes.append("main supplier -> most purchase slips (rulebook)")
    fixes += _repair_month_yy(tp, q)
    fixes += _repair_months_and_rank(tp, q)
    from .consistency import _NET
    if _NET.search(q) and tp.get("op") in ("value", "compare", "series") and tp.get("metric") == "gross_profit":
        tp["metric"] = "net_profit"   # rulebook §5: lãi ròng = lãi gộp - sổ chi phí of the month
        fixes.append("gross_profit -> net_profit (expenses asked)")
    if tp.get("op") == "compare" and isinstance(per, dict) and per.get("kind") == "tet" and re.search(r"truoc tet", q) \
            and not (isinstance(base, dict) and base.get("kind") == "before_tet"):
        y = per.get("y")
        if y:   # rulebook: "so với trước Tết" = the same number of days just before 23 tháng Chạp
            tp["base"] = {"kind": "before_tet", "y": y}
            fixes.append("base -> the same number of days before Tet (rulebook)")
    if tp.get("op") == "share" and tp.get("metric") in ("cancel_rate", "cancel_orders") and not (tp.get("filters") or {}):
        tp["op"], tp["metric"] = "value", "cancel_rate"
        for k in ("den_filters", "base_filters"):
            tp.pop(k, None)
        fixes.append("share of cancelled orders -> cancellation rate")
    return fixes


# Concept checks on LLM plans: (pattern in the normalised question, plan is inconsistent if ..., reason).
# Generic Vietnamese business vocabulary only. A failed check makes the LLM answer an abstention; it never
# changes an answer. Found from the LLM errors of EXP-KAGGLE-03, where the rule planner abstained by design.
_CONCEPT_GUARDS = [
    (r"\b(lai|loi nhuan|thu nhap|tien loi) rong\b",
     lambda ir: ir.get("metric") != "net_profit", "net profit after expenses is not a supported metric"),
    (r"\b(tra|thu|thu hoi|thu ve|tat toan|gop) (duoc |lai )?(no|cong no|tien no)\b|\bcon no\b|\bdang no\b|\bno con lai\b",
     lambda ir: ir.get("op") not in ("debt", "debt_flow"), "debt question planned without a debt operation"),
    (r"\bchan\b.*\ble\b|\ble\b.*\bchan\b",
     lambda ir: ir.get("op") == "stock" and ir.get("mode") != "split", "even/odd unit split asked"),
    (r"\b(dot|chuyen) (giao|hang|xe|cho)\b|\bxe (cho|giao|da giao|da cho)\b",
     lambda ir: ir.get("metric") == "orders", "deliveries / trips are not orders"),
    (r"\b(mat hang|san pham|mon)\b.*\bdon\b",
     lambda ir: ir.get("op") == "count_customers", "counts products, not customers"),
]


def concept_guard(norm_question: str | None, ir: dict | None) -> str | None:
    if not norm_question or not ir:
        return None
    for pat, bad, reason in _CONCEPT_GUARDS:
        if re.search(pat, norm_question) and bad(ir):
            return reason
    return None


def resolve_plan(tp: dict, B, today=None, linker: Linker | None = None) -> tuple[dict | None, list[str]]:
    """Text-mention plan -> executable IR. Returns (ir, problems). Any unresolved mention -> problem."""
    linker = linker or Linker(B)
    probs = []
    allowed = set(PLAN_SCHEMA["properties"])
    dropped = [k for k in tp if k not in allowed]
    if dropped:  # backends without guided decoding can emit stray keys; never execute them
        probs.append("unknown fields: " + ",".join(dropped[:5]))
    ir = {k: v for k, v in tp.items() if v is not None and k in allowed}
    if ir.get("op") not in OPS:
        probs.append(f"unknown op {ir.get('op')}")
    for k in ("period", "base"):
        if k in ir:
            ir[k] = _clean_period(ir[k])
    if "periods" in ir:
        ir["periods"] = [_clean_period(p) for p in ir["periods"]]

    def _has_col(B, c):
        return any(df is not None and c in df and df[c].notna().any() for df in (B.lines, B.orders, B.products))

    def fix_filters(f):
        if not f:
            return {}
        f = {k: v for k, v in f.items() if v is not None}
        out = {}
        for k, v in f.items():
            if k == "product":
                pk, _ = linker.products(fold(v))
                if pk:
                    out["products"] = sorted(pk)
                else:
                    probs.append(f"product '{v}' not found")
            elif k == "customer":
                ck, _ = linker.customer(fold(v))
                if ck:
                    out["customers"] = sorted(ck)
                else:
                    probs.append(f"customer '{v}' not found")
            elif k == "category":
                c = linker.category(fold(v)) or linker.categories.get(key(v))
                if c:
                    out["category"] = c
                elif not _has_col(B, "category"):
                    out["category"] = v   # the shop records no item group: the library answers unanswerable (RB §7)
                else:
                    probs.append(f"category '{v}' not found")
            elif k == "channel":
                vals = [kv for kv in (key(x) for x in (B.lines if B.lines is not None else B.orders)["channel"].dropna().unique())
                        if key(v) in kv or kv in key(v)] if (B.lines is not None and "channel" in B.lines) else []
                if not vals and B.lines is not None and "channel" in B.lines:
                    vals = _channel_synonyms(v, B)
                if vals:
                    out["channel"] = vals
                elif not _has_col(B, "channel"):
                    out["channel"] = v    # no sales channel recorded: unanswerable (RB §7)
                else:
                    probs.append(f"channel '{v}' not found")
            elif k == "staff":
                s = linker.staff_member(fold(v))
                out["staff"] = [s or v]
            else:
                out[k] = v
        return out

    for k in ("filters", "base_filters"):
        if k in ir:
            ir[k] = fix_filters(ir[k])
    if "product" in ir:
        pk, _ = linker.products(fold(ir.pop("product")))
        if pk:
            ir["products"] = sorted(pk)
        else:
            probs.append("product not found")
    if "customer" in ir:
        ck, _ = linker.customer(fold(ir.pop("customer")))
        if ck:
            ir["customers"] = sorted(ck)
        else:
            probs.append("customer not found")
    if ir.get("op") == "compare" and "base" not in ir and "period" in ir and today is not None:
        from .period import previous
        try:
            ir["base"] = previous(ir["period"], today)
        except Exception as e:
            probs.append(f"no previous period: {e}")
    if ir.get("op") == "argtime" and ir.get("periods"):
        ir["candidates"] = ir.pop("periods")
        ir.setdefault("period", ir["candidates"][0])
    if ir.get("op") in ("value", "compare", "share", "top", "argtime", "count_days", "count_orders_threshold",
                        "count_customers", "pur_value", "top_supplier", "avg_pur_price", "pur_minus_sales", "unsold") \
            and not ir.get("period"):
        probs.append("missing period")
    if ir.get("op") in ("value", "compare", "share", "top", "argtime") and not ir.get("metric"):
        probs.append("missing metric")
    if ir.get("op") == "share" and "den_filters" not in ir:
        ir["den_filters"] = {}
    return ir, probs


def to_text_plan(ir: dict, E) -> dict:
    """Executable IR (from the rule planner) -> text-mention plan, for the few-shot pool."""
    tp = {}
    for k, v in ir.items():
        if k in ("filters", "base_filters", "den_filters"):
            f = {}
            for fk, fv in (v or {}).items():
                if fk == "products":
                    f["product"] = E.display("product", fv[0])
                elif fk == "customers":
                    f["customer"] = E.display("customer", fv[0])
                elif fk == "channel":
                    f["channel"] = fv[0] if isinstance(fv, list) else fv
                elif fk == "staff":
                    f["staff"] = fv[0] if isinstance(fv, list) else fv
                else:
                    f[fk] = fv
            if k != "den_filters":
                tp[k] = f
        elif k == "products":
            tp["product"] = E.display("product", v[0])
        elif k == "customers":
            tp["customer"] = E.display("customer", v[0]) if v else None
        elif k == "candidates":
            tp["periods"] = v
        else:
            tp[k] = v
    return tp


def parse_json(text: str):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


# channel names a question uses for the values a shop writes ("sàn TMĐT" = "sàn thương mại điện tử" = Shopee ...)
_CHANNEL_SYN = [
    (r"san|tmdt|thuong mai dien tu|shopee|lazada|tiki|tiktok|online", r"san|tmdt|thuong mai dien tu|shopee|lazada|tiki|tiktok"),
    (r"tai quay|tai cho|tai tiem|tai cua hang|truc tiep|store|offline|quay", r"tai quay|tai cho|tai tiem|tai cua hang|truc tiep|tai shop|store|offline"),
    (r"dien thoai|goi dien|phone|hotline", r"dien thoai|goi dien|phone|hotline"),
    (r"zalo", r"zalo"), (r"facebook|\bfb\b|fanpage|messenger", r"facebook|\bfb\b|fanpage|messenger"),
    (r"grab|shopeefood|be\b|gojek|app giao", r"grab|shopeefood|gojek|app"),
]


def _channel_synonyms(v, B):
    from .text import fold, key
    q = fold(str(v))
    vals = [key(x) for x in B.lines["channel"].dropna().unique()]
    for qp, vp in _CHANNEL_SYN:
        if re.search(qp, q):
            hit = [kv for kv in vals if re.search(vp, kv)]
            if len(hit) >= 1:
                return hit
    return []

