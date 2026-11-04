"""Confidence / abstain.

Điểm: đúng +1, sai -1, bỏ 0  =>  chỉ trả lời khi P(đúng) > 0.5. Ta dùng ngưỡng cao hơn một chút (mặc định 0.6)
vì (a) P ước lượng thường lạc quan, (b) tập private có loại hình doanh nghiệp chưa thấy.

Tín hiệu: đồng thuận giữa các nguồn (luật, plan LLM, nhiều mẫu code-gen), tỉ lệ chạy được, khớp type với câu hỏi,
cờ đáp án đáng ngờ (0, rỗng, âm bất thường). `Calibrator` = hồi quy logistic, trọng số khởi tạo bằng tay,
được `training/calibrate.py` fit lại trên các doanh nghiệp giữ-out (có đáp án).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..answer import Answer, validate_row
from ..text import norm_answer, normalize_question
from .plausibility import apply_plausibility_gate
from .codegen import Candidate

FEATURES = ["share", "rule_agree", "plan_agree", "type_ok", "succ_frac", "n_agree", "is_unans", "zero", "empty", "neg", "has_rule_or_plan", "single", "magnitude_gap", "extreme_pct", "copy_warning"]

DEFAULT_W = {
    # R6-Tuned: nâng share, rule_agree, plan_agree, succ_frac; giảm single penalty và bias
    # vì mục tiêu tăng coverage khi precision đủ cao. Điều chỉnh theo kết quả thực tế:
    # _0.263 (best) có nhiều answer hơn _0.107 (worst) => cần giảm mức độ bảo thủ
    "bias": -4.8,
    "share": 6.0, "rule_agree": 2.5, "plan_agree": 2.0,
    "type_ok": 4.0, "succ_frac": 2.0, "n_agree": 0.5,
    "is_unans": -1.5, "zero": -0.6, "empty": -2.0, "neg": -0.3,
    "has_rule_or_plan": 1.5, "single": -1.5,
    "magnitude_gap": -2.5, "extreme_pct": -1.5, "copy_warning": -1.5,
}


def canon_key(a: Answer) -> str:
    """Khoá so sánh đồng thuận: cùng type + cùng giá trị sau chuẩn hoá giống bộ chấm.
    Hàm toàn phần (total function): an toàn tuyệt đối, không bao giờ ném ngoại lệ."""
    try:
        if a is None or not isinstance(a, Answer):
            return "invalid:none"
        t, v = a.type, a.value
        if t == "unanswerable":
            return "U"
        if t == "abstain":
            return "A"

        def one(x):
            if x is None:
                return ""
            if isinstance(x, dict):
                # Bóc tách dict lồng nếu có (vd {"type": "number", "value": ...})
                if "value" in x:
                    return one(x["value"])
                if "answer" in x:
                    return one(x["answer"])
                return norm_answer(str(x))
            if isinstance(x, bool):
                return str(x)
            if isinstance(x, (int, float)):
                if math.isnan(x) or math.isinf(x):
                    return "nan"
                return f"{round(float(x), 2):.2f}"
            return norm_answer(str(x))

        if t in ("number", "percent"):
            return f"{t}:{one(v)}"
        if t == "list":
            if not isinstance(v, (list, tuple)):
                return "list:invalid"
            return "list:" + "|".join(one(x) for x in v)
        if t == "table":
            if not isinstance(v, dict):
                return "table:invalid"
            rows = v.get("rows")
            if not isinstance(rows, (list, tuple)):
                return "table:invalid"
            # Lọc các hàng hợp lệ (phải là list/tuple, bỏ hàng rỗng)
            valid_rows = [r for r in rows if isinstance(r, (list, tuple)) and len(r) > 0]
            if not valid_rows:
                return "table:empty"
            # Sắp xếp theo ô đầu tiên an toàn
            sorted_rows = sorted(valid_rows, key=lambda r: norm_answer(str(r[0])))
            return "table:" + "||".join("|".join(one(c) for c in r) for r in sorted_rows)
        return f"{t}:{one(v)}"
    except Exception as e:
        return f"invalid:err:{type(e).__name__}"


VALID_ABSTAIN_REASONS = {
    "low_conf", "no_cand", "disagree", "capability", "timeout", "not_run"
}


def normalize_abstain_reason(raw: Optional[str]) -> str:
    """Chuẩn hoá trường abstain_reason thuộc tập đóng:
    low_conf, no_cand, disagree, guard:<rule>, capability, timeout, error:<type>, not_run.
    """
    if not raw:
        return "low_conf"
    s = str(raw).strip()
    if s.startswith("error:"):
        return s
    if s.startswith("guard:"):
        return s
    if s in VALID_ABSTAIN_REASONS:
        return s
    s_lower = s.lower()
    if "timeout" in s_lower or "budget" in s_lower:
        return "timeout"
    if "not_run" in s_lower or "not run" in s_lower:
        return "not_run"
    if "capability" in s_lower or "not implemented" in s_lower or "has_" in s_lower:
        return "capability"
    if "no valid candidate" in s_lower or "no cand" in s_lower or s_lower == "none":
        return "no_cand"
    if any(k in s_lower for k in ("consensus", "disagree", "magnitude gap", "insufficient")):
        return "disagree"
    if any(k in s_lower for k in ("zero", "gate", "placeholder", "format", "extreme", "blocked", "type_mismatch")):
        rule_tag = "gate"
        if "zero" in s_lower:
            rule_tag = "zero"
        elif "format" in s_lower:
            rule_tag = "format"
        elif "placeholder" in s_lower:
            rule_tag = "placeholder"
        elif "extreme" in s_lower:
            rule_tag = "bounds"
        elif "type_mismatch" in s_lower:
            rule_tag = "type_mismatch"
        return f"guard:{rule_tag}"
    return "low_conf"


def expected_types(question: str) -> set[str]:
    n = normalize_question(question)
    # 1. Tỉ lệ / phần trăm
    if re.search(r"%|phan tram|ti le|ty le|tang hay giam bao nhieu|tang giam bao nhieu|thay doi bao nhieu phan", n):
        return {"percent"}
    # 2. Danh sách / top-k
    if re.search(r"\btop \d+|liet ke|danh sach|nhung (mat hang|khach|san pham)|\d+ (mat hang|khach|san pham|mon|thuoc) ", n):
        return {"list", "table", "string"}
    # 3. Đếm số lượng: có mấy, bao nhiêu, đếm, mấy mặt hàng, mấy đơn, số lượng bao nhiêu... (K6)
    if re.search(r"\bco may\b|\bmay (mat hang|don|don hang|san pham|khach|mon|loai|nhom|hoa don|chai|lon|ly|cai|hop|goi)\b|\bbao nhieu\b|\bdem\b|\bso luong\b|\btong so\b|\bso don\b", n):
        return {"number"}
    # 4. Ngày tháng
    if re.search(r"\bngay nao\b|ngay may|thang nao|vao ngay nao|hom nao", n) and not re.search(r"bao nhieu", n):
        return {"date", "string"}
    # 5. Boolean
    if re.search(r"\bco phai\b|dung khong|phai khong|\bco .* khong\b|tang lien tuc|co tang|co giam", n) and not re.search(r"bao nhieu|nao|ai ", n):
        return {"boolean", "number"}
    # 6. Tên thực thể đơn
    if re.search(r"\bnao nhat\b|\bai\b|mat hang nao|khach nao|nha cung cap nao|nhan vien nao|nhat la|gio cao diem", n):
        return {"string", "number", "list", "date"}
    return {"number", "list", "table", "string", "percent", "date", "boolean"}


def _flags(a: Answer) -> dict:
    zero = False
    neg = False
    empty = False
    if a.type in ("number", "percent"):
        if isinstance(a.value, (int, float)) and not math.isnan(a.value):
            zero = (a.value == 0)
            neg = (a.value < 0)
        else:
            empty = True
    elif a.type == "list":
        empty = not isinstance(a.value, (list, tuple)) or len(a.value) == 0
    elif a.type == "table":
        empty = not isinstance(a.value, dict) or not isinstance(a.value.get("rows"), (list, tuple)) or len(a.value["rows"]) == 0
    elif a.type == "string":
        empty = not isinstance(a.value, str) or not a.value.strip()
    return {"zero": float(zero), "neg": float(neg), "empty": float(empty)}


@dataclass
class Decision:
    answer: Answer
    confidence: float
    info: dict = field(default_factory=dict)


class Calibrator:
    def __init__(self, w: Optional[dict] = None, threshold: float = 0.52, unans_threshold: float = 0.75):
        # Ngưỡng mặc định hạ từ 0.6 → 0.52: P(đúng) > 50% là đủ để PA dương.
        # Nếu calibration.json tồn tại, giá trị trong file sẽ ghi đè (qua Calibrator.load).
        self.w, self.threshold, self.unans_threshold = dict(DEFAULT_W), threshold, unans_threshold
        if w:
            self.w.update(w)

    @classmethod
    def load(cls, path: Optional[str | Path]) -> "Calibrator":
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text(encoding="utf8"))
            return cls(d.get("w"), d.get("threshold", 0.52), d.get("unans_threshold", 0.75))
        return cls()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"w": self.w, "threshold": self.threshold, "unans_threshold": self.unans_threshold},
                                         indent=1), encoding="utf8")

    def prob(self, f: dict) -> float:
        z = self.w["bias"] + sum(self.w.get(k, 0.0) * f.get(k, 0.0) for k in FEATURES)
        return 1 / (1 + math.exp(-max(-30, min(30, z))))


def features(question: str, cands: list[Candidate]) -> tuple[Optional[Answer], dict]:
    """Gom phiếu -> (đáp án thắng, vector đặc trưng). Ứng viên lỗi (answer=None, weight>0) là phiếu 'không đồng thuận'."""
    live = [c for c in cands if c.weight > 0]
    if not live:
        return None, {}
    tot = sum(c.weight for c in live)
    groups: dict[str, list[Candidate]] = {}
    for c in live:
        if c.answer is not None:
            groups.setdefault(canon_key(c.answer), []).append(c)
    if not groups:
        return None, {"succ_frac": 0.0}
    # xếp: tổng trọng số giảm dần; hoà -> ưu tiên có nguồn tất định (rule/plan)
    def rank(kv):
        k, cs = kv
        return (sum(c.weight for c in cs), any(c.source in ("rule", "plan") for c in cs))
    best_key, best = max(groups.items(), key=rank)
    ans = next((c.answer for c in best if c.source in ("rule", "plan")), best[0].answer)
    w_best = sum(c.weight for c in best)
    det = [c for c in live if c.source in ("rule", "plan") and c.answer is not None]
    
    # Kiểm tra khoảng cách độ lớn giữa các ứng viên số
    nums = [float(c.answer.value) for c in live if c.answer and c.answer.type == "number"
            and isinstance(c.answer.value, (int, float)) and c.answer.value > 0]
    magnitude_gap = float(len(nums) >= 2 and (max(nums) / max(min(nums), 1e-6)) >= 10.0)

    # Kiểm tra percent cực đoan (>= 90%)
    extreme_pct = float(ans.type == "percent" and isinstance(ans.value, (int, float)) and abs(ans.value) >= 90.0)

    # Kiểm tra SettingWithCopyWarning
    copy_warning = float(any(
        any("settingwithcopy" in str(w).lower() or "copy" in str(w).lower() for w in getattr(c, "warnings", []))
        for c in live
    ))

    f = {
        "share": w_best / tot,
        "rule_agree": float(any(c.source == "rule" for c in best)),
        "plan_agree": float(any(c.source == "plan" for c in best)),
        "type_ok": float(ans.type in expected_types(question) or ans.type == "unanswerable"),
        "succ_frac": sum(1 for c in live if c.answer is not None) / len(live),
        "n_agree": float(len(best)),
        "is_unans": float(ans.type == "unanswerable"),
        "has_rule_or_plan": float(bool(det)),
        "single": float(len(live) == 1),
        "magnitude_gap": magnitude_gap,
        "extreme_pct": extreme_pct,
        "copy_warning": copy_warning,
        **_flags(ans),
    }
    return ans, f


def decide(question: str, cands: list[Candidate], cal: Calibrator) -> Decision:
    ans, f = features(question, cands)
    if ans is None:
        return Decision(Answer.abstain("no_cand"), 0.0, {"features": f, "abstain_reason": "no_cand"})

    # Plausibility Gate: Kiểm tra tính hợp lý theo prior train (Phụ lục GĐ3)
    ans, gate_act, gate_reason, gate_flags = apply_plausibility_gate(question, ans, cands)
    f.update(gate_flags)
    if gate_act == "block":
        norm_r = normalize_abstain_reason(gate_reason)
        return Decision(ans, 0.0, {"features": f, "gate": gate_reason, "abstain_reason": norm_r})

    if validate_row(ans.to_row("x")):
        return Decision(Answer.abstain("guard:format"), 0.0, {"features": f, "abstain_reason": "guard:format"})
    
    # Type mismatch guard: nếu type không khớp với kỳ vọng rõ ràng của câu hỏi -> abstain an toàn
    if not f.get("type_ok") and ans.type != "unanswerable":
        return Decision(Answer.abstain("guard:type_mismatch"), 0.0, {"features": f, "abstain_reason": "guard:type_mismatch"})
    
    # Bất đồng độ lớn nghiêm trọng mà không có nguồn luật hoặc plan đồng thuận -> abstain an toàn
    if f.get("magnitude_gap") and not (f.get("rule_agree") or f.get("plan_agree")):
        return Decision(Answer.abstain("disagree"), 0.0, {"features": f, "abstain_reason": "disagree"})

    # -------------------------------------------------------------
    # S2. Cổng Đồng Thuận Cứng Theo Type (Consensus Gate)
    # -------------------------------------------------------------
    n_agree = f.get("n_agree", 1.0)
    has_det = bool(f.get("rule_agree") or f.get("plan_agree"))
    total_live = len([c for c in cands if c.weight > 0])

    if total_live >= 2:
        # Cổng đồng thuận có cấu trúc (R6-Relaxed):
        # - Nếu có nguồn tất định (rule/plan): 1 nguồn là đủ (rule chính xác ~97%)
        # - table, list: cần >=2 đồng thuận HOẶC có nguồn tất định
        # - percent, string: cần >=2 đồng thuận HOẶC có nguồn tất định
        # - number: cần >=2 đồng thuận HOẶC có nguồn tất định HOẶC share >= 0.5
        # Nới lỏng: cho phép 1 mẫu code đơn lẻ khi share cao (>= 0.5 trên 2-4 mẫu)
        share = f.get("share", 0.0)
        if ans.type in ("table",):
            # table khó nhất: vẫn cần >=2 hoặc tất định
            if not ((n_agree >= 2) or (n_agree >= 1 and has_det)):
                return Decision(Answer.abstain("disagree"), 0.0, {"features": f, "abstain_reason": "disagree", "note": f"consensus {n_agree}/{total_live}"})
        elif ans.type in ("list",):
            # list: cần >=2 đồng thuận HOẶC có tất định HOẶC share rất cao
            if not ((n_agree >= 2) or (n_agree >= 1 and has_det) or (share >= 0.75 and total_live >= 3)):
                return Decision(Answer.abstain("disagree"), 0.0, {"features": f, "abstain_reason": "disagree", "note": f"consensus {n_agree}/{total_live}"})
        elif ans.type in ("percent", "string"):
            # Nới lỏng: cho phép khi share >= 0.6 kể cả không có tất định
            if not ((n_agree >= 2) or (n_agree >= 1 and has_det) or (share >= 0.6 and total_live >= 3)):
                return Decision(Answer.abstain("disagree"), 0.0, {"features": f, "abstain_reason": "disagree", "note": f"consensus {n_agree}/{total_live}"})
        elif ans.type == "number":
            # Nới lỏng: share >= 0.5 cũng được chấp nhận khi có nhiều mẫu
            if not (n_agree >= 2 or has_det or (share >= 0.5 and total_live >= 3)):
                return Decision(Answer.abstain("disagree"), 0.0, {"features": f, "abstain_reason": "disagree", "note": f"consensus {n_agree}/{total_live}"})

    p = cal.prob(f)
    thr = cal.unans_threshold if ans.type == "unanswerable" else cal.threshold
    info = {"features": f, "p": round(p, 4), "threshold": thr, "gate": gate_act, "n_agree": n_agree}
    if p >= thr:
        ans.confidence = p
        return Decision(ans, p, info)
    return Decision(Answer.abstain("low_conf"), p, {**info, "abstain_reason": "low_conf"})
