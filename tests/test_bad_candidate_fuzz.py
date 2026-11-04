import math
import random
import pytest
from datamate.answer import Answer, validate_answer
from datamate.qa.codegen import Candidate
from datamate.qa.confidence import Calibrator, canon_key, decide, normalize_abstain_reason


def test_canon_key_and_decide_fuzz_1000_candidates():
    """K1: Test fuzz 1000 ứng viên ngẫu nhiên với dữ liệu dị thường / hỏng cấu trúc.
    Khẳng định canon_key và decide không bao giờ ném ngoại lệ."""
    random.seed(42)
    cal = Calibrator()

    bad_payloads = [
        None,
        "",
        0,
        -1,
        3.14,
        float("nan"),
        float("inf"),
        float("-inf"),
        [],
        [[]],
        [[], [1, 2]],
        [None, "abc", 123],
        {},
        {"type": "number", "value": 0, "money": None},
        {"columns": [], "rows": []},
        {"columns": ["A"], "rows": [[]]},
        {"columns": ["A", "B"], "rows": [["1"]]},  # lệch số cột
        {"columns": ["A"], "rows": [[{"nested": "dict"}]]},  # lồng dict
        {"columns": ["A"], "rows": [[["nested_list"]]]},  # lồng list
        "chữ cái đặc biệt \x00\xff\n\t",
    ]

    candidates = []
    types = ["number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain", "unknown_type"]

    for i in range(1000):
        t = random.choice(types)
        val = random.choice(bad_payloads)
        reason = str(random.choice(bad_payloads)) if t in ("unanswerable", "abstain") else None
        
        ans = Answer(type=t, value=val, reason=reason)
        # canon_key không được ném
        key = canon_key(ans)
        assert isinstance(key, str)

        c = Candidate(
            source=random.choice(["rule", "plan", "code", "repair"]),
            answer=ans if random.random() > 0.3 else None,
            code="test_code()",
            error="test_error" if ans is None else "",
            weight=random.choice([0.0, 0.5, 1.0, 1.5]),
            warnings=["SettingWithCopyWarning"] if random.random() > 0.5 else []
        )
        candidates.append(c)

    # Chạy decide theo từng nhóm 5 ứng viên ngẫu nhiên
    for chunk_start in range(0, 1000, 5):
        chunk_cands = candidates[chunk_start:chunk_start + 5]
        dec = decide("T5/2025 có mấy mặt hàng bán chạy?", chunk_cands, cal)
        assert dec is not None
        assert isinstance(dec.answer, Answer)
        assert dec.answer.type in ("number", "percent", "string", "date", "boolean", "list", "table", "unanswerable", "abstain")
        if dec.answer.type == "abstain":
            norm_r = normalize_abstain_reason(dec.info.get("abstain_reason") or dec.answer.reason)
            assert norm_r.startswith("guard:") or norm_r.startswith("error:") or norm_r in {
                "low_conf", "no_cand", "disagree", "capability", "timeout", "not_run"
            }


def test_period_and_timestamp_json_serialization():
    """Kiểm tra đối tượng Period (datamate & pandas) và Timestamp được serialize JSON an toàn."""
    import json
    from datetime import date
    import pandas as pd
    from datamate.timeparse import Period

    p_dm = Period(date(2024, 1, 1), date(2024, 1, 31), "month")
    p_pd = pd.Period("2024-05", "M")
    ts = pd.Timestamp("2024-05-15")

    for obj in [p_dm, p_pd, ts, [p_dm, p_pd], {"period": p_dm, "ts": ts}]:
        ans = Answer("date", obj)
        c = Candidate("code", ans, "code", "", 1.0)
        logged = c.log()
        # candidate log phải serialize được ngay cả khi không có default=str
        dumped = json.dumps(logged)
        assert isinstance(dumped, str)

        # Kiểm tra json.dumps với default=str tại dòng 229 của pipeline
        pipeline_cands_entry = {
            "id": "q1",
            "business_id": "b1",
            "question": "test",
            "as_of": str(date(2024, 1, 1)),
            "rule_plan": {"period": p_dm},
            "candidates": [logged]
        }
        res_str = json.dumps(pipeline_cands_entry, ensure_ascii=False, default=str)
        assert "2024" in res_str

