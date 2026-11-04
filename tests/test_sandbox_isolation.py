import warnings
import pandas as pd
import pytest
from datetime import date
from datamate.engine.core import Ctx
from datamate.schema.canon import Canon
from datamate.qa.dm_env import DM
from datamate.qa.sandbox import run_code
from datamate.qa.codegen import Candidate, exec_code
from datamate.qa.confidence import features, decide, Calibrator


def test_sandbox_isolation_between_two_consecutive_questions():
    # Dựng một Ctx giả lập với bảng lines gồm 3 dòng
    lines = pd.DataFrame({
        "order_id": ["O1", "O2", "O3"],
        "line_amount": [100.0, 200.0, 300.0],
        "status": ["completed", "completed", "completed"],
        "order_date": [pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-02"), pd.Timestamp("2026-05-03")],
        "is_fee": [False, False, False]
    })
    orders = pd.DataFrame({"order_id": ["O1", "O2", "O3"], "revenue": [100.0, 200.0, 300.0]})
    canon = Canon(biz_id="test_biz", readme=None, lines=lines, orders=orders)
    ctx = Ctx(canon=canon, as_of=date(2026, 5, 10))

    # Câu hỏi 1: Code cố ý sửa đổi phá huỷ bảng dm.lines (xóa dòng, gán = 0)
    code_q1 = """
dm.lines["line_amount"] = 0
dm.lines.drop(index=[0, 1], inplace=True)
ANSWER = dm.number(0)
"""
    ans1, err1, warn1 = exec_code(code_q1, ctx, "Câu hỏi 1")
    assert ans1 is not None

    # Câu hỏi 2: Code đọc lại dm.lines - PHẢI BẢO TOÀN NGUYÊN VẸN (3 dòng, line_amount gốc 100, 200, 300)
    code_q2 = """
tot = float(dm.lines["line_amount"].sum())
ANSWER = dm.number(tot)
"""
    ans2, err2, warn2 = exec_code(code_q2, ctx, "Câu hỏi 2")
    assert ans2 is not None
    # Tổng phải là 100 + 200 + 300 = 600, KHÔNG bị ảnh hưởng bởi code câu 1!
    assert ans2.value == 600


def test_setting_with_copy_warning_capture_and_penalty():
    lines = pd.DataFrame({
        "order_id": ["O1", "O2"],
        "line_amount": [100.0, 200.0],
        "status": ["completed", "completed"],
        "order_date": [pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-02")],
        "is_fee": [False, False]
    })
    canon = Canon(biz_id="test_biz", readme=None, lines=lines, orders=None)
    ctx = Ctx(canon=canon, as_of=date(2026, 5, 10))

    # Chạy code kích hoạt SettingWithCopyWarning (hoặc UserWarning về copy)
    code_warn = """
import warnings
warnings.warn("SettingWithCopyWarning: A value is trying to be set on a copy of a slice", UserWarning)
ANSWER = dm.number(100)
"""
    ans, err, warn_list = exec_code(code_warn, ctx, "Câu hỏi test warning")
    assert any("SettingWithCopyWarning" in w or "copy" in w.lower() for w in warn_list)

    # Kiểm tra đặc trưng confidence: copy_warning phải = 1.0 và làm giảm xác suất
    cand = Candidate(source="code", answer=ans, warnings=warn_list, weight=1.0)
    cand_no_warn = Candidate(source="code", answer=ans, warnings=[], weight=1.0)

    _, f_with = features("Doanh thu bao nhiêu?", [cand])
    _, f_without = features("Doanh thu bao nhiêu?", [cand_no_warn])

    assert f_with.get("copy_warning") == 1.0
    assert f_without.get("copy_warning") == 0.0

    cal = Calibrator()
    assert cal.prob(f_with) < cal.prob(f_without)

