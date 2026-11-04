"""Test regression fixes for ingest, canon, date ranges and unanswerable rules."""
import pandas as pd
from pathlib import Path
from datamate.ingest.loaders import load_business
from datamate.schema.canon import build_canon
from datamate.qa.dm_env import DM, answer_from_obj
from datamate.engine.core import Ctx
from datamate.answer import Answer


def test_public_test_problematic_businesses():
    for bid in ["dev_006", "dev_009", "dev_012"]:
        p = Path("public_test/data") / bid
        if not p.exists():
            continue
        biz = load_business(p)
        cn = build_canon(biz)
        assert cn.lines is not None and len(cn.lines) > 0, f"{bid} lines is empty"
        assert cn.orders is not None and len(cn.orders) > 0, f"{bid} orders is empty"
        assert cn.data_start is not None and cn.data_end is not None, f"{bid} date range is None"
        assert cn.caps.get("has_sales", False) is True, f"{bid} caps.has_sales is False"


def test_train_problematic_businesses():
    for bid in ["biz_106", "biz_109", "biz_110", "biz_123"]:
        p = Path("train/data") / bid
        if not p.exists():
            continue
        biz = load_business(p)
        cn = build_canon(biz)
        assert cn.lines is not None and len(cn.lines) > 0, f"{bid} lines is empty"
        assert cn.orders is not None and len(cn.orders) > 0, f"{bid} orders is empty"
        assert cn.data_start is not None and cn.data_end is not None, f"{bid} date range is None"
        assert cn.caps.get("has_sales", False) is True, f"{bid} caps.has_sales is False"


def test_dm_rank_excludes_walkin():
    s = pd.Series([100, 80, 50, 40, 20], index=["khách lẻ", "Triệu Loan An", "kl", "Nguyễn Văn A", "lẻ"])
    top = DM.rank(s, k=3)
    assert "khách lẻ" not in top
    assert "kl" not in top
    assert "lẻ" not in top
    assert top == ["Triệu Loan An", "Nguyễn Văn A"]


def test_answer_from_obj_guards():
    # 1. Entity not found -> abstain, not unanswerable
    ans = answer_from_obj({"type": "unanswerable", "reason": "không tìm thấy mặt hàng Oresol"})
    assert ans.type == "abstain"

    # 2. None..None -> abstain
    ans2 = answer_from_obj({"type": "unanswerable", "reason": "kỳ nằm ngoài dữ liệu (None..None)"})
    assert ans2.type == "abstain"

    # 3. Clean leaked internal key
    ans3 = answer_from_obj({"type": "unanswerable", "reason": "dữ liệu không có thông tin: has_status_col"})
    assert ans3.type == "unanswerable"
    assert "has_status_col" not in ans3.reason
    assert "trạng thái" in ans3.reason


def test_date_parsing_and_formatting():
    from datamate.ingest.clean import parse_datetime
    # dd/mm/yyyy
    dt = parse_datetime("15/07/2025")
    assert dt is not None and dt.day == 15 and dt.month == 7 and dt.year == 2025
    # excel serial date (45689 -> 2025-02-01)
    dt2 = parse_datetime(45689)
    assert dt2 is not None and dt2.year == 2025 and dt2.month == 2 and dt2.day == 1


def test_number_formatting_decimals():
    # Int remains int
    assert Answer.number(42).value == 42
    # Money >= 1000 rounds to int
    assert Answer.number(125000.4).value == 125000
    # Theo sự thật dữ liệu train (Phase 3 mục 1.1): mọi number đều là số nguyên (half-up)
    assert Answer.number(3.456, money=False).value == 3
    assert Answer.number(12.34).value == 12
    assert Answer.number(12.6).value == 13


def test_table_builder():
    tbl = answer_from_obj(DM.table(["san_pham", "doanh_thu"], [["SP1", 1000], ["SP2", 2000]]))
    assert tbl.type == "table"
    assert tbl.value["columns"] == ["san_pham", "doanh_thu"]
    assert len(tbl.value["rows"]) == 2


