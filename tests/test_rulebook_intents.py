"""Test rulebook intents and helpers based on Public Test specifications."""
import datetime as dt
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.canon import Business
from datamate.planner_rules import Ctx, plan
from datamate.period import Calendar


def test_rulebook_planner_intents():
    B = Business(biz_id="test_biz")
    today = dt.date(2026, 6, 15)
    ctx = Ctx(B, today, None)

    # 1. Peak hour (Giờ cao điểm)
    ir, _ = plan("khung giờ cao điểm trong tháng này là mấy giờ?", ctx)
    assert ir is not None
    assert ir["op"] == "argtime"
    assert ir["grain"] == "hour"
    assert ir["metric"] == "orders"

    ir, _ = plan("giờ bán được nhiều đơn nhất tháng 5/2026", ctx)
    assert ir is not None
    assert ir["op"] == "argtime"
    assert ir["grain"] == "hour"

    # 2. Loyal customer (Khách hàng thân thiết / trung thành)
    ir, _ = plan("Ai là khách hàng thân thiết nhất tháng này?", ctx)
    assert ir is not None
    assert ir["op"] == "top"
    assert ir["entity"] == "customer"
    assert ir["metric"] == "days"
    assert ir["single"] is True

    ir, _ = plan("khách hàng trung thành của quán trong quý 1/2026", ctx)
    assert ir is not None
    assert ir["entity"] == "customer"
    assert ir["metric"] == "days"

    # 3. Big spender (Khách sộp / AOV >= 3 đơn)
    ir, _ = plan("Khách sộp nhất tháng 4/2026 là ai?", ctx)
    assert ir is not None
    assert ir["op"] == "top"
    assert ir["entity"] == "customer"
    assert ir["metric"] == "aov"
    assert ir["min_orders"] == 3

    ir, _ = plan("ai là khách hàng sộp trong tháng này", ctx)
    assert ir is not None
    assert ir["entity"] == "customer"
    assert ir["metric"] == "aov"
    assert ir["min_orders"] == 3

    # 4. Popular item (Mặt hàng ưa chuộng)
    ir, _ = plan("Mặt hàng nào được ưa chuộng nhất tháng này?", ctx)
    assert ir is not None
    assert ir["op"] == "top"
    assert ir["entity"] == "product"
    assert ir["metric"] == "orders"

    ir, _ = plan("sản phẩm nào phổ biến nhất trong năm nay", ctx)
    assert ir is not None
    assert ir["op"] == "top"
    assert ir["entity"] == "product"
    assert ir["metric"] == "orders"

    # 5. Main supplier (Nhà cung cấp chính)
    ir, _ = plan("nhà cung cấp chính trong tháng 3/2026", ctx)
    assert ir is not None
    assert ir["op"] == "top_supplier"
    assert ir["count"] is True

    ir, _ = plan("ncc chủ lực tháng này", ctx)
    assert ir is not None
    assert ir["op"] == "top_supplier"
    assert ir["count"] is True

    # 6. Weekday average (Trung bình mỗi ngày thứ X)
    ir, _ = plan("Doanh thu trung bình các ngày thứ hai trong tháng này là bao nhiêu?", ctx)
    assert ir is not None
    assert ir["op"] == "value"
    assert ir["metric"] == "avg_per_weekday:revenue:0"

    ir, _ = plan("bình quân mỗi thứ 6 bán được bao nhiêu đơn trong tháng 2/2026", ctx)
    assert ir is not None
    assert ir["op"] == "value"
    assert ir["metric"] == "avg_per_weekday:orders:4"

    # 7. Returned orders (Đơn trả / hoàn)
    ir, _ = plan("tháng này có bao nhiêu đơn bị trả?", ctx)
    assert ir is not None
    assert ir["op"] == "value"
    assert ir["metric"] == "return_orders"


def test_engine_rulebook_helpers():
    import pandas as pd
    from datamate.library import Engine, _extract_hour
    from datamate.execute import run

    # Test _extract_hour robustness
    assert _extract_hour(dt.datetime(2026, 5, 1, 14, 30)) == 14
    assert _extract_hour(dt.time(9, 15)) == 9
    assert _extract_hour("14:30:00") == 14
    assert _extract_hour("9h") == 9
    assert _extract_hour("9h30") == 9
    assert _extract_hour(15) == 15
    assert _extract_hour(None) is None

    # Test peak hour tie-breaker (earlier hour wins when order counts are equal)
    # 2 orders at 9:00, 2 orders at 10:00 -> 9 must win over 10
    lines = pd.DataFrame({
        "order_id": ["O1", "O2", "O3", "O4"],
        "date": [dt.date(2026, 5, 1)] * 4,
        "ts": ["09:10:00", "09:40:00", "10:15:00", "10:50:00"],
        "status": ["completed"] * 4,
        "line_amount": [100000] * 4,
        "prod_key": ["P1", "P2", "P3", "P4"]
    })
    B = Business(biz_id="test_b", lines=lines)
    E = Engine(B, dt.date(2026, 5, 2))
    ir = {"op": "argtime", "grain": "hour", "metric": "orders", "period": {"kind": "month", "m": 5, "y": 2026}}
    res = run(ir, E)
    assert res["type"] == "number"
    assert res["answer"] == 9  # earlier hour 9 wins tie-break!

    # Test loyal customer counts distinct dates, not order counts
    # C1 buys 3 times on same date (May 1), C2 buys 2 times on 2 different dates (May 1 and May 2)
    # C2 has 2 days -> C2 must win over C1 (1 day)!
    lines_cust = pd.DataFrame({
        "order_id": ["O1", "O2", "O3", "O4", "O5"],
        "date": [dt.date(2026, 5, 1), dt.date(2026, 5, 1), dt.date(2026, 5, 1), dt.date(2026, 5, 1), dt.date(2026, 5, 2)],
        "status": ["completed"] * 5,
        "line_amount": [100000] * 5,
        "cust_key": ["C1", "C1", "C1", "C2", "C2"],
        "prod_key": ["P1", "P2", "P3", "P4", "P5"]
    })
    B2 = Business(biz_id="test_b2", lines=lines_cust)
    E2 = Engine(B2, dt.date(2026, 5, 3))
    ir_cust = {"op": "top", "entity": "customer", "metric": "days", "period": {"kind": "month", "m": 5, "y": 2026}, "single": True}
    res_cust = run(ir_cust, E2)
    assert res_cust["type"] == "string"
    assert res_cust["answer"] == "C2"  # C2 has 2 distinct purchase days!
