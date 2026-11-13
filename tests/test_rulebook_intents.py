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
