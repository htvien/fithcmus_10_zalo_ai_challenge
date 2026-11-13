"""Question-plan consistency facets (src/datamate/consistency.py), LLM plan repairs and the fusion rule (ID-19)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import consistency as C  # noqa: E402
from datamate.planner_llm import repair_semantics  # noqa: E402
from datamate.run import fuse  # noqa: E402

N = {"type": "number", "answer": 1}
P = {"type": "percent", "answer": 1.5}
L = {"type": "list", "answer": [1, 2, 3]}
M = lambda m, y: {"kind": "month", "m": m, "y": y}  # noqa: E731


def test_threshold_and_percent():
    q = "thang 8/2025 dem gium may don hang doanh thu tu 180.000d tro len"
    assert "threshold" in C.violations(q, {"op": "value", "metric": "orders", "period": M(8, 2025)}, N)
    assert not C.violations(q, {"op": "count_orders_threshold", "threshold": 180000, "cmp": ">="}, N)
    q = "doanh thu thang2/2025 so thang lien truoc len hay xuong bao nhieu phan tram"
    assert "percent" in C.violations(q, {"op": "value", "metric": "revenue", "period": M(2, 2025)}, N)
    # a percent sign inside a product name is not a question about percent
    assert not C.violations("thang 7/2025 otrivin 0,1% xit mui ban duoc bao nhieu chai",
                            {"op": "value", "metric": "qty", "filters": {"products": ["P"]}}, N)


def test_months_and_lists():
    assert C.months_asked("dthu thang 5, 6, 7/2025 lan luot bao nhieu") == [(5, 2025), (6, 2025), (7, 2025)]
    assert C.months_asked("doanh thu tung thang tu 02/2025 toi 04/2025") == [(2, 2025), (3, 2025), (4, 2025)]
    q = "doanh thu tung thang tu 02/2025 toi 04/2025 lan luot bao nhieu"
    two = {"op": "series", "metric": "revenue", "periods": [M(2, 2025), M(4, 2025)]}
    three = {"op": "series", "metric": "revenue", "periods": [M(2, 2025), M(3, 2025), M(4, 2025)]}
    assert "months" in C.violations(q, two, {"type": "list", "answer": [1, 2]})
    assert not C.violations(q, three, L)
    assert "several values" in C.violations("6/2025 dthu don tai quay bao nhieu, don qua dien thoai bao nhieu",
                                            {"op": "value", "metric": "revenue"}, N)


def test_compare_base_and_to_date():
    q = "doanh thu thang 4/2026 tang hay giam bao nhieu phan tram so voi thang truoc"
    bad = {"op": "compare", "metric": "revenue", "period": M(4, 2026), "base": {"kind": "last_month"}, "how": "pct"}
    assert "base relative to today" in C.violations(q, bad, P)
    tp = {"op": "compare", "metric": "revenue", "period": M(1, 2026), "base": {"kind": "last_month"}, "how": "pct"}
    repair_semantics(tp, q)
    assert tp["base"] == M(12, 2025)
    full = {"op": "compare", "metric": "revenue", "period": {"kind": "this_month"}, "base": {"kind": "last_month"}}
    assert "full period vs to-date" in C.violations("thang nay so voi thang truoc tang hay giam may phan tram", full, P)


def test_aov_repair_and_rulebook_superlatives():
    tp = {"op": "top", "entity": "customer", "metric": "aov", "min_orders": 3, "k": 1}
    repair_semantics(tp, "thang 9/2025 3 khach nao chi nhieu tien nhat")
    assert tp["metric"] == "revenue" and "min_orders" not in tp
    tp = {"op": "top", "entity": "customer", "metric": "aov", "min_orders": 3, "k": 1}
    repair_semantics(tp, "khach sop nhat thang 5/2026 la ai")   # rulebook: "sộp" = highest order value
    assert tp["metric"] == "aov"
    C.set_rulebook("| Khách trung thành nhất | nhiều ngày có mua nhất |")
    try:
        top = {"op": "top", "entity": "customer", "metric": "days"}
        s = {"type": "string", "answer": "A"}
        assert not C.violations("thang 3/2025 ai trung thanh nhat", top, s)
        assert any("rulebook" in x for x in C.violations("khach trung thuc nhat thang 10/2025 la ai", top, s))
        assert any("rulebook" in x for x in C.violations("ai la nha cung cap dang tin cay cua cua hang",
                                                         {"op": "top_supplier"}, s))
    finally:
        C.set_rulebook("")


def test_fusion_uses_consistency():
    pol = {"consistency": True, "on_disagreement": "rules"}
    q = "8/2025 dem gium may don doanh thu tu 180.000d tro len"
    r_ir, r_a = {"op": "value", "metric": "orders", "period": M(8, 2025)}, {"type": "number", "answer": 1723}
    l_ir, l_a = {"op": "count_orders_threshold", "threshold": 180000.0, "cmp": ">="}, {"type": "number", "answer": 428}
    assert fuse(r_a, l_a, l_ir, [], pol, norm=q, ir0=r_ir) == (l_a, "disagree_llm_consistent")
    assert fuse(r_a, None, None, [], pol, norm=q, ir0=r_ir)[1] == "rules_inconsistent"
    assert fuse(r_a, l_a, l_ir, [], {"on_disagreement": "rules"}, norm=q, ir0=r_ir)[1] == "disagree_rules"  # flag off
