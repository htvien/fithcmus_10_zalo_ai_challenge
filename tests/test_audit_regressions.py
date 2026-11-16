"""Semantic regressions found by replaying saved runs; synthetic data only."""
import datetime as dt
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate.consistency import violations
from datamate.planner_rules import count_threshold, plan, Ctx
from datamate.schema import ORDER, assign
from datamate.canon import concept_recorded, classify, Business
from datamate.loader import RawTable
from datamate.library_ext import purchase_quantity
from datamate.library import NotSupported

N = {"type": "number", "answer": 7}


@pytest.mark.parametrize("q,ir", [
    ("tinh lai gop thang 9/2025", {"op": "value", "metric": "gross_profit"}),
    ("bao nhieu don co it nhat mot mat hang nhom banh", {"op": "value", "metric": "orders", "filters": {"category": "bánh"}}),
    ("don co ngay phai tra sau hom nay han dung hom nay khong tinh", {"op": "debt_due", "mode": "after"}),
    ("trung binh moi thu tu sua may luot xe", {"op": "value", "metric": "avg_per_weekday:orders:2"}),
    ("tien hang cac phieu tho an lam cong lai bao nhieu", {"op": "value", "metric": "revenue", "filters": {"staff": ["An"]}}),
    ("tong so lon nuoc cam ban la bao nhieu", {"op": "value", "metric": "qty", "filters": {"products": ["P1"]}}),
])
def test_no_spurious_facet(q, ir):
    assert violations(q, ir, N) == []


def test_real_constraints_still_checked():
    assert "threshold" in violations("don doanh thu it nhat 200000 dong", {"op": "value", "metric": "orders"}, N)
    assert "expiry window not in plan" in violations("lo co han dung trong 60 ngay toi", {"op": "stock"}, N)
    assert "instalments" in violations("tien gop thang nay bao nhieu", {"op": "value", "metric": "revenue"}, N)
    assert "repair job not in plan" in violations("bao nhieu phieu sua xe co thay nhot", {"op": "value", "metric": "orders"}, N)


@pytest.mark.parametrize("q,expected", [
    ("mua o 18 don khac nhau tro len", (">=", 18)),
    ("co mat trong it nhat 21 bill", (">=", 21)),
    ("co mat trong tren 21 hoa don", (">", 21)),
])
def test_product_order_threshold(q, expected):
    assert count_threshold(q) == expected


def test_total_and_paid_columns_are_distinct():
    mapped = assign(["Thanh toán", "Phải thu", "Dư nợ"], [ORDER])
    assert mapped["total"] == "Phải thu"
    assert mapped["paid"] == "Thanh toán"
    assert mapped["debt"] == "Dư nợ"


def test_empty_template_column_is_not_evidence():
    tab = RawTable("customers", "customers.csv", "", pd.DataFrame({"NamNu": [None, " "]}))
    biz = SimpleNamespace(readme="", extra={"customers": [tab]})
    assert not concept_recorded(biz, "gender")
    tab.df.loc[0, "NamNu"] = "Nữ"
    biz.extra.pop("raw_text")
    assert concept_recorded(biz, "gender")


def test_conversion_price_is_not_prescription_flag():
    tab = RawTable("units", "units.csv", "", pd.DataFrame({
        "Đơn vị": ["hộp", "vỉ"], "Bằng": [30, 10],
        "Giá bán theo đơn vị quy đổi": [90000, 30000], "Mã sp": ["SP0001", "SP0001"],
    }))
    assert classify(tab)[0] == "conversions"


def test_purchase_quantity_filters_and_conversion():
    d = dt.date
    purchases = pd.DataFrame({
        "date": [d(2025, 4, 3), d(2025, 4, 9), d(2025, 4, 11), d(2025, 3, 30)],
        "cancelled": [False, False, True, False],
        "prod_key": ["P1", "P2", "P1", "P1"], "qty_base": [60, 100, 30, 120],
    })
    engine = SimpleNamespace(B=SimpleNamespace(extra={
        "pur_lines": purchases, "factors": {("P1", "box"): 30}, "base_unit": {"P1": "piece"},
    }), trace=[])
    assert purchase_quantity(engine, d(2025, 4, 1), d(2025, 4, 30), ["P1"], "piece") == 60
    assert purchase_quantity(engine, d(2025, 4, 1), d(2025, 4, 30), ["P1"], "box") == 2
    with pytest.raises(NotSupported):
        purchase_quantity(engine, d(2025, 4, 1), d(2025, 4, 30), ["P1"], "unknown")


def test_habitual_peak_hour_uses_history_not_an_invented_day():
    biz = Business("synthetic", "")
    ir, _ = plan("Tiệm thường đông khách nhất dào mấy giờ?", Ctx(biz, dt.date(2026, 5, 10), None))
    assert ir is not None
    assert ir["op"] == "argtime" and ir["grain"] == "hour"
    assert ir["period"] == {"kind": "until"}


def test_interrupted_cache_is_rebuilt_atomically(tmp_path, monkeypatch):
    from datamate import run
    monkeypatch.setattr(run, "code_hash", lambda: "test")
    calls = []
    def build(path, biz):
        calls.append(biz)
        return {"business": biz}
    monkeypatch.setattr(run, "build_business", build)
    (tmp_path / "synthetic_test.pkl").write_bytes(b"")
    assert run.load_biz("unused", "synthetic", str(tmp_path)) == {"business": "synthetic"}
    assert run.load_biz("unused", "synthetic", str(tmp_path)) == {"business": "synthetic"}
    assert calls == ["synthetic"]
    assert not list(tmp_path.glob("*.tmp"))


def test_month_list_shares_trailing_year():
    from datamate.nlu import normalize, extract_periods
    def ms(q):
        return [(p["m"], p.get("y")) for p, _ in extract_periods(normalize(q)) if p["kind"] == "month"]
    assert ms("Dthu tháng 3, tháng 4, tháng 5 năm 2025 lần lượt bnhiu?") == [(3, 2025), (4, 2025), (5, 2025)]
    assert ms("Dthu tháng 5, 6, 7/2025 lần lượt bnhiu?") == [(5, 2025), (6, 2025), (7, 2025)]
    assert ms("doanh thu tháng 10, 11, 12 năm 2025") == [(10, 2025), (11, 2025), (12, 2025)]
    assert ms("tháng 3 so với tháng 2/2025") == [(3, None), (2, 2025)]
