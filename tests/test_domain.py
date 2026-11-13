"""Industry ledgers (src/datamate/domain.py, ID-21): instalment schedule, model lines and brands, repair jobs and
line abbreviations, m/yy periods, the fusion tie rule and the new consistency facets."""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import consistency as C  # noqa: E402
from datamate import domain as D  # noqa: E402
from datamate.nlu import extract_periods, normalize  # noqa: E402
from datamate.planner_llm import repair_semantics  # noqa: E402
from datamate.run import fuse  # noqa: E402


def test_order_reference():
    assert D._oid("STT 30") == D._oid("30.0") == D._oid(30) == "30"
    assert D._oid(None) is None


def test_instalment_schedule():
    c = {"date": dt.date(2025, 7, 3), "n": 3, "monthly": 900000.0, "owed": 2700000.0, "due_day": 31}
    sch = D.schedule(c)
    assert [d for d, _ in sch] == [dt.date(2025, 8, 31), dt.date(2025, 9, 30), dt.date(2025, 10, 31)]
    assert sum(a for _, a in sch) == 2700000.0
    c = {"date": dt.date(2025, 7, 3), "n": 3, "monthly": 1000000.0, "owed": 2900000.0, "due_day": 5}
    assert [a for _, a in D.schedule(c)] == [1000000.0, 1000000.0, 900000.0]


def test_model_line_and_brand():
    assert D.model_line("iPhone 13 Pro Max 128GB cũ 99%") == "iPhone 13 Pro Max"
    assert D.model_line("Nokia 105 4G") == "Nokia 105 4G"
    assert D.brand("iPhone 16 128GB Đen") == "Apple" and D.brand("Samsung Galaxy A56") == "Samsung"
    assert D.is_machine("máy cũ") and D.is_machine("máy mới") and not D.is_machine("phụ kiện")


def test_repair_jobs():
    assert D.job_classes("thay nhớt Shell, vá xe") == {"nhot may", "va ruot"}
    assert "nhot lap" in D.job_classes("nhớt hộp số + bugi")
    assert "sua dien" not in D.job_classes("thay bóng đèn")
    assert D.asked_jobs(normalize("Tháng 9/2025 tiệm thay dầu láp cho bao nhiêu lượt xe?")) == {"nhot lap"}
    assert D.asked_jobs(normalize("Tháng 8/2025 thợ Hà Loan Đạt mần được bao nhiêu lượt xe?")) == set()  # "tháng" is no job


def test_line_abbreviations():
    g = D.line_groups(["air blade", "ab", "airblade", "exciter", "ex", "wave alpha", "alpha", "vision", "lead"])
    assert g[D._line_key("ab")] == g[D._line_key("airblade")] == g[D._line_key("air blade")]
    assert g[D._line_key("ex")] == g[D._line_key("exciter")]
    assert g[D._line_key("alpha")] == g[D._line_key("wave alpha")]
    assert g[D._line_key("vision")] != g[D._line_key("lead")]


def test_month_two_digit_year():
    assert [p for p, _ in extract_periods(normalize("Máy cũ 8/25 bán đc mấy chiếc?"))] == [{"kind": "month", "m": 8, "y": 2025}]
    assert [p for p, _ in extract_periods(normalize("ngày 25/7/2025"))] == [{"kind": "day", "date": "2025-07-25"}]
    tp = {"op": "share", "metric": "revenue", "period": {"kind": "range", "start": "2025-07-25", "end": "2025-07-25"}}
    repair_semantics(tp, normalize("Đơn chuyển khoản 7/25: dthu chiếm bnhiu % tổng dthu 7/25?"))
    assert tp["period"] == {"kind": "range", "start": "2025-07-01", "end": "2025-07-31"}   # the whole month


def test_normaliser_slang():
    assert "10 cu" in normalize("bán được từ 10 củ trở lên")
    assert "co nhieu" in normalize("dòng máy nào kó nhìu lượt bảo hành")
    assert normalize("Ko biết").startswith("khong")


def test_net_profit_and_tet_repairs():
    tp = {"op": "value", "metric": "gross_profit", "period": {"kind": "month", "m": 1, "y": 2026}}
    repair_semantics(tp, normalize("1-2026 trừ chi phí xong quán lời thật được bao nhiêu?"))
    assert tp["metric"] == "net_profit"
    tp = {"op": "compare", "metric": "revenue", "period": {"kind": "tet", "y": 2026},
          "base": {"kind": "range", "start": "2026-02-03", "end": "2026-02-16"}, "how": "pct"}
    repair_semantics(tp, normalize("Dịp Tết 2026 so với 17 ngày trước Tết, dthu cao hay thấp hơn mấy %?"))
    assert tp["base"] == {"kind": "before_tet", "y": 2026}


def test_domain_facets():
    n = normalize("Tổng tiền thu máy cũ của khách 02/2026?")
    assert "trade-in / customer pays" in C.violations(n, {"op": "value", "metric": "revenue"}, {"type": "number", "answer": 1})
    assert not C.violations(n, {"op": "tradein", "mode": "total"}, {"type": "number", "answer": 1})
    n = normalize("trog tháng 6 wán mik lãi gộp đc bnhiu")   # "lãi gộp được" is not an instalment
    assert not C.violations(n, {"op": "value", "metric": "gross_profit"}, {"type": "number", "answer": 1})
    n = normalize("alo th3/2025 wan mik huy bnhiu don")
    assert "percent not asked" in C.violations(n, {"op": "value", "metric": "cancel_rate"}, {"type": "percent", "answer": 1.8})


def test_fusion_both_inconsistent_abstains():
    pol = {"consistency": True, "on_disagreement": "rules"}
    n = normalize("Tổng tiền thu máy cũ của khách 02/2026?")
    r_ir, r_a = {"op": "argtime", "grain": "weekday", "metric": "revenue"}, {"type": "string", "answer": "Thứ Bảy"}
    l_ir, l_a = {"op": "value", "metric": "revenue", "filters": {"category": "máy cũ"}}, {"type": "number", "answer": 334900000}
    assert fuse(r_a, l_a, l_ir, [], pol, norm=n, ir0=r_ir)[1] == "disagree_both_inconsistent"


def test_llm_month_and_rank_repairs():
    tp = {"op": "trend", "metric": "revenue", "direction": "down",
          "periods": [{"kind": "month", "m": 12, "y": 2025}, {"kind": "month", "m": 2, "y": 2026}, {"kind": "last_month"}]}
    repair_semantics(tp, normalize("Doanh thu tu 12/25 den 2/26 co thang sau luon cao hon thang truoc khong?"))
    assert [(p["m"], p["y"]) for p in tp["periods"]] == [(12, 2025), (1, 2026), (2, 2026)] and tp["direction"] == "up"
    tp = {"op": "trend", "metric": "revenue", "direction": "up",
          "periods": [{"kind": "month", "m": 6, "y": 2025}, {"kind": "month", "m": 7, "y": 2025}, {"kind": "month", "m": 8, "y": 2025}]}
    repair_semantics(tp, normalize("Dthu T7/2025 cao hơn T6/2025, rồi T8/2025 lại cao hơn T7/2025, đúng vậy không?"))
    assert [p["m"] for p in tp["periods"]] == [6, 7, 8]
    tp = {"op": "count_days", "metric": "qty", "cmp": ">=", "threshold": 10.0}
    repair_semantics(tp, normalize("Tháng 8/2025 có mấy bữa tiệm bán được từ 10 củ trở lên?"))
    assert tp["threshold"] == 10000000.0 and tp["metric"] == "revenue"
    tp = {"op": "top", "metric": "gross_profit", "entity": "product", "k": 1, "values": True}
    repair_semantics(tp, normalize("2/2026 hàng mô lãi gộp nhiều nhất rứa?"))
    assert tp["single"] and not tp["values"]


def test_category_and_reason_facets():
    n = normalize("Tháng 9/2025 có bao nhiêu đơn mua hàng nhóm điện?")
    assert "category named but not filtered" in C.violations(n, {"op": "value", "metric": "orders", "filters": {}}, {"type": "number", "answer": 830})
    n = normalize("Th3/2025 có mấy đơn bị huỷ vì giao trễ z?")
    assert any("reason" in x for x in C.violations(n, {"op": "value", "metric": "cancel_orders"}, {"type": "number", "answer": 19}))
    n = normalize("Khach nu 5-2025 dong gop may phan tram tong doanh thu?")
    assert "gender" in C.violations(n, {"op": "share", "filters": {"cust_group": "nu"}}, {"type": "percent", "answer": 0.0})


def test_vote_third_plan():
    from datamate.run import vote
    pol = {"verify": "switch"}
    r, l = {"type": "number", "answer": 10}, {"type": "number", "answer": 20}
    assert vote(r, "disagree_rules", r, l, l, pol) == (l, "vote_switch_llm")
    assert vote(r, "disagree_rules", r, l, r, pol) == (r, "disagree_rules+confirmed")
    assert vote(l, "llm_only", None, l, {"type": "number", "answer": 30}, {"verify": "strict"})[0] == {"type": "abstain"}
    assert vote(r, "agree", r, r, l, pol) == (r, "agree")
    assert vote(r, "disagree_rules", r, l, l, {"verify": "off"}) == (r, "disagree_rules")


def test_rewrite_vote():
    from datamate.rewrite import parse, rw_vote
    pol = {"rewrite": "confirm"}
    a, b = {"type": "number", "answer": 5}, {"type": "number", "answer": 7}
    ab = {"type": "abstain"}
    assert parse('{"cau_hoi": "Tháng 3/2026 quán có bao nhiêu đơn?"}') == "Tháng 3/2026 quán có bao nhiêu đơn?"
    assert parse("not json") is None
    assert rw_vote(ab, "llm_inconsistent", a, {"op": "value"}, a, None, None, pol) == (a, "rw_confirmed")
    assert rw_vote(ab, "none", a, {"op": "value"}, None, None, None, pol) == (ab, "none")
    assert rw_vote(ab, "none", a, {"op": "value"}, None, None, None, {"rewrite": "fill"}) == (a, "rw_only")
    assert rw_vote(b, "llm_only", a, {"op": "value"}, b, a, None, pol) == (a, "rw_switch")
    assert rw_vote(b, "llm_only", a, {"op": "value"}, b, None, None, {"rewrite": "confirm", "rewrite_conflict": "abstain"})[0] == ab
    assert rw_vote(a, "llm_only", a, {"op": "value"}, a, None, None, pol) == (a, "llm_only+rw")
    assert rw_vote(a, "llm_only", b, {"op": "value"}, a, None, None, {"rewrite": "off"}) == (a, "llm_only")


def test_dialect_normaliser_v25():
    assert "quan" in normalize("alo th3/2025 wan mik huy bnhiu don") or "cua hang" in normalize("alo th3/2025 wan mik huy bnhiu don")
    assert "nhieu don nhat" in normalize("ai là khách mua nhiềuđơn nhất")
    assert "nhap hang" in normalize("tiệm cất hàng hết bao nhiêu tiền")
    assert "gan het han nhat" in normalize("lô cận date nhứt")
    assert "binh quan" in normalize("Dthu bq mỗi đơn")
    assert normalize("bán được bao nhiêu tiềng?").endswith("tien")
    assert "trong quy 1" in normalize("Chong quý 1/2025 tiệm bán được bao nhiêu đơn?")


def test_fusion_accepts_data_unanswerable_only():
    pol = {"consistency": False}
    u = {"type": "unanswerable", "reason": "Dữ liệu không ghi địa chỉ khách"}
    assert fuse(None, u, {"op": "value", "metric": "revenue"}, [], pol)[1] == "llm_data_unanswerable"
    assert fuse(None, u, {"op": "unanswerable", "reason": "x"}, [], pol)[1] == "llm_unanswerable_rejected"
    p = {"type": "unanswerable", "reason": "Kỳ hỏi nằm ngoài khoảng ngày có dữ liệu của cửa hàng"}
    assert fuse(None, p, {"op": "value", "metric": "revenue"}, [], pol)[1] == "llm_unanswerable_rejected"


def test_size_and_address_rules():
    n = normalize("Th này sốp bán ra bnhiu lon sữa bột số 4 z, gộp hết mọi hãng?")
    assert C.violations(n, {"op": "value", "metric": "qty", "filters": {"category": "sữa bột"}}, {"type": "number", "answer": 1})
    assert not C.violations(n, {"op": "catalog", "mode": "value", "metric": "qty", "filters": {"size": "4", "category": "sữa bột"}},
                            {"type": "number", "answer": 1})
    from datamate.nlu import extract_periods
    ps = [p for p, _ in extract_periods(normalize("dthu tết năm nay so vs tết năm trc thay đổi mấy %"))]
    assert ps == [{"kind": "tet", "rel": 0}, {"kind": "tet", "rel": -1}]
    assert "mui hong ban" in normalize("nhóm mắt mũi họng bán được bao nhiêu tiền")


def test_metamorphic_month_forms_and_gross_profit():
    # ID-28: "th5 năm 2026" is a month; "lãi gộp tháng 6" is gross profit, never an instalment
    from datamate.nlu import extract_periods
    assert [p for p, _ in extract_periods(normalize("Dthu trong th5 năm 2026 là bnhiu?"))] == [{"kind": "month", "m": 5, "y": 2026}]
    n = normalize("Lai gop th6/2025 duoc bao nhieu z?")
    assert not C.violations(n, {"op": "value", "metric": "gross_profit", "period": {"kind": "month", "m": 6, "y": 2025}},
                            {"type": "number", "answer": 1})
    assert "xuc xich vissan" in normalize("bans Xúc xichs Vissan 5 caay")
    assert "pro max" in normalize("iPhone 16 Pro Max bán mấy chiếc")
    assert "binh minh" in normalize("ống pvc Bình Minh D50")
