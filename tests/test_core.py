"""Unit + property tests for the deterministic core (no data files needed)."""
import datetime as dt
import os
import sys

import pytest
hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datamate.canon import canon_status, is_walkin, strip_phone  # noqa: E402
from datamate.library import r0, r2  # noqa: E402
from datamate.loader import find_header, is_total_row  # noqa: E402
from datamate.nlu import extract_periods, normalize  # noqa: E402
from datamate.parse import to_date, to_number, to_qty  # noqa: E402
from datamate.period import Calendar, previous, resolve  # noqa: E402
from datamate.scoring import match, pa, score  # noqa: E402
from datamate.text import norm_answer  # noqa: E402

D = dt.date


# ------------------------------------------------------------------ parsers
@pytest.mark.parametrize("s,v", [
    ("84,000", 84000), ("105.000", 105000), ("7.000đ", 7000), ("1386k", 1386000), ("3,1tr", 3100000),
    ("1tr440", 1440000), ("19tr990", 19990000), ("3tr7", 3700000), ("16,56tr", 16560000), ("4,544tr", 4544000),
    ("129 000", 129000), ("10,000.0000", 10000), ("25000k", 25000000), ("0đ", 0), ("-12,500", -12500),
    ("1.234.567", 1234567), ("2.5", 2.5), ("0,5", 0.5), (45000, 45000), ("532.000đ", 532000), ("90k", 90000),
])
def test_to_number(s, v):
    assert to_number(s) == pytest.approx(v)


@pytest.mark.parametrize("s", ["abc", "", None, "Khách lẻ"])
def test_to_number_rejects(s):
    assert to_number(s) is None


def test_to_qty():
    assert to_qty("2 cái") == (2.0, "cái")
    assert to_qty(3) == (3.0, None)
    assert to_qty("1,5 kg") == (1.5, "kg")


@pytest.mark.parametrize("v,y,d", [
    ("01/04/2025", None, D(2025, 4, 1)), ("2025-02-01 00:00:00", None, D(2025, 2, 1)), (45658, None, D(2025, 1, 1)),
    ("45658", None, D(2025, 1, 1)), ("1 thg 3 2025", None, D(2025, 3, 1)), ("1/1", 2025, D(2025, 1, 1)),
    (dt.datetime(2026, 5, 3, 7, 1), None, D(2026, 5, 3)),
])
def test_to_date(v, y, d):
    assert to_date(v, y) == d


# ------------------------------------------------------------------ loader helpers
def test_total_rows():
    assert is_total_row([None, None, None, "Tổng ngày 01/04", None, None, None, "5,606,000", None])
    assert is_total_row(["Cộng", None, None, None, None, "100", None])
    assert not is_total_row(["ORD1", "x", "y", "Tống Mai Cường", "a", "b", 1, 2, 3])


def test_header_detection_with_title_rows():
    rows = [["SỔ CHI TIẾT BÁN HÀNG", None, None], ["Từ ngày 01/10/2025", None, None], [None, None, None],
            ["Mã đơn hàng", "Ngày", "Thành tiền"], ["ORD1", "01/10/2025", "10,000"]]
    assert find_header(rows) == 3


# ------------------------------------------------------------------ statuses / customers
@pytest.mark.parametrize("raw,canon", [
    ("Đã hoàn thành", "completed"), ("xong", "completed"), ("Đã huỷ đơn", "cancelled"), ("khách huỷ", "cancelled"),
    ("hàng trả về", "returned"), ("Đổi trả", "returned"), ("đang vận chuyển", "delivering"),
    ("Không giao được", "cancelled"), ("khách trả", "returned"), ("đang gửi", "delivering"), ("completed", "completed"),
])
def test_status(raw, canon):
    assert canon_status(raw) == canon


def test_walkin_and_phone():
    assert is_walkin("Khách lẻ") and is_walkin("kl") and is_walkin(None) and is_walkin("lẻ")
    assert not is_walkin("Nguyễn Văn A")
    assert strip_phone("Đàm Mai Duy (0902712345)") == "Đàm Mai Duy"
    assert strip_phone("Tăng Hương Thu 0914430525") == "Tăng Hương Thu"


# ------------------------------------------------------------------ rounding
def test_rounding_half_up():
    assert r0(70711.5) == 70712 and r0(2.5) == 3 and r2(1.005) == 1.01 and r2(-12.445) == -12.45


# ------------------------------------------------------------------ periods (rulebook §2)
T = D(2026, 3, 18)  # a Wednesday


def test_periods_basic():
    assert resolve({"kind": "this_month"}, T) == (D(2026, 3, 1), T)
    assert resolve({"kind": "last_week"}, T) == (D(2026, 3, 9), D(2026, 3, 15))
    assert resolve({"kind": "this_week"}, T) == (D(2026, 3, 16), T)
    assert resolve({"kind": "last_n_days", "n": 7}, T) == (D(2026, 3, 12), T)
    assert resolve({"kind": "ytd"}, T) == (D(2026, 1, 1), T)
    assert resolve({"kind": "quarter", "q": 1, "y": 2026}, T) == (D(2026, 1, 1), D(2026, 3, 31))


def test_month_without_year():
    assert resolve({"kind": "month", "m": 2, "y": None}, T)[0] == D(2026, 2, 1)
    assert resolve({"kind": "month", "m": 5, "y": None}, T)[0] == D(2025, 5, 1)  # May 2026 is after today


def test_this_month_vs_previous_same_days():
    p = previous({"kind": "this_month"}, D(2026, 3, 31))
    assert (p["start"], p["end"]) == ("2026-02-01", "2026-02-28")  # Feb has no 31st -> end of Feb
    p = previous({"kind": "this_month"}, D(2026, 3, 18))
    assert (p["start"], p["end"]) == ("2026-02-01", "2026-02-18")


def test_tet_window():
    cal = Calendar(os.path.join(os.path.dirname(__file__), "..", "data", "train", "calendar.csv"))
    if not cal.lunar:
        pytest.skip("calendar not available")
    a, b = resolve({"kind": "tet", "y": 2026}, T, cal)
    assert a == D(2026, 2, 10) and b == D(2026, 2, 26)  # 23 Chạp ất tỵ .. mùng 10 Giêng bính ngọ


@given(st.dates(min_value=D(2024, 1, 8), max_value=D(2027, 12, 31)))
def test_week_property(d):
    a, b = resolve({"kind": "last_week"}, d)
    assert a.weekday() == 0 and b.weekday() == 6 and (b - a).days == 6 and b < d


# ------------------------------------------------------------------ question normalisation
def test_normalize_and_periods():
    n = normalize("cho hoir gia tri trung binh mot don thang 5/2025 laf bao nhieu")
    assert "la bao nhieu" in n and "hoi" in n
    ps = [p for p, _ in extract_periods(normalize("Doanh thu tháng 8/2026 so với tháng 8/2025 tăng bao nhiêu %"))]
    assert ps[0] == {"kind": "month", "m": 8, "y": 2026} and ps[1] == {"kind": "month", "m": 8, "y": 2025}
    assert extract_periods(normalize("tuần rồi bán được bao nhiêu"))[0][0] == {"kind": "last_week"}


# ------------------------------------------------------------------ official scorer
def test_scoring_rules():
    assert score({"type": "number", "answer": 48250000}, {"type": "number", "answer": 48250000}) == 1
    assert score({"type": "number", "answer": "48250000"}, {"type": "number", "answer": 48250000}) == -1
    assert score({"type": "percent", "answer": -12.449999}, {"type": "percent", "answer": -12.45}) == 1
    assert score({"type": "string", "answer": "STING DÂU 330ml!"}, {"type": "string", "answer": "Sting dâu 330ml"}) == 1
    assert score({"type": "string", "answer": "Sting dau 330ml"}, {"type": "string", "answer": "Sting dâu 330ml"}) == -1
    assert score({"type": "string", "answer": "sp0042"}, {"type": "string", "answer": "Sting dâu 330ml", "alias": ["SP0042"]}) == 1
    assert score({"type": "abstain"}, {"type": "number", "answer": 1}) == 0
    assert score(None, {"type": "number", "answer": 1}) == 0
    assert score({"type": "unanswerable"}, {"type": "unanswerable", "answer": None}) == 1
    assert score({"type": "number", "answer": 0}, {"type": "unanswerable", "answer": None}) == -1
    assert score({"type": "list", "answer": ["b", "a"]}, {"type": "list", "answer": ["a", "b"]}) == -1
    assert score({"type": "list", "answer": ["SP1", 3]}, {"type": "list", "answer": ["Cà phê", 3], "alias": [["SP1"], []]}) == 1
    t_ref = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["Chị Lan", 3200000], ["Anh Tú", 1500000]]}}
    t_ok = {"type": "table", "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["Anh Tú", 1500000], ["chị lan", 3200000]]}}
    assert score(t_ok, t_ref) == 1
    t_pos = {"type": "table", "answer": {"columns": ["ten", "no"], "rows": [["Anh Tú", 1500000], ["Chị Lan", 3200000]]}}
    assert score(t_pos, t_ref) == 1  # columns fall back to position
    assert score({"type": "date", "answer": "2025-09"}, {"type": "date", "answer": "2025-09"}) == 1
    assert score({"type": "boolean", "answer": 1}, {"type": "boolean", "answer": True}) == -1


def test_pa():
    refs = {"a": {"type": "number", "answer": 1}, "b": {"type": "number", "answer": 2}, "c": {"type": "number", "answer": 3}}
    preds = {"a": {"type": "number", "answer": 1}, "b": {"type": "number", "answer": 5}}
    r = pa(preds, refs)
    assert r["correct"] == 1 and r["wrong"] == 1 and r["abstain"] == 1 and r["pa"] == 0


def test_norm_answer_official():
    assert norm_answer("  Cà  phê-sữa (M) ") == "cà phê sữa m"
