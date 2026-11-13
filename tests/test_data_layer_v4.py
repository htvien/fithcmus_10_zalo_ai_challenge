"""Data-layer additions after EXP-KAGGLE-06 (ID-20): debt in order notes, service-slip ledgers, lots / expiry,
price-change day, normaliser "hồng", product name synonyms."""
import datetime as dt
import os
import sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import lots, schema  # noqa: E402
from datamate.canon_readme import debt_from_note, note_debt, staff_resolver  # noqa: E402
from datamate.library_ext import price_change_date, stated_new_price  # noqa: E402
from datamate.nlu import normalize  # noqa: E402


def test_note_debt():
    assert note_debt("khách đưa trước 87k, còn thiếu 73 nghìn", 160000.0) == 73000.0
    assert note_debt("đưa trước 236k, còn lại ghi sổ", 500000.0) == 264000.0
    assert note_debt("nợ 79k, khách ck đủ rồi", 79000.0) == 0.0
    assert note_debt("nợ cả đơn", 120000.0) == 120000.0
    assert note_debt("ghi sổ 39.668đ", 50000.0) == 39668.0


def test_debt_from_note_needs_readme():
    O = pd.DataFrame({"order_id": ["A", "B"], "note": ["còn thiếu 50k", None], "pay_method": ["debt", "cash"],
                      "total": [80000.0, 10000.0]})
    debt_from_note(O, "- **Tồn kho**: ...")
    assert "debt" not in O
    debt_from_note(O, "- **Note**: ghi chú của đơn: đơn ghi nợ thì ghi khách đã đưa / còn thiếu bao nhiêu")
    assert list(O["debt"]) == [50000.0, 0.0]


def test_staff_nicknames():
    res = staff_resolver(["Hà Loan Đạt", "Lương Chi Đức", "Đoàn Bảo Phúc"])
    assert res("a Đức") == res("A.Đức") == res("Đức") == "Lương Chi Đức"
    assert res("anh Phúc") == "Đoàn Bảo Phúc"
    assert res("Nam") == "Nam"


def test_normalise_hong():
    assert normalize("Dthu có tăng liên tục hông?").endswith("khong")
    assert "hue hong" in normalize("thợ Phúc lãnh bao nhiêu tiền huê hồng?")
    assert "giang hong" in normalize("khách Tô Giang Hồng mua bao nhiêu")
    assert "khong ke don" in normalize("dthu hàng hông kê đơn là bao nhiêu")


def test_product_name_synonym():
    m = schema.assign(["MaHangHoa", "TenGoi", "DonViCoSo"], [schema.PRODUCT])
    assert m["prod_name"] == "TenGoi"


def test_price_change_day():
    assert stated_new_price("acemuc kids 200mg hop 30 goi tang gia len 3.200d: so 7 ngay") == 3200.0
    B = SimpleNamespace(extra={"price_history": pd.DataFrame({"prod_key": ["P", "P", "P"], "new": [3000.0, 3200.0, 3100.0],
                                                              "date": [dt.date(2025, 1, 1), dt.date(2025, 3, 5), dt.date(2025, 6, 1)]}),
                               "factors": {}})
    assert price_change_date(B, {"P"}, 3200.0) == dt.date(2025, 3, 5)


def _lot_biz():
    T = SimpleNamespace
    lot_rows = T(name="lo", df=pd.DataFrame({"MaHoaDon": ["O1", "O2", "O3"], "MaLo": ["L1", "L1", "L2"],
                                             "SLQuyDoi": [10, 5, 4], "SLTraQuyDoi": [0, 2, 0]}))
    pur = pd.DataFrame({"lot": ["L1", "L2"], "expiry": [dt.date(2026, 3, 1), dt.date(2027, 1, 1)], "prod_key": ["P", "P"],
                        "qty_base": [100.0, 50.0], "amount": [200000.0, 150000.0], "pur_id": ["N1", "N2"]})
    O = pd.DataFrame({"order_id": ["O1", "O2", "O3"], "status": ["completed"] * 3,
                      "date": [dt.date(2026, 1, 5), dt.date(2026, 1, 20), dt.date(2026, 2, 1)]})
    return SimpleNamespace(extra={"pur_lines": pur, "order_lots": [lot_rows]}, orders=O)


def test_lot_remainders_and_cost():
    B = _lot_biz()
    R = lots.remaining(B, dt.date(2026, 1, 31)).set_index("lot")
    assert R.loc["L1", "left"] == 100 - 10 - 5 + 2 and R.loc["L2", "left"] == 50
    assert R.loc["L1", "unit_cost"] == 2000.0 and R.loc["L2", "unit_cost"] == 3000.0
