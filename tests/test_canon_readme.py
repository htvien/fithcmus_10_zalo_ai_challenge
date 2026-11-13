"""README-documented ledger conventions (src/datamate/canon_readme.py), on synthetic data."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import canon_readme as R  # noqa: E402


class T:  # minimal RawTable stand-in
    def __init__(self, df, name="x"):
        self.df, self.name = df, name


def test_order_numbering_filled_down_or_repeated():
    filled = pd.Series([v for i in range(30) for v in (i + 1, None)])  # order number on its first line only
    repeated = pd.Series(sorted([i // 2 for i in range(60)]))
    line_no = pd.Series([1, 2, 3, 1, 2, 1] * 10)          # restarts in every order
    unique = pd.Series(range(60))
    assert R.order_like_line_no(filled, "", "STT")
    assert R.order_like_line_no(repeated, "", "STT")
    assert not R.order_like_line_no(line_no, "", "STT")
    assert not R.order_like_line_no(unique, "", "STT")


def test_order_numbering_from_readme():
    assert R.order_like_line_no(pd.Series([1, 2]), "- **STT**: số thứ tự đơn (hoá đơn) trong sổ", "STT")
    assert R.order_like_line_no(pd.Series([1, 2]), "- **Đơn**: các dòng cùng **STT** là một đơn; ...", "STT")
    assert not R.order_like_line_no(pd.Series([1, 2]), "- **STT**: số thứ tự dòng trong đơn", "STT")


def test_split_combined_items_reconciles():
    L = pd.DataFrame({
        "order_id": ["A", "B", "C", "D"],
        "prod_name": ["Trà đào (M) + 2 Thạch cà phê (14.000đ)", "Topping Thạch cà phê", "Sinh tố bơ (M) + Trân châu (7.000đ)",
                      "Sữa Abbott Grow 3+ 900g"],
        "qty": [1.0, 1.0, 2.0, 1.0], "unit_price": [39000.0, 7000.0, 45000.0, 500000.0],
        "line_amount": [53000.0, 7000.0, 97000.0, 500000.0], "unit": ["ly", "phần", "ly", "lon"]})
    out = R.split_combined_items(L)
    a = out[out.order_id == "A"].set_index("prod_name")
    assert a.loc["Trà đào (M)", "line_amount"] == 39000.0
    assert a.loc["Topping Thạch cà phê", "qty"] == 2.0 and a.loc["Topping Thạch cà phê", "line_amount"] == 14000.0
    c = out[out.order_id == "C"].set_index("prod_name")
    assert c.loc["Sinh tố bơ (M)", "line_amount"] == 90000.0 and c.loc["Trân châu", "qty"] == 1.0
    assert "Sữa Abbott Grow 3+ 900g" in set(out.prod_name)
    assert out.line_amount.sum() == L.line_amount.sum()


def test_split_skips_when_amounts_do_not_reconcile():
    L = pd.DataFrame({"order_id": ["A"] * 5, "prod_name": ["Combo A + B (5.000đ)"] * 5, "qty": [1.0] * 5,
                      "unit_price": [10000.0] * 5, "line_amount": [99999.0] * 5})
    assert R.split_combined_items(L).equals(L)


def test_extract_non_goods_readme_and_default():
    readme = "- **Tên hàng**: tên hàng; dòng không phải hàng ghi Voucher, Dùng <n> điểm hoặc Phí ship"
    L = pd.DataFrame({"order_id": ["A", "A", "A", "A", "B"],
                      "prod_name": ["Sữa X", "Voucher", "Dùng 50 điểm", "Phí ship", "Phí ship"],
                      "qty": [1.0, None, None, None, None], "line_amount": [100.0, -10.0, -5.0, 20.0, 15.0]})
    out, adj = R.extract_non_goods(L, readme)
    assert list(out.prod_name) == ["Sữa X"]
    kinds = sorted(r["kind"] for r in adj)
    assert kinds == ["points", "shipping", "shipping", "voucher"]
    O = pd.DataFrame({"order_id": ["A", "B"]})
    R.attach_adjustments(O, adj)
    assert list(O.order_disc) == [15.0, 0.0] and list(O.shipping) == [20.0, 15.0]


def test_default_non_goods_needs_blank_quantity():
    L = pd.DataFrame({"order_id": ["A"], "prod_name": ["Phí ship"], "qty": [2.0], "line_amount": [30000.0]})
    out, adj = R.extract_non_goods(L, "")
    assert len(out) == 1 and adj == []


def test_aliases_resolve_and_type():
    sheet = T(pd.DataFrame({"Ghi tắt": ["CL 9D", "IP15 128 xanh"], "Tên hàng": ["Kính cường lực 9D", "iPhone 15 128GB Xanh"],
                            "Loại": ["phụ kiện", "máy mới"]}))
    L = pd.DataFrame({"prod_name": ["CL 9D", "cl 9d", "Kính cường lực 9D", "IP15 128 xanh"]})
    out = R.apply_aliases(L, [sheet])
    assert list(out.prod_name) == ["Kính cường lực 9D"] * 3 + ["iPhone 15 128GB Xanh"]
    assert list(out.category) == ["phụ kiện"] * 3 + ["máy mới"]


def test_prose_factors():
    readme = "- **Hàng theo bó**: Ống PVC D32 cây 4m, Ống PVC D50 cây 4m bán theo bó, 1 bó = 10 cây; khách lấy nguyên bó thì sổ ghi số bó."
    pn = {"ong pvc d32 cay 4m": "P32", "ong pvc d50 cay 4m": "P50", "keo dan ong pvc": "K"}
    got = sorted(R.prose_factors(readme, pn))
    assert got == [("P32", "bó", 10.0, "cây"), ("P50", "bó", 10.0, "cây")]
