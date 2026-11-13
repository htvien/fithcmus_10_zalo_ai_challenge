"""Adversarial + metamorphic tests on synthetic businesses with known ground truth.

The generator writes a messy order-line ledger (title rows, fill-down blanks, same-order duplicate
lines, subtotal rows, mixed money/date encodings, status synonyms). Metamorphic variants (column
shuffle, header synonyms, header diacritics removed, CSV vs XLSX) must give identical answers."""
import datetime as dt
import os
import random
import sys

import openpyxl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import execute  # noqa: E402
from datamate.canon import build_business  # noqa: E402
from datamate.library import Engine  # noqa: E402
from datamate.text import strip_accents  # noqa: E402

PRODUCTS = [("Cà phê sữa (M)", 29000), ("Trà đào (L)", 45000), ("Bánh mì", 20000), ("Nước suối", 10000)]
STATUS_OK = ["Đã hoàn thành", "xong", "ok", "thành công"]
STATUS_CANCEL = ["Đã huỷ", "huỷ đơn", "khách huỷ"]
STATUS_RETURN = ["trả hàng", "hàng trả về"]


def gen_orders(seed=7, n=120):
    rnd = random.Random(seed)
    orders = []
    for i in range(1, n + 1):
        d = dt.date(2025, 3, 1) + dt.timedelta(days=rnd.randrange(0, 45))
        st = rnd.choices(["ok", "cancel", "return"], [0.85, 0.1, 0.05])[0]
        cust = rnd.choice(["Khách lẻ", "Nguyễn Văn An", "Trần Thị Bình", "Lê Chi"])
        # distinct products per order: identical lines of one order would count once (RB §8)
        lines = [(p, rnd.randint(1, 3), price) for p, price in rnd.sample(PRODUCTS, rnd.randint(1, 3))]
        orders.append({"id": f"ORD{i:06d}", "date": d, "status": st, "cust": cust, "lines": lines})
    return orders


def truth(orders, a, b):
    sel = [o for o in orders if a <= o["date"] <= b]
    valid = [o for o in sel if o["status"] == "ok"]
    rev = sum(q * p for o in valid for _, q, p in o["lines"])
    canc = sum(1 for o in sel if o["status"] == "cancel")
    return {"revenue": rev, "orders": len(valid), "cancel_rate": round(100 * canc / len(sel), 2)}


def money_fmt(v, rnd):
    return rnd.choice([f"{v:,}", f"{v:,}".replace(",", ".") + "đ", f"{v // 1000}k" if v % 1000 == 0 else str(v), v])


def date_fmt(d, rnd):
    serial = (d - dt.date(1899, 12, 30)).days
    return rnd.choice([d.strftime("%d/%m/%Y"), serial, f"{d.day} thg {d.month} {d.year}", dt.datetime(d.year, d.month, d.day)])


HEADERS = {"id": "Mã đơn hàng", "date": "Ngày đặt hàng", "status": "Trạng thái đơn hàng", "cust": "Tên khách hàng",
           "prod": "Tên sản phẩm", "qty": "Số lượng", "price": "Đơn giá", "amount": "Thành tiền"}
SYNONYMS = {"id": "Số phiếu", "date": "Ngày bán", "status": "Tình trạng", "cust": "Khách hàng", "prod": "Hàng hóa",
            "qty": "SL bán", "price": "Giá bán", "amount": "Tiền bán"}


def write_business(tmp, orders, headers=HEADERS, order=None, fmt="xlsx", seed=3, strip=False):
    rnd = random.Random(seed)
    cols = order or list(headers)
    hdr = [strip_accents(headers[c]) if strip else headers[c] for c in cols]
    rows = [["SỔ CHI TIẾT BÁN HÀNG"] + [None] * (len(cols) - 1), ["Kỳ báo cáo: toàn bộ"] + [None] * (len(cols) - 1),
            [None] * len(cols), hdr]
    cur_day = None
    for o in orders:
        if cur_day and o["date"] != cur_day and rnd.random() < 0.3:
            rows.append([None] * (len(cols) - 1) + [f"Tổng ngày {cur_day:%d/%m}"])  # subtotal row
        cur_day = o["date"]
        st = {"ok": rnd.choice(STATUS_OK), "cancel": rnd.choice(STATUS_CANCEL), "return": rnd.choice(STATUS_RETURN)}[o["status"]]
        for j, (p, q, price) in enumerate(o["lines"]):
            first = j == 0
            vals = {"id": o["id"], "date": date_fmt(o["date"], rnd) if first else None, "status": st if first else None,
                    "cust": o["cust"] if first else None, "prod": p, "qty": q, "price": money_fmt(price, rnd),
                    "amount": money_fmt(q * price, rnd)}
            rows.append([vals[c] for c in cols])
            if rnd.random() < 0.05:  # export bug: identical line of the same order
                rows.append([vals[c] for c in cols])
    os.makedirs(tmp, exist_ok=True)
    if fmt == "xlsx":
        wb = openpyxl.Workbook()
        ws = wb.active
        for r in rows:
            ws.append(r)
        wb.save(os.path.join(tmp, "SoBanHang.xlsx"))
    else:
        import csv
        with open(os.path.join(tmp, "ban_hang.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for r in rows[3:]:
                w.writerow(["" if v is None else (v.strftime("%d/%m/%Y") if isinstance(v, dt.datetime) else v) for v in r])
    with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Sổ bán hàng\nDữ liệu có đến hết 14/04/2025.\n")


def answers(biz_dir):
    B = build_business(biz_dir, "syn")
    E = Engine(B, dt.date(2025, 4, 14))
    p = {"kind": "month", "y": 2025, "m": 3}
    return {"revenue": execute.run({"op": "value", "metric": "revenue", "period": p}, E)["answer"],
            "orders": execute.run({"op": "value", "metric": "orders", "period": p}, E)["answer"],
            "cancel_rate": execute.run({"op": "value", "metric": "cancel_rate", "period": p}, E)["answer"]}


ORD = gen_orders()
TRUTH = truth(ORD, dt.date(2025, 3, 1), dt.date(2025, 3, 31))


def test_messy_ledger_matches_truth(tmp_path):
    write_business(str(tmp_path / "a"), ORD)
    assert answers(str(tmp_path / "a")) == TRUTH


@pytest.mark.parametrize("variant", ["shuffle", "synonyms", "strip_accents", "csv"])
def test_metamorphic(tmp_path, variant):
    d = str(tmp_path / variant)
    if variant == "shuffle":
        cols = list(HEADERS)
        random.Random(1).shuffle(cols)
        write_business(d, ORD, order=cols)
    elif variant == "synonyms":
        write_business(d, ORD, headers=SYNONYMS)
    elif variant == "strip_accents":
        write_business(d, ORD, strip=True)
    else:
        write_business(d, ORD, fmt="csv")
    assert answers(d) == TRUTH
