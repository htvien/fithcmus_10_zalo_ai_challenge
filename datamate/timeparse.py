"""Phân giải biểu thức thời gian tiếng Việt theo ĐÚNG rulebook §2.

Nguyên tắc thiết kế: LLM KHÔNG tự tính ngày. LLM chỉ chọn/ghép các `TimeSpec` (dict JSON),
còn việc đổi sang khoảng ngày cụ thể do hàm `resolve()` ở đây làm — tất định, có unit-test.

TimeSpec (dict) — các `kind` hỗ trợ:
  day            {"date": "YYYY-MM-DD"} | {"rel": "today|yesterday|day_before_yesterday"}
  day_month      {"day": D, "month": M, "year": Y|null}
  month          {"month": M, "year": Y|null}
  this_month     {}                       # 01 .. hết hôm nay
  last_month     {}                       # cả tháng liền trước
  this_week      {}                       # Thứ Hai tuần này .. hết hôm nay
  last_week      {}                       # cả tuần liền trước (Thứ Hai..CN)
  last_n_days    {"n": N}                 # N ngày liền nhau, kể cả hôm nay
  quarter        {"q": Q, "year": Y|null}
  ytd            {}                       # 01/01 năm nay .. hết hôm nay
  year           {"year": Y|null, "rel": "this|last"}
  month_range    {"from": {"month","year"}, "to": {"month","year"}}
  months_ending  {"n": N, "end": {"month","year"}}
  range          {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}
  tet            {"year": Y|null, "rel": "this|last"}          # 23 Chạp (Y-1) .. mùng 10 Giêng (Y)
  before_tet     {"year": Y|null, "n_days": N}                 # N ngày NGAY TRƯỚC 23 Chạp
  asof           {"date": ..}|{"rel": ..}                      # "tình trạng đến hết ngày X"
Marker (không phải khoảng): {"kind": "same_period_last_year"}, {"kind": "compare_prev"}.
"""
from __future__ import annotations

import calendar as _cal
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .text import normalize_question

BEGINNING = date(1900, 1, 1)


# --------------------------------------------------------------------------- Period
@dataclass(frozen=True)
class Period:
    start: date
    end: date  # bao gồm
    kind: str = "range"
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def contains(self, d: date) -> bool:
        return self.start <= d <= self.end

    def __repr__(self) -> str:
        return f"Period({self.kind}: {self.start}..{self.end}, {self.days}d)"

    def __str__(self) -> str:
        return f"{self.start}..{self.end}"


def _eom(y: int, m: int) -> date:
    return date(y, m, _cal.monthrange(y, m)[1])


def _add_months(y: int, m: int, k: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def _parse_date(x) -> date:
    if isinstance(x, date):
        return x
    return pd.Timestamp(x).date()


# --------------------------------------------------------------------------- Calendar (Tết)
class Calendar:
    """Bọc calendar.csv: date, weekday(Mon=1..Sun=7), lunar_day, lunar_month, lunar_year, lunar_leap, holiday."""

    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        self.df = df
        self._idx = df.set_index("date")

    @classmethod
    def from_csv(cls, path: str | Path) -> "Calendar":
        return cls(pd.read_csv(path))

    def _find(self, lunar_year: int, lunar_month: int, lunar_day: int) -> date:
        d = self.df
        r = d[(d.lunar_year == lunar_year) & (d.lunar_month == lunar_month) & (d.lunar_day == lunar_day)
              & (~d.lunar_leap.astype(bool))]
        if r.empty:
            raise KeyError(f"Không có ngày âm {lunar_day}/{lunar_month}/{lunar_year} trong calendar.csv")
        return r.iloc[0]["date"]

    def tet_window(self, year: int) -> Period:
        """Tết năm Y: 23 tháng Chạp (năm âm Y-1) .. hết mùng 10 tháng Giêng (năm âm Y)."""
        return Period(self._find(year - 1, 12, 23), self._find(year, 1, 10), "tet", {"year": year})

    def before_tet(self, year: int, n_days: int) -> Period:
        w = self.tet_window(year)
        return Period(w.start - timedelta(days=n_days), w.start - timedelta(days=1), "before_tet",
                      {"year": year, "n_days": n_days})


# --------------------------------------------------------------------------- resolve
def _month_year(m: int, y: Optional[int], as_of: date) -> tuple[int, int]:
    """Rulebook: tháng/quý không ghi năm -> năm nay nếu ngày đầu kỳ không sau hôm nay, ngược lại năm trước."""
    if y is not None:
        return y, m
    return (as_of.year if date(as_of.year, m, 1) <= as_of else as_of.year - 1), m


def _rel_day(rel: str, as_of: date) -> date:
    return {"today": as_of, "yesterday": as_of - timedelta(days=1),
            "day_before_yesterday": as_of - timedelta(days=2)}[rel]


def resolve(spec: dict[str, Any], as_of: date | str, cal: Calendar | None = None) -> Period:
    as_of = _parse_date(as_of)
    k = spec["kind"]
    if k == "day":
        d = _parse_date(spec["date"]) if "date" in spec else _rel_day(spec["rel"], as_of)
        return Period(d, d, "day")
    if k == "day_month":
        y = spec.get("year")
        if y is None:
            y = as_of.year if date(as_of.year, spec["month"], spec["day"]) <= as_of else as_of.year - 1
        d = date(y, spec["month"], spec["day"])
        return Period(d, d, "day")
    if k == "month":
        y, m = _month_year(spec["month"], spec.get("year"), as_of)
        return Period(date(y, m, 1), _eom(y, m), "month", {"year": y, "month": m})
    if k == "this_month":
        return Period(as_of.replace(day=1), as_of, "this_month")
    if k == "last_month":
        y, m = _add_months(as_of.year, as_of.month, -1)
        return Period(date(y, m, 1), _eom(y, m), "month", {"year": y, "month": m})
    if k == "this_week":
        return Period(as_of - timedelta(days=as_of.weekday()), as_of, "this_week")
    if k == "last_week":
        mon = as_of - timedelta(days=as_of.weekday()) - timedelta(days=7)
        return Period(mon, mon + timedelta(days=6), "week")
    if k == "last_n_days":
        n = int(spec["n"])
        return Period(as_of - timedelta(days=n - 1), as_of, "last_n_days", {"n": n})
    if k == "quarter":
        y = spec.get("year")
        q = int(spec["q"])
        if y is None:
            y = as_of.year if date(as_of.year, 3 * (q - 1) + 1, 1) <= as_of else as_of.year - 1
        sm = 3 * (q - 1) + 1
        return Period(date(y, sm, 1), _eom(y, sm + 2), "quarter", {"year": y, "q": q})
    if k == "week_of_month":
        y, m = _month_year(spec["month"], spec.get("year"), as_of)
        w = int(spec["week"])
        max_d = _eom(y, m).day
        start_d = min(1 + (w - 1) * 7, max_d)
        end_d = min(w * 7, max_d)
        return Period(date(y, m, start_d), date(y, m, end_d), "week_of_month", {"week": w, "month": m, "year": y})
    if k == "day_range":
        y = spec.get("year") or as_of.year
        return Period(date(y, int(spec["m1"]), int(spec["d1"])), date(y, int(spec["m2"]), int(spec["d2"])), "day_range")
    if k == "ytd":
        return Period(date(as_of.year, 1, 1), as_of, "ytd")
    if k == "year":
        y = spec.get("year")
        if y is None:
            y = as_of.year - (1 if spec.get("rel") == "last" else 0)
        return Period(date(y, 1, 1), date(y, 12, 31), "year", {"year": y})
    if k == "month_range":
        f, t = spec["from"], spec["to"]
        fy, fm = _month_year(f["month"], f.get("year"), as_of)
        ty, tm = _month_year(t["month"], t.get("year"), as_of)
        return Period(date(fy, fm, 1), _eom(ty, tm), "month_range")
    if k == "months_ending":
        e = spec["end"]
        ey, em = _month_year(e["month"], e.get("year"), as_of)
        sy, sm = _add_months(ey, em, -(int(spec["n"]) - 1))
        return Period(date(sy, sm, 1), _eom(ey, em), "month_range", {"n": int(spec["n"])})
    if k == "range":
        return Period(_parse_date(spec["start"]), _parse_date(spec["end"]), "range")
    if k in ("tet", "before_tet"):
        if cal is None:
            raise ValueError("Cần Calendar để tính Tết")
        y = spec.get("year")
        if y is None:
            y = as_of.year - (1 if spec.get("rel") == "last" else 0)
        return cal.tet_window(y) if k == "tet" else cal.before_tet(y, int(spec["n_days"]))
    if k == "asof":
        d = _parse_date(spec["date"]) if "date" in spec else _rel_day(spec.get("rel", "today"), as_of)
        return Period(BEGINNING, d, "asof")
    raise ValueError(f"TimeSpec kind không hỗ trợ: {k}")


# --------------------------------------------------------------------------- so sánh kỳ
def previous_period(p: Period, cal: Calendar | None = None) -> Period:
    """'Kỳ trước' theo rulebook §1/§2:
       - tháng đủ        -> tháng liền trước (đủ)
       - 'tháng này'     -> từ ngày 1 đến ngày cùng số với hôm nay của tháng trước (cắt ở cuối tháng nếu thiếu ngày)
       - tuần / tuần này -> tuần liền trước (tuần này: cùng số ngày từ Thứ Hai)
       - N ngày gần nhất -> N ngày ngay trước
       - quý / năm       -> quý / năm liền trước
       - Tết             -> số ngày bằng nhau ngay TRƯỚC 23 Chạp
       - khoảng bất kỳ   -> cùng độ dài, ngay trước start
    """
    if p.kind == "month":
        y, m = _add_months(p.start.year, p.start.month, -1)
        return Period(date(y, m, 1), _eom(y, m), "month", {"year": y, "month": m})
    if p.kind == "this_month":
        y, m = _add_months(p.start.year, p.start.month, -1)
        end_day = min(p.end.day, _cal.monthrange(y, m)[1])
        return Period(date(y, m, 1), date(y, m, end_day), "this_month_prev")
    if p.kind in ("week", "this_week"):
        s = p.start - timedelta(days=7)
        return Period(s, s + timedelta(days=p.days - 1), "week")
    if p.kind == "quarter":
        y, m = _add_months(p.start.year, p.start.month, -3)
        return Period(date(y, m, 1), _eom(*_add_months(y, m, 2)), "quarter", {"year": y, "q": (m - 1) // 3 + 1})
    if p.kind == "year":
        y = p.start.year - 1
        return Period(date(y, 1, 1), date(y, 12, 31), "year", {"year": y})
    if p.kind == "tet":
        if cal is None:
            raise ValueError("Cần Calendar để tính Tết")
        return cal.before_tet(p.meta["year"], p.days)
    n = p.days
    return Period(p.start - timedelta(days=n), p.start - timedelta(days=1), "range")


def same_period_last_year(p: Period, cal: Calendar | None = None) -> Period:
    def shift(d: date) -> date:
        try:
            return d.replace(year=d.year - 1)
        except ValueError:  # 29/02
            return d.replace(year=d.year - 1, day=28)
    if p.kind == "tet":
        if cal is None:
            raise ValueError("Cần Calendar để tính Tết")
        return cal.tet_window(p.meta["year"] - 1)
    return Period(shift(p.start), shift(p.end), p.kind, dict(p.meta))


# --------------------------------------------------------------------------- regex trích thời gian
_N = r"(\d{1,2})"
_Y4 = r"(?:20\d{2})"
_Y2or4 = r"(?:20\d{2}|\d{2})"


def _mk_month(m: int, y: Optional[int]) -> dict:
    return {"kind": "month", "month": m, "year": y}


def _year(y: str) -> int:
    v = int(y)
    return v + 2000 if v < 100 else v


def extract_time_specs(question: str) -> list[dict]:
    """Trích mọi biểu thức thời gian ở dạng TimeSpec (theo thứ tự xuất hiện) từ câu hỏi thô.

    Trả về list[{"spec": {...}, "text": "...", "pos": int}]. Đây là GỢI Ý tất định cho LLM (xem qa/nlu.py)
    và là baseline để kiểm tra chéo; nó KHÔNG quyết định vai trò (kỳ chính / kỳ so sánh).
    """
    s = normalize_question(question)
    found: list[dict] = []
    used = [False] * (len(s) + 1)

    def add(m: re.Match, spec: dict):
        a, b = m.span()
        if any(used[a:b]):
            return
        for i in range(a, b):
            used[i] = True
        found.append({"spec": spec, "text": m.group(0).strip(), "pos": a})

    # 0. marker (chiếm span trước để không bị bắt nhầm thành 'năm trước'/'tháng trước')
    for m in re.finditer(r"cung ky (?:nam )?(?:truoc|ngoai)|cung thang nam (?:truoc|ngoai)", s):
        add(m, {"kind": "same_period_last_year"})
    for m in re.finditer(r"cung ky thang (?:truoc|ngoai|trc)|cung ky ky truoc|(?:so voi|voi) (?:thang|tuan|quy|ky) (?:lien )?(?:truoc|ngay truoc|trc)|thang lien truoc", s):
        add(m, {"kind": "compare_prev"})
    # 1. n tháng liền nhau kết thúc ở tháng M/Y
    for m in re.finditer(rf"(\d{{1,2}}) thang (?:lien nhau |lien tiep |gan nhat )?ket thuc (?:o |vao |tai )?(?:thang )?{_N}(?:/| nam | -)?({_Y2or4})", s):
        add(m, {"kind": "months_ending", "n": int(m.group(1)),
                "end": {"month": int(m.group(2)), "year": _year(m.group(3))}})
    # 2. khoảng tháng: từ (thang) a/y den (thang) b/y
    for m in re.finditer(rf"\btu\s+(?:thang\s+)?{_N}[/\\-]({_Y2or4})\s*(?:den|toi|->|-)\s*(?:het\s+)?(?:thang\s+)?{_N}[/\\-]({_Y2or4})\b", s):
        add(m, {"kind": "month_range", "from": {"month": int(m.group(1)), "year": _year(m.group(2))},
                "to": {"month": int(m.group(3)), "year": _year(m.group(4))}})
    # 2b. khoảng ngày: từ ngày d1/m1 đến ngày d2/m2
    for m in re.finditer(rf"\btu\s+(?:ngay\s+)?(\d{{1,2}})[/\\-](\d{{1,2}})(?:[/\\-]({_Y2or4}))?\s*(?:den|toi|->|-)\s*(?:het\s+)?(?:ngay\s+)?(\d{{1,2}})[/\\-](\d{{1,2}})(?:[/\\-]({_Y2or4}))?\b", s):
        d1, m1 = int(m.group(1)), int(m.group(2))
        y1 = _year(m.group(3)) if m.group(3) else None
        d2, m2 = int(m.group(4)), int(m.group(5))
        y2 = _year(m.group(6)) if m.group(6) else (y1 or None)
        y = y2 or y1
        add(m, {"kind": "day_range", "d1": d1, "m1": m1, "d2": d2, "m2": m2, "year": y})
    # 2c. tuần N của tháng M: tuần 3 tháng 4
    for m in re.finditer(rf"\btuan\s+([1-5])\s+thang\s+(1[0-2]|0?[1-9])(?:\s*[/\\-]\s*|\s+nam\s+|\s+)?({_Y2or4})?\b", s):
        add(m, {"kind": "week_of_month", "week": int(m.group(1)), "month": int(m.group(2)),
                "year": _year(m.group(3)) if m.group(3) else None})
    # 3. ngày đầy đủ: dd/mm/yyyy | dd-mm-yyyy | ngay d thang m nam y
    for m in re.finditer(rf"(?<![\d/])(\d{{1,2}})[/\-.](\d{{1,2}})[/\-.](20\d{{2}})(?![\d/])", s):
        add(m, {"kind": "day", "date": f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"})
    for m in re.finditer(rf"ngay {_N} thang {_N}(?: nam {_Y4})?", s):
        y = int(m.group(3)) if m.group(3) else None
        spec = ({"kind": "day", "date": f"{y:04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"} if y
                else {"kind": "day_month", "day": int(m.group(1)), "month": int(m.group(2)), "year": None})
        add(m, spec)
    # 3b. quý (TRƯỚC tháng để "quý 2/2026" hay "q1/2026" không bị đọc thành tháng 2 hay 1)
    for m in re.finditer(rf"\b(?:quy|q)\s*([1-4])(?:\s*[/\\-]\s*|\s+nam\s+|\s+)?({_Y2or4})?\b", s):
        add(m, {"kind": "quarter", "q": int(m.group(1)), "year": _year(m.group(2)) if m.group(2) else None})
    # 4. tháng M/YYYY | tháng M năm YYYY | M/YYYY | M/YY (YY>12) | tháng M
    for m in re.finditer(rf"thang {_N}(?:/| nam | |-)({_Y2or4})", s):
        add(m, _mk_month(int(m.group(1)), _year(m.group(2))))
    for m in re.finditer(rf"(?<![\d/])(1[0-2]|0?[1-9])/(20\d{{2}})(?![\d/])", s):
        add(m, _mk_month(int(m.group(1)), int(m.group(2))))
    for m in re.finditer(rf"(?<![\d/])(1[0-2]|0?[1-9])/(1[3-9]|2\d)(?![\d/])", s):  # '2/26'
        add(m, _mk_month(int(m.group(1)), 2000 + int(m.group(2))))
    for m in re.finditer(rf"(?<![\d/\-])(1[0-2]|0?[1-9])-(20\d{{2}})(?![\d/\-])", s):  # '6-2025'
        add(m, _mk_month(int(m.group(1)), int(m.group(2))))
    for m in re.finditer(rf"(?<![\d/\-])(1[0-2]|0?[1-9])-(1[3-9]|2\d)(?![\d/\-])", s):  # '6-25'
        add(m, _mk_month(int(m.group(1)), 2000 + int(m.group(2))))
    for m in re.finditer(rf"thang (1[0-2]|0?[1-9])(?![\d/])", s):
        if not any(used[m.start(): m.end()]):
            add(m, _mk_month(int(m.group(1)), None))
    # 6. tương đối
    rel = [
        (r"(?:tu\s+)?(?:dau thang|mung 1|m1)\s*(?:den|toi|ve)?\s*(?:het\s+)?(?:hom nay|nay|hien tai|bay gio)|thang nay|thang ni|th nay|th ni", {"kind": "this_month"}),
        (r"(?:tu\s+)?(?:dau nam)\s*(?:toi|den|ve)?\s*(?:het\s+)?(?:hom nay|nay|hien tai|bay gio)|tu dau nam", {"kind": "ytd"}),
        (r"(?:tu\s+)?(?:dau tuan)\s*(?:toi|den|ve)?\s*(?:het\s+)?(?:hom nay|nay|hien tai|bay gio)|tuan nay|tuan ni", {"kind": "this_week"}),
        (r"hom nay|hom ni|bua nay|ngay hom nay", {"kind": "day", "rel": "today"}),
        (r"hom qua", {"kind": "day", "rel": "yesterday"}),
        (r"hom kia", {"kind": "day", "rel": "day_before_yesterday"}),
        (r"thang (?:truoc|roi|vua roi|vua qua|ngoai|trc)", {"kind": "last_month"}),
        (r"tuan (?:truoc|roi|vua roi|vua qua|ngoai|trc)", {"kind": "last_week"}),
        (r"nam nay", {"kind": "year", "rel": "this"}),
        (r"nam (?:ngoai|truoc)", {"kind": "year", "rel": "last"}),
    ]
    for rx, spec in rel:
        for m in re.finditer(rx, s):
            add(m, dict(spec))
    for m in re.finditer(r"(\d{1,3}) ngay (?:gan nhat|qua|vua qua|vua roi|truoc do|gan day)", s):
        add(m, {"kind": "last_n_days", "n": int(m.group(1))})
    for m in re.finditer(r"(?:dip |mua )?tet(?: am lich)?(?: nam)? ?(20\d{2}|nay|ngoai|truoc)?", s):
        if "tet" not in m.group(0).split():
            continue
        g = m.group(1)
        spec = {"kind": "tet", "year": int(g) if g and g.isdigit() else None,
                "rel": "last" if g in ("ngoai", "truoc") else "this"}
        add(m, spec)
    for m in re.finditer(r"(\d{1,3}) ngay (?:ngay )?truoc tet", s):
        add(m, {"kind": "before_tet", "year": None, "n_days": int(m.group(1))})
    # 7. đến hết ngày X (tình trạng)
    for m in re.finditer(r"(?:den het|tinh den het|tinh den|toi het|het) ngay (\d{1,2})[/\-.](\d{1,2})[/\-.](20\d{2})", s):
        # đã được bắt ở mục 3 như 'day'; đánh dấu thêm 'asof' để LLM biết ngữ nghĩa trạng thái
        found.append({"spec": {"kind": "asof", "date": f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"},
                      "text": m.group(0), "pos": m.start()})
    found.sort(key=lambda d: d["pos"])
    return found


def primary_period(question: str, as_of: date | str, cal: Calendar | None = None) -> Optional[Period]:
    """Baseline tất định: lấy biểu thức thời gian đầu tiên không phải marker. Dùng cho test/so sánh."""
    for f in extract_time_specs(question):
        if f["spec"]["kind"] in ("same_period_last_year", "compare_prev", "asof"):
            continue
        try:
            return resolve(f["spec"], as_of, cal)
        except Exception:
            continue
    return None
