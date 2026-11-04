"""Fixture: một doanh nghiệp tổng hợp nhỏ (CSV phẳng giống biz_101) + calendar + rulebook, và MockLLM."""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CAL = ["date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday"]
d = date(2024, 12, 1)
while d <= date(2027, 3, 1):
    CAL.append(f"{d},{d.isoweekday()},1,1,{d.year},0,")
    d += timedelta(days=1)


def make_split(tmp: Path) -> Path:
    root = tmp / "split"
    biz = root / "data" / "biz_900"
    biz.mkdir(parents=True)
    (biz / "README.md").write_text("# Dữ liệu biz_900\n\n## File\n- `ban_hang.csv` (csv)\n\n## Cột trong `ban_hang.csv`\n"
                                   "- **Ngày tháng**: ngày bán\n- **Mã hóa đơn**: mã đơn\n- **Nội dung**: tên hàng\n- **so_luong**: số lượng\n"
                                   "- **Giá bán**: đơn giá\n- **Thanh tien**: thành tiền sau giảm\n- **Kết quả**: trạng thái đơn\n\n## Quy ước\n- Dữ liệu có đến hết 30/06/2026.\n",
                                   encoding="utf8")
    rows = ["Ngày tháng,Mã hóa đơn,Nội dung,so_luong,Giá bán,Thanh tien,Kết quả"]
    k = 0
    d = date(2026, 5, 1)
    while d <= date(2026, 6, 30):
        for i, (nm, pr) in enumerate([("Coca Cola 330ml", 10000), ("Mì Hảo Hảo", 5000)]):
            k += 1
            q = 1 + (d.day + i) % 4
            st = "hủy" if k % 17 == 0 else "hoàn thành"
            rows.append(f"{d.isoformat()},HD{k:05d},{nm},{q},{pr},{q * pr},{st}")
        d += timedelta(days=1)
    (biz / "ban_hang.csv").write_text("\n".join(rows), encoding="utf8")
    (root / "calendar.csv").write_text("\n".join(CAL), encoding="utf8")
    (root / "rulebook.md").write_text("# Rulebook\n## 1. Đơn hàng\n| Luật | Mặc định |\n|---|---|\n| Doanh thu | đơn không huỷ |\n", encoding="utf8")
    qs = [{"id": "q1", "business_id": "biz_900", "question": "Doanh thu tháng 5/2026 là bao nhiêu?", "as_of_date": "2026-06-15"},
          {"id": "q2", "business_id": "biz_900", "question": "Tháng 5/2026 có bao nhiêu đơn?", "as_of_date": "2026-06-15"},
          {"id": "q3", "business_id": "biz_900", "question": "Lợi nhuận tháng 5/2026 là bao nhiêu?", "as_of_date": "2026-06-15"}]
    (root / "questions.jsonl").write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in qs), encoding="utf8")
    return root


@pytest.fixture(scope="session")
def split(tmp_path_factory):
    return make_split(tmp_path_factory.mktemp("ds"))


class ScriptedLLM:
    """LLM giả: trả lời theo từ khoá trong prompt cuối (dùng để test pipeline offline)."""
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def chat(self, batch, p):
        self.calls += 1
        return [[self.fn(m, p, i) for i in range(p.n)] for m in batch]
