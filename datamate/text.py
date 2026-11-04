"""Chuẩn hoá văn bản tiếng Việt.

Hai họ hàm KHÁC NHAU, đừng nhầm:
  * `norm_answer`  — đúng quy tắc chấm điểm chính thức cho kiểu `string` (GIỮ dấu tiếng Việt).
  * `fold`         — bỏ dấu + lower, chỉ dùng để KHỚP MỜ tên hàng/khách/cột (không dùng để nộp đáp án).
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def norm_answer(s) -> str:
    """Quy tắc chuẩn hoá của BTC cho `string` (đề bài mục 2):
    NFC -> lowercase -> ký tự không phải chữ/số/khoảng trắng -> ' ' -> gọn khoảng trắng.
    Dấu tiếng Việt được GIỮ.
    """
    if s is None:
        return ""
    s = nfc(str(s)).lower()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return _WS.sub(" ", s).strip()


def strip_diacritics(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def fold(s) -> str:
    """lower + bỏ dấu + bỏ ký tự đặc biệt + gọn khoảng trắng. Dùng để so khớp mờ."""
    if s is None:
        return ""
    s = strip_diacritics(nfc(str(s))).lower()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return _WS.sub(" ", s).strip()


# Viết tắt / lóng thường gặp trong câu hỏi (đã bỏ dấu). Chỉ dùng cho retrieval & regex,
# KHÔNG dùng để sửa tên hàng/khách trong câu trả lời.
_ABBR = {
    "dthu": "doanh thu", "doanhthu": "doanh thu", "dt": "doanh thu",
    "bn": "bao nhieu", "bnhiu": "bao nhieu", "bnheu": "bao nhieu", "nhiu": "nhieu", "nhieu": "nhieu",
    "sp": "san pham", "hh": "hang hoa", "mh": "mat hang",
    "ko": "khong", "hok": "khong", "hong": "khong", "k": "khong",
    "dc": "duoc",
    "hnay": "hom nay", "hqua": "hom qua", "trc": "truoc", "vs": "voi",
    "dh": "don hang", "ntn": "nhu the nao",
    "tm": "tien mat", "ck": "chuyen khoan",
    "nv": "nhan vien", "ncc": "nha cung cap",
    "thangs": "thang", "thangg": "thang", "thanhg": "thang",
    "quys": "quy", "tuans": "tuan",
    "tieenf": "tien", "tieen": "tien", "bans": "ban", "laf": "la", "hown": "hon", "naoo": "nao",
    "hsd": "han su dung",
    # Teen code & khẩu ngữ hội thoại:
    "mik": "minh", "z": "vay", "zay": "vay", "rui": "roi", "goi": "roi",
    "jum": "gium", "zo": "vao", "bit": "biet", "mi": "may",
}
_PHRASE_ABBR = [
    ("bua qua", "hom qua"), ("bao nhiu", "bao nhieu"), ("bao nhieu", "bao nhieu"),
    ("bua ni", "hom nay"), ("bữa ni", "hom nay"), ("hom ni", "hom nay"),
    ("toi chu", "toi nay"), ("toi chư", "toi nay"), ("den chu", "den nay"),
    ("tuan ni", "tuan nay"), ("thang ni", "thang nay"),
    ("tu dau nam", "tu dau nam den hom nay"),
    ("dau nam toi", "tu dau nam toi"),
    ("dau nam den", "tu dau nam den"),
]


def normalize_question(q: str) -> str:
    """fold + mở rộng viết tắt & sửa lỗi telex. Giữ chữ số và '/', '-', ':' để regex ngày tháng vẫn chạy."""
    s = strip_diacritics(nfc(q)).lower()
    # Tách dấu câu ra khỏi từ nhưng bảo vệ số tiền và số thập phân (130.000, 12.5%):
    s = re.sub(r"([;?!])", r" \1 ", s)
    s = re.sub(r"(?<=[a-zA-Z])[,.]|[,.](?=[a-zA-Z\s]|$)", r" \g<0> ", s)
    s = re.sub(r"[^\w\s/\-:.,%]", " ", s)
    toks = _WS.sub(" ", s).strip().split(" ")
    out: list[str] = []
    for t in toks:
        clean_t = t.strip(".,;:?!")
        if not clean_t:
            continue
        # Quý viết tắt: q1, q2, q3, q4, q1/2026, q2-2025, q3/25
        mq = re.fullmatch(r"q([1-4])(?:([/\-])(\d{2,4}))?", clean_t)
        if mq:
            q_num = mq.group(1)
            sep = mq.group(2) or "/"
            yr = mq.group(3) or ""
            out += ["quy", q_num + (f"{sep}{yr}" if yr else "")]
            continue
        # Tháng viết tắt: t1/2026, th6/2026, thg9/25, t04-2025
        m = re.fullmatch(r"(?:t|th|thg)(1[0-2]|0?[1-9])([/\-]\d{2,4})?", clean_t)
        if m:
            m_num = str(int(m.group(1)))
            yr_part = m.group(2) or ""
            out += ["thang", m_num + yr_part]
            continue
        out.append(_ABBR.get(clean_t, clean_t))
    s = " ".join(out)
    for a, b in _PHRASE_ABBR:
        s = s.replace(a, b)
    return s


def tokens(s: str) -> list[str]:
    return fold(s).split()
