"""Text normalisation helpers.

fold()        accent-free, lowercase form used for matching column names, values and questions.
norm_answer() the official string normalisation from the rubric (diacritics kept).
"""
from __future__ import annotations

import re
import unicodedata

_TELEX = [  # common Telex typing artefacts seen in questions (letters typed, not composed)
    ("dduwowcj", "duoc"), ("nguwowif", "nguoi"), ("toongr", "tong"), ("naof", "nao"),
    ("nawm", "nam"), ("thangs", "thang"), ("bowts", "bot"), ("vaayj", "vay"), ("cuar", "cua"),
    ("heets", "het"), ("ddaau", "dau"), ("baof", "bao"), ("nhieeu", "nhieu"), ("ddown", "don"),
    ("hangf", "hang"), ("khachs", "khach"), ("ngayf", "ngay"), ("tuaanf", "tuan"), ("nayf", "nay"),
    ("tieenf", "tien"), ("ddieenj", "dien"), ("ddieen", "dien"), ("thoaij", "thoai"),
    ("tieengs", "tieng"), ("baans", "ban"), ("muaa", "mua"), ("giar", "gia"), ("trax", "tra"),
    ("dduwowc", "duoc"), ("troong", "trong"), ("chieens", "chien"), ("bieets", "biet"),
]


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def fold(s) -> str:
    """Lowercase, remove diacritics, collapse whitespace. Keeps punctuation."""
    if s is None:
        return ""
    s = strip_accents(str(s).lower())
    s = s.replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def fold_q(s: str) -> str:
    """fold() plus Telex-artefact repair, for questions."""
    s = fold(s)
    for a, b in _TELEX:
        s = s.replace(a, b)
    return s


def key(s) -> str:
    """Matching key: fold + drop everything that is not a letter or digit."""
    return re.sub(r"[^0-9a-z]+", " ", fold(s)).strip()


def norm_answer(s) -> str:
    """Official string normalisation (rubric): NFC, lowercase, non letter/digit/space -> space, collapse."""
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = "".join(c if (c.isalnum() or c.isspace()) else " " for c in s)
    return re.sub(r"\s+", " ", s).strip()
