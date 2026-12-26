import collections as C
import json
import os
import re
import sys
import unicodedata

D = os.environ.get("DATAMATE_DATA", "data")


def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    # undo common telex artefacts
    for a, b in [
        ("dduwowcj", "duoc"),
        ("nguwowif", "nguoi"),
        ("toongr", "tong"),
        ("naof", "nao"),
        ("nawm", "nam"),
        ("thangs", "thang"),
        ("bowts", "bot"),
        ("vaayj", "vay"),
        ("cuar", "cua"),
    ]:
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


R = [  # order matters
    ("price_increase_effect", r"tang gia|len gia|ngay tang"),
    ("tet", r"\btet\b"),
    ("shift", r"\bca (sang|chieu)\b"),
    ("expiry", r"het han|han dung|han su dung|\blo\b"),
    ("debt", r"\bno\b|cong no|mua chiu|tra no|thu no|tuoi no|tra gop|\bgop\b"),
    ("inventory", r"\bton\b|ton kho|het hang|con hang"),
    ("purchase", r"nhap|nha cung cap|phieu nhap"),
    ("net_profit", r"lai rong|chi phi"),
    ("gross_profit", r"lai gop|loi gop|loi nhat|lai nhat|\blai\b|\bloi\b"),
    ("cancel", r"huy"),
    ("selling_price", r"gia ban|ban gia|gia bao nhi|bao nhieu tien mot|gia mot"),
    ("customer", r"khach"),
    ("staff", r"nhan vien|\btho\b|\bnv\b"),
    ("top_items", r"ban chay|ban (duoc )?nhieu nhat|hot nhat|ban cham|ban it|\be\b|khong ban|top \d"),
    ("peak", r"ngay nao|gio cao diem|thu may|dat khach"),
    ("aov", r"trung binh"),
    ("growth", r"phan tram|%|tang hay giam|hon hay kem"),
    ("order_count", r"bao nhieu don|may don|so don"),
    ("category_rev", r"\bnhom\b"),
    ("quantity", r"bao nhieu (lon|chai|ly|bao|cay|hop|cai|vien|goi|thung|m3|kg|bich)|bn (lon|ly|chai)|bnhiu (lon|ly|goi)"),
    ("revenue", r"doanh thu|dthu|ban (duoc|dc).*tien|bn tien|bnhiu tien|tien"),
]


def tag(q):
    n = norm(q)
    for k, p in R:
        if re.search(p, n):
            return k
    return "other"


if __name__ == "__main__":
    split = sys.argv[1]
    q = [json.loads(l) for l in open(f"{D}/{split}/questions.jsonl", encoding="utf-8")]
    a = {}
    if split == "train":
        a = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/train/answers.jsonl", encoding="utf-8")}
    c = C.Counter()
    ct = C.defaultdict(C.Counter)
    ex = C.defaultdict(list)
    for x in q:
        t = tag(x["question"])
        c[t] += 1
        if a:
            ct[t][a[x["id"]]["type"]] += 1
        ex[t].append(x["question"])
    for k, v in c.most_common():
        print(f"{k:22s} {v:5d} {v/len(q):6.1%}  {dict(ct[k]) if a else ''}")
    if len(sys.argv) > 2:
        for x in ex[sys.argv[2]][:40]:
            print("   ", x)
