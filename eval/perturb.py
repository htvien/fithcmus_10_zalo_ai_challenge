"""Metamorphic robustness test of the rule planner (ID-28).

Label-preserving perturbations of the train questions (Dr.Spider, Chang et al. ICLR 2023; CheckList invariance
tests, Ribeiro et al. ACL 2020): the gold answer of a perturbed question is the gold answer of the original. The
rule planner is re-run on every perturbed question; a correct original that turns WRONG under a perturbation is a
brittle rule (it would produce a wrong answer on the private set's phrasing), one that turns into an abstention is a
coverage gap.

Perturbation families are split into DEV (used while fixing) and TEST (held out: measured once, never inspected):
  dev : accents (no diacritics), teencode (dthu, bnhiu, đc, th3, đh...), fillers (politeness / chat particles)
  dev (2nd round): regional (mô, chi, rứa, ni, chừ, bữa), datefmt (T3/2026, 03-2026, th3/26)
  test: telex (tone keys typed as letters: nawm, cuar, dduowcj), reorder (period moved to the end), combo (all at once)

usage: PYTHONPATH=src python eval/perturb.py --families accents,teencode,fillers [--out dir] [--show N]"""
import argparse
import collections
import datetime as dt
import json
import os
import random
import re
import sys
import unicodedata
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DEV = ("accents", "teencode", "fillers")
TEST = ("telex", "reorder", "combo")    # fresh held-out families (regional, datefmt became dev after one measurement)


def _strip_accents(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


_TEEN = [(r"\bdoanh thu\b", "dthu"), (r"\bDoanh thu\b", "Dthu"), (r"\bbao nhiêu\b", "bnhiu"), (r"\bBao nhiêu\b", "Bnhiu"),
         (r"\bđược\b", "đc"), (r"\bkhông\b", "ko"), (r"\btháng (\d)", r"th\1"), (r"\bTháng (\d)", r"Th\1"),
         (r"\bđơn hàng\b", "đh"), (r"\bsản phẩm\b", "sp"), (r"\bnhiều\b", "nhìu"), (r"\bvới\b", "vs"),
         (r"\btrước\b", "trc"), (r"\bmình\b", "mik"), (r"\bvậy\b", "z")]
_FILL_PRE = ["Cho mình hỏi, ", "Ơi, ", "Xem giúp mình nha, ", "Chị ơi cho em hỏi xíu, ", ""]
_FILL_POST = [" vậy ạ?", " nhé", " nha 🙏", " z ta", " hen"]
_REGIONAL = [(r"\bnào\b", "mô"), (r"\bgì\b", "chi"), (r"\bvậy\b", "rứa"), (r"\bnày\b", "ni"), (r"\bbây giờ\b", "chừ"),
             (r"\bhôm nay\b", "bữa nay"), (r"\bhôm qua\b", "bữa qua"), (r"\bkhông\b", "hông"), (r"\blàm\b", "mần")]


def _datefmt(q, rng):
    def month(m):
        mm, yy = m.group(1), m.group(2)
        style = rng.choice(["T{m}/{y}", "{m0}-{y}", "th{m}/{y2}", "{m0}/{y}"])
        return style.format(m=mm, m0=mm.zfill(2), y=yy, y2=yy[2:])
    return re.sub(r"[Tt]háng (\d{1,2})/(20\d\d)", month, q)


def perturb(q, fam, rng):
    if fam == "accents":
        return _strip_accents(q)
    if fam == "teencode":
        for a, b in _TEEN:
            if rng.random() < 0.8:
                q = re.sub(a, b, q)
        return q
    if fam == "fillers":
        q = q.rstrip(" ?.")
        return rng.choice(_FILL_PRE) + (q[0].lower() + q[1:] if q[:1].isupper() and rng.random() < .5 else q) + rng.choice(_FILL_POST)
    if fam == "regional":
        for a, b in _REGIONAL:
            q = re.sub(a, b, q)
        return q
    if fam == "datefmt":
        return _datefmt(q, rng)
    if fam == "telex":
        return " ".join(_telex(w, rng) if rng.random() < 0.25 else w for w in q.split(" "))
    if fam == "reorder":
        pat = r"\s*(trong |vào )?([Tt]háng \d{1,2}(/| năm )20\d\d|[Qq]uý \d(/| năm )20\d\d)\s*,?"
        m = re.search(pat, q)
        # label-preserving only with a single period: moving one of several periods changes "lần lượt", "từ...đến"
        if not m or m.start() == 0 or len(re.findall(r"\d{1,2}/20\d\d|năm 20\d\d|\btừ\b|\bđến\b|\btới\b", q)) > 1:
            return q
        rest = (q[:m.start()] + " " + q[m.end():]).strip(" ,?")
        return rest + ", " + m.group(2).lower() + "?"
    if fam == "combo":
        for f in ("datefmt", "teencode", "regional", "fillers"):
            q = perturb(q, f, rng)
        return _strip_accents(q) if rng.random() < 0.5 else q
    raise ValueError(fam)


_MARK = {"ă": "aw", "â": "aa", "ê": "ee", "ô": "oo", "ơ": "ow", "ư": "uw", "đ": "dd"}
_TONES = {"\u0301": "s", "\u0300": "f", "\u0309": "r", "\u0303": "x", "\u0323": "j"}


def _telex(w, rng):
    """A word typed with the input method off: letters with their Telex keys, the tone key at the end of the word
    ("năm" -> "nawm", "của" -> "cuar", "được" -> "dduowcj", "tháng" -> "thangs")."""
    if not w or w[:1].isupper() or not re.search(r"[^\x00-\x7f]", w):
        return w
    out, tone = [], ""
    for ch in unicodedata.normalize("NFD", w):
        if ch in _TONES:
            tone = _TONES[ch]
            continue
        out.append(ch)
    base = unicodedata.normalize("NFC", "".join(out))
    base = "".join(_MARK.get(c, c) for c in base).replace("uwow", "uow")
    return base + tone


_G = {}


def _work(task):
    biz, items, families = task
    from datamate.period import Calendar
    from datamate.run import load_biz, rules_row
    from datamate.scoring import score
    cal = Calendar(os.path.join(_G["data"], "calendar.csv"))
    B = load_biz(_G["data"], biz, ".cache")
    out = []
    for q, gold in items:
        a0 = rules_row(q, B, None, cal)[2]
        s0 = score(a0, gold) if a0 is not None else 0
        for fam in families:
            rng = random.Random(f"{q['id']}:{fam}")   # deterministic per question and family
            pq = perturb(q["question"], fam, rng)
            if pq == q["question"]:
                continue
            a1 = rules_row(dict(q, question=pq), B, None, cal)[2]
            s1 = score(a1, gold) if a1 is not None else 0
            out.append({"id": q["id"], "biz": biz, "fam": fam, "q": q["question"], "pq": pq, "s0": s0, "s1": s1,
                        "a1": a1, "gold": gold.get("answer")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--families", default=",".join(DEV))
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    fams = a.families.split(",")
    _G["data"] = a.data
    from datamate.nlu import add_lexicon
    add_lexicon(open(os.path.join(a.data, "rulebook.md"), encoding="utf-8").read())
    Q = [json.loads(l) for l in open(os.path.join(a.data, "questions.jsonl"))]
    R = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, "answers.jsonl"))}
    by = collections.defaultdict(list)
    for q in Q:
        by[q["business_id"]].append((q, R[q["id"]]))
    with Pool(min(16, os.cpu_count() or 1)) as p:
        rows = [r for part in p.map(_work, [(b, it, fams) for b, it in sorted(by.items())]) for r in part]
    stat = collections.defaultdict(collections.Counter)
    for r in rows:
        stat[r["fam"]][(r["s0"], r["s1"])] += 1
    print(f"{'family':10s} {'n':>5s} {'PA orig':>8s} {'PA pert':>8s} {'right->wrong':>12s} {'right->abst':>11s} {'abst->right':>11s}")
    for fam in fams:
        c = stat[fam]
        n = sum(c.values())
        pa0 = sum(k[0] * v for k, v in c.items()) / max(n, 1)
        pa1 = sum(k[1] * v for k, v in c.items()) / max(n, 1)
        print(f"{fam:10s} {n:5d} {pa0:8.4f} {pa1:8.4f} {c[(1, -1)]:12d} {c[(1, 0)]:11d} {c[(0, 1)]:11d}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "perturb.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    for r in [r for r in rows if r["s0"] == 1 and r["s1"] == -1][: a.show]:
        print("WRONG", r["fam"], "|", r["pq"][:110], "|", json.dumps((r["a1"] or {}).get("answer"), ensure_ascii=False)[:40], "| gold", json.dumps(r["gold"], ensure_ascii=False)[:40])


if __name__ == "__main__":
    main()
