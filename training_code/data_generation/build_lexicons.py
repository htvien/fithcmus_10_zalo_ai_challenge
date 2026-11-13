"""Rebuild the two word lists used by the question normaliser and the safety check (TRAIN data only).

lexicon.txt        accent-free syllables seen >= 3 times in train questions + rulebook (Telex repair targets)
generic_words.txt  words used in questions of >= 6 different train businesses (question vocabulary, not names)
                   + MANUAL additions below (generic words under-represented in train; listed for audit)
usage: python training_code/data_generation/build_lexicons.py --data data/train
"""
import argparse, collections, json, os, re, sys
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from datamate.text import fold, fold_q  # noqa: E402

MANUAL_GENERIC = ["thoi", "gian", "sau", "luon", "tiep", "xu", "huong", "phai", "tet", "dip", "xuat", "hien", "khac",
                  "nhau", "tuc", "lien", "theo", "ghi", "so", "thu", "tu", "lan", "luot", "khong", "hay", "nam", "nay",
                  "ngoai"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train")
a = ap.parse_args()
res = os.path.join(ROOT, "src", "datamate", "resources")
Q = [json.loads(l) for l in open(os.path.join(a.data, "questions.jsonl"), encoding="utf-8")]
cnt = collections.Counter()
for q in Q:
    for t in re.findall(r"[a-z]+", fold(q["question"])):
        cnt[t] += 1
for t in re.findall(r"[a-z]+", fold(open(os.path.join(a.data, "rulebook.md"), encoding="utf-8").read())):
    cnt[t] += 3
bad = re.compile(r"(aa|ee|oo|dd|uw|ow|aw)|[sfrxj]$")
lex = sorted(t for t, c in cnt.items() if c >= 3 and not (bad.search(t) and len(t) > 2) and len(t) <= 8)
open(os.path.join(res, "lexicon.txt"), "w").write("\n".join(lex))
from datamate.nlu import normalize  # noqa: E402  (after lexicon is written)
wb = collections.defaultdict(set)
for q in Q:
    for t in set(re.findall(r"[a-z]+", normalize(q["question"])) + re.findall(r"[a-z]+", fold_q(q["question"]))):
        wb[t].add(q["business_id"])
gen = sorted(t for t, b in wb.items() if len(b) >= 6)
open(os.path.join(res, "generic_words.txt"), "w").write("\n".join(gen + MANUAL_GENERIC) + "\n")
print(len(lex), "lexicon words;", len(gen), "+", len(MANUAL_GENERIC), "generic words")
