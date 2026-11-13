"""Write training_code/data_manifest.json: local paths, sizes, SHA-256 and counts of all training-side data."""
import hashlib, json, os, sys, datetime as dt
ROOT = os.path.join(os.path.dirname(__file__), "..")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()
entries = []
for base in ["training_code/data", "src/datamate/resources"]:
    for root, _, fs in os.walk(os.path.join(ROOT, base)):
        for fn in sorted(fs):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, ROOT)
            e = {"path": "/code/" + rel, "bytes": os.path.getsize(p), "sha256": sha(p)}
            if fn.endswith(".jsonl"):
                e["records"] = sum(1 for l in open(p, encoding="utf-8") if l.strip())
            entries.append(e)
man = {"generated_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
       "sources": {"train": "Zalo AI Challenge 2026 DataMate training split (organisers), copied unmodified",
                   "public_test": "NOT used for training, few-shot pools or rule mining (Rule 6)"},
       "derived": {"src/datamate/resources/fewshot_pool.jsonl": "training_code/data_generation/mine_fewshots.py on train",
                   "src/datamate/resources/lexicon.txt": "training_code/data_generation/build_lexicons.py on train",
                   "src/datamate/resources/generic_words.txt": "training_code/data_generation/build_lexicons.py on train"},
       "base_checkpoints": "none used for training (no fine-tuning); inference weights are inside the image, see models/MANIFEST.json",
       "files": entries}
json.dump(man, open(os.path.join(ROOT, "training_code", "data_manifest.json"), "w"), indent=1, ensure_ascii=False)
print(len(entries), "files")
