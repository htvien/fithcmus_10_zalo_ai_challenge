"""Download the declared models and pin them: writes models/MANIFEST.json with the Hugging Face commit sha,
licence, creation date and SHA-256 + size of every file. Run on a machine with internet BEFORE docker build.

usage: python tools/download_models.py [--only Qwen/Qwen3-14B] [--out models]
"""
import argparse, hashlib, json, os, datetime as dt
from huggingface_hub import HfApi, snapshot_download

MODELS = {"Qwen/Qwen3-14B": "Qwen3-14B"}
PINNED = {"Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18"}  # verified 2026-11-10
ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None)
ap.add_argument("--out", default="models")
ap.add_argument("--revision", default=None, help="pin an exact commit sha (default: resolve once and record)")
a = ap.parse_args()
api = HfApi()
man_path = os.path.join(a.out, "MANIFEST.json")
manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
for repo, local in MODELS.items():
    if a.only and repo != a.only:
        continue
    info = api.model_info(repo, revision=a.revision or PINNED.get(repo))
    sha = info.sha
    path = snapshot_download(repo, revision=sha, local_dir=os.path.join(a.out, local))
    files = {}
    for root, _, fs in os.walk(path):
        for fn in sorted(fs):
            fp = os.path.join(root, fn)
            if "/.cache/" in fp:
                continue
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            files[os.path.relpath(fp, path)] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(fp)}
    st = getattr(info, "safetensors", None)
    manifest[repo] = {"local_dir": f"/code/models/{local}", "revision": sha,
                      "created_at": str(info.created_at), "last_modified": str(info.last_modified),
                      "license": (info.card_data or {}).get("license"), "params_total": st.total if st else None,
                      "url": f"https://huggingface.co/{repo}/tree/{sha}", "files": files,
                      "downloaded_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
    print(repo, sha, len(files), "files")
os.makedirs(a.out, exist_ok=True)
json.dump(manifest, open(man_path, "w"), indent=1)
print("wrote", man_path)
