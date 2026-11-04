"""Create a compact, self-contained source bundle for Kaggle.

Large train/public-test splits are Kaggle inputs and are intentionally excluded.
Run from any directory: ``python scripts/create_repo_zip.py``.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "datamate_repo.zip"

EXCLUDE_DIRS = {
    ".git", ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache",
    ".idea", ".vscode", ".codex", ".agents", ".aws",
    ".venv", "venv", "env", "hf-cache", "models_cache",
    "train", "public_test", "result", "submission", "out", "out_full",
    "out_dev", "out_public", "out_rules", "runs", "checkpoints",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".log", ".pt", ".pth", ".bin", ".safetensors"}
EXCLUDE_FILES = {
    OUT_ZIP.name, "train.zip", "public_test.zip", "submission.zip",
    "submission.jsonl", "calib_rows.jsonl", "cands.jsonl",
}


def included_files() -> list[Path]:
    paths: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.name in EXCLUDE_FILES or path.suffix.lower() in EXCLUDE_SUFFIXES:
            continue
        rel = path.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS or part.startswith(".") or part == "pytest-temp-check" for part in rel.parts):
            continue
        paths.append(path)
    return sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix().casefold())


def create_zip() -> Path:
    paths = included_files()
    required = [
        ROOT / "datamate/__main__.py",
        ROOT / "training/rft_sample.py",
        ROOT / "notebooks/00_kaggle_predict_submission.ipynb",
        ROOT / "configs/kaggle_2xt4.yaml",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if p not in paths]
    if missing:
        raise FileNotFoundError(f"Required Kaggle source files missing from package: {missing}")

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, arcname=path.relative_to(ROOT).as_posix())

    # Verify archive readability and guard against accidentally bundling split data.
    with zipfile.ZipFile(OUT_ZIP) as archive:
        bad = archive.testzip()
        if bad:
            raise OSError(f"Corrupt archive member: {bad}")
        names = archive.namelist()
        forbidden = [n for n in names if n.startswith(("train/", "public_test/", "result/", "submission/"))]
        if forbidden:
            raise RuntimeError(f"Unexpected data/output paths in Kaggle source bundle: {forbidden[:5]}")

    print(f"Created: {OUT_ZIP}")
    print(f"Files: {len(paths)} | Size: {OUT_ZIP.stat().st_size / 1024:.1f} KiB")
    return OUT_ZIP


if __name__ == "__main__":
    create_zip()
