"""Package repository code (excluding data, models, runs, and caches) into kaggle/datamate_kaggle_l4x4.zip."""
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kaggle"
ZIP_NAME = OUT_DIR / "datamate_kaggle_l4x4.zip"

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    ".cache",
    "data",
    "deployment",
    "kaggle",
    "output",
    "models",
    "result",
    "results",
    "runs",
    "v1",
    "submission",
    ".system_generated",
    "scratch",
}

EXCLUDE_EXTS = {
    ".pyc",
    ".pyo",
    ".zip",
    ".swp",
    ".swo",
    ".DS_Store",
}


def should_exclude(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    for p in parts:
        if p in EXCLUDE_DIRS:
            return True
    if Path(rel_path).suffix in EXCLUDE_EXTS:
        return True
    if rel_path in ("submission.jsonl", "submission_public_hybrid.jsonl"):
        return True
    return False


def make_zip():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"--> Packaging repository into: {ZIP_NAME}")
    count = 0
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            for file in files:
                full_path = Path(root) / file
                rel_path = full_path.relative_to(ROOT)
                if should_exclude(str(rel_path)):
                    continue
                zf.write(full_path, rel_path.as_posix())
                count += 1
    size_mb = os.path.getsize(ZIP_NAME) / (1024 * 1024)
    print(f"Created {ZIP_NAME} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    make_zip()
