import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZIP_NAME = ROOT / "datamate_kaggle_l4x4.zip"

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "output",
    "models",
    "result",
    "results",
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
    print(f"--> Đang nén toàn bộ thư mục vào: {ZIP_NAME}")
    count = 0
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(ROOT):
            # prune exclude dirs in-place
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            for file in files:
                full_path = Path(root) / file
                rel_path = full_path.relative_to(ROOT)
                if should_exclude(str(rel_path)):
                    continue
                zf.write(full_path, rel_path)
                count += 1
    size_mb = os.path.getsize(ZIP_NAME) / (1024 * 1024)
    print(f"✅ Đã tạo thành công {ZIP_NAME}!")
    print(f"   - Tổng số file: {count}")
    print(f"   - Dung lượng: {size_mb:.2f} MB")

if __name__ == "__main__":
    make_zip()
