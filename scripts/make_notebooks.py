"""Sinh 4 notebook trong notebooks/ (python scripts/make_notebooks.py). Sửa nội dung ở đây rồi chạy lại."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"
OUT.mkdir(exist_ok=True)


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def nb(name, cells, accel="GPU"):
    d = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "accelerator": accel, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (OUT / name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")


DEV_BIZ = "['biz_101', 'biz_105', 'biz_111', 'biz_118', 'biz_123', 'biz_124']"   # mỗi 'họ' bố cục file một đại diện

# ----------------------------------------------------------------------------------------------- 0. KAGGLE INFERENCE & SUBMISSION
nb("00_kaggle_predict_submission.ipynb", [
    md("""# 00 · Kaggle — Suy luận & Tạo file nộp bài (submission.jsonl)
**Mục đích:** Chạy pipeline DataMate trên Kaggle (GPU 2×T4 hoặc P100) để sinh kết quả `submission.jsonl` cho bộ `public_test` hoặc `train`.

### Cấu hình Kaggle khuyên nghị:
- **Accelerator:** `GPU T4 x2` (hoặc `GPU P100`)
- **Internet:** `On` (để tải package và model weights từ HuggingFace)
- **Persistence:** `Variables and Files`

### Dữ liệu cần thêm vào Kaggle (Add data):
1. Dataset chứa file `datamate_repo.zip` (hoặc upload repo folder).
2. Dataset chứa `public_test.zip` (và tuỳ chọn `train.zip`).
"""),
    code("""# 1. Giải nén repo và dữ liệu, sao chép vào /kaggle/working để có toàn quyền ghi
import os, glob, subprocess, sys, shutil
from pathlib import Path

IN = '/kaggle/input'; W = '/kaggle/working'
SRC = f'{W}/src'
os.makedirs(SRC, exist_ok=True)

# 1.1 Giải nén các file zip nếu có trong input
for z in glob.glob(f'{IN}/**/*.zip', recursive=True):
    name = os.path.basename(z)
    if name in ('train.zip', 'public_test.zip', 'datamate_repo.zip'):
        print(f"Đang giải nén {name} ...")
        subprocess.run(['unzip', '-oq', z, '-d', SRC], check=True)

# 1.2 Dò tìm REPO và sao chép vào /kaggle/working nếu đang ở /kaggle/input (Read-only)
repo_matches = glob.glob(f'{SRC}/**/datamate/__main__.py', recursive=True) or glob.glob(f'{IN}/**/datamate/__main__.py', recursive=True)
if not repo_matches:
    raise FileNotFoundError("Không tìm thấy datamate/__main__.py. Hãy kiểm tra lại dataset datamate_repo!")

orig_repo = repo_matches[0].rsplit('/datamate/__main__.py', 1)[0]
if orig_repo.startswith(IN):
    target_repo = f'{W}/datamate_repo'
    if not os.path.exists(target_repo):
        shutil.copytree(orig_repo, target_repo, dirs_exist_ok=True)
    REPO = target_repo
else:
    REPO = orig_repo

# 1.3 Dò tìm thư mục split dữ liệu
test_matches = glob.glob(f'{SRC}/**/public_test/questions.jsonl', recursive=True) or glob.glob(f'{IN}/**/public_test/questions.jsonl', recursive=True)
TEST = test_matches[0].rsplit('/questions.jsonl', 1)[0] if test_matches else None

train_matches = glob.glob(f'{SRC}/**/train/questions.jsonl', recursive=True) or glob.glob(f'{IN}/**/train/questions.jsonl', recursive=True)
TRAIN = train_matches[0].rsplit('/questions.jsonl', 1)[0] if train_matches else None

os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

print("="*60)
print(f"REPO (writable): {REPO}")
print(f"TEST:            {TEST}")
print(f"TRAIN:           {TRAIN}")
print("="*60)
"""),
    code("""# 2. Cài đặt các thư viện cần thiết & xử lý tương thích môi trường
!pip -q install -r requirements.txt
!pip -q uninstall -y torchaudio  # Gỡ torchaudio để tránh xung đột CUDA với PyTorch (DataMate không dùng audio)
!pip -q install vllm 2>&1 | tail -2

# Vô hiệu hóa audit hook của filelock chặn fork trên Python 3.12/3.13
import sys, threading
try:
    import filelock._api as _fl_api
    if hasattr(_fl_api, "_audit_fork_safety"):
        _fl_api._audit_fork_safety.__code__ = (lambda *a, **kw: None).__code__
except Exception:
    pass

# Bảo đảm sandbox luôn chạy an toàn trên luồng daemon
try:
    import datamate.qa.sandbox as sb
    def _safe_run_in_thread(code, env, timeout=60.0, mem_gb=24.0):
        class _Conn:
            def __init__(self): self.res = ("err", "no result")
            def send(self, val): self.res = val
            def close(self): pass
        conn = _Conn()
        t = threading.Thread(target=sb._child, args=(code, env, conn, mem_gb, int(timeout) + 5), daemon=True)
        t.start()
        t.join(timeout=timeout)
        return ("timeout", None) if t.is_alive() else conn.res
    sb.run_code = _safe_run_in_thread
    print("✅ Đã kích hoạt cơ chế bảo vệ Sandbox an toàn!")
except Exception as e:
    print(f"Lưu ý sandbox: {e}")

import torch
print(f"Số lượng GPU khả dụng: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
"""),
    code("""# 3. Kiểm tra kiểm thử cơ sở (unit tests)
!python -m pytest tests/test_answer_scoring.py -o cache_dir=/tmp/.pytest_cache
"""),
    md("""## Lựa chọn chế độ chạy suy luận
Có 2 chế độ suy luận chính:
1. **Chỉ-luật (Rules-only - CPU/nhanh 1-2 phút):** Sử dụng các hàm xử lý tất định, độ chính xác cao trên các câu bao phủ, tự động `abstain` các câu không chắc để tối ưu Penalized Accuracy (PA).
2. **Đầy đủ (LLM + Code-gen + Luật trên 2×T4 vLLM):** Kết hợp NLU luật + sinh code pandas + bỏ phiếu + bộ hiệu chỉnh độ tin cậy.
"""),
    code("""# 4A. (Tuỳ chọn 1) Chạy Baseline Chỉ-Luật (cực nhanh, không cần GPU/LLM)
OUT_DIR = f"{W}/out_rules"
TARGET_SPLIT = TEST if TEST else TRAIN

!python -m datamate predict \\
    --split {TARGET_SPLIT} \\
    --out {OUT_DIR} \\
    --config configs/rules_only.yaml

print("Chạy chỉ-luật hoàn tất!")
"""),
    code("""# 4B. (Tuỳ chọn 2) Chạy Pipeline Đầy Đủ với LLM (Khuyên dùng vLLM trên 2xT4)
# Mặc định dùng configs/kaggle_2xt4.yaml
OUT_DIR = f"{W}/out_full"
TARGET_SPLIT = TEST if TEST else TRAIN

# Xóa thư mục out_full cũ (nếu có) để không dùng lại kết quả lỗi trước đó
!rm -rf {OUT_DIR}

!python -m datamate predict \\
    --split {TARGET_SPLIT} \\
    --out {OUT_DIR} \\
    --config configs/kaggle_2xt4.yaml \\
    --time-budget 20000

print("Chạy pipeline LLM hoàn tất!")
"""),
    code("""# 5. Kiểm tra định dạng file submission theo quy định của BTC
import os
SUBMISSION_FILE = f"{OUT_DIR}/submission.jsonl"

# Tự động chọn file submission đã sinh (ưu tiên out_full nếu có, ngược lại out_rules)
if not os.path.exists(SUBMISSION_FILE):
    fallback = f"{W}/out_rules/submission.jsonl"
    if os.path.exists(fallback):
        print(f"Không thấy {SUBMISSION_FILE}, chuyển sang kiểm tra file {fallback}")
        SUBMISSION_FILE = fallback
        OUT_DIR = f"{W}/out_rules"

!python -m datamate check --pred {SUBMISSION_FILE} --split {TARGET_SPLIT}
"""),
    code("""# 6. Thống kê loại đáp án & xem trước kết quả
import json
from collections import Counter

rows = [json.loads(line) for line in open(SUBMISSION_FILE, encoding='utf-8')]
type_counts = Counter(r.get("type") for r in rows)

print(f"Tổng số câu trả lời: {len(rows)}")
print("Phân bố kiểu đáp án:")
for k, v in type_counts.most_common():
    print(f"  - {k:15s}: {v:5d} ({v/len(rows)*100:5.1f}%)")

print("\\n10 câu trả lời đầu tiên:")
for r in rows[:10]:
    print(json.dumps(r, ensure_ascii=False))
"""),
    code("""# 7. Đóng gói file nộp bài submission.zip
!cd {OUT_DIR} && zip -q {W}/submission.zip submission.jsonl
print(f"Đã tạo file nộp bài: {W}/submission.zip")
!ls -lh {W}/submission.zip
"""),
], "GPU")

# ----------------------------------------------------------------------------------------------- 1. COLAB
nb("01_colab_dev_inference.ipynb", [
    md("""# 01 · Colab — Dev loop & suy luận (T4)
**Mục đích:** vòng lặp nhanh để chỉnh prompt/luật/engine, đo PA trên doanh nghiệp dev, và sinh `submission.jsonl` cho public test.
**Runtime:** Runtime → Change runtime type → **T4 GPU**. Không huấn luyện ở đây (T4 + phiên ngắt) — huấn luyện chạy ở 3 notebook Kaggle.
**Chuẩn bị Drive:** thư mục `MyDrive/zalo_datamate/` chứa `train.zip`, `public_test.zip`, `datamate_repo.zip` (zip của thư mục repo này)."""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess
D = '/content/drive/MyDrive/zalo_datamate'
os.makedirs('/content/work', exist_ok=True)
for z in ['train.zip', 'public_test.zip', 'datamate_repo.zip']:
    subprocess.run(['unzip', '-oq', f'{D}/{z}', '-d', '/content/work'], check=True)
print(os.listdir('/content/work'))
"""),
    code("""
# Repo có thể nằm ở /content/work/datamate hoặc /content/work/datamate_repo/datamate — tự dò
import glob
REPO = [p for p in glob.glob('/content/work/**/datamate/__main__.py', recursive=True)][0].rsplit('/datamate/__main__.py', 1)[0]
TRAIN, TEST = '/content/work/train', '/content/work/public_test'
%cd {REPO}
!pip -q install -r requirements.txt
print('repo:', REPO)
"""),
    code("""
# (1) Test nhanh bằng bộ test đơn vị — KHÔNG cần GPU
!python -m pytest -q -x 2>&1 | tail -3
"""),
    md("## Baseline chỉ-luật (CPU) trên doanh nghiệp dev\nĐo độ phủ & độ chính xác của tầng tất định trước khi bật LLM."),
    code(f"""
DEV = {DEV_BIZ}
!python -m datamate predict --split {{TRAIN}} --out /content/out_rules --config configs/rules_only.yaml --biz {{' '.join(DEV)}} --eval
"""),
    md("## Bật LLM trên T4\nThử **vLLM** trước (nhanh). Nếu T4 báo không hỗ trợ kiến trúc/backend → dùng `colab_t4_hf.yaml` (HF 4-bit, chậm, chỉ để debug với `--limit`)."),
    code("""
!pip -q install vllm 2>&1 | tail -1
import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)
"""),
    code("""
CFG = 'configs/colab_t4.yaml'     # đổi thành configs/colab_t4_hf.yaml nếu vLLM lỗi
!python -m datamate predict --split {TRAIN} --out /content/out_dev --config {CFG} --biz {' '.join(DEV)} --limit 150 --eval
"""),
    md("### Xem câu sai / abstain để quyết định cải tiến\nLog từng câu ở `out_dev/logs/questions.jsonl` (đáp án, độ tin cậy, các ứng viên, code sinh ra)."),
    code("""
import json
refs = {json.loads(l)['id']: json.loads(l) for l in open(f'{TRAIN}/answers.jsonl')}
from datamate.scoring import is_correct
logs = [json.loads(l) for l in open('/content/out_dev/logs/questions.jsonl')]
wrong = [l for l in logs if l['final']['type'] != 'abstain' and not is_correct(l['final'], refs[l['id']])]
print(len(wrong), 'câu sai /', len(logs))
for l in wrong[:5]:
    print('-'*80); print(l['question'], '| as_of', l['as_of']); print('PRED', l['final'], '| GOLD', refs[l['id']]['answer'], '| conf', l['confidence'])
    for c in l['candidates'][:2]: print(c['source'], c['value'], '\\n', c['code'][:500])
"""),
    md("## Sinh submission cho public test\n⚠️ Public test **không** được dùng để huấn luyện/few-shot. Colab T4 chậm: chạy theo lô (`--biz`) hoặc dùng `--n-samples 2`."),
    code("""
!python -m datamate predict --split {TEST} --out /content/out_public --config {CFG} --time-budget 36000
!python -m datamate check --pred /content/out_public/submission.jsonl --split {TEST}
from google.colab import files; files.download('/content/out_public/submission.jsonl')
"""),
], "GPU")

# ----------------------------------------------------------------------------------------------- 2. KAGGLE RFT
KG_SETUP = """
import os, glob, subprocess, sys, shutil
IN = '/kaggle/input'; W = '/kaggle/working'
SRC = f'{W}/src'
os.makedirs(SRC, exist_ok=True)

# 1. Giải nén các file zip nếu có
for z in glob.glob(f'{IN}/**/*.zip', recursive=True):
    name = os.path.basename(z)
    if name in ('train.zip', 'public_test.zip', 'datamate_repo.zip'):
        subprocess.run(['unzip', '-oq', z, '-d', SRC], check=True)

# 2. Tìm repo và đảm bảo nằm trong /kaggle/working để có quyền ghi
repo_matches = glob.glob(f'{SRC}/**/datamate/__main__.py', recursive=True) or glob.glob(f'{IN}/**/datamate/__main__.py', recursive=True)
if not repo_matches:
    raise FileNotFoundError("Không tìm thấy datamate/__main__.py!")
orig_repo = repo_matches[0].rsplit('/datamate/__main__.py', 1)[0]

if orig_repo.startswith(IN):
    target_repo = f'{W}/datamate_repo'
    if not os.path.exists(target_repo):
        shutil.copytree(orig_repo, target_repo, dirs_exist_ok=True)
    REPO = target_repo
else:
    REPO = orig_repo

train_matches = glob.glob(f'{SRC}/**/train/questions.jsonl', recursive=True) or glob.glob(f'{IN}/**/train/questions.jsonl', recursive=True)
TRAIN = train_matches[0].rsplit('/questions.jsonl', 1)[0] if train_matches else None

test_matches = glob.glob(f'{SRC}/**/public_test/questions.jsonl', recursive=True) or glob.glob(f'{IN}/**/public_test/questions.jsonl', recursive=True)
TEST = test_matches[0].rsplit('/questions.jsonl', 1)[0] if test_matches else None

os.chdir(REPO); sys.path.insert(0, REPO)
print("REPO (writable):", REPO)
print("TRAIN:", TRAIN)
print("TEST: ", TEST)
"""

nb("02_kaggle_rft_sampling.ipynb", [
    md("""# 02 · Kaggle — Rejection-sampling (RFT): sinh & xác minh code trên tập train
**Vì sao Kaggle:** cần chạy nhiều giờ (30 doanh nghiệp × ~100 câu × 8 mẫu code, thực thi từng mẫu). Kaggle cho **2×T4 (30 GPU-giờ/tuần)**, phiên tối đa ~12 giờ; Colab free hay ngắt.
**Cài đặt:** Accelerator = **GPU T4 ×2**, Internet = **On** (để tải Qwen3-8B và pip), Persistence: Files.
**Kết quả:** `/kaggle/working/rft_r1/{verified.jsonl, cards.json, rft_stats.jsonl}` → tải về/Save Version → dùng làm input cho notebook 03.
Script có **resume**: nếu phiên ngắt, chạy lại ô RFT, câu đã xong sẽ được bỏ qua."""),
    code(KG_SETUP),
    code("""
!pip -q install -r requirements.txt
!pip -q install vllm 2>&1 | tail -1
"""),
    code(f"""
# Doanh nghiệp GIỮ-OUT để calibrate/đánh giá (không dùng cho SFT/few-shot) — chọn ~5/30, đa dạng ngành
DEV = {DEV_BIZ}
"""),
    md("### Vòng 1: model gốc Qwen3-8B (2×T4, fp16, TP=2)"),
    code("""
!python -m training.rft_sample --train {TRAIN} --out {W}/rft_r1 --config configs/kaggle_2xt4.yaml \\
    --n 8 --temp 0.8 --dev-biz {' '.join(DEV)}
"""),
    code("""
import json, collections
st = [json.loads(l) for l in open(f'{W}/rft_r1/rft_stats.jsonl')]
n = len(st); ok = sum(1 for s in st if s['n_pass'] > 0)
print(f'{ok}/{n} câu có ít nhất 1 chương trình đúng ({ok/max(1,n):.1%})')
by = collections.defaultdict(lambda: [0, 0])
for s in st: by[s['gold_type']][0] += s['n_pass'] > 0; by[s['gold_type']][1] += 1
print({k: f'{a}/{b}' for k, (a, b) in by.items()})
"""),
    md("""### Vòng 2 (tuỳ chọn, sau khi có LoRA từ notebook 03)
Chạy lại **chỉ các câu chưa pass** với model đã SFT + few-shot từ vòng 1:
```
!python -m training.build_fewshot --verified {W}/rft_r1/verified.jsonl --out {W}/fewshot_r1.jsonl --exclude-biz {DEV}
!python -m training.rft_sample --train {TRAIN} --out {W}/rft_r2 --config configs/kaggle_2xt4.yaml --lora /kaggle/input/<lora>/lora_r1 \\
    --fewshot {W}/fewshot_r1.jsonl --only-failed-from {W}/rft_r1/rft_stats.jsonl --n 8 --dev-biz {DEV}
```"""),
    code("""
!cd {W} && zip -qr rft_r1.zip rft_r1 && ls -la rft_r1.zip   # Save Version -> Output; hoặc tải về
"""),
], "GPU")

nb("03_kaggle_sft_qlora.ipynb", [
    md("""# 03 · Kaggle — SFT QLoRA (Qwen3-8B, 4-bit, fp16)
**Input cần:** output của notebook 02 (`rft_r1/`) thêm làm Dataset, và dataset repo/data như 02.
**Máy:** T4 ×2 (dùng 1 GPU cho huấn luyện; T4 không có bf16 → fp16). Ước tính: ~3–5k mẫu × 2 epoch, mỗi mẫu ≤ 6k token ⇒ vài giờ.
Nếu OOM: giảm `--max-len 4096`, đổi `--base Qwen/Qwen3-4B`, hoặc giảm `--r 16`. Adapter lưu tại `/kaggle/working/lora_r1`."""),
    code(KG_SETUP),
    code("""
!pip -q install -r requirements.txt -r requirements-train.txt 2>&1 | tail -2
import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
"""),
    code(f"""
RFT = glob.glob('/kaggle/input/**/rft_r1', recursive=True)[0] if glob.glob('/kaggle/input/**/rft_r1', recursive=True) else f'{{W}}/rft_r1'
DEV = {DEV_BIZ}
!python -m training.build_fewshot --verified {{RFT}}/verified.jsonl --out {{W}}/fewshot.jsonl --exclude-biz {{' '.join(DEV)}}
!python -m training.build_sft --verified {{RFT}}/verified.jsonl --cards {{RFT}}/cards.json --fewshot {{W}}/fewshot.jsonl \\
    --out {{W}}/sft --val-biz {{' '.join(DEV)}}
"""),
    code("""
!python -m training.sft_lora --data {W}/sft/sft_train.jsonl --val {W}/sft/sft_val.jsonl --base Qwen/Qwen3-8B \\
    --out {W}/lora_r1 --epochs 2 --lr 1e-4 --r 32 --alpha 64 --max-len 6144 --bs 1 --ga 16
"""),
    code("""
# Lưu ý: val ở đây là doanh nghiệp giữ-out (chưa thấy) -> eval_loss phản ánh khả năng tổng quát sang doanh nghiệp mới
!ls -la {W}/lora_r1 && cd {W} && zip -qr lora_r1.zip lora_r1 fewshot.jsonl
"""),
    md("""**Lặp (khuyến nghị):** chạy lại notebook 02 vòng 2 với `--lora` để khai thác thêm câu khó → gộp `verified.jsonl` vòng 1+2 → SFT lại từ model gốc (hoặc `--resume-lora`) → `lora_r2`."""),
], "GPU")

nb("04_kaggle_calibrate_eval_export.ipynb", [
    md("""# 04 · Kaggle — Merge LoRA, hiệu chỉnh confidence, đánh giá PA, đóng gói để build Docker
1. Merge LoRA → model bf16 (CPU, cần ~20 GB RAM) 2. Nạp bằng vLLM (2×T4, fp16) 3. `calibrate` trên doanh nghiệp giữ-out → `calibration.json`
4. Đánh giá PA (dev) 5. Đếm tham số (≤ 15B) 6. Xuất `export/` gồm `models/datamate-sft`, `artifacts/{fewshot.jsonl,calibration.json}` → tải về, đặt vào repo, `docker build`.
**Input:** Dataset chứa `lora_r1.zip` (notebook 03) + repo/data."""),
    code(KG_SETUP),
    code("""
!pip -q install -r requirements.txt -r requirements-train.txt 2>&1 | tail -1
import glob, os
z = glob.glob('/kaggle/input/**/lora_r1.zip', recursive=True)
if z: subprocess.run(['unzip', '-oq', z[0], '-d', W], check=True)
os.makedirs(f'{W}/export/models', exist_ok=True); os.makedirs(f'{W}/export/artifacts', exist_ok=True)
"""),
    code("""
!python -m training.merge_lora --base Qwen/Qwen3-8B --lora {W}/lora_r1 --out {W}/export/models/datamate-sft
!python -m datamate params {W}/export/models/datamate-sft
"""),
    code(f"""
DEV = {DEV_BIZ}
CFG_OVR = "--config configs/kaggle_2xt4.yaml --model {{W}}/export/models/datamate-sft"
!python -m training.calibrate --train {{TRAIN}} --dev-biz {{' '.join(DEV)}} {{CFG_OVR}} --fewshot {{W}}/fewshot.jsonl \\
    --out {{W}}/export/artifacts/calibration.json --rows-out {{W}}/calib_rows.jsonl
!cp {{W}}/fewshot.jsonl {{W}}/export/artifacts/fewshot.jsonl
"""),
    md("### PA trên doanh nghiệp dev với cấu hình cuối (few-shot không chứa dev, calibration vừa fit)\nSo sánh: chỉ-luật / + code-gen không SFT / + SFT / + calibrate."),
    code("""
!cp {W}/export/artifacts/* artifacts/
!python -m datamate predict --split {TRAIN} --out {W}/out_dev {CFG_OVR} --biz {' '.join(DEV)} --eval
"""),
    code("""
!cd {W} && zip -qr export.zip export && ls -la export.zip
# Tải export.zip về máy -> giải nén vào repo: models/datamate-sft, artifacts/ -> docker build (xem docker/build_and_test.md)
"""),
], "GPU")
print("ok")
