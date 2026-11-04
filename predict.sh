#!/usr/bin/env bash
# Đọc bộ test từ /data, ghi /result/submission.jsonl và /result/logs/ . Chạy offline.
#   docker run --rm --gpus all --network none -v <test_set>:/data:ro -v <out>:/result datamate:latest
set -uo pipefail
DATA="${DATA_DIR:-/data}"
OUT="${RESULT_DIR:-/result}"
CONFIG="${DATAMATE_CONFIG:-configs/docker.yaml}"
mkdir -p "$OUT/logs"
cd /app

# Tìm thư mục chứa questions.jsonl (hỗ trợ /data trực tiếp hoặc /data/<tên split>/)
SPLIT="$DATA"
if [ ! -f "$SPLIT/questions.jsonl" ]; then
  SPLIT="$(dirname "$(find "$DATA" -maxdepth 2 -name questions.jsonl | head -n1)")"
fi
[ -f "$SPLIT/questions.jsonl" ] || { echo "Không thấy questions.jsonl trong $DATA" >&2; exit 2; }
echo "[predict.sh] split=$SPLIT out=$OUT config=$CONFIG"; nvidia-smi -L 2>/dev/null || true

# 1) Pipeline đầy đủ (LLM + code-gen + bỏ phiếu). Ghi submission tăng dần, nên crash giữa chừng vẫn còn kết quả.
python3 -m datamate predict --split "$SPLIT" --out "$OUT" --config "$CONFIG"
RC=$?

# 2) Nếu LLM không nạp được (rc != 0 và chưa có dòng nào) -> lưới an toàn: chỉ-luật + abstain
if [ $RC -ne 0 ] && [ ! -s "$OUT/submission.jsonl" ]; then
  echo "[predict.sh] pipeline LLM lỗi (rc=$RC) -> chạy chế độ chỉ-luật" >&2
  python3 -m datamate predict --split "$SPLIT" --out "$OUT" --config configs/rules_only.yaml
fi

# 3) Kiểm tra định dạng (không làm hỏng kết quả nếu có cảnh báo)
python3 -m datamate check --pred "$OUT/submission.jsonl" --split "$SPLIT" || true
echo "[predict.sh] xong: $(wc -l < "$OUT/submission.jsonl") dòng"
