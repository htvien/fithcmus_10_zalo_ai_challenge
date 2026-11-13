#!/usr/bin/env bash
# DataMate entry point: /data -> /result/submission.jsonl + /result/logs/.  No arguments, no network.
set -uo pipefail
CODE="${CODE:-$(cd "$(dirname "$0")" && pwd)}"
DATA="${1:-/data}"
OUT="${2:-/result}"
if [[ "$OUT" == *.jsonl ]]; then
    OUT="$(dirname "$OUT")"
fi
mkdir -p "$OUT/logs"
export PYTHONPATH="$CODE/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
       TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 TMPDIR=/tmp VLLM_USE_FLASHINFER_SAMPLER=0
T0=$(date +%s)
{
  echo "start $(date -Is)"; nvidia-smi 2>&1 || echo "nvidia-smi unavailable"
  nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,compute_cap --format=csv 2>&1 || true
  nvidia-smi topo -m 2>&1 || true; nvidia-smi topo -p2p r 2>&1 || true
  python -c "import torch,vllm;print('torch',torch.__version__,'cuda',torch.version.cuda,'vllm',vllm.__version__,'gpus',torch.cuda.device_count())" 2>&1 || true
} > "$OUT/logs/gpu_info.txt"
# NCCL P2P: disable only if the GPU pair reports no peer-to-peer read access (guideline §9 step 4)
# any GPU pair without peer access (matrix rows only, not the legend) -> disable P2P for every pair
if nvidia-smi topo -p2p r 2>/dev/null | grep -E "^[[:space:]]*GPU[0-9]+" | grep -Eq "[[:space:]](NS|CNS|TNS)([[:space:]]|$)"; then
  export NCCL_P2P_DISABLE=1; echo "NCCL_P2P_DISABLE=1 (no P2P)" >> "$OUT/logs/gpu_info.txt"
else
  echo "P2P reported available; NCCL defaults kept" >> "$OUT/logs/gpu_info.txt"
fi
CFG="$CODE/configs/model_config.yaml,$CODE/configs/runtime_config.yaml,$CODE/configs/inference_config.yaml"
rc=1
for PROFILE in 0 1 2; do
  echo "profile $PROFILE start $(date -Is)" >> "$OUT/logs/predict_sh.log"
  python -m datamate.run --data "$DATA" --out "$OUT" --config "$CFG" --profile "$PROFILE" --strict-llm \
      >> "$OUT/logs/predict_sh.log" 2>&1
  rc=$?
  echo "profile $PROFILE exit $rc $(date -Is)" >> "$OUT/logs/predict_sh.log"
  if [ "$rc" -ne 3 ]; then break; fi       # 3 = model failed to load before any answer: try next profile
done
# never leave the run without a submission covering every question
if [ ! -s "$OUT/submission.jsonl" ]; then
  python - "$DATA" "$OUT" <<'PY'
import json, sys
d, o = sys.argv[1], sys.argv[2]
with open(f"{o}/submission.jsonl", "w") as f:
    for l in open(f"{d}/questions.jsonl"):
        if l.strip():
            f.write(json.dumps({"id": json.loads(l)["id"], "type": "abstain"}) + "\n")
PY
fi
echo "total_seconds $(( $(date +%s) - T0 ))" >> "$OUT/logs/predict_sh.log"
exit $rc
