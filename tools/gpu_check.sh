#!/usr/bin/env bash
# GPU topology / P2P / NCCL diagnostics for the 2 x RTX 5090 target. Output -> deployment/gpu_check_<host>.txt
set -uo pipefail
OUT=${1:-deployment/gpu_check_$(hostname).txt}
{
echo "== date"; date -Is
echo "== nvidia-smi"; nvidia-smi
echo "== GPUs"; nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,compute_cap,pcie.link.gen.max,pcie.link.width.max --format=csv
echo "== topology"; nvidia-smi topo -m
echo "== P2P read"; nvidia-smi topo -p2p r
echo "== P2P write"; nvidia-smi topo -p2p w
echo "== torch"; python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i); print(i, p.name, p.major, p.minor, round(p.total_memory / 2**30, 1), "GiB")
if torch.cuda.device_count() >= 2:
    print("can_access_peer 0->1", torch.cuda.can_device_access_peer(0, 1), "1->0", torch.cuda.can_device_access_peer(1, 0))
PY
echo "== NCCL all-reduce smoke (P2P default, then P2P disabled)"
for P2P in default 1; do
  if [ "$P2P" = 1 ]; then export NCCL_P2P_DISABLE=1; else unset NCCL_P2P_DISABLE; fi
  NCCL_DEBUG=INFO timeout 120 torchrun --nproc_per_node=2 tools/nccl_smoke.py 2>&1 | grep -E "NCCL INFO (Channel|Using|P2P|SHM|NET)|allreduce|ERROR|WARN" | head -40
  echo "-- exit=$? (NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-unset})"
done
} > "$OUT" 2>&1
echo "wrote $OUT"
