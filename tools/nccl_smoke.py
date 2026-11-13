"""2-GPU NCCL all-reduce correctness + bandwidth smoke test (torchrun --nproc_per_node=2)."""
import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl")
r = dist.get_rank(); torch.cuda.set_device(r)
x = torch.ones(64 * 2**20, device="cuda") * (r + 1)  # 256 MB fp32
dist.all_reduce(x); torch.cuda.synchronize()
ok = bool(torch.allclose(x, torch.full_like(x, 3.0)))
t0 = time.time()
for _ in range(10):
    dist.all_reduce(x)
torch.cuda.synchronize()
gbps = 10 * x.numel() * 4 / (time.time() - t0) / 1e9
if r == 0:
    print(f"allreduce ok={ok} algbw={gbps:.1f} GB/s P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE', 'unset')}")
dist.destroy_process_group()
