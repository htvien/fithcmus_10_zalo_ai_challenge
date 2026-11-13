"""Runtime plumbing: GPU layout policy, vLLM environment preparation, CPU worker count."""
import os

from datamate import gpu
from datamate.llm import prepare_runtime_env
from datamate.run import n_workers


def _info(p):
    return {"dir": p, "heads": 40, "kv_heads": 8, "dtype": "bfloat16", "quant": None, "weight_gib": 27.51,
            "arch": "Qwen3ForCausalLM"}


def _tp(gpus, **kw):
    cfg = {"path": "m", "tensor_parallel_size": "auto", "dtype": "auto", "quantization": "auto", **kw}
    return gpu.plan_layout(cfg, gpus)["tensor_parallel_size"]


def test_layout_uses_all_valid_gpus(monkeypatch):
    monkeypatch.setattr(gpu, "model_info", _info)
    l4 = [{"index": i, "name": "NVIDIA L4", "mem_gib": 22.49, "cc": 8.9} for i in range(4)]
    g5090 = [{"index": i, "name": "RTX 5090", "mem_gib": 31.4, "cc": 12.0} for i in range(2)]
    assert _tp(l4) == 4                          # default policy max: no idle GPUs on 4 x L4
    assert _tp(l4, parallel_policy="min") == 2
    assert _tp(g5090) == 2                        # reference hardware unchanged
    assert _tp(l4[:3]) == 2                       # 3 GPUs: 40/8 heads are not divisible by 3


def test_runtime_env_disables_flashinfer_sampler(monkeypatch):
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    notes = prepare_runtime_env()
    assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0" and "libcuda" in notes
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")   # an explicit setting is respected
    assert prepare_runtime_env()["VLLM_USE_FLASHINFER_SAMPLER"] == "1"


def test_n_workers():
    assert n_workers(1, 30) == 1
    assert n_workers("auto", 1) == 1
    assert 1 <= n_workers("auto", 30) <= 16
    assert n_workers(64, 5) == 5
