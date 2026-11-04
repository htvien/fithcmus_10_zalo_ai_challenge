"""Lớp trừu tượng LLM: cùng một API cho vLLM offline (Docker/Kaggle/Colab), HF transformers (dự phòng) và
server OpenAI-compatible (dev). Mọi backend CHẠY CỤC BỘ — luật cuộc thi cấm gọi API thương mại.

Ràng buộc cuộc thi: tổng tham số mọi model dùng lúc suy luận <= 15B (MoE tính đủ). Chạy `scripts/count_params.py`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional, Protocol

# Tắt FlashInfer sampler và V1 engine để tránh lỗi trên T4 (CC 7.5 < 8) và đảm bảo tính tất định
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_V1", "0")

Messages = list[dict]   # [{"role": "system"|"user"|"assistant", "content": str}]


@dataclass
class GenParams:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    n: int = 1
    seed: int = 0
    json_schema: Optional[dict] = None     # nếu backend hỗ trợ: ép đầu ra đúng JSON schema (guided decoding)
    stop: list = field(default_factory=list)
    enable_thinking: bool = False          # Qwen3: tắt "thinking" cho JSON/plan để nhanh & tất định


class LLM(Protocol):
    def chat(self, batch: list[Messages], p: GenParams) -> list[list[str]]: ...


class NullLLM:
    """Chế độ không-LLM: pipeline chỉ dùng NLU luật. Dùng cho test và làm lưới an toàn."""
    def __init__(self):
        self.runtime_meta = {"dtype": "none", "gpu_count": 0, "vllm_version": "none", "torch_version": "none", "seed": 0, "max_model_len": 0}
        self.last_gen_meta = []

    def chat(self, batch, p):
        self.last_gen_meta = [{"prompt_tokens": 0, "finish_reason": "none"} for _ in batch]
        return [[] for _ in batch]


class VLLMBackend:
    """vLLM offline. Chú ý API đổi giữa các phiên bản (guided_decoding -> structured_outputs): đã bọc try/except."""

    def __init__(self, model: str, *, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.90,
                 max_model_len: int = 8192, dtype: str = "auto", quantization: Optional[str] = None,
                 enable_lora: bool = False, lora_path: Optional[str] = None, seed: int = 0,
                 attention_backend: Optional[str] = None, enforce_eager: Optional[bool] = None, **kw):
        import sys
        try:
            import torchaudio  # noqa
        except Exception:
            sys.modules["torchaudio"] = None
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        os.environ["VLLM_USE_V1"] = "0"

        # Tự động nhận diện backend attention & dtype tường minh theo GPU:
        # Turing sm_75 (GTX 1650, T4, RTX 2080) có compute capability 7.5 (< 8) không hỗ trợ FlashAttention-2 (FA2)
        try:
            import torch
            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability()
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if cap[0] < 8:
                    if attention_backend:
                        selected_backend = attention_backend
                    elif "VLLM_ATTENTION_BACKEND" in os.environ:
                        selected_backend = os.environ["VLLM_ATTENTION_BACKEND"]
                    else:
                        # Trên Windows ưu tiên TORCH_SDPA hoặc XFORMERS; trên Linux XFORMERS hoặc TRITON_ATTN
                        if sys.platform == "win32":
                            try:
                                import xformers  # noqa
                                selected_backend = "XFORMERS"
                            except ImportError:
                                selected_backend = "TORCH_SDPA"
                        else:
                            try:
                                import xformers  # noqa
                                selected_backend = "XFORMERS"
                            except ImportError:
                                selected_backend = "TRITON_ATTN"

                    os.environ["VLLM_ATTENTION_BACKEND"] = selected_backend

                    if dtype in ("auto", "half"):
                        dtype = "float16"

                    # Trên card VRAM nhỏ như GTX 1650 (4GB), tự động bật enforce_eager=True để tránh OOM do CUDA graphs
                    if enforce_eager is None and vram_gb <= 6.0:
                        enforce_eager = True
                else:
                    if dtype in ("auto", "half"):
                        dtype = "bfloat16"
            else:
                if dtype in ("auto", "half"):
                    dtype = "float32"
        except Exception:
            if dtype in ("auto", "half"):
                dtype = "float16"

        from vllm import LLM as _LLM   # import muộn để repo import được khi chưa cài vllm
        self._lora = None
        self.max_model_len = max_model_len
        self.seed = seed
        self.last_gen_meta = []
        args = dict(model=model, tensor_parallel_size=tensor_parallel_size, gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len, dtype=dtype, seed=seed, trust_remote_code=True, enable_prefix_caching=True)
        if enforce_eager is not None:
            args["enforce_eager"] = enforce_eager
        if quantization:
            args["quantization"] = quantization
        if enable_lora:
            args["enable_lora"] = True
        args.update(kw)
        self.llm = _LLM(**args)
        self.tok = self.llm.get_tokenizer()
        if lora_path:
            from vllm.lora.request import LoRARequest
            self._lora = LoRARequest("sft", 1, lora_path)

        import torch
        import vllm
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "none"
        self.runtime_meta = {
            "dtype": str(dtype),
            "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
            "gpu_name": gpu_name,
            "cuda_version": getattr(torch.version, "cuda", "none"),
            "vllm_version": getattr(vllm, "__version__", "unknown"),
            "torch_version": getattr(torch, "__version__", "unknown"),
            "seed": seed,
            "max_model_len": max_model_len,
        }

    def _render(self, msgs: Messages, think: bool) -> str:
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def chat(self, batch, p: GenParams):
        from vllm import SamplingParams
        kw = dict(temperature=p.temperature, top_p=p.top_p, max_tokens=p.max_tokens, n=p.n, seed=p.seed, stop=p.stop or None)
        sp = None
        if p.json_schema:
            for ctor in ("StructuredOutputsParams", "GuidedDecodingParams"):
                try:
                    mod = __import__("vllm.sampling_params", fromlist=[ctor])
                    g = getattr(mod, ctor)(json=p.json_schema)
                    key = "structured_outputs" if ctor.startswith("Structured") else "guided_decoding"
                    sp = SamplingParams(**kw, **{key: g})
                    break
                except Exception:
                    sp = None
        sp = sp or SamplingParams(**kw)
        prompts = [self._render(m, p.enable_thinking) for m in batch]

        # Kiểm tra và xử lý lỗi vượt max_model_len (Yêu cầu 3)
        res_texts: list[list[str]] = [[] for _ in prompts]
        self.last_gen_meta = []
        valid_prompts = []
        valid_indices = []

        for idx, prompt in enumerate(prompts):
            try:
                tok_len = len(self.tok.encode(prompt))
            except Exception:
                tok_len = len(prompt) // 4
            if tok_len > self.max_model_len:
                # Vượt context length: tạo mã tự abstain có lý do rõ ràng, ghi log lỗi
                fallback = f"ANSWER = dm.abstain('prompt length {tok_len} exceeds max_model_len {self.max_model_len}')"
                res_texts[idx] = [f"```python\n{fallback}\n```"] * p.n
                self.last_gen_meta.append({
                    "prompt_tokens": tok_len,
                    "finish_reason": "length_overflow",
                    "error": f"prompt tokens {tok_len} > {self.max_model_len}"
                })
            else:
                valid_prompts.append(prompt)
                valid_indices.append(idx)

        if valid_prompts:
            outs = self.llm.generate(valid_prompts, sp, lora_request=self._lora, use_tqdm=False)
            for v_idx, o in zip(valid_indices, outs):
                res_texts[v_idx] = [c.text for c in o.outputs]
                p_tokens = len(o.prompt_token_ids) if hasattr(o, "prompt_token_ids") and o.prompt_token_ids else len(valid_prompts[v_idx]) // 4
                f_reason = o.outputs[0].finish_reason if o.outputs else "stop"
                self.last_gen_meta.append({
                    "prompt_tokens": p_tokens,
                    "finish_reason": f_reason
                })

        return res_texts


class HFBackend:
    """Dự phòng chậm (transformers.generate) — dùng khi vLLM không chạy được (vd GPU Turing/T4 không hỗ trợ)."""

    def __init__(self, model: str, *, load_in_4bit: bool = False, lora_path: Optional[str] = None, device_map="auto", attn_implementation: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.tok.padding_side = "left"

        # Tương thích Turing CC 7.5 (GTX 1650 / T4):
        # Tránh flash_attention_2 (yêu cầu CC >= 8.0). Sử dụng 'sdpa' (PyTorch native) hoặc 'eager'.
        if attn_implementation is None:
            if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
                attn_implementation = "sdpa"
            else:
                attn_implementation = "eager"

        # Tự động chọn dtype phù hợp
        dtype = torch.float16
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            if major >= 8 and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16

        kw = dict(
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
        )
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                           bnb_4bit_quant_type="nf4")
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        if lora_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()

    def chat(self, batch, p: GenParams):
        import torch
        outs = []
        for i in range(0, len(batch), 8):
            chunk = batch[i:i + 8]
            texts = []
            for m in chunk:
                try:
                    texts.append(self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                              enable_thinking=p.enable_thinking))
                except TypeError:
                    texts.append(self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=p.max_tokens, do_sample=p.temperature > 0,
                                        temperature=max(p.temperature, 1e-5), top_p=p.top_p, num_return_sequences=p.n)
            dec = self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j in range(len(chunk)):
                outs.append(dec[j * p.n:(j + 1) * p.n])
        return outs


class OpenAICompatBackend:
    """Gọi server cục bộ `vllm serve` (http://localhost:8000/v1). CHỈ dùng khi dev; Docker nộp bài dùng VLLMBackend."""

    def __init__(self, base_url="http://localhost:8000/v1", model="default", api_key="EMPTY"):
        self.base_url, self.model, self.key = base_url.rstrip("/"), model, api_key

    def chat(self, batch, p: GenParams):
        import requests
        res = []
        for m in batch:
            body = {"model": self.model, "messages": m, "temperature": p.temperature, "max_tokens": p.max_tokens,
                    "n": p.n, "seed": p.seed, "chat_template_kwargs": {"enable_thinking": p.enable_thinking}}
            if p.json_schema:
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": p.json_schema}}
            r = requests.post(f"{self.base_url}/chat/completions", json=body, headers={"Authorization": f"Bearer {self.key}"},
                              timeout=600)
            r.raise_for_status()
            res.append([c["message"]["content"] for c in r.json()["choices"]])
        return res


def make_llm(cfg: dict) -> LLM:
    kind = cfg.get("backend", "none")
    if kind == "none":
        return NullLLM()
    if kind == "vllm":
        return VLLMBackend(**{k: v for k, v in cfg.items() if k != "backend"})
    if kind == "hf":
        return HFBackend(**{k: v for k, v in cfg.items() if k != "backend"})
    if kind == "openai":
        return OpenAICompatBackend(**{k: v for k, v in cfg.items() if k != "backend"})
    raise ValueError(kind)
