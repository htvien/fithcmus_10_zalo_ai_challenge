"""LLM backends with one interface: generate(list of chat messages, json_schema) -> list of results.

  vllm      in-process vLLM engine (production, offline, tensor parallel) - vLLM 0.10.1.1 API
  openai    an OpenAI-compatible server (e.g. `vllm serve` on a Kaggle/rented GPU box, for experiments)
  replay    cached responses keyed by prompt hash (unit tests, offline re-scoring)
  none      no model: the hybrid planner falls back to the rule planner only

Decoding is fixed and greedy (temperature 0, fixed seed) for reproducibility (Rule 8).
Each result: {"text": str, "reasoning": str | None, "error": str | None}."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time


def _key(messages, schema, thinking=None) -> str:
    payload = [messages, schema] if not thinking else [messages, schema, "thinking"]
    h = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def split_reasoning(text: str):
    """Qwen3 may emit <think>...</think>; keep both parts verbatim for the logs.
    A thinking block cut by max_tokens has no answer: return ("", reasoning)."""
    if text and "</think>" in text:
        a = text.index("<think>") + len("<think>") if "<think>" in text else 0
        b = text.index("</think>")
        return text[b + len("</think>"):].strip(), text[a:b]
    if text and "<think>" in text:
        return "", text[text.index("<think>") + len("<think>"):]
    return text, None


class Backend:
    name = "none"

    def generate(self, batch: list[list[dict]], schema: dict | None, max_tokens: int = 512,
                 thinking: bool = False) -> list[dict]:
        return [{"text": "", "reasoning": None, "error": "no backend"} for _ in batch]


def prepare_runtime_env() -> dict:
    """Make vLLM start on images that ship only the driver's libcuda.so.1 (Kaggle, some Docker hosts).

    1. VLLM_USE_FLASHINFER_SAMPLER=0. Decoding is greedy, so FlashInfer's top-k/top-p sampler is never needed.
       In vLLM 0.26 it is on by default and JIT-compiles a kernel at start-up. That link step (`-lcuda`) failed
       on Kaggle with "cannot find -lcuda" and killed the engine.
    2. If no unversioned libcuda.so is on the linker path, symlink the driver's libcuda.so.1 into a temp dir
       and prepend it to LIBRARY_PATH, so any other JIT kernel can still link.
    Must run before vLLM spawns its workers; they inherit the environment. Returns what was done (logged)."""
    import glob
    import subprocess
    import tempfile
    notes = {}
    if "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ:
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    notes["VLLM_USE_FLASHINFER_SAMPLER"] = os.environ["VLLM_USE_FLASHINFER_SAMPLER"]
    try:
        lib_dirs = [d for d in os.environ.get("LIBRARY_PATH", "").split(":") if d]
        std = ["/usr/local/cuda/lib64/stubs", "/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64",
               "/usr/lib", "/usr/local/nvidia/lib64"]
        if any(os.path.exists(os.path.join(d, "libcuda.so")) for d in lib_dirs + std):
            notes["libcuda"] = "present"
            return notes
        src = None
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if "libcuda.so.1" in line and "=>" in line and "x86-64" in line:
                src = line.split("=>")[-1].strip()
                break
        if src is None:
            cands = [p for d in std + ["/usr/local/cuda/compat"] for p in glob.glob(os.path.join(d, "libcuda.so.1"))]
            src = cands[0] if cands else None
        if src is None:
            notes["libcuda"] = "not found"
            return notes
        d = os.path.join(tempfile.gettempdir(), "datamate_libcuda")
        os.makedirs(d, exist_ok=True)
        link = os.path.join(d, "libcuda.so")
        if not os.path.lexists(link):
            os.symlink(src, link)
        os.environ["LIBRARY_PATH"] = d + (":" + os.environ["LIBRARY_PATH"] if os.environ.get("LIBRARY_PATH") else "")
        notes["libcuda"] = f"symlinked {src} -> {link}"
    except Exception as e:  # never block model loading on this helper
        notes["libcuda"] = f"check failed: {e!r}"
    return notes


class VLLMOffline(Backend):
    """In-process vLLM. Works with vLLM 0.10.x (GuidedDecodingParams, official image) and >= 0.11
    (StructuredOutputsParams, e.g. 0.26 on Kaggle/py3.13). Layout is chosen by gpu.plan_layout when 'auto'."""
    name = "vllm"

    def __init__(self, cfg: dict):
        env_notes = prepare_runtime_env()     # before importing vLLM: its env vars are read by spawned workers
        print(f"[datamate] runtime env: {env_notes}", file=sys.stderr)
        from vllm import LLM, SamplingParams  # imported lazily: CPU-only installs do not have vLLM
        from .gpu import plan_layout
        self.SamplingParams = SamplingParams
        self.struct_kind, self.Struct = None, None
        try:
            from vllm.sampling_params import StructuredOutputsParams  # vLLM >= 0.11
            self.struct_kind, self.Struct = "structured_outputs", StructuredOutputsParams
        except Exception:
            try:
                from vllm.sampling_params import GuidedDecodingParams  # vLLM 0.10.x
                self.struct_kind, self.Struct = "guided_decoding", GuidedDecodingParams
            except Exception:  # pragma: no cover
                pass
        if cfg.get("tensor_parallel_size", "auto") in ("auto", None) or cfg.get("dtype") in ("auto", None) \
                or cfg.get("quantization") == "auto":
            cfg = plan_layout(cfg)
        cfg = {**cfg, "runtime_env": env_notes}
        self.cfg = cfg
        t0 = time.time()
        kw = dict(model=cfg["path"], tokenizer=cfg.get("tokenizer") or cfg["path"],
                  tensor_parallel_size=int(cfg["tensor_parallel_size"]), dtype=cfg.get("dtype", "auto"),
                  quantization=cfg.get("quantization"), max_model_len=int(cfg.get("max_model_len", 8192)),
                  gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.88)), seed=int(cfg.get("seed", 0)),
                  enforce_eager=bool(cfg.get("enforce_eager", False)), trust_remote_code=False,
                  enable_prefix_caching=bool(cfg.get("enable_prefix_caching", True)),
                  max_num_seqs=int(cfg.get("max_num_seqs", 32)))
        if cfg.get("distributed_executor_backend"):
            kw["distributed_executor_backend"] = cfg["distributed_executor_backend"]
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.enable_thinking = bool(cfg.get("enable_thinking", False))
        self.seed = int(cfg.get("seed", 0))
        self.load_seconds = time.time() - t0

    def _prompt(self, messages, thinking):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, batch, schema, max_tokens=512, thinking=None):
        thinking = self.enable_thinking if thinking is None else thinking
        kw = dict(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=self.seed)
        # thinking + grammar would constrain the <think> block too: thinking calls are unconstrained, parsed after
        if schema is not None and self.Struct is not None and not thinking:
            kw[self.struct_kind] = self.Struct(json=schema)
        sp = self.SamplingParams(**kw)
        outs = self.llm.generate([self._prompt(m, thinking) for m in batch], sp, use_tqdm=False)
        res = []
        for o in outs:
            text, think = split_reasoning(o.outputs[0].text)
            res.append({"text": text, "reasoning": think, "error": None,
                        "finish": getattr(o.outputs[0], "finish_reason", None)})
        return res


class HFTransformers(Backend):
    """CPU/GPU transformers backend without guided decoding. For smoke tests of the prompt/JSON plumbing only."""
    name = "transformers"

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(int(cfg.get("seed", 0)))
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(cfg["path"])
        self.model = AutoModelForCausalLM.from_pretrained(cfg["path"], torch_dtype="auto")
        self.model.eval()
        self.enable_thinking = bool(cfg.get("enable_thinking", False))

    def generate(self, batch, schema, max_tokens=512, thinking=None):
        thinking = self.enable_thinking if thinking is None else thinking
        res = []
        for messages in batch:
            p = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
            ids = self.tok(p, return_tensors="pt")
            with self.torch.no_grad():
                out = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
            text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            t, think = split_reasoning(text)
            res.append({"text": t, "reasoning": think, "error": None})
        return res


class OpenAIHTTP(Backend):
    name = "openai"

    def __init__(self, cfg: dict):
        self.url = cfg.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/") + "/chat/completions"
        self.model = cfg.get("served_name") or cfg.get("path")
        self.seed = int(cfg.get("seed", 0))
        self.enable_thinking = bool(cfg.get("enable_thinking", False))

    def generate(self, batch, schema, max_tokens=512, thinking=None):
        import urllib.request
        thinking = self.enable_thinking if thinking is None else thinking
        res = []
        for messages in batch:
            body = {"model": self.model, "messages": messages, "temperature": 0, "top_p": 1, "seed": self.seed,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": thinking}}
            if schema is not None and not thinking:
                body["guided_json"] = schema
            req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    out = json.loads(r.read().decode("utf-8"))
                msg = out["choices"][0]["message"]
                text, think = split_reasoning(msg.get("content") or "")
                res.append({"text": text, "reasoning": msg.get("reasoning_content") or think, "error": None})
            except Exception as e:  # network errors become abstentions upstream
                res.append({"text": "", "reasoning": None, "error": repr(e)})
        return res


class Replay(Backend):
    name = "replay"

    def __init__(self, cfg: dict):
        self.path = cfg["cache"]
        self.cache = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.cache[r["key"]] = r

    def generate(self, batch, schema, max_tokens=512, thinking=None):
        out = []
        for m in batch:
            r = self.cache.get(_key(m, schema, thinking))
            out.append({"text": r["text"], "reasoning": r.get("reasoning"), "error": None} if r else
                       {"text": "", "reasoning": None, "error": "not cached"})
        return out


class Recording(Backend):
    """Wraps a backend and appends every (prompt, response) to a JSONL file (for Kaggle runs)."""

    def __init__(self, inner: Backend, path: str):
        self.inner, self.path = inner, path
        self.name = inner.name + "+rec"

    def generate(self, batch, schema, max_tokens=512, thinking=None):
        res = self.inner.generate(batch, schema, max_tokens, thinking)
        with open(self.path, "a", encoding="utf-8") as f:
            for m, r in zip(batch, res):
                f.write(json.dumps({"key": _key(m, schema, thinking), "messages": m, "thinking_mode": bool(thinking), **r},
                                   ensure_ascii=False) + "\n")
        return res

    def __getattr__(self, k):  # expose inner attributes (cfg, load_seconds)
        return getattr(self.inner, k)


def make_backend(cfg: dict | None) -> Backend:
    if not cfg or cfg.get("backend", "none") == "none":
        return Backend()
    kind = cfg["backend"]
    b = {"vllm": VLLMOffline, "openai": OpenAIHTTP, "replay": Replay, "transformers": HFTransformers}[kind](cfg)
    if cfg.get("record"):
        b = Recording(b, cfg["record"])
    return b
