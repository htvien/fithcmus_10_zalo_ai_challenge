"""vLLM benchmark on the target box: cold load, warm-up, latency, throughput for the real planner prompts.
usage: python tools/bench_vllm.py --model /code/models/Qwen3-14B --tp 2 [--quant fp8] --data /data --n 200
Writes a JSON line to deployment/vllm_bench.jsonl."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tp", type=int, default=2)
ap.add_argument("--quant", default=None); ap.add_argument("--data", default="/data"); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--batch", type=int, default=64); ap.add_argument("--eager", action="store_true")
a = ap.parse_args()
import torch
from datamate.llm import VLLMOffline
from datamate.planner_llm import PLAN_SCHEMA, FewShot, build_messages
from datamate.run import load_biz
qs = [json.loads(l) for l in open(os.path.join(a.data, "questions.jsonl"))][: a.n]
t0 = time.time()
be = VLLMOffline({"path": a.model, "tensor_parallel_size": a.tp, "quantization": a.quant, "dtype": "bfloat16",
                  "max_model_len": 8192, "gpu_memory_utilization": 0.88, "seed": 0, "enforce_eager": a.eager})
load_s = time.time() - t0
fs = FewShot(os.path.join(os.path.dirname(__file__), "..", "src", "datamate", "resources", "fewshot_pool.jsonl"))
cache, msgs = {}, []
for q in qs:
    B = cache.get(q["business_id"]) or load_biz(a.data, q["business_id"], "/tmp/dm_cache")
    cache[q["business_id"]] = B
    msgs.append(build_messages(q, B, fs.top(q["question"], 6, q["business_id"])))
t1 = time.time(); be.generate(msgs[:1], PLAN_SCHEMA, 400); first_s = time.time() - t1
t2 = time.time(); outs = []
for i in range(0, len(msgs), a.batch):
    outs += be.generate(msgs[i:i + a.batch], PLAN_SCHEMA, 400)
gen_s = time.time() - t2
peak = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
res = {"model": a.model, "tp": a.tp, "quant": a.quant, "eager": a.eager, "n": len(msgs), "load_s": round(load_s, 1),
       "first_request_s": round(first_s, 2), "batch_s": round(gen_s, 1), "per_question_s": round(gen_s / len(msgs), 3),
       "bad_json": sum(1 for o in outs if not o["text"].strip().startswith("{")), "peak_alloc_gib_this_proc": peak,
       "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE")}
print(json.dumps(res)); open("deployment/vllm_bench.jsonl", "a").write(json.dumps(res) + "\n")
