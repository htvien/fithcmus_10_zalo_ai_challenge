# Production Dockerfile for DataMate — Zalo AI Challenge 2026 (fithcmus_10)
# Aligns with official Docker Submission Guide (vllm/vllm-openai:v0.10.1.1, Python 3.12, PyTorch 2.7.1 + CUDA 12.8 for RTX 5090).
# Run `bash tools/prepare_build.sh` on a build machine with internet BEFORE `docker build`.

FROM vllm/vllm-openai:v0.10.1.1

# Reset vLLM's default server entrypoint so `docker run` executes predict.sh directly
ENTRYPOINT []

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=/code/src

WORKDIR /code

# 1. Install inference dependencies (pandas, Excel readers python-calamine & openpyxl, pyyaml)
#    For a 100% offline Docker build, replace the pip line below as documented in offline/README.md.
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt && \
    pip install --no-cache-dir --no-deps nvidia-nccl-cu12==2.27.7

# 2. Copy packaged model weights and training artifacts first to maximize Docker layer caching
#    (populated by tools/prepare_build.sh: models/Qwen3-14B, models/MANIFEST.json, training_code/data/train, data_manifest.json)
COPY models/ /code/models/
COPY training_code/ /code/training_code/

# 3. Copy inference code, configs, tools, documentation, and entry point
COPY src/ /code/src/
COPY configs/ /code/configs/
COPY tools/ /code/tools/
COPY README.md /code/README.md
COPY predict.sh /code/predict.sh
RUN chmod +x /code/predict.sh

CMD ["bash", "/code/predict.sh"]
