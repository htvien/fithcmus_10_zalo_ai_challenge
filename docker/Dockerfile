# DataMate — Zalo AI Challenge 2026. Suy luận OFFLINE: không tải gì lúc chạy.
# !!! Thay BASE_IMAGE bằng image trong "Docker guideline" của BTC nếu có (CUDA >= 12.8 cho RTX 5090 / Blackwell).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev build-essential git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-infer.txt ./
# vLLM kéo theo torch build cu128 phù hợp Blackwell (kiểm tra: python -c "import torch;print(torch.version.cuda)")
RUN pip3 install --no-cache-dir -r requirements.txt && pip3 install --no-cache-dir -r requirements-infer.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
COPY datamate ./datamate
COPY training ./training
COPY scripts ./scripts
COPY configs ./configs
COPY artifacts ./artifacts
COPY docs ./docs
COPY README.md AGENT_PROMPTS.md KNOWN_FAILURES.md ./
# Trọng số: model gốc đã merge LoRA (xem README mục "Khai báo mô hình"). Đặt vào ./models/datamate-sft trước khi build.
COPY models /opt/models
COPY docker/predict.sh /app/predict.sh
RUN chmod +x /app/predict.sh
# Chặn mọi truy cập mạng của thư viện (image còn được chạy với --network none)
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["/app/predict.sh"]
