# Dockerfile chuẩn cho DataMate - Zalo AI Challenge 2026
# Môi trường chạy offline hoàn toàn (--network none), hỗ trợ vLLM + GPU CUDA 12.1

FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# 1. Cài đặt các gói hệ thống cơ bản & Python 3.12 / 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    time \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# 2. Cài đặt pip dependencies cho PyTorch, vLLM, transformers, peft
WORKDIR /code
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r /code/requirements.txt

# 3. Sao chép toàn bộ mã nguồn vào /code
COPY src/ /code/src/
COPY configs/ /code/configs/
COPY tools/ /code/tools/
COPY predict.sh /code/predict.sh
RUN chmod +x /code/predict.sh

# 4. Thiết lập thư mục làm việc và đường dẫn PYTHONPATH
ENV PYTHONPATH=/code/src
WORKDIR /code

# 5. Entrypoint mặc định khi Ban tổ chức chạy
CMD ["/bin/bash", "/code/predict.sh"]

