# ============================================================
# 一文通 · 多文档智能问答系统 — Dockerfile
# ============================================================
FROM python:3.11-slim

WORKDIR /app

# 系统依赖（Debian 源切到阿里云镜像，避免 deb.debian.org 不可达）
RUN sed -i 's|http://deb.debian.org|http://mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 先装 CPU 版 torch（避免默认 CUDA 版导致镜像膨胀到 5GB+）
# 使用阿里云 PyTorch wheel 镜像（download.pytorch.org 在部分网络不可达）
RUN pip install --no-cache-dir \
    "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl" \
    -i https://mirrors.aliyun.com/pypi/simple/

# 其余依赖（PyPI 走阿里云镜像）
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    -r requirements.txt

# 源码
COPY src/ ./src/
COPY configs/ ./configs/
COPY frontend/ ./frontend/

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
