# 使用官方 Python 镜像
FROM python:3.9.21-slim

# 安装系统依赖：构建工具、GCC 等
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    cmake \
    make \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 设置容器内工作目录
WORKDIR /image_extract

# 预复制 requirements.txt 以优化缓存
COPY requirements.txt .
COPY ./transformers /image_extract/transformers

# 安装 Python 依赖（使用清华源加速）
RUN pip install --upgrade pip \
    && pip install ./transformers \
    && pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu118 \
    && pip install qwen-vl-utils[decord]==0.0.8 \
    && pip install triton==2.2.0 \
    && pip install accelerate==1.7.0 \
    && pip install -r requirements.txt \
    && pip install triton==3.2.0

# 复制项目代码（在最后，利用缓存）
COPY . .

# 默认启动脚本（路径已修正）
CMD ["python", "server.py"]