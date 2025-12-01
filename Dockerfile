# 基础镜像
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# 设置非交互模式，防止 apt-get 卡住
ENV DEBIAN_FRONTEND=noninteractive

# 设置工作目录
WORKDIR /workspace

# 1. 安装系统依赖 (合并命令以减小镜像体积)
# 包含了你列出的 libgl1, libglib2.0-0 等 OpenCV 常用库
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# 2. 安装 Python 依赖
# 先复制 requirements.txt 以利用缓存
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir python-multipart realesrgan

# 3. 执行代码 Patch (sed 命令)
# 注意：这里假设 basicsr 是通过 requirements.txt 安装的
# 且 Python 版本路径与基础镜像一致 (3.11)
RUN sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/g' /opt/conda/lib/python3.11/site-packages/basicsr/data/degradations.py

# 默认保持容器运行 (你用了 -dt，所以这里用 bash 占位)
CMD ["python", "-u", "gfpgan_api.py"]
