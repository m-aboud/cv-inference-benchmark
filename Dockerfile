# CUDA/TensorRT-ready template. For production, pin an NGC PyTorch or TensorRT image version.
FROM nvcr.io/nvidia/pytorch:24.06-py3

WORKDIR /workspace/cv-inference-benchmark

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY requirements.txt requirements-gpu.txt ./
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r requirements-gpu.txt || true

COPY . .
RUN pip install --no-cache-dir -e ".[dev,coco,nvtx]"

CMD ["python", "-m", "cvinferbench.cli", "benchmark", "--config", "configs/synthetic_benchmark.yaml", "--out", "runs/synthetic"]
