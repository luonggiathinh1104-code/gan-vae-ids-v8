# Multi-arch Dockerfile for V8.1 Edge IDS (Torch-free ONNX W8A32)
# Build for x86_64 or Raspberry Pi 4 ARM64:
#   docker build -t v81-edge-ids:t1 .
#   docker buildx build --platform linux/amd64,linux/arm64 -t v81-edge-ids:t1 .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=20261102 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_CBWR=COMPATIBLE \
    V8_PRECISION=int8_ptq_mixed \
    V8_ORT_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 \
    tcpdump \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-pinned.txt requirements-rpi4.txt ./
# Use ARM64/x86 compatible range on Python 3.11-slim while keeping deterministic bounds
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-rpi4.txt

COPY config.yaml run_v8_edge.py live_ids.py quantize_q8_0.py ./
COPY runtime/ ./runtime/

ENTRYPOINT ["python", "run_v8_edge.py"]
CMD ["--help"]
