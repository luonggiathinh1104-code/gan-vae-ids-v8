# Multi-arch Dockerfile for GAN-VAE IDS V8.5.2+T3 (Torch-free ONNX W8A32 edge runtime)
# Build from repository root:
#   docker build -t gan-vae-ids-v8:edge .
#   docker buildx build --platform linux/amd64,linux/arm64 -t gan-vae-ids-v8:edge .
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

COPY requirements-rpi4.txt V8_1_edge_int8/requirements-pinned.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-rpi4.txt

COPY V8_1_edge_int8/config.yaml V8_1_edge_int8/run_v8_edge.py V8_1_edge_int8/live_ids.py V8_1_edge_int8/quantize_q8_0.py ./V8_1_edge_int8/
COPY V8_1_edge_int8/runtime/ ./V8_1_edge_int8/runtime/

WORKDIR /app/V8_1_edge_int8
ENTRYPOINT ["python", "run_v8_edge.py"]
CMD ["--help"]
