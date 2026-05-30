# ============================================================================
# RTX 5090 Megakernel → Qwen3-TTS on Pipecat
# Multi-stage build: CUDA kernel compilation + Python runtime
# ============================================================================

# Stage 1: Build the CUDA kernel
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip python3.11-venv \
    git wget build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Install PyTorch with CUDA 12.8 support
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128

# Copy kernel source and build
WORKDIR /build
COPY megakernel/ ./megakernel/

# Build the CUDA extension
RUN cd megakernel && python3 -c "from qwen_tts_megakernel.build import build_extension; build_extension()"

# Stage 2: Runtime image
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip python3.11-venv \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 \
    && pip3 install --no-cache-dir -r requirements.txt

# Copy built kernel extension from builder (PyTorch JIT output directory)
COPY --from=builder /root/.cache/torch_extensions/ /root/.cache/torch_extensions/

# Copy application code
COPY megakernel/ ./megakernel/
COPY tts_server/ ./tts_server/
COPY pipecat_service/ ./pipecat_service/
COPY scripts/ ./scripts/
COPY pyproject.toml .

# Default: run the TTS server
ENV TTS_SERVER_HOST=0.0.0.0
ENV TTS_SERVER_PORT=8765
EXPOSE 8765 7860

CMD ["python3", "-m", "tts_server.server"]
