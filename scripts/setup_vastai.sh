#!/usr/bin/env bash
# Setup script for Vast.ai RTX 5090 instance.
# Usage: ssh into your Vast.ai instance, then run:
#   bash setup_vastai.sh

set -euo pipefail

echo "=== RTX 5090 Megakernel TTS Setup ==="

# Check GPU
echo "Checking GPU..."
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME"

# Check CUDA version
echo "CUDA version:"
nvcc --version 2>/dev/null || echo "nvcc not found — installing CUDA toolkit"

# Install system deps
echo "Installing system dependencies..."
apt-get update -qq && apt-get install -y -qq \
    python3.11 python3.11-dev python3-pip python3.11-venv \
    git wget build-essential libsndfile1 >/dev/null

# Setup Python
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 2>/dev/null || true

# Clone the project
if [ ! -d "/workspace/e3" ]; then
    echo "Clone your project to /workspace/e3 first!"
    echo "  git clone <your-repo> /workspace/e3"
    exit 1
fi

cd /workspace/e3

# Clone upstream megakernel for CUDA source
if [ ! -d "/workspace/qwen_megakernel" ]; then
    echo "Cloning upstream megakernel..."
    git clone https://github.com/AlpinDale/qwen_megakernel /workspace/qwen_megakernel
fi

# Copy upstream CUDA source into our project
echo "Copying upstream kernel source..."
cp /workspace/qwen_megakernel/csrc/kernel.cu megakernel/csrc/kernel.cu
cp /workspace/qwen_megakernel/csrc/torch_bindings.cpp megakernel/csrc/torch_bindings.cpp

# Install Python deps
echo "Installing Python dependencies..."
pip3 install torch --index-url https://download.pytorch.org/whl/cu128 -q
pip3 install -r requirements.txt -q

# Download model weights
echo "Downloading Qwen3-TTS weights..."
python3 scripts/download_models.py

# Build CUDA extension
echo "Building CUDA extension (sm_120a)..."
python3 -c "from megakernel.qwen_tts_megakernel.build import build_extension; build_extension()"

echo ""
echo "=== Setup Complete ==="
echo "Run the TTS server:"
echo "  python3 -m tts_server.server"
echo ""
echo "Run benchmarks:"
echo "  python3 scripts/benchmark.py"
echo ""
echo "Run the voice agent:"
echo "  cp .env.example .env  # then fill in API keys"
echo "  python3 -m pipecat_service.pipeline"
