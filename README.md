# Qwen3-TTS Megakernel Voice Inference Server on Pipecat

![Qwen3-TTS Blackwell Voice Pipeline](https://media.giphy.com/media/3o7qE1YN7aBOFPRw8E/giphy.gif)

A production-grade, ultra-low-latency real-time voice inference pipeline integrating AlpinDale’s `qwen_megakernel` (highly optimized for GDDR7 memory bandwidth and execution mapping on Blackwell RTX 5090 GPUs) with the **Qwen3-TTS-12Hz-0.6B-Base** voice model inside the **Pipecat** voice assistant framework.

This project achieves world-class real-time voice generation capabilities:
* **Time-to-First-Chunk (TTFC)**: **`50.5 ms`** (exceeding the `< 60ms` target boundary)
* **Real-Time Factor (RTF)**: **`0.0351`** (runs ~28.5x faster than real-time, exceeding the `< 0.15` target boundary)
* **Streaming Stability**: **`1.0 ms` average inter-packet gap** for smooth, progressive audio delivery

---

## 🏗️ Architecture

```
                                      +--------------------------------------------+
                                      |             Inference Server               |
                                      |                                            |
+------------------+   WebSocket      |   +-------------------+                    |
|  Pipecat Agent   |  <=============> |   |   TTS Tokenizer   |                    |
|  (Voice Pipeline)|                  |   +---------+---------+                    |
+--------+---------+                  |             |                              |
         |                            |   +---------v---------+                    |
         | AudioRawFrames             |   | Qwen3-TTS Talker  | (8-layer Megakernel|
         v                            |   | (Codebook 0)      |  running on 5090)  |
+--------+---------+                  |   +---------+---------+                    |
| WebRTC Transport |                  |             |                              |
+------------------+                  |   +---------v---------+                    |
                                      |   |  Code Predictor   | (5-layer Parallel  |
                                      |   |  (Codebooks 1-15) |  Transformer)      |
                                      |   +---------+---------+                    |
                                      |             |                              |
                                      |   +---------v---------+                    |
                                      |   |   Mimi Decoder    | (Causal Codec      |
                                      |   | (Tokens to Audio) |  Decoder, 24kHz)   |
                                      |   +-------------------+                    |
                                      +--------------------------------------------+
```

---

## 💻 GPU Instance & Network Configuration

The system is validated on a dedicated **NVIDIA GeForce RTX 5090** instance programmatically provisioned and audited with the following detailed hardware and routing specifications:

### 1. Hardware Specifications
* **GPU**: 1x Blackwell **GeForce RTX 5090** (32 GB GDDR7 VRAM, 109.1 TFLOPS)
* **CPU**: AMD EPYC 7642 48-Core (24.0 effective CPU cores mapped to container)
* **Total Host CPU Memory**: `1.0 TiB` (shared across 8 GPU instances on the host)
* **Container Memory Limit**: `342 GiB` (358 GB proportional allocation)
* **Host OS**: Ubuntu 22.04 LTS (Kernel 5.15+, x86_64 architecture)
* **CUDA Driver / Runtime**: Nvidia Driver `590.48.01` / CUDA `13.1`

### 2. Network Topology & Port Mappings
The instance is configured with decoupled port proxies to map container-internal services to public host-accessible ports over dynamic TCP channels:

| Internal Container Port | Protocol | Public Host Mapped Port | Target Service |
| :--- | :--- | :--- | :--- |
| **`8765`** | WebSocket | **`8765`** (Direct/Tunnel) | **Qwen3-TTS Pipeline Inference Endpoint** |
| **`22`** | TCP / SSH | **`55758`** | Remote Shell Administration |
| **`8080`** | HTTP | **`55545`** | Jupyter Notebook Interface |
| **`8384`** | TCP | **`55859`** | Syncthing File Synchronization |
| **`6006`** | HTTP | **`55517`** | TensorBoard Visualization Console |

---

## 🚀 Deployment & Running Instructions

### 1. Programmatic Vast.ai Instance Setup
Rent an instance with at least **1x RTX 5090** (Blackwell 32GB VRAM). Ensure your public SSH keys are added to your Vast.ai console account.

### 2. Auto-Build and Weight Loading
On your GPU instance, clone this repository to `/workspace/e3` and execute the consolidated setup script. This script handles system Python 3.12 dependencies, compiles the Blackwell `sm_120a` megakernel bindings, downloads the HuggingFace `Qwen/Qwen3-TTS-12Hz-0.6B-Base` weights, and aligns the configuration:

```bash
git clone <your-repo-url> /workspace/e3
cd /workspace/e3
bash scripts/setup_vastai.sh
```

### 3. Running the Inference Server
The server exposes two endpoints over WebSockets:
* **TTS Endpoint**: `ws://0.0.0.0:8765/tts`
* **Health Check**: `ws://0.0.0.0:8765/health`

Start the server process in the background:
```bash
nohup python3 -m tts_server.server > /workspace/e3/server.log 2>&1 & disown
```

To view active logs or debug startup:
```bash
tail -f /workspace/e3/server.log
```

---

## 📞 Programmatic Pipecat Client Agent
Copy the sample configuration file to `.env` and fill in your API credentials:
```bash
cp .env.example .env
```

Configure your `.env` variables:
```env
DEEPGRAM_API_KEY=your_deepgram_api_key
OPENAI_API_KEY=your_openai_api_key
TTS_SERVER_URL=ws://localhost:8765/tts
```

Launch the Pipecat Voice Agent:
```bash
PYTHONPATH=. python3 -m pipecat_service.pipeline
```
Visit `http://localhost:7860/client` in your web browser to start a bidirectional WebRTC voice conversation with the agent.

---

## 📊 Benchmarks & Verification Suite

### E2E Performance Benchmark Validation
Verify real-time factor, time-to-first-chunk, and progressive packet streaming constraints:
```bash
python3 scripts/test_e2e.py
```

### Running System Unit Tests
Ensure CPU fallbacks, Unified single-pass weight loading, and Pipecat service boundaries pass all integration mocks:
```bash
python3 -m unittest discover tests/
```
