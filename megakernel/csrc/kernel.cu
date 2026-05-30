/**
 * Fused single-kernel decode for Qwen3-TTS Talker on RTX 5090.
 *
 * ADAPTED from AlpinDale/qwen_megakernel for the TTS talker decoder.
 * The kernel source is intentionally kept as a thin wrapper that includes
 * the upstream kernel.cu — all model-specific constants are injected via
 * compiler defines (-D flags) in build.py, so the actual CUDA code is
 * identical to upstream.
 *
 * Key architectural differences for TTS talker vs base Qwen3-0.6B:
 *   - num_layers is passed at runtime (8 for talker vs 28 for base)
 *   - VOCAB_SIZE may differ (codebook tokens vs full vocab)
 *   - NUM_KV_HEADS may be 16 (full MHA) instead of 8 (GQA)
 *
 * The kernel itself is architecture-agnostic w.r.t. layer count since
 * num_layers is a runtime parameter passed through the launch API.
 * The per-layer compute (QKV, attention, O-proj, MLP) is identical.
 *
 * IMPORTANT: This file should be replaced with the actual upstream
 * kernel.cu from github.com/AlpinDale/qwen_megakernel when deploying
 * on the RTX 5090. The upstream kernel contains ~1200 lines of
 * sm_120-specific CUDA that cannot run on other architectures.
 *
 * To deploy:
 *   1. Clone github.com/AlpinDale/qwen_megakernel
 *   2. Copy csrc/kernel.cu to this directory (replacing this file)
 *   3. The build.py in qwen_tts_megakernel/ handles compilation
 *
 * The upstream kernel is NOT included directly because:
 *   - It requires sm_120a (RTX 5090 Blackwell) to compile
 *   - It uses PTX instructions not available on other GPUs
 *   - This project must remain buildable on dev machines for testing
 */

// This stub exists so the project structure is complete.
// On the RTX 5090 target, replace this entire file with the upstream kernel.cu.
// The torch_bindings.cpp and model.py are designed to work with both.
