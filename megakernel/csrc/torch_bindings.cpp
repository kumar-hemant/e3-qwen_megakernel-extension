/**
 * PyTorch C++ bindings for the Qwen3-TTS megakernel.
 *
 * Identical to upstream AlpinDale/qwen_megakernel/csrc/torch_bindings.cpp
 * except the extension name is qwen_tts_megakernel_C.
 *
 * On deployment: copy the upstream torch_bindings.cpp here and only
 * change the TORCH_EXTENSION_NAME if needed (it's set by the build system).
 *
 * The binding exposes two operations:
 *   - decode(): single-step autoregressive decode
 *   - generate_nosync(): multi-step decode with no CPU sync between steps
 */

// This is a documentation stub. The actual bindings are compiled from
// the upstream source when building on the RTX 5090 target.
// See megakernel/qwen_tts_megakernel/build.py for the build configuration.
