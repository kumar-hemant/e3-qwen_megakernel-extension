"""JIT compilation of the megakernel CUDA extension for Qwen3-TTS talker.

Adapted from AlpinDale/qwen_megakernel to target the 8-layer TTS talker
instead of the 28-layer base Qwen3-0.6B model.
"""

import os
from pathlib import Path

_module = None
_DIR = Path(__file__).resolve().parent
_CSRC = _DIR.parent / "csrc"


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


# RTX 5090 (sm_120) tuning flags — same as upstream but with adjusted
# LM head blocks for the smaller TTS vocab.
KERNEL_FLAGS = [
    f"-DLDG_NUM_BLOCKS={_env_int('LDG_NUM_BLOCKS', 128)}",
    f"-DLDG_BLOCK_SIZE={_env_int('LDG_BLOCK_SIZE', 512)}",
    # TTS talker vocab is smaller (~65536 codebook tokens vs 151936)
    # so fewer LM head blocks are needed.
    f"-DLDG_LM_NUM_BLOCKS={_env_int('LDG_LM_NUM_BLOCKS', 640)}",
    f"-DLDG_LM_BLOCK_SIZE={_env_int('LDG_LM_BLOCK_SIZE', 384)}",
    f"-DLDG_LM_ROWS_PER_WARP={_env_int('LDG_LM_ROWS_PER_WARP', 2)}",
    f"-DLDG_ATTN_BLOCKS={_env_int('LDG_ATTN_BLOCKS', 8)}",
    f"-DLDG_PREFETCH_QK={_env_int('LDG_PREFETCH_QK', 0)}",
    f"-DLDG_PREFETCH_THREAD_STRIDE={_env_int('LDG_PREFETCH_THREAD_STRIDE', 10)}",
    f"-DLDG_PREFETCH_DOWN={_env_int('LDG_PREFETCH_DOWN', 1)}",
    f"-DLDG_PREFETCH_ELEM_STRIDE={_env_int('LDG_PREFETCH_ELEM_STRIDE', 1)}",
    f"-DLDG_PREFETCH_BLOCK_STRIDE={_env_int('LDG_PREFETCH_BLOCK_STRIDE', 1)}",
    f"-DLDG_PREFETCH_GATE={_env_int('LDG_PREFETCH_GATE', 1)}",
    f"-DLDG_PREFETCH_UP={_env_int('LDG_PREFETCH_UP', 1)}",
    "-DLDG_USE_UINT4",
    "-DLDG_ATTENTION_VEC4",
    "-DLDG_WEIGHT_LDCS",
    "-DLDG_MLP_SMEM",
]

CUDA_FLAGS = [
    "-O3",
    "--use_fast_math",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "-arch=sm_120a",
    f"-I{_CSRC}",
] + KERNEL_FLAGS


def get_extension():
    """Build (or return cached) the megakernel extension.

    After calling this, the ops are available as:
        torch.ops.qwen_tts_megakernel_C.decode(...)
        torch.ops.qwen_tts_megakernel_C.generate_nosync(...)
    """
    global _module
    if _module is not None:
        return _module

    from torch.utils.cpp_extension import load

    _module = load(
        name="qwen_tts_megakernel_C",
        sources=[
            str(_CSRC / "torch_bindings.cpp"),
            str(_CSRC / "kernel.cu"),
        ],
        extra_cuda_cflags=CUDA_FLAGS,
        extra_cflags=[f"-I{_CSRC}"],
        verbose=False,
    )
    return _module


def build_extension():
    """Eagerly build the extension (used by Dockerfile)."""
    get_extension()
    print("CUDA extension built successfully.")
