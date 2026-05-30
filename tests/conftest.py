"""Shared test fixtures for the Qwen3-TTS megakernel test suite."""

import torch


def get_dummy_weights(
    hidden_size: int = 1024,
    num_layers: int = 8,
    num_q_heads: int = 16,
    num_kv_heads: int = 16,
    head_dim: int = 128,
    intermediate_size: int = 3072,
    vocab_size: int = 100,
    max_seq_len: int = 4096,
) -> dict:
    """Create realistic dummy weights matching Qwen3-TTS talker shapes.

    These weights have the correct tensor dimensions for:
    - Embedding: [vocab_size, hidden_size]
    - Q projection: [num_q_heads * head_dim, hidden_size]
    - K/V projection: [num_kv_heads * head_dim, hidden_size]
    - O projection: [hidden_size, num_q_heads * head_dim]
    - MLP gate/up: [intermediate_size, hidden_size]
    - MLP down: [hidden_size, intermediate_size]
    """
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    layer_weights = []
    for _ in range(num_layers):
        layer_weights.extend([
            torch.randn(hidden_size, dtype=torch.bfloat16),           # input_layernorm
            torch.randn(q_size, hidden_size, dtype=torch.bfloat16),   # q_proj
            torch.randn(kv_size, hidden_size, dtype=torch.bfloat16),  # k_proj
            torch.randn(kv_size, hidden_size, dtype=torch.bfloat16),  # v_proj
            torch.randn(head_dim, dtype=torch.bfloat16),                # q_norm
            torch.randn(head_dim, dtype=torch.bfloat16),               # k_norm
            torch.randn(hidden_size, q_size, dtype=torch.bfloat16),   # o_proj
            torch.randn(hidden_size, dtype=torch.bfloat16),           # post_attn_ln
            torch.randn(intermediate_size, hidden_size, dtype=torch.bfloat16),  # gate_proj
            torch.randn(intermediate_size, hidden_size, dtype=torch.bfloat16),  # up_proj
            torch.randn(hidden_size, intermediate_size, dtype=torch.bfloat16),  # down_proj
        ])

    return {
        "embed_weight": torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16),
        "final_norm_weight": torch.randn(hidden_size, dtype=torch.bfloat16),
        "lm_head_weight": torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16),
        "cos_table": torch.randn(max_seq_len, head_dim, dtype=torch.bfloat16),
        "sin_table": torch.randn(max_seq_len, head_dim, dtype=torch.bfloat16),
        "layer_weights": layer_weights,
    }


def get_dummy_config(
    num_layers: int = 8,
    hidden_size: int = 1024,
    num_q_heads: int = 16,
    num_kv_heads: int = 16,
    head_dim: int = 128,
    intermediate_size: int = 3072,
    vocab_size: int = 100,
) -> dict:
    """Create a config dict matching the dummy weights."""
    return {
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "num_q_heads": num_q_heads,
        "vocab_size": vocab_size,
    }
