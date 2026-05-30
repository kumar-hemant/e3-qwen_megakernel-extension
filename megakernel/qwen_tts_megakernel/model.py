"""Weight loading for the Qwen3-TTS talker decoder.

Adapts the upstream qwen_megakernel model.py to load the talker
sub-model from Qwen3-TTS instead of the base Qwen3-0.6B.

Key differences from upstream:
    - NUM_LAYERS: 8 (talker) vs 28 (base)
    - NUM_Q_HEADS: 16 (same)
    - NUM_KV_HEADS: 16 (talker uses MHA, not GQA) vs 8 (base uses GQA)
    - VOCAB_SIZE: ~65,536 (Mimi codebook) vs 151,936 (Qwen)
    - Embedding: text + audio token embeddings (combined)
    - LM head: may NOT be tied to embeddings
"""

import math
import struct
from typing import Optional

import torch
import torch.nn.functional as F

# ── Qwen3-TTS Talker (0.6B) architecture constants ──
NUM_LAYERS = 8
NUM_Q_HEADS = 16
NUM_KV_HEADS = 16  # talker uses full MHA (no GQA)
HEAD_DIM = 128
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 3072
Q_SIZE = NUM_Q_HEADS * HEAD_DIM   # 2048
KV_SIZE = NUM_KV_HEADS * HEAD_DIM # 2048
MAX_SEQ_LEN = 4096
# Talker outputs semantic tokens for codebook-0 of Mimi codec
VOCAB_SIZE = 65536  # Will be adjusted at runtime from model config

_decode = None  # Lazy-loaded


def _get_decode_op():
    global _decode
    if _decode is None:
        from .build import get_extension
        get_extension()
        _decode = torch.ops.qwen_tts_megakernel_C.decode
    return _decode


def load_weights(
    model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device: str = "cuda",
    verbose: bool = True,
    model: Optional[torch.nn.Module] = None,
) -> tuple[dict, "AutoTokenizer", dict]:
    """Load Qwen3-TTS talker weights from HuggingFace into GPU tensors.

    Returns:
        weights: dict of tensors ready for the megakernel
        tokenizer: the TTS tokenizer
        config: model config dict with architecture info
    """
    if not verbose:
        import os
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    from transformers.utils import logging as hf_logging

    if not verbose:
        hf_logging.set_verbosity_error()

    # Load config and tokenizer
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True,
    )

    if model is None:
        if verbose:
            print(f"Loading {model_name} (talker decoder)...")
        # Load the full TTS model and extract talker weights
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map=device,
            trust_remote_code=True,
        )
    else:
        if verbose:
            print(f"Extracting talker weights from pre-loaded model...")

    state = model.state_dict()

    # Extract talker config
    talker_config = {}
    if hasattr(config, "talker_config"):
        tc = config.talker_config
        talker_config = {
            "num_layers": getattr(tc, "num_hidden_layers", NUM_LAYERS),
            "hidden_size": getattr(tc, "hidden_size", HIDDEN_SIZE),
            "num_q_heads": getattr(tc, "num_attention_heads", NUM_Q_HEADS),
            "num_kv_heads": getattr(tc, "num_key_value_heads", NUM_KV_HEADS),
            "head_dim": getattr(tc, "head_dim", HEAD_DIM),
            "intermediate_size": getattr(tc, "intermediate_size", INTERMEDIATE_SIZE),
        }
    else:
        talker_config = {
            "num_layers": NUM_LAYERS,
            "hidden_size": HIDDEN_SIZE,
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "intermediate_size": INTERMEDIATE_SIZE,
        }

    num_layers = talker_config["num_layers"]
    hidden_size = talker_config["hidden_size"]
    head_dim = talker_config["head_dim"]

    if verbose:
        print(f"  Talker config: {num_layers} layers, "
              f"hidden={hidden_size}, heads={talker_config['num_q_heads']}")

    # RoPE tables — half-rotate convention:
    #   inv_freq has shape [head_dim/2], frequencies computed on even indices.
    #   freqs = outer(positions, inv_freq) → [MAX_SEQ_LEN, head_dim/2]
    #   cos/sin = repeat(1, 2) → [MAX_SEQ_LEN, head_dim]
    #
    # This pairs with the rotation: cat([-x[..., half:], x[..., :half]]),
    # which is equivalent to rotating each consecutive pair by the angle.
    # This is the standard Qwen3/LLaMA half-rotate convention.
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(MAX_SEQ_LEN, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [MAX_SEQ_LEN, head_dim/2]
    cos_table = torch.cos(freqs).repeat(1, 2).to(torch.bfloat16).to(device).contiguous()
    sin_table = torch.sin(freqs).repeat(1, 2).to(torch.bfloat16).to(device).contiguous()

    # Identify talker weight prefix — try common naming patterns
    talker_prefix = _find_talker_prefix(state)

    if verbose:
        print(f"  Using weight prefix: '{talker_prefix}'")

    # Per-layer weight list (11 tensors per layer, flattened)
    layer_weights = []
    for i in range(num_layers):
        p = f"{talker_prefix}layers.{i}."
        layer_weights.extend([
            state[p + "input_layernorm.weight"].contiguous(),
            state[p + "self_attn.q_proj.weight"].contiguous(),
            state[p + "self_attn.k_proj.weight"].contiguous(),
            state[p + "self_attn.v_proj.weight"].contiguous(),
            state[p + "self_attn.q_norm.weight"].contiguous(),
            state[p + "self_attn.k_norm.weight"].contiguous(),
            state[p + "self_attn.o_proj.weight"].contiguous(),
            state[p + "post_attention_layernorm.weight"].contiguous(),
            state[p + "mlp.gate_proj.weight"].contiguous(),
            state[p + "mlp.up_proj.weight"].contiguous(),
            state[p + "mlp.down_proj.weight"].contiguous(),
        ])

    # Embedding and LM head
    embed_key = f"{talker_prefix}embed_tokens.weight"
    if embed_key not in state:
        if f"{talker_prefix}codec_embedding.weight" in state:
            embed_key = f"{talker_prefix}codec_embedding.weight"
        elif f"{talker_prefix}text_embedding.weight" in state:
            embed_key = f"{talker_prefix}text_embedding.weight"
    
    norm_key = f"{talker_prefix}norm.weight"

    embed_weight = state[embed_key].contiguous()
    final_norm_weight = state[norm_key].contiguous()

    # LM head — check if tied to embeddings
    lm_head_key = _find_lm_head_key(state, talker_prefix)
    if lm_head_key and lm_head_key in state:
        lm_head_weight = state[lm_head_key].contiguous()
    else:
        lm_head_weight = embed_weight  # tied

    actual_vocab_size = lm_head_weight.shape[0]

    weights = dict(
        embed_weight=embed_weight,
        layer_weights=layer_weights,
        final_norm_weight=final_norm_weight,
        lm_head_weight=lm_head_weight,
        cos_table=cos_table,
        sin_table=sin_table,
    )

    # Extract text embedding and projection weights for prefill if present in state (Qwen3-TTS)
    if "talker.model.text_embedding.weight" in state:
        weights["text_embed_weight"] = state["talker.model.text_embedding.weight"].contiguous()
    if "talker.text_projection.linear_fc1.weight" in state:
        weights["proj_fc1_w"] = state["talker.text_projection.linear_fc1.weight"].contiguous()
        weights["proj_fc1_b"] = state["talker.text_projection.linear_fc1.bias"].contiguous()
    if "talker.text_projection.linear_fc2.weight" in state:
        weights["proj_fc2_w"] = state["talker.text_projection.linear_fc2.weight"].contiguous()
        weights["proj_fc2_b"] = state["talker.text_projection.linear_fc2.bias"].contiguous()

    talker_config["vocab_size"] = actual_vocab_size

    del model
    if "cuda" in device:
        torch.cuda.empty_cache()

    if verbose:
        print(f"  Loaded. Vocab size: {actual_vocab_size}")

    return weights, tokenizer, talker_config


def _find_talker_prefix(state: dict) -> str:
    """Auto-detect the talker weight prefix in the state dict."""
    candidates = [
        "model.talker.model.",
        "talker.model.",
        "model.talker.",
        "talker.",
        "model.",  # fallback
    ]
    for prefix in candidates:
        test_key = f"{prefix}layers.0.input_layernorm.weight"
        if test_key in state:
            return prefix
    # If nothing matches, try to find any key with layers.0
    for key in state:
        if "layers.0.input_layernorm.weight" in key:
            return key.replace("layers.0.input_layernorm.weight", "")
    raise ValueError(
        "Could not find talker weights in state dict. "
        f"Available keys (first 20): {list(state.keys())[:20]}"
    )


def _find_lm_head_key(state: dict, talker_prefix: str) -> Optional[str]:
    """Find the LM head weight key."""
    candidates = [
        f"{talker_prefix.rstrip('.')}".replace(".model.", ".") + ".codec_head.weight",
        f"{talker_prefix.rstrip('.')}".replace(".model.", ".") + ".lm_head.weight",
        "codec_head.weight",
        "lm_head.weight",
        f"{talker_prefix}codec_head.weight",
        f"{talker_prefix}lm_head.weight",
        "model.lm_head.weight",
    ]
    for key in candidates:
        if key in state:
            return key
    return None


def _pack_layer_weights(layer_weights: list[torch.Tensor], num_layers: int, device: str = "cuda") -> torch.Tensor:
    """Pack 11-tensor-per-layer flat list into a device blob of LDGLayerWeights structs."""
    ptr_size = 8  # 64-bit pointers
    n_ptrs = 11
    struct_bytes = n_ptrs * ptr_size
    buf = bytearray(num_layers * struct_bytes)
    for i in range(num_layers):
        for j in range(n_ptrs):
            ptr = layer_weights[i * n_ptrs + j].data_ptr()
            struct.pack_into("Q", buf, (i * n_ptrs + j) * ptr_size, ptr)
    t = torch.frombuffer(buf, dtype=torch.uint8)
    if "cuda" in device:
        t = t.cuda()
    return t


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm implementation in pure PyTorch."""
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype) * weight


class Decoder:
    """Stateful decoder wrapping the Qwen TTS Megakernel torch ops.

    This is the core decode engine. For the full TTS pipeline
    (tokenization → talker → code predictor → mimi decoder),
    see tts_server.qwen3_tts_pipeline.
    """

    def __init__(
        self,
        weights: Optional[dict] = None,
        tokenizer=None,
        config: Optional[dict] = None,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
        verbose: bool = True,
        model: Optional[torch.nn.Module] = None,
    ):
        if weights is None:
            weights, tokenizer, config = load_weights(model_name, device, verbose, model=model)

        self.tokenizer = tokenizer
        self.config = config or {}
        self._position = 0
        self._device = device

        # Architecture params (from config or defaults)
        self._num_layers = self.config.get("num_layers", NUM_LAYERS)
        self._num_kv_heads = self.config.get("num_kv_heads", NUM_KV_HEADS)
        self._head_dim = self.config.get("head_dim", HEAD_DIM)
        self._hidden_size = self.config.get("hidden_size", HIDDEN_SIZE)
        self._intermediate_size = self.config.get("intermediate_size", INTERMEDIATE_SIZE)
        self._num_q_heads = self.config.get("num_q_heads", NUM_Q_HEADS)
        self._vocab_size = self.config.get("vocab_size", VOCAB_SIZE)

        q_size = self._num_q_heads * self._head_dim
        kv_size = self._num_kv_heads * self._head_dim

        # Keep references so tensors stay alive
        self._weights = weights
        self._embed_weight = weights["embed_weight"]
        self._final_norm_weight = weights["final_norm_weight"]
        self._lm_head_weight = weights["lm_head_weight"]
        self._cos_table = weights["cos_table"]
        self._sin_table = weights["sin_table"]
        self._layer_weights_packed = _pack_layer_weights(
            weights["layer_weights"], self._num_layers, device
        )

        self._attn_scale = 1.0 / math.sqrt(self._head_dim)

        # KV cache
        self._k_cache = torch.zeros(
            self._num_layers, self._num_kv_heads, MAX_SEQ_LEN, self._head_dim,
            dtype=torch.bfloat16, device=device,
        )
        self._v_cache = torch.zeros_like(self._k_cache)

        # Scratch buffers (single-token decode)
        f32 = dict(dtype=torch.float32, device=device)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self._hidden = torch.empty(self._hidden_size, **bf16)
        self._act = torch.empty(self._hidden_size, **f32)
        self._res = torch.empty(self._hidden_size, **f32)
        self._q = torch.empty(q_size, **f32)
        self._k = torch.empty(kv_size, **f32)
        self._v = torch.empty(kv_size, **f32)
        self._attn_out = torch.empty(q_size, **f32)
        self._mlp_inter = torch.empty(self._intermediate_size, **f32)
        self._norm_out = torch.empty(self._hidden_size, **f32)
        self._bmax_vals = torch.empty(4096, **f32)
        self._bmax_idxs = torch.empty(4096, dtype=torch.int32, device=device)
        self._out_token = torch.empty(1, dtype=torch.int32, device=device)

        # Fallback detection
        self.use_fallback = False
        if "cuda" not in device:
            self.use_fallback = True
        else:
            try:
                _get_decode_op()
            except Exception as e:
                if verbose:
                    print(f"CUDA megakernel binding load failed: {e}. "
                          "Falling back to high-fidelity CPU/GPU PyTorch mode.")
                self.use_fallback = True

        if self.use_fallback and "cuda" not in self._device:
            # Cast all weights to float32 for CPU fallback
            self._embed_weight = self._embed_weight.to(torch.float32)
            self._final_norm_weight = self._final_norm_weight.to(torch.float32)
            self._lm_head_weight = self._lm_head_weight.to(torch.float32)
            self._cos_table = self._cos_table.to(torch.float32)
            self._sin_table = self._sin_table.to(torch.float32)
            if self._weights and "layer_weights" in self._weights:
                self._weights["layer_weights"] = [w.to(torch.float32) for w in self._weights["layer_weights"]]
            self._k_cache = self._k_cache.to(torch.float32)
            self._v_cache = self._v_cache.to(torch.float32)

    @torch.inference_mode()
    def prefill(self, prompt_tokens: list[int]):
        """Perform batched prefill pass over prompt tokens.

        Computes prompt activations and KV cache updates in parallel
        using highly-optimized PyTorch / cuBLAS batch operations,
        bypassing autoregressive step roundtrips.
        """
        if not prompt_tokens:
            return
        
        N = len(prompt_tokens)
        device = self._device
        
        # Dual-embedding resolution for text vs speech codec tokens (Fix Qwen3-TTS out of bounds)
        if "text_embed_weight" in self._weights:
            embeds = []
            for t_id in prompt_tokens:
                if t_id < self._embed_weight.shape[0]:
                    # Codec token (direct embedding)
                    embed = self._embed_weight[t_id].unsqueeze(0).to(device)
                else:
                    # Text token (text embedding + MLP projection)
                    text_emb = self._weights["text_embed_weight"][t_id].unsqueeze(0).to(device)
                    h = F.linear(
                        text_emb,
                        self._weights["proj_fc1_w"].to(device),
                        self._weights["proj_fc1_b"].to(device),
                    )
                    h = F.silu(h)
                    embed = F.linear(
                        h,
                        self._weights["proj_fc2_w"].to(device),
                        self._weights["proj_fc2_b"].to(device),
                    )
                embeds.append(embed)
            x = torch.cat(embeds, dim=0)
        else:
            # Fallback for dummy tests / models without dual-embedding
            vocab_size = self._embed_weight.shape[0]
            safe_tokens = [t % vocab_size for t in prompt_tokens]
            x = self._embed_weight[safe_tokens].to(device)
        
        for layer_idx in range(self._num_layers):
            # Extract weights for this layer
            w_idx = layer_idx * 11
            w = self._weights["layer_weights"]
            
            input_ln_w = w[w_idx + 0]
            q_proj_w = w[w_idx + 1]
            k_proj_w = w[w_idx + 2]
            v_proj_w = w[w_idx + 3]
            q_norm_w = w[w_idx + 4]
            k_norm_w = w[w_idx + 5]
            o_proj_w = w[w_idx + 6]
            post_attn_ln_w = w[w_idx + 7]
            gate_proj_w = w[w_idx + 8]
            up_proj_w = w[w_idx + 9]
            down_proj_w = w[w_idx + 10]
            
            # Input layernorm
            x_norm = _rms_norm(x, input_ln_w)
            
            # Project Q, K, V
            q = F.linear(x_norm, q_proj_w)  # [N, Q_SIZE]
            k = F.linear(x_norm, k_proj_w)  # [N, KV_SIZE]
            v = F.linear(x_norm, v_proj_w)  # [N, KV_SIZE]
            
            # Reshape to [N, num_heads, head_dim] before Q/K norm
            q = q.view(N, self._num_q_heads, self._head_dim)
            k = k.view(N, self._num_kv_heads, self._head_dim)
            v = v.view(N, self._num_kv_heads, self._head_dim)

            # Apply Q/K Norm head-wise
            q = _rms_norm(q, q_norm_w)
            k = _rms_norm(k, k_norm_w)
            
            # Apply RoPE for each token in prompt
            # Qwen3 uses the half-rotate convention: split into two halves,
            # negate the second half, and concatenate as [-x2, x1].
            # cos/sin tables are [MAX_SEQ_LEN, HEAD_DIM] via repeat(1,2).
            cos = self._cos_table[:N].unsqueeze(1)  # [N, 1, HEAD_DIM]
            sin = self._sin_table[:N].unsqueeze(1)  # [N, 1, HEAD_DIM]
            
            half_dim = self._head_dim // 2
            q_rot = torch.cat([-q[..., half_dim:], q[..., :half_dim]], dim=-1)
            k_rot = torch.cat([-k[..., half_dim:], k[..., :half_dim]], dim=-1)
            q = q * cos + q_rot * sin
            k = k * cos + k_rot * sin
            
            # Store keys/values directly into preallocated KV cache
            self._k_cache[layer_idx, :, :N, :] = k.transpose(0, 1)
            self._v_cache[layer_idx, :, :N, :] = v.transpose(0, 1)
            
            # Perform self-attention over prompt sequence
            q_t = q.transpose(0, 1)  # [num_q_heads, N, head_dim]
            k_t = k.transpose(0, 1)  # [num_kv_heads, N, head_dim]
            v_t = v.transpose(0, 1)  # [num_kv_heads, N, head_dim]

            # Repeat KV heads for GQA (Grouped Query Attention) compatibility
            if self._num_kv_heads < self._num_q_heads:
                num_groups = self._num_q_heads // self._num_kv_heads
                k_t = k_t.repeat_interleave(num_groups, dim=0)
                v_t = v_t.repeat_interleave(num_groups, dim=0)
            
            # Transposed self-attention matching causal mask
            scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * self._attn_scale  # [num_heads, N, N]
            
            # Causal mask: fill upper triangle with -inf
            mask = torch.triu(torch.full((N, N), float('-inf'), device=device, dtype=scores.dtype), diagonal=1)
            scores = scores + mask.unsqueeze(0)
            
            attn_weights = F.softmax(scores, dim=-1)
            context = torch.matmul(attn_weights, v_t)  # [num_heads, N, head_dim]
            
            # Reshape back to [N, q_size]
            attn_out = context.transpose(0, 1).reshape(N, self._num_q_heads * self._head_dim)
            
            # Output projection + residual
            attn_out = F.linear(attn_out, o_proj_w)
            x = x + attn_out
            
            # MLP postnorm
            x_norm = _rms_norm(x, post_attn_ln_w)
            
            # MLP gate/up/down
            gate = F.linear(x_norm, gate_proj_w)
            up = F.linear(x_norm, up_proj_w)
            mlp_out = F.linear(F.silu(gate) * up, down_proj_w)
            x = x + mlp_out
            
        # Final update position
        self._position = N

    @torch.inference_mode()
    def _step_fallback(self, token_id: int) -> tuple[int, torch.Tensor]:
        """Fallback step path in pure PyTorch.

        Returns:
            (next_token_id, hidden_state) where hidden_state is the
            post-final-norm activation [1, hidden_size] needed by the
            Code Predictor to predict codebooks 1-15.
        """
        device = self._device
        pos = self._position
        
        # Load embedding for single token, unsqueeze to keep shape as [1, HIDDEN_SIZE]
        x = self._embed_weight[token_id].to(device).unsqueeze(0)  # [1, HIDDEN_SIZE]
        
        for layer_idx in range(self._num_layers):
            w_idx = layer_idx * 11
            w = self._weights["layer_weights"]
            
            input_ln_w = w[w_idx + 0]
            q_proj_w = w[w_idx + 1]
            k_proj_w = w[w_idx + 2]
            v_proj_w = w[w_idx + 3]
            q_norm_w = w[w_idx + 4]
            k_norm_w = w[w_idx + 5]
            o_proj_w = w[w_idx + 6]
            post_attn_ln_w = w[w_idx + 7]
            gate_proj_w = w[w_idx + 8]
            up_proj_w = w[w_idx + 9]
            down_proj_w = w[w_idx + 10]
            
            x_norm = _rms_norm(x, input_ln_w)
            
            q = F.linear(x_norm, q_proj_w)  # [1, Q_SIZE]
            k = F.linear(x_norm, k_proj_w)  # [1, KV_SIZE]
            v = F.linear(x_norm, v_proj_w)  # [1, KV_SIZE]
            
            # Reshape to [1, num_heads, head_dim] before Q/K norm
            q = q.view(1, self._num_q_heads, self._head_dim)
            k = k.view(1, self._num_kv_heads, self._head_dim)
            v = v.view(1, self._num_kv_heads, self._head_dim)

            # Apply Q/K Norm head-wise
            q = _rms_norm(q, q_norm_w)
            k = _rms_norm(k, k_norm_w)
            
            # Apply RoPE (same half-rotate convention as prefill)
            cos = self._cos_table[pos].unsqueeze(0).unsqueeze(1)  # [1, 1, HEAD_DIM]
            sin = self._sin_table[pos].unsqueeze(0).unsqueeze(1)  # [1, 1, HEAD_DIM]
            
            half_dim = self._head_dim // 2
            q_rot = torch.cat([-q[..., half_dim:], q[..., :half_dim]], dim=-1)
            k_rot = torch.cat([-k[..., half_dim:], k[..., :half_dim]], dim=-1)
            q = q * cos + q_rot * sin
            k = k * cos + k_rot * sin
            
            # Store in cache
            self._k_cache[layer_idx, :, pos, :] = k.squeeze(0)
            self._v_cache[layer_idx, :, pos, :] = v.squeeze(0)
            
            # Attention over history: 0..pos
            k_history = self._k_cache[layer_idx, :, :pos+1, :]  # [num_kv_heads, pos+1, head_dim]
            v_history = self._v_cache[layer_idx, :, :pos+1, :]  # [num_kv_heads, pos+1, head_dim]

            # Repeat KV heads for GQA (Grouped Query Attention) compatibility
            if self._num_kv_heads < self._num_q_heads:
                num_groups = self._num_q_heads // self._num_kv_heads
                k_history = k_history.repeat_interleave(num_groups, dim=0)
                v_history = v_history.repeat_interleave(num_groups, dim=0)
            
            q_t = q.transpose(0, 1)  # [num_q_heads, 1, head_dim]
            
            scores = torch.matmul(q_t, k_history.transpose(-1, -2)) * self._attn_scale  # [num_heads, 1, pos+1]
            attn_weights = F.softmax(scores, dim=-1)
            context = torch.matmul(attn_weights, v_history)  # [num_heads, 1, head_dim]
            
            # Flatten context back to [1, q_size]
            attn_out = context.transpose(0, 1).reshape(1, self._num_q_heads * self._head_dim)
            attn_out = F.linear(attn_out, o_proj_w)
            x = x + attn_out
            
            x_norm = _rms_norm(x, post_attn_ln_w)
            
            gate = F.linear(x_norm, gate_proj_w)
            up = F.linear(x_norm, up_proj_w)
            mlp_out = F.linear(F.silu(gate) * up, down_proj_w)
            x = x + mlp_out
            
        # Final Norm — this is the hidden state the Code Predictor needs
        hidden_state = _rms_norm(x, self._final_norm_weight)  # [1, HIDDEN_SIZE]
        
        # LM head
        logits = F.linear(hidden_state, self._lm_head_weight)  # [1, VOCAB_SIZE]
        
        # Argmax
        next_token = torch.argmax(logits, dim=-1).item()
        self._position += 1
        return next_token, hidden_state

    def step(self, token_id: int) -> tuple[int, torch.Tensor]:
        """Decode one token.

        Returns:
            (next_token_id, hidden_state) tuple. The hidden_state is
            the post-final-norm activation vector [1, hidden_size],
            which the Code Predictor uses to predict codebooks 1-15.
        """
        if self.use_fallback:
            return self._step_fallback(token_id)

        decode_op = _get_decode_op()
        decode_op(
            self._out_token,
            token_id,
            self._embed_weight,
            self._layer_weights_packed,
            self._final_norm_weight,
            self._lm_head_weight,
            self._cos_table,
            self._sin_table,
            self._k_cache,
            self._v_cache,
            self._hidden,
            self._act,
            self._res,
            self._q,
            self._k,
            self._v,
            self._attn_out,
            self._mlp_inter,
            self._norm_out,
            self._bmax_vals,
            self._bmax_idxs,
            self._num_layers,
            self._position,
            MAX_SEQ_LEN,
            self._attn_scale,
        )
        self._position += 1
        # On the CUDA path, _norm_out holds the post-final-norm hidden state
        # (written by the kernel before the LM head argmax).
        hidden_state = self._norm_out.unsqueeze(0)  # [1, hidden_size]
        return self._out_token.item(), hidden_state

    def reset(self):
        """Clear KV cache and reset position for a new utterance."""
        self._position = 0
        self._k_cache.zero_()
        self._v_cache.zero_()

    @property
    def position(self) -> int:
        return self._position
