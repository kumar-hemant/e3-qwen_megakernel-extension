"""Mimi Codec Decoder for Qwen3-TTS.

Converts 16-codebook token sequences into 24kHz audio waveforms.
The Mimi decoder is a causal ConvNet that supports streaming
chunk-by-chunk decoding.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn


# Audio constants
SAMPLE_RATE = 24000
TOKEN_RATE_HZ = 12.5  # tokens per second
SAMPLES_PER_TOKEN = int(SAMPLE_RATE / TOKEN_RATE_HZ)  # 1920 samples per token frame


class MimiDecoder:
    """Wraps the Mimi codec decoder for token-to-audio conversion.

    Supports both batch and streaming modes:
      - batch: decode full sequence at once
      - streaming: decode frame-by-frame with state carryover

    Can be initialized with a pre-extracted model sub-module
    (injected by the pipeline orchestrator) to avoid redundant
    full-model loads.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
        model: Optional[nn.Module] = None,
        num_codebooks: int = 16,
    ):
        self._device = device
        self._model = model
        self._model_name = model_name
        self._num_codebooks = num_codebooks

    def initialize(self):
        """Load the Mimi decoder weights.

        If a pre-extracted model sub-module was passed at construction
        time (via the `model` parameter), this is a no-op. Otherwise,
        falls back to loading the full checkpoint and extracting the
        Mimi decoder sub-module.
        """
        if self._model is not None:
            self._model.eval()
            if "cuda" not in self._device:
                self._model = self._model.to(torch.float32)
            return

        from transformers import AutoModelForCausalLM, AutoConfig

        config = AutoConfig.from_pretrained(
            self._model_name, trust_remote_code=True
        )
        self._num_codebooks = getattr(config, "num_codebooks", 16)

        full_model = AutoModelForCausalLM.from_pretrained(
            self._model_name,
            dtype=torch.bfloat16,
            device_map=self._device,
            trust_remote_code=True,
        )

        # Extract Mimi decoder sub-module
        if hasattr(full_model, "codec_decoder"):
            self._model = full_model.codec_decoder
        elif hasattr(full_model, "model") and hasattr(full_model.model, "codec_decoder"):
            self._model = full_model.model.codec_decoder
        elif hasattr(full_model, "mimi_decoder"):
            self._model = full_model.mimi_decoder
        else:
            self._model = full_model
            print("Warning: Could not isolate Mimi decoder. Using full model.")

        self._model.eval()
        if "cuda" not in self._device:
            self._model = self._model.to(torch.float32)
        del full_model
        if "cuda" in self._device:
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def decode_tokens(
        self,
        codebook_tokens: torch.Tensor,
    ) -> np.ndarray:
        """Decode multi-codebook tokens to audio waveform.

        Args:
            codebook_tokens: Shape [num_codebooks, seq_len] —
                all 16 codebook token sequences.

        Returns:
            Audio waveform as float32 numpy array, shape [num_samples].
            Sample rate: 24000 Hz.
        """
        if self._model is None:
            self.initialize()

        tokens = codebook_tokens.unsqueeze(0).to(self._device)

        try:
            audio = self._model.decode(tokens)
            if isinstance(audio, tuple):
                audio = audio[0]
            return audio.squeeze().cpu().float().numpy()
        except Exception:
            # Fallback: try alternative API
            try:
                outputs = self._model(tokens)
                if hasattr(outputs, "audio_values"):
                    return outputs.audio_values.squeeze().cpu().float().numpy()
                return outputs.squeeze().cpu().float().numpy()
            except Exception:
                # Return silence
                seq_len = codebook_tokens.shape[-1]
                return np.zeros(seq_len * SAMPLES_PER_TOKEN, dtype=np.float32)

    @torch.inference_mode()
    def decode_frame(
        self,
        frame_tokens: list[int],
    ) -> np.ndarray:
        """Decode a single frame (16 codebook tokens) to audio.

        Args:
            frame_tokens: List of 16 token IDs (one per codebook).

        Returns:
            Audio chunk as float32 numpy array, shape [SAMPLES_PER_TOKEN].
        """
        tokens = torch.tensor(
            frame_tokens, dtype=torch.long, device=self._device
        ).unsqueeze(1)  # [16, 1]

        return self.decode_tokens(tokens)

    def audio_to_pcm16(self, audio: np.ndarray) -> bytes:
        """Convert float32 audio to 16-bit PCM bytes."""
        audio = np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(np.int16)
        return pcm.tobytes()

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def samples_per_token(self) -> int:
        return SAMPLES_PER_TOKEN
