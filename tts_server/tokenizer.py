"""Tokenizer wrapper for Qwen3-TTS.

Handles encoding text prompts into the token format expected by
the Qwen3-TTS talker decoder, including special tokens for
text/audio boundaries.
"""

from typing import Optional
import torch


class TTSTokenizer:
    """Wraps the Qwen3-TTS tokenizer for TTS-specific encoding.

    The Qwen3-TTS tokenizer produces a dual-track sequence:
        [text_tokens] [SEP] [audio_start] ... (autoregressive decode)

    This class handles the encoding side; the talker decoder
    generates the audio token portion autoregressively.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"):
        from transformers import AutoTokenizer, AutoConfig
        try:
            from qwen_tts.core.models import Qwen3TTSConfig
            AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
        except ImportError:
            pass

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self._config = AutoConfig.from_pretrained(
            model_name, trust_remote_code=True
        )

        # Extract special token IDs from config
        self.eos_token_id = self._tokenizer.eos_token_id
        self.pad_token_id = getattr(self._tokenizer, "pad_token_id", 0)

        # TTS-specific tokens (these vary by model version)
        self.audio_start_token_id = getattr(
            self._config, "audio_start_token_id", None
        )
        if self.audio_start_token_id is None:
            self.audio_start_token_id = getattr(
                self._config, "codec_bos_id", None
            )
        if self.audio_start_token_id is None:
            self.audio_start_token_id = 2149 # fallback

        self.audio_end_token_id = getattr(
            self._config, "audio_end_token_id", None
        )
        if self.audio_end_token_id is None:
            self.audio_end_token_id = getattr(
                self._config, "codec_eos_token_id", None
            )
        if self.audio_end_token_id is None:
            self.audio_end_token_id = 2150 # fallback

    def encode_tts_prompt(
        self,
        text: str,
        voice_prompt: Optional[str] = None,
        speaker_id: Optional[str] = None,
    ) -> list[int]:
        """Encode text into token IDs for TTS generation.

        Args:
            text: The text to synthesize.
            voice_prompt: Optional voice/style description.
            speaker_id: Optional speaker identifier.

        Returns:
            List of token IDs ready for the talker decoder.
        """
        # Build the prompt with TTS-specific formatting
        if voice_prompt:
            prompt = f"<|speaker|>{voice_prompt}<|text_start|>{text}<|text_end|>"
        elif speaker_id:
            prompt = f"<|speaker_id|>{speaker_id}<|text_start|>{text}<|text_end|>"
        else:
            prompt = f"<|text_start|>{text}<|text_end|>"

        # Try model-specific encoding first
        try:
            input_ids = self._tokenizer.encode(
                prompt, add_special_tokens=True
            )
        except Exception:
            # Fallback: simple encoding
            input_ids = self._tokenizer.encode(text, add_special_tokens=True)

        return input_ids

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decode token IDs back to text (for debugging)."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    @property
    def vocab_size(self) -> int:
        return len(self._tokenizer)
