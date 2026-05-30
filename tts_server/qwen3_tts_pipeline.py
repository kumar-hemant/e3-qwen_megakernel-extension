"""Full Qwen3-TTS pipeline: Text → Talker → Code Predictor → Mimi → Audio.

Orchestrates all three model components with streaming support.
The talker uses the megakernel for maximum decode speed.

Architecture (single-load):
    The full Qwen3-TTS model is loaded ONCE during initialization.
    Sub-modules (talker, code predictor, mimi decoder) are extracted
    and passed to their respective wrappers. This avoids triple-loading
    a ~2GB+ model which would OOM on the target RTX 5090.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .tokenizer import TTSTokenizer
from .code_predictor import CodePredictor
from .mimi_decoder import MimiDecoder, SAMPLE_RATE, SAMPLES_PER_TOKEN


@dataclass
class TTSMetrics:
    """End-to-end TTS performance metrics."""
    ttfc_ms: float = 0.0           # Time to first audio chunk
    rtf: float = 0.0               # Real-time factor
    total_audio_duration_s: float = 0.0
    total_generation_time_s: float = 0.0
    talker_tokens_per_sec: float = 0.0
    total_tokens: int = 0
    chunk_count: int = 0


class Qwen3TTSPipeline:
    """Complete Qwen3-TTS synthesis pipeline.

    Architecture:
        Text → Tokenize → [Talker via Megakernel] → Code Predictor → Mimi → Audio

    The talker generates codebook-0 tokens autoregressively using
    the megakernel (~1000 tok/s on RTX 5090). For each token:
      1. Talker produces (token_id, hidden_state) per decode step
      2. Code predictor uses hidden_state to predict codebooks 1-15 (~2ms)
      3. Mimi decoder converts all 16 codebooks to audio (~5ms)
      4. Audio chunk is yielded immediately (streaming)

    At 12.5 Hz token rate and ~1ms decode per token:
      RTF ≈ (1ms + 2ms + 5ms) / 80ms = 0.1 — well under 0.15 target
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
        verbose: bool = True,
    ):
        self._model_name = model_name
        self._device = device
        self._verbose = verbose
        self._initialized = False

        self._tokenizer: Optional[TTSTokenizer] = None
        self._engine = None  # MegakernelDecodeEngine
        self._code_predictor: Optional[CodePredictor] = None
        self._mimi_decoder: Optional[MimiDecoder] = None

    def initialize(self):
        """Load all model components. Call once before synthesis.

        The full model is loaded once and sub-modules are extracted
        and shared/injected to avoid redundant memory usage.
        """
        if self._initialized:
            return

        if self._verbose:
            print("Initializing Qwen3-TTS pipeline...")

        # 1. Tokenizer
        self._tokenizer = TTSTokenizer(self._model_name)
        if self._verbose:
            print("  ✓ Tokenizer loaded")

        # Register custom qwen3_tts architecture in transformers
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
            from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
            AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
            AutoModelForCausalLM.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
        except ImportError:
            pass

        # Load full model once to extract/inject submodules (Fix #2)
        full_model = None
        try:
            from transformers import AutoModelForCausalLM
            if self._verbose:
                print(f"Loading full model '{self._model_name}' once...")
            full_model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                dtype=torch.bfloat16,
                device_map=self._device,
                trust_remote_code=True,
            )
        except Exception as e:
            if self._verbose:
                print(f"  ⚠️ Could not pre-load full model: {e}")
                print("     Sub-components will load independently if needed.")

        # 2. Megakernel decode engine (talker)
        from megakernel.qwen_tts_megakernel.engine import MegakernelDecodeEngine
        self._engine = MegakernelDecodeEngine(
            model_name=self._model_name,
            device=self._device,
            verbose=self._verbose,
            model=full_model,
        )
        self._engine.initialize()
        if self._verbose:
            print("  ✓ Megakernel engine loaded")

        # Extract code predictor sub-module
        code_predictor_sub = None
        if full_model is not None:
            if hasattr(full_model, "code_predictor"):
                code_predictor_sub = full_model.code_predictor
            elif hasattr(full_model, "model") and hasattr(full_model.model, "code_predictor"):
                code_predictor_sub = full_model.model.code_predictor
            else:
                code_predictor_sub = full_model

        # 3. Code predictor
        self._code_predictor = CodePredictor(
            model_name=self._model_name,
            device=self._device,
            model=code_predictor_sub,
        )
        self._code_predictor.initialize()
        if self._verbose:
            print("  ✓ Code predictor loaded")

        # Extract Mimi decoder sub-module
        mimi_sub = None
        if full_model is not None:
            if hasattr(full_model, "codec_decoder"):
                mimi_sub = full_model.codec_decoder
            elif hasattr(full_model, "model") and hasattr(full_model.model, "codec_decoder"):
                mimi_sub = full_model.model.codec_decoder
            elif hasattr(full_model, "mimi_decoder"):
                mimi_sub = full_model.mimi_decoder
            else:
                mimi_sub = full_model

        # 4. Mimi decoder
        self._mimi_decoder = MimiDecoder(
            model_name=self._model_name,
            device=self._device,
            model=mimi_sub,
        )
        self._mimi_decoder.initialize()
        if self._verbose:
            print("  ✓ Mimi decoder loaded")

        if "cuda" in self._device:
            torch.cuda.empty_cache()

        self._initialized = True
        if self._verbose:
            print("Pipeline ready.")

    async def synthesize_stream(
        self,
        text: str,
        voice_prompt: Optional[str] = None,
        max_tokens: int = 2048,
    ) -> AsyncIterator[tuple[bytes, TTSMetrics]]:
        """Stream audio chunks as they're generated.

        Yields:
            (pcm_bytes, metrics) tuples. Each pcm_bytes chunk is
            16-bit PCM mono audio at 24000 Hz.
        """
        if not self._initialized:
            self.initialize()

        metrics = TTSMetrics()
        pipeline_start = time.perf_counter()

        # Encode text to token IDs
        input_ids = self._tokenizer.encode_tts_prompt(text, voice_prompt)

        # Stream tokens from the megakernel talker
        eos_id = self._tokenizer.audio_end_token_id
        if eos_id is None:
            eos_id = self._tokenizer.eos_token_id
        codebook0_buffer = []
        token_position = 0

        try:
            async for token_id, hidden_state, decode_metrics in self._engine.decode_stream(
                input_ids, max_tokens=max_tokens, eos_token_id=eos_id
            ):
                metrics.total_tokens += 1
                metrics.talker_tokens_per_sec = decode_metrics.tokens_per_second

                # Accumulate codebook-0 token
                codebook0_buffer.append(token_id)
                token_position += 1

                # Process frame: predict remaining codebooks + decode to audio
                # Each token = 80ms of audio at 12.5 Hz

                # Code predictor: codebooks 1-15 from talker hidden state
                remaining_cbs = self._code_predictor.predict_streaming(
                    hidden_state, token_position
                )

                # Assemble all 16 codebook tokens for this frame
                frame_tokens = [token_id] + (
                    remaining_cbs if isinstance(remaining_cbs, list)
                    else remaining_cbs[:15]
                )
                # Pad to 16 if needed
                while len(frame_tokens) < 16:
                    frame_tokens.append(0)
                frame_tokens = frame_tokens[:16]

                # Mimi decode: tokens → audio
                audio_chunk = self._mimi_decoder.decode_frame(frame_tokens)
                pcm_bytes = self._mimi_decoder.audio_to_pcm16(audio_chunk)

                # Update metrics
                now = time.perf_counter()
                elapsed = now - pipeline_start
                metrics.total_generation_time_s = elapsed
                metrics.chunk_count += 1
                metrics.total_audio_duration_s = token_position / 12.5

                if metrics.chunk_count == 1:
                    metrics.ttfc_ms = elapsed * 1000

                metrics.rtf = (
                    metrics.total_generation_time_s / metrics.total_audio_duration_s
                    if metrics.total_audio_duration_s > 0 else 0
                )

                yield pcm_bytes, metrics
        finally:
            if self._verbose:
                print("Synthesize stream generator exited. Resetting pipeline engine.")
            self.reset()

    def synthesize_sync(
        self,
        text: str,
        voice_prompt: Optional[str] = None,
        max_tokens: int = 2048,
    ) -> tuple[np.ndarray, TTSMetrics]:
        """Synchronous synthesis. Returns full audio + metrics.

        Safe to call from non-async contexts. Creates a new event loop
        if one is not already running.
        """
        audio_chunks = []
        metrics = TTSMetrics()

        async def _run():
            nonlocal metrics
            async for pcm_bytes, m in self.synthesize_stream(
                text, voice_prompt, max_tokens
            ):
                audio_chunks.append(
                    np.frombuffer(pcm_bytes, dtype=np.int16)
                )
                metrics = m

        # Use existing loop if available, otherwise create one
        try:
            loop = asyncio.get_running_loop()
            # Already in an async context — this shouldn't happen in
            # normal usage, but handle it gracefully.
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(lambda: asyncio.run(_run())).result()
        except RuntimeError:
            # No running loop — safe to create one
            asyncio.run(_run())

        if audio_chunks:
            full_audio = np.concatenate(audio_chunks)
            return full_audio.astype(np.float32) / 32767.0, metrics
        return np.array([], dtype=np.float32), metrics

    def reset(self):
        """Reset the internal states of the pipeline components."""
        if self._engine:
            self._engine.reset()

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE
