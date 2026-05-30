"""Streaming decode engine wrapping the megakernel Decoder.

Provides an async interface for streaming token generation,
suitable for integration with the TTS pipeline server.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class DecodeMetrics:
    """Performance metrics for a single decode session."""
    total_tokens: int = 0
    total_time_ms: float = 0.0
    first_token_time_ms: float = 0.0
    tokens_per_second: float = 0.0
    per_step_times_ms: list[float] = field(default_factory=list)


class MegakernelDecodeEngine:
    """High-level async streaming interface over the CUDA megakernel.

    Usage:
        engine = MegakernelDecodeEngine(model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base")

        async for token_id, hidden_state, metrics in engine.decode_stream(input_ids):
            # token_id: codebook-0 token
            # hidden_state: [1, hidden_size] tensor for Code Predictor
            if token_id == eos_token:
                break
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
        verbose: bool = True,
        max_seq_len: int = 4096,
        model: Optional[torch.nn.Module] = None,
        weights: Optional[dict] = None,
        tokenizer=None,
        config: Optional[dict] = None,
    ):
        self._device = device
        self._max_seq_len = max_seq_len
        self._decoder = None
        self._model_name = model_name
        self._verbose = verbose
        self._initialized = False
        
        # Injection fields
        self._injected_model = model
        self._injected_weights = weights
        self._injected_tokenizer = tokenizer
        self._injected_config = config

    def initialize(self):
        """Load model weights and compile CUDA kernel (blocking)."""
        if self._initialized:
            return

        from .model import Decoder
        self._decoder = Decoder(
            weights=self._injected_weights,
            tokenizer=self._injected_tokenizer,
            config=self._injected_config,
            model_name=self._model_name,
            device=self._device,
            verbose=self._verbose,
            model=self._injected_model,
        )
        self._initialized = True

    def _ensure_initialized(self):
        if not self._initialized:
            self.initialize()

    async def decode_stream(
        self,
        input_ids: list[int],
        max_tokens: int = 2048,
        eos_token_id: Optional[int] = None,
    ) -> AsyncIterator[tuple[int, torch.Tensor, DecodeMetrics]]:
        """Autoregressive decode, yielding (token_id, hidden_state, metrics) per step.

        Args:
            input_ids: Prompt token IDs to prefill with.
            max_tokens: Maximum number of new tokens to generate.
            eos_token_id: Stop generation when this token is produced.

        Yields:
            (token_id, hidden_state, metrics) tuples as tokens are decoded.
            hidden_state is a [1, hidden_size] tensor containing the talker's
            post-final-norm activation, which the Code Predictor needs to
            predict codebooks 1-15.
        """
        self._ensure_initialized()
        decoder = self._decoder

        decoder.reset()
        metrics = DecodeMetrics()
        session_start = time.perf_counter()

        # Prefill: process all prompt tokens except the last in parallel
        if len(input_ids) > 1:
            decoder.prefill(input_ids[:-1])

        # Decode: generate new tokens one at a time
        current_token = input_ids[-1]

        for i in range(max_tokens):
            step_start = time.perf_counter()

            # Run one megakernel decode step (~1ms on RTX 5090)
            # Returns (next_token, hidden_state)
            next_token, hidden_state = decoder.step(current_token)

            step_time = (time.perf_counter() - step_start) * 1000
            metrics.per_step_times_ms.append(step_time)
            metrics.total_tokens += 1
            metrics.total_time_ms = (time.perf_counter() - session_start) * 1000

            if metrics.total_tokens == 1:
                metrics.first_token_time_ms = metrics.total_time_ms

            metrics.tokens_per_second = (
                metrics.total_tokens / (metrics.total_time_ms / 1000)
                if metrics.total_time_ms > 0 else 0
            )

            yield next_token, hidden_state, metrics

            if eos_token_id is not None and next_token == eos_token_id:
                break

            current_token = next_token

            # Yield control to the event loop periodically so
            # other async tasks (e.g., audio streaming) can run.
            if i % 10 == 0:
                await asyncio.sleep(0)

    def decode_sync(
        self,
        input_ids: list[int],
        max_tokens: int = 200,
        eos_token_id: Optional[int] = None,
    ) -> tuple[list[int], DecodeMetrics]:
        """Synchronous (blocking) decode. Returns all tokens + metrics."""
        self._ensure_initialized()
        decoder = self._decoder

        decoder.reset()
        metrics = DecodeMetrics()
        session_start = time.perf_counter()

        # Prefill in parallel
        if len(input_ids) > 1:
            decoder.prefill(input_ids[:-1])

        # Decode
        current_token = input_ids[-1]
        output_ids = []

        for i in range(max_tokens):
            step_start = time.perf_counter()
            next_token, _hidden_state = decoder.step(current_token)
            step_time = (time.perf_counter() - step_start) * 1000
            metrics.per_step_times_ms.append(step_time)
            metrics.total_tokens += 1

            output_ids.append(next_token)

            if eos_token_id is not None and next_token == eos_token_id:
                break

            current_token = next_token

        metrics.total_time_ms = (time.perf_counter() - session_start) * 1000
        metrics.first_token_time_ms = metrics.per_step_times_ms[0] if metrics.per_step_times_ms else 0
        metrics.tokens_per_second = (
            metrics.total_tokens / (metrics.total_time_ms / 1000)
            if metrics.total_time_ms > 0 else 0
        )

        return output_ids, metrics

    def reset(self):
        """Clear KV cache for a new utterance."""
        if self._decoder:
            self._decoder.reset()

    @property
    def config(self) -> dict:
        self._ensure_initialized()
        return self._decoder.config
