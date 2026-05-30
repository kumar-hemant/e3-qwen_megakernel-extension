"""Unit tests for the complete Qwen3-TTS pipeline."""

import unittest
from unittest.mock import MagicMock, AsyncMock, patch
import numpy as np
import torch

from tts_server.qwen3_tts_pipeline import Qwen3TTSPipeline, TTSMetrics


class TestTTSPipeline(unittest.TestCase):
    """Tests for the full pipeline orchestration."""

    @patch("tts_server.qwen3_tts_pipeline.TTSTokenizer")
    @patch("tts_server.qwen3_tts_pipeline.CodePredictor")
    @patch("tts_server.qwen3_tts_pipeline.MimiDecoder")
    def test_pipeline_initialization(self, mock_mimi, mock_predictor, mock_tokenizer):
        """Test pipeline correctly initializes all sub-components."""
        with patch("megakernel.qwen_tts_megakernel.engine.MegakernelDecodeEngine") as mock_engine:
            pipeline = Qwen3TTSPipeline(
                model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False
            )
            pipeline.initialize()

            self.assertTrue(pipeline._initialized)
            mock_tokenizer.assert_called_once()
            mock_predictor.assert_called_once()
            mock_mimi.assert_called_once()

    @patch("tts_server.qwen3_tts_pipeline.TTSTokenizer")
    @patch("tts_server.qwen3_tts_pipeline.CodePredictor")
    @patch("tts_server.qwen3_tts_pipeline.MimiDecoder")
    def test_synthesize_sync(self, mock_mimi, mock_predictor, mock_tokenizer):
        """Test synchronous synthesis returns audio array and metrics."""
        with patch("megakernel.qwen_tts_megakernel.engine.MegakernelDecodeEngine") as mock_engine:
            pipeline = Qwen3TTSPipeline(
                model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False
            )
            pipeline.initialize()

            # Mock mimi PCM conversion
            mock_mimi_inst = mock_mimi.return_value
            mock_mimi_inst.audio_to_pcm16.return_value = b"\x00\x00" * 1920
            mock_mimi_inst.sample_rate = 24000

            audio, metrics = pipeline.synthesize_sync("Hello world")
            self.assertIsInstance(audio, np.ndarray)
            self.assertIsInstance(metrics, TTSMetrics)

    def test_metrics_dataclass(self):
        """Test TTSMetrics default values."""
        metrics = TTSMetrics()
        self.assertEqual(metrics.ttfc_ms, 0.0)
        self.assertEqual(metrics.rtf, 0.0)
        self.assertEqual(metrics.total_tokens, 0)
        self.assertEqual(metrics.chunk_count, 0)

    def test_reset_calls_engine_reset(self):
        """Test that pipeline.reset() calls engine.reset()."""
        pipeline = Qwen3TTSPipeline(device="cpu", verbose=False)
        mock_engine = MagicMock()
        pipeline._engine = mock_engine
        pipeline.reset()
        mock_engine.reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
