"""Unit tests for the adapted megakernel decode engine."""

import unittest
from unittest.mock import MagicMock, patch
import torch

from megakernel.qwen_tts_megakernel.engine import MegakernelDecodeEngine, DecodeMetrics
from megakernel.qwen_tts_megakernel.model import Decoder
from conftest import get_dummy_weights, get_dummy_config


class TestMegakernelEngine(unittest.TestCase):
    """Tests for the Megakernel decode engine wrappers and weight packing."""

    def test_decode_metrics(self):
        """Test metrics calculation."""
        metrics = DecodeMetrics(total_tokens=10, total_time_ms=100.0)
        self.assertEqual(metrics.total_tokens, 10)
        self.assertEqual(metrics.total_time_ms, 100.0)
        metrics.tokens_per_second = metrics.total_tokens / (metrics.total_time_ms / 1000.0)
        self.assertEqual(metrics.tokens_per_second, 100.0)

    @patch("megakernel.qwen_tts_megakernel.model.load_weights")
    @patch("megakernel.qwen_tts_megakernel.model._pack_layer_weights")
    def test_decoder_cpu_fallback_step(self, mock_pack, mock_load):
        """Test that the decoder uses fallback path on CPU and returns (token, hidden_state)."""
        dummy_weights = get_dummy_weights()
        config = get_dummy_config()
        mock_load.return_value = (dummy_weights, MagicMock(), config)
        mock_pack.return_value = torch.zeros(8 * 11 * 8, dtype=torch.uint8)

        # On CPU, decoder should use fallback (no CUDA kernel available)
        decoder = Decoder(model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False)
        self.assertTrue(decoder.use_fallback, "CPU decoder should use fallback path")

        # step() should return (next_token: int, hidden_state: Tensor)
        next_tok, hidden_state = decoder.step(5)
        self.assertIsInstance(next_tok, int)
        self.assertIsInstance(hidden_state, torch.Tensor)
        self.assertEqual(hidden_state.shape, (1, 1024))
        self.assertEqual(decoder.position, 1)

        # Test reset
        decoder.reset()
        self.assertEqual(decoder.position, 0)

    @patch("megakernel.qwen_tts_megakernel.model.load_weights")
    @patch("megakernel.qwen_tts_megakernel.model._pack_layer_weights")
    def test_prefill_and_fallback_step(self, mock_pack, mock_load):
        """Test the pure PyTorch fallback prefill and step execution pathways."""
        dummy_weights = get_dummy_weights()
        config = get_dummy_config()
        mock_load.return_value = (dummy_weights, MagicMock(), config)
        mock_pack.return_value = torch.zeros(8 * 11 * 8, dtype=torch.uint8)

        decoder = Decoder(model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False)
        self.assertTrue(decoder.use_fallback)

        # Test prefill over a batch of prompt tokens
        prompt_tokens = [1, 2, 3, 4, 5]
        decoder.prefill(prompt_tokens)
        self.assertEqual(decoder.position, 5)

        # Test subsequent step — returns (int, Tensor) tuple
        next_tok, hidden_state = decoder.step(6)
        self.assertEqual(decoder.position, 6)
        self.assertIsInstance(next_tok, int)
        self.assertIsInstance(hidden_state, torch.Tensor)
        self.assertEqual(hidden_state.shape, (1, 1024))

    @patch("megakernel.qwen_tts_megakernel.model.load_weights")
    @patch("megakernel.qwen_tts_megakernel.model._pack_layer_weights")
    def test_hidden_state_dimensions(self, mock_pack, mock_load):
        """Test that hidden states have correct dimensions for Code Predictor."""
        dummy_weights = get_dummy_weights()
        config = get_dummy_config()
        mock_load.return_value = (dummy_weights, MagicMock(), config)
        mock_pack.return_value = torch.zeros(8 * 11 * 8, dtype=torch.uint8)

        decoder = Decoder(model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False)

        # Prefill a short prompt
        decoder.prefill([1, 2, 3])

        # Decode multiple steps and verify hidden state shape is consistent
        for token_id in [4, 5, 6]:
            next_tok, hidden_state = decoder.step(token_id)
            self.assertEqual(hidden_state.shape, (1, 1024),
                             f"Hidden state should be [1, hidden_size] at position {decoder.position}")
            self.assertTrue(hidden_state.dtype in (torch.float32, torch.bfloat16))

    @patch("megakernel.qwen_tts_megakernel.model.load_weights")
    @patch("megakernel.qwen_tts_megakernel.model._pack_layer_weights")
    def test_reset_clears_kv_cache(self, mock_pack, mock_load):
        """Test that reset properly clears KV cache and position."""
        dummy_weights = get_dummy_weights()
        config = get_dummy_config()
        mock_load.return_value = (dummy_weights, MagicMock(), config)
        mock_pack.return_value = torch.zeros(8 * 11 * 8, dtype=torch.uint8)

        decoder = Decoder(model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base", device="cpu", verbose=False)
        decoder.prefill([1, 2, 3])
        decoder.step(4)
        self.assertGreater(decoder.position, 0)

        decoder.reset()
        self.assertEqual(decoder.position, 0)
        self.assertTrue(torch.all(decoder._k_cache == 0))
        self.assertTrue(torch.all(decoder._v_cache == 0))


if __name__ == "__main__":
    unittest.main()
