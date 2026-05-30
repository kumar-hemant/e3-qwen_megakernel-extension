"""Unit tests for the Pipecat custom TTS service integration."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pipecat_service.qwen3_tts_service import Qwen3MegakernelTTSService


class TestPipecatIntegration(unittest.TestCase):
    """Tests for Pipecat WebSocket connection and frame processing."""

    @patch("websockets.connect")
    def test_run_tts_websocket_streaming(self, mock_ws_connect):
        """Test that run_tts correctly formats request and yields audio packets."""
        mock_ws = AsyncMock()
        mock_ws_connect.return_value.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_ws_connect.return_value.__aexit__ = AsyncMock()
        
        # Simulate websocket yielding audio bytes, then a done message
        mock_ws.__aiter__.return_value = [
            b"\x01\x02" * 960,
            b"\x03\x04" * 960,
            '{"done": true, "metrics": {"ttfc_ms": 45.2, "rtf": 0.08, "talker_tok_s": 1050}}'
        ]

        service = Qwen3MegakernelTTSService(
            server_url="ws://localhost:8765/tts",
            voice="default",
            sample_rate=24000
        )

        async def run_test():
            results = []
            async for chunk in service.run_tts("Hello text"):
                results.append(chunk)
            return results

        import asyncio
        chunks = asyncio.run(run_test())

        # Assertions
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["sample_rate"], 24000)
        self.assertEqual(chunks[0]["num_channels"], 1)
        self.assertEqual(len(chunks[0]["audio"]), 1920)
        
        # Verify socket request payload
        mock_ws.send.assert_called_once()
        sent_payload = mock_ws.send.call_args[0][0]
        self.assertIn('"text": "Hello text"', sent_payload)
        self.assertIn('"voice": "default"', sent_payload)


if __name__ == "__main__":
    unittest.main()
