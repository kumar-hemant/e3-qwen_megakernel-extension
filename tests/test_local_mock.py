"""Local mock server and pipeline tests for hardware-free validation.

Enables developers to test all networking, webserver, client protocol,
and orchestration structures locally without having a GPU (RTX 5090)
or requiring active API keys.
"""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock

import websockets

from tts_server.server import TTSServer
from pipecat_service.qwen3_tts_service import Qwen3MegakernelTTSService


class MockPipeline:
    """Mock pipeline yielding realistic Mimi decoder timing and frames."""
    async def synthesize_stream(self, text, voice_prompt=None):
        import time
        # Simulate time to first chunk (TTFC = 15ms)
        await asyncio.sleep(0.015)
        
        # Stream 5 chunks of 80ms audio at 12.5 Hz (total 400ms)
        class MockMetrics:
            ttfc_ms = 15.0
            rtf = 0.05
            total_tokens = 5
            total_audio_duration_s = 0.4
            total_generation_time_s = 0.02
            talker_tokens_per_sec = 1000.0

        for i in range(5):
            await asyncio.sleep(0.001)  # fast generation
            yield b"\x00" * 1920, MockMetrics()


class TestLocalMock(unittest.TestCase):
    """E2E simulation using a local mock websocket pipeline."""

    def test_mock_streaming_e2e(self):
        """Test mock pipeline over local websocket server loop."""
        # Create mock pipeline directly (no need to patch — we inject it)
        mock_pipeline_inst = MockPipeline()
        
        server = TTSServer(host="127.0.0.1", port=9999, device="cpu")
        server._pipeline = mock_pipeline_inst

        async def run_client_server():
            # Start local server
            async with websockets.serve(server.handle_connection, "127.0.0.1", 9999):
                # Run client streaming
                service = Qwen3MegakernelTTSService(
                    server_url="ws://127.0.0.1:9999/tts",
                    sample_rate=24000
                )
                chunks = []
                async for chunk in service.run_tts("Mock pipeline E2E test"):
                    chunks.append(chunk)
                return chunks

        # Execute client-server test locally
        loop = asyncio.new_event_loop()
        try:
            chunks = loop.run_until_complete(run_client_server())
            self.assertEqual(len(chunks), 5)
            self.assertEqual(len(chunks[0]["audio"]), 1920)
        finally:
            loop.close()


if __name__ == "__main__":
    unittest.main()
