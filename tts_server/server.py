"""WebSocket streaming TTS server.

Exposes the Qwen3-TTS pipeline over WebSocket for consumption
by the Pipecat voice agent and benchmarking tools.

Protocol:
    Client sends JSON: {"text": "Hello world", "voice": "default"}
    Server streams:    binary PCM audio chunks (24kHz, 16-bit, mono)
    Server sends JSON: {"done": true, "metrics": {...}} when complete

Health check: ws://host:port/health
TTS endpoint: ws://host:port/tts
"""

import asyncio
import json
import logging
import os
import signal
import sys
from typing import Optional

import websockets
from websockets.server import WebSocketServerProtocol

from .qwen3_tts_pipeline import Qwen3TTSPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tts-server")


class TTSServer:
    """WebSocket server wrapping the Qwen3-TTS pipeline."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
    ):
        self.host = host
        self.port = port
        self._model_name = model_name
        self._device = device
        self._pipeline = None

    def _ensure_pipeline(self):
        if self._pipeline is None:
            self._pipeline = Qwen3TTSPipeline(
                model_name=self._model_name,
                device=self._device,
                verbose=True,
            )
            self._pipeline.initialize()
            logger.info("TTS pipeline initialized")

    async def handle_connection(
        self, websocket: WebSocketServerProtocol, path: str = ""
    ):
        """Handle a single WebSocket connection with concurrent interrupt handling."""
        ws_path = path
        if hasattr(websocket, "request") and hasattr(websocket.request, "path"):
            ws_path = websocket.request.path
        elif hasattr(websocket, "path"):
            ws_path = websocket.path

        if not ws_path:
            # Fallback to /tts if no path found but it is a valid connection
            ws_path = "/tts"

        if ws_path == "/health":
            await websocket.send(json.dumps({"status": "ok"}))
            return

        if ws_path != "/tts" and ws_path != "/":
            await websocket.send(json.dumps({"error": "Unknown endpoint"}))
            return

        logger.info("Client connected")
        active_task = None

        async def run_synthesis(text: str, voice: Optional[str]):
            nonlocal active_task
            try:
                self._ensure_pipeline()
                logger.info(f"Synthesizing: {text[:80]}...")
                
                chunk_count = 0
                final_metrics = None

                async for pcm_bytes, metrics in self._pipeline.synthesize_stream(
                    text, voice_prompt=voice
                ):
                    # Check if connection is still open before sending
                    await websocket.send(pcm_bytes)
                    chunk_count += 1
                    final_metrics = metrics
                    # Yield to event loop to allow cancellation to check in
                    await asyncio.sleep(0)

                # Send completion message with metrics
                done_msg = {
                    "done": True,
                    "metrics": {
                        "ttfc_ms": round(final_metrics.ttfc_ms, 2) if final_metrics else 0,
                        "rtf": round(final_metrics.rtf, 4) if final_metrics else 0,
                        "total_tokens": final_metrics.total_tokens if final_metrics else 0,
                        "chunks": chunk_count,
                        "audio_duration_s": round(
                            final_metrics.total_audio_duration_s, 2
                        ) if final_metrics else 0,
                        "generation_time_s": round(
                            final_metrics.total_generation_time_s, 2
                        ) if final_metrics else 0,
                        "talker_tok_s": round(
                            final_metrics.talker_tokens_per_sec, 1
                        ) if final_metrics else 0,
                        "sample_rate": 24000,
                    },
                }
                await websocket.send(json.dumps(done_msg))
                logger.info(
                    f"Done: {chunk_count} chunks, "
                    f"TTFC={done_msg['metrics']['ttfc_ms']}ms, "
                    f"RTF={done_msg['metrics']['rtf']}"
                )
            except asyncio.CancelledError:
                logger.info("Synthesis cancelled/interrupted")
                if self._pipeline:
                    self._pipeline.reset()
                try:
                    await websocket.send(json.dumps({"interrupted": True}))
                except Exception:
                    pass
                raise
            except Exception as e:
                logger.error(f"Error in synthesis: {e}", exc_info=True)
                try:
                    await websocket.send(json.dumps({"error": str(e)}))
                except Exception:
                    pass

        try:
            async for message in websocket:
                if isinstance(message, str):
                    request = json.loads(message)
                    
                    if request.get("cancel") or request.get("interrupt"):
                        logger.info("Received interrupt/cancel signal from client")
                        if active_task and not active_task.done():
                            active_task.cancel()
                            try:
                                await active_task
                            except asyncio.CancelledError:
                                pass
                            active_task = None
                        continue

                    text = request.get("text", "")
                    voice = request.get("voice")

                    if not text:
                        await websocket.send(json.dumps({"error": "No text"}))
                        continue

                    # Cancel any active running synthesis immediately (implicit barge-in)
                    if active_task and not active_task.done():
                        logger.info("New text request received while streaming. Cancelling current stream.")
                        active_task.cancel()
                        try:
                            await active_task
                        except asyncio.CancelledError:
                            pass

                    # Start new synthesis task
                    active_task = asyncio.create_task(run_synthesis(text, voice))

        except websockets.ConnectionClosed:
            logger.info("Client disconnected")
            if active_task and not active_task.done():
                active_task.cancel()
        except Exception as e:
            logger.error(f"Server Connection Error: {e}", exc_info=True)
            if active_task and not active_task.done():
                active_task.cancel()

    async def serve(self):
        """Start the WebSocket server."""
        logger.info(f"Starting TTS server on ws://{self.host}:{self.port}")
        logger.info(f"  TTS endpoint: ws://{self.host}:{self.port}/tts")
        logger.info(f"  Health check: ws://{self.host}:{self.port}/health")

        # Eagerly initialize pipeline during server boot to warm up weights
        try:
            self._ensure_pipeline()
        except Exception as e:
            logger.warning(f"Could not eagerly initialize pipeline during boot: {e}")

        stop = asyncio.Future()

        def handle_signal():
            stop.set_result(None)

        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, handle_signal)
            except NotImplementedError:
                pass

        async with websockets.serve(
            self.handle_connection,
            self.host,
            self.port,
            max_size=10 * 1024 * 1024,  # 10MB max message
        ):
            logger.info("Server ready. Waiting for connections...")
            await stop


def main():
    """Entry point for `python -m tts_server.server`."""
    host = os.getenv("TTS_SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("TTS_SERVER_PORT", "8765"))
    model = os.getenv("QWEN3_TTS_MODEL_ID", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning(
            "No CUDA GPU detected. The megakernel requires an RTX 5090. "
            "Running in CPU fallback mode (PyTorch only)."
        )

    server = TTSServer(
        host=host, port=port, model_name=model, device=device
    )
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
