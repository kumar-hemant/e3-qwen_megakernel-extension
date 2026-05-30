"""Custom Pipecat TTS Service backed by Qwen3-TTS + RTX 5090 megakernel.

Connects to the WebSocket TTS server and streams audio frames
into the Pipecat pipeline as AudioRawFrame objects.
"""

import asyncio
import json
import logging
from typing import AsyncGenerator, Optional

logger = logging.getLogger(__name__)


class Qwen3MegakernelTTSService:
    """WebSocket TTS client backed by Qwen3-TTS + RTX 5090 megakernel.

    This is a standalone WebSocket client class — NOT a direct Pipecat
    TTSService subclass. The Pipecat integration happens through
    ``create_pipecat_tts_processor()`` which wraps this client in a
    proper ``FrameProcessor`` that handles TextFrame → AudioRawFrame
    conversion, TTSStartedFrame/TTSStoppedFrame lifecycle events,
    and barge-in/interrupt cancellation.

    This decoupled design is intentional:
      - The TTS server runs the heavy CUDA inference in a separate process
      - The Pipecat pipeline consumes audio over WebSocket
      - No Pipecat dependency is required in the inference server

    Usage in a Pipecat pipeline:
        tts = create_pipecat_tts_processor(server_url="ws://localhost:8765/tts")
        pipeline = Pipeline([
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ])
    """

    def __init__(
        self,
        server_url: str = "ws://localhost:8765/tts",
        voice: Optional[str] = None,
        sample_rate: int = 24000,
    ):
        self.server_url = server_url
        self.voice = voice
        self.sample_rate = sample_rate
        self._ws = None

    async def interrupt(self):
        """Send an explicit cancellation/interrupt message to the WebSocket server."""
        if self._ws:
            try:
                import json
                await self._ws.send(json.dumps({"cancel": True}))
                logger.info("Sent cancel/interrupt command to TTS server")
            except Exception as e:
                logger.debug(f"Could not send interrupt over ws: {e}")

    async def run_tts(self, text: str) -> AsyncGenerator:
        """Stream TTS audio chunks from the megakernel server.

        This method is called by Pipecat's TTS service base class
        when a TextFrame is received.

        Yields AudioRawFrame-compatible data (bytes + metadata).
        """
        import websockets

        try:
            async with websockets.connect(
                self.server_url,
                max_size=10 * 1024 * 1024,
                close_timeout=5,
            ) as ws:
                self._ws = ws
                # Send synthesis request
                request = {"text": text}
                if self.voice:
                    request["voice"] = self.voice
                await ws.send(json.dumps(request))

                # Stream audio chunks
                async for message in ws:
                    if isinstance(message, bytes):
                        # PCM audio chunk — yield as AudioRawFrame data
                        yield {
                            "audio": message,
                            "sample_rate": self.sample_rate,
                            "num_channels": 1,
                        }
                    else:
                        # JSON message — check for completion
                        data = json.loads(message)
                        if data.get("done"):
                            metrics = data.get("metrics", {})
                            logger.info(
                                f"TTS complete: TTFC={metrics.get('ttfc_ms', '?')}ms, "
                                f"RTF={metrics.get('rtf', '?')}, "
                                f"tok/s={metrics.get('talker_tok_s', '?')}"
                            )
                            break
                        if data.get("error"):
                            logger.error(f"TTS error: {data['error']}")
                            break
                        if data.get("interrupted") or data.get("cancelled"):
                            logger.info("WebSocket synthesis server confirmed interrupt.")
                            break

        except asyncio.CancelledError:
            logger.info("Local run_tts task cancelled. Triggering remote cancel.")
            await self.interrupt()
            raise
        except Exception as e:
            logger.error(f"TTS connection error: {e}")
        finally:
            self._ws = None


def create_pipecat_tts_processor(
    server_url: str = "ws://localhost:8765/tts",
    voice: Optional[str] = None,
    sample_rate: int = 24000,
):
    """Create a Pipecat FrameProcessor that wraps the TTS service.

    This function creates a custom FrameProcessor compatible with
    the Pipecat pipeline. It intercepts TextFrames, sends them to
    the TTS server, and pushes AudioRawFrames downstream.

    Returns:
        A FrameProcessor instance ready for use in a Pipecat Pipeline.
    """
    try:
        from pipecat.frames.frames import (
            AudioRawFrame,
            Frame,
            TextFrame,
            TTSStartedFrame,
            TTSStoppedFrame,
        )
        from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    except ImportError:
        logger.error(
            "pipecat-ai not installed. Install with: "
            "pip install 'pipecat-ai[silero]'"
        )
        raise

    tts_service = Qwen3MegakernelTTSService(
        server_url=server_url, voice=voice, sample_rate=sample_rate
    )

    class MegakernelTTSProcessor(FrameProcessor):
        """Pipecat FrameProcessor wrapping the megakernel TTS."""

        def __init__(self):
            super().__init__()
            self._current_sentence = ""
            self._active_tts_task = None

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            # Intercept cancellation/interruption frames
            class_name = frame.__class__.__name__
            if class_name in ("CancelFrame", "InterruptionFrame", "StopFrame"):
                logger.info(f"Interception of barge-in/cancel frame: {class_name}")
                if self._active_tts_task and not self._active_tts_task.done():
                    self._active_tts_task.cancel()
                await tts_service.interrupt()
                await self.push_frame(frame, direction)
                return

            await super().process_frame(frame, direction)

            if isinstance(frame, TextFrame):
                text = frame.text
                if not text or not text.strip():
                    await self.push_frame(frame, direction)
                    return

                # Cancel any ongoing active generation just in case
                if self._active_tts_task and not self._active_tts_task.done():
                    self._active_tts_task.cancel()

                # Signal TTS start
                await self.push_frame(TTSStartedFrame(), FrameDirection.DOWNSTREAM)

                async def generate_and_push():
                    try:
                        # Stream audio from TTS server
                        async for chunk_data in tts_service.run_tts(text):
                            audio_frame = AudioRawFrame(
                                audio=chunk_data["audio"],
                                sample_rate=chunk_data["sample_rate"],
                                num_channels=chunk_data["num_channels"],
                            )
                            await self.push_frame(audio_frame, FrameDirection.DOWNSTREAM)
                    except asyncio.CancelledError:
                        logger.info("Speech generation task cancelled on frame push side.")
                        raise
                    finally:
                        # Signal TTS stop
                        await self.push_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)

                self._active_tts_task = asyncio.create_task(generate_and_push())
                await self._active_tts_task
            else:
                # Pass all other frames through
                await self.push_frame(frame, direction)

    return MegakernelTTSProcessor()
