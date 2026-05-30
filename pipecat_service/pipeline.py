"""Full Pipecat voice agent pipeline with Qwen3-TTS megakernel backend.

Pipeline: Audio In → STT (Deepgram) → LLM (OpenAI) → TTS (Megakernel) → Audio Out

Usage:
    python -m pipecat_service.pipeline

Requires:
    - TTS server running: python -m tts_server.server
    - API keys in .env: DEEPGRAM_API_KEY, OPENAI_API_KEY
"""

import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def run_pipeline():
    """Set up and run the full voice agent pipeline."""
    try:
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.transports.services.helpers.daily_rest import DailyRESTHelper
        from pipecat.frames.frames import LLMMessagesFrame
    except ImportError:
        logger.error(
            "pipecat-ai not installed. Install with:\n"
            "  pip install 'pipecat-ai[deepgram,openai,silero]'"
        )
        sys.exit(1)

    # ── Services ──
    tts_server_url = os.getenv("TTS_SERVER_URL", "ws://localhost:8765/tts")

    # STT: Deepgram
    deepgram_key = os.getenv("DEEPGRAM_API_KEY")
    if deepgram_key:
        from pipecat.services.deepgram.stt import DeepgramSTTService
        stt = DeepgramSTTService(api_key=deepgram_key)
    else:
        logger.warning("No DEEPGRAM_API_KEY — STT disabled. Using mock input.")
        stt = None

    # LLM: OpenAI
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        from pipecat.services.openai.llm import OpenAILLMService
        llm = OpenAILLMService(
            api_key=openai_key,
            model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
        )
    else:
        logger.warning("No OPENAI_API_KEY — LLM disabled. Using echo mode.")
        llm = None

    # TTS: Megakernel backend
    from pipecat_service.qwen3_tts_service import create_pipecat_tts_processor
    tts = create_pipecat_tts_processor(
        server_url=tts_server_url,
        sample_rate=24000,
    )

    # ── Transport ──
    # Use SmallWebRTC for local dev (no Daily API key needed)
    try:
        from pipecat.transports.network.small_webrtc import (
            SmallWebRTCTransport,
            SmallWebRTCParams,
        )
        transport = SmallWebRTCTransport(
            params=SmallWebRTCParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_out_sample_rate=24000,
            ),
            host=os.getenv("PIPECAT_HOST", "0.0.0.0"),
            port=int(os.getenv("PIPECAT_PORT", "7860")),
        )
    except ImportError:
        from pipecat.transports.base_transport import BaseTransport
        logger.error("SmallWebRTCTransport not available.")
        sys.exit(1)

    # ── Context ──
    try:
        from pipecat.services.llm_context import (
            LLMContext,
            LLMContextAggregatorPair,
            LLMUserAggregatorParams,
        )
        from pipecat.vad.silero import SileroVADAnalyzer

        context = LLMContext()
        context.add_message("system", (
            "You are a helpful voice assistant. Keep responses concise "
            "and conversational. You are powered by Qwen3-TTS with an "
            "RTX 5090 megakernel for ultra-fast speech synthesis."
        ))
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer(),
            ),
        )
    except ImportError:
        logger.warning("Context aggregation not available — simplified pipeline")
        user_aggregator = None
        assistant_aggregator = None

    # ── Build Pipeline ──
    processors = [transport.input()]
    if stt:
        processors.append(stt)
    if user_aggregator:
        processors.append(user_aggregator)
    if llm:
        processors.append(llm)
    processors.append(tts)
    processors.append(transport.output())
    if assistant_aggregator:
        processors.append(assistant_aggregator)

    pipeline = Pipeline(processors)

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    # ── Event Handlers ──
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport_ref, client):
        logger.info("Client connected")
        if context:
            context.add_message(
                "developer",
                "A user just connected. Say hello and introduce yourself briefly."
            )
            from pipecat.frames.frames import LLMRunFrame
            await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport_ref, client):
        logger.info("Client disconnected")
        await task.cancel()

    # ── Run ──
    runner = PipelineRunner(handle_sigint=True)
    logger.info("=" * 50)
    logger.info("Qwen3-TTS Voice Agent")
    logger.info(f"  TTS Server: {tts_server_url}")
    logger.info(f"  WebRTC: http://localhost:{os.getenv('PIPECAT_PORT', '7860')}/client")
    logger.info("=" * 50)
    await runner.run(task)


def main():
    asyncio.run(run_pipeline())


if __name__ == "__main__":
    main()
