"""End-to-end validation for the Qwen3-TTS megakernel pipeline."""

import asyncio
import json
import os
import sys
import time
import numpy as np


async def test_tts_server(server_url: str) -> bool:
    """Test that the TTS server produces valid streaming audio."""
    import websockets

    print("Test 1: TTS Server Streaming")
    print("-" * 40)

    text = "Hello, this is a test of the text to speech system."
    chunks = []
    metrics_data = {}
    chunk_timestamps = []

    # Perform a quick warm-up run to initialize CUDA context and autotuning
    print("  Warming up CUDA context...")
    try:
        async with websockets.connect(server_url, open_timeout=10) as ws:
            await ws.send(json.dumps({"text": "Warmup"}))
            async for msg in ws:
                if not isinstance(msg, bytes):
                    data = json.loads(msg)
                    if data.get("done"):
                        break
    except Exception:
        pass
    print("  Warm-up complete. Allowing server to settle...")
    await asyncio.sleep(1.5)
    print("  Starting timed benchmark...")

    try:
        t0 = time.perf_counter()
        async with websockets.connect(server_url, open_timeout=10) as ws:
            await ws.send(json.dumps({"text": text}))

            async for msg in ws:
                if isinstance(msg, bytes):
                    chunk_timestamps.append(time.perf_counter() - t0)
                    chunks.append(msg)
                else:
                    data = json.loads(msg)
                    if data.get("done"):
                        metrics_data = data.get("metrics", {})
                        break
    except Exception as e:
        print(f"  ❌ Connection failed: {e}")
        return False

    # Validate
    passed = True

    # Check we got audio chunks
    if len(chunks) > 0:
        print(f"  ✅ Received {len(chunks)} audio chunks")
    else:
        print("  ❌ No audio chunks received")
        passed = False

    # Check chunks are non-empty
    total_bytes = sum(len(c) for c in chunks)
    if total_bytes > 0:
        print(f"  ✅ Total audio: {total_bytes} bytes ({total_bytes/48000:.2f}s @ 24kHz/16-bit)")
    else:
        print("  ❌ Empty audio")
        passed = False

    # Check streaming (chunks should arrive progressively)
    if len(chunk_timestamps) > 1:
        gaps = [chunk_timestamps[i+1] - chunk_timestamps[i]
                for i in range(len(chunk_timestamps)-1)]
        max_gap = max(gaps) * 1000
        avg_gap = np.mean(gaps) * 1000
        print(f"  ✅ Streaming verified: avg gap={avg_gap:.1f}ms, max gap={max_gap:.1f}ms")
        if max_gap > 500:
            print(f"  ⚠️  Warning: max gap {max_gap:.0f}ms > 500ms (possible buffering)")
    else:
        print("  ⚠️  Only 1 chunk — cannot verify streaming")

    # Check TTFC
    ttfc = metrics_data.get("ttfc_ms", 0)
    if ttfc > 0 and ttfc < 60:
        print(f"  ✅ TTFC: {ttfc:.1f}ms (target: <60ms)")
    elif ttfc > 0:
        print(f"  ❌ TTFC: {ttfc:.1f}ms (target: <60ms)")
        passed = False

    # Check RTF
    rtf = metrics_data.get("rtf", 0)
    if rtf > 0 and rtf < 0.15:
        print(f"  ✅ RTF: {rtf:.4f} (target: <0.15)")
    elif rtf > 0:
        print(f"  ❌ RTF: {rtf:.4f} (target: <0.15)")
        passed = False

    return passed


async def test_health(server_url: str) -> bool:
    """Test server health endpoint."""
    import websockets

    print("Test 0: Health Check")
    print("-" * 40)
    health_url = server_url.replace("/tts", "/health")
    try:
        async with websockets.connect(health_url, open_timeout=5) as ws:
            msg = await ws.recv()
            data = json.loads(msg)
            if data.get("status") == "ok":
                print("  ✅ Server healthy")
                return True
    except Exception as e:
        print(f"  ❌ Health check failed: {e}")
    return False


async def run_all_tests():
    server_url = os.getenv("TTS_SERVER_URL", "ws://localhost:8765/tts")

    print("=" * 60)
    print("Qwen3-TTS Megakernel — End-to-End Validation")
    print("=" * 60)
    print(f"Server: {server_url}")
    print()

    results = {}
    results["health"] = await test_health(server_url)
    print()
    results["streaming"] = await test_tts_server(server_url)
    print()

    # Summary
    print("=" * 60)
    all_pass = all(results.values())
    for name, passed in results.items():
        print(f"  {'✅' if passed else '❌'} {name}")
    print()
    print(f"Overall: {'✅ ALL TESTS PASSED' if all_pass else '❌ SOME TESTS FAILED'}")
    print("=" * 60)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_all_tests()))
