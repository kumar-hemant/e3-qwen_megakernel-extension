"""Benchmark suite for the Qwen3-TTS megakernel pipeline.

Measures:
  - Raw megakernel decode throughput (tok/s)
  - Time to First Chunk (TTFC)
  - Real-Time Factor (RTF)
  - End-to-end WebSocket latency
"""

import asyncio
import json
import time
import sys
import os
import numpy as np


async def benchmark_websocket_tts(
    server_url: str = "ws://localhost:8765/tts",
    text: str = "Hello, this is a benchmark of the Qwen3 TTS megakernel pipeline.",
    runs: int = 5,
    warmup: int = 2,
):
    """Benchmark TTS server over WebSocket."""
    import websockets

    print(f"Benchmarking TTS server at {server_url}")
    print(f"  Text: '{text[:60]}...'")
    print(f"  Warmup: {warmup}, Runs: {runs}")
    print()

    results = []

    for i in range(warmup + runs):
        is_warmup = i < warmup
        label = f"[warmup {i+1}]" if is_warmup else f"[run {i-warmup+1}]"

        start = time.perf_counter()
        ttfc = None
        chunks = 0
        total_audio_bytes = 0
        metrics_data = {}

        async with websockets.connect(server_url) as ws:
            await ws.send(json.dumps({"text": text}))

            async for msg in ws:
                if isinstance(msg, bytes):
                    chunks += 1
                    total_audio_bytes += len(msg)
                    if ttfc is None:
                        ttfc = (time.perf_counter() - start) * 1000
                else:
                    data = json.loads(msg)
                    if data.get("done"):
                        metrics_data = data.get("metrics", {})
                        break

        elapsed = time.perf_counter() - start

        if not is_warmup:
            results.append({
                "ttfc_ms": ttfc or 0,
                "total_ms": elapsed * 1000,
                "chunks": chunks,
                "audio_bytes": total_audio_bytes,
                "server_rtf": metrics_data.get("rtf", 0),
                "server_ttfc": metrics_data.get("ttfc_ms", 0),
                "tok_s": metrics_data.get("talker_tok_s", 0),
            })

        print(f"  {label} TTFC={ttfc:.1f}ms, total={elapsed*1000:.0f}ms, "
              f"chunks={chunks}, RTF={metrics_data.get('rtf', '?')}")

    # Summary
    if results:
        print()
        print("=" * 60)
        print(f"{'Metric':<25} {'Mean':>10} {'Min':>10} {'Max':>10}")
        print("-" * 60)
        for key in ["ttfc_ms", "total_ms", "server_rtf", "tok_s"]:
            vals = [r[key] for r in results]
            fmt = ".1f" if key != "server_rtf" else ".4f"
            print(f"  {key:<23} {np.mean(vals):>10{fmt}} "
                  f"{np.min(vals):>10{fmt}} {np.max(vals):>10{fmt}}")
        print("=" * 60)

        # Pass/Fail
        mean_ttfc = np.mean([r["ttfc_ms"] for r in results])
        mean_rtf = np.mean([r["server_rtf"] for r in results])
        print()
        print(f"TTFC Target: <60ms  → {'✅ PASS' if mean_ttfc < 60 else '❌ FAIL'} ({mean_ttfc:.1f}ms)")
        print(f"RTF Target:  <0.15  → {'✅ PASS' if mean_rtf < 0.15 else '❌ FAIL'} ({mean_rtf:.4f})")


def benchmark_megakernel_raw():
    """Benchmark raw megakernel decode speed (requires CUDA)."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("CUDA not available. Skipping raw kernel benchmark.")
            return
    except ImportError:
        print("PyTorch not installed. Skipping raw kernel benchmark.")
        return

    from megakernel.qwen_tts_megakernel.engine import MegakernelDecodeEngine

    print("Raw megakernel decode benchmark")
    print("-" * 40)

    engine = MegakernelDecodeEngine(verbose=True)
    engine.initialize()

    # Dummy input
    input_ids = list(range(10))
    tokens = 200
    warmup = 3
    runs = 5

    for i in range(warmup):
        engine.decode_sync(input_ids, max_tokens=tokens)

    torch.cuda.synchronize()
    times = []
    for i in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        output_ids, metrics = engine.decode_sync(input_ids, max_tokens=tokens)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        print(f"  Run {i+1}: {metrics.tokens_per_second:.0f} tok/s, "
              f"{metrics.per_step_times_ms[0]:.2f} ms/step (first)")

    avg = sum(times) / len(times)
    tok_s = tokens / avg
    print(f"\nAvg: {tok_s:.0f} tok/s ({avg*1000/tokens:.2f} ms/step)")


if __name__ == "__main__":
    print("=" * 60)
    print("Qwen3-TTS Megakernel Benchmark Suite")
    print("=" * 60)
    print()

    # Raw kernel benchmark (needs GPU)
    benchmark_megakernel_raw()
    print()

    # WebSocket TTS benchmark
    server_url = os.getenv("TTS_SERVER_URL", "ws://localhost:8765/tts")
    try:
        asyncio.run(benchmark_websocket_tts(server_url=server_url))
    except Exception as e:
        print(f"\n❌ WebSocket benchmark failed: {e}")
        print("Make sure the TTS server is running: python -m tts_server.server")
        sys.exit(1)
