"""Download Qwen3-TTS model weights from HuggingFace."""

import argparse
import os
import sys
import time


def download_model(model_id: str, cache_dir: str, max_retries: int = 3):
    """Download model with retry logic for network failures."""
    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id} → {cache_dir}")

    for attempt in range(1, max_retries + 1):
        try:
            snapshot_download(
                repo_id=model_id,
                local_dir=os.path.join(cache_dir, model_id.replace("/", "--")),
                local_dir_use_symlinks=False,
            )
            print("Done.")
            return
        except KeyboardInterrupt:
            print("\nDownload cancelled by user.")
            sys.exit(1)
        except Exception as e:
            if attempt < max_retries:
                wait = 2 ** attempt
                print(f"  ⚠️  Attempt {attempt}/{max_retries} failed: {e}")
                print(f"     Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  ❌ All {max_retries} attempts failed: {e}")
                print("     Check your network connection and HuggingFace access.")
                sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    parser.add_argument("--cache-dir", default=os.getenv("MODEL_CACHE_DIR", "./models"))
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    download_model(args.model, args.cache_dir, args.retries)
