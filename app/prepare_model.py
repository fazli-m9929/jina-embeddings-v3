"""Populate the Hugging Face cache, then verify it in a fresh offline process."""

import argparse
import os
import subprocess
import sys

from .config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true", help="Populate cache without verification")
    mode.add_argument("--verify-only", action="store_true", help="Use cached files only")
    args = parser.parse_args()
    if args.verify_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if not args.verify_only:
        from transformers import AutoModel, AutoTokenizer

        AutoTokenizer.from_pretrained(settings.MODEL, trust_remote_code=True)
        AutoModel.from_pretrained(
            settings.MODEL, trust_remote_code=True, use_safetensors=True
        )
        if args.download_only:
            return
        subprocess.run(
            [sys.executable, "-m", "app.prepare_model", "--verify-only"], check=True
        )
        return

    import numpy as np

    from .model_loader import count_tokens, load_cached_model

    model = load_cached_model()
    texts = ["Local embedding test"]
    if count_tokens(model, texts) <= 0:
        raise RuntimeError("Empty token count for nonempty input")
    for task in ("retrieval.query", "retrieval.passage"):
        vectors = model.encode(sentences=texts, task=task, truncate_dim=512)
        if np.shape(vectors) != (1, 512) or not np.isfinite(vectors).all():
            raise RuntimeError(f"Invalid embedding for {task}")
        print(f"{settings.MODEL} offline check passed for {task}")


if __name__ == "__main__":
    main()
