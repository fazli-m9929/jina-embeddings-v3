"""Populate the Hugging Face cache, then verify it in a fresh offline process."""

import argparse
import os
import subprocess
import sys

from .config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Use cached files only")
    args = parser.parse_args()
    if args.verify_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoModel, AutoTokenizer

    options = dict(trust_remote_code=True, local_files_only=args.verify_only)
    AutoTokenizer.from_pretrained(settings.MODEL, **options)
    model = AutoModel.from_pretrained(settings.MODEL, use_safetensors=True, **options)
    if not args.verify_only:
        del model
        subprocess.run(
            [sys.executable, "-m", "app.prepare_model", "--verify-only"], check=True
        )
        return

    import numpy as np

    model.eval()
    for task in ("retrieval.query", "retrieval.passage"):
        vectors = model.encode(sentences=["Local embedding test"], task=task, truncate_dim=512)
        if np.shape(vectors) != (1, 512) or not np.isfinite(vectors).all():
            raise RuntimeError(f"Invalid embedding for {task}")
        print(f"{settings.MODEL} offline check passed for {task}")


if __name__ == "__main__":
    main()
