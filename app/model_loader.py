"""Load the cached snapshot by directory so nested tokenizers stay offline."""

from pathlib import Path

from .config import settings


def load_cached_model():
    from transformers import AutoModel
    from transformers.utils.hub import cached_file

    # Transformers 4.57.3 can query Hub metadata for a repo ID even with
    # local_files_only=True. Keep the snapshot path, not the symlink target.
    config = cached_file(settings.MODEL, "config.json", local_files_only=True)
    return AutoModel.from_pretrained(
        str(Path(config).parent),
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
