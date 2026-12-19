import sys
from unittest.mock import Mock

from app.config import settings
from app.model_loader import load_cached_model


def test_offline_loader_uses_snapshot_directory(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.write_text("{}")
    config = snapshot / "config.json"
    config.symlink_to(blob)

    hub = Mock()
    hub.cached_file.return_value = str(config)
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", hub)

    load_cached_model()

    hub.cached_file.assert_called_once_with(settings.MODEL, "config.json", local_files_only=True)
    transformers.AutoModel.from_pretrained.assert_called_once_with(
        str(snapshot), local_files_only=True, trust_remote_code=True, use_safetensors=True
    )
