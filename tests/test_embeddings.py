import base64
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from app.config import settings
from app.main import app
from app.worker import EmbeddingWorker
from app import routes

client = TestClient(app)
local = "jina-embeddings-v3"


@pytest.fixture(autouse=True)
def model(monkeypatch):
    monkeypatch.setattr(settings, "MODEL", "jinaai/" + local)
    monkeypatch.setattr(settings, "THREAD_NUM", 1)
    monkeypatch.setattr(routes, "_pool", None)
    fake = Mock(spec_set=["encode", "roberta"])
    fake.encode.side_effect = lambda sentences, **kw: np.ones((len(sentences), kw.get("truncate_dim", 2)))
    fake.roberta.tokenizer.init_kwargs = {"model_max_length": 8192}
    fake.roberta.tokenizer.side_effect = lambda texts, **kw: {"input_ids": [[1, 2] for _ in texts]}
    monkeypatch.setattr(EmbeddingWorker, "__init__", lambda self, i: setattr(self, "model", fake))
    def submit(worker, texts, **kwargs):
        from concurrent.futures import Future
        future = Future()
        future.set_result(worker._compute_embeddings(texts, **kwargs))
        return future
    monkeypatch.setattr(EmbeddingWorker, "submit", submit)
    return fake


@pytest.mark.parametrize("task", [
    "retrieval.query", "retrieval.passage", "classification", "separation", "text-matching",
])
def test_sdk(model, task):
    sdk = OpenAI(base_url="http://testserver/v1", api_key="local", http_client=client)
    result = sdk.embeddings.create(model=local, input="hello", dimensions=32,
                                   extra_body={"task": task, "truncate": False})
    assert result.data[0].embedding == [1.] * 32
    assert result.usage.total_tokens == 2
    model.encode.assert_called_once_with(sentences=["hello"], task=task,
                                         truncate_dim=32, truncation=False)


def test_legacy():
    assert client.get("/v1/health").json() == {"status": "ok"}
    assert [m["id"] for m in client.get("/api/v1/models").json()["data"]] == [settings.MODEL]
    for kind in ["base64", "float32"]:
        response = client.post("/api/v1/embeddings", json={
            "model": settings.MODEL, "input": ["a", "b"], "dimentions": 64, "embedding_type": kind,
        })
        assert response.json()["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
        rows = response.json()["data"]
        assert [r["index"] for r in rows] == [0, 1]
        vector = rows[0]["embedding"]
        assert len(base64.b64decode(vector) if kind == "base64" else vector) == (256 if kind == "base64" else 64)




@pytest.mark.parametrize("fields,status", [
    ({"input": []}, 400), ({"input": [1]}, 400), ({"model": "unknown"}, 404),
    ({"dimensions": 32, "dimentions": 64}, 400), ({"dimensions": 1025}, 400),
])
def test_invalid(fields, status):
    body = {"model": local, "input": "text", **fields}
    assert client.post("/v1/embeddings", json=body).status_code == status


def test_validation_errors():
    body = {"input": "hello"}
    assert client.post("/api/v1/embeddings", json=body).status_code == 400
    assert client.post("/v1/embeddings", json=body).json()["error"]["param"] == "model"


def test_nonlocal_model_rejected(model):
    response = client.post("/v1/embeddings", json={
        "model": "text-embedding-3-small", "input": "hello",
    })
    assert response.status_code == 404
    model.encode.assert_not_called()


@pytest.mark.parametrize("prefix", ["/v1", "/api/v1"])
def test_openai_schema_and_dimensions(prefix, model):
    schema = app.openapi()["components"]["schemas"]["EmbeddingRequest"]
    assert {"dimentions", "embedding_type"}.isdisjoint(schema["properties"])
    path = prefix + "/embeddings"
    for key in ("dimensions", "dimentions"):
        response = client.post(path, json={"model": local, "input": "سلام", key: 1})
        assert response.status_code == 400
        assert response.json()["error"]["param"] == key
    model.encode.assert_not_called()
    example = schema["example"]
    response = client.post(path, json=example)
    assert response.status_code == 200
    assert len(response.json()["data"][0]["embedding"]) == example["dimensions"]
