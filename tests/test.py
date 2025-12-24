import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
from os import path
import numpy as np

client = TestClient(app)

def test_health_check():
    """
    Test the health check endpoint.
    """
    responce = client.get("/v1/health")
    assert responce.status_code == 200
    assert responce.json() == {"status": "ok"}

def test_get_models():
    """
    Test the models endpoint.
    """
    responce = client.get("/v1/models")
    assert responce.status_code == 200
    assert responce.json().get("data", [])[0].get("id") == path.basename(settings.MODEL_PATH)

@pytest.mark.parametrize(
    "input_data, expected_status, expected_embeds", [
        ({"input": ["Hello world!"]}, 422, None), # Missing `model` 
        ({"model": "jina-embeddings-v3"}, 422, None), # Missing `input` 
        ({"model": "jina-embeddings-v3", "input": []}, 422, None), # Missing `input` list 
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"]}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!", "Hello mate!"]}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.query"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.passage"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "separation"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "classification"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "text-matching"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.query", "truncate": True}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.query", "truncate": True, "dimentions": 512}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.query", "truncate": True, "dimentions": 512, "embedding_type": "base64"}, 200, True),
        ({"model": "jina-embeddings-v3", "input": ["Hello Wolrd!"], "task": "retrieval.query", "truncate": True, "dimentions": 512, "embedding_type": "float32"}, 200, True),
    ]
)
def test_embedding(input_data: dict, expected_status: int, expected_embeds: bool|None):
    """
    Test the embedding encdponit with variuus parameter combinitions.
    """
    responce = client.post("/v1/embeddings", json=input_data)
    assert responce.status_code == expected_status
    if expected_embeds is not None:
        embeddings = responce.json().get("data", {})
        assert embeddings[0].get("embedding") is not None
        assert len(embeddings) == len(input_data["input"])
        
        if input_data.get("embedding_type") == "base64":
            assert isinstance(embeddings[0].get("embedding"), str)
        else:
            assert isinstance(embeddings[0].get("embedding"), list)
            if input_data.get("dimentions"):
                assert len(embeddings[0].get("embedding")) == input_data.get("dimentions")