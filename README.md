# Local Jina embeddings

The service runs Jina v3 locally. Both `/v1` and `/api/v1` support
`GET /health`, `GET /models` and `POST /embeddings`. Workers load the cached
model on the first embedding request. Health checks report process availability.

## Prepare and test the local model

From the repository root, run the following with internet access for the
initial dependency and model downloads. The loader executes model code from
Hugging Face using `trust_remote_code=True`. Use a model source you trust.

```bash
uv sync --frozen
uv run --frozen python -m app.prepare_model
```

This caches the safetensors weights, tokenizer, configuration and custom
Python modules. A fresh process checks query and passage embeddings offline.
Use the same user and Hugging Face cache for setup and inference. To recheck
the cache and run the integration tests with one model copy:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 THREAD_NUM=1
uv run --frozen python -m app.prepare_model --verify-only
uv run --with pytest python -m pytest -q tests/test.py
uv run --frozen python -m uvicorn app.main:app --port 9002
```

Docker builds run the same preparation step inside the image. The container
uses its own cache and starts with Hugging Face offline mode enabled.

## OpenAI Python SDK

Install `openai` in the client environment. The SDK requires a placeholder
key. All embedding requests go to the local Compose service.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9002/v1", api_key="local")

def embed(text, task):
    return client.embeddings.create(
        model="jina-embeddings-v3",
        input=text,
        dimensions=512,
        extra_body={"task": task, "truncate": True},
    ).data[0].embedding

query = embed("Where is Berlin?", "retrieval.query")
passage = embed("Berlin is in Germany.", "retrieval.passage")
```

* Use the configured local model ID or its short name. Other IDs return 404.
* Send a string or a list of strings. OpenAI token IDs are unsupported because
  Jina uses its own tokenizer. The optional `user` field is accepted and ignored.
* Set `encoding_format` to `float` (default) or `base64` and optionally specify
  `dimensions` of 32, 64, 128, 256, 512, 768 or 1024. Responses include token usage and ordered vectors.
* Jina tasks include `retrieval.query`, `retrieval.passage`, `classification`,
  `separation` and `text-matching`. In raw JSON, put `task` and `truncate`
  directly in the request body.
* Existing callers can still use `dimentions` and `embedding_type`
  (`float32` or `base64`).

## Environment Variables

Loaded via `.env` or `docker-compose.yml`:

```dotenv
REQUIRE_AUTH=False
AUTH_TOKEN=dummy
MAX_QUEUE_SIZE=32
THREAD_NUM=2
```

---

## Build and Run (Docker Compose)

```bash

# Build the image with a custom tag
docker compose build

# Start the service
docker compose up -d
```

You can test it by sending a POST request to `http://localhost:9002/api/v1/embeddings`.

### Test with Curl

```bash
curl -X POST http://localhost:9002/api/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "jina-embeddings-v3", "input": ["Hello, world!"]}'
```

### Health Check

The container waits 30s before health checks begin:

```yaml
healthcheck:
  test: ["CMD-SHELL", "curl -f http://localhost:9002/api/v1/health || exit 1"]
  interval: 300s
  timeout: 30s
  retries: 3
  start_period: 30s
```

Check status:

```bash
docker ps
```

---

## Testing

Run SDK and API tests with a simulated encoder using
`uv run --with pytest --with openai python -m pytest tests/test_embeddings.py`.
With the local model cached, run the integration tests using
`uv run --with pytest python -m pytest tests/test.py`.

## License

MIT. Do what you want, but don't ship garbage to production.
