# Embedding API Microservice

This microservice provides a REST API for generating embeddings using the `jina-embeddings-v3` model (or other Hugging Face models). It is designed to be **OpenAI API compatible**, allowing easy integration into existing pipelines.

---

## Features

* Exposes `/v1/embeddings` endpoint similar to OpenAI.
* Supports optional parameters like `task`, `truncate`, `dimensions`, and `embedding_type` (default: float array, base64 supported).
* Implements a queue + worker system for safe, batched model inference.
* Health check endpoint (`/v1/health`).
* Model discovery endpoint (`/v1/models`).
* Dockerized with healthcheck support.

---

## Endpoints

### Health Check

```http
GET /v1/health
```

**Response:**

```json
{"status": "ok"}
```

### Models

```http
GET /v1/models
```

**Response:**

```json

{
    "object": "list",
    "data": [
        {"id": ["jina-embeddings-v3"], "object": "model"}
    ]
}
```

### Embeddings

```http
POST /v1/embeddings
```

**Request:**

```json
{
  "model": "jina-embeddings-v3",
  "input": ["Hello, world!"],
  "task": "retrieval.query",    // optional
  "truncate": true,             // optional
  "dimensions": 1024,           // optional
  "embedding_type": "base64"    // optional
}
```

**Response:**

```json
{
  "model": "jina-embeddings-v3",
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0167, 0.1064, 0.0391, ...] // or base64 encoded string
    }
  ]
}
```

---

## Project Structure

```
jina_embeddings/
├── app/
│   ├── __init__.py
│   ├── main.py                             # FastAPI app entry
│   ├── worker.py                           # Embedding worker w/ queue
│   ├── routes.py                           # Router endpoints
│   ├── models.py                           # Pydantic request/response schemas
│   └── config.py                           # App settings
├── models/
│   ├── jina-embeddings-v3                  # jina-embeddings-v3 models (modified for local use)
│   └── xlm-roberta-flash-implementation
├── tests/
│   └── test_api.py                         # Pytest tests for endpoints
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
├── .env.example
└── README.md
```

---

## Environment Variables

Loaded via `.env` or `docker-compose.yml`:

```dotenv
REQUIRE_AUTH=False
AUTH_TOKEN=dummy
MAX_QUEUE_SIZE=32
THREAD_NUM=2
MODEL_PATH=./models/jina-embeddings-v3
XLM_PATH=./models/xlm-roberta-flash-implementation
```

---

## Build and Run (Docker Compose)


```bash

# Build the image with a custom tag
docker compose build

# Start the service
docker compose up -d
```

You can test it by sending a POST request to `http://localhost:port/query`.


### Test with Curl

```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "jina-embeddings-v3", "input": ["Hello, world!"]}'
```

### Health Check

The container waits 30s before health checks begin:

```yaml
healthcheck:
  test: ["CMD-SHELL", "curl -f http://localhost:8000/v1/health || exit 1"]
  interval: 10s
  timeout: 5s
  retries: 3
  start_period: 30s
```

Check status:

```bash
docker ps
```

---

## Testing

Run all tests using pytest:

```bash
PYTHONPATH=$(pwd) pytest -v
```

---

## License

MIT. Do what you want, but don't ship garbage to production.