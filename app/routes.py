import asyncio
from pathlib import Path
from threading import Lock

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from .config import settings
from .models import EmbeddingRequest, EmbeddingResponse, EmbeddingDatum, Usage
from .worker import EmbeddingPool

router = APIRouter()
_pool = None
_pool_lock = Lock()


def submit_local(texts, req):
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = EmbeddingPool()
        return _pool.submit(
            texts, task=req.task, truncate=req.truncate,
            dimensions=req.dimensions, encoding_format=req.encoding_format,
        )


def error(message, status=400, param=None):
    return JSONResponse(status_code=status, content={"error": {
        "message": message, "param": param, "code": None,
        "type": "invalid_request_error",
    }})


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/models")
async def get_models():
    return {
        "object": "list",
        "data": [
            {"id": settings.MODEL, "object": "model", "created": 0, "owned_by": "local"}
        ],
    }


@router.post(
    "/embeddings",
    response_model=EmbeddingResponse,
    responses={
        400: {"description": "Invalid embedding request"},
        404: {"description": "Unknown local model"},
        "4XX": {"description": "Client error"},
    },
)
async def create_embeddings(req: EmbeddingRequest):
    if req.model not in {settings.MODEL, Path(settings.MODEL).name}:
        return error("Unknown local embedding model", 404, "model")

    texts = [req.input] if isinstance(req.input, str) else req.input
    future = await asyncio.to_thread(submit_local, texts, req)
    embeddings, count = await asyncio.shield(asyncio.wrap_future(future))
    return EmbeddingResponse(
        model=req.model,
        data=[EmbeddingDatum(index=i, embedding=row) for i, row in enumerate(embeddings)],
        usage=Usage(prompt_tokens=count, total_tokens=count),
    )
