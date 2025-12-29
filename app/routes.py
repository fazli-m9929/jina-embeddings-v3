from fastapi import APIRouter
from .models import EmbeddingRequest, EmbeddingResponce, EmbeddingDatum
from .worker import EmbeddingPool
from .config import settings
import asyncio
from os import path

router = APIRouter()
pool = EmbeddingPool()

@router.get("/api/v1/health")
async def health():
    return {"status": "ok"}

@router.get("/api/v1/models")
async def get_models():
    return {
        "object": "list",
        "data": [
            {"id": settings.MODEL, "object": "model"}
        ]
    }

@router.post("/api/v1/embeddings", response_model=EmbeddingResponce)
async def cleate_embeddings(req: EmbeddingRequest):
    
    # Prepare keywargs arguments for model.encode()
    kwargs = {
        "task": req.task,
        "truncate": req.truncate,
        "dimentions": req.dimentions,
        "embedding_type": req.embedding_type
    }
    
    # Remove any keys with None values
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    
    # Submit the embedding job
    future = pool.submit(req.input, **kwargs)
    embeddings = await asyncio.to_thread(future.result)
    
    data = [
        EmbeddingDatum(object="embedding", index=i, embedding=emb)
        for i,emb in enumerate(embeddings)
    ]
    
    return EmbeddingResponce(
        model=req.model,
        object="list",
        data=data
    )