from pydantic import BaseModel, ConfigDict, field_validator
from typing import List, Optional, Literal

# OpenAI/Jina compatable request
EmbeddingTask = Optional[
    Literal[
        "retrieval.query",
        "retrieval.passage",
        "separation",
        "classification",
        "text-matching",
    ]
]

EmbeddingType = Optional[
    Literal[
        "float32",
        "base64",
    ]
]

DimentionsType = Optional[
    Literal[32, 64, 128, 256, 512, 768, 1024]
]

class EmbeddingRequest(BaseModel):
    """
    Mirrors docstring for EmbeddingRequests.
    """
    model: str
    input: List[str]
    task: EmbeddingTask = None
    truncate: Optional[bool] = None
    dimentions: DimentionsType = None
    embedding_type: EmbeddingType = None
    
    model_config = ConfigDict(
        json_schema_extra = {
            "example": {
                "model": "jina-embeddings-v3",
                "input": ["What is the weather in Berlin today?"]
            }
        }
    )
    
    @field_validator("input")
    @classmethod
    def non_empty_inputs(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("input must be a non empty list of strings")
        return v
    
    @field_validator("model")
    @classmethod
    def non_none_model(cls, v: str) -> str:
        if not v:
            raise ValueError("model must be a a valid string like jina-embeddings-v3")
        return v

class EmbeddingDatum(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: List[float] | str

class EmbeddingResponce(BaseModel):
    model: str
    object: Literal["list"] = "list"
    data: List[EmbeddingDatum]