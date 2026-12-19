from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic.json_schema import SkipJsonSchema

from .config import settings

Dimensions = Literal[32, 64, 128, 256, 512, 768, 1024]
Text = Annotated[str, Field(min_length=1)]


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "model": settings.MODEL,
            "input": "سلام",
            "dimensions": 512,
            "encoding_format": "float",
        }},
    )
    model: Text
    input: Text | list[Text] = Field(min_length=1)
    dimensions: Dimensions | None = None
    encoding_format: Literal["float", "base64"] | None = None
    user: str | None = None

    task: Literal[
        "retrieval.query", "retrieval.passage", "separation",
        "classification", "text-matching",
    ] | None = None
    truncate: bool | None = None

    # Accept historical wire names without advertising duplicate Swagger fields.
    dimentions: SkipJsonSchema[Dimensions | None] = None
    embedding_type: SkipJsonSchema[Literal["float32", "base64"] | None] = None

    @model_validator(mode="after")
    def normalize_legacy_fields(self):
        if self.dimentions is not None:
            if self.dimensions not in (None, self.dimentions):
                raise ValueError("Conflicting dimensions and dimentions")
            self.dimensions = self.dimentions
        if self.embedding_type:
            encoding = "float" if self.embedding_type == "float32" else "base64"
            if self.encoding_format not in (None, encoding):
                raise ValueError("Conflicting encoding_format and embedding_type")
            self.encoding_format = encoding
        return self


class EmbeddingDatum(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float] | str


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    model: str
    object: Literal["list"] = "list"
    data: list[EmbeddingDatum]
    usage: Usage
