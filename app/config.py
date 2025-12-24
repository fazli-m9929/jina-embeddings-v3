from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from pathlib import Path
import os

class Settings(BaseSettings):
    """
    Load config values from environment variables or `.env` file
    """
    REQUIRE_AUTH: bool = False
    AUTH_TOKEN: str = "dummy"
    MAX_QUEUE_SIZE: int = 32
    THREAD_NUM: int = 4
    ROOT_DIR: Path = Path(__file__).resolve().parent.parent
    MODEL: str = "jinaai/jina-embeddings-v3"
    
    model_config = ConfigDict(
        env_file = ".env" # Optional: auto-load for local dev
    )

# Instantiate single setting object
settings = Settings()