# ---- Stage 1: Builder ----
FROM ubuntu:24.04

# Environment
ENV DEBIAN_FRONTEND=noninteractive \
    UV_SYSTEM_PYTHON=1 \
    HF_HOME=/app/hf_cache

WORKDIR /app

# Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        build-essential \
        git \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv (Python & dependency manager)
ADD https://astral.sh/uv/install.sh /install-uv.sh
RUN chmod +x /install-uv.sh \
    && sh /install-uv.sh \
    && rm /install-uv.sh
ENV PATH="/root/.local/bin:$PATH"


# Copy only dependency files (cache-friendly)
COPY pyproject.toml uv.lock .python-version ./

# Install Python dependencies
RUN uv sync --frozen --no-dev

# Activate venv automatically
ENV PATH="/app/.venv/bin:$PATH"

# Copy app code
COPY . .

# Preload Hugging Face model at build time
RUN python -c "\
from transformers import AutoModel; \
import torch; \
device='cpu'; \
AutoModel.from_pretrained('jinaai/jina-embeddings-v3', trust_remote_code=True).to(device)\
"

# Expose port
EXPOSE 8000

# Runtime command
CMD ["python", "main.py"]