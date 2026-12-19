FROM ghcr.io/astral-sh/uv:0.9.7-python3.13-bookworm-slim

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    HF_HOME=/app/hf_cache \
    PYTHONUNBUFFERED=1

# Compose uses curl for health checks. PyTorch uses OpenMP on CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Keep the model in the image and reuse it across API-only changes.
COPY app/__init__.py app/config.py app/model_loader.py app/prepare_model.py ./app/
RUN uv run --no-sync python -m app.prepare_model

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 \
    PATH="/app/.venv/bin:$PATH"
COPY app/ ./app/

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
