# syntax=docker/dockerfile:1
# Two images from one file:
#   api: RAG pipeline + models on GPU. The torch wheel ships its own CUDA runtime, so a slim Python base is
#        enough; the host only needs the NVIDIA driver (Docker Desktop/WSL2 or nvidia-container-toolkit).
#   ui:  Streamlit only (no torch), talks to the API over HTTP.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 PYTHONUNBUFFERED=1
WORKDIR /app
# Same uid as the usual host user, so the bind-mounted data/ and HF cache stay writable without chown.
RUN useradd --uid 1000 --create-home app

FROM base AS api
# Dependencies first, in their own layer: torch + CUDA libs are several GB and only change with uv.lock.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
# Models are not baked in (6.5 GB): they come from the mounted Hugging Face cache, downloaded on first run.
ENV PATH="/app/.venv/bin:$PATH" HF_HUB_DISABLE_XET=1
USER app
EXPOSE 8000
CMD ["uvicorn", "legal_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --only-group ui --no-install-project
COPY ui ./ui
ENV PATH="/app/.venv/bin:$PATH"
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
