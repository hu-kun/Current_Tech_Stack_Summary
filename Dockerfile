# Portal and refresh image. Uses uv to install the locked dependencies.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install third-party dependencies first for better layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md alembic.ini ./
COPY alembic ./alembic
COPY config ./config
COPY evaluation ./evaluation
COPY src ./src
RUN uv sync --frozen --no-dev

# Pretrained sentence-transformers backend is optional. To include it, build
# with:  docker build --build-arg INSTALL_EMBEDDINGS=1 .
ARG INSTALL_EMBEDDINGS=0
RUN if [ "$INSTALL_EMBEDDINGS" = "1" ]; then uv sync --frozen --no-dev --extra embeddings; fi

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

# Apply migrations, then serve the portal with uvicorn. The platform provides
# PORT (default 8000). Scheduled refreshes run `techstack refresh` as a
# separate command/job (see OPERATIONS.md).
CMD ["sh", "-c", "alembic upgrade head && uvicorn techstack.web:app --host 0.0.0.0 --port ${PORT:-8000}"]
