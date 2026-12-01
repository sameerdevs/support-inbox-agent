FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY support_api ./support_api
COPY models ./models
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 SUPPORT_DB_PATH=/data/support.db
RUN mkdir /data && chown app /data
USER app
EXPOSE 8000
CMD ["uvicorn", "support_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
