FROM agrigorev/zoomcamp-model:mlops-2024-3.10.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

WORKDIR /app

COPY ["pyproject.toml", "uv.lock", ".python-version", "./"]

RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

COPY ["score.py", "./"]

ENTRYPOINT ["python", "score.py"]
