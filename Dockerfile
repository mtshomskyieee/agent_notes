# Math Tutor FastAPI UI + API (http://localhost:8000/ui)
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

# Editable install keeps math_tutor.config pointing at /app/src so open_ai.env can live in /app.
COPY pyproject.toml uv.lock ./
COPY src ./src

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uvicorn", "math_tutor.app:app", "--host", "0.0.0.0", "--port", "8000"]
