FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY backend ./backend
COPY benchmarks ./benchmarks
COPY web ./web

RUN pip install --upgrade pip && pip install -e ".[web,aws]"

USER appuser

EXPOSE 8080

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
