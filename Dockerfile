FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY data ./data

RUN pip install --only-binary :all: --upgrade pip \
    && pip install --only-binary :all: -r requirements.txt \
    && pip install --no-deps .


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=127.0.0.1

WORKDIR /app

COPY --from=builder /usr/local /usr/local
COPY --from=builder /build/src ./src
COPY --from=builder /build/data ./data
COPY pyproject.toml README.md ./

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["python", "-m", "job_engine", "serve"]
