FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0

WORKDIR /app

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY data ./data

RUN pip install --only-binary :all: --upgrade pip \
    && pip install --only-binary :all: -r requirements.txt \
    && pip install --no-deps . \
    && useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8000

CMD ["python", "-m", "job_engine", "serve"]
