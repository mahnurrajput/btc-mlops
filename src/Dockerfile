# syntax=docker/dockerfile:1
# Batch image for the ML pipeline steps (ETL fetch, feature engineering, training).
# Used by the Kubeflow container components (kubeflow/btc_kfp_pipeline.py).
# Build from the repo root:  docker build -f src/Dockerfile -t btc-pipeline:local .

########## Stage 1: builder ##########
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Full pipeline requirements (requirements.txt includes -r app/requirements.txt)
COPY requirements.txt /tmp/req/requirements.txt
COPY app/requirements.txt /tmp/req/app/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/req/requirements.txt

########## Stage 2: runtime ##########
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="btc-pipeline" \
      org.opencontainers.image.description="BTC-USD ETL, feature engineering and SARIMAX training steps"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    DATA_DIR=/app/data \
    MODEL_DIR=/app/models

RUN groupadd --system --gid 1001 app \
 && useradd --system --uid 1001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app src/*.py /app/src/
RUN mkdir -p /app/data /app/models && chown app:app /app/data /app/models

USER app
# Default: run the whole chain locally; KFP overrides command/args per component
CMD ["sh", "-c", "python src/etl_fetch.py && python src/features.py && python src/train_forecast.py --data data/btc_features.csv"]
