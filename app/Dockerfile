# syntax=docker/dockerfile:1
# Production image for the BTC 7-day forecast Flask API.
# Build from the repo root:  docker build -f app/Dockerfile -t btc-forecast:local .
# Python 3.11 (not 3.10): numpy 2.4 / pandas 3.x require >= 3.11.

########## Stage 1: builder — install dependencies into an isolated virtualenv ##########
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements first so this layer stays cached until dependencies change
COPY app/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt

########## Stage 2: runtime — slim image with just the venv and the app code ##########
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="btc-forecast" \
      org.opencontainers.image.description="Flask + Gunicorn API serving a 7-day BTC-USD SARIMAX forecast"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_DIR=/app/models \
    PORT=5000 \
    LOG_LEVEL=INFO \
    GUNICORN_THREADS=4

# Unprivileged system user with a fixed UID (works with K8s runAsNonRoot).
# Home dir is needed: gunicorn's control server writes its socket under $HOME.
RUN groupadd --system --gid 1001 app \
 && useradd --system --uid 1001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app app/app.py ./app.py

# Model artifacts are NOT baked in: they are mounted at /app/models
# (docker -v locally, PersistentVolumeClaim in Kubernetes) and hot-reloaded via POST /reload.
RUN mkdir -p /app/models && chown app:app /app/models

USER app
EXPOSE 5000

# slim has no curl, so use Python for the container health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)" || exit 1

# Gunicorn production WSGI server. One worker process + threads: the model lives in one
# process, so POST /reload updates every request handler (scale out with K8s replicas/HPA).
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads ${GUNICORN_THREADS} --timeout 120 --access-logfile - --log-level $(echo ${LOG_LEVEL} | tr A-Z a-z) app:app"]
