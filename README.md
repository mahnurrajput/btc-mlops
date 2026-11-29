# BTC 7-Day Forecast — Production MLOps Platform

An end-to-end MLOps system that ingests daily Bitcoin (BTC-USD) market data, retrains a
time-series forecasting model on a schedule, and serves a **7-day closing-price forecast**
through a REST API running on Kubernetes with autoscaling, persistent model storage and
automated CI/CD.

The platform is built so that **the model is not part of the application image**. The API
image is immutable infrastructure; model weights live on a persistent volume and are
swapped at runtime. That single decision is what lets the retraining pipeline publish a new
model without a rebuild, a redeploy, or a second of downtime.

---

## What it does

```
                  ┌───────────────────────── Airflow (daily) ─────────────────────────┐
                  │  fetch → features → train → threshold gate → register → reload   │
                  └──────────────┬─────────────────────────────────────┬──────────────┘
                                 │ writes model.pkl                    │ POST /reload
                                 ▼                                     ▼
 yfinance ──▶ data/*.csv   ┌────────────────┐                 ┌───────────────────┐
                           │ PersistentVol  │◀─── mounted ────│  Flask API pods   │
                           │  /app/models   │     read-only   │  (3 → HPA 2-8)    │
                           └────────────────┘                 └─────────┬─────────┘
                                                                        │
 GitHub Actions ──▶ Docker Hub ──▶ image pulled by K8s        Ingress    ▼   ClusterIP
 (lint, test, build, push)                               btc-forecast.local :80
```

1. **Ingest** — daily BTC-USD OHLCV data from `yfinance`, with the Binance public API as a
   fallback source.
2. **Engineer** — cleaning (numeric coercion, deduplication, gap filling) plus technical
   indicators: 7/30-day moving averages, 7/30-day volatility, daily returns, and
   `target_d1..target_d7` label columns.
3. **Train and gate** — SARIMAX(1,1,1) on the daily close, validated against a held-out
   7-day window. A candidate is promoted only if its MAPE passes a configurable threshold.
4. **Register** — approved models are versioned by timestamp in a registry directory, with
   the last five retained.
5. **Serve** — Flask and Gunicorn expose the forecast over HTTP; a running pod picks up new
   weights through an authenticated reload call rather than a restart.
6. **Operate** — Kubernetes handles replication, health management, autoscaling and routing.

---

## Modules

The system was built in six increments. Each one is independently runnable and verifiable.

| Module | Scope | Key artifacts |
|---|---|---|
| **A — Prediction API** | Flask REST service with input validation and error handling, served by Gunicorn, covered by a pytest suite | `app/app.py`, `tests/` |
| **B — Containerization and CI/CD** | Multi-stage non-root image, local integration stack, GitHub Actions pipeline publishing to Docker Hub | `app/Dockerfile`, `docker-compose.yml`, `.github/workflows/ci_cd.yml` |
| **C — Orchestration** | Airflow DAG for scheduled retraining behind a quality gate; Kubeflow Pipelines spec expressing the same flow as portable container components | `dags/btc_etl_pipeline.py`, `kubeflow/btc_kfp_pipeline.py` |
| **D — Kubernetes platform** | Config and secret decoupling, persistent model storage, replicated deployment with probes and resource limits, internal and external services, CPU autoscaling, hostname routing | `k8s/*.yaml` |
| **E — Verification and resilience** | Self-healing behaviour, end-to-end pipeline validation, load and failure testing | `loadtest/` |

---

## REST API

Base URL: `http://btc-forecast.local` through the Ingress, or `http://localhost:5000`
locally.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and readiness signal: status, uptime, loaded model version |
| `POST` | `/predict` | 7-day closing-price forecast with dates |
| `GET` | `/metrics` | Validation metrics of the serving model (MAE, RMSE, MAPE) |
| `POST` | `/reload` | Re-reads model artifacts from disk — **requires `X-Reload-Token`** |

**Forecast request** — every field is optional:

```json
{
  "forecast_days": 7,
  "history": [60100.5, 60420.0, 59880.25]
}
```

`forecast_days` accepts 1–30 and defaults to 7. `history` optionally supplies at least 30
of your own daily closes, oldest first, to forecast from instead of the stored series.

```json
{
  "model_version": "20261129072853",
  "forecast": [
    { "date": "2026-11-29", "predicted_close": 59392.40 },
    { "date": "2026-11-30", "predicted_close": 59390.15 }
  ]
}
```

Invalid payloads return `400` with a reason, unexpected failures return `500` without
leaking internals, and an unauthenticated reload returns `401`.

---

## Running it

### Local API only

```bash
pip install -r requirements-dev.txt
python src/etl_fetch.py && python src/features.py && python src/train_forecast.py
gunicorn --bind 0.0.0.0:5000 app.app:app
```

### Full local stack (API, Airflow, Postgres)

```bash
cp .env.example .env            # set credentials, then:
docker compose up -d --build    # API on :5000, Airflow UI on :8080
```

### Kubernetes (Minikube)

```bash
minikube start --driver=docker --cpus=2 --memory=3000
minikube addons enable metrics-server ingress

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap-secret.yaml
kubectl apply -f k8s/pvc.yaml

# load model artifacts onto the volume (the image deliberately ships none)
kubectl apply -f k8s/model-seed-pod.yaml
kubectl -n btc-mlops wait --for=condition=Ready pod/model-seed --timeout=180s
kubectl -n btc-mlops cp models/model.pkl    model-seed:/app/models/model.pkl
kubectl -n btc-mlops cp models/metrics.json model-seed:/app/models/metrics.json
kubectl -n btc-mlops delete pod model-seed

kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml -f k8s/ingress.yaml
```

Then add `127.0.0.1 btc-forecast.local` to your hosts file and run `minikube tunnel`
(as Administrator on Windows, since it binds port 80).

---

## Platform design

**Configuration** is injected entirely from a ConfigMap (`MODEL_STAGE`, `LOG_LEVEL`, `PORT`,
`MODEL_DIR`, `GUNICORN_THREADS`) and a Secret (`RELOAD_TOKEN`) through `envFrom`. Nothing
app-specific is baked into the manifest or the image, so reconfiguring is an `apply` plus a
rollout restart.

**The reload token is functional, not decorative.** `POST /reload` is the one endpoint that
changes what every replica serves, so it is guarded by a constant-time comparison against
the Secret value. The retraining DAG holds the same token and sends it as a header.

**Storage.** A PersistentVolumeClaim mounted read-only at `/app/models` holds `model.pkl`
and `metrics.json`. Read-only is deliberate: the API is a consumer, and the retraining
pipeline is the single writer. Artifacts survive pod deletion, rescheduling and rollouts.

**Availability.** Three replicas by default with `maxUnavailable: 0`, so a rollout never
reduces serving capacity. Liveness and readiness both poll `/health`, and a startup probe
suspends them during cold start — loading pandas, statsmodels and a ~9 MB pickled model on a
CPU-constrained node can otherwise exceed the liveness budget and trigger restart loops.

**Autoscaling.** A HorizontalPodAutoscaler tracks CPU against the 100m request and holds
utilization near 60%, scaling between 2 and 8 replicas: fast up (zero stabilization window)
and cautious down (60-second window) so brief traffic dips do not thrash the replica count.

**Routing.** An NGINX Ingress maps `btc-forecast.local` to the ClusterIP Service. A NodePort
Service is also defined and is used for load generation.

---

## CI/CD

Every push and pull request against `main` runs flake8, a `black --check` format gate, and
the pytest suite. On `main` the pipeline then builds the image with Buildx and pushes it to
Docker Hub tagged both `latest` and the commit SHA, so any running deployment is traceable
to an exact commit. Registry credentials come from GitHub Secrets. A second image containing
the pipeline code is published for the Kubeflow components.

---

## Load and resilience testing

`loadtest/locustfile.py` drives traffic weighted 4:1 toward `POST /predict`, the expensive
path, over `GET /health`. `loadtest/load-generator.yaml` is an in-cluster alternative that
removes the client machine and any port-forward from the measurement.

A representative run of 60 concurrent users over 4 minutes produced a complete autoscaling
cycle: 2 replicas idle near 2% CPU, climbing to 8 replicas as utilization reached ~392%,
settling to ~247% once the new pods absorbed traffic, then stepping back down to 2.
Throughput was roughly 30 req/s aggregate with a sub-1% failure rate and a 500 ms median
latency.

One finding is worth recording. An earlier run at the same load showed a 24% failure rate
composed entirely of TCP resets, with **zero** HTTP 5xx responses. The cause was not
capacity but probe configuration: under CPU saturation `/health` could not answer inside a
3-second probe timeout, so the kubelet restarted otherwise healthy containers and severed
in-flight connections. Widening the probe timeouts resolved it completely. Aggressive health
checks can manufacture the outage they are meant to detect.

---

## Repository layout

```
app/          Flask API and production Dockerfile
src/          ETL, feature engineering, training (shared by Airflow and Kubeflow)
dags/         Airflow DAG: daily retrain behind a quality gate
kubeflow/     KFP v2 pipeline spec and compiled YAML
k8s/          Namespace, ConfigMap/Secret, PVC, Deployment, Services, HPA, Ingress
loadtest/     Locust scenario and in-cluster load generator
tests/        pytest suite for the API and the feature pipeline
airflow/      Airflow image with an isolated ML virtualenv
```

The Airflow image pins the ML dependencies in a separate virtualenv (`/opt/ml-venv`) that
matches the API's versions exactly, so a model trained by the DAG is guaranteed to unpickle
in the serving container.

---

## Stack

Python 3.11 · Flask · Gunicorn · statsmodels (SARIMAX) · pandas · yfinance · pytest ·
Docker · Apache Airflow · Kubeflow Pipelines · Kubernetes (Minikube) · NGINX Ingress ·
GitHub Actions · Docker Hub · Locust
