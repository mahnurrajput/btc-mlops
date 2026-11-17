# Decisions
- Model: SARIMAX(1,1,1) on daily Close, 7-day forecast, holdout = last 7 days
- Data: yfinance BTC-USD daily (fallback: Binance public API BTCUSDT) -> data/btc_raw.csv
- Artifacts: models/model.pkl, models/metrics.json (inside container: /app/models)
- API: Flask, port 5000, endpoints /health /predict /metrics /reload (POST, reloads model)
- Env vars: MODEL_STAGE, LOG_LEVEL, PORT, MODEL_DIR (=/app/models)
- Image: <dockerhub-user>/btc-forecast, tags: latest + git SHA
- Python 3.11 (numpy 2.4 / pandas 3.x need >=3.11); deps pinned in requirements.txt
- /predict body: {"forecast_days": 1-30 (default 7), "history": [>=30 closes] (optional)}
- Ingress host: btc-forecast.local; K8s on Minikube
