import hmac
import json
import logging
import math
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

# Default: <repo>/models; overridden by MODEL_DIR (=/app/models in the container)
MODEL_DIR = os.getenv(
    "MODEL_DIR", str(Path(__file__).resolve().parent.parent / "models")
)
PORT = int(os.getenv("PORT", "5000"))
MIN_HISTORY = 30
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

app = Flask(__name__)
START = time.time()
state = {"model": None, "version": None, "metrics": {}}


def load_model():
    state["model"] = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        state["metrics"] = json.load(f)
    state["version"] = state["metrics"].get("model_version")


try:
    load_model()
except Exception as e:  # app still starts; endpoints report the problem
    app.logger.error("Model not loaded: %s", e)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        status="ok",
        uptime_seconds=round(time.time() - START, 1),
        model_version=state["version"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if state["model"] is None:
            return jsonify(error="model not loaded"), 500
        payload = request.get_json(silent=True)
        if request.data and not isinstance(payload, dict):
            return jsonify(error="body must be a JSON object"), 400
        payload = payload or {}

        days = payload.get("forecast_days", 7)
        if not is_number(days) or not isinstance(days, int) or not 1 <= days <= 30:
            return jsonify(error="forecast_days must be an integer from 1 to 30"), 400

        model = state["model"]
        history = payload.get("history")
        if history is not None:
            # Custom input: daily closing prices, oldest first, last value = today
            if not isinstance(history, list) or len(history) < MIN_HISTORY:
                return (
                    jsonify(
                        error=f"history must be a list of at least {MIN_HISTORY} prices"
                    ),
                    400,
                )
            if not all(is_number(v) and v > 0 for v in history):
                return jsonify(error="history must contain only positive numbers"), 400
            idx = pd.date_range(
                end=pd.Timestamp.now("UTC").normalize().tz_localize(None),
                periods=len(history),
                freq="D",
            )
            model = model.apply(pd.Series(history, index=idx, dtype=float))

        fc = model.forecast(steps=days)
        preds = [
            {"date": d.strftime("%Y-%m-%d"), "predicted_close": round(float(v), 2)}
            for d, v in fc.items()
        ]
        return jsonify(model_version=state["version"], forecast=preds)
    except Exception:
        app.logger.exception("predict failed")
        return jsonify(error="internal server error"), 500


@app.route("/metrics", methods=["GET"])
def metrics():
    if not state["metrics"]:
        return jsonify(error="metrics unavailable"), 500
    return jsonify(state["metrics"])


@app.route("/reload", methods=["POST"])
def reload_model():
    # Called by the Airflow DAG after retraining (Part C1).
    # RELOAD_TOKEN comes from the Kubernetes Secret (Part D1). Read per request so it
    # can be rotated by a rollout; unset -> endpoint stays open for local development.
    expected = os.getenv("RELOAD_TOKEN", "")
    if expected:
        provided = request.headers.get("X-Reload-Token", "")
        if not hmac.compare_digest(provided, expected):
            app.logger.warning("reload rejected: bad or missing X-Reload-Token")
            return jsonify(error="unauthorized"), 401
    try:
        load_model()
        return jsonify(status="reloaded", model_version=state["version"])
    except Exception:
        app.logger.exception("reload failed")
        return jsonify(error="reload failed"), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
