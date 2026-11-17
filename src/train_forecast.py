import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
HORIZON = 7
ORDER = (1, 1, 1)


def load_series():
    df = pd.read_csv(f"{DATA_DIR}/btc_raw.csv", index_col="Date", parse_dates=True)
    return df["Close"].asfreq("D").ffill()


def evaluate(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mape": float(np.mean(np.abs((y - p) / y)) * 100),
    }


def train():
    s = load_series()
    train, test = s[:-HORIZON], s[-HORIZON:]
    val_pred = SARIMAX(train, order=ORDER).fit(disp=False).forecast(HORIZON)
    metrics = evaluate(test.values, val_pred.values)

    final = SARIMAX(s, order=ORDER).fit(disp=False)  # refit on all data
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final, f"{MODEL_DIR}/model.pkl")
    metrics["model_version"] = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    metrics["trained_through"] = str(s.index[-1].date())
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)
    return metrics


if __name__ == "__main__":
    train()
