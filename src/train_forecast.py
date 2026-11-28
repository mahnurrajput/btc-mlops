import argparse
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


def load_series(path):
    # Works with both btc_raw.csv and btc_features.csv (Date index + Close column)
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df["Close"].asfreq("D").ffill()


def evaluate(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mape": float(np.mean(np.abs((y - p) / y)) * 100),
    }


def train(data_path=None, out_dir=None):
    data_path = data_path or f"{DATA_DIR}/btc_raw.csv"
    out_dir = out_dir or MODEL_DIR
    s = load_series(data_path)
    # Evaluate on the latest 7-day window the model has not seen
    train, test = s[:-HORIZON], s[-HORIZON:]
    val_pred = SARIMAX(train, order=ORDER).fit(disp=False).forecast(HORIZON)
    metrics = evaluate(test.values, val_pred.values)

    final = SARIMAX(s, order=ORDER).fit(disp=False)  # refit on all data
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(final, os.path.join(out_dir, "model.pkl"))
    metrics["model_version"] = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    metrics["trained_through"] = str(s.index[-1].date())
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the 7-day SARIMAX model")
    parser.add_argument("--data", help="input CSV (default: $DATA_DIR/btc_raw.csv)")
    parser.add_argument("--out", help="artifact directory (default: $MODEL_DIR)")
    args = parser.parse_args()
    train(args.data, args.out)
