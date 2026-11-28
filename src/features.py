"""Clean raw BTC OHLCV data, add technical indicators and 7-day target arrays."""

import argparse
import os

import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "data")
COLS = ["Open", "High", "Low", "Close", "Volume"]
HORIZON = 7


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    # Cleaning: numeric types, unique sorted dates, valid prices, no missing days
    df = raw[COLS].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Close"] > 0]
    df = df.asfreq("D").ffill()

    # Technical indicators
    df["return_1d"] = df["Close"].pct_change()
    df["ma_7"] = df["Close"].rolling(7).mean()
    df["ma_30"] = df["Close"].rolling(30).mean()
    df["volatility_7"] = df["return_1d"].rolling(7).std()
    df["volatility_30"] = df["return_1d"].rolling(30).std()

    # Target arrays: close price 1..7 days ahead (NaN on the newest rows = future)
    for h in range(1, HORIZON + 1):
        df[f"target_d{h}"] = df["Close"].shift(-h)

    # Drop the warm-up rows where the 30-day indicators are not defined yet
    return df.dropna(subset=["ma_30", "volatility_30"])


def main(inp=None, out=None):
    inp = inp or f"{DATA_DIR}/btc_raw.csv"
    out = out or f"{DATA_DIR}/btc_features.csv"
    raw = pd.read_csv(inp, index_col="Date", parse_dates=True)
    feats = build_features(raw)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    feats.to_csv(out, index_label="Date")
    print(f"Read {len(raw)} raw rows -> saved {len(feats)} feature rows to {out}")
    print(feats[["Close", "ma_7", "ma_30", "volatility_30"]].tail(3).to_string())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature engineering for BTC data")
    parser.add_argument("--in", dest="inp", help="raw CSV (default: btc_raw.csv)")
    parser.add_argument("--out", help="features CSV (default: btc_features.csv)")
    args = parser.parse_args()
    main(args.inp, args.out)
