import argparse
import os

import pandas as pd
import requests
import yfinance as yf

DATA_DIR = os.getenv("DATA_DIR", "data")
START = "2018-01-01"
COLS = ["Open", "High", "Low", "Close", "Volume"]
BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"


def fetch_yfinance(start=START):
    df = yf.download(
        "BTC-USD", start=start, interval="1d", auto_adjust=True, progress=False
    )
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_binance(start=START):
    # Binance public API (BTC/USDT), max 1000 daily candles per request
    rows, start_ms = [], int(pd.Timestamp(start).timestamp() * 1000)
    while True:
        params = {
            "symbol": "BTCUSDT",
            "interval": "1d",
            "startTime": start_ms,
            "limit": 1000,
        }
        batch = requests.get(BINANCE_URL, params=params, timeout=30).json()
        if not batch:
            break
        rows += batch
        start_ms = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    # kline: [open_time, open, high, low, close, base_vol, close_time, quote_vol, ...]
    df = pd.DataFrame(
        [[r[0], r[1], r[2], r[3], r[4], r[7]] for r in rows],
        columns=["Date"] + COLS,
    )
    df["Date"] = pd.to_datetime(df["Date"], unit="ms")
    return df.set_index("Date").astype(float)


def fetch(path=None, start=START):
    path = path or f"{DATA_DIR}/btc_raw.csv"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df, source = pd.DataFrame(), "yfinance"
    try:
        df = fetch_yfinance(start)
    except Exception as e:
        print(f"yfinance failed: {e}")
    if df.empty:
        print("yfinance returned no data, falling back to Binance API")
        df, source = fetch_binance(start), "binance"
    df = df[COLS].dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    # Drop today's candle: it is still open, so its "Close" is not final yet
    today = pd.Timestamp.now("UTC").normalize().tz_localize(None)
    df = df[df.index < today]
    if df.empty:
        raise RuntimeError("No BTC data fetched; keeping existing file")
    df.to_csv(path, index_label="Date")
    print(f"Saved {len(df)} rows from {source} to {path}")
    print(f"Date range: {df.index.min().date()} -> {df.index.max().date()}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch daily BTC-USD OHLCV data")
    parser.add_argument("--out", help="output CSV (default: $DATA_DIR/btc_raw.csv)")
    parser.add_argument("--start", default=START, help="first date, YYYY-MM-DD")
    args = parser.parse_args()
    fetch(args.out, args.start)
