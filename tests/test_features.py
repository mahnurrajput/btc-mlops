import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import HORIZON, build_features  # noqa: E402


def make_raw(n=60):
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    close = np.linspace(100.0, 100.0 + n - 1, n)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 1.0,
        },
        index=idx,
    )


def test_indicator_and_target_columns():
    f = build_features(make_raw())
    expected = {"return_1d", "ma_7", "ma_30", "volatility_7", "volatility_30"}
    assert expected <= set(f.columns)
    assert {f"target_d{h}" for h in range(1, HORIZON + 1)} <= set(f.columns)


def test_warmup_rows_dropped():
    f = build_features(make_raw(60))
    assert len(f) == 30  # 30-day volatility needs 30 returns -> first 30 rows dropped
    assert f[["ma_30", "volatility_30"]].notna().all().all()


def test_moving_average_value():
    raw = make_raw()
    f = build_features(raw)
    assert f["ma_7"].iloc[-1] == pytest.approx(raw["Close"].iloc[-7:].mean())


def test_targets_are_future_closes():
    f = build_features(make_raw())
    assert f["target_d1"].iloc[0] == f["Close"].iloc[1]
    assert f["target_d7"].iloc[0] == f["Close"].iloc[7]
    assert f["target_d7"].iloc[-HORIZON:].isna().all()  # future: unknown yet


def test_cleaning_gaps_duplicates_bad_prices():
    raw = make_raw(70)
    raw = raw.drop(raw.index[40])  # missing day
    raw = pd.concat([raw, raw.iloc[[10]]])  # duplicate date
    raw.iloc[50, raw.columns.get_loc("Close")] = -5.0  # invalid price
    f = build_features(raw.iloc[::-1])  # unsorted input
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert (f.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert (f["Close"] > 0).all()
