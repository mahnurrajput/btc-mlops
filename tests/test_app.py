import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import app as appmod  # noqa: E402


class FakeModel:
    def forecast(self, steps):
        idx = pd.date_range("2026-01-01", periods=steps)
        return pd.Series([100.0 + i for i in range(steps)], index=idx)

    def apply(self, series):
        return self


@pytest.fixture
def client():
    appmod.state.update(
        model=FakeModel(),
        version="test",
        metrics={"mae": 1.0, "rmse": 2.0, "mape": 3.0},
    )
    return appmod.app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json["status"] == "ok"
    assert "uptime_seconds" in r.json and r.json["model_version"] == "test"


def test_predict_default_7(client):
    r = client.post("/predict", json={})
    assert r.status_code == 200
    assert len(r.json["forecast"]) == 7
    assert {"date", "predicted_close"} <= r.json["forecast"][0].keys()


def test_predict_no_body(client):
    assert len(client.post("/predict").json["forecast"]) == 7


def test_predict_custom_days(client):
    assert len(client.post("/predict", json={"forecast_days": 3}).json["forecast"]) == 3


def test_predict_custom_history(client):
    r = client.post("/predict", json={"history": [60000.0 + i for i in range(40)]})
    assert r.status_code == 200 and len(r.json["forecast"]) == 7


@pytest.mark.parametrize("bad", ["abc", 0, 99, True, 2.5, None])
def test_predict_invalid_days(client, bad):
    assert client.post("/predict", json={"forecast_days": bad}).status_code == 400


@pytest.mark.parametrize(
    "bad", ["abc", [1.0] * 5, [1.0] * 29 + ["x"], [1.0] * 29 + [-5]]
)
def test_predict_invalid_history(client, bad):
    assert client.post("/predict", json={"history": bad}).status_code == 400


def test_predict_bad_body(client):
    r = client.post("/predict", data="[1,2]", content_type="application/json")
    assert r.status_code == 400


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200 and r.json["mae"] == 1.0


def test_predict_no_model(client):
    appmod.state["model"] = None
    assert client.post("/predict", json={}).status_code == 500


# ---------- Part D1: POST /reload is guarded by the RELOAD_TOKEN secret ----------


def test_reload_rejects_missing_or_wrong_token(client, monkeypatch):
    monkeypatch.setenv("RELOAD_TOKEN", "s3cret")
    assert client.post("/reload").status_code == 401
    r = client.post("/reload", headers={"X-Reload-Token": "wrong"})
    assert r.status_code == 401 and r.json["error"] == "unauthorized"


def test_reload_accepts_valid_token(client, monkeypatch):
    monkeypatch.setenv("RELOAD_TOKEN", "s3cret")
    monkeypatch.setattr(appmod, "load_model", lambda: None)
    r = client.post("/reload", headers={"X-Reload-Token": "s3cret"})
    assert r.status_code == 200 and r.json["status"] == "reloaded"


def test_reload_open_when_token_not_configured(client, monkeypatch):
    # Local dev / docker-compose without a token set: endpoint stays usable
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    monkeypatch.setattr(appmod, "load_model", lambda: None)
    assert client.post("/reload").status_code == 200
