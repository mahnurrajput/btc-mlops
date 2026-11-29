"""Daily BTC-USD ETL + retraining pipeline (Part C1).

fetch_data -> preprocess_features -> train_evaluate -> check_threshold
           -> register_model -> reload_api

The ML steps run with the isolated ML virtualenv baked into the Airflow image
(/opt/ml-venv), so the model is trained with exactly the library versions the
Flask API uses to load it. The data/ and models/ folders are shared with the API.
"""

import json
import os
import shutil
from datetime import datetime, timedelta

import requests
from airflow import DAG
from airflow.decorators import task
from airflow.operators.bash import BashOperator

ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml-venv/bin/python")
SRC_DIR = os.getenv("SRC_DIR", "/opt/airflow/src")
DATA_DIR = os.getenv("DATA_DIR", "/opt/airflow/data")
MODEL_DIR = os.getenv("MODEL_DIR", "/opt/airflow/models")
API_URL = os.getenv("BTC_API_URL", "http://api:5000")
# Shared secret for POST /reload (K8s Secret btc-secrets, Part D1). Empty -> no auth.
RELOAD_TOKEN = os.getenv("RELOAD_TOKEN", "")
MAPE_THRESHOLD = float(os.getenv("MAPE_THRESHOLD", "20"))  # percent

RAW_CSV = f"{DATA_DIR}/btc_raw.csv"
FEATURES_CSV = f"{DATA_DIR}/btc_features.csv"
CANDIDATE_DIR = f"{MODEL_DIR}/candidate"  # freshly trained, not yet approved
REGISTRY_DIR = f"{MODEL_DIR}/registry"  # one folder per approved model version
ARTIFACTS = ("model.pkl", "metrics.json")
KEEP_VERSIONS = 5

FETCH_CMD = f"{ML_PYTHON} {SRC_DIR}/etl_fetch.py --out {RAW_CSV}"
FEAT_CMD = f"{ML_PYTHON} {SRC_DIR}/features.py --in {RAW_CSV} --out {FEATURES_CSV}"
TRAIN_CMD = (
    f"{ML_PYTHON} {SRC_DIR}/train_forecast.py "
    f"--data {FEATURES_CSV} --out {CANDIDATE_DIR}"
)

default_args = {
    "owner": "mlops",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="btc_etl_pipeline",
    description="Daily BTC fetch, features, SARIMAX retrain, API reload",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["btc", "etl", "forecast"],
) as dag:
    fetch_data = BashOperator(task_id="fetch_data", bash_command=FETCH_CMD)

    preprocess_features = BashOperator(
        task_id="preprocess_features", bash_command=FEAT_CMD
    )

    train_evaluate = BashOperator(task_id="train_evaluate", bash_command=TRAIN_CMD)

    @task.short_circuit
    def check_threshold():
        """Continue only if the candidate passes the MAPE threshold."""
        with open(f"{CANDIDATE_DIR}/metrics.json") as f:
            m = json.load(f)
        passed = m["mape"] <= MAPE_THRESHOLD
        print(
            f"Candidate {m['model_version']}: MAE={m['mae']:.2f} "
            f"RMSE={m['rmse']:.2f} MAPE={m['mape']:.2f}% "
            f"(threshold {MAPE_THRESHOLD}%) -> {'PASS' if passed else 'FAIL'}"
        )
        return passed  # False skips register_model and reload_api

    @task
    def register_model():
        """Store the candidate as a new registry version and promote it."""
        with open(f"{CANDIDATE_DIR}/metrics.json") as f:
            version = json.load(f)["model_version"]
        version_dir = f"{REGISTRY_DIR}/{version}"
        os.makedirs(version_dir, exist_ok=True)
        for name in ARTIFACTS:
            shutil.copyfile(f"{CANDIDATE_DIR}/{name}", f"{version_dir}/{name}")
        # Promote atomically: copy to a temp file, then rename over the live file
        for name in ARTIFACTS:
            tmp = f"{MODEL_DIR}/.{name}.tmp"
            shutil.copyfile(f"{version_dir}/{name}", tmp)
            os.replace(tmp, f"{MODEL_DIR}/{name}")
        # Keep only the newest versions (folder names are sortable timestamps)
        for old in sorted(os.listdir(REGISTRY_DIR))[:-KEEP_VERSIONS]:
            shutil.rmtree(f"{REGISTRY_DIR}/{old}")
        print(f"Registered and promoted model {version}")
        return version

    @task
    def reload_api(version: str):
        """Tell the Flask service to re-read the promoted model weights."""
        resp = requests.post(
            f"{API_URL}/reload",
            headers={"X-Reload-Token": RELOAD_TOKEN},
            timeout=60,
        )
        resp.raise_for_status()
        loaded = resp.json().get("model_version")
        if loaded != version:
            raise ValueError(f"API loaded {loaded}, expected {version}")
        forecast = requests.post(f"{API_URL}/predict", json={}, timeout=60).json()
        print(f"API now serving model {loaded}")
        for day in forecast.get("forecast", []):
            print(f"  {day['date']}: {day['predicted_close']}")
        return loaded

    gate = check_threshold()
    version = register_model()
    fetch_data >> preprocess_features >> train_evaluate >> gate >> version
    reload_api(version)
