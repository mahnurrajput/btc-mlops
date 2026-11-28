"""Kubeflow Pipelines (KFP v2) spec for BTC model training (Part C2).

Three container components, each running the project's pipeline image
(src/Dockerfile -> <dockerhub-user>/btc-pipeline), connected by KFP artifacts:

    ingest_data --raw_data--> build_features --features--> train_model --model-->

Compile to YAML:
    python kubeflow/btc_kfp_pipeline.py
Compile + create a daily recurring run on a KFP cluster:
    python kubeflow/btc_kfp_pipeline.py --host http://<kfp-api-host>
"""

import argparse
import os

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Model, Output

PIPELINE_IMAGE = os.getenv("PIPELINE_IMAGE", "docker.io/mahnurr/btc-pipeline:latest")
DEFAULT_YAML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "btc_kfp_pipeline.yaml"
)


@dsl.container_component
def ingest_data(start_date: str, raw_data: Output[Dataset]):
    """Download daily BTC-USD OHLCV (yfinance, Binance fallback) as CSV."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "/app/src/etl_fetch.py"],
        args=["--start", start_date, "--out", raw_data.path],
    )


@dsl.container_component
def build_features(raw_data: Input[Dataset], features: Output[Dataset]):
    """Clean data, add MA-7/MA-30/volatility indicators and 7-day targets."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "/app/src/features.py"],
        args=["--in", raw_data.path, "--out", features.path],
    )


@dsl.container_component
def train_model(features: Input[Dataset], model: Output[Model]):
    """Fit SARIMAX, evaluate on the last 7 days, save model.pkl + metrics.json."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "/app/src/train_forecast.py"],
        args=["--data", features.path, "--out", model.path],
    )


@dsl.pipeline(
    name="btc-forecast-training",
    description="Ingest BTC-USD prices, engineer features, train 7-day SARIMAX",
)
def btc_training_pipeline(start_date: str = "2018-01-01"):
    ingest = ingest_data(start_date=start_date)
    ingest.set_display_name("Ingest BTC-USD data")
    ingest.set_caching_options(False)  # always fetch the latest market data

    feats = build_features(raw_data=ingest.outputs["raw_data"])
    feats.set_display_name("Feature engineering")

    train = train_model(features=feats.outputs["features"])
    train.set_display_name("Train & evaluate SARIMAX")

    for step in (ingest, feats, train):
        step.set_cpu_request("250m")
        step.set_cpu_limit("1")
        step.set_memory_request("512Mi")
        step.set_memory_limit("2Gi")


def schedule_daily(host: str, package_path: str):
    """Upload the compiled spec as a daily recurring run (needs a KFP server)."""
    from kfp import Client

    client = Client(host=host)
    experiment = client.create_experiment(name="btc-forecast")
    run = client.create_recurring_run(
        experiment_id=experiment.experiment_id,
        job_name="btc-daily-training",
        cron_expression="0 0 2 * * *",  # 02:00 every day (KFP cron has seconds)
        pipeline_package_path=package_path,
        max_concurrency=1,
        no_catchup=True,
    )
    print(f"Created recurring run {run.recurring_run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile the BTC KFP pipeline")
    parser.add_argument("--output", default=DEFAULT_YAML, help="YAML spec path")
    parser.add_argument("--host", help="KFP API URL: also create a daily schedule")
    args = parser.parse_args()

    compiler.Compiler().compile(btc_training_pipeline, package_path=args.output)
    print(f"Compiled pipeline -> {args.output} (image: {PIPELINE_IMAGE})")
    if args.host:
        schedule_daily(args.host, args.output)
