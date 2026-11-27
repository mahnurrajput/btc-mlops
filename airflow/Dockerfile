# Airflow image for the local docker-compose stack (B2) and the ETL/retraining DAG (C1).
# Build from the repo root:  docker build -f airflow/Dockerfile -t btc-airflow:local .
#
# The ML stack (pandas 3 / numpy 2.4 / statsmodels / yfinance) is installed into its own
# virtualenv instead of Airflow's environment:
#   * Airflow's pinned dependencies stay untouched (no version conflicts), and
#   * training runs with exactly the same pinned versions as the API image, so the
#     pickled model always unpickles correctly in the Flask service.
FROM apache/airflow:2.10.5-python3.11

USER root
RUN python -m venv /opt/ml-venv && chown -R airflow:0 /opt/ml-venv

USER airflow
# Keep the requirements' relative layout: requirements.txt includes -r app/requirements.txt
COPY requirements.txt /tmp/req/requirements.txt
COPY app/requirements.txt /tmp/req/app/requirements.txt
RUN /opt/ml-venv/bin/pip install --no-cache-dir --disable-pip-version-check -r /tmp/req/requirements.txt

ENV ML_PYTHON=/opt/ml-venv/bin/python
