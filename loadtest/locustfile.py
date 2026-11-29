"""Part D5 load generator: drives enough CPU through POST /predict to trip the HPA.

Install and run (the URL comes from `minikube service btc-forecast-nodeport -n
btc-mlops --url`, which must stay open in its own terminal):

    pip install locust
    locust -f loadtest/locustfile.py --host http://127.0.0.1:<port>

then open http://localhost:8089 and start the swarm. Headless alternative:

    locust -f loadtest/locustfile.py --host http://127.0.0.1:<port> \
           --headless --users 60 --spawn-rate 10 --run-time 5m \
           --csv loadtest/results
"""

from locust import HttpUser, between, task


class ForecastUser(HttpUser):
    # Short think time: a handful of simulated users is enough to saturate pods whose
    # CPU request is only 100m.
    wait_time = between(0.1, 0.5)

    @task(4)
    def predict(self):
        # The expensive call: each request runs a SARIMAX forecast for 7 days.
        self.client.post(
            "/predict",
            json={"forecast_days": 7},
            name="POST /predict",
        )

    @task(1)
    def health(self):
        self.client.get("/health", name="GET /health")
