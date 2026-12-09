"""Load test for the service: each simulated user streams a few events, then asks for recommendations.

locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s --csv results/serving/load
"""

import random

from locust import HttpUser, between, task

CATALOGUE = 137_000


class Shopper(HttpUser):  # type: ignore[misc]
    wait_time = between(0.05, 0.2)

    def on_start(self) -> None:
        self.user = f"u{random.getrandbits(40)}"
        for _ in range(random.randint(2, 8)):
            self.client.post("/events", json={"user": self.user, "item": random.randrange(CATALOGUE)})

    @task(5)
    def recommend(self) -> None:
        self.client.get("/recommend", params={"user": self.user, "k": 10}, name="/recommend")

    @task(1)
    def event(self) -> None:
        self.client.post("/events", json={"user": self.user, "item": random.randrange(CATALOGUE)}, name="/events")
