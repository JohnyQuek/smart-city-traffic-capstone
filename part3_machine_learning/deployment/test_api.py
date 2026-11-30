"""Task 6.3: smoke test for the FastAPI mock-up, without starting a server.

Run from the part3_machine_learning folder:
    python -m deployment.test_api
Sends example requests (including one invalid input) and prints the responses.
"""

import json
import logging

from fastapi.testclient import TestClient

from deployment.app import app

logger = logging.getLogger(__name__)

EXAMPLES = [
    ("Weekday PM peak, clear", {"date_time": "2018-06-13T16:00:00",
                                "weather": "Clear", "temp_celsius": 24.0,
                                "clouds_all": 1}),
    ("Snowstorm, Monday 17:00", {"date_time": "2018-03-05T17:00:00",
                                 "weather": "Snow", "temp_celsius": -1.0,
                                 "clouds_all": 90}),
    ("Sunday early morning, fog", {"date_time": "2018-04-15T05:00:00",
                                   "weather": "Fog", "temp_celsius": 2.0}),
    ("Invalid: temperature 80 C", {"date_time": "2018-06-13T16:00:00",
                                   "weather": "Clear", "temp_celsius": 80.0}),
]


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide per-request lines
    with TestClient(app) as client:
        print("GET /health ->", client.get("/health").json())
        for label, payload in EXAMPLES:
            response = client.post("/predict", json=payload)
            if response.status_code == 200:
                logger.info("%s: HTTP 200", label)
            else:
                logger.warning("%s: HTTP %s (input rejected)", label,
                               response.status_code)
            print(f"\n{label}\nPOST /predict -> HTTP {response.status_code}")
            print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()