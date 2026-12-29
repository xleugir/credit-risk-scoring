"""Compare synthetic HTTP responses against direct v1 pipeline predictions."""

import argparse
import time
from urllib.parse import urlsplit

import httpx
import pandas as pd
from fastapi.testclient import TestClient

from credit_risk.api import EXAMPLE, app, load_release
from credit_risk.data import INPUTS
from credit_risk.policy_report import verified_release


def check(client, model, threshold):
    for _ in range(60):
        try:
            health = client.get("/health")
            if health.status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("API did not become ready")
    assert health.json() == {"status": "ok", "model_version": "v1"}
    assert "swagger-ui" in client.get("/docs").text
    assert "/predict" in client.get("/openapi.json").json()["paths"]
    assert client.post("/predict", json={**EXAMPLE, "ID": 42}).status_code == 422
    steady = dict(zip(INPUTS, [150000, *([-1] * 6), *([5000] * 12)], strict=True))
    for row in (EXAMPLE, steady, {**steady, "BILL_AMT2": -20, "PAY_AMT1": 0}):
        frame = pd.DataFrame([row], columns=INPUTS)
        p = float(model.predict_proba(frame)[0, list(model.classes_).index(1)])
        response = client.post("/predict", json=row)
        assert response.status_code == 200
        assert response.json() == {
            "probability_default": p,
            "risk_flag": p >= threshold,
            "threshold": threshold,
            "model_version": "v1",
        }
        print(response.json())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    url = parser.parse_args().url
    if url and (urlsplit(url).hostname != "127.0.0.1" or urlsplit(url).scheme != "http"):
        parser.error("Use a local loopback URL")
    _, tables = verified_release()
    pipeline = load_release().model
    with httpx.Client(base_url=url, trust_env=False) if url else TestClient(app) as client:
        check(client, pipeline, tables["official"]["threshold"])
