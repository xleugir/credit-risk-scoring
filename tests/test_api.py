"""Offline contract tests. No trained release or UCI workbook required."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_risk.api import EXAMPLE, Scorer, create_app, load_release
from credit_risk.data import INPUTS


@pytest.fixture
def client():
    class Fixed:
        classes_ = (1, 0)

        def predict_proba(self, x):
            assert list(x) == INPUTS
            return np.array([[0.25, 0.75]])

    loader = Mock(return_value=Scorer(Fixed(), 0.25, "fixture"))
    with TestClient(create_app(loader)) as c:
        yield c
    loader.assert_called_once_with()


def test_health_and_schema(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "fixture"}
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()["components"]["schemas"]["History"]
    assert spec["required"] == INPUTS and spec["additionalProperties"] is False
    assert spec["examples"] == [EXAMPLE]


def test_inclusive_cut_and_signed_bills(client):
    data = {**EXAMPLE, "PAY_0": -2, "PAY_6": 9, "BILL_AMT2": -25}
    response = client.post("/predict", json=data)
    assert response.json() == {
        "probability_default": 0.25,
        "risk_flag": True,
        "threshold": 0.25,
        "model_version": "fixture",
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("PAY_0", -3),
        ("PAY_6", 10),
        ("PAY_3", 1.5),
        ("LIMIT_BAL", 0),
        ("LIMIT_BAL", -1),
        ("PAY_AMT1", -1),
        ("BILL_AMT1", None),
        ("LIMIT_BAL", "50000"),
        ("PAY_0", True),
        ("ID", 1),
        ("AGE", 30),
        ("default_next_month", 0),
    ],
)
def test_invalid_fields(client, key, value):
    response = client.post("/predict", json={**EXAMPLE, key: value})
    assert response.status_code == 422
    assert "50000" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        "{}",
        "{",
        "[]",
        json.dumps({**EXAMPLE, "PAY_AMT1": float("inf")}),
        json.dumps({**EXAMPLE, "BILL_AMT1": float("nan")}),
    ],
)
def test_bad_json_or_nonfinite(client, body):
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_reject_untrusted_release(tmp_path, monkeypatch):
    unpickle = Mock()
    monkeypatch.setattr("credit_risk.api.joblib.load", unpickle)
    (tmp_path / "manifest.json").write_text("{}")
    with TestClient(create_app(lambda: load_release(tmp_path))) as c:
        for response in (c.get("/health"), c.post("/predict", json=EXAMPLE)):
            assert response.status_code == 503
            assert str(tmp_path) not in response.text
    unpickle.assert_not_called()


def test_failure_redacted():
    model = Mock(classes_=[0, 1])
    model.predict_proba.side_effect = ValueError("private content")
    with TestClient(create_app(lambda: Scorer(model, 0.5, "fixture"))) as c:
        response = c.post("/predict", json=EXAMPLE)
        assert response.status_code == 500
        assert "private" not in response.text
