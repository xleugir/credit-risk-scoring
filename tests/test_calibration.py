"""Offline checks for partition gates, frozen pipelines and calibration scoring."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.frozen import FrozenEstimator

from credit_risk import calibration as cal
from credit_risk.data import INPUTS, TARGET


def test_partition_gate(tmp_path, monkeypatch):
    sizes = {"train": 2, "calibration": 2, "validation": 2}
    monkeypatch.setattr(cal, "SIZES", sizes)
    for overlap in (False, True):
        hashes = {}
        for i, name in enumerate(sizes):
            raw = f"{2 * i}\n{2 * i + 1}\n".encode()
            if overlap and name == "validation":
                raw = b"3\n4\n"
            hashes[name] = hashlib.sha256(raw).hexdigest()
            (tmp_path / f"{name}.txt").write_bytes(raw)
        monkeypatch.setattr(cal, "DIGESTS", hashes)
        manifest = {
            "workbook_sha256": cal.SHA256,
            "sizes": sizes,
            "seed": 42,
            "sha256": {f"{k}.txt": v for k, v in hashes.items()},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        if overlap:
            with pytest.raises(ValueError, match="overlap"):
                cal.checked_ids(tmp_path)
        else:
            assert cal.checked_ids(tmp_path)["validation"] == {4, 5}
            (tmp_path / "calibration.txt").write_bytes(b"6\n7\n")
            with pytest.raises(ValueError, match="digest"):
                cal.checked_ids(tmp_path)


def test_select_full_precision_and_tie_break():
    rows = [{"brier": 0.130002, "roc": 0.9}, {"brier": 0.130001, "roc": 0.8}]
    assert cal.select(rows) is rows[1]
    rows[0]["brier"] = 0.130001
    assert cal.select(rows) is rows[0]


def test_metrics_and_bin_endpoints():
    p = np.repeat([0.0, 0.1, 0.5, 1.0], [32, 33, 30, 5])
    y = np.repeat([0, 1], [65, 35])
    report = cal.evaluate(y, p)
    assert report["roc"] == report["ap"] == 1
    assert report["brier"] == pytest.approx((33 * 0.01 + 30 * 0.25) / 100)
    assert report["log_loss"] == pytest.approx(-(33 * np.log(0.9) + 30 * np.log(0.5)) / 100)
    assert [b["n"] for b in report["bins"]] == [32, 33, 35]
    assert report["bins"][-1]["observed"] == 1


def test_extreme_wrong_predictions():
    report = cal.evaluate([0, 1], np.array([1.0, 0.0]))
    assert report["brier"] == 1 and np.isfinite(report["log_loss"])
    assert report["log_loss"] > 30


def frame(offset):
    data = pd.DataFrame(np.ones((60, len(INPUTS))), columns=INPUTS)
    data["LIMIT_BAL"] = np.arange(60) + offset
    data[TARGET] = np.tile([0, 0, 1], 20)
    return data


def test_calibrators_reuse_frozen_model(tmp_path):
    train, calibration = frame(10), frame(1000)
    spec = {"family": "Logistic", "weight": None, "enriched": True, "params": {}}
    models = cal.variants(spec, train, calibration)
    assert set(models) == {"raw", "sigmoid", "isotonic"}
    for method in ["sigmoid", "isotonic"]:
        model = models[method]
        assert isinstance(model.estimator, FrozenEstimator)
        assert model.estimator.estimator is models["raw"]
        assert len(model.calibrated_classifiers_) == 1
        numeric = model.estimator.estimator["columns"].named_transformers_["numeric"]
        assert numeric["scale"].mean_[0] == train.LIMIT_BAL.mean()
        cal.persist(model, {"family": "Logistic", "method": method}, train[INPUTS], tmp_path)
        meta = json.loads((tmp_path / "selection.json").read_text())
        assert (
            meta["sha256"]
            == hashlib.sha256((tmp_path / "selected.joblib").read_bytes()).hexdigest()
        )


def test_prior_remains_raw():
    spec = {"family": "Prior", "weight": None, "enriched": False, "params": {}}
    models = cal.variants(spec, frame(1), None)
    assert list(models) == ["raw"]
    np.testing.assert_allclose(cal.probability(models["raw"], frame(20)[INPUTS]), 1 / 3)
