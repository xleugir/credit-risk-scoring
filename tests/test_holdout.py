"""Synthetic-only tests for the one-shot holdout procedure."""

import json

import numpy as np
import pandas as pd
import pytest

from credit_risk import holdout as h
from credit_risk.holdout_report import render


def test_known_ranking_and_costs():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.6, 0.8])
    r = h.measures(y, p, 0.4)
    assert r["scores"]["roc_auc"] == 0.75
    assert r["scores"]["average_precision"] == pytest.approx(5 / 6)
    assert r["scores"]["pr_auc_trapezoidal"] == pytest.approx(19 / 24)
    assert r["scores"]["brier"] == pytest.approx(0.77 / 4)
    assert r["scores"]["log_loss"] == pytest.approx(-np.log([0.9, 0.4, 0.4, 0.8]).mean())
    assert r["official"]["cost"] == 1 and r["reference"]["cost"] == 6
    assert r["official"]["cost_1000"] == 250
    assert r["official"]["f1"] == 0.8
    assert r["comparison"]["relative_reduction"] == pytest.approx(5 / 6)


def test_empty_alerts_and_zero_reference():
    r = h.measures(np.array([0, 1]), np.array([0.1, 0.5]), 0.6)
    assert r["reference"]["tp"] == 1
    assert r["official"]["precision"] is None
    assert r["comparison"]["relative_reduction"] is None


@pytest.mark.parametrize("raw", [b"1\n2", b"2\n2", b"2\n3\n4"])
def test_partition_rejection(raw):
    with pytest.raises(ValueError):
        h.verify_ids(raw, {1}, h.digest(raw), 2)


def test_digest_and_valid_split():
    raw = b"2\n3"
    assert h.verify_ids(raw, {1}, h.digest(raw), 2) == {2, 3}
    with pytest.raises(ValueError):
        h.verify_ids(raw, {1}, "invalid", 2)


def test_paired_resampling():
    y = np.array([0, 1] * 20)
    p = np.array([0.6, 0.7] * 20)
    a = h.bootstrap(y, p, 0.5, 12)
    assert a == h.bootstrap(y, p, 0.5, 12)
    assert a["ci95"]["comparison"]["cost_reduction"]["bounds"] == [0, 0]


def test_synthetic_run_and_replay_guard(tmp_path, monkeypatch):
    class Fixed:
        classes_ = (1, 0)
        calls = 0

        def predict_proba(self, x):
            assert list(x) == h.INPUTS
            self.calls += 1
            return np.tile([[0.1, 0.9], [0.7, 0.3], [0.3, 0.7], [0.6, 0.4]], (10, 1))

    model = Fixed()
    frame = pd.DataFrame(1, index=range(40), columns=h.INPUTS)
    frame[h.TARGET] = [0, 1] * 20
    monkeypatch.setattr(h, "preflight", lambda: (model, 0.2, {1}))
    monkeypatch.setattr(h, "load_once", lambda used: frame)
    out, lock = tmp_path / "metrics.json", tmp_path / "lock"
    h.run_once(out, lock, "fixture", 10)
    r = json.loads(out.read_bytes())
    assert r["official"]["tp"] == 20
    assert sum(x["n"] for x in r["calibration"]) == 40
    render(r, tmp_path)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 2
    assert (tmp_path / "holdout.md").exists()
    with pytest.raises(FileExistsError):
        h.run_once(out, lock, "fixture", 10)
    assert model.calls == 1
