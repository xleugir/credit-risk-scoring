"""Offline decision tests with tied scores, extreme rules and frozen files."""

import json
from itertools import product

import pytest

from credit_risk.costs import Errors, at_threshold, count_errors, optimal, relative_reduction, sweep
from credit_risk.policy import DIGESTS, MODEL_HASH, dashboard, evaluate, freeze, verified_model


def test_manual_tradeoff_and_normalization():
    y = [0, 0, 1, 1]
    p = [0.1, 0.5, 0.3, 0.9]
    r = at_threshold(y, p, 0.5)
    assert (r.tn, r.fp, r.fn, r.tp) == (1, 1, 1, 1)
    assert r.summary(5)["cost_1000"] == 1500
    assert r.summary(5)["precision"] == r.summary(5)["recall"] == r.summary(5)["flag_rate"] == 0.5
    assert Errors(3, 2, 10).cost(1, 5) == 13
    assert relative_reduction(0, 0) is None
    assert relative_reduction(4, 5) == -0.25


def test_ties_move_together_and_break_toward_higher_threshold():
    points = list(sweep([1, 1, 0, 0], [0.9, 0.4, 0.4, 0.4]))
    assert len(points) == 4
    assert points[1].cost(1, 2) == points[2].cost(1, 2) == 2
    assert optimal(points, 1, 2).threshold == 0.9
    assert optimal(points, 1, 5).threshold == 0.4
    assert points[2].flagged(0.4)


def test_extremes_include_probability_one():
    points = list(sweep([0, 0], [1.0, 0.0]))
    assert points[0].policy == "never" and not points[0].flagged(1.0)
    assert points[1].threshold == 1 and points[1].flagged(1.0)
    assert points[-1].policy == "always" and points[-1].flagged(0)
    assert points[0].summary(2)["precision"] is None
    assert points[0].summary(2)["recall"] is None
    assert optimal(points).policy == "never"


def test_exhaustive_small_samples():
    for y in product([0, 1], repeat=4):
        for p in product([0.0, 0.5, 1.0], repeat=4):
            rules = list(sweep(y, p))
            for r in rules[1:-1]:
                assert r == at_threshold(y, p, r.threshold)
            for w in [2, 5, 10]:
                costs = [count_errors(y, p, t).cost(1, w) for t in set(p)]
                assert optimal(rules, 1, w).cost(1, w) == min([*costs, w * sum(y)])


@pytest.mark.parametrize(
    "y,p", [([], []), ([1], []), ([0], [float("nan")]), ([2], [0.5]), ([1], [1.01])]
)
def test_bad_inputs(y, p):
    with pytest.raises(ValueError):
        list(sweep(y, p))


def test_grid_preserves_exact_cut():
    y, p = [0, 0, 1, 1], [0.0, 0.3, 0.305, 1.0]
    report = evaluate(y, p)
    tables = dashboard(y, p, report)
    assert tables["official"]["threshold"] == 0.305
    assert len(tables["checks"]) == 303
    assert sum(row[1] for row in tables["Bands"]) == 4
    assert tables["Curve"][30] == (30, 1, 0, 2, 1)
    assert tables["Curve"][100] == (100, 0, 1, 1, 2)


def test_integrity_before_loading_and_no_overwrite(tmp_path):
    meta = {"family": "Forest", "method": "sigmoid", "sha256": MODEL_HASH, "splits": DIGESTS}
    files = {"selection.json": json.dumps(meta).encode(), "selected.joblib": b"invalid"}
    freeze(tmp_path, files)
    freeze(tmp_path, files)
    with pytest.raises(ValueError, match="Untrusted"):
        verified_model(tmp_path)
    with pytest.raises(ValueError, match="differs"):
        freeze(tmp_path, {"selected.joblib": b"replacement"})
    assert (tmp_path / "selected.joblib").read_bytes() == b"invalid"


def test_changed_manifest_is_rejected(tmp_path):
    from credit_risk.policy_report import verified_release

    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest mismatch"):
        verified_release(tmp_path)
