"""Offline tests for fold scoring, candidate selection and model integration."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from credit_risk.benchmark import METRICS, SEED, metrics, pipeline, search, winners
from credit_risk.data import INPUTS


def test_constant_prior_separates_ap_from_linear_interpolation():
    scores = metrics([0, 0, 0, 1], np.full(4, 0.25))
    assert scores == pytest.approx(
        dict.fromkeys(METRICS, 0) | {"roc": 0.5, "ap": 0.25, "pr_auc": 0.625, "brier": 0.1875}
    )


def test_inclusive_threshold_and_brier_sign():
    scores = metrics([0, 1, 1, 0], np.array([0.5, 0.5, 0.1, 0.2]))
    assert scores["precision"] == scores["recall"] == scores["f1"] == 0.5
    assert scores["brier"] == pytest.approx((0.25 + 0.25 + 0.81 + 0.04) / 4)


def test_select_each_family_by_held_fold_auc():
    rows = [
        {"family": name, "cv_mean": {"roc": cv}, "train_mean": {"roc": train}}
        for name, cv, train in [("A", 0.7, 1), ("B", 0.72, 0.8), ("A", 0.76, 0.81)]
    ]
    assert winners(rows) == [rows[2], rows[1]]


def synthetic():
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame(rng.integers(1, 5, size=(80, len(INPUTS))), columns=INPUTS)
    return X, np.tile([0, 0, 0, 1], 20)


def test_search_reports_all_folds_without_refitting():
    X, y = synthetic()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    (row,) = search(X, y, folds, "Prior", None, False, 0, 1)
    assert row["gap"] == 0
    assert row["cv"]["brier"] == [0.1875] * 5
    assert row["cv_mean"]["ap"] == 0.25
    assert row["train_sd"]["roc"] == 0


@pytest.mark.parametrize(
    "name,weight",
    [("Logistic", "balanced"), ("Forest", "balanced"), ("XGBoost", 4), ("LightGBM", 2)],
)
def test_paired_search_space_and_predictions(name, weight):
    if name == "LightGBM":
        pytest.importorskip("lightgbm")
    base = None if weight == "balanced" else 1
    _, a = pipeline(name, base, False)
    pipe, b = pipeline(name, weight, True)
    assert list(ParameterSampler(a, 5, random_state=SEED)) == list(
        ParameterSampler(b, 5, random_state=SEED)
    )
    param = "class_weight" if weight == "balanced" else "scale_pos_weight"
    assert pipe["model"].get_params()[param] == weight
    X, y = synthetic()
    pipe.set_params(**next(iter(ParameterSampler(b, 5, random_state=SEED))))
    pipe.fit(X.iloc[:60], y[:60])
    p = pipe.predict_proba(X.iloc[60:])
    assert p.shape == (20, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)


def test_paired_contrasts_exclude_reference_and_hold_other_factors_fixed():
    from credit_risk.benchmark_report import paired_changes

    frame = pd.DataFrame(
        [
            {
                "Model": "Forest",
                "Features": features,
                "Weight": weight,
                "Draw": draw,
                **dict.fromkeys(METRICS, score),
            }
            for features, weight, draw, score in [
                ("Raw", "None", 0, 0.1),
                ("Raw", "None", 1, 0.6),
                ("Enriched", "None", 1, 0.7),
                ("Raw", "balanced", 1, 0.8),
                ("Enriched", "balanced", 1, 0.84),
            ]
        ]
    )
    delta = paired_changes(frame).set_index("Change")
    assert delta.loc["Enriched", "roc"] == pytest.approx(0.07)
    assert delta.loc["balanced", "roc"] == pytest.approx(0.17)
    assert delta.Pairs.tolist() == [2, 2]
    with pytest.raises(ValueError, match="Unmatched"):
        paired_changes(frame.drop(index=1))


def test_report_rejects_missing_folds_and_repeated_candidates():
    from credit_risk.benchmark_report import validate_scores

    row = {
        "family": "Prior",
        "weight": None,
        "enriched": False,
        "draw": 0,
        "params": {},
        "gap": 0.0,
    }
    for side in ["cv", "train"]:
        row[side] = {m: [0.5] * 5 for m in METRICS}
        row[side + "_mean"] = dict.fromkeys(METRICS, 0.5)
        row[side + "_sd"] = dict.fromkeys(METRICS, 0.0)
    with pytest.raises(ValueError, match="Incomplete search"):
        validate_scores([row])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_scores([row, row])
    row["cv"]["roc"].pop()
    with pytest.raises(ValueError, match="Invalid fold"):
        validate_scores([row])
