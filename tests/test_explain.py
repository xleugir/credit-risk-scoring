"""Offline checks for calibrated attribution and subgroup aggregation."""

import numpy as np
import pandas as pd
import pytest
import shap

from credit_risk.audit import groups, metrics
from credit_risk.data import INPUTS
from credit_risk.explain import check, predictor, synthetic


class Example:
    classes_ = (1, 0)

    def predict_proba(self, frame):
        assert list(frame) == INPUTS
        p = 0.1 + frame.PAY_0.gt(0) * 0.4 + frame.LIMIT_BAL.lt(100000) * 0.2
        return np.column_stack([p, 1 - p])


def test_class_order_and_additivity():
    x = synthetic().to_numpy()
    predict = predictor(Example())
    np.testing.assert_allclose(predict(x), [0.1, 0.7])
    result = shap.PermutationExplainer(predict, x[:1], seed=42)(x[1:], max_evals=39)
    assert check(result.values, result.base_values, predict(x[1:]), 0.1) < 1e-10
    expected = np.zeros(19)
    expected[:2] = [0.2, 0.4]
    np.testing.assert_allclose(result.values[0], expected, atol=1e-12)


@pytest.mark.parametrize("base,delta", [(0.2, 0), (0.1, 0.2), (0.1, np.nan)])
def test_wrong_explanation_rejected(base, delta):
    with pytest.raises((AssertionError, ValueError)):
        check(np.array([[delta]]), np.array([base]), np.array([0.1]), 0.1)


def test_audit_denominators_and_inclusive_threshold():
    y = [1] * 30 + [0] * 60
    p = [0.5] * 15 + [0] * 15 + [0.5] * 12 + [0] * 48
    n, bad, rate, recall, fpr, brier = metrics(y, p, 0.5)
    assert (n, bad, rate) == (90, 30, "33.3%")
    assert recall.startswith("50.0%")
    assert fpr.startswith("20.0%")
    assert brier == f"{(27 * 0.25 + 15) / 90:.4f}"


@pytest.mark.parametrize("n,m", [(29, 100), (100, 29), (100, 0)])
def test_small_denominator_suppressed(n, m):
    assert metrics([1] * n + [0] * m, [0.2] * (n + m), 0.5) is None


def test_age_boundaries_and_undocumented_codes():
    frame = pd.DataFrame(
        {
            "AGE": [29, 30, 40, 50],
            "EDUCATION": [1, 4, 5, 0],
            "SEX": [1, 2, 1, 2],
            "MARRIAGE": [0, 1, 2, 3],
        }
    )
    labels = groups(frame)
    assert labels["Age"].tolist() == ["Under 30", "30-39", "40-49", "50+"]
    assert labels["Education"].tolist()[-2:] == ["Unknown", "Unknown"]
    assert labels["Marriage"].iloc[0] == "Unknown"
    assert not set(frame).intersection(synthetic().columns)
