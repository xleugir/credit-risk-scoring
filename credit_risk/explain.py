"""Explain the frozen class-1 probability on raw financial inputs."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from credit_risk.calibration import probability
from credit_risk.data import INPUTS
from credit_risk.eda import load_training
from credit_risk.policy import FOLDER, validation
from credit_risk.policy_report import verified_release
from credit_risk.splits import SEED

LOCAL = Path("artifacts/explain")
SIZE, BACKGROUND, ROUNDS = 240, 40, 6


def synthetic():
    """Two invented repayment histories, newest month first."""
    return pd.DataFrame(
        [
            [150000, *([-1] * 6), *([5000] * 6), *([5000] * 6)],
            [
                50000,
                3,
                2,
                1,
                0,
                0,
                0,
                49000,
                47500,
                46000,
                45000,
                42000,
                40000,
                0,
                0,
                0,
                1500,
                2000,
                2000,
            ],
        ],
        columns=INPUTS,
        dtype=float,
    )


def predictor(model):
    def predict(array):
        return probability(model, pd.DataFrame(array, columns=INPUTS))

    return predict


def check(values, base, expected, reference):
    """Reject explanations in a different output space or with a different baseline."""
    reconstructed = base + values.sum(axis=1)
    if not np.isfinite(values).all() or not np.isfinite(reconstructed).all():
        raise ValueError("Nonfinite contribution")
    np.testing.assert_allclose(base, reference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(reconstructed, expected, atol=1e-10, rtol=0)
    return float(np.max(np.abs(reconstructed - expected)))


def inputs(frame):
    return frame[INPUTS].sample(SIZE, random_state=SEED).astype(float)


def compute():
    verified_release()
    model = joblib.load(FOLDER / "model.joblib")
    frame = validation()
    background = load_training()[INPUTS].sample(BACKGROUND, random_state=SEED).astype(float)
    sample = pd.concat([inputs(frame), synthetic()], ignore_index=True)
    predict = predictor(model)
    np.testing.assert_allclose(
        predict(frame[INPUTS].to_numpy(dtype=float)),
        probability(model, frame[INPUTS]),
        atol=1e-12,
        rtol=0,
    )
    explainer = shap.PermutationExplainer(predict, background.to_numpy(), seed=SEED)
    result = explainer(sample.to_numpy(), max_evals=ROUNDS * (2 * len(INPUTS) + 1), silent=True)
    error = check(
        result.values,
        result.base_values,
        probability(model, sample),
        probability(model, background).mean(),
    )
    LOCAL.mkdir(parents=True, exist_ok=True)
    np.savez(LOCAL / "private.npz", values=result.values, base=result.base_values)
    print("Maximum absolute reconstruction error", error)
    print(pd.Series(abs(result.values[:SIZE]).mean(axis=0) * 100, index=INPUTS).sort_values())


if __name__ == "__main__":
    compute()
