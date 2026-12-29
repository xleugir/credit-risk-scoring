"""Recheck the private attribution cache against the frozen pipeline before plotting."""

import joblib
import numpy as np
import pandas as pd

from credit_risk.audit import audit
from credit_risk.calibration import probability
from credit_risk.data import INPUTS, TARGET
from credit_risk.eda import load_training
from credit_risk.explain import BACKGROUND, LOCAL, SEED, check, inputs, synthetic
from credit_risk.explain_plots import render
from credit_risk.policy import FOLDER, REPORT, validation
from credit_risk.policy_report import verified_release


def main():
    _, tables = verified_release()
    model = joblib.load(FOLDER / "model.joblib")
    frame = validation()
    background = load_training()[INPUTS].sample(BACKGROUND, random_state=SEED).astype(float)
    sample = pd.concat([inputs(frame), synthetic()], ignore_index=True)
    with np.load(LOCAL / "private.npz") as cache:
        values, base = cache["values"], cache["base"]
    if values.shape != sample.shape or base.shape != (len(sample),):
        raise ValueError("Unexpected explanation dimensions")
    error = check(values, base, probability(model, sample), probability(model, background).mean())
    print("Maximum error", error, "Baseline", base.mean())
    print(
        "Synthetic contributions (pp)", pd.DataFrame(values[-2:] * 100, columns=INPUTS).T.round(3)
    )
    p = probability(model, frame[INPUTS])
    official = tables["official"]
    threshold = official["threshold"]
    flags = p >= threshold
    for key, actual, flag in [("tp", 1, True), ("fp", 0, True), ("tn", 0, False), ("fn", 1, False)]:
        if ((frame[TARGET] == actual) & (flags == flag)).sum() != official[key]:
            raise ValueError("Validation counts differ from the frozen policy")
    REPORT.with_name("audit.md").write_text(audit(frame, p, threshold), encoding="utf-8")
    render(sample, values, base, LOCAL)


if __name__ == "__main__":
    main()
