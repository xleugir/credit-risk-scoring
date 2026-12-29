"""Descriptive performance audit at one common frozen threshold."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from credit_risk.data import TARGET


def groups(frame):
    return {
        "Sex": frame.SEX.map({1: "Male", 2: "Female"}),
        "Age": pd.cut(
            frame.AGE.astype(float),
            [-np.inf, 30, 40, 50, np.inf],
            labels=["Under 30", "30-39", "40-49", "50+"],
            right=False,
        ),
        "Education": frame.EDUCATION.map(
            {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
        ).fillna("Unknown"),
        "Marriage": frame.MARRIAGE.map({1: "Married", 2: "Single", 3: "Other"}).fillna("Unknown"),
    }


def interval(flags):
    ci = binomtest(int(flags.sum()), len(flags)).proportion_ci(method="wilson")
    return f"{flags.mean():.1%} [{ci.low:.1%}, {ci.high:.1%}]"


def metrics(y, p, threshold):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    default = y == 1
    flags = p >= threshold
    if min(default.sum(), (~default).sum()) < 30:
        return None
    return (
        len(y),
        int(default.sum()),
        f"{default.mean():.1%}",
        interval(flags[default]),
        interval(flags[~default]),
        f"{np.mean((y - p) ** 2):.4f}",
    )


def audit(frame, p, threshold):
    lines = [
        "# Validation audit at the frozen threshold",
        "",
        f"Common threshold {threshold:.8%}. Brackets give marginal 95% Wilson intervals.",
        "Rows require at least 30 defaults and 30 non-defaults. Each dimension is separate.",
        "",
        "| Dimension | Group | N | Defaults | Rate | Recall | False positive rate | Brier |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for field, labels in {
        "Portfolio": pd.Series("All", index=frame.index),
        **groups(frame),
    }.items():
        if labels.isna().any():
            raise ValueError("Unassigned audit category")
        for group, indices in frame.groupby(labels, observed=True).indices.items():
            row = metrics(frame[TARGET].iloc[indices], p[indices], threshold)
            if row:
                lines.append("| " + " | ".join(map(str, [field, group, *row])) + " |")
    return "\n".join(lines) + "\n"
