"""Compare two representations with one fixed training-only diagnostic."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_risk.data import INPUTS, TARGET
from credit_risk.eda import load_training
from credit_risk.preprocessing import build_pipeline


def check_fold(X, y, train, held, enriched):
    x_fit, x_check = X.iloc[train], X.iloc[held]
    tree = build_pipeline("tree", enriched=enriched)
    tree.fit(x_fit)
    values = tree.transform(x_check)
    names = tree.get_feature_names_out()
    if not np.isfinite(values).all() or len(set(names)) != values.shape[1]:
        raise ValueError("Invalid tree preprocessing output")

    model = build_pipeline(
        "linear", enriched=enriched, estimator=LogisticRegression(max_iter=1000, random_state=42)
    )
    model.fit(x_fit, y.iloc[train])
    np.testing.assert_array_equal(model[:-1].get_feature_names_out(), names)
    numeric = model["columns"].named_transformers_["numeric"]
    np.testing.assert_allclose(numeric["scale"].mean_[0], x_fit.LIMIT_BAL.mean())
    proba = model.predict_proba(x_check)[:, 1]
    return len(names), roc_auc_score(y.iloc[held], proba)


def main():
    frame = load_training()
    X, y = frame[INPUTS], frame[TARGET]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for i, (train, held) in enumerate(folds.split(X, y), 1):
        row = [check_fold(X, y, train, held, flag) for flag in (False, True)]
        scores.append([s for _, s in row])
        print(f"Fold {i} | raw and enriched (width, ROC-AUC): {row}", flush=True)
    raw, enriched = np.asarray(scores).T
    for name, results in [
        ("raw", raw),
        ("enriched", enriched),
        ("paired difference", enriched - raw),
    ]:
        print(f"{name}: mean {results.mean():.6f}, sample SD {results.std(ddof=1):.6f}")


if __name__ == "__main__":
    main()
