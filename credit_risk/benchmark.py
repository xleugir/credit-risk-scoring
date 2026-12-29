"""Training-only paired randomized searches for UCI 350."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import parallel_config
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from credit_risk.data import INPUTS, TARGET
from credit_risk.eda import TRAIN_HASH, load_training
from credit_risk.preprocessing import build_pipeline

SEED = 42
OUTPUT = Path("reports/benchmark.json")
METRICS = ("roc", "ap", "pr_auc", "precision", "recall", "f1", "brier")


def metrics(y, p):
    """Report unweighted metrics in natural units, including positive Brier loss."""
    prec, rec, _ = precision_recall_curve(y, p)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p >= 0.5, average="binary", zero_division=0
    )
    return {
        "roc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "pr_auc": auc(rec, prec),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier_score_loss(y, p),
    }


def score(estimator, X, y):
    positive = list(estimator.classes_).index(1)
    return metrics(y, estimator.predict_proba(X)[:, positive])


def model_spec(name, weight):
    common = {"random_state": SEED, "n_jobs": 1}
    if name == "Prior":
        return DummyClassifier(strategy="prior"), {}
    if name == "Logistic":
        return LogisticRegression(max_iter=1500, random_state=SEED, class_weight=weight), {
            "alpha": [10000.0, 1000.0, 200.0, 100.0, 20.0, 10.0, 4.0, 2.0, 0.5, 0.2, 0.1]
        }
    if name == "Forest":
        return RandomForestClassifier(**common, class_weight=weight), {
            "max_depth": [5, 8, 12, 16, None],
            "min_samples_leaf": [1, 5, 15, 40, 80],
            "n_estimators": [80, 120, 180],
            "max_features": ["sqrt", 0.3],
        }
    grid = {
        "learning_rate": [0.025, 0.05, 0.1, 0.15],
        "n_estimators": [60, 120, 200],
        "max_depth": [2, 3, 4, 6],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "reg_lambda": [1.0, 5.0, 15.0],
    }
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **common, objective="binary:logistic", tree_method="hist", scale_pos_weight=weight
        ), grid
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            **common, objective="binary", verbosity=-1, subsample_freq=1, scale_pos_weight=weight
        ), {**grid, "num_leaves": [7, 15, 31], "min_child_samples": [20, 60, 120]}
    raise ValueError("Unknown model family")


def pipeline(name, weight, enriched):
    estimator, space = model_spec(name, weight)
    pipe = build_pipeline(
        "linear" if name == "Logistic" else "tree", enriched=enriched, estimator=estimator
    )
    if name == "LightGBM":
        pipe["columns"].set_output(transform="pandas")
    return pipe, {"model__" + k: v for k, v in space.items()}


def summarize(results, i):
    row = {
        "params": {k.removeprefix("model__"): v for k, v in results["params"][i].items()},
        "fit_seconds": float(results["mean_fit_time"][i]),
        "fit_sd": float(results["std_fit_time"][i]),
    }
    for side, key in [("train", "train"), ("cv", "test")]:
        row[side] = {
            m: [float(results[f"split{j}_{key}_{m}"][i]) for j in range(5)] for m in METRICS
        }
        row[side + "_mean"] = {m: float(np.mean(v)) for m, v in row[side].items()}
        row[side + "_sd"] = {m: float(np.std(v, ddof=1)) for m, v in row[side].items()}
    row["gap"] = row["train_mean"]["roc"] - row["cv_mean"]["roc"]
    return row


def search(X, y, folds, name, weight, enriched, draws, workers):
    pipe, space = pipeline(name, weight, enriched)
    cv = RandomizedSearchCV(
        pipe,
        space if draws else {},
        n_iter=draws or 1,
        scoring=score,
        refit=False,
        return_train_score=True,
        error_score="raise",
        cv=folds,
        n_jobs=workers,
        random_state=SEED,
        pre_dispatch=workers,
    )
    start = perf_counter()
    cv.fit(X, y)
    runs = []
    for i in range(len(cv.cv_results_["params"])):
        row = summarize(cv.cv_results_, i)
        runs.append(
            {
                "family": name,
                "weight": weight,
                "enriched": enriched,
                "draw": i + 1 if draws else 0,
                **row,
            }
        )
    print(name, weight, enriched, draws, round(perf_counter() - start, 1), "s", flush=True)
    return runs


def benchmark(X, y, quick, workers):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    rows = search(X, y, folds, "Prior", None, False, 0, workers)
    for name in ["Logistic", "XGBoost", "LightGBM", "Forest"]:
        weights = [None, "balanced"] if name in ("Logistic", "Forest") else [1, 2, 4]
        rows.extend(search(X, y, folds, name, weights[0], False, 0, workers))
        for enriched in (False, True):
            for weight in weights:
                rows.extend(search(X, y, folds, name, weight, enriched, 1 if quick else 5, workers))
    return rows


def winners(rows):
    best = {}
    for row in rows:
        key = row["family"]
        if key not in best or row["cv_mean"]["roc"] > best[key]["cv_mean"]["roc"]:
            best[key] = row
    return sorted(best.values(), key=lambda r: -r["cv_mean"]["roc"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    frame = load_training()
    if args.quick:
        frame = frame.sample(n=1500, random_state=SEED)
    start = perf_counter()
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        rows = benchmark(frame[INPUTS], frame[TARGET], args.quick, args.workers)
    path = Path("artifacts/quick.json") if args.quick else OUTPUT
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "training_hash": TRAIN_HASH,
        "n": len(frame),
        "seed": SEED,
        "workers": args.workers,
        "seconds": perf_counter() - start,
        "runs": rows,
    }
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for row in winners(rows):
        print(row["family"], row["cv_mean"]["roc"], row["params"])


if __name__ == "__main__":
    main()
