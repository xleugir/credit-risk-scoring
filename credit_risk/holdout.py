"""One-shot holdout evaluation. No fitting, search or threshold selection."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import xlrd
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from credit_risk.calibration import checked_ids, probability
from credit_risk.costs import relative_reduction
from credit_risk.data import INPUTS, RAW, SHA256, TARGET
from credit_risk.eda import select_rows
from credit_risk.policy import FOLDER, MODEL_HASH, digest
from credit_risk.policy_report import verified_release
from credit_risk.splits import DIRECTORY, SEED, SIZES

TEST_HASH = "3242b1b726f04f0dee8070eda07df3f9d00ed9cc390fb80ae00d2e65a643e949"
OUTPUT = Path("reports/metrics.json")
LOCK = Path("artifacts/holdout-v1.lock")
REPEATS = 2000


def preflight():
    verified_release()
    meta = json.loads((FOLDER / "manifest.json").read_bytes())
    parts = checked_ids()
    splits = json.loads((DIRECTORY / "manifest.json").read_bytes())
    if splits["sha256"]["test.txt"] != TEST_HASH or SIZES["test"] != 6000:
        raise ValueError("Unexpected holdout manifest")
    if meta["python"] != platform.python_version() or any(
        version(k) != v for k, v in meta["packages"].items()
    ):
        raise ValueError("Runtime differs from release")
    raw = (FOLDER / "model.joblib").read_bytes()
    if digest(raw) != MODEL_HASH:
        raise ValueError("Model changed")
    model = joblib.load(BytesIO(raw))
    sigmoid = model.calibrated_classifiers_[0].calibrators[0]
    if not (
        list(model.feature_names_in_) == meta["inputs"] == INPUTS
        and list(model.classes_) == [0, 1]
        and model.estimator.estimator["model"].get_params() == meta["parameters"]
        and model.method == meta["calibration"] == "sigmoid"
        and {"a": sigmoid.a_, "b": sigmoid.b_} == meta["coefficients"]
        and meta["rule"] == "p >= threshold"
        and (meta["fp_cost"], meta["fn_cost"]) == (1, 5)
    ):
        raise ValueError("Pipeline or policy mismatch")
    return model, meta["policy"]["threshold"], set.union(*parts.values())


def verify_ids(raw, used, expected=TEST_HASH, size=6000):
    if digest(raw) != expected:
        raise ValueError("Unexpected holdout hash")
    ids = set(map(int, raw.splitlines()))
    if len(raw.splitlines()) != size or len(ids) != size or ids & used:
        raise ValueError("Duplicate or overlapping holdout IDs")
    return ids


def load_once(used):
    ids = verify_ids((DIRECTORY / "test.txt").read_bytes(), used)
    payload = (RAW / "uci350.xls").read_bytes()
    if digest(payload) != SHA256:
        raise ValueError("Workbook changed")
    with xlrd.open_workbook(file_contents=payload, on_demand=True) as book:
        sheet = book.sheet_by_index(0)
        if sheet.nrows != len(used) + len(ids) + 2:
            raise ValueError("Population size mismatch")
        return select_rows(sheet, ids)


def decision(y, p, cut):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= cut, labels=[0, 1]).ravel())
    if tn + fp + fn + tp != len(y):
        raise ValueError("Incomplete matrix")
    cost = fp + 5 * fn
    return {
        "threshold": cut,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "flag_rate": (tp + fp) / len(y),
        "cost": cost,
        "cost_1000": 1000 * cost / len(y),
    }


def measures(y, p, cut):
    precision, recall, _ = precision_recall_curve(y, p)
    scores = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_trapezoidal": auc(recall, precision),
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
        "mean_pd": float(p.mean()),
        "prevalence": float(y.mean()),
    }
    official = decision(y, p, cut)
    reference = decision(y, p, 0.5)
    delta = reference["cost"] - official["cost"]
    return {
        "scores": scores,
        "official": official,
        "reference": reference,
        "comparison": {
            "cost_reduction": delta,
            "reduction_1000": delta * 1000 / len(y),
            "relative_reduction": relative_reduction(reference["cost"], official["cost"]),
        },
    }


def bootstrap(y, p, cut, repeats):
    rng = np.random.default_rng(SEED)
    samples = {}
    valid = 0
    for _ in range(repeats):
        ix = rng.integers(len(y), size=len(y))
        labels = y[ix]
        if labels.min() == labels.max():
            continue
        valid += 1
        for group, row in measures(labels, p[ix], cut).items():
            for metric, value in row.items():
                if metric != "threshold" and value is not None:
                    samples.setdefault(group, {}).setdefault(metric, []).append(value)
    if not valid:
        raise ValueError("No two-class bootstrap replicates")
    intervals = {
        group: {
            k: {"bounds": np.percentile(v, [2.5, 97.5]).tolist(), "n": len(v)}
            for k, v in row.items()
        }
        for group, row in samples.items()
    }
    return {
        "method": "paired account percentile",
        "seed": SEED,
        "repeats": repeats,
        "two_class_draws": valid,
        "ci95": intervals,
    }


def calibration(y, p):
    # Equal-sized groups of similar scores for an aggregate reliability diagram.
    return [
        {"n": len(ix), "mean_pd": float(p[ix].mean()), "observed": float(y[ix].mean())}
        for ix in np.array_split(np.argsort(p, kind="stable"), min(10, len(y)))
    ]


def evaluate(model, frame, cut, repeats):
    y = frame[TARGET].to_numpy(dtype=int)
    p = probability(model, frame[INPUTS])
    if set(y) != {0, 1} or p.shape != y.shape:
        raise ValueError("Expected aligned binary outcomes and scores")
    return {
        "n": len(y),
        "defaults": int(y.sum()),
        "fp_cost": 1,
        "fn_cost": 5,
        **measures(y, p, cut),
        "bootstrap": bootstrap(y, p, cut, repeats),
        "calibration": calibration(y, p),
    }


def run_once(output, lock, revision, repeats=REPEATS):
    if output.exists() or lock.exists():
        raise FileExistsError("Holdout already opened. Use the aggregate report.")
    model, cut, used = preflight()
    with lock.open("x", encoding="utf-8") as file:
        file.write(revision + "\n")
    result = evaluate(model, load_once(used), cut, repeats)
    result.update(
        split="test",
        model_sha256=MODEL_HASH,
        test_ids_sha256=TEST_HASH,
        evaluation_commit=revision,
        model="Random Forest v1",
        calibration_method="sigmoid",
    )
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)
    print("Aggregate report written to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal", action="store_true")
    args = parser.parse_args()
    if args.unseal:
        subprocess.run(
            [
                "git",
                "diff",
                "--exit-code",
                "HEAD",
                "--",
                "credit_risk",
                "tests",
                "docs/protocol.md",
                "uv.lock",
            ],
            check=True,
        )
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        run_once(OUTPUT, LOCK, head)
    else:
        _, threshold, seen = preflight()
        print("Release verified. Development accounts:", len(seen), "Frozen threshold:", threshold)
