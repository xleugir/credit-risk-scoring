"""Freeze a validation-only decision policy and prepare local Power BI aggregates."""

import hashlib
import json
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import xlrd
from sklearn.metrics import confusion_matrix

from credit_risk.calibration import DIGESTS, LOCAL, RESULTS, checked_ids, probability
from credit_risk.costs import at_threshold, optimal, relative_reduction, sweep
from credit_risk.data import INPUTS, RAW, SHA256, TARGET
from credit_risk.eda import select_rows
from credit_risk.powerbi import aggregate

MODEL_HASH = "e3f3fe820f5fb5e9264c7749a2020a43cc4c22d1d46d54d47929dc5971d23c90"
FOLDER = Path("artifacts/policy/v1")
REPORT = Path("reports/policy.json")
WEIGHTS = (2, 5, 10)
PRIMARY = 5


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def verified_model(folder=LOCAL):
    meta = json.loads((folder / "selection.json").read_bytes())
    payload = (folder / "selected.joblib").read_bytes()
    if (
        meta != {"family": "Forest", "method": "sigmoid", "sha256": MODEL_HASH, "splits": DIGESTS}
        or digest(payload) != MODEL_HASH
    ):
        raise ValueError("Untrusted selection or model digest")
    return payload


def validation():
    ids = checked_ids()["validation"]
    payload = (RAW / "uci350.xls").read_bytes()
    if digest(payload) != SHA256:
        raise ValueError("Workbook digest mismatch")
    with xlrd.open_workbook(file_contents=payload, on_demand=True) as book:
        return select_rows(book.sheet_by_index(0), ids)


def scenario(y, p, points, weight):
    ref = at_threshold(y, p, 0.5)
    best = optimal(points, 1, weight)
    rules = {
        "optimal": best,
        "reference": ref,
        "theory": at_threshold(y, p, 1 / (1 + weight)),
        "always": points[-1],
        "never": points[0],
    }
    for rule in rules.values():
        flags = [int(rule.flagged(v)) for v in p]
        counts = confusion_matrix(y, flags, labels=[0, 1]).ravel()
        np.testing.assert_array_equal(counts, [rule.tn, rule.fp, rule.fn, rule.tp])
    return {
        "fn_cost": weight,
        "relative_reduction": relative_reduction(ref.cost(1, weight), best.cost(1, weight)),
        "ties": sum(r.cost(1, weight) == best.cost(1, weight) for r in points[:-1]),
        **{name: r.summary(weight) for name, r in rules.items()},
    }


def evaluate(y, p):
    points = list(sweep(y, p))
    cases = [scenario(y, p, points, w) for w in WEIGHTS]
    return {
        "split": "validation",
        "n": len(y),
        "defaults": int(sum(y)),
        "distinct_scores": len(points) - 2,
        "fp_cost": 1,
        "primary_fn_cost": PRIMARY,
        "scenarios": cases,
    }


def dashboard(y, p, report):
    tables = aggregate(y, p)
    checks = []
    for cut, fp, fn, tp, tn in tables["Curve"]:
        matrix = confusion_matrix(y, np.asarray(p) >= cut / 100, labels=[0, 1])
        np.testing.assert_array_equal(matrix, [[tn, fp], [fn, tp]])
        for w in WEIGHTS:
            loss = fp + w * fn
            checks.append([cut, w, fp, fn, tp, tn, loss, 1000 * loss / len(y)])
    return {
        "split": "validation",
        "model_sha256": MODEL_HASH,
        "validation_sha256": DIGESTS["validation"],
        "official": next(c["optimal"] for c in report["scenarios"] if c["fn_cost"] == PRIMARY),
        "fp_cost": 1,
        "fn_cost": PRIMARY,
        **tables,
        "checks": checks,
    }


def encode(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def freeze(folder, files):
    """Refuse to replace an existing release with different bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        path = folder / name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Frozen file differs: {name}")
    for name, payload in files.items():
        path = folder / name
        if not path.exists():
            with path.open("xb") as file:
                file.write(payload)
        if path.read_bytes() != payload:
            raise OSError("Snapshot verification failed")


def main():
    payload = verified_model()
    frame = validation()
    model = joblib.load(BytesIO(payload))
    y = frame[TARGET].to_numpy(dtype=int)
    p = probability(model, frame[INPUTS])
    prior = json.loads(RESULTS.read_bytes())
    if (
        prior["selected"] != ["Forest", "sigmoid"]
        or len(y) != prior["n"]
        or y.sum() != prior["defaults"]
    ):
        raise ValueError("Selection mismatch")
    score = next(r for r in prior["scores"] if [r["family"], r["method"]] == prior["selected"])
    np.testing.assert_allclose(
        [p.mean(), np.mean((p - y) ** 2)], [score["mean_pd"], score["brier"]], rtol=0, atol=1e-14
    )
    report = evaluate(y.tolist(), p.tolist())
    tables = dashboard(y.tolist(), p.tolist(), report)
    config = next(c for c in prior["candidates"] if c["family"] == "Forest")
    packages = ["scikit-learn", "numpy", "pandas", "scipy", "joblib"]
    sigmoid = model.calibrated_classifiers_[0].calibrators[0]
    manifest = {
        "version": "v1",
        "model_sha256": MODEL_HASH,
        "splits": DIGESTS,
        "workbook_sha256": SHA256,
        "pipeline": config,
        "calibration": "sigmoid",
        "coefficients": {"a": float(sigmoid.a_), "b": float(sigmoid.b_)},
        "inputs": INPUTS,
        "parameters": model.estimator.estimator["model"].get_params(),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in packages},
        "lock_sha256": digest(Path("uv.lock").read_bytes()),
        "code": {
            f: digest(Path("credit_risk", f).read_bytes().replace(b"\r\n", b"\n"))
            for f in ["features.py", "preprocessing.py", "costs.py", "policy.py"]
        },
        "policy": tables["official"],
        "rule": "p >= threshold",
        "fp_cost": 1,
        "fn_cost": PRIMARY,
        "tie_break": "largest threshold",
        "dashboard_sha256": digest(encode(tables)),
        "report_sha256": digest(encode(report)),
    }
    freeze(
        FOLDER,
        {
            "model.joblib": payload,
            "dashboard.json": encode(tables),
            "manifest.json": encode(manifest),
        },
    )
    REPORT.write_bytes(encode(report))
    print("Frozen policy", manifest["policy"])


if __name__ == "__main__":
    main()
