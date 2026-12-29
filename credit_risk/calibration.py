"""Fit once on train, calibrate frozen predictors, then select on validation."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import xlrd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from credit_risk.benchmark import OUTPUT, pipeline, winners
from credit_risk.data import INPUTS, RAW, SHA256, TARGET
from credit_risk.eda import TRAIN_HASH, select_rows
from credit_risk.splits import DIRECTORY, SEED, SIZES

DIGESTS = {
    "train": TRAIN_HASH,
    "calibration": "ad0824fa81a91a1a7f231424ed45218da1aedd177b9cb0218d616f3456c16ea8",
    "validation": "02c9f09446adda7e3690d7e54f137105e73b6d1e7576e82d4c33458597480427",
}
RESULTS = Path("reports/calibration.json")
LOCAL = Path("artifacts/calibration")


def checked_ids(folder=DIRECTORY):
    meta = json.loads((folder / "manifest.json").read_bytes())
    if meta["workbook_sha256"] != SHA256 or meta["seed"] != SEED or meta["sizes"] != SIZES:
        raise ValueError("Unexpected split metadata")
    seen = set()
    parts = {}
    for name, digest in DIGESTS.items():
        file = f"{name}.txt"
        raw = (folder / file).read_bytes()
        if meta["sha256"][file] != digest or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} digest")
        ids = set(map(int, raw.splitlines()))
        if len(ids) != SIZES[name] or len(raw.splitlines()) != len(ids) or seen & ids:
            raise ValueError("Invalid size or overlapping client IDs")
        seen.update(ids)
        parts[name] = ids
    return parts


def partitions():
    parts = checked_ids()
    payload = (RAW / "uci350.xls").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Workbook digest mismatch")
    with xlrd.open_workbook(file_contents=payload, on_demand=True) as book:
        sheet = book.sheet_by_index(0)
        return {name: select_rows(sheet, ids)[[*INPUTS, TARGET]] for name, ids in parts.items()}


def candidates():
    data = json.loads(OUTPUT.read_bytes())
    if data["training_hash"] != TRAIN_HASH or data["seed"] != SEED or data["n"] != SIZES["train"]:
        raise ValueError("Unexpected training source")
    from credit_risk.benchmark_report import validate_scores

    validate_scores(data["runs"])
    return [
        {k: r[k] for k in ("family", "weight", "enriched", "params")} for r in winners(data["runs"])
    ]


def probability(model, X):
    p = model.predict_proba(X)[:, list(model.classes_).index(1)].astype(float)
    if not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    return p


def variants(spec, train, calibration):
    name = spec["family"]
    base, _ = pipeline(name, spec["weight"], spec["enriched"])
    base.set_params(**{"model__" + k: v for k, v in spec["params"].items()})
    base.fit(train[INPUTS], train[TARGET])
    fitted = {"raw": base}
    if name != "Prior":
        X = calibration[INPUTS]
        before = probability(base, X)
        for method in ("sigmoid", "isotonic"):
            calibrated = CalibratedClassifierCV(
                FrozenEstimator(base), method=method, ensemble=False
            )
            fitted[method] = calibrated.fit(X, calibration[TARGET])
            np.testing.assert_array_equal(before, probability(base, X))
    return fitted


def reliability(y, p):
    """Fixed ten-point bins, merging sparse neighbors for aggregate reporting."""
    groups = []
    pending = []
    for i in range(10):
        pending.extend(np.flatnonzero(np.minimum((p * 10).astype(int), 9) == i))
        if len(pending) >= 30:
            groups.append(pending)
            pending = []
    if pending:
        if groups:
            groups[-1].extend(pending)
        else:
            groups.append(pending)
    return [
        {"n": len(g), "predicted": float(p[g].mean()), "observed": float(y[g].mean())}
        for g in groups
    ]


def evaluate(y, p):
    y = np.asarray(y, dtype=int)
    return {
        "brier": float(brier_score_loss(y, p)),
        "roc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_pd": float(p.mean()),
        "bins": reliability(y, p),
    }


def select(rows):
    return min(rows, key=lambda r: (r["brier"], -r["roc"]))


def persist(model, selected, X, folder=LOCAL):
    """Keep the exact selected object locally and check prediction parity."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "selected.joblib"
    joblib.dump(model, file, compress=3)
    np.testing.assert_array_equal(probability(model, X), probability(joblib.load(file), X))
    meta = {
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "splits": DIGESTS,
        "family": selected["family"],
        "method": selected["method"],
    }
    (folder / "selection.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main():
    specs = candidates()
    frames = partitions()
    fitted = {}
    with threadpool_limits(limits=1):
        for spec in specs:
            name = spec["family"]
            for method, model in variants(spec, frames["train"], frames["calibration"]).items():
                fitted[name, method] = model
            print("Fitted", name, flush=True)
        X = frames["validation"][INPUTS]
        y = frames["validation"][TARGET]
        rows = [
            {"family": name, "method": method, **evaluate(y, probability(model, X))}
            for (name, method), model in fitted.items()
        ]
        best = select(rows)
        key = best["family"], best["method"]
        persist(fitted[key], best, X)
        if key[0] == "Prior":
            other = select([r for r in rows if r["family"] != "Prior"])
            persist(fitted[other["family"], other["method"]], other, X, LOCAL / "explanatory")
    result = {
        "n": len(y),
        "defaults": int(y.sum()),
        "candidates": specs,
        "selected": list(key),
        "scores": rows,
    }
    RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Selected", key)


if __name__ == "__main__":
    main()
