"""Generate a private, versioned PBIP from the verified validation release."""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from credit_risk.calibration import probability
from credit_risk.data import INPUTS, TARGET
from credit_risk.policy import FOLDER, dashboard, digest, validation
from credit_risk.policy_report import verified_release
from credit_risk.powerbi import export_validation

ROOT = Path("artifacts/bi")


def reconcile(folder, frozen):
    for name in ("Bands", "Curve", "checks"):
        with (folder / f"{name}.csv").open(encoding="utf-8") as file:
            rows = list(csv.reader(file))[1:]
        np.testing.assert_array_equal(np.asarray(rows, dtype=float), frozen[name])


def build(output):
    report, frozen = verified_release()
    frame = validation()
    model = joblib.load(FOLDER / "model.joblib")
    y = frame[TARGET].to_numpy(dtype=int)
    p = probability(model, frame[INPUTS])
    actual = dashboard(y, p, report)
    if json.loads(json.dumps(actual)) != frozen:
        raise ValueError("Recomputed aggregates differ from the frozen policy")
    project = export_validation(y, p, split="validation", output=output)
    reconcile(output, frozen)
    official = frozen["official"]
    model_file = output / "Risk.SemanticModel/model.bim"
    bim = json.loads(model_file.read_bytes())
    banner = next(
        m for t in bim["model"]["tables"] for m in t["measures"] if m["name"] == "Snapshot"
    )
    banner["expression"] = (
        '"VALIDATION   /   3,000 accounts   •   Taiwan 2005   /   RF + sigmoid v1   •   '
        f'Frozen policy   {official["threshold"]:.6%}   |   1:5   |   {official["cost"]:,} units"'
    )
    model_file.write_text(json.dumps(bim, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        k: frozen[k]
        for k in ("split", "model_sha256", "validation_sha256", "official", "fp_cost", "fn_cost")
    }
    manifest.update(
        created_utc=datetime.now(UTC).isoformat(),
        version=FOLDER.name,
        accounts=len(y),
        defaults=int(y.sum()),
        rate=y.mean(),
        mean_pd=p.mean(),
        brier=np.mean((p - y) ** 2),
        model_bim_sha256=digest(model_file.read_bytes()),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(project, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="v1")
    name = parser.parse_args().name
    if not name.replace("-", "").isalnum() or len(name) > 16:
        parser.error("Use a short alphanumeric snapshot name")
    build(ROOT / name)
