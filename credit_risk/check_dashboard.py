"""Compare Desktop query output with the matching Python snapshot."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path


def divide(num, den):
    return num / den if den else None


def expected(folder):
    def read(name):
        with (folder / f"{name}.csv").open(encoding="utf-8") as file:
            return [list(map(float, row)) for row in list(csv.reader(file))[1:]]

    _, n, bad, scores, errors = map(sum, zip(*read("Bands"), strict=True))
    curve = read("Curve")
    checks = read("checks")
    if len(curve) != 101 or len(checks) != 303:
        raise ValueError("Incomplete grid")
    for i, (k, w, fp, fn, tp, tn, cost, normalized) in enumerate(checks):
        baseline = curve[50][1] + w * curve[50][2]
        if (
            (k, w) != (i // 3, (2, 5, 10)[i % 3])
            or curve[int(k)] != [k, fp, fn, tp, tn]
            or cost != fp + w * fn
        ):
            raise ValueError("Invalid reference grid")
        if fp + fn + tp + tn != n or tp + fn != bad or not isclose(normalized, 1000 * cost / n):
            raise ValueError("Inconsistent totals")
        yield {
            "cut_pct": k,
            "fn_weight": w,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "tn": tn,
            "cost": cost,
            "cost_1000": normalized,
            "precision": divide(tp, tp + fp),
            "recall": divide(tp, bad),
            "flag_rate": (tp + fp) / n,
            "benchmark": baseline,
            "saving": divide(baseline - cost, baseline),
            "accounts": n,
            "defaults": bad,
            "rate": bad / n,
            "mean_pd": scores / n,
            "brier": errors / n,
            "line_cost": cost,
            "active": cost,
            "line_fp": fp,
            "line_fn": fn,
        }


def compare(folder, rows):
    maximum = 0
    for i, (ref, got) in enumerate(zip(expected(folder), rows, strict=True)):
        if ref.keys() != got.keys():
            raise ValueError("Unexpected DAX columns")
        for key, value in ref.items():
            actual = got[key]
            if actual == value:
                continue
            tolerance = 1e-6 if key == "cost_1000" else 1e-12
            if (
                value is None
                or type(actual) not in (int, float)
                or not isclose(value, actual, rel_tol=0, abs_tol=tolerance)
            ):
                raise ValueError(f"DAX mismatch at row {i + 1}, {key}: {actual} vs {value}")
            maximum = max(maximum, abs(value - actual))
    return maximum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.result.read_bytes())
    print("Maximum absolute error:", compare(args.folder, rows))
    print("303 scenarios matched")
