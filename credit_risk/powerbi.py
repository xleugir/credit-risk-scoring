"""Build a Power BI snapshot from validation predictions. Never consume a test file."""

import csv
import json
from bisect import bisect_right
from pathlib import Path
from random import Random
from shutil import copytree

from credit_risk.costs import count_errors

TEMPLATE = Path(__file__).resolve().parents[1] / "powerbi" / "demo"


def demo_data():
    rng = Random(42)
    probs = [round(rng.betavariate(1.2, 4), 4) for _ in range(1200)]
    labels = [int(rng.random() < 0.03 + 0.81 * p) for p in probs]
    return labels, probs


def aggregate(labels, probabilities):
    y = list(labels)
    p = list(probabilities)
    count_errors(y, p, 0.5)
    y = [int(v) for v in y]
    p = [float(v) for v in p]
    positives = sum(y)
    curves = []
    for cut in range(101):
        err = count_errors(y, p, cut / 100)
        curves.append((cut, err.fp, err.fn, positives - err.fn, len(y) - positives - err.fp))
    groups = [[i * 10, 0, 0, 0.0, 0.0] for i in range(10)]
    edges = [i / 10 for i in range(1, 10)]
    for target, score in zip(y, p, strict=True):
        row = groups[bisect_right(edges, score)]
        row[1] += 1
        row[2] += target
        row[3] += score
        row[4] += (target - score) ** 2
    return {"Bands": groups, "Curve": curves}


def m_query(columns, rows):
    fields = ", ".join(
        c["name"] + " = " + ("Int64.Type" if c["dataType"] == "int64" else "number")
        for c in columns
    )
    values = ",\n".join("    {" + ", ".join(str(x) for x in row) + "}" for row in rows)
    return f"#table(type table [{fields}], {{\n{values}\n}})"


def write_snapshot(data, directory):
    model_path = directory / "Risk.SemanticModel" / "model.bim"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    by_name = {table["name"]: table for table in model["model"]["tables"]}
    for name in ("Bands", "Curve"):
        table = by_name[name]
        rows = data[name]
        columns = table["columns"]
        table["partitions"][0]["source"]["expression"] = m_query(columns, rows)
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([c["name"] for c in columns])
            writer.writerows(rows)
    model_path.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    with (directory / "checks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cut_pct", "fn_weight", "fp", "fn", "tp", "tn", "cost", "cost_1000"])
        for cut, fp, fn, tp, tn in data["Curve"]:
            for weight in (2, 5, 10):
                cost = fp + weight * fn
                writer.writerow(
                    [cut, weight, fp, fn, tp, tn, cost, 1000 * cost / (fp + fn + tp + tn)]
                )


def export_validation(y_true, p_default, *, split, output):
    """Call only from the validation stage, using probabilities for class 1."""
    if split != "validation":
        raise ValueError("Only validation predictions may enter the simulator")
    data = aggregate(y_true, p_default)
    if sum(row[1] for row in data["Bands"]) != 3000:
        raise ValueError("Expected the 3,000-row validation split")
    folder = Path(output)
    if folder.exists():
        raise FileExistsError("Use a new snapshot folder to preserve changes in Desktop")

    def skip_local_files(directory, names):
        allowed = {
            "Risk.pbip",
            "Risk.Report",
            "Risk.SemanticModel",
            "definition",
            "pages",
            "visuals",
            "definition.pbir",
            "definition.pbism",
            "model.bim",
            "page.json",
            "pages.json",
            "report.json",
            "version.json",
            "visual.json",
        }
        return [
            n
            for n in names
            if n not in allowed and not (len(n) == 20 and all(c in "0123456789abcdef" for c in n))
        ]

    copytree(TEMPLATE, folder, ignore=skip_local_files)
    write_snapshot(data, folder)
    for path in (folder / "Risk.Report").rglob("*.json"):
        text = path.read_text(encoding="utf-8").replace("DEMO ONLY", "VALIDATION")
        path.write_text(text, encoding="utf-8")
    return folder / "Risk.pbip"


if __name__ == "__main__":
    sample = aggregate(*demo_data())
    for cut in (20, 30, 50):
        _, fp, fn, tp, tn = sample["Curve"][cut]
        print(f"DEMO ONLY | {cut}% | FP {fp} FN {fn} TP {tp} TN {tn} | cost 1:5 = {fp + 5 * fn}")
