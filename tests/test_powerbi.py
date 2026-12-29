import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from credit_risk.powerbi import TEMPLATE, aggregate, demo_data, export_validation


class PowerBITests(unittest.TestCase):
    def test_inclusive_threshold(self):
        rows = aggregate([0, 0, 1, 1], [0.1, 0.5, 0.3, 0.9])["Curve"]
        self.assertEqual(rows[50], (50, 1, 1, 1, 1))

    def test_boundary_and_empty_band(self):
        data = aggregate([0, 1, 0], [0, 0.3, 1])
        self.assertEqual(data["Curve"][100][1], 1)
        self.assertEqual([x[1] for x in data["Bands"]], [1, 0, 0, 1, 0, 0, 0, 0, 0, 1])

    def test_error_sum(self):
        bands = aggregate([1, 0], [0.7, 0.2])["Bands"]
        self.assertAlmostEqual(sum(x[4] for x in bands) / 2, 0.065)

    def test_test_set_is_rejected(self):
        with self.assertRaises(ValueError):
            export_validation([0], [0.5], split="test", output="unused")

    def test_unexpected_split_size(self):
        with self.assertRaises(ValueError):
            export_validation([0], [0.5], split="validation", output="unused")

    def test_curve_invariants(self):
        y, p = demo_data()
        curve = aggregate(y, p)["Curve"]
        self.assertEqual(len(curve), 101)
        for k, fp, fn, tp, tn in curve:
            self.assertEqual(fp + fn + tp + tn, len(y))
            self.assertEqual(fn + tp, sum(y))
            if k:
                self.assertLessEqual(fp, curve[k - 1][1])
                self.assertGreaterEqual(fn, curve[k - 1][2])

    def test_demo_matches_scenarios(self):
        y, p = demo_data()
        with (TEMPLATE / "checks.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 303)
        for row in rows:
            limit = int(row["cut_pct"]) / 100
            w = int(row["fn_weight"])
            costs = [w * a if b < limit else 1 - a for a, b in zip(y, p, strict=True)]
            self.assertEqual(sum(costs), int(row["cost"]))

    def test_project_references(self):
        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))

        root = TEMPLATE
        report = root / read(root / "Risk.pbip")["artifacts"][0]["report"]["path"]
        model = report / read(report / "definition.pbir")["datasetReference"]["byPath"]["path"]
        tables = read(model / "model.bim")["model"]["tables"]
        names = {t["name"]: {x["name"] for x in t["columns"] + t["measures"]} for t in tables}
        pages = report / "definition" / "pages"
        self.assertEqual(len(read(pages / "pages.json")["pageOrder"]), 2)
        for file in pages.rglob("visual.json"):
            cfg = read(file)["visual"]["query"]["queryState"]
            for role in cfg.values():
                for item in role["projections"]:
                    table, name = item["queryRef"].split(".")
                    self.assertIn(name, names[table])

    def test_validation_snapshot(self):
        with TemporaryDirectory() as tmp:
            path = export_validation(
                [1, 0] * 1500, [0.9, 0.1] * 1500, split="validation", output=Path(tmp) / "v"
            )
            self.assertTrue(path.exists())
            with (path.parent / "checks.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[151]["cost"], "0")
            for file in (path.parent / "Risk.Report").rglob("*.json"):
                self.assertNotIn("DEMO ONLY", file.read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                export_validation(
                    [1, 0] * 1500, [0.9, 0.1] * 1500, split="validation", output=path.parent
                )
