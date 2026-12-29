"""Verify the published aggregates and portfolio without loading any clients."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_links():
    pages = [ROOT / "README.md", ROOT / "powerbi/README.md"]
    for folder in ("reports", "docs"):
        pages.extend((ROOT / folder).glob("*.md"))
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (page.parent / link.split("#")[0]).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (page, link)


def test_published_policy_and_holdout_agree():
    report = json.loads((ROOT / "reports/metrics.json").read_text())
    policy = json.loads((ROOT / "reports/policy.json").read_text())
    assert policy["split"] == "validation" and report["split"] == "test"
    assert report["fn_cost"] == policy["primary_fn_cost"] == 5
    assert report["fp_cost"] == policy["fp_cost"] == 1
    selected = next(s for s in policy["scenarios"] if s["fn_cost"] == report["fn_cost"])
    assert report["official"]["threshold"] == selected["optimal"]["threshold"]
    assert report["reference"]["threshold"] == 0.5
    for key in ("official", "reference"):
        row = report[key]
        assert row["tp"] + row["fn"] == report["defaults"]
        assert row["tn"] + row["fp"] + report["defaults"] == report["n"]
        assert row["cost"] == row["fp"] + 5 * row["fn"]
        assert row["cost_1000"] == pytest.approx(1000 * row["cost"] / report["n"])
    reduction = 1 - report["official"]["cost"] / report["reference"]["cost"]
    assert report["comparison"]["relative_reduction"] == pytest.approx(reduction)
