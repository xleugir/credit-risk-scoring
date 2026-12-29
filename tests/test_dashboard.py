"""Offline dashboard contract tests using the synthetic project."""

import json
from itertools import combinations

import pytest

from credit_risk.check_dashboard import compare, expected
from credit_risk.powerbi import TEMPLATE, aggregate, demo_data, m_query


def test_embedded_demo_and_measure_contract():
    tables = json.loads((TEMPLATE / "Risk.SemanticModel/model.bim").read_bytes())["model"]["tables"]
    data = aggregate(*demo_data())
    data.update(Pick=[[k] for k in range(101)], Penalty=[[k] for k in (2, 5, 10)])
    assert set(data) == {t["name"] for t in tables}
    dax = (TEMPLATE.parent / "measures.dax").read_text(encoding="utf-8")
    for t in tables:
        query = t["partitions"][0]["source"]["expression"]
        assert query == m_query(t["columns"], data[t["name"]])
        for m in t["measures"]:
            assert f"{m['name']} = {m['expression']}" in dax


def test_report_geometry_and_contrast():
    for page in TEMPLATE.rglob("page.json"):
        canvas = json.loads(page.read_bytes())
        boxes = []
        for file in page.parent.rglob("visual.json"):
            d = json.loads(file.read_bytes())
            v = d["visual"]
            if v["visualType"] == "card":
                objects = v["visualContainerObjects"]
                bg = objects["background"][0]["properties"]["color"]
                text = v["objects"]["labels"][0]["properties"]["color"]
                if "#FFFFFF" not in str(bg):
                    assert "#FFFFFF" in str(text)
            if v["visualType"] == "slicer":
                assert (
                    v["objects"]["selection"][0]["properties"]["singleSelect"]["expr"]["Literal"][
                        "Value"
                    ]
                    == "true"
                )
            pos = d["position"]
            x, y = pos["x"], pos["y"]
            right, bottom = x + pos["width"], y + pos["height"]
            assert 0 <= x < right <= canvas["width"] and 0 <= y < bottom <= canvas["height"]
            boxes.append((x, y, right, bottom))
        for (x, y, r, b), (u, v, s, t) in combinations(boxes, 2):
            assert r <= u or s <= x or b <= v or t <= y


def test_grid_extremes_and_defaults():
    rows = list(expected(TEMPLATE))
    assert len(rows) == 303
    assert rows[-1]["precision"] is None
    assert rows[0]["flag_rate"] == 1
    assert rows[151]["saving"] == 0 and rows[151]["cost"] == 1152
    assert compare(TEMPLATE, rows) == 0


@pytest.mark.parametrize("key", ["mean_pd", "cost", "precision", "active", "line_fn", "saving"])
def test_query_mismatch_detected(key):
    rows = list(expected(TEMPLATE))
    rows[-1][key] = 999
    with pytest.raises(ValueError, match="DAX mismatch"):
        compare(TEMPLATE, rows)


def test_missing_scenario():
    with pytest.raises(ValueError):
        compare(TEMPLATE, list(expected(TEMPLATE))[:-1])
