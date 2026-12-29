"""Run explicitly after generating local splits. Never download data here."""

import hashlib
import json

from credit_risk.data import RAW, SHA256, load_data
from credit_risk.splits import DIRECTORY, partition


def test_uci_snapshot():
    frame = load_data(RAW / "uci350.xls")
    manifest = json.loads((DIRECTORY / "manifest.json").read_bytes())
    assert manifest["workbook_sha256"] == SHA256
    assert manifest["seed"] == 42
    expected = {"train": 18000, "calibration": 3000, "validation": 3000, "test": 6000}
    assert manifest["sizes"] == expected
    seen = set()
    for name, ids in partition(frame.iloc[::-1]).items():
        filename = f"{name}.txt"
        raw = (DIRECTORY / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["sha256"][filename]
        assert list(map(int, raw.splitlines())) == ids
        assert len(set(ids)) == expected[name]
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert seen == set(frame.ID)
