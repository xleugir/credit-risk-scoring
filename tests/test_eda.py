import json
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from credit_risk import eda
from credit_risk.data import AUDIT, BILLS, INPUTS, PAYMENTS, STATUSES, TARGET


def test_gate_rejects_replaced_ids_even_if_manifest_was_updated(tmp_path, monkeypatch):
    raw = b"1\n2\n"
    monkeypatch.setattr(eda, "TRAIN_HASH", sha256(raw).hexdigest())
    monkeypatch.setattr(eda, "SIZES", {"train": 2})
    for content in [raw, b"1\n3\n"]:
        meta = {
            "workbook_sha256": eda.SHA256,
            "seed": 42,
            "sizes": eda.SIZES,
            "sha256": {"train.txt": sha256(content).hexdigest()},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(meta))
        (tmp_path / "train.txt").write_bytes(content)
        if content == raw:
            assert eda.training_ids(tmp_path) == {1, 2}
        else:
            with pytest.raises(ValueError):
                eda.training_ids(tmp_path)


def test_select_only_allowed_rows():
    def read(i):
        if i == 1:
            return [
                "ID",
                "LIMIT_BAL",
                *AUDIT,
                *STATUSES,
                *BILLS,
                *PAYMENTS,
                "DEFAULT PAYMENT NEXT MONTH",
            ]
        assert i in {2, 4}
        return [i, *([1] * 23), int(i == 4)]

    sheet = SimpleNamespace(nrows=5, row_values=read, cell_value=lambda i, c: i)
    frame = eda.select_rows(sheet, {2, 4})
    assert "ID" not in frame and frame[TARGET].tolist() == [0, 1]
    with pytest.raises(ValueError, match="coverage"):
        eda.select_rows(sheet, {2, 4, 8})


def test_rates_and_wilson():
    t = eda.rates(pd.Series([0, 1, 1]), pd.Series(["A", "A", "B"]))
    assert t.loc["A"].tolist() == [2, 1, 50, 9.45, 90.55]
    assert t.loc["B", "High"] == 100
    assert t.loc["B", "Low"] < 25


def test_profile_counts_and_signs():
    df = pd.DataFrame({key: [0, 0, 0, 1] for key in INPUTS + AUDIT})
    df[TARGET] = [1, 0, 0, 1]
    df["LIMIT_BAL"] = [50000, 50000, 50000, 100000]
    df.loc[3, BILLS[:2]] = -100
    t = eda.tables(df)
    q = t["Quality"].Count
    assert q["Negative bill entries"] == 2
    assert q["Negative bill accounts"] == 1
    assert q["23 fields / mixed outcomes"] == 1
    assert q["Identical rows excluding ID"] == 1
    assert t["Positive months"].loc[6, "N"] == 1
    assert t["Limit (NTD thousands)"].loc["0-50", "N"] == 3
    assert t["PAY_AMT1"].loc["Zero", "N"] == 3
    assert t["Recent delay by limit"].N.sum() == len(df)
    df.loc[3, "AGE"] = None
    assert eda.quality(df).loc["Missing cells", "Count"] == 1
