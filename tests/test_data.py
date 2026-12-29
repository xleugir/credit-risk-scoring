import pandas as pd
import pytest

from credit_risk.data import AUDIT, INPUTS, TARGET, load_data, validate
from credit_risk.splits import SIZES, check, partition, save


@pytest.fixture
def frame():
    ids = range(30000)
    fields = [INPUTS[0], *AUDIT, *INPUTS[1:]]
    return pd.DataFrame({"ID": ids, **dict.fromkeys(fields, 1), TARGET: [0, 0, 0, 1] * 7500})


def test_schema(frame):
    validate(frame)
    for invalid in [
        frame.iloc[:-1],
        frame.drop(columns="PAY_0"),
        frame.rename(columns={"PAY_2": "PAY_1"}),
        frame.assign(ID=1),
        frame.assign(ID=None),
        frame.assign(AGE="unknown"),
        frame.assign(**{TARGET: 0}),
    ]:
        with pytest.raises(ValueError):
            validate(invalid)


@pytest.mark.parametrize("value", [2, None])
def test_invalid_label(frame, value):
    frame.loc[0, TARGET] = value
    with pytest.raises(ValueError):
        validate(frame)


def test_integrity(tmp_path):
    path = tmp_path / "bad.xls"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_data(path)


def test_stratified_and_repeatable(frame, tmp_path):
    parts = partition(frame)
    assert parts == partition(frame.sample(frac=1, random_state=7))
    for name, ids in parts.items():
        assert len(ids) == SIZES[name]
        assert frame.loc[ids, TARGET].mean() == 0.25
    save(parts, tmp_path)
    save(parts, tmp_path)
    (tmp_path / "train.txt").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        save(parts, tmp_path)


def test_partition_errors(frame):
    parts = partition(frame)
    parts["test"][0] = parts["train"][0]
    with pytest.raises(ValueError, match="Overlapping"):
        check(parts, frame.ID)
    parts["test"][0] = -1
    with pytest.raises(ValueError, match="Incomplete"):
        check(parts, frame.ID)
    parts["test"].pop()
    with pytest.raises(ValueError, match="sizes"):
        check(parts, frame.ID)
