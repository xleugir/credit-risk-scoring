"""Descriptive statistics for the locked training sample only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

from credit_risk.data import AUDIT, BILLS, INPUTS, PAYMENTS, RAW, SHA256, STATUSES, TARGET
from credit_risk.splits import DIRECTORY, SEED, SIZES

TRAIN_HASH = "b8edce53849ca4e068135e28514e0061af4574a42f2989e93e0386bb72f5f3d8"
MONEY = ["LIMIT_BAL", *BILLS, *PAYMENTS]
REPORT = Path("reports")


def training_ids(folder=DIRECTORY):
    meta = json.loads((folder / "manifest.json").read_bytes())
    raw = (folder / "train.txt").read_bytes()
    if (
        meta["workbook_sha256"] != SHA256
        or meta["seed"] != SEED
        or meta["sizes"] != SIZES
        or meta["sha256"]["train.txt"] != TRAIN_HASH
        or hashlib.sha256(raw).hexdigest() != TRAIN_HASH
    ):
        raise ValueError("Training manifest or ID digest mismatch")
    ids = set(map(int, raw.splitlines()))
    if len(ids) != SIZES["train"]:
        raise ValueError("Unexpected training size")
    return ids


def select_rows(sheet, ids):
    """Read the ID column first. Only request full rows for approved IDs."""
    names = [str(x).strip().upper() for x in sheet.row_values(1)]
    if names != [
        "ID",
        "LIMIT_BAL",
        *AUDIT,
        *STATUSES,
        *BILLS,
        *PAYMENTS,
        "DEFAULT PAYMENT NEXT MONTH",
    ]:
        raise ValueError("Unexpected workbook header")
    rows = [sheet.row_values(i) for i in range(2, sheet.nrows) if sheet.cell_value(i, 0) in ids]
    frame = pd.DataFrame(rows, columns=[*names[:-1], TARGET]).replace("", np.nan)
    if len(frame) != len(ids) or set(frame.ID) != ids:
        raise ValueError("Training ID coverage mismatch")
    if set(frame[TARGET]) != {0, 1}:
        raise ValueError("Invalid training labels")
    return frame.drop(columns="ID").convert_dtypes()


def load_training():
    ids = training_ids()
    payload = (RAW / "uci350.xls").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected workbook digest")
    with xlrd.open_workbook(file_contents=payload, on_demand=True) as book:
        return select_rows(book.sheet_by_index(0), ids)


def rates(y, groups):
    """Group counts, observed proportions and 95% Wilson intervals."""
    t = y.groupby(groups, observed=True, dropna=False).agg(["size", "sum"])
    t.columns = ["N", "Defaults"]
    n = t.N.astype(float)
    p = t.Defaults.astype(float) / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return t.assign(Rate=100 * p, Low=100 * (center - half), High=100 * (center + half)).round(2)


def quality(df):
    result = {
        "Missing cells": df.isna().sum().sum(),
        "Rows with gaps": df.isna().any(axis=1).sum(),
        "Negative bill accounts": df[BILLS].lt(0).any(axis=1).sum(),
        "Negative bill entries": df[BILLS].lt(0).sum().sum(),
        "Identical rows excluding ID": df.duplicated().sum(),
    }
    for cols in [INPUTS + AUDIT, INPUTS]:
        groups = df.groupby(cols, dropna=False)[TARGET]
        result[f"{len(cols)} fields / extra rows"] = df.duplicated(cols).sum()
        result[f"{len(cols)} fields / repeated groups"] = groups.size().gt(1).sum()
        result[f"{len(cols)} fields / mixed outcomes"] = groups.nunique().gt(1).sum()
    return pd.Series(result, name="Count").to_frame()


def amounts(df):
    x = df[MONEY + ["AGE"]]
    q = x.quantile([0, 0.25, 0.5, 0.75, 0.99, 1]).T
    q.columns = ["Min", "Q1", "Median", "Q3", "P99", "Max"]
    span = 1.5 * (q.Q3 - q.Q1)
    return q.assign(
        Zero=x.eq(0).sum(),
        Negative=x.lt(0).sum(),
        Below=x.lt(q.Q1 - span).sum(),
        Above=x.gt(q.Q3 + span).sum(),
    ).round(2)


def tables(df):
    y = df[TARGET]
    limits = pd.cut(
        df.LIMIT_BAL / 1000,
        [0, 50, 100, 200, 300, 500, np.inf],
        labels=["0-50", "50-100", "100-200", "200-300", "300-500", ">500"],
    )
    age = pd.cut(
        df.AGE, [0, 29, 39, 49, 59, np.inf], labels=["<30", "30-39", "40-49", "50-59", "60+"]
    )
    out = {
        "Outcome": y.value_counts().sort_index().to_frame("N"),
        "Quality": quality(df),
        "Distributions": amounts(df),
        "Limit (NTD thousands)": rates(y, limits),
        "Age": rates(y, age),
    }
    for col in [*AUDIT[:3], "PAY_0"]:
        out[col] = rates(y, df[col])
    out["Status counts"] = (
        df[STATUSES].apply(lambda x: x.value_counts()).fillna(0).astype(int).sort_index()
    )
    out["Positive months"] = rates(y, df[STATUSES].gt(0).sum(axis=1))
    for col in [BILLS[0], PAYMENTS[0]]:
        out[col] = rates(
            y,
            pd.cut(
                df[col],
                [-np.inf, -1, 0, 5000, 20000, 50000, 100000, np.inf],
                labels=["Negative", "Zero", "1-5k", "5-20k", "20-50k", "50-100k", ">100k"],
            ),
        )
    # Compare like limit bands without changing any input or estimating a model.
    out["Recent delay by limit"] = rates(y, [limits, df.PAY_0.gt(0).rename("Positive")])
    out["Spearman"] = df[MONEY + [TARGET]].corr(method="spearman").round(3)
    return out


def markdown(tables):
    lines = [
        "# Training sample | Statistical appendix",
        "",
        "All rates and Wilson bounds are percentages. See [interpretation](eda.md).",
        "",
    ]
    for name, table in tables.items():
        lines.extend(
            [
                f"## {name}",
                "",
                "| Group | " + " | ".join(table.columns) + " |",
                "|" + " --- |" * (len(table.columns) + 1),
            ]
        )
        for row in table.itertuples(name=None):
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    from credit_risk.eda_plots import render

    stats = tables(load_training())
    REPORT.mkdir(exist_ok=True)
    (REPORT / "statistics.md").write_text(markdown(stats), encoding="utf-8")
    render(stats, REPORT / "figures")


if __name__ == "__main__":
    main()
