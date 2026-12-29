# Credit Risk Scoring & Explainable Machine Learning

Can a model rank the likelihood of next-month credit card default and produce reliable probabilities? This educational project compares logistic regression, random forests and XGBoost on Taiwan credit card data. It does not evaluate real credit applications.

**Status** · Validated UCI intake and reproducible partitions. No fitted model or out-of-sample results yet.

## Power BI · portfolio risk and decision thresholds

[Open the dashboard guide](powerbi/README.md). The project in powerbi/demo/Risk.pbip contains synthetic aggregates, DAX measures and two report pages. Explore default rates by risk band, then change the threshold and the relative penalty for missed defaults. Inspect the reference costs using `python -m credit_risk.powerbi`. The real snapshot must use validation predictions only. Power BI Desktop compatibility and visual output require a local check.

## Run locally

From the repository root with Git, uv and Python 3.12 available, run

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked python -m pytest -q
uv run --locked python -m credit_risk.data
uv run --locked python -m credit_risk.splits
uv run --locked python -m pytest -q tests/uci_integration.py
```

The default tests use synthetic fixtures offline. The data command downloads and verifies the workbook. The splits command writes local ID lists and a manifest. The final command runs the separate integration test. See the [data dictionary and split design](docs/data.md). Alternatively, place the original UCI ZIP at `data/raw/uci350.zip` or the extracted Excel file at `data/raw/uci350.xls`. Local data and model artifacts stay out of version control. The committed `uv.lock` pins the dependencies.

## Study design

See [the evaluation protocol](docs/protocol.md). The cost ratios are hypothetical. This project is not intended for lending decisions.

## Source

I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader standardizes header names and renames the outcome to `default_next_month`.
