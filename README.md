# Credit Risk Scoring & Explainable Machine Learning

Can a model rank the likelihood of next-month credit card default and produce reliable probabilities? This educational project compares logistic regression, random forests, XGBoost and LightGBM on Taiwan credit card data. It does not evaluate real credit applications.

**Status** · Power BI validation dashboard reconciled with Python. The final test remains locked.

## Power BI · portfolio risk and decision thresholds

[Dashboard guide and DAX checks](powerbi/README.md) | [Synthetic PBIP](powerbi/demo/Risk.pbip)

The frozen model scored 3,000 validation accounts. These two pages were exported
from Power BI Desktop. Only aggregate views are shown. The local validation
project stays separate from the 1,200-account synthetic example.

![Credit Risk Overview in Power BI Desktop](reports/figures/powerbi_1.png)

At a 15% cut and a missed-default weight of five, the simulator detects 541 of
663 defaults and produces 968 false alerts. The estimated cost is 526 units per
1,000 accounts. The exact frozen policy costs 520. The interactive grid does
not change that policy. All 303 validation scenarios matched Python in DAX.

![Decision Threshold Simulator at 15 percent](reports/figures/powerbi_2.png)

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

## Training sample analysis

[Read the illustrated report](reports/eda.md) | [Aggregate tables](reports/statistics.md) | [Guided notebook in French](notebooks/02_eda.ipynb)

Among 18,000 training accounts, 3,982 defaulted the following month (22.12%). The observed rate was 11.37% with no positive repayment status and 69.22% with positive status in all six months. These are historical group rates.

![Observed default rates by repayment history](reports/figures/arrears.png)

After preparing the local splits once, regenerate the statistical appendix and six figures from the repository root. The narrative report interprets the pinned sample. The notebook uses the same calculations and writes its figures under the ignored artifacts directory.

```sh
uv run --locked python -m credit_risk.eda
uv run --locked --group notebooks jupyter lab notebooks/02_eda.ipynb
```


## Financial features and preprocessing

[Feature definitions and training-only checks](docs/features.md) cover the 19 raw inputs,
nine financial summaries, one availability indicator and the linear and tree pipelines.
After local intake, run the paired five-fold diagnostic with a fixed logistic regression.

```sh
uv run --locked python -m credit_risk.check_features
```

## Model comparison

[Training-only benchmark](reports/models.md) | [Full comparison tables](reports/cv_tables.md) | [Aggregate fold scores](reports/benchmark.json)

The study compares an empirical prior, logistic regression, random forests, XGBoost
and LightGBM on identical stratified folds. Matched searches isolate changes in
class weights and financial features. No external split enters the search.

![Cross-validation stability and training gaps](reports/figures/cv_stability.png)

```sh
uv run --locked --group boost python -m credit_risk.benchmark
uv run --locked python -m credit_risk.benchmark_report
```

## Probability calibration

[Validation comparison](reports/calibration.md) | [Group counts and rates](reports/reliability.md)

The sigmoid-calibrated Random Forest achieved the lowest validation Brier loss
(0.131056), narrowly ahead of sigmoid LightGBM (0.131077). The selection uses
3,000 validation accounts and leaves the final test untouched.

![Validation reliability by family](reports/figures/calibration.png)

## Decision policy

[Validation cost simulation and sensitivity analysis](reports/policy.md) | [Exact policy results](reports/policy.json)

At hypothetical costs of one unit per false alert and five per missed default,
the frozen threshold is approximately 15.55%. On validation it flags 48.10% of accounts
and detects 80.39% of defaults. This is a retrospective simulation in arbitrary units.

![Validation costs by decision threshold](reports/figures/threshold_costs.png)

## Explaining the calibrated probability

[SHAP analysis and synthetic waterfalls](reports/explain.md) | [Subgroup audit](reports/audit.md)

September repayment status had the largest mean absolute contribution on a
240-account validation sample. The audit uses all 3,000 validation accounts
at the same frozen threshold.

![Grouped SHAP summary](reports/figures/shap_swarm.png)

## Study design

See [the evaluation protocol](docs/protocol.md). The cost ratios are hypothetical. This project is not intended for lending decisions.

## Source

I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader standardizes header names and renames the outcome to `default_next_month`.
