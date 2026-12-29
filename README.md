# Credit Risk Scoring & Explainable Machine Learning

**How much extra review work would it take to catch more defaults?** This project estimates next-month default probabilities for existing credit card accounts, then tests a decision rule under explicit error costs. It connects a Python model to a Power BI simulator and a local scoring API.

[Model card](docs/model-card.md) · [Evaluation protocol](docs/protocol.md) · [Final report](reports/holdout.md) · [Power BI guide](powerbi/README.md) · [API](docs/api.md)

## Final results

On **6,000 held-out accounts**, the frozen rule identified **551 more defaults** than a 50% cutoff. It also created **1,656 more false alerts**. A review team would need to process 2,929 alerts instead of 722. Whether that workload is acceptable is the central business question.

| Same calibrated model | 50% reference | Frozen 15.5473% cutoff |
|---|---:|---:|
| Defaults flagged / 1,327 | 479 | 1,030 |
| Missed defaults | 848 | 297 |
| False alerts | 243 | 1,899 |
| Accounts flagged | 12.03% | 48.82% |
| Precision | 66.34% | 35.17% |
| Recall | 36.10% | 77.62% |
| F1 | 46.75% | 48.40% |
| Simulated cost per 1,000 | 747.17 | 564.00 |

With a one-unit penalty per false alert and five per missed default, simulated cost fell **24.51%** (95% interval **20.02–28.72%**). The arithmetic is `(4483 − 3384) / 4483`. These arbitrary units measure a hypothetical trade-off. The data cannot tell us whether any default would have been prevented.

| Probability metric | Final estimate | 95% bootstrap interval |
|---|---:|---:|
| ROC-AUC | 0.77940 | 0.76490–0.79450 |
| Average precision | 0.55567 | 0.52727–0.58496 |
| PR-AUC, trapezoidal | 0.55535 | 0.52727–0.58438 |
| Brier score | 0.13489 | 0.12888–0.14062 |
| Log loss | 0.42969 | 0.41414–0.44455 |

![Holdout reliability by score group and simulated cost uncertainty](reports/figures/holdout_quality.png)

Mean predicted probability of default (PD) was 22.19% against 22.12% observed. The seventh group of 600 accounts illustrates why the average alone is insufficient. Its mean prediction was 20.29% against 15.50% observed. The intervals use 2,000 paired account bootstrap samples with the fitted system held fixed.

[Machine-readable metrics](reports/metrics.json) · [Confusion matrices](reports/figures/holdout_matrices.png)

## Data and methodology

I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The workbook covers 30,000 Taiwanese cardholders with six months of history from April through September 2005. The loader standardizes headers and renames the binary outcome to `default_next_month`.

The split is stratified by outcome with seed 42. Each ID belongs to one partition.

| Partition | Accounts | Allowed use |
|---|---:|---|
| Training | 18,000 | Exploration, five-fold search and base model fitting |
| Calibration | 3,000 | Fit score-to-probability mappings |
| Validation | 3,000 | Select predictor and threshold, inspect explanations and simulate costs |
| Test | 6,000 | One evaluation after the policy and code were frozen |

The [training analysis](reports/eda.md) found a default rate of 11.37% among accounts with no positive delay code and 69.22% among those with positive codes in all six months. Several codes can describe one continuing episode.

<details>
<summary>Explore arrears patterns</summary>

![Training default rates by repayment history](reports/figures/arrears.png)

[Statistical tables](reports/statistics.md) · [Guided notebook in French](notebooks/02_eda.ipynb) · [Data dictionary](docs/data.md)

</details>

### Feature engineering

Of 23 explanatory fields, 19 enter the model. Age, sex, education and marital status support audits only. The ID and outcome never enter the pipeline.

- **Exposure** uses recent and average credit utilization, average signed bill and the difference between September and April balances.
- **Distress** uses maximum recorded delay, months in arrears and the change in delay frequency between the two quarters.
- **Repayment** uses total payments and September payment divided by a positive August bill. A separate flag identifies undefined coverage.

Negative bills count as zero drawn exposure and retain their sign in balance summaries. Each training fold fits its own imputers and one-hot vocabulary. Linear models also standardize numeric inputs. [Feature definitions and checks](docs/features.md)

### Model comparison

Five shared stratified folds, 105 configurations and 525 fold fits. The search compared raw and enriched inputs and alternative class weights using `RandomizedSearchCV`. Each family advanced by mean ROC-AUC. LightGBM extended the original comparison under the same rules.

| Training cross-validation | ROC-AUC | Average precision | Brier ↓ |
|---|---:|---:|---:|
| Empirical prior | 0.5000 | 0.2212 | 0.1723 |
| Logistic regression | 0.7767 | 0.5447 | 0.1353 |
| Random Forest | 0.7866 | 0.5565 | 0.1335 |
| XGBoost | 0.7872 | 0.5663 | 0.1331 |
| LightGBM | 0.7875 | 0.5594 | 0.1455 |

![Five-fold ROC-AUC variation and gaps between fitting and held-out folds](reports/figures/cv_stability.png)

LightGBM narrowly led on ranking. XGBoost had the lowest uncalibrated probability error among these finalists. The folds overlap in training data, so small gaps provide weak evidence of superiority. [Search design](reports/models.md) · [All comparisons](reports/cv_tables.md)

### Probability calibration

Each fitted classifier was frozen before fitting separate sigmoid and isotonic mappings. The 12 raw or calibrated alternatives and the prior competed on validation Brier score, the mean squared probability error. ROC-AUC was the tie-breaker.

**Random Forest with sigmoid calibration** scored 0.131056 against 0.131077 for sigmoid LightGBM. This small difference determined selection under the predefined rule. Final Brier rose to 0.13489 and ROC-AUC fell from 0.79578 to 0.77940. Validation results can be optimistic after selection.

[Calibration study](reports/calibration.md) · [Reliability tables](reports/reliability.md)

![Observed versus predicted rates by model on validation](reports/figures/calibration.png)

### Decision threshold and business cost

The rule flags a case when PD ≥ **0.15547311534621666**. This cutoff minimized `FP + 5 × FN` over validation scores, with ties resolved toward the largest cutoff. Under perfectly calibrated probabilities and constant costs, equating the expected penalties gives `1 / (1 + 5) = 16.67%`. The empirical minimum depends on the sample.

![Validation cost curves under three missed-default penalties](reports/figures/threshold_costs.png)

A higher missed-default penalty favors earlier alerts. [Sensitivity analysis](reports/policy.md) covers weights 2, 5 and 10. Only the prespecified weight of 5 was evaluated on the holdout.

### Explainable AI with SHAP

Permutation SHAP explains the **calibrated probability** of the full pipeline. On 240 validation accounts, September repayment status had the largest mean absolute contribution (5.14 percentage points), followed by August status (2.23) and credit limit (2.12).

![Grouped contributions to predicted default probability](reports/figures/shap_swarm.png)

Each dot pools ten contributions. Values to the right increase PD relative to the training reference. Correlated inputs can share attribution. Changing an input would not necessarily change repayment behavior.

[Interpretation and synthetic examples](reports/explain.md) · [Subgroup audit](reports/audit.md)

## Power BI dashboard

Both images are exports from **Power BI Desktop** on 3,000 validation accounts. The [interactive Git example](powerbi/demo/Risk.pbip) uses 1,200 synthetic accounts. Open the complete project folder in Desktop and refresh. [Setup and reconciliation](powerbi/README.md)

**Credit Risk Overview** compares observed defaults with predicted PD in fixed risk bands. The snapshot contains no time trend.

![Power BI validation overview](reports/figures/powerbi_1.png)

**Decision Threshold Simulator** uses Power Query aggregates and DAX measures. The 101 integer percentage cutoffs and three cost weights give 303 scenarios, all reconciled with Python. At 15% and weight 5 the cost is 526 units per 1,000 validation accounts. The exact frozen cutoff costs 520. Slicers only change the simulation.

![Power BI validation simulator at 15 percent and weight five](reports/figures/powerbi_2.png)

## Installation and reproducibility

With repository access, Git, uv and Python 3.12, run the following in PowerShell. Dependency installation needs network access or a populated cache. The default tests run offline.

```powershell
git clone https://github.com/xleugir/credit-risk-scoring.git
cd credit-risk-scoring
uv sync --locked --group boost
uv run --locked ruff check .
uv run --locked --group boost python -m pytest -q
uv run --locked python -m credit_risk.powerbi
uv run --locked python -m credit_risk.holdout_report
```

The last two commands check the synthetic dashboard and regenerate the final report from aggregate JSON. GitHub Actions runs lint and tests on pushes and pull requests. The [evaluation code](credit_risk/holdout.py) was committed at `5562506` before scoring. The holdout is spent. Keep it closed for subsequent development.

<details>
<summary>Reproduce the upstream research in an isolated checkout</summary>

The first command downloads and verifies the UCI workbook. The next steps create disjoint ID lists and run the original training and calibration workflow. Keep regenerated outputs separate from the signed-off results. Search times and serialized bytes may vary across environments.

```powershell
uv run --locked python -m credit_risk.data
uv run --locked python -m credit_risk.splits
uv run --locked python -m pytest -q tests/uci_integration.py
uv run --locked python -m credit_risk.eda
uv run --locked python -m credit_risk.check_features
uv run --locked --group boost python -m credit_risk.benchmark
uv run --locked python -m credit_risk.benchmark_report
uv run --locked --group boost python -m credit_risk.calibration
uv run --locked python -m credit_risk.calibration_report
```

The original release, local data and fitted objects are excluded from Git. A new fit cannot substitute for the trusted v1 files in release checks. See the [policy](reports/policy.md), [SHAP](reports/explain.md) and [dashboard](powerbi/README.md) guides for downstream requirements.

</details>

## FastAPI and Docker

Scoring requires the trusted local v1 manifest and serialized pipeline under `artifacts/policy/v1/`. The service checks release integrity and validates the 19 inputs with Pydantic. Use only synthetic examples.

```powershell
uv run --locked uvicorn credit_risk.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

In a second terminal, check readiness and submit the [example](examples/predict.json).

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body (Get-Content -Raw examples/predict.json)
```

The response includes PD, risk flag, threshold and model version. [Swagger and API checks](docs/api.md) cover validation and error handling. The [Docker guide](docs/docker.md) builds a non-root image, mounts the model read-only and tests prediction parity. The service runs locally.

## Repository structure

| Path | Purpose |
|---|---|
| [credit_risk/](credit_risk/) | Data checks, training, scoring, reporting and API |
| [docs/](docs/) | Protocol, input contract, model card and serving guides |
| [reports/](reports/) | Aggregate metrics, analysis and figures |
| [powerbi/](powerbi/) | Synthetic PBIP project and validation instructions |
| [notebooks/](notebooks/) | Guided exploration |
| [tests/](tests/) | Offline suite and explicit integration checks |
| [examples/](examples/) | Synthetic API input |

## Limitations and future improvements

The random split covers one historical market and provides no evidence of future performance. Review capacity, exposure, recoveries and intervention effects are unknown. Excluding demographic fields still leaves group differences in false alerts.

A follow-up study should use a new chronological cohort, assess calibration and errors by subgroup, and test a capacity-constrained policy with observed review costs. Any proposed intervention needs a separate impact study before operational use.
