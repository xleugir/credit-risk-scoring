# Model card · Credit risk v1

## Intended use

Educational comparison of ranking, probability quality and alert policies for existing credit card accounts. The outcome is next-month default as recorded in UCI 350. The score is unsuitable for credit approval, pricing, automated adverse action or regulatory capital calculations.

## Release identity

| Component | Frozen specification |
|---|---|
| Input | 19 financial fields covering April–September 2005, Taiwan |
| Transformation | Nine financial summaries and a coverage availability flag, imputation and categorical encoding |
| Estimator | Random Forest, 120 trees, depth limit 16, minimum 80 samples per leaf, feature fraction 0.3, unweighted |
| Calibration | Sigmoid fitted on separate calibration accounts with the base estimator frozen |
| Decision | Flag when calibrated PD ≥ 0.15547311534621666 |
| Assumptions | False alert costs 1 unit and missed default costs 5 units |
| Model SHA-256 | `e3f3fe820f5fb5e9264c7749a2020a43cc4c22d1d46d54d47929dc5971d23c90` |
| Evaluation code | `556250613e44439af80657d86dcb077abfea9f08` |

The [data contract](data.md) defines status codes and input order. The [features](features.md) distinguish missing coverage from zero payment. The service expects one complete history. The [API contract](api.md) describes validation and release checks.

## Evidence

Client-level stratification with seed 42 allocated 18,000 accounts to training, 3,000 to calibration, 3,000 to validation and 6,000 to final evaluation. Five-fold ranking selected family finalists. Validation Brier selected the probability model. The same validation cohort determined the cost cutoff. The model was never refitted after selection.

On the [final cohort](../reports/holdout.md), 1,327 accounts defaulted. ROC-AUC was 0.77940, average precision 0.55567 and Brier 0.13489. The policy missed 297 defaults and incorrectly flagged 1,899 accounts. The cost reduction of 24.51% versus 50% assumes unlimited review capacity and fixed penalties. A flag does not measure the effect of intervention.

## Interpretation and risks

- [Permutation SHAP](../reports/explain.md) attributes changes in the calibrated probability to raw inputs. Correlation and the choice of background affect attribution. Explanations have no causal interpretation.
- Age, sex, education and marital status are excluded from scoring. The [validation audit](../reports/audit.md) still found false positive rates of 44.5% for ages under 30 and 34.0% for ages 30–39. These descriptive differences warrant further investigation. They do not establish the cause of the gap.
- One historical cohort cannot validate future performance. The source lacks recoveries, exposure at default, meaningful review costs and longitudinal outcomes after intervention. Some repayment codes are poorly documented.
- Before any operational consideration, obtain a new time-separated cohort, review subgroup errors and calibration independently, measure intervention outcomes and budget review capacity. Monitor missingness, score shifts, observed defaults and alert rates once delayed labels arrive.

## Reproduction boundary

The [aggregate metrics](../reports/metrics.json) support report regeneration. The trained object and client records remain local. Verify the trusted manifest before loading the pipeline. Preserve v1 and its evaluation unchanged. A future model needs independent evaluation data.
