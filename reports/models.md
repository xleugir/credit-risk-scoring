# Ranking default risk on the training sample

**LightGBM, XGBoost and Random Forest finish within 0.0009 mean ROC-AUC.**
The LightGBM configuration with double positive weight leads on ranking. At a fixed
0.50 threshold it finds more defaults than the other family winners, but its raw
probabilities have higher squared error. The evaluation protocol defers overall selection
until calibration and validation.

[All comparison tables](cv_tables.md) | [Fold metrics and parameters](benchmark.json) | [Protocol](../docs/protocol.md)

## Candidates retained for the next stage

| Family | Input | Positive weight | ROC-AUC | AP | PR-AUC | Precision | Recall | F1 | Brier | Seconds per fit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | Enriched | 2 | 0.7875 | 0.5594 | 0.5587 | 0.5703 | 0.5193 | 0.5436 | 0.1455 | 1.03 |
| XGBoost | Enriched | 1 | 0.7872 | 0.5663 | 0.5659 | 0.6736 | 0.3646 | 0.4731 | 0.1331 | 4.38 |
| Random Forest | Enriched | 1 | 0.7866 | 0.5565 | 0.5558 | 0.6822 | 0.3702 | 0.4798 | 0.1335 | 15.18 |
| Logistic | Enriched | 1 | 0.7767 | 0.5447 | 0.5439 | 0.6773 | 0.3631 | 0.4728 | 0.1353 | 0.69 |
| Empirical prior | Raw | 1 | 0.5000 | 0.2212 | 0.6106 | 0 | 0 | 0 | 0.1723 | 0.33 |

Scores are fold means. The prior's trapezoidal area is an interpolation artifact
explained below. The constant predictor flags nobody. Among the family leaders,
XGBoost has the highest AP and lowest Brier loss, while the forest has the highest precision.

## How stable is the ranking?

![Five held-fold scores and training gaps](figures/cv_stability.png)

LightGBM beats XGBoost on three of five folds. Its mean advantage is 0.00033.
The three leading families all have their lowest ROC-AUC on fold 3. Small differences
on these shared folds provide little basis for a claim of superiority on new clients.

## Does additional financial history help?

![Changes from adding summaries and fit times](figures/cv_features.png)

At matched settings, the mean ROC-AUC change is +0.0064 for logistic regression,
+0.0054 for the forest, +0.0045 for XGBoost and +0.0030 for LightGBM. The features
summarize the same six months. These are averages over sampled settings and do
not identify a single variable as responsible. The forest costs the most time here.

## Does weighting improve detection?

![Paired effects of class weighting](figures/cv_weights.png)

For enriched LightGBM draw 5, weights 1, 2 and 4 yield recall of 37.62%, 51.93%
and 68.71% respectively. Precision falls from 67.32% to 57.03% to 43.27%, while
Brier loss rises from 0.1331 to 0.1455 to 0.1911. Weighting changes the emphasis of
the training loss and the score scale. Higher recall at 0.50 need not imply better ranking.

## Where do models fit too closely or too weakly?

![Training gaps and probability error across candidates](figures/cv_candidates.png)

The raw reference forest reaches 0.9995 training ROC-AUC but only 0.7579 on held folds.
Its gap shrinks from 0.2415 to 0.0393 for the enriched winner with at least 80 rows
per leaf. Both the features and settings changed. The raw XGBoost reference has a
0.2104 gap, compared with 0.0740 after selection. These gaps suggest overfitting.

At the other extreme, one highly penalized logistic configuration (alpha 10,000)
reaches only 0.7530 on fitting rows and 0.7525 on held rows. Both scores fall
below those of the selected logistic pipeline, consistent with excessive shrinkage.
A small gap alone cannot establish that the model captures enough signal.

## Design and reproduction

Only the 18,000 verified training clients enter the benchmark. Each of five shuffled,
stratified folds (seed 42) fits 14,400 accounts and scores 3,600. Every fit starts with
a new [preprocessing pipeline](../docs/features.md). Statistics and categories are
learned within that fold. No resampling, SMOTE, external evaluation, early stopping
on held rows, threshold search or calibration occurs. Only aggregate metrics are saved.

The prior predicts the fitting-fold prevalence for all accounts. Neither weighting nor
feature engineering is relevant for this constant reference. Each other family has a
raw unweighted reference (draw 0) and five randomized draws per combination of input
representation and weighting. Reusing the same seed across these searches pairs the
hyperparameters. Training weights never enter the scoring function.

| Family | Search parameters | Training weights | Candidates |
| --- | --- | --- | ---: |
| Prior | Empirical prior | None | 1 |
| Logistic | L2 penalty alpha, equivalent to 1/C | None or balanced | 21 |
| Forest | Depth, leaf size, tree count, feature fraction | None or balanced | 21 |
| XGBoost | Depth, learning rate, rounds, row and column sampling, L2 | Positive multiplier 1, 2 or 4 | 31 |
| LightGBM | Same dimensions plus leaf count and minimum leaf sample size | Positive multiplier 1, 2 or 4 | 31 |

Balanced weights are computed as n / (2 times the class count) in each fitting fold.
The two boosting libraries use a fixed multiplier for class 1. LightGBM is included
as an optional CPU comparison because its leaf-wise growth differs from the default
depth-wise XGBoost strategy. The locked boost group provides it. The candidate grids
and fixed settings are in [benchmark.py](../credit_risk/benchmark.py).

RandomizedSearchCV collects scores without automatic refitting. Each family advances
its highest mean held-fold ROC-AUC, including the reference if it wins. Exact ties
keep the first configuration evaluated. Brier is stored as a positive loss. The
raw and enriched comparisons in the tables refer to the input representation.
All probabilities here are uncalibrated. Final selection followed in the [calibration study](calibration.md).

### Reading the metrics

- ROC-AUC measures the probability that a random positive outranks a random negative,
  counting ties as half. Average precision (AP) sums precision weighted by recall increments.
- Trapezoidal PR-AUC linearly interpolates precision between successive recall values.
  For a constant score, the two endpoints give (1 + prevalence) / 2. This artificial
  triangle can exceed the area for useful models. AP for that constant equals prevalence.
- Precision, recall and F1 use p >= 0.50. Undefined precision is recorded as zero when
  there are no alerts. Each metric is averaged over folds, including F1 separately.
- Brier is mean squared probability error. Lower is better. It captures both probability
  reliability and discrimination. A lower value alone does not demonstrate calibration.
- Standard deviations across folds measure dispersion. The folds share fitting rows,
  so these are not independent replications or confidence intervals. Searching many
  configurations on the same folds can make the winning scores optimistic.

### Commands

From the repository root with the verified training files present, run

```sh
uv sync --locked --group boost
uv run --locked --group boost python -m credit_risk.benchmark --quick
uv run --locked --group boost python -m credit_risk.benchmark
uv run --locked python -m credit_risk.benchmark_report
uv run --locked --group boost python -m pytest -q
```

Quick mode uses 1,500 training rows and one draw per cell. It writes only to
`artifacts/quick.json`. Full mode writes the aggregate JSON. The report command
regenerates the tables and charts. Narrative interpretation refers to this recorded run.
Four parallel workers run single-threaded estimators, with native thread pools limited
to one per worker. Timings depend on hardware and concurrent load. Use `--workers 1`
to reduce resource use. No fitted model or individual prediction is stored.
