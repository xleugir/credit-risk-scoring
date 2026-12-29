# Probability calibration on validation

**Selected predictor: Random Forest with sigmoid calibration.** Its validation Brier
loss was 0.13105561, just 0.00002165 below sigmoid LightGBM. This small difference
determines the result under the [predefined rule](../docs/protocol.md). It provides
little evidence of superiority on new cohorts. The test was still locked during calibration.

## Design

- Verify the original workbook and the three pinned, mutually disjoint ID sets.
  Extract only approved records from the shared worksheet. The test ID file is never opened.
- Recover all four nonconstant [family winners](models.md) and the empirical prior
  from the training search. Fit each full pipeline once on 18,000 training accounts.
- Pass each nonconstant fitted pipeline to FrozenEstimator. Fit two independent
  CalibratedClassifierCV mappings with ensemble=False on the 3,000 calibration accounts.
  Use the decision score when available (logistic regression) or the positive class
  probability (tree models). Check that calibration leaves base predictions unchanged.
- Compare all 13 variants on the same 3,000 validation accounts, with 663 defaults
  (22.10%). The prior stays raw. Minimize unrounded Brier loss and break exact ties
  by higher ROC-AUC. No tie occurred. Serialize the actual winner without refitting
  and check equality of validation probabilities after reloading.

## Validation scores

Raw means uncalibrated. All nonconstant pipelines use enriched inputs.
A negative Brier change indicates improvement over the same base model.

| Family | Method | Mean PD | Brier | Change | ROC-AUC | AP | Log loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | sigmoid | 21.955% | 0.13105561 | -0.00004874 | 0.795779 | 0.571619 | 0.418156 |
| LightGBM | sigmoid | 21.981% | 0.13107726 | -0.01108935 | 0.792967 | 0.577475 | 0.419431 |
| Forest | raw | 21.813% | 0.13110435 | +0.00000000 | 0.795779 | 0.571619 | 0.418260 |
| XGBoost | sigmoid | 21.977% | 0.13128494 | -0.00000118 | 0.796414 | 0.569012 | 0.418605 |
| XGBoost | raw | 21.656% | 0.13128612 | +0.00000000 | 0.796414 | 0.569012 | 0.418597 |
| LightGBM | isotonic | 21.894% | 0.13133153 | -0.01083509 | 0.791806 | 0.550434 | 0.419553 |
| Forest | isotonic | 21.951% | 0.13153347 | +0.00042913 | 0.795291 | 0.552277 | 0.420322 |
| XGBoost | isotonic | 21.970% | 0.13214232 | +0.00085620 | 0.794586 | 0.561013 | 0.432187 |
| Logistic | raw | 21.796% | 0.13444359 | +0.00000000 | 0.770480 | 0.547021 | 0.431838 |
| Logistic | sigmoid | 22.060% | 0.13459781 | +0.00015422 | 0.770480 | 0.547021 | 0.432079 |
| Logistic | isotonic | 22.267% | 0.13551842 | +0.00107484 | 0.760645 | 0.518090 | 0.457514 |
| LightGBM | raw | 32.013% | 0.14216662 | +0.00000000 | 0.792967 | 0.577475 | 0.450464 |
| Prior | raw | 22.122% | 0.17215905 | +0.00000000 | 0.500000 | 0.221000 | 0.528171 |

[Aggregate metrics and settings](calibration.json) | [Exact group counts and rates](reliability.md)

## Reading the curves

![Reliability diagrams by model and method](figures/calibration.png)

Each point compares mean predicted probability (horizontal) with observed default
frequency (vertical). Below the diagonal the model overpredicts risk. Start with
ten equal-width intervals, left-inclusive with 1 included in the final interval.
Accumulate adjacent intervals from left to right until at least 30 accounts are
present and merge a sparse remainder into the previous group. Groups can differ
between curves. Metrics and selection use individual probabilities before grouping.

- **LightGBM** retained a positive class weight of two. Its average prediction falls
  from 32.01% to 21.98% after sigmoid calibration, while ROC-AUC stays at 0.792967.
  Weighting is a plausible contributor to the initial overestimation.
- **XGBoost** has the highest ROC-AUC. Sigmoid scaling barely changes Brier and
  slightly increases log loss. Isotonic calibration degrades both losses.
- **Logistic regression** performs best in its original form here. Isotonic
  calibration lowers AP and raises log loss from 0.431838 to 0.457514.
- **Random Forest** gains only 0.00004874 in Brier from sigmoid scaling. Its
  isotonic version performs worse than the original.

![Selected validation probabilities and group sizes](figures/calibration_selected.png)

The selected predictor averages 21.95% versus 22.10% observed. In the largest group
(1,073 accounts) the comparison is 14.62% versus 14.73%. At 55.17% predicted,
60 of 96 accounts defaulted (62.50%). Group estimates remain noisy, especially
in the smaller high-risk groups. Agreement in the mean cannot guarantee local accuracy.

## Why the measures differ

ROC-AUC compares ranks. Increasing sigmoid scaling preserves the ordering here,
so ROC-AUC and average precision (AP) remain unchanged. The sigmoid fits a map
p = 1 / (1 + exp(A s + B)) to the score s using a logistic objective with smoothed
targets. Isotonic regression minimizes squared error over nondecreasing functions
of the score. Flat regions can tie previously distinct scores, affecting both rank metrics.

Brier is the mean of (p - y) squared. It combines calibration, separation of different
risk groups and outcome uncertainty. A reliability plot complements it. Log loss
averages -[y log(p) + (1-y) log(1-p)] with numerical clipping at the endpoints.
It penalizes confident errors especially strongly. The reported validation scores
are subject to selection optimism and do not estimate prospective performance.

## Reproduction

Run from the root after the full training benchmark. The first command recreates
the local predictor and selection record in the ignored artifacts/calibration folder.
The second regenerates the group table and charts from aggregate results alone.

```sh
uv run --locked --group boost python -m credit_risk.calibration
uv run --locked python -m credit_risk.calibration_report
```

No threshold was chosen. The next stage must reuse the saved predictor unchanged.
