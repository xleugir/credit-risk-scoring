# Frozen holdout results

Taiwan, 2005 | 6,000 accounts | 1,327 next-month defaults

Random Forest v1 with sigmoid calibration. All decisions use inclusive thresholds.
Evaluation commit `556250613e44439af80657d86dcb077abfea9f08`. Costs are hypothetical (FP 1, FN 5).

## Probability quality

| Metric | Estimate | 95% interval |
|---|---:|---:|
| ROC-AUC | 0.77940 | [0.76490, 0.79450] |
| PR-AUC (trapezoidal) | 0.55535 | [0.52727, 0.58438] |
| Average precision | 0.55567 | [0.52799, 0.58496] |
| Brier score | 0.13489 | [0.12888, 0.14062] |
| Log loss | 0.42969 | [0.41414, 0.44455] |
| Mean PD | 22.19% | [21.74%, 22.68%] |
| Observed rate | 22.12% | [21.07%, 23.17%] |

## Decision policies

Frozen cut 0.15547311534621666. Each column uses the same accounts.

| Metric | Frozen | 95% interval | 50% | 95% interval |
|---|---:|---:|---:|---:|
| TN | 2,774.00 | [2,695.00, 2,852.00] | 4,430.00 | [4,366.95, 4,498.00] |
| FP | 1,899.00 | [1,827.97, 1,972.02] | 243.00 | [213.00, 272.00] |
| FN | 297.00 | [264.00, 331.02] | 848.00 | [793.00, 900.00] |
| TP | 1,030.00 | [974.00, 1,086.02] | 479.00 | [439.00, 520.00] |
| Precision | 35.17% | [33.42%, 36.93%] | 66.34% | [62.96%, 69.85%] |
| Recall | 77.62% | [75.38%, 79.86%] | 36.10% | [33.59%, 38.63%] |
| F1 | 48.40% | [46.55%, 50.26%] | 46.75% | [44.07%, 49.40%] |
| Flag rate | 48.82% | [47.53%, 50.12%] | 12.03% | [11.25%, 12.82%] |
| Cost | 3,384.00 | [3,215.97, 3,550.02] | 4,483.00 | [4,205.00, 4,742.02] |
| Cost per 1,000 | 564.00 | [536.00, 591.67] | 747.17 | [700.83, 790.34] |

## Paired cost reductions

Positive values favor the frozen cut.

| Measure | Estimate | 95% interval |
|---|---:|---:|
| Total units | 1,099.00 | [854.83, 1,335.02] |
| Units per 1,000 | 183.17 | [142.47, 222.50] |
| Relative reduction | 24.51% | [20.02%, 28.72%] |

Percentile bootstrap with 2,000 paired account draws, seed 42. 2,000 draws contained both classes. Intervals condition on the trained system.

![Confusion matrices](figures/holdout_matrices.png)

![Reliability and simulated costs](figures/holdout_quality.png)
