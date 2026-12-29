# Decision costs on the validation sample

**Frozen policy v1** flags an account if the sigmoid-calibrated Random Forest
probability is at least **0.15547311534621666**. The predeclared costs are one
unit per false alert and five per missed default. A flag is a simulated risk signal.
All costs are hypothetical, in arbitrary units.

[Full precision results](policy.json) | [Calibration](calibration.md) | [Protocol](../docs/protocol.md)

## What changes compared with a 50% cutoff?

Among 3,000 validation accounts, 663 defaulted. At the frozen cutoff, 1,443 accounts
are flagged instead of 368. The 1,075 additional alerts include 277 more observed
defaults and 798 more non-defaults. At the assumed 1:5 ratio, the extra detections
reduce the simulated penalty by 1,385 units and extra false alerts add 798, for
a net reduction of 587 units (27.34%). No prevented defaults or realized savings
can be inferred.

![Confusion counts at the reference and three empirical thresholds](figures/threshold_matrices.png)

| Rule | TN | FP | FN | TP | Flagged | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% reference | 2,225 | 112 | 407 | 256 | 12.27% | 69.57% | 38.61% |
| 1:2 optimum | 2,066 | 271 | 297 | 366 | 21.23% | 57.46% | 55.20% |
| **1:5 frozen** | **1,427** | **910** | **130** | **533** | **48.10%** | **36.94%** | **80.39%** |
| 1:10 optimum | 843 | 1,494 | 50 | 613 | 70.23% | 29.09% | 92.46% |

![Precision, recall, error counts and fraction flagged](figures/threshold_tradeoff.png)

Lower cutoffs increase the number flagged and cannot decrease recall. Precision can
fluctuate and is undefined when there are no alerts. At the frozen cutoff, 910 of
1,443 signals concern accounts without a subsequent default. A real review process
would have to consider capacity, workload and the impact of unnecessary interventions.

## Cost and sensitivity

Total cost is FP times the false-positive cost plus FN times the false-negative cost.
Multiply total cost by 1,000 / 3,000 for the normalized measure. Each column below applies
a different cost assumption across the same set of policies.

| Decision rule | FN = 2 | FN = 5 | FN = 10 |
| --- | ---: | ---: | ---: |
| Never flag | 1,326 | 3,315 | 6,630 |
| Always flag | 2,337 | 2,337 | 2,337 |
| 50% | 926 | 2,147 | 4,182 |
| 33.0584% | **865** | 1,756 | 3,241 |
| 15.5473% (frozen) | 1,170 | **1,560** | 2,210 |
| 9.8864% | 1,594 | 1,744 | **1,994** |

Each row holds the decisions fixed. The frozen policy costs more than the 50% rule
when a miss costs only two units. Relative to 50%, its break-even FN cost is
798 / 277 = 2.881 units with FP cost one. This comparison concerns just these two
fixed rules. It does not characterize the globally optimal cutoff for other ratios.

![Cost versus threshold under three hypothetical cost ratios](figures/threshold_costs.png)

| FN cost | Theoretical cutoff | Theoretical cost | Empirical cutoff | Empirical cost | Cost per 1,000 | 50% cost per 1,000 | Reduction vs 50% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 33.3333% | 881 | 33.0584% | 865 | 288.33 | 308.67 | 6.59% |
| 5 | 16.6667% | 1,592 | 15.5473% | 1,560 | 520.00 | 715.67 | 27.34% |
| 10 | 9.0909% | 2,017 | 9.8864% | 1,994 | 664.67 | 1,394.00 | 52.32% |

With calibrated probability p, constant costs and zero cost for correct decisions,
flagging incurs expected cost (1 - p) times C_FP. Leaving an account unflagged costs
p times C_FN in expectation. Flag when the former is no larger, giving the threshold
C_FP / (C_FP + C_FN). Sampling variation and residual miscalibration can move the
observed minimum. For FN cost five, the empirical rule adds 103 false alerts and
detects 27 more defaults than the theoretical rule, a 32-unit difference.

## Search and reproducibility

Scan all 2,937 distinct validation probabilities in descending order. Move tied
scores together and use p >= threshold. Include explicit never and always policies.
Never has priority in a tie with a numeric cutoff. Otherwise the highest minimizing
cutoff wins. Threshold one still flags a score of one. Each scenario had one
minimizing observed cutoff. Only 1:5 sets the official rule. Printed percentages
are rounded for display only.

The charts connect one-percentage-point samples, adding the theoretical and exact
empirical points to the cost plot. The three panels use different cost scales.
The closest grid approximation to an optimal policy can change the decisions.
The 1:5 grid minimum is at 15%, with 968 FP, 122 FN and cost 1,578.

Run from the root with the trusted stage 5 artifact and verified local validation data.

```sh
uv run --locked python -m credit_risk.policy
uv run --locked python -m credit_risk.policy_report
```

The first command verifies the selected binary, split digests, disjoint IDs and
calibration results. It scores validation only. The local artifacts/policy/v1 folder
contains the byte-identical model including calibration, a manifest and aggregate
dashboard inputs. The release rejects changed files. A separately retrained binary
can have a different digest and cannot silently replace this release. The second
command checks the release and regenerates the figures without loading client records.

The dashboard JSON contains ten Bands rows, 101 Curve rows, and 303 checks in the
[column order used by Power BI](../credit_risk/powerbi.py). The exact official rule
is separate from the grid. The synthetic report is unchanged. Desktop rendering
and DAX reconciliation remain pending.

The validation cohort also informed model selection. Optimizing on it can understate
future cost. The simulation omits varying exposures, recoveries, intervention effects
and capacity constraints. This historical cohort provides no temporal validation.
The final test remains sealed.
