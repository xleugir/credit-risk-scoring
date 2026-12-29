# Evaluation protocol

**Population.** UCI 350 covers 30,000 existing cardholders in Taiwan. Predict the binary next-month outcome from historical records. The dataset provides neither observed profits from refusing applications nor a time-separated validation cohort.

**Inputs.** Exclude ID and the target. For the main model keep credit limit, repayment statuses, bills and payments. Hold age, sex, education and marital status out of the model. Use them only for exploratory audits. Their omission does not guarantee fairness.

**Design.** Use seed 42. Split by client with stratification into 60% train, 10% calibration, 10% validation and 20% locked test. Check uniqueness and disjointness. No preprocessing fitted outside training folds. No data-driven feature selection on calibration, validation or test. Investigate duplicate profiles on training data. Document the lack of temporal validation.

**Selection.** Compare an empirical prior, logistic regression, random forest and XGBoost. Search hyperparameters with the same five stratified folds on training only. Rank configurations within each family by mean ROC-AUC. Compare the raw winner of each family with sigmoid and isotonic versions fitted on the calibration split only. Select the overall variant using minimum validation Brier score with higher ROC-AUC as a tie-breaker. If the prior wins, report it and keep a separate explanatory analysis of the best nonconstant model. Do not retrain after selection.

**Error costs.** A positive prediction flags risk. Use hypothetical FP cost 1 and FN cost 5 in arbitrary units. Select the lowest-cost threshold on validation only, breaking ties towards the largest threshold. Include 0.50, always flag and never flag as references. Explore 1:2 and 1:10 ratios on validation. No monetary savings claim.

**Final report.** Freeze pipeline, calibrator, threshold and evaluation code before unsealing test. Evaluate all prespecified comparisons in one run. Report ROC-AUC, trapezoidal area under the precision-recall curve, average precision separately, Brier score, calibration plot, precision, recall, F1, confusion counts and cost per 1,000. Report the test result of the frozen choice even if another model appears stronger. No test-based revisions.

## Power BI controls

After freezing the model and policy, build an exploratory report from the validation split alone. The interactive grid has 101 cuts and three hypothetical FN weights with FP fixed to one. The dashboard never changes the chosen model, calibrator, threshold or test report. Reconcile the aggregate confusion counts and probability metrics with Python. Report the exact frozen policy separately. This dataset supports a historical snapshot, not live monitoring or evaluation of drift across production months.

## Locked evaluation implementation

One forward pass on the 6,000 held-out accounts. Compare only the v1 inclusive cut
0.15547311534621666 and 0.50 at fixed FP and FN weights 1 and 5. Report log loss
(natural logarithm) and F1 alongside the metrics above. Use ten equally sized
score groups for the reliability diagram. Use 2,000 ordinary account bootstrap
resamples with replacement, seed 42, without refitting. Both policies share
each draw. Report marginal 2.5th and 97.5th percentiles, including those of
the paired reduction (reference minus frozen) and that reduction divided by
the reference cost in each draw. Exclude one-class draws and undefined ratios
from their intervals and retain effective counts. The local lock and aggregate
report prevent accidental repeats. Render subsequent figures from JSON alone.
