# Financial features and fold-level preprocessing

Run `uv run --locked python -m credit_risk.check_features` after the [local intake](../README.md).
The diagnostic uses the verified training IDs only. It prints aggregate results and saves no models.

## Inputs and time order

The [input contract](data.md) has 19 financial fields. Both variants require exactly these
columns in a DataFrame and restore their canonical order. Extra columns including ID, outcome
or audit attributes raise an error. The raw variant retains the 19 fields. The enriched
variant appends nine summaries and one availability flag before encoding.

Months run from September to April 2005. B1 through B6 are statements and P1 through P6
are payments in that order. L is the recorded limit, used as a single reference across
all six months because historical limits are unavailable. Status order is PAY_0, PAY_2,
PAY_3, PAY_4, PAY_5, PAY_6. Only strictly positive codes indicate recorded delay.

| Output | Calculation | Economic interpretation |
| --- | --- | --- |
| credit_utilization | max(B1, 0) / L | Recent statement exposure relative to the line |
| average_credit_utilization | Mean of max(Bi, 0) over six months / L | Persistent use of available credit |
| max_payment_delay | Largest positive status, zero if none | Severity of the worst recorded arrears, with 9 meaning at least nine months |
| delayed_months | Count of strictly positive statuses | Frequency of recorded distress, potentially several months of the same episode |
| total_payment | Sum of all six signed payments | Scale of recorded repayment flows |
| average_bill | Mean of six signed statements | Typical net statement level, including credits |
| balance_trend | B1 minus B6 | Net change in billed amounts between endpoints, insensitive to intermediate reversals |
| payment_to_bill | P1 / B2 if B2 is positive | September payment relative to the previous statement, a coverage proxy |
| payment_to_bill_missing | 1 if the ratio is undefined, 0 otherwise | Distinguishes an unavailable basis for comparison from a measured zero |
| recent_delay_change | Positive status count in July-September minus April-June | Change in recent delay frequency, ranging from -3 to +3 |

A negative statement contributes zero to drawn exposure and retains its sign elsewhere.
Ratios above one are allowed. Nonpositive denominators produce missing ratios. A signed
negative payment remains signed, as its business meaning would require investigation.
The workbook cannot establish the contractual due amount or link P1 to B2.
A payment ratio is therefore descriptive. No repayment compliance rule is inferred.

Incomplete windows yield missing summaries instead of silently counting missing months
as zero. Codes -2 and 0 have no assigned business meaning. They count as nonpositive.
Codes outside the integer range -2 through 9 leave delay summaries undefined.
A valid positive code unseen in a fitting fold can still inform a deterministic summary.
Infinite inputs or overflowing features raise errors.

## Pipeline

`build_pipeline("linear", enriched=True, estimator=...)` returns a new scikit-learn
Pipeline. Omit the estimator for preprocessing alone. Use `"tree"` for tree estimators.
Use `get_feature_names_out()` on the fitted preprocessing pipeline (or `pipeline[:-1]`
with a classifier). Never fit a preprocessor on the full sample before cross-validation.

1. RepaymentFeatures checks the schema and computes each account independently.
2. ColumnTransformer routes amounts and summaries through median imputation. The linear
   branch also centers and scales them to keep regularization comparable across units.
   Tree splits depend on order and skip scaling. Fully empty columns retain their positions
   with zero as a fallback under the pinned imputer.
3. The six status columns use most-frequent imputation and separate one-hot encoders
   within a single categorical branch. Unknown categories yield all zeros for that
   month's block. Other months are unaffected. Dummy columns stay unscaled.
4. An optional estimator fits on the concatenated matrix. Each fold gets new objects.
   Calling transform or predict on held-out rows reuses fitted statistics and categories.

## Training-only check

One fixed logistic regression (default regularization, max_iter=1000) compares the two
representations on identical shuffled stratified folds, seed 42. Each fold fits 14,400
accounts and scores 3,600. The tree path checks preprocessing only.

| Fold | Raw columns | Enriched columns | Raw ROC-AUC | Enriched ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| 1 | 77 | 87 | 0.780387 | 0.786545 |
| 2 | 76 | 86 | 0.782736 | 0.784356 |
| 3 | 77 | 87 | 0.756206 | 0.763348 |
| 4 | 77 | 87 | 0.767376 | 0.772683 |
| 5 | 73 | 83 | 0.769178 | 0.773325 |
| Mean | | | 0.771177 | 0.776052 |
| Sample SD | | | 0.010736 | 0.009477 |

The paired mean difference is +0.004875 (sample SD 0.002127). Fold widths vary with
observed status categories. The synthetic tests check that a new code cannot change a
fitted vocabulary. Each real fold checks the fitted credit limit mean, finite tree
matrix and matching feature names across both preprocessing paths.

The small increase is exploratory. The folds share fitting rows and feature design
followed exploration of the training sample. Several summaries are linear combinations
of raw fields and can alter regularization without adding independent information.
The comparison cannot isolate individual effects or establish performance on future
cohorts. No tuning, calibration, threshold selection or final evaluation was performed.
