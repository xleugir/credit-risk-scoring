# What moves the next-month default forecast?

The largest contributor on this validation sample was September repayment status.
Its mean absolute contribution was 5.14 percentage points, more than twice that
of August status (2.23). Credit limit followed at 2.12. Close ranks may change
under resampling. A large absolute value measures influence in either direction.

![Mean absolute contributions across 240 validation accounts](figures/shap_importance.png)

## Reading the distributions

Read each row independently. Rightward values increase the forecast relative to
the training reference. Each dot pools ten consecutive accounts after sorting
by signed contribution for that feature. Color encodes the average percentile
rank of the raw input within the sample. Vertical offsets separate nearby dots.
Ranks for status codes are numeric only. Codes -2 and 0 lack a documented
economic interpretation. Aggregation smooths extremes.

![Grouped SHAP summary](figures/shap_swarm.png)

September has a long positive tail. A status of 2 or above contributed +31.39
points on average (24 accounts), compared with +4.57 for code 1 (31).
For August, the 2+ group averaged +8.77. A zero September payment contributed
+2.44 points on average, versus -1.44 above NT$5,000. A zero payment can also
occur without an outstanding bill. Limits up to NT$50,000 averaged +2.93
points versus -3.57 above NT$300,000. Limits may reflect earlier lending
decisions and borrower characteristics. Raising a limit cannot be inferred
to prevent default.

![Grouped dependence by status, payment and credit limit](figures/shap_dependence.png)

Panels have distinct vertical scales. Bars show average contributions within
observed bins of at least ten accounts. They do not measure observed default rates
or controlled changes to the same account.

## Two invented histories

Read from the bottom reference to the top forecast. Red adds points and blue
subtracts them. The last eleven smaller contributions are combined.
A synthetic account with six on-time codes, a NT$150,000 limit and NT$5,000
monthly bills and payments falls from 18.66% to 7.74%, below the frozen cut.

![Synthetic steady history](figures/shap_steady.png)

In the second synthetic example, July through September show one, two and
three months of delay with zero payments. Those statuses contribute about
+35.5 points together. The final 59.43% exceeds the 15.55% cut. These
examples illustrate the algorithm only and are excluded from all summaries.

![Synthetic late history](figures/shap_late.png)

## Audit at a common threshold

[Full validation audit with denominators and Wilson intervals](audit.md)

Among non-defaults, 44.5% under age 30 were flagged versus 34.0% at ages 30–39,
despite similar group default rates (20.8% and 20.0%). The high school group
had higher recall than the graduate school group (86.4% vs 76.5%) alongside
more false alarms (47.5% vs 35.5% of non-defaults). Married and single groups
had similar recall (81.2% and 79.5%). Male and female Brier losses differed
(0.1502 vs 0.1187), as did prevalence (26.9% vs 19.0%). Brier also depends on
outcome variability and discrimination. This gap alone cannot identify
miscalibration.

The four attributes were excluded from prediction. Financial proxies can
still carry group information. Each comparison is marginal and unadjusted.
The 50+ group has just 65 defaults, with a recall interval of 65.4–85.5%.
We suppress groups with fewer than 30 observations in either outcome class.
Intervals ignore selection and multiple comparisons. This descriptive audit
reuses validation after policy selection and cannot establish fairness or
discrimination. No group-specific adjustments were made.

## Reproduce from the verified local v1 release

```sh
uv run --locked python -m credit_risk.explain
uv run --locked python -m credit_risk.explain_report
```

SHAP 0.54.1 PermutationExplainer uses 40 random training records as a background
and 240 randomly sampled validation records, seed 42. For each of 19 raw inputs,
average its incremental contribution over sampled feature orders (six forward
and reverse pairs). Missing coalition inputs come from a background row.
Every hybrid passes through feature engineering, encoding, the forest and
sigmoid calibration. Derived features therefore share credit through their
raw inputs. The target is class 1 probability before thresholding.

The wrapper matched direct calibrated predictions across all 3,000 validation
records within 1e-12. Baseline plus contributions recovered all 242 explained
predictions within 8.89e-16 probability units. The baseline (18.6552%) is the
mean forecast on the small background. The validation event rate is 22.1%.
Additivity checks the output scale and total. Individual allocations still
depend on sampling, feature order and reference choice. Correlated histories
can share credit and hybrid records can be implausible. Explanations describe
model behavior on historical Taiwanese accounts in 2005. They establish
neither causality nor stability across populations and time.

Individual attributions, the full-resolution beeswarm and four scatter plots
stay under the ignored `artifacts/explain/`. Keep them private.
