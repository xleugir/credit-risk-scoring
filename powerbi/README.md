# Credit risk dashboard · Power BI Desktop

**Two pages, one model, one snapshot.** The first page compares predicted probabilities of default (PD) with observed defaults. The second page simulates the trade-off between false alerts and missed defaults. This is a retrospective analysis of existing accounts. The source does not establish a monthly series of comparable production portfolios.

## Open the example

1. Extract the entire project to a short local Windows path, for example C:\ML\credit-risk-scoring. Install [Power BI Desktop](https://learn.microsoft.com/power-bi/fundamentals/desktop-get-the-desktop). Use a recent standard Desktop build with [PBIP support](https://learn.microsoft.com/power-bi/developer/projects/projects-overview). If needed, enable project support in Options → Preview features and restart.
2. Open demo/Risk.pbip or demo/Risk.Report/definition.pbir. Keep the report and semantic model folders together. Click Home → Refresh. Imported data are embedded in Power Query as numeric aggregates. No database or Python installation is needed for display.
3. Check both page labels. **DEMO ONLY** means 1,200 simulated accounts. The dataset was generated with seed 42. No score here represents UCI performance.
4. On page 2 select one integer threshold and one missed-default weight. Verify the two active settings cards. If no single value is selected, DAX defaults to 50% and 5. The charts keep the full range of thresholds. Use the slicers to change the decision, not a click on the curve.

## Acceptance checks

With FP cost 1 and FN cost 5, compare these demo values after refreshing.

| Threshold | FP | FN | TP | TN | Total cost | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 420 | 74 | 196 | 510 | 790 | 658.33 |
| 30% | 234 | 123 | 147 | 696 | 849 | 707.50 |
| 50% | 52 | 220 | 50 | 878 | 1,152 | 960.00 |

Changing 30% to 20% catches 49 more defaults but generates 186 more false alerts. At weight 5 the extra detections offset the false alerts. At weight 2 the costs are 480 at 30% and 568 at 20%, reversing the preference between these two thresholds. These are arbitrary units. The exercise does not estimate realized savings.

- Page 1 should show 1,200 accounts, 270 defaults and 22.50% observed default rate with filters cleared.
- Compare the active threshold, weight, counts and simulated costs. Run checks.dax in DAX query view and compare with the matching checks.csv. Use exact counts, unrounded costs and a tolerance of 0.000001 for the normalized measure. The card display rounds values.
- At 50% the relative saving must be zero when benchmark cost is positive. Blank ratios with zero denominator are expected. Decreasing the threshold cannot decrease recall on a fixed sample.
- The CSV files are audit copies of the embedded aggregates. Editing a CSV alone does not update the embedded model. Only use a fresh generated snapshot after retraining.

## Build the validation snapshot

Call the function from the Python pipeline after model and policy freeze, before test evaluation. Use the actual split manifest and validate its hash and disjoint IDs upstream. The export checks the split label and size but cannot infer provenance from probabilities alone.

```python
from credit_risk.powerbi import export_validation

idx = list(frozen_model.classes_).index(1)
p = frozen_model.predict_proba(X_validation)[:, idx]
project = export_validation(
    y_validation, p, split="validation", output="artifacts/bi/v1"
)
print(project)
```

Open the returned project and refresh. Check for VALIDATION, 3,000 clients, model version and matching validation figures. Store the date, validation hash, model version and exact policy in an adjacent local manifest. Use a new folder for each run. Keep the locked test out of this project. The display grid covers 0 to 100% in steps of 1 percentage point. The policy chosen in Python may fall between cuts or outside the grid for an explicit never-flag policy. Never replace the frozen policy with the best-looking dashboard point.

## Data model and recovery

All four tables are intentionally disconnected. No cross-table relationships, IDs, target rows or client-level scores are required.

| Table | Grain | Fields |
| --- | --- | --- |
| Bands | One row per 10-point PD band | StartPct, N, Bad, ScoreTotal, ErrorTotal |
| Curve | One row per integer cut | CutPct, FalsePos, FalseNeg, TruePos, TrueNeg |
| Pick | 101 settings | ThresholdPct as integer 0 through 100 |
| Penalty | 3 settings | Weight as integer 2, 5 or 10 |

Counts in Curve repeat the same population. Never sum counts across cuts. Bands uses left-closed intervals, with 1 included in the last band. ScoreTotal is the sum of probabilities. ErrorTotal is the sum of squared probability errors. Brier is the latter divided by the number of accounts. A signal occurs at p >= threshold. These aggregate indicators are suitable for local review. Even small group statistics require review before any publication.

If Desktop rejects the text project, create a blank report. Import Bands.csv and Curve.csv via Text/CSV as Bands and Curve, using the English (US) locale for decimal points and whole numbers except ScoreTotal and ErrorTotal. Add two calculated tables with these formulas.

```dax
Pick = SELECTCOLUMNS(GENERATESERIES(0,100,1), "ThresholdPct", [Value])
```

```dax
Penalty = DATATABLE("Weight", INTEGER, {{2}, {5}, {10}})
```

Create each measure in measures.dax separately in order. With localized DAX separators enabled, adapt the separators or use the default DAX locale. Build cards for the five Bands measures, a volume column chart by StartPct, a clustered PD comparison by StartPct and a table with all Bands measures. On the second page add two single-select slicers on Pick and Penalty. Use the Curve measures as cards and plot Cost by cut, False alerts and Missed defaults against CutPct in two line charts.

## Version control

Commit the template, demo aggregates, DAX, tests and Python source. Keep caches, local validation snapshots, private predictions and PBIX binaries out of Git. Do not publish real data to Power BI Service or the public web. Review any redacted portfolio screenshots before sharing.
