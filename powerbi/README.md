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

From the repository root with the trusted local v1 release and original validation data, run

```powershell
uv run --locked python -m credit_risk.export_dashboard --name v1-final
```

Open `artifacts/bi/v1-final/Risk.pbip` and choose Home → Refresh. For another run choose a new short name such as `v1-review`. The exporter refuses to overwrite an existing folder. It checks the signed-off manifest digest, source, lockfile, split hashes, ID disjointness and workbook before inference. It scores only the 3,000 validation accounts with the frozen sigmoid-calibrated forest. It compares all aggregates against the frozen reference and writes a dated local manifest with the exact policy and hashes. The report imports numeric Power Query tables offline. Keep the entire folder private.

### Credit Risk Overview

The validation snapshot contains 663 defaults (22.10%). The mean forecast was 21.954592% and Brier loss was 0.1310556085. The left chart counts accounts. The right chart compares the observed rate with mean PD. StartPct is the lower bound. Clear band selections before reading portfolio totals. The 80–90% band contains only eight accounts. Avoid generalizing from its 100% observed rate. The empty last band has undefined rates.

### Decision Threshold Simulator

Choose one cut and one FN weight. Check both active cards. Desktop can initialize strict selectors at 0 and 2. The DAX fallback without a unique filter is 50 and 5. Matrix rows show actual non-default then default, columns show no alert then alert. Measures read one Curve row using REMOVEFILTERS and the selected cut. The lines instead use each horizontal axis value, so the active dot moves without shortening the curves. The weight changes the cost curve and the comparison at 50%. The confusion counts only depend on the cut. The banner stays fixed.

| Validation cut | FN weight | TN | FP | FN | TP | Cost | Per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0% | 2 | 0 | 2337 | 0 | 663 | 2337 | 779.00 |
| 15% | 5 | 1369 | 968 | 122 | 541 | 1578 | 526.00 |
| 16% | 5 | 1463 | 874 | 147 | 516 | 1609 | 536.33 |
| 50% | 5 | 2225 | 112 | 407 | 256 | 2147 | 715.67 |
| Frozen 15.547311534621666% | 5 | 1427 | 910 | 130 | 533 | 1560 | 520.00 |

Moving from 50% to 15% detects 285 additional defaults with 856 additional false alerts. The simulated cost falls by 569 units at weight 5. At weight 2 it rises by 286 units. The signed saving divides the difference by the same-weight 50% cost. DIVIDE returns blank when the denominator is zero. The exact frozen cut is outside the integer grid and never changes with a selection.

### Desktop evidence and repeatable checks

Power BI Desktop 2.161.851.0 loaded the demo and validation models. The [DAX query](checks.dax) ran via ADOMD on the local Desktop engines. Both sets of 303 combinations matched Python across 22 output columns, including both chart series, the active point, the five overview metrics and blank precision. Maximum absolute differences were 5.56e-17 or less for the demo and 2.78e-17 or less for validation. The validation pages were checked visually after refresh. The README shows the native PDF export at 15% and weight 5. The threshold caption was subsequently clarified from “default” to “reference”.

To reproduce, refresh the project and run checks.dax in DAX query view. Alternatively, with the Microsoft Store edition and local scripts enabled, open only one project at a time in Windows PowerShell. Use its local Analysis Services port. The helper is read-only and writes aggregate JSON under artifacts. If Windows blocks script files, use DAX query view or run the helper body interactively with Port and Snapshot set and replace $PSScriptRoot with the absolute powerbi directory. Do not change execution policy.

```powershell
$ports = @(Get-NetTCPConnection -OwningProcess (Get-Process msmdsrv).Id -State Listen | Select-Object -ExpandProperty LocalPort -Unique)
if ($ports.Count -ne 1) { throw "Open a single report first" }
.\powerbi\query.ps1 -Port $ports[0] -Snapshot validation
uv run --locked python -m credit_risk.check_dashboard artifacts/bi/v1-final artifacts/bi/validation-dax.json
```

For the synthetic report, substitute `demo` for `validation` and `powerbi/demo` for the snapshot folder. The offline unit tests check fixtures and report structure. A fresh Desktop execution is needed after changes to DAX or the report.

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
