# Repayment history and next-month default

**Training only | 18,000 existing cardholders | Taiwan, 2005**

Recent payment status separates groups with very different observed default rates, even within credit limit bands. The September statement amount alone shows a much weaker rank association with the outcome. These are unadjusted descriptions of a historical cohort.

[Statistical appendix](statistics.md) · [Guided notebook in French](../notebooks/02_eda.ipynb) · [Data dictionary](../docs/data.md) · [Evaluation protocol](../docs/protocol.md)

## 1. Why accuracy can mislead

![Training outcomes and credit limits](figures/sample.png)

Of 18,000 clients, 3,982 defaulted (22.12%) and 14,018 did not (77.88%). Predicting no default for everyone would classify 14,018 correctly yet miss all 3,982 defaults. Its recall would be zero. This arithmetic illustrates class imbalance before fitting any model.

Credit limits range from NT$10,000 to NT$800,000. The median is NT$140,000. Half of the limits lie between NT$50,000 and NT$240,000. Only 118 clients have limits above NT$500,000, so estimates for this group are imprecise.

## 2. Amounts, extremes and data quality

![Monthly medians and interquartile ranges](figures/amounts.png)

The median statement rose from NT$16,903 in April to NT$22,339 in September. The median payment moved from NT$1,500 to NT$2,100. Each point summarizes the same portfolio at a given month. Subtracting these medians would not measure unpaid balances. The file does not link each payment to a specific amount due.

- **Tail size.** September payments have a median of NT$2,100, a 99th percentile of NT$69,033.88 and a maximum of NT$873,552. The appendix counts observations below Q1 - 1.5 IQR or above Q3 + 1.5 IQR separately by field. For limits, the upper fence is 240,000 + 1.5 × (240,000 - 50,000) = NT$525,000. There are 96 higher limits. Such flags merit review. No observations were trimmed.
- **Signs and zeros.** Of 108,000 statement entries, 2,368 are negative across 1,183 clients. Credits or adjustments are possible explanations that the source cannot confirm. September has 1,207 zero statements and 3,157 zero payments. No negative payments occur in the six months.
- **Completeness.** No missing cells were detected among the 23 fields and outcome. Undocumented category codes remain a separate concern.
- **Repeated profiles.** IDs are unique. Excluding ID, 14 rows repeat all fields including the outcome beyond the first copy. On 23 predictors alone there are 20 extra rows in 19 repeated groups, six with mixed outcomes. On the 19 financial inputs there are 442 extra rows in 86 groups, 48 with mixed outcomes. Distinct clients can share recorded attributes. All were retained.

## 3. Recent status and persistence

![Default rates by September code and number of months with positive repayment status](figures/arrears.png)

September code 1 has 780 defaults among 2,269 clients (34.38%). Code 2 has 1,125 among 1,618 (69.53%). Codes 4 through 8 each have at most 43 clients. Code 8 has only six, with three defaults and a 95% Wilson interval of 18.76% to 81.24%. The irregular tail cannot establish a reliable ordering.

Across April to September, 1,352 of 11,888 clients without a positive status defaulted (11.37%), compared with 542 of 783 positive in all six months (69.22%). This counts recorded months, not the number of separate delinquency episodes. The dictionary leaves codes -2 and 0 unexplained. Code 1 occurs 2,269 times in September but only 17 times in August. Check recording conventions before inferring a sudden deterioration.

## 4. Does the relationship persist within credit limit bands?

![Default rates by credit limit and September statement](figures/exposure.png)

The observed rate falls from 32.30% for limits up to NT$50,000 to 12.51% above NT$300,000 through NT$500,000. Prior underwriting could influence both the assigned limit and the risk mix. These data cannot estimate the effect of raising a limit.

Within every limit band, clients with a positive September status have a higher observed default rate than clients with other codes. For limits above NT$100,000 through NT$200,000 the comparison is 459/971 versus 480/3,804 (47.27% versus 12.62%). The highest band includes only 14 positive statuses. The appendix labels positive status as True. Grouping by limit leaves other differences uncontrolled.

September statements show no simple increasing gradient. The zero balance group has 27.84% defaults and the group above NT$100,000 has 19.40%. A statement amount alone does not capture ability to pay.

## 5. Payments and demographic audit

![September payment and age bands](figures/payments.png)

September zero payments coincide with 36.08% default, compared with 21.54% for payments from NT$1 to NT$5,000. A zero payment alone cannot establish that a payment was due. At the top end, only 93 clients paid over NT$100,000.

The 30-39 and 50-59 age groups show 20.20% and 25.25% default respectively. SEX codes 1 and 2 show 24.01% and 20.89%. EDUCATION codes 0, 5 and 6 cover 217 clients in total. MARRIAGE code 0 covers 30. The source does not define these codes. The appendix lists counts and rates for each category. These four demographic fields are reserved for audits. Group differences here do not establish causes or assess the fairness of any future model.

## 6. Shared information across months

![Spearman correlations of amounts and the outcome](figures/correlations.png)

Spearman correlation compares ranks, reducing sensitivity to extreme amounts. The September statement correlates at 0.910 with August and 0.729 with April. Adjacent statements carry overlapping information, which can complicate attributing effects to one month. September statement, payment and credit limit correlations with default are -0.026, -0.162 and -0.180. A weak monotone association can hide nonlinear patterns. No features were selected. Nominal codes and ambiguous status scales were kept out of this matrix.

## Interpretation and leakage controls

- Each rate divides defaults by clients in its group. Amount intervals include the upper endpoint. The 95% Wilson intervals describe binomial sampling uncertainty under independent observations. They do not address selection bias, multiple comparisons or future drift.
- The loader verifies the workbook and the pinned training ID digest. It selects records by ID before building the analysis frame and drops ID. No other partition's labels or features enter the summaries. The source is a single XLS sheet, so the reader must parse the underlying workbook.
- Keep the next-month label out of inputs. Confirm that statement, payment and status dates would be available at scoring time. No exact operational cutoff or independent later cohort is provided.
- Similar profiles can recur across clients. Avoid memorizing profiles or using target-based lookup tables. Fit any future imputation, scaling or encoding inside training folds. No preprocessing, calibration, model or threshold was fitted here.

Source: I-Cheng Yeh (2009), [UCI 350](https://doi.org/10.24432/C55S3H), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures and summaries computed on the training partition.
