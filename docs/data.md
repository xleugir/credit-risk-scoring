# UCI 350 data contract

[Official archive](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip)
retrieved on 2026-12-29. The extracted workbook SHA-256 recorded at intake is
`30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
This local reference detects changes on subsequent reads. It is not a publisher signature.
The second row supplies the headers. Each of the 30,000 rows represents one cardholder.

## Fields

The [UCI dictionary](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
describes 23 features. Amounts are in New Taiwan dollars.

| Field | Meaning | Role |
| --- | --- | --- |
| ID | Unique integer client identifier | Partition key only |
| LIMIT_BAL | Credit limit including supplementary credit | Input |
| SEX | 1 male, 2 female | Audit only |
| EDUCATION | 1 graduate school, 2 university, 3 high school, 4 other | Audit only |
| MARRIAGE | 1 married, 2 single, 3 other | Audit only |
| AGE | Age in years | Audit only |
| default payment next month | Renamed to default_next_month, 1 default, 0 no default | Outcome |

The other 18 inputs are ordered from newest to oldest.

| Month in 2005 | Repayment status | Statement amount | Payment amount |
| --- | --- | --- | --- |
| September | PAY_0 | BILL_AMT1 | PAY_AMT1 |
| August | PAY_2 | BILL_AMT2 | PAY_AMT2 |
| July | PAY_3 | BILL_AMT3 | PAY_AMT3 |
| June | PAY_4 | BILL_AMT4 | PAY_AMT4 |
| May | PAY_5 | BILL_AMT5 | PAY_AMT5 |
| April | PAY_6 | BILL_AMT6 | PAY_AMT6 |

UCI describes -1 as on time, 1 through 8 as months late and 9 as at least nine months late.
Leave undocumented codes uninterpreted. There is no PAY_1.

## Reproduction

Sort by ID and stratify on the outcome at every call to train_test_split with random_state=42.
Set aside 6,000 for the locked test, then split the other 24,000 into 18,000 training
and 6,000 remaining. Halve the latter into calibration and validation in that order.
Only training is available for exploration. This random split cannot measure temporal drift.

Each local data/splits/*.txt file contains ascending decimal IDs, one per line with LF endings.
The local manifest records their SHA-256 digests and the original source access date.
Rebuilding checks existing files and refuses conflicting content.
The explicit integration test replays the split in reversed input order, checks all hashes
and verifies disjointness and complete coverage without scoring any clients.
