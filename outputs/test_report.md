# Verification

| ID | Input | Expected | Actual | Result |
|---|---|---|---|---|
| T01 | Wine split | 142 + 36, no shared rows | (142, 36, 0) | PASS |
| T02 | Validation indices | Each development row once, disjoint folds within each split | 142 unique, 142 total | PASS |
| T03 | Candidate scores | 12 combinations, best mean matches five fold scores | 12 rows, best 0.905483 | PASS |
| T04 | Saved predictions | Test IDs and labels match, predictions within 0/1/2 | 36 rows, labels [0, 1, 2] | PASS |
| T05 | Matrix | 3 by 3, sum 36, all cells match predictions | ((3, 3), 36) | PASS |
| T06 | Class 1 precision | 14/16 | 0.875 | PASS |
| T07 | Class 1 recall | 14/14 | 1.0 | PASS |
| T08 | Macro F1 | Matrix mean F1 0.94574116 | 0.9457411645054665 | PASS |
| T09 | Numeric MAE | 1.0 | 1.0 | PASS |
| T10 | Exact predictions with duplicates | 0.0 | 0.0 | PASS |
| T11 | Empty arrays | ValueError | ValueError | PASS |

11/11 passed.
