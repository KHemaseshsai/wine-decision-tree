# Evaluating decision tree depth on Wine

Which depth improves classification across all three cultivars? This experiment measures the effect of depth on identical validation folds, then tests the selected tree on unseen rows.

**Scope and limitations.** Only 36 rows are held out. A single mistake changes accuracy by 2.78 percentage points. One split cannot establish which depth will work best on other wine collections. The separate baseline follows the supplied practical brief. The original Sheet 3 code and inputs were unavailable, so an exact reproduction remains unverified.

## Reproduce the experiment

Extract the archive and open a terminal inside wine-tree. Tested with Python 3.12.16. The dataset ships with scikit-learn. Only package installation requires internet access.

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Read PLAN.md for the initial design. The runner executes baseline.py, evaluate.py, regression.py and checks.py in order. A successful run prints candidate scores, the test report metrics, regression errors and 11/11 passed. It refreshes outputs while preserving first_run.txt, the original baseline.

## Data and method

The [Wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) comes from sklearn.datasets.load_wine. It contains 178 wines, 13 numeric features and class IDs 0, 1 and 2. The regression arrays are self-created and independent of the classifier.

- A stratified 80/20 split with seed 42 produced 142 development rows (47, 57, 38) and 36 test rows (12, 14, 10).
- The pipeline feeds raw features directly to a Gini decision tree with best splits, seed 42 and other defaults. Threshold splits need no scaling here. Each fold learns its thresholds from its training rows alone.
- GridSearchCV used five identical shuffled stratified folds (seed 42) for all 12 combinations. Minimum leaf sizes were 1, 3 and 5. Macro F1 gives each cultivar equal weight. Candidate order breaks exact ties by lower depth limit, then smaller minimum leaf size.
- The winning configuration was refitted on all 142 development rows. Using test errors to adjust the configuration would bias the final estimate because the test labels would influence model selection.

## What changed with depth?

Minimum leaf size stays at 1. Gap means training minus validation macro F1. Values are rounded after averaging.

| Depth cap | Train accuracy | Validation accuracy | Train F1 | Validation F1 | Gap |
|---|---:|---:|---:|---:|---:|
| 1 | .6743 | .6268 | .5300 | .4928 | .0372 |
| 3 | .9965 | .8951 | .9968 | .8987 | .0981 |
| 5 | 1.0000 | .9022 | 1.0000 | .9055 | .0945 |
| Unlimited | 1.0000 | .9022 | 1.0000 | .9055 | .0945 |

Depth 1 has the smallest gap but underfits. Two leaves can predict at most two of three classes. Moving from depth 3 to 5 adds only .0068 validation F1. Removing the cap adds nothing. The selected cap was 5 with minimum leaf size 1. The fitted tree used four levels of splits and eight leaves.

## Held-out results

**34/36 correct, accuracy 94.44%, macro F1 0.94574.** Rows are true classes and columns are predictions.

| Actual | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|
| Class 0 | 11 | 1 | 0 |
| Class 1 | 0 | 14 | 0 |
| Class 2 | 0 | 1 | 9 |

Class 1 precision is 14/(1+14+1) = 0.875. Recall is 14/14 = 1. Both false positives can be traced in the exported rules using the original zero-based row IDs.

- Row 134 belonged to class 2. Color intensity 5.45 exceeded 3.82, flavanoids 0.58 fell below 1.58 and ash alkalinity 17.50 fell just below 17.65. This branch predicted class 1 from a single development example. That tiny leaf makes the decision fragile.
- Row 38 belonged to class 0. Color intensity 3.70, ash 2.10 and OD ratio 2.69 all fell below the branch thresholds of 3.82, 3.00 and 3.73. It reached a leaf containing 49 class 1 development examples.

## Regression and boundary checks

For actual [3, -1, 2, 7] and predicted [2, -1, 4, 6], MAE = (1+0+2+1)/4 = 1. MSE = 1.5, RMSE = 1.22474 and R² = 0.81679. Exact predictions on [0, 0, -1] gave MAE 0. Empty arrays raised ValueError as expected.

## Evidence in outputs/

- first_run.txt and baseline.txt preserve the original and latest baseline.
- candidates.csv includes all five validation F1 scores per configuration. results.txt contains the printed comparison and per-class metrics.
- tree.txt, predictions.csv and matrix.csv contain the fitted rules, test labels and counts.
- regression.txt and test_report.md record numeric results and the checks with expected and observed values.

## Implementation references

- [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Preprocessing and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Decision tree example](https://scikit-learn.org/stable/auto_examples/tree/plot_iris_dtc.html)
- [scikit-learn repository](https://github.com/scikit-learn/scikit-learn)
- [pandas CSV export](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html)
