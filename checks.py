from math import isclose
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from baseline import inputs, OUT
from regression import errors

report = ["# Verification", "", "| ID | Input | Expected | Actual | Result |",
          "|---|---|---|---|---|"]
results = []


def check(case, expected, actual, ok):
    results.append(ok)
    status = "PASS" if ok else "FAIL"
    report.append(f"| T{len(results):02} | {case} | {expected} | {actual} | {status} |")


x, test, y, truth, folds = inputs()
rows = pd.read_csv(OUT / "predictions.csv", index_col=0)
cm = pd.read_csv(OUT / "matrix.csv", index_col=0).to_numpy()
grid = pd.read_csv(OUT / "candidates.csv")
overlap = len(x.index.intersection(test.index))
check("Wine split", "142 + 36, no shared rows", (len(x), len(test), overlap),
      (len(x), len(test), overlap) == (142, 36, 0))
indices = [i for train, val in folds for i in val]
check("Validation indices", "Each development row once, disjoint folds within each split",
      f"{len(set(indices))} unique, {len(indices)} total",
      sorted(indices) == list(range(142)) and all(set(a).isdisjoint(b) for a, b in folds))
check("Candidate scores", "12 combinations, best mean matches five fold scores",
      f"{len(grid)} rows, best {grid.val_f1_macro.max():.6f}",
      len(grid) == 12 and all(isclose(a, b) for a, b in zip(
          grid.val_f1_macro, grid.filter(regex="^fold_").mean(axis=1))))
p = rows.predicted
check("Saved predictions", "Test IDs and labels match, predictions within 0/1/2",
      f"{len(p)} rows, labels {sorted(set(p))}",
      rows.actual.equals(truth) and set(p) <= {0, 1, 2})
counts = pd.crosstab(rows.actual, p).reindex(index=range(3), columns=range(3), fill_value=0)
check("Matrix", "3 by 3, sum 36, all cells match predictions", (cm.shape, cm.sum().item()),
      cm.shape == (3, 3) and cm.sum() == len(test) and (cm == counts.to_numpy()).all())
for name, metric, denom in [("precision", precision_score, cm[:, 1].sum()),
                            ("recall", recall_score, cm[1].sum())]:
    manual = cm[1, 1] / denom
    actual = metric(truth, p, labels=[1], average=None)[0]
    check("Class 1 " + name, f"{cm[1,1]}/{denom}", actual, isclose(manual, actual))
manual = sum(2*cm[i,i]/(cm[i].sum()+cm[:,i].sum()) for i in range(3))/3
score = f1_score(truth, p, average="macro")
check("Macro F1", f"Matrix mean F1 {manual:.8f}", score, isclose(score, manual))
for case, a, b, expected in [
    ("Numeric MAE", [3,-1,2,7], [2,-1,4,6], 1.0),
    ("Exact predictions with duplicates", [0,0,-1], [0,0,-1], 0.0)]:
    value = errors(a, b)["MAE"]
    check(case, expected, value, isclose(value, expected, abs_tol=1e-12))
try:
    errors([], [])
    outcome = "accepted"
except ValueError:
    outcome = "ValueError"
check("Empty arrays", "ValueError", outcome, outcome == "ValueError")
report.append(f"\n{sum(results)}/{len(results)} passed.")
(OUT / "test_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(report[-1])
if not all(results):
    raise SystemExit(1)
