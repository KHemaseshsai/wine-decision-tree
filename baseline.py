"""Standalone Wine walkthrough based on the practical brief."""
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def inputs():
    x, y = load_wine(as_frame=True, return_X_y=True)
    a, b, c, d = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    return a, b, c, d, list(cv.split(a, c))


if __name__ == "__main__":
    x, test, y, truth, folds = inputs()
    train, val = folds[0]
    tree = DecisionTreeClassifier(max_depth=1, random_state=42)
    tree.fit(x.iloc[train], y.iloc[train])
    report = (f"Development {x.shape}, test {test.shape}, classes 0/1/2\n"
              f"Development counts {y.value_counts().sort_index().tolist()}\n"
              f"Test counts {truth.value_counts().sort_index().tolist()}\n"
              f"Depth 1 fold 1 validation accuracy {tree.score(x.iloc[val], y.iloc[val]):.6f}\n")
    print(report)
    (OUT / "baseline.txt").write_text(report, encoding="utf-8")
