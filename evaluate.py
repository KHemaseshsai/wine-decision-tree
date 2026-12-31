import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (classification_report, confusion_matrix, f1_score)
from baseline import inputs, OUT


def select(x, y, folds):
    grid = {"max_depth": [1, 3, 5, None], "min_samples_leaf": [1, 3, 5]}
    search = GridSearchCV(DecisionTreeClassifier(random_state=42), grid,
                          scoring=["accuracy", "f1_macro"], refit="f1_macro",
                          cv=folds, return_train_score=True, error_score="raise")
    search.fit(x, y)
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        row = dict(depth=params["max_depth"] or "unlimited", leaf=params["min_samples_leaf"])
        for name in ["accuracy", "f1_macro"]:
            row["train_" + name] = results["mean_train_" + name][i]
            row["val_" + name] = results["mean_test_" + name][i]
            row["gap_" + name] = row["train_" + name] - row["val_" + name]
        for k in range(len(folds)):
            row[f"fold_{k+1}_f1"] = results[f"split{k}_test_f1_macro"][i]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "candidates.csv", index=False)
    print(table.iloc[:, :8].round(4).to_string(index=False))
    print("Chosen", search.best_params_)
    return search.best_estimator_


if __name__ == "__main__":
    x, test, y, truth, folds = inputs()
    model = select(x, y, folds)
    pred = model.predict(test)
    labels = [0, 1, 2]
    names = [f"class_{k}" for k in labels]
    matrix = pd.DataFrame(confusion_matrix(truth, pred, labels=labels),
                          index=names, columns=names)
    matrix.index.name = "actual"
    matrix.columns.name = "predicted"
    matrix.to_csv(OUT / "matrix.csv")
    rows = pd.DataFrame({"actual": truth, "predicted": pred})
    rows.to_csv(OUT / "predictions.csv", index_label="wine_index")
    rules = export_text(model, feature_names=list(x.columns), decimals=5, show_weights=True)
    (OUT / "tree.txt").write_text(rules, encoding="utf-8")
    print("Fitted depth", model.get_depth(), "leaves", model.get_n_leaves())
    print(matrix)
    print(classification_report(truth, pred, target_names=names, digits=5, zero_division=0))
    print("Macro F1", f1_score(truth, pred, average="macro"))
    print("Mistakes by original Wine index")
    print(rows[rows.actual != rows.predicted])
