from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import sqrt
from baseline import OUT


def errors(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"MAE": mean_absolute_error(actual, predicted), "MSE": mse,
            "RMSE": sqrt(mse), "R2": r2_score(actual, predicted)}


if __name__ == "__main__":
    actual = [3, -1, 2, 7]
    predicted = [2, -1, 4, 6]
    report = f"Actual {actual}\nPredicted {predicted}\n{errors(actual, predicted)}\n"
    print(report)
    (OUT / "regression.txt").write_text(report, encoding="utf-8")
