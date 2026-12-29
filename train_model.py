"""Step 5: train AI models to predict task runtimes from the MEASURED benchmark.

Every prediction is made for task sizes the model did not see in training.
Uses no credits. Run:  python train_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

SEED, FOLDS = 7, 8
OPS = {"matrix": lambda n: n**3, "sort": lambda n: n * np.log2(n),
       "integrate": lambda n: n, "memory": lambda n: n}
MEM_MB = {"matrix": lambda n: 24 * n**2 / 1e6, "sort": lambda n: 8 * n / 1e6,
          "integrate": lambda n: 0 * n, "memory": lambda n: 0 * n + 67.1}


def features(df):
    """Only facts known before a task runs."""
    n = df["n"].astype(float)
    x = pd.DataFrame({"log_ops": 0.0, "log_mem": 0.0,
                      "log_threads": np.log(df["threads"])}, index=df.index)
    for task in OPS:
        rows = df["task"] == task
        x.loc[rows, "log_ops"] = np.log(OPS[task](n[rows]))
        x.loc[rows, "log_mem"] = np.log1p(MEM_MB[task](n[rows]))
        x[f"is_{task}"] = rows.astype(float)
    return x


def main():
    files = sorted(Path("results/raw").glob("benchmark_2*.csv"))
    if not files:
        sys.exit("No benchmark found. Run benchmark.py first.")
    source = files[-1]
    df = pd.read_csv(source)
    x, y = features(df), np.log(df["median_s"])
    groups = df["task"] + "_" + df["n"].astype(str)  # keeps 1, 2, 3 threads together

    models = {
        "Linear Regression": lambda: LinearRegression(),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=SEED),
    }
    folds = list(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(x, y, groups))
    true_ms, scores = df["median_s"] * 1000, {}
    for name, make in models.items():
        pred = np.zeros(len(df))
        for train, test in folds:
            pred[test] = np.exp(make().fit(x.iloc[train], y.iloc[train]).predict(x.iloc[test]))
        df[name] = pred
        error = np.abs(pred * 1000 - true_ms) / true_ms
        scores[name] = {"mae_ms": mean_absolute_error(true_ms, pred * 1000),
                        "rmse_ms": root_mean_squared_error(true_ms, pred * 1000),
                        "r2": r2_score(true_ms, pred * 1000),
                        "median_error": float(error.median()), "worst_error": float(error.max())}

    out = Path("results/processed")
    out.mkdir(parents=True, exist_ok=True)
    stamp = source.stem.replace("benchmark_", "")
    df.to_csv(out / f"predictions_{stamp}.csv", index=False)
    (out / f"model_scores_{stamp}.json").write_text(json.dumps(
        {"source": source.name, "seed": SEED, "folds": FOLDS, "rows": len(df),
         "sklearn": sklearn.__version__, "scores": scores}, indent=2))

    print(f"Data: {source.name} ({len(df)} measured settings)")
    print(f"Test: {FOLDS}-fold, task sizes in the test part are never seen in training\n")
    print(f"{'model':20}{'MAE':>9}{'RMSE':>10}{'R2':>8}{'typical error':>15}{'worst':>8}")
    for name, s in scores.items():
        print(f"{name:20}{s['mae_ms']:7.1f}ms{s['rmse_ms']:8.1f}ms{s['r2']:8.3f}"
              f"{s['median_error']:15.1%}{s['worst_error']:8.0%}")
    print("\nMedian error by task:")
    for name in models:
        e = np.abs(df[name] - df["median_s"]) / df["median_s"]
        print(f"  {name:20}" + "  ".join(f"{t} {v:.0%}" for t, v in e.groupby(df["task"]).median().items()))
    print(f"\nSaved to {out}/predictions_{stamp}.csv")


if __name__ == "__main__":
    main()
