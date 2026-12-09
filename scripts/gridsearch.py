import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.model_selection import ParameterGrid

from .data_utils import load_stocks_data, make_features_and_target


def blocking_time_series_split(dates, n_splits=10, min_train_days=504):
    """Blocking/expanding time-series split by unique dates.

    - Expanding train window (starts at beginning).
    - Contiguous validation block after train.
    - No overlap between train and validation.
    - First train fold has at least min_train_days (~2 trading years).
    """
    dates = pd.Series(pd.Index(dates).sort_values().unique())
    n = len(dates)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    # Reserve first min_train_days for initial training, split remainder into n_splits val blocks
    remaining = n - min_train_days
    if remaining <= n_splits:
        raise ValueError("Not enough data for requested splits and min_train_days")
    test_size = remaining // n_splits
    splits = []
    for i in range(n_splits):
        train_end = min_train_days + i * test_size  # exclusive index
        val_start = train_end
        val_end = train_end + test_size if i < n_splits - 1 else n
        if val_start >= n or val_end <= val_start:
            break
        train_dates = set(dates.iloc[:train_end])
        val_dates = set(dates.iloc[val_start:val_end])
        splits.append((train_dates, val_dates))
    return splits


def plot_cv_splits(splits, all_dates, out_path):
    """Plot blocking time series split (train/validation blocks per fold)."""
    all_dates = pd.Index(pd.Series(all_dates).sort_values().unique())
    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    fig, ax = plt.subplots(figsize=(12, 6))
    for fold, (train_dates, val_dates) in enumerate(splits):
        train_idx = [date_to_pos[d] for d in all_dates if d in train_dates]
        val_idx = [date_to_pos[d] for d in all_dates if d in val_dates]
        ax.scatter(train_idx, [fold] * len(train_idx), c="tab:blue", s=2, marker="s", label="Train" if fold == 0 else "")
        ax.scatter(val_idx, [fold] * len(val_idx), c="tab:orange", s=2, marker="s", label="Validation" if fold == 0 else "")
    ax.set_xlabel("Date index (sorted unique trading days)")
    ax.set_ylabel("Fold")
    ax.set_title("Blocking Time Series Split")
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def get_pipeline(model_name, params=None):
    params = params or {}
    if model_name == "logreg":
        model = LogisticRegression(max_iter=1000, **params)
    elif model_name == "rf":
        model = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def evaluate_fold(pipe, X_train, y_train, X_val, y_val):
    pipe.fit(X_train, y_train)
    # Probabilities for class 1
    if hasattr(pipe, "predict_proba"):
        val_prob = pipe.predict_proba(X_val)[:, 1]
        train_prob = pipe.predict_proba(X_train)[:, 1]
    else:
        val_prob = pipe.decision_function(X_val)
        train_prob = pipe.decision_function(X_train)
    val_pred = (val_prob >= 0.5).astype(int)
    train_pred = (train_prob >= 0.5).astype(int)

    def metrics(y_true, pred, prob):
        out = {
            "accuracy": accuracy_score(y_true, pred),
            "logloss": log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6)),
        }
        # AUC needs both classes
        if len(np.unique(y_true)) > 1:
            out["auc"] = roc_auc_score(y_true, prob)
        else:
            out["auc"] = np.nan
        return out

    return metrics(y_train, train_pred, train_prob), metrics(y_val, val_pred, val_prob), pipe


def run_gridsearch():
    os.makedirs("results/cross-validation", exist_ok=True)
    stocks = load_stocks_data()
    data, feature_cols = make_features_and_target(stocks)

    # Train/test split: test starts from 2017
    train = data[data.index.get_level_values("date") < "2017-01-01"].copy()
    test = data[data.index.get_level_values("date") >= "2017-01-01"].copy()
    train_dates = train.index.get_level_values("date").unique()

    # 10 folds, first train fold > 2 years (~504 trading days)
    splits = blocking_time_series_split(train_dates, n_splits=10, min_train_days=504)
    plot_cv_splits(splits, train_dates, "results/cross-validation/blocking_time_series_split.png")

    # Small grid (kept small for runtime)
    grid = [
        ("logreg", {"C": 0.1, "class_weight": "balanced"}),
        ("logreg", {"C": 1.0, "class_weight": "balanced"}),
        ("rf", {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 50}),
    ]

    all_rows = []
    best = None
    for model_name, params in grid:
        fold_rows = []
        for fold, (train_dates_set, val_dates_set) in enumerate(splits):
            tr = train[train.index.get_level_values("date").isin(train_dates_set)]
            va = train[train.index.get_level_values("date").isin(val_dates_set)]
            X_tr, y_tr = tr[feature_cols], tr["target"]
            X_va, y_va = va[feature_cols], va["target"]
            pipe = get_pipeline(model_name, params)
            tr_m, va_m, fitted = evaluate_fold(pipe, X_tr, y_tr, X_va, y_va)
            fold_rows.append({"fold": fold, "set": "train", **tr_m})
            fold_rows.append({"fold": fold, "set": "validation", **va_m})
        # aggregate
        val_df = pd.DataFrame([r for r in fold_rows if r["set"] == "validation"])
        mean_auc = val_df["auc"].mean()
        record = {
            "model_name": model_name,
            "params": params,
            "mean_val_auc": float(mean_auc),
            "mean_val_accuracy": float(val_df["accuracy"].mean()),
            "mean_val_logloss": float(val_df["logloss"].mean()),
            "fold_rows": fold_rows,
        }
        all_rows.append(record)
        if best is None or mean_auc > best["mean_val_auc"]:
            best = record

    # Save CV metrics for best model (per fold train/val)
    best_rows = best["fold_rows"]
    metrics_df = pd.DataFrame(best_rows)[["fold", "set", "auc", "accuracy", "logloss"]]
    metrics_df.to_csv("results/cross-validation/ml_metrics_train.csv", index=False)

    # Plot metric (AUC) per fold
    plot_df = metrics_df.pivot(index="fold", columns="set", values="auc")
    ax = plot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_title("AUC per Fold (Best Model)")
    ax.set_xlabel("Fold")
    ax.set_ylabel("AUC")
    plt.tight_layout()
    plt.savefig("results/cross-validation/metric_train.png", dpi=150)
    plt.close()

    # Save selected model config (model_selection.py will refit/save pkl)
    os.makedirs("results/selected-model", exist_ok=True)
    selection = {
        "model_name": best["model_name"],
        "params": best["params"],
        "mean_val_auc": best["mean_val_auc"],
        "feature_cols": feature_cols,
        "n_splits": 10,
        "min_train_days": 504,
        "cv": "blocking_time_series_split",
    }
    with open("results/selected-model/selected_model.txt", "w") as f:
        f.write(json.dumps(selection, indent=2))

    # Also save full gridsearch summary
    summary = [{k: v for k, v in r.items() if k != "fold_rows"} for r in all_rows]
    with open("results/cross-validation/gridsearch_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Best model:", best["model_name"], best["params"])
    print("Mean val AUC:", best["mean_val_auc"])
    print("Saved: results/cross-validation/blocking_time_series_split.png")
    print("Saved: results/cross-validation/ml_metrics_train.csv")
    print("Saved: results/cross-validation/metric_train.png")
    print("Saved: results/selected-model/selected_model.txt")
    return best, splits, feature_cols


if __name__ == "__main__":
    run_gridsearch()
