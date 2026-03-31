from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitData:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


@dataclass
class ModelingArtifacts:
    results_df: pd.DataFrame
    best_model_name: str
    best_threshold: float
    final_model: Pipeline
    score_snapshot_df: pd.DataFrame
    test_metrics: dict[str, object]
    importance_df: pd.DataFrame


def split_model_data(model_df: pd.DataFrame, feature_cols: list[str]) -> SplitData:
    snapshot_dates = sorted(model_df["snapshot_date"].unique())
    if len(snapshot_dates) < 3:
        raise ValueError("Temporal evaluation requires at least 3 snapshot dates.")

    train_dates = snapshot_dates[:-2]
    val_date = snapshot_dates[-2]
    test_date = snapshot_dates[-1]

    train_df = model_df[model_df["snapshot_date"].isin(train_dates)].copy()
    val_df = model_df[model_df["snapshot_date"] == val_date].copy()
    test_df = model_df[model_df["snapshot_date"] == test_date].copy()

    for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
        if split_df["churn"].nunique() < 2:
            raise ValueError(f"Temporal {split_name} split does not contain both churn classes.")

    return SplitData(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train=train_df[feature_cols],
        y_train=train_df["churn"],
        X_val=val_df[feature_cols],
        y_val=val_df["churn"],
        X_test=test_df[feature_cols],
        y_test=test_df["churn"],
    )


def build_models(random_state: int) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_depth=6,
                        max_iter=250,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def select_decision_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    metric: str,
    min_precision: float,
) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = precision[:-1]
    recall = recall[:-1]
    f1_scores = _safe_divide(2 * precision * recall, precision + recall)

    candidates = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision,
            "recall": recall,
            "f1": f1_scores,
        }
    )
    candidates = candidates[candidates["precision"] >= min_precision].copy()
    if candidates.empty:
        candidates = pd.DataFrame(
            {
                "threshold": thresholds,
                "precision": precision,
                "recall": recall,
                "f1": f1_scores,
            }
        )

    sort_column = "f1" if metric == "f1" else "recall"
    best_row = candidates.sort_values(
        [sort_column, "precision", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]
    return float(best_row["threshold"]), {
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1": float(best_row["f1"]),
    }


def fit_and_evaluate_models(
    split_data: SplitData,
    feature_cols: list[str],
    random_state: int,
    threshold_metric: str,
    min_threshold_precision: float,
) -> ModelingArtifacts:
    models = build_models(random_state=random_state)
    results = []
    trained_models: dict[str, Pipeline] = {}

    for name, model in models.items():
        model.fit(split_data.X_train, split_data.y_train)
        val_proba = model.predict_proba(split_data.X_val)[:, 1]
        val_pred = (val_proba >= 0.50).astype(int)

        results.append(
            {
                "model": name,
                "train_snapshot_count": split_data.train_df["snapshot_date"].nunique(),
                "val_snapshot_date": str(pd.Timestamp(split_data.val_df["snapshot_date"].iloc[0]).date()),
                "val_roc_auc": roc_auc_score(split_data.y_val, val_proba),
                "val_pr_auc": average_precision_score(split_data.y_val, val_proba),
                "val_f1_at_050": f1_score(split_data.y_val, val_pred),
                "val_positive_rate": float(split_data.y_val.mean()),
            }
        )
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values(
        ["val_roc_auc", "val_pr_auc"],
        ascending=[False, False],
    ).reset_index(drop=True)
    best_model_name = results_df.loc[0, "model"]
    best_model = trained_models[best_model_name]

    val_proba = best_model.predict_proba(split_data.X_val)[:, 1]
    best_threshold, threshold_metrics = select_decision_threshold(
        y_true=split_data.y_val,
        probabilities=val_proba,
        metric=threshold_metric,
        min_precision=min_threshold_precision,
    )

    X_trainval = pd.concat([split_data.X_train, split_data.X_val], axis=0)
    y_trainval = pd.concat([split_data.y_train, split_data.y_val], axis=0)

    final_model = build_models(random_state=random_state)[best_model_name]
    final_model.fit(X_trainval, y_trainval)

    test_proba = final_model.predict_proba(split_data.X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    test_metrics = {
        "train_snapshot_dates": [str(pd.Timestamp(date).date()) for date in sorted(split_data.train_df["snapshot_date"].unique())],
        "val_snapshot_date": str(pd.Timestamp(split_data.val_df["snapshot_date"].iloc[0]).date()),
        "test_snapshot_date": str(pd.Timestamp(split_data.test_df["snapshot_date"].iloc[0]).date()),
        "threshold_selection": threshold_metrics,
        "test_roc_auc": roc_auc_score(split_data.y_test, test_proba),
        "test_pr_auc": average_precision_score(split_data.y_test, test_proba),
        "test_positive_rate": float(split_data.y_test.mean()),
        "classification_report": classification_report(split_data.y_test, test_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(split_data.y_test, test_pred),
    }

    perm = permutation_importance(
        final_model,
        split_data.X_test,
        split_data.y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="average_precision",
    )
    importance_df = (
        pd.DataFrame({"feature": feature_cols, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return ModelingArtifacts(
        results_df=results_df,
        best_model_name=best_model_name,
        best_threshold=best_threshold,
        final_model=final_model,
        score_snapshot_df=split_data.test_df.copy(),
        test_metrics=test_metrics,
        importance_df=importance_df,
    )


def score_all_customers(final_model: Pipeline, model_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    scores = model_df[["customer_unique_id", "snapshot_date", "churn"]].copy()
    scores["churn_probability"] = final_model.predict_proba(model_df[feature_cols])[:, 1]
    scores["risk_segment"] = pd.cut(
        scores["churn_probability"],
        bins=[0.0, 0.30, 0.60, 1.0],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )
    return scores
