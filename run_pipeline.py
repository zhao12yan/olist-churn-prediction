from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from olist_churn.config import PipelineConfig
from olist_churn.data import build_observation_frames, load_raw_data, prepare_order_level
from olist_churn.features import (
    build_customer_features,
    build_model_frame,
    filter_model_population,
    get_feature_columns,
)
from olist_churn.modeling import fit_and_evaluate_models, score_all_customers, split_model_data
from olist_churn.recommendation import build_recommendations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def build_snapshot_dataset(
    config: PipelineConfig,
    order_level: pd.DataFrame,
    items_enriched: pd.DataFrame,
) -> tuple[list[pd.DataFrame], "ObservationFrames"]:
    snapshot_frames = []
    latest_observation_frames = None

    max_purchase_date = order_level["order_purchase_timestamp"].max()

    # Snapshot tarihlerinin gecmisi ve suani
    for offset in range(config.n_temporal_snapshots - 1, -1, -1):
        snapshot_end_date = max_purchase_date - pd.Timedelta(days=offset * config.prediction_window_days)
        truncated_order_level = order_level[order_level["order_purchase_timestamp"] <= snapshot_end_date].copy()

        observation_frames = build_observation_frames(
            order_level=truncated_order_level,
            items_enriched=items_enriched,
            prediction_window_days=config.prediction_window_days,
        )
        latest_observation_frames = observation_frames

        # Trend features için_onceki cutoff tarihi (eger ilk snapshot degil)
        cutoff_dt_previous = None
        if offset < config.n_temporal_snapshots - 1:
            cutoff_dt_previous = max_purchase_date - pd.Timedelta(
                days=(offset + 1) * config.prediction_window_days
            )

        customer_features = build_customer_features(
            obs_orders_df=observation_frames.obs_orders,
            obs_delivered_df=observation_frames.obs_delivered,
            obs_items_df=observation_frames.obs_items,
            cutoff_dt=observation_frames.cutoff_date,
            cutoff_dt_previous=cutoff_dt_previous if cutoff_dt_previous is not None else None,
            include_trend_features=config.include_trend_features,
            include_rfm_features=config.include_rfm_features,
        )
        model_df = build_model_frame(
            customer_features=customer_features,
            future_delivered=observation_frames.future_delivered,
        )
        model_df = filter_model_population(
            model_df=model_df,
            min_delivered_orders=config.min_delivered_orders_for_modeling,
            min_customer_age_days=config.min_customer_age_days,
            max_recency_days=config.max_recency_days_for_modeling,
        )
        model_df["snapshot_date"] = observation_frames.cutoff_date.normalize()
        snapshot_frames.append(model_df)

    if not snapshot_frames or latest_observation_frames is None:
        raise ValueError("No temporal snapshots could be created.")

    return snapshot_frames, latest_observation_frames


def main() -> None:
    config = PipelineConfig()
    config.output_dir.mkdir(exist_ok=True)

    logger.info("Loading and preparing data...")
    raw_data = load_raw_data(config.data_dir)
    prepared_data = prepare_order_level(raw_data)

    logger.info("Building temporal snapshots...")
    snapshot_frames, latest_observation_frames = build_snapshot_dataset(
        config=config,
        order_level=prepared_data.order_level,
        items_enriched=prepared_data.items_enriched,
    )
    model_df = (
        pd.concat(snapshot_frames, ignore_index=True)
        .sort_values("snapshot_date")
        .reset_index(drop=True)
    )
    feature_cols = get_feature_columns(model_df)

    logger.info(f"Total features: {len(feature_cols)}")
    logger.info(f"Total observations: {len(model_df)}")
    logger.info(f"Snapshot dates: {model_df['snapshot_date'].nunique()}")

    split_data = split_model_data(
        model_df=model_df,
        feature_cols=feature_cols,
    )

    logger.info(f"Split sizes: train={len(split_data.train_df)}, val={len(split_data.val_df)}, test={len(split_data.test_df)}")
    logger.info(f"Train churn rate: {split_data.y_train.mean():.4f}")
    logger.info(f"Val churn rate: {split_data.y_val.mean():.4f}")
    logger.info(f"Test churn rate: {split_data.y_test.mean():.4f}")

    logger.info("Training models with TimeSeriesSplit CV...")
    modeling = fit_and_evaluate_models(
        split_data=split_data,
        feature_cols=feature_cols,
        random_state=config.random_state,
        threshold_metric=config.threshold_metric,
        min_threshold_precision=config.min_threshold_precision,
        calculate_baselines=config.calculate_baselines,
    )

    logger.info("=== VALIDATION RESULTS ===")
    print(modeling.results_df.to_string(index=False))
    logger.info(f"Best model: {modeling.best_model_name}")
    logger.info(f"Best threshold: {modeling.best_threshold:.4f}")

    if modeling.cv_results:
        logger.info("=== TIME SERIES CROSS-VALIDATION ===")
        logger.info(f"CV ROC-AUC: mean={np.mean(modeling.cv_results['roc_auc']):.4f}, std={np.std(modeling.cv_results['roc_auc']):.4f}")

    logger.info("=== TEST METRICS ===")
    tm = modeling.test_metrics
    logger.info(f"Test ROC-AUC: {tm['test_roc_auc']:.4f}")
    logger.info(f"Test PR-AUC: {tm['test_pr_auc']:.4f}")
    logger.info(f"Test F1: {tm['test_f1']:.4f}")
    logger.info(f"Test Precision: {tm['test_precision']:.4f}")
    logger.info(f"Test Recall: {tm['test_recall']:.4f}")
    logger.info(f"Baseline majority F1: {modeling.baseline_metrics.get('majority_f1', 0):.4f}")
    logger.info("\nClassification Report:")
    print(tm["classification_report"])
    logger.info("Confusion Matrix:")
    print(tm["confusion_matrix"])

    logger.info("=== FEATURE IMPORTANCE (Top 15) ===")
    print(modeling.importance_df.head(15).to_string(index=False))

    logger.info("Scoring all customers on test snapshot...")
    all_scores_df = score_all_customers(
        final_model=modeling.final_model,
        model_df=modeling.score_snapshot_df,
        feature_cols=feature_cols,
    )

    logger.info("Generating recommendations for high-risk customers...")
    recommendations_df = build_recommendations(
        obs_items=latest_observation_frames.obs_items,
        all_scores_df=all_scores_df,
        top_high_risk_customers=config.top_high_risk_customers,
        recommendations_per_customer=config.recommendations_per_customer,
        favorite_categories_per_customer=config.favorite_categories_per_customer,
    )

    logger.info("Saving outputs...")
    all_scores_df.to_csv(config.output_dir / "customer_churn_scores.csv", index=False)
    modeling.importance_df.to_csv(config.output_dir / "feature_importance.csv", index=False)
    modeling.results_df.to_csv(config.output_dir / "validation_model_results.csv", index=False)
    recommendations_df.to_csv(config.output_dir / "high_risk_customer_recommendations.csv", index=False)

    logger.info(f"All outputs saved to: {config.output_dir.resolve()}")
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
