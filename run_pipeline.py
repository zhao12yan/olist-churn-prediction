from __future__ import annotations

from pprint import pprint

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


def build_snapshot_dataset(config: PipelineConfig, order_level, items_enriched):
    snapshot_frames = []
    latest_observation_frames = None
    max_purchase_date = order_level["order_purchase_timestamp"].max()

    for offset in range(config.n_temporal_snapshots - 1, -1, -1):
        snapshot_end_date = max_purchase_date - pd.Timedelta(days=offset * config.prediction_window_days)
        truncated_order_level = order_level[order_level["order_purchase_timestamp"] <= snapshot_end_date].copy()
        observation_frames = build_observation_frames(
            order_level=truncated_order_level,
            items_enriched=items_enriched,
            prediction_window_days=config.prediction_window_days,
        )
        latest_observation_frames = observation_frames

        customer_features = build_customer_features(
            obs_orders_df=observation_frames.obs_orders,
            obs_delivered_df=observation_frames.obs_delivered,
            obs_items_df=observation_frames.obs_items,
            cutoff_dt=observation_frames.cutoff_date,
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

    raw_data = load_raw_data(config.data_dir)
    prepared_data = prepare_order_level(raw_data)
    snapshot_frames, latest_observation_frames = build_snapshot_dataset(
        config=config,
        order_level=prepared_data.order_level,
        items_enriched=prepared_data.items_enriched,
    )
    model_df = pd.concat(snapshot_frames, ignore_index=True).sort_values("snapshot_date").reset_index(drop=True)
    feature_cols = get_feature_columns(model_df)

    split_data = split_model_data(
        model_df=model_df,
        feature_cols=feature_cols,
    )
    modeling = fit_and_evaluate_models(
        split_data=split_data,
        feature_cols=feature_cols,
        random_state=config.random_state,
        threshold_metric=config.threshold_metric,
        min_threshold_precision=config.min_threshold_precision,
    )
    all_scores_df = score_all_customers(
        final_model=modeling.final_model,
        model_df=modeling.score_snapshot_df,
        feature_cols=feature_cols,
    )
    recommendations_df = build_recommendations(
        obs_items=latest_observation_frames.obs_items,
        all_scores_df=all_scores_df,
        top_high_risk_customers=config.top_high_risk_customers,
        recommendations_per_customer=config.recommendations_per_customer,
        favorite_categories_per_customer=config.favorite_categories_per_customer,
    )

    all_scores_df.to_csv(config.output_dir / "customer_churn_scores.csv", index=False)
    modeling.importance_df.to_csv(config.output_dir / "feature_importance.csv", index=False)
    modeling.results_df.to_csv(config.output_dir / "validation_model_results.csv", index=False)
    if not recommendations_df.empty:
        recommendations_df.to_csv(config.output_dir / "high_risk_customer_recommendations.csv", index=False)

    print("Validation results:")
    print(modeling.results_df.to_string(index=False))
    print()
    print("Selected model:", modeling.best_model_name)
    print("Selected threshold:", round(modeling.best_threshold, 4))
    print()
    print("Test metrics:")
    pprint(modeling.test_metrics)
    print()
    print("Saved outputs to:", config.output_dir.resolve())


if __name__ == "__main__":
    main()
