from __future__ import annotations

import numpy as np
import pandas as pd


DROP_COLUMNS = [
    "customer_unique_id",
    "churn",
    "future_delivered_orders",
    "last_purchase_date",
    "first_purchase_date",
    "snapshot_date",
    "recent_orders_filled",
    "recent_spent_filled",
]


def build_customer_features(
    obs_orders_df: pd.DataFrame,
    obs_delivered_df: pd.DataFrame,
    obs_items_df: pd.DataFrame,
    cutoff_dt: pd.Timestamp,
    cutoff_dt_previous: pd.Timestamp | None = None,
    include_trend_features: bool = True,
    include_rfm_features: bool = True,
) -> pd.DataFrame:
    # Base aggregates from all orders (not just delivered)
    base = (
        obs_orders_df.groupby("customer_unique_id")
        .agg(
            total_orders_all=("order_id", "nunique"),
            delivered_orders=("is_delivered", "sum"),
            canceled_orders=("is_canceled", "sum"),
            unavailable_orders=("is_unavailable", "sum"),
        )
        .reset_index()
    )

    # Behavioral features from delivered orders
    delivered_feats = (
        obs_delivered_df.groupby("customer_unique_id")
        .agg(
            last_purchase_date=("order_purchase_timestamp", "max"),
            first_purchase_date=("order_purchase_timestamp", "min"),
            num_orders=("order_id", "nunique"),
            total_spent=("payment_value_sum", "sum"),
            avg_order_value=("payment_value_sum", "mean"),
            total_items=("num_items", "sum"),
            avg_items_per_order=("num_items", "mean"),
            avg_review_score=("review_score_mean", "mean"),
            avg_delivery_days=("delivery_days", "mean"),
            avg_delivery_delay_days=("delivery_delay_days", "mean"),
            late_delivery_rate=("is_late", "mean"),
            avg_installments=("payment_installments_mean", "mean"),
        )
        .reset_index()
    )

    # Item diversity
    item_diversity = (
        obs_items_df.groupby("customer_unique_id")
        .agg(
            unique_products=("product_id", "nunique"),
            unique_categories=("product_category_name_english", "nunique"),
        )
        .reset_index()
    )

    customer_features = (
        base.merge(delivered_feats, on="customer_unique_id", how="left")
        .merge(item_diversity, on="customer_unique_id", how="left")
    )

    # Derived rates and ratios
    customer_features["cancel_rate"] = (
        customer_features["canceled_orders"] / customer_features["total_orders_all"].replace(0, np.nan)
    )
    customer_features["unavailable_rate"] = (
        customer_features["unavailable_orders"] / customer_features["total_orders_all"].replace(0, np.nan)
    )
    customer_features["recency_days"] = (
        cutoff_dt - customer_features["last_purchase_date"]
    ).dt.total_seconds() / 86400
    customer_features["customer_age_days"] = (
        cutoff_dt - customer_features["first_purchase_date"]
    ).dt.total_seconds() / 86400 + 1
    customer_features["orders_per_month"] = (
        customer_features["num_orders"] / (customer_features["customer_age_days"] / 30).replace(0, np.nan)
    )
    customer_features["avg_spend_per_item"] = (
        customer_features["total_spent"] / customer_features["total_items"].replace(0, np.nan)
    )
    customer_features["delivered_order_ratio"] = (
        customer_features["delivered_orders"] / customer_features["total_orders_all"].replace(0, np.nan)
    )

    # --- RFM Features ---
    if include_rfm_features:
        rfm = (
            obs_delivered_df.groupby("customer_unique_id")
            .agg(
                rfm_recency=("order_purchase_timestamp", "max"),
                rfm_frequency=("order_id", "count"),
                rfm_monetary=("payment_value_sum", "sum"),
            )
            .reset_index()
        )
        rfm["rfm_recency_days"] = (cutoff_dt - rfm["rfm_recency"]).dt.total_seconds() / 86400
        rfm = rfm.drop(columns=["rfm_recency"])
        rfm = rfm.rename(
            columns={"rfm_frequency": "rfm_frequency", "rfm_monetary": "rfm_monetary"}
        )
        customer_features = customer_features.merge(rfm, on="customer_unique_id", how="left")

    # --- Trend Features (compare recent vs older activity) ---
    if include_trend_features:
        recent_cutoff = cutoff_dt - pd.Timedelta(days=30)
        recent_delivered = obs_delivered_df[
            obs_delivered_df["order_purchase_timestamp"] > recent_cutoff
        ].copy()

        if len(recent_delivered) > 0:
            recent_activity = (
                recent_delivered.groupby("customer_unique_id")
                .agg(
                    recent_30d_orders=("order_id", "count"),
                    recent_30d_spent=("payment_value_sum", "sum"),
                )
                .reset_index()
            )

            customer_features = customer_features.merge(recent_activity, on="customer_unique_id", how="left")
            customer_features["recent_30d_orders"] = customer_features["recent_30d_orders"].fillna(0)
            customer_features["recent_30d_spent"] = customer_features["recent_30d_spent"].fillna(0)

            customer_features["recent_order_ratio"] = (
                customer_features["recent_30d_orders"] / customer_features["num_orders"].replace(0, np.nan)
            )
            customer_features["recent_spend_ratio"] = (
                customer_features["recent_30d_spent"] / customer_features["total_spent"].replace(0, np.nan)
            )

        if cutoff_dt_previous is not None:
            previous_orders = obs_delivered_df[
                obs_delivered_df["order_purchase_timestamp"] <= cutoff_dt_previous
            ].copy()
            current_orders = obs_delivered_df[
                obs_delivered_df["order_purchase_timestamp"] > cutoff_dt_previous
            ].copy()

            if len(previous_orders) > 0:
                prev_activity = (
                    previous_orders.groupby("customer_unique_id")
                    .agg(prev_orders=("order_id", "count"), prev_spent=("payment_value_sum", "sum"))
                    .reset_index()
                )
                curr_activity = (
                    current_orders.groupby("customer_unique_id")
                    .agg(curr_orders=("order_id", "count"), curr_spent=("payment_value_sum", "sum"))
                    .reset_index()
                )
                trend = prev_activity.merge(curr_activity, on="customer_unique_id", how="outer")
                trend["order_momentum"] = (trend["curr_orders"].fillna(0) - trend["prev_orders"].fillna(0)) / (
                    trend["prev_orders"] + 1
                )
                trend["spend_momentum"] = (trend["curr_spent"].fillna(0) - trend["prev_spent"].fillna(0)) / (
                    trend["prev_spent"] + 1
                )
                trend = trend[["customer_unique_id", "order_momentum", "spend_momentum"]]

                customer_features = customer_features.merge(trend, on="customer_unique_id", how="left")
                customer_features["order_momentum"] = customer_features["order_momentum"].fillna(0)
                customer_features["spend_momentum"] = customer_features["spend_momentum"].fillna(0)

    return customer_features


def build_model_frame(customer_features: pd.DataFrame, future_delivered: pd.DataFrame) -> pd.DataFrame:
    """
    Churn tanımı: Prediction window'da (90 gün) hiç delivered sipariş yoksa churn=1.
    Bu, basit ve yaygın bir e-ticaret churn tanımıdır.
    """
    future_activity = (
        future_delivered.groupby("customer_unique_id")
        .agg(future_delivered_orders=("order_id", "nunique"))
        .reset_index()
    )

    model_df = customer_features.merge(future_activity, on="customer_unique_id", how="left")
    model_df["future_delivered_orders"] = model_df["future_delivered_orders"].fillna(0)
    model_df["churn"] = (model_df["future_delivered_orders"] == 0).astype(int)

    return model_df


def filter_model_population(
    model_df: pd.DataFrame,
    min_delivered_orders: int,
    min_customer_age_days: int,
    max_recency_days: int,
) -> pd.DataFrame:
    eligible_mask = (
        (model_df["delivered_orders"] >= min_delivered_orders)
        & (model_df["customer_age_days"] >= min_customer_age_days)
        & (model_df["recency_days"] <= max_recency_days)
    )
    return model_df[eligible_mask].copy()


def get_feature_columns(model_df: pd.DataFrame) -> list[str]:
    return [col for col in model_df.columns if col not in DROP_COLUMNS]
