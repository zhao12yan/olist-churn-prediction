from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_FILES = [
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
]


@dataclass
class RawData:
    customers: pd.DataFrame
    order_items: pd.DataFrame
    order_payments: pd.DataFrame
    order_reviews: pd.DataFrame
    orders: pd.DataFrame
    products: pd.DataFrame
    category_translation: pd.DataFrame


@dataclass
class PreparedData:
    order_level: pd.DataFrame
    items_enriched: pd.DataFrame


@dataclass
class ObservationFrames:
    cutoff_date: pd.Timestamp
    obs_orders: pd.DataFrame
    future_orders: pd.DataFrame
    obs_delivered: pd.DataFrame
    future_delivered: pd.DataFrame
    obs_items: pd.DataFrame


def validate_data_dir(data_dir: Path) -> None:
    missing_files = [file_name for file_name in REQUIRED_FILES if not (data_dir / file_name).exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing required data files: {missing_files}")


def load_raw_data(data_dir: Path) -> RawData:
    validate_data_dir(data_dir)
    return RawData(
        customers=pd.read_csv(data_dir / "olist_customers_dataset.csv"),
        order_items=pd.read_csv(data_dir / "olist_order_items_dataset.csv"),
        order_payments=pd.read_csv(data_dir / "olist_order_payments_dataset.csv"),
        order_reviews=pd.read_csv(data_dir / "olist_order_reviews_dataset.csv"),
        orders=pd.read_csv(
            data_dir / "olist_orders_dataset.csv",
            parse_dates=[
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        ),
        products=pd.read_csv(data_dir / "olist_products_dataset.csv"),
        category_translation=pd.read_csv(data_dir / "product_category_name_translation.csv"),
    )


def prepare_order_level(raw_data: RawData) -> PreparedData:
    products = raw_data.products.merge(
        raw_data.category_translation,
        on="product_category_name",
        how="left",
    )
    products["product_category_name_english"] = products["product_category_name_english"].fillna(
        products["product_category_name"]
    )
    products["product_category_name_english"] = products["product_category_name_english"].fillna("unknown")

    items_enriched = raw_data.order_items.merge(
        products[["product_id", "product_category_name_english"]],
        on="product_id",
        how="left",
    )
    items_enriched["product_category_name_english"] = items_enriched["product_category_name_english"].fillna(
        "unknown"
    )

    item_agg = (
        items_enriched.groupby("order_id")
        .agg(
            order_total_price=("price", "sum"),
            order_total_freight=("freight_value", "sum"),
            num_items=("order_item_id", "count"),
            num_unique_products=("product_id", "nunique"),
            num_unique_sellers=("seller_id", "nunique"),
            num_unique_categories=("product_category_name_english", "nunique"),
        )
        .reset_index()
    )

    main_category = (
        items_enriched.groupby(["order_id", "product_category_name_english"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["order_id", "cnt"], ascending=[True, False])
        .drop_duplicates("order_id")
        .rename(columns={"product_category_name_english": "main_category"})[["order_id", "main_category"]]
    )
    item_agg = item_agg.merge(main_category, on="order_id", how="left")

    payments_agg = (
        raw_data.order_payments.groupby("order_id")
        .agg(
            payment_value_sum=("payment_value", "sum"),
            payment_installments_max=("payment_installments", "max"),
            payment_installments_mean=("payment_installments", "mean"),
            num_payment_types=("payment_type", "nunique"),
        )
        .reset_index()
    )

    reviews_agg = (
        raw_data.order_reviews.groupby("order_id")
        .agg(
            review_score_mean=("review_score", "mean"),
            review_score_min=("review_score", "min"),
            review_count=("review_score", "count"),
        )
        .reset_index()
    )

    order_level = (
        raw_data.orders.merge(
            raw_data.customers[["customer_id", "customer_unique_id", "customer_city", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(item_agg, on="order_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
    )

    order_level["is_delivered"] = (order_level["order_status"] == "delivered").astype(int)
    order_level["is_canceled"] = (order_level["order_status"] == "canceled").astype(int)
    order_level["is_unavailable"] = (order_level["order_status"] == "unavailable").astype(int)
    order_level["approval_delay_days"] = (
        order_level["order_approved_at"] - order_level["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    order_level["delivery_days"] = (
        order_level["order_delivered_customer_date"] - order_level["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    order_level["delivery_delay_days"] = (
        order_level["order_delivered_customer_date"] - order_level["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    order_level["is_late"] = (order_level["delivery_delay_days"] > 0).fillna(False).astype(int)

    return PreparedData(order_level=order_level, items_enriched=items_enriched)


def build_observation_frames(
    order_level: pd.DataFrame,
    items_enriched: pd.DataFrame,
    prediction_window_days: int,
) -> ObservationFrames:
    max_purchase_date = order_level["order_purchase_timestamp"].max()
    cutoff_date = max_purchase_date - pd.Timedelta(days=prediction_window_days)

    obs_orders = order_level[order_level["order_purchase_timestamp"] <= cutoff_date].copy()
    future_orders = order_level[
        (order_level["order_purchase_timestamp"] > cutoff_date)
        & (order_level["order_purchase_timestamp"] <= cutoff_date + pd.Timedelta(days=prediction_window_days))
    ].copy()

    obs_delivered = obs_orders[obs_orders["is_delivered"] == 1].copy()
    future_delivered = future_orders[future_orders["is_delivered"] == 1].copy()

    obs_items = obs_delivered[["order_id", "customer_unique_id"]].merge(
        items_enriched[["order_id", "product_id", "product_category_name_english"]],
        on="order_id",
        how="left",
    )

    return ObservationFrames(
        cutoff_date=cutoff_date,
        obs_orders=obs_orders,
        future_orders=future_orders,
        obs_delivered=obs_delivered,
        future_delivered=future_delivered,
        obs_items=obs_items,
    )
