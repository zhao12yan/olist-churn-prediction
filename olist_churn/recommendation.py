from __future__ import annotations

import pandas as pd


def build_recommendations(
    obs_items: pd.DataFrame,
    all_scores_df: pd.DataFrame,
    top_high_risk_customers: int,
    recommendations_per_customer: int,
    favorite_categories_per_customer: int,
) -> pd.DataFrame:
    customer_category_counts = (
        obs_items.groupby(["customer_unique_id", "product_category_name_english"])
        .size()
        .reset_index(name="purchase_count")
    )
    product_popularity = (
        obs_items.groupby(["product_id", "product_category_name_english"])
        .agg(
            purchase_count=("customer_unique_id", "size"),
            unique_customer_count=("customer_unique_id", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["product_category_name_english", "purchase_count", "unique_customer_count"],
            ascending=[True, False, False],
        )
    )
    customer_seen_products = (
        obs_items.groupby("customer_unique_id")["product_id"].apply(lambda values: set(values.dropna())).to_dict()
    )
    category_top_products = {
        category: frame[
            ["product_id", "product_category_name_english", "purchase_count", "unique_customer_count"]
        ].reset_index(drop=True)
        for category, frame in product_popularity.groupby("product_category_name_english")
    }

    def recommend_for_customer(customer_id: str) -> pd.DataFrame:
        seen_products = customer_seen_products.get(customer_id, set())
        customer_categories = (
            customer_category_counts[customer_category_counts["customer_unique_id"] == customer_id]
            .sort_values("purchase_count", ascending=False)
        )
        favorite_categories = (
            customer_categories["product_category_name_english"].dropna().head(favorite_categories_per_customer).tolist()
        )

        recommendation_frames = []
        for category in favorite_categories:
            candidates = category_top_products.get(category, pd.DataFrame()).copy()
            if candidates.empty:
                continue
            candidates = candidates[~candidates["product_id"].isin(seen_products)]
            if candidates.empty:
                continue
            candidates["recommendation_reason"] = f"Favorite category popular products: {category}"
            recommendation_frames.append(candidates.head(recommendations_per_customer))

        if not recommendation_frames:
            fallback = product_popularity[~product_popularity["product_id"].isin(seen_products)].copy()
            fallback["recommendation_reason"] = "Global popular fallback"
            return fallback.head(recommendations_per_customer).reset_index(drop=True)

        recommendations = pd.concat(recommendation_frames, ignore_index=True)
        return recommendations.drop_duplicates("product_id").head(recommendations_per_customer).reset_index(drop=True)

    high_risk_customers = (
        all_scores_df.sort_values("churn_probability", ascending=False).head(top_high_risk_customers).copy()
    )
    recommendation_rows = []
    for customer_id, churn_probability in zip(
        high_risk_customers["customer_unique_id"],
        high_risk_customers["churn_probability"],
    ):
        recommendations = recommend_for_customer(customer_id)
        if recommendations.empty:
            continue
        recommendations = recommendations.copy()
        recommendations.insert(0, "customer_unique_id", customer_id)
        recommendations.insert(1, "churn_probability", churn_probability)
        recommendation_rows.append(recommendations)

    if not recommendation_rows:
        return pd.DataFrame()
    return pd.concat(recommendation_rows, ignore_index=True)
