from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@st.cache_data
def load_csv(file_name: str) -> pd.DataFrame:
    path = OUTPUT_DIR / file_name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def format_percent(value: float) -> str:
    return f"{value:.1%}"


def risk_badge_counts(scores: pd.DataFrame) -> pd.Series:
    if "risk_segment" not in scores:
        return pd.Series(dtype="int64")
    return scores["risk_segment"].value_counts().reindex(["high", "medium", "low"]).dropna()


def render_missing_outputs() -> None:
    st.warning(
        "Output dosyalari bulunamadi. Once pipeline'i calistirin: "
        "`python run_pipeline.py`"
    )


def render_overview(scores: pd.DataFrame, model_results: pd.DataFrame) -> None:
    st.subheader("Genel Ozet")

    total_customers = len(scores)
    avg_risk = scores["churn_probability"].mean() if "churn_probability" in scores else 0
    high_risk_count = 0
    if "risk_segment" in scores:
        high_risk_count = int((scores["risk_segment"] == "high").sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Skorlanan Musteri", f"{total_customers:,}")
    col2.metric("Ortalama Churn Riski", format_percent(float(avg_risk)))
    col3.metric("Yuksek Riskli Musteri", f"{high_risk_count:,}")

    if not model_results.empty:
        best_row = model_results.sort_values(
            ["val_roc_auc", "val_pr_auc"], ascending=[False, False]
        ).iloc[0]
        st.caption(
            "En iyi validation modeli: "
            f"{best_row['model']} | ROC-AUC: {best_row['val_roc_auc']:.3f} | "
            f"PR-AUC: {best_row['val_pr_auc']:.3f}"
        )


def render_risk_distribution(scores: pd.DataFrame) -> None:
    st.subheader("Risk Dagilimi")
    counts = risk_badge_counts(scores)
    if counts.empty:
        st.info("Risk segmenti bilgisi bulunamadi.")
        return

    chart_data = counts.rename_axis("risk_segment").reset_index(name="customer_count")
    st.bar_chart(chart_data, x="risk_segment", y="customer_count")


def render_customer_table(scores: pd.DataFrame) -> None:
    st.subheader("Musteri Skorlari")

    risk_options = ["all"]
    if "risk_segment" in scores:
        risk_options += sorted(scores["risk_segment"].dropna().unique().tolist())

    selected_risk = st.selectbox("Risk segmenti", risk_options)
    min_probability = st.slider("Minimum churn olasiligi", 0.0, 1.0, 0.0, 0.01)

    filtered = scores.copy()
    if selected_risk != "all" and "risk_segment" in filtered:
        filtered = filtered[filtered["risk_segment"] == selected_risk]
    if "churn_probability" in filtered:
        filtered = filtered[filtered["churn_probability"] >= min_probability]
        filtered = filtered.sort_values("churn_probability", ascending=False)

    st.dataframe(filtered, use_container_width=True, hide_index=True)


def render_feature_importance(importance: pd.DataFrame) -> None:
    st.subheader("En Onemli Feature'lar")
    if importance.empty:
        st.info("Feature importance dosyasi bulunamadi.")
        return

    top_n = st.slider("Gosterilecek feature sayisi", 5, 30, 15)
    top_features = importance.head(top_n)
    st.bar_chart(top_features, x="feature", y="importance")


def render_recommendations(recommendations: pd.DataFrame) -> None:
    st.subheader("Yuksek Riskli Musteriler Icin Oneriler")
    if recommendations.empty:
        st.info("Oneri dosyasi bulunamadi veya bos.")
        return

    customer_ids = recommendations["customer_unique_id"].dropna().unique().tolist()
    selected_customer = st.selectbox("Musteri sec", customer_ids)
    customer_recs = recommendations[
        recommendations["customer_unique_id"] == selected_customer
    ].copy()
    st.dataframe(customer_recs, use_container_width=True, hide_index=True)


def render_model_results(model_results: pd.DataFrame) -> None:
    st.subheader("Validation Model Sonuclari")
    if model_results.empty:
        st.info("Model sonuc dosyasi bulunamadi.")
        return
    st.dataframe(model_results, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Olist Churn Dashboard", layout="wide")
    st.title("Olist Churn Prediction Dashboard")
    st.caption(
        "Bu arayuz, `run_pipeline.py` tarafindan uretilen churn skorlari ve "
        "onerileri gorsellestirir."
    )

    scores = load_csv("customer_churn_scores.csv")
    importance = load_csv("feature_importance.csv")
    recommendations = load_csv("high_risk_customer_recommendations.csv")
    model_results = load_csv("validation_model_results.csv")

    if scores.empty:
        render_missing_outputs()
        return

    render_overview(scores, model_results)

    tab_scores, tab_importance, tab_recommendations, tab_models = st.tabs(
        ["Skorlar", "Feature Importance", "Oneriler", "Model Sonuclari"]
    )

    with tab_scores:
        render_risk_distribution(scores)
        render_customer_table(scores)

    with tab_importance:
        render_feature_importance(importance)

    with tab_recommendations:
        render_recommendations(recommendations)

    with tab_models:
        render_model_results(model_results)


if __name__ == "__main__":
    main()
