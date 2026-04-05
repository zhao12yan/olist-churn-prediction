from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    data_dir: Path = Path("Data")
    output_dir: Path = Path("outputs")
    prediction_window_days: int = 90
    n_temporal_snapshots: int = 4
    min_delivered_orders_for_modeling: int = 2
    min_customer_age_days: int = 30
    max_recency_days_for_modeling: int = 180
    threshold_metric: str = "recall"
    min_threshold_precision: float = 0.01
    top_high_risk_customers: int = 20
    recommendations_per_customer: int = 5
    favorite_categories_per_customer: int = 3
    random_state: int = 42
    # Yeni: Customer-level temporal split için oranlar
    temporal_split_train_ratio: float = 0.6
    temporal_split_val_ratio: float = 0.2
    # Yeni: Feature engineering
    include_trend_features: bool = True
    include_rfm_features: bool = True
    trend_window_days: int = 30
    # Yeni: Baseline hesaplama
    calculate_baselines: bool = True
