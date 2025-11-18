from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Row-wise feature builder to keep leakage barriers intact.
    """

    def __init__(self, drop_cols: Optional[Iterable[str]] = None, epsilon: float = 1e-6):
        self.drop_cols = tuple(drop_cols) if drop_cols is not None else None
        self.epsilon = epsilon

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        eps = self.epsilon

        def safe_div(num, denom):
            return num / (denom + eps)

        df["engagement_velocity"] = safe_div(df["sessions_30d"], df["sessions_90d"])
        df["tenure_normalized_sessions"] = safe_div(df["sessions_90d"], df["reg_days"])
        df["gmv_per_session"] = safe_div(df["gmv_2024"], df["sessions_90d"])
        df["service_interaction_score"] = (
            df["support_tickets_2024"] + df["refunds_count_2024"]
        )
        df["profitability_proxy"] = df["gmv_2024"] * (
            1 - df["discount_rate_2024"] - df["refund_rate_2024"]
        )
        df["interaction_conversion"] = safe_div(
            df["orders_30d"],
            (df["search_queries_30d"] + df["median_pages_viewed_30d"]).clip(lower=1),
        )
        df["recency_tenure_ratio"] = safe_div(df["days_since_last_order"], df["reg_days"])
        df["orders_per_session"] = safe_div(df["orders_2024"], df["sessions_90d"])
        df["gmv_per_order"] = safe_div(df["gmv_2024"], df["orders_2024"])
        df["refund_stability"] = safe_div(
            df["refunds_count_2024"], df["orders_2024"]
        )

        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)

        drop_cols = list(self.drop_cols) if self.drop_cols is not None else []
        return df.drop(columns=drop_cols, errors="ignore")


