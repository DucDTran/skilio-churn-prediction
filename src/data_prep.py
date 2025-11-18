from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ExperimentConfig
from src.transformers import FeatureEngineer

TARGET_COL = "churn_label"
DROP_COLS = [
    "days_since_last_order",
    "orders_2024",
    "gmv_2024",
    "user_id",
]
CAT_COLS_NON_ORDINAL = ["country", "city", "marketing_source"]
CAT_COLS_ORDINAL = ["app_version_major"]


@dataclass
class DataBundle:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    numerical_cols: List[str]
    skewed_numeric_cols: List[str]
    categorical_non_ordinal: List[str]
    categorical_ordinal: List[str]
    feature_engineer: FeatureEngineer
    baseline_positive_rate: float


def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def _get_skewed_columns(df: pd.DataFrame, candidates: Sequence[str]) -> List[str]:
    available_cols = [col for col in candidates if col in df.columns]
    if not available_cols:
        return []
    skewness = df[available_cols].skew(numeric_only=True)
    return skewness[abs(skewness) >= 1].index.tolist()


def prepare_data(config: ExperimentConfig) -> DataBundle:
    raw = load_raw_data(str(config.data_path))
    y = raw[TARGET_COL]
    X = raw.drop(columns=[TARGET_COL])

    stratify = y if config.stratify else None

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=config.train_ratio,
        random_state=config.random_state,
        stratify=stratify,
    )

    val_fraction = config.val_ratio / (config.val_ratio + config.test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=val_fraction,
        random_state=config.random_state,
        stratify=y_temp if config.stratify else None,
    )

    feature_engineer = FeatureEngineer(drop_cols=DROP_COLS)
    X_train_fe = feature_engineer.fit_transform(X_train.copy())

    all_features = X_train_fe.columns.tolist()
    categorical_cols = CAT_COLS_NON_ORDINAL + CAT_COLS_ORDINAL
    numerical_cols = [col for col in all_features if col not in categorical_cols]
    skewed_numeric_cols = _get_skewed_columns(X_train_fe, numerical_cols)

    return DataBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        numerical_cols=numerical_cols,
        skewed_numeric_cols=skewed_numeric_cols,
        categorical_non_ordinal=CAT_COLS_NON_ORDINAL,
        categorical_ordinal=CAT_COLS_ORDINAL,
        feature_engineer=feature_engineer,
        baseline_positive_rate=y_train.mean(),
    )

