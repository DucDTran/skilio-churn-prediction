from __future__ import annotations

from typing import List

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


def build_linear_preprocessor(
    numerical_cols: List[str],
    skewed_numerical_cols: List[str],
    categorical_non_ordinal: List[str],
    categorical_ordinal: List[str],
) -> ColumnTransformer:
    skewed = [col for col in skewed_numerical_cols if col in numerical_cols]
    normal_features = [col for col in numerical_cols if col not in skewed]

    def _safe_log_transform(x):
        return np.log1p(np.clip(x, a_min=0, a_max=None))

    process_skewed = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(_safe_log_transform, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    process_normal = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    process_non_ordinal = Pipeline(
        steps=[
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    process_ordinal = Pipeline(
        steps=[
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("skewed_features", process_skewed, skewed),
            ("normal_features", process_normal, normal_features),
            ("non_ordinal_features", process_non_ordinal, categorical_non_ordinal),
            ("ordinal_features", process_ordinal, categorical_ordinal),
        ],
        remainder="passthrough",
    )


def build_tree_preprocessor(
    categorical_non_ordinal: List[str],
    categorical_ordinal: List[str],
) -> ColumnTransformer:
    process_non_ordinal = Pipeline(
        steps=[
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    process_ordinal = Pipeline(
        steps=[
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("non_ordinal_features", process_non_ordinal, categorical_non_ordinal),
            ("ordinal_features", process_ordinal, categorical_ordinal),
        ],
        remainder="passthrough",
    )

