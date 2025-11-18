from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance


@dataclass
class FeatureImportanceArtifacts:
    feature_importance_df: pd.DataFrame
    shap_values: shap._explanation.Explanation
    processed_feature_names: List[str]
    processed_matrix: pd.DataFrame


def _map_processed_to_original(processed_feature_names: List[str]) -> Dict[str, str]:
    mapping = {}
    for name in processed_feature_names:
        if "__" in name:
            _, feature = name.split("__", 1)
        else:
            feature = name

        if feature.count("_") and feature.split("_")[0] in {
            "country",
            "city",
            "marketing",
        }:
            original = feature.split("_", 1)[0]
        else:
            original = feature

        mapping[name] = original
    return mapping


def compute_feature_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test,
    scoring: str = "recall",
) -> FeatureImportanceArtifacts:
    features = pipeline.named_steps["featureengineer"].transform(X_test)
    preprocessor = pipeline.named_steps["columntransformer"]
    model = pipeline.named_steps["xgbclassifier"]

    X_test_processed = preprocessor.transform(features)
    processed_feature_names = preprocessor.get_feature_names_out()
    X_test_processed_df = pd.DataFrame(
        X_test_processed,
        columns=processed_feature_names,
        index=X_test.index,
    )

    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        n_jobs=-1,
        random_state=84,
        scoring=scoring,
    )
    permutation_scores = perm.importances_mean

    explainer = shap.TreeExplainer(model, X_test_processed_df)
    shap_values = explainer(X_test_processed_df, check_additivity=False)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    max_abs_shap = np.abs(shap_values.values).max(axis=0)

    mapping = _map_processed_to_original(processed_feature_names.tolist())

    processed_df = pd.DataFrame(
        {
            "Processed Features": processed_feature_names,
            "XGB Built-in Importance": model.feature_importances_,
            "Mean Absolute SHAP": mean_abs_shap,
            "Max Absolute SHAP": max_abs_shap,
            "Original Features": [
                mapping.get(name, name) for name in processed_feature_names
            ],
        }
    )

    original_df = processed_df.groupby("Original Features").agg(
        {
            "XGB Built-in Importance": "sum",
            "Mean Absolute SHAP": "sum",
            "Max Absolute SHAP": "max",
        }
    )

    permutation_df = pd.DataFrame(
        {
            "Original Features": X_test.columns.tolist(),
            "Permutation Importance": permutation_scores,
        }
    )

    merged = original_df.merge(
        permutation_df,
        on="Original Features",
        how="left",
    ).sort_values(by="Permutation Importance", ascending=False)

    return FeatureImportanceArtifacts(
        feature_importance_df=merged.reset_index(drop=True),
        shap_values=shap_values,
        processed_feature_names=processed_feature_names.tolist(),
        processed_matrix=X_test_processed_df,
    )


def save_shap_summary(
    shap_values: shap._explanation.Explanation,
    processed_matrix: pd.DataFrame,
    output_path: Path,
    max_display: int = 15,
) -> None:
    shap.plots.beeswarm(
        shap_values,
        max_display=max_display,
        show=False,
    )
    import matplotlib.pyplot as plt

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

