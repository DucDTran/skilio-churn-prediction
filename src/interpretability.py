from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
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


def _get_model_from_pipeline(pipeline):
    """Extract the model from pipeline and detect its type."""
    # Find the model step (it's the last step that's not featureengineer or columntransformer
    step_names = list(pipeline.named_steps.keys())
    model_step_name = None
    
    for step_name in step_names:
        if step_name not in {"featureengineer", "columntransformer"}:
            model_step_name = step_name
            break
    
    if model_step_name is None:
        raise ValueError("Could not find model step in pipeline")
    
    model = pipeline.named_steps[model_step_name]
    return model, model_step_name


def _is_tree_model(model):
    """Check if model is a tree-based model."""
    from sklearn.ensemble import (
        AdaBoostClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier
    
    tree_models = (
        DecisionTreeClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        AdaBoostClassifier,
        GradientBoostingClassifier,
        XGBClassifier,
    )
    return isinstance(model, tree_models)


def _get_model_feature_importance(model):
    """Get feature importance from model, handling different model types."""
    if hasattr(model, "feature_importances_"):
        # Tree-based models
        return model.feature_importances_
    elif hasattr(model, "coef_"):
        # Linear models (Logistic Regression, SVM, etc.)
        return np.abs(model.coef_[0])
    else:
        # Models without built-in importance (KNN, etc.)
        return None


def compute_feature_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test,
    scoring: str = "recall",
) -> FeatureImportanceArtifacts:
    features = pipeline.named_steps["featureengineer"].transform(X_test)
    preprocessor = pipeline.named_steps["columntransformer"]
    model, model_step_name = _get_model_from_pipeline(pipeline)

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

    # Use appropriate SHAP explainer based on model type
    is_tree = _is_tree_model(model)
    if is_tree:
        explainer = shap.TreeExplainer(model, X_test_processed_df)
        shap_values = explainer(X_test_processed_df, check_additivity=False)
    else:
        # For linear models, use LinearExplainer
        explainer = shap.LinearExplainer(model, X_test_processed_df)
        shap_values = explainer(X_test_processed_df)
    
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    max_abs_shap = np.abs(shap_values.values).max(axis=0)

    mapping = _map_processed_to_original(processed_feature_names.tolist())

    # Get model-specific feature importance
    model_importance = _get_model_feature_importance(model)
    importance_name = "Model Built-in Importance"
    
    processed_df_data = {
        "Processed Features": processed_feature_names,
        "Mean Absolute SHAP": mean_abs_shap,
        "Max Absolute SHAP": max_abs_shap,
        "Original Features": [
            mapping.get(name, name) for name in processed_feature_names
        ],
    }
    
    if model_importance is not None:
        processed_df_data[importance_name] = model_importance
    
    processed_df = pd.DataFrame(processed_df_data)

    agg_dict = {
        "Mean Absolute SHAP": "sum",
        "Max Absolute SHAP": "max",
    }
    
    if model_importance is not None:
        agg_dict[importance_name] = "sum"
    
    original_df = processed_df.groupby("Original Features").agg(agg_dict)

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
        order=shap_values.abs.mean(0), show=False,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

