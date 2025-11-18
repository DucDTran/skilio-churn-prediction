from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd
from loguru import logger
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor
from src.transformers import FeatureEngineer
from sklearn.base import clone


def get_models(random_state: int = 84) -> Dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            random_state=random_state,
            class_weight="balanced",
        ),
        "K-Nearest Neighbours": KNeighborsClassifier(),
        "Support Vector": SVC(
            random_state=random_state,
            probability=True,
            class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "ExtraTrees": ExtraTreesClassifier(
            random_state=random_state,
            class_weight="balanced_subsample",
        ),
        "AdaBoost": AdaBoostClassifier(
            random_state=random_state,
            estimator=DecisionTreeClassifier(class_weight="balanced"),
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "XGBoost": XGBClassifier(random_state=random_state),
    }


def build_pipelines(
    models: Dict[str, object],
    numerical_cols,
    skewed_cols,
    cat_non_ordinal,
    cat_ordinal,
    feature_engineer: FeatureEngineer,
) -> Dict[str, Pipeline]:
    linear_preprocessor = build_linear_preprocessor(
        numerical_cols=numerical_cols,
        skewed_numerical_cols=skewed_cols,
        categorical_non_ordinal=cat_non_ordinal,
        categorical_ordinal=cat_ordinal,
    )

    tree_preprocessor = build_tree_preprocessor(
        categorical_non_ordinal=cat_non_ordinal,
        categorical_ordinal=cat_ordinal,
    )

    pipelines = {}
    for name, model in models.items():
        if name in {"Logistic Regression", "Support Vector", "K-Nearest Neighbours"}:
            pipelines[name] = make_pipeline(
                clone(feature_engineer),
                linear_preprocessor,
                model,
            )
        else:
            pipelines[name] = make_pipeline(
                clone(feature_engineer),
                tree_preprocessor,
                model,
            )
    return pipelines


def fit_pipelines(
    pipelines: Dict[str, Pipeline],
    X_train,
    y_train,
) -> Dict[str, Pipeline]:
    fitted = {}
    for name, pipeline in pipelines.items():
        logger.info(f"Fitting {name} model")
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
    return fitted


@dataclass
class EvaluationArtifacts:
    metrics: pd.DataFrame


def evaluate_pipelines(
    pipelines: Dict[str, Pipeline],
    datasets: Dict[str, Tuple[pd.DataFrame, pd.Series]],
) -> EvaluationArtifacts:
    rows = []
    for model_name, pipeline in pipelines.items():
        for split_name, (X_split, y_split) in datasets.items():
            y_pred = pipeline.predict(X_split)
            y_prob = pipeline.predict_proba(X_split)[:, 1]

            precision_curve, recall_curve, _ = precision_recall_curve(y_split, y_prob)
            fpr, tpr, _ = roc_curve(y_split, y_prob)

            tn, fp, fn, tp = confusion_matrix_values(y_split, y_pred)

            rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "accuracy": accuracy_score(y_split, y_pred),
                    "f1_score": f1_score(y_split, y_pred),
                    "ROC-AUC": roc_auc_score(y_split, y_prob),
                    "PR-AUC": auc(recall_curve, precision_curve),
                    "precision": precision_score(y_split, y_pred),
                    "recall": recall_score(y_split, y_pred),
                    "specificity": tn / (tn + fp),
                    "false_positive_rate": fp / (fp + tn),
                    "false_negative_rate": fn / (fn + tp),
                }
            )

    return EvaluationArtifacts(
        metrics=pd.DataFrame(rows),
    )


def confusion_matrix_values(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn, fp, fn, tp

