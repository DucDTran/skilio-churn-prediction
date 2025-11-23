from __future__ import annotations

from typing import Dict, Tuple

import optuna
from loguru import logger
from optuna.samplers import TPESampler
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src.preprocessing import build_tree_preprocessor
from src.transformers import FeatureEngineer


def _objective(trial, pipeline, param_grid, X_train, y_train, cv):
    params = {}
    for name, values in param_grid.items():
        params[name] = trial.suggest_categorical(name, values)
    pipeline.set_params(**params)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        scoring="recall",
        cv=cv,
        n_jobs=-1,
    )
    return scores.mean()


def tune_tree_models(
    models: Dict[str, object],
    X_train,
    y_train,
    categorical_non_ordinal,
    categorical_ordinal,
    feature_engineer: FeatureEngineer,
    n_trials: int = 10,
    random_state: int = 84,
) -> Tuple[Dict[str, object], Dict[str, dict]]:
    tree_preprocessor = build_tree_preprocessor(
        categorical_non_ordinal=categorical_non_ordinal,
        categorical_ordinal=categorical_ordinal,
    )

    param_grids = {
        "Decision Tree": {
            "decisiontreeclassifier__max_depth": [3, 5, 7, 10],
            "decisiontreeclassifier__min_samples_leaf": [10, 20, 50],
        },
        "Random Forest": {
            "randomforestclassifier__n_estimators": [100, 300, 500],
            "randomforestclassifier__max_depth": [5, 7, 10, 15],
            "randomforestclassifier__max_features": ["sqrt", 0.5],
            "randomforestclassifier__min_samples_leaf": [10, 20, 50],
        },
        "ExtraTrees": {
            "extratreesclassifier__n_estimators": [100, 300, 500],
            "extratreesclassifier__max_features": ["sqrt", 0.5],
            "extratreesclassifier__min_samples_leaf": [10, 20, 50],
        },
        "AdaBoost": {
            "adaboostclassifier__n_estimators": [50, 100, 200],
            "adaboostclassifier__learning_rate": [0.01, 0.1, 1],
            "adaboostclassifier__estimator__max_depth": [1, 2, 3],
        },
        "XGBoost": {
            "xgbclassifier__n_estimators": [100, 300, 500],
            "xgbclassifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "xgbclassifier__max_depth": [3, 5, 7, 9],
            "xgbclassifier__subsample": [0.7, 0.8, 0.9, 1.0],
            "xgbclassifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "xgbclassifier__gamma": [0, 0.1, 0.2, 0.3],
            "xgbclassifier__scale_pos_weight": [3],
        },
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    tuned_models = {}
    best_params = {}

    sampler = TPESampler(seed=random_state)

    for name, model in models.items():
        if name not in param_grids:
            continue

        logger.info(f"Tuning {name} with Optuna ({n_trials} trials)")
        pipeline = make_pipeline(
            clone(feature_engineer),
            tree_preprocessor,
            model,
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def _wrapped(trial):
            return _objective(
                trial,
                pipeline,
                param_grids[name],
                X_train,
                y_train,
                cv,
            )

        study.optimize(_wrapped, n_trials=n_trials, show_progress_bar=False)

        pipeline.set_params(**study.best_params)
        pipeline.fit(X_train, y_train)

        tuned_models[name] = pipeline
        best_params[name] = study.best_params
        logger.info(
            f"{name} best recall={study.best_value:.4f} params={study.best_params}"
        )

    return tuned_models, best_params

