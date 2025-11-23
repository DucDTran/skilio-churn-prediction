from __future__ import annotations

from pathlib import Path

import json
import pandas as pd
from loguru import logger

from src.config import ExperimentConfig
from src.data_prep import prepare_data
from src.evaluation import (
    compute_simple_baseline_metrics,
    evaluate_at_threshold,
    find_threshold_with_min_recall,
    plot_calibration,
    plot_confusion,
    plot_lift_gain,
    plot_roc_pr,
)
from src.interpretability import compute_feature_importance, save_shap_summary
from src.modeling import build_pipelines, evaluate_pipelines, fit_pipelines, get_models
from src.tuning import tune_tree_models
from src.utils import ensure_dir, set_global_seed


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def main() -> None:
    config = ExperimentConfig()
    set_global_seed(config.random_state)
    ensure_dir(config.artifacts_dir)

    logger.info("Preparing stratified train/val/test splits")
    data_bundle = prepare_data(config)

    logger.info("Training baseline pipelines")
    models = get_models(random_state=config.random_state)
    pipelines = build_pipelines(
        models=models,
        numerical_cols=data_bundle.numerical_cols,
        skewed_cols=data_bundle.skewed_numeric_cols,
        cat_non_ordinal=data_bundle.categorical_non_ordinal,
        cat_ordinal=data_bundle.categorical_ordinal,
        feature_engineer=data_bundle.feature_engineer,
    )

    baseline_models = fit_pipelines(
        pipelines=pipelines,
        X_train=data_bundle.X_train,
        y_train=data_bundle.y_train,
    )

    baseline_eval = evaluate_pipelines(
        baseline_models,
        datasets={
            "train": (data_bundle.X_train, data_bundle.y_train),
            "val": (data_bundle.X_val, data_bundle.y_val),
            "test": (data_bundle.X_test, data_bundle.y_test),
        },
    )

    save_dataframe(
        baseline_eval.metrics.sort_values(["model", "split"]),
        config.artifacts_dir / "baseline_metrics.csv",
    )

    logger.info("Tuning high-variance tree models with Optuna")
    overfit_candidates = {
        name: model
        for name, model in models.items()
        if name in config.models_to_tune
    }

    tuned_models, tuned_params = tune_tree_models(
        models=overfit_candidates,
        X_train=data_bundle.X_train,
        y_train=data_bundle.y_train,
        categorical_non_ordinal=data_bundle.categorical_non_ordinal,
        categorical_ordinal=data_bundle.categorical_ordinal,
        feature_engineer=data_bundle.feature_engineer,
        n_trials=config.optuna_trials,
        random_state=config.random_state,
    )

    tuned_eval = evaluate_pipelines(
        tuned_models,
        datasets={
            "train": (data_bundle.X_train, data_bundle.y_train),
            "val": (data_bundle.X_val, data_bundle.y_val),
            "test": (data_bundle.X_test, data_bundle.y_test),
        },
    )
    save_dataframe(
        tuned_eval.metrics.sort_values(["model", "split"]),
        config.artifacts_dir / "tuned_metrics.csv",
    )
    (config.artifacts_dir / "tuned_params.json").write_text(
        json.dumps(tuned_params, indent=2)
    )

    final_model_name = "Logistic Regression"
    final_model = tuned_models.get(final_model_name) or baseline_models[final_model_name]

    logger.info(f"Selecting operating threshold on validation set for {final_model_name}")
    val_probs = final_model.predict_proba(data_bundle.X_val)[:, 1]
    threshold_selection = find_threshold_with_min_recall(data_bundle.y_val, val_probs, min_recall=0.90, optimize_for="f1")

    test_probs = final_model.predict_proba(data_bundle.X_test)[:, 1]
    classification_metrics = evaluate_at_threshold(
        data_bundle.y_test,
        test_probs,
        threshold_selection.threshold,
        top_k_fraction=config.top_k_fraction,
    )

    baseline_ref = compute_simple_baseline_metrics(data_bundle.y_test)
    summary = pd.DataFrame(
        [
            {
                "model": "Simple baseline",
                **baseline_ref,
            },
            {
                "model": final_model_name,
                "threshold": threshold_selection.threshold,
                "roc_auc": classification_metrics.roc_auc,
                "pr_auc": classification_metrics.pr_auc,
                "precision": classification_metrics.precision,
                "recall": classification_metrics.recall,
                "f1": classification_metrics.f1,
                "lift@top_k": classification_metrics.lift_at_k,
                "recall@top_k": classification_metrics.recall_at_k,
            },
        ]
    )
    save_dataframe(summary, config.artifacts_dir / "final_summary.csv")

    plot_roc_pr(
        data_bundle.y_test,
        test_probs,
        config.artifacts_dir / "roc_pr.png",
    )
    plot_confusion(
        classification_metrics.confusion,
        config.artifacts_dir / "confusion_matrix.png",
    )
    plot_lift_gain(
        data_bundle.y_test,
        test_probs,
        config.artifacts_dir / "lift_gain.png",
        top_k_fraction=config.top_k_fraction,
    )
    plot_calibration(
        data_bundle.y_test,
        test_probs,
        config.artifacts_dir / "calibration.png",
        n_bins=config.calibration_bins,
    )

    fi_artifacts = compute_feature_importance(
        final_model,
        data_bundle.X_test,
        data_bundle.y_test,
    )
    save_dataframe(
        fi_artifacts.feature_importance_df,
        config.artifacts_dir / "feature_importance.csv",
    )
    save_shap_summary(
        fi_artifacts.shap_values,
        fi_artifacts.processed_matrix,
        config.artifacts_dir / "shap_summary.png",
        max_display=config.shap_max_display,
    )

    logger.info("Reproduction complete. Key files saved to {}", config.artifacts_dir)


if __name__ == "__main__":
    main()