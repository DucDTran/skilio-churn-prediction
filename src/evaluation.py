from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ThresholdSelection:
    threshold: float
    metric_name: str
    metric_value: float


@dataclass
class ClassificationMetrics:
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray
    lift_at_k: float
    recall_at_k: float


def compute_simple_baseline_metrics(y_true: pd.Series) -> Dict[str, float]:
    positive_rate = y_true.mean()
    return {
        "roc_auc": 0.5,
        "pr_auc": positive_rate,
        "positive_rate": positive_rate,
    }


def find_threshold_maximizing_f1(y_true, y_prob) -> ThresholdSelection:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.append(thresholds, 1.0)
    f1_scores = (2 * precision * recall) / (precision + recall + 1e-9)
    idx = np.nanargmax(f1_scores)
    return ThresholdSelection(
        threshold=float(thresholds[idx]),
        metric_name="f1",
        metric_value=float(f1_scores[idx]),
    )


def find_threshold_maximizing_recall(y_true, y_prob) -> ThresholdSelection:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.append(thresholds, 1.0)
    idx = np.nanargmax(recall)
    return ThresholdSelection(
        threshold=float(thresholds[idx]),
        metric_name="recall",
        metric_value=float(recall[idx]),
    )


def find_threshold_with_min_recall(
    y_true,
    y_prob,
    min_recall: float = 0.90,
    optimize_for: str = "f1",
) -> ThresholdSelection:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.append(thresholds, 1.0)

    # Filter thresholds that meet minimum recall requirement
    valid_mask = recall >= min_recall

    if not valid_mask.any():
        # If no threshold meets the requirement, return the one with highest recall
        idx = np.nanargmax(recall)
        return ThresholdSelection(
            threshold=float(thresholds[idx]),
            metric_name="recall",
            metric_value=float(recall[idx]),
        )

    # Among valid thresholds, optimize for the specified metric
    if optimize_for == "f1":
        f1_scores = (2 * precision * recall) / (precision + recall + 1e-9)
        valid_f1 = np.where(valid_mask, f1_scores, -np.inf)
        idx = np.nanargmax(valid_f1)
        metric_value = float(f1_scores[idx])
    elif optimize_for == "precision":
        valid_precision = np.where(valid_mask, precision, -np.inf)
        idx = np.nanargmax(valid_precision)
        metric_value = float(precision[idx])
    else:
        raise ValueError(f"optimize_for must be 'f1' or 'precision', got {optimize_for}")

    return ThresholdSelection(
        threshold=float(thresholds[idx]),
        metric_name=f"{optimize_for}_with_min_recall_{min_recall}",
        metric_value=metric_value,
    )


def confusion_at_threshold(y_true, y_prob, threshold: float) -> np.ndarray:
    y_hat = (y_prob >= threshold).astype(int)
    return confusion_matrix(y_true, y_hat, labels=[0, 1])


def evaluate_at_threshold(
    y_true,
    y_prob,
    threshold: float,
    top_k_fraction: float,
) -> ClassificationMetrics:
    roc_auc = roc_auc_score(y_true, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_curve, precision_curve)

    conf = confusion_at_threshold(y_true, y_prob, threshold)
    tn, fp, fn, tp = conf.ravel()
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = (2 * precision * recall) / (precision + recall + 1e-9)

    lift, recall_at_k = lift_and_recall_at_k(y_true, y_prob, top_k_fraction)

    return ClassificationMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision=precision,
        recall=recall,
        f1=f1,
        confusion=conf,
        lift_at_k=lift,
        recall_at_k=recall_at_k,
    )


def lift_and_recall_at_k(y_true, y_prob, top_k_fraction: float) -> Tuple[float, float]:
    df = pd.DataFrame({"y": y_true, "score": y_prob}).sort_values(
        "score", ascending=False
    )
    top_k = max(1, int(len(df) * top_k_fraction))
    top = df.head(top_k)
    positive_rate = y_true.mean()

    recall_at_k = top["y"].sum() / (df["y"].sum() + 1e-9)
    lift_at_k = (top["y"].mean() / (positive_rate + 1e-9)) if positive_rate > 0 else math.nan

    return float(lift_at_k), float(recall_at_k)


def plot_roc_pr(
    y_true,
    y_prob,
    output_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, label=f"AUC={roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend()

    axes[1].plot(recall, precision, label=f"PR-AUC={auc(recall, precision):.3f}")
    axes[1].set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion(
    confusion: np.ndarray,
    output_path: Path,
    labels: Tuple[str, str] = ("Stayed", "Churned"),
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_lift_gain(
    y_true,
    y_prob,
    output_path: Path,
    top_k_fraction: float,
) -> None:
    df = pd.DataFrame({"y": y_true, "score": y_prob}).sort_values(
        "score", ascending=False
    )
    df["cumulative_positives"] = df["y"].cumsum()
    df["percentage_samples"] = np.arange(1, len(df) + 1) / len(df)
    df["gain"] = df["cumulative_positives"] / df["y"].sum()
    df["lift"] = df["gain"] / df["percentage_samples"].replace(0, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(df["percentage_samples"], df["gain"], label="Model Gain")
    axes[0].plot(
        df["percentage_samples"],
        df["percentage_samples"],
        linestyle="--",
        label="Random",
    )
    axes[0].axvline(top_k_fraction, color="red", linestyle=":")
    axes[0].set(title="Gain Chart", xlabel="Fraction of Sampled Users", ylabel="Recall")
    axes[0].legend()

    axes[1].plot(df["percentage_samples"], df["lift"], label="Model Lift")
    axes[1].axhline(1.0, color="gray", linestyle="--", label="Random")
    axes[1].axvline(top_k_fraction, color="red", linestyle=":")
    axes[1].set(title="Lift Chart", xlabel="Fraction of Sampled Users", ylabel="Lift")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_calibration(
    y_true,
    y_prob,
    output_path: Path,
    n_bins: int = 10,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_predictions(y_true, y_prob, n_bins=n_bins, ax=ax)
    ax.set_title("Calibration Curve")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


