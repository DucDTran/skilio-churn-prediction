from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ExperimentConfig:
    data_path: Path = Path("data/raw/user_data.xlsx")
    artifacts_dir: Path = Path("artifacts")
    random_state: int = 84
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    stratify: bool = True
    optuna_trials: int = 10
    top_k_fraction: float = 0.25
    calibration_bins: int = 10
    shap_max_display: int = 15
    models_to_tune: List[str] = field(
        default_factory=lambda: [
            "Decision Tree",
            "Random Forest",
            "ExtraTrees",
            "AdaBoost",
            "XGBoost",
        ]
    )


