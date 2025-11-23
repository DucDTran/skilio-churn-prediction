## SkilioMall Churn Modeling

This repository contains a modular, reproducible churn-modeling pipeline for SkilioMall. Run `python main.py` after installing dependencies to re-create every artifact (metrics tables, plots, SHAP outputs) used in the accompanying notebook and slides. Please read through the `eda+initial_experimentation.ipynb` to grab the idea of the model implementation.

### Repository Structure and Execution Flow
```
.
├── data/
│   └── raw/user_data.xlsx: Raw data
├── notebooks/
│   └── eda+initial_experimentation.ipynb: EDA and model experimentation
├── src/
│   ├── config.py: Load experimentation config
│   ├── data_prep.py: Load raw data -> Split train/val/test (stratified) -> Transform (using transformers.py) data
│   ├── modeling.py: Setup 9 baseline models -> Preprocess (using preprocessing.py) for each model's category (Linear/Tree-based) -> Train on train set -> Evaluate on validation/test set
│   ├── tuning.py: Setup optuna optimization (5-fold cross-validation) -> Tune on 5 overfitted models -> Get the best model for final evaluation
│   ├── evaluation.py: Find threshold maximizing F1-Score on validation set -> Evaluate the test set at the threshold -> Plot ROC-AUC, PR-AUC / Confusion Matrix / Lift & Gain / Calibration plot on test set
│   ├── preprocessing.py: Preprocess data
│   ├── transformers.py: Transform data
│   └── interpretability.py: Compute feature importance on test set and 
plot SHAP of the best model
|   └── utils.py: Set random seeds for reproducibility
├── artifacts/: Contain all the output artifacts (plot, table,...)             
├── requirements.txt: Requirements for reproduction purpose
├── main.py: Run pipelines
└── README.md
```
---

### Reproducing the Pipeline
```bash
python -m venv venv
source venv/bin/activate 
pip install -r requirements.txt
python main.py
```

Outputs land in `artifacts/`:
- `baseline_metrics.csv`, `tuned_metrics.csv`
- `final_summary.csv`
- `tuned_params.json`
- Plots: `roc_pr.png`, `confusion_matrix.png`, `lift_gain.png`, `calibration.png`, `shap_summary.png`
- `feature_importance.csv`

---



