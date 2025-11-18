## SkilioMall Churn Modeling

This repository contains a modular, reproducible churn-modeling pipeline for SkilioMall. Run `python main.py` after installing dependencies to re-create every artifact (metrics tables, plots, SHAP outputs) used in the accompanying notebook and slides.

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
- `model_experiment.ipynb` notebook serves as initial experimentation and does not have some of the extended work

---

### Repository Structure
```
.
├── data/
│   └── raw/user_data.xlsx
├── notebooks/
│   └── model_experiment.ipynb
├── src/
│   ├── config.py
│   ├── data_prep.py
│   ├── evaluation.py
│   ├── interpretability.py
│   ├── modeling.py
│   ├── preprocessing.py
│   ├── transformers.py
│   └── tuning.py
├── artifacts/             
├── requirements.txt
├── main.py
└── README.md
```

