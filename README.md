# Data-Hackathon

This project predicts heart disease risk from common health-check variables and shows the result in a simple web app.

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you already created the environment before, just run:

```bash
source .venv/bin/activate
```

## 2) Dataset location

Save your CSV as:

```bash
data/raw/heart_disease.csv
```

Expected columns:
- `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`

Simple descriptions:
- `age`: age in years
- `sex`: biological sex (`0` or `1`)
- `cp`: chest pain type (`0` to `3`)
- `trestbps`: resting blood pressure
- `chol`: cholesterol level
- `fbs`: high fasting blood sugar (`0`/`1`)
- `restecg`: resting ECG result
- `thalach`: max heart rate
- `exang`: exercise-related chest pain (`0`/`1`)
- `oldpeak`: ST depression value
- `slope`: slope value (`0` to `2`)
- `ca`: number of major vessels (`0` to `4`)
- `thal`: thalassemia category (`0` to `3`)
- `target`: output label (`0` = lower risk, `1` = higher risk)

## 3) Run EDA

```bash
PYTHONPATH=src python scripts/eda.py --data data/raw/heart_disease.csv --outdir outputs
```

Outputs:
- `outputs/figures/*.png`
- `outputs/tables/*.csv`

This step creates charts and summary tables so you can quickly understand the data.

## 4) Train models

```bash
PYTHONPATH=src python scripts/train.py --data data/raw/heart_disease.csv --outdir outputs
```

Outputs:
- `outputs/metrics/metrics_summary.json`
- `outputs/models/best_model.joblib`
- `outputs/explainability/permutation_importance.csv`

This step trains multiple models, selects the best one, and saves it for the UI.

## 5) What this pipeline handles

- Uses the `heart.csv` feature set listed above
- Removes duplicate rows automatically
- Splits data safely into train/validation/test sets
- Handles class imbalance with weighted models
- Trains several models and picks the best one
- Saves feature-importance output to explain top risk drivers

## 6) Next recommended additions

- SHAP local explanations for top high-risk samples
- Risk banding report (`Low`, `Moderate`, `High`)
- Counterfactual what-if recommendations for behavior changes

## 7) Run UI

```bash
PYTHONPATH=src streamlit run app.py
```

UI features:
- interactive prediction form with readable labels
- user-friendly inputs (for example, Yes/No instead of 0/1 where possible)
- risk probability and band
- top local risk drivers
- action-oriented what-if guidance

Note:
- This project is for learning and hackathon use. It is not medical advice.
