# Data-Hackathon

End-to-end 12-hour-track pipeline for explainable heart disease risk modeling with an interactive Streamlit UI.

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Dataset location

Save your CSV as:

```bash
data/raw/heart_disease.csv
```

Current default in this repo: `heart.csv` format copied to `data/raw/heart_disease.csv`.

Supported schemas:
- `ID, Age, Gender, Height_cm, Weight_kg, BMI, Daily_Steps, Calories_Intake, Hours_of_Sleep, Heart_Rate, Blood_Pressure, Exercise_Hours_per_Week, Smoker, Alcohol_Consumption_per_Week, Diabetic, Heart_Disease`
- `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`

## 3) Run EDA

```bash
PYTHONPATH=src python scripts/eda.py --data data/raw/heart_disease.csv --outdir outputs
```

Outputs:
- `outputs/figures/*.png`
- `outputs/tables/*.csv`

## 4) Train models

```bash
PYTHONPATH=src python scripts/train.py --data data/raw/heart_disease.csv --outdir outputs
```

Outputs:
- `outputs/metrics/metrics_summary.json`
- `outputs/models/best_model.joblib`
- `outputs/explainability/permutation_importance.csv`

## 5) What this pipeline handles

- Blood pressure parsing to `Systolic_BP`, `Diastolic_BP`, `Pulse_Pressure`
- Binary mapping for `Smoker`, `Diabetic`, `Heart_Disease`
- Automatic duplicate row removal before modeling (`drop_duplicates`)
- Leakage-safe splits (train/val/test, stratified)
- Class imbalance reporting and weighted models
- Baseline + stronger models with threshold optimization
- Calibration-aware evaluation and explainability output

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
- user-friendly categorical inputs (e.g., Yes/No instead of 0/1)
- risk probability and band
- top local risk drivers
- action-oriented what-if guidance
