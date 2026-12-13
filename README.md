# Healthcare Triage Prioritisation — Nexora Care

A machine learning model that ranks incoming telemedicine requests by clinical urgency (Low, Moderate, High, Critical), so that time-critical cases are reviewed first. Built during a data science consultancy engagement with Amdari for Nexora Care, a telemedicine provider.

> **Data note:** the data in this repository is synthetic and contains no real patient information.

## The problem

Telemedicine requests arrive with patient intake details, vital signs and a free-text description. Clinicians assess urgency by hand. The question: can a model predict the urgency assigned by a clinical assessor well enough to support prioritisation, and how should it trade missed critical cases against false alarms?

## Data

- Patient intake records joined to clinician triage assessments (`dataset/`)
- 14,809 requests after cleaning and validation
- Target: `clinical_urgency`, four classes: Low (5,210), Moderate (4,813), High (3,427), Critical (1,359)
- 80/20 stratified train/test split (random_state = 42)

## Approach

1. **Ingestion, cleaning and validation:** merged intake and assessment tables, validated ranges and missing values (`data_ingestion_cleaning.ipynb`, `data_validation.ipynb`)
2. **Exploratory analysis** (`exploratory_data_analysis.ipynb`)
3. **Feature engineering:** clinical flags such as tachycardia, hypoxia, fever and hypotension; shock index; mean arterial pressure; age interactions; missing-value indicators (`feature_engineering.ipynb`)
4. **Modelling** (`modelling.ipynb`):
   - Baselines: dummy, Logistic Regression, Decision Tree, Random Forest, XGBoost, with class weighting for the imbalanced classes
   - Hyperparameter tuning with RandomizedSearchCV and 5-fold stratified cross-validation
   - Probability calibration with CalibratedClassifierCV
   - Model selection with a paired bootstrap on log loss: XGBoost beat Logistic Regression and Random Forest
   - Safety layer: cost-sensitive decision thresholds plus rule-based overrides, evaluated at different operating points
   - Explainability with SHAP
5. **Experiment tracking:** every run (64 in total) logged to MLflow, with artefacts in `mlartifacts/`; the final model was registered in the MLflow model registry for handover

## Results on the held-out test set

Critical-class recall is the safety metric: a missed critical case is the costliest error. Figures are point estimates with bootstrap 95% intervals.

| Operating point | Critical recall | Critical precision | Under-triage | Over-triage | Macro F1 | QWK |
|---|---|---|---|---|---|---|
| Default (argmax) | 0.54 (0.48–0.60) | 0.72 (0.65–0.78) | 0.23 | 0.13 | 0.63 | 0.78 |
| **Balanced** | **0.75 (0.70–0.80)** | 0.63 (0.57–0.68) | **0.11** | 0.31 | 0.60 | 0.75 |
| Safety-first | 0.84 (0.80–0.88) | 0.54 (0.49–0.59) | 0.06 | 0.49 | 0.48 | 0.66 |

The balanced operating point halves under-triage compared with the default, at the cost of more over-triage. Cross-validation and test results agree closely (critical recall 0.76 in CV, 0.75 on test), so the model is not overfitting. Symptom severity, heart rate and oxygen saturation are the strongest drivers of predictions (SHAP).

## Repository structure

```
├── dataset/                 Raw, merged and cleaned data
├── notebooks/               Ingestion, validation, EDA, feature engineering, modelling
├── mlartifacts/             MLflow run artefacts (CV results, confusion matrices, SHAP, calibration)
├── models/                  Final model (nexora_triage_model.joblib)
├── mlflow.db                MLflow tracking database
├── Project Understanding and Environment Setup.pdf
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
mlflow ui --backend-store-uri sqlite:///mlflow.db
jupyter notebook notebooks/modelling.ipynb
```

## Limitations

This model supports clinical prioritisation; it does not replace clinical judgement. It predicts the urgency a human assessor assigned, so it inherits any inconsistency in those labels.

## Author

**Ezekiel Ebuetse**, Data Scientist · [LinkedIn](https://linkedin.com/in/ezekiel-ebuetse) · [Portfolio](https://ezekielebuetse.com)
