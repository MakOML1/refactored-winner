# Insurance Claims Classification Model

A logistic regression model that predicts whether a motor insurance policy
will result in a claim, using policyholder, vehicle, and policy features.

## Project context

A portfolio project exploring insurance industry data while transitioning
toward an actuarial career. The model demonstrates a standard
classification workflow relevant to claims triage, underwriting, and
risk assessment.

## Data

Dataset: [Insurance Claims Dataset on Kaggle](https://www.kaggle.com/datasets/litvinenko630/insurance-claims)

The dataset contains 41 columns of motor insurance policy data including
policyholder demographics, vehicle specifications, safety features, and
the binary claim outcome (`claim_status`).

For this baseline, I selected 10 features balancing interpretability and
predictive value:

**Numeric features:**
- `subscription_length` — policy duration
- `vehicle_age` — age of insured vehicle
- `customer_age` — policyholder age
- `region_density` — population density of policyholder region
- `airbags` — number of airbags in vehicle
- `ncap_rating` — vehicle safety rating

**Categorical features:**
- `segment` — vehicle segment classification
- `fuel_type` — Diesel / Petrol / CNG
- `is_parking_sensors` — parking sensors fitted
- `is_speed_alert` — speed alert system fitted

**Target:** `claim_status` (0 = no claim, 1 = claim)

## Approach

- Stratified 80/20 train/test split (preserves class balance)
- Preprocessing pipeline using scikit-learn `ColumnTransformer`:
  - Standard scaling for numeric features
  - One-hot encoding for categorical features
- Logistic regression classifier with `class_weight="balanced"` to handle
  class imbalance (claims are typically a minority class)
- 5-fold cross-validation on ROC AUC for robust performance estimation

## Results

Replace these placeholder numbers with the actual output of running the script:

- **Accuracy:** 0.XX
- **Precision (Claim class):** 0.XX
- **Recall (Claim class):** 0.XX
- **F1 (Claim class):** 0.XX
- **Test ROC AUC:** 0.XX
- **Cross-validated ROC AUC:** 0.XX ± 0.XX

## Limitations and next steps

- Logistic regression baseline only — tree-based models (Random Forest,
  XGBoost) typically outperform on this kind of tabular classification
- Feature engineering opportunities not yet explored (interaction terms,
  binning age, derived risk segments)
- Class imbalance addressed via class weighting only — alternative
  approaches like SMOTE or threshold tuning could improve recall
- 31 of the 41 available columns are not used — broader feature inclusion
  could improve predictive power at the cost of interpretability

## How to run

```bash
pip install -r requirements.txt
python src/claims_model.py
```

## Tools

Python · pandas · scikit-learn

---

Built by Onalenna Makakane | Final-year BSc Applied Statistics | github.com/MakOML1
