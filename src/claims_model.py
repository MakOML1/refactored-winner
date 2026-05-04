"""
Insurance Claims Classification Model
=====================================
Predicts whether a motor insurance policy will result in a claim,
based on policyholder, vehicle, and policy characteristics.

Author: Onalenna Makakane
"""

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
DATA_PATH = "data/insurance_claims_data.csv"
df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")
print(f"Claim rate: {df['claim_status'].mean():.2%}\n")


# ---------------------------------------------------------------------------
# 2. Feature selection
# ---------------------------------------------------------------------------
# A focused subset — policyholder, vehicle, policy, and key safety features.
# 41 columns are available; using a smaller, interpretable set keeps the
# baseline clean and easier to reason about.

numeric_features = [
    "subscription_length",
    "vehicle_age",
    "customer_age",
    "region_density",
    "airbags",
    "ncap_rating",
]

categorical_features = [
    "segment",
    "fuel_type",
    "is_parking_sensors",
    "is_speed_alert",
]

target = "claim_status"

features = numeric_features + categorical_features
df = df[features + [target]].dropna()

X = df[features]
y = df[target]


# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)


# ---------------------------------------------------------------------------
# 4. Model pipeline
# ---------------------------------------------------------------------------
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]
)


# ---------------------------------------------------------------------------
# 5. Train / test split and fit
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)


# ---------------------------------------------------------------------------
# 6. Evaluation
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=["No Claim", "Claim"]))

print("CONFUSION MATRIX")
print("=" * 60)
print(confusion_matrix(y_test, y_pred))
print()

print("ROC AUC SCORE")
print("=" * 60)
print(f"{roc_auc_score(y_test, y_proba):.4f}\n")


# ---------------------------------------------------------------------------
# 7. Cross-validation for a more robust estimate
# ---------------------------------------------------------------------------
cv_scores = cross_val_score(
    model, X, y, cv=5, scoring="roc_auc", n_jobs=-1
)
print("5-FOLD CROSS-VALIDATION (ROC AUC)")
print("=" * 60)
print(f"Mean: {cv_scores.mean():.4f}")
print(f"Std:  {cv_scores.std():.4f}")
print(f"Folds: {[f'{s:.4f}' for s in cv_scores]}")
