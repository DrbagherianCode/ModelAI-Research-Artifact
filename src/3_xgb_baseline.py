from pathlib import Path
import json

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score
)


# =========================================================
# MIMIC-IV - STEP 3
# XGBoost baseline for in-hospital mortality
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "mimic_mortality_features.csv"
)


# ---------------------------------------------------------
# Load feature matrix
# ---------------------------------------------------------

data = pd.read_csv(FEATURE_FILE)

ID_COLUMNS = [
    "subject_id",
    "stay_id"
]

TARGET = "mortality"

feature_columns = [
    column
    for column in data.columns
    if column not in ID_COLUMNS + [TARGET]
]

X = data[feature_columns].copy()
y = data[TARGET].astype(int).copy()


# ---------------------------------------------------------
# Quality checks
# ---------------------------------------------------------

if X.isna().any().any():
    raise ValueError(
        "NaN values found in feature matrix."
    )

if np.isinf(X.to_numpy()).any():
    raise ValueError(
        "Infinite values found in feature matrix."
    )


print("\n========== MIMIC-IV XGBOOST BASELINE ==========")

print(f"Patients:              {len(data)}")
print(f"Numeric features:      {len(feature_columns)}")
print(f"Survived (0):          {(y == 0).sum()}")
print(f"Died (1):              {(y == 1).sum()}")

print(
    f"Mortality prevalence:  "
    f"{100 * y.mean():.2f}%"
)


# =========================================================
# Train / Test split
#
# Test set remains completely unseen during tuning.
# =========================================================

indices = np.arange(len(data))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)


X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]


print("\n========== TRAIN / TEST SPLIT ==========")

print(
    f"Train patients:        {len(train_idx)}"
)

print(
    f"Test patients:         {len(test_idx)}"
)

print(
    f"Train mortality:       "
    f"{100 * y_train.mean():.2f}%"
)

print(
    f"Test mortality:        "
    f"{100 * y_test.mean():.2f}%"
)


# ---------------------------------------------------------
# Save the exact split
#
# ModelAI must use exactly the same split later.
# ---------------------------------------------------------

split_table = data[
    [
        "subject_id",
        "stay_id",
        "mortality"
    ]
].copy()

split_table["split"] = ""

split_table.loc[
    train_idx,
    "split"
] = "train"

split_table.loc[
    test_idx,
    "split"
] = "test"

split_table.to_csv(
    BASE_DIR / "mimic_train_test_split.csv",
    index=False
)


# =========================================================
# Class imbalance
# =========================================================

negative_train = (
    y_train == 0
).sum()

positive_train = (
    y_train == 1
).sum()

scale_pos_weight = (
    negative_train / positive_train
)


print(
    f"\nscale_pos_weight:      "
    f"{scale_pos_weight:.3f}"
)


# =========================================================
# Base XGBoost model
# =========================================================

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",

    tree_method="hist",

    scale_pos_weight=scale_pos_weight,

    random_state=42,
    n_jobs=-1
)


# ---------------------------------------------------------
# Small hyperparameter grid
# Keep tuning simple and computationally efficient
# ---------------------------------------------------------

param_grid = {

    "n_estimators": [
        200,
        400
    ],

    "max_depth": [
        3,
        5
    ],

    "learning_rate": [
        0.05,
        0.10
    ],

    "subsample": [
        0.8
    ],

    "colsample_bytree": [
        0.8
    ]
}


inner_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,

    # Appropriate for imbalanced mortality prediction
    scoring="average_precision",

    cv=inner_cv,

    n_jobs=-1,
    verbose=1
)


# =========================================================
# Train + hyperparameter selection
# =========================================================

print(
    "\n========== TRAINING XGBOOST =========="
)

search.fit(
    X_train,
    y_train
)


best_model = search.best_estimator_


print("\nBest parameters:")
print(search.best_params_)

print(
    f"\nBest CV Average Precision: "
    f"{search.best_score_:.4f}"
)


# =========================================================
# Completely unseen Test-set prediction
# =========================================================

test_probability = (
    best_model.predict_proba(
        X_test
    )[:, 1]
)


# ---------------------------------------------------------
# Primary ranking metrics
# ---------------------------------------------------------

roc_auc = roc_auc_score(
    y_test,
    test_probability
)


average_precision = (
    average_precision_score(
        y_test,
        test_probability
    )
)


precision_curve, recall_curve, _ = (
    precision_recall_curve(
        y_test,
        test_probability
    )
)


pr_auc = auc(
    recall_curve,
    precision_curve
)


# =========================================================
# Threshold-based metrics
#
# 0.5 is used only as a descriptive baseline threshold.
# =========================================================

threshold = 0.5

test_prediction = (
    test_probability >= threshold
).astype(int)


tn, fp, fn, tp = (
    confusion_matrix(
        y_test,
        test_prediction
    )
    .ravel()
)


sensitivity = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)


specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else np.nan
)


precision_value = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)


f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)


# =========================================================
# Save Test predictions
# =========================================================

test_results = data.iloc[
    test_idx
][
    [
        "subject_id",
        "stay_id",
        "mortality"
    ]
].copy()


test_results[
    "xgb_probability"
] = test_probability


test_results[
    "xgb_prediction_0.5"
] = test_prediction


test_results.to_csv(
    BASE_DIR
    / "mimic_xgb_test_predictions.csv",
    index=False
)


# =========================================================
# Save model
# =========================================================

best_model.save_model(
    BASE_DIR
    / "mimic_xgb_baseline.json"
)


# =========================================================
# Save metrics
# =========================================================

metrics = {

    "n_total": int(len(data)),

    "n_train": int(
        len(train_idx)
    ),

    "n_test": int(
        len(test_idx)
    ),

    "n_features": int(
        len(feature_columns)
    ),

    "roc_auc": float(
        roc_auc
    ),

    "pr_auc": float(
        pr_auc
    ),

    "average_precision": float(
        average_precision
    ),

    "sensitivity_0.5": float(
        sensitivity
    ),

    "specificity_0.5": float(
        specificity
    ),

    "precision_0.5": float(
        precision_value
    ),

    "f1_0.5": float(
        f1
    ),

    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),

    "best_params":
        search.best_params_
}


with open(
    BASE_DIR
    / "mimic_xgb_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# =========================================================
# Final Results
# =========================================================

print(
    "\n========== TEST PERFORMANCE =========="
)

print(
    f"ROC-AUC:            {roc_auc:.4f}"
)

print(
    f"PR-AUC:             {pr_auc:.4f}"
)

print(
    f"Average Precision:  {average_precision:.4f}"
)


print(
    "\n========== THRESHOLD = 0.5 =========="
)

print(
    f"Sensitivity:        {sensitivity:.4f}"
)

print(
    f"Specificity:        {specificity:.4f}"
)

print(
    f"Precision:          {precision_value:.4f}"
)

print(
    f"F1-score:           {f1:.4f}"
)


print("\nConfusion Matrix:")

print(
    np.array(
        [
            [tn, fp],
            [fn, tp]
        ]
    )
)


print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)


print("\nSaved:")

print(
    "mimic_train_test_split.csv"
)

print(
    "mimic_xgb_test_predictions.csv"
)

print(
    "mimic_xgb_baseline.json"
)

print(
    "mimic_xgb_metrics.json"
)


print(
    "\n========== STEP 3 COMPLETED =========="
)