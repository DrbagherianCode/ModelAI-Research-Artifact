from pathlib import Path
import json

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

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
# MIMIC-IV - STEP 8
# ModelAI Ablation Study
#
# M0 = Conventional baseline
# M1 = Baseline + Expert Alerts
# M2 = Baseline + Alerts + States
# M3 = Baseline + Alerts + States + Trajectory
#
# IMPORTANT:
# - Same patients
# - Same frozen train/test split
# - Same outcome
# - Same XGBoost architecture
# - Same hyperparameters
# =========================================================


BASE_DIR = Path(__file__).resolve().parent


BASELINE_FILE = (
    BASE_DIR
    / "mimic_mortality_features.csv"
)

MODELAI_FILE = (
    BASE_DIR
    / "mimic_modelai_patient_features.csv"
)

OUTPUT_RESULTS = (
    BASE_DIR
    / "modelai_ablation_results.csv"
)

OUTPUT_PREDICTIONS = (
    BASE_DIR
    / "modelai_ablation_test_predictions.csv"
)

OUTPUT_JSON = (
    BASE_DIR
    / "modelai_ablation_results.json"
)


# =========================================================
# 1. Load datasets
# =========================================================

print(
    "\n========== LOADING DATA =========="
)


baseline = pd.read_csv(
    BASELINE_FILE
)

modelai = pd.read_csv(
    MODELAI_FILE
)


print(
    f"Baseline patients:     "
    f"{len(baseline):,}"
)

print(
    f"ModelAI patients:      "
    f"{len(modelai):,}"
)


# =========================================================
# 2. Integrity checks before merge
# =========================================================

if baseline["stay_id"].duplicated().any():

    raise ValueError(
        "Duplicate stay_id found in baseline dataset."
    )


if modelai["stay_id"].duplicated().any():

    raise ValueError(
        "Duplicate stay_id found in ModelAI dataset."
    )


# =========================================================
# 3. Merge baseline + ModelAI
# =========================================================

modelai_features_only = [

    "stay_id",
    "split"

] + [

    column
    for column in modelai.columns
    if (
        column.startswith("alert_")
        or column.startswith("state_")
        or column.startswith("traj_")
    )

]


data = baseline.merge(

    modelai[
        modelai_features_only
    ],

    on="stay_id",

    how="inner",

    validate="one_to_one"

)


print(
    f"Merged patients:       "
    f"{len(data):,}"
)


if len(data) != len(baseline):

    raise ValueError(
        "Patient count changed after merging datasets."
    )


# =========================================================
# 4. Define feature blocks
# =========================================================

ID_COLUMNS = [
    "subject_id",
    "stay_id"
]

TARGET = "mortality"


baseline_columns = [

    column
    for column in baseline.columns

    if column not in (
        ID_COLUMNS
        + [TARGET]
    )

]


alert_columns = [

    column
    for column in data.columns
    if column.startswith(
        "alert_"
    )

]


state_columns = [

    column
    for column in data.columns
    if column.startswith(
        "state_"
    )

]


trajectory_columns = [

    column
    for column in data.columns
    if column.startswith(
        "traj_"
    )

]


print(
    "\n========== FEATURE BLOCKS =========="
)

print(
    f"Baseline features:       "
    f"{len(baseline_columns)}"
)

print(
    f"Alert features:          "
    f"{len(alert_columns)}"
)

print(
    f"State features:          "
    f"{len(state_columns)}"
)

print(
    f"Trajectory features:     "
    f"{len(trajectory_columns)}"
)


# =========================================================
# 5. Define M0 / M1 / M2 / M3
# =========================================================

feature_sets = {

    "M0_Baseline":
        baseline_columns,

    "M1_Baseline_Alerts":
        baseline_columns
        + alert_columns,

    "M2_Baseline_Alerts_States":
        baseline_columns
        + alert_columns
        + state_columns,

    "M3_Full_ModelAI":
        baseline_columns
        + alert_columns
        + state_columns
        + trajectory_columns
}


for model_name, columns in feature_sets.items():

    print(
        f"{model_name:30s}: "
        f"{len(columns)} features"
    )


# =========================================================
# 6. Frozen Train/Test split
# =========================================================

train_mask = (
    data["split"] == "train"
)

test_mask = (
    data["split"] == "test"
)


y_train = (
    data.loc[
        train_mask,
        TARGET
    ]
    .astype(int)
)


y_test = (
    data.loc[
        test_mask,
        TARGET
    ]
    .astype(int)
)


print(
    "\n========== FROZEN SPLIT =========="
)

print(
    f"Train patients:        "
    f"{train_mask.sum():,}"
)

print(
    f"Test patients:         "
    f"{test_mask.sum():,}"
)

print(
    f"Train mortality:       "
    f"{100 * y_train.mean():.2f}%"
)

print(
    f"Test mortality:        "
    f"{100 * y_test.mean():.2f}%"
)


# =========================================================
# 7. Class imbalance
# =========================================================

negative_train = int(
    (y_train == 0).sum()
)

positive_train = int(
    (y_train == 1).sum()
)


scale_pos_weight = (
    negative_train
    / positive_train
)


print(
    f"\nscale_pos_weight:      "
    f"{scale_pos_weight:.3f}"
)


# =========================================================
# 8. Frozen XGBoost configuration
#
# EXACT best hyperparameters found in baseline Step 3.
#
# We intentionally DO NOT retune each ModelAI variant.
# =========================================================

def create_model():

    return XGBClassifier(

        objective="binary:logistic",

        eval_metric="logloss",

        tree_method="hist",

        learning_rate=0.05,

        max_depth=3,

        n_estimators=400,

        subsample=0.8,

        colsample_bytree=0.8,

        scale_pos_weight=scale_pos_weight,

        random_state=42,

        n_jobs=-1

    )


# =========================================================
# 9. Evaluation function
# =========================================================

def evaluate_model(

    model_name,
    feature_columns

):

    print(
        "\n============================================"
    )

    print(
        f"Training {model_name}"
    )

    print(
        f"Features: {len(feature_columns)}"
    )

    print(
        "============================================"
    )


    X_train = data.loc[
        train_mask,
        feature_columns
    ].copy()


    X_test = data.loc[
        test_mask,
        feature_columns
    ].copy()


    # -----------------------------------------------------
    # Infinite-value check
    #
    # NaNs are ALLOWED because XGBoost handles them.
    # -----------------------------------------------------

    train_inf = np.isinf(
        X_train.to_numpy(
            dtype=float
        )
    ).sum()


    test_inf = np.isinf(
        X_test.to_numpy(
            dtype=float
        )
    ).sum()


    if train_inf > 0 or test_inf > 0:

        raise ValueError(
            f"Infinite values detected in {model_name}."
        )


    print(
        f"Train NaN values: "
        f"{X_train.isna().sum().sum():,}"
    )

    print(
        f"Test NaN values:  "
        f"{X_test.isna().sum().sum():,}"
    )


    # -----------------------------------------------------
    # Train
    # -----------------------------------------------------

    model = create_model()


    model.fit(
        X_train,
        y_train
    )


    # -----------------------------------------------------
    # Test probability
    # -----------------------------------------------------

    probability = (

        model
        .predict_proba(
            X_test
        )[:, 1]

    )


    # =====================================================
    # Ranking metrics
    # =====================================================

    roc_auc = roc_auc_score(
        y_test,
        probability
    )


    average_precision = (
        average_precision_score(
            y_test,
            probability
        )
    )


    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y_test,
            probability
        )
    )


    pr_auc = auc(
        recall_curve,
        precision_curve
    )


    # =====================================================
    # Threshold = 0.5
    #
    # Descriptive operating point only.
    # =====================================================

    threshold = 0.5


    prediction = (
        probability
        >= threshold
    ).astype(int)


    tn, fp, fn, tp = (
        confusion_matrix(
            y_test,
            prediction
        )
        .ravel()
    )


    sensitivity = recall_score(
        y_test,
        prediction,
        zero_division=0
    )


    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else np.nan

    )


    precision_value = precision_score(
        y_test,
        prediction,
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        prediction,
        zero_division=0
    )


    print(
        f"\nROC-AUC:            "
        f"{roc_auc:.4f}"
    )

    print(
        f"PR-AUC:             "
        f"{pr_auc:.4f}"
    )

    print(
        f"Average Precision:  "
        f"{average_precision:.4f}"
    )

    print(
        f"Sensitivity @0.5:   "
        f"{sensitivity:.4f}"
    )

    print(
        f"Specificity @0.5:   "
        f"{specificity:.4f}"
    )

    print(
        f"Precision @0.5:     "
        f"{precision_value:.4f}"
    )

    print(
        f"F1 @0.5:            "
        f"{f1:.4f}"
    )


    result = {

        "model":
            model_name,

        "n_features":
            int(
                len(feature_columns)
            ),

        "roc_auc":
            float(
                roc_auc
            ),

        "pr_auc":
            float(
                pr_auc
            ),

        "average_precision":
            float(
                average_precision
            ),

        "sensitivity":
            float(
                sensitivity
            ),

        "specificity":
            float(
                specificity
            ),

        "precision":
            float(
                precision_value
            ),

        "f1":
            float(
                f1
            ),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp)

    }


    return (
        result,
        probability,
        model
    )


# =========================================================
# 10. Run all four experiments
# =========================================================

results = []

test_predictions = data.loc[
    test_mask,
    [
        "subject_id",
        "stay_id",
        "mortality"
    ]
].copy()


trained_models = {}


for model_name, columns in feature_sets.items():

    result, probability, model = (
        evaluate_model(
            model_name,
            columns
        )
    )


    results.append(
        result
    )


    test_predictions[
        f"{model_name}_probability"
    ] = probability


    trained_models[
        model_name
    ] = model


# =========================================================
# 11. Results table
# =========================================================

results_df = pd.DataFrame(
    results
)


# ---------------------------------------------------------
# Improvement relative to M0 baseline
# ---------------------------------------------------------

baseline_roc = float(
    results_df.loc[
        results_df["model"]
        == "M0_Baseline",
        "roc_auc"
    ].iloc[0]
)


baseline_ap = float(
    results_df.loc[
        results_df["model"]
        == "M0_Baseline",
        "average_precision"
    ].iloc[0]
)


results_df[
    "delta_roc_auc_vs_M0"
] = (
    results_df[
        "roc_auc"
    ]
    - baseline_roc
)


results_df[
    "delta_ap_vs_M0"
] = (
    results_df[
        "average_precision"
    ]
    - baseline_ap
)


# =========================================================
# 12. Save outputs
# =========================================================

results_df.to_csv(
    OUTPUT_RESULTS,
    index=False
)


test_predictions.to_csv(
    OUTPUT_PREDICTIONS,
    index=False
)


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# =========================================================
# 13. Save each trained model
# =========================================================

for model_name, model in trained_models.items():

    safe_name = (
        model_name
        .lower()
    )

    model.save_model(

        BASE_DIR
        / f"{safe_name}.json"

    )


# =========================================================
# 14. Final comparison
# =========================================================

print(
    "\n\n"
    "============================================================"
)

print(
    "                MODELAI ABLATION RESULTS"
)

print(
    "============================================================"
)


display_columns = [

    "model",

    "n_features",

    "roc_auc",

    "average_precision",

    "delta_roc_auc_vs_M0",

    "delta_ap_vs_M0"

]


print(
    results_df[
        display_columns
    ].to_string(
        index=False
    )
)


print(
    "\nBaseline reference from Step 3:"
)

print(
    "Expected approximately:"
)

print(
    "ROC-AUC = 0.7994"
)

print(
    "AP      = 0.3819"
)


# =========================================================
# 15. Reproduction check
# =========================================================

m0 = results_df[
    results_df["model"]
    == "M0_Baseline"
].iloc[0]


print(
    "\n========== BASELINE REPRODUCTION CHECK =========="
)

print(
    f"M0 ROC-AUC: "
    f"{m0['roc_auc']:.4f}"
)

print(
    f"M0 AP:      "
    f"{m0['average_precision']:.4f}"
)


if abs(
    m0["roc_auc"]
    - 0.7994
) > 0.002:

    print(
        "WARNING: M0 does not closely reproduce "
        "the original baseline ROC-AUC."
    )


if abs(
    m0["average_precision"]
    - 0.3819
) > 0.002:

    print(
        "WARNING: M0 does not closely reproduce "
        "the original baseline AP."
    )


print(
    "\nSaved:"
)

print(
    "modelai_ablation_results.csv"
)

print(
    "modelai_ablation_test_predictions.csv"
)

print(
    "modelai_ablation_results.json"
)


print(
    "\n========== STEP 8 COMPLETED =========="
)