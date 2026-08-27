from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 7
# Build Patient-Level ModelAI Features
#
# Input:
#   mimic_modelai_states.csv
#
# Output:
#   mimic_modelai_patient_features.csv
#
# Feature blocks:
#
#   alert_*  = Expert Alert features
#   state_*  = State representation features
#   traj_*   = Temporal trajectory features
#
# These prefixes will later allow a clean ablation study:
#
#   M0 = Baseline
#   M1 = Baseline + alert_*
#   M2 = Baseline + alert_* + state_*
#   M3 = Baseline + alert_* + state_* + traj_*
# =========================================================


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "mimic_modelai_states.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "mimic_modelai_patient_features.csv"
)


# =========================================================
# 1. Load hourly ModelAI state trajectories
# =========================================================

print(
    "\n========== LOADING MODELAI STATES =========="
)


data = pd.read_csv(
    INPUT_FILE
)


data = (
    data
    .sort_values(
        [
            "stay_id",
            "hour"
        ]
    )
    .reset_index(
        drop=True
    )
)


print(
    f"Patients loaded:       "
    f"{data['stay_id'].nunique():,}"
)

print(
    f"Hourly rows loaded:    "
    f"{len(data):,}"
)


# =========================================================
# 2. Basic integrity checks
# =========================================================

rows_per_patient = (
    data
    .groupby("stay_id")
    .size()
)


if not (
    rows_per_patient == 12
).all():

    bad_patients = int(
        (
            rows_per_patient != 12
        ).sum()
    )

    raise ValueError(
        f"{bad_patients} patients do not have exactly "
        f"12 hourly rows."
    )


# =========================================================
# 3. Patient metadata
#
# One row per patient.
#
# Mortality and split are preserved ONLY for later
# evaluation. They are NOT used for feature generation.
# =========================================================

patient_info = (

    data
    .groupby(
        "stay_id",
        as_index=False
    )
    .agg(

        subject_id=(
            "subject_id",
            "first"
        ),

        split=(
            "split",
            "first"
        ),

        mortality=(
            "mortality",
            "first"
        )

    )

)


# =========================================================
# PART A
# EXPERT ALERT FEATURES
# =========================================================

print(
    "\nBuilding Alert features..."
)


# ---------------------------------------------------------
# 4. Basic alert aggregation
# ---------------------------------------------------------

alert_features = (

    data
    .groupby(
        "stay_id",
        as_index=False
    )
    .agg(

        # ---------------------------------------------
        # Overall alert burden
        # ---------------------------------------------

        alert_hours_any=(
            "any_alert",
            "sum"
        ),

        alert_hours_severe=(
            "severe_any",
            "sum"
        ),


        # ---------------------------------------------
        # Number of simultaneous active alerts
        # ---------------------------------------------

        alert_active_mean=(
            "active_alert_count",
            "mean"
        ),

        alert_active_max=(
            "active_alert_count",
            "max"
        ),


        # ---------------------------------------------
        # Number of simultaneous severe abnormalities
        # ---------------------------------------------

        alert_severe_count_mean=(
            "severe_alert_count",
            "mean"
        ),

        alert_severe_count_max=(
            "severe_alert_count",
            "max"
        ),


        # ---------------------------------------------
        # Partial physiological warning score
        # ---------------------------------------------

        alert_partial_score_mean=(
            "partial_news_score",
            "mean"
        ),

        alert_partial_score_max=(
            "partial_news_score",
            "max"
        ),


        # ---------------------------------------------
        # Persistence
        # ---------------------------------------------

        alert_persistence_max_3h=(
            "alert_hours_last_3h",
            "max"
        ),

        alert_severe_persistence_max_3h=(
            "severe_hours_last_3h",
            "max"
        )

    )

)


# ---------------------------------------------------------
# 5. Individual expert-alert burden
#
# Number of hours in the 12-hour window during which
# each specific alert was documented.
# ---------------------------------------------------------

individual_alerts = {

    "hr_alert":
        "alert_hr_hours",

    "rr_alert":
        "alert_rr_hours",

    "spo2_alert":
        "alert_spo2_hours",

    "temp_alert":
        "alert_temp_hours",

    "map_low_alert":
        "alert_map_low_hours"

}


for source_column, feature_name in individual_alerts.items():

    values = (

        data
        .groupby("stay_id")[
            source_column
        ]
        .sum(
            min_count=1
        )
        .fillna(0)
        .rename(
            feature_name
        )
        .reset_index()

    )

    alert_features = (
        alert_features
        .merge(
            values,
            on="stay_id",
            how="left"
        )
    )


# ---------------------------------------------------------
# 6. Final-hour alert status
#
# State at prediction time is potentially important.
# We therefore preserve the alert burden near hour 12.
# ---------------------------------------------------------

last_hour = (

    data
    .sort_values(
        [
            "stay_id",
            "hour"
        ]
    )
    .groupby(
        "stay_id",
        as_index=False
    )
    .tail(1)

)


final_alert_features = (

    last_hour[
        [
            "stay_id",
            "active_alert_count",
            "severe_alert_count",
            "partial_news_score"
        ]
    ]
    .rename(
        columns={

            "active_alert_count":
                "alert_final_active_count",

            "severe_alert_count":
                "alert_final_severe_count",

            "partial_news_score":
                "alert_final_partial_score"

        }
    )

)


alert_features = (
    alert_features
    .merge(
        final_alert_features,
        on="stay_id",
        how="left"
    )
)


# =========================================================
# PART B
# STATE FEATURES
# =========================================================

print(
    "Building State features..."
)


# ---------------------------------------------------------
# 7. General state summaries
# ---------------------------------------------------------

state_features = (

    data
    .groupby(
        "stay_id",
        as_index=False
    )
    .agg(

        state_final=(
            "state",
            "last"
        ),

        state_max=(
            "state",
            "max"
        ),

        state_mean=(
            "state",
            "mean"
        )

    )

)


# ---------------------------------------------------------
# 8. Number of hours spent in each state
#
# S0 / S1 / S2 / S3 / S4
# ---------------------------------------------------------

state_hours = pd.crosstab(

    data["stay_id"],
    data["state"]

)


state_hours = (
    state_hours
    .reindex(
        columns=[
            0,
            1,
            2,
            3,
            4
        ],
        fill_value=0
    )
)


state_hours.columns = [

    "state_hours_s0",
    "state_hours_s1",
    "state_hours_s2",
    "state_hours_s3",
    "state_hours_s4"

]


state_hours = (
    state_hours
    .reset_index()
)


state_features = (
    state_features
    .merge(
        state_hours,
        on="stay_id",
        how="left"
    )
)


# =========================================================
# PART C
# TEMPORAL TRAJECTORY FEATURES
# =========================================================

print(
    "Building Trajectory features..."
)


# ---------------------------------------------------------
# 9. Initial state
# ---------------------------------------------------------

initial_state = (

    data
    .groupby("stay_id")["state"]
    .first()
    .rename(
        "traj_initial_state"
    )
    .reset_index()

)


# ---------------------------------------------------------
# 10. Final minus initial state
#
# Positive:
# overall deterioration
#
# Negative:
# overall recovery
# ---------------------------------------------------------

final_state = (

    data
    .groupby("stay_id")["state"]
    .last()
)


first_state = (

    data
    .groupby("stay_id")["state"]
    .first()
)


state_delta = (

    final_state
    - first_state

).rename(
    "traj_state_delta"
).reset_index()


# ---------------------------------------------------------
# 11. State slope across 12 hours
#
# Since every patient has hours 0...11:
#
# slope =
# sum((hour - mean_hour) * state)
# /
# sum((hour - mean_hour)^2)
#
# mean(hour) = 5.5
#
# denominator for 0...11 = 143
# ---------------------------------------------------------

data["hour_centered"] = (
    data["hour"]
    - 5.5
)


data["state_slope_component"] = (

    data["hour_centered"]
    *
    data["state"]

)


state_slope = (

    data
    .groupby("stay_id")[
        "state_slope_component"
    ]
    .sum()
    .div(143.0)
    .rename(
        "traj_state_slope"
    )
    .reset_index()

)


# ---------------------------------------------------------
# 12. Early versus late trajectory
#
# Early = hours 0,1,2
# Late  = hours 9,10,11
# ---------------------------------------------------------

early = (

    data[
        data["hour"].between(
            0,
            2
        )
    ]
    .groupby("stay_id")["state"]
    .mean()
    .rename(
        "traj_early_state_mean"
    )

)


late = (

    data[
        data["hour"].between(
            9,
            11
        )
    ]
    .groupby("stay_id")["state"]
    .mean()
    .rename(
        "traj_late_state_mean"
    )

)


early_late = pd.concat(
    [
        early,
        late
    ],
    axis=1
).reset_index()


early_late[
    "traj_early_to_late_change"
] = (

    early_late[
        "traj_late_state_mean"
    ]
    -
    early_late[
        "traj_early_state_mean"
    ]

)


# ---------------------------------------------------------
# 13. Transition dynamics
# ---------------------------------------------------------

transition_features = (

    data
    .groupby(
        "stay_id",
        as_index=False
    )
    .agg(

        traj_transition_count=(
            "state_change",
            "sum"
        ),

        traj_escalation_count=(
            "escalation",
            "sum"
        ),

        traj_recovery_count=(
            "recovery",
            "sum"
        ),

        traj_longest_state_run=(
            "hours_in_current_state",
            "max"
        )

    )

)


# ---------------------------------------------------------
# 14. Whether High/Critical state was ever reached
# ---------------------------------------------------------

high_reached = (

    data
    .assign(
        high_flag=(
            data["state"] >= 3
        ).astype(int)
    )
    .groupby("stay_id")[
        "high_flag"
    ]
    .max()
    .rename(
        "traj_reached_high"
    )
    .reset_index()

)


critical_reached = (

    data
    .assign(
        critical_flag=(
            data["state"] >= 4
        ).astype(int)
    )
    .groupby("stay_id")[
        "critical_flag"
    ]
    .max()
    .rename(
        "traj_reached_critical"
    )
    .reset_index()

)


# ---------------------------------------------------------
# 15. Time to first High state
#
# If never reached:
# value = 12
#
# The separate reached_high indicator allows the model
# to distinguish:
#
# hour 11 high
# versus
# never high.
# ---------------------------------------------------------

all_stays = pd.Index(
    data["stay_id"].unique(),
    name="stay_id"
)


first_high = (

    data[
        data["state"] >= 3
    ]
    .groupby("stay_id")["hour"]
    .min()
    .reindex(
        all_stays
    )
    .fillna(12)
    .rename(
        "traj_first_high_hour"
    )
    .reset_index()

)


# ---------------------------------------------------------
# 16. Time to first Critical state
# ---------------------------------------------------------

first_critical = (

    data[
        data["state"] >= 4
    ]
    .groupby("stay_id")["hour"]
    .min()
    .reindex(
        all_stays
    )
    .fillna(12)
    .rename(
        "traj_first_critical_hour"
    )
    .reset_index()

)


# ---------------------------------------------------------
# 17. Last 3 hours
#
# Captures patient's physiological state immediately
# before prediction time.
# ---------------------------------------------------------

last_3h = (

    data[
        data["hour"].between(
            9,
            11
        )
    ]
    .groupby(
        "stay_id",
        as_index=False
    )
    .agg(

        traj_last3h_state_mean=(
            "state",
            "mean"
        ),

        traj_last3h_state_max=(
            "state",
            "max"
        )

    )

)


# =========================================================
# 18. Merge trajectory features
# =========================================================

trajectory_features = (
    initial_state
)


trajectory_blocks = [

    state_delta,
    state_slope,
    early_late,
    transition_features,
    high_reached,
    critical_reached,
    first_high,
    first_critical,
    last_3h

]


for block in trajectory_blocks:

    trajectory_features = (

        trajectory_features
        .merge(
            block,
            on="stay_id",
            how="left"
        )

    )


# =========================================================
# 19. Combine all ModelAI feature blocks
# =========================================================

modelai_features = (

    patient_info
    .merge(
        alert_features,
        on="stay_id",
        how="left"
    )
    .merge(
        state_features,
        on="stay_id",
        how="left"
    )
    .merge(
        trajectory_features,
        on="stay_id",
        how="left"
    )

)


# =========================================================
# 20. Remove temporary columns from source dataset
# =========================================================

data = data.drop(
    columns=[
        "hour_centered",
        "state_slope_component"
    ],
    errors="ignore"
)


# =========================================================
# 21. Identify feature blocks
# =========================================================

alert_columns = [

    column
    for column in modelai_features.columns
    if column.startswith(
        "alert_"
    )

]


state_columns = [

    column
    for column in modelai_features.columns
    if column.startswith(
        "state_"
    )

]


trajectory_columns = [

    column
    for column in modelai_features.columns
    if column.startswith(
        "traj_"
    )

]


feature_columns = (

    alert_columns
    +
    state_columns
    +
    trajectory_columns

)


# =========================================================
# 22. Final integrity checks
# =========================================================

duplicate_stays = int(

    modelai_features[
        "stay_id"
    ]
    .duplicated()
    .sum()

)


if duplicate_stays != 0:

    raise ValueError(
        f"Found {duplicate_stays} duplicate stay_id values."
    )


if (
    modelai_features["stay_id"].nunique()
    !=
    data["stay_id"].nunique()
):

    raise ValueError(
        "Patient count changed during feature construction."
    )


invalid_states = (

    (
        modelai_features[
            [
                "state_final",
                "state_max"
            ]
        ]
        < 0
    )
    |
    (
        modelai_features[
            [
                "state_final",
                "state_max"
            ]
        ]
        > 4
    )

).any().any()


if invalid_states:

    raise ValueError(
        "Invalid State values detected."
    )


# ---------------------------------------------------------
# Check state-hour accounting
# ---------------------------------------------------------

state_hour_columns = [

    "state_hours_s0",
    "state_hours_s1",
    "state_hours_s2",
    "state_hours_s3",
    "state_hours_s4"

]


state_hour_total = (

    modelai_features[
        state_hour_columns
    ]
    .sum(
        axis=1
    )

)


if not (
    state_hour_total == 12
).all():

    raise ValueError(
        "State-hour totals do not equal 12 for all patients."
    )


# =========================================================
# 23. NaN / Inf checks
# =========================================================

nan_count = int(

    modelai_features[
        feature_columns
    ]
    .isna()
    .sum()
    .sum()

)


numeric_values = (

    modelai_features[
        feature_columns
    ]
    .to_numpy(
        dtype=float
    )

)


inf_count = int(

    np.isinf(
        numeric_values
    )
    .sum()

)


# =========================================================
# 24. Save
# =========================================================

modelai_features.to_csv(
    OUTPUT_FILE,
    index=False
)


# =========================================================
# 25. Summary
# =========================================================

print(
    "\n========== MODELAI PATIENT FEATURES =========="
)


print(
    f"Patients:                  "
    f"{len(modelai_features):,}"
)

print(
    f"Unique stay_id:            "
    f"{modelai_features['stay_id'].nunique():,}"
)

print(
    f"Alert features:            "
    f"{len(alert_columns)}"
)

print(
    f"State features:            "
    f"{len(state_columns)}"
)

print(
    f"Trajectory features:       "
    f"{len(trajectory_columns)}"
)

print(
    f"Total ModelAI features:    "
    f"{len(feature_columns)}"
)

print(
    f"NaN values:                "
    f"{nan_count:,}"
)

print(
    f"Infinite values:           "
    f"{inf_count:,}"
)

print(
    f"Duplicate stay_id:         "
    f"{duplicate_stays}"
)


# =========================================================
# 26. Descriptive trajectory summary
# =========================================================

print(
    "\nTrajectory summary:"
)


print(
    f"Reached High state:        "
    f"{100 * modelai_features['traj_reached_high'].mean():.2f}%"
)

print(
    f"Reached Critical state:    "
    f"{100 * modelai_features['traj_reached_critical'].mean():.2f}%"
)

print(
    f"Mean transitions:          "
    f"{modelai_features['traj_transition_count'].mean():.2f}"
)

print(
    f"Mean escalations:          "
    f"{modelai_features['traj_escalation_count'].mean():.2f}"
)


# =========================================================
# 27. Train / Test verification
# =========================================================

print(
    "\nFrozen split:"
)


print(
    f"Train patients:            "
    f"{(modelai_features['split'] == 'train').sum():,}"
)

print(
    f"Test patients:             "
    f"{(modelai_features['split'] == 'test').sum():,}"
)


print(
    "\nSaved:"
)

print(
    "mimic_modelai_patient_features.csv"
)


print(
    "\n========== STEP 7 COMPLETED =========="
)