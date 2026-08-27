from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 6
# ModelAI Temporal State Machine
#
# Input:
#   mimic_modelai_alerts.csv
#
# Output:
#   mimic_modelai_states.csv
#
# States:
#   S0 = Stable
#   S1 = Mild
#   S2 = Elevated
#   S3 = High
#   S4 = Critical
# =========================================================


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "mimic_modelai_alerts.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "mimic_modelai_states.csv"
)


# =========================================================
# 1. Load hourly alert data
# =========================================================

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
    "\n========== BUILDING MODELAI STATES =========="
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
# 2. Data-quality flag
#
# We require at least 3 available physiological signals.
#
# If fewer than 3 signals are available in an hour,
# the State Machine keeps the patient's previous state.
# =========================================================

data["data_insufficient"] = (
    data["observed_signal_count"] < 3
).astype(int)


# =========================================================
# 3. Prepare alert variables
#
# Missing alerts are treated as unavailable rather than
# positive alerts.
# =========================================================

active = (
    data["active_alert_count"]
    .fillna(0)
)

severe = (
    data["severe_alert_count"]
    .fillna(0)
)

map_low = (
    data["map_low_alert"]
    .fillna(0)
)

alert_persistence = (
    data["alert_hours_last_3h"]
    .fillna(0)
)

severe_persistence = (
    data["severe_hours_last_3h"]
    .fillna(0)
)


# =========================================================
# 4. Candidate State
#
# Important:
# These are ModelAI research states.
# They are NOT validated diagnostic categories.
#
# Candidate state is calculated only from:
#   - current alerts
#   - severity
#   - recent persistence
#
# Mortality is NOT used.
# =========================================================


# ---------------------------------------------------------
# S4 = Critical
#
# Rule:
#   >= 3 severe abnormalities
#
# OR
#
#   low MAP + >= 2 severe abnormalities
# ---------------------------------------------------------

critical = (

    (severe >= 3)

    |

    (
        (map_low >= 1)
        &
        (severe >= 2)
    )
)


# ---------------------------------------------------------
# S3 = High Risk
#
# Rule:
#   >= 2 severe abnormalities
#
# OR
#
#   >= 3 simultaneous active alerts
#
# OR
#
#   severe abnormality present in at least
#   2 of the last 3 hours
# ---------------------------------------------------------

high = (

    (severe >= 2)

    |

    (active >= 3)

    |

    (severe_persistence >= 2)
)


# ---------------------------------------------------------
# S2 = Elevated Risk
#
# Rule:
#   >= 1 severe abnormality
#
# OR
#
#   >= 2 simultaneous alerts
#
# OR
#
#   alerts present for at least
#   2 of the last 3 hours
# ---------------------------------------------------------

elevated = (

    (severe >= 1)

    |

    (active >= 2)

    |

    (alert_persistence >= 2)
)


# ---------------------------------------------------------
# S1 = Mild
#
# At least one physiological alert
# ---------------------------------------------------------

mild = (
    data["any_alert"] == 1
)


# ---------------------------------------------------------
# S0 = Stable
#
# Default if none of the above rules apply.
# ---------------------------------------------------------

data["candidate_state"] = np.select(

    [
        critical,
        high,
        elevated,
        mild
    ],

    [
        4,
        3,
        2,
        1
    ],

    default=0

).astype(int)


# =========================================================
# 5. Run Temporal State Machine
#
# Main ModelAI temporal rule:
#
# Deterioration:
#   Immediate upward transition is allowed.
#
# Recovery:
#   Patient can move downward by at most
#   ONE state per hour.
#
# Example:
#
#   S4 -> S3 -> S2 -> S1 -> S0
#
# rather than:
#
#   S4 -> S0
#
# If data are insufficient:
#   retain previous state.
# =========================================================

processed_patients = []


for stay_id, patient in data.groupby(
    "stay_id",
    sort=False
):

    patient = (
        patient
        .sort_values("hour")
        .copy()
    )

    states = []

    previous_state = 0


    for _, row in patient.iterrows():

        # ---------------------------------------------
        # Insufficient physiological information
        # ---------------------------------------------

        if row["data_insufficient"] == 1:

            current_state = (
                previous_state
            )


        else:

            candidate = int(
                row["candidate_state"]
            )


            # -----------------------------------------
            # Deterioration:
            # escalation may happen immediately
            # -----------------------------------------

            if candidate >= previous_state:

                current_state = candidate


            # -----------------------------------------
            # Recovery:
            # maximum one state downward per hour
            # -----------------------------------------

            else:

                current_state = max(
                    candidate,
                    previous_state - 1
                )


        states.append(
            current_state
        )

        previous_state = (
            current_state
        )


    patient["state"] = states


    # Explicitly preserve stay_id
    patient["stay_id"] = stay_id


    processed_patients.append(
        patient
    )


# ---------------------------------------------------------
# Combine all patients
# ---------------------------------------------------------

data = pd.concat(
    processed_patients,
    ignore_index=True
)


# Restore deterministic chronological order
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


# =========================================================
# 6. Add human-readable State labels
# =========================================================

STATE_LABELS = {

    0: "Stable",

    1: "Mild",

    2: "Elevated",

    3: "High",

    4: "Critical"
}


data["state_label"] = (
    data["state"]
    .map(
        STATE_LABELS
    )
)


# =========================================================
# 7. Previous State
# =========================================================

data["previous_state"] = (
    data
    .groupby("stay_id")["state"]
    .shift(1)
)


# First hour:
# previous state = current state
data["previous_state"] = (
    data["previous_state"]
    .fillna(
        data["state"]
    )
    .astype(int)
)


# =========================================================
# 8. State transitions
# =========================================================

data["state_change"] = (

    data["state"]
    !=
    data["previous_state"]

).astype(int)


data["escalation"] = (

    data["state"]
    >
    data["previous_state"]

).astype(int)


data["recovery"] = (

    data["state"]
    <
    data["previous_state"]

).astype(int)


# =========================================================
# 9. Highest State reached so far
# =========================================================

data["max_state_so_far"] = (

    data
    .groupby("stay_id")["state"]
    .cummax()

)


# =========================================================
# 10. Number of consecutive hours in current State
# =========================================================

previous_for_run = (
    data
    .groupby("stay_id")["state"]
    .shift(1)
)


new_state_run = (

    data["state"]
    !=
    previous_for_run

)


# First row of every patient starts a new run
new_state_run = (
    new_state_run
    .fillna(True)
)


data["state_run_id"] = (

    new_state_run
    .groupby(
        data["stay_id"]
    )
    .cumsum()

)


data["hours_in_current_state"] = (

    data
    .groupby(
        [
            "stay_id",
            "state_run_id"
        ]
    )
    .cumcount()

    + 1
)


# Temporary helper column no longer needed
data = data.drop(
    columns=[
        "state_run_id"
    ]
)


# =========================================================
# 11. Cumulative transition statistics
# =========================================================

data["transition_count_so_far"] = (

    data
    .groupby("stay_id")[
        "state_change"
    ]
    .cumsum()

)


data["escalation_count_so_far"] = (

    data
    .groupby("stay_id")[
        "escalation"
    ]
    .cumsum()

)


data["recovery_count_so_far"] = (

    data
    .groupby("stay_id")[
        "recovery"
    ]
    .cumsum()

)


# =========================================================
# 12. Basic consistency checks
# =========================================================

expected_patients = (
    data["stay_id"].nunique()
)

expected_rows = (
    expected_patients * 12
)


if len(data) != expected_rows:

    print(
        "\nWARNING:"
    )

    print(
        f"Expected approximately "
        f"{expected_rows:,} hourly rows, "
        f"but found {len(data):,}."
    )


if data["state"].isna().any():

    raise ValueError(
        "NaN values found in State variable."
    )


if not data["state"].between(
    0,
    4
).all():

    raise ValueError(
        "Invalid State values detected."
    )


# =========================================================
# 13. Save hourly State trajectory
# =========================================================

data.to_csv(
    OUTPUT_FILE,
    index=False
)


# =========================================================
# 14. Summary statistics
# =========================================================

print(
    "\n========== MODELAI STATE MACHINE =========="
)


print(
    f"Patients:             "
    f"{data['stay_id'].nunique():,}"
)

print(
    f"Hourly rows:          "
    f"{len(data):,}"
)


# ---------------------------------------------------------
# Hourly state distribution
# ---------------------------------------------------------

print(
    "\nHourly state distribution:"
)


state_distribution = (

    data["state"]
    .value_counts()
    .sort_index()

)


for state in range(5):

    count = int(
        state_distribution.get(
            state,
            0
        )
    )

    percentage = (

        100
        * count
        / len(data)

    )

    print(

        f"S{state} "
        f"{STATE_LABELS[state]:10s}: "
        f"{count:7,d} "
        f"({percentage:6.2f}%)"

    )


# =========================================================
# 15. Maximum State reached per patient
# =========================================================

max_state_patient = (

    data
    .groupby("stay_id")["state"]
    .max()

)


print(
    "\nMaximum state reached per patient:"
)


for state in range(5):

    count = int(
        (
            max_state_patient
            == state
        ).sum()
    )

    percentage = (

        100
        * count
        / len(max_state_patient)

    )

    print(

        f"S{state} "
        f"{STATE_LABELS[state]:10s}: "
        f"{count:6,d} "
        f"({percentage:6.2f}%)"

    )


# =========================================================
# 16. Transition statistics
# =========================================================

transitions = (

    data
    .groupby("stay_id")[
        "state_change"
    ]
    .sum()

)


escalations = (

    data
    .groupby("stay_id")[
        "escalation"
    ]
    .sum()

)


recoveries = (

    data
    .groupby("stay_id")[
        "recovery"
    ]
    .sum()

)


print(
    f"\nMean transitions/patient:   "
    f"{transitions.mean():.2f}"
)

print(
    f"Median transitions/patient: "
    f"{transitions.median():.1f}"
)

print(
    f"Mean escalations/patient:   "
    f"{escalations.mean():.2f}"
)

print(
    f"Mean recoveries/patient:    "
    f"{recoveries.mean():.2f}"
)


# =========================================================
# 17. Insufficient-data statistics
# =========================================================

insufficient_patients = (

    data
    .groupby("stay_id")[
        "data_insufficient"
    ]
    .max()
    .sum()

)


insufficient_hours = int(
    data[
        "data_insufficient"
    ].sum()
)


print(
    "\nPatients with at least one "
    "insufficient-data hour:"
)

print(
    f"{int(insufficient_patients):,}"
)


print(
    "\nTotal insufficient-data hours:"
)

print(
    f"{insufficient_hours:,} "
    f"({100 * insufficient_hours / len(data):.2f}%)"
)


# =========================================================
# 18. Mortality by maximum State
#
# IMPORTANT:
# Mortality was NOT used to construct the states.
#
# This is only a descriptive validation performed
# AFTER State construction.
# =========================================================

if "mortality" in data.columns:

    patient_summary = (

        data
        .groupby(
            "stay_id",
            as_index=False
        )
        .agg(

            mortality=(
                "mortality",
                "first"
            ),

            max_state=(
                "state",
                "max"
            )

        )

    )


    print(
        "\nMortality by maximum state:"
    )


    for state in range(5):

        subset = patient_summary[
            patient_summary["max_state"]
            == state
        ]

        if len(subset) == 0:

            mortality_rate = 0

        else:

            mortality_rate = (
                100
                * subset["mortality"]
                .mean()
            )


        print(

            f"S{state} "
            f"{STATE_LABELS[state]:10s}: "
            f"N={len(subset):6,d}, "
            f"Mortality={mortality_rate:6.2f}%"

        )


# =========================================================
# 19. Save confirmation
# =========================================================

print(
    "\nSaved:"
)

print(
    "mimic_modelai_states.csv"
)


print(
    "\n========== STEP 6 COMPLETED =========="
)