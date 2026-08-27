from pathlib import Path
import numpy as np
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 5
# ModelAI Expert Alert Engine
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "mimic_modelai_hourly.csv"
OUTPUT_FILE = BASE_DIR / "mimic_modelai_alerts.csv"


# ---------------------------------------------------------
# Load hourly trajectories
# ---------------------------------------------------------

data = pd.read_csv(INPUT_FILE)

data = data.sort_values(
    ["stay_id", "hour"]
).reset_index(drop=True)


SIGNALS = [
    "heart_rate",
    "map",
    "resp_rate",
    "spo2",
    "temperature"
]


# =========================================================
# 1. Limited forward filling
#
# Only past measurements can fill later hours.
# Maximum carry-forward = 2 hours.
# No backward filling -> no future leakage.
# =========================================================

for signal in SIGNALS:

    data[f"{signal}_filled"] = (
        data
        .groupby("stay_id")[signal]
        .ffill(limit=2)
    )

    data[f"{signal}_missing"] = (
        data[f"{signal}_filled"]
        .isna()
        .astype(int)
    )


# =========================================================
# 2. NEWS2 component scores
# These are component scores only, NOT full NEWS2.
# =========================================================


# ---------------------------------------------------------
# Heart rate / Pulse
#
# <=40       -> 3
# 41-50      -> 1
# 51-90      -> 0
# 91-110     -> 1
# 111-130    -> 2
# >=131      -> 3
# ---------------------------------------------------------

def heart_rate_score(x):

    if pd.isna(x):
        return np.nan

    if x <= 40:
        return 3

    if x <= 50:
        return 1

    if x <= 90:
        return 0

    if x <= 110:
        return 1

    if x <= 130:
        return 2

    return 3


# ---------------------------------------------------------
# Respiratory rate
#
# <=8        -> 3
# 9-11       -> 1
# 12-20      -> 0
# 21-24      -> 2
# >=25       -> 3
# ---------------------------------------------------------

def respiratory_score(x):

    if pd.isna(x):
        return np.nan

    if x <= 8:
        return 3

    if x <= 11:
        return 1

    if x <= 20:
        return 0

    if x <= 24:
        return 2

    return 3


# ---------------------------------------------------------
# SpO2 - NEWS2 Scale 1
#
# <=91       -> 3
# 92-93      -> 2
# 94-95      -> 1
# >=96       -> 0
#
# We use Scale 1 because the current dataset does not
# identify patients prescribed the 88-92% Scale 2 target.
# ---------------------------------------------------------

def spo2_score(x):

    if pd.isna(x):
        return np.nan

    if x <= 91:
        return 3

    if x <= 93:
        return 2

    if x <= 95:
        return 1

    return 0


# ---------------------------------------------------------
# Temperature
#
# <=35.0       -> 3
# 35.1-36.0    -> 1
# 36.1-38.0    -> 0
# 38.1-39.0    -> 1
# >=39.1       -> 2
# ---------------------------------------------------------

def temperature_score(x):

    if pd.isna(x):
        return np.nan

    if x <= 35.0:
        return 3

    if x <= 36.0:
        return 1

    if x <= 38.0:
        return 0

    if x <= 39.0:
        return 1

    return 2


# =========================================================
# 3. Apply clinical alert rules
# =========================================================

data["hr_score"] = (
    data["heart_rate_filled"]
    .apply(heart_rate_score)
)

data["rr_score"] = (
    data["resp_rate_filled"]
    .apply(respiratory_score)
)

data["spo2_score"] = (
    data["spo2_filled"]
    .apply(spo2_score)
)

data["temp_score"] = (
    data["temperature_filled"]
    .apply(temperature_score)
)


# ---------------------------------------------------------
# MAP alert
#
# Separate from NEWS2 because NEWS2 uses systolic BP.
# ---------------------------------------------------------

data["map_low_alert"] = np.where(
    data["map_filled"].isna(),
    np.nan,
    (data["map_filled"] < 65).astype(int)
)


# =========================================================
# 4. Binary alert flags
# =========================================================

data["hr_alert"] = np.where(
    data["hr_score"].isna(),
    np.nan,
    (data["hr_score"] > 0).astype(int)
)

data["rr_alert"] = np.where(
    data["rr_score"].isna(),
    np.nan,
    (data["rr_score"] > 0).astype(int)
)

data["spo2_alert"] = np.where(
    data["spo2_score"].isna(),
    np.nan,
    (data["spo2_score"] > 0).astype(int)
)

data["temp_alert"] = np.where(
    data["temp_score"].isna(),
    np.nan,
    (data["temp_score"] > 0).astype(int)
)


# =========================================================
# 5. Aggregate alert information
# =========================================================

score_columns = [
    "hr_score",
    "rr_score",
    "spo2_score",
    "temp_score"
]

alert_columns = [
    "hr_alert",
    "rr_alert",
    "spo2_alert",
    "temp_alert",
    "map_low_alert"
]


# Partial physiological warning score.
# This must NOT be called full NEWS2.
data["partial_news_score"] = (
    data[score_columns]
    .sum(
        axis=1,
        min_count=1
    )
)


# Number of currently active alerts
data["active_alert_count"] = (
    data[alert_columns]
    .sum(
        axis=1,
        min_count=1
    )
)


# Number of severe NEWS2 components
# Component score >= 2
data["severe_alert_count"] = (
    data[score_columns]
    .ge(2)
    .where(
        data[score_columns].notna()
    )
    .sum(
        axis=1,
        min_count=1
    )
)


# Number of signals actually available
data["observed_signal_count"] = (
    5
    - data[
        [
            "heart_rate_missing",
            "map_missing",
            "resp_rate_missing",
            "spo2_missing",
            "temperature_missing"
        ]
    ].sum(axis=1)
)


data["missing_signal_count"] = (
    5
    - data["observed_signal_count"]
)


# Any active physiological warning
data["any_alert"] = (
    data["active_alert_count"]
    .fillna(0)
    .gt(0)
    .astype(int)
)


# =========================================================
# 6. Alert persistence
#
# Number of active-alert hours within recent 3 hours.
# Uses current and previous hours only.
# =========================================================

data["alert_hours_last_3h"] = (
    data
    .groupby("stay_id")["any_alert"]
    .rolling(
        window=3,
        min_periods=1
    )
    .sum()
    .reset_index(
        level=0,
        drop=True
    )
)


# Severe alert persistence
data["severe_any"] = (
    data["severe_alert_count"]
    .fillna(0)
    .gt(0)
    .astype(int)
)


data["severe_hours_last_3h"] = (
    data
    .groupby("stay_id")["severe_any"]
    .rolling(
        window=3,
        min_periods=1
    )
    .sum()
    .reset_index(
        level=0,
        drop=True
    )
)


# =========================================================
# 7. Save
# =========================================================

data.to_csv(
    OUTPUT_FILE,
    index=False
)


# =========================================================
# 8. Summary
# =========================================================

print(
    "\n========== MODELAI EXPERT ALERTS =========="
)

print(
    f"Patients:                "
    f"{data['stay_id'].nunique()}"
)

print(
    f"Hourly rows:             "
    f"{len(data):,}"
)


print("\nAlert prevalence by hour:")

for alert in alert_columns:

    valid = data[alert].dropna()

    prevalence = (
        100 * valid.mean()
        if len(valid) > 0
        else 0
    )

    print(
        f"{alert:20s}: "
        f"{prevalence:6.2f}%"
    )


print(
    "\nHours with any alert:    "
    f"{100 * data['any_alert'].mean():.2f}%"
)


print(
    "Hours with severe alert: "
    f"{100 * data['severe_any'].mean():.2f}%"
)


print(
    "\nMean active alerts/hour: "
    f"{data['active_alert_count'].mean():.3f}"
)


print(
    "Mean partial NEWS score: "
    f"{data['partial_news_score'].mean():.3f}"
)


print("\nMissingness after 2h forward fill:")

for signal in SIGNALS:

    missing = (
        100
        * data[f"{signal}_missing"]
        .mean()
    )

    print(
        f"{signal:15s}: "
        f"{missing:6.2f}%"
    )


print("\nSaved:")
print(
    "mimic_modelai_alerts.csv"
)

print(
    "\n========== STEP 5 COMPLETED =========="
)