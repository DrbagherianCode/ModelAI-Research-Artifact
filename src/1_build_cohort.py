from pathlib import Path
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 1
# Build adult ICU mortality cohort
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

PATIENTS_FILE = DATA_DIR / "patients.csv.gz"
ADMISSIONS_FILE = DATA_DIR / "admissions.csv.gz"
ICUSTAYS_FILE = DATA_DIR / "icustays.csv.gz"


# ---------------------------------------------------------
# Load required columns only
# ---------------------------------------------------------

patients = pd.read_csv(
    PATIENTS_FILE,
    usecols=[
        "subject_id",
        "gender",
        "anchor_age"
    ]
)

admissions = pd.read_csv(
    ADMISSIONS_FILE,
    usecols=[
        "subject_id",
        "hadm_id",
        "hospital_expire_flag"
    ]
)

icu = pd.read_csv(
    ICUSTAYS_FILE,
    usecols=[
        "subject_id",
        "hadm_id",
        "stay_id",
        "intime",
        "outtime"
    ],
    parse_dates=[
        "intime",
        "outtime"
    ]
)


# ---------------------------------------------------------
# Merge
# ---------------------------------------------------------

cohort = (
    icu
    .merge(
        patients,
        on="subject_id",
        how="inner"
    )
    .merge(
        admissions,
        on=[
            "subject_id",
            "hadm_id"
        ],
        how="inner"
    )
)


# ---------------------------------------------------------
# Adult patients only
# ---------------------------------------------------------

cohort = cohort[
    cohort["anchor_age"] >= 18
].copy()


# ---------------------------------------------------------
# ICU duration
# ---------------------------------------------------------

cohort["icu_hours"] = (
    cohort["outtime"]
    - cohort["intime"]
).dt.total_seconds() / 3600


# Need full 12-hour observation window
cohort = cohort[
    cohort["icu_hours"] >= 12
].copy()


# ---------------------------------------------------------
# First ICU stay per patient
# ---------------------------------------------------------

cohort = (
    cohort
    .sort_values(
        ["subject_id", "intime"]
    )
    .drop_duplicates(
        subset="subject_id",
        keep="first"
    )
)


# ---------------------------------------------------------
# Prediction time
# ---------------------------------------------------------

cohort["prediction_time"] = (
    cohort["intime"]
    + pd.Timedelta(hours=12)
)


# ---------------------------------------------------------
# Final label
# ---------------------------------------------------------

cohort["mortality"] = (
    cohort["hospital_expire_flag"]
    .astype(int)
)


# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

OUTPUT_FILE = (
    BASE_DIR
    / "mimic_mortality_cohort.csv"
)

cohort.to_csv(
    OUTPUT_FILE,
    index=False
)


# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------

negative = int(
    (cohort["mortality"] == 0).sum()
)

positive = int(
    (cohort["mortality"] == 1).sum()
)

prevalence = (
    100 * positive / len(cohort)
)


print(
    "\n========== MIMIC-IV MORTALITY COHORT =========="
)

print(
    f"Eligible patients:      {len(cohort)}"
)

print(
    f"Survived (0):           {negative}"
)

print(
    f"Died (1):               {positive}"
)

print(
    f"Mortality prevalence:   {prevalence:.2f}%"
)

print(
    "\nObservation window:     first 12 hours of ICU"
)

print(
    "Outcome:                in-hospital mortality"
)

print(
    "\nSaved:"
)

print(
    "mimic_mortality_cohort.csv"
)

print(
    "\n========== STEP 1 COMPLETED =========="
)