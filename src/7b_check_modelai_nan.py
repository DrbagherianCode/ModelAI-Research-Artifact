from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

FILE = (
    BASE_DIR
    / "mimic_modelai_patient_features.csv"
)


data = pd.read_csv(FILE)


feature_columns = [
    c
    for c in data.columns
    if (
        c.startswith("alert_")
        or c.startswith("state_")
        or c.startswith("traj_")
    )
]


nan_by_column = (
    data[feature_columns]
    .isna()
    .sum()
)


nan_by_column = (
    nan_by_column[
        nan_by_column > 0
    ]
    .sort_values(
        ascending=False
    )
)


print(
    "\n========== NaN BY FEATURE =========="
)

print(
    nan_by_column
)


patients_with_nan = (
    data[feature_columns]
    .isna()
    .any(axis=1)
)


print(
    "\nPatients with at least one NaN:"
)

print(
    patients_with_nan.sum()
)


print(
    "\nTotal NaN:"
)

print(
    data[feature_columns]
    .isna()
    .sum()
    .sum()
)


print(
    "\n========== CHECK COMPLETED =========="
)