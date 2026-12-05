"""
pmv_labels.py

Build patient-level Prolonged Mechanical Ventilation (PMV) labels using a
24-hour landmark design (paper Sec 2.1 Eq. 3, Sec 3.2; DECISIONS.md Sec 1).

Prediction time
    End of ICU hour LANDMARK_HOUR = T_STAR_HOURS-1 (hours 0..23 observed).

Target episode
    The FIRST contiguous run of invasive == 1. Gaps are NOT merged: any hour
    with invasive == 0 ends the episode, even if ventilation resumes later.

Landmark eligibility (uses only information up to hour 23)
    1) the first invasive episode started at or before hour 23,
    2) it is still active at hour 23,
    3) the patient is alive, in the ICU and not discharged at hour 23.

PMV label
    PMV = 1  episode lasts > PMV_THRESHOLD_HOURS (336 h), whatever happens later.
    PMV = 0  episode ends within <= 336 h by extubation            (end_reason = "extubation")
    PMV = 0  episode ends within <= 336 h at or after death         (end_reason = "death")
             -> the initial attempt did not last > 14 days; death on the
                ventilator is a real outcome and is NOT excluded (this avoids
                selecting the cohort on post-index survival).
    EXCLUDED episode ends within <= 336 h at ICU exit or hospital discharge
             without death -> true duration unknown (censored).

`end_reason` is saved so that a sensitivity analysis can evaluate the SAME
trained models with death-ended episodes removed, without re-splitting.

Output
    outputs/pmv_labels.csv          one row per patient file (all statuses)
    outputs/pmv_labels_summary.json counts + dataset file-list fingerprint

Run
    python pmv_labels.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_ROOT, OUTPUT_DIR, T_STAR_HOURS, PMV_THRESHOLD_HOURS

OUTPUT_FILE = OUTPUT_DIR / "pmv_labels.csv"
SUMMARY_FILE = OUTPUT_DIR / "pmv_labels_summary.json"

LANDMARK_HOUR = T_STAR_HOURS - 1
PROGRESS_EVERY = 500

TERMINAL_COLUMNS = ["death_outcome", "icuouttime_outcome", "discharge_outcome"]
REQUIRED_COLUMNS = ["hr", "subject_id", "invasive"] + TERMINAL_COLUMNS


# =============================================================================
# 1. LOAD AND VALIDATE ONE PATIENT FILE
# =============================================================================

def load_patient(path: Path) -> pd.DataFrame:
    """Read the label columns and check the hourly grid and binary streams."""
    df = pd.read_csv(path, usecols=REQUIRED_COLUMNS)

    if df["subject_id"].nunique() != 1:
        raise ValueError(f"Expected one subject_id, found {df['subject_id'].unique().tolist()}")

    df = df.sort_values("hr").reset_index(drop=True)
    if not np.array_equal(df["hr"].to_numpy(), np.arange(len(df))):
        raise ValueError("hr must be a contiguous grid starting at 0.")
    if len(df) <= LANDMARK_HOUR + PMV_THRESHOLD_HOURS + 1:
        raise ValueError("Patient grid is too short to determine the PMV label.")

    for column in ["invasive"] + TERMINAL_COLUMNS:
        if not df[column].isin([0, 1]).all():
            raise ValueError(f"{column} is not a complete 0/1 stream.")
    return df


# =============================================================================
# 2. FIRST INVASIVE EPISODE (no gap merging)
# =============================================================================

def first_invasive_episode(invasive: np.ndarray):
    """Return (start, end) hour of the first contiguous run of 1s, or None."""
    on = np.flatnonzero(invasive == 1)
    if len(on) == 0:
        return None
    start = int(on[0])
    end = start
    while end + 1 < len(invasive) and invasive[end + 1] == 1:
        end += 1
    return start, end


# =============================================================================
# 3. LABEL ONE PATIENT
# =============================================================================

def label_one_patient(df: pd.DataFrame) -> dict:
    row = {
        "subject_id": int(df["subject_id"].iloc[0]),
        "first_inv_start_hr": np.nan, "first_inv_end_hr": np.nan,
        "first_inv_duration_h": np.nan, "landmark_eligible": 0,
        "include_in_pmv_cohort": 0, "pmv": np.nan, "end_reason": "", "label_status": "",
    }

    episode = first_invasive_episode(df["invasive"].to_numpy())
    if episode is None:
        row["label_status"] = "excluded_no_invasive_ventilation"
        return row

    start, end = episode
    duration = end - start + 1
    row.update({"first_inv_start_hr": start, "first_inv_end_hr": end, "first_inv_duration_h": duration})

    # --- Landmark eligibility: information up to hour 23 only ---------------
    if start > LANDMARK_HOUR:
        row["label_status"] = "excluded_first_invasive_starts_after_landmark"
        return row
    if end < LANDMARK_HOUR:
        row["label_status"] = "excluded_first_invasive_ended_before_landmark"
        return row
    if df.loc[LANDMARK_HOUR, TERMINAL_COLUMNS].sum() > 0:
        row["label_status"] = "excluded_terminal_event_by_landmark"
        return row

    row["landmark_eligible"] = 1

    # --- Positive: the first episode lasted > 336 h -------------------------
    if duration > PMV_THRESHOLD_HOURS:
        row.update({"include_in_pmv_cohort": 1, "pmv": 1, "end_reason": "exceeded_threshold",
                    "label_status": "included_pmv_positive"})
        return row

    # --- Short episode: look at the first hour with invasive == 0 -----------
    transition = df.loc[end + 1]  # exists: grid length was checked in load_patient
    if transition["death_outcome"] == 1:
        row.update({"include_in_pmv_cohort": 1, "pmv": 0, "end_reason": "death",
                    "label_status": "included_pmv_negative_death"})
    elif transition["icuouttime_outcome"] == 1 or transition["discharge_outcome"] == 1:
        row["label_status"] = "excluded_censored_exit_while_ventilated"
    else:
        row.update({"include_in_pmv_cohort": 1, "pmv": 0, "end_reason": "extubation",
                    "label_status": "included_pmv_negative_extubation"})
    return row


# =============================================================================
# 4. PROCESS ALL FILES
# =============================================================================

def find_patient_files(data_root: Path) -> list[Path]:
    if not data_root.exists():
        raise FileNotFoundError(f"DATA_ROOT does not exist: {data_root}")
    files = sorted(data_root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found below {data_root}")
    return files


def file_list_fingerprint(files: list[Path], data_root: Path) -> str:
    """SHA-256 over (relative path, size) of every patient file -- dataset version record."""
    text = "\n".join(f"{f.relative_to(data_root).as_posix()}\t{f.stat().st_size}" for f in files)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_labels(files: list[Path]) -> pd.DataFrame:
    rows, t0 = [], time.time()
    for i, path in enumerate(files, start=1):
        try:
            row = label_one_patient(load_patient(path))
            row["processing_error"] = ""
        except Exception as exc:
            row = {"subject_id": np.nan, "include_in_pmv_cohort": 0, "pmv": np.nan,
                   "label_status": "processing_error", "processing_error": str(exc)}
        row["source_file"] = str(path)
        rows.append(row)
        if i % PROGRESS_EVERY == 0 or i == len(files):
            print(f"Processed {i:,}/{len(files):,} ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


# =============================================================================
# 5. CONSISTENCY CHECKS
# =============================================================================

def validate_labels(labels: pd.DataFrame) -> None:
    ok = labels[labels["processing_error"].eq("")]
    inc = ok[ok["include_in_pmv_cohort"].eq(1)]

    if ok["subject_id"].duplicated().any():
        raise ValueError("Duplicate subject_id across patient files.")
    if not inc["pmv"].isin([0, 1]).all():
        raise ValueError("Included patients must have PMV in {0,1}.")
    if not (inc["first_inv_start_hr"].le(LANDMARK_HOUR) & inc["first_inv_end_hr"].ge(LANDMARK_HOUR)).all():
        raise ValueError("An included patient violates the landmark rule.")
    if (inc["pmv"].eq(1) & inc["first_inv_duration_h"].le(PMV_THRESHOLD_HOURS)).any():
        raise ValueError("A PMV-positive patient has duration <= threshold.")
    if (inc["pmv"].eq(0) & inc["first_inv_duration_h"].gt(PMV_THRESHOLD_HOURS)).any():
        raise ValueError("A PMV-negative patient has duration > threshold.")
    if not inc["end_reason"].isin(["exceeded_threshold", "death", "extubation"]).all():
        raise ValueError("Included patient with unknown end_reason.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 78)
    print("ESMEL - PMV LANDMARK COHORT AND LABEL GENERATION")
    print("=" * 78)
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"Observation window: hr 0..{LANDMARK_HOUR} | PMV: first INV episode > {PMV_THRESHOLD_HOURS} h | no gap merging")

    files = find_patient_files(DATA_ROOT)
    labels = build_labels(files)
    validate_labels(labels)

    errors = labels[labels["processing_error"].ne("")]
    if not errors.empty:
        print(f"\nWARNING: {len(errors)} files failed; prepare_pmv_model_data.py will refuse to run.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUTPUT_FILE, index=False)

    cohort = labels[labels["include_in_pmv_cohort"].eq(1)]
    summary = {
        "n_patient_files": len(files),
        "dataset_file_list_sha256": file_list_fingerprint(files, DATA_ROOT),
        "landmark_hour": LANDMARK_HOUR,
        "pmv_threshold_hours": PMV_THRESHOLD_HOURS,
        "gap_rule": "no merging: any hour with invasive==0 ends the first episode",
        "death_rule": "death ending a <=336 h episode -> PMV=0 (end_reason='death'); ICU/hospital exit without death -> excluded (censored)",
        "included": int(len(cohort)),
        "pmv_positive": int(cohort["pmv"].eq(1).sum()),
        "pmv_negative": int(cohort["pmv"].eq(0).sum()),
        "end_reason_counts": cohort["end_reason"].value_counts().to_dict(),
        "status_counts": labels["label_status"].value_counts().to_dict(),
        "processing_errors": int(len(errors)),
    }
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nStatus counts:")
    for status, n in summary["status_counts"].items():
        print(f"  {status:<50s} {n:,}")
    print(f"\nIncluded: {summary['included']:,} | PMV+ {summary['pmv_positive']:,} | PMV- {summary['pmv_negative']:,}")
    print(f"End reasons: {summary['end_reason_counts']}")
    print(f"\nSaved:\n  {OUTPUT_FILE}\n  {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
