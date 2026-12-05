"""
make_synthetic_dataset.py

Writes a SYNTHETIC dataset in the exact file format of "A Temporal Dataset for Respiratory
Support in Critically Ill Patients" v1.1.0 (one CSV per patient, 63 columns, hr 0..2160,
folders named by the first three digits of subject_id). No real patient data is read or
copied: every value is drawn from simple random rules.

Purpose: run the whole pipeline (labels -> preparation -> alerts -> states -> models ->
controls -> thresholds -> manifest -> validation dry run) on fake patients, to check that the
code works end to end before touching the real data.

Every synthetic patient is ventilated invasively from hour 1..5 and still ventilated at hour
23, so every patient enters the PMV cohort; half are ventilated > 336 h (PMV = 1).

Run     python make_synthetic_dataset.py <output folder> [n_patients]
        (default n_patients = 120)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ("hr,subject_id,hadm_id,stay_id,intime,outtime,invasive,noninvasive,highflow,discharge_outcome,"
           "icuouttime_outcome,death_outcome,elixhauser_vanwalraven,gcs,gcs_motor,gcs_verbal,gcs_eyes,gcs_unable,"
           "gender,anchor_age,anchor_year,insurance,language,marital_status,race,first_careunit,los,pinsp_draeger,"
           "pinsp_hamilton,ppeak,set_peep,total_peep,pcv_level,rr,set_rr,total_rr,set_tv,total_tv,set_fio2,"
           "set_ie_ratio,set_pc_draeger,set_pc,height_inch,pbw_kg,calculated_bicarbonate,pCO2,pH,pO2,so2,"
           "vasopressor,crrt,heart_rate,sbp,dbp,mbp,sbp_ni,dbp_ni,mbp_ni,temperature,spo2,glucose,sepsis3,"
           "sofa_24hours").split(",")
HOURS = 2161
CAREUNITS = ["Medical Intensive Care Unit (MICU)", "Surgical Intensive Care Unit (SICU)",
             "Cardiac Vascular Intensive Care Unit (CVICU)"]


def sparse(rng, values, keep):
    """Keep each hourly value with probability `keep`, else NaN."""
    return np.where(rng.random(len(values)) < keep, values, np.nan)


def one_patient(subject_id: int, pmv: int, rng) -> pd.DataFrame:
    hr = np.arange(HOURS)
    start = int(rng.integers(1, 6))
    end = int(rng.integers(340, 420)) if pmv else int(rng.integers(30, 300))   # last invasive hour
    icu_out = end + int(rng.integers(24, 96))
    death = pmv == 0 and rng.random() < 0.2                                   # some short episodes end in death
    df = pd.DataFrame({"hr": hr})
    df["subject_id"], df["hadm_id"], df["stay_id"] = subject_id, 20000000 + subject_id % 1000000, 30000000 + subject_id % 1000000
    df["intime"], df["outtime"] = "2150-01-01 00:00:00", "2150-02-01 00:00:00"

    invasive = ((hr >= start) & (hr <= end)).astype(int)
    if death:
        invasive[end + 1:] = 0
    highflow = ((hr >= 1) & (hr < start) & (rng.random() < 0.5)).astype(int)
    df["invasive"], df["noninvasive"], df["highflow"] = invasive, 0, highflow
    df["icuouttime_outcome"] = (hr >= icu_out).astype(int)
    df["death_outcome"] = ((hr >= end + 1) if death else np.zeros(HOURS, bool)).astype(int)
    if death:
        df["icuouttime_outcome"] = (hr >= end + 1).astype(int)
    df["discharge_outcome"] = (hr >= icu_out + 48).astype(int) if not death else df["icuouttime_outcome"]
    df["elixhauser_vanwalraven"] = int(rng.integers(0, 30))

    on_vent = invasive == 1
    motor = rng.choice([3, 4, 5, 6], HOURS).astype(float)
    df["gcs_motor"] = sparse(rng, motor, 0.3)
    df["gcs_eyes"] = np.where(df["gcs_motor"].notna(), rng.choice([1, 2, 3, 4], HOURS), np.nan)
    df["gcs_verbal"] = np.where(df["gcs_motor"].notna(), np.where(on_vent, 0, rng.choice([1, 2, 3, 4, 5], HOURS)), np.nan)
    df["gcs"] = np.where(df["gcs_verbal"] == 0, 15, df["gcs_motor"] + df["gcs_verbal"] + df["gcs_eyes"])
    df["gcs_unable"] = df["gcs_eyes"]                                          # the dataset bug, reproduced
    df["gender"], df["anchor_age"], df["anchor_year"] = rng.choice(["F", "M"]), int(rng.integers(20, 90)), 2150
    df["insurance"], df["language"], df["marital_status"], df["race"] = "Other", "ENGLISH", "SINGLE", "WHITE"
    df["first_careunit"], df["los"] = rng.choice(CAREUNITS), icu_out / 24.0

    vent = lambda values, keep=0.25: np.where(on_vent, sparse(rng, values, keep), np.nan)
    for c in ["pinsp_draeger", "pinsp_hamilton", "pcv_level", "set_pc_draeger", "set_pc", "set_ie_ratio",
              "calculated_bicarbonate", "so2", "height_inch", "pbw_kg"]:
        df[c] = np.nan
    df["ppeak"] = vent(rng.normal(22, 6, HOURS))
    df["set_peep"] = vent(rng.choice([5, 8, 10, 12], HOURS).astype(float))
    df["total_peep"] = vent(rng.choice([5, 8, 10], HOURS).astype(float), 0.1)
    df["set_rr"] = vent(rng.choice([14, 18, 22, 28], HOURS).astype(float))
    df["total_rr"] = vent(rng.normal(22, 6, HOURS))
    df["set_tv"] = vent(rng.choice([350, 450, 500], HOURS).astype(float))
    df["total_tv"] = vent(rng.normal(450, 80, HOURS))
    fio2 = rng.choice([30, 40, 50, 60, 100, 0.5, 4.0], HOURS, p=[0.25, 0.25, 0.2, 0.1, 0.1, 0.05, 0.05]).astype(float)
    df["set_fio2"] = np.where(on_vent | (highflow == 1), sparse(rng, fio2, 0.3), np.nan)   # 0.5 = fraction, 4 = O2 flow
    df["rr"] = sparse(rng, np.clip(rng.normal(22, 7, HOURS), 4, 50), 0.9)
    abg = rng.random(HOURS) < 0.12
    df["pH"] = np.where(abg, rng.normal(7.36, 0.08, HOURS), np.nan)
    df["pCO2"] = np.where(abg & (rng.random(HOURS) < 0.95), rng.normal(42, 10, HOURS), np.nan)
    df["pO2"] = np.where(abg, rng.normal(95, 35, HOURS).clip(35, 500), np.nan)
    df["vasopressor"] = ((hr >= start) & (hr < start + int(rng.integers(0, 30)))).astype(int)
    df["crrt"] = 0
    df["heart_rate"] = sparse(rng, rng.normal(92, 20, HOURS), 0.95)
    art = rng.random() < 0.5
    for kind, mean in [("sbp", 118), ("dbp", 60), ("mbp", 78)]:
        values = rng.normal(mean, 18, HOURS)
        df[kind] = sparse(rng, values, 0.9) if art else np.nan
        df[f"{kind}_ni"] = sparse(rng, values + rng.normal(0, 4, HOURS), 0.6)
    df["temperature"] = sparse(rng, rng.normal(37.2, 0.9, HOURS), 0.3)
    df["spo2"] = sparse(rng, np.clip(rng.normal(95, 3.5, HOURS), 70, 100), 0.9)
    df["glucose"] = sparse(rng, rng.normal(140, 45, HOURS).clip(30, 600), 0.12)
    df["sepsis3"], df["sofa_24hours"] = 0, int(rng.integers(0, 12))

    after_icu = df["icuouttime_outcome"].to_numpy() == 1                     # dataset: no measurements after ICU exit
    measured = [c for c in COLUMNS if c not in {"hr", "subject_id", "hadm_id", "stay_id", "intime", "outtime",
                "invasive", "noninvasive", "highflow", "discharge_outcome", "icuouttime_outcome", "death_outcome",
                "elixhauser_vanwalraven", "gender", "anchor_age", "anchor_year", "insurance", "language",
                "marital_status", "race", "first_careunit", "los", "height_inch", "pbw_kg", "vasopressor", "crrt",
                "sepsis3", "sofa_24hours"}]
    df.loc[after_icu, measured] = np.nan
    df.loc[after_icu, ["invasive", "noninvasive", "highflow", "vasopressor"]] = 0
    df.loc[0, ["invasive", "noninvasive", "highflow"]] = 0                  # the dataset forces hr 0 flags to 0
    df.loc[5, "spo2"], df.loc[6, "temperature"] = 9892.0, 528.9               # implausible entries, as in the data
    return df[COLUMNS]


def main(out_dir: str, n_patients: int = 120) -> None:
    rng = np.random.default_rng(12345)
    root = Path(out_dir)
    for k in range(n_patients):
        subject_id = 19000000 + k
        folder = root / str(subject_id)[:3]
        folder.mkdir(parents=True, exist_ok=True)
        one_patient(subject_id, k % 2, rng).to_csv(folder / f"{subject_id}.csv", index=False)
    print(f"Wrote {n_patients} synthetic patients to {root}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120)
