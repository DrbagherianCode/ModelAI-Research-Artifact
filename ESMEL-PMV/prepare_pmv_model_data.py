"""
prepare_pmv_model_data.py

Turns the PMV labels from pmv_labels.py into a model-ready table for B0/B1.

Steps (in this exact order)
---------------------------
1. Load the landmark PMV cohort (outputs/pmv_labels.csv).
2. Create ONE locked, patient-level, label-stratified 70/15/15 split (seed 42).
3. Extract ONLY hours 0..T_STAR_HOURS-1 of each patient (paper Eq. 3).
4. Clean each patient's window with fixed, data-independent rules
   (DECISIONS.md Sec 2):
     a. GCS under intubation: gcs_verbal == 0 ("No Response-ETT") becomes a
        separate binary channel `ett`; gcs_verbal and the imputed gcs total
        (=15 by MIMIC convention) are set to missing in those hours.
     b. invasive/noninvasive/highflow at hr 0 are set to missing (the dataset
        forces them to 0 at hr 0).
     c. set_fio2 charted as a fraction (0.2-1) -> x100 (alert library v4);
        then values outside fixed physical-plausibility ranges -> missing.
5. Select temporal features using TRAIN missingness only.
6. Fit z-score / category parameters on TRAIN only; apply to all splits.
7. Add explicit missingness masks (paper Eq. 14: x_tilde = [imp(x); m]).
8. Save the model-ready table, metadata, and a split hash.

`raw_<feature>` columns hold the cleaned, unstandardized values (used by B1
and later alert construction). `x_`/`m_` columns are the model channels.

Outputs
    outputs/pmv_model_data.csv
    outputs/pmv_data_metadata.json

Run
    python prepare_pmv_model_data.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DATA_ROOT, OUTPUT_DIR, T_STAR_HOURS

PMV_LABEL_FILE = OUTPUT_DIR / "pmv_labels.csv"
MODEL_DATA_FILE = OUTPUT_DIR / "pmv_model_data.csv"
METADATA_FILE = OUTPUT_DIR / "pmv_data_metadata.json"

PREDICTION_HOURS = list(range(T_STAR_HOURS))  # hr 0..T_STAR_HOURS-1

TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
SPLIT_SEED = 42
TRAIN_MISSINGNESS_DROP_THRESHOLD = 0.98


# =============================================================================
# FEATURE POLICY
# =============================================================================

TIME_VARYING_NUMERIC_CANDIDATES = [
    # Vital signs
    "heart_rate", "sbp", "dbp", "mbp", "sbp_ni", "dbp_ni", "mbp_ni",
    "temperature", "spo2", "rr",
    # Arterial blood gas / laboratory
    "pCO2", "pH", "pO2", "so2", "calculated_bicarbonate", "glucose",
    # Ventilator settings / mechanics
    "pinsp_draeger", "pinsp_hamilton", "ppeak", "set_peep", "total_peep",
    "pcv_level", "set_rr", "total_rr", "set_tv", "total_tv", "set_fio2",
    "set_ie_ratio", "set_pc_draeger", "set_pc",
    # Neurological status (gcs and gcs_verbal are recoded, see clean_window)
    "gcs", "gcs_motor", "gcs_verbal", "gcs_eyes",
]

SOURCE_BINARY = ["invasive", "noninvasive", "highflow", "vasopressor", "crrt"]
DERIVED_BINARY = ["ett"]  # 1 if gcs_verbal == 0 ("No Response-ETT"), from raw data
TIME_VARYING_BINARY_CANDIDATES = SOURCE_BINARY + DERIVED_BINARY

# The dataset sets these three flags to 0 at hr 0 for every patient
# (authors' SQL keeps only hr > 0), so hr-0 values are unknown, not 0.
SUPPORT_FLAGS_UNKNOWN_AT_HR0 = ["invasive", "noninvasive", "highflow"]

# Fixed physical-plausibility ranges (inclusive). Values outside -> missing.
# Broad bounds chosen a priori to remove unit/entry errors only; they are NOT
# clinical alert thresholds and were NOT tuned on any data split.
PLAUSIBLE_RANGES = {
    "heart_rate": (0, 300), "sbp": (20, 300), "dbp": (5, 250), "mbp": (10, 300),
    "sbp_ni": (20, 300), "dbp_ni": (5, 250), "mbp_ni": (10, 300),
    "temperature": (25, 45), "spo2": (0, 100), "rr": (0, 100),
    "pCO2": (5, 250), "pH": (6.5, 8.0), "pO2": (10, 800), "so2": (0, 100),
    "calculated_bicarbonate": (2, 60), "glucose": (5, 2000),
    "pinsp_draeger": (0, 80), "pinsp_hamilton": (0, 80), "ppeak": (0, 100),
    "set_peep": (0, 40), "total_peep": (0, 40), "pcv_level": (0, 80),
    "set_rr": (0, 80), "total_rr": (0, 100), "set_tv": (50, 2000), "total_tv": (0, 3000),
    "set_fio2": (21, 100), "set_ie_ratio": (0.1, 10), "set_pc_draeger": (0, 80), "set_pc": (0, 80),
    "gcs": (3, 15), "gcs_motor": (1, 6), "gcs_verbal": (1, 5), "gcs_eyes": (1, 4),
}

# Static predictors (DECISIONS.md Sec 4).
STATIC_NUMERIC_MODEL = ["age_at_admission"]  # anchor_age + (year(intime) - anchor_year)
STATIC_CATEGORICAL_MODEL = ["first_careunit"]

STATIC_EXCLUDED_WITH_RATIONALE = {
    "height_inch": "No charting timestamp; missingness tracks ICU length of stay -> possible future-information proxy.",
    "pbw_kg": "Function of height_inch and sex; same timing problem as height_inch and reintroduces sex.",
    "anchor_age": "Age in the de-identification anchor year, not at admission; replaced by age_at_admission.",
}

FAIRNESS_AUDIT_FIELDS = ["gender", "race", "marital_status", "insurance"]

# Raw-only values preserved for later alert construction (never x_/m_ channels).
# pbw_kg carries the same timing caveat as height_inch (see DECISIONS.md Sec 13).
ALERT_SUPPORT_STATIC = ["pbw_kg"]

# Never read into the predictor table.
LEAKAGE_EXCLUSIONS = {
    "death_outcome": "Outcome event.",
    "icuouttime_outcome": "Outcome/event timing.",
    "discharge_outcome": "Outcome/event timing.",
    "los": "Length of stay uses future follow-up.",
    "outtime": "ICU discharge time is future information.",
    "sepsis3": "Onset marker derived with post-index culture/antibiotic/SOFA windows.",
    "sofa_24hours": "Shifted one hour and respiratory component capped by a dataset bug; excluded.",
    "elixhauser_vanwalraven": "Derived from diagnosis codes assigned retrospectively.",
    "gcs_unable": "Dataset bug: a copy of gcs_eyes, not an ETT indicator (use `ett`).",
}

ID_COLUMNS = ["hr", "subject_id", "hadm_id", "stay_id"]
STATIC_SOURCE_COLUMNS = ["anchor_age", "anchor_year", "intime", "first_careunit"]

READ_COLUMNS = list(dict.fromkeys(
    ID_COLUMNS + TIME_VARYING_NUMERIC_CANDIDATES + SOURCE_BINARY
    + STATIC_SOURCE_COLUMNS + FAIRNESS_AUDIT_FIELDS + ALERT_SUPPORT_STATIC
))

FORBIDDEN_PREDICTORS = set(LEAKAGE_EXCLUSIONS) | set(STATIC_EXCLUDED_WITH_RATIONALE) | set(FAIRNESS_AUDIT_FIELDS)


# =============================================================================
# 1. LOAD COHORT
# =============================================================================

def load_final_pmv_cohort() -> pd.DataFrame:
    if not PMV_LABEL_FILE.exists():
        raise FileNotFoundError(f"{PMV_LABEL_FILE} not found. Run pmv_labels.py first.")
    labels = pd.read_csv(PMV_LABEL_FILE, keep_default_na=False, na_values=[""])
    if labels["processing_error"].fillna("").astype(str).str.len().gt(0).any():
        raise ValueError("pmv_labels.csv contains processing errors. Resolve before proceeding.")

    cohort = labels[labels["include_in_pmv_cohort"].eq(1) & labels["pmv"].isin([0, 1])].copy()
    if cohort.empty or cohort["subject_id"].duplicated().any():
        raise ValueError("PMV cohort is empty or has duplicate subject_id values.")
    cohort["subject_id"] = cohort["subject_id"].astype(int)
    cohort["pmv"] = cohort["pmv"].astype(int)
    return cohort.sort_values("subject_id").reset_index(drop=True)


# =============================================================================
# 2. LOCKED PATIENT-LEVEL STRATIFIED SPLIT (before any preprocessing)
# =============================================================================

def allocate_counts(n: int) -> Tuple[int, int, int]:
    """Largest-remainder allocation for exact 70/15/15 counts within one class."""
    raw = np.array([TRAIN_RATIO * n, VALIDATION_RATIO * n, TEST_RATIO * n])
    counts = np.floor(raw).astype(int)
    for idx in np.argsort(-(raw - counts))[: n - int(counts.sum())]:
        counts[idx] += 1
    return tuple(int(c) for c in counts)


def create_locked_split(cohort: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SPLIT_SEED)
    parts = []
    for label in [0, 1]:
        ids = cohort.loc[cohort["pmv"].eq(label), "subject_id"].to_numpy(dtype=np.int64).copy()
        rng.shuffle(ids)
        n_train, n_val, n_test = allocate_counts(len(ids))
        names = ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test
        parts.append(pd.DataFrame({"subject_id": ids, "split": names}))

    split_df = pd.concat(parts, ignore_index=True).merge(
        cohort[["subject_id", "pmv"]], on="subject_id", how="left", validate="one_to_one")
    if split_df["subject_id"].duplicated().any() or len(split_df) != len(cohort):
        raise ValueError("Split assignment is not one-to-one with the cohort.")
    return split_df.sort_values("subject_id").reset_index(drop=True)


def compute_split_hash(split_df: pd.DataFrame) -> str:
    canonical = (split_df[["subject_id", "pmv", "split"]].sort_values("subject_id")
                 .to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return hashlib.sha256(canonical).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# 3-4. EXTRACT AND CLEAN THE hr 0..23 WINDOW (patient-local, fixed rules)
# =============================================================================

def clean_window(window: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply the fixed, data-independent cleaning rules to one patient's window."""
    w = window.copy()
    for col in TIME_VARYING_NUMERIC_CANDIDATES + SOURCE_BINARY:
        w[col] = pd.to_numeric(w[col], errors="coerce").astype(float)

    # a. GCS under intubation
    verbal = w["gcs_verbal"]
    w["ett"] = np.where(verbal.isna(), np.nan, (verbal == 0).astype(float))
    w.loc[verbal == 0, "gcs_verbal"] = np.nan
    w.loc[w["ett"] == 1, "gcs"] = np.nan

    # b. support flags are unknown at hr 0
    w.loc[w["hr"] == 0, SUPPORT_FLAGS_UNKNOWN_AT_HR0] = np.nan

    # c. physical plausibility
    removed = {}
    # FiO2 charted as a fraction (0.2-1) is converted to % before the range check
    # (alert library v4 Sec 4.1, mimic-code bg.sql). Values 1-20 are O2 flows (L/min) and
    # values > 100 are errors; both are removed by the (21, 100) range below.
    fraction = w["set_fio2"].between(0.2, 1.0, inclusive="right")
    removed["set_fio2_fraction_converted"] = int(fraction.sum())
    w.loc[fraction, "set_fio2"] = w.loc[fraction, "set_fio2"] * 100.0
    for feature, (low, high) in PLAUSIBLE_RANGES.items():
        bad = w[feature].notna() & ((w[feature] < low) | (w[feature] > high))
        removed[feature] = int(bad.sum())
        w.loc[bad, feature] = np.nan
    return w, removed


def hr0_value(window: pd.DataFrame, column: str):
    return window.loc[window["hr"].eq(0), column].iloc[0]


def prepare_one_patient(source_file: Path, subject_id: int, pmv: int, end_reason: str,
                        split: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    patient = pd.read_csv(source_file, usecols=READ_COLUMNS)
    if patient["subject_id"].nunique() != 1 or int(patient["subject_id"].iloc[0]) != subject_id:
        raise ValueError(f"subject_id mismatch in {source_file.name}")

    window = patient[patient["hr"].isin(PREDICTION_HOURS)].sort_values("hr").reset_index(drop=True)
    if window["hr"].tolist() != PREDICTION_HOURS:
        raise ValueError(f"subject_id={subject_id} lacks the exact hr 0..{PREDICTION_HOURS[-1]} grid.")

    window, removed = clean_window(window)

    out = pd.DataFrame({"subject_id": subject_id, "hr": window["hr"].astype(int),
                        "pmv": pmv, "pmv_end_reason": end_reason, "split": split})
    out["hadm_id"] = hr0_value(window, "hadm_id")
    out["stay_id"] = hr0_value(window, "stay_id")

    for feature in TIME_VARYING_NUMERIC_CANDIDATES + TIME_VARYING_BINARY_CANDIDATES:
        out[f"raw_{feature}"] = window[feature].to_numpy()

    intime = pd.Timestamp(hr0_value(window, "intime"))
    out["raw_static_age_at_admission"] = float(hr0_value(window, "anchor_age")) + (intime.year - int(hr0_value(window, "anchor_year")))
    out["raw_static_first_careunit"] = hr0_value(window, "first_careunit")

    for feature in FAIRNESS_AUDIT_FIELDS:
        value = hr0_value(window, feature)
        out[f"audit_{feature}"] = "UNK" if pd.isna(value) else str(value)
    for feature in ALERT_SUPPORT_STATIC:
        out[f"raw_static_{feature}"] = hr0_value(window, feature)
    return out, removed


def resolve_source_file(source_file: str, subject_id: int) -> Path:
    path = Path(str(source_file))
    if path.exists():
        return path
    candidates = list(DATA_ROOT.rglob(f"{subject_id}.csv"))
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Cannot resolve source CSV for subject_id={subject_id}: {candidates}")


def extract_all(cohort: pd.DataFrame, split_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    split_map = split_df.set_index("subject_id")["split"].to_dict()
    frames, errors = [], []
    removed_by_split = {s: {f: 0 for f in ["set_fio2_fraction_converted", *PLAUSIBLE_RANGES]}
                        for s in ["train", "validation", "test"]}

    for _, row in cohort.iterrows():
        sid = int(row["subject_id"])
        try:
            frame, removed = prepare_one_patient(resolve_source_file(row["source_file"], sid), sid,
                                                 int(row["pmv"]), str(row["end_reason"]), split_map[sid])
            frames.append(frame)
            for f, n in removed.items():
                removed_by_split[split_map[sid]][f] += n
        except Exception as exc:
            errors.append({"subject_id": sid, "error": str(exc)})

    if errors:
        raise RuntimeError(f"{len(errors)} patients failed extraction. Examples: {errors[:10]}")
    data = pd.concat(frames, ignore_index=True)
    if len(data) != len(cohort) * len(PREDICTION_HOURS):
        raise ValueError("Unexpected number of patient-hour rows.")
    return data, removed_by_split


# =============================================================================
# 5-7. TRAIN-ONLY FEATURE SELECTION AND PREPROCESSING
# =============================================================================

def compute_missingness(data: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    features = TIME_VARYING_NUMERIC_CANDIDATES + TIME_VARYING_BINARY_CANDIDATES
    return {s: {f: float(data.loc[data["split"].eq(s), f"raw_{f}"].isna().mean()) for f in features}
            for s in ["train", "validation", "test"]}


def select_features_from_train(missingness: Dict) -> Tuple[List[str], List[str]]:
    candidates = TIME_VARYING_NUMERIC_CANDIDATES + TIME_VARYING_BINARY_CANDIDATES
    selected = [f for f in candidates if missingness["train"][f] < TRAIN_MISSINGNESS_DROP_THRESHOLD]
    return selected, [f for f in candidates if f not in selected]


def mean_std(values: pd.Series) -> Dict[str, float]:
    std = float(values.std(ddof=0))
    return {"mean": float(values.mean()), "std": std if np.isfinite(std) and std > 0 else 1.0}


def fit_train_parameters(data: pd.DataFrame, selected: List[str]) -> Dict:
    train = data[data["split"].eq("train")]
    params: Dict = {"temporal_numeric": {}, "static_numeric": {}, "static_categorical": {}}

    for feature in [f for f in TIME_VARYING_NUMERIC_CANDIDATES if f in selected]:
        params["temporal_numeric"][feature] = mean_std(train[f"raw_{feature}"].dropna())
    for feature in [f for f in TIME_VARYING_BINARY_CANDIDATES if f in selected]:
        if not train[f"raw_{feature}"].dropna().isin([0, 1]).all():
            raise ValueError(f"Binary TRAIN feature {feature} has values outside {{0,1}}.")

    train_patients = train.drop_duplicates("subject_id")
    for feature in STATIC_NUMERIC_MODEL:
        observed = pd.to_numeric(train_patients[f"raw_static_{feature}"], errors="coerce").dropna()
        if observed.empty:
            raise ValueError(f"Static TRAIN feature {feature} has no observed values.")
        params["static_numeric"][feature] = mean_std(observed)
    for feature in STATIC_CATEGORICAL_MODEL:
        values = train_patients[f"raw_static_{feature}"].fillna("UNK").astype(str)
        params["static_categorical"][feature] = {"categories": ["UNK"] + sorted(set(values) - {"UNK"})}
    return params


def transform_all_splits(data: pd.DataFrame, selected: List[str], params: Dict) -> pd.DataFrame:
    """Numeric: x = TRAIN z-score or 0 if missing; binary: x = value or 0; m = observed."""
    out = data.copy()
    for feature in selected:
        values = pd.to_numeric(out[f"raw_{feature}"], errors="coerce")
        out[f"m_{feature}"] = values.notna().astype("int8")
        if feature in params["temporal_numeric"]:
            p = params["temporal_numeric"][feature]
            values = (values - p["mean"]) / p["std"]
        out[f"x_{feature}"] = values.fillna(0.0).astype("float32")

    for feature in STATIC_NUMERIC_MODEL:
        values = pd.to_numeric(out[f"raw_static_{feature}"], errors="coerce")
        p = params["static_numeric"][feature]
        out[f"m_static_{feature}"] = values.notna().astype("int8")
        out[f"x_static_{feature}"] = ((values - p["mean"]) / p["std"]).fillna(0.0).astype("float32")

    for feature in STATIC_CATEGORICAL_MODEL:
        categories = set(params["static_categorical"][feature]["categories"])
        values = out[f"raw_static_{feature}"].fillna("UNK").astype(str)
        out[f"x_static_{feature}"] = values.where(values.isin(categories), "UNK")
    return out


# =============================================================================
# 8. INTERNAL CONSISTENCY / LEAKAGE CHECKS
# =============================================================================

def run_internal_checks(data: pd.DataFrame, cohort: pd.DataFrame, selected: List[str]) -> None:
    if not data.groupby("subject_id")["hr"].apply(lambda h: h.tolist() == PREDICTION_HOURS).all():
        raise ValueError("A patient does not have the exact hr 0..23 grid.")
    if (data["hr"] >= T_STAR_HOURS).any():
        raise ValueError("A row references an hour at or beyond t*.")
    if data["subject_id"].nunique() != len(cohort):
        raise ValueError("Patient count changed during preparation.")
    if not data.groupby("subject_id")["split"].nunique().eq(1).all():
        raise ValueError("A patient appears in more than one split.")

    observed = data.drop_duplicates("subject_id").set_index("subject_id")["pmv"]
    if not cohort.set_index("subject_id")["pmv"].equals(observed.reindex(cohort["subject_id"])):
        raise ValueError("PMV labels changed during preparation.")

    model_columns = [f"{p}_{f}" for f in selected for p in ["x", "m"]]
    model_columns += [f"{p}_static_{f}" for f in STATIC_NUMERIC_MODEL for p in ["x", "m"]]
    if data[model_columns].isna().any().any():
        raise ValueError("Model channels contain NaNs.")

    used = set(selected) | set(STATIC_NUMERIC_MODEL) | set(STATIC_CATEGORICAL_MODEL)
    if used & FORBIDDEN_PREDICTORS:
        raise ValueError(f"Forbidden predictors selected: {sorted(used & FORBIDDEN_PREDICTORS)}")
    bad_cols = {c for c in data.columns for f in FORBIDDEN_PREDICTORS
                if c in (f"x_{f}", f"m_{f}", f"x_static_{f}", f"m_static_{f}")}
    if bad_cols:
        raise ValueError(f"Forbidden predictor channels present: {sorted(bad_cols)}")

    hr0 = data["hr"].eq(0)
    for flag in SUPPORT_FLAGS_UNKNOWN_AT_HR0:
        if flag in selected and data.loc[hr0, f"m_{flag}"].any():
            raise ValueError(f"{flag} must be masked (unknown) at hr 0.")


# =============================================================================
# METADATA AND SUMMARY
# =============================================================================

def build_metadata(cohort, split_df, split_hash, data, missingness, removed, selected, dropped, params) -> Dict:
    summary = {}
    for name in ["train", "validation", "test"]:
        part = split_df[split_df["split"].eq(name)]
        pos = int(part["pmv"].eq(1).sum())
        summary[name] = {"patients": len(part), "pmv_positive": pos, "pmv_positive_rate": pos / len(part) if len(part) else None}

    return {
        "task": f"PMV prediction from ICU hours 0..{T_STAR_HOURS - 1}",
        "prediction_window": {"start_hr": 0, "end_hr": T_STAR_HOURS - 1},
        "pmv_labels_sha256": file_sha256(PMV_LABEL_FILE),
        "cohort": {
            "included_patients": int(len(cohort)),
            "pmv_positive": int(cohort["pmv"].eq(1).sum()),
            "pmv_negative": int(cohort["pmv"].eq(0).sum()),
            "end_reason_counts": cohort["end_reason"].value_counts().to_dict(),
        },
        "split": {
            "train_ratio": TRAIN_RATIO, "validation_ratio": VALIDATION_RATIO, "test_ratio": TEST_RATIO,
            "split_seed": SPLIT_SEED, "stratified_by": "pmv", "sha256": split_hash, "summary": summary,
            "assignments": split_df[["subject_id", "pmv", "split"]].to_dict("records"),
        },
        "feature_policy": {
            "train_missingness_drop_threshold": TRAIN_MISSINGNESS_DROP_THRESHOLD,
            "time_varying_numeric_candidates": TIME_VARYING_NUMERIC_CANDIDATES,
            "time_varying_binary_candidates": TIME_VARYING_BINARY_CANDIDATES,
            "selected_temporal_features": selected,
            "dropped_by_train_missingness": dropped,
            "static_numeric_model": STATIC_NUMERIC_MODEL,
            "static_categorical_model": STATIC_CATEGORICAL_MODEL,
            "static_excluded_with_rationale": STATIC_EXCLUDED_WITH_RATIONALE,
            "fairness_audit_only": FAIRNESS_AUDIT_FIELDS,
            "alert_support_raw_only_not_predictors": {"static": ALERT_SUPPORT_STATIC},
            "leakage_exclusions": LEAKAGE_EXCLUSIONS,
            "forbidden_predictors": sorted(FORBIDDEN_PREDICTORS),
        },
        "cleaning": {
            "ett_rule": "ett = 1 if gcs_verbal == 0 ('No Response-ETT'); then gcs_verbal and gcs set missing in those hours",
            "hr0_rule": f"{SUPPORT_FLAGS_UNKNOWN_AT_HR0} set missing at hr 0",
            "fio2_rule": "set_fio2 in (0.2, 1] multiplied by 100 before the range check (alert library v4, mimic-code bg.sql)",
            "plausible_ranges": PLAUSIBLE_RANGES,
            "values_removed_by_split": removed,
        },
        "missingness_by_split": missingness,
        "preprocessing": {
            "fit_scope": "TRAIN only",
            "numeric_transform": "z-score with TRAIN mean/std; missing -> 0 plus mask",
            "binary_transform": "observed 0/1 retained; missing -> 0 plus mask",
            "categorical_transform": "TRAIN vocabulary; missing/unseen -> UNK",
            "parameters": params,
        },
        "output": {"model_data_file": str(MODEL_DATA_FILE), "patient_hour_rows": int(len(data))},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
    }


def json_safe(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    return None if pd.isna(value) else value


def main():
    print("=" * 78)
    print("ESMEL - B0/B1 MODEL-DATA PREPARATION")
    print("=" * 78)

    cohort = load_final_pmv_cohort()
    split_df = create_locked_split(cohort)                    # split BEFORE any preprocessing
    split_hash = compute_split_hash(split_df)

    data, removed = extract_all(cohort, split_df)            # hr 0..23 only + fixed cleaning
    missingness = compute_missingness(data)
    selected, dropped = select_features_from_train(missingness)   # TRAIN only
    params = fit_train_parameters(data, selected)                 # TRAIN only
    model_data = transform_all_splits(data, selected, params)     # applied unchanged to all splits
    run_internal_checks(model_data, cohort, selected)

    model_data.to_csv(MODEL_DATA_FILE, index=False)
    metadata = build_metadata(cohort, split_df, split_hash, model_data, missingness, removed, selected, dropped, params)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=json_safe)

    print(f"\nPMV cohort: {len(cohort):,} (PMV+ {cohort['pmv'].eq(1).sum():,}, PMV- {cohort['pmv'].eq(0).sum():,})")
    print(f"End reasons: {cohort['end_reason'].value_counts().to_dict()}")
    for name, s in metadata["split"]["summary"].items():
        print(f"  {name:<10} {s['patients']:>6,} patients | PMV+ {s['pmv_positive']:>5,}")
    print(f"Split SHA-256: {split_hash}")
    print(f"Selected temporal features ({len(selected)}): {selected}")
    print(f"Dropped by TRAIN missingness >= {TRAIN_MISSINGNESS_DROP_THRESHOLD:.0%}: {dropped}")
    print(f"Implausible values removed (train): { {k: v for k, v in removed['train'].items() if v} }")
    print(f"Static predictors: {STATIC_NUMERIC_MODEL + STATIC_CATEGORICAL_MODEL}")
    print(f"\nSaved:\n  {MODEL_DATA_FILE}\n  {METADATA_FILE}")


if __name__ == "__main__":
    main()
