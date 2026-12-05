"""
run_b1_raw_gru_gfe.py

B1 baseline: B0's raw-GRU backbone (unchanged) + a generic temporal
feature-engineering (GFE) vector (paper Table 2 row B1; Sec 5.1).

Implementation 8: this B1 representation (raw sequence + GFE) is the BASE representation;
M1-M4 and the controls add their symbolic inputs on top of it (via add_base_gfe), while B0
stays raw-only (paper Table 2, Sec 6).

B1 is the "more-features control": same predictor variables, same GRU
backbone, same hyperparameters, seed, split and training loop as B0, plus
per-patient summary statistics over the hr 0..T_STAR_HOURS-1 window:
mean, min, max, std, slope, delta, missingness fraction, and two
computability masks (DECISIONS.md Sec 6).

Statistics are computed per patient from the cleaned `raw_<feature>`
columns (sample-local, no population statistics). Their z-score parameters
are fitted on TRAIN patients only and applied unchanged to validation/test.
The GFE vector is concatenated onto B0's static-context input.

Validation metrics are always reported; test metrics only when
config.ALLOW_TEST_EVALUATION is True.

Outputs
    outputs/b1_results.json
    outputs/b1_predictions.csv

Run
    python run_b1_raw_gru_gfe.py
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from config import RUN_DIR, T_STAR_HOURS
from run_b0_raw_gru import (
    MODEL_SEED, PatientArrays, build_patient_arrays, feature_spec, load_metadata, load_model_data,
    report_and_save, train_b0, verify_locked_inputs,
)

RESULTS_FILE = RUN_DIR / "b1_results.json"
PREDICTIONS_FILE = RUN_DIR / "b1_predictions.csv"

MODEL_ID, MODEL_NAME = "B1", "Raw-GRU + Generic Temporal FE"
STAT_NAMES = ["mean", "std", "min", "max", "slope", "delta", "missing_frac"]


# =============================================================================
# GENERIC TEMPORAL FEATURE ENGINEERING (per patient, sample-local)
# =============================================================================

def compute_window_stats(values: np.ndarray) -> Dict[str, np.ndarray]:
    """values: [n_patients, T_STAR_HOURS] raw observations (NaN = missing) for one feature."""
    n_patients, n_hours = values.shape
    observed = ~np.isnan(values)
    count = observed.sum(axis=1)
    has_any = (count >= 1).astype(np.float32)
    has_pair = (count >= 2).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN rows are expected
        mean, std = np.nanmean(values, axis=1), np.nanstd(values, axis=1)
        vmin, vmax = np.nanmin(values, axis=1), np.nanmax(values, axis=1)

    slope, delta = np.zeros(n_patients), np.zeros(n_patients)
    hours = np.arange(n_hours, dtype=np.float64)
    for i in np.flatnonzero(has_pair):
        idx = np.flatnonzero(observed[i])
        v, h = values[i, idx], hours[idx] - hours[idx].mean()
        denom = float((h ** 2).sum())
        slope[i] = float((h * (v - v.mean())).sum() / denom) if denom > 0 else 0.0
        delta[i] = v[-1] - v[0]

    return {
        "mean": np.where(has_any > 0, mean, 0.0), "min": np.where(has_any > 0, vmin, 0.0),
        "max": np.where(has_any > 0, vmax, 0.0), "std": np.where(has_pair > 0, std, 0.0),
        "slope": slope, "delta": delta, "missing_frac": 1.0 - count / n_hours,
        "has_any": has_any, "has_pair": has_pair,
    }


def raw_feature_matrix(data: pd.DataFrame, subject_ids: np.ndarray, feature: str) -> np.ndarray:
    pivot = (data[data["subject_id"].isin(subject_ids)]
             .pivot(index="subject_id", columns="hr", values=f"raw_{feature}")
             .reindex(index=subject_ids, columns=range(T_STAR_HOURS)))
    return pivot.to_numpy(dtype=np.float64)


def compute_gfe_raw(data, subject_ids, features) -> Dict[str, Dict[str, np.ndarray]]:
    return {f: compute_window_stats(raw_feature_matrix(data, subject_ids, f)) for f in features}


def fit_gfe_train_params(train_stats: Dict, features: Sequence[str]) -> Dict:
    """TRAIN-only mean/std of each statistic, over patients where it was computable."""
    params = {}
    for feature in features:
        s = train_stats[feature]
        params[feature] = {}
        for name, mask in [("mean", "has_any"), ("min", "has_any"), ("max", "has_any"),
                           ("std", "has_pair"), ("slope", "has_pair"), ("delta", "has_pair")]:
            observed = s[name][s[mask] > 0]
            sd = float(observed.std()) if observed.size else 1.0
            params[feature][name] = {"mean": float(observed.mean()) if observed.size else 0.0,
                                     "std": sd if np.isfinite(sd) and sd > 0 else 1.0}
    return params


def build_gfe_array(raw_stats: Dict, params: Dict, features: Sequence[str]) -> np.ndarray:
    """Per feature: [z(mean), z(min), z(max), has_any, z(std), z(slope), z(delta), has_pair, missing_frac]."""
    columns = []
    for feature in features:
        s, p = raw_stats[feature], params[feature]
        for name in ["mean", "min", "max"]:
            columns.append(np.where(s["has_any"] > 0, (s[name] - p[name]["mean"]) / p[name]["std"], 0.0))
        columns.append(s["has_any"])
        for name in ["std", "slope", "delta"]:
            columns.append(np.where(s["has_pair"] > 0, (s[name] - p[name]["mean"]) / p[name]["std"], 0.0))
        columns.append(s["has_pair"])
        columns.append(s["missing_frac"])
    return np.stack(columns, axis=1).astype(np.float32)


def gfe_column_names(features: Sequence[str]) -> List[str]:
    order = ["mean", "min", "max", "has_any", "std", "slope", "delta", "has_pair", "missing_frac"]
    return [f"{f}__{s}" for f in features for s in order]


# =============================================================================
# INPUTS (shared by main, M1-M4, the controls and final_5_evaluate.py)
# =============================================================================

def gfe_by_split(data: pd.DataFrame, metadata: dict, subject_ids_by_split: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """GFE vectors for the given patients of each split, in the given order.
    z-score parameters are always fitted on the TRAIN patients of `data`."""
    selected = feature_spec(metadata)[0]
    train_ids = np.sort(data.loc[data["split"].eq("train"), "subject_id"].unique())
    if train_ids.size == 0:
        raise ValueError("GFE parameters need the TRAIN rows in `data`.")
    gfe_params = fit_gfe_train_params(compute_gfe_raw(data, train_ids, selected), selected)
    out = {}
    for s, ids in subject_ids_by_split.items():
        gfe = build_gfe_array(compute_gfe_raw(data, ids, selected), gfe_params, selected)
        if not np.isfinite(gfe).all():
            raise ValueError(f"Non-finite values in {s} GFE array.")
        out[s] = gfe
    return out


def add_base_gfe(arrays: Dict[str, PatientArrays], data: pd.DataFrame, metadata: dict) -> Dict[str, PatientArrays]:
    """BASE representation (implementation 8): append the patient-level GFE vector to the
    static input of already-built tensors. Used by B1 and by M1-M4 / the controls, so every
    model above B0 receives exactly the same generic statistics."""
    gfe = gfe_by_split(data, metadata, {s: a.subject_ids for s, a in arrays.items()})
    return {s: PatientArrays(a.subject_ids, a.labels, a.x, a.m,
                             np.concatenate([a.static, gfe[s]], axis=1).astype(np.float32))
            for s, a in arrays.items()}


def prepare_inputs(data: pd.DataFrame, metadata: dict, splits) -> Dict[str, PatientArrays]:
    """B0 tensors + GFE vector on the static input. GFE z-scores are always fitted on TRAIN."""
    selected, static_numeric, careunits = feature_spec(metadata)
    arrays = {s: build_patient_arrays(data, s, selected, static_numeric, careunits) for s in splits}
    return add_base_gfe(arrays, data, metadata)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("ESMEL - B1 RAW-GRU + GENERIC TEMPORAL FE")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    selected, static_numeric = verify_locked_inputs(data, metadata)
    careunits = feature_spec(metadata)[2]
    b0_static_dim = 2 * len(static_numeric) + len(careunits)

    arrays_b1 = prepare_inputs(data, metadata, ["train", "validation", "test"])
    gfe_dim = arrays_b1["train"].static.shape[-1] - b0_static_dim
    print(f"x_dim: {arrays_b1['train'].x.shape[-1]} | static_dim: {arrays_b1['train'].static.shape[-1]} "
          f"(B0 {b0_static_dim} + GFE {gfe_dim})")

    model, train_info = train_b0(arrays_b1["train"], arrays_b1["validation"], device)  # same loop as B0

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED,
        "gfe_spec": {"statistics": STAT_NAMES, "window": f"full 0..{T_STAR_HOURS - 1}h",
                     "n_features": len(selected), "gfe_dim": int(gfe_dim),
                     "column_order": gfe_column_names(selected)},
        "hyperparameters_reused_from_b0": True,
        "training": train_info,
    }
    report_and_save(model, arrays_b1, device, results, RESULTS_FILE, PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
