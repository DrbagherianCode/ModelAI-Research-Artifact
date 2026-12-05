"""
run_m1_raw_gru_alerts.py

M1: BASE (B0's raw-GRU backbone + B1's generic statistics) + the 21 physiological alerts
of library v4 (paper Table 2 row M1 "Raw X + alerts A"; Sec 2.2 Eq. 4-6; Sec 4.2).
Implementation 8: the B1 statistics are part of the base of every ESMEL model.

Everything except the added alert channels and the base statistics is B0, reused unchanged:
same model class, hyperparameters, seed, split, training loop, checkpoint
selection (validation AUPRC) and test lock.

Alert injection (DECISIONS.md Sec 14): at every hour t the alert values
a_j(t) are appended to the value channels x_t and the evaluability flags
e_j(t) to the mask channels m_t, so the GRU input is [x; a; m; e].
The pairs (a, e) = (1,1) fired, (0,1) not fired, (0,0) unknown are mapped
by the GRU input weights to three different vectors, i.e. a learned
embedding in which "unknown" is separate from "not fired" (paper Sec 4.2).
Alerts are binary and fixed-rule, so nothing is fitted on any split.

Prerequisite
    python m1_alerts.py            (creates outputs/m1_alerts.csv)
Outputs
    outputs/m1_results.json
    outputs/m1_predictions.csv
Run
    python run_m1_raw_gru_alerts.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from config import RUN_DIR
from m1_alerts import ALERT_IDS, ALERT_LIBRARY_VERSION, ALERTS_FILE, SUMMARY_FILE
from run_b1_raw_gru_gfe import add_base_gfe
from run_b0_raw_gru import (
    MODEL_SEED, build_patient_arrays, feature_spec, load_metadata, load_model_data,
    report_and_save, train_b0, verify_locked_inputs,
)

RESULTS_FILE = RUN_DIR / "m1_results.json"
PREDICTIONS_FILE = RUN_DIR / "m1_predictions.csv"
MODEL_ID, MODEL_NAME = "M1", "Raw-GRU + Alerts"


def load_alerts(data: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Read the alert table and confirm it belongs to the same locked cohort, split and hour grid."""
    if not ALERTS_FILE.exists():
        raise FileNotFoundError(f"{ALERTS_FILE} not found. Run m1_alerts.py first.")
    with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
        summary = json.load(f)
    if summary["split_sha256"] != metadata["split"]["sha256"]:
        raise ValueError("Alerts were computed on a different locked split. Re-run m1_alerts.py.")
    if summary["alert_library_version"] != ALERT_LIBRARY_VERSION:
        raise ValueError("Alert table was built with a different alert-library version.")

    alerts = pd.read_csv(ALERTS_FILE)
    keys = data[["subject_id", "hr", "split"]].merge(alerts, on=["subject_id", "hr"], how="left",
                                                     suffixes=("", "_alerts"), validate="one_to_one")
    if keys[[f"a_{a}" for a in ALERT_IDS]].isna().any().any():
        raise ValueError("Some patient-hours have no alert values.")
    if not keys["split"].equals(keys["split_alerts"]):
        raise ValueError("Split assignment in the alert table differs from the model data.")
    return keys


def prepare_inputs(data: pd.DataFrame, metadata: dict, splits, alerts: pd.DataFrame = None):
    """B0 tensors + alert channels. `alerts` (optional) is an alert table already aligned
    row-by-row with `data` (used by the final evaluation for corrupted alerts); by default
    the frozen m1_alerts.csv is loaded and checked."""
    selected, static_numeric, careunits = feature_spec(metadata)
    if alerts is None:
        alerts = load_alerts(data, metadata)
    same_rows = (alerts["subject_id"].to_numpy() == data["subject_id"].to_numpy()).all() and \
                (alerts["hr"].to_numpy() == data["hr"].to_numpy()).all()
    if not same_rows:
        raise ValueError("Alert rows are not aligned with model-data rows.")
    channels = {}
    for alert_id in ALERT_IDS:
        channels[f"x_alert_{alert_id}"] = alerts[f"a_{alert_id}"].to_numpy(dtype=np.float32)
        channels[f"m_alert_{alert_id}"] = alerts[f"e_{alert_id}"].to_numpy(dtype=np.float32)
    data = pd.concat([data, pd.DataFrame(channels, index=data.index)], axis=1)
    features = selected + [f"alert_{a}" for a in ALERT_IDS]
    arrays = {s: build_patient_arrays(data, s, features, static_numeric, careunits) for s in splits}
    return add_base_gfe(arrays, data, metadata)                  # BASE statistics on the static input


def main() -> None:
    print("=" * 78)
    print("ESMEL - M1 RAW-GRU + ALERTS")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    selected, static_numeric = verify_locked_inputs(data, metadata)

    # Each alert = one extra value channel (x_) and one extra mask channel (m_)
    arrays = prepare_inputs(data, metadata, ["train", "validation", "test"])
    print(f"Patients -- " + ", ".join(f"{s}: {len(a.subject_ids)}" for s, a in arrays.items()))
    print(f"x_dim: {arrays['train'].x.shape[-1]} (B0 {len(selected)} + {len(ALERT_IDS)} alerts) | "
          f"GRU input per hour: {2 * arrays['train'].x.shape[-1]} | static_dim: {arrays['train'].static.shape[-1]} (static + GFE)")

    model, train_info = train_b0(arrays["train"], arrays["validation"], device)   # B0 loop, unchanged

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED,
        "alert_library_version": ALERT_LIBRARY_VERSION, "alerts": ALERT_IDS,
        "alert_injection": "values appended to x, evaluability flags appended to m (per hour)",
        "base": "raw sequence + B1 generic statistics (GFE) on the static input",
        "hyperparameters_reused_from_b0": True,
        "training": train_info,
    }
    report_and_save(model, arrays, device, results, RESULTS_FILE, PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
