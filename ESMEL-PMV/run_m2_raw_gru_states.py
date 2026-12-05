"""
run_m2_raw_gru_states.py

M2: BASE (B0's raw-GRU backbone + B1's generic statistics) + the hourly expert state q_t
of state machine v3 (paper Table 2 row M2 "Raw X + states Q"; Sec 2.3; Eq. 17).
Implementation 8: the B1 statistics are part of the base of every ESMEL model.

Everything except the added state channels and the base statistics is B0, reused unchanged: same
model class, hyperparameters, seed, split, training loop, checkpoint
selection (validation AUPRC) and test lock. Alerts are NOT model inputs in
M2; they are only used inside the state machine (m2_states.py).

State injection: at every hour t, one-hot(q_t) over the 9 states is appended
to the value channels x_t, with a constant mask of 1 (a state is always
defined; missing evidence is itself the state q_unknown). The GRU input
weights acting on the one-hot vector form a learned state embedding E_Q.

Prerequisites
    python m1_alerts.py
    python m2_states.py
Outputs
    outputs/m2_results.json
    outputs/m2_predictions.csv
Run
    python run_m2_raw_gru_states.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from config import RUN_DIR
from m2_states import STATE_MACHINE_VERSION, STATE_NAMES, STATES_FILE, SUMMARY_FILE
from run_b1_raw_gru_gfe import add_base_gfe
from run_b0_raw_gru import (
    MODEL_SEED, build_patient_arrays, feature_spec, load_metadata, load_model_data,
    report_and_save, train_b0, verify_locked_inputs,
)

RESULTS_FILE = RUN_DIR / "m2_results.json"
PREDICTIONS_FILE = RUN_DIR / "m2_predictions.csv"
MODEL_ID, MODEL_NAME = "M2", "Raw-GRU + States"


def load_states(data: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Read the state table and align it row-by-row with the model data (same patient, same hour)."""
    if not STATES_FILE.exists():
        raise FileNotFoundError(f"{STATES_FILE} not found. Run m2_states.py first.")
    with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
        summary = json.load(f)
    if summary["split_sha256"] != metadata["split"]["sha256"]:
        raise ValueError("States were computed on a different locked split. Re-run m2_states.py.")
    if summary["state_machine_version"] != STATE_MACHINE_VERSION:
        raise ValueError("State table was built with a different state-machine version.")

    states = pd.read_csv(STATES_FILE)
    aligned = data[["subject_id", "hr", "split"]].merge(
        states[["subject_id", "hr", "split", "state"]], on=["subject_id", "hr"],
        how="left", suffixes=("", "_states"), validate="one_to_one")
    if aligned["state"].isna().any() or not aligned["split"].equals(aligned["split_states"]):
        raise ValueError("State table does not match the model-data patient-hour grid or split.")
    return aligned


def prepare_inputs(data: pd.DataFrame, metadata: dict, splits, states: pd.DataFrame = None):
    """B0 tensors + one-hot state channels (constant mask 1). `states` (optional) is a
    state table aligned row-by-row with `data` (used by the final evaluation when states are
    recomputed from corrupted alerts); by default the frozen m2_states.csv is loaded and checked."""
    selected, static_numeric, careunits = feature_spec(metadata)
    if states is None:
        states = load_states(data, metadata)
    if not ((states["subject_id"].to_numpy() == data["subject_id"].to_numpy()).all()
            and (states["hr"].to_numpy() == data["hr"].to_numpy()).all()):
        raise ValueError("State rows are not aligned with model-data rows.")
    state_ids = states["state"].astype(int).to_numpy()
    channels = {}
    for k, name in enumerate(STATE_NAMES):
        channels[f"x_state_{name}"] = (state_ids == k).astype(np.float32)
        channels[f"m_state_{name}"] = np.ones(len(state_ids), dtype=np.float32)
    data = pd.concat([data, pd.DataFrame(channels, index=data.index)], axis=1)
    features = selected + [f"state_{name}" for name in STATE_NAMES]
    arrays = {s: build_patient_arrays(data, s, features, static_numeric, careunits) for s in splits}
    return add_base_gfe(arrays, data, metadata)                  # BASE statistics on the static input


def main() -> None:
    print("=" * 78)
    print("ESMEL - M2 RAW-GRU + STATES")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    selected, static_numeric = verify_locked_inputs(data, metadata)

    # One-hot state per hour as extra value channels; mask channels are constant 1.
    arrays = prepare_inputs(data, metadata, ["train", "validation", "test"])
    print(f"Patients -- " + ", ".join(f"{s}: {len(a.subject_ids)}" for s, a in arrays.items()))
    print(f"x_dim: {arrays['train'].x.shape[-1]} (B0 {len(selected)} + {len(STATE_NAMES)} states) | "
          f"GRU input per hour: {2 * arrays['train'].x.shape[-1]}")

    model, train_info = train_b0(arrays["train"], arrays["validation"], device)   # B0 loop, unchanged

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED,
        "state_machine_version": STATE_MACHINE_VERSION, "states": STATE_NAMES,
        "state_injection": "one-hot q_t appended to x per hour, constant mask 1; alerts not model inputs",
        "base": "raw sequence + B1 generic statistics (GFE) on the static input",
        "hyperparameters_reused_from_b0": True,
        "training": train_info,
    }
    report_and_save(model, arrays, device, results, RESULTS_FILE, PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
