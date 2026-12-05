"""
run_m3_raw_gru_esmel_concat.py

M3: BASE (B0's raw-GRU backbone + B1's generic statistics) + the full ESMEL representation,
plain concatenation (paper Table 2 row M3 "A, Q, tau, ell concat."; Eq. 10-12, Eq. 17 without gating).

Per patient-hour t the GRU input is [x; a; q; tau; ell ; m; e; 1; 1; 1]:
    x, m   raw features + masks                (B0 inputs)
    a, e   21 alerts + evaluability            (M1 alert library v4)
    q      one-hot state, 9                    (M2 state machine v3)
    tau    one-hot transition (q_{t-1}, q_t) over the transitions allowed by
           the adjacency B; q_{-1} = QU, the initial state (Eq. 9, 10)
    ell    dwell = current run length (DECISIONS Sec 15), scaled ell / 24
The B1 generic statistics (GFE) are appended to the static input (implementation 8 BASE).
q, tau and ell are always defined (masks = 1); missing evidence is the state
q_unknown itself. Nothing here is fitted on data.

Everything else is B0 unchanged: cohort, split, B0RawGRU, hyperparameters,
seed, train_b0 (validation-AUPRC checkpoint), report_and_save (test lock).

The helper `symbolic_channels` is also used by M4, so M3 and M4 receive exactly
the same symbolic information.

Prerequisites
    python m1_alerts.py
    python m2_states.py
Outputs
    outputs/m3_results.json
    outputs/m3_predictions.csv
Run
    python run_m3_raw_gru_esmel_concat.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from config import RUN_DIR, T_STAR_HOURS
from m1_alerts import ALERT_IDS, ALERT_LIBRARY_VERSION
from m2_states import (INITIAL_STATE, STATE_MACHINE_VERSION, STATE_NAMES, STATES_FILE,
                       SUMMARY_FILE as STATES_SUMMARY_FILE, adjacency_matrix)
from run_b0_raw_gru import (
    MODEL_SEED, build_patient_arrays, feature_spec, load_metadata, load_model_data,
    report_and_save, train_b0, verify_locked_inputs,
)
from run_b1_raw_gru_gfe import add_base_gfe
from run_m1_raw_gru_alerts import load_alerts

RESULTS_FILE = RUN_DIR / "m3_results.json"
PREDICTIONS_FILE = RUN_DIR / "m3_predictions.csv"
MODEL_ID, MODEL_NAME = "M3", "Raw-GRU + Alerts + States + Transitions + Dwell (concat)"


# =============================================================================
# 1. FROZEN STATE TRACE (q_t, dwell) ALIGNED TO THE MODEL-DATA ROWS
# =============================================================================

def load_state_trace(data: pd.DataFrame, metadata: dict):
    """Read m2_states.csv (same split hash, same state-machine version) and align it
    row-by-row with the model data. Returns (trace, B)."""
    with open(STATES_SUMMARY_FILE, "r", encoding="utf-8") as f:
        summary = json.load(f)
    if summary["split_sha256"] != metadata["split"]["sha256"]:
        raise ValueError("States were computed on a different locked split. Re-run m2_states.py.")
    if summary["state_machine_version"] != STATE_MACHINE_VERSION:
        raise ValueError("State table was built with a different state-machine version.")
    B = np.asarray(summary["adjacency_B"], dtype=int)
    if not np.array_equal(B, adjacency_matrix()):
        raise ValueError("Stored adjacency B differs from the frozen state machine.")

    states = pd.read_csv(STATES_FILE)
    trace = data[["subject_id", "hr", "split"]].merge(
        states[["subject_id", "hr", "split", "state", "dwell"]], on=["subject_id", "hr"],
        how="left", suffixes=("", "_states"), validate="one_to_one")
    if trace[["state", "dwell"]].isna().any().any() or not trace["split"].equals(trace["split_states"]):
        raise ValueError("State table does not match the model-data patient-hour grid or split.")
    trace.index = data.index
    return trace[["subject_id", "hr", "state", "dwell"]].astype({"state": int, "dwell": int}), B


# =============================================================================
# 2. TRANSITION IDENTITY AND DWELL FROM THE STATE SEQUENCE (hours <= t only)
# =============================================================================

def previous_state_and_run_length(trace: pd.DataFrame):
    """Per patient, in hour order: q_{t-1} (the initial state QU before the first hour, Eq. 9) and the
    length of the current uninterrupted run in q_t (Sec 15 dwell definition)."""
    t = trace.sort_values(["subject_id", "hr"])
    shifted = t.groupby("subject_id")["state"].shift(1)
    previous = shifted.fillna(INITIAL_STATE).astype(int)
    new_run = t["state"].ne(shifted)                           # True at hr 0 and at each change
    run_id = new_run.astype(int).groupby(t["subject_id"]).cumsum()
    run_length = t.groupby([t["subject_id"], run_id]).cumcount() + 1
    return previous.reindex(trace.index), run_length.reindex(trace.index)


def allowed_transitions(B: np.ndarray):
    """The tau vocabulary: every (u, v) with B[u, v] = 1, in row-major order."""
    return [(u, v) for u in range(B.shape[0]) for v in range(B.shape[1]) if B[u, v] == 1]


def check_tau_dwell_causality(trace: pd.DataFrame, n_patients: int = 300, seed: int = 0) -> None:
    """Replace states after hour `cut` with random states; tau/dwell at hours <= cut must not change."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(trace["subject_id"].unique(), size=min(n_patients, trace["subject_id"].nunique()),
                     replace=False)
    sample = trace[trace["subject_id"].isin(ids)]
    ref_prev, ref_len = previous_state_and_run_length(sample)
    for cut in [0, 3, 11, 19]:
        perturbed = sample.copy()
        later = perturbed["hr"] > cut
        perturbed.loc[later, "state"] = rng.integers(0, len(STATE_NAMES), int(later.sum()))
        prev, length = previous_state_and_run_length(perturbed)
        early = sample["hr"] <= cut
        if not (prev[early].equals(ref_prev[early]) and length[early].equals(ref_len[early])):
            raise AssertionError(f"Causality violated: tau/dwell at hr <= {cut} depend on later hours.")
    print("Causality check passed: tau and dwell at hour t never change when states after t change.")


# =============================================================================
# 3. SYMBOLIC CHANNELS (shared by M3 and M4)
# =============================================================================

def symbolic_channels(data: pd.DataFrame, metadata: dict, alerts: pd.DataFrame = None,
                      trace: pd.DataFrame = None, B: np.ndarray = None):
    """Returns (channels, names, info, trace).
    channels: DataFrame of x_<name>/m_<name> columns in the SAME row order as `data`.
    names:    {"alert": [...], "state": [...], "tau": [...], "dwell": [...]} feature names.
    By default the frozen m1_alerts.csv / m2_states.csv / adjacency B are used. The final
    evaluation and the falsification controls (DECISIONS Sec 18) pass their own `alerts`,
    `trace` (subject_id, hr, state, dwell; aligned with `data`) and, for the random
    automaton, `B`.
    """
    # Alerts (frozen M1): value -> x, evaluability -> m
    if alerts is None:
        alerts = load_alerts(data, metadata)
    if not ((alerts["subject_id"].to_numpy() == data["subject_id"].to_numpy()).all()
            and (alerts["hr"].to_numpy() == data["hr"].to_numpy()).all()):
        raise ValueError("Alert rows are not aligned with model-data rows.")

    # States (frozen M2), transitions and dwell derived from them
    frozen_trace, frozen_B = load_state_trace(data, metadata)
    trace = frozen_trace if trace is None else trace.set_axis(data.index)[["subject_id", "hr", "state", "dwell"]]
    B = frozen_B if B is None else np.asarray(B, dtype=int)
    if not ((trace["subject_id"].to_numpy() == data["subject_id"].to_numpy()).all()
            and (trace["hr"].to_numpy() == data["hr"].to_numpy()).all()):
        raise ValueError("State rows are not aligned with model-data rows.")
    previous, run_length = previous_state_and_run_length(trace)
    if not run_length.equals(trace["dwell"]):
        raise ValueError("Stored dwell differs from the current-run length of the frozen state sequence.")
    transitions = allowed_transitions(B)
    tau_index = -np.ones(B.shape, dtype=int)
    for k, (u, v) in enumerate(transitions):
        tau_index[u, v] = k
    tau = tau_index[previous.to_numpy(), trace["state"].to_numpy()]
    if (tau < 0).any():
        raise ValueError("A (q_{t-1}, q_t) pair outside the frozen adjacency B was found.")

    names = {"alert": [f"alert_{a}" for a in ALERT_IDS],
             "state": [f"state_{s}" for s in STATE_NAMES],
             "tau": [f"tau_{STATE_NAMES[u]}__{STATE_NAMES[v]}" for u, v in transitions],
             "dwell": ["dwell"]}
    ones = np.ones(len(data), dtype=np.float32)
    ch = {}
    for alert_id, name in zip(ALERT_IDS, names["alert"]):
        ch[f"x_{name}"] = alerts[f"a_{alert_id}"].to_numpy(dtype=np.float32)
        ch[f"m_{name}"] = alerts[f"e_{alert_id}"].to_numpy(dtype=np.float32)
    state = trace["state"].to_numpy()
    for k, name in enumerate(names["state"]):
        ch[f"x_{name}"], ch[f"m_{name}"] = (state == k).astype(np.float32), ones
    for k, name in enumerate(names["tau"]):
        ch[f"x_{name}"], ch[f"m_{name}"] = (tau == k).astype(np.float32), ones
    ch["x_dwell"] = (trace["dwell"].to_numpy() / T_STAR_HOURS).astype(np.float32)
    ch["m_dwell"] = ones

    info = {"alert_library_version": ALERT_LIBRARY_VERSION, "state_machine_version": STATE_MACHINE_VERSION,
            "n_alerts": len(names["alert"]), "n_states": len(names["state"]),
            "n_transitions": len(transitions), "adjacency_B": B.tolist(),
            "tau_at_first_hour": "(QU virtual, q_hr0), q_{-1} = QU, the initial state (Eq. 9)",
            "dwell_encoding": f"current run length / {T_STAR_HOURS}"}
    return pd.DataFrame(ch, index=data.index), names, info, trace


def check_tensor_alignment(arrays, trace: pd.DataFrame, features: list, n_check: int = 200) -> None:
    """For sampled patients, the state and dwell channels inside the tensor must equal
    the frozen m2_states.csv values of that patient, hour by hour."""
    rng = np.random.default_rng(1)
    state_cols = [features.index(f"state_{s}") for s in STATE_NAMES]
    dwell_col = features.index("dwell")
    lookup = trace.set_index(["subject_id", "hr"]).sort_index()
    for i in rng.choice(len(arrays.subject_ids), size=min(n_check, len(arrays.subject_ids)), replace=False):
        rows = lookup.loc[int(arrays.subject_ids[i])]
        if not (np.array_equal(arrays.x[i][:, state_cols].argmax(1), rows["state"].to_numpy())
                and np.allclose(arrays.x[i][:, dwell_col] * T_STAR_HOURS, rows["dwell"].to_numpy())):
            raise AssertionError(f"Tensor misaligned for subject_id={arrays.subject_ids[i]}.")


# =============================================================================
# MAIN
# =============================================================================

def prepare_inputs(data: pd.DataFrame, metadata: dict, splits, alerts=None, trace=None, B=None):
    """B0 tensors + A, Q, tau, ell channels for the requested splits. Returns (arrays, names, info, trace)."""
    selected, static_numeric, careunits = feature_spec(metadata)
    channels, names, info, trace = symbolic_channels(data, metadata, alerts, trace, B)
    data = pd.concat([data, channels], axis=1)
    features = selected + names["alert"] + names["state"] + names["tau"] + names["dwell"]
    arrays = {s: build_patient_arrays(data, s, features, static_numeric, careunits) for s in splits}
    for s in splits:
        check_tensor_alignment(arrays[s], trace, features)
    return add_base_gfe(arrays, data, metadata), names, info, trace    # BASE statistics on the static input


def main() -> None:
    print("=" * 78)
    print("ESMEL - M3 RAW-GRU + ALERTS + STATES + TRANSITIONS + DWELL (concat)")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    selected, static_numeric = verify_locked_inputs(data, metadata)

    arrays, names, info, trace = prepare_inputs(data, metadata, ["train", "validation", "test"])
    check_tau_dwell_causality(trace)
    print("Alignment check passed: state/dwell channels match the state table per patient and hour.")
    widths = {k: len(v) for k, v in names.items()}
    print(f"Patients -- " + ", ".join(f"{s}: {len(a.subject_ids)}" for s, a in arrays.items()))
    print(f"x_dim: {arrays['train'].x.shape[-1]} = raw {len(selected)} + {widths} | "
          f"GRU input per hour: {2 * arrays['train'].x.shape[-1]}")

    model, train_info = train_b0(arrays["train"], arrays["validation"], device)   # B0 loop, unchanged

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED,
        "symbolic": info, "channel_widths": {"raw": len(selected), **widths},
        "injection": "all channels appended to x/m per hour; B0RawGRU unchanged; no gating, no auxiliary loss",
        "base": "raw sequence + B1 generic statistics (GFE) on the static input",
        "hyperparameters_reused_from_b0": True,
        "training": train_info,
    }
    report_and_save(model, arrays, device, results, RESULTS_FILE, PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
