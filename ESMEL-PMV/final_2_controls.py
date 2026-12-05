"""
final_2_controls.py

Falsification controls of paper Sec 5.2, defined in DECISIONS Sec 18.8.
Each control is trained with the SAME protocol and seeds as the ladder models;
only the symbolic input (or the network width) differs.

    C1_permuted_alerts   M4, each patient's alert table taken from another patient of the same split
    C2_shuffled_states   M4, each patient's state trace taken from another patient of the same split
    C3_random_automaton  M4, states produced by a degree-matched random automaton from the same symbols
    C4_param_matched     BASE model (B1 inputs: raw + GFE) with the GRU width whose parameter count is
                         closest to M4's (computed from the tensor shapes), no symbolic input

Implementation 8: all controls receive the BASE representation (raw + B1 statistics), exactly
like M1-M4, so each control differs from M4 only in its symbolic input or width.

The functions `control_inputs` are reused by final_5_evaluate.py, so the evaluated split receives
exactly the same (fixed) transformation.

Run (one control, one seed; final_1_train_models.py calls this for all seeds)
    ESMEL_SEED=2026 ESMEL_RUN_DIR=... python final_2_controls.py C1_permuted_alerts
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

from config import MODEL_SEED, RUN_DIR, T_STAR_HOURS
from m2_states import INITIAL_STATE, N_STATES, STATES_FILE, SYMBOL_COLUMNS
from run_b0_raw_gru import load_metadata, load_model_data, report_and_save, train_b0, verify_locked_inputs
import run_b0_raw_gru as b0
import run_b1_raw_gru_gfe as b1
import run_m4_esmel_gated as m4
from run_m1_raw_gru_alerts import load_alerts
from run_m3_raw_gru_esmel_concat import load_state_trace

CONTROLS = ["C1_permuted_alerts", "C2_shuffled_states", "C3_random_automaton", "C4_param_matched"]
MIN_SWAPS = 200


def n_parameters(net) -> int:
    return sum(p.numel() for p in net.parameters())


def c4_hidden_dim(x_dim: int, static_dim: int, gate_static_dim: int, e_dim: int) -> int:
    """GRU width of C4 (BASE model, no symbolic input) whose parameter count is closest to M4's.
    Uses tensor shapes only (no data values); ties -> the smaller width."""
    target = n_parameters(m4.M4ESMEL(x_dim, e_dim, static_dim, N_STATES, b0.HIDDEN_DIM, b0.STATIC_HIDDEN_DIM,
                                     b0.DROPOUT, gate_static_dim))
    sizes = {h: n_parameters(b0.B0RawGRU(x_dim, static_dim, h, b0.STATIC_HIDDEN_DIM, b0.DROPOUT))
             for h in range(b0.HIDDEN_DIM, 4 * b0.HIDDEN_DIM)}
    return min(sizes, key=lambda h: (abs(sizes[h] - target), h))


# =============================================================================
# 1. SWAPPING WHOLE TRAJECTORIES BETWEEN PATIENTS OF THE SAME SPLIT
# =============================================================================

SPLIT_CODE = {"train": 0, "validation": 1, "test": 2}


def split_permutation(data: pd.DataFrame, seed: int) -> dict:
    """subject_id -> donor subject_id, a random permutation within each split.
    Each split has its own random stream (seed, split code), so a split's permutation does not
    depend on which other splits are loaded (e.g. test rows removed during validation dry runs)."""
    mapping = {}
    for split in sorted(data["split"].unique()):
        rng = np.random.default_rng([seed, SPLIT_CODE[split]])
        ids = np.sort(data.loc[data["split"].eq(split), "subject_id"].unique())
        mapping.update(zip(ids.tolist(), rng.permutation(ids).tolist()))
    return mapping


def swap_between_patients(table: pd.DataFrame, columns: list, mapping: dict) -> pd.DataFrame:
    """Row (patient i, hour t) receives the values of (donor(i), hour t); row order is kept."""
    donor = table[["subject_id", "hr"]].assign(subject_id=table["subject_id"].map(mapping))
    values = donor.merge(table[["subject_id", "hr"] + columns], on=["subject_id", "hr"],
                         how="left", validate="one_to_one")
    out = table.copy()
    out[columns] = values[columns].to_numpy()
    return out


# =============================================================================
# 2. DEGREE-MATCHED RANDOM AUTOMATON (C3)
# =============================================================================

def degree_matched_graph(B: np.ndarray, rng) -> np.ndarray:
    """Directed double-edge swaps a->b, c->d  =>  a->d, c->b; keeps every in- and out-degree."""
    Bp, accepted = B.copy(), 0
    for _ in range(200000):
        edges = np.argwhere(Bp == 1)
        (a, b), (c, d) = edges[rng.choice(len(edges), 2, replace=False)]
        if a == c or b == d or Bp[a, d] or Bp[c, b]:
            continue
        Bp[a, b] = Bp[c, d] = 0
        Bp[a, d] = Bp[c, b] = 1
        accepted += 1
        if accepted >= MIN_SWAPS and not np.array_equal(Bp, B):
            break
    assert accepted >= MIN_SWAPS, f"only {accepted} swaps accepted"
    assert (Bp.sum(0) == B.sum(0)).all() and (Bp.sum(1) == B.sum(1)).all() and not np.array_equal(Bp, B)
    return Bp


N_SYMBOLS = 2 * 4 * 2 ** 5


def symbol_index(states: pd.DataFrame) -> np.ndarray:
    """Hourly symbol sigma = (E, L, mof, ready_k, f_held, resp_held, recovery_window) of state
    machine v3 (m2_states.SYMBOL_COLUMNS) -> integer 0..255."""
    assert SYMBOL_COLUMNS == ["E", "L", "mof", "ready_k", "f_held", "resp_held", "recovery_window"]
    index = states["L"].fillna(-1).astype(int).to_numpy() + 1        # -1 (unknown)..2 -> 0..3
    index = states["E"].astype(bool).astype(int).to_numpy() * 4 + index
    for column in SYMBOL_COLUMNS[2:]:
        index = index * 2 + states[column].astype(bool).astype(int).to_numpy()
    return index


def random_automaton_trace(data: pd.DataFrame, seed: int):
    """Run a random transition table delta'(q_prev, sigma) restricted to B' over each patient's hours."""
    rng = np.random.default_rng(seed)
    B = load_state_trace(data, load_metadata())[1]
    Bp = degree_matched_graph(B, rng)
    table = np.array([[rng.choice(np.flatnonzero(Bp[q])) for _ in range(N_SYMBOLS)] for q in range(B.shape[0])])

    states = pd.read_csv(STATES_FILE)
    aligned = data[["subject_id", "hr"]].merge(states, on=["subject_id", "hr"], how="left", validate="one_to_one")
    aligned = aligned.set_axis(data.index).sort_values(["subject_id", "hr"])
    sym = symbol_index(aligned).reshape(-1, T_STAR_HOURS)             # [patients, 24], hours in order
    q = np.zeros_like(sym)
    dwell = np.zeros_like(sym)
    prev, run = np.full(sym.shape[0], INITIAL_STATE), np.zeros(sym.shape[0], dtype=int)
    for t in range(T_STAR_HOURS):
        q[:, t] = table[prev, sym[:, t]]
        run = np.where((q[:, t] == prev) & (t > 0), run + 1, 1)
        dwell[:, t] = run
        prev = q[:, t]
    trace = aligned[["subject_id", "hr"]].assign(state=q.ravel(), dwell=dwell.ravel()).loc[data.index]
    return trace, Bp


# =============================================================================
# 3. INPUTS PER CONTROL (training and evaluation use the same function)
# =============================================================================

def control_inputs(name: str, data: pd.DataFrame, metadata: dict, splits, seed: int):
    """Returns (arrays, extra) where extra holds what evaluation needs (layout, B for M4-type)."""
    if name == "C4_param_matched":
        return b1.prepare_inputs(data, metadata, splits), {}
    alerts, trace, B = None, None, None
    if name == "C1_permuted_alerts":
        alerts = load_alerts(data, metadata)
        cols = [c for c in alerts.columns if c.startswith(("a_", "e_"))]
        alerts = swap_between_patients(alerts, cols, split_permutation(data, seed))
    elif name == "C2_shuffled_states":
        trace = load_state_trace(data, metadata)[0]
        trace = swap_between_patients(trace, ["state", "dwell"], split_permutation(data, seed + 1000))
    elif name == "C3_random_automaton":
        trace, B = random_automaton_trace(data, seed)
    else:
        raise ValueError(f"Unknown control {name}")
    arrays, layout, B_used, _, info, _ = m4.prepare_inputs(data, metadata, splits, alerts, trace, B)
    return arrays, {"layout": layout, "B": B_used, "info": info}


# =============================================================================
# MAIN
# =============================================================================

def main(name: str) -> None:
    print(f"ESMEL - falsification control {name} (seed {MODEL_SEED})")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = load_metadata()
    data = load_model_data()
    verify_locked_inputs(data, metadata)
    arrays, extra = control_inputs(name, data, metadata, ["train", "validation", "test"], MODEL_SEED)
    results_file, predictions_file = RUN_DIR / f"{name}_results.json", RUN_DIR / f"{name}_predictions.csv"
    base = {"model_id": name, "seed": MODEL_SEED, "definition": "DECISIONS Sec 18.8"}

    if name == "C4_param_matched":
        from m1_alerts import ALERT_IDS
        from m2_states import adjacency_matrix
        e_dim = 2 * len(ALERT_IDS) + N_STATES + int(adjacency_matrix().sum()) + 1   # M4's symbolic width
        hidden = c4_hidden_dim(arrays["train"].x.shape[-1], arrays["train"].static.shape[-1],
                               b0.base_static_dim(metadata), e_dim)
        model, info = train_b0(arrays["train"], arrays["validation"], device, hidden_dim=hidden)
        base.update(hidden_dim=hidden, parameters=n_parameters(model), training=info)
        report_and_save(model, arrays, device, base, results_file, predictions_file)
        return

    B_float = torch.tensor(extra["B"], dtype=torch.float32, device=device)
    model, info = m4.train_m4(arrays["train"], arrays["validation"], extra["layout"], B_float, device)
    base.update(adjacency_B=extra["B"].tolist(), training=info)
    m4.report_and_save_m4(model, arrays, device, B_float, base, results_file, predictions_file)


if __name__ == "__main__":
    main(sys.argv[1])
