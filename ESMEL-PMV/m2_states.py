"""
m2_states.py

ESMEL respiratory state machine v3 (paper Sec 2.3, Eq. 7-11, Fig. 2, Table 5; patent HSM
section and Claims 2/7; state-machine design of 2026-09-29, built on alert library v4).
Replaces state machine v2. Computes one expert state per patient per hour over the SAME
ordered sequence used by B0/M1.

States (hierarchical: respiratory-support level on top, clinical sub-state below)
    Q0 stable, no support              Q1 respiratory compromise, no support
    Q2 post-liberation recovery        Q3 NIV/HFNC, compensated
    Q4 NIV/HFNC, failing               Q5 invasive ventilation, not ready
    Q6 invasive, weaning candidate     Q7 multi-organ dysfunction (any support level)
    QU unknown / insufficient or contradictory evidence

Per patient (chronological, hr 0..23):
    1. hourly evidence (memoryless): support level L, ETT contradiction, core evaluability and
       the grouped alert conditions RESP, F, HD1, NE1, vasopressor and the readiness screen,
       from the hour-t alerts (m1_alerts.csv), treatment status u(t) and missingness m(t).
    2. symbol sigma_t: adds the bounded temporal logic of the patent (Claim 7): hysteresis
       counters (enter after K consecutive active hours, leave after K consecutive inactive
       hours; Unknown hours hold the counter), readiness run length and time since the last
       support hour. Only hours <= t are used.
    3. delta: q_t = delta(q_{t-1}, sigma_t), q_{-1} = QU (initial state), first rule wins:
         1. not E                         -> QU
         2. >= 2 organ domains dysfunctional -> Q7
         3. L = 2: Q6 if readiness held K h and q_{t-1} in {Q5, Q6}, else Q5
         4. L = 1: Q4 if failure held, else Q3
         5. L = 0: Q1 if compromise held; Q2 if 1 <= hours since support <= 48; else Q0
    4. ell_t: length of the current uninterrupted run in q_t (Eq. 11, run length).

No single alert at a single hour can move a patient into a clinical state: every alert-driven
entry needs persistence (K hours), two organ domains, or the treatment context.
CRRT is not used (its flag spans first..last charting of the stay, i.e. future information).
Nothing is fitted on data. Built-in checks: causality (perturbing hours > t never changes
states <= t) and the adjacency matrix B (every produced transition is allowed; simulation
over random symbol sequences reaches every allowed transition and nothing else).

Input   outputs/pmv_model_data.csv, outputs/m1_alerts.csv (+ summary)
Output  outputs/m2_states.csv          subject_id, hr, split, state, dwell, symbol components
        outputs/m2_states_summary.json adjacency B, TRAIN-only occupancy / transitions
Run     python m2_states.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import OUTPUT_DIR, T_STAR_HOURS
from m1_alerts import WINDOW_SLOW, compute_alerts, current
from run_b0_raw_gru import load_metadata, load_model_data, verify_locked_inputs
from run_m1_raw_gru_alerts import load_alerts

STATES_FILE = OUTPUT_DIR / "m2_states.csv"
SUMMARY_FILE = OUTPUT_DIR / "m2_states_summary.json"

STATE_MACHINE_VERSION = "v3"
STATE_NAMES = ["q0_stable", "q1_compromise", "q2_recovery", "q3_noninvasive",
               "q4_noninvasive_failing", "q5_invasive", "q6_weaning_candidate",
               "q7_multiorgan", "q_unknown"]
Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7, QU = range(9)
N_STATES = len(STATE_NAMES)
INITIAL_STATE = QU            # q_{-1}: nothing is known before ICU admission

# Design parameters (state-machine design 2026-09-29; decisions D3, D7)
PERSISTENCE_HOURS = 2         # K: hysteresis for alert-driven entry and exit (no clinical source)
RECOVERY_WINDOW_HOURS = 48    # Boles 2007: weaning success = 48 h without ventilatory support
READY_FIO2_MAX = 0.40         # Boles 2007 readiness screen
READY_PEEP_MAX = 8            # Boles 2007 readiness screen

# Symbol columns saved in m2_states.csv; sigma_t for the random-automaton control C3
SYMBOL_COLUMNS = ["E", "L", "mof", "ready_k", "f_held", "resp_held", "recovery_window"]

# Adjacency B of the design (rows = from, columns = to; order Q0..Q7, QU).
# 60 allowed / 21 forbidden. check_adjacency() verifies it against delta.
B_DESIGN = np.array([
    # Q0 Q1 Q2 Q3 Q4 Q5 Q6 Q7 QU
    [1, 1, 0, 1, 0, 1, 0, 1, 1],   # Q0
    [1, 1, 1, 1, 0, 1, 0, 1, 1],   # Q1
    [1, 1, 1, 1, 0, 1, 0, 1, 1],   # Q2
    [0, 0, 1, 1, 1, 1, 0, 1, 1],   # Q3
    [0, 0, 1, 1, 1, 1, 0, 1, 1],   # Q4
    [0, 0, 1, 1, 0, 1, 1, 1, 1],   # Q5
    [0, 0, 1, 1, 0, 1, 1, 1, 1],   # Q6
    [1, 1, 1, 1, 1, 1, 0, 1, 1],   # Q7
    [1, 1, 1, 1, 1, 1, 0, 1, 1],   # QU
], dtype=int)


# =============================================================================
# 1. HOURLY EVIDENCE (memoryless): alerts + treatment status u(t) + missingness m(t)
# =============================================================================

def hourly_evidence(p: pd.DataFrame) -> pd.DataFrame:
    """p = ONE patient's rows sorted by hr with raw_* and a_*/e_* (alert v4) columns."""
    a = lambda k: p[f"a_{k}"].to_numpy() == 1
    e = lambda k: p[f"e_{k}"].to_numpy() == 1

    # u(t): support level L (2 INV, 1 NIV or HFNC, 0 none; NaN = unknown, e.g. hr 0)
    inv, niv, hf = (p[f"raw_{c}"].to_numpy(dtype=float) for c in ["invasive", "noninvasive", "highflow"])
    level = np.select([inv == 1, (niv == 1) | (hf == 1)], [2, 1], 0).astype(float)
    level[np.isnan(inv) | np.isnan(niv) | np.isnan(hf)] = np.nan
    vasopressor = p["raw_vasopressor"].fillna(0).to_numpy() == 1
    fio2 = current(p["raw_set_fio2"].to_numpy(dtype=float)[None, :], WINDOW_SLOW)[0] / 100.0
    peep = current(p["raw_set_peep"].to_numpy(dtype=float)[None, :], WINDOW_SLOW)[0]

    # ETT code in the CURRENT hour while the flags say no invasive ventilation -> contradiction
    contradiction = (p["raw_ett"].to_numpy() == 1) & (level <= 1)
    core = (e("OX1") | e("RR1")) & (e("HD1") | e("HD3"))

    resp_active = a("OX1") | a("OX3") | a("AB1") | a("RR1") | a("RR3")
    f_active = a("OX1") | a("AB1") | a("OX4") | a("RR2")
    ready_now = ((level == 2) & (fio2 <= READY_FIO2_MAX) & (peep <= READY_PEEP_MAX) & ~vasopressor
                 & e("OX1") & ~a("OX1")
                 & ~(a("AB1") | a("AB3") | a("RR2") | a("HD1") | a("HD3") | a("HD4") | a("TP1") | a("NE2")))
    return pd.DataFrame({
        "L": level, "contradiction": contradiction, "core_evaluable": core, "vasopressor": vasopressor,
        "resp_active": resp_active, "resp_inactive": ~resp_active & (e("OX1") | e("RR1")),
        "f_active": f_active, "f_inactive": ~f_active & (e("OX1") | e("RR2")),
        "hd1_active": a("HD1"), "hd1_inactive": e("HD1") & ~a("HD1"),
        "ne1_active": a("NE1"), "ne1_inactive": e("NE1") & ~a("NE1"),
        "ready_now": ready_now,
    })


# =============================================================================
# 2. SYMBOL sigma_t: bounded temporal logic over hours <= t
# =============================================================================

def hysteresis(active, inactive, reset=None, k: int = PERSISTENCE_HOURS) -> np.ndarray:
    """held[t]: becomes True after k consecutive active hours, False after k consecutive
    inactive hours; hours that are neither (Unknown) keep the counters; `reset` clears them."""
    held, on, off, out = False, 0, 0, []
    for t in range(len(active)):
        if reset is not None and reset[t]:
            held, on, off = False, 0, 0
        elif active[t]:
            on, off = on + 1, 0
        elif inactive[t]:
            on, off = 0, off + 1
        held = (off < k) if held else (on >= k)
        out.append(held)
    return np.array(out, dtype=bool)


def symbols_from_evidence(ev: pd.DataFrame) -> pd.DataFrame:
    L = ev["L"].to_numpy()
    L0, L1, L2, supported = (L == 0), (L == 1), (L == 2), (L >= 1)       # NaN compares False
    resp_held = hysteresis(ev["resp_active"].to_numpy() & L0, ev["resp_inactive"].to_numpy() & L0, reset=supported)
    f_held = hysteresis(ev["f_active"].to_numpy() & L1, ev["f_inactive"].to_numpy() & L1, reset=L0 | L2)
    hd1_held = hysteresis(ev["hd1_active"].to_numpy(), ev["hd1_inactive"].to_numpy())
    ne1_held = hysteresis(ev["ne1_active"].to_numpy(), ev["ne1_inactive"].to_numpy())

    resp_dys = supported | (L0 & resp_held)
    cv_dys = ev["vasopressor"].to_numpy() | hd1_held
    cns_dys = ne1_held
    mof = (resp_dys.astype(int) + cv_dys.astype(int) + cns_dys.astype(int)) >= 2

    ready_run, run = [], 0
    for r in ev["ready_now"].to_numpy():
        run = run + 1 if r else 0
        ready_run.append(run)
    ready_k = np.array(ready_run) >= PERSISTENCE_HOURS

    hours = np.arange(len(L), dtype=float)
    last_support = pd.Series(np.where(supported, hours, np.nan)).ffill().to_numpy()
    since = hours - last_support                                            # NaN if never supported
    recovery_window = L0 & (since >= 1) & (since <= RECOVERY_WINDOW_HOURS)

    E = ~np.isnan(L) & ~ev["contradiction"].to_numpy() & ev["core_evaluable"].to_numpy()
    return pd.DataFrame({"E": E, "L": L, "mof": mof, "ready_k": ready_k, "f_held": f_held,
                         "resp_held": resp_held, "recovery_window": recovery_window,
                         "resp_dys": resp_dys, "cv_dys": cv_dys, "cns_dys": cns_dys,
                         "ready_now": ev["ready_now"].to_numpy(), "contradiction": ev["contradiction"].to_numpy()})


def patient_symbols(p: pd.DataFrame) -> pd.DataFrame:
    return symbols_from_evidence(hourly_evidence(p))


# =============================================================================
# 3. delta: TRANSITION RULES (first matching rule wins)
# =============================================================================

def next_state(q_prev: int, E: bool, L: float, mof: bool, ready_k: bool, f_held: bool,
               resp_held: bool, recovery_window: bool) -> int:
    if not E:                                   # 1. insufficient or contradictory evidence
        return QU
    if mof:                                     # 2. >= 2 organ domains
        return Q7
    if L == 2:                                  # 3. invasive ventilation
        return Q6 if (ready_k and q_prev in (Q5, Q6)) else Q5
    if L == 1:                                  # 4. NIV / HFNC
        return Q4 if f_held else Q3
    if resp_held:                               # 5. no support
        return Q1
    return Q2 if recovery_window else Q0


def run_state_machine(symbols: pd.DataFrame):
    """Walk the patient's hours in order; returns states and dwell (current-run length)."""
    q_prev = INITIAL_STATE
    states, dwells, dwell = [], [], 0
    for row in symbols[SYMBOL_COLUMNS].itertuples(index=False):
        q = next_state(q_prev, bool(row.E), row.L, bool(row.mof), bool(row.ready_k), bool(row.f_held),
                       bool(row.resp_held), bool(row.recovery_window))
        dwell = dwell + 1 if (q == q_prev and states) else 1
        states.append(q)
        dwells.append(dwell)
        q_prev = q
    return states, dwells


def compute_states(data: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    """Per patient: sort chronologically, build symbols, run delta hour by hour."""
    alert_cols = [c for c in alerts.columns if c.startswith(("a_", "e_"))]
    merged = data.merge(alerts[["subject_id", "hr"] + alert_cols], on=["subject_id", "hr"],
                        how="left", validate="one_to_one")
    frames = []
    for subject_id, p in merged.groupby("subject_id", sort=True):
        p = p.sort_values("hr").reset_index(drop=True)
        if p["hr"].tolist() != list(range(T_STAR_HOURS)):
            raise ValueError(f"subject_id={subject_id} lacks the ordered hr 0..{T_STAR_HOURS - 1} sequence.")
        symbols = patient_symbols(p)
        states, dwells = run_state_machine(symbols)
        frames.append(symbols.assign(subject_id=subject_id, hr=p["hr"], state=states, dwell=dwells))
    result = pd.concat(frames, ignore_index=True)
    extra = ["resp_dys", "cv_dys", "cns_dys", "ready_now", "contradiction"]
    return result[["subject_id", "hr", "state", "dwell"] + SYMBOL_COLUMNS + extra]


# =============================================================================
# 4. ADJACENCY B (design matrix, verified against delta without patient data)
# =============================================================================

def adjacency_matrix() -> np.ndarray:
    return B_DESIGN.copy()


def random_evidence(rng, hours: int) -> pd.DataFrame:
    """Random hourly evidence for the adjacency check (no patient data). Every combination of
    statuses is possible, including unknown support level at any hour; readiness only where
    psi can produce it (invasive ventilation, no vasopressor, no hypotension)."""
    def sticky(values, p, stay):                                   # piecewise-constant random sequence
        seq = [rng.choice(values, p=p)]
        for _ in range(hours - 1):
            seq.append(seq[-1] if rng.random() < stay else rng.choice(values, p=p))
        return np.array(seq, dtype=float)
    L = sticky([np.nan, 0, 1, 2], [0.05, 0.35, 0.25, 0.35], stay=rng.choice([0.0, 0.9, 0.97]))
    status = lambda: sticky([0, 1, 2], None, stay=rng.choice([0.0, 0.7])).astype(int)  # 0 unknown, 1 active, 2 inactive
    s = {k: status() for k in ["resp", "f", "hd1", "ne1"]}
    vaso = rng.random(hours) < 0.3
    ready = (rng.random(hours) < 0.6) & (L == 2) & ~vaso & (s["hd1"] != 1)
    return pd.DataFrame({
        "L": L, "contradiction": rng.random(hours) < 0.05, "core_evaluable": rng.random(hours) < 0.9,
        "vasopressor": vaso, "ready_now": ready,
        **{f"{k}_active": v == 1 for k, v in s.items()}, **{f"{k}_inactive": v == 2 for k, v in s.items()},
    })


def check_adjacency(n_sequences: int = 5000, seed: int = 0) -> np.ndarray:
    """Run delta on random evidence sequences (24 h and 120 h, so the 48 h window can expire).
    Every produced transition must be allowed by B_DESIGN, and every allowed one must occur."""
    rng = np.random.default_rng(seed)
    seen = np.zeros((N_STATES, N_STATES), dtype=int)
    for i in range(n_sequences):
        symbols = symbols_from_evidence(random_evidence(rng, T_STAR_HOURS if i % 4 else 120))
        states, _ = run_state_machine(symbols)
        path = [INITIAL_STATE] + states
        np.add.at(seen, (path[:-1], path[1:]), 1)
    produced = (seen > 0).astype(int)
    if (produced * (1 - B_DESIGN)).any():
        bad = [(STATE_NAMES[u], STATE_NAMES[v]) for u, v in np.argwhere(produced * (1 - B_DESIGN))]
        raise AssertionError(f"delta produced transitions forbidden by B: {bad}")
    missing = [(STATE_NAMES[u], STATE_NAMES[v]) for u, v in np.argwhere(B_DESIGN * (1 - produced))]
    if missing:
        raise AssertionError(f"allowed transitions never produced by delta: {missing}")
    return produced


# =============================================================================
# 5. CHECKS AND SUMMARY
# =============================================================================

def check_causality(data: pd.DataFrame, n_patients: int = 300, seed: int = 0) -> None:
    """Perturb raw values after hour `cut`, recompute alerts AND states; states at <= cut must not change."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(data["subject_id"].unique(), size=min(n_patients, data["subject_id"].nunique()), replace=False)
    sample = data[data["subject_id"].isin(ids)]
    raw_cols = [c for c in sample.columns if c.startswith("raw_") and not c.startswith("raw_static_")]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        reference = compute_states(sample, compute_alerts(sample))
    cols = ["subject_id", "hr", "state", "dwell"]

    for cut in [0, 3, 11, 19]:
        perturbed = sample.copy()
        later = perturbed["hr"] > cut
        perturbed.loc[later, raw_cols] = rng.choice([0.0, 1.0, 50.0, 500.0, np.nan], size=(int(later.sum()), len(raw_cols)))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # injected FiO2 = 0 is intentional
            changed = compute_states(perturbed, compute_alerts(perturbed))
        early = reference["hr"] <= cut
        if not reference.loc[early, cols].reset_index(drop=True).equals(changed.loc[early, cols].reset_index(drop=True)):
            raise AssertionError(f"Causality violated: states at hr <= {cut} depend on later hours.")
    print("Causality check passed: states at hour t never change when hours > t are altered.")


def train_summary(states: pd.DataFrame, B: np.ndarray) -> dict:
    train = states[states["split"].eq("train")].sort_values(["subject_id", "hr"])
    occupancy = train["state"].value_counts(normalize=True).reindex(range(N_STATES), fill_value=0.0)
    prev = train.groupby("subject_id")["state"].shift(1).fillna(INITIAL_STATE)
    counts = np.zeros((N_STATES, N_STATES), dtype=int)
    np.add.at(counts, (prev.astype(int).to_numpy(), train["state"].to_numpy()), 1)
    return {
        "state_hour_fraction": {STATE_NAMES[k]: round(float(v), 4) for k, v in occupancy.items()},
        "hr23_state_fraction": {STATE_NAMES[k]: round(float(v), 4) for k, v in
                                train[train["hr"].eq(T_STAR_HOURS - 1)]["state"].value_counts(normalize=True)
                                .reindex(range(N_STATES), fill_value=0.0).items()},
        "transition_counts_including_initial": counts.tolist(),
        "observed_forbidden_transitions": int((counts * (1 - B)).sum()),
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print(f"ESMEL - RESPIRATORY STATE MACHINE {STATE_MACHINE_VERSION}")
    print("=" * 78)

    metadata = load_metadata()
    data = load_model_data()
    verify_locked_inputs(data, metadata)
    alerts = load_alerts(data, metadata)          # checks split hash + alert-library version

    B = adjacency_matrix()
    check_adjacency()
    print(f"Adjacency check passed: delta produces exactly the {B.sum()} allowed transitions of B.")

    states = compute_states(data, alerts)
    split = data[["subject_id", "split"]].drop_duplicates()
    states = states.merge(split, on="subject_id", how="left", validate="many_to_one")
    if len(states) != len(data) or states["state"].isna().any():
        raise ValueError("Every patient-hour must receive exactly one state.")

    summary = train_summary(states, B)
    if summary["observed_forbidden_transitions"] != 0:
        raise AssertionError("A transition outside the adjacency matrix B was produced.")
    check_causality(data)

    states.to_csv(STATES_FILE, index=False)
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump({"state_machine_version": STATE_MACHINE_VERSION,
                   "split_sha256": metadata["split"]["sha256"],
                   "state_names": STATE_NAMES, "initial_state": STATE_NAMES[INITIAL_STATE],
                   "persistence_hours": PERSISTENCE_HOURS, "recovery_window_hours": RECOVERY_WINDOW_HOURS,
                   "adjacency_B": B.tolist(), "allowed_transitions": int(B.sum()),
                   "train_only": summary}, f, indent=2)

    print(f"Adjacency B: {B.sum()} allowed / {B.size - B.sum()} forbidden transitions")
    print("TRAIN-only state occupancy (all hours | hour 23):")
    for name in STATE_NAMES:
        print(f"  {name:<24} {summary['state_hour_fraction'][name]:.3f} | {summary['hr23_state_fraction'][name]:.3f}")
    print(f"\nSaved:\n  {STATES_FILE}\n  {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
