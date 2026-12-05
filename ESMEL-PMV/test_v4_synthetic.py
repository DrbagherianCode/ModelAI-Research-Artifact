"""
test_v4_synthetic.py

Tests of implementation 8 (alert library v4, state machine v3, BASE = raw + B1 statistics)
that use ONLY synthetic, hand-made patients. No real patient data is read.

    A. alert library v4: every alert on hand-made hours (Active / Inactive / Unknown,
       thresholds, validity windows, source selection, same-sample rules, causality)
    B. state machine v3: hand-made evidence sequences (Unknown, persistence, previous state,
       recovery, readiness, multi-organ), single alerts never enter a state, adjacency B,
       transitions and dwell
    C. pipeline on a small synthetic dataset (make_synthetic_dataset.py): labels, preparation,
       alerts, states; feature groups and dimensions of every model and control; forward pass,
       losses and gradients; leakage checks (split, TRAIN-only fitting, causality, GFE not in
       M4's hourly heads, test lock)

Run     python test_v4_synthetic.py
Output  "ALL TESTS PASSED" (takes about 1-2 minutes); it writes only to a temporary folder.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="esmel_v4_test_"))
os.environ["ESMEL_DATA_ROOT"] = str(TMP / "data")          # must be set BEFORE config is imported
os.environ["ESMEL_OUTPUT_DIR"] = str(TMP / "outputs")
os.environ["ESMEL_RUN_DIR"] = str(TMP / "outputs")

import numpy as np
import pandas as pd
import torch

import config
import make_synthetic_dataset
from config import T_STAR_HOURS

T = T_STAR_HOURS
RAW = ["spo2", "pO2", "set_fio2", "pH", "pCO2", "rr", "total_rr", "set_rr", "mbp", "mbp_ni", "sbp", "sbp_ni",
       "dbp", "dbp_ni", "heart_rate", "temperature", "gcs_eyes", "gcs_verbal", "gcs_motor", "ett", "glucose",
       "invasive", "noninvasive", "highflow", "vasopressor", "set_peep"]
PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"  PASS  {name}")


def frame(values: dict, subject_id: int = 1) -> pd.DataFrame:
    """One patient, hours 0..23, raw_* columns NaN except values = {column: {hour: value}}."""
    df = pd.DataFrame({"subject_id": subject_id, "hr": np.arange(T)})
    for c in RAW:
        df[f"raw_{c}"] = np.nan
    for c, hv in values.items():
        for h, v in hv.items():
            df.loc[df["hr"] == h, f"raw_{c}"] = v
    return df


def status(alerts: pd.DataFrame, alert_id: str, hr: int) -> str:
    row = alerts[alerts["hr"].eq(hr)].iloc[0]
    a, e = int(row[f"a_{alert_id}"]), int(row[f"e_{alert_id}"])
    return {(1, 1): "A", (0, 1): "I", (0, 0): "U"}[(a, e)]


def expect(alerts, alert_id, expected: dict):
    for hr, want in expected.items():
        got = status(alerts, alert_id, hr)
        assert got == want, f"{alert_id} hr {hr}: expected {want}, got {got}"


# =============================================================================
# A. ALERT LIBRARY v4
# =============================================================================

def test_alerts():
    from m1_alerts import ALERT_IDS, compute_alerts
    assert len(ALERT_IDS) == 21 and ALERT_IDS[0] == "OX1" and ALERT_IDS[-1] == "GL2"

    # OX1: thresholds, 2 h SpO2 window, most-recent source, same hour -> PaO2
    al = compute_alerts(frame({"spo2": {0: 95, 3: 89.9, 5: 95, 6: 95, 8: 90}, "pO2": {5: 59, 8: 60, 10: 59.9}}))
    expect(al, "OX1", {0: "I", 1: "I", 2: "U", 3: "A", 4: "A", 5: "A", 6: "I", 8: "I", 9: "I", 10: "A", 15: "A", 16: "U"})
    ok("OX1 hypoxaemia: thresholds, windows, source selection")

    # OX2-OX4: P/F formed at the ABG hour, S/F only if SpO2 <= 97, FiO2 never assumed
    al = compute_alerts(frame({"set_fio2": {3: 50, 7: 100}, "pO2": {4: 90, 12: 90}, "spo2": {5: 98, 6: 94}}))
    for a in ["OX2", "OX3", "OX4"]:
        expect(al, a, {0: "U", 3: "U"})                       # FiO2 only: nothing to form a ratio
    expect(al, "OX3", {4: "A", 5: "A"})                        # P/F = 90/0.5 = 180 (S/F invalid: SpO2 98)
    expect(al, "OX4", {4: "I", 5: "I"})
    expect(al, "OX2", {6: "A"}); expect(al, "OX3", {6: "A"}); expect(al, "OX4", {6: "I"})   # S/F 94/0.5 = 188
    expect(al, "OX4", {7: "A"})                                # S/F 94/1.0 = 94 <= 148 (SpO2 of hr 6, FiO2 of hr 7)
    expect(al, "OX2", {9: "A", 10: "U"})                       # P/F of hr 4 valid to hr 9; S/F: SpO2 expired
    expect(al, "OX3", {12: "U"})                               # new ABG but no FiO2 within 4 h -> no P/F (never FiO2 0.21)
    ok("OX2-OX4 oxygenation ratios: pairing at the ABG hour, S/F rule, no assumed FiO2")

    al = compute_alerts(frame({"set_fio2": {0: 100}, "pO2": {1: 95}, "spo2": {1: 90}}))
    expect(al, "OX4", {1: "A"}); expect(al, "OX2", {1: "A"})  # same hour: P/F 95 (tie -> arterial)
    al = compute_alerts(frame({"set_fio2": {0: 100}, "pO2": {1: 250}, "spo2": {1: 90}}))
    expect(al, "OX2", {1: "A"}); expect(al, "OX3", {1: "I"})  # P/F 250 wins over S/F 90
    ok("OX2-OX4: same-hour tie uses P/F")

    # Acid-base: same-sample pairs, derived HCO3, pH-only hours, 6 h window
    al = compute_alerts(frame({"pH": {0: 7.30, 2: 7.30, 4: 7.19, 9: 7.46}, "pCO2": {0: 50, 2: 30}}))
    expect(al, "AB1", {0: "A", 1: "A", 2: "I", 4: "I", 7: "I", 8: "U"})
    expect(al, "AB2", {0: "I", 2: "A", 4: "A"})               # HCO3(7.30, 50) = 23.8; HCO3(7.30, 30) = 14.3
    expect(al, "AB3", {0: "I", 4: "A", 9: "I"})
    expect(al, "AB4", {4: "I", 9: "A", 14: "A", 15: "U"})
    ok("AB1-AB4 acid-base: same ABG hour, derived HCO3, windows")

    # Respiratory rate: thresholds, rr vs total_rr, set-rate veto
    al = compute_alerts(frame({"rr": {0: 26, 2: 26, 4: 30, 6: 20, 8: 36, 10: 8, 12: 8, 14: 10, 16: 20, 18: 20},
                               "total_rr": {17: 30, 18: 30}, "set_rr": {2: 26, 4: 20, 6: 20, 12: 12}}))
    expect(al, "RR1", {0: "A", 2: "U", 4: "A", 6: "I", 8: "A", 16: "I", 17: "A", 18: "I"})
    expect(al, "RR2", {8: "A", 4: "I"})
    expect(al, "RR3", {10: "A", 12: "U", 14: "U", 16: "I", 2: "U"})
    ok("RR1-RR3 respiratory rate: thresholds, source selection, mandatory-rate veto")

    # Haemodynamics
    al = compute_alerts(frame({"mbp": {0: 60, 2: 70}, "mbp_ni": {0: 70, 3: 60},
                               "sbp_ni": {5: 185, 7: 170, 11: 170}, "dbp_ni": {7: 125, 9: 130},
                               "heart_rate": {0: 131, 1: 130, 2: 40, 3: 41}}))
    expect(al, "HD1", {0: "A", 2: "I", 3: "A", 6: "U"})
    expect(al, "HD2", {5: "A", 7: "A", 9: "U", 11: "I"})
    expect(al, "HD3", {0: "A", 1: "I", 5: "U"}); expect(al, "HD4", {2: "A", 3: "I"})
    ok("HD1-HD4 haemodynamics: thresholds, arterial tie rule, HD2 needs SBP")

    # Temperature, glucose
    al = compute_alerts(frame({"temperature": {0: 38.3, 4: 38.2, 8: 34.9, 12: 35.0}, "glucose": {0: 69, 6: 70, 12: 180, 18: 179}}))
    expect(al, "TP1", {0: "A", 3: "A", 4: "I"}); expect(al, "TP2", {8: "A", 12: "I", 16: "U"})
    expect(al, "GL1", {0: "A", 5: "A", 6: "I"}); expect(al, "GL2", {12: "A", 17: "A", 18: "I", 23: "I"})
    ok("TP1-TP2 temperature and GL1-GL2 glucose: thresholds and windows")

    # Neurological: latest assessment hour, ETT and incomplete assessments -> Unknown
    al = compute_alerts(frame({"gcs_eyes": {0: 2, 2: 3, 4: 4, 6: 3}, "gcs_verbal": {0: 2, 4: 5},
                               "gcs_motor": {0: 3, 2: 5, 4: 6, 6: 6}, "ett": {0: 0, 2: 1, 4: 0}}))
    expect(al, "NE1", {0: "A", 1: "A", 2: "U", 4: "I", 6: "U"})
    expect(al, "NE2", {0: "A", 2: "A", 4: "I", 9: "I", 10: "U"})
    ok("NE1-NE2 neurological: same-hour E+V+M, ETT and incomplete -> Unknown")

    # Causality and patient independence on random hours
    rng = np.random.default_rng(3)
    patients = []
    for sid in range(1, 31):
        values = {c: {h: v for h, v in enumerate(rng.normal(loc, sd, T)) if rng.random() < 0.6}
                  for c, loc, sd in [("spo2", 93, 5), ("pO2", 80, 30), ("set_fio2", 50, 20), ("pH", 7.35, 0.1),
                                     ("pCO2", 45, 12), ("rr", 22, 8), ("set_rr", 18, 5), ("mbp", 70, 12),
                                     ("sbp_ni", 130, 30), ("heart_rate", 90, 30), ("temperature", 37, 1.5),
                                     ("glucose", 150, 60), ("gcs_motor", 5, 1)]}
        patients.append(frame(values, sid))
    data = pd.concat(patients, ignore_index=True)
    reference = compute_alerts(data)
    for cut in [0, 7, 15, 22]:
        pert = data.copy()
        raw_cols = [c for c in pert.columns if c.startswith("raw_")]
        pert.loc[pert["hr"] > cut, raw_cols] = 999.0
        with np.errstate(all="ignore"):
            changed = compute_alerts(pert)
        early = reference["hr"] <= cut
        assert reference[early].reset_index(drop=True).equals(changed[early].reset_index(drop=True))
    other = data.copy()
    other.loc[other["subject_id"] != 1, [c for c in other.columns if c.startswith("raw_")]] = np.nan
    with np.errstate(all="ignore"):
        alone = compute_alerts(other)
    assert reference[reference["subject_id"] == 1].reset_index(drop=True).equals(
        alone[alone["subject_id"] == 1].reset_index(drop=True)), "alerts depend on other patients"
    for a in ALERT_IDS:
        assert (reference[f"a_{a}"] <= reference[f"e_{a}"]).all()
    ok("alerts: causal (hours > t never matter), patient-independent, never active when unknown")


# =============================================================================
# B. STATE MACHINE v3
# =============================================================================

def evidence(n=T, **kw) -> pd.DataFrame:
    """Evidence table with 'normal, evaluable, unsupported' defaults; kw = column: array or {hour: value}."""
    ev = pd.DataFrame({"L": np.zeros(n), "contradiction": False, "core_evaluable": True, "vasopressor": False,
                       "ready_now": False, "resp_active": False, "resp_inactive": True, "f_active": False,
                       "f_inactive": True, "hd1_active": False, "hd1_inactive": True, "ne1_active": False,
                       "ne1_inactive": True})
    for c, v in kw.items():
        if isinstance(v, dict):
            for h, x in v.items():
                ev.loc[h, c] = x
        else:
            ev[c] = v
    for k in ["resp", "f", "hd1", "ne1"]:                     # an active hour is not inactive
        ev[f"{k}_inactive"] = ev[f"{k}_inactive"] & ~ev[f"{k}_active"]
    return ev


def trace(ev):
    from m2_states import STATE_NAMES, run_state_machine, symbols_from_evidence
    states, dwell = run_state_machine(symbols_from_evidence(ev))
    return [STATE_NAMES[s][:2] for s in states], dwell


def test_states():
    import m2_states as sm

    L = np.zeros(T); L[0] = np.nan
    s, _ = trace(evidence(L=L))
    assert s[0] == "q_" and s[1:] == ["q0"] * (T - 1)
    ok("hour 0 (support level unknown) -> QU; normal unsupported hours -> Q0")

    s, _ = trace(evidence(core_evaluable={3: False}, contradiction={5: True}))
    assert s[3] == "q_" and s[5] == "q_" and s[4] == "q0"
    ok("missing core evidence or ETT/flag contradiction -> QU")

    s, _ = trace(evidence(resp_active={2: True, 5: True, 6: True, 9: True}, resp_inactive={7: False, 8: False}))
    assert s[2] == "q0" and s[5] == "q0" and s[6] == "q1", s
    assert s[7] == "q1" and s[9] == "q1"                       # unknown hours 7-8 hold the counter
    s2, _ = trace(evidence(resp_active={5: True, 6: True}))
    assert s2[6] == "q1" and s2[7] == "q1" and s2[8] == "q0"   # leaves after K = 2 inactive hours
    ok("Q1: needs 2 consecutive respiratory hours; unknown hours hold; hysteresis exit after 2 hours")

    L = np.full(T, 1.0)
    s, _ = trace(evidence(L=L, f_active={4: True, 5: True, 6: True}))
    assert s[3] == "q3" and s[4] == "q3" and s[5] == "q4" and s[7] == "q4" and s[8] == "q3", s
    ok("Q3/Q4: NIV/HFNC, failure only after 2 consecutive hours on support")

    L = np.full(T, 2.0)
    ready = np.zeros(T, bool); ready[3:6] = True; ready[10:13] = True
    s, _ = trace(evidence(L=L, ready_now=ready, core_evaluable={11: False}))
    assert s[3] == "q5" and s[4] == "q6" and s[5] == "q6" and s[6] == "q5", s
    assert s[11] == "q_" and s[12] == "q5", s                   # readiness needs previous Q5/Q6, not QU
    ok("Q5/Q6: readiness held 2 h and previous Q5/Q6; leaves at once when the screen fails")

    L = np.r_[np.full(6, 2.0), np.zeros(T - 6)]
    s, _ = trace(evidence(L=L))
    assert s[5] == "q5" and all(x == "q2" for x in s[6:]), s
    L2 = np.r_[np.full(3, 1.0), np.zeros(T - 3)]
    s, _ = trace(evidence(L=L2, resp_active={3: True, 4: True, 5: True}))
    assert s[3] == "q2" and s[4] == "q1" and s[7] == "q2", s     # post-liberation compromise, then recovery again
    ok("Q2: recovery after support; compromise within the window -> Q1 -> Q2")

    s, _ = trace(evidence(L=np.full(T, 2.0), vasopressor={4: True, 5: True}))
    assert s[4] == "q7" and s[6] == "q5"
    s, _ = trace(evidence(vasopressor=np.ones(T, bool), ne1_active={4: True}))
    assert all(x == "q0" for x in s)                            # one-hour NE1 + vasopressor is not 2 domains
    s, _ = trace(evidence(vasopressor=np.ones(T, bool), ne1_active={4: True, 5: True}))
    assert s[5] == "q7" and s[4] == "q0"
    ok("Q7: two organ domains (support/persistent evidence), never one alert-hour")

    base, _ = trace(evidence())
    for column in ["resp_active", "f_active", "hd1_active", "ne1_active"]:
        for level in [0.0, 1.0, 2.0]:
            ev = evidence(L=np.full(T, level), **{column: {10: True}})
            ref = evidence(L=np.full(T, level))
            assert trace(ev)[0] == trace(ref)[0], (column, level)
    ok("no single alert at a single hour changes the state (any support level)")

    s, dwell = trace(evidence(resp_active={5: True, 6: True, 7: True}))
    assert dwell[:6] == [1, 2, 3, 4, 5, 6] and dwell[6] == 1 and dwell[8] == 3
    ok("dwell = length of the current uninterrupted run")

    B = sm.adjacency_matrix()
    assert B.shape == (9, 9) and B.sum() == 60 and B[:, sm.Q6].tolist() == [0, 0, 0, 0, 0, 1, 1, 0, 0]
    sm.check_adjacency(n_sequences=3000, seed=11)
    ok("adjacency B: delta never leaves B and reaches all 60 allowed transitions (21 forbidden)")


# =============================================================================
# C. PIPELINE ON A SMALL SYNTHETIC DATASET
# =============================================================================

def test_pipeline():
    import m1_alerts, m2_states, pmv_labels, prepare_pmv_model_data
    make_synthetic_dataset.main(os.environ["ESMEL_DATA_ROOT"], 60)
    pmv_labels.main(); prepare_pmv_model_data.main(); m1_alerts.main(); m2_states.main()
    ok("synthetic pipeline: labels, preparation, alerts v4, states v3 (with built-in causality checks)")

    import run_b0_raw_gru as b0, run_b1_raw_gru_gfe as b1, run_m1_raw_gru_alerts as m1
    import run_m2_raw_gru_states as m2, run_m3_raw_gru_esmel_concat as m3, run_m4_esmel_gated as m4
    import final_2_controls as fc

    md, data = b0.load_metadata(), b0.load_model_data()
    b0.verify_locked_inputs(data, md)
    sets = [set(data.loc[data["split"].eq(s), "subject_id"]) for s in ["train", "validation", "test"]]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert data["hr"].max() == T - 1 and not config.ALLOW_TEST_EVALUATION
    ok("split is patient-level (no overlap); only hours 0..23; test lock is on")

    n_raw = len(md["feature_policy"]["selected_temporal_features"])
    s_dim = b0.base_static_dim(md)
    gfe_dim = 9 * n_raw
    splits = ["train", "validation"]
    A = {"B0": b0.prepare_inputs(data, md, splits), "B1": b1.prepare_inputs(data, md, splits),
         "M1": m1.prepare_inputs(data, md, splits), "M2": m2.prepare_inputs(data, md, splits),
         "M3": m3.prepare_inputs(data, md, splits)[0]}
    m4_arrays, layout, B, names, info, _ = m4.prepare_inputs(data, md, splits)
    n_tau = int(B.sum())
    expected = {"B0": (n_raw, s_dim), "B1": (n_raw, s_dim + gfe_dim), "M1": (n_raw + 21, s_dim + gfe_dim),
                "M2": (n_raw + 9, s_dim + gfe_dim), "M3": (n_raw + 21 + 9 + n_tau + 1, s_dim + gfe_dim)}
    print(f"\n  raw={n_raw} static={s_dim} GFE={gfe_dim} alerts=21 states=9 tau={n_tau} dwell=1")
    print(f"  {'model':<6}{'x (per hour)':>14}{'m (per hour)':>14}{'GRU input':>11}{'static':>8}  sequence")
    for name, arrays in A.items():
        a = arrays["train"]
        assert (a.x.shape[-1], a.static.shape[-1]) == expected[name], (name, a.x.shape, a.static.shape)
        print(f"  {name:<6}{a.x.shape[-1]:>14}{a.m.shape[-1]:>14}{2 * a.x.shape[-1]:>11}{a.static.shape[-1]:>8}  "
              f"[{a.x.shape[0]}, {a.x.shape[1]}, *]")
    tr = m4_arrays["train"]
    assert tr["x"].shape[-1] == n_raw and tr["static"].shape[-1] == s_dim + gfe_dim
    assert tr["e"].shape[-1] == 21 + 21 + 9 + n_tau + 1 and tr["gate_static_dim"] == s_dim
    print(f"  {'M4':<6}{tr['x'].shape[-1]:>14}{tr['m'].shape[-1]:>14}{2 * tr['x'].shape[-1]:>11}{tr['static'].shape[-1]:>8}"
          f"  e_t={tr['e'].shape[-1]} (gate uses static[:{s_dim}]), next-state targets q [{tr['q'].shape[0]}, {tr['q'].shape[1]}]")
    ok("feature groups and dimensions of B0, B1, M1-M4 (GFE in B1 and M1-M4, not in B0)")

    # The same base: B1's raw sequence and static(+GFE) are identical inside M1-M3 and M4
    for name in ["M1", "M2", "M3"]:
        a, base = A[name]["train"], A["B1"]["train"]
        assert np.array_equal(a.static, base.static) and np.array_equal(a.x[:, :, :n_raw], base.x)
    assert np.array_equal(tr["static"], A["B1"]["train"].static) and np.array_equal(tr["x"], A["B1"]["train"].x)
    assert np.array_equal(A["B0"]["train"].x, A["B1"]["train"].x)
    assert np.array_equal(A["B0"]["train"].static, A["B1"]["train"].static[:, :s_dim])
    ok("every model above B0 has exactly the same base tensors (no duplicated or missing base feature)")

    # Symbolic groups do not leak across ablations
    m2_state_cols = A["M2"]["train"].x[:, :, n_raw:]
    assert np.allclose(m2_state_cols.sum(-1), 1.0)                     # M2 = one-hot states only, no alerts
    m1_alert_cols = A["M1"]["train"].x[:, :, n_raw:]
    assert set(np.unique(m1_alert_cols)) <= {0.0, 1.0}
    ok("M1 carries alerts only, M2 states only, M3/M4 alerts + states + tau + dwell")

    # TRAIN-only fitting: changing validation/test raw values never changes TRAIN tensors or GFE params
    changed = data.copy()
    raw_cols = [c for c in changed.columns if c.startswith("raw_") and not c.startswith("raw_static_")]
    other = changed["split"].ne("train")
    changed.loc[other, raw_cols] = changed.loc[other, raw_cols] * 3 + 7
    before = b1.prepare_inputs(data, md, ["train"])["train"].static
    after = b1.prepare_inputs(changed, md, ["train"])["train"].static
    assert np.array_equal(before, after)
    ok("GFE z-scores fitted on TRAIN only (validation/test values cannot change them)")

    # GFE of a patient depends only on that patient's hours 0..23
    one = data[data["subject_id"].eq(data["subject_id"].iloc[0])]
    gfe_a = b1.compute_gfe_raw(data, one["subject_id"].unique(), ["heart_rate"])
    gfe_b = b1.compute_gfe_raw(one, one["subject_id"].unique(), ["heart_rate"])
    assert all(np.array_equal(gfe_a["heart_rate"][k], gfe_b["heart_rate"][k], equal_nan=True) for k in gfe_a["heart_rate"])
    ok("GFE statistics are patient-local and use only the observation window")

    # tau / dwell causality and initial state
    trace_df = m3.load_state_trace(data, md)[0]
    m3.check_tau_dwell_causality(trace_df, n_patients=40)
    prev, run = m3.previous_state_and_run_length(trace_df)
    assert (prev[trace_df["hr"].eq(0)] == m2_states.INITIAL_STATE).all()
    ok("transitions start from the initial state QU; tau and dwell are causal")

    # Forward passes, losses, gradients (synthetic tensors from the synthetic cohort)
    torch.manual_seed(0)
    for name in ["B0", "B1", "M1", "M2", "M3"]:
        a = A[name]["train"]
        net = b0.B0RawGRU(a.x.shape[-1], a.static.shape[-1], b0.HIDDEN_DIM, b0.STATIC_HIDDEN_DIM, b0.DROPOUT)
        logit = net(torch.from_numpy(a.x[:16]), torch.from_numpy(a.m[:16]), torch.from_numpy(a.static[:16]))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.from_numpy(a.labels[:16]))
        loss.backward()
        assert logit.shape == (16,) and torch.isfinite(loss) and all(p.grad is not None for p in net.parameters())
    ok("B0, B1, M1, M2, M3: forward pass, BCE loss and gradients")

    m4.check_model(tr, layout, torch.device("cpu"))
    batch = {k: torch.from_numpy(tr[k][:16]) for k in ["x", "m", "static", "e", "q"]}
    net = m4.M4ESMEL(tr["x"].shape[-1], tr["e"].shape[-1], tr["static"].shape[-1], 9, b0.HIDDEN_DIM,
                     b0.STATIC_HIDDEN_DIM, b0.DROPOUT, tr["gate_static_dim"])
    logit, nxt = net(batch["x"], batch["m"], batch["static"], batch["e"])
    corrupt_logit, _ = net(batch["x"], batch["m"], batch["static"],
                           m4.corrupt(batch["e"], layout, 0.1, torch.Generator().manual_seed(0)))
    losses = m4.m4_losses(logit, nxt, torch.from_numpy(tr["labels"][:16]), batch["q"],
                          torch.tensor(B, dtype=torch.float32), corrupt_logit)
    total = losses[0] + 0.5 * (losses[1] + losses[2] + losses[3])
    total.backward()
    assert nxt.shape == (16, T, 9) and all(torch.isfinite(l) for l in losses)
    assert net.W_e.weight.grad is not None and net.gate_static_encoder[0].weight.grad is not None
    ok("M4: forward pass, L_y + L_Q + L_T + L_R, gradients; W_e=0 equals B1; next-state heads causal and GFE-free")

    for control in fc.CONTROLS:
        arrays, extra = fc.control_inputs(control, data, md, ["train"], seed=2026)
        a = arrays["train"]
        static = a["static"] if isinstance(a, dict) else a.static
        assert static.shape[-1] == s_dim + gfe_dim, control
    hidden = fc.c4_hidden_dim(n_raw, s_dim + gfe_dim, s_dim, tr["e"].shape[-1])
    ok(f"controls C1-C4 build on the same BASE; C4 GRU width {hidden} matches M4's parameter count")


def main():
    print(f"Synthetic test folder: {TMP}")
    print("A. Alert library v4"); test_alerts()
    print("B. State machine v3"); test_states()
    print("C. Pipeline on synthetic patients"); test_pipeline()
    print(f"\nALL TESTS PASSED ({len(PASSED)} checks). No real patient data was used.")


if __name__ == "__main__":
    main()
