"""
final_5_evaluate.py

The one-time final evaluation defined in DECISIONS Sec 18. Inference only: every number
comes from the frozen checkpoints of final_1_train_models.py (10 seeds per model/control).

    python final_5_evaluate.py --split validation   dry run; test rows are removed from memory
    python final_5_evaluate.py --split test         ONLY after config.ALLOW_TEST_EVALUATION = True
                                                    and a matching freeze manifest; refuses otherwise

Steps (Sec 18 sub-section in brackets)
    1. guards + data                 (18.10)
    2. clean predictions, all models  (18.2)   + consistency with saved validation predictions
    3. metrics, bootstrap, contrasts  (18.3-18.5)
    4. operating points               (18.3)
    5. robustness to alert corruption (18.6)
    6. trace intervention             (18.7)
    7. structure diagnostics, efficiency, death-rule sensitivity (18.9)
    8. decision rule                  (18.5)

Output  outputs/final_evaluation/<split>/*.csv, decision.json, summary.md
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

import final_2_controls as fc
import run_b0_raw_gru as b0
import run_b1_raw_gru_gfe as b1
import run_m1_raw_gru_alerts as m1
import run_m2_raw_gru_states as m2
import run_m3_raw_gru_esmel_concat as m3
import run_m4_esmel_gated as m4
from config import ALLOW_TEST_EVALUATION, FINAL_SEEDS, OUTPUT_DIR, T_STAR_HOURS
from final_4_freeze_manifest import verify_manifest
from m2_states import STATE_NAMES, compute_states

FINAL_DIR = OUTPUT_DIR / "final_runs"
LADDER = ["B0", "B1", "M1", "M2", "M3", "M4"]
CONTROLS = fc.CONTROLS
SYMBOLIC = ["M1", "M2", "M3", "M4"]
PREFIX = {"B0": "b0", "B1": "b1", "M1": "m1", "M2": "m2", "M3": "m3", "M4": "m4", **{c: c for c in CONTROLS}}

# ---- pre-registered constants (DECISIONS Sec 18) ----
N_BOOT, BOOT_SEED, TRACE_SEED, CORRUPTION_SEED = 10_000, 20260923, 20260924, 20260923
PRIMARY = ("M4", "B1")
SECONDARY = [("M4", "B0"), ("M1", "B0"), ("M2", "B0"), ("M3", "B0"), ("M1", "B1"), ("M2", "B1"), ("M3", "B1")]
CONTROL_CONTRASTS = [("M4", c) for c in CONTROLS]
BRIER_MARGIN, ROBUSTNESS_TOLERANCE, ROBUSTNESS_VARIANT = 0.005, 0.02, ("missing", 0.2)
CORRUPTIONS = [("missing", 0.1), ("missing", 0.2), ("missing", 0.3), ("false", 0.1), ("false", 0.2),
               ("false", 0.3), ("delayed", 1), ("delayed", 2)]
METRICS = ["auroc", "auprc", "brier"]


# =============================================================================
# 1. METRICS (AUROC/AP identical to sklearn; checked in check_metric_functions)
# =============================================================================

def auroc_rows(y, P):
    ranks = rankdata(np.atleast_2d(P), axis=1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (ranks[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision(y, p):
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]      # end of each block of tied scores
    tp = np.cumsum(ys)[last]
    precision, recall = tp / (last + 1), tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def metric_rows(y, P) -> dict:
    P = np.atleast_2d(P)
    return {"auroc": auroc_rows(y, P), "auprc": np.array([average_precision(y, p) for p in P]),
            "brier": ((P - y) ** 2).mean(1)}


def ece(y, p, bins=10):
    groups = np.array_split(np.argsort(p, kind="mergesort"), bins)
    return float(sum(len(g) / len(p) * abs(y[g].mean() - p[g].mean()) for g in groups))


def calibration_fit(y, p):
    q = np.clip(p, 1e-7, 1 - 1e-7)
    with warnings.catch_warnings():          # sklearn notes that C=inf means "no penalty" -- intended
        warnings.simplefilter("ignore")
        fit = LogisticRegression(C=np.inf, max_iter=2000).fit(np.log(q / (1 - q))[:, None], y)   # unpenalised
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def check_metric_functions():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = (rng.random(300) < 0.1).astype(int); y[:2] = [0, 1]
        p = np.round(rng.random(300), 2)                               # many ties on purpose
        assert abs(auroc_rows(y, p)[0] - roc_auc_score(y, p)) < 1e-12
        assert abs(average_precision(y, p) - average_precision_score(y, p)) < 1e-12


def stratified_indices(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, (n_boot, len(pos))), rng.choice(neg, (n_boot, len(neg)))], axis=1)


def bootstrap(y, P, idx) -> dict:
    """Seed-averaged metric in every resample (the same idx is used for every model)."""
    out = {m: np.empty(len(idx)) for m in METRICS}
    for b, i in enumerate(idx):
        r = metric_rows(y[i], P[:, i])
        for m in METRICS:
            out[m][b] = r[m].mean()
    return out


def holm(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m); out[order] = adj
    return out


def delong_p(y, p1, p2):
    """Two-sided DeLong test for two correlated AUROCs."""
    pos, neg = y == 1, y == 0
    V10, V01 = [], []
    for p in (p1, p2):
        psi = (p[pos][:, None] > p[neg][None, :]) + 0.5 * (p[pos][:, None] == p[neg][None, :])
        V10.append(psi.mean(1)); V01.append(psi.mean(0))
    S = np.cov(np.array(V10)) / pos.sum() + np.cov(np.array(V01)) / neg.sum()
    diff = np.mean(V10[0]) - np.mean(V10[1])
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return float(2 * norm.sf(abs(diff) / np.sqrt(var))) if var > 0 else 1.0


# =============================================================================
# 2. INPUTS AND PREDICTIONS FROM FROZEN CHECKPOINTS
# =============================================================================

def build_inputs(model, data, md, split, alerts=None, trace=None):
    """Returns (arrays of `split`, adjacency B or None) exactly as the training scripts build them."""
    if model == "B0":
        return b0.prepare_inputs(data, md, [split])[split], None
    if model == "B1":
        return b1.prepare_inputs(data, md, [split])[split], None
    if model == "M1":
        return m1.prepare_inputs(data, md, [split], alerts=alerts)[split], None
    if model == "M2":
        return m2.prepare_inputs(data, md, [split], states=trace)[split], None
    if model == "M3":
        return m3.prepare_inputs(data, md, [split], alerts, trace)[0][split], None
    arrays, _, B, *_ = m4.prepare_inputs(data, md, [split], alerts, trace)
    return arrays[split], B


def load_network(model, arrays, seed, device):
    path = FINAL_DIR / f"seed_{seed}" / f"{PREFIX[model]}_results.pt"
    state = torch.load(path, map_location=device)
    if isinstance(arrays, dict):                                          # M4-type
        net = m4.M4ESMEL(arrays["x"].shape[-1], arrays["e"].shape[-1], arrays["static"].shape[-1],
                         len(STATE_NAMES), b0.HIDDEN_DIM, b0.STATIC_HIDDEN_DIM, b0.DROPOUT, arrays["gate_static_dim"])
    else:
        hidden = state["gru.weight_hh_l0"].shape[1]                        # C4 width is stored in its checkpoint
        net = b0.B0RawGRU(arrays.x.shape[-1], arrays.static.shape[-1], hidden, b0.STATIC_HIDDEN_DIM, b0.DROPOUT)
    net.load_state_dict(state)
    return net.to(device).eval()


def forward(net, arrays, device, B=None):
    """Probabilities (and M4 structure diagnostics) of a loaded network on prepared arrays."""
    if isinstance(arrays, dict):
        r = m4.evaluate_m4(net, arrays, device, torch.tensor(B, dtype=torch.float32, device=device))
        return r["y_prob"], {k: r[k] for k in ["next_state_accuracy", "transition_validity_rate"]}
    return b0.evaluate(net, b0.make_loader(arrays, False), device)["y_prob"], {}


def predict(model, arrays, seed, device, B=None):
    net = load_network(model, arrays, seed, device)
    return (*forward(net, arrays, device, B), net)


def time_forward(net, arrays) -> float:
    """Seconds for the network forward pass over the split (batch 128); no metric computation."""
    if isinstance(arrays, dict):
        loader = m4.DataLoader(m4.M4Dataset(arrays), batch_size=b0.BATCH_SIZE, shuffle=False)
        start = time.perf_counter()
        for b in loader:
            net(b["x"], b["m"], b["static"], b["e"])
    else:
        loader = b0.make_loader(arrays, False)
        start = time.perf_counter()
        for b in loader:
            net(b["x"], b["m"], b["static"])
    return time.perf_counter() - start


def ids_of(arrays):
    return arrays["subject_ids"] if isinstance(arrays, dict) else arrays.subject_ids


# =============================================================================
# 3. ALTERED SYMBOLIC INPUTS: corruption (18.6) and trace swap (18.7)
# =============================================================================

def corrupt_alerts(alerts, rows, kind, level, variant_index, split):
    """Corrupt the alert table on the evaluated split's rows only; returns a new aligned table."""
    a_cols = [c for c in alerts.columns if c.startswith("a_")]
    e_cols = ["e_" + c[2:] for c in a_cols]
    sub = alerts.loc[rows].sort_values(["subject_id", "hr"])
    A, E = sub[a_cols].to_numpy(float), sub[e_cols].to_numpy(float)
    rng = np.random.default_rng([CORRUPTION_SEED, variant_index, fc.SPLIT_CODE[split]])
    if kind == "missing":
        drop = rng.random(A.shape) < level
        A[drop], E[drop] = 0, 0
    elif kind == "false":
        flip = (rng.random(A.shape) < level) & (E == 1) & (A == 0)
        A[flip] = 1
    elif kind == "delayed":                                   # a_t := a_{t-d}; first d hours unknown
        A3, E3 = A.reshape(-1, T_STAR_HOURS, len(a_cols)), E.reshape(-1, T_STAR_HOURS, len(a_cols))
        A = np.concatenate([np.zeros_like(A3[:, :level]), A3[:, :-level]], axis=1).reshape(A.shape)
        E = np.concatenate([np.zeros_like(E3[:, :level]), E3[:, :-level]], axis=1).reshape(E.shape)
    out = alerts.copy()
    out.loc[sub.index, a_cols] = A
    out.loc[sub.index, e_cols] = E
    return out


def states_from_alerts(data, alerts, frozen_trace, rows):
    """Re-run the frozen state machine on (possibly altered) alerts for the evaluated rows."""
    states = compute_states(data.loc[rows], alerts.loc[rows])
    merged = data.loc[rows, ["subject_id", "hr"]].merge(states[["subject_id", "hr", "state", "dwell"]],
                                                        on=["subject_id", "hr"], how="left", validate="one_to_one")
    trace = frozen_trace.copy()
    trace.loc[rows, ["state", "dwell"]] = merged[["state", "dwell"]].to_numpy()
    return trace.astype({"state": int, "dwell": int})


def swap_symbolic(table, rows, columns, mapping):
    out = table.copy()
    swapped = fc.swap_between_patients(table.loc[rows], columns, mapping)
    out.loc[rows, columns] = swapped[columns].to_numpy()
    return out


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    split = parser.parse_args().split
    out_dir = OUTPUT_DIR / "final_evaluation" / split
    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    # ---- 1. guards and data (18.10) ----
    manifest_problems = verify_manifest()
    if split == "test":
        if not ALLOW_TEST_EVALUATION:
            raise SystemExit("REFUSED: config.ALLOW_TEST_EVALUATION is False (test set locked).")
        if manifest_problems:
            raise SystemExit("REFUSED: frozen state changed:\n" + "\n".join(manifest_problems))
        if (out_dir / "decision.json").exists():
            raise SystemExit("REFUSED: the test set has already been evaluated (exactly once, Sec 18.10).")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Split: {split} | freeze manifest: {'OK' if not manifest_problems else manifest_problems[:5]}")
    check_metric_functions()

    md, data = b0.load_metadata(), b0.load_model_data()
    b0.verify_locked_inputs(data, md)
    if split != "test":
        data = data[data["split"].ne("test")].copy()          # test rows never reach any table below
    rows = data["split"].eq(split).to_numpy()
    split_ids = set(data.loc[rows, "subject_id"])
    frozen_alerts = m1.load_alerts(data, md).set_axis(data.index)
    frozen_trace = m3.load_state_trace(data, md)[0]
    recomputed = states_from_alerts(data, frozen_alerts, frozen_trace, rows)
    assert recomputed.equals(frozen_trace), "State machine re-run does not reproduce m2_states.csv."

    # ---- 2. clean predictions (18.2) ----
    P, diag, nets, inputs = {}, {}, {}, {}
    ref_ids, y = None, None
    for model in LADDER + CONTROLS:
        P[model], diag[model] = [], []
        for seed in FINAL_SEEDS:
            if model in CONTROLS and model != "C4_param_matched":
                arrays, extra = fc.control_inputs(model, data, md, [split], seed)
                arrays, B = arrays[split], extra["B"]
            else:
                if model not in inputs:
                    inputs[model] = build_inputs(model if model in LADDER else "B1", data, md, split)   # C4 = BASE inputs
                arrays, B = inputs[model]
            ids = ids_of(arrays)
            if ref_ids is None:
                ref_ids = ids
                y = (arrays["labels"] if isinstance(arrays, dict) else arrays.labels).astype(int)
            assert np.array_equal(ids, ref_ids) and set(ids) <= split_ids, "Patient order/split mismatch."
            p, d, net = predict(model, arrays, seed, device, B)
            P[model].append(p); diag[model].append(d)
            nets[(model, seed)] = (net, arrays, B)
            if split == "validation":                          # the checkpoint IS the reported model
                saved = pd.read_csv(FINAL_DIR / f"seed_{seed}" / f"{PREFIX[model]}_predictions.csv")
                assert np.array_equal(saved["subject_id"].to_numpy(), ids)
                assert np.abs(saved["pmv_prob"].to_numpy() - p).max() < 1e-5, f"{model} seed {seed} differs"
        P[model] = np.array(P[model])
        print(f"  predicted {model}")
    pd.DataFrame({"subject_id": ref_ids, "pmv_true": y,
                  **{f"{m}_seed{s}": P[m][k] for m in P for k, s in enumerate(FINAL_SEEDS)}}
                 ).to_csv(out_dir / "predictions.csv", index=False)

    # ---- 3. metrics, bootstrap, contrasts (18.3-18.5) ----
    idx = stratified_indices(y, N_BOOT, BOOT_SEED)
    points = {m: metric_rows(y, P[m]) for m in P}
    boots = {m: bootstrap(y, P[m], idx) for m in P}
    main_rows, per_seed = [], []
    for m in P:
        ens = P[m].mean(0)
        cal = [calibration_fit(y, p) for p in P[m]]
        row = {"model": m, "N": len(y), "PMV+": int(y.sum()), "prevalence": y.mean()}
        for k in METRICS:
            lo, hi = np.percentile(boots[m][k], [2.5, 97.5])
            row.update({k: points[m][k].mean(), f"{k}_ci_low": lo, f"{k}_ci_high": hi, f"{k}_seed_sd": points[m][k].std(ddof=1)})
        ens_r = metric_rows(y, ens)
        row.update({"ece": np.mean([ece(y, p) for p in P[m]]), "cal_intercept": np.mean([c[0] for c in cal]),
                    "cal_slope": np.mean([c[1] for c in cal]), **{f"ensemble_{k}": float(ens_r[k][0]) for k in METRICS},
                    "ensemble_ece": ece(y, ens)})
        main_rows.append(row)
        per_seed += [{"model": m, "seed": s, **{k: points[m][k][i] for k in METRICS}} for i, s in enumerate(FINAL_SEEDS)]
    main_table = pd.DataFrame(main_rows)
    main_table.to_csv(out_dir / "main_table.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out_dir / "per_seed_metrics.csv", index=False)

    contrast_rows = []
    for role, pairs in [("primary", [PRIMARY]), ("secondary", SECONDARY), ("control", CONTROL_CONTRASTS)]:
        block = []
        for a, b in pairs:
            row = {"contrast": f"{a} - {b}", "role": role}
            for k in METRICS:
                db = boots[a][k] - boots[b][k]
                lo, hi = np.percentile(db, [2.5, 97.5])
                p = max(1 / N_BOOT, min(1.0, 2 * min((db <= 0).mean(), (db >= 0).mean())))
                row.update({f"d_{k}": points[a][k].mean() - points[b][k].mean(), f"d_{k}_ci_low": lo,
                            f"d_{k}_ci_high": hi, f"p_{k}": p})
            row["delong_p_auroc_ensemble"] = delong_p(y, P[a].mean(0), P[b].mean(0))
            block.append(row)
        if role != "primary":                                  # Holm within each metric, within the family
            for k in METRICS:
                adj = holm([r[f"p_{k}"] for r in block])
                for r, v in zip(block, adj):
                    r[f"p_{k}_holm"] = v
        contrast_rows += block
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(out_dir / "contrasts.csv", index=False)

    # ---- 4. operating points (thresholds fixed on validation) ----
    thresholds = json.loads((FINAL_DIR / "thresholds.json").read_text())["thresholds"]
    op_rows = []
    for m in LADDER:
        for op in ["spec90", "sens80", "f1max"]:
            vals = []
            for i, s in enumerate(FINAL_SEEDS):
                pred = P[m][i] >= thresholds[m][str(s)][op]
                tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
                fn, tn = ((~pred) & (y == 1)).sum(), ((~pred) & (y == 0)).sum()
                vals.append([tp / (tp + fn), tn / (tn + fp), tp / max(tp + fp, 1), 2 * tp / max(2 * tp + fp + fn, 1)])
            v = np.mean(vals, axis=0)
            op_rows.append({"model": m, "operating_point": op, "sensitivity": v[0], "specificity": v[1],
                            "ppv": v[2], "f1": v[3]})
    pd.DataFrame(op_rows).to_csv(out_dir / "operating_points.csv", index=False)

    # ---- 5. robustness to alert corruption (18.6) ----
    rob_rows = [{"model": m, "variant": "clean", "auroc": points[m]["auroc"].mean(), "auprc": points[m]["auprc"].mean(),
                 "auroc_drop": 0.0, "auprc_drop": 0.0} for m in LADDER]
    for v_index, (kind, level) in enumerate(CORRUPTIONS):
        alerts_c = corrupt_alerts(frozen_alerts, rows, kind, level, v_index, split)
        trace_c = states_from_alerts(data, alerts_c, frozen_trace, rows)
        for m in SYMBOLIC:
            arrays, B = build_inputs(m, data, md, split, alerts=alerts_c, trace=trace_c)
            Pc = np.array([predict(m, arrays, s, device, B)[0] for s in FINAL_SEEDS])
            r = metric_rows(y, Pc)
            rob_rows.append({"model": m, "variant": f"{kind}_{level}", "auroc": r["auroc"].mean(), "auprc": r["auprc"].mean(),
                             "auroc_drop": points[m]["auroc"].mean() - r["auroc"].mean(),
                             "auprc_drop": points[m]["auprc"].mean() - r["auprc"].mean()})
        print(f"  corruption {kind}_{level} done")
    robustness = pd.DataFrame(rob_rows)
    robustness.to_csv(out_dir / "robustness.csv", index=False)

    # ---- 6. trace intervention (18.7) ----
    mapping = fc.split_permutation(data.loc[rows], TRACE_SEED)
    a_cols = [c for c in frozen_alerts.columns if c.startswith(("a_", "e_"))]
    alerts_sw = swap_symbolic(frozen_alerts, rows, a_cols, mapping)
    trace_sw = swap_symbolic(frozen_trace, rows, ["state", "dwell"], mapping)
    trace_rows = []
    for m in SYMBOLIC:
        alerts_m = alerts_sw if m in ("M1", "M3", "M4") else None
        trace_m = trace_sw if m in ("M2", "M3", "M4") else None
        arrays, B = build_inputs(m, data, md, split, alerts=alerts_m, trace=trace_m)
        Ps = np.array([predict(m, arrays, s, device, B)[0] for s in FINAL_SEEDS])
        r = metric_rows(y, Ps)
        trace_rows.append({"model": m, "delta_trace_mean_abs": np.abs(P[m] - Ps).mean(),
                           "delta_trace_signed_eq29": (P[m] - Ps).mean(),
                           "d_auroc": points[m]["auroc"].mean() - r["auroc"].mean(),
                           "d_auprc": points[m]["auprc"].mean() - r["auprc"].mean()})
    pd.DataFrame(trace_rows).to_csv(out_dir / "trace_intervention.csv", index=False)

    # ---- 7. structure diagnostics, efficiency, death-rule sensitivity (18.9) ----
    diag_rows = [{"model": m, "next_state_accuracy": np.mean([d["next_state_accuracy"] for d in diag[m]]),
                  "transition_validity_rate": np.mean([d["transition_validity_rate"] for d in diag[m]])}
                 for m in ["M4", "C1_permuted_alerts", "C2_shuffled_states", "C3_random_automaton"]]
    pd.DataFrame(diag_rows).to_csv(out_dir / "structure_diagnostics.csv", index=False)

    run_manifest = pd.read_csv(FINAL_DIR / "run_manifest.csv")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                                   # latency: one CPU thread, forward pass only
    eff_rows = []
    for m in LADDER + CONTROLS:
        net, arrays, B = nets[(m, FINAL_SEEDS[0])]
        times = [time_forward(net, arrays) for _ in range(6)][1:]   # first call = warm-up
        runs = run_manifest[run_manifest["model"].eq(m)]
        eff_rows.append({"model": m, "parameters": sum(p.numel() for p in net.parameters()),
                         "train_seconds_median": runs["train_seconds"].median(),
                         "peak_rss_mb_median": runs["peak_rss_mb"].median(),
                         "latency_ms_per_patient_hour": 1000 * np.median(times) / (len(y) * T_STAR_HOURS)})
    torch.set_num_threads(threads)
    pd.DataFrame(eff_rows).to_csv(out_dir / "efficiency.csv", index=False)

    end_reason = data.loc[rows].drop_duplicates("subject_id").set_index("subject_id")["pmv_end_reason"]
    keep = end_reason.reindex(ref_ids).ne("death").to_numpy()
    y_s, idx_s = y[keep], stratified_indices(y[keep], N_BOOT, BOOT_SEED)
    boots_s = {m: bootstrap(y_s, P[m][:, keep], idx_s) for m in LADDER}
    death_rows = []
    for m in LADDER:
        r = metric_rows(y_s, P[m][:, keep])
        death_rows.append({"model": m, "N": int(keep.sum()), "PMV+": int(y_s.sum()),
                           **{k: r[k].mean() for k in METRICS},
                           **{f"{k}_ci_low": np.percentile(boots_s[m][k], 2.5) for k in METRICS},
                           **{f"{k}_ci_high": np.percentile(boots_s[m][k], 97.5) for k in METRICS}})
    a, b = PRIMARY
    for k in METRICS:
        db = boots_s[a][k] - boots_s[b][k]
        death_rows.append({"model": f"{a} - {b} (d_{k})", "N": int(keep.sum()), k: np.mean(
            metric_rows(y_s, P[a][:, keep])[k]) - np.mean(metric_rows(y_s, P[b][:, keep])[k]),
            f"{k}_ci_low": np.percentile(db, 2.5), f"{k}_ci_high": np.percentile(db, 97.5)})
    pd.DataFrame(death_rows).to_csv(out_dir / "death_rule_sensitivity.csv", index=False)

    # ---- 8. decision rule (18.5) ----
    prim = contrasts[contrasts["contrast"].eq(f"{a} - {b}")].iloc[0]
    m4_b0 = contrasts[contrasts["contrast"].eq("M4 - B0")].iloc[0]
    rob = robustness[robustness["model"].eq("M4") & robustness["variant"].eq("_".join(map(str, ROBUSTNESS_VARIANT)))].iloc[0]
    checks = {"a_auroc_gain_over_B1": bool(prim["d_auroc_ci_low"] > 0),
              "b_auprc_gain_over_B1": bool(prim["d_auprc_ci_low"] > 0),
              "c_brier_noninferior": bool(prim["d_brier_ci_high"] <= BRIER_MARGIN),
              "d_robust_to_missing_alerts_0.2": bool(rob["auroc_drop"] <= ROBUSTNESS_TOLERANCE)}
    supported = all(checks.values())
    beats_b1 = checks["a_auroc_gain_over_B1"] and checks["b_auprc_gain_over_B1"]
    beats_b0 = bool(m4_b0["d_auroc_ci_low"] > 0 and m4_b0["d_auprc_ci_low"] > 0)
    weakened_by = [c for c in ["C1_permuted_alerts", "C2_shuffled_states", "C3_random_automaton"]
                   if (lambda r: r["d_auroc_ci_low"] <= 0 <= r["d_auroc_ci_high"] and r["d_auprc_ci_low"] <= 0 <= r["d_auprc_ci_high"])(
                       contrasts[contrasts["contrast"].eq(f"M4 - {c}")].iloc[0])]
    decision = {"split": split, "dry_run": split != "test", "freeze_manifest_problems": manifest_problems,
                "checks": checks, "primary_hypothesis_supported": supported,
                "interpretation": ("ESMEL improves over generic feature engineering" if supported else
                                   "discrimination gain over B1, but calibration (c) or robustness (d) failed"
                                   if beats_b1 else
                                   "ordinary temporal feature enrichment (M4 beats B0, not B1)" if beats_b0 else
                                   "no improvement of M4 over B0 or B1 shown"),
                "expert_structure_claim_weakened_by_controls": weakened_by}
    (out_dir / "decision.json").write_text(json.dumps(decision, indent=2))

    # ---- summary ----
    fmt = lambda r, k: f"{r[k]:.3f} ({r[k + '_ci_low']:.3f}-{r[k + '_ci_high']:.3f})"
    lines = [f"# Final evaluation -- {split}" + (" (DRY RUN, not a result)" if split != "test" else ""), "",
             "| Model | N | PMV+ | AUROC (95% CI) | AUPRC (95% CI) | Brier (95% CI) | ECE |", "|---|---|---|---|---|---|---|"]
    for _, r in main_table.iterrows():
        lines.append(f"| {r['model']} | {r['N']} | {r['PMV+']} | {fmt(r, 'auroc')} | {fmt(r, 'auprc')} | {fmt(r, 'brier')} | {r['ece']:.3f} |")
    lines += ["", "| Contrast | Role | dAUROC (95% CI) | dAUPRC (95% CI) | dBrier (95% CI) |", "|---|---|---|---|---|"]
    for _, r in contrasts.iterrows():
        lines.append(f"| {r['contrast']} | {r['role']} | {fmt(r, 'd_auroc')} | {fmt(r, 'd_auprc')} | {fmt(r, 'd_brier')} |")
    lines += ["", f"Decision: {json.dumps(checks)} -> supported = {supported}; {decision['interpretation']}"]
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved all tables in {out_dir}")


if __name__ == "__main__":
    main()
