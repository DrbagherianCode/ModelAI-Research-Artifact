"""
run_m4_esmel_gated.py

M4: full ESMEL (paper Table 2 row M4; Sec 4.1-4.5, Eq. 14-28).

Raw pathway (identical to B0) and BASE statistics (identical to B1)
    h_t   = GRU([x_t; m_t], h_{t-1})                        (Eq. 14-15)
    c     = phi_s([s; gfe])                                  (B1 static encoder: static + GFE)
    c_s   = phi_s'(s)                                        (Eq. 16, static context only)
    The GFE vector summarises hours 0..23, so it enters ONLY the patient-level head
    (through c). The hourly gate and next-state head use c_s, so their output at hour t
    never depends on hours > t (implementation 8; checked in check_model).
Symbolic pathway (same frozen channels as M3, from symbolic_channels)
    e_t   = [a_t; e_t(evaluable); onehot(q_t); onehot(tau_t); ell_t/24]   (Eq. 17)
    r_t   = W_e e_t                                          (Eq. 18, no bias)
    g_t   = sigmoid(W_g [h_t; r_t; c_s] + b_g)               (Eq. 19)
    z_t   = h_t + g_t * r_t                                  (Eq. 20)
Heads
    z_bar = h_T + mean_t(g_t * r_t)                          (Eq. 21, rho; see DECISIONS Sec 17)
    p_hat = sigmoid(w_y [dropout(z_bar); c] + b_y)           (Eq. 22, linear, as B0)
    pi_{t+1} = softmax(W_q z_t + b_q)                        (Eq. 23)
Loss
    L = L_y + lQ*L_Q + lT*L_T + lR*L_R + L2 (Adam weight_decay, as B0)       (Eq. 24)
    L_Q: next-state cross-entropy, targets q_unknown excluded   (Eq. 26)
    L_T: next-state probability on transitions forbidden by B  (Eq. 27)
    L_R: KL(P(y|Z) || P(y|C_eta(Z))), C_eta = alert/state corruption (Eq. 28)

Unchanged from B0: cohort, split, raw inputs, GRU size, static encoder, dropout,
optimizer (Adam + L2), lr, batch size, epochs, patience, gradient clipping,
seed, validation-AUPRC checkpoint, test lock. With W_e = 0 the model is B1 (the BASE
model) exactly (checked below).

Prerequisites
    python m1_alerts.py
    python m2_states.py
Outputs
    outputs/m4_results.json
    outputs/m4_predictions.csv
Run
    python run_m4_esmel_gated.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from config import ALLOW_TEST_EVALUATION, RUN_DIR
from m2_states import QU, STATE_NAMES
from run_b0_raw_gru import (
    BATCH_SIZE, DROPOUT, EARLY_STOP_MIN_DELTA, EARLY_STOP_PATIENCE, GRAD_CLIP_NORM,
    HIDDEN_DIM, LEARNING_RATE, MAX_EPOCHS, MODEL_SEED, NUM_GRU_LAYERS, NUM_WORKERS,
    STATIC_HIDDEN_DIM, WEIGHT_DECAY, B0RawGRU, build_patient_arrays, feature_spec, load_metadata,
    load_model_data, safe_metric, save_checkpoint, set_global_seed, verify_locked_inputs,
)
from run_b0_raw_gru import base_static_dim
from run_b1_raw_gru_gfe import add_base_gfe
from run_m3_raw_gru_esmel_concat import check_tau_dwell_causality, check_tensor_alignment, symbolic_channels

RESULTS_FILE = RUN_DIR / "m4_results.json"
PREDICTIONS_FILE = RUN_DIR / "m4_predictions.csv"
MODEL_ID, MODEL_NAME = "M4", "Full ESMEL (gated residual fusion + next-state/topology/robustness losses)"

# Fixed a priori, not tuned on any split (DECISIONS Sec 17).
LAMBDA_Q = 0.5
LAMBDA_T = 0.5
LAMBDA_R = 0.5
CORRUPTION_ETA = 0.1


# =============================================================================
# 1. DATA: raw [x; m] exactly as B0, symbolic e_t exactly as M3
# =============================================================================

class M4Dataset(Dataset):
    def __init__(self, arrays: dict):
        self.a = arrays

    def __len__(self) -> int:
        return len(self.a["subject_ids"])

    def __getitem__(self, i: int) -> dict:
        return {k: torch.from_numpy(self.a[k][i]) for k in ["x", "m", "static", "e", "q"]} | \
               {"label": torch.tensor(self.a["labels"][i], dtype=torch.float32)}


def build_m4_arrays(data, split, selected, symbolic, names, static_numeric, careunits, trace, metadata) -> dict:
    raw = add_base_gfe({split: build_patient_arrays(data, split, selected, static_numeric, careunits)},
                       data, metadata)[split]                    # BASE: static + GFE
    sym = build_patient_arrays(data, split, symbolic, static_numeric, careunits)
    if not np.array_equal(raw.subject_ids, sym.subject_ids):
        raise ValueError("Raw and symbolic tensors are not in the same patient order.")
    check_tensor_alignment(sym, trace, symbolic)

    alert_pos = [symbolic.index(n) for n in names["alert"]]
    state_pos = [symbolic.index(n) for n in names["state"]]
    e = np.concatenate([sym.x, sym.m[:, :, alert_pos]], axis=-1)      # alert flags appended once
    q = sym.x[:, :, state_pos].argmax(-1).astype(np.int64)
    return {"subject_ids": raw.subject_ids, "labels": raw.labels, "x": raw.x, "m": raw.m,
            "static": raw.static, "e": e.astype(np.float32), "q": q,
            "gate_static_dim": base_static_dim(metadata)}      # first columns of `static` = s_i


def prepare_inputs(data: pd.DataFrame, metadata: dict, splits, alerts=None, trace=None, B=None):
    """Raw tensors (as B0) + symbolic e_t (as M3) for the requested splits.
    Returns (arrays, layout, B_matrix, names, info, trace)."""
    selected, static_numeric, careunits = feature_spec(metadata)
    channels, names, info, trace = symbolic_channels(data, metadata, alerts, trace, B)
    data = pd.concat([data, channels], axis=1)
    symbolic = names["alert"] + names["state"] + names["tau"] + names["dwell"]
    arrays = {s: build_m4_arrays(data, s, selected, symbolic, names, static_numeric, careunits, trace, metadata)
              for s in splits}
    return arrays, e_layout(symbolic, names), np.asarray(info["adjacency_B"], dtype=int), names, info, trace


def e_layout(symbolic: list, names: dict) -> dict:
    """Positions of each symbolic group inside e_t (derived from the feature list, not hard-coded)."""
    layout = {g: [symbolic.index(n) for n in names[g]] for g in ["alert", "state", "tau", "dwell"]}
    layout["alert_flag"] = [len(symbolic) + k for k in range(len(names["alert"]))]
    return layout


# =============================================================================
# 2. MODEL
# =============================================================================

class M4ESMEL(nn.Module):
    """Submodule names gru/raw_dropout/static_encoder/head match B0RawGRU on purpose.
    `static` = [s_i; GFE]; the first `gate_static_dim` columns are the static context s_i."""

    def __init__(self, x_dim, e_dim, static_dim, n_states, hidden_dim, static_hidden_dim, dropout,
                 gate_static_dim, num_layers=1):
        super().__init__()
        self.gate_static_dim = gate_static_dim
        self.gru = nn.GRU(input_size=2 * x_dim, hidden_size=hidden_dim, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.raw_dropout = nn.Dropout(dropout)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden_dim + static_hidden_dim, 1)                              # Eq. 22
        self.W_e = nn.Linear(e_dim, hidden_dim, bias=False)                                    # Eq. 18
        self.gate_static_encoder = nn.Sequential(nn.Linear(gate_static_dim, static_hidden_dim), nn.ReLU(),
                                                 nn.Dropout(dropout))                          # Eq. 16 on s_i only
        self.W_g = nn.Linear(hidden_dim + hidden_dim + static_hidden_dim, hidden_dim)          # Eq. 19
        self.next_state = nn.Linear(hidden_dim, n_states)                                      # Eq. 23

    def forward(self, x, m, static, e):
        h, _ = self.gru(torch.cat([x, m], dim=-1))                    # [B, T, H]   Eq. 14-15
        c = self.static_encoder(static)                               # [B, C]      head context (s_i + GFE)
        c_s = self.gate_static_encoder(static[:, :self.gate_static_dim])   # [B, C]  Eq. 16, s_i only
        r = self.W_e(e)                                               # [B, T, H]   Eq. 18
        c_t = c_s.unsqueeze(1).expand(-1, h.shape[1], -1)
        g = torch.sigmoid(self.W_g(torch.cat([h, r, c_t], dim=-1)))   #             Eq. 19
        z = h + g * r                                                 #             Eq. 20
        z_bar = h[:, -1] + (g * r).mean(dim=1)                        #             Eq. 21
        outcome_logit = self.head(torch.cat([self.raw_dropout(z_bar), c], dim=-1)).squeeze(-1)
        next_state_logits = self.next_state(z)                        # [B, T, |Q|] Eq. 23
        return outcome_logit, next_state_logits


# =============================================================================
# 3. CORRUPTION C_eta AND LOSSES
# =============================================================================

def corrupt(e: torch.Tensor, layout: dict, eta: float, generator: torch.Generator) -> torch.Tensor:
    """Alert corruption: each alert independently -> unknown (a=0, evaluable=0), prob eta.
    State corruption: each patient-hour's state -> q_unknown, prob eta; its tau and dwell
    are then undefined and set to 0 (no contribution to r_t)."""
    n, T, _ = e.shape
    drop_alert = (torch.rand(n, T, len(layout["alert"]), generator=generator) < eta).to(e.device)
    drop_state = (torch.rand(n, T, 1, generator=generator) < eta).to(e.device)
    out = e.clone()
    keep_alert = (~drop_alert).float()
    out[..., layout["alert"]] = out[..., layout["alert"]] * keep_alert
    out[..., layout["alert_flag"]] = out[..., layout["alert_flag"]] * keep_alert
    unknown = torch.zeros(len(layout["state"]), device=e.device)
    unknown[QU] = 1.0
    out[..., layout["state"]] = torch.where(drop_state, unknown, out[..., layout["state"]])
    derived = layout["tau"] + layout["dwell"]
    out[..., derived] = out[..., derived] * (~drop_state).float()
    return out


def m4_losses(outcome_logit, next_logits, label, q, B_float, corrupt_logit):
    L_y = F.binary_cross_entropy_with_logits(outcome_logit, label)                    # Eq. 25

    pred, target, source = next_logits[:, :-1], q[:, 1:], q[:, :-1]                   # z_t -> q_{t+1}
    valid = target.ne(QU)                                                             # Eq. 26 indicator
    omega = valid.sum().clamp(min=1)
    log_pi = F.log_softmax(pred, dim=-1)
    L_Q = -(log_pi.gather(-1, target.unsqueeze(-1)).squeeze(-1) * valid).sum() / omega          # Eq. 26
    forbidden = 1.0 - B_float[source]                                                 # [B, T-1, |Q|]
    L_T = ((log_pi.exp() * forbidden).sum(-1) * valid).sum() / omega                  # Eq. 27

    # Eq. 28: Bernoulli KL, clean prediction treated as the fixed reference (no gradient)
    lp, lq = F.logsigmoid(outcome_logit).detach(), F.logsigmoid(-outcome_logit).detach()
    lp_c, lq_c = F.logsigmoid(corrupt_logit), F.logsigmoid(-corrupt_logit)
    L_R = (lp.exp() * (lp - lp_c) + lq.exp() * (lq - lq_c)).mean()
    return L_y, L_Q, L_T, L_R


# =============================================================================
# 4. TRAIN / EVALUATE (same protocol as train_b0 / evaluate)
# =============================================================================

def make_m4_loader(arrays: dict, shuffle: bool) -> DataLoader:
    return DataLoader(M4Dataset(arrays), batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS)


def evaluate_m4(model, arrays: dict, device, B_float) -> dict:
    model.eval()
    probs, correct, valid_moves, n_moves = [], 0, 0.0, 0
    with torch.no_grad():
        for b in make_m4_loader(arrays, False):
            logit, next_logits = model(b["x"].to(device), b["m"].to(device), b["static"].to(device), b["e"].to(device))
            probs.append(torch.sigmoid(logit).cpu().numpy())
            q = b["q"].to(device)
            pred_next = next_logits[:, :-1].argmax(-1)
            correct += int((pred_next == q[:, 1:]).sum())
            valid_moves += float(B_float[q[:, :-1], pred_next].sum())
            n_moves += pred_next.numel()
    y_true, y_prob = arrays["labels"], np.concatenate(probs)
    return {"n_patients": int(len(y_true)), "positive_rate": float(y_true.mean()),
            "auroc": safe_metric(roc_auc_score, y_true, y_prob),
            "auprc": safe_metric(average_precision_score, y_true, y_prob),
            "brier": float(brier_score_loss(y_true, y_prob)),
            "next_state_accuracy": correct / n_moves,
            "transition_validity_rate": valid_moves / n_moves,
            "y_true": y_true, "y_prob": y_prob}


def train_m4(train, val, layout, B_float, device):
    set_global_seed(MODEL_SEED)
    model = M4ESMEL(train["x"].shape[-1], train["e"].shape[-1], train["static"].shape[-1], len(STATE_NAMES),
                    HIDDEN_DIM, STATIC_HIDDEN_DIM, DROPOUT, train["gate_static_dim"], NUM_GRU_LAYERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    corruption_rng = torch.Generator().manual_seed(MODEL_SEED)   # separate stream: keeps batch order reproducible
    best_auprc, best_state, patience, history = -1.0, None, 0, []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        sums = dict.fromkeys(["loss", "L_y", "L_Q", "L_T", "L_R"], 0.0)
        for b in make_m4_loader(train, True):
            x, m, s = b["x"].to(device), b["m"].to(device), b["static"].to(device)
            e, q, y = b["e"].to(device), b["q"].to(device), b["label"].to(device)
            optimizer.zero_grad()
            logit, next_logits = model(x, m, s, e)
            corrupt_logit, _ = model(x, m, s, corrupt(e, layout, CORRUPTION_ETA, corruption_rng))
            L_y, L_Q, L_T, L_R = m4_losses(logit, next_logits, y, q, B_float, corrupt_logit)
            loss = L_y + LAMBDA_Q * L_Q + LAMBDA_T * L_T + LAMBDA_R * L_R
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            for k, v in zip(sums, [loss, L_y, L_Q, L_T, L_R]):
                sums[k] += float(v.item()) * len(y)
        sums = {k: v / len(train["labels"]) for k, v in sums.items()}

        val_m = evaluate_m4(model, val, device, B_float)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in sums.items()},
                        "val_auroc": val_m["auroc"], "val_auprc": val_m["auprc"]})
        print(f"  epoch {epoch:>3d} | loss {sums['loss']:.4f} (Ly {sums['L_y']:.4f} LQ {sums['L_Q']:.4f} "
              f"LT {sums['L_T']:.4f} LR {sums['L_R']:.4f}) | val_auroc {val_m['auroc']:.4f} | val_auprc {val_m['auprc']:.4f}")

        if val_m["auprc"] > best_auprc + EARLY_STOP_MIN_DELTA:
            best_auprc, patience = val_m["auprc"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_val_auprc": best_auprc, "epochs_run": len(history)}


# =============================================================================
# 5. MODEL-LEVEL CHECKS
# =============================================================================

def check_model(arrays: dict, layout: dict, device) -> None:
    """(a) W_e = 0 reproduces the BASE model (B0RawGRU on static + GFE = B1) exactly;
    (b) next-state outputs at hour t ignore hours > t AND the whole-window GFE statistics;
    (c) corruption only produces the paper's unknown encodings."""
    torch.manual_seed(0)
    b = next(iter(make_m4_loader(arrays, False)))
    x, m, s, e = (b[k].to(device) for k in ["x", "m", "static", "e"])
    gate_dim = arrays["gate_static_dim"]
    dims = (x.shape[-1], e.shape[-1], s.shape[-1], len(STATE_NAMES), HIDDEN_DIM, STATIC_HIDDEN_DIM, DROPOUT, gate_dim)
    m4 = M4ESMEL(*dims).to(device).eval()
    b0 = B0RawGRU(x.shape[-1], s.shape[-1], HIDDEN_DIM, STATIC_HIDDEN_DIM, DROPOUT).to(device).eval()
    m4.load_state_dict(b0.state_dict(), strict=False)
    with torch.no_grad():
        m4.W_e.weight.zero_()
        if not torch.allclose(m4(x, m, s, e)[0], b0(x, m, s), atol=1e-6):
            raise AssertionError("With W_e = 0, M4 does not reduce to the BASE model (B1).")
        m4 = M4ESMEL(*dims).to(device).eval()
        _, ref = m4(x, m, s, e)
        for cut in [0, 5, 22]:
            xp, mp, ep = x.clone(), m.clone(), e.clone()
            xp[:, cut + 1:] = torch.randn_like(xp[:, cut + 1:]) * 5
            mp[:, cut + 1:] = 1 - mp[:, cut + 1:]
            ep[:, cut + 1:] = torch.rand_like(ep[:, cut + 1:])
            _, out = m4(xp, mp, s, ep)
            if not torch.allclose(out[:, :cut + 1], ref[:, :cut + 1], atol=1e-6):
                raise AssertionError(f"Next-state outputs at hr <= {cut} depend on later hours.")
        sp = s.clone()
        sp[:, gate_dim:] = torch.randn_like(sp[:, gate_dim:]) * 5      # whole-window GFE statistics
        if not torch.allclose(m4(x, m, sp, e)[1], ref, atol=1e-6):
            raise AssertionError("Next-state outputs depend on the whole-window GFE statistics.")
    c = corrupt(e, layout, 0.5, torch.Generator().manual_seed(0))
    a, f = c[..., layout["alert"]], c[..., layout["alert_flag"]]
    if ((a == 1) & (f == 0)).any() or not c[..., layout["state"]].sum(-1).eq(1).all():
        raise AssertionError("Corruption produced an invalid alert or state encoding.")
    print("Model checks passed: W_e=0 equals BASE (B1); next-state heads are causal and GFE-free; "
          "corruption encodings valid.")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("ESMEL - M4 FULL ESMEL (gated residual fusion + auxiliary losses)")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    verify_locked_inputs(data, metadata)

    # symbolic channels identical to M3
    arrays, layout, B, names, info, trace = prepare_inputs(data, metadata, ["train", "validation", "test"])
    check_tau_dwell_causality(trace)
    B_float = torch.tensor(B, dtype=torch.float32, device=device)
    print("Alignment check passed: symbolic tensors match m2_states.csv per patient and hour.")
    check_model(arrays["train"], layout, device)
    print(f"Patients -- " + ", ".join(f"{s}: {len(a['subject_ids'])}" for s, a in arrays.items()))
    print(f"raw x_dim: {arrays['train']['x'].shape[-1]} (GRU input {2 * arrays['train']['x'].shape[-1]}, as B0) | "
          f"e_dim: {arrays['train']['e'].shape[-1]} = {{'alert': {len(names['alert'])}, 'alert_flag': "
          f"{len(names['alert'])}, 'state': {len(names['state'])}, 'tau': {len(names['tau'])}, 'dwell': 1}}")
    print(f"B: {int(B_float.sum())} allowed / {B_float.numel() - int(B_float.sum())} forbidden | "
          f"lambda_Q={LAMBDA_Q} lambda_T={LAMBDA_T} lambda_R={LAMBDA_R} eta={CORRUPTION_ETA}")

    model, train_info = train_m4(arrays["train"], arrays["validation"], layout, B_float, device)

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED, "symbolic": info,
        "e_dim": int(arrays["train"]["e"].shape[-1]),
        "loss_weights": {"lambda_Q": LAMBDA_Q, "lambda_T": LAMBDA_T, "lambda_R": LAMBDA_R, "eta": CORRUPTION_ETA},
        "pooling": "z_bar = h_T + mean_t(g_t * r_t)",
        "base": "raw sequence + B1 generic statistics (GFE); GFE enters the outcome head only, not the gate",
        "hyperparameters_reused_from_b0": True,
        "training": train_info,
    }
    report_and_save_m4(model, arrays, device, B_float, results, RESULTS_FILE, PREDICTIONS_FILE)


def report_and_save_m4(model, arrays, device, B_float, results, results_file, predictions_file) -> None:
    """Validation always, test only when the lock is released (same rule as report_and_save)."""
    splits = ["validation"] + (["test"] if ALLOW_TEST_EVALUATION else [])
    metrics = {s: evaluate_m4(model, arrays[s], device, B_float) for s in splits}
    pd.DataFrame({
        "subject_id": np.concatenate([arrays[s]["subject_ids"] for s in splits]),
        "split": np.concatenate([[s] * len(arrays[s]["subject_ids"]) for s in splits]),
        "pmv_true": np.concatenate([metrics[s]["y_true"] for s in splits]),
        "pmv_prob": np.concatenate([metrics[s]["y_prob"] for s in splits]),
    }).to_csv(predictions_file, index=False)
    for s in splits:
        results[s] = {k: v for k, v in metrics[s].items() if k not in ("y_true", "y_prob")}
    results["test_evaluated"] = ALLOW_TEST_EVALUATION
    save_checkpoint(model, results, results_file)
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for s in splits:
        r = results[s]
        print(f"{s:<10}: AUROC={r['auroc']:.4f} AUPRC={r['auprc']:.4f} Brier={r['brier']:.4f} "
              f"(n={r['n_patients']}, pos_rate={r['positive_rate']:.2%}) | next-state acc "
              f"{r['next_state_accuracy']:.3f} | transition validity {r['transition_validity_rate']:.4f}")
    if not ALLOW_TEST_EVALUATION:
        print("test      : LOCKED (config.ALLOW_TEST_EVALUATION = False)")
    print(f"\nSaved:\n  {results_file}\n  {predictions_file}")


if __name__ == "__main__":
    main()
