"""
run_b0_raw_gru.py

B0 raw-GRU baseline for the T_STAR_HOURS-hour PMV prediction task
(paper Sec 4.1, Eq. 14-16, 21-22, 24-25; Table 2 row B0).

B0 uses only the raw, TRAIN-standardized sequence x_{i,t}, its missingness
mask m_{i,t}, and static context s_i. No alerts, states, transitions, or
dwell time (those belong to M1-M4).

Protocol
    1. Load outputs/pmv_model_data.csv and outputs/pmv_data_metadata.json.
    2. Verify the locked split hash and the frozen feature policy.
    3. Build [patient, T_STAR_HOURS, feature] tensors from x_*/m_* columns.
    4. Train with early stopping / checkpoint selection on validation AUPRC.
    5. Report VALIDATION metrics. Test metrics are computed only when
       config.ALLOW_TEST_EVALUATION is True (final locked run only).

Model (paper equations)
    x_tilde = [x; m]                       (Eq. 14)
    h_t     = GRU(x_tilde_t, h_{t-1})      (Eq. 15)
    c       = phi_s(s)                     (Eq. 16, small MLP)
    z_bar   = last hidden state            (Eq. 21, rho = last step)
    p_hat   = sigmoid(w^T [z_bar; c] + b)  (Eq. 22, linear head)
    L       = BCE + lambda_2 ||theta||^2   (Eq. 24-25; L2 via Adam weight_decay)

Outputs
    outputs/b0_results.json
    outputs/b0_predictions.csv

Run
    python run_b0_raw_gru.py
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from config import ALLOW_TEST_EVALUATION, MODEL_SEED, OUTPUT_DIR, RUN_DIR, T_STAR_HOURS

MODEL_DATA_FILE = OUTPUT_DIR / "pmv_model_data.csv"
METADATA_FILE = OUTPUT_DIR / "pmv_data_metadata.json"
RESULTS_FILE = RUN_DIR / "b0_results.json"
PREDICTIONS_FILE = RUN_DIR / "b0_predictions.csv"

# =============================================================================
# B0 CONFIGURATION -- single, fixed, documented (DECISIONS.md Sec 3)
# =============================================================================

MODEL_ID, MODEL_NAME = "B0", "Raw-GRU"
# MODEL_SEED comes from config (default 2026; ESMEL_SEED overrides it for multi-seed runs)

HIDDEN_DIM = 64
STATIC_HIDDEN_DIM = 32
NUM_GRU_LAYERS = 1
DROPOUT = 0.2

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4        # Adam's coupled weight decay == explicit L2 term lambda_2 = WEIGHT_DECAY / 2 (Eq. 24)
BATCH_SIZE = 128
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 8
EARLY_STOP_MIN_DELTA = 1e-6
GRAD_CLIP_NORM = 5.0
SELECTION_METRIC = "validation_auprc"
USE_CLASS_WEIGHTS = False  # Eq. (25) is unweighted binary cross-entropy
NUM_WORKERS = 0


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# LOAD AND VERIFY THE FROZEN DATA SPECIFICATION
# =============================================================================

def load_metadata() -> Dict:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"{METADATA_FILE} not found. Run prepare_pmv_model_data.py first.")
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    missing = {"split", "feature_policy", "preprocessing"} - set(metadata)
    if missing:
        raise ValueError(f"Metadata is missing sections: {sorted(missing)}")
    return metadata


def load_model_data() -> pd.DataFrame:
    if not MODEL_DATA_FILE.exists():
        raise FileNotFoundError(f"{MODEL_DATA_FILE} not found. Run prepare_pmv_model_data.py first.")
    return pd.read_csv(MODEL_DATA_FILE, low_memory=False)


def compute_split_hash(patient_split: pd.DataFrame) -> str:
    canonical = (patient_split[["subject_id", "pmv", "split"]].sort_values("subject_id")
                 .to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return hashlib.sha256(canonical).hexdigest()


def verify_locked_inputs(data: pd.DataFrame, metadata: Dict) -> Tuple[List[str], List[str]]:
    """Fail before training if the data do not match the locked preparation record."""
    patient_split = data[["subject_id", "pmv", "split"]].drop_duplicates()
    if patient_split["subject_id"].duplicated().any():
        raise ValueError("A subject_id maps to multiple labels or splits.")
    if compute_split_hash(patient_split) != metadata["split"]["sha256"]:
        raise ValueError("LOCKED SPLIT HASH MISMATCH -- model data and metadata do not correspond.")

    policy = metadata["feature_policy"]
    selected = policy["selected_temporal_features"]
    static_numeric = policy["static_numeric_model"]
    static_categorical = policy["static_categorical_model"]

    used = set(selected) | set(static_numeric) | set(static_categorical)
    forbidden = set(policy["forbidden_predictors"])
    if used & forbidden:
        raise ValueError(f"Forbidden predictors in feature policy: {sorted(used & forbidden)}")

    required = {f"{p}_{f}" for f in selected for p in ["x", "m"]}
    required |= {f"{p}_static_{f}" for f in static_numeric for p in ["x", "m"]}
    required |= {f"x_static_{f}" for f in static_categorical}
    if required - set(data.columns):
        raise ValueError(f"Missing model channels: {sorted(required - set(data.columns))}")

    if (data["hr"] >= T_STAR_HOURS).any():
        raise ValueError("Model data contains an hour at or beyond t* -- leakage risk.")
    return selected, static_numeric


# =============================================================================
# PATIENT TENSORS
# =============================================================================

@dataclass
class PatientArrays:
    subject_ids: np.ndarray
    labels: np.ndarray
    x: np.ndarray
    m: np.ndarray
    static: np.ndarray


class PMVTensorDataset(Dataset):
    def __init__(self, arrays: PatientArrays):
        self.arrays = arrays

    def __len__(self) -> int:
        return len(self.arrays.subject_ids)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        a = self.arrays
        return {"x": torch.from_numpy(a.x[index]), "m": torch.from_numpy(a.m[index]),
                "static": torch.from_numpy(a.static[index]),
                "label": torch.tensor(a.labels[index], dtype=torch.float32)}


def one_hot(value: str, categories: Sequence[str]) -> np.ndarray:
    value = str(value) if str(value) in categories else "UNK"
    vector = np.zeros(len(categories), dtype=np.float32)
    vector[categories.index(value)] = 1.0
    return vector


def build_patient_arrays(data: pd.DataFrame, split_name: str, selected: Sequence[str],
                         static_numeric: Sequence[str], careunit_categories: Sequence[str]) -> PatientArrays:
    """One split's patient-hour rows -> dense [patient, T_STAR_HOURS, feature] tensors."""
    part = data[data["split"].eq(split_name)]
    if part.empty:
        raise ValueError(f"Split '{split_name}' is empty.")

    x_cols, m_cols = [f"x_{f}" for f in selected], [f"m_{f}" for f in selected]
    ids, labels, xs, ms, statics = [], [], [], [], []

    for subject_id, patient in part.groupby("subject_id", sort=True):
        patient = patient.sort_values("hr")
        if patient["hr"].tolist() != list(range(T_STAR_HOURS)):
            raise ValueError(f"subject_id={subject_id} lacks the exact hour grid.")
        if patient["pmv"].nunique() != 1:
            raise ValueError(f"subject_id={subject_id} has inconsistent labels.")

        x = patient[x_cols].to_numpy(dtype=np.float32)
        m = patient[m_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(x).all() or not np.isin(m, [0.0, 1.0]).all():
            raise ValueError(f"subject_id={subject_id} has invalid temporal inputs.")

        row0 = patient.iloc[0]
        static_values = []
        for feature in static_numeric:
            static_values += [float(row0[f"x_static_{feature}"]), float(row0[f"m_static_{feature}"])]
        static_vector = np.concatenate([np.array(static_values, dtype=np.float32),
                                        one_hot(row0["x_static_first_careunit"], careunit_categories)])

        ids.append(int(subject_id)); labels.append(int(row0["pmv"]))
        xs.append(x); ms.append(m); statics.append(static_vector)

    return PatientArrays(np.asarray(ids, dtype=np.int64), np.asarray(labels, dtype=np.float32),
                         np.stack(xs), np.stack(ms), np.stack(statics).astype(np.float32))


def feature_spec(metadata: Dict) -> Tuple[List[str], List[str], List[str]]:
    """Frozen predictor lists from the metadata (checked by verify_locked_inputs)."""
    policy = metadata["feature_policy"]
    careunits = metadata["preprocessing"]["parameters"]["static_categorical"]["first_careunit"]["categories"]
    return policy["selected_temporal_features"], policy["static_numeric_model"], careunits


def base_static_dim(metadata: Dict) -> int:
    """Width of the true static context s_i (age value + mask, first_careunit one-hot)."""
    _, static_numeric, careunits = feature_spec(metadata)
    return 2 * len(static_numeric) + len(careunits)


def prepare_inputs(data: pd.DataFrame, metadata: Dict, splits: Sequence[str]) -> Dict[str, PatientArrays]:
    """B0 tensors for the requested splits (used by main and by final_5_evaluate.py)."""
    selected, static_numeric, careunits = feature_spec(metadata)
    return {s: build_patient_arrays(data, s, selected, static_numeric, careunits) for s in splits}


# =============================================================================
# B0 RAW-GRU MODEL
# =============================================================================

class B0RawGRU(nn.Module):
    def __init__(self, x_dim: int, static_dim: int, hidden_dim: int, static_hidden_dim: int,
                 dropout: float, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_size=2 * x_dim, hidden_size=hidden_dim, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.raw_dropout = nn.Dropout(dropout)
        self.static_encoder = nn.Sequential(nn.Linear(static_dim, static_hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden_dim + static_hidden_dim, 1)   # Eq. 22: linear head

    def forward(self, x: torch.Tensor, m: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(torch.cat([x, m], dim=-1))       # Eq. 14-15
        pooled = self.raw_dropout(h_n[-1])                 # Eq. 21: last hidden state
        context = self.static_encoder(static)              # Eq. 16
        return self.head(torch.cat([pooled, context], dim=-1)).squeeze(-1)  # logit of Eq. 22


# =============================================================================
# METRICS
# =============================================================================

def safe_metric(fn, y_true, y_prob):
    return float(fn(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["x"].to(device), batch["m"].to(device), batch["static"].to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch["label"].numpy())
    y_true, y_prob = np.concatenate(labels), np.concatenate(probs)
    return {"n_patients": int(len(y_true)), "positive_rate": float(y_true.mean()),
            "auroc": safe_metric(roc_auc_score, y_true, y_prob),
            "auprc": safe_metric(average_precision_score, y_true, y_prob),
            "brier": float(brier_score_loss(y_true, y_prob)),
            "y_true": y_true, "y_prob": y_prob}


# =============================================================================
# TRAINING
# =============================================================================

def make_loader(arrays: PatientArrays, shuffle: bool) -> DataLoader:
    return DataLoader(PMVTensorDataset(arrays), batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS)


def train_b0(train_arrays: PatientArrays, val_arrays: PatientArrays, device: torch.device,
             hidden_dim: int = HIDDEN_DIM) -> Tuple[nn.Module, Dict]:
    """Single training run; checkpoint selection and early stopping on validation AUPRC.
    hidden_dim differs from HIDDEN_DIM only for the parameter-matched control C4 (Sec 18)."""
    set_global_seed(MODEL_SEED)
    model = B0RawGRU(train_arrays.x.shape[-1], train_arrays.static.shape[-1], hidden_dim,
                     STATIC_HIDDEN_DIM, DROPOUT, NUM_GRU_LAYERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader, val_loader = make_loader(train_arrays, True), make_loader(val_arrays, False)
    best_auprc, best_state, patience, history = -1.0, None, 0, []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["x"].to(device), batch["m"].to(device), batch["static"].to(device))
            loss = loss_fn(logits, batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch["label"])
        epoch_loss /= len(train_arrays.subject_ids)

        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_auroc": val["auroc"], "val_auprc": val["auprc"]})
        print(f"  epoch {epoch:>3d} | train_loss {epoch_loss:.4f} | val_auroc {val['auroc']:.4f} | val_auprc {val['auprc']:.4f}")

        if val["auprc"] > best_auprc + EARLY_STOP_MIN_DELTA:
            best_auprc, patience = val["auprc"], 0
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
# SHARED REPORTING (used by B0 and B1)
# =============================================================================

def save_checkpoint(model, results: Dict, results_file) -> None:
    """Save the selected (best-validation) weights next to the results file; record hash and peak RAM."""
    path = Path(results_file).with_suffix(".pt")
    torch.save(model.state_dict(), path)
    results["checkpoint"] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    try:                                    # `resource` exists on Linux/macOS only
        import resource
        results["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:                     # Windows: peak RSS is not recorded
        results["peak_rss_mb"] = None


def report_and_save(model, arrays_by_split: Dict[str, PatientArrays], device, results: Dict,
                    results_file, predictions_file) -> None:
    """Evaluate validation always, test only if ALLOW_TEST_EVALUATION; save outputs."""
    splits = ["validation"] + (["test"] if ALLOW_TEST_EVALUATION else [])
    metrics = {s: evaluate(model, make_loader(arrays_by_split[s], False), device) for s in splits}

    pd.DataFrame({
        "subject_id": np.concatenate([arrays_by_split[s].subject_ids for s in splits]),
        "split": np.concatenate([[s] * len(arrays_by_split[s].subject_ids) for s in splits]),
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
              f"(n={r['n_patients']}, pos_rate={r['positive_rate']:.2%})")
    if not ALLOW_TEST_EVALUATION:
        print("test      : LOCKED (config.ALLOW_TEST_EVALUATION = False)")
    print(f"\nSaved:\n  {results_file}\n  {predictions_file}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("ESMEL - B0 RAW-GRU BASELINE")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()
    data = load_model_data()
    selected, static_numeric = verify_locked_inputs(data, metadata)
    careunits = feature_spec(metadata)[2]
    print(f"Temporal features ({len(selected)}): {selected}")
    print(f"Static: {static_numeric} + first_careunit ({len(careunits)} categories)")

    arrays = prepare_inputs(data, metadata, ["train", "validation", "test"])
    print(f"Patients -- " + ", ".join(f"{s}: {len(a.subject_ids)}" for s, a in arrays.items()))

    model, train_info = train_b0(arrays["train"], arrays["validation"], device)

    results = {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "seed": MODEL_SEED,
        "hyperparameters": {
            "hidden_dim": HIDDEN_DIM, "static_hidden_dim": STATIC_HIDDEN_DIM, "num_gru_layers": NUM_GRU_LAYERS,
            "dropout": DROPOUT, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
            "l2_weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE, "selection_metric": SELECTION_METRIC,
            "use_class_weights": USE_CLASS_WEIGHTS, "head": "linear (Eq. 22)",
        },
        "training": train_info,
    }
    report_and_save(model, arrays, device, results, RESULTS_FILE, PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
