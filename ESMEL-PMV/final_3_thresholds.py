"""
final_3_thresholds.py

Fixes the operating thresholds of every ladder model and seed on that seed's VALIDATION
predictions (DECISIONS Sec 18.3). A patient is predicted positive when p >= threshold.

    spec90  smallest threshold with validation specificity >= 0.90
    sens80  largest threshold with validation sensitivity >= 0.80
    f1max   threshold with the highest validation F1 (smallest such threshold on ties)

Input   outputs/final_runs/seed_<s>/<model>_predictions.csv   (validation rows only)
Output  outputs/final_runs/thresholds.json
Run     python final_3_thresholds.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import FINAL_SEEDS, OUTPUT_DIR

FINAL_DIR = OUTPUT_DIR / "final_runs"
LADDER_PREFIX = {"B0": "b0", "B1": "b1", "M1": "m1", "M2": "m2", "M3": "m3", "M4": "m4"}


def operating_thresholds(y: np.ndarray, p: np.ndarray) -> dict:
    candidates = np.unique(p)                                            # ascending
    positive = p[None, :] >= candidates[:, None]                         # [thresholds, patients]
    tp = (positive & (y == 1)).sum(1)
    fp = (positive & (y == 0)).sum(1)
    sensitivity = tp / (y == 1).sum()
    specificity = 1 - fp / (y == 0).sum()
    f1 = 2 * tp / np.maximum(2 * tp + fp + ((y == 1).sum() - tp), 1)
    return {"spec90": float(candidates[np.flatnonzero(specificity >= 0.90)[0]]),
            "sens80": float(candidates[np.flatnonzero(sensitivity >= 0.80)[-1]]),
            "f1max": float(candidates[int(np.argmax(f1))])}


def main() -> None:
    thresholds = {}
    for model, prefix in LADDER_PREFIX.items():
        thresholds[model] = {}
        for seed in FINAL_SEEDS:
            pred = pd.read_csv(FINAL_DIR / f"seed_{seed}" / f"{prefix}_predictions.csv")
            if set(pred["split"]) != {"validation"}:
                raise ValueError("Threshold selection must use validation predictions only.")
            thresholds[model][str(seed)] = operating_thresholds(pred["pmv_true"].to_numpy().astype(int),
                                                                pred["pmv_prob"].to_numpy())
    with open(FINAL_DIR / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump({"source": "validation predictions of each seed's selected checkpoint",
                   "rule": "positive if p >= threshold", "thresholds": thresholds}, f, indent=2)
    print(f"Saved {FINAL_DIR / 'thresholds.json'} ({len(LADDER_PREFIX)} models x {len(FINAL_SEEDS)} seeds)")


if __name__ == "__main__":
    main()
