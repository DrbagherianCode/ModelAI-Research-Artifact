"""
final_1_train_models.py

Trains every ladder model (B0, B1, M1-M4) and every falsification control (C1-C4)
once per fixed seed (config.FINAL_SEEDS), each run in its own process, exactly as the
single-model scripts do (train split for fitting, validation AUPRC for the checkpoint;
the test lock stays on). DECISIONS Sec 18.2.

Output per run: <OUTPUT_DIR>/final_runs/seed_<s>/<model>_results.json, _predictions.csv
(validation only) and _results.pt (selected weights). A summary manifest lists every run
with its wall time, validation metrics and checkpoint hash.

A run whose results already exist (with checkpoint) is skipped, so the script can be
resumed. A failed run is retried once; if it fails again the script stops (Sec 18.2).

Run
    python final_1_train_models.py
Output
    outputs/final_runs/run_manifest.csv
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from config import FINAL_SEEDS, OUTPUT_DIR

LADDER = {"B0": ("run_b0_raw_gru.py", "b0"), "B1": ("run_b1_raw_gru_gfe.py", "b1"),
          "M1": ("run_m1_raw_gru_alerts.py", "m1"), "M2": ("run_m2_raw_gru_states.py", "m2"),
          "M3": ("run_m3_raw_gru_esmel_concat.py", "m3"), "M4": ("run_m4_esmel_gated.py", "m4")}
CONTROLS = ["C1_permuted_alerts", "C2_shuffled_states", "C3_random_automaton", "C4_param_matched"]
FINAL_DIR = OUTPUT_DIR / "final_runs"
HERE = Path(__file__).resolve().parent


def run_spec(model: str):
    """(command, results-file prefix) for one model or control."""
    if model in LADDER:
        script, prefix = LADDER[model]
        return [sys.executable, str(HERE / script)], prefix
    return [sys.executable, str(HERE / "final_2_controls.py"), model], model


def run_once(model: str, seed: int) -> dict:
    command, prefix = run_spec(model)
    run_dir = FINAL_DIR / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results_file = run_dir / f"{prefix}_results.json"
    if not (results_file.exists() and results_file.with_suffix(".pt").exists()):
        env = dict(os.environ, ESMEL_SEED=str(seed), ESMEL_RUN_DIR=str(run_dir))
        for attempt in (1, 2):
            start = time.time()
            with open(run_dir / f"{prefix}.log", "w") as log:
                code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
            if code == 0:
                (run_dir / f"{prefix}.time").write_text(f"{time.time() - start:.1f}")
                break
            print(f"  {model} seed {seed} failed (attempt {attempt}); see {run_dir / (prefix + '.log')}")
        else:
            raise SystemExit(f"STOP: {model} seed {seed} failed twice (DECISIONS Sec 18.2).")
    r = json.loads(results_file.read_text())
    if r.get("test_evaluated") or "test" in r or r["seed"] != seed:
        raise SystemExit(f"STOP: {results_file} violates the test lock or has the wrong seed.")
    seconds = float((run_dir / f"{prefix}.time").read_text()) if (run_dir / f"{prefix}.time").exists() else None
    return {"model": model, "seed": seed, "results_file": str(results_file.relative_to(OUTPUT_DIR)),
            "checkpoint_sha256": r["checkpoint"]["sha256"], "train_seconds": seconds,
            "peak_rss_mb": r.get("peak_rss_mb"), "epochs_run": r["training"]["epochs_run"],
            "val_auroc": r["validation"]["auroc"], "val_auprc": r["validation"]["auprc"],
            "val_brier": r["validation"]["brier"]}


def main() -> None:
    models = list(LADDER) + CONTROLS
    rows = []
    for seed in FINAL_SEEDS:
        for model in models:
            row = run_once(model, seed)
            rows.append(row)
            print(f"{model:<20} seed {seed}: val AUROC {row['val_auroc']:.4f} AUPRC {row['val_auprc']:.4f}")
    manifest = pd.DataFrame(rows)
    manifest.to_csv(FINAL_DIR / "run_manifest.csv", index=False)
    print(f"\n{len(rows)} runs complete. Manifest: {FINAL_DIR / 'run_manifest.csv'}")


if __name__ == "__main__":
    main()
