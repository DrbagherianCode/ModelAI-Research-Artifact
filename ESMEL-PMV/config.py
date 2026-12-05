# config.py
#
# Central, minimal configuration shared by every B0/B1 pipeline script.
# Keeping these values in one place avoids the scripts silently drifting
# out of sync (e.g. one file using hour 23, another hour 24).

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset location
# ---------------------------------------------------------------------------
# Folder containing the per-patient CSV files (subfolders = first three digits
# of subject_id). The environment variable ESMEL_DATA_ROOT, if set, overrides
# the default path (useful for running the same code on a test subset).
DATA_ROOT = Path(os.environ.get(
    "ESMEL_DATA_ROOT",
    PROJECT_ROOT / "data",
))

# Implementation 8 (alert library v4, state machine v3, statistics in the base of M1-M4)
# writes to its own folder so the frozen 7th-implementation results in `outputs` are never
# overwritten.
OUTPUT_DIR = Path(os.environ.get("ESMEL_OUTPUT_DIR", "outputs_v4"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Multi-seed runs (DECISIONS.md Sec 18). Defaults reproduce the original
# single-seed setup exactly: seed 2026, results written to OUTPUT_DIR.
# final_1_train_models.py sets ESMEL_SEED and ESMEL_RUN_DIR per run.
# ---------------------------------------------------------------------------
MODEL_SEED = int(os.environ.get("ESMEL_SEED", "2026"))
RUN_DIR = Path(os.environ.get("ESMEL_RUN_DIR", str(OUTPUT_DIR)))
RUN_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Task definition (paper Sec 2.1 Eq. 3, Sec 3.2): index time t* = 24 hours
# after ICU admission. Only hours 0..T_STAR_HOURS-1 may be used as predictors.
# ---------------------------------------------------------------------------
T_STAR_HOURS = 24

# PMV definition (paper Sec 3.2): the initial invasive-ventilation attempt
# lasts MORE than 14 days, measured in whole hours. Episodes are NOT merged
# across gaps: any hour with invasive == 0 ends the episode (DECISIONS.md Sec 1).
PMV_THRESHOLD_HOURS = 14 * 24

# ---------------------------------------------------------------------------
# Test-set lock (DECISIONS.md Sec 5). Keep False during development: B0/B1
# then report VALIDATION results only and never compute test metrics.
# Set True only for the single, final, pre-registered evaluation run.
# ---------------------------------------------------------------------------
ALLOW_TEST_EVALUATION = True

# ---------------------------------------------------------------------------
# Final evaluation (DECISIONS.md Sec 18): the fixed seed list used for every
# model and every falsification control.
# ---------------------------------------------------------------------------
FINAL_SEEDS = list(range(2026, 2036))
