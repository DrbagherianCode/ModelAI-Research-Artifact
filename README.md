# ModelAI Research Artifact

Research-oriented reproducibility repository for temporal clinical prediction experiments using MIMIC-IV.

## Overview

This repository provides a modular, reproducible research pipeline for constructing adult ICU cohorts, engineering conventional first-12h vital sign features, evaluating physiological alerts and temporal states, and conducting incremental feature block ablation studies (M0 → M3) using XGBoost.

## Research Pipeline Overview

```text
MIMIC-IV Data (PhysioNet)
       │
       ▼
01 Build Cohort (Adult ICU stays >= 12h, first stay per subject)
       │
       ▼
02 Extract Features (First-12h vital signs: HR, MAP, RR, SpO2, Temp)
       │
       ▼
03 XGBoost Baseline (Stratified 80/20 split saved to mimic_train_test_split.csv)
       │
       ▼
04 Extract Timeseries (Hourly vital sign trajectories over 12 hours)
       │
       ▼
05 Build Alerts (NEWS2-based clinical warning component scores & persistence)
       │
       ▼
06 Build States (5-state finite state machine representation: S0–S4)
       │
       ▼
07 Patient Features (Aggregates alert_*, state_*, and traj_* feature blocks)
       │
       ▼
08 Ablation Study (M0 Baseline → M1 +Alerts → M2 +States → M3 +Trajectories)
```

## Scope

This public repository contains:

- cohort construction (`src/1_build_cohort.py`)
- temporal feature engineering (`src/2_extract_features.py`)
- conventional machine-learning baseline (`src/3_xgb_baseline.py`)
- physiological alert analysis (`src/4_extract_modelai_timeseries.py`, `src/5_build_modelai_alerts.py`)
- temporal state/trajectory features (`src/6_build_modelai_states.py`, `src/7_build_modelai_patient_features.py`)
- M0-M3 ablation framework (`src/8_modelai_ablation.py`)
- reproducibility documentation (`docs/methodology.md`)

The repository intentionally does **not** publish ModelAI's proprietary ESMEL optimization implementation, Model Cloud composition-search logic, or other patent-sensitive implementation details.

## Environment & Execution

### Installation

```bash
git clone https://github.com/DrbagherianCode/ModelAI-Research-Artifact.git
cd ModelAI-Research-Artifact
pip install -r requirements.txt
```

### Execution Sequence

Place the required MIMIC-IV compressed tables (`patients.csv.gz`, `admissions.csv.gz`, `icustays.csv.gz`, `chartevents.csv.gz`) inside `src/data/` (or `data/`). Then execute the scripts from the repository root in numerical order:

```bash
python src/1_build_cohort.py
python src/2_extract_features.py
python src/3_xgb_baseline.py
python src/4_extract_modelai_timeseries.py
python src/5_build_modelai_alerts.py
python src/6_build_modelai_states.py
python src/7_build_modelai_patient_features.py
python src/7b_check_modelai_nan.py
python src/8_modelai_ablation.py
```

## Benchmark Ablation Framework

The ablation framework evaluates incremental feature blocks on the frozen 80/20 train/test split:

| Model | Feature Block Included | Key Features | Verified Reference Metric |
| --- | --- | --- | --- |
| **M0** | Baseline Vital Sign Stats | Min/Max/Mean/Std/Last for 5 vital signs + Age/Gender | ROC-AUC ≈ 0.7994, AP ≈ 0.3819 |
| **M1** | M0 + Expert Alerts (`alert_*`) | Active alert counts, NEWS2 component scores, persistence | Step 8 Output |
| **M2** | M1 + Temporal States (`state_*`) | Hours in S0–S4, state max/final/mean | Step 8 Output |
| **M3** | M2 + Trajectory Summaries (`traj_*`) | State slope, state delta, transition dynamics | Step 8 Output |

*Note: Verified reference metrics correspond to frozen split evaluation reported in `src/3_xgb_baseline.py` and `src/8_modelai_ablation.py`.*

## Data Access & Compliance

MIMIC-IV data are **not distributed** in this repository. Researchers must obtain access through [PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/) and comply with the applicable Data Use Agreement (DUA).

No raw patient-level MIMIC-IV data or derived patient-level datasets are included in this public repository.

## Citation

If you use this research artifact or benchmark code in your work, please cite:

```bibtex
@misc{bagherian2026modelai,
  author       = {Bagherian Kasgari, Abbas},
  title        = {ModelAI Research Artifact: Temporal Clinical Intelligence Benchmark on MIMIC-IV},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub Repository},
  howpublished = {\url{https://github.com/DrbagherianCode/ModelAI-Research-Artifact}}
}
```

## Research Status & Disclaimer

This is a research artifact, not a clinically validated medical decision system. Before publication or clinical interpretation, researchers should independently verify temporal leakage controls, patient-level splitting, feature availability, calibration, confidence intervals, and external validation.

## Relationship to ModelAI Research

The public artifact demonstrates the non-proprietary temporal research infrastructure underlying the experiments. Proprietary ModelAI/ESMEL mechanisms are maintained separately in a private research repository.
