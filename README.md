# ModelAI Research Artifact

Research-oriented reproducibility repository for temporal clinical prediction
experiments using MIMIC-IV.

## Scope

This public repository contains:

- cohort construction
- temporal feature engineering
- conventional machine-learning baseline
- physiological alert analysis
- temporal state/trajectory features
- M0-M3 ablation framework
- reproducibility documentation

The repository intentionally does **not** publish ModelAI's proprietary ESMEL
optimization implementation, Model Cloud composition-search logic, or other
patent-sensitive implementation details.

## Data

MIMIC-IV is not distributed with this repository. Researchers must obtain access
through PhysioNet and comply with the applicable data use agreement.

No patient-level MIMIC-IV data or derived patient-level datasets are included.

## Research status

This is a research artifact, not a clinically validated medical system.

Before publication, researchers should independently verify:

- temporal leakage controls
- patient-level splitting
- feature availability at prediction time
- calibration
- confidence intervals
- statistical significance
- external validation

## Reproducibility

See `docs/methodology.md` and the individual scripts in `src/`.

## Relationship to ModelAI research

The public artifact demonstrates the non-proprietary temporal research
infrastructure underlying the experiments. Proprietary ModelAI/ESMEL mechanisms
are maintained separately in a private research repository.
