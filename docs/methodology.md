# Methodology

## Cohort

The current implementation builds an adult ICU mortality cohort, requires at least 12 hours of ICU duration, and retains the first ICU stay per subject.

## Prediction boundary

The current pipeline defines the prediction time as 12 hours after ICU admission. Conventional features and ModelAI temporal features are intended to use information available within the first 12 hours.

## Outcome

The outcome variable is derived from MIMIC-IV `hospital_expire_flag` and stored as `mortality`.

## Model comparison

The baseline uses conventional first-12-hour features and XGBoost. The ModelAI extension adds three feature blocks: expert alerts, temporal states, and trajectory summaries. The ablation sequence is M0 → M1 → M2 → M3.

## Interpretation

Performance differences should be interpreted as evidence about incremental predictive value of the engineered feature blocks, not as proof of clinical utility or causal effectiveness.
