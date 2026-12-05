# B0/B1 Methodological Decision Record

Every free choice the paper leaves open is documented here with its
reasoning. Sections 1-6 were revised in the 2026-09-23 correction round
(see Sec 13 for the change log and the consequences for M1-M4).

---

## 1. PMV cohort and label -- REVISED 2026-09-23

**Prediction time:** end of ICU hour 23 (t* = 24 h after ICU admission,
paper Eq. 3). Predictors: hours 0..23 only.

**Target episode:** the FIRST contiguous run of `invasive == 1`.
**Gap rule (fixed by the PI):** gaps are NOT merged. Any hour with
`invasive == 0` ends the episode, even if ventilation resumes later; a
later re-intubation is a new episode and is ignored.

**Landmark eligibility (information up to hour 23 only):**
1. the first invasive episode starts at or before hour 23;
2. it is still active at hour 23;
3. at hour 23 the patient is alive, still in the ICU, and not discharged
   (`death_outcome`, `icuouttime_outcome`, `discharge_outcome` all 0).

**Label:**
- PMV = 1 if the first episode lasts > 336 h, regardless of later events.
- PMV = 0 if it ends within <= 336 h by extubation (`end_reason = extubation`).
- PMV = 0 if it ends within <= 336 h at or after death
  (`end_reason = death`). Reasoning: the paper's target is whether the
  initial attempt *lasts more than 14 days*; an attempt ended by death
  did not. Excluding these patients (previous rule) selected the cohort on
  post-index survival. This rule is also robust to the coarse (midnight)
  state-linked death timestamps, because death just before or just after
  the end of the episode gives the same label.
- EXCLUDED (censored) if it ends within <= 336 h at ICU exit or hospital
  discharge without death: the true duration is unknowable from this
  dataset. Counts are reported in `pmv_labels_summary.json`.

**Pre-specified sensitivity analysis:** `end_reason` is carried into the
model data. The trained models are re-evaluated with `end_reason == death`
patients removed (reproducing the previous exclusion rule) -- no retraining
and no re-splitting.

**Known limitation:** the dataset sets ventilation flags to 0 at hr 0, so
episodes of patients ventilated at admission start at hr 1 and are one hour
shorter (only matters within one hour of the 336 h threshold).

---

## 2. Data cleaning and missing-value strategy -- REVISED 2026-09-23

**Fixed, data-independent cleaning (applied per patient before any fitting):**
1. **GCS under intubation.** `gcs_verbal == 0` is the dataset's code for
   "No Response-ETT"; in those hours MIMIC sets `gcs` to 15. A binary
   channel `ett` (1 = intubated verbal response) is created from
   `gcs_verbal`; `gcs_verbal` and `gcs` are set to missing in ETT hours.
   `gcs_motor` and `gcs_eyes` are kept. `gcs_unable` is never used: it is
   a copy of `gcs_eyes` (dataset bug).
2. **hr-0 support flags.** `invasive`, `noninvasive`, `highflow` at hr 0 are
   set to missing (the dataset forces them to 0 there).
3. **Plausibility.** Values outside broad fixed physical ranges
   (`PLAUSIBLE_RANGES` in `prepare_pmv_model_data.py`) are set to missing.
   The ranges remove unit/entry errors only; they are not clinical
   thresholds and were not tuned on data. Removed counts are recorded
   per split in the metadata.

**Representation (paper Eq. 14, unchanged):** TRAIN-only z-score for
numeric channels; missing -> 0 in standardized space plus a 0/1 mask;
binary channels keep 0/1 plus mask; static numeric value plus mask;
categorical -> TRAIN vocabulary with `UNK`. Forward-fill and interpolation
are not used (they fabricate or back-propagate values). Features with
TRAIN missingness >= 0.98 are dropped (TRAIN-only decision).

---

## 3. B0 hyperparameters -- REVISED 2026-09-23

| Hyperparameter | Value | Source |
|---|---|---|
| GRU hidden dim / layers | 64 / 1 | IMPLEMENTATION CHOICE |
| Static encoder | Linear(static_dim, 32) + ReLU + dropout | IMPLEMENTATION CHOICE (phi_s, Eq. 16) |
| Pooling rho | last hidden state | IMPLEMENTATION CHOICE (Eq. 21 unspecified) |
| Prediction head | **linear**: sigmoid(w^T[z_bar; c] + b) | **PAPER-SPECIFIED** (Eq. 22) |
| Dropout | 0.2 | IMPLEMENTATION CHOICE |
| Loss | unweighted BCE | **PAPER-SPECIFIED** (Eq. 25) |
| Regularization | **Adam with coupled weight decay 1e-4** = explicit L2 term with lambda_2 = 5e-5 | **PAPER-SPECIFIED form** (Eq. 24); value is an implementation choice |
| Optimizer / lr | Adam / 1e-3 | IMPLEMENTATION CHOICE |
| Batch size / max epochs / patience | 128 / 50 / 8 | IMPLEMENTATION CHOICE |
| Selection metric | validation AUPRC | DATASET-DERIVED (minority class) |
| Seed | 2026, cuDNN deterministic | IMPLEMENTATION CHOICE |

The same head and optimizer must be used by every model in the ladder.

---

## 4. Static predictors -- REVISED 2026-09-23

Static predictors: `age_at_admission` and `first_careunit`.

- `age_at_admission = anchor_age + (year(intime) - anchor_year)`.
  `anchor_age` alone is age in the de-identification anchor year.
- `height_inch` is **removed**: it has no charting timestamp and its
  missingness tracks ICU length of stay in the inspected subset (74 %
  missing for stays < 1 d vs 29 % for > 3 d), so its mask could carry
  future information.
- `pbw_kg` stays excluded (derived from height and sex; same timing issue).

---

## 5. Leakage exclusions and test lock -- REVISED 2026-09-23

Never read into the predictor table: `death_outcome`, `icuouttime_outcome`,
`discharge_outcome`, `los`, `outtime`, `sepsis3`, `sofa_24hours`,
`elixhauser_vanwalraven`, `gcs_unable`. Fairness fields (`gender`, `race`,
`marital_status`, `insurance`) are audit-only. Both prepare and training
scripts fail if any forbidden variable enters `x_`/`m_` channels.

**Test lock:** `config.ALLOW_TEST_EVALUATION = False` during development;
B0/B1 then compute validation metrics only. It is set to True once, for the
final pre-registered run. Test metrics printed by earlier versions of the
pipeline were on a different (now superseded) cohort and split; this is
disclosed rather than hidden.

---

## 6. B1 -- generic temporal feature engineering

**Unchanged in design.** Same predictor variables and same backbone,
hyperparameters, seed, split and training loop as B0. Per patient and per
selected feature, over the full hr 0..23 window: mean, min, max (>= 1
observation), std, least-squares slope, last-minus-first delta (>= 2
observations), missingness fraction, and the computability masks
`has_any`, `has_pair`. Statistics are computed from the cleaned
`raw_<feature>` values (Sec 2), so implausible values and hr-0 support
flags no longer distort them. The six continuous statistics are z-scored
with TRAIN-only parameters; the vector (9 x n_features) is concatenated
onto B0's static input. The paper's "rolling" statistics are implemented as
one full-window summary (the window is only 24 h); this is an
implementation choice.

---

## 7. M1 -- Clinical Alert Library (FROZEN) and architecture

**Frozen alert set (14 of 18 candidates independently reviewed against
published literature; thresholds are not implementation choices -- each is
traceable to a cited source):**

| ID | Alert | Rule | Variable(s) | Source |
|---|---|---|---|---|
| A1 | Hypoxemia | SpO2<=91% OR PaO2<60mmHg | spo2, pO2 | RCP 2017 (NEWS2) |
| A2 | Severe hypoxemia | P/F<=200 (pref.) else S/F<=235 | pO2, set_fio2, spo2 | Berlin 2012 (JAMA); Rice 2007 (Chest) |
| A3 | Hypercapnia/acidosis | PaCO2>45 AND pH<7.35 | pCO2, pH | Rochwerg 2017 (ERJ) |
| A6 | Tachypnea | RR>=25/min | total_rr, rr | RCP 2017 (NEWS2) |
| A7 | Hemodynamic instability | vasopressor=1 OR MAP<65 | vasopressor, mbp/mbp_ni | Evans 2021 (SSC) |
| A8 | Renal support | crrt=1 | crrt | direct flag |
| A9 | Neurologic impairment | GCS<=8 | gcs, gcs_unable | Carney 2017 (BTF) |
| A11 | Escalating support | level(t)>level(t-1); 0<HFNC<NIV<INV | invasive, noninvasive, highflow | definitional |
| A12 | De-escalation readiness | level down AND FiO2<=0.5 AND PEEP<=8 AND vaso=0 AND SpO2>=90 | + set_fio2, peep, vasopressor, spo2 | MacIntyre 2001 (Chest) |
| A14 | Data uncertainty | logic-only | multiple | dataset logic |
| A15 | Tachycardia | HR>90 | heart_rate | Bone 1992 (SIRS) |
| A16 | Fever/Hypothermia | Temp>38 or <36 | temperature | Bone 1992 (SIRS) |
| A17 | Non-protective tidal volume | TV/PBW>8mL/kg | total_tv, pbw_kg | ARDSNet 2000 |
| A18 | Metabolic acidosis | bicarbonate<22mEq/L | calculated_bicarbonate | K/DOQI |

**Excluded (not implemented):** A4, A5, A10, A13 -- no published threshold
exists (A4, A13), the literature-defined variable is absent from the
dataset (A5, Pplat vs. Ppeak), or causal timing is unverified (A10).

**Prerequisite data-preparation change:** `prepare_pmv_model_data.py` now
additionally preserves `raw_gcs_unable` (time-varying) and
`raw_static_pbw_kg` (static) -- needed for A9 and A17 respectively. These
are alert-support values only: they are never fed through B0/B1's
feature-selection or standardization, so B0's and B1's predictor sets,
split hash, and prior results are unaffected by this addition.

**Alert representation (Eq. 4):** three-valued per hour --
`1.0`=fired, `0.0`=not fired, unknown when required inputs are missing.
Per Eq. 6, every alert at hour `t` uses only `raw_<feature>` values at or
before `t` (already guaranteed by the existing hour-0..T*-1 restriction).
A9 never substitutes a proxy score when GCS is missing (including when
`gcs_unable`=1) -- it returns unknown, as approved.

**Architectural fusion point (IMPLEMENTATION DECISION -- paper specifies
alerts must be embedded, Eq. 17, and unknown must be embedded separately
from zero, Sec 4.2, but not the exact scheme):** each alert contributes
two channels -- a fired-value channel (0/1, zero-filled when unknown) and
a known-mask channel (1=known, 0=unknown) -- mirroring the same
value+mask convention already used for `x`/`m` throughout B0/B1. Because
alerts are per-timestep (unlike B1's patient-level GFE vector), they are
concatenated into the GRU's per-timestep input: value channels extend `x`,
mask channels extend `m`, keeping `x` and `m` symmetric so `B0RawGRU` is
reused completely unmodified (`GRU input = cat([x,m])`, sized `2*x_dim`).
This is plain concatenation, not gated residual fusion (Eq. 18-20), which
Table 2 reserves for M4 only.

**Everything else unchanged from B0:** PMV landmark cohort, labels, split,
0-23h window, leakage exclusions, TRAIN-only preprocessing, static-feature
policy, GRU hyperparameters, training protocol, single model seed (2026).
M1 does NOT inherit B1's generic-feature-engineering vector -- Table 2
treats B1 and M1 as separate, parallel ladder rungs off of B0, not a
cumulative stack.

---

## 8. M2 -- Expert State Machine (FROZEN) and architecture

**States Q (PAPER-SPECIFIED base: Fig. 2 / Table 5; used directly, not
redesigned in count):** q0 (stable/low support), q1 (respiratory
compromise, support level 0), q2 (HFNC/NIV), q3 (invasive ventilation),
q4 (recovery/weaning), q5 (severe deterioration/organ burden), q_unknown
(insufficient evidence). Integer IDs 0-6 respectively.

**ψ inputs:** intervention level (0-3, from `invasive`/`noninvasive`/
`highflow`, never missing) plus alerts A1, A3, A6, A7, A8, A9, A12, A14
(8 of the 14 frozen alerts; A2/A11/A15-A18 not used -- A11 is superseded
by reading level directly, which is strictly more informative than its
boolean summary).

**δ (fully deterministic, all NEWLY REASONED design, built only on
already-cited alert evidence -- see chat record for full derivation):**
- `base` = q3 if level=3; q2 if level in {1,2}; q1 if level=0 and
  (A1 or A3 or A6); else q0. Resolves the q1/q2 overlap by partitioning
  on level first.
- q4 ENTRY: level decreases this hour AND A12 fires this hour.
  PERSISTENCE: `q_prev==q4` AND not escalating (level<=level_prev) AND
  none of A1/A3/A6 newly active. A12's own "actively decreasing" gate is
  used only for entry, not persistence, to avoid collapsing q4 the
  moment support merely plateaus.
- q5 overlay: A7 or A8 or A9 active, overriding base and q4 (severe
  organ/hemodynamic burden takes priority over a support-level reading
  or a recovery signal). Recomputed fresh every hour -- exits
  automatically once none of A7/A8/A9 fire (symmetric entry/exit,
  makes δ total with no dangling state).
- q_unknown: A14 fires, overriding everything (**PAPER-SPECIFIED**,
  Table 4: A14 "routes to q_unknown").
- Priority order (highest first): q_unknown > q5 > q4 > base.
- Multi-level jumps use only the current hour's level directly (no
  invented intermediate-state pass-through), consistent with sigma_t
  being a single-hour symbol (Eq. 8).
- Individually-unknown alerts (not covered by A14's own composite
  trigger) are treated as not-fired for state computation, extending the
  existing "missing component -> cannot confirm" convention already used
  by A11/A12.
- No persistence/history window beyond `q_prev` and `level_prev` is
  needed anywhere -- consistent with Eq. 9's memoryless-in-sigma_t
  recursive form.

**Q_terminal = empty set** (no absorbing state) -- a fixed 24-hour window
does not need one, and forcing one risks conflating with outcome
information or blocking the required backward/recovery transitions.

**E_Q embedding (IMPLEMENTATION DECISION satisfying Eq. 17's "trainable
embedding" requirement):** one-hot(q_t) over the 7 states, concatenated
into the GRU's per-timestep input -- value channels extend `x`, a
constant-1 mask (state is always defined) extends `m`. A one-hot vector
multiplied by the GRU's own input weight matrix is mathematically
identical to a learnable embedding lookup, so `B0RawGRU` is reused
completely unmodified -- the same reuse pattern as B1 (widened static)
and M1 (widened x/m with alert channels). Plain concatenation, not gated
residual fusion (Eq. 18-20, M4-only per Table 2).

**Everything else unchanged from B0:** PMV landmark cohort, labels,
split, 0-23h window, leakage exclusions, TRAIN-only preprocessing,
static-feature policy, GRU hyperparameters, training protocol, single
model seed (2026). M2 does NOT include tau (transition identity), ell
(dwell time), B1's generic features, or M4's gated/topology losses.

---

## 9. M3 -- Full concatenation (A + Q + tau + ell) -- OBSOLETE, superseded by Sec 16

**Definition (PAPER-SPECIFIED, Table 2 row M3, "Feature-level ESMEL"):**
Z_i = {x, m, a, q, tau, ell} (Eq. 12), plain concatenation only (gated
fusion is M4-only, Table 2).

**tau (Eq. 10):** the pair (q_{t-1}, q_t). Since q_t is already carried by
Q's own channels (M2), only q_{t-1} is new information -- encoded as
one-hot(q_{t-1}) (7 dims), unknown/masked at t=0. IMPLEMENTATION DECISION,
avoids a redundant 49-way joint encoding.

**ell (Eq. 11):** consecutive hours in the current state, computed
directly from the q trace (`state_machine.compute_dwell_time`). Always
defined (never missing). Encoded as TRAIN-only z-score (same convention
as B1's GFE stats) -- IMPLEMENTATION DECISION.

**Channel layout added to [x;m]:** A=14, Q=7, tau=7, ell=1 value-width
each (matching mask width) -- x and m each grow by 29 (58 new numbers per
patient-hour across x+m combined). Verified in `run_m3_raw_gru_full_concat.py`:
x_dim = B0's base + 29.

**Everything else unchanged from B0/M1/M2:** landmark cohort, labels,
split, 0-23h window, leakage exclusions, TRAIN-only preprocessing,
static-feature policy, GRU hyperparameters, seed, evaluation scope. M3
excludes gated fusion, next-state head/loss, topology loss, and robustness
loss -- all M4-only (Table 2, Eq. 18-20, 23, 26-28).

---

## 10. M4 prerequisites -- OBSOLETE, superseded by Sec 17

**Corrected pre-existing bug found during prerequisite work:** exhaustive
adjacency enumeration (below) revealed `q4 -> q0` was unreachable under
the M2/M3 transition rule -- once in q4, a patient could never fully
graduate back to q0 even at level=0 with no active deterioration, because
`persist_q4` did not check level. Fixed: `persist_q4` now additionally
requires `lvl_t > 0`; at level=0 with no escalation/fresh deterioration,
the patient falls through to `base_state` (=q0). Verified by full
regression (all prior B0/B1/M1/M2/M3 synthetic runs unaffected) plus a
new explicit q4->q0 test case in `test_state_machine.py`. This is a
genuine correction to a previously-frozen rule, made because the M4
topology loss (Eq. 27) requires a correct, dead-end-free adjacency
matrix -- not a redesign of the state space itself.

**Adjacency matrix B (Eq. 27):** derived by exhaustively enumerating
`_transition_step` (the FSM's core logic, extracted as a pure function
from `compute_state_trace` with a verified behavior-preserving regression
test) over all 4x4x2^8=4,096 possible inputs per source state.
Deterministic, uses zero patient data (no leakage risk). Implemented as
`state_machine.compute_adjacency_matrix()`.

**Embedding pipeline e_t = [E_A; E_Q; E_tau; phi_ell] (Eq. 17-18):**
reuses M3's exact 58-wide (29+29 value/mask) concatenated vector as the
raw input to a single learnable `W_e` (Linear(58, HIDDEN_DIM)), matching
the paper's embed-then-project structure. No change to M1/M2/M3's channel
definitions.

**Gate inputs (Eq. 19):** `c_t` is the same patient-level static context
`c_i` (Eq. 16) already computed once by B0's static encoder, broadcast
across all hours -- the paper's use of a `t` subscript here does not imply
time-varying static context (Eq. 16 defines `c_i` per-patient only).
Confirmed the paper concatenates `c_i` a SECOND time at the final
prediction step (Eq. 22) even though it already entered the gate (Eq. 19)
-- this is paper-specified, not a redundancy to remove.

**Next-state head (Eq. 23, 26):** requires the GRU's full per-timestep
hidden sequence (already available from `nn.GRU`, currently discarded by
`B0RawGRU.forward`) -- a new model class is required for M4 (cannot reuse
`B0RawGRU` unmodified, unlike M1-M3). Target exclusion of `q_unknown` at
`t+1` (Eq. 26's indicator) is paper-specified. Loop bound t=0..T*-2 stays
fully within the approved 0-23h window -- no new leakage.

**Loss weights lambda_Q, lambda_T, lambda_R (Eq. 24) -- IMPLEMENTATION
DECISION, not literature-derived (pure ML hyperparameters, no clinical
content):** fixed a priori at 0.5 each (moderate auxiliary-loss weight,
standard multi-task practice: meaningful but not dominant relative to the
primary BCE loss). **lambda_2** (L2 weight decay) reuses the ALREADY
APPROVED `WEIGHT_DECAY=1e-4` already implemented via AdamW -- no new
mechanism needed. None of these are tuned on any data split.

**Corruption mechanism C_eta (Eq. 28) -- IMPLEMENTATION DECISION:**
operates on the already-assembled 58-wide symbolic embedding vector e_t
(not on raw alerts/states, which would risk internally-inconsistent
corrupted combinations against uncorrupted raw x). Each value channel is
independently zeroed with probability eta=0.1 (its paired mask channel
zeroed to match), a standard, modest noise-injection rate. Fixed a
priori, not tuned on any data split.

**File-structure prerequisite (planning only, not yet built):** M4
requires a new model class (gated fusion + next-state head) and a new
training loop (loss differs from `train_b0`) -- B0's data loading, tensor
construction, and evaluation remain reusable unchanged.

**Integrity check performed:** none of the above (adjacency B, lambda
weights, eta) were derived from or tuned against train, validation, or
test data -- B is a pure enumeration over `_transition_step`'s logic;
lambda/eta are fixed a priori by reasoning alone.

---

## 11. M4 -- Gated fusion, topology, and robustness -- OBSOLETE, superseded by Sec 17

**Architecture (PAPER-SPECIFIED, Eq. 14-23):** new model class `M4GatedGRU`
required (unlike M1-M3, `B0RawGRU` cannot be reused unmodified -- gating
needs the GRU's full per-timestep sequence, which B0RawGRU discards).
`e_t` reuses M3's exact 58-wide channel set unmodified, fed through a new
`W_e: Linear(58,64)`; gate `W_g: Linear(160,64)` per Eq. 19 (`h_t,r_t,c_i`
concatenated); `z_t = h_t + g_t*r_t` (Eq. 20); pooling `rho` = last
timestep (same convention as B0); `c_i` correctly used twice (gate +
final head, both paper-specified). Next-state head: `Linear(64,7)`
applied to every `z_t` (Eq. 23).

**Loss (Eq. 24-28):** `L = L_y + 0.5*L_Q + 0.5*L_T + 1.0*L_R` (+L2 via
AdamW's existing `WEIGHT_DECAY`). `L_Q` excludes `q_unknown` targets
(Eq. 26, paper-specified). `L_T` uses `state_machine.compute_adjacency_matrix()`
gated on the actual current state. `L_R` corrupts the assembled `e_t`
(not raw alerts/states) at eta=0.1 per-unit, paired value+mask.

**Important honest finding (not a code defect):** after the q4->q0 fix
(Sec 10), the adjacency matrix is **fully connected** (0 of 49 transitions
forbidden) -- a correct consequence of the already-frozen FSM design
(severity overlay can trigger from any state; multi-level jumps and
q4->q0 are all intentionally allowed). This means `L_T` is currently
near-vacuous (~0 regardless of predictions) under the present automaton.
This is disclosed rather than "fixed" by retroactively tightening the
frozen FSM to manufacture forbidden transitions -- that would bias the
clinical model to suit the loss function, which is not acceptable. Worth
revisiting only if a future, independently-motivated FSM refinement
naturally introduces real constraints.

**Files:** `m4_model.py` (new model class), `run_m4_gated_topology.py`
(new training loop -- `train_b0` not reused, since M4's loss/forward
signature genuinely differ; B0's data loading, tensor construction, and
metric functions ARE reused unmodified), `test_m4.py` (unit tests).

---

## 12. Deferred to the comparison-ladder stage (not implemented in B0)

Per the roadmap and the approved review, the following are intentionally
absent from the current B0 run and will be (re)built once B1/M1-M4 exist,
so the evaluation machinery can be shared rather than duplicated per model:

- hyperparameter grid search
- five-seed retraining and mean +/- SD reporting
- patient-level bootstrap confidence intervals
- probability ensembling across seeds
- expected calibration error (ECE) / extensive calibration analysis
- fixed-sensitivity / fixed-specificity operating-point thresholds
- inference latency and peak-RAM benchmarking
- the full B0-B1-M1-M4 comparison-ladder report (Table 2/3 of the paper)

---

## 13. Correction round 2026-09-23 -- change log and downstream consequences

**Changed:** PMV death/terminal rule (Sec 1); landmark alive-and-in-ICU
check (Sec 1); explicit no-merge gap rule (Sec 1); `ett` recoding and GCS
handling, hr-0 flag masking, plausibility ranges (Sec 2); linear head and
Adam+L2 (Sec 3); `height_inch` removed, `age_at_admission` (Sec 4);
`gcs_unable`/`outtime` added to exclusions and test lock (Sec 5); dataset
file-list fingerprint and `pmv_labels.csv` hash recorded in the outputs.

**Everything upstream of training was regenerated** (labels, cohort, split,
split hash, preprocessing parameters). All earlier B0/B1/M1-M4 numbers are
obsolete.

**Consequences for M1-M4 (sections 7-11 are NOT yet updated and must be
revisited before those models are re-run):**
- A9 must use the `ett` channel instead of `gcs_unable` (which is a copy of
  `gcs_eyes`). `raw_gcs_unable` is no longer produced by
  `prepare_pmv_model_data.py`.
- A17 uses `raw_static_pbw_kg`; its known/unknown mask inherits the
  height-timing problem of Sec 4 and must be reassessed.
- A11/A12 and the state machine must treat hr-0 support level as unknown
  (`raw_invasive` etc. are now NaN at hr 0).
- M1-M3 inherit the linear head and Adam+L2 automatically through
  `B0RawGRU`/`train_b0`; M4 (`m4_model.py`, `run_m4_gated_topology.py`)
  must be aligned to the same head form and optimizer.

---

## 14. M1 -- alert library v3 and injection (2026-09-23; supersedes Sec 7)

**Alert library:** v3, 13 physiological alerts (project doc
`ESMEL_M1_alert_library_v1.md`). Treatment status, support intensity,
transitions, readiness and missingness logic are NOT alerts; they belong to
u(t), delta/tau and psi (M2). The Sec 7 alert set (A1-A18 with gcs_unable,
pbw_kg, bicarbonate, SIRS HR>90) is obsolete.

**Computation (`m1_alerts.py`):**
- Each alert is computed from the cleaned `raw_*` values of the same patient only.
- A value counts as "current" if observed within the last W hours (W = 2 for vitals; 4 for temperature, GCS and FiO2; 6 for ABG), carried forward only.
- Output per hour: value a in {0,1} and evaluability e in {0,1}; (a=0, e=0) is the paper's "unknown" (Eq. 4).
- Nothing is fitted on data.
- A built-in test perturbs hours > t and requires alerts at hours <= t to be unchanged (Eq. 6).
- TRAIN-only rates are reported descriptively and never used for tuning.

**Injection (`run_m1_raw_gru_alerts.py`):**
- At each hour, alert values are appended to x and evaluability flags to m.
- GRU input = [x; a; m; e]. The GRU input weights map (1,1), (0,1) and (0,0) to distinct vectors, which is a learned alert embedding with a separate "unknown" (Sec 4.2, Eq. 17 alert part).
- Plain concatenation, no gating (gated fusion is M4 only, Eq. 18-20).

**Unchanged from B0:** cohort, labels, split, features, static inputs, `B0RawGRU`, hyperparameters, seed 2026, `train_b0` (validation-AUPRC checkpoint), `report_and_save`, test lock. The B0/B1 scripts are not modified.

---

## 15. M2 -- state machine v2 and state injection (2026-09-23)

**Specification:** project doc `ESMEL_state_machine_v2.md`. Implemented as specified, with two decisions confirmed:
- (i) u(t) includes support intensity (FiO2, PEEP; current within 4 h);
- (ii) dwell ell = length of the current uninterrupted run, used by the single timed guard (q4 -> q0 after 48 h).

**Computation (`m2_states.py`):**
- Each patient's rows are sorted by hr (0..23).
- psi builds sigma_t = (E, L, S, R, Ready) from the hour-t alerts, u(t) and m(t).
- delta is applied hour by hour, starting from q_{-1} = q0; the first matching rule wins.
- Built-in checks, all passed on the full data:
  - every patient-hour gets exactly one state;
  - no transition outside the enumerated adjacency B (38 allowed / 11 forbidden);
  - causality: perturbing hours > t, including recomputed alerts, never changes states at <= t.

**Injection (`run_m2_raw_gru_states.py`):**
- One-hot q_t (7 channels) is appended to x with a constant mask of 1. The GRU input weights act as E_Q (Eq. 17).
- Alerts are not model inputs in M2 (paper Table 2: M2 = X + Q).

**Unchanged from B0:** backbone, hyperparameters, seed, split, checkpoint rule, test lock.

**TRAIN occupancy (descriptive):**
- q5 accounts for 48 % of hours. This is driven by vasopressor/FiO2 >= 0.60 in a ventilated cohort and is flagged for clinical review.
- q_unknown is essentially hour 0 only.

---

## 16. M3 -- feature-level ESMEL (2026-09-23; supersedes Sec 9)

**Paper (Table 2 row M3; Eq. 10-12, 17):** Raw X + A, Q, tau, ell, plain concatenation. No gating, no auxiliary losses (M4 only).

**Implementation (`run_m3_raw_gru_esmel_concat.py`):** per patient-hour the GRU input is [x; a; q; tau; ell ; m; e; 1; 1; 1], with B0RawGRU, `train_b0` and `report_and_save` unchanged. The inputs are raw 36, alerts 13, states 7, transitions 38 and dwell 1, so x_dim = 95 and the GRU input is 190. All widths are derived from the data.

**Sources:**
- alerts from `m1_alerts.csv` via `load_alerts`, with hash and version checked;
- states and dwell from `m2_states.csv`, with hash and version checked;
- adjacency B from `m2_states_summary.json`, which must equal `adjacency_matrix()` recomputed from the frozen delta.

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 16.1 | tau = one-hot over the transitions allowed by frozen B (38 pairs, row-major) | Encodes the pair identity (Eq. 10) with its own learned vector (E_tau, Eq. 17); B defines the vocabulary; a pair outside B raises an error | one-hot(q_{t-1}): only E(q_{t-1}) + E(q_t) and nearly redundant with the recurrence. 49-way: 11 structurally impossible columns |
| 16.2 | tau at the first hour = (q0, q_hr0), with q_{-1} = q0 virtual | Follows the automaton's own recursion (Eq. 9) and the M2 implementation; no special mask | Masked "unknown" tau at hr 0; equivalent in information (constant across patients) but adds a second unknown convention |
| 16.3 | ell = stored `dwell` (current run length, Sec 15), verified equal to the run length recomputed from the states | Frozen definition. Deviates from the cumulative wording of Eq. 11; documented | Eq. 11 literal (cumulative self-loops) |
| 16.4 | phi_ell = ell / 24, fixed | No fitted parameter; identical in M3 and M4; bounded in (0, 1] | Train-only z-score (also leak-free, but a fitted parameter); log scale |
| 16.5 | Masks of q, tau and ell are constant 1 | Always defined; missing evidence is the state q_unknown itself (as in M2) | Treating q_unknown as a missing mask (would duplicate the unknown state) |
| 16.6 | Alerts injected exactly as in M1 (a -> x, e -> m) | Same information as M1; unknown (0,0) stays distinct from not fired (0,1) | -- |

**Checks (run on every execution):**
- One-to-one alignment on (subject_id, hr) for alerts and states.
- Stored dwell equals the recomputed run length.
- Every (q_{t-1}, q_t) pair lies in B.
- tau/dwell causality: random states after hour t never change tau or dwell at hours <= t.
- Tensor alignment: the state and dwell channels of 200 sampled patients per split equal `m2_states.csv` hour by hour.

**Negative tests** (all caught): a reversed hour order, a tau that looks at the next state, and a modified state trace.

---

## 17. M4 -- full ESMEL (2026-09-23; supersedes Sec 10-11)

**Paper (Sec 4.1-4.5, Eq. 14-28):**
- raw GRU pathway;
- symbolic embedding e_t;
- r = W_e e;
- gate g = sigma(W_g[h; r; c] + b_g);
- z = h + g * r;
- pooling rho;
- linear head on [z_bar; c];
- next-state head softmax(W_q z_t + b_q);
- loss L_y + lQ L_Q + lT L_T + lR L_R + lambda_2 ||theta||^2.

**Implementation (`run_m4_esmel_gated.py`):**
- The raw pathway is identical to B0: [x; m], 72 inputs, the same GRU, static encoder, dropout and linear head.
- e_t comes from the same `symbolic_channels` as M3 (72 dims: 13 alerts + 13 evaluability flags + 7 + 38 + 1).
- Adam + L2 and all B0 hyperparameters, the seed, validation-AUPRC checkpointing and the test lock are identical.
- Built-in checks:
  - with W_e = 0, M4 reproduces B0 outputs exactly;
  - next-state outputs at hour t do not change when hours > t are altered;
  - corruption only produces the paper's unknown encodings.

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 17.1 | r_t = W_e e_t, a single linear map (no bias) over [a; e; onehot q; onehot tau; ell/24] | Per-component linear embeddings followed by W_e compose to one linear map. The one-hot blocks make W_e's columns the state and transition embeddings. Unknown alerts (0,0) map differently from not fired (0,1) (Sec 4.2). Constant masks are left out because they would act as a bias | Separate nn.Embedding per component then W_e (equivalent up to a rank limit; adds embedding widths as new hyperparameters) |
| 17.2 | c in the gate = B0 static-encoder output, broadcast over hours; the same c again in the head | Eq. 16 defines c per patient; both Eq. 19 and Eq. 22 use it | Time-varying context (none exists) |
| 17.3 | rho: z_bar = h_T + mean_t(g_t * r_t) | The raw GRU never sees e_t. With last-step pooling, only hour 23's symbols would reach the prediction, so M4 would see less symbolic history than M3 and the trace test (Eq. 29-30) would be degenerate. Mean pooling of z would change the raw pooling relative to B0 and break the "raw model is a special case" property. This operator pools the raw part exactly as B0 and the symbolic residual over the whole prefix, as rho(z_{1:t*}) requires | Last z_T; mean of z_t; attention pooling (new parameters) |
| 17.4 | B0's pooled dropout applied to z_bar | Keeps M4 = B0 when W_e = 0 | -- |
| 17.5 | Next-state head on every z_t, t = 0..22, predicting q_{t+1} over all 7 states | Eq. 23; B is defined on Q including q_unknown | Excluding q_unknown from the output space |
| 17.6 | Omega = the valid terms of Eq. 26 (targets != q_unknown), used for both L_Q and L_T, per batch | The paper uses the same Omega in Eq. 26 and 27. q_unknown occurs essentially only at hr 0, which is never a target, so the choice has almost no numerical effect | L_T averaged over all t |
| 17.7 | L_T uses the actual q_t and frozen B (38 allowed / 11 forbidden) as a 0/1 float matrix | Eq. 27. The earlier "fully connected B" finding (Sec 11) is obsolete under v2 | -- |
| 17.8 | C_eta: each alert-hour becomes unknown (a=0, e=0) with probability eta; each patient-hour state becomes q_unknown with probability eta, and its tau and ell are set to 0 (undefined) | "Alert/state corruption" (Eq. 28) expressed with the representation's own unknown encodings | Per-channel dropout (creates invalid one-hots); recomputing tau/ell on the corrupted trace (can create pairs outside B, e.g. q_unknown -> q4, which have no encoding); Gaussian noise (not "unknown") |
| 17.9 | eta = 0.1, fixed a priori | Modest corruption; not tuned | -- |
| 17.10 | L_R = Bernoulli KL(P(y\|Z) \|\| P(y\|C(Z))), clean prediction detached, one corruption sample per batch, both passes in train mode | The clean prediction is fitted by L_y; letting L_R also pull it toward the corrupted prediction would weaken the primary objective. One sample is the standard Monte Carlo estimate of E_eta | Gradient through both sides |
| 17.11 | lambda_Q = lambda_T = lambda_R = 0.5, fixed a priori | The paper gives no values, and no ladder model is tuned (single configuration), so M4 is not tuned either. Equal weights avoid a per-term preference; at half the L_y weight the auxiliaries cannot dominate | Tuning on validation (breaks the equal-budget rule); Sec 10's mixed values |
| 17.12 | Adam with weight_decay = 1e-4 (coupled L2 = lambda_2 term) | Same optimizer family and regularizer as B0-M3 (paper Sec 4.1; closes the Sec 13 item) | AdamW (decoupled decay, a different regularizer) |
| 17.13 | Corruption draws come from a separate torch.Generator seeded 2026 | Reproducible; batch shuffling uses the same global stream as B0 | Global RNG (couples shuffle order to corruption draws) |
| 17.14 | Checkpoint and early stopping on validation AUPRC of the clean outcome only | Same selection rule as every other model | Selecting on total loss |
| 17.15 | Test guard reimplemented with the same rule as `report_and_save` | M4's forward pass needs e_t, so B0's evaluate cannot be reused | -- |
| 17.16 | Next-state accuracy and transition-validity rate reported on validation (diagnostics, Sec 5.3) | Paper metric; not used for selection | -- |

**Fairness notes:**
- Parameters: B0 27,009 / M1 32,001 / M2 29,697 / M3 49,665 / M4 42,376. Differences are inherent to the ladder; parameter-matched controls are Sec 5.2 (deferred).
- All models: single seed 2026, identical split, identical training budget, test locked.

---

## 18. Pre-registered final evaluation plan (written 2026-09-23, BEFORE any multi-seed result existed)

This section fixes every choice the one-time test evaluation depends on. It was written after the
single-seed validation results of B0-M4 (Sec 16-17) and before any additional seed, control or
robustness result existed. After the test set is unlocked nothing here may change; any later
analysis is labelled exploratory.

### 18.1 Scope
**Confirmatory test report:**
- the main ladder (B0, B1, M1, M2, M3, M4);
- the Sec 5.3 metrics of the paper;
- falsification controls C1-C4 (paper Sec 5.2);
- robustness to alert corruption (paper Sec 6; Appendix C missing-channel, false-alert and delayed-alert);
- trace intervention Delta-trace (paper Sec 4.6, Eq. 29-30);
- M4 structure diagnostics;
- efficiency;
- the death-rule sensitivity analysis (Sec 1).

**Declared NOT performed:**
- Threshold jitter (Appendix C): it requires re-parameterising the frozen alert library.
- The weaning task (paper Sec 3.2): not implemented.
- Learning curves: not in the paper.
- Hyperparameter search: no ladder model is tuned; every model uses one a-priori configuration, which is the equal tuning budget of Table 2.
- Post-hoc recalibration: raw model probabilities are evaluated.

### 18.2 Seeds, training, checkpoints
- **Seeds:** 2026, 2027, ..., 2035 (10) for every model and every control. Seed 2026 is the run already reported in Sec 16-17.
- **Why 10:** at one seed, differences between checkpoints were as large as differences between models (Sec 16-17 validation), and a run costs about 1 min on CPU.
- **Training:** train split only. Each seed keeps its best-validation-AUPRC checkpoint (Sec 3, unchanged). No retraining on train+validation: checkpoint selection needs the validation set.
- **Failed run:** rerun once with identical settings (training is deterministic). If it fails again, the evaluation stops; no run is silently dropped.
- **Test evaluation:** inference only, on the saved checkpoints listed in the freeze manifest.

### 18.3 Estimands and metrics
**Estimands:**
- **Primary:** the seed-averaged metric, i.e. the mean over the 10 seeds of each seed's test metric.
- **Secondary:** the seed-ensemble metric (mean predicted probability over seeds) and the across-seed SD.

**Metric definitions:**
- AUROC: Mann-Whitney, ties averaged; identical to sklearn.
- AUPRC: average precision (sklearn definition). Always shown next to the prevalence.
- Brier score.
- ECE: 10 equal-count bins of predicted probability, sum over bins of (n_b/n)|mean y_b - mean p_b|.
- Calibration intercept and slope: unpenalised logistic regression of y on logit(p).

**Operating points** (fixed per model and seed on that seed's VALIDATION predictions; `final_3_thresholds.py`):
- spec90: smallest threshold with validation specificity >= 0.90.
- sens80: largest threshold with validation sensitivity >= 0.80.
- F1max: threshold maximising validation F1.

At each operating point, report sensitivity, specificity, PPV and F1 (seed-averaged).

### 18.4 Uncertainty and comparisons
**Bootstrap:**
- Patient-level, stratified by outcome (positives and negatives resampled separately), B = 10,000, generator seed 20260923.
- ONE index matrix is reused for every model, seed, metric, contrast and control, so every comparison is paired.
- Each resample recomputes the seed-averaged metric. 95% CI = percentile interval.
- Why stratified: it keeps the number of positives fixed, which avoids degenerate resamples with about 66 positives.

**Contrasts** (difference of seed-averaged metrics, computed in each resample):

| Role | Contrasts | Multiplicity |
|---|---|---|
| Primary | M4 - B1 (dAUROC, dAUPRC, dBrier) | none (see decision rule) |
| Secondary | M4-B0, M1-B0, M2-B0, M3-B0, M1-B1, M2-B1, M3-B1 | Holm, within each metric |
| Controls | M4-C1, M4-C2, M4-C3, M4-C4 | Holm, within each metric |

- p-value: two-sided bootstrap p = min(1, 2 min(P*(d<=0), P*(d>=0))), floored at 1/B.
- Supporting evidence only: DeLong test of AUROC on seed-ensemble probabilities.

### 18.5 Decision rule (primary hypothesis: full ESMEL improves over generic feature engineering)
**SUPPORTED** only if ALL of the following hold:
- (a) the lower 95% bound of dAUROC(M4 - B1) is > 0;
- (b) the lower 95% bound of dAUPRC(M4 - B1) is > 0;
- (c) calibration non-inferiority: the upper 95% bound of dBrier(M4 - B1) is <= 0.005. Why this margin: about 8% of the prevalence-only Brier score (0.066 x 0.934 = 0.062), i.e. no clinically relevant loss of calibration;
- (d) robustness: M4's seed-averaged AUROC under missing-alert corruption at eta = 0.2 is at most 0.02 below its clean AUROC. Why 0.02: roughly the paired standard error of AUROC differences observed on validation, so a drop smaller than one standard error counts as acceptable.

(a) and (b) must both hold (an intersection-union test), so no multiplicity correction is needed.

**Interpretation rules fixed in advance** (paper Sec 6):
- If M4 beats B0 on (a)-(b) but not B1: conclude "ordinary temporal feature enrichment".
- If M4 - C1, M4 - C2 or M4 - C3 includes 0 on both AUROC and AUPRC: the expert-structure claim is weakened, whatever the ladder result.
- A Delta-trace near 0 means the trace is decorative.

### 18.6 Robustness to alert corruption (inference only; test and validation)
**Mechanism:**
- The corruption is applied to the raw alert table.
- States are then recomputed with the frozen state machine (`m2_states.compute_states`), and tau and ell are re-derived.
- Treatment inputs are never altered.
- Affected models: M1-M4. B0 and B1 use no alerts and are reported as unaffected references.

**Variants:**
- missing: each patient-hour-alert becomes unknown (a=0, e=0) with probability eta, eta in {0.1, 0.2, 0.3};
- false: each evaluable, not-fired patient-hour-alert becomes fired with probability eta, eta in {0.1, 0.2, 0.3};
- delayed: every alert is shifted d in {1, 2} hours later within the patient (a_t, e_t := a_{t-d}, e_{t-d}; the first d hours are unknown). This uses only past values, so it remains causal.

**Randomness:** draws come from `numpy.random.default_rng([20260923, variant_index, split_code])` over the evaluated split's rows in (subject_id, hr) order, and are identical for every model and seed.

**Reported:** seed-averaged AUROC and AUPRC, and their drops from clean.

### 18.7 Trace intervention Delta-trace (paper Eq. 29-30)
**Intervention:**
- For each of M1-M4, the symbolic trajectory is swapped between patients of the evaluated split, using one fixed permutation drawn with `default_rng([20260924, split_code])`.
- What is swapped: alerts for M1; the state trace for M2; alerts and state trace together for M3 and M4, with tau and ell re-derived from the swapped trace.
- Raw X, masks and static inputs are unchanged.

**Reported (seed-averaged):**
- Delta-trace = mean |p - p_swapped| (primary);
- the mean signed difference (Eq. 29 literally);
- dAUROC and dAUPRC.

### 18.8 Falsification controls (paper Sec 5.2; trained with the same protocol and seeds)
Controls C1-C3 use the M4 architecture and training.

- **C1, permuted alerts:** each patient's whole alert table (values and evaluability) is replaced by that of another patient of the same split. The permutation is drawn per split with `default_rng([model_seed, split_code])`, split_code = train 0 / validation 1 / test 2. States, tau and ell stay true.
- **C2, shuffled state trajectories:** each patient's state trace (state, dwell) is replaced by another same-split patient's, with the permutation drawn per split from `default_rng([model_seed + 1000, split_code])`. tau is re-derived; alerts stay true; next-state targets follow the swapped trace.
- **C3, degree-matched random automaton:**
  - B' is derived from the frozen B by directed double-edge swaps that preserve every state's in-degree and out-degree (self-loops allowed; >= 200 accepted swaps; `default_rng(model_seed)`).
  - A random transition function delta'(q_prev, sigma) is drawn uniformly from row q_prev of B' for every (q_prev, sigma).
  - sigma is the frozen hourly symbol (E, L, S, R, Ready) from `m2_states.csv`, with q_{-1} = q0 and dwell = run length.
  - M4 is trained with B' in the topology loss and in the tau vocabulary.
- **C4, parameter-matched neural baseline:** B0 with GRU hidden size 87, about 42.6k parameters against M4's 42.4k; no symbolic input.

At evaluation, the same fixed transformation is applied to the evaluated split.

### 18.9 Other reported quantities
- **M4 structure diagnostics** (separate table): next-state accuracy, and transition-validity rate (the share of argmax next-state predictions allowed by B from the actual current state).
- **Efficiency:**
  - parameters;
  - training wall-clock time and peak RSS per run (run manifest);
  - inference latency per patient-hour (CPU, batch 128, median of 5 repeats).
- **Death-rule sensitivity:** the same checkpoints on the evaluated split without patients whose episode ended in death (`pmv_end_reason == "death"`). Reported: main metrics and the primary contrast, with a separate stratified index matrix drawn within that subset in the same way.

### 18.10 Blindness and integrity
- **Execution:** the test is evaluated exactly once by `final_5_evaluate.py --split test`.
- **Refusal conditions:** the script refuses unless `config.ALLOW_TEST_EVALUATION` is True AND every hash in `freeze_manifest.json` matches.
- **Validation dry runs:**
  - test rows are removed from every in-memory table right after the split-hash check;
  - the script asserts that no test subject enters any tensor.
- **After the run:** the flag is reset to False.

### 18.11 Items that need a human decision (not resolvable from paper, data or earlier decisions)
1. Clinical review of the alert library and state machine (paper Appendix A), or a documented waiver.
2. Attestation that no test-set result under split 51e6f024... was ever produced outside this pipeline. In particular, the earlier user-written M3/M4 scripts evaluated test unconditionally.
3. Approval of this plan.

**Amendment 18-A (2026-09-23, before any control, robustness or trace result existed):**
- Every random stream that selects patients or hours is now keyed by split.
- The draws for one split therefore never depend on which other splits are in memory; for example, test rows are removed during validation dry runs.
- Found while writing the evaluation script; purely technical, with no change to any definition.

**Amendment 18-B (2026-09-23, after an independent code review).** Written after the validation results of seeds 2026-2028 had been produced; no test result exists. None of these changes touches a model, an input, a metric definition, a contrast, the decision thresholds or the seeds.
1. **Efficiency (18.9):**
   - Latency is now the network forward pass only (batch 128, one CPU thread, warm-up discarded, median of 5).
   - Training time and peak RSS are reported as the median over the 10 seeds. Wall-clock times of some seed-2027 runs were inflated by a concurrent job, and the median is robust to that.
2. **Interpretation text (18.5):**
   - The four checks are unchanged.
   - The label "ordinary temporal feature enrichment" is used only when M4 beats B0 but not B1 on (a)-(b).
   - A separate label covers "gain over B1 but (c) or (d) failed".
3. **Death-rule subset (18.9):** the stratified index matrix uses the same generator seed as the main bootstrap (20260923), applied to the subset's labels. This is the literal meaning of "drawn in the same way"; the earlier draft of the script used 20260924.
4. **Exactly-once:** `final_5_evaluate.py --split test` refuses to run if `final_evaluation/test/decision.json` already exists. The output folder is created only after all guards pass.
5. **Freeze manifest:**
   - Text files are hashed with CRLF normalised to LF, so the frozen state verifies on Windows and Linux. The files you uploaded have Windows line endings and are content-identical to the frozen ones: `m1_alerts.csv`, `m2_states.csv` and both summaries were checked.
   - The library versions (python, numpy, pandas, scipy, scikit-learn, torch) are recorded, and any difference blocks the test run, because random draws and numerics depend on them.
6. **Calibration fit:** `LogisticRegression(C=inf)` replaces the deprecated `penalty=None`. The result is identical (unpenalised).
7. **Conventions made explicit:**
   - corruption `variant_index` = position in the list [missing 0.1, missing 0.2, missing 0.3, false 0.1, false 0.2, false 0.3, delayed 1, delayed 2] (0-7);
   - operating points are reported for the six ladder models only;
   - PPV = 0 when no patient is predicted positive;
   - the death-rule table reports AUROC, AUPRC and Brier;
   - next-state accuracy (a diagnostic) counts every t+1 target, including the rare q_unknown targets.
8. **Known limitation of C3:** because B is dense (38 of 49 transitions allowed), degree-preserving rewiring can move only about 4-6 edges, so B' is close to B. C3 therefore mainly tests a random transition FUNCTION on the same symbols rather than a very different topology. An assertion that at least 200 swaps were accepted was added after training; it does not change behaviour.

---

## 19. Pre-test status record (2026-09-23)

**Timeline (for auditors):**
1. Sec 18 was written before any multi-seed, control, robustness or trace result existed. DECISIONS.md sha256 at that point: e87e6fa3...3c17.
2. Amendment 18-A (per-split random streams) was made while the seed-2026 ladder models were being re-trained; they reproduce Sec 16-17 exactly. It came before any control result.
3. Amendment 18-B was made after an independent review, when validation results of seeds 2026-2028 existed.

**Completed without touching the test set:**
- Plumbing: seed via `ESMEL_SEED`, run folder via `ESMEL_RUN_DIR`, checkpoint saving, reusable `prepare_inputs` builders. With the defaults, all six models reproduce the earlier validation metrics and checkpoints bit for bit.
- 100 training runs: six ladder models plus four controls, over seeds 2026-2035 (`final_1_train_models.py`, `final_2_controls.py`). Each has a validation-selected checkpoint, and `run_manifest.csv` lists every checkpoint hash.
- Validation-fixed operating thresholds (`final_3_thresholds.py`).
- The evaluation script (`final_5_evaluate.py`), dry-run on validation with test rows removed from memory. In that dry run:
  - every checkpoint reproduced its saved validation predictions;
  - re-running the frozen state machine reproduced `m2_states.csv`;
  - AUROC and AP matched sklearn.
- Independent code review, with all confirmed findings fixed (Amendment 18-B).
- Freeze manifest (`final_4_freeze_manifest.py`) covering code, data, checkpoints, predictions, thresholds and the library versions.

**Validation dry run (development only, NOT a result):** under the Sec 18.5 rule the primary hypothesis would not be supported on validation. M4 - B1 has dAUROC +0.007 (-0.036 to 0.051) and dAUPRC +0.016 (-0.024 to 0.063). M4 vs the falsification controls is also about 0. This is recorded here to show that Sec 18 was not changed after these numbers were seen.

**Blocking items (human decisions; Sec 18.11):**
1. Clinical review of alert library v3 and state machine v2 (paper Appendix A), or a documented waiver.
2. Written attestation that no test-set result under split 51e6f024... was ever produced outside this pipeline. In particular, the earlier user-written M3/M4 scripts evaluated test unconditionally.
3. Approval of Sec 18 including Amendments 18-A and 18-B.

**Unlock procedure, once 1-3 are signed:**
1. Run the evaluation in the recorded environment (python 3.11, numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, scikit-learn 1.8.0, torch 2.14.0).
2. Run `python final_4_freeze_manifest.py --verify` and confirm it prints `Freeze manifest OK`.
3. Set `ALLOW_TEST_EVALUATION = True` in `config.py`.
4. Run `python final_5_evaluate.py --split test` once.
5. Set the flag back to False.

---

## 20. Implementation 8 (2026-09-29): alert library v4, state machine v3, statistics in the BASE -- EXPLORATORY

**Status.** The test set of split 51e6f024... was evaluated once on 2026-09-27 with implementation 7 (alert library v3, state machine v2). Every result of implementation 8 on the same split is therefore EXPLORATORY and does not replace the Sec 18 result. A confirmatory claim needs new data or a newly pre-registered plan. `ALLOW_TEST_EVALUATION` is False, and the outputs go to `outputs_v4` (`config.OUTPUT_DIR`), so the frozen implementation-7 outputs are never overwritten.

**Unchanged.** PMV task, label, 24-h landmark, cohort, patient-level stratified split (seed 42), TRAIN-only preprocessing and feature selection, GRU hyperparameters, seeds, validation-AUPRC checkpoints, M4 losses and weights (lambda 0.5, eta 0.1), bootstrap, contrasts and decision rule of Sec 18.3-18.5 (primary contrast M4 - B1).

| # | Decision | Reason |
|---|---|---|
| 20.1 | BASE = raw sequence + the B1 generic statistics (GFE, Sec 6, unchanged: 9 statistics per selected feature over hr 0..23, TRAIN z-scores, appended to the static input). B1 = BASE. M1-M4 and controls C1-C4 = BASE + their own input. **B0 stays raw-only.** | Requested change. Putting GFE into B0 too would make B0 identical to B1 and remove the paper's raw baseline and "more-features control" (Table 2, Sec 6). With GFE in every ESMEL model, M_k - B1 isolates the symbolic contribution. |
| 20.2 | M4: GFE enters only the outcome head (`static_encoder` over [s; GFE], as in B1). The gate (Eq. 19) uses c_s = phi_s'(s) from the true static context only (`gate_static_encoder`). With W_e = 0, M4 equals B1 exactly. | GFE summarises hours 0..23. In the hourly gate and next-state head it would let hour t see later hours (the next-state head would see its own targets' future). `check_model` now also perturbs GFE and requires unchanged next-state outputs. |
| 20.3 | C4 = BASE model whose GRU width is the one with parameter count closest to M4's, computed from tensor shapes (`final_2_controls.c4_hidden_dim`); the width is read back from the checkpoint at evaluation. | The fixed width 87 (Sec 18.8) matched the old M4. |
| 20.4 | Alert library v4 (21 alerts, `m1_alerts.py`) exactly as project doc ESMEL_alert_library_v4_design.md Sec 4.1-4.2. Interpretations where the doc is silent: S/F takes the time of its SpO2 measurement in the most-recent rule; NE1 uses the latest GCS assessment hour; HD2 is Unknown without a valid SBP (literal); rr vs total_rr tie -> rr. FiO2 in (0.2, 1] is multiplied by 100 in `prepare_pmv_model_data.py` before the range check. | Approved-design fidelity; open decisions D2-D8 of the v4 doc are implemented with their recommended options. |
| 20.5 | State machine v3 (`m2_states.py`), design of 2026-09-29: 9 states Q0-Q7 + QU, initial state QU, hysteresis K = 2 h, recovery window 48 h, Boles readiness screen, Q7 = at least 2 organ domains, ETT code in the current hour with L <= 1 -> QU, CRRT not used. B (60 allowed / 21 forbidden) is the design matrix; `check_adjacency` verifies by simulation that delta produces exactly these transitions. | Design decisions D1-D8 are implemented with their recommended options, pending approval. |
| 20.6 | `save_checkpoint`: `resource` is imported only where it exists; on Windows `peak_rss_mb` is None. | The module does not exist on Windows. |
| 20.7 | Synthetic tests: `make_synthetic_dataset.py`, `test_v4_synthetic.py`. | Verification without real patient data. |
