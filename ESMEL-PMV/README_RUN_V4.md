# ESMEL implementation 8: how to run it on Windows

Implementation 8 = alert library v4 (21 alerts) + state machine v3 (9 states) + the B1 statistics in the base of M1-M4. See DECISIONS.md Sec 20.

- All results go to `outputs_v4`, so the frozen implementation-7 results in `outputs` are never touched.
- The test set stays locked. Any implementation-8 test result would be exploratory, because the test set was already used on 27 Sep 2026.

Run every command in PowerShell from the project folder. Stop at the first step whose output differs from what is listed.

## 1. Folder
Extract this package into a NEW folder, for example `C:\research\esmel`. Keep the 7th-implementation folder unchanged, so its frozen manifest still verifies.

    cd "C:\research\esmel"

## 2. Python environment
Use the Python 3.11 environment from README_FIX (`E:\venvs\esmel311`), or create it:

    py -3.11 -m venv E:\venvs\esmel311
    Set-ExecutionPolicy -Scope Process Bypass
    E:\venvs\esmel311\Scripts\Activate.ps1
    python --version                      # must print Python 3.11.x

## 3. Dependencies

    python -m pip install -r requirements_frozen.txt
    python -c "import numpy, pandas, scipy, sklearn, torch; print(numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__, torch.__version__)"

Expected: `2.4.4 3.0.2 1.17.1 1.8.0 2.14.0` (the torch version may carry a `+cpu` suffix).

## 4. Configuration (`config.py`)
- `DATA_ROOT`: the folder that contains `100\`, `101\`, ... of the real dataset.
- `OUTPUT_DIR`: `outputs_v4`.
- `ALLOW_TEST_EVALUATION = False`.
- No `ESMEL_*` environment variables may be set: `Get-ChildItem Env:ESMEL*` must print nothing.

## 5. First command: synthetic tests (no real data)

    python test_v4_synthetic.py

Expected: 30 `PASS` lines and then `ALL TESTS PASSED (30 checks). No real patient data was used.` (about 1-2 minutes). Any `AssertionError` or traceback means STOP.

Optional: run the whole pipeline on fake patients. Open a NEW PowerShell window for this, and close it afterwards so the variables disappear:

    python make_synthetic_dataset.py E:\esmel_synthetic\data 400
    $env:ESMEL_DATA_ROOT="E:\esmel_synthetic\data"; $env:ESMEL_OUTPUT_DIR="E:\esmel_synthetic\outputs"
    python pmv_labels.py; python prepare_pmv_model_data.py; python m1_alerts.py; python m2_states.py
    python run_b0_raw_gru.py

## 6. Real data: build and check the inputs (no training)

    python pmv_labels.py
    python prepare_pmv_model_data.py

- The printed `Split SHA-256` must be `51e6f02422a77d166392fc68d7927b8cf7c19d1c692c10e8eb823ecc1f43eb0f`, which is identical to implementation 7. If it differs, STOP: the cohort or the labels changed.
- Expected: 36 selected temporal features.
- `set_fio2_fraction_converted` is the number of FiO2 values charted as fractions and converted; it may be 0.

Instead of re-running `pmv_labels.py` (it reads all 50,920 files), you may copy `outputs\pmv_labels.csv` of implementation 7 into `outputs_v4\`. The split hash check still applies.

    python m1_alerts.py

- Must print `Causality check passed`, then a table of 21 alerts (OX1 ... GL2) with TRAIN rates.
- Evaluable fractions should roughly match the v4 design (vitals about 0.9 or more; OX2-OX4 and ABG alerts lower).

    python m2_states.py

- Must print `Adjacency check passed ... 60 allowed transitions` and `Causality check passed`, then the TRAIN occupancy of the 9 states.
- Any `AssertionError` means STOP.

Model input dimensions: each training script prints them first. With 36 raw features, the expected values are:

| Model | x per hour | GRU input | static input | other |
|---|---|---|---|---|
| B0 | 36 | 72 | s | |
| B1 | 36 | 72 | s + 324 GFE | |
| M1 | 36 + 21 = 57 | 114 | s + 324 | |
| M2 | 36 + 9 = 45 | 90 | s + 324 | |
| M3 | 36 + 21 + 9 + 60 + 1 = 127 | 254 | s + 324 | |
| M4 | 36 | 72 | s + 324 | e_t = 112, gate uses s only |

s = 2 + number of first_careunit categories.

## 7. Single-seed development run, in this order (validation only)

    python run_b0_raw_gru.py
    python run_b1_raw_gru_gfe.py
    python run_m1_raw_gru_alerts.py
    python run_m2_raw_gru_states.py
    python run_m3_raw_gru_esmel_concat.py
    python run_m4_esmel_gated.py

- Each prints epochs, then `validation: AUROC=...` and `test : LOCKED`.
- M3 must print the alignment and causality checks.
- M4 must print `Model checks passed: W_e=0 equals BASE (B1); next-state heads are causal and GFE-free`.

## 8. Training: all models and controls, 10 seeds

    python final_1_train_models.py

- The script is resumable: re-running skips finished runs.
- Output: `outputs_v4\final_runs\run_manifest.csv` (100 rows).
- `STOP: ... failed twice` means read that run's `.log` file in `outputs_v4\final_runs\seed_<s>\`.

## 9. Validation

    python final_3_thresholds.py
    python final_4_freeze_manifest.py
    python final_4_freeze_manifest.py --verify
    python final_5_evaluate.py --split validation

- `--verify` must print `Freeze manifest OK`.
- The results are in `outputs_v4\final_evaluation\validation\summary.md`. They are development numbers, not results.

## 10. Test (only after sign-off; exploratory for this split)
Do this only after you have (a) decided and recorded how an implementation-8 test result on an already-used test set will be reported, and (b) signed the design decisions of alert v4 and state machine v3.

    python final_4_freeze_manifest.py --verify
    # set ALLOW_TEST_EVALUATION = True in config.py
    python final_5_evaluate.py --split test
    # set ALLOW_TEST_EVALUATION = False again

The script refuses to run if anything changed, and it refuses a second test run.
