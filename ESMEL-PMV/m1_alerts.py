"""
m1_alerts.py

ESMEL alert library v4: 21 physiological alerts in 7 domains (paper Sec 2.2, Eq. 4-6;
project doc ESMEL_alert_library_v4_design.md, Sec 4.1-4.2). Replaces library v3 (13 alerts).

For every patient and every hour t in 0..T_STAR_HOURS-1 it produces
    a_<ID>(t) in {0,1}  -- alert value (0 when not evaluable)
    e_<ID>(t) in {0,1}  -- evaluability; (a=0, e=0) is the paper's "unknown"
Active = (a=1, e=1); Inactive = (a=0, e=1); Unknown = (a=0, e=0).

Conventions (v4 Sec 4.1)
    Validity window W: a value is valid at hour t if its last observation lies in hours
        t-W+1 .. t of the SAME patient (carried forward only, never backward).
        HR, BP, SpO2, RR: 2 h | temperature, GCS: 4 h | FiO2 (ratios only), set RR (veto only): 4 h
        ABG: 6 h | glucose: 6 h
    Source selection: when two sources measure the same quantity, the most recent valid one
        is used; if both come from the same hour, the reference (arterial / rr) one is used.
        The alert is then evaluated on that one source only (no OR across sources).
    Same sample: AB1/AB2 use pH and PaCO2 from the same hour; P/F is formed at the ABG hour.
    Inputs are the cleaned raw_<variable> columns of prepare_pmv_model_data.py (fixed
        plausibility ranges, FiO2 fraction -> %, ETT recode: gcs_verbal is missing and
        raw_ett = 1 in hours coded "No Response-ETT").
    Alerts never read support flags, vasopressor, CRRT, states or outcomes. set RR and the ETT
        code are used only to make an alert Unknown; FiO2 only as a ratio denominator.

Nothing is fitted on data: thresholds are the documented literature values. A built-in
test perturbs hours > t and checks that alerts at <= t do not change.

Input   outputs/pmv_model_data.csv  (raw_<variable> columns, hr 0..23)
Output  outputs/m1_alerts.csv          subject_id, hr, split, a_<ID>, e_<ID>
        outputs/m1_alerts_summary.json TRAIN-only evaluability / firing rates (descriptive)
Run     python m1_alerts.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import OUTPUT_DIR, T_STAR_HOURS
from run_b0_raw_gru import load_metadata, load_model_data, verify_locked_inputs

ALERTS_FILE = OUTPUT_DIR / "m1_alerts.csv"
SUMMARY_FILE = OUTPUT_DIR / "m1_alerts_summary.json"

ALERT_LIBRARY_VERSION = "v4"
ALERT_NAMES = {
    "OX1": "Hypoxaemia: most recent of PaO2 < 60 mmHg / SpO2 < 90 %",
    "OX2": "Impaired oxygenation: P/F <= 300 or S/F <= 315 (S/F only if SpO2 <= 97)",
    "OX3": "Moderate oxygenation impairment: P/F <= 200 or S/F <= 235",
    "OX4": "Severe oxygenation impairment: P/F <= 100 or S/F <= 148",
    "AB1": "Acute respiratory acidosis: pH < 7.35 and PaCO2 > 45 (same ABG hour)",
    "AB2": "Metabolic acidosis: pH < 7.35 and HCO3 < 22, HCO3 = 0.03*PaCO2*10^(pH-6.1)",
    "AB3": "Severe acidaemia: pH < 7.20",
    "AB4": "Alkalaemia: pH > 7.45",
    "RR1": "Tachypnoea: RR >= 25 (Unknown if RR <= current set rate)",
    "RR2": "Severe tachypnoea: RR > 35 (Unknown if RR <= current set rate)",
    "RR3": "Bradypnoea: RR <= 8 (Unknown whenever a set rate is valid)",
    "HD1": "Hypotension: MAP < 65",
    "HD2": "Severe hypertension: SBP > 180 or DBP > 120 (same BP source)",
    "HD3": "Marked tachycardia: HR >= 131",
    "HD4": "Marked bradycardia: HR <= 40",
    "TP1": "Fever: T >= 38.3 C",
    "TP2": "Hypothermia: T < 35.0 C",
    "NE1": "Coma-range consciousness: E+V+M <= 8, all three from the same hour, not ETT",
    "NE2": "Not obeying commands: GCS motor <= 5",
    "GL1": "Hypoglycaemia: glucose < 70 mg/dL",
    "GL2": "Hyperglycaemia: glucose >= 180 mg/dL",
}
ALERT_IDS = list(ALERT_NAMES)

# Validity windows in hours (v4 Sec 4.1; pending decision D6).
WINDOW_VITALS = 2   # HR, BP, SpO2, RR
WINDOW_SLOW = 4     # temperature, GCS, FiO2 (ratios), set RR (veto), vent settings
WINDOW_ABG = 6      # PaO2, PaCO2, pH
WINDOW_GLUCOSE = 6


# =============================================================================
# CAUSAL "CURRENT VALUE" HELPERS
# =============================================================================

def hourly_matrix(data: pd.DataFrame, column: str, subject_ids: np.ndarray) -> np.ndarray:
    """[n_patients, T_STAR_HOURS] matrix of one raw column; columns are hours 0..23 in order."""
    return (data.pivot(index="subject_id", columns="hr", values=column)
            .reindex(index=subject_ids, columns=range(T_STAR_HOURS))
            .to_numpy(dtype=np.float64))


def current(matrix: np.ndarray, window: int) -> np.ndarray:
    """Most recent observation in hours [t-window+1, t]; forward-only fill along time."""
    return pd.DataFrame(matrix).ffill(axis=1, limit=window - 1).to_numpy()


def current_with_hour(matrix: np.ndarray, window: int):
    """(value, hour it was observed) of the most recent observation in hours [t-window+1, t]."""
    hours = np.where(np.isnan(matrix), np.nan, np.arange(matrix.shape[1], dtype=np.float64)[None, :])
    return current(matrix, window), current(hours, window)


def most_recent(ref, ref_hour, other, other_hour):
    """Pick one source per hour: the more recent valid one; same hour -> the reference source.
    Returns (value, hour, used_reference)."""
    use_ref = ~np.isnan(ref) & (np.isnan(other) | (ref_hour >= other_hour))
    return np.where(use_ref, ref, other), np.where(use_ref, ref_hour, other_hour), use_ref


def known(*arrays: np.ndarray) -> np.ndarray:
    return np.logical_and.reduce([~np.isnan(a) for a in arrays])


# =============================================================================
# THE 21 ALERTS
# =============================================================================

def compute_alerts(data: pd.DataFrame) -> pd.DataFrame:
    """Return the long table: one row per (subject_id, hr) with a_* and e_* columns."""
    ids = np.sort(data["subject_id"].unique())
    raw = lambda name: hourly_matrix(data, f"raw_{name}", ids)
    rules = {}   # alert_id -> (active, evaluable); NaN comparisons evaluate to False

    # ---- Oxygenation ------------------------------------------------------------
    spo2, spo2_h = current_with_hour(raw("spo2"), WINDOW_VITALS)
    pao2, pao2_h = current_with_hour(raw("pO2"), WINDOW_ABG)
    fio2 = current(raw("set_fio2"), WINDOW_SLOW) / 100.0          # FiO2 valid within 4 h

    ox, _, ox_is_pao2 = most_recent(pao2, pao2_h, spo2, spo2_h)   # same hour -> PaO2
    rules["OX1"] = (np.where(ox_is_pao2, ox < 60, ox < 90), known(ox))

    # P/F formed once, at the ABG hour, with the FiO2 valid at that hour; then valid 6 h.
    pao2_raw = raw("pO2")
    pf_at_abg = np.where(~np.isnan(pao2_raw), pao2_raw / fio2, np.nan)
    pf, pf_h = current_with_hour(pf_at_abg, WINDOW_ABG)
    # S/F each hour, only when SpO2 <= 97; its time is the hour of the SpO2 measurement used.
    sf = np.where(known(spo2, fio2) & (spo2 <= 97), spo2 / fio2, np.nan)
    sf_h = np.where(np.isnan(sf), np.nan, spo2_h)
    ratio, _, ratio_is_pf = most_recent(pf, pf_h, sf, sf_h)          # same hour -> P/F
    for alert_id, pf_cut, sf_cut in [("OX2", 300, 315), ("OX3", 200, 235), ("OX4", 100, 148)]:
        rules[alert_id] = (np.where(ratio_is_pf, ratio <= pf_cut, ratio <= sf_cut), known(ratio))

    # ---- Acid-base ----------------------------------------------------------------
    ph_raw, pco2_raw = raw("pH"), raw("pCO2")
    paired = ~np.isnan(ph_raw) & ~np.isnan(pco2_raw)                  # same ABG hour
    ph_pair = current(np.where(paired, ph_raw, np.nan), WINDOW_ABG)
    pco2_pair = current(np.where(paired, pco2_raw, np.nan), WINDOW_ABG)
    hco3 = 0.03 * pco2_pair * 10.0 ** (ph_pair - 6.1)               # Henderson-Hasselbalch
    ph = current(ph_raw, WINDOW_ABG)
    rules["AB1"] = ((ph_pair < 7.35) & (pco2_pair > 45), known(ph_pair, pco2_pair))
    rules["AB2"] = ((ph_pair < 7.35) & (hco3 < 22), known(ph_pair, pco2_pair))
    rules["AB3"] = (ph < 7.20, known(ph))
    rules["AB4"] = (ph > 7.45, known(ph))

    # ---- Respiratory rate -----------------------------------------------------------
    rr_ref, rr_ref_h = current_with_hour(raw("rr"), WINDOW_VITALS)
    rr_tot, rr_tot_h = current_with_hour(raw("total_rr"), WINDOW_VITALS)
    rr, _, _ = most_recent(rr_ref, rr_ref_h, rr_tot, rr_tot_h)      # same hour -> rr
    set_rr = current(raw("set_rr"), WINDOW_SLOW)
    imposed = known(set_rr) & (rr <= set_rr)                         # machine-imposed rate
    rules["RR1"] = ((rr >= 25) & ~imposed, known(rr) & ~((rr >= 25) & imposed))
    rules["RR2"] = ((rr > 35) & ~imposed, known(rr) & ~((rr > 35) & imposed))
    rules["RR3"] = (rr <= 8, known(rr) & ~known(set_rr))

    # ---- Haemodynamics ----------------------------------------------------------------
    map_art, map_art_h = current_with_hour(raw("mbp"), WINDOW_VITALS)
    map_ni, map_ni_h = current_with_hour(raw("mbp_ni"), WINDOW_VITALS)
    mean_bp, _, _ = most_recent(map_art, map_art_h, map_ni, map_ni_h)
    rules["HD1"] = (mean_bp < 65, known(mean_bp))

    sbp_art, sbp_art_h = current_with_hour(raw("sbp"), WINDOW_VITALS)
    sbp_ni, sbp_ni_h = current_with_hour(raw("sbp_ni"), WINDOW_VITALS)
    sbp, _, sbp_is_art = most_recent(sbp_art, sbp_art_h, sbp_ni, sbp_ni_h)
    dbp = np.where(sbp_is_art, current(raw("dbp"), WINDOW_VITALS), current(raw("dbp_ni"), WINDOW_VITALS))
    rules["HD2"] = ((sbp > 180) | (known(sbp) & (dbp > 120)), known(sbp))   # Unknown without SBP

    heart_rate = current(raw("heart_rate"), WINDOW_VITALS)
    rules["HD3"] = (heart_rate >= 131, known(heart_rate))
    rules["HD4"] = (heart_rate <= 40, known(heart_rate))

    # ---- Temperature ------------------------------------------------------------------
    temperature = current(raw("temperature"), WINDOW_SLOW)
    rules["TP1"] = (temperature >= 38.3, known(temperature))
    rules["TP2"] = (temperature < 35.0, known(temperature))

    # ---- Neurological -----------------------------------------------------------------
    # NE1 uses the most recent GCS assessment hour (any component or the ETT code recorded).
    # It is evaluable only if E, V and M were all recorded in that hour and V is not the ETT code.
    eyes, verbal, motor, ett = raw("gcs_eyes"), raw("gcs_verbal"), raw("gcs_motor"), raw("ett")
    assessed = ~np.isnan(eyes) | ~np.isnan(verbal) | ~np.isnan(motor) | ~np.isnan(ett)
    complete = ~np.isnan(eyes) & ~np.isnan(verbal) & ~np.isnan(motor) & ~(ett == 1)
    gcs_sum_at_assessment = np.where(assessed, np.where(complete, eyes + verbal + motor, -1.0), np.nan)
    gcs_sum = current(gcs_sum_at_assessment, WINDOW_SLOW)            # -1 = latest assessment incomplete/ETT
    gcs_sum = np.where(gcs_sum < 0, np.nan, gcs_sum)
    rules["NE1"] = (gcs_sum <= 8, known(gcs_sum))
    gcs_motor = current(motor, WINDOW_SLOW)
    rules["NE2"] = (gcs_motor <= 5, known(gcs_motor))

    # ---- Glucose ----------------------------------------------------------------------
    glucose = current(raw("glucose"), WINDOW_GLUCOSE)
    rules["GL1"] = (glucose < 70, known(glucose))
    rules["GL2"] = (glucose >= 180, known(glucose))

    if list(rules) != ALERT_IDS:
        raise AssertionError("Alert rule order differs from ALERT_IDS.")
    out = pd.DataFrame({"subject_id": np.repeat(ids, T_STAR_HOURS),
                        "hr": np.tile(np.arange(T_STAR_HOURS), len(ids))})
    for alert_id, (fired, evaluable) in rules.items():
        out[f"a_{alert_id}"] = (fired & evaluable).astype("int8").ravel()
        out[f"e_{alert_id}"] = evaluable.astype("int8").ravel()
    return out


# =============================================================================
# CHECKS
# =============================================================================

def check_causality(data: pd.DataFrame, n_patients: int = 300, seed: int = 0) -> None:
    """Perturb all raw values after hour `cut`; alerts at hours <= cut must not change."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(data["subject_id"].unique(), size=min(n_patients, data["subject_id"].nunique()), replace=False)
    sample = data[data["subject_id"].isin(ids)]
    raw_cols = [c for c in sample.columns if c.startswith("raw_") and not c.startswith("raw_static_")]
    reference = compute_alerts(sample)

    for cut in [0, 3, 11, 19]:
        perturbed = sample.copy()
        later = perturbed["hr"] > cut
        noise = rng.choice([0.0, 1.0, 8.0, 50.0, 500.0, np.nan], size=(int(later.sum()), len(raw_cols)))
        perturbed.loc[later, raw_cols] = noise                    # extreme, arbitrary future values
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            changed = compute_alerts(perturbed)
        early = reference["hr"] <= cut
        if not reference[early].reset_index(drop=True).equals(changed[early].reset_index(drop=True)):
            raise AssertionError(f"Causality violated: alerts at hr <= {cut} depend on later hours.")
    print("Causality check passed: alerts at hour t never change when hours > t are altered.")


def train_summary(alerts: pd.DataFrame) -> dict:
    """Descriptive TRAIN-only rates (never used to choose thresholds)."""
    train = alerts[alerts["split"].eq("train")]
    summary = {}
    for alert_id in ALERT_IDS:
        evaluable = train[f"e_{alert_id}"].eq(1)
        summary[alert_id] = {
            "name": ALERT_NAMES[alert_id],
            "evaluable_hour_fraction": round(float(evaluable.mean()), 4),
            "fired_fraction_of_evaluable_hours": round(float(train.loc[evaluable, f"a_{alert_id}"].mean()), 4) if evaluable.any() else None,
            "patients_with_any_firing": round(float(train.groupby("subject_id")[f"a_{alert_id}"].max().mean()), 4),
        }
    return summary


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print(f"ESMEL - ALERT LIBRARY {ALERT_LIBRARY_VERSION} ({len(ALERT_IDS)} alerts)")
    print("=" * 78)

    metadata = load_metadata()
    data = load_model_data()
    verify_locked_inputs(data, metadata)          # same locked cohort/split as B0/B1

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        alerts = compute_alerts(data)
    split = data[["subject_id", "split"]].drop_duplicates()
    alerts = alerts.merge(split, on="subject_id", how="left", validate="many_to_one")

    if len(alerts) != len(data) or alerts["split"].isna().any():
        raise ValueError("Alert table does not match the model-data patient-hour grid.")
    for alert_id in ALERT_IDS:
        if (alerts[f"a_{alert_id}"] > alerts[f"e_{alert_id}"]).any():
            raise ValueError(f"{alert_id} fires in a non-evaluable hour.")

    check_causality(data)

    alerts.to_csv(ALERTS_FILE, index=False)
    summary = {
        "alert_library_version": ALERT_LIBRARY_VERSION,
        "split_sha256": metadata["split"]["sha256"],
        "windows_hours": {"vitals": WINDOW_VITALS, "temperature_gcs_fio2_setrr": WINDOW_SLOW,
                          "abg": WINDOW_ABG, "glucose": WINDOW_GLUCOSE},
        "train_only_rates": train_summary(alerts),
    }
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTRAIN-only rates (descriptive, not used for tuning):")
    print(f"  {'ID':<4} {'evaluable':>9} {'fired|eval':>10} {'pts any':>8}  name")
    for alert_id, s in summary["train_only_rates"].items():
        fired = "-" if s["fired_fraction_of_evaluable_hours"] is None else f"{s['fired_fraction_of_evaluable_hours']:.3f}"
        print(f"  {alert_id:<4} {s['evaluable_hour_fraction']:>9.3f} {fired:>10} {s['patients_with_any_firing']:>8.3f}  {s['name']}")
    print(f"\nSaved:\n  {ALERTS_FILE}\n  {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
