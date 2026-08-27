from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 4
# Build hourly vital-sign trajectories for ModelAI
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

COHORT_FILE = BASE_DIR / "mimic_mortality_cohort.csv"
SPLIT_FILE = BASE_DIR / "mimic_train_test_split.csv"
CHARTEVENTS_FILE = DATA_DIR / "chartevents.csv.gz"

OUTPUT_FILE = BASE_DIR / "mimic_modelai_hourly.csv"


# =========================================================
# 1. Load cohort and frozen train/test split
# =========================================================

cohort = pd.read_csv(
    COHORT_FILE,
    usecols=[
        "subject_id",
        "stay_id",
        "intime",
        "prediction_time",
        "mortality"
    ],
    parse_dates=[
        "intime",
        "prediction_time"
    ]
)


split = pd.read_csv(
    SPLIT_FILE,
    usecols=[
        "subject_id",
        "stay_id",
        "split"
    ]
)


cohort = cohort.merge(
    split,
    on=[
        "subject_id",
        "stay_id"
    ],
    how="inner"
)


valid_stays = set(
    cohort["stay_id"].astype("int64")
)


# =========================================================
# 2. Vital-sign item IDs
# Same physiological variables used in baseline
# =========================================================

HEART_RATE = {220045}

MAP = {
    220052,
    220181,
    225312
}

RESP_RATE = {
    220210,
    224690
}

SPO2 = {
    220277
}

TEMP_F = {
    223761
}

TEMP_C = {
    223762
}


ALL_ITEMIDS = (
    HEART_RATE
    | MAP
    | RESP_RATE
    | SPO2
    | TEMP_F
    | TEMP_C
)


# =========================================================
# 3. Read chartevents in chunks
# =========================================================

CHUNK_SIZE = 1_000_000

selected_chunks = []

print(
    "\n========== MODELAI HOURLY EXTRACTION =========="
)


for chunk_number, chunk in enumerate(
    pd.read_csv(
        CHARTEVENTS_FILE,
        usecols=[
            "stay_id",
            "charttime",
            "itemid",
            "valuenum"
        ],
        chunksize=CHUNK_SIZE
    ),
    start=1
):

    # -----------------------------------------------------
    # Basic cleaning
    # -----------------------------------------------------

    chunk = chunk.dropna(
        subset=[
            "stay_id",
            "charttime",
            "itemid",
            "valuenum"
        ]
    )


    chunk["stay_id"] = (
        chunk["stay_id"]
        .astype("int64")
    )

    chunk["itemid"] = (
        chunk["itemid"]
        .astype("int32")
    )


    # -----------------------------------------------------
    # Keep only cohort patients
    # -----------------------------------------------------

    chunk = chunk[
        chunk["stay_id"].isin(
            valid_stays
        )
    ]


    # -----------------------------------------------------
    # Keep only required vital signs
    # -----------------------------------------------------

    chunk = chunk[
        chunk["itemid"].isin(
            ALL_ITEMIDS
        )
    ]


    if chunk.empty:
        continue


    chunk["charttime"] = pd.to_datetime(
        chunk["charttime"],
        errors="coerce"
    )


    # -----------------------------------------------------
    # Add ICU admission time
    # -----------------------------------------------------

    chunk = chunk.merge(
        cohort[
            [
                "stay_id",
                "intime",
                "prediction_time"
            ]
        ],
        on="stay_id",
        how="inner"
    )


    # -----------------------------------------------------
    # Only first 12 hours
    # -----------------------------------------------------

    chunk = chunk[
        (chunk["charttime"] >= chunk["intime"])
        &
        (chunk["charttime"] < chunk["prediction_time"])
    ].copy()


    if chunk.empty:
        continue


    # =====================================================
    # 4. Map item IDs to physiological signals
    # =====================================================

    conditions = [

        chunk["itemid"].isin(
            HEART_RATE
        ),

        chunk["itemid"].isin(
            MAP
        ),

        chunk["itemid"].isin(
            RESP_RATE
        ),

        chunk["itemid"].isin(
            SPO2
        ),

        chunk["itemid"].isin(
            TEMP_F
        ),

        chunk["itemid"].isin(
            TEMP_C
        )
    ]


    choices = [

        "heart_rate",
        "map",
        "resp_rate",
        "spo2",
        "temperature_f",
        "temperature_c"
    ]


    chunk["signal"] = np.select(
        conditions,
        choices,
        default="unknown"
    )


    # =====================================================
    # 5. Remove physiologically implausible measurements
    # =====================================================

    valid = (

        (
            (chunk["signal"] == "heart_rate")
            &
            chunk["valuenum"].between(
                1,
                299
            )
        )

        |

        (
            (chunk["signal"] == "map")
            &
            chunk["valuenum"].between(
                1,
                299
            )
        )

        |

        (
            (chunk["signal"] == "resp_rate")
            &
            chunk["valuenum"].between(
                1,
                69
            )
        )

        |

        (
            (chunk["signal"] == "spo2")
            &
            chunk["valuenum"].between(
                1,
                100
            )
        )

        |

        (
            (chunk["signal"] == "temperature_f")
            &
            chunk["valuenum"].between(
                70,
                120
            )
        )

        |

        (
            (chunk["signal"] == "temperature_c")
            &
            chunk["valuenum"].between(
                10,
                50
            )
        )
    )


    chunk = chunk[
        valid
    ].copy()


    # =====================================================
    # 6. Convert Fahrenheit → Celsius
    # =====================================================

    fahrenheit = (
        chunk["signal"]
        == "temperature_f"
    )


    chunk.loc[
        fahrenheit,
        "valuenum"
    ] = (
        chunk.loc[
            fahrenheit,
            "valuenum"
        ]
        - 32
    ) / 1.8


    chunk.loc[
        chunk["signal"].isin(
            [
                "temperature_f",
                "temperature_c"
            ]
        ),
        "signal"
    ] = "temperature"


    # =====================================================
    # 7. Determine ICU hour
    # =====================================================

    chunk["hour"] = np.floor(
        (
            chunk["charttime"]
            - chunk["intime"]
        )
        .dt.total_seconds()
        / 3600
    ).astype(int)


    # Safety check
    chunk = chunk[
        chunk["hour"].between(
            0,
            11
        )
    ]


    selected_chunks.append(
        chunk[
            [
                "stay_id",
                "hour",
                "signal",
                "valuenum"
            ]
        ]
    )


    print(
        f"Chunk {chunk_number}: "
        f"{len(chunk):,} measurements retained"
    )


# =========================================================
# 8. Combine retained measurements
# =========================================================

if not selected_chunks:

    raise ValueError(
        "No usable vital-sign measurements were found."
    )


measurements = pd.concat(
    selected_chunks,
    ignore_index=True
)


print(
    f"\nTotal retained measurements: "
    f"{len(measurements):,}"
)


# =========================================================
# 9. Hourly aggregation
#
# One median value per:
# ICU stay × hour × vital sign
# =========================================================

hourly = (
    measurements
    .groupby(
        [
            "stay_id",
            "hour",
            "signal"
        ],
        as_index=False
    )
    ["valuenum"]
    .median()
)


# =========================================================
# 10. Convert to wide hourly table
# =========================================================

hourly = (
    hourly
    .pivot(
        index=[
            "stay_id",
            "hour"
        ],
        columns="signal",
        values="valuenum"
    )
    .reset_index()
)


hourly.columns.name = None


# =========================================================
# 11. Create complete 12-hour timeline for every patient
# =========================================================

timeline = pd.MultiIndex.from_product(
    [
        cohort["stay_id"].unique(),
        range(12)
    ],
    names=[
        "stay_id",
        "hour"
    ]
).to_frame(
    index=False
)


hourly = timeline.merge(
    hourly,
    on=[
        "stay_id",
        "hour"
    ],
    how="left"
)


# =========================================================
# 12. Add patient, outcome, and frozen split
# =========================================================

hourly = hourly.merge(
    cohort[
        [
            "subject_id",
            "stay_id",
            "mortality",
            "split"
        ]
    ],
    on="stay_id",
    how="left"
)


# Reorder columns

signal_columns = [
    "heart_rate",
    "map",
    "resp_rate",
    "spo2",
    "temperature"
]


for column in signal_columns:

    if column not in hourly.columns:
        hourly[column] = np.nan


hourly = hourly[
    [
        "subject_id",
        "stay_id",
        "hour",
        "split",
        "mortality",
        "heart_rate",
        "map",
        "resp_rate",
        "spo2",
        "temperature"
    ]
]


hourly = hourly.sort_values(
    [
        "stay_id",
        "hour"
    ]
)


# =========================================================
# 13. Coverage statistics
# =========================================================

print(
    "\n========== HOURLY COVERAGE =========="
)


for signal in signal_columns:

    available = (
        hourly[signal]
        .notna()
        .mean()
        * 100
    )

    print(
        f"{signal:15s}: "
        f"{available:6.2f}% hourly coverage"
    )


patients_with_data = (
    hourly
    .groupby("stay_id")[
        signal_columns
    ]
    .count()
)


print(
    "\nMedian number of observed hours per patient:"
)


for signal in signal_columns:

    print(
        f"{signal:15s}: "
        f"{patients_with_data[signal].median():.1f}/12"
    )


# =========================================================
# 14. Save
# =========================================================

hourly.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "\n========== MODELAI HOURLY DATASET =========="
)

print(
    f"Patients:              "
    f"{hourly['stay_id'].nunique()}"
)

print(
    f"Rows:                  "
    f"{len(hourly):,}"
)

print(
    f"Hours per patient:     12"
)

print(
    f"Train patients:        "
    f"{cohort[cohort['split'] == 'train']['stay_id'].nunique()}"
)

print(
    f"Test patients:         "
    f"{cohort[cohort['split'] == 'test']['stay_id'].nunique()}"
)

print("\nSaved:")
print(
    "mimic_modelai_hourly.csv"
)

print(
    "\n========== STEP 4 COMPLETED =========="
)