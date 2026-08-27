from pathlib import Path
import numpy as np
import pandas as pd


# =========================================================
# MIMIC-IV - STEP 2
# Extract first-12h ICU vital-sign features
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

COHORT_FILE = BASE_DIR / "mimic_mortality_cohort.csv"
CHARTEVENTS_FILE = DATA_DIR / "chartevents.csv.gz"

OUTPUT_FILE = BASE_DIR / "mimic_mortality_features.csv"


# ---------------------------------------------------------
# Load cohort
# ---------------------------------------------------------

cohort = pd.read_csv(
    COHORT_FILE,
    usecols=[
        "subject_id",
        "stay_id",
        "intime",
        "prediction_time",
        "anchor_age",
        "gender",
        "mortality"
    ],
    parse_dates=[
        "intime",
        "prediction_time"
    ]
)

valid_stays = set(
    cohort["stay_id"].astype("int64")
)


# ---------------------------------------------------------
# MIMIC-IV vital-sign item IDs
# ---------------------------------------------------------

HEART_RATE = {220045}

MAP = {
    220052,   # Arterial BP Mean
    220181,   # Non-invasive BP Mean
    225312    # ART BP Mean
}

RESP_RATE = {
    220210,
    224690
}

SPO2 = {220277}

TEMP_F = {223761}
TEMP_C = {223762}

ALL_ITEMIDS = (
    HEART_RATE
    | MAP
    | RESP_RATE
    | SPO2
    | TEMP_F
    | TEMP_C
)


# ---------------------------------------------------------
# Read chartevents in chunks
# ---------------------------------------------------------

selected_chunks = []

CHUNK_SIZE = 1_000_000

print(
    "\n========== EXTRACTING VITAL SIGNS =========="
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

    # Numeric rows only
    chunk = chunk.dropna(
        subset=[
            "stay_id",
            "itemid",
            "valuenum"
        ]
    )

    chunk["stay_id"] = chunk["stay_id"].astype(
        "int64"
    )

    chunk["itemid"] = chunk["itemid"].astype(
        "int32"
    )


    # Keep only our cohort
    chunk = chunk[
        chunk["stay_id"].isin(valid_stays)
    ]


    # Keep only required vital signs
    chunk = chunk[
        chunk["itemid"].isin(ALL_ITEMIDS)
    ]


    if chunk.empty:
        print(
            f"Chunk {chunk_number}: no useful rows"
        )
        continue


    chunk["charttime"] = pd.to_datetime(
        chunk["charttime"],
        errors="coerce"
    )


    # Add ICU timing information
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


    # Only first 12 hours of ICU
    chunk = chunk[
        (chunk["charttime"] >= chunk["intime"])
        &
        (
            chunk["charttime"]
            <= chunk["prediction_time"]
        )
    ]


    if chunk.empty:
        print(
            f"Chunk {chunk_number}: no rows in first 12h"
        )
        continue


    # -----------------------------------------------------
    # Convert item IDs to signal names
    # -----------------------------------------------------

    conditions = [
        chunk["itemid"].isin(HEART_RATE),
        chunk["itemid"].isin(MAP),
        chunk["itemid"].isin(RESP_RATE),
        chunk["itemid"].isin(SPO2),
        chunk["itemid"].isin(TEMP_F),
        chunk["itemid"].isin(TEMP_C)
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


    # -----------------------------------------------------
    # Physiological plausibility filtering
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # Convert Fahrenheit to Celsius
    # -----------------------------------------------------

    fahrenheit = (
        chunk["signal"]
        == "temperature_f"
    )

    chunk.loc[
        fahrenheit,
        "valuenum"
    ] = (
        (
            chunk.loc[
                fahrenheit,
                "valuenum"
            ]
            - 32
        )
        / 1.8
    )

    chunk.loc[
        fahrenheit,
        "signal"
    ] = "temperature"


    chunk.loc[
        chunk["signal"] == "temperature_c",
        "signal"
    ] = "temperature"


    selected_chunks.append(
        chunk[
            [
                "stay_id",
                "charttime",
                "signal",
                "valuenum"
            ]
        ]
    )


    print(
        f"Chunk {chunk_number}: "
        f"{len(chunk)} useful rows retained"
    )


# ---------------------------------------------------------
# Combine selected vital-sign rows
# ---------------------------------------------------------

if not selected_chunks:
    raise ValueError(
        "No vital-sign data were extracted."
    )


vitals = pd.concat(
    selected_chunks,
    ignore_index=True
)


print(
    f"\nTotal retained measurements: "
    f"{len(vitals):,}"
)


# ---------------------------------------------------------
# Sort so last measurement is meaningful
# ---------------------------------------------------------

vitals = vitals.sort_values(
    [
        "stay_id",
        "signal",
        "charttime"
    ]
)


# ---------------------------------------------------------
# Feature engineering
#
# For every signal:
# mean / min / max / std / last
# ---------------------------------------------------------

stats = (
    vitals
    .groupby(
        [
            "stay_id",
            "signal"
        ]
    )
    ["valuenum"]
    .agg(
        mean="mean",
        min="min",
        max="max",
        std="std",
        last="last"
    )
    .reset_index()
)


# ---------------------------------------------------------
# Convert long format to one row per ICU stay
# ---------------------------------------------------------

features = stats.pivot(
    index="stay_id",
    columns="signal",
    values=[
        "mean",
        "min",
        "max",
        "std",
        "last"
    ]
)


features.columns = [
    f"{signal}_{stat}"
    for stat, signal
    in features.columns
]


features = (
    features
    .reset_index()
)


# ---------------------------------------------------------
# Add demographics and label
# ---------------------------------------------------------

features = cohort[
    [
        "subject_id",
        "stay_id",
        "anchor_age",
        "gender",
        "mortality"
    ]
].merge(
    features,
    on="stay_id",
    how="left"
)


# Encode gender
features["gender_male"] = (
    features["gender"]
    .eq("M")
    .astype(int)
)

features = features.drop(
    columns=["gender"]
)


# ---------------------------------------------------------
# Missing-data handling
#
# Require at least one measurement for each vital sign
# ---------------------------------------------------------

required_signals = [
    "heart_rate_mean",
    "map_mean",
    "resp_rate_mean",
    "spo2_mean",
    "temperature_mean"
]


complete_signal_mask = (
    features[
        required_signals
    ]
    .notna()
    .all(axis=1)
)


before_filter = len(features)

features = features[
    complete_signal_mask
].copy()


# Standard deviation can be NaN if only one observation exists.
# Replace those values with zero.
std_columns = [
    column
    for column in features.columns
    if column.endswith("_std")
]

features[
    std_columns
] = features[
    std_columns
].fillna(0)


# ---------------------------------------------------------
# Final quality check
# ---------------------------------------------------------

numeric_feature_columns = [
    column
    for column in features.columns
    if column not in [
        "subject_id",
        "stay_id",
        "mortality"
    ]
]


nan_count = (
    features[
        numeric_feature_columns
    ]
    .isna()
    .sum()
    .sum()
)


# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

features.to_csv(
    OUTPUT_FILE,
    index=False
)


# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------

positive = int(
    features["mortality"].sum()
)

negative = (
    len(features)
    - positive
)


print(
    "\n========== MIMIC-IV FEATURE MATRIX =========="
)

print(
    f"Original cohort:          {before_filter}"
)

print(
    f"Patients with all "
    f"5 vital signs:           {len(features)}"
)

print(
    f"Survived (0):             {negative}"
)

print(
    f"Died (1):                 {positive}"
)

print(
    f"Mortality prevalence:     "
    f"{100 * positive / len(features):.2f}%"
)

print(
    f"\nNumeric features:          "
    f"{len(numeric_feature_columns)}"
)

print(
    f"NaN values:               "
    f"{nan_count}"
)

print(
    f"Final matrix shape:        "
    f"{features.shape}"
)

print("\nSaved:")
print(
    "mimic_mortality_features.csv"
)

print(
    "\n========== STEP 2 COMPLETED =========="
)