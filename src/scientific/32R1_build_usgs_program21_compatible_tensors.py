"""
==========================================================================================
Program32R1
USGS -> Program21-compatible frozen GRU-D tensor reconstruction

Scientific role
---------------
Repair the Program32 external adapter without changing:
    - frozen USGS site selection,
    - frozen external time window,
    - Program21 GRU-D checkpoints,
    - Program21 TRAIN-only input scaler,
    - model hyperparameters.

IMPORTANT
---------
This program ONLY constructs and audits input tensors.

It DOES NOT:
    - train,
    - refit,
    - tune,
    - run GRU-D inference,
    - select stations after seeing results,
    - modify old Program32 outputs.

Authoritative Program21 input contract
--------------------------------------
Feature order:
    0 water_temperature
    1 ph
    2 dissolved_oxygen
    3 conductivity
    4 turbidity
    5 permanganate_index
    6 ammonia_nitrogen
    7 total_phosphorus
    8 total_nitrogen

History:
    12 states, 4 h interval
    t-44h, ..., t
    includes forecast origin t

X:
    TRAIN-standardized raw value ONLY where M=1
    zero otherwise

M:
    valid state update between consecutive decision times

Delta:
    elapsed hours since previous M=1 decision-time state,
    computed independently for every channel

X_last0:
    most recent valid state strictly before input_start,
    TRAIN-standardized;
    zero (= TRAIN empirical mean) when unavailable

USGS-specific frozen interpretation
-----------------------------------
USGS raw numeric measurement:
    valid observation event

blank/NaN + blank qualifier:
    no new event for that variable

RDB format row (14n / 10s):
    discarded through invalid datetime parsing

non-numeric tokens such as Eqp:
    not converted to observations;
    audited separately

No synthetic source_missing event is manufactured.

Structural missing channels (Program21 channels 5-8):
    X = 0
    M = 0
    X_last0 = 0
    Delta follows the same Program21 continuous decision-grid rule.

Labels:
    dissolved oxygen at exact t+4h / t+12h / t+24h raw observation times.
    All three targets are required, preserving the previous Program32
    three-horizon external-cohort rule.

==========================================================================================
"""

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

from pathlib import Path
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# ==========================================================================================
# Paths
# ==========================================================================================

ROOT = _ems_work_root() / '.'

RAW_DIR = _ems_work_root() / 'data/external/USGS/raw'

PROTOCOL_FILE = (
    _ems_work_root() / 'data/external/USGS/protocol/program32B_usgs_external_validation_protocol.json'
)

SCALER_FILE = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_input_scaler.json'
)

PROGRAM21_MANIFEST = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'
)

OUTPUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

X_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X.npy'
M_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/M.npy'
DELTA_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Delta.npy'
X_LAST0_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X_last0.npy'
Y_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y.npy'
Y_MASK_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y_mask.npy'

METADATA_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/metadata.parquet'

VALIDATION_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_validation.xlsx'
MANIFEST_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'
RUN_INFO_PATH = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_run_info.json'


# ==========================================================================================
# Program21 frozen contract
# ==========================================================================================

FEATURE_ORDER = [
    "water_temperature",
    "ph",
    "dissolved_oxygen",
    "conductivity",
    "turbidity",
    "permanganate_index",
    "ammonia_nitrogen",
    "total_phosphorus",
    "total_nitrogen",
]

USGS_SOURCE_CODES = {
    "water_temperature": "00010",
    "ph": "00400",
    "dissolved_oxygen": "00300",
    "conductivity": "00095",
    "turbidity": "63680",
}

MAPPED_FEATURES = list(USGS_SOURCE_CODES.keys())

STRUCTURAL_MISSING_FEATURES = [
    "permanganate_index",
    "ammonia_nitrogen",
    "total_phosphorus",
    "total_nitrogen",
]

FEATURE_INDEX = {
    f: i
    for i, f in enumerate(FEATURE_ORDER)
}

HISTORY_STEPS = 12
GRID_HOURS = 4
SPAN_HOURS = 44

HORIZONS = [4, 12, 24]

INPUT_DIM = 9

NS_PER_HOUR = 3_600_000_000_000


# ==========================================================================================
# Utilities
# ==========================================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def find_datetime_col(columns):
    for c in columns:
        if c.lower() == "datetime":
            return c

    for c in columns:
        if "date" in c.lower() or "time" in c.lower():
            return c

    return None


def find_value_col(columns, code):
    candidates = [
        c
        for c in columns
        if code in c
        and not c.lower().endswith("_cd")
    ]

    if not candidates:
        return None

    return candidates[0]


def find_qualifier_col(columns, code):
    candidates = [
        c
        for c in columns
        if code in c
        and c.lower().endswith("_cd")
    ]

    if not candidates:
        return None

    return candidates[0]


def floor_4h(ts):
    return pd.Timestamp(ts).floor("4h")


def ceil_4h(ts):
    return pd.Timestamp(ts).ceil("4h")


# ==========================================================================================
# Load frozen assets
# ==========================================================================================

print("=" * 120)
print("Program32R1 - Build Program21-compatible USGS GRU-D tensors")
print("NO TRAINING / NO REFIT / NO TUNING / NO MODEL INFERENCE")
print("=" * 120)

required = [
    RAW_DIR,
    PROTOCOL_FILE,
    SCALER_FILE,
    PROGRAM21_MANIFEST,
]

print("\n[1] Required asset audit")

for p in required:
    print(
        f"{str(p):100s}",
        "PASS" if p.exists() else "MISSING"
    )

if not all(p.exists() for p in required):
    raise RuntimeError(
        "Required frozen asset missing."
    )


with open(
    PROTOCOL_FILE,
    "r",
    encoding="utf-8"
) as f:
    protocol = json.load(f)


with open(
    SCALER_FILE,
    "r",
    encoding="utf-8"
) as f:
    scaler = json.load(f)


with open(
    PROGRAM21_MANIFEST,
    "r",
    encoding="utf-8"
) as f:
    p21_manifest = json.load(f)


# ==========================================================================================
# Validate Program21 contract
# ==========================================================================================

print("\n[2] Program21 frozen contract audit")


if p21_manifest.get("history_steps") != HISTORY_STEPS:
    raise RuntimeError(
        "Program21 HISTORY_STEPS mismatch."
    )

if (
    p21_manifest.get(
        "history_interval_hours"
    )
    != GRID_HOURS
):
    raise RuntimeError(
        "Program21 grid interval mismatch."
    )

if (
    p21_manifest.get(
        "history_elapsed_span_hours"
    )
    != SPAN_HOURS
):
    raise RuntimeError(
        "Program21 history span mismatch."
    )

if (
    list(
        p21_manifest.get(
            "indicators",
            []
        )
    )
    != FEATURE_ORDER
):
    raise RuntimeError(
        "Program21 feature order mismatch."
    )


for feature in FEATURE_ORDER:

    if feature not in scaler["features"]:
        raise RuntimeError(
            f"Scaler missing feature: {feature}"
        )

    mean = float(
        scaler["features"][feature]["mean"]
    )

    std = float(
        scaler["features"][feature]["std"]
    )

    if not np.isfinite(mean):
        raise RuntimeError(
            f"Invalid mean: {feature}"
        )

    if not np.isfinite(std) or std <= 0:
        raise RuntimeError(
            f"Invalid std: {feature}"
        )


INPUT_MEAN = np.asarray(
    [
        scaler["features"][f]["mean"]
        for f in FEATURE_ORDER
    ],
    dtype=np.float64,
)

INPUT_STD = np.asarray(
    [
        scaler["features"][f]["std"]
        for f in FEATURE_ORDER
    ],
    dtype=np.float64,
)


print(
    "history_steps           =",
    HISTORY_STEPS
)

print(
    "history_interval_hours  =",
    GRID_HOURS
)

print(
    "history_span_hours      =",
    SPAN_HOURS
)

print(
    "feature_order           =",
    FEATURE_ORDER
)

print(
    "scaler_fit_scope        =",
    scaler.get("fit_scope")
)


# ==========================================================================================
# Frozen external protocol
# ==========================================================================================

print("\n[3] Frozen USGS protocol")

FROZEN_SITES = list(
    protocol["site_ids"]
)

if len(FROZEN_SITES) != int(
    protocol["n_selected_sites"]
):
    raise RuntimeError(
        "Frozen USGS site-count mismatch."
    )


PROTOCOL_START = pd.Timestamp(
    protocol["time_window"]["start"]
)

# end date is inclusive
PROTOCOL_END = (
    pd.Timestamp(
        protocol["time_window"]["end"]
    )
    +
    pd.Timedelta(days=1)
    -
    pd.Timedelta(microseconds=1)
)


print(
    "selected_sites =",
    len(FROZEN_SITES)
)

print(
    "time_start     =",
    PROTOCOL_START
)

print(
    "time_end       =",
    PROTOCOL_END
)


# ==========================================================================================
# Read one frozen station's raw measurement events
# ==========================================================================================

def load_station_events(
    station_id: str
):

    path = (
        RAW_DIR
        /
        f"{station_id}.rdb"
    )

    audit = {
        "station_id": station_id,
        "raw_file_exists": path.exists(),
        "raw_rows": 0,
        "valid_datetime_rows": 0,
        "duplicate_timestamp_rows": 0,
        "non_numeric_tokens_total": 0,
    }

    if not path.exists():
        return None, audit


    # Header only first
    header = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        dtype=str,
        nrows=0,
    )

    columns = list(
        header.columns
    )

    dt_col = find_datetime_col(
        columns
    )

    if dt_col is None:
        audit[
            "error"
        ] = "NO_DATETIME_COLUMN"

        return None, audit


    value_cols = {}
    qualifier_cols = {}

    for feature, code in (
        USGS_SOURCE_CODES.items()
    ):

        value_cols[
            feature
        ] = find_value_col(
            columns,
            code,
        )

        qualifier_cols[
            feature
        ] = find_qualifier_col(
            columns,
            code,
        )


    usecols = [dt_col]

    for feature in MAPPED_FEATURES:

        v = value_cols[feature]
        q = qualifier_cols[feature]

        if v is not None:
            usecols.append(v)

        if q is not None:
            usecols.append(q)


    usecols = list(
        dict.fromkeys(usecols)
    )


    df = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        dtype=str,
        usecols=usecols,
    )

    audit[
        "raw_rows"
    ] = int(len(df))


    timestamp = pd.to_datetime(
        df[dt_col],
        errors="coerce",
    )

    valid_time = (
        timestamp.notna()
        &
        (timestamp >= PROTOCOL_START)
        &
        (timestamp <= PROTOCOL_END)
    )

    df = (
        df.loc[
            valid_time
        ]
        .copy()
    )

    timestamp = (
        timestamp.loc[
            valid_time
        ]
        .copy()
    )

    df[
        "__timestamp"
    ] = timestamp.values


    audit[
        "valid_datetime_rows"
    ] = int(len(df))


    audit[
        "duplicate_timestamp_rows"
    ] = int(
        df["__timestamp"]
        .duplicated(
            keep=False
        )
        .sum()
    )


    event_tables = {}


    for feature in MAPPED_FEATURES:

        vcol = value_cols[
            feature
        ]

        qcol = qualifier_cols[
            feature
        ]


        if vcol is None:

            event_tables[
                feature
            ] = pd.DataFrame(
                columns=[
                    "timestamp",
                    "value",
                ]
            )

            audit[
                f"{feature}__column_present"
            ] = False

            audit[
                f"{feature}__valid_events"
            ] = 0

            audit[
                f"{feature}__nonnumeric_nonblank"
            ] = 0

            continue


        audit[
            f"{feature}__column_present"
        ] = True


        raw = (
            df[vcol]
            .astype("string")
        )

        numeric = pd.to_numeric(
            raw,
            errors="coerce",
        )


        nonblank = (
            raw.notna()
            &
            (
                raw.str.strip()
                != ""
            )
        )

        nonnumeric = (
            nonblank
            &
            numeric.isna()
        )


        n_nonnumeric = int(
            nonnumeric.sum()
        )

        audit[
            f"{feature}__nonnumeric_nonblank"
        ] = n_nonnumeric

        audit[
            "non_numeric_tokens_total"
        ] += n_nonnumeric


        if qcol is not None:

            qualifier = (
                df[qcol]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            missing_value_with_qualifier = (
                numeric.isna()
                &
                (
                    qualifier
                    != ""
                )
                &
                ~nonnumeric
            )

            audit[
                f"{feature}__missing_value_with_nonempty_qualifier"
            ] = int(
                missing_value_with_qualifier.sum()
            )

        else:

            audit[
                f"{feature}__missing_value_with_nonempty_qualifier"
            ] = 0


        valid = (
            np.isfinite(
                numeric.to_numpy(
                    dtype=np.float64
                )
            )
        )


        events = pd.DataFrame(
            {
                "timestamp":
                    df.loc[
                        valid,
                        "__timestamp"
                    ].values,

                "value":
                    numeric.loc[
                        valid
                    ].to_numpy(
                        dtype=np.float64
                    ),
            }
        )


        events = (
            events
            .sort_values(
                "timestamp",
                kind="stable",
            )
            .drop_duplicates(
                subset=[
                    "timestamp"
                ],
                keep="last",
            )
            .reset_index(
                drop=True
            )
        )


        event_tables[
            feature
        ] = events


        audit[
            f"{feature}__valid_events"
        ] = int(
            len(events)
        )


        if len(events) > 0:

            audit[
                f"{feature}__first_event"
            ] = str(
                events[
                    "timestamp"
                ].iloc[0]
            )

            audit[
                f"{feature}__last_event"
            ] = str(
                events[
                    "timestamp"
                ].iloc[-1]
            )

            audit[
                f"{feature}__value_min"
            ] = float(
                events[
                    "value"
                ].min()
            )

            audit[
                f"{feature}__value_max"
            ] = float(
                events[
                    "value"
                ].max()
            )


    any_times = []

    for feature in MAPPED_FEATURES:

        events = event_tables[
            feature
        ]

        if len(events) > 0:

            any_times.append(
                events[
                    "timestamp"
                ].iloc[0]
            )

            any_times.append(
                events[
                    "timestamp"
                ].iloc[-1]
            )


    if not any_times:

        audit[
            "error"
        ] = "NO_VALID_NUMERIC_EVENTS"

        return event_tables, audit


    audit[
        "first_any_event"
    ] = str(
        min(any_times)
    )

    audit[
        "last_any_event"
    ] = str(
        max(any_times)
    )


    return event_tables, audit


# ==========================================================================================
# Decision grid + exact future labels
# ==========================================================================================

def build_decision_grid(
    event_tables
):

    starts = []
    ends = []

    for feature in MAPPED_FEATURES:

        events = event_tables[
            feature
        ]

        if len(events) == 0:
            continue

        starts.append(
            pd.Timestamp(
                events[
                    "timestamp"
                ].iloc[0]
            )
        )

        ends.append(
            pd.Timestamp(
                events[
                    "timestamp"
                ].iloc[-1]
            )
        )


    if not starts:

        return None


    active_start = max(
        PROTOCOL_START,
        min(starts),
    )

    active_end = min(
        PROTOCOL_END,
        max(ends),
    )


    grid_start = ceil_4h(
        active_start
    )

    grid_end = floor_4h(
        active_end
    )


    if grid_end < grid_start:

        return None


    grid = pd.date_range(
        start=grid_start,
        end=grid_end,
        freq="4h",
    )


    if len(grid) < HISTORY_STEPS:

        return None


    return grid


def exact_do_labels(
    grid,
    event_tables,
):

    do_events = event_tables[
        "dissolved_oxygen"
    ]

    n = len(grid)

    Y = np.full(
        (
            n,
            len(HORIZONS),
        ),
        np.nan,
        dtype=np.float32,
    )


    if len(do_events) == 0:

        return Y


    do_t = (
        pd.to_datetime(
            do_events[
                "timestamp"
            ]
        )
        .to_numpy(
            dtype="datetime64[ns]"
        )
        .astype(
            np.int64
        )
    )

    do_v = (
        do_events[
            "value"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    grid_int = (
        grid
        .to_numpy(
            dtype="datetime64[ns]"
        )
        .astype(
            np.int64
        )
    )


    for h_idx, horizon in enumerate(
        HORIZONS
    ):

        target_int = (
            grid_int
            +
            int(
                horizon
                *
                NS_PER_HOUR
            )
        )

        pos = np.searchsorted(
            do_t,
            target_int,
            side="left",
        )

        inside = (
            pos
            <
            len(do_t)
        )

        exact = np.zeros(
            n,
            dtype=bool,
        )

        exact[
            inside
        ] = (
            do_t[
                pos[
                    inside
                ]
            ]
            ==
            target_int[
                inside
            ]
        )

        valid = (
            inside
            &
            exact
        )

        Y[
            valid,
            h_idx
        ] = (
            do_v[
                pos[
                    valid
                ]
            ]
            .astype(
                np.float32
            )
        )


    return Y


# ==========================================================================================
# Build one station's Program21 decision-state tensors
# ==========================================================================================

def build_station_state(
    grid,
    event_tables,
):

    n = len(grid)


    X_state = np.zeros(
        (
            n,
            INPUT_DIM,
        ),
        dtype=np.float32,
    )

    M_state = np.zeros(
        (
            n,
            INPUT_DIM,
        ),
        dtype=np.uint8,
    )

    Delta_state = np.zeros(
        (
            n,
            INPUT_DIM,
        ),
        dtype=np.float32,
    )

    previous_standardized = np.zeros(
        (
            n,
            INPUT_DIM,
        ),
        dtype=np.float32,
    )

    held_physical = np.full(
        (
            n,
            INPUT_DIM,
        ),
        np.nan,
        dtype=np.float64,
    )


    grid_int = (
        grid
        .to_numpy(
            dtype="datetime64[ns]"
        )
        .astype(
            np.int64
        )
    )


    # ------------------------------------------------------------------
    # Five USGS-observed features
    # ------------------------------------------------------------------

    for feature in MAPPED_FEATURES:

        j = FEATURE_INDEX[
            feature
        ]

        events = event_tables[
            feature
        ]


        if len(events) == 0:

            # No event ever observed.
            # X/M/X_last0 remain 0.
            # Delta handled below.
            continue


        event_t = (
            pd.to_datetime(
                events[
                    "timestamp"
                ]
            )
            .to_numpy(
                dtype="datetime64[ns]"
            )
            .astype(
                np.int64
            )
        )

        event_v = (
            events[
                "value"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )


        # Latest valid event available by each 4h decision time
        selected_idx = (
            np.searchsorted(
                event_t,
                grid_int,
                side="right",
            )
            -
            1
        )


        has_state = (
            selected_idx
            >=
            0
        )


        # Current held physical value
        held_physical[
            has_state,
            j
        ] = (
            event_v[
                selected_idx[
                    has_state
                ]
            ]
        )


        # Program07/21-style update:
        # current source state differs from previous decision point
        previous_idx = np.empty(
            n,
            dtype=np.int64,
        )

        previous_idx[0] = -1

        if n > 1:
            previous_idx[
                1:
            ] = selected_idx[
                :-1
            ]


        update = (
            has_state
            &
            (
                selected_idx
                !=
                previous_idx
            )
        )


        M_state[
            update,
            j
        ] = 1


        raw_update = (
            event_v[
                selected_idx[
                    update
                ]
            ]
        )


        standardized_update = (
            (
                raw_update
                -
                INPUT_MEAN[
                    j
                ]
            )
            /
            INPUT_STD[
                j
            ]
        )


        if not np.isfinite(
            standardized_update
        ).all():

            raise RuntimeError(
                f"{feature}: non-finite standardized update."
            )


        X_state[
            update,
            j
        ] = (
            standardized_update
            .astype(
                np.float32
            )
        )


    # ------------------------------------------------------------------
    # Canonical Program21 Delta + X_last0 precursor
    # ------------------------------------------------------------------

    for j in range(
        INPUT_DIM
    ):

        last_update_idx = -1

        last_std_value = 0.0
        last_std_found = False


        for k in range(
            n
        ):

            # X_last0 precursor:
            # latest valid M=1 state STRICTLY before current grid point
            if last_std_found:

                previous_standardized[
                    k,
                    j
                ] = (
                    last_std_value
                )

            else:

                previous_standardized[
                    k,
                    j
                ] = 0.0


            # Program21 delta is based on previous valid M=1 decision state
            if last_update_idx < 0:

                delta_hours = (
                    grid_int[
                        k
                    ]
                    -
                    grid_int[
                        0
                    ]
                ) / NS_PER_HOUR

            else:

                delta_hours = (
                    grid_int[
                        k
                    ]
                    -
                    grid_int[
                        last_update_idx
                    ]
                ) / NS_PER_HOUR


            if delta_hours < 0:

                raise RuntimeError(
                    "Negative Delta encountered."
                )


            Delta_state[
                k,
                j
            ] = float(
                delta_hours
            )


            # Only AFTER computing previous-state quantities
            # does current M=1 become the new last observation.
            if M_state[
                k,
                j
            ] == 1:

                last_update_idx = k

                last_std_value = float(
                    X_state[
                        k,
                        j
                    ]
                )

                last_std_found = True


    return (
        X_state,
        M_state,
        Delta_state,
        previous_standardized,
        held_physical,
    )


# ==========================================================================================
# Determine eligible forecast origins
# ==========================================================================================

def eligible_origins(
    grid,
    Y_grid,
):

    n = len(grid)

    valid_history = (
        np.arange(
            n
        )
        >=
        (
            HISTORY_STEPS
            -
            1
        )
    )


    # Preserve old external cohort concept:
    # all 4/12/24 h labels required.
    valid_labels = (
        np.isfinite(
            Y_grid
        )
        .all(
            axis=1
        )
    )


    eligible = (
        valid_history
        &
        valid_labels
    )


    return np.where(
        eligible
    )[0]


# ==========================================================================================
# PASS 1 — freeze sample count
# ==========================================================================================

print("\n[4] PASS 1 - Frozen site scan and sample counting")

start_time = time.perf_counter()

station_audit_rows = []
station_sample_counts = []

TOTAL_N = 0


for site_idx, station_id in enumerate(
    FROZEN_SITES,
    start=1,
):

    print(
        f"[{site_idx:02d}/{len(FROZEN_SITES):02d}]",
        station_id,
    )


    event_tables, audit = (
        load_station_events(
            station_id
        )
    )


    if event_tables is None:

        audit[
            "decision_grid_rows"
        ] = 0

        audit[
            "eligible_samples"
        ] = 0

        station_audit_rows.append(
            audit
        )

        station_sample_counts.append(
            {
                "station_id":
                    station_id,

                "eligible_samples":
                    0,
            }
        )

        continue


    grid = build_decision_grid(
        event_tables
    )


    if grid is None:

        audit[
            "decision_grid_rows"
        ] = 0

        audit[
            "eligible_samples"
        ] = 0

        station_audit_rows.append(
            audit
        )

        station_sample_counts.append(
            {
                "station_id":
                    station_id,

                "eligible_samples":
                    0,
            }
        )

        continue


    Y_grid = exact_do_labels(
        grid,
        event_tables,
    )


    origins = eligible_origins(
        grid,
        Y_grid,
    )


    n_station = int(
        len(origins)
    )


    TOTAL_N += n_station


    audit[
        "decision_grid_rows"
    ] = int(
        len(grid)
    )

    audit[
        "decision_grid_start"
    ] = str(
        grid[0]
    )

    audit[
        "decision_grid_end"
    ] = str(
        grid[-1]
    )

    audit[
        "eligible_samples"
    ] = n_station


    station_audit_rows.append(
        audit
    )


    station_sample_counts.append(
        {
            "station_id":
                station_id,

            "eligible_samples":
                n_station,
        }
    )


print("\nFrozen total eligible samples =", TOTAL_N)


if TOTAL_N <= 0:

    raise RuntimeError(
        "No eligible USGS samples after repaired contract."
    )


# ==========================================================================================
# Allocate repaired tensors
# ==========================================================================================

print("\n[5] Allocating repaired tensors")

X = open_memmap(
    X_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        TOTAL_N,
        HISTORY_STEPS,
        INPUT_DIM,
    ),
)

M = open_memmap(
    M_PATH,
    mode="w+",
    dtype=np.uint8,
    shape=(
        TOTAL_N,
        HISTORY_STEPS,
        INPUT_DIM,
    ),
)

Delta = open_memmap(
    DELTA_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        TOTAL_N,
        HISTORY_STEPS,
        INPUT_DIM,
    ),
)

X_last0 = open_memmap(
    X_LAST0_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        TOTAL_N,
        INPUT_DIM,
    ),
)

Y = open_memmap(
    Y_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        TOTAL_N,
        len(HORIZONS),
    ),
)

Y_mask = open_memmap(
    Y_MASK_PATH,
    mode="w+",
    dtype=np.uint8,
    shape=(
        TOTAL_N,
        len(HORIZONS),
    ),
)


# ==========================================================================================
# PASS 2 — exact tensor construction
# ==========================================================================================

print("\n[6] PASS 2 - Exact Program21-compatible tensor construction")

cursor = 0

metadata_parts = []

feature_event_counts = {
    f: 0
    for f in FEATURE_ORDER
}

feature_total_grid = {
    f: 0
    for f in FEATURE_ORDER
}


for site_idx, station_id in enumerate(
    FROZEN_SITES,
    start=1,
):

    print(
        f"[{site_idx:02d}/{len(FROZEN_SITES):02d}]",
        station_id,
    )


    event_tables, _ = (
        load_station_events(
            station_id
        )
    )


    if event_tables is None:
        continue


    grid = build_decision_grid(
        event_tables
    )


    if grid is None:
        continue


    Y_grid = exact_do_labels(
        grid,
        event_tables,
    )


    origins = eligible_origins(
        grid,
        Y_grid,
    )


    if len(origins) == 0:
        continue


    (
        X_state,
        M_state,
        Delta_state,
        previous_standardized,
        held_physical,
    ) = build_station_state(
        grid,
        event_tables,
    )


    n_station = len(
        origins
    )

    end = (
        cursor
        +
        n_station
    )


    # Fill sample by sample.
    # n per station is modest; clarity is preferred over opaque vectorization.
    for local_idx, origin_idx in enumerate(
        origins
    ):

        out_idx = (
            cursor
            +
            local_idx
        )


        start_idx = (
            origin_idx
            -
            (
                HISTORY_STEPS
                -
                1
            )
        )


        X[
            out_idx
        ] = X_state[
            start_idx:
            origin_idx + 1
        ]


        M[
            out_idx
        ] = M_state[
            start_idx:
            origin_idx + 1
        ]


        Delta[
            out_idx
        ] = Delta_state[
            start_idx:
            origin_idx + 1
        ]


        X_last0[
            out_idx
        ] = previous_standardized[
            start_idx
        ]


        Y[
            out_idx
        ] = Y_grid[
            origin_idx
        ]


        Y_mask[
            out_idx
        ] = 1


    # audit event/update rates
    for feature in FEATURE_ORDER:

        j = FEATURE_INDEX[
            feature
        ]

        feature_event_counts[
            feature
        ] += int(
            M_state.sum(
                axis=0
            )[
                j
            ]
        )

        feature_total_grid[
            feature
        ] += int(
            len(grid)
        )


    origin_times = grid[
        origins
    ]


    input_start_times = grid[
        origins
        -
        (
            HISTORY_STEPS
            -
            1
        )
    ]


    current_do = held_physical[
        origins,
        FEATURE_INDEX[
            "dissolved_oxygen"
        ],
    ]


    metadata_parts.append(
        pd.DataFrame(
            {
                "sample_id":
                    np.arange(
                        cursor,
                        end,
                        dtype=np.int64,
                    ),

                "station_id":
                    station_id,

                "decision_time":
                    origin_times,

                "input_start":
                    input_start_times,

                "input_end":
                    origin_times,

                "current_DO":
                    current_do,

                "Y_4h":
                    Y_grid[
                        origins,
                        0
                    ],

                "Y_12h":
                    Y_grid[
                        origins,
                        1
                    ],

                "Y_24h":
                    Y_grid[
                        origins,
                        2
                    ],
            }
        )
    )


    cursor = end


if cursor != TOTAL_N:

    raise RuntimeError(
        f"PASS1/PASS2 count mismatch: "
        f"expected={TOTAL_N}, built={cursor}"
    )


for arr in [
    X,
    M,
    Delta,
    X_last0,
    Y,
    Y_mask,
]:
    arr.flush()


metadata = pd.concat(
    metadata_parts,
    ignore_index=True,
)

metadata.to_parquet(
    METADATA_PATH,
    index=False,
)


# ==========================================================================================
# Hard tensor QA
# ==========================================================================================

print("\n[7] Hard tensor QA")

X_r = np.load(
    X_PATH,
    mmap_mode="r",
)

M_r = np.load(
    M_PATH,
    mmap_mode="r",
)

D_r = np.load(
    DELTA_PATH,
    mmap_mode="r",
)

X0_r = np.load(
    X_LAST0_PATH,
    mmap_mode="r",
)

Y_r = np.load(
    Y_PATH,
    mmap_mode="r",
)

YM_r = np.load(
    Y_MASK_PATH,
    mmap_mode="r",
)


checks = {}


checks[
    "X_shape"
] = (
    X_r.shape
    ==
    (
        TOTAL_N,
        12,
        9,
    )
)

checks[
    "M_shape"
] = (
    M_r.shape
    ==
    (
        TOTAL_N,
        12,
        9,
    )
)

checks[
    "Delta_shape"
] = (
    D_r.shape
    ==
    (
        TOTAL_N,
        12,
        9,
    )
)

checks[
    "X_last0_shape"
] = (
    X0_r.shape
    ==
    (
        TOTAL_N,
        9,
    )
)

checks[
    "Y_shape"
] = (
    Y_r.shape
    ==
    (
        TOTAL_N,
        3,
    )
)

checks[
    "M_binary"
] = bool(
    np.all(
        (
            M_r == 0
        )
        |
        (
            M_r == 1
        )
    )
)

checks[
    "Y_mask_all_one"
] = bool(
    np.all(
        YM_r
        ==
        1
    )
)

checks[
    "X_finite"
] = bool(
    np.isfinite(
        X_r
    ).all()
)

checks[
    "Delta_finite"
] = bool(
    np.isfinite(
        D_r
    ).all()
)

checks[
    "Delta_nonnegative"
] = bool(
    np.all(
        D_r
        >=
        0
    )
)

checks[
    "X_last0_finite"
] = bool(
    np.isfinite(
        X0_r
    ).all()
)

checks[
    "Y_finite"
] = bool(
    np.isfinite(
        Y_r
    ).all()
)


# X must be zero where M=0
# small chunking to avoid a huge temporary array
x_zero_when_m0 = True

chunk = 50_000

for start in range(
    0,
    TOTAL_N,
    chunk,
):

    end = min(
        TOTAL_N,
        start + chunk,
    )

    x_chunk = np.asarray(
        X_r[
            start:end
        ]
    )

    m_chunk = np.asarray(
        M_r[
            start:end
        ]
    )

    bad = (
        (
            m_chunk
            ==
            0
        )
        &
        (
            x_chunk
            !=
            0
        )
    )

    if np.any(
        bad
    ):

        x_zero_when_m0 = False

        break


checks[
    "X_zero_when_M_zero"
] = x_zero_when_m0


# Structural missing channels 5:9
checks[
    "structural_X_zero"
] = bool(
    np.all(
        X_r[
            :,
            :,
            5:
        ]
        ==
        0
    )
)

checks[
    "structural_M_zero"
] = bool(
    np.all(
        M_r[
            :,
            :,
            5:
        ]
        ==
        0
    )
)

checks[
    "structural_X_last0_zero"
] = bool(
    np.all(
        X0_r[
            :,
            5:
        ]
        ==
        0
    )
)


# Metadata timing contract
decision_time = pd.to_datetime(
    metadata[
        "decision_time"
    ]
)

input_start = pd.to_datetime(
    metadata[
        "input_start"
    ]
)

input_end = pd.to_datetime(
    metadata[
        "input_end"
    ]
)


checks[
    "input_end_equals_decision_time"
] = bool(
    (
        input_end
        ==
        decision_time
    )
    .all()
)

checks[
    "history_span_exact_44h"
] = bool(
    (
        (
            input_end
            -
            input_start
        )
        .dt
        .total_seconds()
        .div(
            3600
        )
        ==
        44
    )
    .all()
)


HARD_VALIDATION_PASS = bool(
    all(
        checks.values()
    )
)


# ==========================================================================================
# QA summaries
# ==========================================================================================

print(
    "hard_validation_pass =",
    HARD_VALIDATION_PASS
)


validation_df = pd.DataFrame(
    [
        {
            "check":
                k,

            "status":
                (
                    "PASS"
                    if v
                    else "FAIL"
                )
        }
        for k, v in (
            checks.items()
        )
    ]
)


station_audit_df = pd.DataFrame(
    station_audit_rows
)


station_counts_df = pd.DataFrame(
    station_sample_counts
)


feature_rows = []

for feature in FEATURE_ORDER:

    j = FEATURE_INDEX[
        feature
    ]


    measurement_rate = (
        float(
            feature_event_counts[
                feature
            ]
        )
        /
        float(
            feature_total_grid[
                feature
            ]
        )
        if feature_total_grid[
            feature
        ] > 0
        else np.nan
    )


    # observed standardized values only
    values = []

    for start in range(
        0,
        TOTAL_N,
        50_000,
    ):

        end = min(
            TOTAL_N,
            start + 50_000,
        )

        x_chunk = np.asarray(
            X_r[
                start:end,
                :,
                j
            ]
        )

        m_chunk = np.asarray(
            M_r[
                start:end,
                :,
                j
            ]
        )

        observed_values = (
            x_chunk[
                m_chunk
                ==
                1
            ]
        )

        if len(
            observed_values
        ) > 0:

            values.append(
                observed_values
            )


    if values:

        values = np.concatenate(
            values
        )

        mean_z = float(
            np.mean(
                values
            )
        )

        std_z = float(
            np.std(
                values
            )
        )

        min_z = float(
            np.min(
                values
            )
        )

        max_z = float(
            np.max(
                values
            )
        )

        n_observed_tensor_cells = int(
            len(
                values
            )
        )

    else:

        mean_z = np.nan
        std_z = np.nan
        min_z = np.nan
        max_z = np.nan
        n_observed_tensor_cells = 0


    feature_rows.append(
        {
            "feature":
                feature,

            "feature_index":
                j,

            "USGS_source_code":
                USGS_SOURCE_CODES.get(
                    feature,
                    "STRUCTURAL_MISSING",
                ),

            "TRAIN_mean":
                float(
                    INPUT_MEAN[
                        j
                    ]
                ),

            "TRAIN_std":
                float(
                    INPUT_STD[
                        j
                    ]
                ),

            "station_timeline_update_rate":
                measurement_rate,

            "tensor_observed_cells":
                n_observed_tensor_cells,

            "external_standardized_mean":
                mean_z,

            "external_standardized_std":
                std_z,

            "external_standardized_min":
                min_z,

            "external_standardized_max":
                max_z,
        }
    )


feature_df = pd.DataFrame(
    feature_rows
)


summary_df = pd.DataFrame(
    [
        {
            "program":
                "32R1",

            "selected_sites":
                len(
                    FROZEN_SITES
                ),

            "sites_with_samples":
                int(
                    (
                        station_counts_df[
                            "eligible_samples"
                        ]
                        >
                        0
                    )
                    .sum()
                ),

            "total_samples":
                TOTAL_N,

            "history_steps":
                HISTORY_STEPS,

            "grid_hours":
                GRID_HOURS,

            "history_span_hours":
                SPAN_HOURS,

            "input_dim":
                INPUT_DIM,

            "label_dim":
                len(
                    HORIZONS
                ),

            "hard_validation_pass":
                HARD_VALIDATION_PASS,

            "model_inference_run":
                False,

            "training_run":
                False,

            "tuning_run":
                False,
        }
    ]
)


with pd.ExcelWriter(
    VALIDATION_PATH,
    engine="openpyxl",
) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="checks",
        index=False,
    )

    station_counts_df.to_excel(
        writer,
        sheet_name="station_counts",
        index=False,
    )

    station_audit_df.to_excel(
        writer,
        sheet_name="raw_station_audit",
        index=False,
    )

    feature_df.to_excel(
        writer,
        sheet_name="feature_audit",
        index=False,
    )


# ==========================================================================================
# Manifest and run info
# ==========================================================================================

manifest = {
    "program":
        "32R1",

    "scientific_role":
        (
            "repaired USGS adapter matching "
            "Program21 frozen GRU-D input contract"
        ),

    "model_inference_run":
        False,

    "training_run":
        False,

    "hyperparameter_tuning":
        False,

    "station_selection":
        "Program32B frozen 30-site protocol",

    "station_selection_file":
        str(
            PROTOCOL_FILE
        ),

    "station_selection_sha256":
        sha256_file(
            PROTOCOL_FILE
        ),

    "external_time_window":
        {
            "start":
                str(
                    PROTOCOL_START
                ),

            "end":
                str(
                    PROTOCOL_END
                ),
        },

    "program21_manifest":
        str(
            PROGRAM21_MANIFEST
        ),

    "program21_manifest_sha256":
        sha256_file(
            PROGRAM21_MANIFEST
        ),

    "input_scaler":
        str(
            SCALER_FILE
        ),

    "input_scaler_sha256":
        sha256_file(
            SCALER_FILE
        ),

    "history_steps":
        HISTORY_STEPS,

    "history_interval_hours":
        GRID_HOURS,

    "history_elapsed_span_hours":
        SPAN_HOURS,

    "includes_forecast_origin":
        True,

    "feature_order":
        FEATURE_ORDER,

    "USGS_feature_mapping":
        {
            "00010":
                "water_temperature",

            "00400":
                "ph",

            "00300":
                "dissolved_oxygen",

            "00095":
                (
                    "specific conductance "
                    "mapped to Program21 conductivity"
                ),

            "63680":
                "turbidity",
        },

    "structural_missing_channels":
        STRUCTURAL_MISSING_FEATURES,

    "input_semantics":
        {
            "X":
                (
                    "Program21 TRAIN-standardized "
                    "USGS raw numeric observation value "
                    "only where M=1; zero otherwise"
                ),

            "M":
                (
                    "latest valid USGS source event "
                    "at current 4h decision time differs "
                    "from previous 4h decision state"
                ),

            "Delta":
                (
                    "elapsed hours since previous "
                    "M=1 decision-time state, per channel; "
                    "same recurrence semantics as Program21"
                ),

            "X_last0":
                (
                    "most recent M=1 standardized value "
                    "strictly before sample input_start; "
                    "zero fallback"
                ),
        },

    "USGS_raw_policy":
        {
            "numeric_value":
                "valid observation event",

            "blank_value_blank_qualifier":
                "no event for that variable",

            "RDB_format_row":
                "discarded because datetime is invalid",

            "nonnumeric_token":
                (
                    "not converted to an observation; "
                    "counted in raw audit"
                ),
        },

    "label_semantics":
        (
            "exact raw dissolved-oxygen observation "
            "at t+4h/t+12h/t+24h; all three required"
        ),

    "semantic_warnings":
        [
            (
                "USGS parameter 00095 is specific conductance; "
                "its mapping to Program21 conductivity is a "
                "cross-system common-feature assumption."
            ),
            (
                "USGS turbidity measurement conventions may not "
                "be instrumentally identical to the Chinese network."
            ),
            (
                "USGS raw archive does not reproduce Chinese "
                "first-seen/revision provenance; no synthetic "
                "release-delay or revision history is manufactured."
            ),
            (
                "Channels 5-8 are structurally unavailable in USGS; "
                "this is a real external observation-process shift."
            ),
        ],

    "tensor_files":
        {
            "X":
                str(
                    X_PATH
                ),

            "M":
                str(
                    M_PATH
                ),

            "Delta":
                str(
                    DELTA_PATH
                ),

            "X_last0":
                str(
                    X_LAST0_PATH
                ),

            "Y":
                str(
                    Y_PATH
                ),

            "Y_mask":
                str(
                    Y_MASK_PATH
                ),

            "metadata":
                str(
                    METADATA_PATH
                ),
        },

    "tensor_shapes":
        {
            "X":
                list(
                    X_r.shape
                ),

            "M":
                list(
                    M_r.shape
                ),

            "Delta":
                list(
                    D_r.shape
                ),

            "X_last0":
                list(
                    X0_r.shape
                ),

            "Y":
                list(
                    Y_r.shape
                ),
        },

    "hard_validation_pass":
        HARD_VALIDATION_PASS,
}


with open(
    MANIFEST_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        manifest,
        f,
        ensure_ascii=False,
        indent=2,
    )


run_info = {
    "program":
        "32R1",

    "status":
        (
            "PASS_PROGRAM21_COMPATIBLE_USGS_TENSORS"
            if HARD_VALIDATION_PASS
            else "FAIL_PROGRAM21_COMPATIBLE_USGS_TENSORS"
        ),

    "elapsed_seconds":
        float(
            time.perf_counter()
            -
            start_time
        ),

    "frozen_sites":
        len(
            FROZEN_SITES
        ),

    "sites_with_samples":
        int(
            (
                station_counts_df[
                    "eligible_samples"
                ]
                >
                0
            )
            .sum()
        ),

    "samples":
        int(
            TOTAL_N
        ),

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "model_inference":
        False,

    "hard_validation_pass":
        HARD_VALIDATION_PASS,

    "next_action":
        (
            "RUN_PROGRAM32R2_FROZEN_GRUD_INFERENCE"
            if HARD_VALIDATION_PASS
            else "STOP_AND_REPAIR_TENSOR_CONTRACT"
        ),
}


with open(
    RUN_INFO_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        run_info,
        f,
        ensure_ascii=False,
        indent=2,
    )


# ==========================================================================================
# Final console summary
# ==========================================================================================

print("\n" + "=" * 120)
print("PROGRAM32R1 COMPLETE")
print("=" * 120)

print(
    "Frozen selected sites :",
    len(
        FROZEN_SITES
    )
)

print(
    "Sites with samples    :",
    int(
        (
            station_counts_df[
                "eligible_samples"
            ]
            >
            0
        )
        .sum()
    )
)

print(
    "Samples               :",
    TOTAL_N
)

print(
    "X shape               :",
    X_r.shape
)

print(
    "M shape               :",
    M_r.shape
)

print(
    "Delta shape           :",
    D_r.shape
)

print(
    "X_last0 shape         :",
    X0_r.shape
)

print(
    "Y shape               :",
    Y_r.shape
)

print(
    "Hard validation       :",
    HARD_VALIDATION_PASS
)

print(
    "Model inference       : FALSE"
)

print(
    "Training/refit/tuning : FALSE"
)

print(
    "Validation workbook   :",
    VALIDATION_PATH
)

print(
    "Manifest              :",
    MANIFEST_PATH
)

print(
    "Next action           :",
    run_info[
        "next_action"
    ]
)

print("=" * 120)


if not HARD_VALIDATION_PASS:

    raise RuntimeError(
        "Program32R1 hard validation failed. "
        "Do NOT run external model inference."
    )