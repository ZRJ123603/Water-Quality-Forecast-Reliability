from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import gc
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# =============================================================================
# Program identity
# =============================================================================

PROGRAM = "32R3B_build_usgs_cis_state_tensor.py"
VERSION = "program32R3B_v1.1_2026-09-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'


# =============================================================================
# Frozen upstream assets
# =============================================================================

RAW_DIR = _ems_work_root() / 'data/external/USGS/raw'

R1_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

R1_X = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X.npy'
R1_M = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/M.npy'
R1_DELTA = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Delta.npy'
R1_X_LAST0 = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X_last0.npy'
R1_METADATA = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/metadata.parquet'
R1_MANIFEST = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'

R3A_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol'
)

R3A_PROTOCOL = _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_usgs_cis_adapter_protocol.json'
R3A_MAPPING = _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_feature_mapping.xlsx'

P23B_MANIFEST = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
)

PROGRAM09_SCALER = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'

PROGRAM21_INPUT_SCALER = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_input_scaler.json'
)


# =============================================================================
# Output
# =============================================================================

OUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor'
)

OUT_ROOT.mkdir(parents=True, exist_ok=True)

S_PATH = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/S.npy'
S_PARTIAL_PATH = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/S.partial.npy'

VALIDATION_OUT = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_validation.xlsx'
MANIFEST_OUT = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_tensor_manifest.json'
RUN_INFO_OUT = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_run_info.json'


# =============================================================================
# Frozen contract
# =============================================================================

HISTORY_STEPS = 12
GRID_HOURS = 4
SPAN_HOURS = 44

TIME_START = pd.Timestamp("2020-01-01 00:00:00")
TIME_END = pd.Timestamp("2025-12-31 23:59:59.999999")

INDICATORS = [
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

MAPPED_INDICATORS = [
    "water_temperature",
    "ph",
    "dissolved_oxygen",
    "conductivity",
    "turbidity",
]

STRUCTURAL_INDICATORS = [
    "permanganate_index",
    "ammonia_nitrogen",
    "total_phosphorus",
    "total_nitrogen",
]

PARAM_CODES = {
    "water_temperature": "00010",
    "ph": "00400",
    "dissolved_oxygen": "00300",
    "conductivity": "00095",
    "turbidity": "63680",
}

PER_INDICATOR_SUFFIXES = [
    "model_missing_mask_24h",
    "stale_mask_24h",
    "update_flag",
    "new_observation_flag",
    "revision_update_flag",
    "observation_age_hours",
    "information_delay_hours",
    "time_since_last_valid_hours",
    "consecutive_missing_steps",
]

GLOBAL_FEATURES = [
    "core_valid_indicator_count",
    "core_updated_indicator_count",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]

EXPECTED_FEATURE_COUNT = 87

BASE_PARITY_ATOL_X = 2e-5
BASE_PARITY_ATOL_DELTA = 1e-5
BASE_PARITY_ATOL_X0 = 2e-5


# =============================================================================
# Helpers
# =============================================================================

def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)

    return h.hexdigest()


def require_paths(paths: list[Path]) -> None:
    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Program32R3B missing required assets:\n"
            + "\n".join(missing)
        )


def resolve_raw_file(station_id: str) -> Path:
    exact = RAW_DIR / f"{station_id}.rdb"

    if exact.exists():
        return exact

    site = station_id

    if site.startswith("USGS-"):
        site = site[5:]

    candidates = sorted(
        RAW_DIR.glob(f"*{site}*.rdb")
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"{station_id}: cannot resolve unique raw RDB. "
            f"candidates={candidates}"
        )

    return candidates[0]


def parse_datetime_column(x: pd.Series) -> pd.Series:
    """
    Reuse Program32R1 datetime semantics:
        pd.to_datetime(..., errors='coerce')
    """
    return pd.to_datetime(
        x,
        errors="coerce",
    )


# =============================================================================
# IMPORTANT v1.1 FIX
# Exact Program32R1 USGS series-selection semantics
# =============================================================================

def parameter_value_columns(
    columns: list[str],
    code: str,
) -> list[str]:
    """
    Exact Program32R1 find_value_col() semantics.

    Program32R1:

        candidates = [
            c
            for c in columns
            if code in c
            and not c.lower().endswith("_cd")
        ]

        if not candidates:
            return None

        return candidates[0]

    Therefore:
    - preserve original RDB header order;
    - do NOT sort candidate columns;
    - do NOT concatenate multiple USGS series;
    - select ONLY the first matching value column.

    This is required for exact replay of the already-frozen Program32R1
    external event stream.
    """

    candidates = [
        str(c)
        for c in columns
        if code in str(c)
        and not str(c).lower().endswith("_cd")
    ]

    if not candidates:
        return []

    return [candidates[0]]


def all_parameter_value_columns(
    columns: list[str],
    code: str,
) -> list[str]:
    """
    Audit-only helper.

    Returns all matching raw value series in original RDB header order,
    while parameter_value_columns() determines the actual selected series.
    """

    return [
        str(c)
        for c in columns
        if code in str(c)
        and not str(c).lower().endswith("_cd")
    ]


def extract_parameter_events(
    raw: pd.DataFrame,
    timestamp: pd.Series,
    indicator: str,
    code: str,
):
    """
    Extract finite USGS events using EXACT Program32R1 series selection.

    Multiple time-series columns for the same parameter are NOT merged.
    Only the first matching RDB-header column is used.
    """

    all_candidates = all_parameter_value_columns(
        list(raw.columns),
        code,
    )

    selected_columns = parameter_value_columns(
        list(raw.columns),
        code,
    )

    selected_col = (
        selected_columns[0]
        if selected_columns
        else None
    )

    audit = {
        "indicator": indicator,
        "parameter_code": code,
        "all_candidate_columns": ";".join(all_candidates),
        "all_candidate_column_count": len(all_candidates),
        "selected_column": selected_col,
        "selected_column_rule": (
            "PROGRAM32R1_FIRST_MATCH_IN_ORIGINAL_RDB_HEADER_ORDER"
        ),
        "multiple_series_detected": len(all_candidates) > 1,
        "finite_numeric_rows": 0,
        "event_rows_after_timestamp_dedup": 0,
        "duplicate_timestamp_rows_removed": 0,
    }

    if selected_col is None:
        return (
            np.array([], dtype="datetime64[ns]"),
            np.array([], dtype=np.float64),
            audit,
        )

    numeric = pd.to_numeric(
        raw[selected_col],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    valid = (
        timestamp.notna().to_numpy()
        &
        np.isfinite(numeric)
    )

    event_df = pd.DataFrame(
        {
            "event_time": timestamp.loc[valid].to_numpy(),
            "value": numeric[valid],
            "row_order": np.where(valid)[0],
        }
    )

    event_df = event_df.loc[
        (event_df["event_time"] >= TIME_START)
        &
        (event_df["event_time"] <= TIME_END)
    ].copy()

    audit["finite_numeric_rows"] = int(len(event_df))

    before = len(event_df)

    # Deterministic duplicate-timestamp handling.
    # This preserves the same finite-event interpretation used in R1.
    event_df = (
        event_df
        .sort_values(
            ["event_time", "row_order"]
        )
        .drop_duplicates(
            subset=["event_time"],
            keep="last",
        )
        .sort_values("event_time")
        .reset_index(drop=True)
    )

    audit["event_rows_after_timestamp_dedup"] = int(
        len(event_df)
    )

    audit["duplicate_timestamp_rows_removed"] = int(
        before - len(event_df)
    )

    return (
        event_df["event_time"].to_numpy(
            dtype="datetime64[ns]"
        ),
        event_df["value"].to_numpy(
            dtype=np.float64
        ),
        audit,
    )


# =============================================================================
# 4h monitoring-state reconstruction
# =============================================================================

def build_channel_timeline(
    grid: pd.DatetimeIndex,
    event_times: np.ndarray,
    event_values: np.ndarray,
):
    """
    Build latest-visible finite-event state on the external 4h decision grid.

    No synthetic missing events are manufactured.
    """

    T = len(grid)

    grid_ns = (
        grid.to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )

    if len(event_times) == 0:
        observed = np.zeros(
            T,
            dtype=bool,
        )

        update = np.zeros(
            T,
            dtype=np.uint8,
        )

        latest_value = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        age_hours = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

    else:
        event_ns = (
            event_times
            .astype("datetime64[ns]")
            .astype(np.int64)
        )

        current_idx = (
            np.searchsorted(
                event_ns,
                grid_ns,
                side="right",
            )
            - 1
        )

        observed = current_idx >= 0

        latest_value = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        age_hours = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        latest_value[observed] = event_values[
            current_idx[observed]
        ]

        latest_event_ns = event_ns[
            current_idx[observed]
        ]

        age_hours[observed] = (
            (
                grid_ns[observed]
                -
                latest_event_ns
            )
            /
            3_600_000_000_000.0
        )

        previous_idx = np.empty_like(
            current_idx
        )

        previous_idx[0] = -1
        previous_idx[1:] = current_idx[:-1]

        update = (
            observed
            &
            (
                current_idx
                !=
                previous_idx
            )
        ).astype(np.uint8)

    # Exact Program07 semantics before first valid state:
    # consecutive_missing_steps = panel_row_no (1-based).
    row_no = np.arange(
        1,
        T + 1,
        dtype=np.float64,
    )

    consecutive_missing = np.where(
        observed,
        0.0,
        row_no,
    )

    stale = (
        observed
        &
        (
            age_hours > 24.0
        )
    ).astype(np.uint8)

    model_missing = (
        ~(
            observed
            &
            (
                age_hours <= 24.0
            )
        )
    ).astype(np.uint8)

    return {
        "observed": observed,
        "latest_value": latest_value,
        "update": update,
        "new_observation": update.copy(),
        "revision": np.zeros(
            T,
            dtype=np.uint8,
        ),
        "observation_age": age_hours,
        "information_delay": np.full(
            T,
            np.nan,
            dtype=np.float64,
        ),
        "time_since_last_valid": age_hours.copy(),
        "consecutive_missing": consecutive_missing,
        "stale": stale,
        "model_missing": model_missing,
    }


# =============================================================================
# Frozen Program09 feature transforms
# =============================================================================

def scale_feature(
    feature_name: str,
    raw_values: np.ndarray,
    feature_scalers: dict[str, Any],
) -> np.ndarray:

    raw_values = np.asarray(
        raw_values,
        dtype=np.float64,
    )

    info = feature_scalers.get(
        feature_name
    )

    # Binary/cyclic passthrough.
    if info is None:
        out = np.where(
            np.isfinite(raw_values),
            raw_values,
            0.0,
        )

        return out.astype(np.float32)

    transform = info["transform"]

    mean = float(
        info["mean"]
    )

    std = float(
        info["std"]
    )

    fill = float(
        info["scaled_missing_fill_value"]
    )

    out = np.full(
        raw_values.shape,
        fill,
        dtype=np.float64,
    )

    valid = np.isfinite(
        raw_values
    )

    if transform == "log1p_standard":
        if np.any(
            raw_values[valid] < 0
        ):
            raise RuntimeError(
                f"{feature_name}: negative value "
                "not allowed for log1p_standard."
            )

        out[valid] = (
            np.log1p(
                raw_values[valid]
            )
            -
            mean
        ) / std

    elif transform == "standard":
        out[valid] = (
            raw_values[valid]
            -
            mean
        ) / std

    else:
        raise RuntimeError(
            f"{feature_name}: unexpected scaler transform={transform}"
        )

    return out.astype(np.float32)


# =============================================================================
# Exact Program21 GRU-D recurrence replay
# =============================================================================

def build_delta_and_x0_timeline(
    grid: pd.DatetimeIndex,
    update_matrix: np.ndarray,
    X_update: np.ndarray,
):
    """
    Reproduce Program21 Delta and X_last0 temporal semantics.

    Delta at a decision point is elapsed hours since the most recent valid
    M=1 decision strictly BEFORE the current step.

    When no previous update exists, previous time is the first row of the
    continuous station decision timeline.

    X0_before[i] is the most recent standardized valid update strictly before
    timeline row i, with zero TRAIN-mean fallback.
    """

    T, P = update_matrix.shape

    grid_ns = (
        grid.to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )

    delta = np.zeros(
        (T, P),
        dtype=np.float32,
    )

    x0_before = np.zeros(
        (T, P),
        dtype=np.float32,
    )

    for j in range(P):
        last_update_idx = -1
        last_value = 0.0

        for i in range(T):
            x0_before[i, j] = last_value

            if last_update_idx < 0:
                previous_time_ns = grid_ns[0]
            else:
                previous_time_ns = grid_ns[
                    last_update_idx
                ]

            delta[i, j] = float(
                (
                    grid_ns[i]
                    -
                    previous_time_ns
                )
                /
                3_600_000_000_000.0
            )

            if update_matrix[i, j] == 1:
                last_update_idx = i
                last_value = float(
                    X_update[i, j]
                )

    return delta, x0_before


def finite_memmap(
    arr,
    chunk_rows: int = 5000,
) -> bool:

    for start in range(
        0,
        arr.shape[0],
        chunk_rows,
    ):
        stop = min(
            arr.shape[0],
            start + chunk_rows,
        )

        block = np.asarray(
            arr[start:stop]
        )

        if not np.isfinite(block).all():
            return False

    return True


# =============================================================================
# Start
# =============================================================================

print("=" * 120)
print(
    "Program32R3B - Build frozen USGS CIS-GRU-D "
    "87-dimensional state tensor"
)
print(
    "NO CIS MODEL INFERENCE / NO TRAINING / NO REFIT / NO TUNING"
)
print("=" * 120)


# =============================================================================
# Asset audit
# =============================================================================

required = [
    RAW_DIR,
    R1_X,
    R1_M,
    R1_DELTA,
    R1_X_LAST0,
    R1_METADATA,
    R1_MANIFEST,
    R3A_PROTOCOL,
    R3A_MAPPING,
    P23B_MANIFEST,
    PROGRAM09_SCALER,
    PROGRAM21_INPUT_SCALER,
]

print("\n[1] Required asset audit")

for p in required:
    print(
        f"{p.exists()}  {p}"
    )

require_paths(required)

r1_manifest = load_json(
    R1_MANIFEST
)

r3a = load_json(
    R3A_PROTOCOL
)

p23b = load_json(
    P23B_MANIFEST
)

scaler09 = load_json(
    PROGRAM09_SCALER
)

input_scaler = load_json(
    PROGRAM21_INPUT_SCALER
)

if not r1_manifest.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program32R1 hard validation != TRUE."
    )

if not r3a.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program32R3A hard validation != TRUE."
    )

if r3a.get(
    "post_result_adapter_changes_allowed"
) is not False:
    raise RuntimeError(
        "Program32R3A adapter contract is not frozen."
    )

if not p23b.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program23B hard validation != TRUE."
    )


# =============================================================================
# Frozen 87D contract audit
# =============================================================================

print("\n[2] Frozen 87-dimensional contract audit")

feature_order = list(
    r3a["CIS_contract"]["feature_order"]
)

reference_feature_order = list(
    p23b["tensor"]["feature_order"]
)

if feature_order != reference_feature_order:
    raise RuntimeError(
        "R3A feature order differs from Program23B."
    )

if len(feature_order) != EXPECTED_FEATURE_COUNT:
    raise RuntimeError(
        f"Expected 87 features, got {len(feature_order)}."
    )

mapping_df = pd.read_excel(
    R3A_MAPPING,
    sheet_name="feature_mapping_87",
)

if (
    mapping_df["feature_name"]
    .astype(str)
    .tolist()
    !=
    feature_order
):
    raise RuntimeError(
        "R3A mapping workbook order mismatch."
    )

feature_scalers = scaler09[
    "feature_scalers"
]

print(
    "feature_count =",
    len(feature_order),
)

print(
    "history_steps =",
    HISTORY_STEPS,
)

print(
    "grid_hours    =",
    GRID_HOURS,
)

print(
    "span_hours    =",
    SPAN_HOURS,
)

print(
    "R1 series-selection rule = "
    "FIRST MATCH IN ORIGINAL RDB HEADER ORDER"
)


# =============================================================================
# Load Program32R1 frozen cohort
# =============================================================================

print("\n[3] Loading Program32R1 frozen cohort")

X_r1 = np.load(
    R1_X,
    mmap_mode="r",
)

M_r1 = np.load(
    R1_M,
    mmap_mode="r",
)

D_r1 = np.load(
    R1_DELTA,
    mmap_mode="r",
)

X0_r1 = np.load(
    R1_X_LAST0,
    mmap_mode="r",
)

metadata = pd.read_parquet(
    R1_METADATA
)

for col in [
    "decision_time",
    "input_start",
    "input_end",
]:
    metadata[col] = pd.to_datetime(
        metadata[col]
    )

N = int(
    len(metadata)
)

if X_r1.shape != (
    N,
    12,
    9,
):
    raise RuntimeError(
        f"Unexpected R1 X shape={X_r1.shape}"
    )

if M_r1.shape != X_r1.shape:
    raise RuntimeError(
        "R1 M shape mismatch."
    )

if D_r1.shape != X_r1.shape:
    raise RuntimeError(
        "R1 Delta shape mismatch."
    )

if X0_r1.shape != (
    N,
    9,
):
    raise RuntimeError(
        "R1 X_last0 shape mismatch."
    )

if metadata["sample_id"].nunique() != N:
    raise RuntimeError(
        "R1 sample_id not unique."
    )

if not np.array_equal(
    metadata["sample_id"].to_numpy(
        dtype=np.int64
    ),
    np.arange(
        N,
        dtype=np.int64,
    ),
):
    raise RuntimeError(
        "R1 sample_id order is not exact 0..N-1."
    )

span = (
    metadata["input_end"]
    -
    metadata["input_start"]
).dt.total_seconds() / 3600.0

if not np.all(
    span.to_numpy() == 44.0
):
    raise RuntimeError(
        "R1 metadata contains non-44h history span."
    )

if not np.array_equal(
    metadata["input_end"].to_numpy(
        dtype="datetime64[ns]"
    ),
    metadata["decision_time"].to_numpy(
        dtype="datetime64[ns]"
    ),
):
    raise RuntimeError(
        "R1 input_end != decision_time."
    )

stations = sorted(
    metadata["station_id"]
    .astype(str)
    .unique()
)

print(
    "samples  =",
    N,
)

print(
    "stations =",
    len(stations),
)


# =============================================================================
# Program21 frozen input scaler
# =============================================================================

input_mean = np.array(
    [
        float(
            input_scaler["features"][ind]["mean"]
        )
        for ind in INDICATORS
    ],
    dtype=np.float64,
)

input_std = np.array(
    [
        float(
            input_scaler["features"][ind]["std"]
        )
        for ind in INDICATORS
    ],
    dtype=np.float64,
)


# =============================================================================
# Allocate S
# =============================================================================

print("\n[4] Allocating S tensor")

if S_PATH.exists():
    raise FileExistsError(
        f"Final S already exists: {S_PATH}"
    )

if S_PARTIAL_PATH.exists():
    print(
        "Removing stale partial tensor:",
        S_PARTIAL_PATH,
    )

    S_PARTIAL_PATH.unlink()

S = open_memmap(
    S_PARTIAL_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        N,
        HISTORY_STEPS,
        EXPECTED_FEATURE_COUNT,
    ),
)

filled = np.zeros(
    N,
    dtype=np.uint8,
)


# =============================================================================
# Audit accumulators
# =============================================================================

feature_count = np.zeros(
    EXPECTED_FEATURE_COUNT,
    dtype=np.int64,
)

feature_sum = np.zeros(
    EXPECTED_FEATURE_COUNT,
    dtype=np.float64,
)

feature_sum2 = np.zeros(
    EXPECTED_FEATURE_COUNT,
    dtype=np.float64,
)

feature_min = np.full(
    EXPECTED_FEATURE_COUNT,
    np.inf,
    dtype=np.float64,
)

feature_max = np.full(
    EXPECTED_FEATURE_COUNT,
    -np.inf,
    dtype=np.float64,
)

feature_zero = np.zeros(
    EXPECTED_FEATURE_COUNT,
    dtype=np.int64,
)

station_rows = []
event_audit_rows = []
parity_rows = []

total_m_mismatch = 0

global_max_x_diff = 0.0
global_max_delta_diff = 0.0
global_max_x0_diff = 0.0

global_core_valid_min = np.inf
global_core_valid_max = -np.inf

global_core_updated_min = np.inf
global_core_updated_max = -np.inf


# =============================================================================
# Reconstruct station timelines
# =============================================================================

print(
    "\n[5] Reconstructing USGS 4h monitoring-state timelines"
)

groups = (
    metadata
    .groupby(
        "station_id",
        sort=False,
    )
    .indices
)

offsets = (
    np.arange(
        HISTORY_STEPS,
        dtype=np.int64,
    )
    *
    np.timedelta64(
        GRID_HOURS,
        "h",
    )
)


for station_no, station_id in enumerate(
    stations,
    start=1,
):
    print(
        f"[{station_no:02d}/{len(stations):02d}] "
        f"{station_id}"
    )

    row_indices = np.sort(
        np.asarray(
            groups[station_id],
            dtype=np.int64,
        )
    )

    sample_part = metadata.iloc[
        row_indices
    ]

    raw_path = resolve_raw_file(
        station_id
    )

    raw = pd.read_csv(
        raw_path,
        sep="\t",
        comment="#",
        dtype=str,
        low_memory=False,
    )

    if "datetime" not in raw.columns:
        raise RuntimeError(
            f"{station_id}: raw RDB missing datetime column."
        )

    timestamp = parse_datetime_column(
        raw["datetime"]
    )

    channel_events = {}
    all_event_times = []

    for indicator in MAPPED_INDICATORS:
        code = PARAM_CODES[
            indicator
        ]

        (
            event_times,
            event_values,
            event_audit,
        ) = extract_parameter_events(
            raw,
            timestamp,
            indicator,
            code,
        )

        event_audit[
            "station_id"
        ] = station_id

        event_audit[
            "raw_file"
        ] = str(raw_path)

        event_audit_rows.append(
            event_audit
        )

        channel_events[
            indicator
        ] = (
            event_times,
            event_values,
        )

        if len(event_times) > 0:
            all_event_times.append(
                event_times
            )

    if not all_event_times:
        raise RuntimeError(
            f"{station_id}: no finite mapped USGS events."
        )

    all_times = np.concatenate(
        all_event_times
    )

    first_event = pd.Timestamp(
        all_times.min()
    )

    last_event = pd.Timestamp(
        all_times.max()
    )

    grid_start = first_event.ceil(
        "4h"
    )

    grid_end = last_event.floor(
        "4h"
    )

    if grid_end < grid_start:
        raise RuntimeError(
            f"{station_id}: invalid 4h grid."
        )

    grid = pd.date_range(
        start=grid_start,
        end=grid_end,
        freq="4h",
    )

    T = len(grid)

    row_no = np.arange(
        1,
        T + 1,
        dtype=np.float64,
    )

    # =========================================================================
    # Five mapped channel states
    # =========================================================================

    channel_state = {}

    for indicator in MAPPED_INDICATORS:
        (
            event_times,
            event_values,
        ) = channel_events[
            indicator
        ]

        channel_state[
            indicator
        ] = build_channel_timeline(
            grid,
            event_times,
            event_values,
        )

    # =========================================================================
    # Replay Program32R1 GRU-D X/M
    # =========================================================================

    M_timeline = np.zeros(
        (T, 9),
        dtype=np.float32,
    )

    X_timeline = np.zeros(
        (T, 9),
        dtype=np.float32,
    )

    for j, indicator in enumerate(
        MAPPED_INDICATORS
    ):
        state = channel_state[
            indicator
        ]

        update = (
            state["update"]
            .astype(np.float32)
        )

        M_timeline[:, j] = update

        upd = update == 1

        X_timeline[
            upd,
            j,
        ] = (
            (
                state["latest_value"][upd]
                -
                input_mean[j]
            )
            /
            input_std[j]
        ).astype(
            np.float32
        )

    # Four structural channels remain M=0 / X=0.

    (
        Delta_timeline,
        X0_before_timeline,
    ) = build_delta_and_x0_timeline(
        grid,
        M_timeline,
        X_timeline,
    )

    # =========================================================================
    # Raw CIS features
    # =========================================================================

    raw_features: dict[
        str,
        np.ndarray,
    ] = {}

    # -------------------------------------------------------------------------
    # Five mapped indicators
    # -------------------------------------------------------------------------

    for indicator in MAPPED_INDICATORS:
        state = channel_state[
            indicator
        ]

        raw_features[
            f"{indicator}__model_missing_mask_24h"
        ] = state[
            "model_missing"
        ].astype(
            np.float64
        )

        raw_features[
            f"{indicator}__stale_mask_24h"
        ] = state[
            "stale"
        ].astype(
            np.float64
        )

        raw_features[
            f"{indicator}__update_flag"
        ] = state[
            "update"
        ].astype(
            np.float64
        )

        raw_features[
            f"{indicator}__new_observation_flag"
        ] = state[
            "new_observation"
        ].astype(
            np.float64
        )

        raw_features[
            f"{indicator}__revision_update_flag"
        ] = state[
            "revision"
        ].astype(
            np.float64
        )

        raw_features[
            f"{indicator}__observation_age_hours"
        ] = state[
            "observation_age"
        ]

        raw_features[
            f"{indicator}__information_delay_hours"
        ] = state[
            "information_delay"
        ]

        raw_features[
            f"{indicator}__time_since_last_valid_hours"
        ] = state[
            "time_since_last_valid"
        ]

        raw_features[
            f"{indicator}__consecutive_missing_steps"
        ] = state[
            "consecutive_missing"
        ]

    # -------------------------------------------------------------------------
    # Four structurally unavailable Program21 chemistry channels
    # -------------------------------------------------------------------------

    for indicator in STRUCTURAL_INDICATORS:
        raw_features[
            f"{indicator}__model_missing_mask_24h"
        ] = np.ones(
            T,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__stale_mask_24h"
        ] = np.zeros(
            T,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__update_flag"
        ] = np.zeros(
            T,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__new_observation_flag"
        ] = np.zeros(
            T,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__revision_update_flag"
        ] = np.zeros(
            T,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__observation_age_hours"
        ] = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__information_delay_hours"
        ] = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__time_since_last_valid_hours"
        ] = np.full(
            T,
            np.nan,
            dtype=np.float64,
        )

        raw_features[
            f"{indicator}__consecutive_missing_steps"
        ] = row_no.copy()

    # =========================================================================
    # Global state
    # =========================================================================

    core_valid = np.zeros(
        T,
        dtype=np.float64,
    )

    core_updated = np.zeros(
        T,
        dtype=np.float64,
    )

    for indicator in MAPPED_INDICATORS:
        core_valid += (
            channel_state[
                indicator
            ][
                "observed"
            ]
            .astype(np.float64)
        )

        core_updated += (
            channel_state[
                indicator
            ][
                "update"
            ]
            .astype(np.float64)
        )

    raw_features[
        "core_valid_indicator_count"
    ] = core_valid

    raw_features[
        "core_updated_indicator_count"
    ] = core_updated

    hour = grid.hour.to_numpy(
        dtype=np.float64
    )

    doy = grid.dayofyear.to_numpy(
        dtype=np.float64
    )

    raw_features[
        "hour_sin"
    ] = np.sin(
        2.0
        *
        np.pi
        *
        hour
        /
        24.0
    )

    raw_features[
        "hour_cos"
    ] = np.cos(
        2.0
        *
        np.pi
        *
        hour
        /
        24.0
    )

    raw_features[
        "doy_sin"
    ] = np.sin(
        2.0
        *
        np.pi
        *
        (
            doy - 1.0
        )
        /
        365.25
    )

    raw_features[
        "doy_cos"
    ] = np.cos(
        2.0
        *
        np.pi
        *
        (
            doy - 1.0
        )
        /
        365.25
    )

    global_core_valid_min = min(
        global_core_valid_min,
        float(core_valid.min()),
    )

    global_core_valid_max = max(
        global_core_valid_max,
        float(core_valid.max()),
    )

    global_core_updated_min = min(
        global_core_updated_min,
        float(core_updated.min()),
    )

    global_core_updated_max = max(
        global_core_updated_max,
        float(core_updated.max()),
    )

    # =========================================================================
    # Frozen Program09 scaling
    # =========================================================================

    state_scaled = np.empty(
        (
            T,
            EXPECTED_FEATURE_COUNT,
        ),
        dtype=np.float32,
    )

    for feature_index, feature_name in enumerate(
        feature_order
    ):
        if feature_name not in raw_features:
            raise RuntimeError(
                f"{station_id}: missing raw CIS feature "
                f"{feature_name}"
            )

        state_scaled[
            :,
            feature_index,
        ] = scale_feature(
            feature_name,
            raw_features[
                feature_name
            ],
            feature_scalers,
        )

    if not np.isfinite(
        state_scaled
    ).all():
        raise RuntimeError(
            f"{station_id}: non-finite scaled CIS state."
        )

    # =========================================================================
    # Exact sample alignment
    # =========================================================================

    starts = sample_part[
        "input_start"
    ].to_numpy(
        dtype="datetime64[ns]"
    )

    requested = (
        starts[:, None]
        +
        offsets[None, :]
    )

    grid_np = grid.to_numpy(
        dtype="datetime64[ns]"
    )

    pos = (
        pd.Index(grid_np)
        .get_indexer(
            requested.reshape(-1)
        )
        .reshape(
            len(row_indices),
            HISTORY_STEPS,
        )
    )

    if np.any(
        pos < 0
    ):
        bad = int(
            (pos < 0).sum()
        )

        raise RuntimeError(
            f"{station_id}: {bad} required R1 history states "
            "not found on reconstructed USGS 4h timeline."
        )

    first_t = grid_np[
        pos[:, 0]
    ]

    last_t = grid_np[
        pos[:, -1]
    ]

    span_check = (
        (
            last_t.astype(np.int64)
            -
            first_t.astype(np.int64)
        )
        /
        3_600_000_000_000.0
    )

    if not np.all(
        span_check == 44.0
    ):
        raise RuntimeError(
            f"{station_id}: non-44h CIS sequence."
        )

    decision_check = (
        sample_part[
            "decision_time"
        ].to_numpy(
            dtype="datetime64[ns]"
        )
    )

    if not np.array_equal(
        last_t,
        decision_check,
    ):
        raise RuntimeError(
            f"{station_id}: reconstructed last state "
            "!= decision_time."
        )

    win = state_scaled[pos]

    if not np.isfinite(
        win
    ).all():
        raise RuntimeError(
            f"{station_id}: non-finite S window."
        )

    S[row_indices] = win

    filled[row_indices] = 1

    # =========================================================================
    # Exact Program32R1 base tensor replay
    # =========================================================================

    M_recon = M_timeline[pos]
    X_recon = X_timeline[pos]
    D_recon = Delta_timeline[pos]

    X0_recon = X0_before_timeline[
        pos[:, 0]
    ]

    M_ref = np.asarray(
        M_r1[row_indices],
        dtype=np.float32,
    )

    X_ref = np.asarray(
        X_r1[row_indices],
        dtype=np.float32,
    )

    D_ref = np.asarray(
        D_r1[row_indices],
        dtype=np.float32,
    )

    X0_ref = np.asarray(
        X0_r1[row_indices],
        dtype=np.float32,
    )

    m_mismatch = int(
        np.count_nonzero(
            M_recon != M_ref
        )
    )

    max_x_diff = float(
        np.max(
            np.abs(
                X_recon.astype(np.float64)
                -
                X_ref.astype(np.float64)
            )
        )
    )

    max_delta_diff = float(
        np.max(
            np.abs(
                D_recon.astype(np.float64)
                -
                D_ref.astype(np.float64)
            )
        )
    )

    max_x0_diff = float(
        np.max(
            np.abs(
                X0_recon.astype(np.float64)
                -
                X0_ref.astype(np.float64)
            )
        )
    )

    total_m_mismatch += m_mismatch

    global_max_x_diff = max(
        global_max_x_diff,
        max_x_diff,
    )

    global_max_delta_diff = max(
        global_max_delta_diff,
        max_delta_diff,
    )

    global_max_x0_diff = max(
        global_max_x0_diff,
        max_x0_diff,
    )

    parity_rows.append(
        {
            "station_id": station_id,
            "samples": len(row_indices),
            "M_mismatch_cells": m_mismatch,
            "max_abs_X_diff": max_x_diff,
            "max_abs_Delta_diff": max_delta_diff,
            "max_abs_X_last0_diff": max_x0_diff,
        }
    )

    # =========================================================================
    # Feature distribution audit
    # =========================================================================

    flat = win.reshape(
        -1,
        EXPECTED_FEATURE_COUNT,
    ).astype(
        np.float64
    )

    feature_count += flat.shape[0]

    feature_sum += np.sum(
        flat,
        axis=0,
    )

    feature_sum2 += np.sum(
        flat * flat,
        axis=0,
    )

    feature_min = np.minimum(
        feature_min,
        np.min(
            flat,
            axis=0,
        ),
    )

    feature_max = np.maximum(
        feature_max,
        np.max(
            flat,
            axis=0,
        ),
    )

    feature_zero += np.sum(
        flat == 0.0,
        axis=0,
    )

    station_row = {
        "station_id": station_id,
        "sample_count": len(row_indices),
        "grid_start": grid_start,
        "grid_end": grid_end,
        "grid_rows": T,
        "core_valid_min": float(
            core_valid.min()
        ),
        "core_valid_max": float(
            core_valid.max()
        ),
        "core_valid_mean": float(
            core_valid.mean()
        ),
        "core_updated_min": float(
            core_updated.min()
        ),
        "core_updated_max": float(
            core_updated.max()
        ),
        "core_updated_mean": float(
            core_updated.mean()
        ),
    }

    for indicator in MAPPED_INDICATORS:
        station_row[
            f"{indicator}__event_count"
        ] = int(
            len(
                channel_events[
                    indicator
                ][0]
            )
        )

    station_rows.append(
        station_row
    )

    S.flush()

    print(
        f"    samples={len(row_indices):,} "
        f"grid={T:,} "
        f"M_mismatch={m_mismatch} "
        f"max_X_diff={max_x_diff:.3e} "
        f"max_Delta_diff={max_delta_diff:.3e} "
        f"max_X0_diff={max_x0_diff:.3e}"
    )

    del (
        raw,
        timestamp,
        state_scaled,
        win,
        M_recon,
        X_recon,
        D_recon,
        X0_recon,
        M_ref,
        X_ref,
        D_ref,
        X0_ref,
    )

    gc.collect()


# =============================================================================
# Final tensor QA
# =============================================================================

print("\n[6] Final CIS tensor QA")

if int(
    filled.sum()
) != N:
    raise RuntimeError(
        f"S rows filled={int(filled.sum())}/{N}"
    )

S.flush()

all_finite = finite_memmap(
    S
)

feature_mean = (
    feature_sum
    /
    feature_count
)

feature_var = (
    feature_sum2
    /
    feature_count
    -
    feature_mean ** 2
)

feature_var = np.maximum(
    feature_var,
    0.0,
)

feature_std = np.sqrt(
    feature_var
)

feature_zero_rate = (
    feature_zero
    /
    feature_count
)

feature_audit = mapping_df[
    [
        "feature_index",
        "feature_name",
        "mapping_class",
        "transform",
    ]
].copy()

feature_audit[
    "tensor_cells"
] = feature_count

feature_audit[
    "external_mean"
] = feature_mean

feature_audit[
    "external_std"
] = feature_std

feature_audit[
    "external_min"
] = feature_min

feature_audit[
    "external_max"
] = feature_max

feature_audit[
    "zero_rate"
] = feature_zero_rate

feature_index = {
    name: i
    for i, name in enumerate(
        feature_order
    )
}


# =============================================================================
# Semantic QA
# =============================================================================

semantic_checks = {}


# -----------------------------------------------------------------------------
# All information-delay channels:
# raw unknown -> frozen scaled missing representation = 0
# -----------------------------------------------------------------------------

info_delay_ok = True

for indicator in INDICATORS:
    idx = feature_index[
        f"{indicator}__information_delay_hours"
    ]

    info_delay_ok &= (
        feature_min[idx] == 0.0
        and
        feature_max[idx] == 0.0
    )

semantic_checks[
    "all_information_delay_scaled_missing_zero"
] = bool(
    info_delay_ok
)


# -----------------------------------------------------------------------------
# No observable revision history
# -----------------------------------------------------------------------------

revision_ok = True

for indicator in INDICATORS:
    idx = feature_index[
        f"{indicator}__revision_update_flag"
    ]

    revision_ok &= (
        feature_min[idx] == 0.0
        and
        feature_max[idx] == 0.0
    )

semantic_checks[
    "all_revision_flags_zero"
] = bool(
    revision_ok
)


# -----------------------------------------------------------------------------
# Structural channels
# -----------------------------------------------------------------------------

structural_ok = True
structural_consecutive_varies = True

for indicator in STRUCTURAL_INDICATORS:
    idx_missing = feature_index[
        f"{indicator}__model_missing_mask_24h"
    ]

    idx_stale = feature_index[
        f"{indicator}__stale_mask_24h"
    ]

    idx_update = feature_index[
        f"{indicator}__update_flag"
    ]

    idx_new = feature_index[
        f"{indicator}__new_observation_flag"
    ]

    idx_revision = feature_index[
        f"{indicator}__revision_update_flag"
    ]

    idx_age = feature_index[
        f"{indicator}__observation_age_hours"
    ]

    idx_delay = feature_index[
        f"{indicator}__information_delay_hours"
    ]

    idx_since = feature_index[
        f"{indicator}__time_since_last_valid_hours"
    ]

    idx_run = feature_index[
        f"{indicator}__consecutive_missing_steps"
    ]

    structural_ok &= (
        feature_min[idx_missing] == 1.0
        and
        feature_max[idx_missing] == 1.0
    )

    for idx in [
        idx_stale,
        idx_update,
        idx_new,
        idx_revision,
        idx_age,
        idx_delay,
        idx_since,
    ]:
        structural_ok &= (
            feature_min[idx] == 0.0
            and
            feature_max[idx] == 0.0
        )

    structural_consecutive_varies &= (
        feature_max[idx_run]
        >
        feature_min[idx_run]
    )

semantic_checks[
    "structural_channel_semantics_exact"
] = bool(
    structural_ok
)

semantic_checks[
    "structural_consecutive_missing_progresses"
] = bool(
    structural_consecutive_varies
)


# -----------------------------------------------------------------------------
# Binary state channels
# -----------------------------------------------------------------------------

binary_suffixes = [
    "model_missing_mask_24h",
    "stale_mask_24h",
    "update_flag",
    "new_observation_flag",
    "revision_update_flag",
]

binary_ok = True

for indicator in INDICATORS:
    for suffix in binary_suffixes:
        idx = feature_index[
            f"{indicator}__{suffix}"
        ]

        binary_ok &= (
            feature_min[idx] >= 0.0
            and
            feature_max[idx] <= 1.0
        )

semantic_checks[
    "binary_features_in_0_1"
] = bool(
    binary_ok
)


# -----------------------------------------------------------------------------
# Cyclic channels
# -----------------------------------------------------------------------------

cyclic_ok = True

for name in [
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]:
    idx = feature_index[
        name
    ]

    cyclic_ok &= (
        feature_min[idx] >= -1.000001
        and
        feature_max[idx] <= 1.000001
    )

semantic_checks[
    "cyclic_features_in_minus1_plus1"
] = bool(
    cyclic_ok
)


# =============================================================================
# Hard validation
# =============================================================================

checks = {
    "program32R1_hard_validation_pass":
        bool(
            r1_manifest.get(
                "hard_validation_pass"
            )
        ),

    "program32R3A_hard_validation_pass":
        bool(
            r3a.get(
                "hard_validation_pass"
            )
        ),

    "program32R3A_post_result_changes_forbidden":
        (
            r3a.get(
                "post_result_adapter_changes_allowed"
            )
            is False
        ),

    "program23B_hard_validation_pass":
        bool(
            p23b.get(
                "hard_validation_pass"
            )
        ),

    "sample_count_matches_R1":
        (
            S.shape[0]
            ==
            N
        ),

    "history_steps_exact_12":
        (
            S.shape[1]
            ==
            12
        ),

    "feature_count_exact_87":
        (
            S.shape[2]
            ==
            87
        ),

    "all_samples_filled":
        (
            int(
                filled.sum()
            )
            ==
            N
        ),

    "S_all_finite":
        bool(
            all_finite
        ),

    "R1_M_exact_replay":
        (
            total_m_mismatch
            ==
            0
        ),

    "R1_X_replay_within_tolerance":
        (
            global_max_x_diff
            <=
            BASE_PARITY_ATOL_X
        ),

    "R1_Delta_replay_within_tolerance":
        (
            global_max_delta_diff
            <=
            BASE_PARITY_ATOL_DELTA
        ),

    "R1_X_last0_replay_within_tolerance":
        (
            global_max_x0_diff
            <=
            BASE_PARITY_ATOL_X0
        ),

    "core_valid_min_nonnegative":
        (
            global_core_valid_min
            >=
            0
        ),

    "core_valid_max_le_5":
        (
            global_core_valid_max
            <=
            5
        ),

    "core_updated_min_nonnegative":
        (
            global_core_updated_min
            >=
            0
        ),

    "core_updated_max_le_5":
        (
            global_core_updated_max
            <=
            5
        ),

    **semantic_checks,

    "no_CIS_model_inference":
        True,

    "no_training":
        True,

    "no_refit":
        True,

    "no_tuning":
        True,
}

hard_validation_pass = bool(
    all(
        checks.values()
    )
)

print(
    "hard_validation_pass =",
    hard_validation_pass,
)

for key, value in checks.items():
    print(
        f"{key:55s}",
        (
            "PASS"
            if value
            else "FAIL"
        ),
    )

print(
    "\nR1 base-tensor replay:"
)

print(
    "M mismatch cells =",
    total_m_mismatch,
)

print(
    "max |X difference|       =",
    global_max_x_diff,
)

print(
    "max |Delta difference|   =",
    global_max_delta_diff,
)

print(
    "max |X_last0 difference| =",
    global_max_x0_diff,
)

print(
    "\nRaw external core-state range:"
)

print(
    "core_valid_indicator_count  =",
    global_core_valid_min,
    "to",
    global_core_valid_max,
)

print(
    "core_updated_indicator_count=",
    global_core_updated_min,
    "to",
    global_core_updated_max,
)


# =============================================================================
# Build audit tables
# =============================================================================

station_df = pd.DataFrame(
    station_rows
)

event_audit_df = pd.DataFrame(
    event_audit_rows
)

parity_df = pd.DataFrame(
    parity_rows
)

validation_df = pd.DataFrame(
    [
        {
            "check": key,
            "status": (
                "PASS"
                if value
                else "FAIL"
            ),
        }
        for key, value in checks.items()
    ]
)

summary_df = pd.DataFrame(
    [
        {
            "program":
                "32R3B",

            "version":
                VERSION,

            "scientific_role":
                "PRE_INFERENCE_USGS_CIS_STATE_TENSOR_BUILD",

            "samples":
                N,

            "stations":
                len(stations),

            "history_steps":
                HISTORY_STEPS,

            "history_interval_hours":
                GRID_HOURS,

            "history_span_hours":
                SPAN_HOURS,

            "state_feature_count":
                EXPECTED_FEATURE_COUNT,

            "S_shape":
                str(
                    tuple(S.shape)
                ),

            "R1_series_selection_rule":
                (
                    "FIRST_MATCH_IN_ORIGINAL_RDB_HEADER_ORDER"
                ),

            "R1_M_mismatch_cells":
                total_m_mismatch,

            "R1_max_abs_X_diff":
                global_max_x_diff,

            "R1_max_abs_Delta_diff":
                global_max_delta_diff,

            "R1_max_abs_X_last0_diff":
                global_max_x0_diff,

            "raw_core_valid_min":
                global_core_valid_min,

            "raw_core_valid_max":
                global_core_valid_max,

            "raw_core_updated_min":
                global_core_updated_min,

            "raw_core_updated_max":
                global_core_updated_max,

            "model_inference":
                False,

            "training":
                False,

            "refit":
                False,

            "tuning":
                False,

            "hard_validation_pass":
                hard_validation_pass,
        }
    ]
)


# =============================================================================
# Write validation workbook
# =============================================================================

print(
    "\n[7] Writing validation workbook"
)

with pd.ExcelWriter(
    VALIDATION_OUT,
    engine="openpyxl",
) as writer:
    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )

    feature_audit.to_excel(
        writer,
        sheet_name="feature_audit_87",
        index=False,
    )

    station_df.to_excel(
        writer,
        sheet_name="station_audit",
        index=False,
    )

    parity_df.to_excel(
        writer,
        sheet_name="R1_parity",
        index=False,
    )

    event_audit_df.to_excel(
        writer,
        sheet_name="raw_event_audit",
        index=False,
    )


# =============================================================================
# Stop before finalizing if parity/semantic QA failed
# =============================================================================

if not hard_validation_pass:
    S.flush()

    raise RuntimeError(
        "Program32R3B hard validation failed. "
        f"Partial tensor retained at: {S_PARTIAL_PATH}"
    )


# =============================================================================
# Finalize S only after all hard guards pass
# =============================================================================

S.flush()

del S

gc.collect()

os.replace(
    S_PARTIAL_PATH,
    S_PATH,
)


# =============================================================================
# Manifest
# =============================================================================

manifest = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "created_at":
        now_text(),

    "scientific_role":
        "PRE_INFERENCE_USGS_CIS_STATE_TENSOR_BUILD",

    "model_inference":
        False,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "post_result_adapter_changes_allowed":
        False,

    "implementation_revision_note":
        (
            "v1.1 corrects Program32R3B raw USGS series selection to exactly "
            "reuse the already-frozen Program32R1 rule: when multiple raw "
            "RDB columns contain the same USGS parameter code, select the "
            "first matching value column in original RDB header order. "
            "No CIS predictions had been generated before this correction, "
            "and the frozen Program32R3A scientific adapter contract was not "
            "changed."
        ),

    "source_cohort":
        {
            "program32R1_manifest":
                str(R1_MANIFEST),

            "samples":
                N,

            "stations":
                len(stations),
        },

    "raw_series_selection_contract":
        {
            "source":
                "Program32R1 find_value_col()",

            "rule":
                (
                    "Select first column in original RDB header order "
                    "containing parameter code and not ending in _cd."
                ),

            "sort_candidates":
                False,

            "merge_multiple_series":
                False,
        },

    "tensor":
        {
            "S":
                str(S_PATH),

            "dtype":
                "float32",

            "shape":
                [
                    N,
                    HISTORY_STEPS,
                    EXPECTED_FEATURE_COUNT,
                ],

            "feature_order":
                feature_order,

            "layout":
                (
                    "first 81 = 9 indicators x 9 frozen CIS states; "
                    "last 6 = global/time state"
                ),
        },

    "base_GRUD_replay_validation":
        {
            "M_mismatch_cells":
                total_m_mismatch,

            "max_abs_X_diff":
                global_max_x_diff,

            "max_abs_Delta_diff":
                global_max_delta_diff,

            "max_abs_X_last0_diff":
                global_max_x0_diff,
        },

    "provenance_contract":
        {
            "information_delay_inferred":
                False,

            "information_delay_scaled_missing_value":
                0.0,

            "revision_history_inferred":
                False,

            "revision_update_flag":
                (
                    "0 = no archive-observable revision event; "
                    "not proof of no upstream revisions"
                ),
        },

    "structural_feature_unavailability":
        {
            "channels":
                STRUCTURAL_INDICATORS,

            "count":
                4,
        },

    "asset_hashes":
        {
            "program32R1_manifest_sha256":
                sha256_file(
                    R1_MANIFEST
                ),

            "program32R3A_protocol_sha256":
                sha256_file(
                    R3A_PROTOCOL
                ),

            "program23B_manifest_sha256":
                sha256_file(
                    P23B_MANIFEST
                ),

            "program09_scaler_sha256":
                sha256_file(
                    PROGRAM09_SCALER
                ),

            "program21_input_scaler_sha256":
                sha256_file(
                    PROGRAM21_INPUT_SCALER
                ),
        },

    "validation_workbook":
        str(
            VALIDATION_OUT
        ),

    "hard_validation_pass":
        hard_validation_pass,

    "next_stage":
        (
            "Program32R3C frozen CIS-GRU-D three-seed external inference "
            "on exactly the Program32R1 USGS cohort. "
            "No adapter modification permitted."
        ),
}

write_json(
    MANIFEST_OUT,
    manifest,
)


# =============================================================================
# Run info
# =============================================================================

run_info = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "run_time":
        now_text(),

    "status":
        "PASS_USGS_CIS_STATE_TENSOR",

    "samples":
        N,

    "stations":
        len(stations),

    "S_shape":
        [
            N,
            12,
            87,
        ],

    "R1_series_selection_rule":
        "FIRST_MATCH_IN_ORIGINAL_RDB_HEADER_ORDER",

    "R1_M_mismatch_cells":
        total_m_mismatch,

    "R1_max_abs_X_diff":
        global_max_x_diff,

    "R1_max_abs_Delta_diff":
        global_max_delta_diff,

    "R1_max_abs_X_last0_diff":
        global_max_x0_diff,

    "model_inference":
        False,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "hard_validation_pass":
        hard_validation_pass,

    "next_action":
        "SCIENTIFIC_QA_BEFORE_PROGRAM32R3C_CIS_INFERENCE",
}

write_json(
    RUN_INFO_OUT,
    run_info,
)


# =============================================================================
# Final report
# =============================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "PROGRAM32R3B COMPLETE"
)

print(
    "=" * 120
)

print(
    "Version                 :",
    VERSION,
)

print(
    "Samples                 :",
    N,
)

print(
    "Stations                :",
    len(stations),
)

print(
    "S shape                 :",
    (
        N,
        12,
        87,
    ),
)

print(
    "R1 series rule          :",
    "FIRST MATCH IN ORIGINAL RDB HEADER ORDER",
)

print(
    "M replay mismatches     :",
    total_m_mismatch,
)

print(
    "Max X replay difference :",
    global_max_x_diff,
)

print(
    "Max Delta difference    :",
    global_max_delta_diff,
)

print(
    "Max X_last0 difference  :",
    global_max_x0_diff,
)

print(
    "Raw core valid range    :",
    (
        global_core_valid_min,
        global_core_valid_max,
    ),
)

print(
    "Raw core updated range  :",
    (
        global_core_updated_min,
        global_core_updated_max,
    ),
)

print(
    "Hard validation         :",
    hard_validation_pass,
)

print(
    "CIS model inference     :",
    False,
)

print(
    "Training/refit/tuning   :",
    "FALSE / FALSE / FALSE",
)

print(
    "S tensor                :",
    S_PATH,
)

print(
    "Validation              :",
    VALIDATION_OUT,
)

print(
    "Manifest                :",
    MANIFEST_OUT,
)

print(
    "Run info                :",
    RUN_INFO_OUT,
)

print(
    "Next action             :",
    run_info[
        "next_action"
    ],
)

print(
    "=" * 120
)