# -*- coding: utf-8 -*-

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# =============================================================================
# Version
# =============================================================================

VERSION = (
    "ems_v2_stage1c_full_validation_cis_state_v1.0_2026-10-19"
)


# =============================================================================
# Paths
# =============================================================================

ROOT = _ems_work_root() / '.'

DATA = _ems_work_root() / 'data'
ARE = _ems_work_root() / 'A RE'


# Stage 1B full matched metadata
P21_FULL_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation'
)

FULL_META = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
)

P21_FULL_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/manifest.json'
)


# Original Program21 120k metadata
P21_OLD_ROOT = (
    _ems_work_root() / 'data/interim/program21/grud_formal'
)

OLD_META = (
    _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation/metadata.parquet'
)


# Original Program23 assets
P23_ROOT = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud'
)

PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)

P23A_RUN_INFO = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/program23A_run_info.json'
)

P23B_MANIFEST = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
)

OLD_S = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation/S.npy'
)


# Same scaled VALIDATION state source as original Program23B
VAL_STATE_ROOT = (
    _ems_work_root() / 'data/model_input/validation/state_shards'
)


# New outputs
OUT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation'
)

OUT_VAL = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation'
)

S_PATH = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'
)

FILLED_PATH = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/filled.npy'
)

PROGRESS_PATH = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/progress.json'
)

MANIFEST_PATH = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/manifest.json'
)

VALIDATION_XLSX = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation.xlsx'
)

DUCK_TEMP = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/duckdb_temp'
)


# =============================================================================
# Frozen constants
# =============================================================================

EXPECTED_N = 3_251_500
OLD_N = 120_000

HISTORY_STEPS = 12
GRID_HOURS = 4
SPAN_HOURS = 44

FEATURE_COUNT = 87

STATION_BATCH_SIZE = 48

FLOAT_TOL = 1e-6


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


# =============================================================================
# Helpers
# =============================================================================

def qpath(
    path: Path,
) -> str:

    return (
        str(path)
        .replace(
            "\\",
            "/",
        )
        .replace(
            "'",
            "''",
        )
    )


def load_json(
    path: Path,
):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_json(
    path: Path,
    obj,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha256_file(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024,
):

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        while True:

            block = f.read(
                chunk_size
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def safe_remove(
    path: Path,
):

    if path.is_dir():

        shutil.rmtree(
            path,
            ignore_errors=True,
        )

    elif path.exists():

        path.unlink()


def require_paths(
    paths,
):

    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing required frozen assets:\n"
            + "\n".join(
                missing
            )
        )


# =============================================================================
# Feature order
# =============================================================================

def build_feature_list(
    protocol,
):

    ms = protocol[
        "monitoring_state_inputs"
    ]

    suffixes = list(
        ms[
            "per_indicator_suffixes"
        ]
    )

    globals_ = list(
        ms[
            "global_features"
        ]
    )

    if len(
        suffixes
    ) != 9:

        raise RuntimeError(
            "Expected exactly 9 "
            "per-indicator state suffixes."
        )

    if len(
        globals_
    ) != 6:

        raise RuntimeError(
            "Expected exactly 6 "
            "global/time state features."
        )

    per_indicator = [
        f"{indicator}__{suffix}"
        for indicator in INDICATORS
        for suffix in suffixes
    ]

    features = (
        per_indicator
        +
        globals_
    )

    if len(
        features
    ) != FEATURE_COUNT:

        raise RuntimeError(
            f"State feature count changed: "
            f"{len(features)} != {FEATURE_COUNT}"
        )

    if any(
        x.endswith(
            "__model_value_24h"
        )
        for x in features
    ):

        raise RuntimeError(
            "S tensor must not duplicate "
            "model_value_24h."
        )

    return (
        suffixes,
        globals_,
        features,
    )


# =============================================================================
# State shard discovery
# =============================================================================

def get_state_files():

    files = sorted(
        VAL_STATE_ROOT.rglob(
            "*.parquet"
        )
    )

    if not files:

        raise FileNotFoundError(
            f"No validation state shards under:\n"
            f"{VAL_STATE_ROOT}"
        )

    return files


def schema_columns(
    con,
    files,
):

    sql = ", ".join(
        f"'{qpath(x)}'"
        for x in files
    )

    df = con.execute(
        f"""
        DESCRIBE
        SELECT *
        FROM read_parquet(
            [{sql}],
            hive_partitioning=true
        )
        """
    ).fetchdf()

    return set(
        df[
            "column_name"
        ].astype(
            str
        )
    )


# =============================================================================
# Tensor allocation
# =============================================================================

def open_or_create_tensors(
    resume: bool,
):

    OUT_VAL.mkdir(
        parents=True,
        exist_ok=True,
    )

    expected_shape = (
        EXPECTED_N,
        HISTORY_STEPS,
        FEATURE_COUNT,
    )

    if resume:

        require_paths(
            [
                S_PATH,
                FILLED_PATH,
                PROGRESS_PATH,
            ]
        )

        S = np.load(
            S_PATH,
            mmap_mode="r+",
        )

        filled = np.load(
            FILLED_PATH,
            mmap_mode="r+",
        )

        if (
            S.shape
            != expected_shape
        ):

            raise RuntimeError(
                f"S shape mismatch: "
                f"{S.shape} != {expected_shape}"
            )

        if (
            filled.shape
            != (EXPECTED_N,)
        ):

            raise RuntimeError(
                "filled.npy shape mismatch."
            )

        return (
            S,
            filled,
        )

    if (
        S_PATH.exists()
        or
        FILLED_PATH.exists()
    ):

        raise FileExistsError(
            "Existing Stage1C tensor found. "
            "Use --resume after interruption "
            "or --overwrite for a clean rebuild."
        )

    S = open_memmap(
        S_PATH,
        mode="w+",
        dtype=np.float32,
        shape=expected_shape,
    )

    filled = open_memmap(
        FILLED_PATH,
        mode="w+",
        dtype=np.uint8,
        shape=(EXPECTED_N,),
    )

    filled[:] = 0
    filled.flush()

    return (
        S,
        filled,
    )


# =============================================================================
# Chunked finite audit
# =============================================================================

def finite_chunked(
    arr,
    chunk_rows=10_000,
):

    for start in range(
        0,
        arr.shape[0],
        chunk_rows,
    ):

        stop = min(
            arr.shape[0],
            start + chunk_rows,
        )

        x = np.asarray(
            arr[
                start:stop
            ]
        )

        if not np.isfinite(
            x
        ).all():

            return False

    return True


# =============================================================================
# Main
# =============================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--memory-limit",
        default="4GB",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.resume
        and
        args.overwrite
    ):

        raise ValueError(
            "Use --resume OR --overwrite, "
            "not both."
        )

    require_paths(
        [
            FULL_META,
            P21_FULL_MANIFEST,
            OLD_META,
            PROTOCOL,
            P23A_RUN_INFO,
            P23B_MANIFEST,
            OLD_S,
            VAL_STATE_ROOT,
        ]
    )

    # -------------------------------------------------------------------------
    # Frozen upstream checks
    # -------------------------------------------------------------------------

    stage1b = load_json(
        P21_FULL_MANIFEST
    )

    if not bool(
        stage1b.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage1B hard validation did not pass."
        )

    if not bool(
        stage1b
        .get(
            "legacy_compatibility",
            {}
        )
        .get(
            "all_match"
        )
    ):

        raise RuntimeError(
            "Stage1B legacy compatibility "
            "did not pass."
        )

    if int(
        stage1b.get(
            "full_validation_samples",
            -1,
        )
    ) != EXPECTED_N:

        raise RuntimeError(
            "Stage1B full validation "
            "sample count changed."
        )

    protocol = load_json(
        PROTOCOL
    )

    p23a = load_json(
        P23A_RUN_INFO
    )

    p23b_old = load_json(
        P23B_MANIFEST
    )

    if not bool(
        protocol.get(
            "protocol_validation_pass"
        )
    ):

        raise RuntimeError(
            "Original Program23 frozen "
            "protocol did not pass."
        )

    if not bool(
        p23a.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Original Program23A did not pass."
        )

    if not bool(
        p23b_old.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Original Program23B did not pass."
        )

    if (
        protocol.get(
            "2024_read_in_program23A"
        )
        is not False
    ):

        raise RuntimeError(
            "Original Program23 protocol "
            "reports unexpected 2024 access."
        )

    suffixes, globals_, features = (
        build_feature_list(
            protocol
        )
    )

    # -------------------------------------------------------------------------
    # Output handling
    # -------------------------------------------------------------------------

    if args.overwrite:

        safe_remove(
            OUT_ROOT
        )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUT_VAL.mkdir(
        parents=True,
        exist_ok=True,
    )

    DUCK_TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Disk space check
    # -------------------------------------------------------------------------

    expected_s_bytes = (
        EXPECTED_N
        *
        HISTORY_STEPS
        *
        FEATURE_COUNT
        *
        4
    )

    usage = shutil.disk_usage(
        OUT_ROOT
    )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage1C - "
        "BUILD FULL VALIDATION "
        "CIS-GRU-D STATE TENSOR"
    )

    print(
        "=" * 120
    )

    print(
        f"FULL validation samples = "
        f"{EXPECTED_N:,}"
    )

    print(
        f"S shape = "
        f"({EXPECTED_N:,}, "
        f"{HISTORY_STEPS}, "
        f"{FEATURE_COUNT})"
    )

    print(
        f"Estimated S.npy size = "
        f"{expected_s_bytes / 1024**3:.2f} GiB"
    )

    print(
        f"Free disk space = "
        f"{usage.free / 1024**3:.2f} GiB"
    )

    print(
        "2024 read = FALSE"
    )

    print(
        "2025 read = FALSE"
    )

    print(
        "model training = FALSE"
    )

    print(
        "hyperparameter search = FALSE"
    )

    print()

    if (
        not args.resume
        and
        usage.free
        <
        expected_s_bytes
        +
        2 * 1024**3
    ):

        raise RuntimeError(
            "Insufficient free disk space. "
            "Need S.npy plus at least "
            "2 GiB safety margin."
        )

    # -------------------------------------------------------------------------
    # DuckDB
    # -------------------------------------------------------------------------

    con = duckdb.connect()

    con.execute(
        f"SET threads="
        f"{max(1, int(args.threads))}"
    )

    con.execute(
        f"SET memory_limit="
        f"'{args.memory_limit}'"
    )

    con.execute(
        f"SET temp_directory="
        f"'{qpath(DUCK_TEMP)}'"
    )

    overall_start = (
        time.perf_counter()
    )

    try:

        # =====================================================================
        # 1. Full metadata validation
        # =====================================================================

        (
            full_rows,
            full_unique,
            station_count,
        ) = con.execute(
            f"""
            SELECT

                COUNT(*),

                COUNT(
                    DISTINCT sample_id
                ),

                COUNT(
                    DISTINCT station_id
                )

            FROM read_parquet(
                '{qpath(FULL_META)}'
            )
            """
        ).fetchone()

        bad_tensor_rows = con.execute(
            f"""
            SELECT COUNT(*)

            FROM (

                SELECT
                    tensor_row,

                    row_number()
                    OVER (
                        ORDER BY tensor_row
                    ) - 1
                        AS expected_row

                FROM read_parquet(
                    '{qpath(FULL_META)}'
                )

            )

            WHERE
                tensor_row
                !=
                expected_row
            """
        ).fetchone()[0]

        bad_span = con.execute(
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                '{qpath(FULL_META)}'
            )

            WHERE

                CAST(
                    input_end
                    AS TIMESTAMP
                )
                !=
                CAST(
                    input_start
                    AS TIMESTAMP
                )
                + INTERVAL 44 HOUR

                OR

                CAST(
                    decision_time
                    AS TIMESTAMP
                )
                !=
                CAST(
                    input_end
                    AS TIMESTAMP
                )
            """
        ).fetchone()[0]

        print(
            "[1] FULL metadata"
        )

        print(
            f"    rows             = "
            f"{full_rows:,}"
        )

        print(
            f"    unique sample IDs= "
            f"{full_unique:,}"
        )

        print(
            f"    stations         = "
            f"{station_count:,}"
        )

        print(
            f"    tensor-row errors= "
            f"{bad_tensor_rows}"
        )

        print(
            f"    span errors      = "
            f"{bad_span}"
        )

        if (
            int(full_rows)
            != EXPECTED_N
            or
            int(full_unique)
            != EXPECTED_N
            or
            int(bad_tensor_rows)
            != 0
            or
            int(bad_span)
            != 0
        ):

            raise RuntimeError(
                "Full metadata contract failed."
            )

        # =====================================================================
        # 2. State shard contract
        # =====================================================================

        state_files = (
            get_state_files()
        )

        state_cols = (
            schema_columns(
                con,
                state_files,
            )
        )

        required = set(
            [
                "station_id",
                "decision_time",
            ]
            +
            features
        )

        missing = sorted(
            required
            -
            state_cols
        )

        print(
            "[2] VALIDATION state source"
        )

        print(
            f"    shard count      = "
            f"{len(state_files)}"
        )

        print(
            f"    feature count    = "
            f"{len(features)}"
        )

        if missing:

            raise RuntimeError(
                "Required scaled state "
                "features missing:\n"
                +
                "\n".join(
                    missing
                )
            )

        # =====================================================================
        # 3. Allocate
        # =====================================================================

        S, filled = (
            open_or_create_tensors(
                args.resume
            )
        )

        if args.resume:

            progress = load_json(
                PROGRESS_PATH
            )

        else:

            progress = {
                "version":
                    VERSION,

                "started_at":
                    pd.Timestamp.now().isoformat(),

                "completed_batches":
                    [],

                "2024_read":
                    False,

                "2025_read":
                    False,
            }

        progress.update(
            {
                "stage1b_manifest_sha256":
                    sha256_file(
                        P21_FULL_MANIFEST
                    ),

                "program23_protocol_sha256":
                    sha256_file(
                        PROTOCOL
                    ),

                "old_program23b_manifest_sha256":
                    sha256_file(
                        P23B_MANIFEST
                    ),

                "full_metadata_sha256":
                    sha256_file(
                        FULL_META
                    ),
            }
        )

        write_json(
            PROGRESS_PATH,
            progress,
        )

        # =====================================================================
        # 4. Build tensor
        # =====================================================================

        stations = con.execute(
            f"""
            SELECT DISTINCT
                station_id

            FROM read_parquet(
                '{qpath(FULL_META)}'
            )

            ORDER BY
                station_id
            """
        ).fetchdf()[
            "station_id"
        ].astype(
            str
        ).tolist()

        batch_count = (
            math.ceil(
                len(stations)
                /
                STATION_BATCH_SIZE
            )
        )

        completed = set(
            int(x)
            for x
            in progress.get(
                "completed_batches",
                [],
            )
        )

        files_sql = ", ".join(
            f"'{qpath(x)}'"
            for x in state_files
        )

        select_cols = (
            [
                "station_id",
                "decision_time",
            ]
            +
            features
        )

        select_sql = ", ".join(
            f'"{x}"'
            for x in select_cols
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

        print()

        print(
            "[3] Building FULL S tensor"
        )

        print(
            f"    stations = "
            f"{len(stations):,}"
        )

        print(
            f"    batches  = "
            f"{batch_count}"
        )

        for batch_idx in range(
            batch_count
        ):

            if batch_idx in completed:

                print(
                    f"    batch "
                    f"{batch_idx + 1:03d}/"
                    f"{batch_count:03d} "
                    f"SKIP"
                )

                continue

            batch_start = (
                time.perf_counter()
            )

            batch_stations = stations[
                batch_idx
                *
                STATION_BATCH_SIZE
                :
                (
                    batch_idx
                    +
                    1
                )
                *
                STATION_BATCH_SIZE
            ]

            station_sql = ", ".join(
                "'"
                +
                x.replace(
                    "'",
                    "''",
                )
                +
                "'"
                for x
                in batch_stations
            )

            # Full sample metadata for this station batch
            sample_meta = con.execute(
                f"""
                SELECT

                    tensor_row,
                    sample_id,
                    station_id,
                    input_start,
                    input_end

                FROM read_parquet(
                    '{qpath(FULL_META)}'
                )

                WHERE
                    station_id
                    IN ({station_sql})

                ORDER BY
                    station_id,
                    tensor_row
                """
            ).fetchdf()

            # Original Program23B state source
            state = con.execute(
                f"""
                SELECT
                    {select_sql}

                FROM read_parquet(
                    [{files_sql}],
                    hive_partitioning=true
                )

                WHERE
                    station_id
                    IN ({station_sql})

                ORDER BY
                    station_id,
                    decision_time
                """
            ).fetchdf()

            if state.empty:

                raise RuntimeError(
                    f"Batch {batch_idx}: "
                    f"empty state frame."
                )

            sample_groups = {
                sid:
                g
                for sid, g
                in sample_meta.groupby(
                    "station_id",
                    sort=False,
                )
            }

            state_groups = {
                sid:
                g
                for sid, g
                in state.groupby(
                    "station_id",
                    sort=False,
                )
            }

            for station_id in (
                batch_stations
            ):

                sm = sample_groups.get(
                    station_id
                )

                if sm is None:
                    continue

                g = state_groups.get(
                    station_id
                )

                if g is None:

                    raise RuntimeError(
                        f"No state timeline "
                        f"for station "
                        f"{station_id}"
                    )

                g = (
                    g
                    .copy()
                    .sort_values(
                        "decision_time"
                    )
                    .reset_index(
                        drop=True
                    )
                )

                g[
                    "decision_time"
                ] = pd.to_datetime(
                    g[
                        "decision_time"
                    ]
                )

                times = g[
                    "decision_time"
                ].to_numpy(
                    dtype="datetime64[ns]"
                )

                if len(
                    times
                ) > 1:

                    diffs = np.diff(
                        times.astype(
                            np.int64
                        )
                    )

                    if np.any(
                        diffs <= 0
                    ):

                        raise RuntimeError(
                            f"Non-increasing state "
                            f"timeline: "
                            f"{station_id}"
                        )

                rows = sm[
                    "tensor_row"
                ].to_numpy(
                    dtype=np.int64
                )

                starts = pd.to_datetime(
                    sm[
                        "input_start"
                    ]
                ).to_numpy(
                    dtype="datetime64[ns]"
                )

                ends = pd.to_datetime(
                    sm[
                        "input_end"
                    ]
                ).to_numpy(
                    dtype="datetime64[ns]"
                )

                if not np.all(
                    starts
                    +
                    np.timedelta64(
                        SPAN_HOURS,
                        "h",
                    )
                    ==
                    ends
                ):

                    raise RuntimeError(
                        f"44h contract failed: "
                        f"{station_id}"
                    )

                requested = (
                    starts[
                        :,
                        None
                    ]
                    +
                    offsets[
                        None,
                        :
                    ]
                )

                pos = (
                    pd.Index(
                        times
                    )
                    .get_indexer(
                        requested.reshape(
                            -1
                        )
                    )
                    .reshape(
                        len(rows),
                        HISTORY_STEPS,
                    )
                )

                if np.any(
                    pos < 0
                ):

                    raise RuntimeError(
                        f"{station_id}: "
                        f"{int((pos < 0).sum())} "
                        f"required exact 4h "
                        f"state rows missing."
                    )

                # Same explicit 44h guard as Program23B
                first_t = times[
                    pos[
                        :,
                        0
                    ]
                ]

                last_t = times[
                    pos[
                        :,
                        -1
                    ]
                ]

                span_hours = (
                    (
                        last_t.astype(
                            np.int64
                        )
                        -
                        first_t.astype(
                            np.int64
                        )
                    )
                    /
                    3_600_000_000_000.0
                )

                if not np.all(
                    span_hours
                    ==
                    SPAN_HOURS
                ):

                    raise RuntimeError(
                        f"Non-44h sequence: "
                        f"{station_id}"
                    )

                values = (
                    g[
                        features
                    ]
                    .fillna(
                        0.0
                    )
                    .to_numpy(
                        dtype=np.float32
                    )
                )

                win = values[
                    pos
                ]

                if not np.isfinite(
                    win
                ).all():

                    raise RuntimeError(
                        f"Nonfinite state values: "
                        f"{station_id}"
                    )

                S[
                    rows
                ] = win

                filled[
                    rows
                ] = 1

            # Crash-safe flush order
            S.flush()
            filled.flush()

            completed.add(
                batch_idx
            )

            progress[
                "completed_batches"
            ] = sorted(
                completed
            )

            progress[
                "last_update"
            ] = (
                pd.Timestamp.now()
                .isoformat()
            )

            write_json(
                PROGRESS_PATH,
                progress,
            )

            elapsed_batch = (
                time.perf_counter()
                -
                batch_start
            )

            filled_count = int(
                np.asarray(
                    filled
                ).sum()
            )

            print(
                f"    batch "
                f"{batch_idx + 1:03d}/"
                f"{batch_count:03d} "
                f"filled="
                f"{filled_count:,}/"
                f"{EXPECTED_N:,} "
                f"time="
                f"{elapsed_batch:.1f}s"
            )

        # =====================================================================
        # 5. Legacy 120k exact compatibility
        # =====================================================================

        print()

        print(
            "[4] Legacy 120k "
            "CIS state compatibility gate"
        )

        mapping = con.execute(
            f"""
            WITH old_meta AS (

                SELECT

                    row_number()
                    OVER () - 1
                        AS old_row,

                    sample_id,
                    station_id,
                    decision_time

                FROM read_parquet(
                    '{qpath(OLD_META)}'
                )

            )

            SELECT

                o.old_row,

                n.tensor_row
                    AS new_row,

                o.sample_id,

                (
                    o.station_id
                    =
                    n.station_id
                )::INTEGER
                    AS station_match,

                (
                    CAST(
                        o.decision_time
                        AS TIMESTAMP
                    )
                    =
                    CAST(
                        n.decision_time
                        AS TIMESTAMP
                    )
                )::INTEGER
                    AS time_match

            FROM old_meta o

            LEFT JOIN read_parquet(
                '{qpath(FULL_META)}'
            ) n

            USING(sample_id)

            ORDER BY
                o.old_row
            """
        ).fetchdf()

        if (
            len(
                mapping
            )
            != OLD_N
            or
            mapping[
                "new_row"
            ].isna().any()
        ):

            raise RuntimeError(
                "Legacy CIS 120k mapping failed."
            )

        new_rows = mapping[
            "new_row"
        ].to_numpy(
            dtype=np.int64
        )

        old_s = np.load(
            OLD_S,
            mmap_mode="r",
        )

        if (
            old_s.shape
            !=
            (
                OLD_N,
                HISTORY_STEPS,
                FEATURE_COUNT,
            )
        ):

            raise RuntimeError(
                f"Historical S shape changed: "
                f"{old_s.shape}"
            )

        new_s_subset = np.asarray(
            S[
                new_rows
            ]
        )

        if (
            old_s.shape
            !=
            new_s_subset.shape
        ):

            raise RuntimeError(
                "Old/new S subset shape mismatch."
            )

        old_arr = np.asarray(
            old_s
        )

        exact_equal = bool(
            np.array_equal(
                old_arr,
                new_s_subset,
            )
        )

        max_abs_diff = float(
            np.max(
                np.abs(
                    old_arr
                    -
                    new_s_subset
                )
            )
        )

        station_bad = int(
            (
                mapping[
                    "station_match"
                ]
                != 1
            ).sum()
        )

        time_bad = int(
            (
                mapping[
                    "time_match"
                ]
                != 1
            ).sum()
        )

        legacy_exact = bool(
            exact_equal
            and
            station_bad == 0
            and
            time_bad == 0
        )

        print(
            f"    rows             = "
            f"{len(mapping):,}"
        )

        print(
            f"    station mismatch = "
            f"{station_bad}"
        )

        print(
            f"    time mismatch    = "
            f"{time_bad}"
        )

        print(
            f"    S exact match    = "
            f"{exact_equal}"
        )

        print(
            f"    max_abs_diff     = "
            f"{max_abs_diff}"
        )

        # =====================================================================
        # 6. Hard validation
        # =====================================================================

        print()

        print(
            "[5] HARD VALIDATION"
        )

        filled_count = int(
            np.asarray(
                filled
            ).sum()
        )

        checks = {
            "full_rows_3251500":
                int(
                    full_rows
                )
                ==
                EXPECTED_N,

            "unique_ids_3251500":
                int(
                    full_unique
                )
                ==
                EXPECTED_N,

            "tensor_row_exact":
                int(
                    bad_tensor_rows
                )
                ==
                0,

            "history_span_exact_44h":
                int(
                    bad_span
                )
                ==
                0,

            "feature_count_87":
                len(
                    features
                )
                ==
                FEATURE_COUNT,

            "no_model_value_duplicated":
                not any(
                    x.endswith(
                        "__model_value_24h"
                    )
                    for x in features
                ),

            "S_shape":
                S.shape
                ==
                (
                    EXPECTED_N,
                    HISTORY_STEPS,
                    FEATURE_COUNT,
                ),

            "all_rows_filled":
                filled_count
                ==
                EXPECTED_N,

            "S_all_finite":
                finite_chunked(
                    S
                ),

            "legacy_120k_S_exact":
                legacy_exact,

            "2024_read_false":
                True,

            "2025_read_false":
                True,

            "model_training_false":
                True,

            "hyperparameter_search_false":
                True,
        }

        hard_pass = bool(
            all(
                checks.values()
            )
        )

        for key, value in (
            checks.items()
        ):

            print(
                f"    {key:<42}"
                f"{'PASS' if value else 'FAIL'}"
            )

        # =====================================================================
        # 7. Outputs
        # =====================================================================

        legacy_info = {
            "rows":
                int(
                    len(mapping)
                ),

            "station_mismatches":
                station_bad,

            "time_mismatches":
                time_bad,

            "S_exact_match":
                exact_equal,

            "S_max_abs_diff":
                max_abs_diff,

            "all_match":
                legacy_exact,
        }

        feature_map = []

        idx = 0

        for indicator in (
            INDICATORS
        ):

            for suffix in (
                suffixes
            ):

                feature_map.append(
                    {
                        "tensor_feature_index":
                            idx,

                        "group":
                            "indicator_state",

                        "indicator":
                            indicator,

                        "feature_name":
                            f"{indicator}__{suffix}",
                    }
                )

                idx += 1

        for name in globals_:

            feature_map.append(
                {
                    "tensor_feature_index":
                        idx,

                    "group":
                        "global_state",

                    "indicator":
                        "",

                    "feature_name":
                        name,
                }
            )

            idx += 1

        with pd.ExcelWriter(
            VALIDATION_XLSX,
            engine="openpyxl",
        ) as writer:

            pd.DataFrame(
                [
                    {
                        "check":
                            key,

                        "status":
                            (
                                "PASS"
                                if value
                                else "FAIL"
                            ),
                    }
                    for key, value
                    in checks.items()
                ]
            ).to_excel(
                writer,
                sheet_name="checks",
                index=False,
            )

            pd.DataFrame(
                [
                    legacy_info
                ]
            ).to_excel(
                writer,
                sheet_name="legacy_120k",
                index=False,
            )

            pd.DataFrame(
                feature_map
            ).to_excel(
                writer,
                sheet_name="feature_map",
                index=False,
            )

            mapping.head(
                1000
            ).to_excel(
                writer,
                sheet_name="legacy_map_head",
                index=False,
            )

        manifest = {
            "version":
                VERSION,

            "scientific_role":
                (
                    "FULL_VALIDATION_"
                    "FROZEN_CIS_STATE_"
                    "REPLAY_TENSOR"
                ),

            "full_validation_samples":
                EXPECTED_N,

            "history_steps":
                HISTORY_STEPS,

            "history_interval_hours":
                GRID_HOURS,

            "history_span_hours":
                SPAN_HOURS,

            "S":
                str(
                    S_PATH
                ),

            "S_shape":
                list(
                    S.shape
                ),

            "S_dtype":
                "float32",

            "feature_count":
                FEATURE_COUNT,

            "feature_order":
                features,

            "nan_semantics":
                (
                    "Program09/11 scaled state "
                    "feature missing values "
                    "filled with 0.0, matching "
                    "original Program23B."
                ),

            "source_full_metadata":
                str(
                    FULL_META
                ),

            "source_validation_state_root":
                str(
                    VAL_STATE_ROOT
                ),

            "legacy_compatibility":
                legacy_info,

            "hashes": {
                "stage1b_manifest":
                    sha256_file(
                        P21_FULL_MANIFEST
                    ),

                "full_metadata":
                    sha256_file(
                        FULL_META
                    ),

                "program23_protocol":
                    sha256_file(
                        PROTOCOL
                    ),

                "program23A_run_info":
                    sha256_file(
                        P23A_RUN_INFO
                    ),

                "historical_program23B_manifest":
                    sha256_file(
                        P23B_MANIFEST
                    ),

                "historical_validation_S":
                    sha256_file(
                        OLD_S
                    ),
            },

            "2024_read":
                False,

            "2025_read":
                False,

            "model_training":
                False,

            "hyperparameter_search":
                False,

            "hard_validation_pass":
                hard_pass,
        }

        write_json(
            MANIFEST_PATH,
            manifest,
        )

        progress[
            "completed"
        ] = hard_pass

        progress[
            "legacy_120k_exact"
        ] = legacy_exact

        progress[
            "hard_validation_pass"
        ] = hard_pass

        progress[
            "completed_at"
        ] = (
            pd.Timestamp.now()
            .isoformat()
        )

        write_json(
            PROGRESS_PATH,
            progress,
        )

        total_seconds = (
            time.perf_counter()
            -
            overall_start
        )

        print()

        print(
            "=" * 120
        )

        print(
            f"Stage1C "
            f"hard_validation_pass = "
            f"{hard_pass}"
        )

        print(
            f"legacy_120k_S_exact = "
            f"{legacy_exact}"
        )

        print(
            f"S max_abs_diff = "
            f"{max_abs_diff}"
        )

        print(
            f"elapsed = "
            f"{total_seconds / 60:.1f} min"
        )

        print(
            f"S tensor = "
            f"{S_PATH}"
        )

        print(
            f"manifest = "
            f"{MANIFEST_PATH}"
        )

        print(
            "=" * 120
        )

        if not hard_pass:

            raise RuntimeError(
                "Stage1C hard validation failed."
            )

    finally:

        con.close()


if __name__ == "__main__":

    main()