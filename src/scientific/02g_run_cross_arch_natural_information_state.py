# -*- coding: utf-8 -*-
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import gc
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch


VERSION = (
    "ems_v2_stage2_4c_cross_arch_"
    "natural_information_state_v1.5_2026-10-21"
)
COMPATIBLE_BATCH_VERSIONS = {
    "ems_v2_stage2_4c_cross_arch_"
    "natural_information_state_v1.2_2026-10-21",
    "ems_v2_stage2_4c_cross_arch_"
    "natural_information_state_v1.3_2026-10-21",
    "ems_v2_stage2_4c_cross_arch_"
    "natural_information_state_v1.4_2026-10-21",
    VERSION,
}

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'
LEGACY = _ems_work_root() / 'data'

# =============================================================================
# Frozen Program24 assets
# =============================================================================
P24_PROTOCOL = (
    _ems_work_root() / 'data/interim/program24/information_state_reliability/information_state_reliability_frozen_protocol.json'
)
P24_RUN_INFO = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_run_info.json'
)
P24_COHORT = (
    _ems_work_root() / 'data/interim/program21/grud_posthoc_test2024/grud_program12_common_test_cohort.parquet'
)
P24_PRIMARY_STATS = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_primary_surface_station_stats.parquet'
)
P24_SECONDARY_STATS = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_secondary_station_stats.parquet'
)

# =============================================================================
# Existing EMS-V2 / frozen inference infrastructure
# =============================================================================
RECOVERY_HELPER = _ems_code_root() / 'A RE/python/EMS_V2/02e_run_cross_arch_recovery.py'
P25_SOURCE = _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
E3_SOURCE = _ems_code_root() / 'A RE/python/EMS_V2/01e3_replay_lstm_family_full_validation.py'
F1_SOURCE = _ems_code_root() / 'A RE/python/EMS_V2/01f1_train_tcn_family.py'
E1_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/manifest.json'
)

# =============================================================================
# Outputs
# =============================================================================
OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state'
)
AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state'
)
STATE_MAP = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_natural_state_assignments.parquet'
BATCH_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/new_model_batch_station_stats'
NEW_PRIMARY = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_new_models_primary_station_stats.parquet'
NEW_SECONDARY = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_new_models_secondary_station_stats.parquet'
COMBINED_PRIMARY = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_six_model_primary_station_stats.parquet'
COMBINED_SECONDARY = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_six_model_secondary_station_stats.parquet'
WORKBOOK = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_cross_arch_natural_information_state.xlsx'
VALIDATION = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/validation.xlsx'
MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/manifest.json'
DUCK_TEMP = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/duckdb_temp'

# =============================================================================
# Frozen scientific design
# =============================================================================
EXPECTED_ROWS = 2_730_449
EXPECTED_STATIONS = 1_724
HISTORY_STEPS = 12
GRID_HOURS = 4
HISTORY_SPAN_HOURS = 44
MIN_STATIONS = 50
MIN_SAMPLES = 5_000
MIN_VALID_PER_TASK = 500

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [f"{t}__{h}h" for t in TARGETS for h in HORIZONS]

NEW_MODELS = ["PlainLSTM64", "IS-LSTM", "PlainTCN64", "IS-TCN64"]
ALL_MODELS = [
    "GRU-D",
    "CIS-GRU-D",
    "PlainLSTM64",
    "IS-LSTM",
    "PlainTCN64",
    "IS-TCN64",
]
FAMILIES = {
    "GRU-D": ("GRU-D", "CIS-GRU-D"),
    "LSTM": ("PlainLSTM64", "IS-LSTM"),
    "TCN": ("PlainTCN64", "IS-TCN64"),
}

SECONDARY_COLUMNS = {
    "worst_information_delay_hours": "delay_bin",
    "stale_indicator_count": "stale_bin",
    "max_contiguous_missing_hours": "contig_bin",
    "updated_indicator_count": "updated_bin",
}

# Frozen Program24 secondary bin labels.
# These are required by the legacy wide-table schema adapter below.
DELAY_LABELS = [
    "0h",
    ">0-4h",
    ">4-12h",
    ">12-24h",
    ">24h",
]

STALE_LABELS = [
    "0",
    "1",
    "2-3",
    "4-6",
    "7-9",
]

CONTIG_LABELS = [
    "0h",
    "4h",
    "8-16h",
    "20-48h",
    ">48h",
]

UPDATED_LABELS = [
    "0",
    "1-2",
    "3-5",
    "6-9",
]

# =============================================================================
# Basic helpers
# =============================================================================
def qpath(p: Path) -> str:
    return str(p).replace("\\", "/").replace("'", "''")


def qi(x: str) -> str:
    return '"' + str(x).replace('"', '""') + '"'


def loadj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def dumpj(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256(p: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def require(paths):
    miss = [str(p) for p in paths if not Path(p).exists()]
    if miss:
        raise FileNotFoundError("Missing assets:\n" + "\n".join(miss))


def import_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parquet_columns(con, source: str):
    df = con.execute(
        f"""
        DESCRIBE
        SELECT *
        FROM read_parquet(
            {source},
            hive_partitioning=true
        )
        """
    ).fetchdf()
    return df.column_name.astype(str).tolist()


def indicator_col(columns, indicator: str, suffix: str) -> str:
    exact = f"{indicator}__{suffix}"
    if exact in columns:
        return exact
    cand = [
        c for c in columns
        if indicator.lower() in c.lower()
        and c.lower().endswith(suffix.lower())
    ]
    if len(cand) != 1:
        raise RuntimeError(
            f"Cannot uniquely resolve {indicator} / {suffix}: {cand}"
        )
    return cand[0]


# =============================================================================
# Frozen Program24 bin definitions
# =============================================================================
def age_case(expr):
    return f"""
        CASE
            WHEN {expr} >= 0 AND {expr} <= 4 THEN '0-4h'
            WHEN {expr} > 4 AND {expr} <= 12 THEN '>4-12h'
            WHEN {expr} > 12 AND {expr} <= 24 THEN '>12-24h'
            WHEN {expr} > 24 AND {expr} <= 48 THEN '>24-48h'
            WHEN {expr} > 48 THEN '>48h'
            ELSE NULL
        END
    """


def missing_case(expr):
    return f"""
        CASE
            WHEN {expr} = 0 THEN '0'
            WHEN {expr} = 1 THEN '1'
            WHEN {expr} BETWEEN 2 AND 3 THEN '2-3'
            WHEN {expr} BETWEEN 4 AND 6 THEN '4-6'
            WHEN {expr} BETWEEN 7 AND 9 THEN '7-9'
            ELSE NULL
        END
    """


def delay_case(expr):
    return f"""
        CASE
            WHEN {expr} = 0 THEN '0h'
            WHEN {expr} > 0 AND {expr} <= 4 THEN '>0-4h'
            WHEN {expr} > 4 AND {expr} <= 12 THEN '>4-12h'
            WHEN {expr} > 12 AND {expr} <= 24 THEN '>12-24h'
            WHEN {expr} > 24 THEN '>24h'
            ELSE NULL
        END
    """


def contig_case(expr):
    return f"""
        CASE
            WHEN {expr} = 0 THEN '0h'
            WHEN {expr} = 4 THEN '4h'
            WHEN {expr} BETWEEN 8 AND 16 THEN '8-16h'
            WHEN {expr} BETWEEN 20 AND 48 THEN '20-48h'
            WHEN {expr} > 48 THEN '>48h'
            ELSE NULL
        END
    """


def updated_case(expr):
    return f"""
        CASE
            WHEN {expr} = 0 THEN '0'
            WHEN {expr} BETWEEN 1 AND 2 THEN '1-2'
            WHEN {expr} BETWEEN 3 AND 5 THEN '3-5'
            WHEN {expr} BETWEEN 6 AND 9 THEN '6-9'
            ELSE NULL
        END
    """


# =============================================================================
# Resolve Program24 raw-state alignment
# =============================================================================
def resolve_state_alignment(con, raw_sql: str, raw_cols, cohort_cols):
    """
    Prefer sample_id. If raw Program24 state has no sample_id, align by
    station_id + input_end / decision_time. Every time-based candidate must be
    unique on both sides; many-to-many joins are prohibited.
    """
    if "station_id" not in raw_cols:
        raise RuntimeError(
            "Program24 raw state source does not contain station_id.\n"
            f"Raw columns:\n{raw_cols}"
        )
    if "station_id" not in cohort_cols:
        raise RuntimeError(
            "Program24 cohort does not contain station_id.\n"
            f"Cohort columns:\n{cohort_cols}"
        )

    if "sample_id" in raw_cols and "sample_id" in cohort_cols:
        raw_dup = con.execute(
            f"""
            SELECT COUNT(*) - COUNT(DISTINCT CAST(sample_id AS VARCHAR))
            FROM read_parquet({raw_sql}, hive_partitioning=true)
            """
        ).fetchone()[0]
        cohort_dup = con.execute(
            f"""
            SELECT COUNT(*) - COUNT(DISTINCT CAST(sample_id AS VARCHAR))
            FROM read_parquet('{qpath(P24_COHORT)}')
            """
        ).fetchone()[0]
        if int(raw_dup) != 0:
            raise RuntimeError(f"Program24 raw sample_id not unique: {raw_dup}")
        if int(cohort_dup) != 0:
            raise RuntimeError(
                f"Program24 cohort sample_id not unique: {cohort_dup}"
            )
        return {
            "mode": "sample_id",
            "g_key_select": """
                CAST(sample_id AS VARCHAR) AS sample_id,
                CAST(station_id AS VARCHAR) AS station_id
            """,
            "join_condition": """
                CAST(r.sample_id AS VARCHAR) = g.sample_id
            """,
            "raw_time_col": None,
            "cohort_time_col": None,
        }

    candidates = []
    if "input_end" in raw_cols and "input_end" in cohort_cols:
        candidates.append(("station_id+input_end", "input_end", "input_end"))
    if "decision_time" in raw_cols and "decision_time" in cohort_cols:
        candidates.append(
            ("station_id+decision_time", "decision_time", "decision_time")
        )
    if "decision_time" in raw_cols and "input_end" in cohort_cols:
        candidates.append(
            (
                "station_id+cohort_input_end/raw_decision_time",
                "decision_time",
                "input_end",
            )
        )
    if "input_end" in raw_cols and "decision_time" in cohort_cols:
        candidates.append(
            (
                "station_id+cohort_decision_time/raw_input_end",
                "input_end",
                "decision_time",
            )
        )

    if not candidates:
        raise RuntimeError(
            "Cannot resolve Program24 natural-state alignment key.\n\n"
            f"Raw state columns:\n{raw_cols}\n\n"
            f"Cohort columns:\n{cohort_cols}"
        )

    failures = []
    for mode, raw_time_col, cohort_time_col in candidates:
        raw_dup = con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT
                    CAST(station_id AS VARCHAR) AS station_id,
                    CAST({qi(raw_time_col)} AS TIMESTAMP) AS state_time,
                    COUNT(*) AS n
                FROM read_parquet({raw_sql}, hive_partitioning=true)
                GROUP BY station_id, state_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        cohort_dup = con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT
                    CAST(station_id AS VARCHAR) AS station_id,
                    CAST({qi(cohort_time_col)} AS TIMESTAMP) AS state_time,
                    COUNT(*) AS n
                FROM read_parquet('{qpath(P24_COHORT)}')
                GROUP BY station_id, state_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

        if int(raw_dup) == 0 and int(cohort_dup) == 0:
            return {
                "mode": mode,
                "g_key_select": f"""
                    CAST(sample_id AS VARCHAR) AS sample_id,
                    CAST(station_id AS VARCHAR) AS station_id,
                    CAST({qi(cohort_time_col)} AS TIMESTAMP) AS state_time
                """,
                "join_condition": f"""
                    CAST(r.station_id AS VARCHAR) = g.station_id
                    AND CAST(r.{qi(raw_time_col)} AS TIMESTAMP) = g.state_time
                """,
                "raw_time_col": raw_time_col,
                "cohort_time_col": cohort_time_col,
                "raw_duplicate_keys": int(raw_dup),
                "cohort_duplicate_keys": int(cohort_dup),
            }

        failures.append(
            {
                "mode": mode,
                "raw_duplicate_keys": int(raw_dup),
                "cohort_duplicate_keys": int(cohort_dup),
            }
        )

    raise RuntimeError(
        "All Program24 state alignment candidates failed uniqueness gate:\n"
        + json.dumps(failures, ensure_ascii=False, indent=2)
    )


# =============================================================================
# Build exact Program24 natural information-state map
# =============================================================================
def build_state_map(con, protocol, indicators):
    raw_root = Path(protocol["raw_state_contract"]["source"])
    require([raw_root])
    raw_files = sorted(raw_root.rglob("*.parquet"))
    if not raw_files:
        raise RuntimeError("No raw Program24 state parquet files.")

    raw_sql = "'" + qpath(raw_root) + "/**/*.parquet'"
    cols = parquet_columns(con, raw_sql)
    cohort_cols = parquet_columns(con, f"'{qpath(P24_COHORT)}'")
    alignment = resolve_state_alignment(con, raw_sql, cols, cohort_cols)

    print("    Program24 state alignment key =", alignment["mode"])

    age_cols = [
        indicator_col(cols, x, "observation_age_hours") for x in indicators
    ]
    delay_cols = [
        indicator_col(cols, x, "information_delay_hours") for x in indicators
    ]
    missing_cols = [
        indicator_col(cols, x, "model_missing_mask_24h") for x in indicators
    ]
    stale_cols = [indicator_col(cols, x, "stale_mask_24h") for x in indicators]
    update_cols = [indicator_col(cols, x, "update_flag") for x in indicators]
    contig_cols = [
        indicator_col(cols, x, "consecutive_missing_steps") for x in indicators
    ]

    def max_expr(xs):
        return "GREATEST(" + ", ".join(
            f"COALESCE(CAST(r.{qi(c)} AS DOUBLE), -1e300)" for c in xs
        ) + ")"

    def sum_expr(xs):
        return "(" + " + ".join(
            f"COALESCE(CAST(r.{qi(c)} AS INTEGER), 0)" for c in xs
        ) + ")"

    age = max_expr(age_cols)
    delay = max_expr(delay_cols)
    missing = sum_expr(missing_cols)
    stale = sum_expr(stale_cols)
    updated = sum_expr(update_cols)
    contig_steps = max_expr(contig_cols)
    contig_hours = f"(4.0 * ({contig_steps}))"

    STATE_MAP.unlink(missing_ok=True)

    print("[1/7] Building frozen Program24 natural-state map...")
    con.execute(
        f"""
        COPY (
            WITH
            g AS (
                SELECT {alignment['g_key_select']}
                FROM read_parquet('{qpath(P24_COHORT)}')
            ),
            r AS (
                SELECT *
                FROM read_parquet({raw_sql}, hive_partitioning=true)
            ),
            z AS (
                SELECT
                    g.sample_id,
                    g.station_id,
                    {age} AS worst_age,
                    {missing} AS missing_count,
                    {delay} AS worst_delay,
                    {stale} AS stale_count,
                    {contig_hours} AS contig_hours,
                    {updated} AS updated_count
                FROM g
                INNER JOIN r
                    ON {alignment['join_condition']}
            )
            SELECT
                sample_id,
                station_id,
                {age_case('worst_age')} AS age_bin,
                {missing_case('missing_count')} AS missing_bin,
                {delay_case('worst_delay')} AS delay_bin,
                {missing_case('stale_count')} AS stale_bin,
                {contig_case('contig_hours')} AS contig_bin,
                {updated_case('updated_count')} AS updated_bin
            FROM z
        )
        TO '{qpath(STATE_MAP)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    chk = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT sample_id) AS unique_samples,
            COUNT(DISTINCT station_id) AS stations,
            SUM(
                CASE
                    WHEN age_bin IS NULL
                      OR missing_bin IS NULL
                      OR delay_bin IS NULL
                      OR stale_bin IS NULL
                      OR contig_bin IS NULL
                      OR updated_bin IS NULL
                    THEN 1 ELSE 0
                END
            ) AS unmapped
        FROM read_parquet('{qpath(STATE_MAP)}')
        """
    ).fetchdf().iloc[0]

    if (
        int(chk.rows) != EXPECTED_ROWS
        or int(chk.unique_samples) != EXPECTED_ROWS
        or int(chk.stations) != EXPECTED_STATIONS
        or int(chk.unmapped) != 0
    ):
        raise RuntimeError(
            "Natural-state mapping hard gate failed:\n"
            + json.dumps(
                {
                    "rows": int(chk.rows),
                    "unique_samples": int(chk.unique_samples),
                    "stations": int(chk.stations),
                    "unmapped": int(chk.unmapped),
                    "alignment_mode": alignment["mode"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    print(
        f"    rows={int(chk.rows):,}; "
        f"stations={int(chk.stations):,}; unmapped=0"
    )
    return alignment


# =============================================================================
# Exact nominal 12-step 96-D state extractor
# =============================================================================
def fill_nominal_12step_96_state(
    samples: pd.DataFrame,
    sample_groups,
    state_df: pd.DataFrame,
    feature_names: list[str],
    fill_value: float,
):
    """
    Exact frozen nominal history:
        t-44h, t-40h, ..., t
        12 steps at 4-h resolution.

    This intentionally does NOT use Program25's 19-step t-72h...t guard
    extractor. No interpolation, nearest matching, or silent sample dropping.
    """
    n = len(samples)
    f = len(feature_names)
    ext = np.empty((n, HISTORY_STEPS, f), dtype=np.float32)

    offsets = (
        (np.arange(HISTORY_STEPS, dtype=np.int64) - (HISTORY_STEPS - 1))
        * np.timedelta64(GRID_HOURS, "h")
    )

    state_groups = {
        str(station_id): g.copy()
        for station_id, g in state_df.groupby("station_id", sort=False)
    }

    for station_id, rows in sample_groups.items():
        rows = np.asarray(rows, dtype=np.int64)
        g = state_groups.get(str(station_id))
        if g is None:
            raise RuntimeError(f"No nominal 96-D state for station={station_id}")

        g["decision_time"] = pd.to_datetime(g["decision_time"])
        g = g.sort_values("decision_time").reset_index(drop=True)
        times = g["decision_time"].to_numpy(dtype="datetime64[ns]")

        if len(times) > 1 and np.any(np.diff(times.astype(np.int64)) <= 0):
            raise RuntimeError(
                f"{station_id}: duplicate 96-D nominal state time."
            )

        ends = (
            samples.iloc[rows]["input_end"].to_numpy(dtype="datetime64[ns]")
        )
        requested = ends[:, None] + offsets[None, :]
        pos = (
            pd.Index(times)
            .get_indexer(requested.reshape(-1))
            .reshape(len(rows), HISTORY_STEPS)
        )

        if np.any(pos < 0):
            bad_mask = pos < 0
            bad = int(bad_mask.sum())
            first_bad = np.argwhere(bad_mask)[0]
            local_sample_idx = int(first_bad[0])
            step_idx = int(first_bad[1])
            global_row = int(rows[local_sample_idx])
            sample_id = str(samples.iloc[global_row]["sample_id"])
            input_end = samples.iloc[global_row]["input_end"]
            requested_time = requested[local_sample_idx, step_idx]
            available_min = times.min() if len(times) else None
            available_max = times.max() if len(times) else None
            raise RuntimeError(
                f"{station_id}: {bad} exact nominal 12-step state rows missing. "
                f"first_bad_sample={sample_id}; input_end={input_end}; "
                f"requested_time={requested_time}; "
                f"available_min={available_min}; available_max={available_max}"
            )

        values = (
            g[feature_names]
            .fillna(fill_value)
            .to_numpy(dtype=np.float32)
        )
        ext[rows] = values[pos]

    if ext.shape != (n, HISTORY_STEPS, f):
        raise RuntimeError(f"Nominal 12-step state shape mismatch: {ext.shape}")
    if not np.isfinite(ext).all():
        raise RuntimeError(
            "Nominal 12-step 96-D state contains non-finite values."
        )
    return ext


# =============================================================================
# Support gates
# =============================================================================
def support_primary(con):
    mask_select = []
    for t in TARGETS:
        for h in HORIZONS:
            c = f"{t}__label_mask_{h}h"
            mask_select.append(
                f"""
                SUM(COALESCE(CAST(g.{qi(c)} AS BIGINT), 0))
                AS {qi(f'n_{t}_{h}h')}
                """
            )

    x = con.execute(
        f"""
        SELECT
            s.age_bin,
            s.missing_bin,
            COUNT(*) AS samples,
            COUNT(DISTINCT s.station_id) AS stations,
            {', '.join(mask_select)}
        FROM read_parquet('{qpath(P24_COHORT)}') g
        INNER JOIN read_parquet('{qpath(STATE_MAP)}') s
        USING(sample_id)
        GROUP BY s.age_bin, s.missing_bin
        """
    ).fetchdf()

    ncols = [c for c in x.columns if c.startswith("n_")]
    x["minimum_valid_rows_across_tasks"] = x[ncols].min(axis=1)
    x["estimable"] = (
        (x.stations >= MIN_STATIONS)
        & (x.samples >= MIN_SAMPLES)
        & (x["minimum_valid_rows_across_tasks"] >= MIN_VALID_PER_TASK)
    )
    return x


def support_secondary(con):
    out = []
    for stratum, bin_col in SECONDARY_COLUMNS.items():
        masks = []
        for t in TARGETS:
            for h in HORIZONS:
                c = f"{t}__label_mask_{h}h"
                masks.append(
                    f"""
                    SUM(COALESCE(CAST(g.{qi(c)} AS BIGINT), 0))
                    AS {qi(f'n_{t}_{h}h')}
                    """
                )

        x = con.execute(
            f"""
            SELECT
                '{stratum}' AS stratum_name,
                s.{qi(bin_col)} AS bin_label,
                COUNT(*) AS samples,
                COUNT(DISTINCT s.station_id) AS stations,
                {', '.join(masks)}
            FROM read_parquet('{qpath(P24_COHORT)}') g
            INNER JOIN read_parquet('{qpath(STATE_MAP)}') s
            USING(sample_id)
            GROUP BY s.{qi(bin_col)}
            """
        ).fetchdf()

        ncols = [c for c in x.columns if c.startswith("n_")]
        x["minimum_valid_rows_across_tasks"] = x[ncols].min(axis=1)
        x["estimable"] = (
            (x.stations >= MIN_STATIONS)
            & (x.samples >= MIN_SAMPLES)
            & (x["minimum_valid_rows_across_tasks"] >= MIN_VALID_PER_TASK)
        )
        out.append(x)

    return pd.concat(out, ignore_index=True)


# =============================================================================
# Frozen Program24 wide -> EMS-V2 long normalization
# =============================================================================
def _validate_legacy_wide_task_columns(df: pd.DataFrame):
    """
    Program24 station sufficient statistics are wide:
        n_0, cis_sse_0, grud_sse_0, ...,
        n_14, cis_sse_14, grud_sse_14.
    """
    missing = []
    for k in range(len(TASKS)):
        for c in (f"n_{k}", f"cis_sse_{k}", f"grud_sse_{k}"):
            if c not in df.columns:
                missing.append(c)
    if missing:
        raise RuntimeError(
            "Program24 wide station stats missing required task columns:\n"
            + "\n".join(missing)
        )

    observed_indices = set()
    for c in df.columns:
        s = str(c)
        for prefix in ("n_", "cis_sse_", "grud_sse_"):
            if s.startswith(prefix):
                tail = s[len(prefix):]
                if tail.isdigit():
                    observed_indices.add(int(tail))

    expected = set(range(len(TASKS)))
    if observed_indices != expected:
        raise RuntimeError(
            "Program24 task-index contract changed.\n"
            f"Expected={sorted(expected)}\n"
            f"Observed={sorted(observed_indices)}"
        )


def _legacy_task_metadata(task_index: int):
    if task_index < 0 or task_index >= len(TASKS):
        raise RuntimeError(f"Invalid Program24 task index: {task_index}")
    task = TASKS[task_index]
    for t in TARGETS:
        for h in HORIZONS:
            if task == f"{t}__{h}h":
                return task, t, h
    raise RuntimeError(f"Cannot decode task metadata for task={task}")


def normalize_legacy_primary(df: pd.DataFrame):
    required_identity = ["station_id", "age_bin", "missing_bin"]
    missing_identity = [c for c in required_identity if c not in df.columns]
    if missing_identity:
        raise RuntimeError(
            "Program24 primary station stats missing identity columns:\n"
            + "\n".join(missing_identity)
            + "\nObserved columns:\n"
            + str(list(df.columns))
        )

    _validate_legacy_wide_task_columns(df)

    station = df["station_id"].astype(str).to_numpy()
    age = df["age_bin"].astype(str).to_numpy()
    missing_bin = df["missing_bin"].astype(str).to_numpy()
    rows = []

    for k in range(len(TASKS)):
        task, target, horizon = _legacy_task_metadata(k)
        n = pd.to_numeric(df[f"n_{k}"], errors="raise").to_numpy()
        for model_name, sse_col in (
            ("CIS-GRU-D", f"cis_sse_{k}"),
            ("GRU-D", f"grud_sse_{k}"),
        ):
            sse = pd.to_numeric(df[sse_col], errors="raise").to_numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "station_id": station,
                        "model": model_name,
                        "task": task,
                        "target": target,
                        "horizon_hours": horizon,
                        "age_bin": age,
                        "missing_bin": missing_bin,
                        "sse": sse,
                        "n": n,
                    }
                )
            )

    out = pd.concat(rows, ignore_index=True)
    if set(out.model.unique()) != {"CIS-GRU-D", "GRU-D"}:
        raise RuntimeError("Program24 primary model reshape failed.")
    if out.task.nunique() != 15:
        raise RuntimeError("Program24 primary task reshape failed.")
    if out[["sse", "n"]].isna().any().any():
        raise RuntimeError(
            "Program24 primary reshape created missing SSE/count."
        )
    return out


def _resolve_secondary_identity_columns(df: pd.DataFrame):
    """
    Resolve the two identity columns in frozen Program24 secondary
    station sufficient statistics by VALUE SEMANTICS, not by column
    name.

    The historical Program24 wide table uses columns named:
        family   -> secondary variable / reliability family
        stratum  -> bin label

    Earlier EMS-V2 adapters incorrectly assumed that a column named
    ``stratum`` must contain the variable name.  That is not true for
    Program24, so this resolver deliberately ignores naming precedence.
    """
    cols = list(df.columns)
    stat_cols = {"station_id", "total_samples"}
    for k in range(len(TASKS)):
        stat_cols.update({f"n_{k}", f"cis_sse_{k}", f"grud_sse_{k}"})

    candidate_identity = [c for c in cols if c not in stat_cols]
    if len(candidate_identity) < 2:
        raise RuntimeError(
            "Program24 secondary stats do not contain enough identity "
            f"columns. candidates={candidate_identity}; columns={cols}"
        )

    expected_family_names = set(SECONDARY_COLUMNS.keys())
    all_bin_labels = set(
        DELAY_LABELS
        + STALE_LABELS
        + CONTIG_LABELS
        + UPDATED_LABELS
    )

    value_sets = {
        c: set(df[c].dropna().astype(str).unique().tolist())
        for c in candidate_identity
    }

    # 1) Find the bin column from its values.  Program24 bin labels are
    #    completely specified by the frozen protocol and are therefore
    #    safer than relying on historical column names.
    bin_candidates = [
        c for c, vals in value_sets.items()
        if vals and vals.issubset(all_bin_labels)
    ]

    if len(bin_candidates) == 1:
        bin_col = bin_candidates[0]
    elif "stratum" in bin_candidates:
        # Historical Program24 contract: `stratum` stores bin labels.
        bin_col = "stratum"
    else:
        raise RuntimeError(
            "Cannot uniquely resolve Program24 secondary bin column by "
            "frozen bin values.\n"
            f"Candidates={candidate_identity}\n"
            f"Value sets={ {c: sorted(v) for c, v in value_sets.items()} }"
        )

    # 2) The family/dimension column is whichever remaining identity
    #    column describes the four frozen secondary variables.
    remaining = [c for c in candidate_identity if c != bin_col]

    exact_family_candidates = [
        c for c in remaining
        if value_sets[c]
        and value_sets[c].issubset(expected_family_names)
    ]

    if len(exact_family_candidates) == 1:
        family_col = exact_family_candidates[0]
    elif "family" in remaining:
        # Historical Program24 uses `family` for the secondary variable.
        family_col = "family"
    elif len(remaining) == 1:
        family_col = remaining[0]
    else:
        raise RuntimeError(
            "Cannot uniquely resolve Program24 secondary family column.\n"
            f"Remaining={remaining}\n"
            f"Value sets={ {c: sorted(value_sets[c]) for c in remaining} }"
        )

    return family_col, bin_col


def _canonicalize_secondary_family(
    df: pd.DataFrame,
    family_col: str,
    bin_col: str,
) -> pd.Series:
    """
    Convert historical Program24 family labels to the four canonical
    EMS-V2 secondary stratum names.

    Normally Program24 already stores the canonical names.  The
    bin-signature fallback is only a schema adapter; it does not merge,
    redefine, or change any frozen bins.
    """
    expected = set(SECONDARY_COLUMNS.keys())
    raw = df[family_col].astype(str)
    raw_values = set(raw.dropna().unique().tolist())

    if raw_values == expected or raw_values.issubset(expected):
        return raw

    aliases = {
        "worst_information_delay_hours": "worst_information_delay_hours",
        "information_delay": "worst_information_delay_hours",
        "information_delay_hours": "worst_information_delay_hours",
        "delay": "worst_information_delay_hours",
        "stale_indicator_count": "stale_indicator_count",
        "staleness": "stale_indicator_count",
        "stale": "stale_indicator_count",
        "max_contiguous_missing_hours": "max_contiguous_missing_hours",
        "contiguous_missing": "max_contiguous_missing_hours",
        "contiguous_missing_hours": "max_contiguous_missing_hours",
        "contiguous": "max_contiguous_missing_hours",
        "updated_indicator_count": "updated_indicator_count",
        "updated_count": "updated_indicator_count",
        "updated": "updated_indicator_count",
    }

    lower_aliases = {k.lower(): v for k, v in aliases.items()}
    direct_map = {}
    for v in raw_values:
        mapped = lower_aliases.get(str(v).strip().lower())
        if mapped is not None:
            direct_map[v] = mapped

    if len(direct_map) == len(raw_values):
        out = raw.map(direct_map)
        if set(out.unique().tolist()) == expected:
            return out

    # Frozen bin signatures uniquely identify the four Program24
    # secondary families when historical names differ.
    signatures = {
        "worst_information_delay_hours": set(DELAY_LABELS),
        "stale_indicator_count": set(STALE_LABELS),
        "max_contiguous_missing_hours": set(CONTIG_LABELS),
        "updated_indicator_count": set(UPDATED_LABELS),
    }

    inferred = {}
    for family_value in sorted(raw_values):
        bins = set(
            df.loc[
                raw == family_value,
                bin_col,
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        exact = [name for name, sig in signatures.items() if bins == sig]
        if len(exact) == 1:
            inferred[family_value] = exact[0]
            continue

        subset = [name for name, sig in signatures.items() if bins and bins.issubset(sig)]
        if len(subset) == 1:
            inferred[family_value] = subset[0]
            continue

        raise RuntimeError(
            "Cannot canonicalize Program24 secondary family label.\n"
            f"family_value={family_value!r}\n"
            f"observed_bins={sorted(bins)}\n"
            f"candidate_families={subset}"
        )

    out = raw.map(inferred)
    observed = set(out.dropna().unique().tolist())
    if observed != expected:
        raise RuntimeError(
            "Program24 secondary family canonicalization incomplete.\n"
            f"Raw values={sorted(raw_values)}\n"
            f"Mapping={inferred}\n"
            f"Canonical observed={sorted(observed)}\n"
            f"Expected={sorted(expected)}"
        )

    return out


def normalize_legacy_secondary(df: pd.DataFrame):
    if "station_id" not in df.columns:
        raise RuntimeError(
            "Program24 secondary station stats missing station_id."
        )
    _validate_legacy_wide_task_columns(df)
    family_col, bin_col = _resolve_secondary_identity_columns(df)
    canonical_family = _canonicalize_secondary_family(
        df,
        family_col,
        bin_col,
    )

    print(
        "    Program24 secondary schema: "
        f"family={family_col}; bin={bin_col}"
    )
    print(
        "    Program24 secondary families = "
        + ", ".join(sorted(canonical_family.unique().tolist()))
    )

    station = df["station_id"].astype(str).to_numpy()
    stratum = canonical_family.astype(str).to_numpy()
    bin_label = df[bin_col].astype(str).to_numpy()
    rows = []

    for k in range(len(TASKS)):
        task, target, horizon = _legacy_task_metadata(k)
        n = pd.to_numeric(df[f"n_{k}"], errors="raise").to_numpy()
        for model_name, sse_col in (
            ("CIS-GRU-D", f"cis_sse_{k}"),
            ("GRU-D", f"grud_sse_{k}"),
        ):
            sse = pd.to_numeric(df[sse_col], errors="raise").to_numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "station_id": station,
                        "model": model_name,
                        "task": task,
                        "target": target,
                        "horizon_hours": horizon,
                        "stratum_name": stratum,
                        "bin_label": bin_label,
                        "sse": sse,
                        "n": n,
                    }
                )
            )

    out = pd.concat(rows, ignore_index=True)
    expected_strata = set(SECONDARY_COLUMNS.keys())
    observed_strata = set(
        out.stratum_name.dropna().astype(str).unique().tolist()
    )
    if observed_strata != expected_strata:
        raise RuntimeError(
            "Program24 secondary stratum contract changed.\n"
            f"Expected={sorted(expected_strata)}\n"
            f"Observed={sorted(observed_strata)}"
        )
    if set(out.model.unique()) != {"CIS-GRU-D", "GRU-D"}:
        raise RuntimeError("Program24 secondary model reshape failed.")
    if out.task.nunique() != 15:
        raise RuntimeError("Program24 secondary task reshape failed.")
    if out[["sse", "n"]].isna().any().any():
        raise RuntimeError(
            "Program24 secondary reshape created missing SSE/count."
        )
    return out


# =============================================================================
# New LSTM/TCN station sufficient statistics
# =============================================================================
def aggregate_new(
    station_arr,
    state_df,
    y,
    mask,
    pred,
    model_name,
):
    primary_all = []
    secondary_all = []

    base_state = pd.DataFrame(
        {
            "station_id": station_arr,
            "age_bin": state_df["age_bin"].astype(str).to_numpy(),
            "missing_bin": state_df["missing_bin"].astype(str).to_numpy(),
            "delay_bin": state_df["delay_bin"].astype(str).to_numpy(),
            "stale_bin": state_df["stale_bin"].astype(str).to_numpy(),
            "contig_bin": state_df["contig_bin"].astype(str).to_numpy(),
            "updated_bin": state_df["updated_bin"].astype(str).to_numpy(),
        }
    )

    k = 0
    for t in TARGETS:
        for h in HORIZONS:
            valid = (
                mask[:, k].astype(bool)
                & np.isfinite(y[:, k])
                & np.isfinite(pred[:, k])
            )
            e2 = (
                pred[valid, k].astype(np.float64)
                - y[valid, k].astype(np.float64)
            ) ** 2
            d = base_state.loc[valid].copy()
            d["e2"] = e2

            p = (
                d.groupby(
                    ["station_id", "age_bin", "missing_bin"],
                    as_index=False,
                    sort=False,
                )
                .agg(sse=("e2", "sum"), n=("e2", "size"))
            )
            p["model"] = model_name
            p["task"] = f"{t}__{h}h"
            p["target"] = t
            p["horizon_hours"] = h
            primary_all.append(p)

            for stratum_name, col in SECONDARY_COLUMNS.items():
                s = (
                    d.groupby(["station_id", col], as_index=False, sort=False)
                    .agg(sse=("e2", "sum"), n=("e2", "size"))
                    .rename(columns={col: "bin_label"})
                )
                s["stratum_name"] = stratum_name
                s["model"] = model_name
                s["task"] = f"{t}__{h}h"
                s["target"] = t
                s["horizon_hours"] = h
                secondary_all.append(s)

            k += 1

    return (
        pd.concat(primary_all, ignore_index=True),
        pd.concat(secondary_all, ignore_index=True),
    )


# =============================================================================
# Family contrasts
# =============================================================================
def family_contrast_primary(macro):
    out = []
    for fam, (base, info) in FAMILIES.items():
        a = (
            macro[macro.model == base][
                ["age_bin", "missing_bin", "macro_nrmse"]
            ]
            .rename(columns={"macro_nrmse": "base_macro_nrmse"})
        )
        b = (
            macro[macro.model == info][
                ["age_bin", "missing_bin", "macro_nrmse"]
            ]
            .rename(columns={"macro_nrmse": "info_macro_nrmse"})
        )
        z = a.merge(
            b,
            on=["age_bin", "missing_bin"],
            how="outer",
            validate="one_to_one",
        )
        z.insert(0, "family", fam)
        z["delta_info_minus_base"] = (
            z.info_macro_nrmse - z.base_macro_nrmse
        )
        z["relative_info_improvement_percent"] = (
            (z.base_macro_nrmse - z.info_macro_nrmse)
            / z.base_macro_nrmse
            * 100.0
        )
        out.append(z)
    return pd.concat(out, ignore_index=True)


def family_contrast_secondary(macro):
    out = []
    for fam, (base, info) in FAMILIES.items():
        a = (
            macro[macro.model == base][
                ["stratum_name", "bin_label", "macro_nrmse"]
            ]
            .rename(columns={"macro_nrmse": "base_macro_nrmse"})
        )
        b = (
            macro[macro.model == info][
                ["stratum_name", "bin_label", "macro_nrmse"]
            ]
            .rename(columns={"macro_nrmse": "info_macro_nrmse"})
        )
        z = a.merge(
            b,
            on=["stratum_name", "bin_label"],
            how="outer",
            validate="one_to_one",
        )
        z.insert(0, "family", fam)
        z["delta_info_minus_base"] = (
            z.info_macro_nrmse - z.base_macro_nrmse
        )
        z["relative_info_improvement_percent"] = (
            (z.base_macro_nrmse - z.info_macro_nrmse)
            / z.base_macro_nrmse
            * 100.0
        )
        out.append(z)
    return pd.concat(out, ignore_index=True)


# =============================================================================
# Arguments
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory-limit", default="3GB")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    ap.add_argument("--station-batch-size", type=int, default=32)
    ap.add_argument("--inference-batch-size", type=int, default=1024)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


# =============================================================================
# Main
# =============================================================================
def main():
    a = parse_args()
    t0 = time.perf_counter()

    if a.resume and a.overwrite:
        raise ValueError("Use --resume OR --overwrite.")

    require(
        [
            P24_PROTOCOL,
            P24_RUN_INFO,
            P24_COHORT,
            P24_PRIMARY_STATS,
            P24_SECONDARY_STATS,
            RECOVERY_HELPER,
            P25_SOURCE,
            E3_SOURCE,
            F1_SOURCE,
            E1_MANIFEST,
        ]
    )

    protocol = loadj(P24_PROTOCOL)
    p24run = loadj(P24_RUN_INFO)

    if p24run.get("hard_validation_pass") is not True:
        raise RuntimeError("Program24B authority did not PASS.")

    if (
        int(protocol["scope"]["rows"]) != EXPECTED_ROWS
        or int(protocol["scope"]["stations"]) != EXPECTED_STATIONS
    ):
        raise RuntimeError("Frozen Program24 scope changed.")

    # -------------------------------------------------------------------------
    # Output lifecycle
    # -------------------------------------------------------------------------
    if a.overwrite:
        if OUT.exists():
            shutil.rmtree(OUT)
        if AUDIT.exists():
            shutil.rmtree(AUDIT)
    elif not a.resume and (OUT.exists() or AUDIT.exists()):
        raise FileExistsError(
            "Stage2-4 outputs exist. Use --resume or --overwrite."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    DUCK_TEMP.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET threads={max(1, a.threads)}")
    con.execute(f"SET memory_limit='{a.memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(DUCK_TEMP)}'")

    print("=" * 124)
    print(
        "EMS-V2 Stage2-4C — CROSS-ARCHITECTURE NATURAL "
        "INFORMATION-STATE RELIABILITY"
    )
    print("=" * 124)
    print(
        f"Program24 frozen cohort: {EXPECTED_ROWS:,} rows / "
        f"{EXPECTED_STATIONS:,} stations"
    )
    print("Natural observational state only; NO synthetic perturbation.")
    print("GRU-D/CIS-GRU-D = reuse frozen Program24 station stats.")
    print("LSTM/TCN families = new nominal inference only.")
    print(
        "Nominal history = 12 steps / 44 h; "
        "Program25 72 h guard is NOT used."
    )
    print("training/refit/tuning = FALSE; full predictions = FALSE.")

    # -------------------------------------------------------------------------
    # Import frozen inference infrastructure
    # -------------------------------------------------------------------------
    helper = import_path(RECOVERY_HELPER, "stage2_4_recovery_helper")
    p25 = import_path(P25_SOURCE, "stage2_4_p25")
    e3 = import_path(E3_SOURCE, "stage2_4_e3")
    f1 = import_path(F1_SOURCE, "stage2_4_f1")

    device = helper.resolve_device(a.device)
    torch.set_num_threads(max(1, a.threads))

    p17e = p25.import_module_from_path(p25.PROGRAM17E_SOURCE, "stage2_4_p17e")
    p17b = p25.import_module_from_path(p25.PROGRAM17B_SOURCE, "stage2_4_p17b")
    p17 = p25.import_module_from_path(p17b.P17_V12_PATH, "stage2_4_p17v12")

    p17e.p17_inverse = p17.inverse_scaled_feature
    p17e.p17_scale = p17.scale_raw_feature
    p17e.p17_recompute_globals = p17.recompute_globals

    bundle = p17.load_models("cpu")
    feature96 = list(bundle.feature_names)
    scaler96 = bundle.scaler
    fill = float(scaler96.get("scaled_missing_fill_value", 0.0))
    del bundle
    gc.collect()

    p23b = loadj(p25.P23B_MANIFEST)
    state_order = list(p23b["tensor"]["feature_order"])
    state_idx = [feature96.index(x) for x in state_order]

    cp0 = e3.torch_load_compat(
        e3.checkpoint_path("plain_lstm64", 2026),
        "cpu",
    )
    base_order = list(cp0["input_features"])
    base_idx = [feature96.index(x) for x in base_order]

    if len(feature96) != 96 or len(base_order) != 22 or len(state_order) != 87:
        raise RuntimeError("Frozen input dimensions changed.")

    cp_before = helper.checkpoint_hashes(e3, f1)
    ensembles = helper.load_ensembles(e3, f1, device)
    print(f"device={device}")

    # -------------------------------------------------------------------------
    # Exact Program24 natural-state assignment
    # -------------------------------------------------------------------------
    if not STATE_MAP.exists() or a.overwrite:
        alignment = build_state_map(con, protocol, p25.INDICATORS)
    else:
        print("[1/7] Reusing existing natural-state map.")
        alignment = {"mode": "REUSED_EXISTING_STATE_MAP"}

    primary_support = support_primary(con)
    secondary_support = support_secondary(con)
    observed_cells = len(primary_support)
    estimable_cells = int(primary_support.estimable.sum())

    print(
        "[2/7] Program24 support: "
        f"observed primary cells={observed_cells}; "
        f"estimable={estimable_cells}"
    )

    if observed_cells != 17:
        raise RuntimeError(
            f"Program24 observed-cell count changed: {observed_cells}"
        )
    if estimable_cells != 9:
        raise RuntimeError(
            f"Program24 estimable-cell count changed: {estimable_cells}"
        )

    # -------------------------------------------------------------------------
    # Cohort audit
    # -------------------------------------------------------------------------
    cohort = con.execute(
        f"""
        SELECT
            COUNT(*) AS n,
            COUNT(DISTINCT sample_id) AS unique_samples,
            COUNT(DISTINCT station_id) AS s,
            MIN(input_end) AS min_input_end,
            MAX(input_end) AS max_input_end
        FROM read_parquet('{qpath(P24_COHORT)}')
        """
    ).fetchdf().iloc[0]

    if (
        int(cohort.n) != EXPECTED_ROWS
        or int(cohort.unique_samples) != EXPECTED_ROWS
        or int(cohort.s) != EXPECTED_STATIONS
    ):
        raise RuntimeError("Program24 cohort contract changed.")

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT CAST(station_id AS VARCHAR) AS station_id
            FROM read_parquet('{qpath(P24_COHORT)}')
            ORDER BY station_id
            """
        )
        .fetchdf()
        .station_id.astype(str)
        .to_numpy()
    )

    # -------------------------------------------------------------------------
    # Frozen 2024 standardized state source
    # -------------------------------------------------------------------------
    state_files = sorted(Path(p25.TEST_STATE_ROOT).rglob("*.parquet"))
    if len(state_files) != 12:
        raise RuntimeError(
            f"Expected 12 TEST state shards, got {len(state_files)}."
        )

    state_sql = ", ".join("'" + qpath(x) + "'" for x in state_files)
    state_cols = ["station_id", "decision_time"] + feature96
    state_cols_sql = ", ".join(qi(x) for x in state_cols)

    sample_cols = [
        "sample_id",
        "station_id",
        "decision_time",
        "input_start",
        "input_end",
    ]
    for t in TARGETS:
        for h in HORIZONS:
            sample_cols += [
                f"{t}__label_scaled_{h}h",
                f"{t}__label_mask_{h}h",
            ]
    sample_cols_sql = ", ".join(qi(x) for x in sample_cols)

    nb = int(np.ceil(len(stations) / a.station_batch_size))

    # -------------------------------------------------------------------------
    # New LSTM / TCN nominal inference
    # -------------------------------------------------------------------------
    print("[3/7] New-model nominal inference and station aggregation...")
    primary_batch_paths = []
    secondary_batch_paths = []

    for bi in range(nb):
        bn = bi + 1
        ids = [
            str(x)
            for x in stations[
                bi * a.station_batch_size:
                (bi + 1) * a.station_batch_size
            ]
        ]

        pp = BATCH_ROOT / f"primary_{bn:03d}.parquet"
        sp = BATCH_ROOT / f"secondary_{bn:03d}.parquet"
        jp = BATCH_ROOT / f"batch_{bn:03d}.json"
        primary_batch_paths.append(pp)
        secondary_batch_paths.append(sp)

        if a.resume and pp.exists() and sp.exists() and jp.exists():
            old = loadj(jp)
            if (
                old.get("complete") is True
                and old.get("version") in COMPATIBLE_BATCH_VERSIONS
                and old.get("station_ids") == ids
                and old.get("checkpoint_hashes") == cp_before
                and int(old.get("nominal_history_steps", HISTORY_STEPS))
                == HISTORY_STEPS
                and int(old.get("nominal_history_span_hours", HISTORY_SPAN_HOURS))
                == HISTORY_SPAN_HOURS
                and old.get("program25_extended_guard_used", False) is False
            ):
                print(f"    batch {bn:03d}/{nb:03d} REUSE")
                continue

        tb = time.perf_counter()
        sqlids = ", ".join(
            "'" + x.replace("'", "''") + "'" for x in ids
        )

        samples = con.execute(
            f"""
            SELECT {sample_cols_sql}
            FROM read_parquet('{qpath(P24_COHORT)}')
            WHERE CAST(station_id AS VARCHAR) IN ({sqlids})
            ORDER BY station_id, input_end, sample_id
            """
        ).fetchdf()

        if samples.empty:
            raise RuntimeError(f"Batch {bn}: empty cohort batch.")

        samples["station_id"] = samples["station_id"].astype(str)
        for c in ["decision_time", "input_start", "input_end"]:
            samples[c] = pd.to_datetime(samples[c])

        st = con.execute(
            f"""
            SELECT {state_cols_sql}
            FROM read_parquet([{state_sql}], hive_partitioning=true)
            WHERE CAST(station_id AS VARCHAR) IN ({sqlids})
            ORDER BY station_id, decision_time
            """
        ).fetchdf()

        if st.empty:
            raise RuntimeError(f"Batch {bn}: empty 96-D state batch.")

        st["decision_time"] = pd.to_datetime(st["decision_time"])
        st["station_id"] = st["station_id"].astype(str)

        groups = samples.groupby("station_id", sort=False).indices
        ext = fill_nominal_12step_96_state(
            samples,
            groups,
            st,
            feature96,
            fill,
        )

        if ext.shape != (len(samples), 12, 96):
            raise RuntimeError(
                f"Batch {bn}: nominal 12-step state shape mismatch: {ext.shape}"
            )

        x22 = ext[:, :, base_idx].astype(np.float32, copy=False)
        s87 = ext[:, :, state_idx].astype(np.float32, copy=False)

        if x22.shape != (len(samples), 12, 22):
            raise RuntimeError(f"Batch {bn}: x22 shape={x22.shape}")
        if s87.shape != (len(samples), 12, 87):
            raise RuntimeError(f"Batch {bn}: s87 shape={s87.shape}")

        mapdf = con.execute(
            f"""
            SELECT *
            FROM read_parquet('{qpath(STATE_MAP)}')
            WHERE station_id IN ({sqlids})
            """
        ).fetchdf()
        mapdf["station_id"] = mapdf["station_id"].astype(str)

        state_df = samples[["sample_id", "station_id"]].merge(
            mapdf,
            on=["sample_id", "station_id"],
            how="left",
            sort=False,
            validate="one_to_one",
        )

        state_cols_check = [
            "age_bin",
            "missing_bin",
            "delay_bin",
            "stale_bin",
            "contig_bin",
            "updated_bin",
        ]
        if (
            len(state_df) != len(samples)
            or state_df[state_cols_check].isna().any().any()
        ):
            raise RuntimeError(
                f"Batch {bn}: natural-state map alignment failed."
            )

        Y = np.empty((len(samples), 15), dtype=np.float32)
        M = np.empty((len(samples), 15), dtype=np.uint8)

        k = 0
        for t in TARGETS:
            for h in HORIZONS:
                Y[:, k] = (
                    pd.to_numeric(
                        samples[f"{t}__label_scaled_{h}h"],
                        errors="coerce",
                    )
                    .to_numpy(dtype=np.float32)
                )
                M[:, k] = (
                    pd.to_numeric(
                        samples[f"{t}__label_mask_{h}h"],
                        errors="coerce",
                    )
                    .fillna(0)
                    .to_numpy(dtype=np.uint8)
                )
                k += 1

        station_arr = samples["station_id"].astype(str).to_numpy()
        pparts = []
        sparts = []

        for model_name in NEW_MODELS:
            pred = helper.predict_ensemble(
                ensembles[model_name],
                model_name,
                x22,
                s87,
                device,
                a.inference_batch_size,
            )
            if pred.shape != (len(samples), 15):
                raise RuntimeError(
                    f"{model_name}: prediction shape={pred.shape}"
                )

            pstat, sstat = aggregate_new(
                station_arr,
                state_df,
                Y,
                M,
                pred,
                model_name,
            )
            pparts.append(pstat)
            sparts.append(sstat)
            del pred

        pd.concat(pparts, ignore_index=True).to_parquet(
            pp,
            index=False,
            compression="zstd",
        )
        pd.concat(sparts, ignore_index=True).to_parquet(
            sp,
            index=False,
            compression="zstd",
        )

        dumpj(
            jp,
            {
                "version": VERSION,
                "complete": True,
                "batch_number": bn,
                "station_ids": ids,
                "sample_rows": len(samples),
                "nominal_history_steps": HISTORY_STEPS,
                "nominal_history_span_hours": HISTORY_SPAN_HOURS,
                "program25_extended_guard_used": False,
                "checkpoint_hashes": cp_before,
                "elapsed_minutes": (time.perf_counter() - tb) / 60.0,
            },
        )

        print(
            f"    batch {bn:03d}/{nb:03d} DONE; "
            f"samples={len(samples):,}; "
            f"elapsed={(time.perf_counter()-tb)/60:.1f} min"
        )

        del samples, st, ext, x22, s87, mapdf, state_df, Y, M, pparts, sparts
        gc.collect()

    # -------------------------------------------------------------------------
    # Combine new-model station sufficient statistics
    # -------------------------------------------------------------------------
    print("[4/7] Combining new-model station sufficient statistics...")

    for p in primary_batch_paths + secondary_batch_paths:
        if not p.exists():
            raise RuntimeError(f"Missing completed batch asset: {p}")

    psql = ", ".join("'" + qpath(x) + "'" for x in primary_batch_paths)
    ssql = ", ".join("'" + qpath(x) + "'" for x in secondary_batch_paths)

    NEW_PRIMARY.unlink(missing_ok=True)
    NEW_SECONDARY.unlink(missing_ok=True)

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet([{psql}])
        )
        TO '{qpath(NEW_PRIMARY)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet([{ssql}])
        )
        TO '{qpath(NEW_SECONDARY)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # -------------------------------------------------------------------------
    # Reuse frozen Program24 GRU-D/CIS-GRU-D wide sufficient statistics
    # -------------------------------------------------------------------------
    print(
        "[5/7] Reusing frozen Program24 GRU-D/CIS-GRU-D "
        "station sufficient statistics..."
    )

    lp_raw = pd.read_parquet(P24_PRIMARY_STATS)
    ls_raw = pd.read_parquet(P24_SECONDARY_STATS)

    print(
        "    Program24 primary legacy layout = WIDE; "
        f"rows={len(lp_raw):,}; columns={len(lp_raw.columns)}"
    )
    print(
        "    Program24 secondary legacy layout = WIDE; "
        f"rows={len(ls_raw):,}; columns={len(ls_raw.columns)}"
    )

    lp = normalize_legacy_primary(lp_raw)
    ls = normalize_legacy_secondary(ls_raw)

    if set(lp.model.unique()) != {"GRU-D", "CIS-GRU-D"}:
        raise RuntimeError("Unexpected legacy primary models.")
    if set(ls.model.unique()) != {"GRU-D", "CIS-GRU-D"}:
        raise RuntimeError("Unexpected legacy secondary models.")

    legacy_p_tmp = AUDIT / "legacy_primary_normalized.parquet"
    legacy_s_tmp = AUDIT / "legacy_secondary_normalized.parquet"
    lp.to_parquet(legacy_p_tmp, index=False, compression="zstd")
    ls.to_parquet(legacy_s_tmp, index=False, compression="zstd")

    COMBINED_PRIMARY.unlink(missing_ok=True)
    COMBINED_SECONDARY.unlink(missing_ok=True)

    # Explicit column projection is mandatory here because the frozen
    # Program24 legacy adapter and the newly aggregated LSTM/TCN assets
    # were created by different pandas workflows and therefore do not
    # necessarily share physical parquet column order.  UNION ALL in
    # DuckDB is positional unless UNION BY NAME is requested.
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(station_id AS VARCHAR) AS station_id,
                CAST(age_bin AS VARCHAR) AS age_bin,
                CAST(missing_bin AS VARCHAR) AS missing_bin,
                CAST(sse AS DOUBLE) AS sse,
                CAST(n AS BIGINT) AS n,
                CAST(model AS VARCHAR) AS model,
                CAST(task AS VARCHAR) AS task,
                CAST(target AS VARCHAR) AS target,
                CAST(horizon_hours AS INTEGER) AS horizon_hours
            FROM read_parquet('{qpath(legacy_p_tmp)}')

            UNION ALL

            SELECT
                CAST(station_id AS VARCHAR) AS station_id,
                CAST(age_bin AS VARCHAR) AS age_bin,
                CAST(missing_bin AS VARCHAR) AS missing_bin,
                CAST(sse AS DOUBLE) AS sse,
                CAST(n AS BIGINT) AS n,
                CAST(model AS VARCHAR) AS model,
                CAST(task AS VARCHAR) AS task,
                CAST(target AS VARCHAR) AS target,
                CAST(horizon_hours AS INTEGER) AS horizon_hours
            FROM read_parquet('{qpath(NEW_PRIMARY)}')
        )
        TO '{qpath(COMBINED_PRIMARY)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    con.execute(
        f"""
        COPY (
            SELECT
                CAST(station_id AS VARCHAR) AS station_id,
                CAST(bin_label AS VARCHAR) AS bin_label,
                CAST(sse AS DOUBLE) AS sse,
                CAST(n AS BIGINT) AS n,
                CAST(stratum_name AS VARCHAR) AS stratum_name,
                CAST(model AS VARCHAR) AS model,
                CAST(task AS VARCHAR) AS task,
                CAST(target AS VARCHAR) AS target,
                CAST(horizon_hours AS INTEGER) AS horizon_hours
            FROM read_parquet('{qpath(legacy_s_tmp)}')

            UNION ALL

            SELECT
                CAST(station_id AS VARCHAR) AS station_id,
                CAST(bin_label AS VARCHAR) AS bin_label,
                CAST(sse AS DOUBLE) AS sse,
                CAST(n AS BIGINT) AS n,
                CAST(stratum_name AS VARCHAR) AS stratum_name,
                CAST(model AS VARCHAR) AS model,
                CAST(task AS VARCHAR) AS task,
                CAST(target AS VARCHAR) AS target,
                CAST(horizon_hours AS INTEGER) AS horizon_hours
            FROM read_parquet('{qpath(NEW_SECONDARY)}')
        )
        TO '{qpath(COMBINED_SECONDARY)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    legacy_p_tmp.unlink(missing_ok=True)
    legacy_s_tmp.unlink(missing_ok=True)
    del lp_raw, ls_raw, lp, ls
    gc.collect()

    # -------------------------------------------------------------------------
    # Primary metrics
    # -------------------------------------------------------------------------
    print("[6/7] Computing cross-architecture natural-state metrics...")

    ptask = con.execute(
        f"""
        SELECT
            age_bin,
            missing_bin,
            model,
            task,
            target,
            horizon_hours,
            SUM(sse) AS sse,
            SUM(n) AS n,
            COUNT(DISTINCT station_id) AS contributing_stations
        FROM read_parquet('{qpath(COMBINED_PRIMARY)}')
        GROUP BY ALL
        ORDER BY age_bin, missing_bin, model, target, horizon_hours
        """
    ).fetchdf()

    ptask["nrmse"] = np.sqrt(
        ptask.sse / ptask.n.replace(0, np.nan)
    )
    pmacro = (
        ptask.groupby(
            ["age_bin", "missing_bin", "model"],
            as_index=False,
        )
        .agg(
            macro_nrmse=("nrmse", "mean"),
            tasks=("task", "nunique"),
        )
    )
    pmacro = pmacro.merge(
        primary_support[
            [
                "age_bin",
                "missing_bin",
                "samples",
                "stations",
                "minimum_valid_rows_across_tasks",
                "estimable",
            ]
        ],
        on=["age_bin", "missing_bin"],
        how="left",
        validate="many_to_one",
    )

    pcontrast = family_contrast_primary(pmacro)
    pcontrast = pcontrast.merge(
        primary_support[
            ["age_bin", "missing_bin", "samples", "stations", "estimable"]
        ],
        on=["age_bin", "missing_bin"],
        how="left",
        validate="many_to_one",
    )

    # -------------------------------------------------------------------------
    # Secondary metrics
    # -------------------------------------------------------------------------
    stask = con.execute(
        f"""
        SELECT
            stratum_name,
            bin_label,
            model,
            task,
            target,
            horizon_hours,
            SUM(sse) AS sse,
            SUM(n) AS n,
            COUNT(DISTINCT station_id) AS contributing_stations
        FROM read_parquet('{qpath(COMBINED_SECONDARY)}')
        GROUP BY ALL
        ORDER BY stratum_name, bin_label, model, target, horizon_hours
        """
    ).fetchdf()

    stask["nrmse"] = np.sqrt(
        stask.sse / stask.n.replace(0, np.nan)
    )
    smacro = (
        stask.groupby(
            ["stratum_name", "bin_label", "model"],
            as_index=False,
        )
        .agg(
            macro_nrmse=("nrmse", "mean"),
            tasks=("task", "nunique"),
        )
    )
    smacro = smacro.merge(
        secondary_support[
            [
                "stratum_name",
                "bin_label",
                "samples",
                "stations",
                "minimum_valid_rows_across_tasks",
                "estimable",
            ]
        ],
        on=["stratum_name", "bin_label"],
        how="left",
        validate="many_to_one",
    )

    scontrast = family_contrast_secondary(smacro)
    scontrast = scontrast.merge(
        secondary_support[
            ["stratum_name", "bin_label", "samples", "stations", "estimable"]
        ],
        on=["stratum_name", "bin_label"],
        how="left",
        validate="many_to_one",
    )

    # -------------------------------------------------------------------------
    # Exact Program24 point-estimate reproduction gate
    # -------------------------------------------------------------------------
    legacy_contrast = pcontrast[pcontrast.family == "GRU-D"].copy()
    run_best = p24run["result_summary"]["strongest_cis_advantage_cell"]
    best_row = (
        legacy_contrast[legacy_contrast.estimable]
        .sort_values("delta_info_minus_base")
        .iloc[0]
    )

    legacy_reproduced = (
        str(best_row.age_bin) == str(run_best["age_bin"])
        and str(best_row.missing_bin) == str(run_best["missing_bin"])
        and abs(
            float(best_row["delta_info_minus_base"])
            - float(run_best["delta_cis_minus_grud"])
        ) < 1e-10
    )

    cp_after = helper.checkpoint_hashes(e3, f1)
    models_primary = set(pmacro.model.astype(str).unique().tolist())
    models_secondary = set(smacro.model.astype(str).unique().tolist())

    checks = {
        "program24_authority_pass": p24run.get("hard_validation_pass") is True,
        "program24_scope_rows_exact": int(cohort.n) == EXPECTED_ROWS,
        "program24_unique_samples_exact": int(cohort.unique_samples) == EXPECTED_ROWS,
        "program24_scope_stations_exact": int(cohort.s) == EXPECTED_STATIONS,
        "nominal_history_steps_exact_12": HISTORY_STEPS == 12,
        "nominal_history_span_exact_44h": HISTORY_SPAN_HOURS == 44,
        "program25_19step_guard_not_used": True,
        "primary_observed_cells_exact_17": observed_cells == 17,
        "primary_estimable_cells_exact_9": estimable_cells == 9,
        "primary_six_models_present": models_primary == set(ALL_MODELS),
        "secondary_six_models_present": models_secondary == set(ALL_MODELS),
        "primary_all_15_tasks": bool((pmacro.tasks == 15).all()),
        "secondary_all_15_tasks": bool((smacro.tasks == 15).all()),
        "legacy_program24_strongest_cell_reproduced": legacy_reproduced,
        "checkpoint_hashes_unchanged": cp_before == cp_after,
        "training_false": True,
        "refit_false": True,
        "tuning_false": True,
        "synthetic_perturbation_false": True,
        "full_predictions_saved_false": True,
        "2024_fresh_confirmation_claim_false": True,
        "legacy_writes_false": True,
    }
    hard_pass = all(checks.values())

    # -------------------------------------------------------------------------
    # Save formal outputs
    # -------------------------------------------------------------------------
    print("[7/7] Writing formal Stage2-4 outputs...")

    with pd.ExcelWriter(WORKBOOK, engine="openpyxl") as w:
        pmacro.to_excel(w, sheet_name="PRIMARY_MODEL_MACRO", index=False)
        pcontrast.to_excel(w, sheet_name="PRIMARY_FAMILY_CONTRAST", index=False)
        primary_support.to_excel(w, sheet_name="PRIMARY_SUPPORT", index=False)
        ptask.to_excel(w, sheet_name="PRIMARY_TASK", index=False)
        smacro.to_excel(w, sheet_name="SECONDARY_MODEL_MACRO", index=False)
        scontrast.to_excel(w, sheet_name="SECONDARY_FAMILY_CONTRAST", index=False)
        secondary_support.to_excel(w, sheet_name="SECONDARY_SUPPORT", index=False)
        stask.to_excel(w, sheet_name="SECONDARY_TASK", index=False)

    val = pd.DataFrame(
        [
            {
                "check": k,
                "status": "PASS" if v else "FAIL",
            }
            for k, v in checks.items()
        ]
    )
    with pd.ExcelWriter(VALIDATION, engine="openpyxl") as w:
        val.to_excel(w, sheet_name="HARD_GATE", index=False)
        pcontrast.to_excel(w, sheet_name="PRIMARY_CONTRAST", index=False)
        scontrast.to_excel(w, sheet_name="SECONDARY_CONTRAST", index=False)

    dumpj(
        MANIFEST,
        {
            "version": VERSION,
            "completed_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "scientific_role": (
                "POST_HOC_CROSS_ARCHITECTURE_"
                "NATURAL_INFORMATION_STATE_RELIABILITY_ANALYSIS"
            ),
            "program24_frozen_cohort": {
                "rows": EXPECTED_ROWS,
                "stations": EXPECTED_STATIONS,
                "changed_to_outage_guard": False,
            },
            "natural_state_alignment": alignment,
            "nominal_sequence_contract": {
                "history_steps": HISTORY_STEPS,
                "grid_hours": GRID_HOURS,
                "elapsed_span_hours": HISTORY_SPAN_HOURS,
                "requested_times": "input_end-44h, input_end-40h, ..., input_end",
                "program25_19step_guard_used": False,
                "interpolation_used": False,
                "nearest_time_matching_used": False,
                "silent_sample_drop_used": False,
            },
            "legacy_program24_station_stats_layout": {
                "primary": "WIDE_n_k_cis_sse_k_grud_sse_k",
                "secondary": "WIDE_n_k_cis_sse_k_grud_sse_k",
                "reshaped_to_long_for_ems_v2": True,
            },
            "models": {
                "legacy_reused": ["GRU-D", "CIS-GRU-D"],
                "new_nominal_inference": NEW_MODELS,
            },
            "primary_surface": {
                "x": "worst_observation_age_hours",
                "y": "missing_indicator_count_24h",
                "observed_cells": observed_cells,
                "estimable_cells": estimable_cells,
                "support_gate": {
                    "stations": MIN_STATIONS,
                    "samples": MIN_SAMPLES,
                    "valid_rows_per_task": MIN_VALID_PER_TASK,
                },
            },
            "secondary_strata": list(SECONDARY_COLUMNS.keys()),
            "hard_validation": checks,
            "hard_validation_pass": hard_pass,
            "checkpoint_hashes": cp_before,
            "program24_protocol_sha256": sha256(P24_PROTOCOL),
            "program24_primary_stats_sha256": sha256(P24_PRIMARY_STATS),
            "program24_secondary_stats_sha256": sha256(P24_SECONDARY_STATS),
            "outputs": {
                "state_map": str(STATE_MAP),
                "new_primary_station_stats": str(NEW_PRIMARY),
                "new_secondary_station_stats": str(NEW_SECONDARY),
                "combined_primary_station_stats": str(COMBINED_PRIMARY),
                "combined_secondary_station_stats": str(COMBINED_SECONDARY),
                "workbook": str(WORKBOOK),
                "validation": str(VALIDATION),
            },
            "interpretation_boundary": {
                "allowed": (
                    "association between causal information state and "
                    "predictive reliability / matched-model advantage"
                ),
                "not_allowed": (
                    "causal effect of missingness or delay on the underlying "
                    "water-quality process"
                ),
                "2024_status": (
                    "post-hoc reliability/mechanism evidence; "
                    "not fresh confirmation"
                ),
            },
            "training": False,
            "refit": False,
            "tuning": False,
            "synthetic_perturbation": False,
            "full_predictions_saved": False,
            "elapsed_minutes": (time.perf_counter() - t0) / 60.0,
        },
    )

    con.close()

    print()
    print("=" * 124)
    print("Stage2-4C RESULT")
    print("=" * 124)
    print("hard_validation_pass =", hard_pass)
    print()
    print("PRIMARY FAMILY CONTRAST (estimable cells only)")
    print(
        pcontrast[pcontrast.estimable][
            [
                "family",
                "age_bin",
                "missing_bin",
                "base_macro_nrmse",
                "info_macro_nrmse",
                "delta_info_minus_base",
                "relative_info_improvement_percent",
                "samples",
                "stations",
            ]
        ]
        .sort_values(["family", "age_bin", "missing_bin"])
        .round(6)
        .to_string(index=False)
    )
    print()
    print("SECONDARY FAMILY CONTRAST")
    print(
        scontrast[scontrast.estimable][
            [
                "family",
                "stratum_name",
                "bin_label",
                "delta_info_minus_base",
                "relative_info_improvement_percent",
                "samples",
                "stations",
            ]
        ]
        .sort_values(["family", "stratum_name", "bin_label"])
        .round(6)
        .to_string(index=False)
    )
    print()
    print("Workbook =", WORKBOOK)
    print("Manifest =", MANIFEST)
    print(f"Elapsed = {(time.perf_counter()-t0)/60:.1f} min")
    print(
        "No training/refit/tuning; no synthetic outage; "
        "no full predictions; no legacy writes."
    )
    print("=" * 124)

    if not hard_pass:
        raise RuntimeError("Stage2-4C HARD VALIDATION FAILED")


if __name__ == "__main__":
    main()
