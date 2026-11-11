from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = _ems_work_root() / '.'
SNAPSHOT_DIR = _ems_work_root() / 'data/processed/snapshots'
OBSERVATION_DIR = _ems_work_root() / 'data/processed/observations'
OUTPUT_TABLE_DIR = _ems_work_root() / 'data/outputs/tables'
OUTPUT_FIGURE_DIR = _ems_work_root() / 'data/outputs/figures'
OUTPUT_LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program06_duckdb'

PROGRAM_VERSION = "program06_v2.1_2026-08-07"

YEARS = [2021, 2022, 2023, 2024, 2025]
YEAR_FILE = {
    2021: "snapshot_long_2021_partial.parquet",
    2022: "snapshot_long_2022.parquet",
    2023: "snapshot_long_2023.parquet",
    2024: "snapshot_long_2024.parquet",
    2025: "snapshot_long_2025_partial.parquet",
}

ALL_INDICATORS = [
    "water_temperature",
    "ph",
    "dissolved_oxygen",
    "conductivity",
    "turbidity",
    "permanganate_index",
    "ammonia_nitrogen",
    "total_phosphorus",
    "total_nitrogen",
    "chlorophyll_a",
    "algae_density",
]
CORE_INDICATORS = ALL_INDICATORS[:9]


def ensure_dirs() -> None:
    for p in [
        OBSERVATION_DIR,
        OUTPUT_TABLE_DIR,
        OUTPUT_FIGURE_DIR,
        OUTPUT_LOG_DIR,
        AUDIT_DIR,
        TEMP_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def snapshot_paths(years: list[int]) -> list[Path]:
    paths = []
    for year in years:
        p = SNAPSHOT_DIR / YEAR_FILE[year]
        if not p.exists():
            raise FileNotFoundError(f"缺少程序05输出：{p}")
        paths.append(p)
    return paths


def parquet_list_sql(paths: list[Path]) -> str:
    return "[" + ", ".join(f"'{qpath(p)}'" for p in paths) + "]"


def open_duckdb(db_path: Path, threads: int, memory_limit: str, temp_dir: Path):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "程序06 v2.0需要DuckDB。请先运行：\n"
            "python -m pip install duckdb"
        ) from exc

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{qpath(temp_dir)}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def table_exists(con: Any, table_name: str) -> bool:
    return bool(
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [table_name],
        ).fetchone()[0]
    )


def append_query(con: Any, table_name: str, query: str) -> None:
    if table_exists(con, table_name):
        con.execute(f"INSERT INTO {table_name} {query}")
    else:
        con.execute(f"CREATE TABLE {table_name} AS {query}")


def build_snapshot_frequency(con: Any, years: list[int]) -> pd.DataFrame:
    rows = []
    for year in years:
        df = con.execute(
            f"""
            WITH s AS (
                SELECT DISTINCT snapshot_time
                FROM snapshots
                WHERE source_year = {year} AND snapshot_time IS NOT NULL
            ), d AS (
                SELECT
                    snapshot_time,
                    epoch(snapshot_time - lag(snapshot_time) OVER (ORDER BY snapshot_time)) / 3600.0
                        AS interval_hours
                FROM s
            )
            SELECT
                {year}::INTEGER AS source_year,
                COUNT(*) AS distinct_snapshot_times,
                MIN(snapshot_time) AS snapshot_time_min,
                MAX(snapshot_time) AS snapshot_time_max,
                MEDIAN(interval_hours) AS median_snapshot_interval_hours,
                AVG(interval_hours) AS mean_snapshot_interval_hours,
                quantile_cont(interval_hours, 0.90) AS p90_snapshot_interval_hours
            FROM d
            """
        ).df()
        rows.append(df)
        print(f"    [{year}] 快照时刻={int(df.loc[0, 'distinct_snapshot_times']):,}")
    return pd.concat(rows, ignore_index=True)


def export_unkeyed_rows(con: Any, output_path: Path) -> int:
    count = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM snapshots
            WHERE station_id IS NULL OR event_time IS NULL
            """
        ).fetchone()[0]
    )

    con.execute(
        f"""
        COPY (
            SELECT
                source_dataset,
                source_year,
                source_file,
                raw_row_number,
                station_id,
                section_name,
                snapshot_time,
                event_time,
                event_time_raw,
                event_time_parse_status,
                row_quality_flag,
                CASE
                    WHEN station_id IS NULL AND event_time IS NULL
                        THEN 'station_id_missing|event_time_missing'
                    WHEN station_id IS NULL
                        THEN 'station_id_missing'
                    WHEN event_time IS NULL
                        THEN 'event_time_missing'
                    ELSE 'unknown'
                END AS reason
            FROM snapshots
            WHERE station_id IS NULL OR event_time IS NULL
        ) TO '{qpath(output_path)}'
        (FORMAT CSV, HEADER TRUE)
        """
    )
    return count


def build_indicator(
    con: Any,
    indicator: str,
    index_no: int,
    total_indicators: int,
    n_buckets: int,
) -> dict[str, int]:
    """
    v2.1 内存安全版：
    先一次性建立当前指标 keyed 基础表，再按 station_id 哈希分桶，
    每个桶内用 DuckDB 向量化SQL完成：
      snapshot压缩 -> repeat/revision/conflict -> unique observation。

    因为同一个 station_id 永远落入同一个 bucket，
    所以 station_id + indicator 的 event_time 序列不会被拆散。
    """
    raw_col = f"{indicator}_raw"
    qf_col = f"{indicator}_quality_flag"

    print()
    print(f"[{index_no}/{total_indicators}] 指标：{indicator}")
    print("    1/5 建立观测键与payload……")

    con.execute("DROP TABLE IF EXISTS current_base")
    con.execute(
        f"""
        CREATE TEMP TABLE current_base AS
        SELECT
            source_dataset,
            source_year,
            coverage_status,
            source_file,
            raw_row_number,
            station_id,
            station_key_exact,
            province,
            basin,
            section_name,
            snapshot_time,
            event_time,
            '{indicator}'::VARCHAR AS indicator,
            CAST({raw_col} AS VARCHAR) AS value_raw,
            CAST({indicator} AS DOUBLE) AS value,
            CAST({qf_col} AS VARCHAR) AS quality_flag,
            CASE
                WHEN {indicator} IS NOT NULL THEN
                    'NUM|' || printf('%.15g', CAST({indicator} AS DOUBLE)) || '|'
                    || COALESCE(CAST({qf_col} AS VARCHAR), '<NA>')
                ELSE
                    'RAW|' || COALESCE(NULLIF(trim(CAST({raw_col} AS VARCHAR)), ''), '<NA>') || '|'
                    || COALESCE(CAST({qf_col} AS VARCHAR), '<NA>')
            END AS payload_token,
            'OBS_' || sha1(
                COALESCE(CAST(source_dataset AS VARCHAR), '') || '|'
                || COALESCE(CAST(station_id AS VARCHAR), '') || '|'
                || '{indicator}' || '|'
                || strftime(event_time, '%Y-%m-%dT%H:%M:%S')
            ) AS observation_key,
            CAST(hash(CAST(station_id AS VARCHAR)) % {int(32)} AS INTEGER) AS _placeholder_bucket
        FROM snapshots
        WHERE station_id IS NOT NULL AND event_time IS NOT NULL
        """
    )

    # Replace placeholder expression safely at SQL table level, so n_buckets is runtime configurable.
    # Rebuild only the bucket column; the big current_base creation itself already completed once.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW current_base_v AS
        SELECT
            *,
            CAST(
                hash(CAST(station_id AS VARCHAR))
                % {int(n_buckets)}
                AS INTEGER
            ) AS bucket_id
        FROM current_base
        """
    )

    keyed_rows = int(
        con.execute(
            "SELECT COUNT(*) FROM current_base_v"
        ).fetchone()[0]
    )
    print(f"        keyed记录={keyed_rows:,}")
    print(
        f"    2/5 按station_id分{n_buckets}桶，"
        "逐桶压缩重复展示/冲突……"
    )

    total_snapshot_rows = 0
    total_conflicts = 0
    total_revisions = 0
    total_unique = 0

    for bucket_id in range(n_buckets):
        con.execute("DROP TABLE IF EXISTS current_bucket")
        con.execute(
            f"""
            CREATE TEMP TABLE current_bucket AS
            SELECT *
            FROM current_base_v
            WHERE bucket_id = {int(bucket_id)}
            """
        )

        bucket_rows = int(
            con.execute(
                "SELECT COUNT(*) FROM current_bucket"
            ).fetchone()[0]
        )

        if bucket_rows == 0:
            continue

        # -----------------------------------------------------
        # 同一 observation_key + snapshot_time 压缩
        # -----------------------------------------------------
        con.execute(
            "DROP TABLE IF EXISTS current_snapshot_states"
        )
        con.execute(
            """
            CREATE TEMP TABLE current_snapshot_states AS
            SELECT
                observation_key,
                any_value(source_dataset) AS source_dataset,
                any_value(station_id) AS station_id,
                any_value(station_key_exact) AS station_key_exact,
                any_value(province) AS province,
                any_value(basin) AS basin,
                any_value(section_name) AS section_name,
                any_value(indicator) AS indicator,
                any_value(event_time) AS event_time,
                snapshot_time,
                first(source_year ORDER BY source_year, source_file, raw_row_number)
                    AS source_year,
                first(source_file ORDER BY source_year, source_file, raw_row_number)
                    AS source_file,
                first(raw_row_number ORDER BY source_year, source_file, raw_row_number)
                    AS raw_row_number,
                CASE WHEN COUNT(DISTINCT payload_token) = 1
                    THEN first(value_raw ORDER BY source_year, source_file, raw_row_number)
                    ELSE NULL END AS value_raw,
                CASE WHEN COUNT(DISTINCT payload_token) = 1
                    THEN first(value ORDER BY source_year, source_file, raw_row_number)
                    ELSE NULL END AS value,
                CASE WHEN COUNT(DISTINCT payload_token) = 1
                    THEN first(quality_flag ORDER BY source_year, source_file, raw_row_number)
                    ELSE 'same_snapshot_conflict' END AS quality_flag,
                CASE WHEN COUNT(DISTINCT payload_token) = 1
                    THEN first(payload_token ORDER BY source_year, source_file, raw_row_number)
                    ELSE NULL END AS payload_token,
                COUNT(DISTINCT payload_token) AS candidate_count,
                COUNT(*) AS row_count_in_snapshot,
                COUNT(*) - COUNT(DISTINCT payload_token)
                    AS same_snapshot_duplicate_row_count,
                COUNT(DISTINCT payload_token) > 1 AS is_conflict
            FROM current_bucket
            GROUP BY observation_key, snapshot_time
            """
        )

        snapshot_rows = int(
            con.execute(
                "SELECT COUNT(*) FROM current_snapshot_states"
            ).fetchone()[0]
        )
        conflict_count = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM current_snapshot_states
                WHERE is_conflict
                """
            ).fetchone()[0]
        )

        total_snapshot_rows += snapshot_rows
        total_conflicts += conflict_count

        if conflict_count:
            conflict_query = """
                SELECT
                    b.observation_key,
                    any_value(b.source_dataset) AS source_dataset,
                    any_value(b.station_id) AS station_id,
                    any_value(b.indicator) AS indicator,
                    any_value(b.event_time) AS event_time,
                    b.snapshot_time,
                    COUNT(DISTINCT b.payload_token) AS candidate_count,
                    string_agg(
                        DISTINCT b.payload_token,
                        ' || '
                        ORDER BY b.payload_token
                    ) AS candidate_payloads,
                    max(b.source_year) AS source_year,
                    string_agg(
                        DISTINCT CAST(b.source_file AS VARCHAR),
                        ' | '
                        ORDER BY CAST(b.source_file AS VARCHAR)
                    ) AS source_files,
                    string_agg(
                        CAST(b.raw_row_number AS VARCHAR),
                        ' | '
                        ORDER BY b.raw_row_number
                    ) AS raw_row_numbers,
                    'same_snapshot_same_event_time_conflicting_payload'::VARCHAR
                        AS conflict_type
                FROM current_bucket b
                GROUP BY b.observation_key, b.snapshot_time
                HAVING COUNT(DISTINCT b.payload_token) > 1
            """
            append_query(
                con,
                "conflict_all",
                conflict_query,
            )

        # -----------------------------------------------------
        # 跨快照重复 / revision
        # -----------------------------------------------------
        con.execute(
            "DROP TABLE IF EXISTS current_clear_states"
        )
        con.execute(
            """
            CREATE TEMP TABLE current_clear_states AS
            SELECT
                *,
                lag(payload_token) OVER (
                    PARTITION BY observation_key
                    ORDER BY snapshot_time
                ) AS previous_payload_token,
                lag(value_raw) OVER (
                    PARTITION BY observation_key
                    ORDER BY snapshot_time
                ) AS previous_value_raw,
                lag(value) OVER (
                    PARTITION BY observation_key
                    ORDER BY snapshot_time
                ) AS previous_value,
                lag(quality_flag) OVER (
                    PARTITION BY observation_key
                    ORDER BY snapshot_time
                ) AS previous_quality_flag
            FROM current_snapshot_states
            WHERE NOT is_conflict
            """
        )

        revision_count = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM current_clear_states
                WHERE previous_payload_token IS NOT NULL
                  AND payload_token IS DISTINCT FROM previous_payload_token
                """
            ).fetchone()[0]
        )
        total_revisions += revision_count

        if revision_count:
            revision_query = """
                SELECT
                    observation_key,
                    source_dataset,
                    station_id,
                    indicator,
                    event_time,
                    row_number() OVER (
                        PARTITION BY observation_key
                        ORDER BY snapshot_time
                    ) AS revision_id,
                    snapshot_time AS revision_time,
                    previous_value_raw AS old_value_raw,
                    previous_value AS old_value,
                    previous_quality_flag AS old_quality_flag,
                    value_raw AS new_value_raw,
                    value AS new_value,
                    quality_flag AS new_quality_flag,
                    source_year,
                    source_file,
                    raw_row_number,
                    'later_snapshot_payload_revision'::VARCHAR
                        AS revision_type
                FROM current_clear_states
                WHERE previous_payload_token IS NOT NULL
                  AND payload_token IS DISTINCT FROM previous_payload_token
            """
            append_query(
                con,
                "revision_all",
                revision_query,
            )

        # -----------------------------------------------------
        # observation级聚合
        # -----------------------------------------------------
        con.execute(
            "DROP TABLE IF EXISTS current_obs_agg"
        )
        con.execute(
            """
            CREATE TEMP TABLE current_obs_agg AS
            WITH state_agg AS (
                SELECT
                    observation_key,
                    any_value(source_dataset) AS source_dataset,
                    any_value(station_id) AS station_id,
                    any_value(station_key_exact) AS station_key_exact,
                    any_value(province) AS province,
                    any_value(basin) AS basin,
                    any_value(section_name) AS section_name,
                    any_value(indicator) AS indicator,
                    any_value(event_time) AS event_time,
                    min(snapshot_time) AS first_seen_time,
                    max(snapshot_time) AS last_seen_time,
                    count(*) AS snapshot_count,
                    sum(CASE WHEN is_conflict THEN 1 ELSE 0 END)
                        AS conflict_snapshot_count,
                    sum(same_snapshot_duplicate_row_count)
                        AS same_snapshot_duplicate_row_count,
                    first(source_year ORDER BY snapshot_time)
                        AS first_source_year,
                    last(source_year ORDER BY snapshot_time)
                        AS last_source_year,
                    first(source_file ORDER BY snapshot_time)
                        AS first_source_file,
                    last(source_file ORDER BY snapshot_time)
                        AS last_source_file,
                    first(raw_row_number ORDER BY snapshot_time)
                        AS first_raw_row_number,
                    last(raw_row_number ORDER BY snapshot_time)
                        AS last_raw_row_number,
                    last(is_conflict ORDER BY snapshot_time)
                        AS latest_snapshot_is_conflict
                FROM current_snapshot_states
                GROUP BY observation_key
            ),
            clear_agg AS (
                SELECT
                    observation_key,
                    first(value_raw ORDER BY snapshot_time)
                        AS first_value_raw,
                    first(value ORDER BY snapshot_time)
                        AS first_value,
                    first(quality_flag ORDER BY snapshot_time)
                        AS first_quality_flag,
                    last(value_raw ORDER BY snapshot_time)
                        AS latest_clear_value_raw,
                    last(value ORDER BY snapshot_time)
                        AS latest_clear_value,
                    last(quality_flag ORDER BY snapshot_time)
                        AS latest_clear_quality_flag,
                    sum(
                        CASE
                            WHEN previous_payload_token IS NOT NULL
                             AND payload_token IS NOT DISTINCT FROM
                                 previous_payload_token
                            THEN 1 ELSE 0
                        END
                    ) AS repeat_snapshot_count,
                    sum(
                        CASE
                            WHEN previous_payload_token IS NOT NULL
                             AND payload_token IS DISTINCT FROM
                                 previous_payload_token
                            THEN 1 ELSE 0
                        END
                    ) AS revision_count,
                    count(*) AS clear_snapshot_count
                FROM current_clear_states
                GROUP BY observation_key
            )
            SELECT
                s.*,
                c.first_value_raw,
                c.first_value,
                c.first_quality_flag,
                c.latest_clear_value_raw,
                c.latest_clear_value,
                c.latest_clear_quality_flag,
                coalesce(c.repeat_snapshot_count, 0)
                    AS repeat_snapshot_count,
                coalesce(c.revision_count, 0)
                    AS revision_count,
                coalesce(c.clear_snapshot_count, 0)
                    AS clear_snapshot_count
            FROM state_agg s
            LEFT JOIN clear_agg c USING (observation_key)
            """
        )

        unique_query = """
            WITH prepared AS (
                SELECT
                    observation_key,
                    source_dataset,
                    station_id,
                    station_key_exact,
                    province,
                    basin,
                    section_name,
                    indicator,
                    event_time,
                    first_seen_time,
                    last_seen_time,
                    epoch(last_seen_time - first_seen_time) / 3600.0
                        AS display_duration_hours,
                    snapshot_count,
                    repeat_snapshot_count,
                    revision_count,
                    conflict_snapshot_count,
                    same_snapshot_duplicate_row_count,
                    first_source_year,
                    last_source_year,
                    first_source_file,
                    last_source_file,
                    first_raw_row_number,
                    last_raw_row_number,
                    first_value_raw,
                    first_value,
                    first_quality_flag,
                    CASE
                        WHEN latest_snapshot_is_conflict THEN NULL
                        ELSE latest_clear_value_raw
                    END AS final_value_raw,
                    CASE
                        WHEN latest_snapshot_is_conflict THEN NULL
                        ELSE latest_clear_value
                    END AS final_value,
                    CASE
                        WHEN latest_snapshot_is_conflict
                            THEN 'same_snapshot_conflict'
                        ELSE latest_clear_quality_flag
                    END AS final_quality_flag,
                    CASE
                        WHEN latest_snapshot_is_conflict
                            THEN 'ambiguous_latest_snapshot_conflict'
                        WHEN clear_snapshot_count = 0
                            THEN 'no_unambiguous_payload'
                        ELSE 'unambiguous_latest'
                    END AS final_state_status,
                    epoch(first_seen_time - event_time) / 60.0
                        AS observation_delay_first_seen_minutes,
                    epoch(last_seen_time - event_time) / 60.0
                        AS observation_delay_last_seen_minutes
                FROM current_obs_agg
            ),
            seq AS (
                SELECT
                    *,
                    row_number() OVER (
                        PARTITION BY
                            source_dataset,
                            station_id,
                            indicator
                        ORDER BY event_time
                    ) AS sequence_no,
                    lag(event_time) OVER (
                        PARTITION BY
                            source_dataset,
                            station_id,
                            indicator
                        ORDER BY event_time
                    ) AS previous_event_time
                FROM prepared
            )
            SELECT
                observation_key,
                source_dataset,
                station_id,
                station_key_exact,
                province,
                basin,
                section_name,
                indicator,
                event_time,
                sequence_no,
                previous_event_time,
                epoch(event_time - previous_event_time) / 3600.0
                    AS observation_interval_hours,
                first_seen_time,
                last_seen_time,
                display_duration_hours,
                snapshot_count,
                repeat_snapshot_count,
                revision_count,
                conflict_snapshot_count,
                same_snapshot_duplicate_row_count,
                first_source_year,
                last_source_year,
                first_source_file,
                last_source_file,
                first_raw_row_number,
                last_raw_row_number,
                first_value_raw,
                first_value,
                first_quality_flag,
                final_value_raw,
                final_value,
                final_quality_flag,
                final_state_status,
                observation_delay_first_seen_minutes,
                observation_delay_last_seen_minutes,
                (
                    final_state_status = 'unambiguous_latest'
                    AND final_quality_flag IN ('valid', 'suspect_extreme')
                    AND final_value IS NOT NULL
                ) AS usable_for_downstream
            FROM seq
        """

        append_query(
            con,
            "unique_all",
            unique_query,
        )

        unique_count = int(
            con.execute(
                "SELECT COUNT(*) FROM current_obs_agg"
            ).fetchone()[0]
        )
        total_unique += unique_count

        # 立即释放本桶工作表
        con.execute("DROP TABLE IF EXISTS current_bucket")
        con.execute("DROP TABLE IF EXISTS current_snapshot_states")
        con.execute("DROP TABLE IF EXISTS current_clear_states")
        con.execute("DROP TABLE IF EXISTS current_obs_agg")

        if (
            (bucket_id + 1) % 4 == 0
            or bucket_id == n_buckets - 1
        ):
            print(
                f"        bucket {bucket_id + 1}/{n_buckets}；"
                f"累计唯一观测={total_unique:,}；"
                f"revision={total_revisions:,}；"
                f"conflict={total_conflicts:,}"
            )

    print("    3/5 跨快照重复与revision：已在分桶过程中完成")
    print("    4/5 唯一观测聚合：已在分桶过程中完成")
    print("    5/5 清理当前指标基础表……")

    con.execute("DROP VIEW IF EXISTS current_base_v")
    con.execute("DROP TABLE IF EXISTS current_base")
    con.execute("CHECKPOINT")

    return {
        "indicator": indicator,
        "keyed_rows": keyed_rows,
        "snapshot_state_rows": total_snapshot_rows,
        "unique_observations": total_unique,
        "revision_rows": total_revisions,
        "conflict_rows": total_conflicts,
    }

def export_final_tables(
    con: Any,
    unique_path: Path,
    revision_path: Path,
    conflict_path: Path,
) -> tuple[int, int, int]:
    con.execute(
        f"""
        COPY (
            SELECT * FROM unique_all
            ORDER BY indicator, station_id, event_time
        ) TO '{qpath(unique_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    unique_rows = int(con.execute("SELECT COUNT(*) FROM unique_all").fetchone()[0])

    if table_exists(con, "revision_all"):
        con.execute(
            f"""
            COPY (
                SELECT * FROM revision_all
                ORDER BY indicator, station_id, event_time, revision_time
            ) TO '{qpath(revision_path)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        revision_rows = int(con.execute("SELECT COUNT(*) FROM revision_all").fetchone()[0])
    else:
        con.execute(
            f"""
            COPY (
                SELECT * FROM (
                    SELECT
                        NULL::VARCHAR AS observation_key,
                        NULL::VARCHAR AS source_dataset,
                        NULL::VARCHAR AS station_id,
                        NULL::VARCHAR AS indicator,
                        NULL::TIMESTAMP AS event_time,
                        NULL::BIGINT AS revision_id,
                        NULL::TIMESTAMP AS revision_time,
                        NULL::VARCHAR AS old_value_raw,
                        NULL::DOUBLE AS old_value,
                        NULL::VARCHAR AS old_quality_flag,
                        NULL::VARCHAR AS new_value_raw,
                        NULL::DOUBLE AS new_value,
                        NULL::VARCHAR AS new_quality_flag,
                        NULL::INTEGER AS source_year,
                        NULL::VARCHAR AS source_file,
                        NULL::BIGINT AS raw_row_number,
                        NULL::VARCHAR AS revision_type
                ) z WHERE 1=0
            ) TO '{qpath(revision_path)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        revision_rows = 0

    if table_exists(con, "conflict_all"):
        con.execute(
            f"""
            COPY (
                SELECT * FROM conflict_all
                ORDER BY indicator, station_id, event_time, snapshot_time
            ) TO '{qpath(conflict_path)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        conflict_rows = int(con.execute("SELECT COUNT(*) FROM conflict_all").fetchone()[0])
    else:
        con.execute(
            f"""
            COPY (
                SELECT * FROM (
                    SELECT
                        NULL::VARCHAR AS observation_key,
                        NULL::VARCHAR AS source_dataset,
                        NULL::VARCHAR AS station_id,
                        NULL::VARCHAR AS indicator,
                        NULL::TIMESTAMP AS event_time,
                        NULL::TIMESTAMP AS snapshot_time,
                        NULL::BIGINT AS candidate_count,
                        NULL::VARCHAR AS candidate_payloads,
                        NULL::INTEGER AS source_year,
                        NULL::VARCHAR AS source_files,
                        NULL::VARCHAR AS raw_row_numbers,
                        NULL::VARCHAR AS conflict_type
                ) z WHERE 1=0
            ) TO '{qpath(conflict_path)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        conflict_rows = 0

    return unique_rows, revision_rows, conflict_rows


def validate(con: Any) -> pd.DataFrame:
    df = con.execute(
        """
        SELECT
            count(*) AS total_rows,
            count(DISTINCT observation_key) AS distinct_observation_keys,
            sum(CASE WHEN first_seen_time > last_seen_time THEN 1 ELSE 0 END)
                AS invalid_seen_order_rows,
            sum(CASE WHEN previous_event_time IS NOT NULL
                          AND event_time < previous_event_time
                     THEN 1 ELSE 0 END)
                AS invalid_sequence_rows,
            sum(CASE WHEN final_state_status = 'ambiguous_latest_snapshot_conflict'
                     THEN 1 ELSE 0 END)
                AS ambiguous_latest_rows,
            sum(CASE WHEN usable_for_downstream THEN 1 ELSE 0 END)
                AS usable_rows
        FROM unique_all
        """
    ).df()
    df["observation_key_unique"] = df["total_rows"] == df["distinct_observation_keys"]
    df["first_seen_not_after_last_seen"] = df["invalid_seen_order_rows"] == 0
    df["event_sequence_monotonic"] = df["invalid_sequence_rows"] == 0
    return df


def build_summary(
    con: Any,
    snapshot_frequency: pd.DataFrame,
    scan_stats: list[dict[str, Any]],
    validation: pd.DataFrame,
    output_path: Path,
) -> None:
    by_indicator = con.execute(
        """
        SELECT
            indicator,
            count(*) AS unique_observations,
            sum(CASE WHEN snapshot_count > 1 THEN 1 ELSE 0 END) AS observations_repeated,
            sum(CASE WHEN revision_count > 0 THEN 1 ELSE 0 END) AS observations_with_revision,
            sum(CASE WHEN conflict_snapshot_count > 0 THEN 1 ELSE 0 END) AS observations_with_conflict,
            sum(snapshot_count) AS total_snapshot_exposures,
            sum(repeat_snapshot_count) AS total_repeat_snapshot_count,
            sum(revision_count) AS total_revision_count,
            sum(CASE WHEN usable_for_downstream THEN 1 ELSE 0 END) AS usable_for_downstream,
            median(CASE WHEN snapshot_count > 1 THEN display_duration_hours END)
                AS median_repeated_display_duration_hours,
            quantile_cont(CASE WHEN snapshot_count > 1 THEN display_duration_hours END, 0.90)
                AS p90_repeated_display_duration_hours,
            median(observation_interval_hours) AS median_true_observation_interval_hours,
            quantile_cont(observation_interval_hours, 0.90) AS p90_true_observation_interval_hours
        FROM unique_all
        GROUP BY indicator
        ORDER BY indicator
        """
    ).df()
    if not by_indicator.empty:
        by_indicator["repeat_observation_rate"] = (
            by_indicator["observations_repeated"] / by_indicator["unique_observations"]
        )
        by_indicator["revision_observation_rate"] = (
            by_indicator["observations_with_revision"] / by_indicator["unique_observations"]
        )
        by_indicator["conflict_observation_rate"] = (
            by_indicator["observations_with_conflict"] / by_indicator["unique_observations"]
        )

    by_year = con.execute(
        """
        SELECT
            indicator,
            first_source_year,
            count(*) AS unique_observations,
            sum(CASE WHEN snapshot_count > 1 THEN 1 ELSE 0 END) AS observations_repeated,
            sum(CASE WHEN revision_count > 0 THEN 1 ELSE 0 END) AS observations_with_revision,
            sum(CASE WHEN conflict_snapshot_count > 0 THEN 1 ELSE 0 END) AS observations_with_conflict,
            sum(snapshot_count) AS total_snapshot_exposures
        FROM unique_all
        GROUP BY indicator, first_source_year
        ORDER BY indicator, first_source_year
        """
    ).df()

    overall = pd.DataFrame([{
        "program_version": PROGRAM_VERSION,
        "unique_observation_rows": int(validation.loc[0, "total_rows"]),
        "observation_key_unique": bool(validation.loc[0, "observation_key_unique"]),
        "first_seen_not_after_last_seen": bool(
            validation.loc[0, "first_seen_not_after_last_seen"]
        ),
        "event_sequence_monotonic": bool(validation.loc[0, "event_sequence_monotonic"]),
    }])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="overall", index=False)
        validation.to_excel(writer, sheet_name="validation", index=False)
        by_indicator.to_excel(writer, sheet_name="by_indicator", index=False)
        by_year.to_excel(writer, sheet_name="by_indicator_year", index=False)
        snapshot_frequency.to_excel(writer, sheet_name="snapshot_frequency", index=False)
        pd.DataFrame(scan_stats).to_excel(writer, sheet_name="scan_audit", index=False)


def build_manual_review(con: Any, output_path: Path) -> None:
    repeat_df = con.execute(
        """
        SELECT * FROM unique_all
        WHERE snapshot_count > 1
        ORDER BY hash(observation_key)
        LIMIT 20
        """
    ).df()
    revision_df = (
        con.execute(
            "SELECT * FROM revision_all ORDER BY hash(observation_key) LIMIT 10"
        ).df()
        if table_exists(con, "revision_all")
        else pd.DataFrame()
    )
    conflict_df = (
        con.execute(
            "SELECT * FROM conflict_all ORDER BY hash(observation_key) LIMIT 10"
        ).df()
        if table_exists(con, "conflict_all")
        else pd.DataFrame()
    )

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        repeat_df.to_excel(writer, sheet_name="repeat_examples", index=False)
        revision_df.to_excel(writer, sheet_name="revision_examples", index=False)
        conflict_df.to_excel(writer, sheet_name="conflict_examples", index=False)


def build_figure(con: Any, output_path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("警告：未安装matplotlib，跳过 repeated_value_duration.png")
        return False

    df = con.execute(
        """
        SELECT display_duration_hours
        FROM unique_all
        WHERE snapshot_count > 1 AND display_duration_hours >= 0
        ORDER BY hash(observation_key)
        LIMIT 200000
        """
    ).df()
    if df.empty:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["display_duration_hours"], bins=60)
    ax.set_xlabel("Repeated display duration (hours)")
    ax.set_ylabel("Observation count")
    ax.set_title("Repeated-observation display duration")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="程序06 v2.0：DuckDB高性能唯一观测时间线重建"
    )
    parser.add_argument(
        "--years", nargs="+", type=int, default=YEARS, choices=YEARS
    )
    parser.add_argument(
        "--core-only", action="store_true", help="只处理9项基础指标"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(os.cpu_count() or 4, 4)),
        help="DuckDB线程数，默认最多4；内存紧张时建议2",
    )
    parser.add_argument(
        "--memory-limit", default="3GB", help="例如2GB/3GB/4GB"
    )
    parser.add_argument(
        "--buckets",
        type=int,
        default=32,
        help="DuckDB内存安全分桶数，默认32；内存较小时可用64。",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="覆盖旧程序06输出"
    )
    args = parser.parse_args()

    ensure_dirs()
    years = sorted(set(args.years))
    indicators = CORE_INDICATORS if args.core_only else ALL_INDICATORS
    paths = snapshot_paths(years)

    unique_path = OBSERVATION_DIR / "unique_observations.parquet"
    revision_path = OBSERVATION_DIR / "observation_revision_history.parquet"
    conflict_path = OBSERVATION_DIR / "observation_conflicts.parquet"
    unkeyed_path = OUTPUT_LOG_DIR / "program06_unkeyed_observations.csv"
    summary_path = OUTPUT_TABLE_DIR / "repetition_revision_summary.xlsx"
    figure_path = OUTPUT_FIGURE_DIR / "repeated_value_duration.png"
    manual_path = OUTPUT_LOG_DIR / "program06_manual_review_samples.xlsx"
    validation_path = OUTPUT_LOG_DIR / "program06_validation.xlsx"
    run_info_path = AUDIT_DIR / "program06_run_info.json"
    db_path = TEMP_DIR / "program06_work.duckdb"
    duck_tmp = TEMP_DIR / "duckdb_tmp"
    old_v1_temp = PROJECT_ROOT / "data" / "interim" / "program06_buckets"

    outputs = [
        unique_path,
        revision_path,
        conflict_path,
        unkeyed_path,
        summary_path,
        figure_path,
        manual_path,
        validation_path,
        run_info_path,
    ]

    if any(p.exists() for p in outputs) and not args.overwrite:
        raise FileExistsError("程序06已有输出；确认重跑请加 --overwrite")

    if args.overwrite:
        for p in outputs:
            safe_remove(p)
        safe_remove(db_path)
        safe_remove(Path(str(db_path) + ".wal"))
        safe_remove(duck_tmp)
        safe_remove(old_v1_temp)

    duck_tmp.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("程序06 v2.1：DuckDB分桶向量化唯一观测时间线重建")
    print("引擎：DuckDB向量化SQL + station哈希分桶")
    print(f"年份：{years}")
    print(f"指标数：{len(indicators)}")
    print(f"threads={args.threads}；memory_limit={args.memory_limit}；buckets={args.buckets}")
    print("原则：重复展示≠新观测；revision保留；conflict不自动平均")
    print("=" * 100)

    con = open_duckdb(
        db_path=db_path,
        threads=max(1, args.threads),
        memory_limit=args.memory_limit,
        temp_dir=duck_tmp,
    )

    success = False
    try:
        input_sql = parquet_list_sql(paths)
        con.execute(
            f"""
            CREATE VIEW snapshots AS
            SELECT *
            FROM read_parquet({input_sql}, union_by_name=true)
            """
        )

        print("[A] 统计快照刷新频率……")
        snapshot_frequency = build_snapshot_frequency(con, years)

        print("[B] 导出station_id/event_time缺失记录……")
        unkeyed_rows = export_unkeyed_rows(con, unkeyed_path)
        print(f"    unkeyed原始行={unkeyed_rows:,}")

        scan_stats = []
        for i, indicator in enumerate(indicators, start=1):
            scan_stats.append(
                build_indicator(
                    con,
                    indicator,
                    i,
                    len(indicators),
                    n_buckets=max(8, int(args.buckets)),
                )
            )

        print()
        print("[C] 导出最终Parquet……")
        unique_rows, revision_rows, conflict_rows = export_final_tables(
            con, unique_path, revision_path, conflict_path
        )

        print("[D] 验证唯一键和时间顺序……")
        validation = validate(con)
        validation.to_excel(validation_path, index=False, engine="openpyxl")

        if not bool(validation.loc[0, "observation_key_unique"]):
            raise RuntimeError("observation_key存在重复，程序06验证失败")
        if not bool(validation.loc[0, "first_seen_not_after_last_seen"]):
            raise RuntimeError("存在first_seen_time > last_seen_time")
        if not bool(validation.loc[0, "event_sequence_monotonic"]):
            raise RuntimeError("真实观测时间序列非单调")

        build_summary(
            con,
            snapshot_frequency,
            scan_stats,
            validation,
            summary_path,
        )
        build_manual_review(con, manual_path)
        figure_generated = build_figure(con, figure_path)

        run_info = {
            "program": "06_build_observation_timeline.py",
            "version": PROGRAM_VERSION,
            "run_time": datetime.now().isoformat(timespec="seconds"),
            "engine": "DuckDB vectorized SQL",
            "years": years,
            "indicators": indicators,
            "threads": args.threads,
            "memory_limit": args.memory_limit,
            "buckets": max(8, int(args.buckets)),
            "unkeyed_raw_rows": unkeyed_rows,
            "unique_observation_rows": unique_rows,
            "revision_rows": revision_rows,
            "conflict_rows": conflict_rows,
            "figure_generated": figure_generated,
            "rules": [
                "observation_key = source_dataset + station_id + indicator + event_time",
                "same payload in later snapshots = repeated display",
                "different payload in later snapshots = revision",
                "conflicting payloads within same snapshot = conflict",
                "conflict is never averaged automatically",
                "first_seen/last_seen use snapshot_time",
                "observation interval uses event_time",
                "no interpolation",
            ],
        }
        run_info_path.write_text(
            json.dumps(run_info, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        print()
        print("=" * 100)
        print("程序06 v2.0执行完成")
        print(f"唯一观测：{unique_path}（{unique_rows:,}行）")
        print(f"修订历史：{revision_path}（{revision_rows:,}行）")
        print(f"冲突记录：{conflict_path}（{conflict_rows:,}行）")
        print(f"unkeyed日志：{unkeyed_path}（{unkeyed_rows:,}原始行）")
        print(f"汇总：{summary_path}")
        print(f"验证：{validation_path}")
        print(f"人工核验：{manual_path}")
        print(f"重复时长图：{figure_path if figure_generated else '未生成'}")
        print(f"运行说明：{run_info_path}")
        print("通过标准：observation_key唯一；first_seen<=last_seen；时间序列单调。")
        print("=" * 100)
        success = True
    finally:
        con.close()

    if success:
        safe_remove(db_path)
        safe_remove(Path(str(db_path) + ".wal"))
        safe_remove(duck_tmp)


if __name__ == "__main__":
    main()