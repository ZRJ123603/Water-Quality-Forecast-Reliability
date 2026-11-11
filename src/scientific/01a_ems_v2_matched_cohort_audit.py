# -*- coding: utf-8 -*-

r"""
EMS-V2 Stage 1A
Matched-cohort reconciliation audit
===================================

Purpose
-------
Reconcile the evaluation cohorts used by:

1. Program10 / PlainLSTM
2. Program11 main model
3. GRU-D
4. CIS-GRU-D

The script determines whether the historical GRU-D / CIS-GRU-D branch can
be directly compared against the harmonized full-2023-validation branch.

It DOES NOT:
-----------
- train any model
- modify old predictions
- modify old checkpoints
- change sample definitions
- inspect 2024/2025 performance
- tune hyperparameters

READ ONLY
---------
<PROJECT_ROOT>\data
<PROJECT_ROOT>\A RE

NEW OUTPUT ONLY
---------------
<PROJECT_ROOT>\A RE\data\interim\audit\EMS_V2\
stage1_matched_cohort

Outputs
-------
00_MODEL_PREDICTION_ASSET_MAP.xlsx
01_COHORT_OVERLAP_AUDIT.xlsx
02_MATCHED_COHORT_DECISION.xlsx
full_validation_sample_ids.parquet
legacy_grud_cis_common_sample_ids.parquet   (if available)
03_MATCHED_COHORT_REPORT.md
03_MATCHED_COHORT_REPORT.json
"""

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


# =============================================================================
# Fixed paths
# =============================================================================

ROOT = _ems_work_root() / '.'

DATA_ROOT = _ems_work_root() / 'data'
ARE_ROOT = _ems_work_root() / 'A RE'

OUT_DIR = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort'
)

OUT_ASSETS = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/00_MODEL_PREDICTION_ASSET_MAP.xlsx'
OUT_OVERLAP = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/01_COHORT_OVERLAP_AUDIT.xlsx'
OUT_DECISION = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/02_MATCHED_COHORT_DECISION.xlsx'

OUT_FULL_IDS = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/full_validation_sample_ids.parquet'

OUT_LEGACY_COMMON_IDS = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/legacy_grud_cis_common_sample_ids.parquet'
)

OUT_REPORT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/03_MATCHED_COHORT_REPORT.md'
OUT_JSON = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/03_MATCHED_COHORT_REPORT.json'

SCRIPT_VERSION = (
    "ems_v2_stage1a_matched_cohort_v1.0_2026-10-19"
)


# =============================================================================
# Search roots
# =============================================================================

PREDICTION_ROOTS = [
    DATA_ROOT / "outputs" / "predictions",
    ARE_ROOT / "data" / "outputs" / "predictions",
]

# Prediction shards are internal temporary assets.
# We want final/merged prediction assets first.
EXCLUDE_TERMS = [
    "prediction_shards",
    "shards_formal",
    "shards_pilot",
    "__pycache__",
]

PILOT_TERMS = [
    "pilot",
]

SUPPORTED_EXT = {
    ".parquet",
}


# =============================================================================
# Family classification
# =============================================================================

def classify_family(path: Path) -> str:

    s = str(path).lower()

    # CIS first because "cis_grud" also contains "grud"
    if (
        "23c" in s
        or "cis_grud" in s
        or "cis-grud" in s
        or "cisgrud" in s
    ):
        return "CIS_GRUD"

    if (
        "21f" in s
        or "gru_d" in s
        or "gru-d" in s
        or "grud" in s
    ):
        return "GRUD"

    if (
        "program10_v1_1_2_audited" in s
        or "program10_v1_1_2" in s
        or "baseline_validation_predictions" in s
    ):
        return "PROGRAM10"

    if (
        "program11_v1_1_audited" in s
        or "program11_v1_1" in s
        or "main_validation_predictions" in s
    ):
        return "PROGRAM11"

    return "OTHER"


# =============================================================================
# Basic helpers
# =============================================================================

def rel(path: Path) -> str:

    try:
        return str(
            path.relative_to(ROOT)
        )
    except Exception:
        return str(path)


def sql_path(path: Path) -> str:

    return str(path).replace(
        "'",
        "''",
    )


def quote_identifier(name: str) -> str:

    return '"' + name.replace(
        '"',
        '""',
    ) + '"'


def is_excluded(path: Path) -> bool:

    s = str(path).lower()

    return any(
        x in s
        for x in EXCLUDE_TERMS
    )


def is_pilot(path: Path) -> bool:

    s = str(path).lower()

    return any(
        x in s
        for x in PILOT_TERMS
    )


def discover_prediction_files() -> list[Path]:

    files = []

    for root in PREDICTION_ROOTS:

        if not root.exists():
            continue

        for p in root.rglob("*.parquet"):

            if not p.is_file():
                continue

            if is_excluded(p):
                continue

            family = classify_family(
                p
            )

            if family == "OTHER":
                continue

            files.append(
                p
            )

    # Deduplicate
    unique = {}

    for p in files:

        try:
            key = str(
                p.resolve()
            ).lower()
        except Exception:
            key = str(p).lower()

        unique[key] = p

    return list(
        unique.values()
    )


# =============================================================================
# Parquet schema helpers
# =============================================================================

def get_columns(
    con: duckdb.DuckDBPyConnection,
    path: Path,
) -> list[str]:

    p = sql_path(
        path
    )

    df = con.execute(
        f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{p}')
        """
    ).fetchdf()

    return (
        df["column_name"]
        .astype(str)
        .tolist()
    )


def choose_sample_id(
    columns: list[str],
) -> str | None:

    preferred = [
        "sample_id",
        "sampleid",
        "sample_idx",
        "sample_index",
    ]

    for candidate in preferred:

        for c in columns:

            if c.lower() == candidate:
                return c

    return None


def choose_station_column(
    columns: list[str],
) -> str | None:

    preferred = [
        "station_id",
        "station_code",
        "station",
        "site_id",
    ]

    for candidate in preferred:

        for c in columns:

            if c.lower() == candidate:
                return c

    return None


def choose_time_column(
    columns: list[str],
) -> str | None:

    preferred = [
        "decision_time",
        "forecast_origin",
        "origin_time",
        "timestamp",
        "target_time",
        "datetime",
    ]

    for candidate in preferred:

        for c in columns:

            if c.lower() == candidate:
                return c

    for c in columns:

        cl = c.lower()

        if (
            cl.endswith("_time")
            or cl.endswith("_timestamp")
        ):
            return c

    return None


# =============================================================================
# Inspect one prediction asset
# =============================================================================

def inspect_prediction_asset(
    con: duckdb.DuckDBPyConnection,
    path: Path,
) -> dict[str, Any]:

    result = {
        "family":
            classify_family(path),

        "relative_path":
            rel(path),

        "pilot":
            is_pilot(path),

        "rows":
            None,

        "unique_sample_ids":
            None,

        "sample_id_column":
            None,

        "station_column":
            None,

        "time_column":
            None,

        "station_count":
            None,

        "time_min":
            None,

        "time_max":
            None,

        "column_count":
            None,

        "inspection_pass":
            False,

        "error":
            None,
    }

    try:

        columns = get_columns(
            con,
            path,
        )

        result[
            "column_count"
        ] = len(columns)

        sid = choose_sample_id(
            columns
        )

        sc = choose_station_column(
            columns
        )

        tc = choose_time_column(
            columns
        )

        result[
            "sample_id_column"
        ] = sid

        result[
            "station_column"
        ] = sc

        result[
            "time_column"
        ] = tc

        if sid is None:

            result["error"] = (
                "No sample_id-like column."
            )

            return result

        pp = sql_path(
            path
        )

        qsid = quote_identifier(
            sid
        )

        rows, unique_ids = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT {qsid})
                    AS n_ids
            FROM read_parquet('{pp}')
            """
        ).fetchone()

        result[
            "rows"
        ] = int(rows)

        result[
            "unique_sample_ids"
        ] = int(unique_ids)

        if sc is not None:

            qsc = quote_identifier(
                sc
            )

            try:

                result[
                    "station_count"
                ] = int(
                    con.execute(
                        f"""
                        SELECT
                            COUNT(
                                DISTINCT {qsc}
                            )
                        FROM read_parquet(
                            '{pp}'
                        )
                        """
                    ).fetchone()[0]
                )

            except Exception:
                pass

        if tc is not None:

            qtc = quote_identifier(
                tc
            )

            try:

                tmin, tmax = con.execute(
                    f"""
                    SELECT
                        MIN(
                            TRY_CAST(
                                {qtc}
                                AS TIMESTAMP
                            )
                        ),
                        MAX(
                            TRY_CAST(
                                {qtc}
                                AS TIMESTAMP
                            )
                        )
                    FROM read_parquet(
                        '{pp}'
                    )
                    """
                ).fetchone()

                if tmin is not None:

                    result[
                        "time_min"
                    ] = str(tmin)

                if tmax is not None:

                    result[
                        "time_max"
                    ] = str(tmax)

            except Exception:
                pass

        result[
            "inspection_pass"
        ] = True

        return result

    except Exception as e:

        result[
            "error"
        ] = repr(e)[:1000]

        return result


# =============================================================================
# Candidate scoring
# =============================================================================

def selection_score(
    row: pd.Series,
) -> float:

    score = 0.0

    path = str(
        row[
            "relative_path"
        ]
    ).lower()

    n_ids = row.get(
        "unique_sample_ids"
    )

    if pd.notna(n_ids):

        score += (
            float(n_ids)
            / 1_000_000.0
        )

    if not bool(
        row.get(
            "pilot",
            False,
        )
    ):

        score += 20.0

    if "formal" in path:
        score += 10.0

    if "ensemble" in path:
        score += 5.0

    # For Program10, canonical harmonized prediction
    if (
        "baseline_validation_predictions.parquet"
        in path
    ):
        score += 100.0

    # Prefer merged main predictions
    if (
        "main_validation_predictions.parquet"
        in path
    ):
        score += 80.0

    # Individual seed files are valid sample-set references,
    # but merged files are preferable.
    if re.search(
        r"seed\d+",
        path,
    ):
        score -= 2.0

    return score


def select_family_asset(
    asset_df: pd.DataFrame,
    family: str,
) -> pd.Series | None:

    sub = asset_df[
        (
            asset_df["family"]
            == family
        )
        &
        (
            asset_df[
                "inspection_pass"
            ] == True
        )
        &
        (
            asset_df[
                "pilot"
            ] == False
        )
    ].copy()

    if sub.empty:
        return None

    sub[
        "selection_score"
    ] = sub.apply(
        selection_score,
        axis=1,
    )

    sub = sub.sort_values(
        [
            "selection_score",
            "unique_sample_ids",
        ],
        ascending=[
            False,
            False,
        ],
    )

    return sub.iloc[0]


# =============================================================================
# Cohort comparison
# =============================================================================

def compare_sample_sets(
    con: duckdb.DuckDBPyConnection,
    name_a: str,
    path_a: Path,
    sid_a: str,
    name_b: str,
    path_b: Path,
    sid_b: str,
) -> dict[str, Any]:

    pa = sql_path(
        path_a
    )

    pb = sql_path(
        path_b
    )

    qa = quote_identifier(
        sid_a
    )

    qb = quote_identifier(
        sid_b
    )

    query = f"""
    WITH

    a AS (
        SELECT DISTINCT
            {qa} AS sample_id
        FROM read_parquet('{pa}')
        WHERE {qa} IS NOT NULL
    ),

    b AS (
        SELECT DISTINCT
            {qb} AS sample_id
        FROM read_parquet('{pb}')
        WHERE {qb} IS NOT NULL
    ),

    inter AS (
        SELECT sample_id
        FROM a

        INTERSECT

        SELECT sample_id
        FROM b
    ),

    a_only AS (
        SELECT sample_id
        FROM a

        EXCEPT

        SELECT sample_id
        FROM b
    ),

    b_only AS (
        SELECT sample_id
        FROM b

        EXCEPT

        SELECT sample_id
        FROM a
    )

    SELECT

        (SELECT COUNT(*) FROM a)
            AS n_a,

        (SELECT COUNT(*) FROM b)
            AS n_b,

        (SELECT COUNT(*) FROM inter)
            AS n_intersection,

        (SELECT COUNT(*) FROM a_only)
            AS n_a_only,

        (SELECT COUNT(*) FROM b_only)
            AS n_b_only
    """

    (
        n_a,
        n_b,
        n_inter,
        n_a_only,
        n_b_only,
    ) = con.execute(
        query
    ).fetchone()

    n_a = int(n_a)
    n_b = int(n_b)
    n_inter = int(n_inter)
    n_a_only = int(n_a_only)
    n_b_only = int(n_b_only)

    return {
        "cohort_a":
            name_a,

        "cohort_b":
            name_b,

        "n_a":
            n_a,

        "n_b":
            n_b,

        "intersection":
            n_inter,

        "a_only":
            n_a_only,

        "b_only":
            n_b_only,

        "coverage_a_by_b":
            (
                n_inter / n_a
                if n_a > 0
                else None
            ),

        "coverage_b_by_a":
            (
                n_inter / n_b
                if n_b > 0
                else None
            ),

        "exact_same_set":
            (
                n_a_only == 0
                and n_b_only == 0
            ),

        "b_is_subset_of_a":
            (
                n_b_only == 0
            ),

        "a_is_subset_of_b":
            (
                n_a_only == 0
            ),
    }


# =============================================================================
# Export cohort IDs
# =============================================================================

def export_distinct_ids(
    con: duckdb.DuckDBPyConnection,
    source_path: Path,
    sample_id_col: str,
    out_path: Path,
) -> None:

    source = sql_path(
        source_path
    )

    target = sql_path(
        out_path
    )

    sid = quote_identifier(
        sample_id_col
    )

    con.execute(
        f"""
        COPY (
            SELECT DISTINCT
                {sid} AS sample_id
            FROM read_parquet(
                '{source}'
            )
            WHERE {sid} IS NOT NULL
            ORDER BY sample_id
        )
        TO '{target}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )


def export_intersection_ids(
    con: duckdb.DuckDBPyConnection,
    path_a: Path,
    sid_a: str,
    path_b: Path,
    sid_b: str,
    out_path: Path,
) -> None:

    pa = sql_path(
        path_a
    )

    pb = sql_path(
        path_b
    )

    po = sql_path(
        out_path
    )

    qa = quote_identifier(
        sid_a
    )

    qb = quote_identifier(
        sid_b
    )

    con.execute(
        f"""
        COPY (

            WITH

            a AS (
                SELECT DISTINCT
                    {qa} AS sample_id
                FROM read_parquet('{pa}')
                WHERE {qa} IS NOT NULL
            ),

            b AS (
                SELECT DISTINCT
                    {qb} AS sample_id
                FROM read_parquet('{pb}')
                WHERE {qb} IS NOT NULL
            )

            SELECT sample_id
            FROM a

            INTERSECT

            SELECT sample_id
            FROM b

            ORDER BY sample_id

        )
        TO '{po}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )


# =============================================================================
# Excel helper
# =============================================================================

def write_excel(
    path: Path,
    sheets: dict[str, pd.DataFrame],
) -> None:

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:

        for sheet_name, df in sheets.items():

            df2 = df.copy()

            for col in df2.columns:

                if df2[col].dtype == "object":

                    df2[col] = df2[col].map(
                        lambda x:
                        (
                            str(x)[:32000]
                            if x is not None
                            else x
                        )
                    )

            df2.to_excel(
                writer,
                sheet_name=sheet_name[:31],
                index=False,
            )

        for ws in writer.book.worksheets:

            ws.freeze_panes = "A2"

            if ws.max_row >= 1:
                ws.auto_filter.ref = (
                    ws.dimensions
                )

            for cells in ws.columns:

                letter = (
                    cells[0]
                    .column_letter
                )

                max_len = 0

                for cell in cells[:200]:

                    try:

                        value = (
                            ""
                            if cell.value is None
                            else str(cell.value)
                        )

                        max_len = max(
                            max_len,
                            len(value),
                        )

                    except Exception:
                        pass

                ws.column_dimensions[
                    letter
                ].width = min(
                    max(
                        10,
                        max_len + 2,
                    ),
                    60,
                )


# =============================================================================
# Main
# =============================================================================

def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 112)
    print("EMS-V2 Stage 1A — matched-cohort reconciliation audit")
    print(f"Version: {SCRIPT_VERSION}")
    print("No model training.")
    print("No 2024/2025 performance evaluation.")
    print("Legacy assets are READ ONLY.")
    print(f"Output: {OUT_DIR}")
    print("=" * 112)

    con = duckdb.connect(
        ":memory:"
    )

    # =========================================================================
    # 1. Discover prediction assets
    # =========================================================================

    print("[1/6] Discover formal prediction assets...")

    files = discover_prediction_files()

    print(
        f"      candidate files = "
        f"{len(files)}"
    )

    asset_rows = []

    for i, path in enumerate(
        files,
        1,
    ):

        family = classify_family(
            path
        )

        print(
            f"      [{i}/{len(files)}] "
            f"{family:10s} :: "
            f"{rel(path)}"
        )

        asset_rows.append(
            inspect_prediction_asset(
                con,
                path,
            )
        )

    asset_df = pd.DataFrame(
        asset_rows
    )

    if asset_df.empty:

        raise RuntimeError(
            "No eligible prediction assets found."
        )

    # =========================================================================
    # 2. Select canonical representative per family
    # =========================================================================

    print("[2/6] Select canonical cohort references...")

    selected = {}

    for family in [
        "PROGRAM10",
        "PROGRAM11",
        "GRUD",
        "CIS_GRUD",
    ]:

        row = select_family_asset(
            asset_df,
            family,
        )

        if row is None:

            print(
                f"      {family}: NOT FOUND"
            )

            selected[
                family
            ] = None

        else:

            print(
                f"      {family}: "
                f"{row['unique_sample_ids']:,} IDs"
            )

            print(
                f"          {row['relative_path']}"
            )

            selected[
                family
            ] = row

    # =========================================================================
    # 3. Choose harmonized full-validation reference
    # =========================================================================

    print("[3/6] Establish harmonized full-validation cohort...")

    full_candidates = []

    for family in [
        "PROGRAM10",
        "PROGRAM11",
    ]:

        row = selected.get(
            family
        )

        if row is not None:

            full_candidates.append(
                row
            )

    if not full_candidates:

        raise RuntimeError(
            "Neither Program10 nor Program11 "
            "full-validation prediction asset was found."
        )

    # Prefer largest sample set; Program10 wins tie
    full_candidates = sorted(
        full_candidates,
        key=lambda r: (
            int(
                r[
                    "unique_sample_ids"
                ]
            ),
            1
            if r[
                "family"
            ] == "PROGRAM10"
            else 0,
        ),
        reverse=True,
    )

    full_ref = full_candidates[0]

    full_family = str(
        full_ref[
            "family"
        ]
    )

    full_path = (
        ROOT
        / str(
            full_ref[
                "relative_path"
            ]
        )
    )

    full_sid = str(
        full_ref[
            "sample_id_column"
        ]
    )

    full_n = int(
        full_ref[
            "unique_sample_ids"
        ]
    )

    print(
        f"      FULL reference = {full_family}"
    )

    print(
        f"      FULL sample IDs = {full_n:,}"
    )

    print(
        f"      FULL path = "
        f"{full_ref['relative_path']}"
    )

    export_distinct_ids(
        con,
        full_path,
        full_sid,
        OUT_FULL_IDS,
    )

    # =========================================================================
    # 4. Pairwise overlap
    # =========================================================================

    print("[4/6] Compute pairwise cohort overlap...")

    overlap_rows = []

    available_families = [
        family
        for family, row
        in selected.items()
        if row is not None
    ]

    for i in range(
        len(available_families)
    ):

        for j in range(
            i + 1,
            len(available_families),
        ):

            fa = available_families[i]
            fb = available_families[j]

            ra = selected[fa]
            rb = selected[fb]

            pa = (
                ROOT
                / str(
                    ra[
                        "relative_path"
                    ]
                )
            )

            pb = (
                ROOT
                / str(
                    rb[
                        "relative_path"
                    ]
                )
            )

            sa = str(
                ra[
                    "sample_id_column"
                ]
            )

            sb = str(
                rb[
                    "sample_id_column"
                ]
            )

            print(
                f"      {fa} vs {fb}"
            )

            comp = compare_sample_sets(
                con,
                fa,
                pa,
                sa,
                fb,
                pb,
                sb,
            )

            overlap_rows.append(
                comp
            )

    overlap_df = pd.DataFrame(
        overlap_rows
    )

    # =========================================================================
    # 5. GRUD / CIS-GRUD common cohort + decision
    # =========================================================================

    print("[5/6] Determine reuse/rerun decision...")

    grud = selected.get(
        "GRUD"
    )

    cis = selected.get(
        "CIS_GRUD"
    )

    legacy_common_n = None
    legacy_coverage_full = None
    grud_cis_exact = False
    legacy_subset_of_full = False

    decision = None
    rationale = []

    if (
        grud is None
        or cis is None
    ):

        decision = (
            "MATCHED_FORMAL_RERUN_REQUIRED"
        )

        rationale.append(
            "At least one historical GRU-D / "
            "CIS-GRU-D final prediction asset "
            "could not be resolved automatically."
        )

    else:

        grud_path = (
            ROOT
            / str(
                grud[
                    "relative_path"
                ]
            )
        )

        cis_path = (
            ROOT
            / str(
                cis[
                    "relative_path"
                ]
            )
        )

        grud_sid = str(
            grud[
                "sample_id_column"
            ]
        )

        cis_sid = str(
            cis[
                "sample_id_column"
            ]
        )

        gc = compare_sample_sets(
            con,
            "GRUD",
            grud_path,
            grud_sid,
            "CIS_GRUD",
            cis_path,
            cis_sid,
        )

        grud_cis_exact = bool(
            gc[
                "exact_same_set"
            ]
        )

        legacy_common_n = int(
            gc[
                "intersection"
            ]
        )

        export_intersection_ids(
            con,
            grud_path,
            grud_sid,
            cis_path,
            cis_sid,
            OUT_LEGACY_COMMON_IDS,
        )

        # Compare GRUD and CIS each to full reference
        gf = compare_sample_sets(
            con,
            "FULL",
            full_path,
            full_sid,
            "GRUD",
            grud_path,
            grud_sid,
        )

        cf = compare_sample_sets(
            con,
            "FULL",
            full_path,
            full_sid,
            "CIS_GRUD",
            cis_path,
            cis_sid,
        )

        legacy_subset_of_full = (
            bool(
                gf[
                    "b_is_subset_of_a"
                ]
            )
            and
            bool(
                cf[
                    "b_is_subset_of_a"
                ]
            )
        )

        legacy_coverage_full = (
            legacy_common_n
            / full_n
            if full_n > 0
            else None
        )

        rationale.append(
            f"GRU-D and CIS-GRU-D exact same "
            f"sample set: {grud_cis_exact}."
        )

        rationale.append(
            f"Legacy GRU-D/CIS-GRU-D common "
            f"sample IDs: {legacy_common_n:,}."
        )

        rationale.append(
            f"Full harmonized validation IDs: "
            f"{full_n:,}."
        )

        rationale.append(
            f"Legacy common cohort coverage of "
            f"full validation: "
            f"{legacy_coverage_full:.6%}."
        )

        rationale.append(
            f"Legacy cohorts are subsets of "
            f"full validation: "
            f"{legacy_subset_of_full}."
        )

        # ---------------------------------------------------------------------
        # Formal decision rule
        # ---------------------------------------------------------------------

        if (
            grud_cis_exact
            and
            legacy_subset_of_full
            and
            legacy_coverage_full
            is not None
            and
            legacy_coverage_full >= 0.99
        ):

            decision = (
                "LEGACY_GRUD_BRANCH_COHORT_REUSABLE"
            )

            rationale.append(
                "Historical GRU-D/CIS-GRU-D "
                "coverage is effectively identical "
                "to the harmonized full-validation cohort."
            )

        else:

            decision = (
                "RERUN_GRUD_CIS_ON_FULL_VALIDATION_REQUIRED"
            )

            rationale.append(
                "Historical GRU-D/CIS-GRU-D "
                "evaluation coverage is not sufficiently "
                "matched to the harmonized full-validation "
                "cohort for primary cross-architecture claims."
            )

            rationale.append(
                "Legacy results may still be retained as "
                "secondary historical evidence, but should "
                "not be mixed directly with the primary "
                "EMS-V2 matched-family comparison."
            )

    # =========================================================================
    # Program10 vs Program11 audit
    # =========================================================================

    p10 = selected.get(
        "PROGRAM10"
    )

    p11 = selected.get(
        "PROGRAM11"
    )

    p10_p11_exact = None

    if (
        p10 is not None
        and p11 is not None
    ):

        p10_path = (
            ROOT
            / str(
                p10[
                    "relative_path"
                ]
            )
        )

        p11_path = (
            ROOT
            / str(
                p11[
                    "relative_path"
                ]
            )
        )

        p10_sid = str(
            p10[
                "sample_id_column"
            ]
        )

        p11_sid = str(
            p11[
                "sample_id_column"
            ]
        )

        p1011 = compare_sample_sets(
            con,
            "PROGRAM10",
            p10_path,
            p10_sid,
            "PROGRAM11",
            p11_path,
            p11_sid,
        )

        p10_p11_exact = bool(
            p1011[
                "exact_same_set"
            ]
        )

    # =========================================================================
    # Final primary cohort rule
    # =========================================================================

    primary_cohort = (
        "FULL_2023_VALIDATION"
    )

    primary_cohort_n = full_n

    decision_rows = [
        {
            "field":
                "script_version",

            "value":
                SCRIPT_VERSION,
        },
        {
            "field":
                "primary_matched_cohort",

            "value":
                primary_cohort,
        },
        {
            "field":
                "primary_matched_cohort_n",

            "value":
                primary_cohort_n,
        },
        {
            "field":
                "primary_cohort_reference_family",

            "value":
                full_family,
        },
        {
            "field":
                "program10_program11_exact_same_samples",

            "value":
                p10_p11_exact,
        },
        {
            "field":
                "legacy_grud_cis_exact_same_samples",

            "value":
                grud_cis_exact,
        },
        {
            "field":
                "legacy_grud_cis_common_n",

            "value":
                legacy_common_n,
        },
        {
            "field":
                "legacy_coverage_of_full_validation",

            "value":
                legacy_coverage_full,
        },
        {
            "field":
                "legacy_grud_cis_subset_of_full",

            "value":
                legacy_subset_of_full,
        },
        {
            "field":
                "formal_decision",

            "value":
                decision,
        },
        {
            "field":
                "new_model_training_performed",

            "value":
                False,
        },
        {
            "field":
                "2024_performance_read",

            "value":
                False,
        },
        {
            "field":
                "2025_performance_read",

            "value":
                False,
        },
    ]

    decision_df = pd.DataFrame(
        decision_rows
    )

    rationale_df = pd.DataFrame(
        {
            "rationale":
                rationale
        }
    )

    # =========================================================================
    # 6. Write outputs
    # =========================================================================

    print("[6/6] Write audit outputs...")

    write_excel(
        OUT_ASSETS,
        {
            "ALL_CANDIDATES":
                asset_df,

            "SELECTED_REFERENCES":
                pd.DataFrame(
                    [
                        {
                            "family":
                                family,

                            "relative_path":
                                (
                                    None
                                    if row is None
                                    else row[
                                        "relative_path"
                                    ]
                                ),

                            "unique_sample_ids":
                                (
                                    None
                                    if row is None
                                    else row[
                                        "unique_sample_ids"
                                    ]
                                ),

                            "sample_id_column":
                                (
                                    None
                                    if row is None
                                    else row[
                                        "sample_id_column"
                                    ]
                                ),
                        }
                        for family, row
                        in selected.items()
                    ]
                ),
        },
    )

    write_excel(
        OUT_OVERLAP,
        {
            "PAIRWISE_OVERLAP":
                overlap_df,
        },
    )

    write_excel(
        OUT_DECISION,
        {
            "DECISION":
                decision_df,

            "RATIONALE":
                rationale_df,
        },
    )

    # -------------------------------------------------------------------------
    # Markdown report
    # -------------------------------------------------------------------------

    report = [
        "# EMS-V2 Stage 1A — Matched Cohort Reconciliation",
        "",
        f"- Version: `{SCRIPT_VERSION}`",
        f"- Audit time: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Primary matched cohort",
        "",
        f"- Cohort: **{primary_cohort}**",
        f"- Unique sample IDs: **{primary_cohort_n:,}**",
        f"- Reference: **{full_family}**",
        "",
        "## Existing model-family compatibility",
        "",
        (
            f"- Program10 / Program11 exact same samples: "
            f"**{p10_p11_exact}**"
        ),
        (
            f"- GRU-D / CIS-GRU-D exact same samples: "
            f"**{grud_cis_exact}**"
        ),
        (
            f"- Legacy GRU-D/CIS-GRU-D common samples: "
            f"**{legacy_common_n}**"
        ),
        (
            f"- Legacy coverage of full validation: "
            f"**{legacy_coverage_full}**"
        ),
        "",
        "## Formal decision",
        "",
        f"**{decision}**",
        "",
    ]

    for item in rationale:

        report.append(
            f"- {item}"
        )

    report += [
        "",
        "## EMS-V2 implication",
        "",
        "The primary cross-architecture comparison must use the "
        "same full 2023 validation sample set. Historical results "
        "based on a materially smaller validation cohort cannot be "
        "mixed directly into the primary matched comparison.",
        "",
        "No requirement is imposed that information-state-enhanced "
        "models outperform their base models.",
        "",
    ]

    OUT_REPORT.write_text(
        "\n".join(
            report
        ),
        encoding="utf-8",
    )

    payload = {
        "script_version":
            SCRIPT_VERSION,

        "audit_time":
            datetime.now().isoformat(
                timespec="seconds"
            ),

        "primary_matched_cohort":
            primary_cohort,

        "primary_matched_cohort_n":
            primary_cohort_n,

        "primary_reference_family":
            full_family,

        "program10_program11_exact_same_samples":
            p10_p11_exact,

        "legacy_grud_cis_exact_same_samples":
            grud_cis_exact,

        "legacy_grud_cis_common_n":
            legacy_common_n,

        "legacy_coverage_of_full_validation":
            legacy_coverage_full,

        "legacy_subset_of_full_validation":
            legacy_subset_of_full,

        "formal_decision":
            decision,

        "new_model_training_performed":
            False,

        "future_performance_used":
            False,
    }

    OUT_JSON.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    con.close()

    # =========================================================================
    # Console summary
    # =========================================================================

    print()
    print("=" * 112)
    print("Stage 1A completed")
    print()
    print(
        f"Primary cohort       : "
        f"{primary_cohort}"
    )
    print(
        f"Primary sample IDs   : "
        f"{primary_cohort_n:,}"
    )
    print(
        f"Program10 = Program11: "
        f"{p10_p11_exact}"
    )
    print(
        f"GRUD = CIS-GRUD set : "
        f"{grud_cis_exact}"
    )
    print(
        f"Legacy common IDs    : "
        f"{legacy_common_n}"
    )
    print(
        f"Legacy/full coverage : "
        f"{legacy_coverage_full}"
    )
    print()
    print(
        f"FORMAL DECISION:"
    )
    print(
        f"  {decision}"
    )
    print()
    print(
        f"Full cohort IDs:"
    )
    print(
        f"  {OUT_FULL_IDS}"
    )

    if (
        OUT_LEGACY_COMMON_IDS.exists()
    ):

        print(
            "Legacy common cohort IDs:"
        )
        print(
            f"  {OUT_LEGACY_COMMON_IDS}"
        )

    print()
    print(
        f"Output:"
    )
    print(
        f"  {OUT_DIR}"
    )
    print("=" * 112)
    print()

    print("NEXT:")
    print(
        "Send me the final console summary."
    )
    print(
        "Do not start TCN / IS-TCN / IS-LSTM yet."
    )
    print(
        "After this result, the matched protocol "
        "will be frozen and formal model experiments begin."
    )


if __name__ == "__main__":
    main()