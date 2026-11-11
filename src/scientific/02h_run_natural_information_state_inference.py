# -*- coding: utf-8 -*-
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


VERSION = (
    "ems_v2_stage2_4d_cross_arch_"
    "natural_information_state_inference_v1.0_2026-10-21"
)

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'
LEGACY = _ems_work_root() / 'data'

# =============================================================================
# Stage2-4C frozen outputs
# =============================================================================
STAGE2_4_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state'
)
STAGE2_4_AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state'
)

PRIMARY_STATS = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_six_model_primary_station_stats.parquet'
)
SECONDARY_STATS = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_six_model_secondary_station_stats.parquet'
)
STATE_MAP = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_natural_state_assignments.parquet'
)
STAGE2_4_WORKBOOK = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4_cross_arch_natural_information_state.xlsx'
)
STAGE2_4_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/manifest.json'
)

# =============================================================================
# Frozen Program24 authority
# =============================================================================
P24_WORKBOOK = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_information_state_reliability.xlsx'
)
P24_RUN_INFO = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_run_info.json'
)
P24_PRIMARY_STATS = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_primary_surface_station_stats.parquet'
)
P24_SECONDARY_STATS = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_secondary_station_stats.parquet'
)
P24_PROTOCOL = (
    _ems_work_root() / 'data/interim/program24/information_state_reliability/information_state_reliability_frozen_protocol.json'
)

# =============================================================================
# Stage2-4D outputs
# =============================================================================
OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference'
)
AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference'
)
WORKBOOK_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference/stage2_4d_natural_information_state_inference.xlsx'
)
MANIFEST_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference/manifest.json'
)
VALIDATION_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference/validation.xlsx'
)
DUCK_TEMP = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_4_natural_information_state/stage2_4d_inference/duckdb_temp'
)

# =============================================================================
# Frozen design
# =============================================================================
EXPECTED_ROWS = 2_730_449
EXPECTED_STATIONS = 1_724

BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 2_026
CI_ALPHA = 0.05
FDR_ALPHA = 0.05

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [
    f"{target}__{h}h"
    for target in TARGETS
    for h in HORIZONS
]

PAIRS = {
    "GRU-D": (
        "GRU-D",
        "CIS-GRU-D",
    ),
    "LSTM": (
        "PlainLSTM64",
        "IS-LSTM",
    ),
    "TCN": (
        "PlainTCN64",
        "IS-TCN64",
    ),
}

ALL_MODELS = {
    x
    for pair in PAIRS.values()
    for x in pair
}

PRIMARY_AGE_ORDER = [
    "0-4h",
    ">4-12h",
    ">12-24h",
    ">24-48h",
    ">48h",
]
PRIMARY_MISSING_ORDER = [
    "0",
    "1",
    "2-3",
    "4-6",
    "7-9",
]

# Canonical Stage2-4C names.
SECONDARY_ORDERS = {
    "worst_information_delay_hours": [
        "0h",
        ">0-4h",
        ">4-12h",
        ">12-24h",
        ">24h",
    ],
    "stale_indicator_count": [
        "0",
        "1",
        "2-3",
        "4-6",
        "7-9",
    ],
    "max_contiguous_missing_hours": [
        "0h",
        "4h",
        "8-16h",
        "20-48h",
        ">48h",
    ],
    "updated_indicator_count": [
        "0",
        "1-2",
        "3-5",
        "6-9",
    ],
}

# Frozen Program24 historical labels -> Stage2-4C canonical labels.
P24_SECONDARY_CANONICAL = {
    "information_delay":
        "worst_information_delay_hours",
    "stale_indicator_count":
        "stale_indicator_count",
    "contiguous_missing_duration":
        "max_contiguous_missing_hours",
    "updated_indicator_count":
        "updated_indicator_count",
}

# Program24 family order controls the frozen seed offsets.
P24_SECONDARY_ORDER = [
    "information_delay",
    "stale_indicator_count",
    "contiguous_missing_duration",
    "updated_indicator_count",
]


# =============================================================================
# Helpers
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--threads",
        type=int,
        default=2,
    )
    p.add_argument(
        "--memory-limit",
        default="3GB",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
    )
    return p.parse_args()


def qpath(path: Path) -> str:
    return (
        str(path)
        .replace("\\", "/")
        .replace("'", "''")
    )


def load_json(path: Path):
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


def require_paths(paths):
    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required Stage2-4D assets:\n"
            + "\n".join(
                missing
            )
        )


def tail_p(
    draws: np.ndarray,
) -> float:
    """
    Exact Program24 bootstrap two-sided tail p-value.
    """
    x = np.asarray(
        draws,
        dtype=np.float64,
    )
    x = x[
        np.isfinite(
            x
        )
    ]
    if len(x) == 0:
        return float("nan")

    n_le = int(
        np.sum(
            x <= 0.0
        )
    )
    n_ge = int(
        np.sum(
            x >= 0.0
        )
    )
    return float(
        min(
            1.0,
            2.0
            * min(
                (n_le + 1)
                / (len(x) + 1),
                (n_ge + 1)
                / (len(x) + 1),
            ),
        )
    )


def bh_fdr(
    pvalues: np.ndarray,
) -> np.ndarray:
    """
    Exact Program24 Benjamini-Hochberg implementation.
    """
    p = np.asarray(
        pvalues,
        dtype=np.float64,
    )
    if len(p) == 0:
        return p

    order = np.argsort(
        p
    )
    ranked = p[
        order
    ]
    n = len(p)

    q_ranked = (
        ranked
        * n
        / np.arange(
            1,
            n + 1,
            dtype=np.float64,
        )
    )
    q_ranked = (
        np.minimum.accumulate(
            q_ranked[
                ::-1
            ]
        )[
            ::-1
        ]
    )
    q_ranked = np.clip(
        q_ranked,
        0.0,
        1.0,
    )

    q = np.empty(
        n,
        dtype=np.float64,
    )
    q[
        order
    ] = q_ranked
    return q


def task_metadata(
    task: str,
):
    target, htxt = task.rsplit(
        "__",
        1,
    )
    return (
        target,
        int(
            htxt[:-1]
        ),
    )


def canonical_secondary_family(
    value: str,
) -> str:
    v = str(
        value
    )
    if v in P24_SECONDARY_CANONICAL:
        return (
            P24_SECONDARY_CANONICAL[
                v
            ]
        )
    if v in SECONDARY_ORDERS:
        return v
    raise RuntimeError(
        "Unknown secondary family label: "
        f"{value!r}"
    )


def point_metrics_from_arrays(
    n_arr: np.ndarray,
    base_sse: np.ndarray,
    info_sse: np.ndarray,
):
    total_n = n_arr.sum(
        axis=0
    )
    if np.any(
        total_n <= 0
    ):
        raise RuntimeError(
            "A task has zero paired valid rows."
        )

    base_task = np.sqrt(
        base_sse.sum(
            axis=0
        )
        / total_n
    )
    info_task = np.sqrt(
        info_sse.sum(
            axis=0
        )
        / total_n
    )
    delta_task = (
        info_task
        - base_task
    )

    return {
        "total_n":
            total_n,
        "base_task":
            base_task,
        "info_task":
            info_task,
        "delta_task":
            delta_task,
        "base_macro":
            float(
                base_task.mean()
            ),
        "info_macro":
            float(
                info_task.mean()
            ),
        "macro_delta":
            float(
                delta_task.mean()
            ),
    }


def bootstrap_pair_arrays(
    n_arr: np.ndarray,
    base_sse: np.ndarray,
    info_sse: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
):
    """
    Exact Program24 cluster-bootstrap algorithm generalized
    from CIS-GRU-D vs GRU-D to any matched architecture pair.

    One row = one station.
    Same station resampling weights are applied to:
      - base and information-state model
      - all 15 tasks
    """
    n_st = int(
        n_arr.shape[0]
    )

    point = (
        point_metrics_from_arrays(
            n_arr,
            base_sse,
            info_sse,
        )
    )

    rng = np.random.default_rng(
        seed
    )

    macro_draws = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )
    task_draws = np.empty(
        (
            n_bootstrap,
            len(TASKS),
        ),
        dtype=np.float64,
    )

    for b in range(
        n_bootstrap
    ):
        idx = rng.integers(
            0,
            n_st,
            size=n_st,
            endpoint=False,
        )
        weights = np.bincount(
            idx,
            minlength=n_st,
        ).astype(
            np.float64
        )

        n_b = (
            weights
            @ n_arr
        )

        if np.any(
            n_b <= 0
        ):
            macro_draws[
                b
            ] = np.nan
            task_draws[
                b,
                :
            ] = np.nan
            continue

        base_rmse = np.sqrt(
            (
                weights
                @ base_sse
            )
            / n_b
        )
        info_rmse = np.sqrt(
            (
                weights
                @ info_sse
            )
            / n_b
        )

        delta = (
            info_rmse
            - base_rmse
        )

        task_draws[
            b,
            :
        ] = delta
        macro_draws[
            b
        ] = float(
            delta.mean()
        )

    finite_macro = (
        macro_draws[
            np.isfinite(
                macro_draws
            )
        ]
    )

    if len(
        finite_macro
    ) < max(
        100,
        int(
            0.95
            * n_bootstrap
        ),
    ):
        raise RuntimeError(
            "Too many invalid bootstrap draws."
        )

    macro_ci = np.quantile(
        finite_macro,
        [
            0.025,
            0.975,
        ],
    )

    task_ci_low = np.full(
        len(TASKS),
        np.nan,
        dtype=np.float64,
    )
    task_ci_high = np.full(
        len(TASKS),
        np.nan,
        dtype=np.float64,
    )
    task_p = np.full(
        len(TASKS),
        np.nan,
        dtype=np.float64,
    )
    task_prob = np.full(
        len(TASKS),
        np.nan,
        dtype=np.float64,
    )

    for j in range(
        len(TASKS)
    ):
        draw = (
            task_draws[
                :,
                j
            ]
        )
        draw = draw[
            np.isfinite(
                draw
            )
        ]
        if len(
            draw
        ) == 0:
            continue

        (
            task_ci_low[
                j
            ],
            task_ci_high[
                j
            ],
        ) = np.quantile(
            draw,
            [
                0.025,
                0.975,
            ],
        )

        task_p[
            j
        ] = tail_p(
            draw
        )
        task_prob[
            j
        ] = float(
            np.mean(
                draw < 0.0
            )
        )

    return {
        **point,
        "macro_ci_low":
            float(
                macro_ci[
                    0
                ]
            ),
        "macro_ci_high":
            float(
                macro_ci[
                    1
                ]
            ),
        "macro_p":
            tail_p(
                finite_macro
            ),
        "macro_probability_info_better":
            float(
                np.mean(
                    finite_macro
                    < 0.0
                )
            ),
        "task_ci_low":
            task_ci_low,
        "task_ci_high":
            task_ci_high,
        "task_p":
            task_p,
        "task_probability_info_better":
            task_prob,
        "valid_bootstrap_draws":
            int(
                len(
                    finite_macro
                )
            ),
    }


def build_pair_arrays(
    long_df: pd.DataFrame,
    *,
    base_model: str,
    info_model: str,
    station_universe: list[str],
):
    """
    Convert Stage2-4C long sufficient statistics into the exact
    station x task matrices required by Program24-style bootstrap.

    A station is retained even if it contributes zero valid labels
    to all 15 tasks in this stratum.  This matches Program24's
    station-level cluster resampling universe.
    """
    sub = (
        long_df.loc[
            long_df[
                "model"
            ].isin(
                [
                    base_model,
                    info_model,
                ]
            )
        ]
        .copy()
    )

    if sub.empty:
        raise RuntimeError(
            "No station sufficient statistics "
            f"for {base_model} / {info_model}."
        )

    agg = (
        sub.groupby(
            [
                "station_id",
                "task",
                "model",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            sse=(
                "sse",
                "sum",
            ),
            n=(
                "n",
                "sum",
            ),
        )
    )

    idx = pd.MultiIndex.from_product(
        [
            station_universe,
            TASKS,
        ],
        names=[
            "station_id",
            "task",
        ],
    )

    base = (
        agg.loc[
            agg[
                "model"
            ]
            == base_model
        ]
        .set_index(
            [
                "station_id",
                "task",
            ]
        )[
            [
                "sse",
                "n",
            ]
        ]
        .reindex(
            idx,
            fill_value=0.0,
        )
    )

    info = (
        agg.loc[
            agg[
                "model"
            ]
            == info_model
        ]
        .set_index(
            [
                "station_id",
                "task",
            ]
        )[
            [
                "sse",
                "n",
            ]
        ]
        .reindex(
            idx,
            fill_value=0.0,
        )
    )

    n_base = (
        base[
            "n"
        ]
        .to_numpy(
            dtype=np.float64
        )
        .reshape(
            len(
                station_universe
            ),
            len(
                TASKS
            ),
        )
    )

    n_info = (
        info[
            "n"
        ]
        .to_numpy(
            dtype=np.float64
        )
        .reshape(
            len(
                station_universe
            ),
            len(
                TASKS
            ),
        )
    )

    if not np.array_equal(
        n_base,
        n_info,
    ):
        diff = np.abs(
            n_base
            - n_info
        )
        raise RuntimeError(
            "Matched-pair valid-row counts differ "
            f"for {base_model} vs {info_model}; "
            f"max_abs_difference={diff.max()}."
        )

    base_sse = (
        base[
            "sse"
        ]
        .to_numpy(
            dtype=np.float64
        )
        .reshape(
            len(
                station_universe
            ),
            len(
                TASKS
            ),
        )
    )

    info_sse = (
        info[
            "sse"
        ]
        .to_numpy(
            dtype=np.float64
        )
        .reshape(
            len(
                station_universe
            ),
            len(
                TASKS
            ),
        )
    )

    return (
        n_base,
        base_sse,
        info_sse,
    )


def historical_primary_group_counter_map(
    legacy_primary: pd.DataFrame,
):
    """
    Reproduce Program24 analyze_family(groupby(..., sort=False))
    group_counter exactly from the frozen wide station table.
    """
    out = {}
    counter = 0

    grouped = legacy_primary.groupby(
        [
            "age_bin",
            "missing_bin",
        ],
        dropna=False,
        sort=False,
    )

    for key, _ in grouped:
        counter += 1
        if not isinstance(
            key,
            tuple,
        ):
            key = (
                key,
            )
        if any(
            pd.isna(
                x
            )
            for x in key
        ):
            continue
        out[
            (
                str(
                    key[
                        0
                    ]
                ),
                str(
                    key[
                        1
                    ]
                ),
            )
        ] = counter

    return out


def historical_secondary_group_counter_maps(
    legacy_secondary: pd.DataFrame,
):
    out = {}

    for raw_family in (
        P24_SECONDARY_ORDER
    ):
        fam = (
            legacy_secondary.loc[
                legacy_secondary[
                    "family"
                ].astype(
                    str
                )
                == raw_family
            ]
            .copy()
        )

        counter = 0
        cmap = {}

        grouped = fam.groupby(
            [
                "stratum",
            ],
            dropna=False,
            sort=False,
        )

        for key, _ in grouped:
            counter += 1
            if isinstance(
                key,
                tuple,
            ):
                value = key[
                    0
                ]
            else:
                value = key

            if pd.isna(
                value
            ):
                continue

            cmap[
                str(
                    value
                )
            ] = counter

        out[
            canonical_secondary_family(
                raw_family
            )
        ] = {
            "raw_family":
                raw_family,
            "counter_map":
                cmap,
            "family_seed_base":
                (
                    BOOTSTRAP_SEED
                    + 100_000
                    + 10_000
                    * P24_SECONDARY_ORDER.index(
                        raw_family
                    )
                ),
        }

    return out


def load_support_tables():
    xls = pd.ExcelFile(
        STAGE2_4_WORKBOOK
    )

    required = {
        "PRIMARY_SUPPORT",
        "SECONDARY_SUPPORT",
        "PRIMARY_FAMILY_CONTRAST",
        "SECONDARY_FAMILY_CONTRAST",
    }

    missing = (
        required
        - set(
            xls.sheet_names
        )
    )

    if missing:
        raise RuntimeError(
            "Stage2-4C workbook missing sheets: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    return {
        "primary_support":
            pd.read_excel(
                STAGE2_4_WORKBOOK,
                sheet_name="PRIMARY_SUPPORT",
            ),
        "secondary_support":
            pd.read_excel(
                STAGE2_4_WORKBOOK,
                sheet_name="SECONDARY_SUPPORT",
            ),
        "primary_point":
            pd.read_excel(
                STAGE2_4_WORKBOOK,
                sheet_name="PRIMARY_FAMILY_CONTRAST",
            ),
        "secondary_point":
            pd.read_excel(
                STAGE2_4_WORKBOOK,
                sheet_name="SECONDARY_FAMILY_CONTRAST",
            ),
    }


def load_frozen_p24_inference():
    xls = pd.ExcelFile(
        P24_WORKBOOK
    )
    required = {
        "primary_surface_macro",
        "primary_surface_tasks",
        "secondary_macro",
        "secondary_tasks",
    }
    missing = (
        required
        - set(
            xls.sheet_names
        )
    )
    if missing:
        raise RuntimeError(
            "Frozen Program24 workbook missing sheets: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    return {
        "primary_macro":
            pd.read_excel(
                P24_WORKBOOK,
                sheet_name="primary_surface_macro",
            ),
        "primary_tasks":
            pd.read_excel(
                P24_WORKBOOK,
                sheet_name="primary_surface_tasks",
            ),
        "secondary_macro":
            pd.read_excel(
                P24_WORKBOOK,
                sheet_name="secondary_macro",
            ),
        "secondary_tasks":
            pd.read_excel(
                P24_WORKBOOK,
                sheet_name="secondary_tasks",
            ),
    }


def primary_station_universe(
    con,
    age_bin: str,
    missing_bin: str,
):
    df = con.execute(
        f"""
        SELECT DISTINCT
            CAST(
                station_id
                AS VARCHAR
            ) AS station_id
        FROM read_parquet(
            '{qpath(STATE_MAP)}'
        )
        WHERE age_bin = ?
          AND missing_bin = ?
        ORDER BY station_id
        """,
        [
            age_bin,
            missing_bin,
        ],
    ).fetchdf()

    return (
        df[
            "station_id"
        ]
        .astype(str)
        .tolist()
    )


def secondary_station_universe(
    con,
    stratum_name: str,
    bin_label: str,
):
    col_map = {
        "worst_information_delay_hours":
            "delay_bin",
        "stale_indicator_count":
            "stale_bin",
        "max_contiguous_missing_hours":
            "contig_bin",
        "updated_indicator_count":
            "updated_bin",
    }
    col = col_map[
        stratum_name
    ]

    df = con.execute(
        f"""
        SELECT DISTINCT
            CAST(
                station_id
                AS VARCHAR
            ) AS station_id
        FROM read_parquet(
            '{qpath(STATE_MAP)}'
        )
        WHERE "{col}" = ?
        ORDER BY station_id
        """,
        [
            bin_label,
        ],
    ).fetchdf()

    return (
        df[
            "station_id"
        ]
        .astype(str)
        .tolist()
    )


def build_macro_and_task_rows(
    *,
    architecture_family: str,
    base_model: str,
    info_model: str,
    key_dict: dict,
    support_pass: bool,
    sample_count: int,
    station_count: int,
    n_arr: np.ndarray,
    base_sse: np.ndarray,
    info_sse: np.ndarray,
    bootstrap_seed: int,
    apply_bootstrap: bool,
):
    point = (
        point_metrics_from_arrays(
            n_arr,
            base_sse,
            info_sse,
        )
    )

    result = None

    if (
        support_pass
        and apply_bootstrap
    ):
        result = (
            bootstrap_pair_arrays(
                n_arr,
                base_sse,
                info_sse,
                n_bootstrap=BOOTSTRAP_DRAWS,
                seed=bootstrap_seed,
            )
        )

    macro = {
        "architecture_family":
            architecture_family,
        "base_model":
            base_model,
        "info_model":
            info_model,
        **key_dict,
        "station_count":
            int(
                station_count
            ),
        "sample_count":
            int(
                sample_count
            ),
        "minimum_task_valid_rows":
            int(
                point[
                    "total_n"
                ].min()
            ),
        "support_pass":
            bool(
                support_pass
            ),
        "base_macro_nrmse":
            point[
                "base_macro"
            ],
        "info_macro_nrmse":
            point[
                "info_macro"
            ],
        "delta_info_minus_base":
            point[
                "macro_delta"
            ],
        "relative_info_improvement_percent":
            (
                (
                    point[
                        "base_macro"
                    ]
                    - point[
                        "info_macro"
                    ]
                )
                / point[
                    "base_macro"
                ]
                * 100.0
            ),
        "bootstrap_seed":
            (
                int(
                    bootstrap_seed
                )
                if support_pass
                else np.nan
            ),
        "bootstrap_draws":
            (
                BOOTSTRAP_DRAWS
                if support_pass
                else 0
            ),
    }

    if result is not None:
        macro.update(
            {
                "ci95_low":
                    result[
                        "macro_ci_low"
                    ],
                "ci95_high":
                    result[
                        "macro_ci_high"
                    ],
                "bootstrap_two_sided_p":
                    result[
                        "macro_p"
                    ],
                "probability_info_better":
                    result[
                        "macro_probability_info_better"
                    ],
                "ci95_supports_info":
                    bool(
                        result[
                            "macro_ci_high"
                        ]
                        < 0.0
                    ),
                "ci95_supports_base":
                    bool(
                        result[
                            "macro_ci_low"
                        ]
                        > 0.0
                    ),
                "valid_bootstrap_draws":
                    result[
                        "valid_bootstrap_draws"
                    ],
            }
        )
    else:
        macro.update(
            {
                "ci95_low":
                    np.nan,
                "ci95_high":
                    np.nan,
                "bootstrap_two_sided_p":
                    np.nan,
                "probability_info_better":
                    np.nan,
                "ci95_supports_info":
                    False,
                "ci95_supports_base":
                    False,
                "valid_bootstrap_draws":
                    0,
            }
        )

    task_rows = []

    for j, task in enumerate(
        TASKS
    ):
        target, horizon = (
            task_metadata(
                task
            )
        )

        row = {
            "architecture_family":
                architecture_family,
            "base_model":
                base_model,
            "info_model":
                info_model,
            **key_dict,
            "task":
                task,
            "target":
                target,
            "horizon_hours":
                horizon,
            "station_count":
                int(
                    station_count
                ),
            "sample_count":
                int(
                    sample_count
                ),
            "paired_valid_rows":
                int(
                    point[
                        "total_n"
                    ][
                        j
                    ]
                ),
            "support_pass":
                bool(
                    support_pass
                ),
            "base_nrmse":
                float(
                    point[
                        "base_task"
                    ][
                        j
                    ]
                ),
            "info_nrmse":
                float(
                    point[
                        "info_task"
                    ][
                        j
                    ]
                ),
            "delta_info_minus_base":
                float(
                    point[
                        "delta_task"
                    ][
                        j
                    ]
                ),
            "relative_info_improvement_percent":
                float(
                    (
                        point[
                            "base_task"
                        ][
                            j
                        ]
                        - point[
                            "info_task"
                        ][
                            j
                        ]
                    )
                    / point[
                        "base_task"
                    ][
                        j
                    ]
                    * 100.0
                ),
        }

        if result is not None:
            row.update(
                {
                    "ci95_low":
                        float(
                            result[
                                "task_ci_low"
                            ][
                                j
                            ]
                        ),
                    "ci95_high":
                        float(
                            result[
                                "task_ci_high"
                            ][
                                j
                            ]
                        ),
                    "bootstrap_two_sided_p":
                        float(
                            result[
                                "task_p"
                            ][
                                j
                            ]
                        ),
                    "probability_info_better":
                        float(
                            result[
                                "task_probability_info_better"
                            ][
                                j
                            ]
                        ),
                    "ci95_supports_info":
                        bool(
                            result[
                                "task_ci_high"
                            ][
                                j
                            ]
                            < 0.0
                        ),
                    "ci95_supports_base":
                        bool(
                            result[
                                "task_ci_low"
                            ][
                                j
                            ]
                            > 0.0
                        ),
                }
            )
        else:
            row.update(
                {
                    "ci95_low":
                        np.nan,
                    "ci95_high":
                        np.nan,
                    "bootstrap_two_sided_p":
                        np.nan,
                    "probability_info_better":
                        np.nan,
                    "ci95_supports_info":
                        False,
                    "ci95_supports_base":
                        False,
                }
            )

        task_rows.append(
            row
        )

    return (
        macro,
        task_rows,
    )


def convert_frozen_primary_macro(
    df: pd.DataFrame,
):
    out = pd.DataFrame(
        {
            "architecture_family":
                "GRU-D",
            "base_model":
                "GRU-D",
            "info_model":
                "CIS-GRU-D",
            "age_bin":
                df[
                    "age_bin"
                ].astype(str),
            "missing_bin":
                df[
                    "missing_bin"
                ].astype(str),
            "station_count":
                df[
                    "station_count"
                ],
            "sample_count":
                df[
                    "sample_count"
                ],
            "minimum_task_valid_rows":
                df[
                    "minimum_task_valid_rows"
                ],
            "support_pass":
                df[
                    "support_pass"
                ].astype(bool),
            "base_macro_nrmse":
                df[
                    "grud_macro_nrmse"
                ],
            "info_macro_nrmse":
                df[
                    "cis_macro_nrmse"
                ],
            "delta_info_minus_base":
                df[
                    "delta_cis_minus_grud"
                ],
            "relative_info_improvement_percent":
                (
                    -100.0
                    * df[
                        "relative_change_vs_grud"
                    ]
                ),
            "ci95_low":
                df[
                    "ci95_low"
                ],
            "ci95_high":
                df[
                    "ci95_high"
                ],
            "bootstrap_two_sided_p":
                df[
                    "bootstrap_two_sided_p"
                ],
            "probability_info_better":
                df[
                    "probability_cis_better"
                ],
            "ci95_supports_info":
                df[
                    "ci95_supports_cis"
                ].fillna(
                    False
                ).astype(bool),
            "ci95_supports_base":
                df[
                    "ci95_supports_grud"
                ].fillna(
                    False
                ).astype(bool),
            "valid_bootstrap_draws":
                df[
                    "valid_bootstrap_draws"
                ],
            "bootstrap_source":
                "FROZEN_PROGRAM24B_REUSED",
        }
    )
    return out


def convert_frozen_primary_tasks(
    df: pd.DataFrame,
):
    out = pd.DataFrame(
        {
            "architecture_family":
                "GRU-D",
            "base_model":
                "GRU-D",
            "info_model":
                "CIS-GRU-D",
            "age_bin":
                df[
                    "age_bin"
                ].astype(str),
            "missing_bin":
                df[
                    "missing_bin"
                ].astype(str),
            "task":
                df[
                    "task"
                ].astype(str),
            "target":
                df[
                    "target"
                ].astype(str),
            "horizon_hours":
                df[
                    "horizon_hours"
                ],
            "station_count":
                df[
                    "station_count"
                ],
            "sample_count":
                df[
                    "sample_count"
                ],
            "paired_valid_rows":
                df[
                    "paired_valid_rows"
                ],
            "support_pass":
                df[
                    "support_pass"
                ].astype(bool),
            "base_nrmse":
                df[
                    "grud_nrmse"
                ],
            "info_nrmse":
                df[
                    "cis_nrmse"
                ],
            "delta_info_minus_base":
                df[
                    "delta_cis_minus_grud"
                ],
            "relative_info_improvement_percent":
                (
                    -100.0
                    * df[
                        "relative_change_vs_grud"
                    ]
                ),
            "ci95_low":
                df[
                    "ci95_low"
                ],
            "ci95_high":
                df[
                    "ci95_high"
                ],
            "bootstrap_two_sided_p":
                df[
                    "bootstrap_two_sided_p"
                ],
            "probability_info_better":
                df[
                    "probability_cis_better"
                ],
            "ci95_supports_info":
                df[
                    "ci95_supports_cis"
                ].fillna(
                    False
                ).astype(bool),
            "ci95_supports_base":
                df[
                    "ci95_supports_grud"
                ].fillna(
                    False
                ).astype(bool),
            "bootstrap_source":
                "FROZEN_PROGRAM24B_REUSED",
        }
    )
    return out


def convert_frozen_secondary_macro(
    df: pd.DataFrame,
):
    fam = (
        df[
            "family"
        ]
        .astype(str)
        .map(
            canonical_secondary_family
        )
    )

    out = pd.DataFrame(
        {
            "architecture_family":
                "GRU-D",
            "base_model":
                "GRU-D",
            "info_model":
                "CIS-GRU-D",
            "stratum_name":
                fam,
            "bin_label":
                df[
                    "stratum"
                ].astype(str),
            "station_count":
                df[
                    "station_count"
                ],
            "sample_count":
                df[
                    "sample_count"
                ],
            "minimum_task_valid_rows":
                df[
                    "minimum_task_valid_rows"
                ],
            "support_pass":
                df[
                    "support_pass"
                ].astype(bool),
            "base_macro_nrmse":
                df[
                    "grud_macro_nrmse"
                ],
            "info_macro_nrmse":
                df[
                    "cis_macro_nrmse"
                ],
            "delta_info_minus_base":
                df[
                    "delta_cis_minus_grud"
                ],
            "relative_info_improvement_percent":
                (
                    -100.0
                    * df[
                        "relative_change_vs_grud"
                    ]
                ),
            "ci95_low":
                df[
                    "ci95_low"
                ],
            "ci95_high":
                df[
                    "ci95_high"
                ],
            "bootstrap_two_sided_p":
                df[
                    "bootstrap_two_sided_p"
                ],
            "bh_fdr_q":
                df[
                    "bh_fdr_q"
                ],
            "probability_info_better":
                df[
                    "probability_cis_better"
                ],
            "ci95_supports_info":
                df[
                    "ci95_supports_cis"
                ].fillna(
                    False
                ).astype(bool),
            "ci95_supports_base":
                df[
                    "ci95_supports_grud"
                ].fillna(
                    False
                ).astype(bool),
            "bootstrap_source":
                "FROZEN_PROGRAM24B_REUSED",
        }
    )

    out[
        "fdr_significant_0p05"
    ] = (
        out[
            "bh_fdr_q"
        ]
        < FDR_ALPHA
    )

    return out


def convert_frozen_secondary_tasks(
    df: pd.DataFrame,
):
    fam = (
        df[
            "family"
        ]
        .astype(str)
        .map(
            canonical_secondary_family
        )
    )

    out = pd.DataFrame(
        {
            "architecture_family":
                "GRU-D",
            "base_model":
                "GRU-D",
            "info_model":
                "CIS-GRU-D",
            "stratum_name":
                fam,
            "bin_label":
                df[
                    "stratum"
                ].astype(str),
            "task":
                df[
                    "task"
                ].astype(str),
            "target":
                df[
                    "target"
                ].astype(str),
            "horizon_hours":
                df[
                    "horizon_hours"
                ],
            "station_count":
                df[
                    "station_count"
                ],
            "sample_count":
                df[
                    "sample_count"
                ],
            "paired_valid_rows":
                df[
                    "paired_valid_rows"
                ],
            "support_pass":
                df[
                    "support_pass"
                ].astype(bool),
            "base_nrmse":
                df[
                    "grud_nrmse"
                ],
            "info_nrmse":
                df[
                    "cis_nrmse"
                ],
            "delta_info_minus_base":
                df[
                    "delta_cis_minus_grud"
                ],
            "relative_info_improvement_percent":
                (
                    -100.0
                    * df[
                        "relative_change_vs_grud"
                    ]
                ),
            "ci95_low":
                df[
                    "ci95_low"
                ],
            "ci95_high":
                df[
                    "ci95_high"
                ],
            "bootstrap_two_sided_p":
                df[
                    "bootstrap_two_sided_p"
                ],
            "bh_fdr_q":
                df[
                    "bh_fdr_q"
                ],
            "probability_info_better":
                df[
                    "probability_cis_better"
                ],
            "ci95_supports_info":
                df[
                    "ci95_supports_cis"
                ].fillna(
                    False
                ).astype(bool),
            "ci95_supports_base":
                df[
                    "ci95_supports_grud"
                ].fillna(
                    False
                ).astype(bool),
            "bootstrap_source":
                "FROZEN_PROGRAM24B_REUSED",
        }
    )

    out[
        "fdr_significant_0p05"
    ] = (
        out[
            "bh_fdr_q"
        ]
        < FDR_ALPHA
    )

    return out


def apply_secondary_fdr(
    macro_df: pd.DataFrame,
    task_df: pd.DataFrame,
):
    macro_df = (
        macro_df.copy()
    )
    task_df = (
        task_df.copy()
    )

    macro_df[
        "bh_fdr_q"
    ] = np.nan
    task_df[
        "bh_fdr_q"
    ] = np.nan

    for (
        architecture,
        stratum_name,
    ), g in macro_df.groupby(
        [
            "architecture_family",
            "stratum_name",
        ],
        sort=False,
    ):
        eligible_idx = (
            g.index[
                g[
                    "support_pass"
                ]
                & g[
                    "bootstrap_two_sided_p"
                ].notna()
            ]
        )

        if len(
            eligible_idx
        ):
            macro_df.loc[
                eligible_idx,
                "bh_fdr_q",
            ] = bh_fdr(
                macro_df.loc[
                    eligible_idx,
                    "bootstrap_two_sided_p",
                ].to_numpy(
                    dtype=np.float64
                )
            )

    for (
        architecture,
        stratum_name,
    ), g in task_df.groupby(
        [
            "architecture_family",
            "stratum_name",
        ],
        sort=False,
    ):
        eligible_idx = (
            g.index[
                g[
                    "support_pass"
                ]
                & g[
                    "bootstrap_two_sided_p"
                ].notna()
            ]
        )

        if len(
            eligible_idx
        ):
            task_df.loc[
                eligible_idx,
                "bh_fdr_q",
            ] = bh_fdr(
                task_df.loc[
                    eligible_idx,
                    "bootstrap_two_sided_p",
                ].to_numpy(
                    dtype=np.float64
                )
            )

    macro_df[
        "fdr_significant_0p05"
    ] = (
        macro_df[
            "bh_fdr_q"
        ]
        < FDR_ALPHA
    )

    task_df[
        "fdr_significant_0p05"
    ] = (
        task_df[
            "bh_fdr_q"
        ]
        < FDR_ALPHA
    )

    return (
        macro_df,
        task_df,
    )


def max_abs_merge_difference(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    keys: list[str],
    a_col: str,
    b_col: str,
):
    m = a[
        keys
        + [
            a_col
        ]
    ].merge(
        b[
            keys
            + [
                b_col
            ]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if m.empty:
        return float("inf")

    return float(
        np.nanmax(
            np.abs(
                m[
                    a_col
                ].to_numpy(
                    dtype=np.float64
                )
                - m[
                    b_col
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )
    )


def main():
    args = parse_args()
    t0 = time.perf_counter()

    require_paths(
        [
            PRIMARY_STATS,
            SECONDARY_STATS,
            STATE_MAP,
            STAGE2_4_WORKBOOK,
            STAGE2_4_MANIFEST,
            P24_WORKBOOK,
            P24_RUN_INFO,
            P24_PRIMARY_STATS,
            P24_SECONDARY_STATS,
            P24_PROTOCOL,
        ]
    )

    stage2_4_manifest = (
        load_json(
            STAGE2_4_MANIFEST
        )
    )
    p24run = (
        load_json(
            P24_RUN_INFO
        )
    )
    p24protocol = (
        load_json(
            P24_PROTOCOL
        )
    )

    if (
        stage2_4_manifest.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Stage2-4C did not hard-pass."
        )

    if (
        p24run.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Frozen Program24B did not hard-pass."
        )

    inference_cfg = (
        p24protocol[
            "inference"
        ]
    )

    if (
        int(
            inference_cfg[
                "bootstrap_draws"
            ]
        )
        != BOOTSTRAP_DRAWS
    ):
        raise RuntimeError(
            "Frozen Program24 bootstrap draw "
            "count changed."
        )

    if (
        int(
            inference_cfg[
                "bootstrap_seed"
            ]
        )
        != BOOTSTRAP_SEED
    ):
        raise RuntimeError(
            "Frozen Program24 bootstrap seed changed."
        )

    if OUT.exists():
        if not args.overwrite:
            raise FileExistsError(
                "Stage2-4D outputs already exist. "
                "Use --overwrite only for an identical rerun."
            )

        for p in (
            WORKBOOK_OUT,
            VALIDATION_OUT,
            MANIFEST_OUT,
        ):
            if p.exists():
                p.unlink()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    AUDIT.mkdir(
        parents=True,
        exist_ok=True,
    )
    DUCK_TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect()
    con.execute(
        f"SET threads={max(1, int(args.threads))}"
    )
    con.execute(
        f"SET memory_limit='{args.memory_limit}'"
    )
    con.execute(
        f"SET temp_directory='{qpath(DUCK_TEMP)}'"
    )

    print(
        "=" * 124
    )
    print(
        "EMS-V2 Stage2-4D — "
        "NATURAL INFORMATION-STATE "
        "BOOTSTRAP + FDR"
    )
    print(
        "=" * 124
    )
    print(
        "No model inference/training/refit/tuning."
    )
    print(
        "GRU-D family inference = exact frozen Program24B reuse."
    )
    print(
        "LSTM/TCN inference = protocolized cross-architecture "
        "extension of Program24B."
    )
    print(
        "cluster=station_id; "
        f"draws={BOOTSTRAP_DRAWS}; "
        f"seed={BOOTSTRAP_SEED}; "
        "CI=percentile95."
    )

    # -------------------------------------------------------------------------
    # Input audits
    # -------------------------------------------------------------------------
    state_audit = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(
                DISTINCT sample_id
            ) AS unique_samples,
            COUNT(
                DISTINCT station_id
            ) AS stations
        FROM read_parquet(
            '{qpath(STATE_MAP)}'
        )
        """
    ).fetchdf().iloc[0]

    if not (
        int(
            state_audit[
                "rows"
            ]
        )
        == EXPECTED_ROWS
        and int(
            state_audit[
                "unique_samples"
            ]
        )
        == EXPECTED_ROWS
        and int(
            state_audit[
                "stations"
            ]
        )
        == EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Stage2-4 natural-state map contract changed."
        )

    primary_long = (
        pd.read_parquet(
            PRIMARY_STATS
        )
    )
    secondary_long = (
        pd.read_parquet(
            SECONDARY_STATS
        )
    )

    models_primary = set(
        primary_long[
            "model"
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    models_secondary = set(
        secondary_long[
            "model"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    if models_primary != ALL_MODELS:
        raise RuntimeError(
            "Primary six-model contract changed.\n"
            f"Observed={sorted(models_primary)}"
        )

    if models_secondary != ALL_MODELS:
        raise RuntimeError(
            "Secondary six-model contract changed.\n"
            f"Observed={sorted(models_secondary)}"
        )

    support = (
        load_support_tables()
    )
    p24 = (
        load_frozen_p24_inference()
    )

    primary_support = (
        support[
            "primary_support"
        ]
    )
    secondary_support = (
        support[
            "secondary_support"
        ]
    )
    stage2_4_primary_point = (
        support[
            "primary_point"
        ]
    )
    stage2_4_secondary_point = (
        support[
            "secondary_point"
        ]
    )

    if (
        len(
            primary_support
        )
        != 17
        or int(
            primary_support[
                "estimable"
            ].sum()
        )
        != 9
    ):
        raise RuntimeError(
            "Primary support contract changed."
        )

    # -------------------------------------------------------------------------
    # Frozen Program24 seed-counter maps
    # -------------------------------------------------------------------------
    legacy_primary = (
        pd.read_parquet(
            P24_PRIMARY_STATS
        )
    )
    legacy_secondary = (
        pd.read_parquet(
            P24_SECONDARY_STATS
        )
    )

    primary_counter = (
        historical_primary_group_counter_map(
            legacy_primary
        )
    )
    secondary_counter = (
        historical_secondary_group_counter_maps(
            legacy_secondary
        )
    )

    # -------------------------------------------------------------------------
    # Exact frozen GRU-D/CIS-GRU-D inference reuse
    # -------------------------------------------------------------------------
    frozen_primary_macro = (
        convert_frozen_primary_macro(
            p24[
                "primary_macro"
            ]
        )
    )
    frozen_primary_tasks = (
        convert_frozen_primary_tasks(
            p24[
                "primary_tasks"
            ]
        )
    )
    frozen_secondary_macro = (
        convert_frozen_secondary_macro(
            p24[
                "secondary_macro"
            ]
        )
    )
    frozen_secondary_tasks = (
        convert_frozen_secondary_tasks(
            p24[
                "secondary_tasks"
            ]
        )
    )

    print(
        "[1/4] Frozen Program24 GRU-D/CIS-GRU-D inference reused."
    )

    # -------------------------------------------------------------------------
    # LSTM / TCN primary surface inference
    # -------------------------------------------------------------------------
    new_primary_macro_rows = []
    new_primary_task_rows = []

    print(
        "[2/4] Primary surface bootstrap for LSTM/TCN..."
    )

    for architecture in (
        "LSTM",
        "TCN",
    ):
        base_model, info_model = (
            PAIRS[
                architecture
            ]
        )

        for _, srow in (
            primary_support.iterrows()
        ):
            age_bin = str(
                srow[
                    "age_bin"
                ]
            )
            missing_bin = str(
                srow[
                    "missing_bin"
                ]
            )
            support_pass = bool(
                srow[
                    "estimable"
                ]
            )

            key = (
                age_bin,
                missing_bin,
            )

            if key not in primary_counter:
                raise RuntimeError(
                    "Primary group missing from frozen "
                    f"Program24 seed order: {key}"
                )

            group_counter = (
                primary_counter[
                    key
                ]
            )
            seed = (
                BOOTSTRAP_SEED
                + 1009
                * group_counter
            )

            universe = (
                primary_station_universe(
                    con,
                    age_bin,
                    missing_bin,
                )
            )

            g = (
                primary_long.loc[
                    (
                        primary_long[
                            "age_bin"
                        ].astype(str)
                        == age_bin
                    )
                    & (
                        primary_long[
                            "missing_bin"
                        ].astype(str)
                        == missing_bin
                    )
                ]
                .copy()
            )

            (
                n_arr,
                base_sse,
                info_sse,
            ) = build_pair_arrays(
                g,
                base_model=base_model,
                info_model=info_model,
                station_universe=universe,
            )

            macro, tasks = (
                build_macro_and_task_rows(
                    architecture_family=architecture,
                    base_model=base_model,
                    info_model=info_model,
                    key_dict={
                        "age_bin":
                            age_bin,
                        "missing_bin":
                            missing_bin,
                    },
                    support_pass=support_pass,
                    sample_count=int(
                        srow[
                            "samples"
                        ]
                    ),
                    station_count=int(
                        srow[
                            "stations"
                        ]
                    ),
                    n_arr=n_arr,
                    base_sse=base_sse,
                    info_sse=info_sse,
                    bootstrap_seed=seed,
                    apply_bootstrap=True,
                )
            )

            macro[
                "bootstrap_source"
            ] = (
                "PROGRAM24_METHOD_"
                "CROSS_ARCH_EXTENSION"
            )

            for x in tasks:
                x[
                    "bootstrap_source"
                ] = (
                    "PROGRAM24_METHOD_"
                    "CROSS_ARCH_EXTENSION"
                )

            new_primary_macro_rows.append(
                macro
            )
            new_primary_task_rows.extend(
                tasks
            )

        print(
            f"    {architecture} primary done."
        )

    new_primary_macro = pd.DataFrame(
        new_primary_macro_rows
    )
    new_primary_tasks = pd.DataFrame(
        new_primary_task_rows
    )

    primary_macro = pd.concat(
        [
            frozen_primary_macro,
            new_primary_macro,
        ],
        ignore_index=True,
        sort=False,
    )
    primary_tasks = pd.concat(
        [
            frozen_primary_tasks,
            new_primary_tasks,
        ],
        ignore_index=True,
        sort=False,
    )

    # -------------------------------------------------------------------------
    # LSTM / TCN secondary inference
    # -------------------------------------------------------------------------
    new_secondary_macro_rows = []
    new_secondary_task_rows = []

    print(
        "[3/4] Secondary strata bootstrap + FDR for LSTM/TCN..."
    )

    for architecture in (
        "LSTM",
        "TCN",
    ):
        base_model, info_model = (
            PAIRS[
                architecture
            ]
        )

        for stratum_name in (
            SECONDARY_ORDERS
        ):
            fam_support = (
                secondary_support.loc[
                    secondary_support[
                        "stratum_name"
                    ].astype(str)
                    == stratum_name
                ]
                .copy()
            )

            if stratum_name not in secondary_counter:
                raise RuntimeError(
                    "Secondary family missing from frozen "
                    f"Program24 seed order: {stratum_name}"
                )

            counter_info = (
                secondary_counter[
                    stratum_name
                ]
            )

            for _, srow in (
                fam_support.iterrows()
            ):
                bin_label = str(
                    srow[
                        "bin_label"
                    ]
                )
                support_pass = bool(
                    srow[
                        "estimable"
                    ]
                )

                if (
                    bin_label
                    not in counter_info[
                        "counter_map"
                    ]
                ):
                    raise RuntimeError(
                        "Secondary bin missing from frozen "
                        "Program24 seed order: "
                        f"{stratum_name} / {bin_label}"
                    )

                group_counter = (
                    counter_info[
                        "counter_map"
                    ][
                        bin_label
                    ]
                )
                seed = (
                    counter_info[
                        "family_seed_base"
                    ]
                    + 1009
                    * group_counter
                )

                universe = (
                    secondary_station_universe(
                        con,
                        stratum_name,
                        bin_label,
                    )
                )

                g = (
                    secondary_long.loc[
                        (
                            secondary_long[
                                "stratum_name"
                            ].astype(str)
                            == stratum_name
                        )
                        & (
                            secondary_long[
                                "bin_label"
                            ].astype(str)
                            == bin_label
                        )
                    ]
                    .copy()
                )

                (
                    n_arr,
                    base_sse,
                    info_sse,
                ) = build_pair_arrays(
                    g,
                    base_model=base_model,
                    info_model=info_model,
                    station_universe=universe,
                )

                macro, tasks = (
                    build_macro_and_task_rows(
                        architecture_family=architecture,
                        base_model=base_model,
                        info_model=info_model,
                        key_dict={
                            "stratum_name":
                                stratum_name,
                            "bin_label":
                                bin_label,
                        },
                        support_pass=support_pass,
                        sample_count=int(
                            srow[
                                "samples"
                            ]
                        ),
                        station_count=int(
                            srow[
                                "stations"
                            ]
                        ),
                        n_arr=n_arr,
                        base_sse=base_sse,
                        info_sse=info_sse,
                        bootstrap_seed=seed,
                        apply_bootstrap=True,
                    )
                )

                macro[
                    "bootstrap_source"
                ] = (
                    "PROGRAM24_METHOD_"
                    "CROSS_ARCH_EXTENSION"
                )

                for x in tasks:
                    x[
                        "bootstrap_source"
                    ] = (
                        "PROGRAM24_METHOD_"
                        "CROSS_ARCH_EXTENSION"
                    )

                new_secondary_macro_rows.append(
                    macro
                )
                new_secondary_task_rows.extend(
                    tasks
                )

            print(
                f"    {architecture} / {stratum_name} done."
            )

    new_secondary_macro = pd.DataFrame(
        new_secondary_macro_rows
    )
    new_secondary_tasks = pd.DataFrame(
        new_secondary_task_rows
    )

    (
        new_secondary_macro,
        new_secondary_tasks,
    ) = apply_secondary_fdr(
        new_secondary_macro,
        new_secondary_tasks,
    )

    secondary_macro = pd.concat(
        [
            frozen_secondary_macro,
            new_secondary_macro,
        ],
        ignore_index=True,
        sort=False,
    )
    secondary_tasks = pd.concat(
        [
            frozen_secondary_tasks,
            new_secondary_tasks,
        ],
        ignore_index=True,
        sort=False,
    )

    # -------------------------------------------------------------------------
    # Validation against Stage2-4C point estimates + frozen Program24 authority
    # -------------------------------------------------------------------------
    print(
        "[4/4] Hard validation + outputs..."
    )

    point_primary_for_compare = (
        primary_macro[
            [
                "architecture_family",
                "age_bin",
                "missing_bin",
                "delta_info_minus_base",
            ]
        ]
        .rename(
            columns={
                "architecture_family":
                    "family",
                "delta_info_minus_base":
                    "stage2_4d_delta",
            }
        )
    )

    stage2_4_primary_cmp = (
        stage2_4_primary_point[
            [
                "family",
                "age_bin",
                "missing_bin",
                "delta_info_minus_base",
            ]
        ]
        .rename(
            columns={
                "delta_info_minus_base":
                    "stage2_4c_delta",
            }
        )
    )

    primary_cmp = (
        point_primary_for_compare.merge(
            stage2_4_primary_cmp,
            on=[
                "family",
                "age_bin",
                "missing_bin",
            ],
            how="inner",
            validate="one_to_one",
        )
    )
    primary_cmp[
        "abs_difference"
    ] = np.abs(
        primary_cmp[
            "stage2_4d_delta"
        ]
        - primary_cmp[
            "stage2_4c_delta"
        ]
    )

    point_secondary_for_compare = (
        secondary_macro[
            [
                "architecture_family",
                "stratum_name",
                "bin_label",
                "delta_info_minus_base",
            ]
        ]
        .rename(
            columns={
                "architecture_family":
                    "family",
                "delta_info_minus_base":
                    "stage2_4d_delta",
            }
        )
    )

    stage2_4_secondary_cmp = (
        stage2_4_secondary_point[
            [
                "family",
                "stratum_name",
                "bin_label",
                "delta_info_minus_base",
            ]
        ]
        .rename(
            columns={
                "delta_info_minus_base":
                    "stage2_4c_delta",
            }
        )
    )

    secondary_cmp = (
        point_secondary_for_compare.merge(
            stage2_4_secondary_cmp,
            on=[
                "family",
                "stratum_name",
                "bin_label",
            ],
            how="inner",
            validate="one_to_one",
        )
    )
    secondary_cmp[
        "abs_difference"
    ] = np.abs(
        secondary_cmp[
            "stage2_4d_delta"
        ]
        - secondary_cmp[
            "stage2_4c_delta"
        ]
    )

    primary_point_maxdiff = float(
        primary_cmp[
            "abs_difference"
        ].max()
    )
    secondary_point_maxdiff = float(
        secondary_cmp[
            "abs_difference"
        ].max()
    )

    run_best = (
        p24run[
            "result_summary"
        ][
            "strongest_cis_advantage_cell"
        ]
    )

    frozen_best = (
        primary_macro.loc[
            (
                primary_macro[
                    "architecture_family"
                ]
                == "GRU-D"
            )
            & (
                primary_macro[
                    "age_bin"
                ].astype(str)
                == str(
                    run_best[
                        "age_bin"
                    ]
                )
            )
            & (
                primary_macro[
                    "missing_bin"
                ].astype(str)
                == str(
                    run_best[
                        "missing_bin"
                    ]
                )
            )
        ]
        .iloc[
            0
        ]
    )

    grud_best_exact = (
        abs(
            float(
                frozen_best[
                    "delta_info_minus_base"
                ]
            )
            - float(
                run_best[
                    "delta_cis_minus_grud"
                ]
            )
        )
        < 1e-12
        and abs(
            float(
                frozen_best[
                    "ci95_low"
                ]
            )
            - float(
                run_best[
                    "ci95_low"
                ]
            )
        )
        < 1e-12
        and abs(
            float(
                frozen_best[
                    "ci95_high"
                ]
            )
            - float(
                run_best[
                    "ci95_high"
                ]
            )
        )
        < 1e-12
    )

    grud_supported_info = int(
        primary_macro.loc[
            (
                primary_macro[
                    "architecture_family"
                ]
                == "GRU-D"
            )
            & (
                primary_macro[
                    "support_pass"
                ]
            ),
            "ci95_supports_info",
        ].sum()
    )

    grud_supported_base = int(
        primary_macro.loc[
            (
                primary_macro[
                    "architecture_family"
                ]
                == "GRU-D"
            )
            & (
                primary_macro[
                    "support_pass"
                ]
            ),
            "ci95_supports_base",
        ].sum()
    )

    checks = {
        "stage2_4c_hard_pass":
            stage2_4_manifest.get(
                "hard_validation_pass"
            )
            is True,
        "program24_hard_pass":
            p24run.get(
                "hard_validation_pass"
            )
            is True,
        "state_map_rows_exact":
            int(
                state_audit[
                    "rows"
                ]
            )
            == EXPECTED_ROWS,
        "state_map_unique_samples_exact":
            int(
                state_audit[
                    "unique_samples"
                ]
            )
            == EXPECTED_ROWS,
        "state_map_stations_exact":
            int(
                state_audit[
                    "stations"
                ]
            )
            == EXPECTED_STATIONS,
        "bootstrap_draws_5000":
            BOOTSTRAP_DRAWS
            == 5000,
        "bootstrap_seed_2026":
            BOOTSTRAP_SEED
            == 2026,
        "primary_observed_cells_17":
            len(
                primary_support
            )
            == 17,
        "primary_estimable_cells_9":
            int(
                primary_support[
                    "estimable"
                ].sum()
            )
            == 9,
        "primary_three_architectures_present":
            set(
                primary_macro[
                    "architecture_family"
                ].unique()
            )
            == {
                "GRU-D",
                "LSTM",
                "TCN",
            },
        "secondary_three_architectures_present":
            set(
                secondary_macro[
                    "architecture_family"
                ].unique()
            )
            == {
                "GRU-D",
                "LSTM",
                "TCN",
            },
        "primary_point_estimates_reproduce_stage2_4c":
            primary_point_maxdiff
            < 1e-10,
        "secondary_point_estimates_reproduce_stage2_4c":
            secondary_point_maxdiff
            < 1e-10,
        "frozen_grud_strongest_cell_exact_reproduction":
            grud_best_exact,
        "frozen_grud_supported_info_cells_exact_5":
            grud_supported_info
            == int(
                p24run[
                    "result_summary"
                ][
                    "primary_cells_cis_supported_ci95"
                ]
            ),
        "frozen_grud_supported_base_cells_exact_0":
            grud_supported_base
            == int(
                p24run[
                    "result_summary"
                ][
                    "primary_cells_grud_supported_ci95"
                ]
            ),
        "no_model_inference":
            True,
        "no_training":
            True,
        "no_refit":
            True,
        "no_tuning":
            True,
        "natural_observational_analysis_only":
            True,
        "2024_fresh_confirmation_claim_false":
            True,
    }

    hard_pass = all(
        checks.values()
    )

    # -------------------------------------------------------------------------
    # Summaries
    # -------------------------------------------------------------------------
    primary_summary_rows = []

    for architecture in (
        "GRU-D",
        "LSTM",
        "TCN",
    ):
        g = (
            primary_macro.loc[
                (
                    primary_macro[
                        "architecture_family"
                    ]
                    == architecture
                )
                & (
                    primary_macro[
                        "support_pass"
                    ]
                )
            ]
            .copy()
        )

        primary_summary_rows.append(
            {
                "architecture_family":
                    architecture,
                "estimable_cells":
                    len(
                        g
                    ),
                "point_info_better_cells":
                    int(
                        (
                            g[
                                "delta_info_minus_base"
                            ]
                            < 0
                        ).sum()
                    ),
                "point_base_better_cells":
                    int(
                        (
                            g[
                                "delta_info_minus_base"
                            ]
                            > 0
                        ).sum()
                    ),
                "ci95_supports_info_cells":
                    int(
                        g[
                            "ci95_supports_info"
                        ].sum()
                    ),
                "ci95_supports_base_cells":
                    int(
                        g[
                            "ci95_supports_base"
                        ].sum()
                    ),
                "ci95_inconclusive_cells":
                    int(
                        (
                            ~g[
                                "ci95_supports_info"
                            ]
                            & ~g[
                                "ci95_supports_base"
                            ]
                        ).sum()
                    ),
            }
        )

    primary_summary = pd.DataFrame(
        primary_summary_rows
    )

    secondary_summary = (
        secondary_macro.loc[
            secondary_macro[
                "support_pass"
            ]
        ]
        .groupby(
            [
                "architecture_family",
                "stratum_name",
            ],
            as_index=False,
        )
        .agg(
            estimable_bins=(
                "bin_label",
                "size",
            ),
            point_info_better_bins=(
                "delta_info_minus_base",
                lambda x:
                    int(
                        (
                            x < 0
                        ).sum()
                    ),
            ),
            point_base_better_bins=(
                "delta_info_minus_base",
                lambda x:
                    int(
                        (
                            x > 0
                        ).sum()
                    ),
            ),
            fdr_significant_bins=(
                "fdr_significant_0p05",
                "sum",
            ),
        )
    )

    method_df = pd.DataFrame(
        [
            {
                "item":
                    "scientific_role",
                "value":
                    (
                        "POST_HOC_CROSS_ARCHITECTURE_"
                        "NATURAL_INFORMATION_STATE_"
                        "INFERENCE"
                    ),
            },
            {
                "item":
                    "cluster_unit",
                "value":
                    "station_id",
            },
            {
                "item":
                    "bootstrap_draws",
                "value":
                    BOOTSTRAP_DRAWS,
            },
            {
                "item":
                    "bootstrap_seed",
                "value":
                    BOOTSTRAP_SEED,
            },
            {
                "item":
                    "confidence_interval",
                "value":
                    "percentile 95%",
            },
            {
                "item":
                    "primary_multiplicity",
                "value":
                    (
                        "No FDR; cells treated primarily "
                        "as reliability mapping, matching Program24."
                    ),
            },
            {
                "item":
                    "secondary_multiplicity",
                "value":
                    (
                        "BH-FDR within each architecture x "
                        "secondary-stratum family."
                    ),
            },
            {
                "item":
                    "GRUD_inference",
                "value":
                    "Exact frozen Program24B inference reused.",
            },
            {
                "item":
                    "LSTM_TCN_inference",
                "value":
                    (
                        "Protocolized cross-architecture extension "
                        "using the exact Program24 bootstrap algorithm "
                        "and frozen seed schedule."
                    ),
            },
            {
                "item":
                    "interpretation_boundary",
                "value":
                    (
                        "Association between causal information state "
                        "and predictive reliability/model advantage; "
                        "not a causal effect on water quality."
                    ),
            },
            {
                "item":
                    "2024_status",
                "value":
                    (
                        "Post-hoc reliability/mechanism evidence; "
                        "not fresh prospective confirmation."
                    ),
            },
        ]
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
                    ),
            }
            for k, v
            in checks.items()
        ]
    )

    # Sort outputs in frozen scientific order.
    age_rank = {
        x: i
        for i, x
        in enumerate(
            PRIMARY_AGE_ORDER
        )
    }
    missing_rank = {
        x: i
        for i, x
        in enumerate(
            PRIMARY_MISSING_ORDER
        )
    }
    arch_rank = {
        "GRU-D": 0,
        "LSTM": 1,
        "TCN": 2,
    }

    primary_macro[
        "_arch"
    ] = primary_macro[
        "architecture_family"
    ].map(
        arch_rank
    )
    primary_macro[
        "_age"
    ] = primary_macro[
        "age_bin"
    ].map(
        age_rank
    )
    primary_macro[
        "_miss"
    ] = primary_macro[
        "missing_bin"
    ].map(
        missing_rank
    )
    primary_macro = (
        primary_macro.sort_values(
            [
                "_arch",
                "_miss",
                "_age",
            ]
        )
        .drop(
            columns=[
                "_arch",
                "_age",
                "_miss",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    primary_tasks[
        "_arch"
    ] = primary_tasks[
        "architecture_family"
    ].map(
        arch_rank
    )
    primary_tasks[
        "_age"
    ] = primary_tasks[
        "age_bin"
    ].map(
        age_rank
    )
    primary_tasks[
        "_miss"
    ] = primary_tasks[
        "missing_bin"
    ].map(
        missing_rank
    )
    primary_tasks = (
        primary_tasks.sort_values(
            [
                "_arch",
                "_miss",
                "_age",
                "target",
                "horizon_hours",
            ]
        )
        .drop(
            columns=[
                "_arch",
                "_age",
                "_miss",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    sec_family_rank = {
        x: i
        for i, x
        in enumerate(
            SECONDARY_ORDERS
        )
    }

    def secondary_bin_rank(
        row,
    ):
        return (
            SECONDARY_ORDERS[
                row[
                    "stratum_name"
                ]
            ].index(
                row[
                    "bin_label"
                ]
            )
        )

    secondary_macro[
        "_arch"
    ] = secondary_macro[
        "architecture_family"
    ].map(
        arch_rank
    )
    secondary_macro[
        "_family"
    ] = secondary_macro[
        "stratum_name"
    ].map(
        sec_family_rank
    )
    secondary_macro[
        "_bin"
    ] = secondary_macro.apply(
        secondary_bin_rank,
        axis=1,
    )
    secondary_macro = (
        secondary_macro.sort_values(
            [
                "_arch",
                "_family",
                "_bin",
            ]
        )
        .drop(
            columns=[
                "_arch",
                "_family",
                "_bin",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    secondary_tasks[
        "_arch"
    ] = secondary_tasks[
        "architecture_family"
    ].map(
        arch_rank
    )
    secondary_tasks[
        "_family"
    ] = secondary_tasks[
        "stratum_name"
    ].map(
        sec_family_rank
    )
    secondary_tasks[
        "_bin"
    ] = secondary_tasks.apply(
        secondary_bin_rank,
        axis=1,
    )
    secondary_tasks = (
        secondary_tasks.sort_values(
            [
                "_arch",
                "_family",
                "_bin",
                "target",
                "horizon_hours",
            ]
        )
        .drop(
            columns=[
                "_arch",
                "_family",
                "_bin",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # -------------------------------------------------------------------------
    # Write outputs
    # -------------------------------------------------------------------------
    with pd.ExcelWriter(
        WORKBOOK_OUT,
        engine="openpyxl",
    ) as writer:
        primary_macro.to_excel(
            writer,
            sheet_name="PRIMARY_INFERENCE",
            index=False,
        )
        primary_tasks.to_excel(
            writer,
            sheet_name="PRIMARY_TASK_INFERENCE",
            index=False,
        )
        secondary_macro.to_excel(
            writer,
            sheet_name="SECONDARY_INFERENCE",
            index=False,
        )
        secondary_tasks.to_excel(
            writer,
            sheet_name="SECONDARY_TASK_INFERENCE",
            index=False,
        )
        primary_summary.to_excel(
            writer,
            sheet_name="PRIMARY_SUMMARY",
            index=False,
        )
        secondary_summary.to_excel(
            writer,
            sheet_name="SECONDARY_SUMMARY",
            index=False,
        )
        primary_cmp.to_excel(
            writer,
            sheet_name="POINT_REPRO_PRIMARY",
            index=False,
        )
        secondary_cmp.to_excel(
            writer,
            sheet_name="POINT_REPRO_SECONDARY",
            index=False,
        )
        method_df.to_excel(
            writer,
            sheet_name="METHOD",
            index=False,
        )
        validation_df.to_excel(
            writer,
            sheet_name="HARD_GATE",
            index=False,
        )

    with pd.ExcelWriter(
        VALIDATION_OUT,
        engine="openpyxl",
    ) as writer:
        validation_df.to_excel(
            writer,
            sheet_name="HARD_GATE",
            index=False,
        )
        primary_summary.to_excel(
            writer,
            sheet_name="PRIMARY_SUMMARY",
            index=False,
        )
        secondary_summary.to_excel(
            writer,
            sheet_name="SECONDARY_SUMMARY",
            index=False,
        )

    manifest = {
        "version":
            VERSION,
        "completed_at":
            datetime.now()
            .astimezone()
            .isoformat(
                timespec="seconds"
            ),
        "scientific_role":
            (
                "POST_HOC_CROSS_ARCHITECTURE_"
                "NATURAL_INFORMATION_STATE_INFERENCE"
            ),
        "input_stage2_4c_hard_pass":
            True,
        "program24_authority_reused":
            True,
        "inference": {
            "cluster_unit":
                "station_id",
            "bootstrap_draws":
                BOOTSTRAP_DRAWS,
            "bootstrap_seed":
                BOOTSTRAP_SEED,
            "confidence_interval":
                "percentile_95pct",
            "primary_multiple_testing":
                (
                    "none; reliability mapping, "
                    "matching frozen Program24"
                ),
            "secondary_multiple_testing":
                (
                    "BH-FDR within each "
                    "architecture x secondary family"
                ),
            "fdr_alpha":
                FDR_ALPHA,
        },
        "architecture_pairs":
            {
                k: {
                    "base":
                        v[
                            0
                        ],
                    "info":
                        v[
                            1
                        ],
                }
                for k, v
                in PAIRS.items()
            },
        "GRUD_inference_source":
            "frozen Program24B workbook",
        "LSTM_TCN_inference_source":
            (
                "Stage2-4C station sufficient stats "
                "+ exact Program24 bootstrap algorithm"
            ),
        "point_reproduction": {
            "primary_max_abs_difference":
                primary_point_maxdiff,
            "secondary_max_abs_difference":
                secondary_point_maxdiff,
        },
        "hard_validation":
            checks,
        "hard_validation_pass":
            hard_pass,
        "no_model_inference":
            True,
        "no_training":
            True,
        "no_refit":
            True,
        "no_tuning":
            True,
        "interpretation_boundary": {
            "allowed":
                (
                    "association between causal information "
                    "state and predictive reliability / "
                    "matched-model advantage"
                ),
            "not_allowed":
                (
                    "causal effect of missingness or delay "
                    "on the underlying water-quality process"
                ),
            "2024_status":
                (
                    "post-hoc reliability/mechanism evidence; "
                    "not fresh confirmation"
                ),
        },
        "outputs": {
            "workbook":
                str(
                    WORKBOOK_OUT
                ),
            "validation":
                str(
                    VALIDATION_OUT
                ),
            "manifest":
                str(
                    MANIFEST_OUT
                ),
        },
        "elapsed_minutes":
            (
                time.perf_counter()
                - t0
            )
            / 60.0,
    }

    write_json(
        MANIFEST_OUT,
        manifest,
    )

    con.close()

    print()
    print(
        "=" * 124
    )
    print(
        "Stage2-4D RESULT"
    )
    print(
        "=" * 124
    )
    print(
        "hard_validation_pass =",
        hard_pass,
    )
    print()
    print(
        "PRIMARY SUMMARY"
    )
    print(
        primary_summary.to_string(
            index=False
        )
    )
    print()
    print(
        "SECONDARY FDR SUMMARY"
    )
    print(
        secondary_summary.to_string(
            index=False
        )
    )
    print()
    print(
        "Point reproduction max abs difference:"
    )
    print(
        "  primary   =",
        f"{primary_point_maxdiff:.3e}",
    )
    print(
        "  secondary =",
        f"{secondary_point_maxdiff:.3e}",
    )
    print()
    print(
        "Workbook =",
        WORKBOOK_OUT,
    )
    print(
        "Manifest =",
        MANIFEST_OUT,
    )
    print(
        "Elapsed =",
        f"{(time.perf_counter()-t0)/60.0:.2f} min",
    )
    print(
        "=" * 124
    )

    if not hard_pass:
        raise RuntimeError(
            "Stage2-4D HARD VALIDATION FAILED"
        )


if __name__ == "__main__":
    main()
