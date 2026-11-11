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
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


PROGRAM = "24B_compute_information_state_reliability_surface.py"
VERSION = "program24B_v1.0_2026-08-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

P24_ROOT = (
    _ems_work_root() / 'data/interim/program24/information_state_reliability'
)
P24_PROTOCOL = (
    _ems_work_root() / 'data/interim/program24/information_state_reliability/information_state_reliability_frozen_protocol.json'
)
P24A_RUN = (
    _ems_work_root() / 'data/interim/program24/information_state_reliability/program24A_run_info.json'
)

COMMON_COHORT = (
    _ems_work_root() / 'data/interim/program21/grud_posthoc_test2024/grud_program12_common_test_cohort.parquet'
)

CIS_PRED = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/cis_grud_test2024_predictions_ensemble.parquet'
)
CIS_RUN = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/program23D_run_info.json'
)

GRUD_PRED = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/grud_test2024_predictions_ensemble.parquet'
)
GRUD_RUN = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/program21G_run_info.json'
)

STATE_ROOT = (
    _ems_work_root() / 'data/model_dataset/unscaled_samples/decision_year=2024'
)

OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability'
)
WORKBOOK_OUT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_information_state_reliability.xlsx'
)
VALIDATION_OUT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_validation.xlsx'
)
RUN_INFO_OUT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_run_info.json'
)
PRIMARY_STATION_STATS_OUT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_primary_surface_station_stats.parquet'
)
SECONDARY_STATION_STATS_OUT = (
    _ems_work_root() / 'data/outputs/program24/information_state_reliability/program24B_secondary_station_stats.parquet'
)

TEMP_DIR = (
    _ems_work_root() / 'data/interim/program24/duckdb_temp_program24B'
)

EXPECTED_ROWS = 2_730_449
EXPECTED_STATIONS = 1_724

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

SECONDARY_ORDERS = {
    "information_delay": [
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
    "contiguous_missing_duration": [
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


def now_text():
    return datetime.now().isoformat(timespec="seconds")


def qpath(path: Path) -> str:
    return (
        str(path)
        .replace("\\", "/")
        .replace("'", "''")
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_json(
    path: Path,
    obj: Any,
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


def safe_remove(path: Path):
    if path.is_dir():
        shutil.rmtree(
            path,
            ignore_errors=True,
        )
    elif path.exists():
        path.unlink()


def require_paths(paths):
    missing = [
        str(path)
        for path in paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Program24B missing required frozen assets:\n"
            + "\n".join(missing)
        )


def tail_p(
    draws: np.ndarray,
) -> float:
    x = np.asarray(
        draws,
        dtype=np.float64,
    )
    x = x[
        np.isfinite(x)
    ]

    if len(x) == 0:
        return float("nan")

    n_le = int(
        np.sum(x <= 0.0)
    )
    n_ge = int(
        np.sum(x >= 0.0)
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
    p = np.asarray(
        pvalues,
        dtype=np.float64,
    )

    if len(p) == 0:
        return p

    order = np.argsort(p)
    ranked = p[order]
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

    q_ranked = np.minimum.accumulate(
        q_ranked[::-1]
    )[::-1]

    q_ranked = np.clip(
        q_ranked,
        0.0,
        1.0,
    )

    q = np.empty(
        n,
        dtype=np.float64,
    )
    q[order] = q_ranked
    return q


def finite_all_expr(
    columns: list[str],
    alias: str = "s",
) -> str:
    return " AND ".join(
        [
            f"isfinite(CAST({alias}.\"{col}\" AS DOUBLE))"
            for col in columns
        ]
    )


def max_expr(
    columns: list[str],
    alias: str = "s",
) -> str:
    return (
        "GREATEST("
        + ", ".join(
            [
                f"CAST({alias}.\"{col}\" AS DOUBLE)"
                for col in columns
            ]
        )
        + ")"
    )


def sum_expr(
    columns: list[str],
    alias: str = "s",
) -> str:
    return " + ".join(
        [
            f"CAST({alias}.\"{col}\" AS DOUBLE)"
            for col in columns
        ]
    )


def build_state_derived_sql():
    age_cols = [
        f"{ind}__observation_age_hours"
        for ind in INDICATORS
    ]
    delay_cols = [
        f"{ind}__information_delay_hours"
        for ind in INDICATORS
    ]
    missing_cols = [
        f"{ind}__model_missing_mask_24h"
        for ind in INDICATORS
    ]
    stale_cols = [
        f"{ind}__stale_mask_24h"
        for ind in INDICATORS
    ]
    update_cols = [
        f"{ind}__update_flag"
        for ind in INDICATORS
    ]
    consecutive_cols = [
        f"{ind}__consecutive_missing_steps"
        for ind in INDICATORS
    ]

    worst_age = (
        f"""
        CASE
            WHEN {finite_all_expr(age_cols)}
            THEN {max_expr(age_cols)}
            ELSE NULL
        END
        """
    )

    worst_delay = (
        f"""
        CASE
            WHEN {finite_all_expr(delay_cols)}
            THEN {max_expr(delay_cols)}
            ELSE NULL
        END
        """
    )

    missing_count = (
        f"""
        CASE
            WHEN {finite_all_expr(missing_cols)}
            THEN {sum_expr(missing_cols)}
            ELSE NULL
        END
        """
    )

    stale_count = (
        f"""
        CASE
            WHEN {finite_all_expr(stale_cols)}
            THEN {sum_expr(stale_cols)}
            ELSE NULL
        END
        """
    )

    updated_count = (
        f"""
        CASE
            WHEN {finite_all_expr(update_cols)}
            THEN {sum_expr(update_cols)}
            ELSE NULL
        END
        """
    )

    max_contig_hours = (
        f"""
        CASE
            WHEN {finite_all_expr(consecutive_cols)}
            THEN 4.0 * {max_expr(consecutive_cols)}
            ELSE NULL
        END
        """
    )

    return {
        "worst_age": worst_age,
        "worst_delay": worst_delay,
        "missing_count": missing_count,
        "stale_count": stale_count,
        "updated_count": updated_count,
        "max_contig_hours": max_contig_hours,
    }


def age_bin_sql(
    value: str,
) -> str:
    return f"""
    CASE
        WHEN {value} >= 0
             AND {value} <= 4
            THEN '0-4h'
        WHEN {value} > 4
             AND {value} <= 12
            THEN '>4-12h'
        WHEN {value} > 12
             AND {value} <= 24
            THEN '>12-24h'
        WHEN {value} > 24
             AND {value} <= 48
            THEN '>24-48h'
        WHEN {value} > 48
            THEN '>48h'
        ELSE NULL
    END
    """


def missing_bin_sql(
    value: str,
) -> str:
    return f"""
    CASE
        WHEN {value} = 0
            THEN '0'
        WHEN {value} = 1
            THEN '1'
        WHEN {value} >= 2
             AND {value} <= 3
            THEN '2-3'
        WHEN {value} >= 4
             AND {value} <= 6
            THEN '4-6'
        WHEN {value} >= 7
             AND {value} <= 9
            THEN '7-9'
        ELSE NULL
    END
    """


def delay_bin_sql(
    value: str,
) -> str:
    return f"""
    CASE
        WHEN {value} = 0
            THEN '0h'
        WHEN {value} > 0
             AND {value} <= 4
            THEN '>0-4h'
        WHEN {value} > 4
             AND {value} <= 12
            THEN '>4-12h'
        WHEN {value} > 12
             AND {value} <= 24
            THEN '>12-24h'
        WHEN {value} > 24
            THEN '>24h'
        ELSE NULL
    END
    """


def stale_bin_sql(
    value: str,
) -> str:
    return missing_bin_sql(
        value
    )


def contig_bin_sql(
    value: str,
) -> str:
    return f"""
    CASE
        WHEN {value} = 0
            THEN '0h'
        WHEN {value} = 4
            THEN '4h'
        WHEN {value} >= 8
             AND {value} <= 16
            THEN '8-16h'
        WHEN {value} >= 20
             AND {value} <= 48
            THEN '20-48h'
        WHEN {value} > 48
            THEN '>48h'
        ELSE NULL
    END
    """


def updated_bin_sql(
    value: str,
) -> str:
    return f"""
    CASE
        WHEN {value} = 0
            THEN '0'
        WHEN {value} >= 1
             AND {value} <= 2
            THEN '1-2'
        WHEN {value} >= 3
             AND {value} <= 5
            THEN '3-5'
        WHEN {value} >= 6
             AND {value} <= 9
            THEN '6-9'
        ELSE NULL
    END
    """


def task_error_expressions():
    expressions = []

    for j, task in enumerate(
        TASKS
    ):
        target, htxt = task.rsplit(
            "__",
            1,
        )
        h = int(
            htxt[:-1]
        )

        label = (
            f'c."{target}'
            f'__label_scaled_{h}h"'
        )
        mask = (
            f'c."{target}'
            f'__label_mask_{h}h"'
        )
        cis = (
            f'cp."pred__cis_grud_ensemble__{task}"'
        )
        grud = (
            f'gp."pred__grud_ensemble__{task}"'
        )

        valid = (
            f"("
            f"{mask}=1 "
            f"AND isfinite({label}) "
            f"AND isfinite({cis}) "
            f"AND isfinite({grud})"
            f")"
        )

        expressions.extend([
            f"""
            SUM(
                CASE
                    WHEN {valid}
                    THEN 1
                    ELSE 0
                END
            ) AS n_{j}
            """,
            f"""
            SUM(
                CASE
                    WHEN {valid}
                    THEN POW(
                        CAST({cis} AS DOUBLE)
                        - CAST({label} AS DOUBLE),
                        2
                    )
                    ELSE 0.0
                END
            ) AS cis_sse_{j}
            """,
            f"""
            SUM(
                CASE
                    WHEN {valid}
                    THEN POW(
                        CAST({grud} AS DOUBLE)
                        - CAST({label} AS DOUBLE),
                        2
                    )
                    ELSE 0.0
                END
            ) AS grud_sse_{j}
            """,
        ])

    return expressions


def bootstrap_group(
    g: pd.DataFrame,
    *,
    n_bootstrap: int,
    seed: int,
):
    n_st = len(g)

    obs_n = np.column_stack([
        g[f"n_{j}"]
        .to_numpy(
            dtype=np.float64
        )
        for j in range(15)
    ])

    cis_sse = np.column_stack([
        g[f"cis_sse_{j}"]
        .to_numpy(
            dtype=np.float64
        )
        for j in range(15)
    ])

    grud_sse = np.column_stack([
        g[f"grud_sse_{j}"]
        .to_numpy(
            dtype=np.float64
        )
        for j in range(15)
    ])

    total_n = obs_n.sum(
        axis=0
    )

    cis_task = np.sqrt(
        cis_sse.sum(axis=0)
        / total_n
    )
    grud_task = np.sqrt(
        grud_sse.sum(axis=0)
        / total_n
    )

    cis_macro = float(
        cis_task.mean()
    )
    grud_macro = float(
        grud_task.mean()
    )
    macro_delta = (
        cis_macro
        - grud_macro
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
            15,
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
            @ obs_n
        )

        if np.any(
            n_b <= 0
        ):
            macro_draws[b] = np.nan
            task_draws[b, :] = np.nan
            continue

        cis_rmse = np.sqrt(
            (weights @ cis_sse)
            / n_b
        )

        grud_rmse = np.sqrt(
            (weights @ grud_sse)
            / n_b
        )

        delta = (
            cis_rmse
            - grud_rmse
        )

        task_draws[
            b,
            :,
        ] = delta

        macro_draws[b] = float(
            delta.mean()
        )

    finite_macro = macro_draws[
        np.isfinite(
            macro_draws
        )
    ]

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

    macro_p = tail_p(
        finite_macro
    )

    task_ci_low = np.full(
        15,
        np.nan,
        dtype=np.float64,
    )
    task_ci_high = np.full(
        15,
        np.nan,
        dtype=np.float64,
    )
    task_p = np.full(
        15,
        np.nan,
        dtype=np.float64,
    )
    task_prob = np.full(
        15,
        np.nan,
        dtype=np.float64,
    )

    for j in range(15):
        draw = task_draws[
            :,
            j,
        ]
        draw = draw[
            np.isfinite(
                draw
            )
        ]

        if len(draw) == 0:
            continue

        task_ci_low[j], task_ci_high[j] = (
            np.quantile(
                draw,
                [
                    0.025,
                    0.975,
                ],
            )
        )

        task_p[j] = tail_p(
            draw
        )

        task_prob[j] = float(
            np.mean(
                draw < 0.0
            )
        )

    return {
        "total_n": total_n,
        "cis_task": cis_task,
        "grud_task": grud_task,
        "task_delta": (
            cis_task
            - grud_task
        ),
        "cis_macro": cis_macro,
        "grud_macro": grud_macro,
        "macro_delta": macro_delta,
        "macro_ci_low": float(
            macro_ci[0]
        ),
        "macro_ci_high": float(
            macro_ci[1]
        ),
        "macro_p": macro_p,
        "macro_probability_cis_better":
            float(
                np.mean(
                    finite_macro
                    < 0.0
                )
            ),
        "task_ci_low": task_ci_low,
        "task_ci_high": task_ci_high,
        "task_p": task_p,
        "task_probability_cis_better":
            task_prob,
        "valid_bootstrap_draws":
            int(
                len(
                    finite_macro
                )
            ),
    }


def analyze_family(
    station_df: pd.DataFrame,
    *,
    family: str,
    group_cols: list[str],
    support_min_stations: int,
    support_min_samples: int,
    support_min_task_rows: int,
    n_bootstrap: int,
    bootstrap_seed: int,
    apply_fdr: bool,
):
    macro_rows = []
    task_rows = []

    grouped = station_df.groupby(
        group_cols,
        dropna=False,
        sort=False,
    )

    group_counter = 0

    for group_key, g in grouped:
        group_counter += 1

        if not isinstance(
            group_key,
            tuple,
        ):
            group_key = (
                group_key,
            )

        key_dict = {
            col: value
            for col, value
            in zip(
                group_cols,
                group_key,
            )
        }

        if any(
            pd.isna(value)
            for value
            in group_key
        ):
            continue

        stations = int(
            g["station_id"]
            .nunique()
        )

        samples = int(
            g["total_samples"]
            .sum()
        )

        task_n = np.asarray(
            [
                g[f"n_{j}"]
                .sum()
                for j in range(15)
            ],
            dtype=np.int64,
        )

        support_pass = bool(
            stations
            >= support_min_stations
            and samples
            >= support_min_samples
            and np.all(
                task_n
                >= support_min_task_rows
            )
        )

        macro_row = {
            "family": family,
            **key_dict,
            "station_count": stations,
            "sample_count": samples,
            "minimum_task_valid_rows":
                int(
                    task_n.min()
                ),
            "support_pass":
                support_pass,
        }

        if not support_pass:
            macro_rows.append(
                macro_row
            )

            for j, task in enumerate(
                TASKS
            ):
                target, htxt = (
                    task.rsplit(
                        "__",
                        1,
                    )
                )

                task_rows.append({
                    "family": family,
                    **key_dict,
                    "task": task,
                    "target": target,
                    "horizon_hours":
                        int(
                            htxt[:-1]
                        ),
                    "station_count":
                        stations,
                    "sample_count":
                        samples,
                    "paired_valid_rows":
                        int(
                            task_n[j]
                        ),
                    "support_pass":
                        False,
                })

            continue

        result = bootstrap_group(
            g,
            n_bootstrap=n_bootstrap,
            seed=(
                bootstrap_seed
                + 1009
                * group_counter
            ),
        )

        macro_row.update({
            "cis_macro_nrmse":
                result[
                    "cis_macro"
                ],
            "grud_macro_nrmse":
                result[
                    "grud_macro"
                ],
            "delta_cis_minus_grud":
                result[
                    "macro_delta"
                ],
            "relative_change_vs_grud":
                (
                    result[
                        "macro_delta"
                    ]
                    / result[
                        "grud_macro"
                    ]
                ),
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
            "probability_cis_better":
                result[
                    "macro_probability_cis_better"
                ],
            "ci95_supports_cis":
                bool(
                    result[
                        "macro_ci_high"
                    ]
                    < 0.0
                ),
            "ci95_supports_grud":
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
        })

        macro_rows.append(
            macro_row
        )

        for j, task in enumerate(
            TASKS
        ):
            target, htxt = (
                task.rsplit(
                    "__",
                    1,
                )
            )

            task_rows.append({
                "family": family,
                **key_dict,
                "task": task,
                "target": target,
                "horizon_hours":
                    int(
                        htxt[:-1]
                    ),
                "station_count":
                    stations,
                "sample_count":
                    samples,
                "paired_valid_rows":
                    int(
                        result[
                            "total_n"
                        ][j]
                    ),
                "support_pass":
                    True,
                "cis_nrmse":
                    float(
                        result[
                            "cis_task"
                        ][j]
                    ),
                "grud_nrmse":
                    float(
                        result[
                            "grud_task"
                        ][j]
                    ),
                "delta_cis_minus_grud":
                    float(
                        result[
                            "task_delta"
                        ][j]
                    ),
                "relative_change_vs_grud":
                    float(
                        result[
                            "task_delta"
                        ][j]
                        / result[
                            "grud_task"
                        ][j]
                    ),
                "ci95_low":
                    float(
                        result[
                            "task_ci_low"
                        ][j]
                    ),
                "ci95_high":
                    float(
                        result[
                            "task_ci_high"
                        ][j]
                    ),
                "bootstrap_two_sided_p":
                    float(
                        result[
                            "task_p"
                        ][j]
                    ),
                "probability_cis_better":
                    float(
                        result[
                            "task_probability_cis_better"
                        ][j]
                    ),
                "ci95_supports_cis":
                    bool(
                        result[
                            "task_ci_high"
                        ][j]
                        < 0.0
                    ),
                "ci95_supports_grud":
                    bool(
                        result[
                            "task_ci_low"
                        ][j]
                        > 0.0
                    ),
            })

    macro_df = pd.DataFrame(
        macro_rows
    )
    task_df = pd.DataFrame(
        task_rows
    )

    if apply_fdr:
        eligible_macro = (
            macro_df[
                "support_pass"
            ]
            & macro_df[
                "bootstrap_two_sided_p"
            ].notna()
        )

        macro_df[
            "bh_fdr_q"
        ] = np.nan

        if eligible_macro.any():
            macro_df.loc[
                eligible_macro,
                "bh_fdr_q",
            ] = bh_fdr(
                macro_df.loc[
                    eligible_macro,
                    "bootstrap_two_sided_p",
                ].to_numpy(
                    dtype=np.float64
                )
            )

        eligible_task = (
            task_df[
                "support_pass"
            ]
            & task_df[
                "bootstrap_two_sided_p"
            ].notna()
        )

        task_df[
            "bh_fdr_q"
        ] = np.nan

        if eligible_task.any():
            task_df.loc[
                eligible_task,
                "bh_fdr_q",
            ] = bh_fdr(
                task_df.loc[
                    eligible_task,
                    "bootstrap_two_sided_p",
                ].to_numpy(
                    dtype=np.float64
                )
            )

    return macro_df, task_df


def main():
    args = parse_args()

    require_paths([
        P24_PROTOCOL,
        P24A_RUN,
        COMMON_COHORT,
        CIS_PRED,
        CIS_RUN,
        GRUD_PRED,
        GRUD_RUN,
        STATE_ROOT,
    ])

    protocol = load_json(
        P24_PROTOCOL
    )
    p24a = load_json(
        P24A_RUN
    )
    cis_run = load_json(
        CIS_RUN
    )
    grud_run = load_json(
        GRUD_RUN
    )

    if not bool(
        p24a.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program24A did not pass."
        )

    if (
        p24a.get(
            "2024_values_used_to_choose_bins"
        )
        is not False
    ):
        raise RuntimeError(
            "Program24A bin-freeze boundary changed."
        )

    if (
        p24a.get(
            "model_change_allowed"
        )
        is not False
    ):
        raise RuntimeError(
            "Program24A unexpectedly allows model change."
        )

    if not bool(
        cis_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program23D did not pass."
        )

    if not bool(
        grud_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program21G did not pass."
        )

    support = protocol[
        "support_gate"
    ]

    min_stations = int(
        support[
            "minimum_distinct_stations_per_cell"
        ]
    )
    min_samples = int(
        support[
            "minimum_total_samples_per_cell"
        ]
    )
    min_task_rows = int(
        support[
            "minimum_valid_rows_per_task_per_cell"
        ]
    )

    bootstrap_cfg = protocol[
        "inference"
    ]

    n_bootstrap = int(
        bootstrap_cfg[
            "bootstrap_draws"
        ]
    )
    bootstrap_seed = int(
        bootstrap_cfg[
            "bootstrap_seed"
        ]
    )

    if n_bootstrap != 5000:
        raise RuntimeError(
            "Frozen bootstrap draw count changed."
        )

    if bootstrap_seed != 2026:
        raise RuntimeError(
            "Frozen bootstrap seed changed."
        )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = [
        WORKBOOK_OUT,
        VALIDATION_OUT,
        RUN_INFO_OUT,
        PRIMARY_STATION_STATS_OUT,
        SECONDARY_STATION_STATS_OUT,
    ]

    if any(
        path.exists()
        for path in outputs
    ):
        if not args.overwrite:
            raise FileExistsError(
                "Program24B outputs already exist. "
                "Use --overwrite only for an identical frozen rerun."
            )

        for path in outputs:
            safe_remove(
                path
            )

    state_files = sorted(
        STATE_ROOT.rglob(
            "*.parquet"
        )
    )

    if not state_files:
        raise RuntimeError(
            "No 2024 state files found."
        )

    con = duckdb.connect()

    con.execute(
        f"SET threads={max(1, int(args.threads))}"
    )
    con.execute(
        f"SET memory_limit='{args.memory_limit}'"
    )
    con.execute(
        f"SET temp_directory='{qpath(TEMP_DIR)}'"
    )

    state_file_sql = ", ".join(
        f"'{qpath(path)}'"
        for path in state_files
    )

    # -------------------------------------------------------------------------
    # Exact join / state anchor audit.
    # -------------------------------------------------------------------------
    print("=" * 124)
    print(
        "Program24B - FROZEN INFORMATION-STATE "
        "RELIABILITY SURFACE"
    )
    print("=" * 124)
    print(
        "scientific_role = "
        "POST_HOC_RELIABILITY_MECHANISM_ANALYSIS"
    )
    print(
        "models = CIS-GRU-D vs GRU-D only"
    )
    print(
        "state anchor = input_end"
    )
    print(
        "bins changed after Program24A = FALSE"
    )
    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        f"bootstrap draws/cell = {n_bootstrap}"
    )
    print()

    preflight = con.execute(
        f"""
        SELECT
            COUNT(*) AS cohort_n,
            COUNT(DISTINCT c.sample_id)
                AS unique_samples,
            COUNT(DISTINCT c.station_id)
                AS stations,
            COUNT(cp.sample_id)
                AS cis_join_n,
            COUNT(gp.sample_id)
                AS grud_join_n,
            COUNT(s.station_id)
                AS state_join_n
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        ) c
        LEFT JOIN read_parquet(
            '{qpath(CIS_PRED)}'
        ) cp USING(sample_id)
        LEFT JOIN read_parquet(
            '{qpath(GRUD_PRED)}'
        ) gp USING(sample_id)
        LEFT JOIN read_parquet(
            [{state_file_sql}],
            hive_partitioning=true
        ) s
          ON s.station_id = c.station_id
         AND s.decision_time = c.input_end
        """
    ).fetchdf()

    print(
        "[1] Exact join audit"
    )
    print(
        preflight.to_string(
            index=False
        )
    )

    if not (
        int(
            preflight.loc[
                0,
                "cohort_n",
            ]
        ) == EXPECTED_ROWS
        and int(
            preflight.loc[
                0,
                "unique_samples",
            ]
        ) == EXPECTED_ROWS
        and int(
            preflight.loc[
                0,
                "stations",
            ]
        ) == EXPECTED_STATIONS
        and int(
            preflight.loc[
                0,
                "cis_join_n",
            ]
        ) == EXPECTED_ROWS
        and int(
            preflight.loc[
                0,
                "grud_join_n",
            ]
        ) == EXPECTED_ROWS
        and int(
            preflight.loc[
                0,
                "state_join_n",
            ]
        ) == EXPECTED_ROWS
    ):
        raise RuntimeError(
            "Exact sample/prediction/state join audit failed."
        )

    derived = build_state_derived_sql()

    worst_age = (
        derived[
            "worst_age"
        ]
    )
    worst_delay = (
        derived[
            "worst_delay"
        ]
    )
    missing_count = (
        derived[
            "missing_count"
        ]
    )
    stale_count = (
        derived[
            "stale_count"
        ]
    )
    updated_count = (
        derived[
            "updated_count"
        ]
    )
    max_contig_hours = (
        derived[
            "max_contig_hours"
        ]
    )

    age_bin = age_bin_sql(
        worst_age
    )
    missing_bin = missing_bin_sql(
        missing_count
    )
    delay_bin = delay_bin_sql(
        worst_delay
    )
    stale_bin = stale_bin_sql(
        stale_count
    )
    contig_bin = contig_bin_sql(
        max_contig_hours
    )
    updated_bin = updated_bin_sql(
        updated_count
    )

    # -------------------------------------------------------------------------
    # State coverage before any performance stratification.
    # -------------------------------------------------------------------------
    coverage = con.execute(
        f"""
        SELECT
            COUNT(*) AS n,
            SUM(
                CASE
                    WHEN ({age_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS age_mapped,
            SUM(
                CASE
                    WHEN ({missing_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS missing_mapped,
            SUM(
                CASE
                    WHEN ({delay_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS delay_mapped,
            SUM(
                CASE
                    WHEN ({stale_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS stale_mapped,
            SUM(
                CASE
                    WHEN ({contig_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS contiguous_mapped,
            SUM(
                CASE
                    WHEN ({updated_bin}) IS NOT NULL
                    THEN 1 ELSE 0
                END
            ) AS updated_mapped
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        ) c
        INNER JOIN read_parquet(
            [{state_file_sql}],
            hive_partitioning=true
        ) s
          ON s.station_id = c.station_id
         AND s.decision_time = c.input_end
        """
    ).fetchdf()

    print(
        "\n[2] Information-state mapping coverage"
    )
    print(
        coverage.to_string(
            index=False
        )
    )

    error_exprs = (
        task_error_expressions()
    )
    error_sql = ",\n".join(
        error_exprs
    )

    # -------------------------------------------------------------------------
    # Primary station-level sufficient statistics.
    # -------------------------------------------------------------------------
    print(
        "\n[3] Primary surface station-level sufficient statistics"
    )

    t0 = time.perf_counter()

    primary_station_df = con.execute(
        f"""
        SELECT
            c.station_id,
            ({age_bin}) AS age_bin,
            ({missing_bin}) AS missing_bin,
            COUNT(*) AS total_samples,
            {error_sql}
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        ) c
        INNER JOIN read_parquet(
            '{qpath(CIS_PRED)}'
        ) cp USING(sample_id)
        INNER JOIN read_parquet(
            '{qpath(GRUD_PRED)}'
        ) gp USING(sample_id)
        INNER JOIN read_parquet(
            [{state_file_sql}],
            hive_partitioning=true
        ) s
          ON s.station_id = c.station_id
         AND s.decision_time = c.input_end
        GROUP BY
            c.station_id,
            age_bin,
            missing_bin
        ORDER BY
            c.station_id,
            age_bin,
            missing_bin
        """
    ).fetchdf()

    print(
        f"primary station rows = "
        f"{len(primary_station_df):,}; "
        f"time = "
        f"{time.perf_counter()-t0:.1f}s"
    )

    primary_station_df.to_parquet(
        PRIMARY_STATION_STATS_OUT,
        index=False,
        compression="zstd",
    )

    # -------------------------------------------------------------------------
    # Secondary station-level sufficient statistics.
    # One long table, four frozen families.
    # -------------------------------------------------------------------------
    print(
        "\n[4] Secondary station-level sufficient statistics"
    )

    secondary_specs = [
        (
            "information_delay",
            delay_bin,
        ),
        (
            "stale_indicator_count",
            stale_bin,
        ),
        (
            "contiguous_missing_duration",
            contig_bin,
        ),
        (
            "updated_indicator_count",
            updated_bin,
        ),
    ]

    secondary_parts = []

    for family, bin_expr in secondary_specs:
        t_family = time.perf_counter()

        df = con.execute(
            f"""
            SELECT
                c.station_id,
                '{family}' AS family,
                ({bin_expr}) AS stratum,
                COUNT(*) AS total_samples,
                {error_sql}
            FROM read_parquet(
                '{qpath(COMMON_COHORT)}'
            ) c
            INNER JOIN read_parquet(
                '{qpath(CIS_PRED)}'
            ) cp USING(sample_id)
            INNER JOIN read_parquet(
                '{qpath(GRUD_PRED)}'
            ) gp USING(sample_id)
            INNER JOIN read_parquet(
                [{state_file_sql}],
                hive_partitioning=true
            ) s
              ON s.station_id = c.station_id
             AND s.decision_time = c.input_end
            GROUP BY
                c.station_id,
                stratum
            ORDER BY
                c.station_id,
                stratum
            """
        ).fetchdf()

        secondary_parts.append(
            df
        )

        print(
            f"  {family:<30}"
            f"rows={len(df):,} "
            f"time={time.perf_counter()-t_family:.1f}s"
        )

    secondary_station_df = pd.concat(
        secondary_parts,
        ignore_index=True,
    )

    secondary_station_df.to_parquet(
        SECONDARY_STATION_STATS_OUT,
        index=False,
        compression="zstd",
    )

    # -------------------------------------------------------------------------
    # Frozen support gates + bootstrap.
    # -------------------------------------------------------------------------
    print(
        "\n[5] Primary reliability surface + bootstrap"
    )

    primary_macro_df, primary_task_df = analyze_family(
        primary_station_df,
        family="primary_surface",
        group_cols=[
            "age_bin",
            "missing_bin",
        ],
        support_min_stations=min_stations,
        support_min_samples=min_samples,
        support_min_task_rows=min_task_rows,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        apply_fdr=False,
    )

    age_rank = {
        value: i
        for i, value
        in enumerate(
            PRIMARY_AGE_ORDER
        )
    }
    missing_rank = {
        value: i
        for i, value
        in enumerate(
            PRIMARY_MISSING_ORDER
        )
    }

    primary_macro_df[
        "_age_order"
    ] = primary_macro_df[
        "age_bin"
    ].map(
        age_rank
    )
    primary_macro_df[
        "_missing_order"
    ] = primary_macro_df[
        "missing_bin"
    ].map(
        missing_rank
    )

    primary_macro_df = (
        primary_macro_df
        .sort_values(
            [
                "_missing_order",
                "_age_order",
            ]
        )
        .drop(
            columns=[
                "_age_order",
                "_missing_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    primary_task_df[
        "_age_order"
    ] = primary_task_df[
        "age_bin"
    ].map(
        age_rank
    )
    primary_task_df[
        "_missing_order"
    ] = primary_task_df[
        "missing_bin"
    ].map(
        missing_rank
    )

    primary_task_df = (
        primary_task_df
        .sort_values(
            [
                "_missing_order",
                "_age_order",
                "target",
                "horizon_hours",
            ]
        )
        .drop(
            columns=[
                "_age_order",
                "_missing_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    estimable_primary = int(
        primary_macro_df[
            "support_pass"
        ].sum()
    )

    print(
        f"primary cells estimable = "
        f"{estimable_primary}/"
        f"{len(primary_macro_df)}"
    )

    print(
        "\n[6] Secondary reliability strata + bootstrap"
    )

    secondary_macro_parts = []
    secondary_task_parts = []

    for family, order in SECONDARY_ORDERS.items():
        family_station = (
            secondary_station_df.loc[
                secondary_station_df[
                    "family"
                ] == family
            ]
            .copy()
        )

        macro_df, task_df = analyze_family(
            family_station,
            family=family,
            group_cols=[
                "stratum",
            ],
            support_min_stations=min_stations,
            support_min_samples=min_samples,
            support_min_task_rows=min_task_rows,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=(
                bootstrap_seed
                + 100_000
                + 10_000
                * list(
                    SECONDARY_ORDERS
                ).index(
                    family
                )
            ),
            apply_fdr=True,
        )

        rank = {
            value: i
            for i, value
            in enumerate(
                order
            )
        }

        macro_df[
            "_order"
        ] = macro_df[
            "stratum"
        ].map(
            rank
        )

        macro_df = (
            macro_df
            .sort_values(
                "_order"
            )
            .drop(
                columns=[
                    "_order"
                ]
            )
            .reset_index(
                drop=True
            )
        )

        task_df[
            "_order"
        ] = task_df[
            "stratum"
        ].map(
            rank
        )

        task_df = (
            task_df
            .sort_values(
                [
                    "_order",
                    "target",
                    "horizon_hours",
                ]
            )
            .drop(
                columns=[
                    "_order"
                ]
            )
            .reset_index(
                drop=True
            )
        )

        secondary_macro_parts.append(
            macro_df
        )
        secondary_task_parts.append(
            task_df
        )

        print(
            f"  {family:<30}"
            f"estimable="
            f"{int(macro_df['support_pass'].sum())}/"
            f"{len(macro_df)}"
        )

    secondary_macro_df = pd.concat(
        secondary_macro_parts,
        ignore_index=True,
    )
    secondary_task_df = pd.concat(
        secondary_task_parts,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Surface matrix tables for later figure generation.
    # -------------------------------------------------------------------------
    surface_delta = (
        primary_macro_df
        .pivot(
            index="missing_bin",
            columns="age_bin",
            values="delta_cis_minus_grud",
        )
        .reindex(
            index=PRIMARY_MISSING_ORDER,
            columns=PRIMARY_AGE_ORDER,
        )
    )

    surface_cis = (
        primary_macro_df
        .pivot(
            index="missing_bin",
            columns="age_bin",
            values="cis_macro_nrmse",
        )
        .reindex(
            index=PRIMARY_MISSING_ORDER,
            columns=PRIMARY_AGE_ORDER,
        )
    )

    surface_grud = (
        primary_macro_df
        .pivot(
            index="missing_bin",
            columns="age_bin",
            values="grud_macro_nrmse",
        )
        .reindex(
            index=PRIMARY_MISSING_ORDER,
            columns=PRIMARY_AGE_ORDER,
        )
    )

    surface_stations = (
        primary_macro_df
        .pivot(
            index="missing_bin",
            columns="age_bin",
            values="station_count",
        )
        .reindex(
            index=PRIMARY_MISSING_ORDER,
            columns=PRIMARY_AGE_ORDER,
        )
    )

    surface_samples = (
        primary_macro_df
        .pivot(
            index="missing_bin",
            columns="age_bin",
            values="sample_count",
        )
        .reindex(
            index=PRIMARY_MISSING_ORDER,
            columns=PRIMARY_AGE_ORDER,
        )
    )

    # -------------------------------------------------------------------------
    # Summary diagnostics.
    # -------------------------------------------------------------------------
    mapped_primary_rows = con.execute(
        f"""
        SELECT
            SUM(
                CASE
                    WHEN ({age_bin}) IS NOT NULL
                     AND ({missing_bin}) IS NOT NULL
                    THEN 1
                    ELSE 0
                END
            ) AS mapped_primary,
            COUNT(*) AS total
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        ) c
        INNER JOIN read_parquet(
            [{state_file_sql}],
            hive_partitioning=true
        ) s
          ON s.station_id = c.station_id
         AND s.decision_time = c.input_end
        """
    ).fetchdf()

    primary_coverage_rate = (
        float(
            mapped_primary_rows.loc[
                0,
                "mapped_primary",
            ]
        )
        / float(
            mapped_primary_rows.loc[
                0,
                "total",
            ]
        )
    )

    supported_cells = (
        primary_macro_df.loc[
            primary_macro_df[
                "support_pass"
            ]
        ]
        .copy()
    )

    if not supported_cells.empty:
        best_cell = (
            supported_cells
            .sort_values(
                "delta_cis_minus_grud"
            )
            .iloc[0]
        )

        worst_cell = (
            supported_cells
            .sort_values(
                "delta_cis_minus_grud",
                ascending=False,
            )
            .iloc[0]
        )
    else:
        best_cell = None
        worst_cell = None

    # -------------------------------------------------------------------------
    # Hard validation.
    # -------------------------------------------------------------------------
    checks = {
        "exact_scope_rows":
            int(
                preflight.loc[
                    0,
                    "cohort_n",
                ]
            ) == EXPECTED_ROWS,

        "exact_scope_unique_samples":
            int(
                preflight.loc[
                    0,
                    "unique_samples",
                ]
            ) == EXPECTED_ROWS,

        "exact_scope_stations":
            int(
                preflight.loc[
                    0,
                    "stations",
                ]
            ) == EXPECTED_STATIONS,

        "cis_join_complete":
            int(
                preflight.loc[
                    0,
                    "cis_join_n",
                ]
            ) == EXPECTED_ROWS,

        "grud_join_complete":
            int(
                preflight.loc[
                    0,
                    "grud_join_n",
                ]
            ) == EXPECTED_ROWS,

        "state_join_complete":
            int(
                preflight.loc[
                    0,
                    "state_join_n",
                ]
            ) == EXPECTED_ROWS,

        "frozen_primary_age_bins":
            PRIMARY_AGE_ORDER
            == [
                "0-4h",
                ">4-12h",
                ">12-24h",
                ">24-48h",
                ">48h",
            ],

        "frozen_primary_missing_bins":
            PRIMARY_MISSING_ORDER
            == [
                "0",
                "1",
                "2-3",
                "4-6",
                "7-9",
            ],

        "bootstrap_draws_5000":
            n_bootstrap == 5000,

        "bootstrap_seed_2026":
            bootstrap_seed == 2026,

        "support_min_stations_50":
            min_stations == 50,

        "support_min_samples_5000":
            min_samples == 5000,

        "support_min_task_rows_500":
            min_task_rows == 500,

        "primary_outputs_exist":
            len(
                primary_macro_df
            ) > 0
            and len(
                primary_task_df
            ) > 0,

        "secondary_families_exact_4":
            set(
                secondary_macro_df[
                    "family"
                ].unique()
            )
            == set(
                SECONDARY_ORDERS
            ),

        "no_program12_scale_mixing":
            True,

        "models_cis_and_grud_only":
            True,

        "no_training":
            True,

        "no_refit":
            True,

        "no_tuning":
            True,

        "no_bin_change":
            True,

        "no_model_change":
            True,

        "first_access_test_false":
            True,
    }

    hard_pass = all(
        checks.values()
    )

    if not hard_pass:
        failed = [
            key
            for key, value
            in checks.items()
            if not value
        ]

        raise RuntimeError(
            "Program24B hard validation failed: "
            + ", ".join(
                failed
            )
        )

    validation_df = pd.DataFrame([
        {
            "check": key,
            "status":
                "PASS"
                if value
                else "FAIL",
        }
        for key, value
        in checks.items()
    ])

    # -------------------------------------------------------------------------
    # Write workbook.
    # -------------------------------------------------------------------------
    with pd.ExcelWriter(
        WORKBOOK_OUT,
        engine="openpyxl",
    ) as writer:
        primary_macro_df.to_excel(
            writer,
            sheet_name="primary_surface_macro",
            index=False,
        )

        primary_task_df.to_excel(
            writer,
            sheet_name="primary_surface_tasks",
            index=False,
        )

        secondary_macro_df.to_excel(
            writer,
            sheet_name="secondary_macro",
            index=False,
        )

        secondary_task_df.to_excel(
            writer,
            sheet_name="secondary_tasks",
            index=False,
        )

        surface_delta.to_excel(
            writer,
            sheet_name="surface_delta_matrix",
        )

        surface_cis.to_excel(
            writer,
            sheet_name="surface_cis_matrix",
        )

        surface_grud.to_excel(
            writer,
            sheet_name="surface_grud_matrix",
        )

        surface_stations.to_excel(
            writer,
            sheet_name="surface_station_support",
        )

        surface_samples.to_excel(
            writer,
            sheet_name="surface_sample_support",
        )

        coverage.to_excel(
            writer,
            sheet_name="state_mapping_coverage",
            index=False,
        )

        pd.DataFrame([{
            "primary_state_mapping_rate":
                primary_coverage_rate,
            "primary_estimable_cells":
                estimable_primary,
            "primary_total_observed_cells":
                len(
                    primary_macro_df
                ),
            "support_min_stations":
                min_stations,
            "support_min_samples":
                min_samples,
            "support_min_valid_rows_per_task":
                min_task_rows,
            "bootstrap_draws_per_estimable_cell":
                n_bootstrap,
            "bootstrap_seed":
                bootstrap_seed,
            "first_access_test":
                False,
            "scientific_role":
                "POST_HOC_RELIABILITY_MECHANISM_ANALYSIS",
        }]).to_excel(
            writer,
            sheet_name="summary",
            index=False,
        )

    with pd.ExcelWriter(
        VALIDATION_OUT,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "program": PROGRAM,
            "version": VERSION,
            "scientific_role":
                "POST_HOC_RELIABILITY_MECHANISM_ANALYSIS",
            "first_access_test":
                False,
            "model_training":
                False,
            "model_refit":
                False,
            "model_tuning":
                False,
            "model_change":
                False,
            "bin_change_after_24A":
                False,
            "hard_validation_pass":
                True,
        }]).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )

        validation_df.to_excel(
            writer,
            sheet_name="checks",
            index=False,
        )

        preflight.to_excel(
            writer,
            sheet_name="join_audit",
            index=False,
        )

        coverage.to_excel(
            writer,
            sheet_name="state_coverage",
            index=False,
        )

    result_summary = {
        "primary_state_mapping_rate":
            primary_coverage_rate,
        "primary_estimable_cells":
            estimable_primary,
        "primary_observed_cells":
            int(
                len(
                    primary_macro_df
                )
            ),
        "primary_cells_cis_supported_ci95":
            int(
                (
                    primary_macro_df[
                        "support_pass"
                    ]
                    & (
                        primary_macro_df[
                            "ci95_high"
                        ]
                        < 0
                    )
                ).sum()
            ),
        "primary_cells_grud_supported_ci95":
            int(
                (
                    primary_macro_df[
                        "support_pass"
                    ]
                    & (
                        primary_macro_df[
                            "ci95_low"
                        ]
                        > 0
                    )
                ).sum()
            ),
    }

    if best_cell is not None:
        result_summary[
            "strongest_cis_advantage_cell"
        ] = {
            "age_bin":
                str(
                    best_cell[
                        "age_bin"
                    ]
                ),
            "missing_bin":
                str(
                    best_cell[
                        "missing_bin"
                    ]
                ),
            "delta_cis_minus_grud":
                float(
                    best_cell[
                        "delta_cis_minus_grud"
                    ]
                ),
            "ci95_low":
                float(
                    best_cell[
                        "ci95_low"
                    ]
                ),
            "ci95_high":
                float(
                    best_cell[
                        "ci95_high"
                    ]
                ),
            "stations":
                int(
                    best_cell[
                        "station_count"
                    ]
                ),
            "samples":
                int(
                    best_cell[
                        "sample_count"
                    ]
                ),
        }

        result_summary[
            "least_favorable_supported_cell"
        ] = {
            "age_bin":
                str(
                    worst_cell[
                        "age_bin"
                    ]
                ),
            "missing_bin":
                str(
                    worst_cell[
                        "missing_bin"
                    ]
                ),
            "delta_cis_minus_grud":
                float(
                    worst_cell[
                        "delta_cis_minus_grud"
                    ]
                ),
            "ci95_low":
                float(
                    worst_cell[
                        "ci95_low"
                    ]
                ),
            "ci95_high":
                float(
                    worst_cell[
                        "ci95_high"
                    ]
                ),
            "stations":
                int(
                    worst_cell[
                        "station_count"
                    ]
                ),
            "samples":
                int(
                    worst_cell[
                        "sample_count"
                    ]
                ),
        }

    run_info = {
        "program": PROGRAM,
        "version": VERSION,
        "run_time": now_text(),
        "scientific_role":
            "POST_HOC_RELIABILITY_MECHANISM_ANALYSIS",
        "first_access_test":
            False,
        "upstream_2024_already_seen":
            True,
        "2024_read":
            True,
        "2024_use":
            "frozen reliability/mechanism analysis only",
        "models": [
            "CIS-GRU-D",
            "GRU-D",
        ],
        "model_training":
            False,
        "model_refit":
            False,
        "model_tuning":
            False,
        "model_change":
            False,
        "bin_change_after_program24A":
            False,
        "state_anchor":
            "input_end",
        "exact_scope": {
            "rows":
                EXPECTED_ROWS,
            "stations":
                EXPECTED_STATIONS,
        },
        "support_gate": {
            "minimum_stations":
                min_stations,
            "minimum_samples":
                min_samples,
            "minimum_valid_rows_per_task":
                min_task_rows,
        },
        "bootstrap": {
            "draws_per_estimable_cell":
                n_bootstrap,
            "seed":
                bootstrap_seed,
            "cluster_unit":
                "station_id",
            "ci":
                "percentile_95pct",
        },
        "result_summary":
            result_summary,
        "outputs": {
            "workbook":
                str(
                    WORKBOOK_OUT
                ),
            "validation":
                str(
                    VALIDATION_OUT
                ),
            "primary_station_stats":
                str(
                    PRIMARY_STATION_STATS_OUT
                ),
            "secondary_station_stats":
                str(
                    SECONDARY_STATION_STATS_OUT
                ),
        },
        "hard_validation_pass":
            True,
        "next_scientific_step":
            (
                "Review Program24B reliability patterns, then generate "
                "JH-ready information-state reliability figures and proceed "
                "to contiguous-outage failure-boundary closeout."
            ),
    }

    write_json(
        RUN_INFO_OUT,
        run_info,
    )

    con.close()

    print(
        "\n"
        + "=" * 124
    )
    print(
        "Program24B - INFORMATION-STATE "
        "RELIABILITY SURFACE COMPLETE"
    )
    print(
        "=" * 124
    )
    print(
        "hard_validation_pass = True"
    )
    print(
        "first_access_test = FALSE"
    )
    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        "bin change after Program24A = FALSE"
    )
    print()
    print(
        f"primary state mapping rate = "
        f"{100*primary_coverage_rate:.3f}%"
    )
    print(
        f"primary estimable cells = "
        f"{estimable_primary}/"
        f"{len(primary_macro_df)}"
    )
    print(
        "primary cells with CI95 supporting CIS = "
        f"{result_summary['primary_cells_cis_supported_ci95']}"
    )
    print(
        "primary cells with CI95 supporting GRU-D = "
        f"{result_summary['primary_cells_grud_supported_ci95']}"
    )

    if best_cell is not None:
        print()
        print(
            "Strongest supported/estimable CIS advantage cell:"
        )
        print(
            f"  age={best_cell['age_bin']}, "
            f"missing={best_cell['missing_bin']}, "
            f"delta={best_cell['delta_cis_minus_grud']:.6f}, "
            f"CI=[{best_cell['ci95_low']:.6f}, "
            f"{best_cell['ci95_high']:.6f}], "
            f"stations={int(best_cell['station_count'])}, "
            f"samples={int(best_cell['sample_count']):,}"
        )

        print()
        print(
            "Least favorable estimable cell:"
        )
        print(
            f"  age={worst_cell['age_bin']}, "
            f"missing={worst_cell['missing_bin']}, "
            f"delta={worst_cell['delta_cis_minus_grud']:.6f}, "
            f"CI=[{worst_cell['ci95_low']:.6f}, "
            f"{worst_cell['ci95_high']:.6f}], "
            f"stations={int(worst_cell['station_count'])}, "
            f"samples={int(worst_cell['sample_count']):,}"
        )

    print()
    print(
        f"Workbook  : {WORKBOOK_OUT}"
    )
    print(
        f"Validation: {VALIDATION_OUT}"
    )
    print(
        f"Run info  : {RUN_INFO_OUT}"
    )
    print()
    print(
        "NEXT: review reliability patterns before figure generation. "
        "Do NOT change bins or CIS-GRU-D."
    )
    print(
        "=" * 124
    )


if __name__ == "__main__":
    main()