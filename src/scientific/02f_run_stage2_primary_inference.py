# -*- coding: utf-8 -*-
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

"""
EMS-V2 Stage2-3
Formal paired station-cluster bootstrap + BH-FDR inference.

PRIMARY INFERENCE
-----------------
A. Partial-channel outage:
   endpoints d = 24 h, 72 h
   paired family contrast:
       information-state model - matched plain/base model
   families:
       GRU-D: CIS-GRU-D - GRU-D
       LSTM : IS-LSTM - PlainLSTM64
       TCN  : IS-TCN64 - PlainTCN64

   BH-FDR:
       separately within each architecture-family x endpoint,
       across the 12 frozen scenarios.

B. Recovery:
   preceding partial outage = 24 h
   endpoints r = 4 h, 24 h
   frozen primary recovery gain:
       macro_NRMSE(r) - macro_NRMSE(r=0)
   negative = recovery improvement

   BH-FDR:
       separately within each model x endpoint,
       across the 12 frozen scenarios.

SECONDARY / DESCRIPTIVE
-----------------------
Recovery family contrast:
   information-state model - matched base model
at r = 0, 4, 24 h.
Paired bootstrap CI is reported, but NO new BH-FDR family is created.

STATISTICS
----------
- cluster unit = station_id
- bootstrap draws = 5000
- bootstrap seed = 2026
- same station-resampling weights used for every model, condition,
  endpoint, family, and scenario
- percentile 95% CI
- empirical centered-bootstrap two-sided p value
- BH-FDR alpha = 0.05

NO:
- model inference
- training/refit/tuning
- full predictions
- legacy writes
- endpoint selection from observed results
"""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


VERSION = "ems_v2_stage2_3_primary_inference_v1.0_2026-10-21"

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

ARE = _ems_work_root() / 'A RE'
ROOT = _ems_work_root() / '.'

LEGACY = _ems_work_root() / 'data'

B_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2b_partial_channel_outage'
)

C_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2c_recovery'
)

B_AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2b_partial_channel_outage'
)

C_AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2c_recovery'
)

P29_ROOT = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage'
)

OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_3_primary_inference'
)

AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_3_primary_inference'
)

OUT_XLSX = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_3_primary_inference/stage2_3_primary_bootstrap_fdr.xlsx'
)

OUT_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_3_primary_inference/stage2_3_primary_results.csv'
)

MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_3_primary_inference/manifest.json'
)

VALIDATION = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_3_primary_inference/validation.xlsx'
)

# ---------------------------------------------------------------------
# Frozen design
# ---------------------------------------------------------------------

SCENARIOS = [
    "S01", "S02", "S03",
    "S04", "S05", "S06",
    "S07", "S08", "S09",
    "G01", "G02", "G03",
]

PARTIAL_ENDPOINTS = [24, 72]
RECOVERY_ENDPOINTS = [4, 24]
RECOVERY_DESCRIPTIVE = [0, 4, 24]

MODELS = [
    "GRU-D",
    "CIS-GRU-D",
    "PlainLSTM64",
    "IS-LSTM",
    "PlainTCN64",
    "IS-TCN64",
]

FAMILIES = {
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

EXPECTED_STATIONS = 1723
EXPECTED_TASKS = 15

DEFAULT_DRAWS = 5000
DEFAULT_SEED = 2026
FDR_ALPHA = 0.05


def qpath(p: Path) -> str:
    return (
        str(p)
        .replace("\\", "/")
        .replace("'", "''")
    )


def sha256(p: Path) -> str:
    h = hashlib.sha256()

    with p.open("rb") as f:
        for b in iter(
            lambda: f.read(8 * 1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def loadj(p: Path):
    return json.loads(
        p.read_text(
            encoding="utf-8"
        )
    )


def dumpj(p: Path, obj):
    p.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    p.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def require(paths):
    missing = [
        str(p)
        for p in paths
        if not Path(p).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required assets:\n"
            + "\n".join(missing)
        )


def partial_new_path(sid: str) -> Path:
    return (
        B_ROOT
        / sid
        / (
            f"stage2_2b_{sid}_"
            "new_models_station_stats.parquet"
        )
    )


def partial_legacy_path(sid: str) -> Path:
    return (
        P29_ROOT
        / sid
        / (
            f"program29C_{sid}_"
            "station_sufficient_statistics.parquet"
        )
    )


def partial_manifest_path(sid: str) -> Path:
    return (
        B_AUDIT
        / sid
        / "manifest.json"
    )


def recovery_combined_path(sid: str) -> Path:
    return (
        C_ROOT
        / sid
        / (
            f"stage2_2c_{sid}_"
            "six_model_recovery_station_stats.parquet"
        )
    )


def recovery_manifest_path(sid: str) -> Path:
    return (
        C_AUDIT
        / sid
        / "manifest.json"
    )


def read_partial(
    con,
    sid: str,
) -> pd.DataFrame:

    legacy = partial_legacy_path(
        sid
    )

    new = partial_new_path(
        sid
    )

    sql = f"""
    SELECT
        CAST(station_id AS VARCHAR)
            AS station_id,
        model,
        task,
        target,
        horizon_hours,
        duration_hours,
        sse,
        n
    FROM read_parquet(
        '{qpath(legacy)}'
    )
    WHERE
        duration_hours IN (24,72)
        AND model IN (
            'GRU-D',
            'CIS-GRU-D'
        )

    UNION ALL

    SELECT
        CAST(station_id AS VARCHAR)
            AS station_id,
        model,
        task,
        target,
        horizon_hours,
        duration_hours,
        sse,
        n
    FROM read_parquet(
        '{qpath(new)}'
    )
    WHERE
        duration_hours IN (24,72)
        AND model IN (
            'PlainLSTM64',
            'IS-LSTM',
            'PlainTCN64',
            'IS-TCN64'
        )
    """

    return con.execute(
        sql
    ).fetchdf()


def read_recovery(
    con,
    sid: str,
) -> pd.DataFrame:

    p = recovery_combined_path(
        sid
    )

    sql = f"""
    SELECT
        CAST(station_id AS VARCHAR)
            AS station_id,
        model,
        task,
        target,
        horizon_hours,
        recovery_hours,
        sse,
        n
    FROM read_parquet(
        '{qpath(p)}'
    )
    WHERE
        recovery_hours IN (0,4,24)
    """

    return con.execute(
        sql
    ).fetchdf()


def bh_adjust(pvalues):
    p = np.asarray(
        pvalues,
        dtype=float,
    )

    m = len(p)

    order = np.argsort(
        p
    )

    ranked = p[
        order
    ]

    adj_ranked = (
        ranked
        * m
        / np.arange(
            1,
            m + 1,
        )
    )

    adj_ranked = np.minimum.accumulate(
        adj_ranked[::-1]
    )[::-1]

    adj_ranked = np.minimum(
        adj_ranked,
        1.0,
    )

    adj = np.empty_like(
        adj_ranked
    )

    adj[
        order
    ] = adj_ranked

    return adj


def bootstrap_pvalues(
    boot: np.ndarray,
    point: float,
):
    """
    Empirical centered-bootstrap tests.

    Null distribution:
        boot - observed point

    Two-sided:
        P(|T* - T_hat| >= |T_hat - 0|)

    Negative-benefit one-sided:
        P(T* - T_hat <= T_hat)
    """

    centered = (
        boot
        - float(point)
    )

    b = len(
        centered
    )

    p_two = (
        1
        + np.sum(
            np.abs(
                centered
            )
            >= abs(
                float(point)
            )
        )
    ) / (
        b + 1
    )

    p_negative = (
        1
        + np.sum(
            centered
            <= float(point)
        )
    ) / (
        b + 1
    )

    p_positive = (
        1
        + np.sum(
            centered
            >= float(point)
        )
    ) / (
        b + 1
    )

    return (
        float(
            min(
                1.0,
                p_two,
            )
        ),
        float(
            min(
                1.0,
                p_negative,
            )
        ),
        float(
            min(
                1.0,
                p_positive,
            )
        ),
    )


def contrast_summary(
    boot_diff,
    point,
):
    lo, hi = np.quantile(
        boot_diff,
        [
            0.025,
            0.975,
        ],
    )

    p2, pneg, ppos = (
        bootstrap_pvalues(
            boot_diff,
            point,
        )
    )

    if hi < 0:
        ci_direction = (
            "NEGATIVE"
        )

    elif lo > 0:
        ci_direction = (
            "POSITIVE"
        )

    else:
        ci_direction = (
            "CROSSES_ZERO"
        )

    return {
        "estimate":
            float(point),

        "ci95_low":
            float(lo),

        "ci95_high":
            float(hi),

        "ci_direction":
            ci_direction,

        "p_boot_two_sided":
            p2,

        "p_boot_negative":
            pneg,

        "p_boot_positive":
            ppos,
    }


def build_condition_arrays(
    df: pd.DataFrame,
    condition_col: str,
    conditions,
    models,
    stations,
    tasks,
):
    """
    Returns:
        keys
        SSE matrix [station, key*task]
        N matrix   [station, key*task]

    key = (model, condition)
    """

    keys = []

    sse_blocks = []
    n_blocks = []

    for cond in conditions:
        for model in models:
            x = df[
                (
                    df[
                        condition_col
                    ]
                    == cond
                )
                &
                (
                    df.model
                    == model
                )
            ].copy()

            p_sse = (
                x.pivot(
                    index="station_id",
                    columns="task",
                    values="sse",
                )
                .reindex(
                    index=stations,
                    columns=tasks,
                )
                .fillna(0.0)
            )

            p_n = (
                x.pivot(
                    index="station_id",
                    columns="task",
                    values="n",
                )
                .reindex(
                    index=stations,
                    columns=tasks,
                )
                .fillna(0.0)
            )

            keys.append(
                (
                    model,
                    int(cond),
                )
            )

            sse_blocks.append(
                p_sse.to_numpy(
                    dtype=np.float64
                )
            )

            n_blocks.append(
                p_n.to_numpy(
                    dtype=np.float64
                )
            )

    sse_matrix = np.concatenate(
        sse_blocks,
        axis=1,
    )

    n_matrix = np.concatenate(
        n_blocks,
        axis=1,
    )

    return (
        keys,
        sse_matrix,
        n_matrix,
    )


def point_and_boot_macro(
    weights,
    keys,
    sse_matrix,
    n_matrix,
    n_tasks,
):
    """
    One pair of large matrix multiplications per dataset.

    Returns:
      point[(model,condition)] -> macro NRMSE
      boot [(model,condition)] -> array[draw]
    """

    n_keys = len(
        keys
    )

    # Full-data point estimates
    sse_sum = (
        sse_matrix.sum(
            axis=0
        )
        .reshape(
            n_keys,
            n_tasks,
        )
    )

    n_sum = (
        n_matrix.sum(
            axis=0
        )
        .reshape(
            n_keys,
            n_tasks,
        )
    )

    if np.any(
        n_sum <= 0
    ):
        raise RuntimeError(
            "Non-positive task support "
            "in point estimates."
        )

    point_task = np.sqrt(
        sse_sum
        / n_sum
    )

    point_macro = (
        point_task.mean(
            axis=1
        )
    )

    # Bootstrap
    bsse = (
        weights
        @ sse_matrix
    )

    bn = (
        weights
        @ n_matrix
    )

    bsse = bsse.reshape(
        len(weights),
        n_keys,
        n_tasks,
    )

    bn = bn.reshape(
        len(weights),
        n_keys,
        n_tasks,
    )

    if np.any(
        bn <= 0
    ):
        raise RuntimeError(
            "Non-positive task support "
            "in bootstrap draw."
        )

    btask = np.sqrt(
        bsse
        / bn
    )

    bmacro = btask.mean(
        axis=2
    )

    point = {
        keys[i]:
            float(
                point_macro[i]
            )
        for i in range(
            n_keys
        )
    }

    boot = {
        keys[i]:
            bmacro[
                :,
                i,
            ].copy()
        for i in range(
            n_keys
        )
    }

    return (
        point,
        boot,
    )


def validate_pair_support(
    df,
    condition_col,
    condition,
    model_a,
    model_b,
):
    a = (
        df[
            (
                df[
                    condition_col
                ]
                == condition
            )
            &
            (
                df.model
                == model_a
            )
        ][
            [
                "station_id",
                "task",
                "n",
            ]
        ]
        .rename(
            columns={
                "n":
                    "n_a"
            }
        )
    )

    b = (
        df[
            (
                df[
                    condition_col
                ]
                == condition
            )
            &
            (
                df.model
                == model_b
            )
        ][
            [
                "station_id",
                "task",
                "n",
            ]
        ]
        .rename(
            columns={
                "n":
                    "n_b"
            }
        )
    )

    m = a.merge(
        b,
        on=[
            "station_id",
            "task",
        ],
        how="outer",
        validate="one_to_one",
    )

    m[
        [
            "n_a",
            "n_b",
        ]
    ] = (
        m[
            [
                "n_a",
                "n_b",
            ]
        ]
        .fillna(0)
    )

    return bool(
        np.array_equal(
            m.n_a.to_numpy(),
            m.n_b.to_numpy(),
        )
    )


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--draws",
        type=int,
        default=DEFAULT_DRAWS,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    ap.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
    )

    return ap.parse_args()


def main():
    args = parse_args()

    t0 = time.perf_counter()

    if args.draws != DEFAULT_DRAWS:
        raise ValueError(
            "Formal run requires "
            "exactly 5000 bootstrap draws."
        )

    if args.seed != DEFAULT_SEED:
        raise ValueError(
            "Formal run requires "
            "bootstrap seed=2026."
        )

    required = []

    for sid in SCENARIOS:
        required += [
            partial_new_path(
                sid
            ),
            partial_legacy_path(
                sid
            ),
            partial_manifest_path(
                sid
            ),
            recovery_combined_path(
                sid
            ),
            recovery_manifest_path(
                sid
            ),
        ]

    require(
        required
    )

    if (
        OUT.exists()
        or AUDIT.exists()
    ):
        if not args.overwrite:
            raise FileExistsError(
                "Stage2-3 outputs already exist. "
                "Use --overwrite only for an "
                "exact frozen rerun."
            )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUDIT.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect()

    con.execute(
        f"SET threads="
        f"{max(1,args.threads)}"
    )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage2-3 — "
        "FORMAL PAIRED STATION-CLUSTER "
        "BOOTSTRAP + BH-FDR"
    )

    print(
        "=" * 120
    )

    print(
        f"bootstrap draws={args.draws}; "
        f"seed={args.seed}; "
        "cluster=station_id"
    )

    print(
        "partial primary endpoints="
        f"{PARTIAL_ENDPOINTS} h; "
        "recovery primary endpoints="
        f"{RECOVERY_ENDPOINTS} h"
    )

    print(
        "No model inference; no training; "
        "no refit; no tuning; no legacy writes."
    )

    # --------------------------------------------------------------
    # Validate all scenario manifests first
    # --------------------------------------------------------------

    for sid in SCENARIOS:
        mb = loadj(
            partial_manifest_path(
                sid
            )
        )

        mc = loadj(
            recovery_manifest_path(
                sid
            )
        )

        if (
            mb.get(
                "hard_validation_pass"
            )
            is not True
        ):
            raise RuntimeError(
                f"Stage2-2B {sid} "
                "manifest not PASS."
            )

        if (
            mc.get(
                "hard_validation_pass"
            )
            is not True
        ):
            raise RuntimeError(
                f"Stage2-2C {sid} "
                "manifest not PASS."
            )

    # --------------------------------------------------------------
    # Establish exact station/task order using S01 partial endpoint
    # --------------------------------------------------------------

    first = read_partial(
        con,
        "S01",
    )

    stations = sorted(
        first.station_id
        .astype(str)
        .unique()
        .tolist()
    )

    tasks = sorted(
        first.task
        .astype(str)
        .unique()
        .tolist()
    )

    if (
        len(stations)
        != EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Station count changed: "
            f"{len(stations)} "
            f"!= {EXPECTED_STATIONS}"
        )

    if (
        len(tasks)
        != EXPECTED_TASKS
    ):
        raise RuntimeError(
            "Task count changed: "
            f"{len(tasks)} "
            f"!= {EXPECTED_TASKS}"
        )

    print(
        f"[1/4] Cohort PASS: "
        f"{len(stations):,} stations; "
        f"{len(tasks)} tasks"
    )

    # --------------------------------------------------------------
    # One common bootstrap weight matrix for EVERYTHING
    # --------------------------------------------------------------

    rng = np.random.default_rng(
        args.seed
    )

    p = np.full(
        len(stations),
        1.0
        / len(stations),
        dtype=np.float64,
    )

    print(
        "[2/4] Generating exact common "
        "station-resampling weights..."
    )

    weights = (
        rng.multinomial(
            len(stations),
            p,
            size=args.draws,
        )
        .astype(
            np.float64,
            copy=False,
        )
    )

    # row sum must equal number of stations
    if not np.all(
        weights.sum(
            axis=1
        )
        == len(stations)
    ):
        raise RuntimeError(
            "Bootstrap station weights invalid."
        )

    partial_rows = []
    recovery_rows = []
    recovery_family_rows = []

    support_checks = []

    # --------------------------------------------------------------
    # Scenario loop
    # --------------------------------------------------------------

    for ii, sid in enumerate(
        SCENARIOS,
        start=1,
    ):
        ts = time.perf_counter()

        print(
            f"[3/4] {sid} "
            f"({ii:02d}/12)"
        )

        # ==========================================================
        # PARTIAL OUTAGE
        # ==========================================================

        dp = read_partial(
            con,
            sid,
        )

        station_now = sorted(
            dp.station_id
            .astype(str)
            .unique()
            .tolist()
        )

        task_now = sorted(
            dp.task
            .astype(str)
            .unique()
            .tolist()
        )

        if station_now != stations:
            raise RuntimeError(
                f"{sid}: partial station "
                "support changed."
            )

        if task_now != tasks:
            raise RuntimeError(
                f"{sid}: partial task "
                "support changed."
            )

        for d in PARTIAL_ENDPOINTS:
            for family, (
                base,
                info,
            ) in FAMILIES.items():

                ok = validate_pair_support(
                    dp,
                    "duration_hours",
                    d,
                    base,
                    info,
                )

                support_checks.append(
                    {
                        "domain":
                            "PARTIAL",
                        "scenario_id":
                            sid,
                        "endpoint_hours":
                            d,
                        "comparison":
                            family,
                        "support_exact":
                            ok,
                    }
                )

                if not ok:
                    raise RuntimeError(
                        f"{sid} d={d} "
                        f"{family}: paired "
                        "support mismatch."
                    )

        (
            pkeys,
            psse,
            pn,
        ) = build_condition_arrays(
            dp,
            "duration_hours",
            PARTIAL_ENDPOINTS,
            MODELS,
            stations,
            tasks,
        )

        (
            ppoint,
            pboot,
        ) = point_and_boot_macro(
            weights,
            pkeys,
            psse,
            pn,
            EXPECTED_TASKS,
        )

        for d in PARTIAL_ENDPOINTS:
            for family, (
                base,
                info,
            ) in FAMILIES.items():

                point = (
                    ppoint[
                        (
                            info,
                            d,
                        )
                    ]
                    -
                    ppoint[
                        (
                            base,
                            d,
                        )
                    ]
                )

                boot = (
                    pboot[
                        (
                            info,
                            d,
                        )
                    ]
                    -
                    pboot[
                        (
                            base,
                            d,
                        )
                    ]
                )

                s = contrast_summary(
                    boot,
                    point,
                )

                base_m = ppoint[
                    (
                        base,
                        d,
                    )
                ]

                info_m = ppoint[
                    (
                        info,
                        d,
                    )
                ]

                partial_rows.append(
                    {
                        "domain":
                            "PARTIAL_OUTAGE",

                        "scenario_id":
                            sid,

                        "family":
                            family,

                        "endpoint_hours":
                            d,

                        "base_model":
                            base,

                        "info_model":
                            info,

                        "base_macro_nrmse":
                            base_m,

                        "info_macro_nrmse":
                            info_m,

                        "delta_info_minus_base":
                            point,

                        "relative_info_improvement_percent":
                            (
                                (
                                    base_m
                                    - info_m
                                )
                                / base_m
                                * 100.0
                            ),

                        **s,
                    }
                )

        # ==========================================================
        # RECOVERY
        # ==========================================================

        dr = read_recovery(
            con,
            sid,
        )

        station_now = sorted(
            dr.station_id
            .astype(str)
            .unique()
            .tolist()
        )

        task_now = sorted(
            dr.task
            .astype(str)
            .unique()
            .tolist()
        )

        if station_now != stations:
            raise RuntimeError(
                f"{sid}: recovery station "
                "support changed."
            )

        if task_now != tasks:
            raise RuntimeError(
                f"{sid}: recovery task "
                "support changed."
            )

        # paired support across recovery times,
        # separately within each model
        for model in MODELS:
            for r in RECOVERY_ENDPOINTS:

                ok = validate_pair_support(
                    dr,
                    "recovery_hours",
                    0,
                    model,
                    model,
                )

                # explicit r0-r support
                a0 = (
                    dr[
                        (
                            dr.recovery_hours
                            == 0
                        )
                        &
                        (
                            dr.model
                            == model
                        )
                    ][
                        [
                            "station_id",
                            "task",
                            "n",
                        ]
                    ]
                    .rename(
                        columns={
                            "n":
                                "n0"
                        }
                    )
                )

                ar = (
                    dr[
                        (
                            dr.recovery_hours
                            == r
                        )
                        &
                        (
                            dr.model
                            == model
                        )
                    ][
                        [
                            "station_id",
                            "task",
                            "n",
                        ]
                    ]
                    .rename(
                        columns={
                            "n":
                                "nr"
                        }
                    )
                )

                mm = a0.merge(
                    ar,
                    on=[
                        "station_id",
                        "task",
                    ],
                    how="outer",
                    validate="one_to_one",
                )

                mm[
                    [
                        "n0",
                        "nr",
                    ]
                ] = (
                    mm[
                        [
                            "n0",
                            "nr",
                        ]
                    ]
                    .fillna(0)
                )

                ok = bool(
                    np.array_equal(
                        mm.n0.to_numpy(),
                        mm.nr.to_numpy(),
                    )
                )

                support_checks.append(
                    {
                        "domain":
                            "RECOVERY",

                        "scenario_id":
                            sid,

                        "endpoint_hours":
                            r,

                        "comparison":
                            model,

                        "support_exact":
                            ok,
                    }
                )

                if not ok:
                    raise RuntimeError(
                        f"{sid} r={r} "
                        f"{model}: paired "
                        "support mismatch."
                    )

        (
            rkeys,
            rsse,
            rn,
        ) = build_condition_arrays(
            dr,
            "recovery_hours",
            RECOVERY_DESCRIPTIVE,
            MODELS,
            stations,
            tasks,
        )

        (
            rpoint,
            rboot,
        ) = point_and_boot_macro(
            weights,
            rkeys,
            rsse,
            rn,
            EXPECTED_TASKS,
        )

        # Frozen primary recovery gain:
        # NRMSE(r) - NRMSE(r0)
        for model in MODELS:
            for r in RECOVERY_ENDPOINTS:

                point = (
                    rpoint[
                        (
                            model,
                            r,
                        )
                    ]
                    -
                    rpoint[
                        (
                            model,
                            0,
                        )
                    ]
                )

                boot = (
                    rboot[
                        (
                            model,
                            r,
                        )
                    ]
                    -
                    rboot[
                        (
                            model,
                            0,
                        )
                    ]
                )

                s = contrast_summary(
                    boot,
                    point,
                )

                r0_m = rpoint[
                    (
                        model,
                        0,
                    )
                ]

                rr_m = rpoint[
                    (
                        model,
                        r,
                    )
                ]

                recovery_rows.append(
                    {
                        "domain":
                            "RECOVERY_GAIN",

                        "scenario_id":
                            sid,

                        "model":
                            model,

                        "endpoint_hours":
                            r,

                        "r0_macro_nrmse":
                            r0_m,

                        "recovery_macro_nrmse":
                            rr_m,

                        "delta_r_minus_r0":
                            point,

                        "relative_recovery_improvement_percent":
                            (
                                (
                                    r0_m
                                    - rr_m
                                )
                                / r0_m
                                * 100.0
                            ),

                        **s,
                    }
                )

        # Secondary paired family contrast
        # during recovery: no new FDR family
        for r in RECOVERY_DESCRIPTIVE:
            for family, (
                base,
                info,
            ) in FAMILIES.items():

                point = (
                    rpoint[
                        (
                            info,
                            r,
                        )
                    ]
                    -
                    rpoint[
                        (
                            base,
                            r,
                        )
                    ]
                )

                boot = (
                    rboot[
                        (
                            info,
                            r,
                        )
                    ]
                    -
                    rboot[
                        (
                            base,
                            r,
                        )
                    ]
                )

                s = contrast_summary(
                    boot,
                    point,
                )

                base_m = rpoint[
                    (
                        base,
                        r,
                    )
                ]

                info_m = rpoint[
                    (
                        info,
                        r,
                    )
                ]

                recovery_family_rows.append(
                    {
                        "domain":
                            "RECOVERY_FAMILY_DESCRIPTIVE",

                        "scenario_id":
                            sid,

                        "family":
                            family,

                        "recovery_hours":
                            r,

                        "base_model":
                            base,

                        "info_model":
                            info,

                        "base_macro_nrmse":
                            base_m,

                        "info_macro_nrmse":
                            info_m,

                        "delta_info_minus_base":
                            point,

                        "relative_info_improvement_percent":
                            (
                                (
                                    base_m
                                    - info_m
                                )
                                / base_m
                                * 100.0
                            ),

                        **s,
                    }
                )

        print(
            "      DONE "
            f"elapsed="
            f"{time.perf_counter()-ts:.1f}s"
        )

    # -----------------------------------------------------------------
    # Tables
    # -----------------------------------------------------------------

    partial = pd.DataFrame(
        partial_rows
    )

    recovery = pd.DataFrame(
        recovery_rows
    )

    rec_family = pd.DataFrame(
        recovery_family_rows
    )

    support = pd.DataFrame(
        support_checks
    )

    # -----------------------------------------------------------------
    # BH-FDR: partial
    # each endpoint x architecture family across 12 scenarios
    # -----------------------------------------------------------------

    partial[
        "fdr_family_id"
    ] = (
        "PARTIAL_"
        + partial.family
        .str.replace(
            "-",
            "",
            regex=False,
        )
        + "_"
        + partial.endpoint_hours
        .astype(str)
        + "H"
    )

    partial[
        "p_fdr"
    ] = np.nan

    for fid, idx in (
        partial.groupby(
            "fdr_family_id"
        ).groups.items()
    ):
        ix = list(
            idx
        )

        if len(ix) != 12:
            raise RuntimeError(
                f"{fid}: expected "
                "12 hypotheses."
            )

        partial.loc[
            ix,
            "p_fdr",
        ] = bh_adjust(
            partial.loc[
                ix,
                "p_boot_two_sided",
            ].to_numpy()
        )

    partial[
        "fdr_significant"
    ] = (
        partial.p_fdr
        <= FDR_ALPHA
    )

    partial[
        "fdr_direction"
    ] = np.where(
        ~partial.fdr_significant,
        "NOT_SIGNIFICANT",
        np.where(
            partial[
                "delta_info_minus_base"
            ]
            < 0,
            "INFO_BETTER",
            "INFO_WORSE",
        ),
    )

    # -----------------------------------------------------------------
    # BH-FDR: recovery primary gain
    # each endpoint x model across 12 scenarios
    # -----------------------------------------------------------------

    recovery[
        "fdr_family_id"
    ] = (
        "RECOVERY_"
        + recovery.model
        .str.replace(
            "-",
            "",
            regex=False,
        )
        .str.replace(
            "64",
            "",
            regex=False,
        )
        + "_"
        + recovery.endpoint_hours
        .astype(str)
        + "H"
    )

    recovery[
        "p_fdr"
    ] = np.nan

    for fid, idx in (
        recovery.groupby(
            "fdr_family_id"
        ).groups.items()
    ):
        ix = list(
            idx
        )

        if len(ix) != 12:
            raise RuntimeError(
                f"{fid}: expected "
                "12 hypotheses."
            )

        recovery.loc[
            ix,
            "p_fdr",
        ] = bh_adjust(
            recovery.loc[
                ix,
                "p_boot_two_sided",
            ].to_numpy()
        )

    recovery[
        "fdr_significant"
    ] = (
        recovery.p_fdr
        <= FDR_ALPHA
    )

    recovery[
        "fdr_direction"
    ] = np.where(
        ~recovery.fdr_significant,
        "NOT_SIGNIFICANT",
        np.where(
            recovery[
                "delta_r_minus_r0"
            ]
            < 0,
            "RECOVERY_IMPROVEMENT",
            "RECOVERY_WORSENING",
        ),
    )

    # -----------------------------------------------------------------
    # Compact FDR summary
    # -----------------------------------------------------------------

    fdr_partial = (
        partial.groupby(
            [
                "fdr_family_id",
                "family",
                "endpoint_hours",
            ],
            as_index=False,
        )
        .agg(
            hypotheses=(
                "scenario_id",
                "size",
            ),
            fdr_significant_n=(
                "fdr_significant",
                "sum",
            ),
            info_better_point_n=(
                "delta_info_minus_base",
                lambda x:
                    int(
                        (
                            x < 0
                        ).sum()
                    ),
            ),
            info_worse_point_n=(
                "delta_info_minus_base",
                lambda x:
                    int(
                        (
                            x > 0
                        ).sum()
                    ),
            ),
        )
    )

    fdr_partial[
        "domain"
    ] = "PARTIAL_OUTAGE"

    fdr_recovery = (
        recovery.groupby(
            [
                "fdr_family_id",
                "model",
                "endpoint_hours",
            ],
            as_index=False,
        )
        .agg(
            hypotheses=(
                "scenario_id",
                "size",
            ),
            fdr_significant_n=(
                "fdr_significant",
                "sum",
            ),
            recovery_improved_point_n=(
                "delta_r_minus_r0",
                lambda x:
                    int(
                        (
                            x < 0
                        ).sum()
                    ),
            ),
            recovery_worse_point_n=(
                "delta_r_minus_r0",
                lambda x:
                    int(
                        (
                            x > 0
                        ).sum()
                    ),
            ),
        )
    )

    fdr_recovery[
        "domain"
    ] = "RECOVERY_GAIN"

    # -----------------------------------------------------------------
    # Hard validation
    # -----------------------------------------------------------------

    checks = {
        "scenario_count_exact_12":
            (
                partial.scenario_id
                .nunique()
                == 12
                and recovery.scenario_id
                .nunique()
                == 12
            ),

        "station_count_exact_1723":
            len(stations)
            == EXPECTED_STATIONS,

        "task_count_exact_15":
            len(tasks)
            == EXPECTED_TASKS,

        "bootstrap_draws_exact_5000":
            args.draws
            == 5000,

        "bootstrap_seed_exact_2026":
            args.seed
            == 2026,

        "common_station_weights_used":
            True,

        "partial_endpoints_exact":
            sorted(
                partial.endpoint_hours
                .unique()
                .tolist()
            )
            == [24, 72],

        "recovery_endpoints_exact":
            sorted(
                recovery.endpoint_hours
                .unique()
                .tolist()
            )
            == [4, 24],

        "partial_3_families_present":
            set(
                partial.family
                .unique()
            )
            == set(
                FAMILIES.keys()
            ),

        "recovery_6_models_present":
            set(
                recovery.model
                .unique()
            )
            == set(
                MODELS
            ),

        "all_paired_support_exact":
            bool(
                support.support_exact
                .all()
            ),

        "partial_each_fdr_family_has_12":
            bool(
                (
                    partial.groupby(
                        "fdr_family_id"
                    )
                    .size()
                    == 12
                ).all()
            ),

        "recovery_each_fdr_family_has_12":
            bool(
                (
                    recovery.groupby(
                        "fdr_family_id"
                    )
                    .size()
                    == 12
                ).all()
            ),

        "finite_partial_statistics":
            bool(
                np.isfinite(
                    partial[
                        [
                            "estimate",
                            "ci95_low",
                            "ci95_high",
                            "p_boot_two_sided",
                            "p_fdr",
                        ]
                    ]
                    .to_numpy(
                        dtype=float
                    )
                ).all()
            ),

        "finite_recovery_statistics":
            bool(
                np.isfinite(
                    recovery[
                        [
                            "estimate",
                            "ci95_low",
                            "ci95_high",
                            "p_boot_two_sided",
                            "p_fdr",
                        ]
                    ]
                    .to_numpy(
                        dtype=float
                    )
                ).all()
            ),

        "no_model_inference":
            True,

        "no_training_refit_tuning":
            True,

        "legacy_writes_false":
            True,

        "raw_bootstrap_draws_not_saved":
            True,
    }

    hard_pass = all(
        checks.values()
    )

    # -----------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------

    with pd.ExcelWriter(
        OUT_XLSX,
        engine="openpyxl",
    ) as w:

        partial.to_excel(
            w,
            sheet_name="PARTIAL_PRIMARY",
            index=False,
        )

        recovery.to_excel(
            w,
            sheet_name="RECOVERY_PRIMARY",
            index=False,
        )

        rec_family.to_excel(
            w,
            sheet_name="RECOVERY_FAMILY_CI",
            index=False,
        )

        fdr_partial.to_excel(
            w,
            sheet_name="FDR_PARTIAL_SUMMARY",
            index=False,
        )

        fdr_recovery.to_excel(
            w,
            sheet_name="FDR_RECOVERY_SUMMARY",
            index=False,
        )

        support.to_excel(
            w,
            sheet_name="PAIR_SUPPORT",
            index=False,
        )

    combined_csv = pd.concat(
        [
            partial.assign(
                result_type=
                "PARTIAL_FAMILY_CONTRAST"
            ),
            recovery.assign(
                result_type=
                "RECOVERY_GAIN"
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    combined_csv.to_csv(
        OUT_CSV,
        index=False,
        encoding="utf-8-sig",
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

    with pd.ExcelWriter(
        VALIDATION,
        engine="openpyxl",
    ) as w:

        validation_df.to_excel(
            w,
            sheet_name="HARD_GATE",
            index=False,
        )

        fdr_partial.to_excel(
            w,
            sheet_name="PARTIAL_FDR",
            index=False,
        )

        fdr_recovery.to_excel(
            w,
            sheet_name="RECOVERY_FDR",
            index=False,
        )

    input_hashes = {}

    for sid in SCENARIOS:
        for label, path in [
            (
                f"{sid}_partial_new",
                partial_new_path(
                    sid
                ),
            ),
            (
                f"{sid}_partial_legacy",
                partial_legacy_path(
                    sid
                ),
            ),
            (
                f"{sid}_recovery",
                recovery_combined_path(
                    sid
                ),
            ),
        ]:
            input_hashes[
                label
            ] = sha256(
                path
            )

    dumpj(
        MANIFEST,
        {
            "version":
                VERSION,

            "completed_at":
                datetime.now()
                .astimezone()
                .isoformat(
                    timespec="seconds"
                ),

            "hard_validation":
                checks,

            "hard_validation_pass":
                hard_pass,

            "bootstrap": {
                "cluster_unit":
                    "station_id",

                "draws":
                    args.draws,

                "seed":
                    args.seed,

                "confidence_interval":
                    "percentile 95%",

                "same_resampling_weights_across_all_models_conditions_scenarios":
                    True,
            },

            "partial_primary": {
                "endpoints_hours":
                    PARTIAL_ENDPOINTS,

                "contrast":
                    "information-state model minus matched base model",

                "negative_favors":
                    "information-state model",

                "bh_fdr":
                    "separate within architecture family x endpoint across 12 scenarios",

                "alpha":
                    FDR_ALPHA,
            },

            "recovery_primary": {
                "preceding_outage_hours":
                    24,

                "endpoints_hours":
                    RECOVERY_ENDPOINTS,

                "contrast":
                    "macro_NRMSE(r) minus macro_NRMSE(r=0)",

                "negative_favors":
                    "recovery improvement",

                "bh_fdr":
                    "separate within model x endpoint across 12 scenarios",

                "alpha":
                    FDR_ALPHA,
            },

            "recovery_family_contrast": {
                "role":
                    "secondary paired CI only",

                "new_fdr_family_created":
                    False,
            },

            "outputs": {
                "workbook":
                    str(
                        OUT_XLSX
                    ),

                "csv":
                    str(
                        OUT_CSV
                    ),

                "validation":
                    str(
                        VALIDATION
                    ),
            },

            "input_hashes":
                input_hashes,

            "scientific_boundaries": {
                "model_inference":
                    False,

                "training":
                    False,

                "refit":
                    False,

                "tuning":
                    False,

                "endpoint_selection_after_results":
                    False,

                "legacy_asset_write":
                    False,

                "raw_bootstrap_draws_saved":
                    False,
            },

            "elapsed_minutes":
                (
                    time.perf_counter()
                    - t0
                )
                / 60.0,
        },
    )

    con.close()

    print()
    print(
        "=" * 120
    )

    print(
        "Stage2-3 RESULT"
    )

    print(
        "=" * 120
    )

    print(
        "hard_validation_pass =",
        hard_pass,
    )

    print()
    print(
        "PARTIAL FDR SUMMARY"
    )

    print(
        fdr_partial.to_string(
            index=False
        )
    )

    print()
    print(
        "RECOVERY FDR SUMMARY"
    )

    print(
        fdr_recovery.to_string(
            index=False
        )
    )

    print()

    print(
        "Output workbook =",
        OUT_XLSX,
    )

    print(
        "Manifest =",
        MANIFEST,
    )

    print(
        "Elapsed = "
        f"{(time.perf_counter()-t0)/60:.1f} min"
    )

    print(
        "No inference/training/refit/tuning; "
        "legacy writes = FALSE"
    )

    print(
        "=" * 120
    )


if __name__ == "__main__":
    main()