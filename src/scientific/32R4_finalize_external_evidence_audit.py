from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program identity
# =============================================================================

PROGRAM = "32R4_finalize_external_evidence_audit.py"
VERSION = "program32R4_v1.0_2026-09-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'


# =============================================================================
# Frozen upstream assets
# =============================================================================

# -------------------------------------------------------------------------
# Program32R1
# -------------------------------------------------------------------------

R1_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

R1_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'
)


# -------------------------------------------------------------------------
# Program32R2
# -------------------------------------------------------------------------

R2_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference'
)

R2_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_manifest.json'
)

R2_RUN_INFO = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_run_info.json'
)

R2_METRICS = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_usgs_grud_metrics.xlsx'
)

R2_PREDICTIONS = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_usgs_grud_predictions.parquet'
)


# -------------------------------------------------------------------------
# Program32R3A
# -------------------------------------------------------------------------

R3A_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol'
)

R3A_PROTOCOL = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_usgs_cis_adapter_protocol.json'
)

R3A_RUN_INFO = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_run_info.json'
)

R3A_MAPPING = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_feature_mapping.xlsx'
)


# -------------------------------------------------------------------------
# Program32R3B
# -------------------------------------------------------------------------

R3B_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor'
)

R3B_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_tensor_manifest.json'
)

R3B_RUN_INFO = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_run_info.json'
)

R3B_VALIDATION = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_validation.xlsx'
)

R3B_S = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/S.npy'
)


# -------------------------------------------------------------------------
# Program32R3C
# -------------------------------------------------------------------------

R3C_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference'
)

R3C_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_manifest.json'
)

R3C_RUN_INFO = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_run_info.json'
)

R3C_METRICS = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_usgs_cis_grud_metrics.xlsx'
)

R3C_PREDICTIONS = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_usgs_cis_grud_predictions.parquet'
)


# -------------------------------------------------------------------------
# Program23 frozen protocol
# -------------------------------------------------------------------------

P23_PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)


# =============================================================================
# Output
# =============================================================================

OUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/final_audit'
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

SYNTHESIS_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/final_audit/program32R4_external_evidence_synthesis.xlsx'
)

AUDIT_CLOSURE_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/final_audit/program32R4_audit_closure.json'
)

RUN_INFO_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/final_audit/program32R4_run_info.json'
)


# =============================================================================
# Frozen expected facts
# =============================================================================

EXPECTED_ALL_N = 265_304
EXPECTED_PAIRED_N = 265_302
EXPECTED_STATIONS = 22

EXPECTED_HISTORY_STEPS = 12
EXPECTED_GRID_HOURS = 4
EXPECTED_HISTORY_SPAN_HOURS = 44

EXPECTED_BASE_INPUT_DIM = 9
EXPECTED_STATE_DIM = 87

EXPECTED_SEEDS = [2026, 2027, 2028]
EXPECTED_CIS_PARAMS = 21_561

HORIZONS = [4, 12, 24]

NUMERIC_TOL = 1e-10


# =============================================================================
# Helpers
# =============================================================================

def now_text() -> str:
    return datetime.now().isoformat(
        timespec="seconds"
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
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )


def json_default(obj: Any):
    if isinstance(
        obj,
        (
            np.integer,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
        ),
    ):
        return int(obj)

    if isinstance(
        obj,
        (
            np.floating,
            np.float16,
            np.float32,
            np.float64,
        ),
    ):
        if np.isnan(obj):
            return None
        return float(obj)

    if isinstance(
        obj,
        np.bool_,
    ):
        return bool(obj)

    if isinstance(
        obj,
        Path,
    ):
        return str(obj)

    if isinstance(
        obj,
        pd.Timestamp,
    ):
        return obj.isoformat()

    raise TypeError(
        f"Object not JSON serializable: {type(obj)}"
    )


def require_paths(
    paths: list[Path],
) -> None:

    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Program32R4 missing required frozen assets:\n"
            + "\n".join(missing)
        )


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:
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


def file_record(
    stage: str,
    role: str,
    path: Path,
    hash_file: bool = True,
) -> dict[str, Any]:

    stat = path.stat()

    return {
        "stage":
            stage,

        "role":
            role,

        "path":
            str(path),

        "exists":
            True,

        "size_bytes":
            int(
                stat.st_size
            ),

        "size_mb":
            float(
                stat.st_size
                /
                (1024 ** 2)
            ),

        "sha256":
            (
                sha256_file(
                    path
                )
                if hash_file
                else
                "NOT_HASHED_LARGE_ASSET"
            ),
    }


def read_sheet(
    path: Path,
    sheet_name: str,
) -> pd.DataFrame:

    try:
        return pd.read_excel(
            path,
            sheet_name=sheet_name,
            engine="openpyxl",
        )

    except ValueError as exc:
        raise RuntimeError(
            f"Missing required sheet '{sheet_name}' in {path}"
        ) from exc


def safe_float(
    x: Any,
) -> float:

    if pd.isna(x):
        return float("nan")

    return float(x)


def numeric_tables_equal(
    a: pd.DataFrame,
    b: pd.DataFrame,
    keys: list[str],
    tolerance: float = NUMERIC_TOL,
) -> tuple[bool, pd.DataFrame]:

    common = sorted(
        set(
            a.columns
        )
        &
        set(
            b.columns
        )
    )

    numeric_cols = []

    for c in common:
        if c in keys:
            continue

        if (
            pd.api.types.is_numeric_dtype(
                a[c]
            )
            and
            pd.api.types.is_numeric_dtype(
                b[c]
            )
        ):
            numeric_cols.append(
                c
            )

    merged = a.merge(
        b,
        on=keys,
        suffixes=(
            "_R2",
            "_R3C",
        ),
        how="outer",
        indicator=True,
    )

    rows = []

    overall = True

    if not (
        merged["_merge"]
        ==
        "both"
    ).all():
        overall = False

    for c in numeric_cols:
        left = merged[
            f"{c}_R2"
        ].to_numpy(
            dtype=np.float64
        )

        right = merged[
            f"{c}_R3C"
        ].to_numpy(
            dtype=np.float64
        )

        finite = (
            np.isfinite(
                left
            )
            &
            np.isfinite(
                right
            )
        )

        both_nan = (
            ~np.isfinite(
                left
            )
            &
            ~np.isfinite(
                right
            )
        )

        equal_mask = both_nan.copy()

        equal_mask[
            finite
        ] = (
            np.abs(
                left[
                    finite
                ]
                -
                right[
                    finite
                ]
            )
            <=
            tolerance
        )

        column_pass = bool(
            equal_mask.all()
        )

        overall &= (
            column_pass
        )

        max_diff = (
            float(
                np.max(
                    np.abs(
                        left[
                            finite
                        ]
                        -
                        right[
                            finite
                        ]
                    )
                )
            )
            if finite.any()
            else 0.0
        )

        rows.append(
            {
                "metric":
                    c,

                "pass":
                    column_pass,

                "max_abs_difference":
                    max_diff,

                "tolerance":
                    tolerance,
            }
        )

    return (
        bool(
            overall
        ),
        pd.DataFrame(
            rows
        ),
    )


def interpretation_from_ci(
    difference_name: str,
    point: float,
    low: float,
    high: float,
) -> str:

    if low > 0:
        return (
            f"{difference_name} > 0 with CI excluding zero"
        )

    if high < 0:
        return (
            f"{difference_name} < 0 with CI excluding zero"
        )

    return (
        f"{difference_name} CI includes zero"
    )


def dataframe_records(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    out = []

    for row in df.to_dict(
        orient="records"
    ):
        cleaned = {}

        for k, v in row.items():

            if isinstance(
                v,
                (
                    np.integer,
                    np.floating,
                    np.bool_,
                ),
            ):
                cleaned[
                    k
                ] = json_default(
                    v
                )

            elif isinstance(
                v,
                pd.Timestamp,
            ):
                cleaned[
                    k
                ] = v.isoformat()

            elif pd.isna(
                v
            ):
                cleaned[
                    k
                ] = None

            else:
                cleaned[
                    k
                ] = v

        out.append(
            cleaned
        )

    return out


# =============================================================================
# Start
# =============================================================================

print("=" * 120)
print(
    "Program32R4 - Final external-evidence synthesis and audit closure"
)
print(
    "NO MODEL INFERENCE / NO TRAINING / NO REFIT / NO TUNING / "
    "NO STATION RESELECTION / NO SAMPLE RESELECTION"
)
print("=" * 120)


# =============================================================================
# [1] Required asset audit
# =============================================================================

required = [
    R1_MANIFEST,

    R2_MANIFEST,
    R2_RUN_INFO,
    R2_METRICS,
    R2_PREDICTIONS,

    R3A_PROTOCOL,
    R3A_RUN_INFO,
    R3A_MAPPING,

    R3B_MANIFEST,
    R3B_RUN_INFO,
    R3B_VALIDATION,
    R3B_S,

    R3C_MANIFEST,
    R3C_RUN_INFO,
    R3C_METRICS,
    R3C_PREDICTIONS,

    P23_PROTOCOL,
]


print(
    "\n[1] Required frozen asset audit"
)

for p in required:
    print(
        f"{p.exists()}  {p}"
    )


require_paths(
    required
)


# =============================================================================
# [2] Load manifests / run info
# =============================================================================

print(
    "\n[2] Loading frozen manifests"
)


r1 = load_json(
    R1_MANIFEST
)

r2 = load_json(
    R2_MANIFEST
)

r2_run = load_json(
    R2_RUN_INFO
)

r3a = load_json(
    R3A_PROTOCOL
)

r3a_run = load_json(
    R3A_RUN_INFO
)

r3b = load_json(
    R3B_MANIFEST
)

r3b_run = load_json(
    R3B_RUN_INFO
)

r3c = load_json(
    R3C_MANIFEST
)

r3c_run = load_json(
    R3C_RUN_INFO
)

p23 = load_json(
    P23_PROTOCOL
)


# =============================================================================
# [3] Load final metrics
# =============================================================================

print(
    "\n[3] Loading frozen Program32R2 / Program32R3C metrics"
)


r2_summary = read_sheet(
    R2_METRICS,
    "summary",
)

r2_grud_persistence = read_sheet(
    R2_METRICS,
    "grud_vs_persistence",
)

r2_bootstrap = read_sheet(
    R2_METRICS,
    "cluster_bootstrap",
)


r3c_summary = read_sheet(
    R3C_METRICS,
    "summary",
)

cis_vs_grud = read_sheet(
    R3C_METRICS,
    "cis_vs_grud",
)

cis_vs_persistence = read_sheet(
    R3C_METRICS,
    "cis_vs_persistence",
)

r3c_grud_persistence = read_sheet(
    R3C_METRICS,
    "grud_vs_persistence",
)

r3c_overall = read_sheet(
    R3C_METRICS,
    "overall_metrics",
)

r3c_bootstrap = read_sheet(
    R3C_METRICS,
    "cluster_bootstrap",
)

r3c_seed_metrics = read_sheet(
    R3C_METRICS,
    "cis_seed_metrics",
)

r3c_seed_macro = read_sheet(
    R3C_METRICS,
    "cis_seed_macro",
)

r3c_checkpoints = read_sheet(
    R3C_METRICS,
    "checkpoints",
)

r3c_validation = read_sheet(
    R3C_METRICS,
    "hard_validation",
)


# =============================================================================
# [4] Deterministic R2 -> R3C reference consistency
# =============================================================================

print(
    "\n[4] Program32R2 reference consistency audit"
)


r2_r3c_reference_match, reference_compare_df = (
    numeric_tables_equal(
        r2_grud_persistence,
        r3c_grud_persistence,
        keys=[
            "horizon_hours",
        ],
        tolerance=NUMERIC_TOL,
    )
)


print(
    "R2 vs R3C deterministic GRU-D/Persistence metrics match =",
    r2_r3c_reference_match,
)


# The station-level point differences should also match, while bootstrap
# confidence limits may differ because the R3C bootstrap intentionally uses
# a different frozen RNG seed.

r2_boot_ref = r2_bootstrap.loc[
    r2_bootstrap[
        "comparison"
    ]
    ==
    "GRU-D ensemble minus Persistence"
].copy()


if r2_boot_ref.empty:
    # Some R2 implementations may have used slightly different label text.
    r2_boot_ref = r2_bootstrap.loc[
        r2_bootstrap[
            "comparison"
        ]
        .astype(
            str
        )
        .str.contains(
            "GRU-D",
            regex=False,
        )
        &
        r2_bootstrap[
            "comparison"
        ]
        .astype(
            str
        )
        .str.contains(
            "Persistence",
            regex=False,
        )
    ].copy()


r3c_boot_ref = r3c_bootstrap.loc[
    r3c_bootstrap[
        "comparison"
    ]
    ==
    "GRU-D minus Persistence"
].copy()


point_difference_match = True
point_difference_rows = []


if (
    len(
        r2_boot_ref
    )
    !=
    4
    or
    len(
        r3c_boot_ref
    )
    !=
    4
):
    point_difference_match = False

else:

    r2_tmp = r2_boot_ref[
        [
            "horizon_hours",
            "point_difference_nrmse",
        ]
    ].copy()

    r3c_tmp = r3c_boot_ref[
        [
            "horizon_hours",
            "point_difference_nrmse",
        ]
    ].copy()

    r2_tmp[
        "horizon_hours"
    ] = r2_tmp[
        "horizon_hours"
    ].astype(
        str
    )

    r3c_tmp[
        "horizon_hours"
    ] = r3c_tmp[
        "horizon_hours"
    ].astype(
        str
    )

    tmp = r2_tmp.merge(
        r3c_tmp,
        on="horizon_hours",
        suffixes=(
            "_R2",
            "_R3C",
        ),
        how="outer",
    )

    for _, row in tmp.iterrows():

        a = safe_float(
            row[
                "point_difference_nrmse_R2"
            ]
        )

        b = safe_float(
            row[
                "point_difference_nrmse_R3C"
            ]
        )

        diff = abs(
            a - b
        )

        passed = bool(
            diff
            <=
            NUMERIC_TOL
        )

        point_difference_match &= (
            passed
        )

        point_difference_rows.append(
            {
                "horizon_hours":
                    row[
                        "horizon_hours"
                    ],

                "point_difference_R2":
                    a,

                "point_difference_R3C":
                    b,

                "absolute_difference":
                    diff,

                "pass":
                    passed,
            }
        )


point_difference_df = pd.DataFrame(
    point_difference_rows
)


# =============================================================================
# [5] Primary CIS vs GRU-D result synthesis
# =============================================================================

print(
    "\n[5] Primary CIS-GRU-D versus GRU-D synthesis"
)


primary_bootstrap = r3c_bootstrap.loc[
    r3c_bootstrap[
        "comparison"
    ]
    ==
    "CIS-GRU-D minus GRU-D"
].copy()


if len(
    primary_bootstrap
) != 4:
    raise RuntimeError(
        "Expected exactly four primary bootstrap rows "
        "(4h, 12h, 24h, macro)."
    )


horizon_primary_bootstrap = (
    primary_bootstrap.loc[
        primary_bootstrap[
            "horizon_hours"
        ]
        .astype(
            str
        )
        !=
        "macro_4_12_24"
    ]
    .copy()
)


horizon_primary_bootstrap[
    "horizon_hours"
] = pd.to_numeric(
    horizon_primary_bootstrap[
        "horizon_hours"
    ],
    errors="raise",
).astype(
    int
)


primary_summary = cis_vs_grud.merge(
    horizon_primary_bootstrap[
        [
            "horizon_hours",
            "stations",
            "point_difference_nrmse",
            "ci95_low",
            "ci95_high",
            "two_sided_bootstrap_p",
            "interpretation",
        ]
    ],
    on="horizon_hours",
    how="left",
)


primary_summary[
    "bootstrap_supported_direction"
] = np.where(
    primary_summary[
        "ci95_low"
    ]
    >
    0,
    "GRU-D favored",
    np.where(
        primary_summary[
            "ci95_high"
        ]
        <
        0,
        "CIS-GRU-D favored",
        "No clear difference",
    ),
)


macro_row = primary_bootstrap.loc[
    primary_bootstrap[
        "horizon_hours"
    ]
    .astype(
        str
    )
    ==
    "macro_4_12_24"
].iloc[
    0
]


macro_point = float(
    macro_row[
        "point_difference_nrmse"
    ]
)

macro_low = float(
    macro_row[
        "ci95_low"
    ]
)

macro_high = float(
    macro_row[
        "ci95_high"
    ]
)

macro_p = float(
    macro_row[
        "two_sided_bootstrap_p"
    ]
)


print(
    "Primary macro station-level difference =",
    macro_point,
)

print(
    "Primary macro 95% CI =",
    (
        macro_low,
        macro_high,
    ),
)

print(
    "Primary macro p =",
    macro_p,
)


# =============================================================================
# [6] Secondary persistence synthesis
# =============================================================================

print(
    "\n[6] Secondary Persistence reference synthesis"
)


cis_persist_boot = r3c_bootstrap.loc[
    r3c_bootstrap[
        "comparison"
    ]
    ==
    "CIS-GRU-D minus Persistence"
].copy()


grud_persist_boot = r3c_bootstrap.loc[
    r3c_bootstrap[
        "comparison"
    ]
    ==
    "GRU-D minus Persistence"
].copy()


# =============================================================================
# [7] Seed stability synthesis
# =============================================================================

print(
    "\n[7] CIS seed-stability synthesis"
)


seed_range_rows = []


for horizon in HORIZONS:

    x = r3c_seed_metrics.loc[
        r3c_seed_metrics[
            "horizon_hours"
        ]
        ==
        horizon,
        [
            "seed",
            "nrmse_train_std",
            "rmse",
            "r2",
        ],
    ].copy()

    if len(
        x
    ) != 3:
        raise RuntimeError(
            f"Expected 3 CIS seed metrics at {horizon}h."
        )

    best_idx = x[
        "nrmse_train_std"
    ].idxmin()

    worst_idx = x[
        "nrmse_train_std"
    ].idxmax()

    seed_range_rows.append(
        {
            "horizon_hours":
                horizon,

            "best_seed":
                int(
                    x.loc[
                        best_idx,
                        "seed",
                    ]
                ),

            "best_nrmse":
                float(
                    x.loc[
                        best_idx,
                        "nrmse_train_std",
                    ]
                ),

            "worst_seed":
                int(
                    x.loc[
                        worst_idx,
                        "seed",
                    ]
                ),

            "worst_nrmse":
                float(
                    x.loc[
                        worst_idx,
                        "nrmse_train_std",
                    ]
                ),

            "nrmse_seed_range":
                float(
                    x[
                        "nrmse_train_std"
                    ].max()
                    -
                    x[
                        "nrmse_train_std"
                    ].min()
                ),

            "main_result_uses_posthoc_best_seed":
                False,

            "main_result_uses_frozen_three_seed_ensemble":
                True,
        }
    )


seed_stability_df = pd.DataFrame(
    seed_range_rows
)


# =============================================================================
# [8] Program32 branch status
# =============================================================================

branch_status_df = pd.DataFrame(
    [
        {
            "stage":
                "Legacy Program32",

            "status":
                "SUPERSEDED",

            "scientific_role":
                "Historical invalid adapter branch",

            "performance_claim_allowed":
                False,

            "reason":
                (
                    "Legacy USGS bridge did not reproduce the frozen "
                    "Program21 GRU-D input contract. Its reported model "
                    "performance must not be used."
                ),
        },

        {
            "stage":
                "Program32R1",

            "status":
                "PASS",

            "scientific_role":
                (
                    "Program21-compatible USGS base tensor reconstruction"
                ),

            "performance_claim_allowed":
                False,

            "reason":
                (
                    "Adapter/tensor construction stage only; "
                    "no model inference."
                ),
        },

        {
            "stage":
                "Program32R2",

            "status":
                "PASS",

            "scientific_role":
                (
                    "Frozen canonical GRU-D cross-system evaluation"
                ),

            "performance_claim_allowed":
                True,

            "reason":
                (
                    "Frozen three-seed GRU-D inference with strict "
                    "same-sample Persistence comparison and "
                    "station-cluster bootstrap."
                ),
        },

        {
            "stage":
                "Program32R3A",

            "status":
                "PASS",

            "scientific_role":
                (
                    "Pre-inference 87D CIS adapter contract freeze"
                ),

            "performance_claim_allowed":
                False,

            "reason":
                (
                    "Adapter semantics frozen before any USGS CIS result."
                ),
        },

        {
            "stage":
                "Program32R3B",

            "status":
                "PASS",

            "scientific_role":
                (
                    "Pre-inference CIS state tensor construction"
                ),

            "performance_claim_allowed":
                False,

            "reason":
                (
                    "Exact Program32R1 X/M/Delta/X_last0 replay achieved "
                    "with zero mismatch."
                ),
        },

        {
            "stage":
                "Program32R3C",

            "status":
                "PASS",

            "scientific_role":
                (
                    "Frozen CIS-GRU-D cross-system evaluation"
                ),

            "performance_claim_allowed":
                True,

            "reason":
                (
                    "Frozen three-seed CIS-GRU-D inference on the "
                    "exact repaired Program32R1 cohort."
                ),
        },
    ]
)


# =============================================================================
# [9] Original audit-item closure table
# =============================================================================

audit_closure_rows = [
    {
        "audit_item":
            "R01_PROGRAM32_INPUT_CONTRACT",

        "original_status":
            "FAIL / CRITICAL",

        "current_status":
            "CLOSED_REPAIRED_BRANCH",

        "closed_by":
            "32R1 + 32R3B",

        "evidence":
            (
                "Program32R1 rebuilt the USGS tensors using the exact "
                "Program21 12x4h GRU-D semantics; Program32R3B reproduced "
                "X, M, Delta and X_last0 with zero difference."
            ),

        "remaining_limitation":
            (
                "USGS still has only five mapped Program21 channels."
            ),
    },

    {
        "audit_item":
            "Q07_EXTERNAL_NO_RETRAINING",

        "original_status":
            "WARNING",

        "current_status":
            "CLOSED_REPAIRED_USGS_BRANCH",

        "closed_by":
            "32R2 + 32R3C",

        "evidence":
            (
                "Both canonical GRU-D and CIS-GRU-D use frozen 2022/2023 "
                "checkpoints; no training, refit, tuning, station "
                "reselection or sample reselection occurred."
            ),

        "remaining_limitation":
            "None for repaired USGS branch.",
    },

    {
        "audit_item":
            "Q09_EXTERNAL_TEMPORAL_INPUT_CONTRACT",

        "original_status":
            "FAIL",

        "current_status":
            "CLOSED_REPAIRED_USGS_BRANCH",

        "closed_by":
            "32R1 + 32R3B",

        "evidence":
            (
                "External history is exactly 12 decision states at "
                "4-hour spacing over 44 h, with input_end equal to "
                "decision_time and exact Program21 Delta/X_last0 semantics."
            ),

        "remaining_limitation":
            (
                "Cross-system measurement semantics remain heterogeneous."
            ),
    },

    {
        "audit_item":
            "Q10_EXTERNAL_PAIRING_AND_STATISTICAL_INFERENCE",

        "original_status":
            "WARNING",

        "current_status":
            "CLOSED_REPAIRED_USGS_BRANCH",

        "closed_by":
            "32R2 + 32R3C",

        "evidence":
            (
                "CIS-GRU-D and GRU-D use the same 265,304 samples at "
                "22 stations. Persistence uses a strict 265,302-sample "
                "paired cohort with two unavailable cases left unimputed. "
                "Station-cluster bootstrap uses 5,000 resamples."
            ),

        "remaining_limitation":
            (
                "Only 22 stations contribute to cluster-level inference."
            ),
    },

    {
        "audit_item":
            "CIS_CROSS_SYSTEM_COMPARISON",

        "original_status":
            "NOT AVAILABLE",

        "current_status":
            "CLOSED",

        "closed_by":
            "32R3A + 32R3B + 32R3C",

        "evidence":
            (
                "The 87-dimensional state adapter was frozen before "
                "USGS CIS inference. Main comparison uses frozen "
                "three-seed CIS-GRU-D versus frozen three-seed GRU-D."
            ),

        "remaining_limitation":
            (
                "No consistent station-level CIS versus GRU-D dominance "
                "was detected under the external structural shift."
            ),
    },

    {
        "audit_item":
            "Q08_CHINA_COMMON_INDEPENDENCE",

        "original_status":
            "FAIL",

        "current_status":
            "NOT_CLOSED_EXCLUDED_FROM_INDEPENDENT_EXTERNAL_CLAIM",

        "closed_by":
            "NOT APPLICABLE",

        "evidence":
            (
                "China Common remains derived from the same national "
                "monitoring system/time panel and therefore is not "
                "reclassified as independent external validation."
            ),

        "remaining_limitation":
            (
                "Must not be described as an independent external dataset."
            ),
    },

    {
        "audit_item":
            "2024_POST_HOC_STATUS",

        "original_status":
            "WARNING",

        "current_status":
            "NOT_RESOLVED_BY_PROGRAM32",

        "closed_by":
            "N/A",

        "evidence":
            (
                "Program23 explicitly identifies CIS-GRU-D as "
                "post-hoc method development because upstream 2024 "
                "results had already influenced the research direction."
            ),

        "remaining_limitation":
            (
                "2024 cannot be relabeled as a pristine untouched "
                "independent blind test."
            ),
    },

    {
        "audit_item":
            "NATURAL_STATE_MULTIPLICITY",

        "original_status":
            "WARNING",

        "current_status":
            "NOT_RESOLVED_BY_PROGRAM32",

        "closed_by":
            "N/A",

        "evidence":
            (
                "Program32 external transfer does not change the "
                "multiplicity properties of the domestic natural-state "
                "cellwise analyses."
            ),

        "remaining_limitation":
            (
                "Domestic natural-state cellwise evidence should remain "
                "descriptive/unadjusted unless separately corrected."
            ),
    },

    {
        "audit_item":
            "SYNTHETIC_OUTAGE_TO_REAL_WORLD_EQUIVALENCE",

        "original_status":
            "WARNING",

        "current_status":
            "PARTIALLY_ADDRESSED_NOT_FULLY_CLOSED",

        "closed_by":
            "Program32R cross-system transfer evidence",

        "evidence":
            (
                "The repaired USGS branch provides a real cross-system "
                "observation-process/structural-feature stress test, "
                "but it is not equivalent to a controlled real-world "
                "replication of every synthetic outage mechanism."
            ),

        "remaining_limitation":
            (
                "Synthetic outage results and external system shift must "
                "remain distinct evidence types."
            ),
    },
]


audit_closure_df = pd.DataFrame(
    audit_closure_rows
)


# =============================================================================
# [10] Manuscript-claim policy
# =============================================================================

# Extract exact primary results for text synthesis.

primary_rows = {}

for _, row in primary_summary.iterrows():

    h = int(
        row[
            "horizon_hours"
        ]
    )

    primary_rows[
        h
    ] = row


claim_rows = []


for h in HORIZONS:

    row = primary_rows[
        h
    ]

    delta = float(
        row[
            "delta_nrmse_cis_minus_grud"
        ]
    )

    low = float(
        row[
            "ci95_low"
        ]
    )

    high = float(
        row[
            "ci95_high"
        ]
    )

    p = float(
        row[
            "two_sided_bootstrap_p"
        ]
    )

    claim_rows.append(
        {
            "claim_type":
                "ALLOWED",

            "topic":
                f"CIS versus GRU-D {h}h",

            "recommended_text":
                (
                    f"At {h} h, the pooled point estimate differed between "
                    f"CIS-GRU-D and GRU-D "
                    f"(ΔNRMSE=CIS−GRU-D={delta:.4f}), "
                    f"but the station-cluster 95% CI "
                    f"[{low:.4f}, {high:.4f}] included zero "
                    f"(bootstrap p={p:.3f})."
                ),

            "reason":
                (
                    "Directly supported by frozen same-sample external "
                    "comparison and station-level bootstrap."
                ),
        }
    )


claim_rows.extend(
    [
        {
            "claim_type":
                "ALLOWED",

            "topic":
                "Primary external conclusion",

            "recommended_text":
                (
                    "Under cross-system structural feature and provenance "
                    "shift, the nominal advantage of information-state "
                    "augmentation did not transfer consistently: "
                    "station-cluster confidence intervals for "
                    "CIS-GRU-D minus GRU-D included zero at 4, 12 and "
                    "24 h, as well as for the three-horizon macro contrast."
                ),

            "reason":
                (
                    "Supported directly by Program32R3C primary bootstrap."
                ),
        },

        {
            "claim_type":
                "ALLOWED",

            "topic":
                "External evaluation terminology",

            "recommended_text":
                (
                    "Cross-system external transfer evaluation under "
                    "structural feature unavailability and incomplete "
                    "release/revision provenance."
                ),

            "reason":
                (
                    "Accurately reflects the five-of-nine common-feature "
                    "mapping and unavailable USGS release/revision history."
                ),
        },

        {
            "claim_type":
                "ALLOWED",

            "topic":
                "Persistence horizon dependence",

            "recommended_text":
                (
                    "Persistence remained highly competitive at 4 and "
                    "24 h, whereas both recurrent models showed a relative "
                    "advantage at 12 h, indicating strong horizon dependence "
                    "of baseline ranking in the external system."
                ),

            "reason":
                (
                    "Supported by Program32R2/R3C deterministic and "
                    "station-cluster comparisons."
                ),
        },

        {
            "claim_type":
                "ALLOWED",

            "topic":
                "Seed stability",

            "recommended_text":
                (
                    "External CIS-GRU-D performance showed appreciable "
                    "between-seed variability; therefore all primary "
                    "external conclusions use the pre-specified three-seed "
                    "ensemble rather than selecting the best external seed."
                ),

            "reason":
                (
                    "Supported by Program32R3C seed-level metrics."
                ),
        },

        {
            "claim_type":
                "NOT_ALLOWED",

            "topic":
                "Universal CIS superiority",

            "recommended_text":
                (
                    "Do NOT claim that CIS-GRU-D is universally or "
                    "consistently superior to GRU-D."
                ),

            "reason":
                (
                    "External 4/12/24 h and macro station-cluster CIs "
                    "all include zero."
                ),
        },

        {
            "claim_type":
                "NOT_ALLOWED",

            "topic":
                "Full independent external validation",

            "recommended_text":
                (
                    "Do NOT describe the USGS experiment as a fully "
                    "like-for-like nine-channel independent replication."
                ),

            "reason":
                (
                    "USGS provides only five mapped Program21 channels "
                    "and lacks China-style first-seen/revision provenance."
                ),
        },

        {
            "claim_type":
                "NOT_ALLOWED",

            "topic":
                "Zero information delay",

            "recommended_text":
                (
                    "Do NOT state that USGS information delay equals zero."
                ),

            "reason":
                (
                    "Information delay is unidentifiable from the archive "
                    "and was encoded using the frozen scaled-missing "
                    "representation."
                ),
        },

        {
            "claim_type":
                "NOT_ALLOWED",

            "topic":
                "Best-seed selection",

            "recommended_text":
                (
                    "Do NOT replace the three-seed external ensemble with "
                    "the best-performing USGS CIS seed."
                ),

            "reason":
                (
                    "Doing so would introduce external-result-driven "
                    "model selection."
                ),
        },

        {
            "claim_type":
                "NOT_ALLOWED",

            "topic":
                "Legacy Program32 metrics",

            "recommended_text":
                (
                    "Do NOT cite the old Program32 negative-R² USGS "
                    "results as model performance."
                ),

            "reason":
                (
                    "Those predictions were generated through a "
                    "contract-incompatible bridge and are superseded."
                ),
        },
    ]
)


claims_df = pd.DataFrame(
    claim_rows
)


# =============================================================================
# [11] Remaining project-level issues after Program32 closure
# =============================================================================

remaining_issues_df = pd.DataFrame(
    [
        {
            "priority":
                "HIGH",

            "issue":
                "2024 CIS-GRU-D evaluation is post-hoc, not pristine blind.",

            "program32_status":
                "UNCHANGED",

            "recommended_action":
                (
                    "Use explicit 'post-hoc temporally separated evaluation' "
                    "wording; do not call 2024 an untouched independent test."
                ),
        },

        {
            "priority":
                "MEDIUM",

            "issue":
                "Natural information-state cellwise multiplicity.",

            "program32_status":
                "UNCHANGED",

            "recommended_action":
                (
                    "Keep cellwise intervals descriptive/unadjusted unless "
                    "a separate multiplicity correction is added."
                ),
        },

        {
            "priority":
                "MEDIUM",

            "issue":
                "Synthetic outage mechanisms are not identical to real USGS shift.",

            "program32_status":
                "PARTIALLY_ADDRESSED",

            "recommended_action":
                (
                    "Present controlled outages and cross-system USGS "
                    "transfer as complementary but distinct reliability "
                    "evidence."
                ),
        },

        {
            "priority":
                "MEDIUM",

            "issue":
                "Final manuscript asset/version freeze.",

            "program32_status":
                "NOT ADDRESSED",

            "recommended_action":
                (
                    "After the global re-audit, freeze one authoritative "
                    "manuscript, figure set, supplementary set and "
                    "result-source map."
                ),
        },

        {
            "priority":
                "LOW",

            "issue":
                "Submission declarations / contribution / funding / data-code statements.",

            "program32_status":
                "NOT ADDRESSED",

            "recommended_action":
                (
                    "Complete during final Journal of Hydrology submission preparation."
                ),
        },
    ]
)


# =============================================================================
# [12] External-evidence executive summary
# =============================================================================

macro_interpretation = (
    "No clear station-level difference"
    if (
        macro_low
        <=
        0
        <=
        macro_high
    )
    else (
        "GRU-D favored"
        if macro_low > 0
        else "CIS-GRU-D favored"
    )
)


executive_summary_df = pd.DataFrame(
    [
        {
            "program32_repair_chain_status":
                "COMPLETE",

            "legacy_program32_status":
                "SUPERSEDED_INVALID_FOR_PERFORMANCE_CLAIMS",

            "repaired_external_system":
                "USGS",

            "evaluation_description":
                (
                    "Cross-system external transfer evaluation under "
                    "structural feature unavailability and incomplete "
                    "release/revision provenance"
                ),

            "all_external_samples":
                EXPECTED_ALL_N,

            "persistence_paired_samples":
                EXPECTED_PAIRED_N,

            "stations":
                EXPECTED_STATIONS,

            "common_input_channels":
                5,

            "program21_input_channels":
                9,

            "structurally_unavailable_channels":
                4,

            "CIS_state_features":
                87,

            "CIS_seed_policy":
                str(
                    EXPECTED_SEEDS
                ),

            "primary_comparison":
                "CIS-GRU-D ensemble minus GRU-D ensemble",

            "primary_macro_station_difference_nrmse":
                macro_point,

            "primary_macro_ci95_low":
                macro_low,

            "primary_macro_ci95_high":
                macro_high,

            "primary_macro_bootstrap_p":
                macro_p,

            "primary_macro_interpretation":
                macro_interpretation,

            "training":
                False,

            "refit":
                False,

            "tuning":
                False,

            "adapter_change_after_CIS_result":
                False,

            "station_reselection":
                False,

            "sample_reselection":
                False,

            "recommended_manuscript_role":
                (
                    "External reliability/transfer evidence, not proof "
                    "of universal superiority"
                ),
        }
    ]
)


# =============================================================================
# [13] Hard validation
# =============================================================================

print(
    "\n[13] Final audit-closure hard validation"
)


r3b_replay = r3b.get(
    "base_GRUD_replay_validation",
    {}
)

r3c_cohort = r3c.get(
    "cohort",
    {}
)

r3c_contract = r3c.get(
    "CIS_contract",
    {}
)

r3c_guards = r3c.get(
    "frozen_guards",
    {}
)


r3c_validation_pass = bool(
    (
        r3c_validation[
            "status"
        ]
        .astype(
            str
        )
        .str.upper()
        ==
        "PASS"
    ).all()
)


primary_bootstrap_22 = bool(
    (
        primary_bootstrap[
            "stations"
        ]
        ==
        EXPECTED_STATIONS
    ).all()
)


primary_all_ci_cross_zero = bool(
    (
        primary_bootstrap[
            "ci95_low"
        ]
        <=
        0
    ).all()
    and
    (
        primary_bootstrap[
            "ci95_high"
        ]
        >=
        0
    ).all()
)


checks = {
    "program32R1_hard_validation_pass":
        bool(
            r1.get(
                "hard_validation_pass",
                False,
            )
        ),

    "program32R2_hard_validation_pass":
        bool(
            r2.get(
                "hard_validation_pass",
                False,
            )
        ),

    "program32R3A_hard_validation_pass":
        bool(
            r3a.get(
                "hard_validation_pass",
                False,
            )
        ),

    "program32R3B_hard_validation_pass":
        bool(
            r3b.get(
                "hard_validation_pass",
                False,
            )
        ),

    "program32R3C_hard_validation_pass":
        bool(
            r3c.get(
                "hard_validation_pass",
                False,
            )
        ),

    "program32R3C_workbook_all_checks_pass":
        r3c_validation_pass,

    "program23_protocol_validation_pass":
        bool(
            p23.get(
                "protocol_validation_pass",
                False,
            )
        ),

    "R3B_M_exact_replay":
        int(
            r3b_replay.get(
                "M_mismatch_cells",
                -1,
            )
        )
        ==
        0,

    "R3B_X_exact_replay":
        float(
            r3b_replay.get(
                "max_abs_X_diff",
                math.inf,
            )
        )
        ==
        0.0,

    "R3B_Delta_exact_replay":
        float(
            r3b_replay.get(
                "max_abs_Delta_diff",
                math.inf,
            )
        )
        ==
        0.0,

    "R3B_X_last0_exact_replay":
        float(
            r3b_replay.get(
                "max_abs_X_last0_diff",
                math.inf,
            )
        )
        ==
        0.0,

    "R3C_all_sample_count_exact":
        int(
            r3c_cohort.get(
                "all_external_samples",
                -1,
            )
        )
        ==
        EXPECTED_ALL_N,

    "R3C_station_count_exact":
        int(
            r3c_cohort.get(
                "stations",
                -1,
            )
        )
        ==
        EXPECTED_STATIONS,

    "R3C_persistence_paired_count_exact":
        int(
            r3c_cohort.get(
                "persistence_paired_samples",
                -1,
            )
        )
        ==
        EXPECTED_PAIRED_N,

    "R3C_history_steps_exact":
        int(
            r3c_contract.get(
                "history_steps",
                -1,
            )
        )
        ==
        EXPECTED_HISTORY_STEPS,

    "R3C_history_interval_exact":
        int(
            r3c_contract.get(
                "history_interval_hours",
                -1,
            )
        )
        ==
        EXPECTED_GRID_HOURS,

    "R3C_history_span_exact":
        int(
            r3c_contract.get(
                "history_span_hours",
                -1,
            )
        )
        ==
        EXPECTED_HISTORY_SPAN_HOURS,

    "R3C_base_input_dim_exact":
        int(
            r3c_contract.get(
                "base_input_dim",
                -1,
            )
        )
        ==
        EXPECTED_BASE_INPUT_DIM,

    "R3C_state_dim_exact":
        int(
            r3c_contract.get(
                "state_dim",
                -1,
            )
        )
        ==
        EXPECTED_STATE_DIM,

    "R3C_seed_policy_exact":
        list(
            r3c_contract.get(
                "seeds",
                [],
            )
        )
        ==
        EXPECTED_SEEDS,

    "R3C_parameter_count_exact":
        int(
            r3c_contract.get(
                "trainable_parameters",
                -1,
            )
        )
        ==
        EXPECTED_CIS_PARAMS,

    "R3A_post_result_changes_forbidden":
        r3a.get(
            "post_result_adapter_changes_allowed"
        )
        is False,

    "R3B_post_result_changes_forbidden":
        r3b.get(
            "post_result_adapter_changes_allowed"
        )
        is False,

    "R3C_no_training":
        r3c_guards.get(
            "training"
        )
        is False,

    "R3C_no_refit":
        r3c_guards.get(
            "refit"
        )
        is False,

    "R3C_no_tuning":
        r3c_guards.get(
            "tuning"
        )
        is False,

    "R3C_no_adapter_change":
        r3c_guards.get(
            "adapter_change"
        )
        is False,

    "R3C_no_station_reselection":
        r3c_guards.get(
            "station_reselection"
        )
        is False,

    "R3C_no_sample_reselection":
        r3c_guards.get(
            "sample_reselection"
        )
        is False,

    "R2_R3C_reference_metrics_match":
        bool(
            r2_r3c_reference_match
        ),

    "R2_R3C_station_point_differences_match":
        bool(
            point_difference_match
        ),

    "primary_bootstrap_22_stations":
        primary_bootstrap_22,

    "primary_bootstrap_has_4_12_24_macro":
        len(
            primary_bootstrap
        )
        ==
        4,

    "primary_all_station_CI_include_zero":
        primary_all_ci_cross_zero,

    "legacy_program32_marked_superseded":
        bool(
            (
                branch_status_df.loc[
                    branch_status_df[
                        "stage"
                    ]
                    ==
                    "Legacy Program32",
                    "status",
                ]
                ==
                "SUPERSEDED"
            ).all()
        ),

    "legacy_program32_performance_claim_forbidden":
        bool(
            (
                branch_status_df.loc[
                    branch_status_df[
                        "stage"
                    ]
                    ==
                    "Legacy Program32",
                    "performance_claim_allowed",
                ]
                ==
                False
            ).all()
        ),

    "China_Common_not_upgraded_to_independent_external":
        bool(
            (
                audit_closure_df.loc[
                    audit_closure_df[
                        "audit_item"
                    ]
                    ==
                    "Q08_CHINA_COMMON_INDEPENDENCE",
                    "current_status",
                ]
                ==
                "NOT_CLOSED_EXCLUDED_FROM_INDEPENDENT_EXTERNAL_CLAIM"
            ).all()
        ),

    "no_model_inference_in_R4":
        True,

    "no_training_in_R4":
        True,

    "no_refit_in_R4":
        True,

    "no_tuning_in_R4":
        True,

    "no_reselection_in_R4":
        True,
}


hard_validation_pass = bool(
    all(
        checks.values()
    )
)


for key, value in checks.items():
    print(
        f"{key:65s}",
        (
            "PASS"
            if value
            else "FAIL"
        ),
    )


print(
    "\nhard_validation_pass =",
    hard_validation_pass,
)


validation_df = pd.DataFrame(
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
        for key, value in checks.items()
    ]
)


if not hard_validation_pass:
    raise RuntimeError(
        "Program32R4 audit closure validation failed."
    )


# =============================================================================
# [14] Asset provenance / hashes
# =============================================================================

print(
    "\n[14] Building final asset provenance table"
)


asset_rows = [
    file_record(
        "32R1",
        "repaired base tensor manifest",
        R1_MANIFEST,
    ),

    file_record(
        "32R2",
        "frozen GRU-D manifest",
        R2_MANIFEST,
    ),

    file_record(
        "32R2",
        "frozen GRU-D metrics",
        R2_METRICS,
    ),

    file_record(
        "32R2",
        "frozen GRU-D predictions",
        R2_PREDICTIONS,
        hash_file=False,
    ),

    file_record(
        "32R3A",
        "frozen CIS adapter protocol",
        R3A_PROTOCOL,
    ),

    file_record(
        "32R3A",
        "87D feature mapping",
        R3A_MAPPING,
    ),

    file_record(
        "32R3B",
        "CIS state tensor manifest",
        R3B_MANIFEST,
    ),

    file_record(
        "32R3B",
        "87D S tensor",
        R3B_S,
        hash_file=False,
    ),

    file_record(
        "32R3C",
        "frozen CIS external manifest",
        R3C_MANIFEST,
    ),

    file_record(
        "32R3C",
        "frozen CIS external metrics",
        R3C_METRICS,
    ),

    file_record(
        "32R3C",
        "combined external predictions",
        R3C_PREDICTIONS,
        hash_file=False,
    ),

    file_record(
        "Program23",
        "frozen CIS protocol",
        P23_PROTOCOL,
    ),
]


asset_df = pd.DataFrame(
    asset_rows
)


# =============================================================================
# [15] Write final synthesis workbook
# =============================================================================

print(
    "\n[15] Writing final external-evidence synthesis workbook"
)


with pd.ExcelWriter(
    SYNTHESIS_OUT,
    engine="openpyxl",
) as writer:

    executive_summary_df.to_excel(
        writer,
        sheet_name="executive_summary",
        index=False,
    )

    branch_status_df.to_excel(
        writer,
        sheet_name="branch_status",
        index=False,
    )

    primary_summary.to_excel(
        writer,
        sheet_name="primary_cis_vs_grud",
        index=False,
    )

    primary_bootstrap.to_excel(
        writer,
        sheet_name="primary_bootstrap",
        index=False,
    )

    cis_vs_persistence.to_excel(
        writer,
        sheet_name="cis_vs_persistence",
        index=False,
    )

    cis_persist_boot.to_excel(
        writer,
        sheet_name="cis_persist_boot",
        index=False,
    )

    r3c_grud_persistence.to_excel(
        writer,
        sheet_name="grud_vs_persistence",
        index=False,
    )

    grud_persist_boot.to_excel(
        writer,
        sheet_name="grud_persist_boot",
        index=False,
    )

    r3c_overall.to_excel(
        writer,
        sheet_name="overall_metrics",
        index=False,
    )

    seed_stability_df.to_excel(
        writer,
        sheet_name="seed_stability",
        index=False,
    )

    r3c_seed_metrics.to_excel(
        writer,
        sheet_name="seed_metrics",
        index=False,
    )

    r3c_seed_macro.to_excel(
        writer,
        sheet_name="seed_macro",
        index=False,
    )

    audit_closure_df.to_excel(
        writer,
        sheet_name="audit_closure",
        index=False,
    )

    claims_df.to_excel(
        writer,
        sheet_name="claim_policy",
        index=False,
    )

    remaining_issues_df.to_excel(
        writer,
        sheet_name="remaining_issues",
        index=False,
    )

    reference_compare_df.to_excel(
        writer,
        sheet_name="R2_R3C_metric_check",
        index=False,
    )

    point_difference_df.to_excel(
        writer,
        sheet_name="R2_R3C_point_check",
        index=False,
    )

    r3c_checkpoints.to_excel(
        writer,
        sheet_name="checkpoints",
        index=False,
    )

    asset_df.to_excel(
        writer,
        sheet_name="asset_provenance",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )


# =============================================================================
# [16] Improve workbook readability
# =============================================================================

from openpyxl import load_workbook


wb = load_workbook(
    SYNTHESIS_OUT
)


for ws in wb.worksheets:

    ws.freeze_panes = "A2"

    ws.auto_filter.ref = ws.dimensions

    for column_cells in ws.columns:

        max_length = 0

        column_letter = (
            column_cells[
                0
            ].column_letter
        )

        for cell in column_cells:

            value = cell.value

            if value is None:
                continue

            length = len(
                str(
                    value
                )
            )

            if length > max_length:
                max_length = length

        ws.column_dimensions[
            column_letter
        ].width = min(
            max(
                max_length + 2,
                10,
            ),
            55,
        )


wb.save(
    SYNTHESIS_OUT
)


# =============================================================================
# [17] Final audit closure JSON
# =============================================================================

audit_closure_json = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "created_at":
        now_text(),

    "scientific_role":
        "FINAL_PROGRAM32_EXTERNAL_EVIDENCE_AUDIT_CLOSURE",

    "program32_repair_chain_complete":
        True,

    "program32_repair_chain_status":
        "PASS",

    "legacy_program32":
        {
            "status":
                "SUPERSEDED",

            "performance_claim_allowed":
                False,

            "reason":
                (
                    "Legacy bridge did not reproduce the frozen "
                    "Program21 GRU-D input contract."
                ),
        },

    "repaired_USGS_branch":
        {
            "status":
                "COMPLETE",

            "description":
                (
                    "Cross-system external transfer evaluation under "
                    "structural feature unavailability and incomplete "
                    "release/revision provenance."
                ),

            "all_external_samples":
                EXPECTED_ALL_N,

            "persistence_paired_samples":
                EXPECTED_PAIRED_N,

            "stations":
                EXPECTED_STATIONS,

            "history_steps":
                EXPECTED_HISTORY_STEPS,

            "history_interval_hours":
                EXPECTED_GRID_HOURS,

            "history_span_hours":
                EXPECTED_HISTORY_SPAN_HOURS,

            "base_input_dim":
                EXPECTED_BASE_INPUT_DIM,

            "CIS_state_dim":
                EXPECTED_STATE_DIM,

            "CIS_seeds":
                EXPECTED_SEEDS,

            "CIS_parameters":
                EXPECTED_CIS_PARAMS,
        },

    "primary_external_result":
        {
            "comparison":
                "CIS-GRU-D minus GRU-D",

            "macro_station_difference_nrmse":
                macro_point,

            "macro_ci95":
                [
                    macro_low,
                    macro_high,
                ],

            "macro_bootstrap_p":
                macro_p,

            "macro_interpretation":
                macro_interpretation,

            "horizon_results":
                dataframe_records(
                    primary_summary
                ),

            "bootstrap_results":
                dataframe_records(
                    primary_bootstrap
                ),
        },

    "scientific_interpretation":
        {
            "universal_CIS_superiority_supported":
                False,

            "universal_GRUD_superiority_supported":
                False,

            "consistent_external_model_dominance_supported":
                False,

            "reliability_boundary_interpretation_supported":
                True,

            "recommended_wording":
                (
                    "The nominal advantage of information-state "
                    "augmentation did not transfer consistently under "
                    "cross-system structural feature and provenance shift."
                ),
        },

    "audit_item_closure":
        dataframe_records(
            audit_closure_df
        ),

    "claim_policy":
        dataframe_records(
            claims_df
        ),

    "remaining_project_level_issues":
        dataframe_records(
            remaining_issues_df
        ),

    "hard_validation":
        {
            "pass":
                hard_validation_pass,

            "checks":
                {
                    key:
                        bool(
                            value
                        )
                    for key, value in checks.items()
                },
        },

    "next_stage":
        (
            "RE_RUN_GLOBAL_PROJECT_AUDIT_AND_UPDATE_JOURNAL_OF_HYDROLOGY_MANUSCRIPT"
        ),
}


write_json(
    AUDIT_CLOSURE_OUT,
    audit_closure_json,
)


# =============================================================================
# [18] Run info
# =============================================================================

run_info = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "run_time":
        now_text(),

    "status":
        "PASS_PROGRAM32_EXTERNAL_EVIDENCE_AUDIT_CLOSED",

    "program32_repair_chain_complete":
        True,

    "model_inference":
        False,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "station_reselection":
        False,

    "sample_reselection":
        False,

    "legacy_program32_performance_claim_allowed":
        False,

    "repaired_USGS_external_evidence_available":
        True,

    "primary_external_conclusion":
        (
            "NO_CONSISTENT_CIS_GRUD_DOMINANCE_UNDER_CROSS_SYSTEM_SHIFT"
        ),

    "hard_validation_pass":
        hard_validation_pass,

    "next_action":
        (
            "GLOBAL_AUDIT_RESCORING_AND_MANUSCRIPT_INTEGRATION"
        ),
}


write_json(
    RUN_INFO_OUT,
    run_info,
)


# =============================================================================
# [19] Console report
# =============================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "PROGRAM32R4 COMPLETE"
)

print(
    "=" * 120
)

print(
    "Program32 repair chain      : COMPLETE"
)

print(
    "Legacy Program32            : SUPERSEDED"
)

print(
    "Legacy performance claims   : FORBIDDEN"
)

print(
    "Repaired USGS samples       :",
    EXPECTED_ALL_N,
)

print(
    "Persistence paired samples  :",
    EXPECTED_PAIRED_N,
)

print(
    "Stations                    :",
    EXPECTED_STATIONS,
)

print(
    "CIS state dimension         :",
    EXPECTED_STATE_DIM,
)

print(
    "R3B base-input replay       : EXACT"
)

print(
    "R2/R3C reference consistency:",
    r2_r3c_reference_match,
)

print(
    "\nPRIMARY EXTERNAL RESULT"
)

print(
    "Comparison                  : CIS-GRU-D minus GRU-D"
)

print(
    "Macro station ΔNRMSE        :",
    f"{macro_point:.6f}",
)

print(
    "95% CI                      :",
    f"[{macro_low:.6f}, {macro_high:.6f}]",
)

print(
    "Bootstrap p                 :",
    f"{macro_p:.6f}",
)

print(
    "Interpretation              :",
    macro_interpretation,
)

print(
    "\nExternal scientific conclusion:"
)

print(
    "The nominal advantage of information-state augmentation did not "
    "transfer consistently under cross-system structural feature and "
    "provenance shift."
)

print(
    "\nRemaining non-Program32 issues:"
)

print(
    "- 2024 CIS evaluation remains post-hoc."
)

print(
    "- Natural-state cellwise multiplicity remains a manuscript limitation."
)

print(
    "- Synthetic outage and USGS cross-system shift remain distinct evidence types."
)

print(
    "\nHard validation             :",
    hard_validation_pass,
)

print(
    "Model inference in R4       : FALSE"
)

print(
    "Training/refit/tuning       : FALSE / FALSE / FALSE"
)

print(
    "Station/sample reselection  : FALSE / FALSE"
)

print(
    "\nSynthesis workbook          :",
    SYNTHESIS_OUT,
)

print(
    "Audit closure JSON          :",
    AUDIT_CLOSURE_OUT,
)

print(
    "Run info                    :",
    RUN_INFO_OUT,
)

print(
    "\nNext action                 :",
    run_info[
        "next_action"
    ],
)

print(
    "=" * 120
)