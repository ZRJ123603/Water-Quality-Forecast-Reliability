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
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# =============================================================================
# Identity
# =============================================================================

PROGRAM = "32R3C_run_frozen_cis_grud_usgs_external.py"
VERSION = "program32R3C_v1.0_2026-09-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'


# =============================================================================
# Frozen upstream assets
# =============================================================================

R1_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

R1_X = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X.npy'
R1_M = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/M.npy'
R1_DELTA = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Delta.npy'
R1_X_LAST0 = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X_last0.npy'
R1_Y = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y.npy'
R1_Y_MASK = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y_mask.npy'
R1_METADATA = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/metadata.parquet'
R1_MANIFEST = _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'


R3A_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol'
)

R3A_PROTOCOL = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_usgs_cis_adapter_protocol.json'
)


R3B_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor'
)

R3B_S = _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/S.npy'
R3B_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_state_tensor/program32R3B_tensor_manifest.json'
)


P23_PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)

CIS_CHECKPOINT_DIR = (
    _ems_work_root() / 'data/outputs/program23/state_aware_grud/checkpoints'
)


SCALER_PATH = (
    _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
)


R2_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference'
)

R2_PREDICTIONS = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_usgs_grud_predictions.parquet'
)

R2_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_manifest.json'
)


# =============================================================================
# Output
# =============================================================================

OUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference'
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

PREDICTIONS_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_usgs_cis_grud_predictions.parquet'
)

METRICS_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_usgs_cis_grud_metrics.xlsx'
)

MANIFEST_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_manifest.json'
)

RUN_INFO_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_cis_grud_inference/program32R3C_run_info.json'
)


# =============================================================================
# Frozen contract
# =============================================================================

SEEDS = [2026, 2027, 2028]

HORIZONS = [4, 12, 24]

DO_TASKS = [
    "dissolved_oxygen__4h",
    "dissolved_oxygen__12h",
    "dissolved_oxygen__24h",
]

DO_TASK_INDICES = [0, 1, 2]

EXPECTED_N = 265_304
EXPECTED_STATIONS = 22
EXPECTED_STATE_DIM = 87

EXPECTED_PARAMS = 21_561

BATCH_SIZE = 256

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 3203

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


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
            default=str,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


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
            "Program32R3C missing required frozen assets:\n"
            + "\n".join(missing)
        )


def count_parameters(
    model: nn.Module,
) -> int:

    return int(
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )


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

        if not np.isfinite(
            block
        ).all():
            return False

    return True


# =============================================================================
# Frozen CIS-GRU-D architecture
# =============================================================================

class CISGRUD(nn.Module):

    def __init__(
        self,
        input_size: int = 9,
        hidden_size: int = 64,
        output_size: int = 15,
        dropout: float = 0.1,
        per_indicator_state_dim: int = 9,
        state_indicator_embed_dim: int = 4,
        global_state_dim: int = 6,
        state_context_dim: int = 16,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.per_indicator_state_dim = (
            per_indicator_state_dim
        )

        self.state_indicator_embed_dim = (
            state_indicator_embed_dim
        )

        self.gamma_x_w = nn.Parameter(
            torch.zeros(
                input_size
            )
        )

        self.gamma_x_b = nn.Parameter(
            torch.zeros(
                input_size
            )
        )

        self.gamma_h = nn.Linear(
            input_size,
            hidden_size,
            bias=True,
        )

        self.state_indicator_encoder = nn.Sequential(
            nn.Linear(
                per_indicator_state_dim,
                state_indicator_embed_dim,
            ),
            nn.GELU(),
        )

        context_in = (
            9
            *
            state_indicator_embed_dim
            +
            global_state_dim
        )

        self.state_context_encoder = nn.Sequential(
            nn.Linear(
                context_in,
                state_context_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
        )

        self.gru_cell = nn.GRUCell(
            input_size * 2
            +
            state_context_dim,
            hidden_size,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.head = nn.Linear(
            hidden_size,
            output_size,
        )


    def forward(
        self,
        X,
        M,
        Delta,
        S,
        X_last0,
    ):
        b = X.shape[0]

        h = torch.zeros(
            b,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = X_last0

        x_mean = torch.zeros(
            1,
            self.input_size,
            dtype=X.dtype,
            device=X.device,
        )

        for t in range(
            X.shape[1]
        ):
            x_t = X[:, t, :]
            m_t = M[:, t, :]
            d_t = Delta[:, t, :]
            s_t = S[:, t, :]

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w
                    *
                    d_t
                    +
                    self.gamma_x_b
                )
            )

            gamma_h = torch.exp(
                -torch.relu(
                    self.gamma_h(
                        d_t
                    )
                )
            )

            h_decay = (
                gamma_h
                *
                h
            )

            x_decay = (
                gamma_x
                *
                x_last
                +
                (
                    1.0
                    -
                    gamma_x
                )
                *
                x_mean
            )

            x_hat = (
                m_t
                *
                x_t
                +
                (
                    1.0
                    -
                    m_t
                )
                *
                x_decay
            )

            ind_state = (
                s_t[:, :81]
                .reshape(
                    b,
                    9,
                    self.per_indicator_state_dim,
                )
            )

            global_state = (
                s_t[:, 81:]
            )

            emb = (
                self.state_indicator_encoder(
                    ind_state
                )
                .reshape(
                    b,
                    9
                    *
                    self.state_indicator_embed_dim,
                )
            )

            context = (
                self.state_context_encoder(
                    torch.cat(
                        [
                            emb,
                            global_state,
                        ],
                        dim=-1,
                    )
                )
            )

            h = self.gru_cell(
                torch.cat(
                    [
                        x_hat,
                        m_t,
                        context,
                    ],
                    dim=-1,
                ),
                h_decay,
            )

            x_last = (
                m_t
                *
                x_t
                +
                (
                    1.0
                    -
                    m_t
                )
                *
                x_last
            )

        return self.head(
            self.dropout(
                h
            )
        )


# =============================================================================
# Label-scaler resolver
# =============================================================================

def resolve_label_scaler(
    scaler: dict[str, Any],
    task: str,
) -> tuple[float, float]:

    label_scalers = scaler.get(
        "label_scalers",
        {}
    )

    # Most likely direct Program09 format.
    if task in label_scalers:
        item = label_scalers[
            task
        ]

        return (
            float(
                item["mean"]
            ),
            float(
                item["std"]
            ),
        )

    # Defensive fallback for nested representations.
    target, horizon_part = task.split(
        "__"
    )

    horizon = horizon_part.replace(
        "h",
        ""
    )

    if target in label_scalers:
        node = label_scalers[
            target
        ]

        for key in [
            horizon,
            f"{horizon}h",
            task,
        ]:
            if key in node:
                item = node[
                    key
                ]

                return (
                    float(
                        item["mean"]
                    ),
                    float(
                        item["std"]
                    ),
                )

    raise KeyError(
        f"Cannot resolve frozen label scaler for {task}"
    )


# =============================================================================
# Metrics
# =============================================================================

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_std: float,
) -> dict[str, float]:

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(
            y_true
        )
        &
        np.isfinite(
            y_pred
        )
    )

    yt = y_true[
        valid
    ]

    yp = y_pred[
        valid
    ]

    n = int(
        len(
            yt
        )
    )

    if n == 0:
        return {
            "n": 0,
            "rmse": np.nan,
            "mae": np.nan,
            "r2": np.nan,
            "nrmse_train_std": np.nan,
        }

    err = (
        yp
        -
        yt
    )

    mse = float(
        np.mean(
            err ** 2
        )
    )

    rmse = float(
        np.sqrt(
            mse
        )
    )

    mae = float(
        np.mean(
            np.abs(
                err
            )
        )
    )

    sse = float(
        np.sum(
            err ** 2
        )
    )

    centered = (
        yt
        -
        float(
            np.mean(
                yt
            )
        )
    )

    sst = float(
        np.sum(
            centered ** 2
        )
    )

    r2 = (
        float(
            1.0
            -
            sse
            /
            sst
        )
        if sst > 0
        else np.nan
    )

    return {
        "n":
            n,

        "rmse":
            rmse,

        "mae":
            mae,

        "r2":
            r2,

        "nrmse_train_std":
            float(
                rmse
                /
                train_std
            ),
    }


def metric_row(
    evaluation_cohort: str,
    model: str,
    horizon: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_std: float,
) -> dict[str, Any]:

    m = regression_metrics(
        y_true,
        y_pred,
        train_std,
    )

    return {
        "evaluation_cohort":
            evaluation_cohort,

        "model":
            model,

        "horizon_hours":
            horizon,

        **m,
    }


def model_comparison_table(
    metrics_df: pd.DataFrame,
    cohort: str,
    model_a: str,
    model_b: str,
    label_a: str,
    label_b: str,
) -> pd.DataFrame:

    a = (
        metrics_df.loc[
            (
                metrics_df[
                    "evaluation_cohort"
                ]
                ==
                cohort
            )
            &
            (
                metrics_df[
                    "model"
                ]
                ==
                model_a
            )
        ]
        .copy()
    )

    b = (
        metrics_df.loc[
            (
                metrics_df[
                    "evaluation_cohort"
                ]
                ==
                cohort
            )
            &
            (
                metrics_df[
                    "model"
                ]
                ==
                model_b
            )
        ]
        .copy()
    )

    merged = a.merge(
        b,
        on="horizon_hours",
        suffixes=(
            f"_{label_a}",
            f"_{label_b}",
        ),
    )

    merged[
        f"delta_nrmse_{label_a}_minus_{label_b}"
    ] = (
        merged[
            f"nrmse_train_std_{label_a}"
        ]
        -
        merged[
            f"nrmse_train_std_{label_b}"
        ]
    )

    merged[
        f"relative_rmse_change_pct_{label_a}_vs_{label_b}"
    ] = (
        (
            merged[
                f"rmse_{label_a}"
            ]
            /
            merged[
                f"rmse_{label_b}"
            ]
        )
        -
        1.0
    ) * 100.0

    return merged.sort_values(
        "horizon_hours"
    ).reset_index(
        drop=True
    )


# =============================================================================
# Station-cluster bootstrap
# =============================================================================

def bootstrap_station_differences(
    station_diff: pd.DataFrame,
    comparison: str,
    bootstrap_reps: int,
    seed: int,
) -> pd.DataFrame:

    rng = np.random.default_rng(
        seed
    )

    results = []

    for horizon in HORIZONS:
        x = (
            station_diff.loc[
                station_diff[
                    "horizon_hours"
                ]
                ==
                horizon,
                "difference_nrmse",
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        x = x[
            np.isfinite(
                x
            )
        ]

        if len(x) == 0:
            raise RuntimeError(
                f"No station differences for {comparison} {horizon}h."
            )

        point = float(
            np.mean(
                x
            )
        )

        boot = np.empty(
            bootstrap_reps,
            dtype=np.float64,
        )

        for b in range(
            bootstrap_reps
        ):
            sample = rng.choice(
                x,
                size=len(x),
                replace=True,
            )

            boot[b] = np.mean(
                sample
            )

        ci_low = float(
            np.quantile(
                boot,
                0.025,
            )
        )

        ci_high = float(
            np.quantile(
                boot,
                0.975,
            )
        )

        p_lower = (
            np.count_nonzero(
                boot <= 0
            )
            +
            1
        ) / (
            bootstrap_reps
            +
            1
        )

        p_upper = (
            np.count_nonzero(
                boot >= 0
            )
            +
            1
        ) / (
            bootstrap_reps
            +
            1
        )

        p_two = min(
            1.0,
            2.0
            *
            min(
                p_lower,
                p_upper,
            ),
        )

        if ci_high < 0:
            interpretation = (
                comparison.split(
                    " minus "
                )[0]
                +
                " better"
            )

        elif ci_low > 0:
            interpretation = (
                comparison.split(
                    " minus "
                )[1]
                +
                " better"
            )

        else:
            interpretation = (
                "No clear difference"
            )

        results.append(
            {
                "comparison":
                    comparison,

                "horizon_hours":
                    horizon,

                "stations":
                    len(x),

                "bootstrap_reps":
                    bootstrap_reps,

                "point_difference_nrmse":
                    point,

                "ci95_low":
                    ci_low,

                "ci95_high":
                    ci_high,

                "two_sided_bootstrap_p":
                    p_two,

                "interpretation":
                    interpretation,
            }
        )

    # Macro across 4/12/24 within station first.
    macro = (
        station_diff
        .groupby(
            "station_id",
            as_index=False,
        )
        .agg(
            difference_nrmse=(
                "difference_nrmse",
                "mean",
            )
        )
    )

    x = macro[
        "difference_nrmse"
    ].to_numpy(
        dtype=np.float64
    )

    x = x[
        np.isfinite(
            x
        )
    ]

    point = float(
        np.mean(
            x
        )
    )

    boot = np.empty(
        bootstrap_reps,
        dtype=np.float64,
    )

    for b in range(
        bootstrap_reps
    ):
        sample = rng.choice(
            x,
            size=len(x),
            replace=True,
        )

        boot[b] = np.mean(
            sample
        )

    ci_low = float(
        np.quantile(
            boot,
            0.025,
        )
    )

    ci_high = float(
        np.quantile(
            boot,
            0.975,
        )
    )

    p_lower = (
        np.count_nonzero(
            boot <= 0
        )
        +
        1
    ) / (
        bootstrap_reps
        +
        1
    )

    p_upper = (
        np.count_nonzero(
            boot >= 0
        )
        +
        1
    ) / (
        bootstrap_reps
        +
        1
    )

    p_two = min(
        1.0,
        2.0
        *
        min(
            p_lower,
            p_upper,
        ),
    )

    if ci_high < 0:
        interpretation = (
            comparison.split(
                " minus "
            )[0]
            +
            " better"
        )

    elif ci_low > 0:
        interpretation = (
            comparison.split(
                " minus "
            )[1]
            +
            " better"
        )

    else:
        interpretation = (
            "No clear difference"
        )

    results.append(
        {
            "comparison":
                comparison,

            "horizon_hours":
                "macro_4_12_24",

            "stations":
                len(x),

            "bootstrap_reps":
                bootstrap_reps,

            "point_difference_nrmse":
                point,

            "ci95_low":
                ci_low,

            "ci95_high":
                ci_high,

            "two_sided_bootstrap_p":
                p_two,

            "interpretation":
                interpretation,
        }
    )

    return pd.DataFrame(
        results
    )


# =============================================================================
# Start
# =============================================================================

print("=" * 120)
print(
    "Program32R3C - Frozen CIS-GRU-D inference on repaired USGS cohort"
)
print(
    "NO TRAINING / NO REFIT / NO TUNING / NO ADAPTER CHANGE / NO RESELECTION"
)
print("=" * 120)


# =============================================================================
# [1] Asset audit
# =============================================================================

required = [
    R1_X,
    R1_M,
    R1_DELTA,
    R1_X_LAST0,
    R1_Y,
    R1_Y_MASK,
    R1_METADATA,
    R1_MANIFEST,
    R3A_PROTOCOL,
    R3B_S,
    R3B_MANIFEST,
    P23_PROTOCOL,
    SCALER_PATH,
    R2_PREDICTIONS,
    R2_MANIFEST,
]

for seed in SEEDS:
    required.append(
        CIS_CHECKPOINT_DIR
        /
        f"cis_grud_seed{seed}_best.pt"
    )

print("\n[1] Required asset audit")

for p in required:
    print(
        f"{p.exists()}  {p}"
    )

require_paths(
    required
)


# =============================================================================
# [2] Upstream hard validation
# =============================================================================

print(
    "\n[2] Frozen upstream validation audit"
)

r1_manifest = load_json(
    R1_MANIFEST
)

r3a = load_json(
    R3A_PROTOCOL
)

r3b = load_json(
    R3B_MANIFEST
)

p23 = load_json(
    P23_PROTOCOL
)

r2_manifest = load_json(
    R2_MANIFEST
)

scaler = load_json(
    SCALER_PATH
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

if not r3b.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program32R3B hard validation != TRUE."
    )

if not r2_manifest.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program32R2 hard validation != TRUE."
    )

if not p23.get(
    "protocol_validation_pass",
    False,
):
    raise RuntimeError(
        "Program23 frozen protocol validation != TRUE."
    )

if r3a.get(
    "post_result_adapter_changes_allowed"
) is not False:
    raise RuntimeError(
        "R3A adapter is not frozen."
    )

if r3b.get(
    "post_result_adapter_changes_allowed"
) is not False:
    raise RuntimeError(
        "R3B unexpectedly permits post-result changes."
    )

print(
    "Program32R1 hard validation = PASS"
)

print(
    "Program32R2 hard validation = PASS"
)

print(
    "Program32R3A hard validation = PASS"
)

print(
    "Program32R3B hard validation = PASS"
)

print(
    "Program23 protocol validation = PASS"
)


# =============================================================================
# [3] Load exact same external cohort
# =============================================================================

print(
    "\n[3] Loading exact repaired external cohort"
)

X = np.load(
    R1_X,
    mmap_mode="r",
)

M = np.load(
    R1_M,
    mmap_mode="r",
)

Delta = np.load(
    R1_DELTA,
    mmap_mode="r",
)

X_last0 = np.load(
    R1_X_LAST0,
    mmap_mode="r",
)

Y = np.load(
    R1_Y,
    mmap_mode="r",
)

Y_mask = np.load(
    R1_Y_MASK,
    mmap_mode="r",
)

S = np.load(
    R3B_S,
    mmap_mode="r",
)

metadata = pd.read_parquet(
    R1_METADATA
)

r2_pred = pd.read_parquet(
    R2_PREDICTIONS
)


N = len(
    metadata
)

station_count = metadata[
    "station_id"
].astype(
    str
).nunique()


print(
    "samples   =",
    N
)

print(
    "stations  =",
    station_count
)

print(
    "X         =",
    X.shape
)

print(
    "M         =",
    M.shape
)

print(
    "Delta     =",
    Delta.shape
)

print(
    "X_last0   =",
    X_last0.shape
)

print(
    "S         =",
    S.shape
)

print(
    "Y         =",
    Y.shape
)


if N != EXPECTED_N:
    raise RuntimeError(
        f"Expected {EXPECTED_N} samples, got {N}."
    )

if station_count != EXPECTED_STATIONS:
    raise RuntimeError(
        f"Expected {EXPECTED_STATIONS} stations, got {station_count}."
    )

if X.shape != (
    N,
    12,
    9,
):
    raise RuntimeError(
        f"Unexpected X shape {X.shape}"
    )

if M.shape != X.shape:
    raise RuntimeError(
        "M shape mismatch."
    )

if Delta.shape != X.shape:
    raise RuntimeError(
        "Delta shape mismatch."
    )

if X_last0.shape != (
    N,
    9,
):
    raise RuntimeError(
        "X_last0 shape mismatch."
    )

if S.shape != (
    N,
    12,
    EXPECTED_STATE_DIM,
):
    raise RuntimeError(
        f"Unexpected S shape {S.shape}"
    )

if Y.shape != (
    N,
    3,
):
    raise RuntimeError(
        f"Unexpected Y shape {Y.shape}"
    )

if Y_mask.shape != (
    N,
    3,
):
    raise RuntimeError(
        f"Unexpected Y_mask shape {Y_mask.shape}"
    )

if len(
    r2_pred
) != N:
    raise RuntimeError(
        "Program32R2 prediction row count differs."
    )


# =============================================================================
# [4] Cohort identity audit
# =============================================================================

print(
    "\n[4] Exact cohort identity audit"
)

for col in [
    "decision_time",
    "input_start",
    "input_end",
]:
    metadata[
        col
    ] = pd.to_datetime(
        metadata[
            col
        ]
    )

    r2_pred[
        col
    ] = pd.to_datetime(
        r2_pred[
            col
        ]
    )


if metadata[
    "sample_id"
].nunique() != N:
    raise RuntimeError(
        "R1 sample_id not unique."
    )

if not np.array_equal(
    metadata[
        "sample_id"
    ].to_numpy(
        dtype=np.int64
    ),
    np.arange(
        N,
        dtype=np.int64,
    ),
):
    raise RuntimeError(
        "R1 sample_id is not exact 0..N-1."
    )

if not np.array_equal(
    r2_pred[
        "sample_id"
    ].to_numpy(
        dtype=np.int64
    ),
    metadata[
        "sample_id"
    ].to_numpy(
        dtype=np.int64
    ),
):
    raise RuntimeError(
        "R2 sample_id order differs from R1."
    )

if not np.array_equal(
    r2_pred[
        "station_id"
    ].astype(
        str
    ).to_numpy(),
    metadata[
        "station_id"
    ].astype(
        str
    ).to_numpy(),
):
    raise RuntimeError(
        "R2 station order differs from R1."
    )

for col in [
    "decision_time",
    "input_start",
    "input_end",
]:
    if not np.array_equal(
        r2_pred[
            col
        ].to_numpy(
            dtype="datetime64[ns]"
        ),
        metadata[
            col
        ].to_numpy(
            dtype="datetime64[ns]"
        ),
    ):
        raise RuntimeError(
            f"R2 {col} differs from R1."
        )


Y_physical = np.asarray(
    Y,
    dtype=np.float64,
)


for j, horizon in enumerate(
    HORIZONS
):
    r2_y = (
        r2_pred[
            f"y_true_DO_{horizon}h"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    if not np.allclose(
        r2_y,
        Y_physical[
            :,
            j
        ],
        rtol=0,
        atol=1e-6,
        equal_nan=True,
    ):
        raise RuntimeError(
            f"R2 y_true {horizon}h != R1 Y."
        )


if not np.all(
    np.asarray(
        Y_mask
    )
    ==
    1
):
    raise RuntimeError(
        "Expected all USGS Y_mask=1."
    )

if not np.isfinite(
    Y_physical
).all():
    raise RuntimeError(
        "Y contains non-finite values."
    )


print(
    "sample_id/order/times/Y = EXACT MATCH"
)


# =============================================================================
# [5] Frozen TRAIN label scaler
# =============================================================================

print(
    "\n[5] Frozen TRAIN label scaler audit"
)

label_mean = np.empty(
    3,
    dtype=np.float64,
)

label_std = np.empty(
    3,
    dtype=np.float64,
)

for j, task in enumerate(
    DO_TASKS
):
    mean, std = resolve_label_scaler(
        scaler,
        task,
    )

    if std <= 0:
        raise RuntimeError(
            f"Invalid label std for {task}"
        )

    label_mean[
        j
    ] = mean

    label_std[
        j
    ] = std

    print(
        task,
        "mean=",
        mean,
        "std=",
        std,
    )


Y_scaled = (
    Y_physical
    -
    label_mean[
        None,
        :
    ]
) / label_std[
    None,
    :
]


# =============================================================================
# [6] Frozen CIS checkpoint audit
# =============================================================================

print(
    "\n[6] Frozen CIS-GRU-D checkpoint audit"
)

arch = p23[
    "architecture"
]

checkpoint_rows = []
checkpoints = {}


for seed in SEEDS:
    path = (
        CIS_CHECKPOINT_DIR
        /
        f"cis_grud_seed{seed}_best.pt"
    )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if int(
        ckpt[
            "seed"
        ]
    ) != seed:
        raise RuntimeError(
            f"Checkpoint seed mismatch: {seed}"
        )

    if ckpt.get(
        "2024_test_read"
    ) is not False:
        raise RuntimeError(
            f"CIS seed={seed} reports 2024_test_read != False."
        )

    if ckpt.get(
        "test_used_for_tuning"
    ) is not False:
        raise RuntimeError(
            f"CIS seed={seed} reports test_used_for_tuning != False."
        )

    if ckpt.get(
        "hyperparameter_search"
    ) is not False:
        raise RuntimeError(
            f"CIS seed={seed} reports hyperparameter_search != False."
        )

    model = CISGRUD(
        input_size=9,
        hidden_size=int(
            arch[
                "hidden_size"
            ]
        ),
        output_size=int(
            arch[
                "output_size"
            ]
        ),
        dropout=float(
            arch[
                "dropout"
            ]
        ),
        per_indicator_state_dim=int(
            arch[
                "state_indicator_encoder"
            ][
                "input_dim"
            ]
        ),
        state_indicator_embed_dim=int(
            arch[
                "state_indicator_encoder"
            ][
                "output_dim"
            ]
        ),
        global_state_dim=len(
            p23[
                "monitoring_state_inputs"
            ][
                "global_features"
            ]
        ),
        state_context_dim=int(
            arch[
                "state_context_encoder"
            ][
                "output_dim"
            ]
        ),
    )

    model.load_state_dict(
        ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    params = count_parameters(
        model
    )

    if params != EXPECTED_PARAMS:
        raise RuntimeError(
            f"CIS seed={seed} parameter count {params} != {EXPECTED_PARAMS}"
        )

    if (
        "trainable_parameters"
        in
        ckpt
    ):
        if int(
            ckpt[
                "trainable_parameters"
            ]
        ) != EXPECTED_PARAMS:
            raise RuntimeError(
                f"CIS seed={seed} checkpoint parameter count mismatch."
            )

    checkpoints[
        seed
    ] = (
        path,
        ckpt
    )

    checkpoint_rows.append(
        {
            "seed":
                seed,

            "checkpoint":
                str(
                    path
                ),

            "model":
                ckpt.get(
                    "model"
                ),

            "best_epoch":
                ckpt.get(
                    "best_epoch"
                ),

            "best_validation_pooled_scaled_mse":
                ckpt.get(
                    "best_validation_pooled_scaled_mse"
                ),

            "2024_test_read":
                ckpt.get(
                    "2024_test_read"
                ),

            "test_used_for_tuning":
                ckpt.get(
                    "test_used_for_tuning"
                ),

            "hyperparameter_search":
                ckpt.get(
                    "hyperparameter_search"
                ),

            "architecture_search":
                ckpt.get(
                    "architecture_search"
                ),

            "trainable_parameters":
                params,
        }
    )

    print(
        f"seed={seed} "
        f"best_epoch={ckpt.get('best_epoch')} "
        f"val_mse={ckpt.get('best_validation_pooled_scaled_mse')} "
        f"params={params}"
    )


checkpoint_df = pd.DataFrame(
    checkpoint_rows
)


# =============================================================================
# [7] Frozen inference
# =============================================================================

print(
    "\n[7] Frozen three-seed CIS-GRU-D inference"
)

print(
    "device =",
    DEVICE
)

pred_scaled_by_seed: dict[
    int,
    np.ndarray
] = {}


with torch.inference_mode():

    for seed in SEEDS:
        print(
            f"\nSeed {seed}"
        )

        path, ckpt = checkpoints[
            seed
        ]

        model = CISGRUD(
            input_size=9,
            hidden_size=int(
                arch[
                    "hidden_size"
                ]
            ),
            output_size=int(
                arch[
                    "output_size"
                ]
            ),
            dropout=float(
                arch[
                    "dropout"
                ]
            ),
            per_indicator_state_dim=int(
                arch[
                    "state_indicator_encoder"
                ][
                    "input_dim"
                ]
            ),
            state_indicator_embed_dim=int(
                arch[
                    "state_indicator_encoder"
                ][
                    "output_dim"
                ]
            ),
            global_state_dim=len(
                p23[
                    "monitoring_state_inputs"
                ][
                    "global_features"
                ]
            ),
            state_context_dim=int(
                arch[
                    "state_context_encoder"
                ][
                    "output_dim"
                ]
            ),
        ).to(
            DEVICE
        )

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        pred = np.empty(
            (
                N,
                3,
            ),
            dtype=np.float32,
        )

        for start in range(
            0,
            N,
            BATCH_SIZE,
        ):
            stop = min(
                N,
                start
                +
                BATCH_SIZE,
            )

            xb = torch.from_numpy(
                np.array(
                    X[
                        start:stop
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(
                DEVICE
            )

            mb = torch.from_numpy(
                np.array(
                    M[
                        start:stop
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(
                DEVICE
            )

            db = torch.from_numpy(
                np.array(
                    Delta[
                        start:stop
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(
                DEVICE
            )

            sb = torch.from_numpy(
                np.array(
                    S[
                        start:stop
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(
                DEVICE
            )

            x0b = torch.from_numpy(
                np.array(
                    X_last0[
                        start:stop
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(
                DEVICE
            )

            out = model(
                xb,
                mb,
                db,
                sb,
                x0b,
            )

            out = (
                out[
                    :,
                    DO_TASK_INDICES,
                ]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

            pred[
                start:stop
            ] = out

            if (
                start == 0
                or
                stop == N
                or
                start % 50_000 < BATCH_SIZE
            ):
                print(
                    f"  {stop:,}/{N:,}"
                )

        if not np.isfinite(
            pred
        ).all():
            raise RuntimeError(
                f"CIS seed={seed} produced non-finite predictions."
            )

        pred_scaled_by_seed[
            seed
        ] = pred

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        gc.collect()


# =============================================================================
# [8] Ensemble and physical conversion
# =============================================================================

print(
    "\n[8] Ensemble and physical-unit conversion"
)

ensemble_scaled = np.mean(
    np.stack(
        [
            pred_scaled_by_seed[
                seed
            ]
            for seed in SEEDS
        ],
        axis=0,
    ),
    axis=0,
).astype(
    np.float32
)


if not np.isfinite(
    ensemble_scaled
).all():
    raise RuntimeError(
        "CIS ensemble contains non-finite values."
    )


pred_physical_by_seed = {}

for seed in SEEDS:
    pred_physical_by_seed[
        seed
    ] = (
        pred_scaled_by_seed[
            seed
        ].astype(
            np.float64
        )
        *
        label_std[
            None,
            :
        ]
        +
        label_mean[
            None,
            :
        ]
    )


ensemble_physical = (
    ensemble_scaled.astype(
        np.float64
    )
    *
    label_std[
        None,
        :
    ]
    +
    label_mean[
        None,
        :
    ]
)


if not np.isfinite(
    ensemble_physical
).all():
    raise RuntimeError(
        "CIS ensemble physical prediction non-finite."
    )


# =============================================================================
# [9] Load frozen GRU-D / Persistence references
# =============================================================================

print(
    "\n[9] Frozen Program32R2 reference predictions"
)

grud_ensemble = np.column_stack(
    [
        r2_pred[
            f"grud_ensemble_DO_{h}h"
        ].to_numpy(
            dtype=np.float64
        )
        for h in HORIZONS
    ]
)


grud_by_seed = {
    seed:
        np.column_stack(
            [
                r2_pred[
                    f"grud_seed{seed}_DO_{h}h"
                ].to_numpy(
                    dtype=np.float64
                )
                for h in HORIZONS
            ]
        )
    for seed in SEEDS
}


persistence = np.column_stack(
    [
        r2_pred[
            f"persistence_DO_{h}h"
        ].to_numpy(
            dtype=np.float64
        )
        for h in HORIZONS
    ]
)


paired_mask = (
    r2_pred[
        "persistence_evaluable"
    ]
    .to_numpy(
        dtype=np.int8
    )
    ==
    1
)


current_do_finite = np.isfinite(
    r2_pred[
        "current_DO"
    ].to_numpy(
        dtype=np.float64
    )
)


if not np.array_equal(
    paired_mask,
    current_do_finite,
):
    raise RuntimeError(
        "Persistence evaluable mask != finite current_DO mask."
    )


if not np.isfinite(
    grud_ensemble
).all():
    raise RuntimeError(
        "Frozen GRU-D ensemble contains non-finite values."
    )


if not np.isfinite(
    persistence[
        paired_mask
    ]
).all():
    raise RuntimeError(
        "Persistence contains non-finite values on paired cohort."
    )


if np.isfinite(
    persistence[
        ~paired_mask
    ]
).any():
    raise RuntimeError(
        "Persistence non-evaluable rows were unexpectedly imputed."
    )


print(
    "absolute external samples =",
    N
)

print(
    "persistence paired samples =",
    int(
        paired_mask.sum()
    )
)

print(
    "persistence unavailable =",
    int(
        (
            ~paired_mask
        ).sum()
    )
)


# =============================================================================
# [10] Overall metrics
# =============================================================================

print(
    "\n[10] Overall physical-unit metrics"
)

metric_rows = []


# All external samples: CIS and GRU-D.
for j, horizon in enumerate(
    HORIZONS
):
    metric_rows.append(
        metric_row(
            "all_external_samples",
            "CIS-GRU-D_ensemble",
            horizon,
            Y_physical[
                :,
                j
            ],
            ensemble_physical[
                :,
                j
            ],
            label_std[
                j
            ],
        )
    )

    metric_rows.append(
        metric_row(
            "all_external_samples",
            "GRU-D_ensemble",
            horizon,
            Y_physical[
                :,
                j
            ],
            grud_ensemble[
                :,
                j
            ],
            label_std[
                j
            ],
        )
    )

    for seed in SEEDS:
        metric_rows.append(
            metric_row(
                "all_external_samples",
                f"CIS-GRU-D_seed{seed}",
                horizon,
                Y_physical[
                    :,
                    j
                ],
                pred_physical_by_seed[
                    seed
                ][
                    :,
                    j
                ],
                label_std[
                    j
                ],
            )
        )

        metric_rows.append(
            metric_row(
                "all_external_samples",
                f"GRU-D_seed{seed}",
                horizon,
                Y_physical[
                    :,
                    j
                ],
                grud_by_seed[
                    seed
                ][
                    :,
                    j
                ],
                label_std[
                    j
                ],
            )
        )


# Persistence-paired cohort.
for j, horizon in enumerate(
    HORIZONS
):
    metric_rows.append(
        metric_row(
            "paired_persistence_evaluable",
            "CIS-GRU-D_ensemble",
            horizon,
            Y_physical[
                paired_mask,
                j
            ],
            ensemble_physical[
                paired_mask,
                j
            ],
            label_std[
                j
            ],
        )
    )

    metric_rows.append(
        metric_row(
            "paired_persistence_evaluable",
            "GRU-D_ensemble",
            horizon,
            Y_physical[
                paired_mask,
                j
            ],
            grud_ensemble[
                paired_mask,
                j
            ],
            label_std[
                j
            ],
        )
    )

    metric_rows.append(
        metric_row(
            "paired_persistence_evaluable",
            "Persistence",
            horizon,
            Y_physical[
                paired_mask,
                j
            ],
            persistence[
                paired_mask,
                j
            ],
            label_std[
                j
            ],
        )
    )


metrics_df = pd.DataFrame(
    metric_rows
)


print(
    metrics_df.to_string(
        index=False
    )
)


# =============================================================================
# [11] Main overall comparisons
# =============================================================================

print(
    "\n[11] Main model comparisons"
)


cis_vs_grud = model_comparison_table(
    metrics_df=metrics_df,
    cohort="all_external_samples",
    model_a="CIS-GRU-D_ensemble",
    model_b="GRU-D_ensemble",
    label_a="cis",
    label_b="grud",
)


cis_vs_persistence = model_comparison_table(
    metrics_df=metrics_df,
    cohort="paired_persistence_evaluable",
    model_a="CIS-GRU-D_ensemble",
    model_b="Persistence",
    label_a="cis",
    label_b="persistence",
)


grud_vs_persistence = model_comparison_table(
    metrics_df=metrics_df,
    cohort="paired_persistence_evaluable",
    model_a="GRU-D_ensemble",
    model_b="Persistence",
    label_a="grud",
    label_b="persistence",
)


print(
    "\nCIS-GRU-D vs GRU-D:"
)

print(
    cis_vs_grud.to_string(
        index=False
    )
)


# =============================================================================
# [12] Station-level metrics
# =============================================================================

print(
    "\n[12] Station-level strict metrics"
)

station_ids = metadata[
    "station_id"
].astype(
    str
).to_numpy()


unique_stations = sorted(
    np.unique(
        station_ids
    )
)


station_metric_rows = []


for station in unique_stations:
    idx_all = (
        station_ids
        ==
        station
    )

    idx_paired = (
        idx_all
        &
        paired_mask
    )

    for j, horizon in enumerate(
        HORIZONS
    ):

        # Main same-sample CIS vs GRU-D cohort.
        for model_name, pred in [
            (
                "CIS-GRU-D_ensemble",
                ensemble_physical,
            ),
            (
                "GRU-D_ensemble",
                grud_ensemble,
            ),
        ]:
            m = regression_metrics(
                Y_physical[
                    idx_all,
                    j
                ],
                pred[
                    idx_all,
                    j
                ],
                label_std[
                    j
                ],
            )

            station_metric_rows.append(
                {
                    "evaluation_cohort":
                        "all_external_samples",

                    "station_id":
                        station,

                    "model":
                        model_name,

                    "horizon_hours":
                        horizon,

                    **m,
                }
            )

        # Persistence-paired cohort.
        for model_name, pred in [
            (
                "CIS-GRU-D_ensemble",
                ensemble_physical,
            ),
            (
                "GRU-D_ensemble",
                grud_ensemble,
            ),
            (
                "Persistence",
                persistence,
            ),
        ]:
            m = regression_metrics(
                Y_physical[
                    idx_paired,
                    j
                ],
                pred[
                    idx_paired,
                    j
                ],
                label_std[
                    j
                ],
            )

            station_metric_rows.append(
                {
                    "evaluation_cohort":
                        "paired_persistence_evaluable",

                    "station_id":
                        station,

                    "model":
                        model_name,

                    "horizon_hours":
                        horizon,

                    **m,
                }
            )


station_metrics_df = pd.DataFrame(
    station_metric_rows
)


# =============================================================================
# [13] Build station-level NRMSE difference tables
# =============================================================================

def station_difference_table(
    station_metrics: pd.DataFrame,
    cohort: str,
    model_a: str,
    model_b: str,
) -> pd.DataFrame:

    a = station_metrics.loc[
        (
            station_metrics[
                "evaluation_cohort"
            ]
            ==
            cohort
        )
        &
        (
            station_metrics[
                "model"
            ]
            ==
            model_a
        ),
        [
            "station_id",
            "horizon_hours",
            "nrmse_train_std",
        ],
    ].rename(
        columns={
            "nrmse_train_std":
                "nrmse_a"
        }
    )

    b = station_metrics.loc[
        (
            station_metrics[
                "evaluation_cohort"
            ]
            ==
            cohort
        )
        &
        (
            station_metrics[
                "model"
            ]
            ==
            model_b
        ),
        [
            "station_id",
            "horizon_hours",
            "nrmse_train_std",
        ],
    ].rename(
        columns={
            "nrmse_train_std":
                "nrmse_b"
        }
    )

    x = a.merge(
        b,
        on=[
            "station_id",
            "horizon_hours",
        ],
        how="inner",
    )

    x[
        "difference_nrmse"
    ] = (
        x[
            "nrmse_a"
        ]
        -
        x[
            "nrmse_b"
        ]
    )

    return x


cis_grud_station_diff = (
    station_difference_table(
        station_metrics_df,
        cohort="all_external_samples",
        model_a="CIS-GRU-D_ensemble",
        model_b="GRU-D_ensemble",
    )
)


cis_persistence_station_diff = (
    station_difference_table(
        station_metrics_df,
        cohort="paired_persistence_evaluable",
        model_a="CIS-GRU-D_ensemble",
        model_b="Persistence",
    )
)


grud_persistence_station_diff = (
    station_difference_table(
        station_metrics_df,
        cohort="paired_persistence_evaluable",
        model_a="GRU-D_ensemble",
        model_b="Persistence",
    )
)


# =============================================================================
# [14] Station-cluster bootstrap
# =============================================================================

print(
    "\n[14] Station-cluster bootstrap"
)


bootstrap_main = bootstrap_station_differences(
    cis_grud_station_diff,
    comparison="CIS-GRU-D minus GRU-D",
    bootstrap_reps=BOOTSTRAP_REPS,
    seed=BOOTSTRAP_SEED,
)


bootstrap_cis_persistence = (
    bootstrap_station_differences(
        cis_persistence_station_diff,
        comparison="CIS-GRU-D minus Persistence",
        bootstrap_reps=BOOTSTRAP_REPS,
        seed=BOOTSTRAP_SEED + 1,
    )
)


bootstrap_grud_persistence = (
    bootstrap_station_differences(
        grud_persistence_station_diff,
        comparison="GRU-D minus Persistence",
        bootstrap_reps=BOOTSTRAP_REPS,
        seed=BOOTSTRAP_SEED + 2,
    )
)


bootstrap_df = pd.concat(
    [
        bootstrap_main,
        bootstrap_cis_persistence,
        bootstrap_grud_persistence,
    ],
    ignore_index=True,
)


print(
    bootstrap_df.to_string(
        index=False
    )
)


# =============================================================================
# [15] Seed-level external stability
# =============================================================================

seed_rows = []


for seed in SEEDS:
    for j, horizon in enumerate(
        HORIZONS
    ):
        m = regression_metrics(
            Y_physical[
                :,
                j
            ],
            pred_physical_by_seed[
                seed
            ][
                :,
                j
            ],
            label_std[
                j
            ],
        )

        seed_rows.append(
            {
                "seed":
                    seed,

                "horizon_hours":
                    horizon,

                **m,
            }
        )


seed_metrics_df = pd.DataFrame(
    seed_rows
)


seed_macro_df = (
    seed_metrics_df
    .groupby(
        "seed",
        as_index=False,
    )
    .agg(
        macro_nrmse_train_std=(
            "nrmse_train_std",
            "mean",
        ),
        macro_rmse=(
            "rmse",
            "mean",
        ),
    )
)


# =============================================================================
# [16] Physical/scaled equivalence QA
# =============================================================================

equivalence_ok = True
equivalence_rows = []


for j, horizon in enumerate(
    HORIZONS
):
    physical_rmse = regression_metrics(
        Y_physical[
            :,
            j
        ],
        ensemble_physical[
            :,
            j
        ],
        label_std[
            j
        ],
    )[
        "rmse"
    ]

    physical_nrmse = (
        physical_rmse
        /
        label_std[
            j
        ]
    )

    scaled_rmse = float(
        np.sqrt(
            np.mean(
                (
                    ensemble_scaled[
                        :,
                        j
                    ].astype(
                        np.float64
                    )
                    -
                    Y_scaled[
                        :,
                        j
                    ]
                ) ** 2
            )
        )
    )

    diff = abs(
        physical_nrmse
        -
        scaled_rmse
    )

    equivalence_rows.append(
        {
            "horizon_hours":
                horizon,

            "physical_RMSE_over_train_std":
                physical_nrmse,

            "scaled_space_RMSE":
                scaled_rmse,

            "absolute_difference":
                diff,
        }
    )

    equivalence_ok &= (
        diff
        <=
        1e-5
    )


equivalence_df = pd.DataFrame(
    equivalence_rows
)


# =============================================================================
# [17] Hard validation
# =============================================================================

print(
    "\n[17] Final hard validation"
)


checks = {
    "program32R1_passed":
        bool(
            r1_manifest.get(
                "hard_validation_pass"
            )
        ),

    "program32R2_passed":
        bool(
            r2_manifest.get(
                "hard_validation_pass"
            )
        ),

    "program32R3A_passed":
        bool(
            r3a.get(
                "hard_validation_pass"
            )
        ),

    "program32R3B_passed":
        bool(
            r3b.get(
                "hard_validation_pass"
            )
        ),

    "sample_count_exact_265304":
        N
        ==
        EXPECTED_N,

    "station_count_exact_22":
        station_count
        ==
        EXPECTED_STATIONS,

    "X_shape_exact":
        X.shape
        ==
        (
            N,
            12,
            9,
        ),

    "S_shape_exact":
        S.shape
        ==
        (
            N,
            12,
            87,
        ),

    "Y_shape_exact":
        Y.shape
        ==
        (
            N,
            3,
        ),

    "Y_mask_all_one":
        bool(
            np.all(
                np.asarray(
                    Y_mask
                )
                ==
                1
            )
        ),

    "Y_all_finite":
        bool(
            np.isfinite(
                Y_physical
            ).all()
        ),

    "S_all_finite":
        bool(
            finite_memmap(
                S
            )
        ),

    "R2_rows_match_R1":
        len(
            r2_pred
        )
        ==
        N,

    "sample_id_exact_order":
        bool(
            np.array_equal(
                metadata[
                    "sample_id"
                ].to_numpy(
                    dtype=np.int64
                ),
                np.arange(
                    N,
                    dtype=np.int64,
                ),
            )
        ),

    "R2_Y_matches_R1":
        bool(
            all(
                np.allclose(
                    r2_pred[
                        f"y_true_DO_{h}h"
                    ].to_numpy(
                        dtype=np.float64
                    ),
                    Y_physical[
                        :,
                        j
                    ],
                    rtol=0,
                    atol=1e-6,
                )
                for j, h in enumerate(
                    HORIZONS
                )
            )
        ),

    "three_CIS_seeds_exact":
        sorted(
            pred_scaled_by_seed.keys()
        )
        ==
        SEEDS,

    "DO_task_indices_0_1_2":
        DO_TASK_INDICES
        ==
        [
            0,
            1,
            2,
        ],

    "CIS_ensemble_scaled_finite":
        bool(
            np.isfinite(
                ensemble_scaled
            ).all()
        ),

    "CIS_ensemble_physical_finite":
        bool(
            np.isfinite(
                ensemble_physical
            ).all()
        ),

    "GRUD_reference_finite":
        bool(
            np.isfinite(
                grud_ensemble
            ).all()
        ),

    "paired_mask_exact":
        bool(
            np.array_equal(
                paired_mask,
                current_do_finite,
            )
        ),

    "persistence_finite_on_paired":
        bool(
            np.isfinite(
                persistence[
                    paired_mask
                ]
            ).all()
        ),

    "persistence_not_imputed_off_paired":
        bool(
            ~np.isfinite(
                persistence[
                    ~paired_mask
                ]
            ).any()
        ),

    "physical_scaled_metric_equivalence":
        bool(
            equivalence_ok
        ),

    "CIS_GRUD_station_bootstrap_22_stations":
        bool(
            (
                bootstrap_main[
                    "stations"
                ]
                ==
                EXPECTED_STATIONS
            ).all()
        ),

    "no_training":
        True,

    "no_refit":
        True,

    "no_tuning":
        True,

    "no_adapter_change":
        True,

    "no_station_reselection":
        True,

    "no_sample_reselection":
        True,
}


hard_validation_pass = bool(
    all(
        checks.values()
    )
)


for key, value in checks.items():
    print(
        f"{key:60s}",
        (
            "PASS"
            if value
            else "FAIL"
        )
    )


print(
    "\nhard_validation_pass =",
    hard_validation_pass
)


if not hard_validation_pass:
    raise RuntimeError(
        "Program32R3C hard validation failed."
    )


# =============================================================================
# [18] Build prediction dataframe
# =============================================================================

print(
    "\n[18] Writing combined prediction parquet"
)


pred_df = r2_pred.copy()


for j, horizon in enumerate(
    HORIZONS
):
    for seed in SEEDS:
        pred_df[
            f"cis_grud_seed{seed}_DO_{horizon}h"
        ] = pred_physical_by_seed[
            seed
        ][
            :,
            j
        ]

    pred_df[
        f"cis_grud_ensemble_DO_{horizon}h"
    ] = ensemble_physical[
        :,
        j
    ]


pred_df.to_parquet(
    PREDICTIONS_OUT,
    index=False,
)


# =============================================================================
# [19] Workbook
# =============================================================================

print(
    "\n[19] Writing metrics workbook"
)


summary_df = pd.DataFrame(
    [
        {
            "program":
                "32R3C",

            "version":
                VERSION,

            "scientific_role":
                "FROZEN_CROSS_SYSTEM_EXTERNAL_CIS_GRUD_EVALUATION",

            "samples_all":
                N,

            "samples_persistence_paired":
                int(
                    paired_mask.sum()
                ),

            "persistence_unavailable":
                int(
                    (
                        ~paired_mask
                    ).sum()
                ),

            "stations":
                station_count,

            "CIS_seeds":
                str(
                    SEEDS
                ),

            "CIS_trainable_parameters":
                EXPECTED_PARAMS,

            "history_steps":
                12,

            "history_interval_hours":
                4,

            "state_dim":
                87,

            "training":
                False,

            "refit":
                False,

            "tuning":
                False,

            "adapter_change":
                False,

            "station_reselection":
                False,

            "sample_reselection":
                False,

            "hard_validation_pass":
                hard_validation_pass,
        }
    ]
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


with pd.ExcelWriter(
    METRICS_OUT,
    engine="openpyxl",
) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )

    cis_vs_grud.to_excel(
        writer,
        sheet_name="cis_vs_grud",
        index=False,
    )

    cis_vs_persistence.to_excel(
        writer,
        sheet_name="cis_vs_persistence",
        index=False,
    )

    grud_vs_persistence.to_excel(
        writer,
        sheet_name="grud_vs_persistence",
        index=False,
    )

    metrics_df.to_excel(
        writer,
        sheet_name="overall_metrics",
        index=False,
    )

    station_metrics_df.to_excel(
        writer,
        sheet_name="station_metrics",
        index=False,
    )

    cis_grud_station_diff.to_excel(
        writer,
        sheet_name="station_diff_cis_grud",
        index=False,
    )

    bootstrap_df.to_excel(
        writer,
        sheet_name="cluster_bootstrap",
        index=False,
    )

    seed_metrics_df.to_excel(
        writer,
        sheet_name="cis_seed_metrics",
        index=False,
    )

    seed_macro_df.to_excel(
        writer,
        sheet_name="cis_seed_macro",
        index=False,
    )

    checkpoint_df.to_excel(
        writer,
        sheet_name="checkpoints",
        index=False,
    )

    equivalence_df.to_excel(
        writer,
        sheet_name="scale_equivalence",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )


# =============================================================================
# [20] Manifest
# =============================================================================

manifest = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "created_at":
        now_text(),

    "scientific_role":
        "FROZEN_CROSS_SYSTEM_EXTERNAL_CIS_GRUD_EVALUATION",

    "primary_comparison":
        "CIS-GRU-D ensemble versus frozen GRU-D ensemble",

    "secondary_reference":
        "Persistence on strict persistence-evaluable paired cohort",

    "cohort":
        {
            "all_external_samples":
                N,

            "stations":
                station_count,

            "persistence_paired_samples":
                int(
                    paired_mask.sum()
                ),

            "persistence_unavailable_samples":
                int(
                    (
                        ~paired_mask
                    ).sum()
                ),
        },

    "CIS_contract":
        {
            "history_steps":
                12,

            "history_interval_hours":
                4,

            "history_span_hours":
                44,

            "base_input_dim":
                9,

            "state_dim":
                87,

            "output_dim":
                15,

            "DO_task_indices":
                DO_TASK_INDICES,

            "seeds":
                SEEDS,

            "trainable_parameters":
                EXPECTED_PARAMS,
        },

    "frozen_guards":
        {
            "training":
                False,

            "refit":
                False,

            "tuning":
                False,

            "adapter_change":
                False,

            "station_reselection":
                False,

            "sample_reselection":
                False,

            "USGS_CIS_result_seen_before_R3A_contract_freeze":
                False,

            "USGS_CIS_result_seen_before_R3B_tensor_validation":
                False,
        },

    "statistical_inference":
        {
            "unit":
                "station",

            "method":
                "station-cluster bootstrap",

            "bootstrap_reps":
                BOOTSTRAP_REPS,

            "primary_difference":
                (
                    "station-level NRMSE(CIS-GRU-D) "
                    "- NRMSE(GRU-D)"
                ),

            "macro_definition":
                (
                    "mean of 4h, 12h, 24h station-level "
                    "NRMSE differences within station, "
                    "then station bootstrap"
                ),
        },

    "asset_hashes":
        {
            "program32R1_manifest_sha256":
                sha256_file(
                    R1_MANIFEST
                ),

            "program32R2_manifest_sha256":
                sha256_file(
                    R2_MANIFEST
                ),

            "program32R3A_protocol_sha256":
                sha256_file(
                    R3A_PROTOCOL
                ),

            "program32R3B_manifest_sha256":
                sha256_file(
                    R3B_MANIFEST
                ),

            "program23_protocol_sha256":
                sha256_file(
                    P23_PROTOCOL
                ),

            "cis_seed2026_checkpoint_sha256":
                sha256_file(
                    CIS_CHECKPOINT_DIR
                    /
                    "cis_grud_seed2026_best.pt"
                ),

            "cis_seed2027_checkpoint_sha256":
                sha256_file(
                    CIS_CHECKPOINT_DIR
                    /
                    "cis_grud_seed2027_best.pt"
                ),

            "cis_seed2028_checkpoint_sha256":
                sha256_file(
                    CIS_CHECKPOINT_DIR
                    /
                    "cis_grud_seed2028_best.pt"
                ),
        },

    "predictions":
        str(
            PREDICTIONS_OUT
        ),

    "metrics":
        str(
            METRICS_OUT
        ),

    "hard_validation_pass":
        hard_validation_pass,

    "next_stage":
        "SCIENTIFIC_INTERPRETATION_AND_MANUSCRIPT_INTEGRATION",
}


write_json(
    MANIFEST_OUT,
    manifest,
)


# =============================================================================
# [21] Run info
# =============================================================================

run_info = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "run_time":
        now_text(),

    "status":
        "PASS_FROZEN_CIS_GRUD_CROSS_SYSTEM_EXTERNAL_EVALUATION",

    "samples":
        N,

    "stations":
        station_count,

    "seeds":
        SEEDS,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "adapter_change":
        False,

    "hard_validation_pass":
        hard_validation_pass,

    "next_action":
        "SCIENTIFIC_REVIEW_OF_CIS_VS_GRUD_EXTERNAL_RESULTS",
}


write_json(
    RUN_INFO_OUT,
    run_info,
)


# =============================================================================
# [22] Final report
# =============================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "PROGRAM32R3C COMPLETE"
)

print(
    "=" * 120
)

print(
    "Samples                :",
    N
)

print(
    "Stations               :",
    station_count
)

print(
    "Persistence paired     :",
    int(
        paired_mask.sum()
    )
)

print(
    "CIS seeds              :",
    SEEDS
)

print(
    "CIS parameters         :",
    EXPECTED_PARAMS
)

print(
    "Hard validation        :",
    hard_validation_pass
)

print(
    "Training/refit/tuning  :",
    "FALSE / FALSE / FALSE"
)

print(
    "Adapter change         :",
    False
)

print(
    "\nPRIMARY: CIS-GRU-D ensemble vs GRU-D ensemble"
)

print(
    cis_vs_grud[
        [
            "horizon_hours",
            "n_cis",
            "n_grud",
            "rmse_cis",
            "rmse_grud",
            "nrmse_train_std_cis",
            "nrmse_train_std_grud",
            "r2_cis",
            "r2_grud",
            "delta_nrmse_cis_minus_grud",
            "relative_rmse_change_pct_cis_vs_grud",
        ]
    ].to_string(
        index=False
    )
)

print(
    "\nPRIMARY station-cluster bootstrap:"
)

print(
    bootstrap_main[
        [
            "horizon_hours",
            "stations",
            "point_difference_nrmse",
            "ci95_low",
            "ci95_high",
            "two_sided_bootstrap_p",
            "interpretation",
        ]
    ].to_string(
        index=False
    )
)

print(
    "\nSECONDARY: CIS-GRU-D vs Persistence:"
)

print(
    cis_vs_persistence[
        [
            "horizon_hours",
            "n_cis",
            "n_persistence",
            "rmse_cis",
            "rmse_persistence",
            "nrmse_train_std_cis",
            "nrmse_train_std_persistence",
            "r2_cis",
            "r2_persistence",
            "delta_nrmse_cis_minus_persistence",
            "relative_rmse_change_pct_cis_vs_persistence",
        ]
    ].to_string(
        index=False
    )
)

print(
    "\nPredictions :",
    PREDICTIONS_OUT
)

print(
    "Metrics     :",
    METRICS_OUT
)

print(
    "Manifest    :",
    MANIFEST_OUT
)

print(
    "Run info    :",
    RUN_INFO_OUT
)

print(
    "Next action :",
    run_info[
        "next_action"
    ]
)

print(
    "=" * 120
)