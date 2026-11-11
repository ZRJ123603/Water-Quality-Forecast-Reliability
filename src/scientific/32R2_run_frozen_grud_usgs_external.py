"""
====================================================================================================
Program32R2
Frozen GRU-D inference on repaired USGS Program21-compatible tensors

Scientific role
---------------
Run the three frozen Program21 GRU-D checkpoints on Program32R1 repaired USGS tensors.

NO:
- training
- refit
- tuning
- station reselection
- sample reselection
- scaler refit
- checkpoint modification

Evaluation cohorts
------------------
A. Absolute frozen GRU-D external evaluation
   - all Program32R1 evaluable samples
   - persistence availability is NOT required

B. Strict paired GRU-D vs Persistence comparison
   - only samples with finite current_DO at forecast origin
   - no imputation
   - no fallback
   - no deletion from the absolute GRU-D external cohort

Inputs
------
Program32R1:
    X        (N,12,9)
    M        (N,12,9)
    Delta    (N,12,9)
    X_last0  (N,9)
    Y        (N,3)      physical DO units
    Y_mask   (N,3)
    metadata.parquet

Frozen Program21:
    seeds 2026 / 2027 / 2028
    GRU-D architecture
    checkpoint weights

Program09 label scaler:
    dissolved_oxygen__4h
    dissolved_oxygen__12h
    dissolved_oxygen__24h

Outputs
-------
1. Three-seed frozen predictions
2. Three-seed ensemble prediction
3. Same-sample persistence on strict paired cohort
4. Physical-unit metrics
5. NRMSE normalized by TRAIN target-horizon std
6. Station-level paired metrics
7. Station-cluster bootstrap
8. Hard validation
9. Explicit audit of persistence-unavailable samples

====================================================================================================
"""

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ====================================================================================================
# Paths
# ====================================================================================================

ROOT = _ems_work_root() / '.'

R1_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

X_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X.npy'
)

M_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/M.npy'
)

DELTA_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Delta.npy'
)

X_LAST0_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/X_last0.npy'
)

Y_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y.npy'
)

Y_MASK_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/Y_mask.npy'
)

METADATA_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/metadata.parquet'
)

R1_MANIFEST_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'
)

CHECKPOINT_DIR = (
    _ems_work_root() / 'data/outputs/program21/grud_formal/checkpoints'
)

LABEL_SCALER_PATH = (
    _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
)

OUTPUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference'
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

PREDICTION_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_usgs_grud_predictions.parquet'
)

METRICS_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_usgs_grud_metrics.xlsx'
)

RUN_INFO_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_run_info.json'
)

MANIFEST_PATH = (
    _ems_work_root() / 'data/external/USGS/program32R/frozen_grud_inference/program32R2_manifest.json'
)


# ====================================================================================================
# Frozen scientific constants
# ====================================================================================================

SEEDS = [
    2026,
    2027,
    2028,
]

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]

HORIZONS = [
    4,
    12,
    24,
]

TASKS = [
    f"{target}__{h}h"
    for target in TARGETS
    for h in HORIZONS
]

DO_TASKS = [
    "dissolved_oxygen__4h",
    "dissolved_oxygen__12h",
    "dissolved_oxygen__24h",
]

DO_TASK_INDICES = [
    TASKS.index(task)
    for task in DO_TASKS
]

EXPECTED_DO_TASK_INDICES = [
    0,
    1,
    2,
]

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 3202

DEVICE = torch.device(
    "cpu"
)


# ====================================================================================================
# Utility functions
# ====================================================================================================

def sha256_file(
    path: Path
) -> str:

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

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


def safe_r2(
    y_true,
    y_pred,
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64,
    )

    ss_res = np.sum(
        (
            y_pred
            -
            y_true
        )
        ** 2
    )

    mean_y = np.mean(
        y_true
    )

    ss_tot = np.sum(
        (
            y_true
            -
            mean_y
        )
        ** 2
    )

    if ss_tot <= 0:

        return np.nan

    return float(
        1.0
        -
        ss_res
        /
        ss_tot
    )


def compute_metrics(
    y_true,
    y_pred,
    train_std,
):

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

    y_true = y_true[
        valid
    ]

    y_pred = y_pred[
        valid
    ]

    n = int(
        len(
            y_true
        )
    )

    if n == 0:

        return {
            "n":
                0,

            "mae":
                np.nan,

            "rmse":
                np.nan,

            "r2":
                np.nan,

            "bias":
                np.nan,

            "nrmse_train_std":
                np.nan,
        }

    error = (
        y_pred
        -
        y_true
    )

    mae = float(
        np.mean(
            np.abs(
                error
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                error ** 2
            )
        )
    )

    bias = float(
        np.mean(
            error
        )
    )

    return {
        "n":
            n,

        "mae":
            mae,

        "rmse":
            rmse,

        "r2":
            safe_r2(
                y_true,
                y_pred,
            ),

        "bias":
            bias,

        "nrmse_train_std":
            rmse
            /
            float(
                train_std
            ),
    }


# ====================================================================================================
# GRU-D
# Identical to Program21F / Program21G
# ====================================================================================================

class GRUD(
    nn.Module
):

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        dropout,
    ):

        super().__init__()

        self.input_size = (
            input_size
        )

        self.hidden_size = (
            hidden_size
        )

        self.gamma_x_w = (
            nn.Parameter(
                torch.zeros(
                    input_size
                )
            )
        )

        self.gamma_x_b = (
            nn.Parameter(
                torch.zeros(
                    input_size
                )
            )
        )

        self.gamma_h = (
            nn.Linear(
                input_size,
                hidden_size,
                bias=True,
            )
        )

        self.gru_cell = (
            nn.GRUCell(
                input_size * 2,
                hidden_size,
            )
        )

        self.dropout = (
            nn.Dropout(
                dropout
            )
        )

        self.head = (
            nn.Linear(
                hidden_size,
                output_size,
            )
        )


    def forward(
        self,
        X,
        M,
        Delta,
        X_last0,
    ):

        batch_size = (
            X.shape[0]
        )

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = (
            X_last0
        )

        # Program21 standardized empirical TRAIN mean
        # equals zero in standardized feature space.
        x_mean = torch.zeros(
            1,
            self.input_size,
            dtype=X.dtype,
            device=X.device,
        )

        for t in range(
            X.shape[1]
        ):

            x_t = (
                X[
                    :,
                    t,
                    :
                ]
            )

            m_t = (
                M[
                    :,
                    t,
                    :
                ]
            )

            d_t = (
                Delta[
                    :,
                    t,
                    :
                ]
            )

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

            gru_input = torch.cat(
                [
                    x_hat,
                    m_t,
                ],
                dim=-1,
            )

            h = self.gru_cell(
                gru_input,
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


# ====================================================================================================
# Header
# ====================================================================================================

print(
    "=" * 120
)

print(
    "Program32R2 - Frozen GRU-D inference on repaired USGS tensors"
)

print(
    "NO TRAINING / NO REFIT / NO TUNING / NO RESELECTION"
)

print(
    "=" * 120
)


# ====================================================================================================
# Required asset audit
# ====================================================================================================

required = [
    X_PATH,
    M_PATH,
    DELTA_PATH,
    X_LAST0_PATH,
    Y_PATH,
    Y_MASK_PATH,
    METADATA_PATH,
    R1_MANIFEST_PATH,
    LABEL_SCALER_PATH,
]

for seed in SEEDS:

    required.append(
        CHECKPOINT_DIR
        /
        f"grud_seed{seed}_best.pt"
    )


print(
    "\n[1] Required asset audit"
)

for path in required:

    print(
        f"{path.exists()}  {path}"
    )


if not all(
    path.exists()
    for path in required
):

    raise RuntimeError(
        "Program32R2 required input missing."
    )


with open(
    R1_MANIFEST_PATH,
    "r",
    encoding="utf-8",
) as f:

    r1_manifest = json.load(
        f
    )


if not r1_manifest.get(
    "hard_validation_pass",
    False,
):

    raise RuntimeError(
        "Program32R1 did not pass hard validation."
    )


# ====================================================================================================
# Load Program32R1 tensors
# ====================================================================================================

print(
    "\n[2] Loading repaired Program32R1 tensors"
)


X = np.load(
    X_PATH,
    mmap_mode="r",
)

M = np.load(
    M_PATH,
    mmap_mode="r",
)

Delta = np.load(
    DELTA_PATH,
    mmap_mode="r",
)

X_last0 = np.load(
    X_LAST0_PATH,
    mmap_mode="r",
)

Y_phys = np.load(
    Y_PATH,
    mmap_mode="r",
)

Y_mask = np.load(
    Y_MASK_PATH,
    mmap_mode="r",
)

metadata = pd.read_parquet(
    METADATA_PATH
)


N = int(
    X.shape[0]
)


print(
    "N       =",
    N
)

print(
    "X       =",
    X.shape
)

print(
    "M       =",
    M.shape
)

print(
    "Delta   =",
    Delta.shape
)

print(
    "X_last0 =",
    X_last0.shape
)

print(
    "Y       =",
    Y_phys.shape
)

print(
    "metadata=",
    len(
        metadata
    )
)


if X.shape != (
    N,
    12,
    9,
):

    raise RuntimeError(
        f"Unexpected X shape: {X.shape}"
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


if Y_phys.shape != (
    N,
    3,
):

    raise RuntimeError(
        "Y physical shape mismatch."
    )


if Y_mask.shape != (
    N,
    3,
):

    raise RuntimeError(
        "Y_mask shape mismatch."
    )


if len(
    metadata
) != N:

    raise RuntimeError(
        "Metadata row-count mismatch."
    )


# ====================================================================================================
# Frozen TRAIN label scaler
# ====================================================================================================

print(
    "\n[3] Frozen TRAIN label scaler audit"
)


with open(
    LABEL_SCALER_PATH,
    "r",
    encoding="utf-8",
) as f:

    scaler_payload = json.load(
        f
    )


if scaler_payload.get(
    "fit_split"
) != "train":

    raise RuntimeError(
        "Label scaler was not fitted on TRAIN."
    )


if scaler_payload.get(
    "validation_refit_performed"
):

    raise RuntimeError(
        "Validation refit unexpectedly performed."
    )


if scaler_payload.get(
    "test_refit_performed"
):

    raise RuntimeError(
        "Test refit unexpectedly performed."
    )


label_scalers = (
    scaler_payload[
        "label_scalers"
    ]
)


label_mean = np.zeros(
    3,
    dtype=np.float64,
)

label_std = np.zeros(
    3,
    dtype=np.float64,
)


for j, task in enumerate(
    DO_TASKS
):

    if task not in label_scalers:

        raise RuntimeError(
            f"Missing label scaler: {task}"
        )

    scale_info = (
        label_scalers[
            task
        ]
    )

    if scale_info.get(
        "transform"
    ) != "standard":

        raise RuntimeError(
            f"Unexpected label transform for {task}"
        )

    label_mean[
        j
    ] = float(
        scale_info[
            "mean"
        ]
    )

    label_std[
        j
    ] = float(
        scale_info[
            "std"
        ]
    )

    print(
        task,
        "mean=",
        label_mean[j],
        "std=",
        label_std[j],
    )


if not np.all(
    np.isfinite(
        label_mean
    )
):

    raise RuntimeError(
        "Non-finite label mean."
    )


if not np.all(
    np.isfinite(
        label_std
    )
):

    raise RuntimeError(
        "Non-finite label std."
    )


if not np.all(
    label_std
    >
    0
):

    raise RuntimeError(
        "Invalid label standard deviation."
    )


# Physical target -> Program21 scaled label space
Y_scaled = (
    (
        np.asarray(
            Y_phys,
            dtype=np.float64,
        )
        -
        label_mean[
            None,
            :
        ]
    )
    /
    label_std[
        None,
        :
    ]
).astype(
    np.float32
)


# ====================================================================================================
# Frozen checkpoints
# ====================================================================================================

print(
    "\n[4] Frozen Program21 GRU-D checkpoint audit"
)


models = []

checkpoint_rows = []

reference_config = None


for seed in SEEDS:

    checkpoint_path = (
        CHECKPOINT_DIR
        /
        f"grud_seed{seed}_best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    if int(
        checkpoint.get(
            "seed"
        )
    ) != seed:

        raise RuntimeError(
            f"Checkpoint seed mismatch: {seed}"
        )

    cfg = (
        checkpoint[
            "frozen_config"
        ]
    )

    config_subset = {
        "model":
            cfg.get(
                "model"
            ),

        "input_size":
            int(
                cfg[
                    "input_size"
                ]
            ),

        "hidden_size":
            int(
                cfg[
                    "hidden_size"
                ]
            ),

        "output_size":
            int(
                cfg[
                    "output_size"
                ]
            ),

        "dropout":
            float(
                cfg[
                    "dropout"
                ]
            ),

        "batch_size":
            int(
                cfg[
                    "batch_size"
                ]
            ),
    }


    if reference_config is None:

        reference_config = (
            config_subset
        )

    elif config_subset != reference_config:

        raise RuntimeError(
            "Frozen model configs differ across seeds."
        )


    if config_subset[
        "model"
    ] != "GRU-D":

        raise RuntimeError(
            "Unexpected model type."
        )


    if config_subset[
        "input_size"
    ] != 9:

        raise RuntimeError(
            "Frozen GRU-D input_size != 9."
        )


    if config_subset[
        "output_size"
    ] != 15:

        raise RuntimeError(
            "Frozen GRU-D output_size != 15."
        )


    model = GRUD(
        input_size=
            config_subset[
                "input_size"
            ],

        hidden_size=
            config_subset[
                "hidden_size"
            ],

        output_size=
            config_subset[
                "output_size"
            ],

        dropout=
            config_subset[
                "dropout"
            ],
    ).to(
        DEVICE
    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    model.eval()


    models.append(
        (
            seed,
            model,
        )
    )


    checkpoint_rows.append(
        {
            "seed":
                seed,

            "checkpoint":
                str(
                    checkpoint_path
                ),

            "sha256":
                sha256_file(
                    checkpoint_path
                ),

            "best_epoch":
                checkpoint.get(
                    "best_epoch"
                ),

            "best_validation_pooled_scaled_mse":
                checkpoint.get(
                    "best_validation_pooled_scaled_mse"
                ),

            "test_2024_read":
                checkpoint.get(
                    "test_2024_read"
                ),

            "test_used_for_tuning":
                checkpoint.get(
                    "test_used_for_tuning"
                ),

            "hyperparameter_search":
                checkpoint.get(
                    "hyperparameter_search"
                ),
        }
    )


    print(
        f"seed={seed}",
        f"best_epoch={checkpoint.get('best_epoch')}",
        f"val_mse={checkpoint.get('best_validation_pooled_scaled_mse')}",
    )


print(
    "frozen_config =",
    reference_config
)


INFERENCE_BATCH_SIZE = int(
    reference_config[
        "batch_size"
    ]
)


if DO_TASK_INDICES != EXPECTED_DO_TASK_INDICES:

    raise RuntimeError(
        f"Unexpected DO task indices: {DO_TASK_INDICES}"
    )


print(
    "DO task indices =",
    DO_TASK_INDICES
)


# ====================================================================================================
# Frozen inference
# ====================================================================================================

print(
    "\n[5] Frozen three-seed inference"
)


start_time = time.perf_counter()


seed_pred_scaled = {
    seed:
        np.empty(
            (
                N,
                3,
            ),
            dtype=np.float32,
        )
    for seed in SEEDS
}


with torch.inference_mode():

    for seed, model in models:

        print(
            f"\nSeed {seed}"
        )

        out = (
            seed_pred_scaled[
                seed
            ]
        )

        for start in range(
            0,
            N,
            INFERENCE_BATCH_SIZE,
        ):

            stop = min(
                N,
                start
                +
                INFERENCE_BATCH_SIZE,
            )


            # copy=True removes the NumPy mmap
            # non-writable warning in torch.from_numpy.
            xb_np = np.array(
                X[
                    start:stop
                ],
                dtype=np.float32,
                copy=True,
            )

            mb_np = np.array(
                M[
                    start:stop
                ],
                dtype=np.float32,
                copy=True,
            )

            db_np = np.array(
                Delta[
                    start:stop
                ],
                dtype=np.float32,
                copy=True,
            )

            x0_np = np.array(
                X_last0[
                    start:stop
                ],
                dtype=np.float32,
                copy=True,
            )


            xb = torch.from_numpy(
                xb_np
            ).to(
                DEVICE
            )

            mb = torch.from_numpy(
                mb_np
            ).to(
                DEVICE
            )

            db = torch.from_numpy(
                db_np
            ).to(
                DEVICE
            )

            x0b = torch.from_numpy(
                x0_np
            ).to(
                DEVICE
            )


            pred15 = model(
                xb,
                mb,
                db,
                x0b,
            )


            pred_do = (
                pred15[
                    :,
                    DO_TASK_INDICES
                ]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )


            if not np.isfinite(
                pred_do
            ).all():

                raise RuntimeError(
                    f"Non-finite prediction: "
                    f"seed={seed}, "
                    f"rows={start}:{stop}"
                )


            out[
                start:stop
            ] = (
                pred_do
            )


            if (
                start == 0
                or
                stop == N
                or
                (
                    stop % 50_000
                    <
                    INFERENCE_BATCH_SIZE
                )
            ):

                print(
                    f"  {stop:,}/{N:,}"
                )


# ====================================================================================================
# Ensemble and inverse scaling
# ====================================================================================================

print(
    "\n[6] Ensemble and physical-unit conversion"
)


ensemble_scaled = np.mean(
    np.stack(
        [
            seed_pred_scaled[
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


seed_pred_phys = {}


for seed in SEEDS:

    seed_pred_phys[
        seed
    ] = (
        seed_pred_scaled[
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
    ).astype(
        np.float32
    )


ensemble_phys = (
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
).astype(
    np.float32
)


if not np.isfinite(
    ensemble_phys
).all():

    raise RuntimeError(
        "Non-finite physical ensemble prediction."
    )


# ====================================================================================================
# Same-sample persistence
# ====================================================================================================

print(
    "\n[7] Same-sample persistence baseline"
)


if "current_DO" not in metadata.columns:

    raise RuntimeError(
        "metadata.current_DO missing."
    )


current_do = (
    metadata[
        "current_DO"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


current_do_finite = (
    np.isfinite(
        current_do
    )
)


current_do_finite_rate = float(
    np.mean(
        current_do_finite
    )
)


n_persistence_missing = int(
    (
        ~current_do_finite
    ).sum()
)


paired_mask = (
    current_do_finite.copy()
)


N_PAIRED = int(
    paired_mask.sum()
)


print(
    "current_DO finite rate =",
    current_do_finite_rate
)

print(
    "persistence evaluable samples =",
    N_PAIRED,
    "/",
    N
)

print(
    "persistence unavailable samples =",
    n_persistence_missing
)


# No imputation and no fallback.
# Persistence remains NaN where current_DO is unavailable.
persistence_phys = np.full(
    (
        N,
        3,
    ),
    np.nan,
    dtype=np.float32,
)


persistence_phys[
    paired_mask,
    :
] = np.repeat(
    current_do[
        paired_mask,
        None
    ],
    repeats=3,
    axis=1,
).astype(
    np.float32
)


persistence_scaled = np.full(
    (
        N,
        3,
    ),
    np.nan,
    dtype=np.float32,
)


persistence_scaled[
    paired_mask,
    :
] = (
    (
        persistence_phys[
            paired_mask,
            :
        ].astype(
            np.float64
        )
        -
        label_mean[
            None,
            :
        ]
    )
    /
    label_std[
        None,
        :
    ]
).astype(
    np.float32
)


# Explicit audit table for samples where persistence is undefined.
persistence_unavailable_df = (
    metadata.loc[
        ~paired_mask
    ]
    .copy()
)


# ====================================================================================================
# Hard QA
# ====================================================================================================

print(
    "\n[8] Prediction and scaling QA"
)


checks = {}


checks[
    "program32R1_passed"
] = bool(
    r1_manifest.get(
        "hard_validation_pass"
    )
)


checks[
    "sample_count_positive"
] = (
    N
    >
    0
)


checks[
    "metadata_rows_match"
] = (
    len(
        metadata
    )
    ==
    N
)


checks[
    "sample_id_unique"
] = (
    metadata[
        "sample_id"
    ]
    .nunique()
    ==
    N
)


checks[
    "sample_id_exact_order"
] = bool(
    np.array_equal(
        metadata[
            "sample_id"
        ]
        .to_numpy(
            dtype=np.int64
        ),
        np.arange(
            N,
            dtype=np.int64,
        ),
    )
)


checks[
    "Y_mask_all_one"
] = bool(
    np.all(
        Y_mask
        ==
        1
    )
)


checks[
    "Y_physical_finite"
] = bool(
    np.isfinite(
        Y_phys
    ).all()
)


checks[
    "Y_scaled_finite"
] = bool(
    np.isfinite(
        Y_scaled
    ).all()
)


checks[
    "three_seeds_exact"
] = (
    SEEDS
    ==
    [
        2026,
        2027,
        2028,
    ]
)


checks[
    "DO_task_indices_0_1_2"
] = (
    DO_TASK_INDICES
    ==
    [
        0,
        1,
        2,
    ]
)


checks[
    "ensemble_scaled_finite"
] = bool(
    np.isfinite(
        ensemble_scaled
    ).all()
)


checks[
    "ensemble_physical_finite"
] = bool(
    np.isfinite(
        ensemble_phys
    ).all()
)


checks[
    "paired_cohort_nonempty"
] = bool(
    N_PAIRED
    >
    0
)


checks[
    "persistence_defined_on_paired_cohort"
] = bool(
    np.isfinite(
        persistence_phys[
            paired_mask,
            :
        ]
    ).all()
)


checks[
    "persistence_missing_not_imputed"
] = bool(
    np.isnan(
        persistence_phys[
            ~paired_mask,
            :
        ]
    ).all()
)


checks[
    "paired_mask_equals_current_DO_finite"
] = bool(
    np.array_equal(
        paired_mask,
        np.isfinite(
            current_do
        ),
    )
)


# Check tensor Y and metadata Y are identical.
metadata_y = (
    metadata[
        [
            "Y_4h",
            "Y_12h",
            "Y_24h",
        ]
    ]
    .to_numpy(
        dtype=np.float32
    )
)


checks[
    "metadata_Y_matches_tensor_Y"
] = bool(
    np.allclose(
        metadata_y,
        np.asarray(
            Y_phys
        ),
        rtol=0,
        atol=1e-6,
        equal_nan=True,
    )
)


# Check:
# physical RMSE / TRAIN std == scaled-space RMSE
scale_equivalence_error = []


for j in range(
    3
):

    physical_rmse = float(
        np.sqrt(
            np.mean(
                (
                    ensemble_phys[
                        :,
                        j
                    ].astype(
                        np.float64
                    )
                    -
                    Y_phys[
                        :,
                        j
                    ].astype(
                        np.float64
                    )
                )
                ** 2
            )
        )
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
                    ].astype(
                        np.float64
                    )
                )
                ** 2
            )
        )
    )


    scale_equivalence_error.append(
        abs(
            physical_rmse
            /
            label_std[
                j
            ]
            -
            scaled_rmse
        )
    )


checks[
    "physical_scaled_metric_equivalence"
] = (
    max(
        scale_equivalence_error
    )
    <
    1e-5
)


HARD_VALIDATION_PASS = bool(
    all(
        checks.values()
    )
)


print(
    "hard_validation_pass =",
    HARD_VALIDATION_PASS
)


for key, value in checks.items():

    print(
        f"{key:48s}",
        (
            "PASS"
            if value
            else "FAIL"
        )
    )


if not HARD_VALIDATION_PASS:

    raise RuntimeError(
        "Program32R2 hard validation failed before metric reporting."
    )


# ====================================================================================================
# Model prediction lookup
# ====================================================================================================

model_predictions = {
    "GRU-D_ensemble":
        ensemble_phys,

    "Persistence":
        persistence_phys,
}


for seed in SEEDS:

    model_predictions[
        f"GRU-D_seed{seed}"
    ] = (
        seed_pred_phys[
            seed
        ]
    )


# ====================================================================================================
# Overall metrics
# ====================================================================================================

print(
    "\n[9] Overall physical-unit metrics"
)


overall_rows = []


# ----------------------------------------------------------------------------------------------------
# A. Absolute frozen GRU-D external performance
#    All Program32R1 samples = N
# ----------------------------------------------------------------------------------------------------

for model_name in [
    "GRU-D_ensemble",
    "GRU-D_seed2026",
    "GRU-D_seed2027",
    "GRU-D_seed2028",
]:

    pred = (
        model_predictions[
            model_name
        ]
    )

    for j, horizon in enumerate(
        HORIZONS
    ):

        metric = compute_metrics(
            Y_phys[
                :,
                j
            ],
            pred[
                :,
                j
            ],
            label_std[
                j
            ],
        )

        overall_rows.append(
            {
                "evaluation_cohort":
                    "all_external_samples",

                "model":
                    model_name,

                "target":
                    "dissolved_oxygen",

                "horizon_hours":
                    horizon,

                "task":
                    DO_TASKS[
                        j
                    ],

                "train_label_mean":
                    float(
                        label_mean[
                            j
                        ]
                    ),

                "train_label_std":
                    float(
                        label_std[
                            j
                        ]
                    ),

                **metric,
            }
        )


# ----------------------------------------------------------------------------------------------------
# B. Strict paired GRU-D vs Persistence
#    Only current_DO-finite samples
# ----------------------------------------------------------------------------------------------------

for model_name in [
    "GRU-D_ensemble",
    "Persistence",
]:

    pred = (
        model_predictions[
            model_name
        ]
    )

    for j, horizon in enumerate(
        HORIZONS
    ):

        metric = compute_metrics(
            Y_phys[
                paired_mask,
                j
            ],
            pred[
                paired_mask,
                j
            ],
            label_std[
                j
            ],
        )

        overall_rows.append(
            {
                "evaluation_cohort":
                    "paired_persistence_evaluable",

                "model":
                    model_name,

                "target":
                    "dissolved_oxygen",

                "horizon_hours":
                    horizon,

                "task":
                    DO_TASKS[
                        j
                    ],

                "train_label_mean":
                    float(
                        label_mean[
                            j
                        ]
                    ),

                "train_label_std":
                    float(
                        label_std[
                            j
                        ]
                    ),

                **metric,
            }
        )


overall_metrics = pd.DataFrame(
    overall_rows
)


print(
    overall_metrics[
        [
            "evaluation_cohort",
            "model",
            "horizon_hours",
            "n",
            "rmse",
            "mae",
            "r2",
            "nrmse_train_std",
        ]
    ].to_string(
        index=False
    )
)


# ====================================================================================================
# Strict paired comparison table
# ====================================================================================================

ensemble_overall = overall_metrics[
    (
        overall_metrics[
            "model"
        ]
        ==
        "GRU-D_ensemble"
    )
    &
    (
        overall_metrics[
            "evaluation_cohort"
        ]
        ==
        "paired_persistence_evaluable"
    )
].copy()


persistence_overall = overall_metrics[
    (
        overall_metrics[
            "model"
        ]
        ==
        "Persistence"
    )
    &
    (
        overall_metrics[
            "evaluation_cohort"
        ]
        ==
        "paired_persistence_evaluable"
    )
].copy()


comparison = ensemble_overall.merge(
    persistence_overall,
    on=[
        "target",
        "horizon_hours",
        "task",
    ],
    suffixes=(
        "_grud",
        "_persistence",
    ),
)


comparison[
    "delta_rmse_grud_minus_persistence"
] = (
    comparison[
        "rmse_grud"
    ]
    -
    comparison[
        "rmse_persistence"
    ]
)


comparison[
    "delta_nrmse_grud_minus_persistence"
] = (
    comparison[
        "nrmse_train_std_grud"
    ]
    -
    comparison[
        "nrmse_train_std_persistence"
    ]
)


comparison[
    "relative_rmse_change_pct"
] = (
    (
        comparison[
            "rmse_grud"
        ]
        -
        comparison[
            "rmse_persistence"
        ]
    )
    /
    comparison[
        "rmse_persistence"
    ]
    *
    100.0
)


# ====================================================================================================
# Station-level paired metrics
# ====================================================================================================

print(
    "\n[10] Station-level strict paired metrics"
)


station_ids = (
    metadata[
        "station_id"
    ]
    .astype(
        str
    )
    .to_numpy()
)


unique_stations = sorted(
    pd.unique(
        station_ids
    )
)


station_rows = []


for station in unique_stations:

    station_idx = (
        station_ids
        ==
        station
    )

    # Strict paired station cohort:
    # only forecast origins where persistence exists.
    idx = (
        station_idx
        &
        paired_mask
    )


    for model_name in [
        "GRU-D_ensemble",
        "Persistence",
    ]:

        pred = (
            model_predictions[
                model_name
            ]
        )

        for j, horizon in enumerate(
            HORIZONS
        ):

            metric = compute_metrics(
                Y_phys[
                    idx,
                    j
                ],
                pred[
                    idx,
                    j
                ],
                label_std[
                    j
                ],
            )

            station_rows.append(
                {
                    "station_id":
                        station,

                    "model":
                        model_name,

                    "evaluation_cohort":
                        "paired_persistence_evaluable",

                    "horizon_hours":
                        horizon,

                    **metric,
                }
            )


station_metrics = pd.DataFrame(
    station_rows
)


# ====================================================================================================
# Station macro summary
# ====================================================================================================

macro_rows = []


for model_name in [
    "GRU-D_ensemble",
    "Persistence",
]:

    for horizon in HORIZONS:

        subset = station_metrics[
            (
                station_metrics[
                    "model"
                ]
                ==
                model_name
            )
            &
            (
                station_metrics[
                    "horizon_hours"
                ]
                ==
                horizon
            )
        ]


        macro_rows.append(
            {
                "model":
                    model_name,

                "evaluation_cohort":
                    "paired_persistence_evaluable",

                "horizon_hours":
                    horizon,

                "stations":
                    int(
                        (
                            subset[
                                "n"
                            ]
                            >
                            0
                        ).sum()
                    ),

                "macro_rmse":
                    float(
                        subset[
                            "rmse"
                        ].mean()
                    ),

                "macro_mae":
                    float(
                        subset[
                            "mae"
                        ].mean()
                    ),

                "macro_r2":
                    float(
                        subset[
                            "r2"
                        ].mean()
                    ),

                "macro_nrmse_train_std":
                    float(
                        subset[
                            "nrmse_train_std"
                        ].mean()
                    ),
            }
        )


station_macro = pd.DataFrame(
    macro_rows
)


# ====================================================================================================
# Station-cluster bootstrap
# ====================================================================================================

print(
    "\n[11] Station-cluster bootstrap"
)


rng = np.random.default_rng(
    BOOTSTRAP_SEED
)


station_diff_table = {}


for horizon in HORIZONS:

    grud_station = station_metrics[
        (
            station_metrics[
                "model"
            ]
            ==
            "GRU-D_ensemble"
        )
        &
        (
            station_metrics[
                "horizon_hours"
            ]
            ==
            horizon
        )
    ][
        [
            "station_id",
            "n",
            "nrmse_train_std",
        ]
    ].rename(
        columns={
            "n":
                "n_grud",

            "nrmse_train_std":
                "grud",
        }
    )


    persistence_station = station_metrics[
        (
            station_metrics[
                "model"
            ]
            ==
            "Persistence"
        )
        &
        (
            station_metrics[
                "horizon_hours"
            ]
            ==
            horizon
        )
    ][
        [
            "station_id",
            "n",
            "nrmse_train_std",
        ]
    ].rename(
        columns={
            "n":
                "n_persistence",

            "nrmse_train_std":
                "persistence",
        }
    )


    merged = grud_station.merge(
        persistence_station,
        on="station_id",
        how="inner",
        validate="one_to_one",
    )


    merged = merged[
        (
            merged[
                "n_grud"
            ]
            >
            0
        )
        &
        (
            merged[
                "n_persistence"
            ]
            >
            0
        )
        &
        np.isfinite(
            merged[
                "grud"
            ]
        )
        &
        np.isfinite(
            merged[
                "persistence"
            ]
        )
    ].copy()


    merged[
        "difference_grud_minus_persistence"
    ] = (
        merged[
            "grud"
        ]
        -
        merged[
            "persistence"
        ]
    )


    station_diff_table[
        horizon
    ] = (
        merged
    )


# Common station set across all three horizons
bootstrap_stations = sorted(
    set.intersection(
        *[
            set(
                station_diff_table[
                    horizon
                ][
                    "station_id"
                ]
            )
            for horizon in HORIZONS
        ]
    )
)


if len(
    bootstrap_stations
) < 2:

    raise RuntimeError(
        "Insufficient stations for station-cluster bootstrap."
    )


diff_matrix = np.zeros(
    (
        len(
            bootstrap_stations
        ),
        3,
    ),
    dtype=np.float64,
)


for horizon_index, horizon in enumerate(
    HORIZONS
):

    station_table = (
        station_diff_table[
            horizon
        ]
        .set_index(
            "station_id"
        )
        .loc[
            bootstrap_stations
        ]
    )


    diff_matrix[
        :,
        horizon_index
    ] = (
        station_table[
            "difference_grud_minus_persistence"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


bootstrap_rows = []


def summarize_bootstrap(
    values,
    bootstrap_values,
    label,
    horizon,
):

    point = float(
        np.mean(
            values
        )
    )


    ci_low = float(
        np.quantile(
            bootstrap_values,
            0.025,
        )
    )


    ci_high = float(
        np.quantile(
            bootstrap_values,
            0.975,
        )
    )


    p_lower = (
        np.sum(
            bootstrap_values
            <=
            0
        )
        +
        1
    ) / (
        len(
            bootstrap_values
        )
        +
        1
    )


    p_upper = (
        np.sum(
            bootstrap_values
            >=
            0
        )
        +
        1
    ) / (
        len(
            bootstrap_values
        )
        +
        1
    )


    p_two_sided = min(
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
            "GRU-D better"
        )

    elif ci_low > 0:

        interpretation = (
            "Persistence better"
        )

    else:

        interpretation = (
            "No clear difference"
        )


    bootstrap_rows.append(
        {
            "comparison":
                label,

            "horizon_hours":
                horizon,

            "stations":
                len(
                    bootstrap_stations
                ),

            "bootstrap_reps":
                BOOTSTRAP_REPS,

            "point_difference_nrmse":
                point,

            "ci95_low":
                ci_low,

            "ci95_high":
                ci_high,

            "two_sided_bootstrap_p":
                float(
                    p_two_sided
                ),

            "interpretation":
                interpretation,
        }
    )


# Horizon-specific cluster bootstrap
for horizon_index, horizon in enumerate(
    HORIZONS
):

    bootstrap_values = np.empty(
        BOOTSTRAP_REPS,
        dtype=np.float64,
    )


    for b in range(
        BOOTSTRAP_REPS
    ):

        sampled_index = (
            rng.integers(
                0,
                len(
                    bootstrap_stations
                ),
                size=len(
                    bootstrap_stations
                ),
            )
        )


        bootstrap_values[
            b
        ] = float(
            np.mean(
                diff_matrix[
                    sampled_index,
                    horizon_index
                ]
            )
        )


    summarize_bootstrap(
        diff_matrix[
            :,
            horizon_index
        ],
        bootstrap_values,
        "GRU-D ensemble minus Persistence",
        horizon,
    )


# Macro across 4h / 12h / 24h
station_macro_difference = np.mean(
    diff_matrix,
    axis=1,
)


bootstrap_macro = np.empty(
    BOOTSTRAP_REPS,
    dtype=np.float64,
)


for b in range(
    BOOTSTRAP_REPS
):

    sampled_index = (
        rng.integers(
            0,
            len(
                bootstrap_stations
            ),
            size=len(
                bootstrap_stations
            ),
        )
    )


    bootstrap_macro[
        b
    ] = float(
        np.mean(
            station_macro_difference[
                sampled_index
            ]
        )
    )


summarize_bootstrap(
    station_macro_difference,
    bootstrap_macro,
    "GRU-D ensemble minus Persistence",
    "macro_4_12_24",
)


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)


print(
    bootstrap_df.to_string(
        index=False
    )
)


# ====================================================================================================
# Prediction parquet
# ====================================================================================================

print(
    "\n[12] Writing prediction parquet"
)


prediction_df = (
    metadata[
        [
            "sample_id",
            "station_id",
            "decision_time",
            "input_start",
            "input_end",
            "current_DO",
        ]
    ]
    .copy()
)


prediction_df[
    "persistence_evaluable"
] = (
    paired_mask.astype(
        np.uint8
    )
)


for j, horizon in enumerate(
    HORIZONS
):

    prediction_df[
        f"y_true_DO_{horizon}h"
    ] = np.asarray(
        Y_phys[
            :,
            j
        ],
        dtype=np.float32,
    )


    prediction_df[
        f"persistence_DO_{horizon}h"
    ] = (
        persistence_phys[
            :,
            j
        ]
    )


    for seed in SEEDS:

        prediction_df[
            f"grud_seed{seed}_DO_{horizon}h"
        ] = (
            seed_pred_phys[
                seed
            ][
                :,
                j
            ]
        )


    prediction_df[
        f"grud_ensemble_DO_{horizon}h"
    ] = (
        ensemble_phys[
            :,
            j
        ]
    )


prediction_df.to_parquet(
    PREDICTION_PATH,
    index=False,
    compression="zstd",
)


# ====================================================================================================
# Summary
# ====================================================================================================

summary_df = pd.DataFrame(
    [
        {
            "program":
                "32R2",

            "external_role":
                (
                    "cross-system external evaluation "
                    "under structural feature unavailability"
                ),

            "absolute_grud_samples":
                N,

            "paired_grud_persistence_samples":
                N_PAIRED,

            "persistence_unavailable_samples":
                n_persistence_missing,

            "stations":
                len(
                    unique_stations
                ),

            "bootstrap_stations":
                len(
                    bootstrap_stations
                ),

            "seeds":
                ",".join(
                    str(
                        seed
                    )
                    for seed in SEEDS
                ),

            "model":
                "Frozen Program21 GRU-D",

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

            "persistence_imputation":
                False,

            "structurally_missing_channels":
                4,

            "hard_validation_pass":
                HARD_VALIDATION_PASS,

            "elapsed_seconds":
                float(
                    time.perf_counter()
                    -
                    start_time
                ),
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


checkpoint_df = pd.DataFrame(
    checkpoint_rows
)


# ====================================================================================================
# Excel workbook
# ====================================================================================================

print(
    "\n[13] Writing metrics workbook"
)


with pd.ExcelWriter(
    METRICS_PATH,
    engine="openpyxl",
) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )

    comparison.to_excel(
        writer,
        sheet_name="grud_vs_persistence",
        index=False,
    )

    overall_metrics.to_excel(
        writer,
        sheet_name="overall_metrics",
        index=False,
    )

    station_macro.to_excel(
        writer,
        sheet_name="station_macro",
        index=False,
    )

    station_metrics.to_excel(
        writer,
        sheet_name="station_metrics",
        index=False,
    )

    bootstrap_df.to_excel(
        writer,
        sheet_name="cluster_bootstrap",
        index=False,
    )

    checkpoint_df.to_excel(
        writer,
        sheet_name="checkpoints",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )

    persistence_unavailable_df.to_excel(
        writer,
        sheet_name="persistence_unavailable",
        index=False,
    )


# ====================================================================================================
# Manifest
# ====================================================================================================

manifest = {
    "program":
        "32R2",

    "scientific_role":
        (
            "Frozen Program21 GRU-D cross-system external evaluation "
            "on repaired USGS adapter under structural feature unavailability."
        ),

    "evaluation_cohorts":
        {
            "absolute_grud_external":
                {
                    "n":
                        int(
                            N
                        ),

                    "definition":
                        (
                            "All Program32R1 samples with valid future DO labels."
                        ),
                },

            "strict_grud_vs_persistence_paired":
                {
                    "n":
                        int(
                            N_PAIRED
                        ),

                    "definition":
                        (
                            "Subset with finite current_DO at forecast origin. "
                            "No persistence imputation or fallback."
                        ),
                },

            "persistence_unavailable":
                {
                    "n":
                        int(
                            n_persistence_missing
                        ),
                },
        },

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

    "persistence_imputation":
        False,

    "R1_manifest":
        str(
            R1_MANIFEST_PATH
        ),

    "R1_manifest_sha256":
        sha256_file(
            R1_MANIFEST_PATH
        ),

    "label_scaler":
        str(
            LABEL_SCALER_PATH
        ),

    "label_scaler_sha256":
        sha256_file(
            LABEL_SCALER_PATH
        ),

    "seeds":
        SEEDS,

    "DO_task_indices":
        DO_TASK_INDICES,

    "label_mean":
        label_mean.tolist(),

    "label_std":
        label_std.tolist(),

    "absolute_samples":
        int(
            N
        ),

    "paired_samples":
        int(
            N_PAIRED
        ),

    "stations":
        len(
            unique_stations
        ),

    "bootstrap_stations":
        len(
            bootstrap_stations
        ),

    "structurally_missing_channels":
        [
            "permanganate_index",
            "ammonia_nitrogen",
            "total_phosphorus",
            "total_nitrogen",
        ],

    "prediction_file":
        str(
            PREDICTION_PATH
        ),

    "metrics_file":
        str(
            METRICS_PATH
        ),

    "hard_validation_pass":
        HARD_VALIDATION_PASS,

    "interpretation_boundary":
        (
            "This experiment evaluates transfer of the frozen Chinese-network "
            "GRU-D to a USGS monitoring system with five mapped input channels "
            "and four structurally unavailable Program21 channels. It is not "
            "a like-for-like nine-channel external replication."
        ),
}


with open(
    MANIFEST_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        manifest,
        f,
        ensure_ascii=False,
        indent=2,
    )


# ====================================================================================================
# Run info
# ====================================================================================================

run_info = {
    "program":
        "32R2",

    "status":
        (
            "PASS_FROZEN_USGS_GRUD_EXTERNAL_INFERENCE"
            if HARD_VALIDATION_PASS
            else
            "FAIL_FROZEN_USGS_GRUD_EXTERNAL_INFERENCE"
        ),

    "absolute_grud_samples":
        int(
            N
        ),

    "paired_grud_persistence_samples":
        int(
            N_PAIRED
        ),

    "persistence_unavailable_samples":
        int(
            n_persistence_missing
        ),

    "stations":
        len(
            unique_stations
        ),

    "seeds":
        SEEDS,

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

    "persistence_imputation":
        False,

    "hard_validation_pass":
        HARD_VALIDATION_PASS,

    "elapsed_seconds":
        float(
            time.perf_counter()
            -
            start_time
        ),

    "next_action":
        (
            "SCIENTIFIC_REVIEW_BEFORE_CIS_GRUD_EXTERNAL_ADAPTER"
            if HARD_VALIDATION_PASS
            else
            "STOP_AND_REPAIR"
        ),
}


with open(
    RUN_INFO_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        run_info,
        f,
        ensure_ascii=False,
        indent=2,
    )


# ====================================================================================================
# Final console report
# ====================================================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "PROGRAM32R2 COMPLETE"
)

print(
    "=" * 120
)


print(
    "Absolute GRU-D samples :",
    N
)

print(
    "Paired comparison      :",
    N_PAIRED
)

print(
    "Persistence unavailable:",
    n_persistence_missing
)

print(
    "Stations               :",
    len(
        unique_stations
    )
)

print(
    "Bootstrap stations     :",
    len(
        bootstrap_stations
    )
)

print(
    "Seeds                  :",
    SEEDS
)

print(
    "Hard validation        :",
    HARD_VALIDATION_PASS
)

print(
    "Training/refit/tuning  :",
    "FALSE / FALSE / FALSE"
)


print(
    "\nGRU-D ensemble vs Persistence "
    "(strict paired cohort):"
)


print(
    comparison[
        [
            "horizon_hours",
            "n_grud",
            "n_persistence",
            "rmse_grud",
            "rmse_persistence",
            "nrmse_train_std_grud",
            "nrmse_train_std_persistence",
            "r2_grud",
            "r2_persistence",
            "delta_nrmse_grud_minus_persistence",
            "relative_rmse_change_pct",
        ]
    ].to_string(
        index=False
    )
)


print(
    "\nStation-cluster bootstrap:"
)


print(
    bootstrap_df[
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
    "\nPersistence unavailable samples:"
)


if len(
    persistence_unavailable_df
) > 0:

    print(
        persistence_unavailable_df.to_string(
            index=False
        )
    )

else:

    print(
        "NONE"
    )


print(
    "\nPredictions :",
    PREDICTION_PATH
)

print(
    "Metrics     :",
    METRICS_PATH
)

print(
    "Manifest    :",
    MANIFEST_PATH
)

print(
    "Run info    :",
    RUN_INFO_PATH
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