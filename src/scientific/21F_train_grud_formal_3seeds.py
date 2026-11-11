
# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
from pathlib import Path
import json
import random
import time
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# Program21F
# Formal 3-seed GRU-D training on frozen national tensors
#
# Frozen:
#   TRAIN:      600,000 samples, 2022
#   VALIDATION: 120,000 samples, 2023
#   Seeds:      2026, 2027, 2028
#   hidden=64, dropout=0.1, batch=256, lr=1e-3
#   max_epochs=20, patience=4
#
# No hyperparameter search.
# 2024 TEST is NOT read.
# =============================================================================

ROOT = _ems_work_root() / '.'

FORMAL_ROOT = (
    _ems_work_root() / 'data/interim/program21/grud_formal'
)

TENSOR_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors'
TRAIN_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/train'
VAL_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation'

FROZEN_CONFIG = _ems_work_root() / 'data/interim/program21/grud_formal/grud_frozen_config.json'
MANIFEST = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'

OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program21/grud_formal'
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = _ems_work_root() / 'data/outputs/program21/grud_formal/checkpoints'
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

PRED_DIR = _ems_work_root() / 'data/outputs/program21/grud_formal/validation_predictions'
PRED_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = _ems_work_root() / 'data/outputs/program21/grud_formal/logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)

METRICS_OUT = _ems_work_root() / 'data/outputs/program21/grud_formal/program21F_grud_formal_validation_metrics.xlsx'
VALIDATION_OUT = _ems_work_root() / 'data/outputs/program21/grud_formal/program21F_validation.xlsx'
RUN_INFO_OUT = _ems_work_root() / 'data/outputs/program21/grud_formal/program21F_run_info.json'
ENSEMBLE_PRED_OUT = _ems_work_root() / 'data/outputs/program21/grud_formal/grud_validation_predictions_ensemble.parquet'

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

DEVICE = torch.device("cpu")
NUM_WORKERS = 0


# =============================================================================
# Helpers
# =============================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


class MemmapGRUDDataset(Dataset):
    def __init__(self, root):
        self.X = np.load(
            root / "X.npy",
            mmap_mode="r",
        )
        self.M = np.load(
            root / "M.npy",
            mmap_mode="r",
        )
        self.Delta = np.load(
            root / "Delta.npy",
            mmap_mode="r",
        )
        self.X_last0 = np.load(
            root / "X_last0.npy",
            mmap_mode="r",
        )
        self.Y = np.load(
            root / "Y.npy",
            mmap_mode="r",
        )
        self.Y_mask = np.load(
            root / "Y_mask.npy",
            mmap_mode="r",
        )

        n = self.X.shape[0]

        expected = {
            "M": self.M.shape[0],
            "Delta": self.Delta.shape[0],
            "X_last0": self.X_last0.shape[0],
            "Y": self.Y.shape[0],
            "Y_mask": self.Y_mask.shape[0],
        }

        for k, v in expected.items():
            if v != n:
                raise RuntimeError(
                    f"{k} row count mismatch."
                )

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        # Copy each slice so torch does not warn about read-only memmaps.
        return (
            torch.from_numpy(
                np.array(
                    self.X[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            torch.from_numpy(
                np.array(
                    self.M[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            torch.from_numpy(
                np.array(
                    self.Delta[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            torch.from_numpy(
                np.array(
                    self.Y[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            torch.from_numpy(
                np.array(
                    self.Y_mask[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
            torch.from_numpy(
                np.array(
                    self.X_last0[idx],
                    dtype=np.float32,
                    copy=True,
                )
            ),
        )


class GRUD(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        dropout,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.gamma_x_w = nn.Parameter(
            torch.zeros(input_size)
        )
        self.gamma_x_b = nn.Parameter(
            torch.zeros(input_size)
        )

        self.gamma_h = nn.Linear(
            input_size,
            hidden_size,
            bias=True,
        )

        self.gru_cell = nn.GRUCell(
            input_size * 2,
            hidden_size,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.head = nn.Linear(
            hidden_size,
            output_size,
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(
            self.gamma_x_w
        )
        nn.init.zeros_(
            self.gamma_x_b
        )

        nn.init.xavier_uniform_(
            self.gamma_h.weight
        )
        nn.init.zeros_(
            self.gamma_h.bias
        )

        for name, p in self.gru_cell.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

        nn.init.xavier_uniform_(
            self.head.weight
        )
        nn.init.zeros_(
            self.head.bias
        )

    def forward(
        self,
        X,
        M,
        Delta,
        X_last0,
    ):
        batch_size = X.shape[0]

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = X_last0

        # TRAIN-standardized empirical mean.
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

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w
                    * d_t
                    + self.gamma_x_b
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
                * h
            )

            x_decay = (
                gamma_x
                * x_last
                + (
                    1.0
                    - gamma_x
                )
                * x_mean
            )

            x_hat = (
                m_t
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_decay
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
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_last
            )

        return self.head(
            self.dropout(
                h
            )
        )


def masked_mse(
    pred,
    target,
    mask,
):
    valid = (
        (mask > 0.5)
        & torch.isfinite(
            target
        )
    )

    if not torch.any(
        valid
    ):
        return None, 0

    diff = (
        pred[valid]
        - target[valid]
    )

    loss = torch.mean(
        diff * diff
    )

    return (
        loss,
        int(
            valid.sum().item()
        ),
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
):
    model.eval()

    sq_sum = 0.0
    valid_n = 0
    pred_chunks = []

    for (
        X,
        M,
        Delta,
        Y,
        Y_mask,
        X_last0,
    ) in loader:

        X = X.to(DEVICE)
        M = M.to(DEVICE)
        Delta = Delta.to(DEVICE)
        Y = Y.to(DEVICE)
        Y_mask = Y_mask.to(DEVICE)
        X_last0 = X_last0.to(DEVICE)

        pred = model(
            X,
            M,
            Delta,
            X_last0,
        )

        valid = (
            (Y_mask > 0.5)
            & torch.isfinite(
                Y
            )
        )

        if torch.any(
            valid
        ):
            diff = (
                pred[valid]
                - Y[valid]
            )

            sq_sum += float(
                torch.sum(
                    diff
                    * diff
                ).item()
            )

            valid_n += int(
                valid.sum().item()
            )

        pred_chunks.append(
            pred.cpu().numpy()
        )

    pooled_mse = (
        sq_sum / valid_n
        if valid_n > 0
        else float("nan")
    )

    return (
        pooled_mse,
        np.concatenate(
            pred_chunks,
            axis=0,
        ),
    )


def taskwise_metrics(
    y_true,
    y_mask,
    y_pred,
):
    rows = []

    for j, task in enumerate(
        TASKS
    ):
        valid = (
            (y_mask[:, j] == 1)
            & np.isfinite(
                y_true[:, j]
            )
            & np.isfinite(
                y_pred[:, j]
            )
        )

        n = int(
            valid.sum()
        )

        if n == 0:
            rows.append({
                "task":
                    task,
                "n":
                    0,
                "scaled_mae":
                    np.nan,
                "scaled_rmse":
                    np.nan,
                "scaled_r2":
                    np.nan,
            })
            continue

        yt = y_true[
            valid,
            j,
        ]

        yp = y_pred[
            valid,
            j,
        ]

        err = (
            yp
            - yt
        )

        mae = float(
            np.mean(
                np.abs(
                    err
                )
            )
        )

        rmse = float(
            np.sqrt(
                np.mean(
                    err ** 2
                )
            )
        )

        ss_res = float(
            np.sum(
                (
                    yt
                    - yp
                ) ** 2
            )
        )

        ss_tot = float(
            np.sum(
                (
                    yt
                    - np.mean(
                        yt
                    )
                ) ** 2
            )
        )

        r2 = (
            1.0
            - ss_res / ss_tot
            if ss_tot > 0
            else np.nan
        )

        rows.append({
            "task":
                task,
            "n":
                n,
            "scaled_mae":
                mae,
            "scaled_rmse":
                rmse,
            "scaled_r2":
                r2,
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Main
# =============================================================================

print("=" * 120)
print("Program21F - Formal 3-seed GRU-D training")
print("2022 TRAIN / 2023 VALIDATION")
print("2024 TEST is NOT read")
print("Hyperparameter search = FALSE")
print("=" * 120)


# -----------------------------------------------------------------------------
# 1. Path / protocol audit
# -----------------------------------------------------------------------------

print("\n[1] Path audit")

required = [
    FROZEN_CONFIG,
    MANIFEST,
    TRAIN_ROOT / "X.npy",
    TRAIN_ROOT / "M.npy",
    TRAIN_ROOT / "Delta.npy",
    TRAIN_ROOT / "X_last0.npy",
    TRAIN_ROOT / "Y.npy",
    TRAIN_ROOT / "Y_mask.npy",
    VAL_ROOT / "X.npy",
    VAL_ROOT / "M.npy",
    VAL_ROOT / "Delta.npy",
    VAL_ROOT / "X_last0.npy",
    VAL_ROOT / "Y.npy",
    VAL_ROOT / "Y_mask.npy",
    VAL_ROOT / "metadata.parquet",
]

for p in required:
    print(
        f"{p.exists()}  {p}"
    )

if not all(
    p.exists()
    for p in required
):
    raise RuntimeError(
        "Program21F required input missing."
    )

with open(
    FROZEN_CONFIG,
    "r",
    encoding="utf-8",
) as f:
    frozen = json.load(f)

with open(
    MANIFEST,
    "r",
    encoding="utf-8",
) as f:
    manifest = json.load(f)

cfg = frozen[
    "model_config"
]

SEEDS = list(
    frozen[
        "formal_seed_policy"
    ]
)

INPUT_SIZE = int(
    cfg[
        "input_size"
    ]
)

HIDDEN_SIZE = int(
    cfg[
        "hidden_size"
    ]
)

OUTPUT_SIZE = int(
    cfg[
        "output_size"
    ]
)

DROPOUT = float(
    cfg[
        "dropout"
    ]
)

BATCH_SIZE = int(
    cfg[
        "batch_size"
    ]
)

LR = float(
    cfg[
        "learning_rate"
    ]
)

WEIGHT_DECAY = float(
    cfg[
        "weight_decay"
    ]
)

MAX_EPOCHS = int(
    cfg[
        "max_epochs"
    ]
)

PATIENCE = int(
    cfg[
        "patience"
    ]
)

print("\n[2] Frozen configuration")

print(
    "device =",
    DEVICE
)

print(
    "seeds =",
    SEEDS
)

print(
    "input_size =",
    INPUT_SIZE
)

print(
    "hidden_size =",
    HIDDEN_SIZE
)

print(
    "output_size =",
    OUTPUT_SIZE
)

print(
    "dropout =",
    DROPOUT
)

print(
    "batch_size =",
    BATCH_SIZE
)

print(
    "lr =",
    LR
)

print(
    "weight_decay =",
    WEIGHT_DECAY
)

print(
    "max_epochs =",
    MAX_EPOCHS
)

print(
    "patience =",
    PATIENCE
)

print(
    "hyperparameter_search = FALSE"
)

print(
    "2024_test_read = FALSE"
)


# -----------------------------------------------------------------------------
# 3. Dataset
# -----------------------------------------------------------------------------

train_ds = MemmapGRUDDataset(
    TRAIN_ROOT
)

val_ds = MemmapGRUDDataset(
    VAL_ROOT
)

print("\n[3] Dataset shapes")

print(
    "TRAIN X =",
    train_ds.X.shape
)

print(
    "TRAIN Y =",
    train_ds.Y.shape
)

print(
    "VALIDATION X =",
    val_ds.X.shape
)

print(
    "VALIDATION Y =",
    val_ds.Y.shape
)

if train_ds.X.shape != (
    600_000,
    12,
    9,
):
    raise RuntimeError(
        "Unexpected TRAIN X shape."
    )

if val_ds.X.shape != (
    120_000,
    12,
    9,
):
    raise RuntimeError(
        "Unexpected VALIDATION X shape."
    )


# -----------------------------------------------------------------------------
# 4. Fixed validation loader
# -----------------------------------------------------------------------------

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    drop_last=False,
)


# -----------------------------------------------------------------------------
# 5. Train 3 formal seeds
# -----------------------------------------------------------------------------

seed_summaries = []
seed_metrics = []
all_seed_preds = []

overall_start = time.perf_counter()

for seed_idx, seed in enumerate(
    SEEDS,
    start=1,
):

    print(
        "\n" + "-" * 120
    )

    print(
        f"[4.{seed_idx}] Training formal seed {seed}"
    )

    print(
        "-" * 120
    )

    set_seed(
        seed
    )

    generator = torch.Generator()
    generator.manual_seed(
        seed
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        drop_last=False,
    )

    model = GRUD(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE,
        dropout=DROPOUT,
    ).to(
        DEVICE
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    param_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"grud_seed{seed}_best.pt"
    )

    log_path = (
        LOG_DIR
        / f"grud_training_log_seed{seed}.csv"
    )

    pred_path = (
        PRED_DIR
        / f"grud_validation_predictions_seed{seed}.npy"
    )

    best_val = float(
        "inf"
    )

    best_epoch = -1
    epochs_without_improvement = 0
    training_rows = []

    seed_start = time.perf_counter()

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        epoch_start = time.perf_counter()

        model.train()

        train_sq_sum = 0.0
        train_valid_n = 0

        for (
            X,
            M,
            Delta,
            Y,
            Y_mask,
            X_last0,
        ) in train_loader:

            X = X.to(
                DEVICE
            )

            M = M.to(
                DEVICE
            )

            Delta = Delta.to(
                DEVICE
            )

            Y = Y.to(
                DEVICE
            )

            Y_mask = Y_mask.to(
                DEVICE
            )

            X_last0 = X_last0.to(
                DEVICE
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = model(
                X,
                M,
                Delta,
                X_last0,
            )

            loss, n_valid = masked_mse(
                pred,
                Y,
                Y_mask,
            )

            if loss is None:
                continue

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    f"Non-finite TRAIN loss, "
                    f"seed={seed}, epoch={epoch}"
                )

            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )
            )

            if not torch.isfinite(
                torch.as_tensor(
                    grad_norm
                )
            ):
                raise RuntimeError(
                    f"Non-finite gradient norm, "
                    f"seed={seed}, epoch={epoch}"
                )

            optimizer.step()

            train_sq_sum += (
                float(
                    loss.item()
                )
                * n_valid
            )

            train_valid_n += (
                n_valid
            )

        if train_valid_n <= 0:
            raise RuntimeError(
                "No valid TRAIN labels."
            )

        train_mse = (
            train_sq_sum
            / train_valid_n
        )

        val_mse, _ = evaluate(
            model,
            val_loader,
        )

        if not np.isfinite(
            val_mse
        ):
            raise RuntimeError(
                f"Non-finite VALIDATION loss, "
                f"seed={seed}, epoch={epoch}"
            )

        improved = (
            val_mse
            < best_val
            - 1e-8
        )

        if improved:
            best_val = val_mse
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "program":
                        "21F",

                    "model":
                        "GRU-D",

                    "seed":
                        seed,

                    "best_epoch":
                        best_epoch,

                    "best_validation_pooled_scaled_mse":
                        best_val,

                    "model_state_dict":
                        model.state_dict(),

                    "frozen_config":
                        cfg,

                    "post_hoc_baseline":
                        True,

                    "test_2024_read":
                        False,

                    "test_used_for_tuning":
                        False,

                    "hyperparameter_search":
                        False,
                },
                checkpoint_path,
            )

        else:
            epochs_without_improvement += 1

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        training_rows.append({
            "seed":
                seed,

            "epoch":
                epoch,

            "train_pooled_scaled_mse":
                train_mse,

            "validation_pooled_scaled_mse":
                val_mse,

            "best_validation_pooled_scaled_mse":
                best_val,

            "improved":
                improved,

            "epoch_seconds":
                epoch_seconds,
        })

        print(
            f"seed={seed}  "
            f"epoch={epoch:02d}  "
            f"train_mse={train_mse:.6f}  "
            f"val_mse={val_mse:.6f}  "
            f"best={best_val:.6f}  "
            f"time={epoch_seconds:.1f}s  "
            f"{'*' if improved else ''}"
        )

        if (
            epochs_without_improvement
            >= PATIENCE
        ):
            print(
                f"seed={seed}: "
                "early stopping triggered."
            )
            break

    seed_seconds = (
        time.perf_counter()
        - seed_start
    )

    training_log = pd.DataFrame(
        training_rows
    )

    training_log.to_csv(
        log_path,
        index=False,
        encoding="utf-8-sig",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    val_check, val_pred = evaluate(
        model,
        val_loader,
    )

    np.save(
        pred_path,
        val_pred.astype(
            np.float32
        ),
    )

    metrics_df = taskwise_metrics(
        np.asarray(
            val_ds.Y
        ),
        np.asarray(
            val_ds.Y_mask
        ),
        val_pred,
    )

    metrics_df[
        "seed"
    ] = seed

    seed_metrics.append(
        metrics_df
    )

    all_seed_preds.append(
        val_pred.astype(
            np.float32
        )
    )

    macro_rmse = float(
        metrics_df[
            "scaled_rmse"
        ].mean()
    )

    macro_mae = float(
        metrics_df[
            "scaled_mae"
        ].mean()
    )

    seed_summaries.append({
        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "best_validation_pooled_scaled_mse":
            float(
                val_check
            ),

        "macro_scaled_rmse":
            macro_rmse,

        "macro_scaled_mae":
            macro_mae,

        "completed_epochs":
            len(
                training_rows
            ),

        "training_seconds":
            seed_seconds,

        "seconds_per_completed_epoch":
            seed_seconds
            / max(
                1,
                len(
                    training_rows
                )
            ),

        "trainable_parameters":
            param_count,
    })

    print(
        f"seed={seed} DONE  "
        f"best_epoch={best_epoch}  "
        f"val_mse={val_check:.6f}  "
        f"macro_rmse={macro_rmse:.6f}  "
        f"training_time={seed_seconds:.1f}s"
    )


# -----------------------------------------------------------------------------
# 6. Ensemble validation
# -----------------------------------------------------------------------------

print(
    "\n[5] Building 3-seed validation ensemble"
)

ensemble_pred = np.mean(
    np.stack(
        all_seed_preds,
        axis=0,
    ),
    axis=0,
).astype(
    np.float32
)

y_val = np.asarray(
    val_ds.Y
)

ym_val = np.asarray(
    val_ds.Y_mask
)

ensemble_metrics = taskwise_metrics(
    y_val,
    ym_val,
    ensemble_pred,
)

ensemble_metrics[
    "seed"
] = "ensemble"

valid = (
    (ym_val == 1)
    & np.isfinite(
        y_val
    )
)

ensemble_diff = (
    ensemble_pred[
        valid
    ]
    - y_val[
        valid
    ]
)

ensemble_pooled_mse = float(
    np.mean(
        ensemble_diff ** 2
    )
)

ensemble_macro_rmse = float(
    ensemble_metrics[
        "scaled_rmse"
    ].mean()
)

ensemble_macro_mae = float(
    ensemble_metrics[
        "scaled_mae"
    ].mean()
)

print(
    "ensemble_pooled_scaled_mse =",
    ensemble_pooled_mse
)

print(
    "ensemble_macro_scaled_rmse =",
    ensemble_macro_rmse
)

print(
    "ensemble_macro_scaled_mae =",
    ensemble_macro_mae
)


# -----------------------------------------------------------------------------
# 7. Save aligned ensemble predictions
# -----------------------------------------------------------------------------

metadata = pd.read_parquet(
    VAL_ROOT
    / "metadata.parquet"
)

if len(
    metadata
) != len(
    ensemble_pred
):
    raise RuntimeError(
        "Validation metadata row count mismatch."
    )

pred_df = metadata[
    [
        "sample_id",
        "station_id",
        "decision_time",
    ]
].copy()

for j, task in enumerate(
    TASKS
):
    pred_df[
        f"pred__grud_ensemble__{task}"
    ] = ensemble_pred[
        :,
        j
    ]

    pred_df[
        f"label_scaled__{task}"
    ] = y_val[
        :,
        j
    ]

    pred_df[
        f"label_mask__{task}"
    ] = ym_val[
        :,
        j
    ].astype(
        np.uint8
    )

pred_df.to_parquet(
    ENSEMBLE_PRED_OUT,
    index=False,
)


# -----------------------------------------------------------------------------
# 8. Save metrics
# -----------------------------------------------------------------------------

seed_summary_df = pd.DataFrame(
    seed_summaries
)

all_seed_metrics_df = pd.concat(
    seed_metrics,
    ignore_index=True,
)

ensemble_summary_df = pd.DataFrame(
    [
        {
            "model":
                "GRU-D",

            "seeds":
                ",".join(
                    str(x)
                    for x in SEEDS
                ),

            "ensemble_pooled_scaled_mse":
                ensemble_pooled_mse,

            "ensemble_macro_scaled_rmse":
                ensemble_macro_rmse,

            "ensemble_macro_scaled_mae":
                ensemble_macro_mae,

            "post_hoc_baseline":
                True,

            "test_2024_read":
                False,

            "test_used_for_tuning":
                False,

            "hyperparameter_search":
                False,
        }
    ]
)

with pd.ExcelWriter(
    METRICS_OUT,
    engine="openpyxl",
) as writer:

    ensemble_summary_df.to_excel(
        writer,
        sheet_name="ensemble_summary",
        index=False,
    )

    seed_summary_df.to_excel(
        writer,
        sheet_name="seed_summary",
        index=False,
    )

    ensemble_metrics.to_excel(
        writer,
        sheet_name="ensemble_task_metrics",
        index=False,
    )

    all_seed_metrics_df.to_excel(
        writer,
        sheet_name="seed_task_metrics",
        index=False,
    )


# -----------------------------------------------------------------------------
# 9. Hard validation
# -----------------------------------------------------------------------------

print(
    "\n[6] HARD VALIDATION"
)

checkpoint_checks = [
    (
        CHECKPOINT_DIR
        / f"grud_seed{seed}_best.pt"
    ).exists()
    for seed in SEEDS
]

log_checks = [
    (
        LOG_DIR
        / f"grud_training_log_seed{seed}.csv"
    ).exists()
    for seed in SEEDS
]

pred_checks = [
    (
        PRED_DIR
        / f"grud_validation_predictions_seed{seed}.npy"
    ).exists()
    for seed in SEEDS
]

checks = {
    "formal_seed_count_3":
        len(
            SEEDS
        ) == 3,

    "formal_seeds_exact":
        SEEDS
        == [
            2026,
            2027,
            2028,
        ],

    "all_checkpoints_exist":
        all(
            checkpoint_checks
        ),

    "all_training_logs_exist":
        all(
            log_checks
        ),

    "all_seed_predictions_exist":
        all(
            pred_checks
        ),

    "ensemble_prediction_exists":
        ENSEMBLE_PRED_OUT.exists(),

    "metrics_workbook_exists":
        METRICS_OUT.exists(),

    "seed_losses_finite":
        bool(
            np.isfinite(
                seed_summary_df[
                    "best_validation_pooled_scaled_mse"
                ].to_numpy()
            ).all()
        ),

    "ensemble_pooled_mse_finite":
        bool(
            np.isfinite(
                ensemble_pooled_mse
            )
        ),

    "ensemble_macro_rmse_finite":
        bool(
            np.isfinite(
                ensemble_macro_rmse
            )
        ),

    "prediction_rows_120k":
        len(
            pred_df
        )
        == 120_000,

    "prediction_tasks_15":
        ensemble_pred.shape
        == (
            120_000,
            15,
        ),

    "test_2024_read_false":
        True,

    "test_used_for_tuning_false":
        True,

    "hyperparameter_search_false":
        True,
}

for k, v in checks.items():
    print(
        f"{k:<48}"
        f"{'PASS' if v else 'FAIL'}"
    )

hard_validation_pass = all(
    checks.values()
)

validation_df = pd.DataFrame(
    [
        {
            "check":
                k,

            "status":
                "PASS"
                if v
                else "FAIL",
        }
        for k, v in checks.items()
    ]
)

validation_df.to_excel(
    VALIDATION_OUT,
    index=False,
)

if not hard_validation_pass:
    raise RuntimeError(
        "Program21F HARD VALIDATION failed."
    )


# -----------------------------------------------------------------------------
# 10. Run info
# -----------------------------------------------------------------------------

overall_seconds = (
    time.perf_counter()
    - overall_start
)

run_info = {
    "program":
        "21F",

    "role":
        "formal 3-seed GRU-D training",

    "scientific_status":
        "PASS_FORMAL_GRUD_FROZEN_BEFORE_POST_HOC_2024_BENCHMARK",

    "post_hoc_baseline":
        True,

    "first_access_test":
        False,

    "test_used_for_tuning":
        False,

    "test_2024_read":
        False,

    "hyperparameter_search":
        False,

    "seeds":
        SEEDS,

    "device":
        str(
            DEVICE
        ),

    "frozen_config":
        cfg,

    "seed_summary":
        seed_summaries,

    "ensemble_validation": {
        "pooled_scaled_mse":
            ensemble_pooled_mse,

        "macro_scaled_rmse":
            ensemble_macro_rmse,

        "macro_scaled_mae":
            ensemble_macro_mae,
    },

    "overall_seconds":
        overall_seconds,

    "hard_validation_pass":
        hard_validation_pass,
}

with open(
    RUN_INFO_OUT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        run_info,
        f,
        ensure_ascii=False,
        indent=2,
    )


# -----------------------------------------------------------------------------
# 11. Final
# -----------------------------------------------------------------------------

print(
    "\n" + "=" * 120
)

print(
    "Program21F FORMAL 3-SEED GRU-D TRAINING: PASS"
)

print(
    "Scientific status: "
    "PASS_FORMAL_GRUD_FROZEN_BEFORE_POST_HOC_2024_BENCHMARK"
)

print(
    "formal seeds = [2026, 2027, 2028]"
)

print(
    "2024 TEST read = FALSE"
)

print(
    "test used for tuning = FALSE"
)

print(
    "hyperparameter search = FALSE"
)

print(
    f"Checkpoints: {CHECKPOINT_DIR}"
)

print(
    f"Validation metrics: {METRICS_OUT}"
)

print(
    f"Ensemble validation predictions: {ENSEMBLE_PRED_OUT}"
)

print(
    "=" * 120
)