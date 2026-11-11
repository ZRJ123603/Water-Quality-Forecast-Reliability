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
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# Program23C
# Train frozen Causal Information-State GRU-D (CIS-GRU-D), 3 seeds.
#
# Scientific role
# -----------------------------------------------------------------------------
# POST-HOC METHOD DEVELOPMENT using 2022 TRAIN + 2023 VALIDATION only.
#
# Hard boundaries:
#   - 2024 TEST is NOT read.
#   - No hyperparameter search.
#   - No architecture search.
#   - Exactly one configuration frozen by Program23A.
#   - Same Program21F X/M/Delta/X_last0/Y/Y_mask tensors.
#   - Same 600k TRAIN / 120k VALIDATION sample order.
#   - Same seeds, hidden size, dropout, batch, lr, weight decay,
#     max epochs and patience as Program21F.
#
# Frozen CIS-GRU-D architecture:
#   canonical GRU-D X/M/Delta/X_last0 path
#   + S: 9 indicators x 9 monitoring states + 6 global/time = 87
#
#   Per step:
#       indicator states (9x9)
#           -> shared Linear(9,4)+GELU
#           -> flatten 36
#       concat 6 global/time -> 42
#           -> Linear(42,16)+GELU+Dropout(0.1)
#           -> context 16
#
#       canonical GRU-D produces x_hat from X/M/Delta/X_last.
#       recurrent input = [x_hat(9), M(9), context(16)] = 34
#
#   gamma_x and gamma_h remain driven ONLY by Delta.
#
# Frozen 2023 promotion gate:
#   BOTH required:
#     1) >= 0.5% relative macro scaled RMSE improvement vs Program21F GRU-D
#     2) >= 9/15 task wins vs Program21F GRU-D
#
# If gate FAILS:
#   - stop CIS-GRU-D new-model line;
#   - do NOT run CIS-GRU-D on 2024;
#   - retain frozen Program21 GRU-D as primary predictor.
#
# If gate PASSES:
#   - freeze this 3-seed ensemble;
#   - only then permit one-shot post-hoc 2024 evaluation.
#
# Crash safety:
#   - best checkpoint may be written during training;
#   - a seed is considered COMPLETE only if checkpoint + training log +
#     seed_complete.json all exist and agree.
#   - incomplete seed is retrained from scratch on rerun.
# =============================================================================


PROGRAM_NAME = "23C_train_cis_grud_3seeds.py"
PROGRAM_VERSION = "program23C_v1.0_2026-08-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

# Program23 frozen assets
P23_ROOT = _ems_work_root() / 'data/interim/program23/state_aware_grud'
PROTOCOL = _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
P23A_RUN = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23A_run_info.json'
P23B_MANIFEST = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
P23B_RUN = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_run_info.json'

P23_TENSOR_ROOT = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors'
TRAIN_S = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/train/S.npy'
VAL_S = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation/S.npy'

# Program21 frozen GRU-D tensors and reference metrics
P21_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal'
P21_FROZEN = _ems_work_root() / 'data/interim/program21/grud_formal/grud_frozen_config.json'
P21_MANIFEST = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'
P21_TENSOR_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors'
TRAIN_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/train'
VAL_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation'

P21_OUT = _ems_work_root() / 'data/outputs/program21/grud_formal'
P21_METRICS = _ems_work_root() / 'data/outputs/program21/grud_formal/program21F_grud_formal_validation_metrics.xlsx'
P21_RUN = _ems_work_root() / 'data/outputs/program21/grud_formal/program21F_run_info.json'

# Program23C outputs
OUT_ROOT = _ems_work_root() / 'data/outputs/program23/state_aware_grud'
CHECKPOINT_DIR = _ems_work_root() / 'data/outputs/program23/state_aware_grud/checkpoints'
PRED_DIR = _ems_work_root() / 'data/outputs/program23/state_aware_grud/validation_predictions'
LOG_DIR = _ems_work_root() / 'data/outputs/program23/state_aware_grud/logs'
SEED_STATUS_DIR = _ems_work_root() / 'data/outputs/program23/state_aware_grud/seed_status'

METRICS_OUT = _ems_work_root() / 'data/outputs/program23/state_aware_grud/program23C_cis_grud_validation_metrics.xlsx'
VALIDATION_OUT = _ems_work_root() / 'data/outputs/program23/state_aware_grud/program23C_validation.xlsx'
RUN_INFO_OUT = _ems_work_root() / 'data/outputs/program23/state_aware_grud/program23C_run_info.json'
ENSEMBLE_PRED_OUT = _ems_work_root() / 'data/outputs/program23/state_aware_grud/cis_grud_validation_predictions_ensemble.parquet'

TASKS = [
    "dissolved_oxygen__4h",
    "dissolved_oxygen__12h",
    "dissolved_oxygen__24h",
    "ammonia_nitrogen__4h",
    "ammonia_nitrogen__12h",
    "ammonia_nitrogen__24h",
    "total_phosphorus__4h",
    "total_phosphorus__12h",
    "total_phosphorus__24h",
    "permanganate_index__4h",
    "permanganate_index__12h",
    "permanganate_index__24h",
    "total_nitrogen__4h",
    "total_nitrogen__12h",
    "total_nitrogen__24h",
]

EXPECTED_TRAIN_N = 600_000
EXPECTED_VAL_N = 120_000
EXPECTED_STEPS = 12
EXPECTED_INPUT_SIZE = 9
EXPECTED_STATE_FEATURES = 87
EXPECTED_STATE_PER_INDICATOR = 9
EXPECTED_INDICATORS = 9
EXPECTED_GLOBAL_STATE = 6

DEVICE = torch.device("cpu")
NUM_WORKERS = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Program23C frozen CIS-GRU-D 3-seed training."
    )
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Intentional exact rerun of all 3 frozen seeds.",
    )
    return p.parse_args()


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def require_paths(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Program23C missing required frozen assets:\n"
            + "\n".join(missing)
        )


def safe_unlink(path: Path) -> None:
    if path.exists():
        path.unlink()


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


class CISGRUDDataset(Dataset):
    def __init__(self, grud_root: Path, state_path: Path):
        self.X = np.load(grud_root / "X.npy", mmap_mode="r")
        self.M = np.load(grud_root / "M.npy", mmap_mode="r")
        self.Delta = np.load(grud_root / "Delta.npy", mmap_mode="r")
        self.X_last0 = np.load(grud_root / "X_last0.npy", mmap_mode="r")
        self.Y = np.load(grud_root / "Y.npy", mmap_mode="r")
        self.Y_mask = np.load(grud_root / "Y_mask.npy", mmap_mode="r")
        self.S = np.load(state_path, mmap_mode="r")

        n = self.X.shape[0]
        row_counts = {
            "M": self.M.shape[0],
            "Delta": self.Delta.shape[0],
            "X_last0": self.X_last0.shape[0],
            "Y": self.Y.shape[0],
            "Y_mask": self.Y_mask.shape[0],
            "S": self.S.shape[0],
        }
        for name, count in row_counts.items():
            if count != n:
                raise RuntimeError(
                    f"{name} row count mismatch: {count} != {n}"
                )

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        # Copy slices to avoid read-only memmap warnings in torch.
        return (
            torch.from_numpy(np.array(self.X[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.M[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.Delta[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.S[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.Y[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.Y_mask[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.X_last0[idx], dtype=np.float32, copy=True)),
        )


class CISGRUD(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        dropout: float,
        per_indicator_state_dim: int,
        state_indicator_embed_dim: int,
        global_state_dim: int,
        state_context_dim: int,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.per_indicator_state_dim = per_indicator_state_dim
        self.state_indicator_embed_dim = state_indicator_embed_dim
        self.global_state_dim = global_state_dim
        self.state_context_dim = state_context_dim

        # Canonical Program21F GRU-D decay path.
        self.gamma_x_w = nn.Parameter(torch.zeros(input_size))
        self.gamma_x_b = nn.Parameter(torch.zeros(input_size))
        self.gamma_h = nn.Linear(input_size, hidden_size, bias=True)

        # Program23A-frozen monitoring-state branch.
        self.state_indicator_encoder = nn.Sequential(
            nn.Linear(per_indicator_state_dim, state_indicator_embed_dim),
            nn.GELU(),
        )

        context_in = (
            EXPECTED_INDICATORS * state_indicator_embed_dim
            + global_state_dim
        )
        self.state_context_encoder = nn.Sequential(
            nn.Linear(context_in, state_context_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Frozen recurrent input:
        #   x_hat(9) + M(9) + context(16) = 34
        self.gru_cell = nn.GRUCell(
            input_size * 2 + state_context_dim,
            hidden_size,
        )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, output_size)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.gamma_x_w)
        nn.init.zeros_(self.gamma_x_b)

        nn.init.xavier_uniform_(self.gamma_h.weight)
        nn.init.zeros_(self.gamma_h.bias)

        for module in [
            self.state_indicator_encoder[0],
            self.state_context_encoder[0],
        ]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

        for name, p in self.gru_cell.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        X,
        M,
        Delta,
        S,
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

        # TRAIN-standardized empirical mean = 0, identical to Program21F.
        x_mean = torch.zeros(
            1,
            self.input_size,
            dtype=X.dtype,
            device=X.device,
        )

        for t in range(X.shape[1]):
            x_t = X[:, t, :]
            m_t = M[:, t, :]
            d_t = Delta[:, t, :]
            s_t = S[:, t, :]

            # Canonical GRU-D value decay.
            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w * d_t + self.gamma_x_b
                )
            )

            # Canonical GRU-D hidden decay.
            gamma_h = torch.exp(
                -torch.relu(
                    self.gamma_h(d_t)
                )
            )

            h_decay = gamma_h * h

            x_decay = (
                gamma_x * x_last
                + (1.0 - gamma_x) * x_mean
            )

            x_hat = (
                m_t * x_t
                + (1.0 - m_t) * x_decay
            )

            # Frozen state layout:
            # first 81 = 9 indicators x 9 states
            # last 6 = global/time
            per_indicator_state = s_t[:, :81].reshape(
                batch_size,
                EXPECTED_INDICATORS,
                self.per_indicator_state_dim,
            )
            global_state = s_t[:, 81:]

            indicator_embed = self.state_indicator_encoder(
                per_indicator_state
            )
            indicator_flat = indicator_embed.reshape(
                batch_size,
                EXPECTED_INDICATORS * self.state_indicator_embed_dim,
            )

            state_context = self.state_context_encoder(
                torch.cat(
                    [indicator_flat, global_state],
                    dim=-1,
                )
            )

            gru_input = torch.cat(
                [x_hat, m_t, state_context],
                dim=-1,
            )

            h = self.gru_cell(
                gru_input,
                h_decay,
            )

            x_last = (
                m_t * x_t
                + (1.0 - m_t) * x_last
            )

        return self.head(
            self.dropout(h)
        )


def masked_mse(pred, target, mask):
    valid = (
        (mask > 0.5)
        & torch.isfinite(target)
    )

    if not torch.any(valid):
        return None, 0

    diff = pred[valid] - target[valid]
    loss = torch.mean(diff * diff)
    return loss, int(valid.sum().item())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    sq_sum = 0.0
    valid_n = 0
    pred_chunks = []

    for X, M, Delta, S, Y, Y_mask, X_last0 in loader:
        X = X.to(device)
        M = M.to(device)
        Delta = Delta.to(device)
        S = S.to(device)
        Y = Y.to(device)
        Y_mask = Y_mask.to(device)
        X_last0 = X_last0.to(device)

        pred = model(
            X,
            M,
            Delta,
            S,
            X_last0,
        )

        valid = (
            (Y_mask > 0.5)
            & torch.isfinite(Y)
        )

        if torch.any(valid):
            diff = pred[valid] - Y[valid]
            sq_sum += float(torch.sum(diff * diff).item())
            valid_n += int(valid.sum().item())

        pred_chunks.append(
            pred.cpu().numpy()
        )

    pooled_mse = (
        sq_sum / valid_n
        if valid_n > 0
        else float("nan")
    )

    return pooled_mse, np.concatenate(pred_chunks, axis=0)


def taskwise_metrics(
    y_true: np.ndarray,
    y_mask: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for j, task in enumerate(TASKS):
        valid = (
            (y_mask[:, j] == 1)
            & np.isfinite(y_true[:, j])
            & np.isfinite(y_pred[:, j])
        )

        n = int(valid.sum())
        if n == 0:
            rows.append(
                {
                    "task": task,
                    "n": 0,
                    "scaled_mae": np.nan,
                    "scaled_rmse": np.nan,
                    "scaled_r2": np.nan,
                }
            )
            continue

        yt = y_true[valid, j].astype(np.float64)
        yp = y_pred[valid, j].astype(np.float64)
        err = yp - yt

        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))

        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = (
            1.0 - ss_res / ss_tot
            if ss_tot > 0
            else np.nan
        )

        rows.append(
            {
                "task": task,
                "n": n,
                "scaled_mae": mae,
                "scaled_rmse": rmse,
                "scaled_r2": r2,
            }
        )

    return pd.DataFrame(rows)


def seed_complete_paths(seed: int):
    ckpt = CHECKPOINT_DIR / f"cis_grud_seed{seed}_best.pt"
    log = LOG_DIR / f"cis_grud_training_log_seed{seed}.csv"
    pred = PRED_DIR / f"cis_grud_validation_predictions_seed{seed}.npy"
    marker = SEED_STATUS_DIR / f"seed{seed}_complete.json"
    return ckpt, log, pred, marker


def valid_complete_seed(seed: int, protocol_version: str) -> bool:
    ckpt, log, pred, marker = seed_complete_paths(seed)
    if not all(p.exists() for p in [ckpt, log, pred, marker]):
        return False

    try:
        info = load_json(marker)
    except Exception:
        return False

    return (
        info.get("seed") == seed
        and info.get("complete") is True
        and info.get("program_version") == PROGRAM_VERSION
        and info.get("protocol_version") == protocol_version
        and info.get("2024_test_read") is False
    )


def cleanup_incomplete_seed(seed: int) -> None:
    for p in seed_complete_paths(seed):
        safe_unlink(p)


def build_model_from_protocol(protocol: dict[str, Any]) -> CISGRUD:
    arch = protocol["architecture"]
    train_cfg = protocol["training_config"]

    return CISGRUD(
        input_size=EXPECTED_INPUT_SIZE,
        hidden_size=int(train_cfg["hidden_size"]),
        output_size=15,
        dropout=float(train_cfg["dropout"]),
        per_indicator_state_dim=int(
            arch["state_indicator_encoder"]["input_dim"]
        ),
        state_indicator_embed_dim=int(
            arch["state_indicator_encoder"]["output_dim"]
        ),
        global_state_dim=EXPECTED_GLOBAL_STATE,
        state_context_dim=int(
            arch["state_context_encoder"]["output_dim"]
        ),
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    required = [
        PROTOCOL,
        P23A_RUN,
        P23B_MANIFEST,
        P23B_RUN,
        P21_FROZEN,
        P21_MANIFEST,
        P21_METRICS,
        P21_RUN,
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
        TRAIN_S,
        VAL_S,
    ]
    require_paths(required)

    protocol = load_json(PROTOCOL)
    p23a = load_json(P23A_RUN)
    p23b_manifest = load_json(P23B_MANIFEST)
    p23b_run = load_json(P23B_RUN)
    p21_run = load_json(P21_RUN)

    if not bool(protocol.get("protocol_validation_pass")):
        raise RuntimeError("Program23A protocol did not pass.")
    if not bool(p23a.get("hard_validation_pass")):
        raise RuntimeError("Program23A run did not pass.")
    if not bool(p23b_manifest.get("hard_validation_pass")):
        raise RuntimeError("Program23B manifest did not pass.")
    if not bool(p23b_run.get("hard_validation_pass")):
        raise RuntimeError("Program23B run did not pass.")
    if protocol.get("2024_read_in_program23A") is not False:
        raise RuntimeError("Program23A reports unexpected 2024 read.")
    if p23b_manifest.get("2024_test_read") is not False:
        raise RuntimeError("Program23B reports unexpected 2024 read.")
    if p21_run.get("test_2024_read") is not False:
        raise RuntimeError("Program21F reports unexpected 2024 read.")

    training_cfg = protocol["training_config"]
    arch = protocol["architecture"]
    gate_cfg = protocol["predeclared_2023_promotion_gate"]

    seeds = [int(x) for x in training_cfg["seeds"]]
    if seeds != [2026, 2027, 2028]:
        raise RuntimeError(f"Frozen seed policy changed: {seeds}")

    if training_cfg.get("single_configuration_only") is not True:
        raise RuntimeError("Protocol does not freeze a single configuration.")
    if training_cfg.get("hyperparameter_search") is not False:
        raise RuntimeError("Hyperparameter search unexpectedly enabled.")
    if arch.get("state_directly_modulates_decay") is not False:
        raise RuntimeError("State must not directly modulate decay in v1.0.")
    if arch.get("state_directly_gates_x_hat") is not False:
        raise RuntimeError("State must not directly gate x_hat in v1.0.")

    HIDDEN_SIZE = int(training_cfg["hidden_size"])
    DROPOUT = float(training_cfg["dropout"])
    BATCH_SIZE = int(training_cfg["batch_size"])
    LR = float(training_cfg["learning_rate"])
    WEIGHT_DECAY = float(training_cfg["weight_decay"])
    MAX_EPOCHS = int(training_cfg["max_epochs"])
    PATIENCE = int(training_cfg["patience"])

    min_rel_improve = float(
        gate_cfg["minimum_relative_macro_scaled_rmse_improvement"]
    )
    min_task_wins = int(
        gate_cfg["minimum_task_wins_out_of_15"]
    )

    if abs(min_rel_improve - 0.005) > 1e-12:
        raise RuntimeError("Frozen promotion gate macro threshold changed.")
    if min_task_wins != 9:
        raise RuntimeError("Frozen promotion gate task-win threshold changed.")

    # Load Program21F reference metrics.
    p21_summary = pd.read_excel(
        P21_METRICS,
        sheet_name="ensemble_summary",
        engine="openpyxl",
    )
    p21_tasks = pd.read_excel(
        P21_METRICS,
        sheet_name="ensemble_task_metrics",
        engine="openpyxl",
    )

    reference_macro = float(
        p21_summary.iloc[0]["ensemble_macro_scaled_rmse"]
    )
    frozen_reference_macro = float(
        gate_cfg["reference_macro_scaled_rmse"]
    )

    if abs(reference_macro - frozen_reference_macro) > 1e-10:
        raise RuntimeError(
            "Program21F reference macro RMSE changed after Program23A freeze: "
            f"{reference_macro} != {frozen_reference_macro}"
        )

    if p21_tasks["task"].nunique() != 15:
        raise RuntimeError("Program21F reference does not contain 15 tasks.")

    # Output directories.
    for p in [
        OUT_ROOT,
        CHECKPOINT_DIR,
        PRED_DIR,
        LOG_DIR,
        SEED_STATUS_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for seed in seeds:
            cleanup_incomplete_seed(seed)
        for p in [
            METRICS_OUT,
            VALIDATION_OUT,
            RUN_INFO_OUT,
            ENSEMBLE_PRED_OUT,
        ]:
            safe_unlink(p)

    print("=" * 120)
    print("Program23C - FROZEN CIS-GRU-D 3-SEED TRAINING")
    print("=" * 120)
    print("scientific_role = POST_HOC_METHOD_DEVELOPMENT")
    print("2022 TRAIN / 2023 VALIDATION")
    print("2024 TEST read = FALSE")
    print("hyperparameter search = FALSE")
    print("architecture search = FALSE")
    print(f"device = {device}")
    print(f"seeds = {seeds}")
    print(f"hidden_size = {HIDDEN_SIZE}")
    print(f"dropout = {DROPOUT}")
    print(f"batch_size = {BATCH_SIZE}")
    print(f"lr = {LR}")
    print(f"weight_decay = {WEIGHT_DECAY}")
    print(f"max_epochs = {MAX_EPOCHS}")
    print(f"patience = {PATIENCE}")
    print("state encoder = shared 9->4")
    print("state context = 42->16")
    print("recurrent input = x_hat9 + M9 + context16 = 34")
    print()
    print("Frozen promotion gate:")
    print(f"  relative macro RMSE improvement >= {100*min_rel_improve:.2f}%")
    print(f"  task wins >= {min_task_wins}/15")
    print("  BOTH required before any 2024 CIS-GRU-D inference.")
    print()

    # Dataset.
    train_ds = CISGRUDDataset(TRAIN_ROOT, TRAIN_S)
    val_ds = CISGRUDDataset(VAL_ROOT, VAL_S)

    if train_ds.X.shape != (EXPECTED_TRAIN_N, 12, 9):
        raise RuntimeError(f"Unexpected TRAIN X shape: {train_ds.X.shape}")
    if val_ds.X.shape != (EXPECTED_VAL_N, 12, 9):
        raise RuntimeError(f"Unexpected VALIDATION X shape: {val_ds.X.shape}")
    if train_ds.S.shape != (EXPECTED_TRAIN_N, 12, 87):
        raise RuntimeError(f"Unexpected TRAIN S shape: {train_ds.S.shape}")
    if val_ds.S.shape != (EXPECTED_VAL_N, 12, 87):
        raise RuntimeError(f"Unexpected VALIDATION S shape: {val_ds.S.shape}")

    print("[1] Dataset shapes")
    print("TRAIN X =", train_ds.X.shape)
    print("TRAIN S =", train_ds.S.shape)
    print("TRAIN Y =", train_ds.Y.shape)
    print("VALIDATION X =", val_ds.X.shape)
    print("VALIDATION S =", val_ds.S.shape)
    print("VALIDATION Y =", val_ds.Y.shape)

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    seed_summaries = []
    seed_metrics_frames = []
    all_seed_preds = []

    overall_start = time.perf_counter()
    protocol_version = str(protocol["version"])

    for seed_idx, seed in enumerate(seeds, start=1):
        print("\n" + "-" * 120)
        print(f"[2.{seed_idx}] CIS-GRU-D seed {seed}")
        print("-" * 120)

        ckpt_path, log_path, pred_path, marker_path = seed_complete_paths(seed)

        if valid_complete_seed(seed, protocol_version) and not args.overwrite:
            print(f"seed={seed}: complete artifacts found -> REUSE")

            marker = load_json(marker_path)
            checkpoint = torch.load(
                ckpt_path,
                map_location=device,
                weights_only=False,
            )

            model = build_model_from_protocol(protocol).to(device)
            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True,
            )
            model.eval()

            val_check, val_pred = evaluate(
                model,
                val_loader,
                device,
            )

            metrics_df = taskwise_metrics(
                np.asarray(val_ds.Y),
                np.asarray(val_ds.Y_mask),
                val_pred,
            )
            metrics_df["seed"] = seed

            seed_metrics_frames.append(metrics_df)
            all_seed_preds.append(val_pred.astype(np.float32))

            seed_summaries.append(
                {
                    "seed": seed,
                    "best_epoch": int(marker["best_epoch"]),
                    "best_validation_pooled_scaled_mse": float(val_check),
                    "macro_scaled_rmse": float(metrics_df["scaled_rmse"].mean()),
                    "macro_scaled_mae": float(metrics_df["scaled_mae"].mean()),
                    "completed_epochs": int(marker["completed_epochs"]),
                    "training_seconds": float(marker["training_seconds"]),
                    "seconds_per_completed_epoch": float(
                        marker["training_seconds"]
                        / max(1, marker["completed_epochs"])
                    ),
                    "trainable_parameters": int(
                        marker["trainable_parameters"]
                    ),
                    "reused_existing_complete_seed": True,
                }
            )
            continue

        # Any partial seed is discarded and retrained from scratch.
        cleanup_incomplete_seed(seed)

        set_seed(seed)

        generator = torch.Generator()
        generator.manual_seed(seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            generator=generator,
            drop_last=False,
            pin_memory=(device.type == "cuda"),
        )

        model = build_model_from_protocol(protocol).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
        )

        param_count = int(
            sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )
        )

        best_val = float("inf")
        best_epoch = -1
        epochs_without_improvement = 0
        training_rows = []
        seed_start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            epoch_start = time.perf_counter()

            model.train()
            train_sq_sum = 0.0
            train_valid_n = 0

            for X, M, Delta, S, Y, Y_mask, X_last0 in train_loader:
                X = X.to(device, non_blocking=True)
                M = M.to(device, non_blocking=True)
                Delta = Delta.to(device, non_blocking=True)
                S = S.to(device, non_blocking=True)
                Y = Y.to(device, non_blocking=True)
                Y_mask = Y_mask.to(device, non_blocking=True)
                X_last0 = X_last0.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                pred = model(
                    X,
                    M,
                    Delta,
                    S,
                    X_last0,
                )

                loss, n_valid = masked_mse(
                    pred,
                    Y,
                    Y_mask,
                )

                if loss is None:
                    continue

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite TRAIN loss seed={seed}, epoch={epoch}"
                    )

                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                if not torch.isfinite(torch.as_tensor(grad_norm)):
                    raise RuntimeError(
                        f"Non-finite gradient norm seed={seed}, epoch={epoch}"
                    )

                optimizer.step()

                train_sq_sum += float(loss.item()) * n_valid
                train_valid_n += n_valid

            if train_valid_n <= 0:
                raise RuntimeError("No valid TRAIN labels.")

            train_mse = train_sq_sum / train_valid_n

            val_mse, _ = evaluate(
                model,
                val_loader,
                device,
            )

            if not np.isfinite(val_mse):
                raise RuntimeError(
                    f"Non-finite VALIDATION loss seed={seed}, epoch={epoch}"
                )

            improved = val_mse < best_val - 1e-8

            if improved:
                best_val = val_mse
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "program": PROGRAM_NAME,
                        "program_version": PROGRAM_VERSION,
                        "model": "CIS-GRU-D",
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_validation_pooled_scaled_mse": best_val,
                        "model_state_dict": model.state_dict(),
                        "protocol": protocol,
                        "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
                        "2024_test_read": False,
                        "test_used_for_tuning": False,
                        "hyperparameter_search": False,
                        "architecture_search": False,
                        "trainable_parameters": param_count,
                    },
                    ckpt_path,
                )
            else:
                epochs_without_improvement += 1

            epoch_seconds = time.perf_counter() - epoch_start

            training_rows.append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "train_pooled_scaled_mse": train_mse,
                    "validation_pooled_scaled_mse": val_mse,
                    "best_validation_pooled_scaled_mse": best_val,
                    "improved": improved,
                    "epoch_seconds": epoch_seconds,
                }
            )

            # Crash-safe log: rewrite after every completed epoch.
            pd.DataFrame(training_rows).to_csv(
                log_path,
                index=False,
                encoding="utf-8-sig",
            )

            print(
                f"seed={seed}  "
                f"epoch={epoch:02d}  "
                f"train_mse={train_mse:.6f}  "
                f"val_mse={val_mse:.6f}  "
                f"best={best_val:.6f}  "
                f"time={epoch_seconds:.1f}s  "
                f"{'*' if improved else ''}"
            )

            if epochs_without_improvement >= PATIENCE:
                print(f"seed={seed}: early stopping triggered.")
                break

        seed_seconds = time.perf_counter() - seed_start

        checkpoint = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        model.eval()

        val_check, val_pred = evaluate(
            model,
            val_loader,
            device,
        )

        np.save(
            pred_path,
            val_pred.astype(np.float32),
        )

        metrics_df = taskwise_metrics(
            np.asarray(val_ds.Y),
            np.asarray(val_ds.Y_mask),
            val_pred,
        )
        metrics_df["seed"] = seed

        macro_rmse = float(metrics_df["scaled_rmse"].mean())
        macro_mae = float(metrics_df["scaled_mae"].mean())

        marker = {
            "program": PROGRAM_NAME,
            "program_version": PROGRAM_VERSION,
            "protocol_version": protocol_version,
            "model": "CIS-GRU-D",
            "seed": seed,
            "complete": True,
            "completed_at": now_text(),
            "best_epoch": int(best_epoch),
            "best_validation_pooled_scaled_mse": float(val_check),
            "macro_scaled_rmse": macro_rmse,
            "macro_scaled_mae": macro_mae,
            "completed_epochs": len(training_rows),
            "training_seconds": float(seed_seconds),
            "trainable_parameters": param_count,
            "2024_test_read": False,
            "test_used_for_tuning": False,
            "hyperparameter_search": False,
        }
        write_json(marker_path, marker)

        seed_metrics_frames.append(metrics_df)
        all_seed_preds.append(val_pred.astype(np.float32))

        seed_summaries.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_validation_pooled_scaled_mse": float(val_check),
                "macro_scaled_rmse": macro_rmse,
                "macro_scaled_mae": macro_mae,
                "completed_epochs": len(training_rows),
                "training_seconds": seed_seconds,
                "seconds_per_completed_epoch": (
                    seed_seconds / max(1, len(training_rows))
                ),
                "trainable_parameters": param_count,
                "reused_existing_complete_seed": False,
            }
        )

        print(
            f"seed={seed} DONE  "
            f"best_epoch={best_epoch}  "
            f"val_mse={val_check:.6f}  "
            f"macro_rmse={macro_rmse:.6f}  "
            f"training_time={seed_seconds:.1f}s"
        )

    # -------------------------------------------------------------------------
    # 3-seed ensemble on frozen 2023 validation
    # -------------------------------------------------------------------------
    print("\n[3] Building frozen 3-seed CIS-GRU-D ensemble")

    ensemble_pred = np.mean(
        np.stack(all_seed_preds, axis=0),
        axis=0,
    ).astype(np.float32)

    y_val = np.asarray(val_ds.Y)
    ym_val = np.asarray(val_ds.Y_mask)

    ensemble_metrics = taskwise_metrics(
        y_val,
        ym_val,
        ensemble_pred,
    )
    ensemble_metrics["seed"] = "ensemble"

    valid = (
        (ym_val == 1)
        & np.isfinite(y_val)
    )
    ensemble_diff = ensemble_pred[valid] - y_val[valid]

    ensemble_pooled_mse = float(
        np.mean(ensemble_diff ** 2)
    )
    ensemble_macro_rmse = float(
        ensemble_metrics["scaled_rmse"].mean()
    )
    ensemble_macro_mae = float(
        ensemble_metrics["scaled_mae"].mean()
    )

    print("ensemble_pooled_scaled_mse =", ensemble_pooled_mse)
    print("ensemble_macro_scaled_rmse =", ensemble_macro_rmse)
    print("ensemble_macro_scaled_mae =", ensemble_macro_mae)

    # -------------------------------------------------------------------------
    # Frozen promotion gate vs Program21F GRU-D
    # -------------------------------------------------------------------------
    ref_task = (
        p21_tasks[["task", "scaled_rmse", "scaled_mae", "scaled_r2"]]
        .rename(
            columns={
                "scaled_rmse": "grud_scaled_rmse",
                "scaled_mae": "grud_scaled_mae",
                "scaled_r2": "grud_scaled_r2",
            }
        )
    )

    cis_task = (
        ensemble_metrics[
            ["task", "n", "scaled_rmse", "scaled_mae", "scaled_r2"]
        ]
        .rename(
            columns={
                "n": "cis_n",
                "scaled_rmse": "cis_scaled_rmse",
                "scaled_mae": "cis_scaled_mae",
                "scaled_r2": "cis_scaled_r2",
            }
        )
    )

    comparison = cis_task.merge(
        ref_task,
        on="task",
        how="inner",
        validate="one_to_one",
    )

    comparison["cis_minus_grud_rmse"] = (
        comparison["cis_scaled_rmse"]
        - comparison["grud_scaled_rmse"]
    )
    comparison["cis_relative_rmse_change"] = (
        comparison["cis_scaled_rmse"]
        / comparison["grud_scaled_rmse"]
        - 1.0
    )
    comparison["cis_task_win"] = (
        comparison["cis_scaled_rmse"]
        < comparison["grud_scaled_rmse"]
    )

    task_wins = int(comparison["cis_task_win"].sum())
    relative_macro_improvement = (
        (reference_macro - ensemble_macro_rmse)
        / reference_macro
    )

    macro_gate_pass = (
        relative_macro_improvement >= min_rel_improve
    )
    task_gate_pass = (
        task_wins >= min_task_wins
    )
    promotion_gate_pass = (
        macro_gate_pass and task_gate_pass
    )

    print("\n[4] PREDECLARED 2023 PROMOTION GATE")
    print(f"Program21F GRU-D macro RMSE = {reference_macro:.9f}")
    print(f"CIS-GRU-D macro RMSE        = {ensemble_macro_rmse:.9f}")
    print(
        "relative macro improvement  = "
        f"{100*relative_macro_improvement:.3f}% "
        f"(required >= {100*min_rel_improve:.2f}%)"
    )
    print(
        f"task wins = {task_wins}/15 "
        f"(required >= {min_task_wins}/15)"
    )
    print(f"macro gate = {'PASS' if macro_gate_pass else 'FAIL'}")
    print(f"task gate  = {'PASS' if task_gate_pass else 'FAIL'}")
    print(
        "PROMOTION GATE = "
        f"{'PASS' if promotion_gate_pass else 'FAIL'}"
    )

    # -------------------------------------------------------------------------
    # Save aligned ensemble predictions
    # -------------------------------------------------------------------------
    metadata = pd.read_parquet(
        VAL_ROOT / "metadata.parquet"
    )

    if len(metadata) != len(ensemble_pred):
        raise RuntimeError("Validation metadata row count mismatch.")

    pred_df = metadata[
        ["sample_id", "station_id", "decision_time"]
    ].copy()

    for j, task in enumerate(TASKS):
        pred_df[
            f"pred__cis_grud_ensemble__{task}"
        ] = ensemble_pred[:, j]
        pred_df[
            f"label_scaled__{task}"
        ] = y_val[:, j]
        pred_df[
            f"label_mask__{task}"
        ] = ym_val[:, j].astype(np.uint8)

    pred_df.to_parquet(
        ENSEMBLE_PRED_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Save metrics
    # -------------------------------------------------------------------------
    seed_summary_df = pd.DataFrame(seed_summaries)
    all_seed_metrics_df = pd.concat(
        seed_metrics_frames,
        ignore_index=True,
    )

    ensemble_summary_df = pd.DataFrame(
        [
            {
                "model": "CIS-GRU-D",
                "seeds": ",".join(str(x) for x in seeds),
                "ensemble_pooled_scaled_mse": ensemble_pooled_mse,
                "ensemble_macro_scaled_rmse": ensemble_macro_rmse,
                "ensemble_macro_scaled_mae": ensemble_macro_mae,
                "reference_model": "Program21F GRU-D",
                "reference_macro_scaled_rmse": reference_macro,
                "relative_macro_rmse_improvement": (
                    relative_macro_improvement
                ),
                "task_wins_vs_grud": task_wins,
                "promotion_macro_gate_pass": macro_gate_pass,
                "promotion_task_gate_pass": task_gate_pass,
                "promotion_gate_pass": promotion_gate_pass,
                "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
                "2024_test_read": False,
                "test_used_for_tuning": False,
                "hyperparameter_search": False,
            }
        ]
    )

    promotion_df = pd.DataFrame(
        [
            {
                "criterion": "relative_macro_scaled_rmse_improvement",
                "observed": relative_macro_improvement,
                "required": min_rel_improve,
                "status": "PASS" if macro_gate_pass else "FAIL",
            },
            {
                "criterion": "task_wins_out_of_15",
                "observed": task_wins,
                "required": min_task_wins,
                "status": "PASS" if task_gate_pass else "FAIL",
            },
            {
                "criterion": "both_required",
                "observed": promotion_gate_pass,
                "required": True,
                "status": "PASS" if promotion_gate_pass else "FAIL",
            },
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
        comparison.to_excel(
            writer,
            sheet_name="vs_program21F_grud",
            index=False,
        )
        promotion_df.to_excel(
            writer,
            sheet_name="promotion_gate",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Hard validation
    # -------------------------------------------------------------------------
    print("\n[5] HARD VALIDATION")

    checks = {
        "formal_seed_count_3": len(seeds) == 3,
        "formal_seeds_exact": seeds == [2026, 2027, 2028],
        "all_seed_complete_markers_exist": all(
            valid_complete_seed(seed, protocol_version)
            for seed in seeds
        ),
        "all_checkpoints_exist": all(
            seed_complete_paths(seed)[0].exists()
            for seed in seeds
        ),
        "all_training_logs_exist": all(
            seed_complete_paths(seed)[1].exists()
            for seed in seeds
        ),
        "all_seed_predictions_exist": all(
            seed_complete_paths(seed)[2].exists()
            for seed in seeds
        ),
        "ensemble_prediction_exists": ENSEMBLE_PRED_OUT.exists(),
        "metrics_workbook_exists": METRICS_OUT.exists(),
        "seed_losses_finite": bool(
            np.isfinite(
                seed_summary_df[
                    "best_validation_pooled_scaled_mse"
                ].to_numpy()
            ).all()
        ),
        "ensemble_pooled_mse_finite": bool(
            np.isfinite(ensemble_pooled_mse)
        ),
        "ensemble_macro_rmse_finite": bool(
            np.isfinite(ensemble_macro_rmse)
        ),
        "prediction_rows_120k": len(pred_df) == EXPECTED_VAL_N,
        "prediction_tasks_15": ensemble_pred.shape == (EXPECTED_VAL_N, 15),
        "comparison_tasks_15": len(comparison) == 15,
        "2024_test_read_false": True,
        "test_used_for_tuning_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "single_frozen_configuration": True,
    }

    for k, v in checks.items():
        print(f"{k:<50}{'PASS' if v else 'FAIL'}")

    hard_validation_pass = all(checks.values())

    validation_df = pd.DataFrame(
        [
            {
                "check": k,
                "status": "PASS" if v else "FAIL",
            }
            for k, v in checks.items()
        ]
    )

    with pd.ExcelWriter(
        VALIDATION_OUT,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame(
            [
                {
                    "program": PROGRAM_NAME,
                    "version": PROGRAM_VERSION,
                    "stage": "train_validation",
                    "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
                    "2024_test_read": False,
                    "test_used_for_tuning": False,
                    "hyperparameter_search": False,
                    "architecture_search": False,
                    "promotion_gate_pass": promotion_gate_pass,
                    "hard_validation_pass": hard_validation_pass,
                }
            ]
        ).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )
        validation_df.to_excel(
            writer,
            sheet_name="checks",
            index=False,
        )
        promotion_df.to_excel(
            writer,
            sheet_name="promotion_gate",
            index=False,
        )

    if not hard_validation_pass:
        raise RuntimeError("Program23C HARD VALIDATION failed.")

    overall_seconds = time.perf_counter() - overall_start

    scientific_status = (
        "PASS_2023_PROMOTION_GATE"
        if promotion_gate_pass
        else "FAIL_2023_PROMOTION_GATE_STOP_NEW_MODEL_LINE"
    )

    run_info = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "role": "frozen CIS-GRU-D 3-seed training",
        "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
        "scientific_status": scientific_status,
        "2024_test_read": False,
        "test_used_for_tuning": False,
        "hyperparameter_search": False,
        "architecture_search": False,
        "seeds": seeds,
        "device": str(device),
        "frozen_protocol": protocol,
        "seed_summary": seed_summaries,
        "ensemble_validation": {
            "pooled_scaled_mse": ensemble_pooled_mse,
            "macro_scaled_rmse": ensemble_macro_rmse,
            "macro_scaled_mae": ensemble_macro_mae,
        },
        "program21F_reference": {
            "macro_scaled_rmse": reference_macro,
        },
        "promotion_gate": {
            "minimum_relative_macro_rmse_improvement": min_rel_improve,
            "minimum_task_wins_out_of_15": min_task_wins,
            "observed_relative_macro_rmse_improvement": (
                relative_macro_improvement
            ),
            "observed_task_wins": task_wins,
            "macro_gate_pass": macro_gate_pass,
            "task_gate_pass": task_gate_pass,
            "promotion_gate_pass": promotion_gate_pass,
        },
        "next_scientific_action": (
            "Permit one-shot post-hoc 2024 CIS-GRU-D evaluation with no model "
            "changes."
            if promotion_gate_pass
            else
            "STOP CIS-GRU-D new-model line. Do not run CIS-GRU-D on 2024. "
            "Retain Program21F GRU-D as main forecasting model."
        ),
        "outputs": {
            "checkpoints": str(CHECKPOINT_DIR),
            "metrics": str(METRICS_OUT),
            "validation": str(VALIDATION_OUT),
            "ensemble_predictions": str(ENSEMBLE_PRED_OUT),
        },
        "overall_seconds": overall_seconds,
        "hard_validation_pass": hard_validation_pass,
    }

    write_json(
        RUN_INFO_OUT,
        run_info,
    )

    print("\n" + "=" * 120)
    print("Program23C - CIS-GRU-D TRAINING COMPLETE")
    print("=" * 120)
    print(f"hard_validation_pass = {hard_validation_pass}")
    print(f"2024 TEST read = FALSE")
    print(f"Program21F GRU-D macro RMSE = {reference_macro:.9f}")
    print(f"CIS-GRU-D macro RMSE        = {ensemble_macro_rmse:.9f}")
    print(
        f"relative macro improvement = "
        f"{100*relative_macro_improvement:.3f}%"
    )
    print(f"task wins = {task_wins}/15")
    print(
        f"2023 PROMOTION GATE = "
        f"{'PASS' if promotion_gate_pass else 'FAIL'}"
    )
    print(f"Scientific status: {scientific_status}")
    print(f"Metrics    : {METRICS_OUT}")
    print(f"Validation : {VALIDATION_OUT}")
    print(f"Run info   : {RUN_INFO_OUT}")
    print(f"Predictions: {ENSEMBLE_PRED_OUT}")
    print()

    if promotion_gate_pass:
        print(
            "NEXT: Freeze CIS-GRU-D ensemble and prepare one-shot POST-HOC "
            "2024 evaluation. Do NOT alter architecture/hyperparameters."
        )
    else:
        print(
            "STOP: CIS-GRU-D did not satisfy the PREDECLARED 2023 gate. "
            "Do NOT run this model on 2024 and do NOT redesign it using 2024."
        )

    print("=" * 120)


if __name__ == "__main__":
    main()