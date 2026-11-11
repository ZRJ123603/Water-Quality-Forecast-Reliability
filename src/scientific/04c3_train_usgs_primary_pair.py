from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ==================================================================================================
# EMS-V2 Stage4C-3
# Frozen primary-pair nominal training on USGS TRAIN + VALIDATION only.
#
# MODELS:
#   - GRU-D
#   - CIS-GRU-D
#
# SPLITS READ:
#   - TRAIN      = 2022Q1/Q2/Q3
#   - VALIDATION = 2022Q4
#
# FORBIDDEN IN THIS PROGRAM:
#   - opening any FINAL_EXTERNAL_EVALUATION tensor
#   - final-evaluation prediction
#   - final-evaluation metric
#   - hyperparameter search
#   - architecture search
#   - site filtering
#
# Architecture/training semantics inherit:
#   Program21F GRU-D
#   Program23C CIS-GRU-D
#
# External adaptation frozen before training:
#   input variables = 5
#   outputs = DO 4/12/24 h = 3
#   CIS state = 5 indicators x 9 states + 6 globals = 51
# ==================================================================================================


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

PROTOCOL_V1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1.json'
)
PROTOCOL_V1_1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1_1.json'
)
FEATURE_JSON = _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
SCALER_JSON = _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'

TENSOR_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1'
TRAIN_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/train'
VAL_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/validation'

# IMPORTANT: intentionally no path constant for final_external_evaluation.

AUTHORITATIVE_GRUD = _ems_code_root() / 'data/python/21F_train_grud_formal_3seeds.py'
AUTHORITATIVE_CIS = _ems_code_root() / 'data/python/23C_train_cis_grud_3seeds.py'

MODEL_ROOT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1'
CHECKPOINT_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1/checkpoints'
STATUS_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1/seed_status'

LOG_DIR = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage4c_usgs_primary_pair_v1'
METRIC_DIR = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1'
PRED_DIR = _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_primary_pair_v1'
AUDIT_DIR = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_primary_pair_v1'

REGISTRY_JSON = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1/frozen_checkpoint_registry_v1.json'
RUN_INFO_JSON = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_primary_pair_v1/run_info_v1.json'
TRAINING_SUMMARY_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1/training_summary_v1.csv'
VALIDATION_METRICS_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1/validation_task_metrics_v1.csv'
VALIDATION_ENSEMBLE_METRICS_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1/validation_ensemble_task_metrics_v1.csv'
VALIDATION_SUMMARY_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1/validation_model_summary_v1.csv'
HARD_QA_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_primary_pair_v1/hard_validation_v1.csv'

MODELS = ["GRU-D", "CIS-GRU-D"]
SEEDS = [2026, 2027, 2028]
HORIZONS = [4, 12, 24]
TASKS = [f"dissolved_oxygen__{h}h" for h in HORIZONS]

EXPECTED_TRAIN_N = 1080
EXPECTED_VAL_N = 360
EXPECTED_STEPS = 12
EXPECTED_INPUT_SIZE = 5
EXPECTED_OUTPUT_SIZE = 3
EXPECTED_STATE_PER_INDICATOR = 9
EXPECTED_INDICATORS = 5
EXPECTED_GLOBAL_STATE = 6
EXPECTED_STATE_FEATURES = 51

HIDDEN_SIZE = 64
DROPOUT = 0.1
BATCH_SIZE = 256
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 20
PATIENCE = 4
GRAD_CLIP_MAX_NORM = 5.0
IMPROVEMENT_EPS = 1e-8
NUM_WORKERS = 0

# Keep formal run on CPU to match the historical Program21/23 implementation path.
DEVICE = torch.device("cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EMS-V2 Stage4C-3 frozen USGS GRU-D vs CIS-GRU-D training."
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Intentionally rebuild Stage4C-3 model/log/validation artifacts only.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run architecture/loss helper tests without opening project tensors.",
    )
    return p.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def prepare_outputs(overwrite: bool) -> None:
    owned = [
        MODEL_ROOT,
        LOG_DIR,
        METRIC_DIR,
        PRED_DIR,
        AUDIT_DIR,
    ]

    existing = [p for p in owned if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage4C-3 output(s) already exist. Refusing to overwrite.\n"
            "Use --overwrite only for an intentional exact rebuild.\n"
            + "\n".join(str(p) for p in existing)
        )

    if overwrite:
        for p in owned:
            safe_remove(p)

    for p in [
        MODEL_ROOT,
        CHECKPOINT_DIR,
        STATUS_DIR,
        LOG_DIR,
        METRIC_DIR,
        PRED_DIR,
        AUDIT_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def validate_frozen_contract() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    required = [
        PROTOCOL_V1,
        PROTOCOL_V1_1,
        FEATURE_JSON,
        SCALER_JSON,
        AUTHORITATIVE_GRUD,
        AUTHORITATIVE_CIS,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen upstream asset(s):\n" + "\n".join(missing))

    p1 = load_json(PROTOCOL_V1)
    p11 = load_json(PROTOCOL_V1_1)
    feat = load_json(FEATURE_JSON)

    if p1.get("status") != "FROZEN_BEFORE_STAGE4C2_TENSOR_BUILD_AND_MODEL_FITTING":
        raise RuntimeError("Unexpected Stage4C-2 v1 status.")
    if p11.get("status") != "FROZEN_IMPLEMENTATION_CLARIFICATION_BEFORE_TENSOR_BUILD_AND_MODEL_FITTING":
        raise RuntimeError("Unexpected Stage4C-2 v1.1 status.")
    if not bool(p11.get("hard_validation_pass")):
        raise RuntimeError("Stage4C-2 v1.1 hard_validation_pass != True.")

    if sha256_file(PROTOCOL_V1).lower() != str(p11["parent_protocol_sha256"]).lower():
        raise RuntimeError("Stage4C-2 v1 hash changed after v1.1 clarification.")

    primary = p1["models"]
    grud = primary["GRU-D"]
    cis = primary["CIS-GRU-D"]

    frozen_assertions = {
        "GRUD_input_size": (int(grud["input_size"]), EXPECTED_INPUT_SIZE),
        "GRUD_output_size": (int(grud["output_size"]), EXPECTED_OUTPUT_SIZE),
        "GRUD_hidden": (int(grud["hidden_size"]), HIDDEN_SIZE),
        "GRUD_dropout": (float(grud["dropout"]), DROPOUT),
        "GRUD_batch": (int(grud["batch_size"]), BATCH_SIZE),
        "GRUD_lr": (float(grud["learning_rate"]), LEARNING_RATE),
        "GRUD_wd": (float(grud["weight_decay"]), WEIGHT_DECAY),
        "GRUD_epochs": (int(grud["max_epochs"]), MAX_EPOCHS),
        "GRUD_patience": (int(grud["patience"]), PATIENCE),
        "GRUD_seeds": ([int(x) for x in grud["seeds"]], SEEDS),

        "CIS_input_size": (int(cis["base_input_size"]), EXPECTED_INPUT_SIZE),
        "CIS_output_size": (int(cis["output_size"]), EXPECTED_OUTPUT_SIZE),
        "CIS_hidden": (int(cis["hidden_size"]), HIDDEN_SIZE),
        "CIS_dropout": (float(cis["dropout"]), DROPOUT),
        "CIS_batch": (int(cis["batch_size"]), BATCH_SIZE),
        "CIS_lr": (float(cis["learning_rate"]), LEARNING_RATE),
        "CIS_wd": (float(cis["weight_decay"]), WEIGHT_DECAY),
        "CIS_epochs": (int(cis["max_epochs"]), MAX_EPOCHS),
        "CIS_patience": (int(cis["patience"]), PATIENCE),
        "CIS_seeds": ([int(x) for x in cis["seeds"]], SEEDS),
        "CIS_indicators": (int(cis["indicator_count"]), EXPECTED_INDICATORS),
        "CIS_context_in": (int(cis["context_input_dim"]), 26),
        "CIS_context_dim": (int(cis["context_dim"]), 16),
        "CIS_recurrent_dim": (int(cis["recurrent_input_dim"]), 26),
    }

    bad = []
    for name, (observed, expected) in frozen_assertions.items():
        if observed != expected:
            bad.append(f"{name}: observed={observed!r}, expected={expected!r}")
    if bad:
        raise RuntimeError("Frozen model contract mismatch:\n" + "\n".join(bad))

    if int(feat["information_state_feature_count"]) != EXPECTED_STATE_FEATURES:
        raise RuntimeError("Information-state feature count is not 51.")
    if len(feat["information_state_feature_order"]) != EXPECTED_STATE_FEATURES:
        raise RuntimeError("Information-state feature order length is not 51.")
    if feat["target_order"] != TASKS:
        raise RuntimeError(f"Target order mismatch: {feat['target_order']} != {TASKS}")

    return p1, p11, feat


class MatchedDataset(Dataset):
    def __init__(self, root: Path, include_state: bool):
        if root.name not in {"train", "validation"}:
            raise RuntimeError(
                "Stage4C-3 is permitted to open only train/validation tensor roots."
            )

        self.root = root
        self.include_state = bool(include_state)

        self.X = np.load(root / "X.npy", mmap_mode="r")
        self.M = np.load(root / "M.npy", mmap_mode="r")
        self.Delta = np.load(root / "Delta.npy", mmap_mode="r")
        self.X_last0 = np.load(root / "X_last0.npy", mmap_mode="r")
        self.Y = np.load(root / "Y.npy", mmap_mode="r")
        self.Y_mask = np.load(root / "Y_mask.npy", mmap_mode="r")
        self.S = np.load(root / "S.npy", mmap_mode="r") if include_state else None

        n = int(self.X.shape[0])
        for name, arr in [
            ("M", self.M),
            ("Delta", self.Delta),
            ("X_last0", self.X_last0),
            ("Y", self.Y),
            ("Y_mask", self.Y_mask),
        ]:
            if int(arr.shape[0]) != n:
                raise RuntimeError(f"{root.name}: {name} row-count mismatch.")

        if self.S is not None and int(self.S.shape[0]) != n:
            raise RuntimeError(f"{root.name}: S row-count mismatch.")

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        base = (
            torch.from_numpy(np.array(self.X[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.M[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.Delta[idx], dtype=np.float32, copy=True)),
        )

        if self.include_state:
            return (
                *base,
                torch.from_numpy(np.array(self.S[idx], dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(self.Y[idx], dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(self.Y_mask[idx], dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(self.X_last0[idx], dtype=np.float32, copy=True)),
            )

        return (
            *base,
            torch.from_numpy(np.array(self.Y[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.Y_mask[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.X_last0[idx], dtype=np.float32, copy=True)),
        )


class GRUD(nn.Module):
    """Exact Program21F architecture, dimensionally adapted 9->5 inputs and 15->3 outputs."""

    def __init__(
        self,
        input_size: int = EXPECTED_INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        output_size: int = EXPECTED_OUTPUT_SIZE,
        dropout: float = DROPOUT,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.gamma_x_w = nn.Parameter(torch.zeros(input_size))
        self.gamma_x_b = nn.Parameter(torch.zeros(input_size))
        self.gamma_h = nn.Linear(input_size, hidden_size, bias=True)

        self.gru_cell = nn.GRUCell(input_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, output_size)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.gamma_x_w)
        nn.init.zeros_(self.gamma_x_b)

        nn.init.xavier_uniform_(self.gamma_h.weight)
        nn.init.zeros_(self.gamma_h.bias)

        for name, p in self.gru_cell.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, X, M, Delta, X_last0):
        batch_size = X.shape[0]

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = X_last0

        # TRAIN-standardized empirical feature mean == 0.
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

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w * d_t
                    + self.gamma_x_b
                )
            )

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

            gru_input = torch.cat(
                [x_hat, m_t],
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


class CISGRUD(nn.Module):
    """Exact Program23C state branch, dimensionally adapted from 9 to 5 indicators."""

    def __init__(
        self,
        input_size: int = EXPECTED_INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        output_size: int = EXPECTED_OUTPUT_SIZE,
        dropout: float = DROPOUT,
        per_indicator_state_dim: int = EXPECTED_STATE_PER_INDICATOR,
        state_indicator_embed_dim: int = 4,
        global_state_dim: int = EXPECTED_GLOBAL_STATE,
        state_context_dim: int = 16,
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

        # Program23A/23C frozen monitoring-state branch.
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

        # x_hat(5) + M(5) + context(16) = 26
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

    def forward(self, X, M, Delta, S, X_last0):
        batch_size = X.shape[0]

        h = torch.zeros(
            batch_size,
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

        for t in range(X.shape[1]):
            x_t = X[:, t, :]
            m_t = M[:, t, :]
            d_t = Delta[:, t, :]
            s_t = S[:, t, :]

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w * d_t
                    + self.gamma_x_b
                )
            )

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

            # Frozen USGS state layout:
            # first 45 = 5 indicators x 9 states
            # final 6 = global/time.
            per_indicator_state = s_t[:, :45].reshape(
                batch_size,
                EXPECTED_INDICATORS,
                self.per_indicator_state_dim,
            )
            global_state = s_t[:, 45:]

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
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    model_name: str,
) -> tuple[float, np.ndarray]:
    model.eval()

    sq_sum = 0.0
    valid_n = 0
    pred_chunks = []

    for batch in loader:
        if model_name == "GRU-D":
            X, M, Delta, Y, Y_mask, X_last0 = batch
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
        elif model_name == "CIS-GRU-D":
            X, M, Delta, S, Y, Y_mask, X_last0 = batch
            X = X.to(DEVICE)
            M = M.to(DEVICE)
            Delta = Delta.to(DEVICE)
            S = S.to(DEVICE)
            Y = Y.to(DEVICE)
            Y_mask = Y_mask.to(DEVICE)
            X_last0 = X_last0.to(DEVICE)

            pred = model(
                X,
                M,
                Delta,
                S,
                X_last0,
            )
        else:
            raise ValueError(model_name)

        valid = (
            (Y_mask > 0.5)
            & torch.isfinite(Y)
        )

        if torch.any(valid):
            diff = pred[valid] - Y[valid]
            sq_sum += float(
                torch.sum(diff * diff).item()
            )
            valid_n += int(
                valid.sum().item()
            )

        pred_chunks.append(
            pred.cpu().numpy().astype(np.float32)
        )

    pooled_mse = (
        sq_sum / valid_n
        if valid_n > 0
        else float("nan")
    )

    return pooled_mse, np.concatenate(pred_chunks, axis=0)


def taskwise_scaled_metrics(
    y_true: np.ndarray,
    y_mask: np.ndarray,
    y_pred: np.ndarray,
    *,
    model: str,
    seed: int | None,
    ensemble: bool,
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
                    "model": model,
                    "seed": seed,
                    "ensemble": ensemble,
                    "task": task,
                    "horizon_hours": HORIZONS[j],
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
                "model": model,
                "seed": seed,
                "ensemble": ensemble,
                "task": task,
                "horizon_hours": HORIZONS[j],
                "n": n,
                "scaled_mae": mae,
                "scaled_rmse": rmse,
                "scaled_r2": r2,
            }
        )

    return pd.DataFrame(rows)


def checkpoint_path(model_name: str, seed: int) -> Path:
    slug = "grud" if model_name == "GRU-D" else "cis_grud"
    return CHECKPOINT_DIR / f"{slug}_seed_{seed}.pt"


def log_path(model_name: str, seed: int) -> Path:
    slug = "grud" if model_name == "GRU-D" else "cis_grud"
    return LOG_DIR / f"{slug}_seed_{seed}_epochs.csv"


def pred_path(model_name: str, seed: int) -> Path:
    slug = "grud" if model_name == "GRU-D" else "cis_grud"
    return PRED_DIR / f"{slug}_seed_{seed}_validation_predictions.npy"


def marker_path(model_name: str, seed: int) -> Path:
    slug = "grud" if model_name == "GRU-D" else "cis_grud"
    return STATUS_DIR / f"{slug}_seed_{seed}_complete.json"


def build_model(model_name: str) -> nn.Module:
    if model_name == "GRU-D":
        return GRUD().to(DEVICE)
    if model_name == "CIS-GRU-D":
        return CISGRUD().to(DEVICE)
    raise ValueError(model_name)


def load_dataset_pair(model_name: str):
    include_state = model_name == "CIS-GRU-D"
    train_ds = MatchedDataset(TRAIN_ROOT, include_state=include_state)
    val_ds = MatchedDataset(VAL_ROOT, include_state=include_state)

    if train_ds.X.shape != (EXPECTED_TRAIN_N, EXPECTED_STEPS, EXPECTED_INPUT_SIZE):
        raise RuntimeError(f"Unexpected TRAIN X shape: {train_ds.X.shape}")
    if val_ds.X.shape != (EXPECTED_VAL_N, EXPECTED_STEPS, EXPECTED_INPUT_SIZE):
        raise RuntimeError(f"Unexpected VALIDATION X shape: {val_ds.X.shape}")

    if train_ds.Y.shape != (EXPECTED_TRAIN_N, EXPECTED_OUTPUT_SIZE):
        raise RuntimeError(f"Unexpected TRAIN Y shape: {train_ds.Y.shape}")
    if val_ds.Y.shape != (EXPECTED_VAL_N, EXPECTED_OUTPUT_SIZE):
        raise RuntimeError(f"Unexpected VALIDATION Y shape: {val_ds.Y.shape}")

    if include_state:
        if train_ds.S.shape != (EXPECTED_TRAIN_N, EXPECTED_STEPS, EXPECTED_STATE_FEATURES):
            raise RuntimeError(f"Unexpected TRAIN S shape: {train_ds.S.shape}")
        if val_ds.S.shape != (EXPECTED_VAL_N, EXPECTED_STEPS, EXPECTED_STATE_FEATURES):
            raise RuntimeError(f"Unexpected VALIDATION S shape: {val_ds.S.shape}")

    return train_ds, val_ds


def train_one_seed(
    model_name: str,
    seed: int,
    train_ds: MatchedDataset,
    val_ds: MatchedDataset,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame]:
    set_seed(seed)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=False,
        generator=gen,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
        pin_memory=False,
    )

    model = build_model(model_name)
    param_count = int(
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val = float("inf")
    best_epoch = -1
    no_improve = 0
    rows = []
    seed_start = time.perf_counter()

    ckpt = checkpoint_path(model_name, seed)
    log = log_path(model_name, seed)
    predout = pred_path(model_name, seed)
    marker = marker_path(model_name, seed)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()

        model.train()
        train_sq_sum = 0.0
        train_valid_n = 0
        max_grad_norm_observed = 0.0

        for batch in train_loader:
            if model_name == "GRU-D":
                X, M, Delta, Y, Y_mask, X_last0 = batch
                X = X.to(DEVICE)
                M = M.to(DEVICE)
                Delta = Delta.to(DEVICE)
                Y = Y.to(DEVICE)
                Y_mask = Y_mask.to(DEVICE)
                X_last0 = X_last0.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)
                pred = model(
                    X,
                    M,
                    Delta,
                    X_last0,
                )

            elif model_name == "CIS-GRU-D":
                X, M, Delta, S, Y, Y_mask, X_last0 = batch
                X = X.to(DEVICE)
                M = M.to(DEVICE)
                Delta = Delta.to(DEVICE)
                S = S.to(DEVICE)
                Y = Y.to(DEVICE)
                Y_mask = Y_mask.to(DEVICE)
                X_last0 = X_last0.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)
                pred = model(
                    X,
                    M,
                    Delta,
                    S,
                    X_last0,
                )
            else:
                raise ValueError(model_name)

            loss, n_valid = masked_mse(
                pred,
                Y,
                Y_mask,
            )

            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"{model_name} seed={seed} epoch={epoch}: nonfinite TRAIN loss."
                )

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_MAX_NORM,
            )
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise RuntimeError(
                    f"{model_name} seed={seed} epoch={epoch}: nonfinite gradient norm."
                )
            max_grad_norm_observed = max(
                max_grad_norm_observed,
                float(torch.as_tensor(grad_norm).item()),
            )

            optimizer.step()

            train_sq_sum += (
                float(loss.item())
                * n_valid
            )
            train_valid_n += n_valid

        train_mse = (
            train_sq_sum / train_valid_n
            if train_valid_n > 0
            else float("nan")
        )

        val_mse, _ = evaluate(
            model,
            val_loader,
            model_name,
        )

        if not np.isfinite(train_mse):
            raise RuntimeError(
                f"{model_name} seed={seed} epoch={epoch}: nonfinite pooled TRAIN MSE."
            )
        if not np.isfinite(val_mse):
            raise RuntimeError(
                f"{model_name} seed={seed} epoch={epoch}: nonfinite pooled VALIDATION MSE."
            )

        improved = (
            val_mse
            < best_val - IMPROVEMENT_EPS
        )

        if improved:
            best_val = float(val_mse)
            best_epoch = int(epoch)
            no_improve = 0

            torch.save(
                {
                    "program": "EMS-V2 Stage4C-3",
                    "version": "v1",
                    "model": model_name,
                    "seed": seed,
                    "epoch": epoch,
                    "best_validation_pooled_scaled_mse": best_val,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "input_size": EXPECTED_INPUT_SIZE,
                        "hidden_size": HIDDEN_SIZE,
                        "output_size": EXPECTED_OUTPUT_SIZE,
                        "dropout": DROPOUT,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "max_epochs": MAX_EPOCHS,
                        "patience": PATIENCE,
                        "grad_clip_max_norm": GRAD_CLIP_MAX_NORM,
                        "improvement_eps": IMPROVEMENT_EPS,
                    },
                    "state_config": (
                        {
                            "per_indicator_state_dim": 9,
                            "indicator_count": 5,
                            "state_indicator_embed_dim": 4,
                            "global_state_dim": 6,
                            "state_context_dim": 16,
                            "raw_state_dim": 51,
                            "recurrent_input_dim": 26,
                        }
                        if model_name == "CIS-GRU-D"
                        else None
                    ),
                    "split_contract": {
                        "train": "2022Q1/Q2/Q3",
                        "validation": "2022Q4",
                        "final_external_evaluation_read": False,
                    },
                },
                ckpt,
            )
        else:
            no_improve += 1

        epoch_seconds = time.perf_counter() - epoch_start
        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "epoch": epoch,
                "train_pooled_scaled_mse": train_mse,
                "validation_pooled_scaled_mse": val_mse,
                "best_validation_pooled_scaled_mse": best_val,
                "improved": bool(improved),
                "epochs_without_improvement": no_improve,
                "max_preclip_grad_norm": max_grad_norm_observed,
                "epoch_seconds": epoch_seconds,
                "device": str(DEVICE),
            }
        )

        pd.DataFrame(rows).to_csv(
            log,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"{model_name:<10} seed={seed} epoch={epoch:02d} "
            f"train_mse={train_mse:.6f} "
            f"val_mse={val_mse:.6f} "
            f"best={best_val:.6f} "
            f"{'*' if improved else ''}"
        )

        if no_improve >= PATIENCE:
            print(
                f"{model_name} seed={seed}: early stopping triggered "
                f"after {epoch} epochs."
            )
            break

    training_seconds = time.perf_counter() - seed_start

    if best_epoch < 0 or not ckpt.exists():
        raise RuntimeError(
            f"No valid checkpoint for {model_name} seed={seed}."
        )

    checkpoint = torch.load(
        ckpt,
        map_location=DEVICE,
        weights_only=False,
    )
    model = build_model(model_name)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    val_check, val_pred = evaluate(
        model,
        val_loader,
        model_name,
    )

    if not np.isclose(
        val_check,
        best_val,
        rtol=0.0,
        atol=1e-7,
    ):
        raise RuntimeError(
            f"Checkpoint re-evaluation mismatch for {model_name} seed={seed}: "
            f"{val_check} != {best_val}"
        )

    np.save(
        predout,
        val_pred.astype(np.float32),
        allow_pickle=False,
    )

    status = {
        "program": "EMS-V2 Stage4C-3",
        "version": "v1",
        "model": model_name,
        "seed": seed,
        "complete": True,
        "best_epoch": best_epoch,
        "best_validation_pooled_scaled_mse": float(val_check),
        "completed_epochs": len(rows),
        "training_seconds": training_seconds,
        "seconds_per_completed_epoch": training_seconds / max(1, len(rows)),
        "trainable_parameters": param_count,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "validation_prediction_path": str(predout),
        "validation_prediction_sha256": sha256_file(predout),
        "training_log_path": str(log),
        "training_log_sha256": sha256_file(log),
        "final_external_evaluation_read": False,
    }
    marker.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics_df = taskwise_scaled_metrics(
        np.asarray(val_ds.Y),
        np.asarray(val_ds.Y_mask),
        val_pred,
        model=model_name,
        seed=seed,
        ensemble=False,
    )

    return status, val_pred, metrics_df


def self_test() -> None:
    set_seed(2026)

    B = 4
    T = 12
    D = 5
    O = 3

    X = torch.randn(B, T, D)
    M = (torch.rand(B, T, D) > 0.15).float()
    Delta = torch.full((B, T, D), 4.0)
    Delta[:, 0, :] = 0.0
    X0 = torch.zeros(B, D)
    S = torch.randn(B, T, 51)

    y1 = GRUD()(X, M, Delta, X0)
    y2 = CISGRUD()(X, M, Delta, S, X0)

    if y1.shape != (B, O):
        raise RuntimeError(f"GRU-D self-test shape failed: {y1.shape}")
    if y2.shape != (B, O):
        raise RuntimeError(f"CIS-GRU-D self-test shape failed: {y2.shape}")
    if not torch.isfinite(y1).all() or not torch.isfinite(y2).all():
        raise RuntimeError("Architecture self-test produced nonfinite outputs.")

    Y = torch.randn(B, O)
    mask = torch.ones(B, O)
    loss1, n1 = masked_mse(y1, Y, mask)
    loss2, n2 = masked_mse(y2, Y, mask)

    if loss1 is None or loss2 is None or n1 != B * O or n2 != B * O:
        raise RuntimeError("masked_mse self-test failed.")

    print("Stage4C-3 helper self-test: PASS")
    print("GRU-D output shape =", tuple(y1.shape))
    print("CIS-GRU-D output shape =", tuple(y2.shape))


def main() -> None:
    args = parse_args()

    if args.self_test:
        self_test()
        return

    p1, p11, feat = validate_frozen_contract()
    prepare_outputs(args.overwrite)

    print("=" * 120)
    print("EMS-V2 Stage4C-3: FROZEN USGS PRIMARY-PAIR NOMINAL TRAINING")
    print("=" * 120)
    print("TRAIN      = 2022Q1/Q2/Q3")
    print("VALIDATION = 2022Q4")
    print("FINAL_EXTERNAL_EVALUATION read = FALSE")
    print("Models     = GRU-D / CIS-GRU-D")
    print("Seeds      = 2026 / 2027 / 2028")
    print("Device     = CPU")
    print("Hyperparameter search = FALSE")
    print("Architecture search   = FALSE")
    print()

    print("[1/6] Frozen contract validated.")
    print(
        "Authoritative GRU-D SHA256 =",
        sha256_file(AUTHORITATIVE_GRUD),
    )
    print(
        "Authoritative CIS-GRU-D SHA256 =",
        sha256_file(AUTHORITATIVE_CIS),
    )

    # Guard against accidentally pointing train/validation roots to the final split.
    for allowed in [TRAIN_ROOT, VAL_ROOT]:
        if "final_external" in str(allowed).lower():
            raise RuntimeError("Forbidden FINAL_EXTERNAL_EVALUATION path reached Stage4C-3.")

    print("[2/6] Loading TRAIN/VALIDATION tensors only...")
    # Load once per model because CIS additionally opens S.npy.
    datasets = {}
    for model_name in MODELS:
        datasets[model_name] = load_dataset_pair(model_name)

    # Check label masks before training.
    train_y_mask = np.asarray(datasets["GRU-D"][0].Y_mask)
    val_y_mask = np.asarray(datasets["GRU-D"][1].Y_mask)

    train_mask_totals = train_y_mask.sum(axis=0).astype(int).tolist()
    val_mask_totals = val_y_mask.sum(axis=0).astype(int).tolist()

    if train_mask_totals != [1057, 987, 882]:
        raise RuntimeError(f"TRAIN label-mask totals changed: {train_mask_totals}")
    if val_mask_totals != [360, 336, 300]:
        raise RuntimeError(f"VALIDATION label-mask totals changed: {val_mask_totals}")

    print("TRAIN label masks      =", train_mask_totals)
    print("VALIDATION label masks =", val_mask_totals)

    print("[3/6] Training six frozen checkpoints...")
    statuses = []
    metric_frames = []
    preds_by_model: dict[str, list[np.ndarray]] = {m: [] for m in MODELS}

    overall_start = time.perf_counter()

    for model_name in MODELS:
        train_ds, val_ds = datasets[model_name]

        for seed in SEEDS:
            print("\n" + "-" * 120)
            print(f"{model_name} seed={seed}")
            print("-" * 120)

            status, val_pred, metrics_df = train_one_seed(
                model_name,
                seed,
                train_ds,
                val_ds,
            )
            statuses.append(status)
            metric_frames.append(metrics_df)
            preds_by_model[model_name].append(
                val_pred.astype(np.float32)
            )

    total_seconds = time.perf_counter() - overall_start

    print("[4/6] Building validation-only 3-seed ensemble summaries...")
    ensemble_metric_frames = []
    model_summary_rows = []

    val_ds_ref = datasets["GRU-D"][1]
    y_val = np.asarray(val_ds_ref.Y)
    y_mask_val = np.asarray(val_ds_ref.Y_mask)

    for model_name in MODELS:
        stack = np.stack(
            preds_by_model[model_name],
            axis=0,
        )
        ensemble_pred = np.mean(
            stack,
            axis=0,
        ).astype(np.float32)

        ens_path = (
            PRED_DIR
            / (
                "grud_validation_ensemble_predictions.npy"
                if model_name == "GRU-D"
                else "cis_grud_validation_ensemble_predictions.npy"
            )
        )
        np.save(
            ens_path,
            ensemble_pred,
            allow_pickle=False,
        )

        ens_metrics = taskwise_scaled_metrics(
            y_val,
            y_mask_val,
            ensemble_pred,
            model=model_name,
            seed=None,
            ensemble=True,
        )
        ensemble_metric_frames.append(
            ens_metrics
        )

        model_summary_rows.append(
            {
                "model": model_name,
                "validation_ensemble_macro_scaled_rmse": float(
                    ens_metrics["scaled_rmse"].mean()
                ),
                "validation_ensemble_macro_scaled_mae": float(
                    ens_metrics["scaled_mae"].mean()
                ),
                "validation_ensemble_mean_scaled_r2": float(
                    ens_metrics["scaled_r2"].mean()
                ),
                "seed_count": 3,
                "hyperparameter_search": False,
                "final_external_evaluation_read": False,
            }
        )

    summary_df = pd.DataFrame(statuses)
    per_seed_metrics_df = pd.concat(
        metric_frames,
        ignore_index=True,
    )
    ensemble_metrics_df = pd.concat(
        ensemble_metric_frames,
        ignore_index=True,
    )
    model_summary_df = pd.DataFrame(
        model_summary_rows
    )

    summary_df.to_csv(
        TRAINING_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )
    per_seed_metrics_df.to_csv(
        VALIDATION_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )
    ensemble_metrics_df.to_csv(
        VALIDATION_ENSEMBLE_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )
    model_summary_df.to_csv(
        VALIDATION_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("[5/6] Freezing six-checkpoint registry and hard audit...")
    registry_rows = []
    for s in statuses:
        registry_rows.append(
            {
                "model": s["model"],
                "seed": int(s["seed"]),
                "checkpoint_path": s["checkpoint_path"],
                "sha256": s["checkpoint_sha256"],
                "best_epoch": int(s["best_epoch"]),
                "best_validation_pooled_scaled_mse": float(
                    s["best_validation_pooled_scaled_mse"]
                ),
            }
        )

    registry_rows = sorted(
        registry_rows,
        key=lambda x: (x["model"], x["seed"]),
    )

    checks = []

    def add_check(name: str, passed: bool, detail: Any) -> None:
        checks.append(
            {
                "check": name,
                "pass": bool(passed),
                "detail": str(detail),
            }
        )

    add_check("checkpoint_count_6", len(registry_rows) == 6, len(registry_rows))
    add_check(
        "model_set_exact",
        set(x["model"] for x in registry_rows) == set(MODELS),
        sorted(set(x["model"] for x in registry_rows)),
    )
    add_check(
        "seed_set_exact_each_model",
        all(
            sorted(
                x["seed"]
                for x in registry_rows
                if x["model"] == model_name
            )
            == SEEDS
            for model_name in MODELS
        ),
        SEEDS,
    )
    add_check(
        "all_checkpoints_exist",
        all(Path(x["checkpoint_path"]).exists() for x in registry_rows),
        "",
    )
    add_check(
        "all_checkpoint_hashes_match",
        all(
            sha256_file(Path(x["checkpoint_path"])) == x["sha256"]
            for x in registry_rows
        ),
        "",
    )
    add_check(
        "best_validation_losses_finite",
        all(
            np.isfinite(x["best_validation_pooled_scaled_mse"])
            for x in registry_rows
        ),
        "",
    )
    add_check("train_samples_1080", len(datasets["GRU-D"][0]) == 1080, len(datasets["GRU-D"][0]))
    add_check("validation_samples_360", len(datasets["GRU-D"][1]) == 360, len(datasets["GRU-D"][1]))
    add_check("final_external_evaluation_read_false", True, "No final path exists in Stage4C-3 runtime contract.")
    add_check("hyperparameter_search_false", True, "")
    add_check("architecture_search_false", True, "")

    hard_df = pd.DataFrame(checks)
    hard_pass = bool(hard_df["pass"].all())
    hard_df.to_csv(
        HARD_QA_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    registry = {
        "program": "EMS-V2 Stage4C-3",
        "version": "v1",
        "status": (
            "FROZEN_PRIMARY_PAIR_CHECKPOINTS"
            if hard_pass
            else "HARD_VALIDATION_FAILED"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "models": MODELS,
        "seeds": SEEDS,
        "train_split": "2022Q1/Q2/Q3",
        "validation_split": "2022Q4",
        "final_external_evaluation_read": False,
        "hyperparameter_search": False,
        "architecture_search": False,
        "registry": registry_rows,
    }
    REGISTRY_JSON.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    input_assets = {}
    for root_name, root in [
        ("train", TRAIN_ROOT),
        ("validation", VAL_ROOT),
    ]:
        input_assets[root_name] = {}
        for name in [
            "X.npy",
            "M.npy",
            "Delta.npy",
            "X_last0.npy",
            "S.npy",
            "Y.npy",
            "Y_mask.npy",
        ]:
            p = root / name
            input_assets[root_name][name] = {
                "path": str(p),
                "sha256": sha256_file(p),
            }

    run_info = {
        "program": "EMS-V2 Stage4C-3",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hard_validation_pass": hard_pass,
        "scientific_role": "frozen nominal primary-pair training before one-shot final external evaluation",
        "device": str(DEVICE),
        "models": MODELS,
        "seeds": SEEDS,
        "training_config": {
            "hidden_size": HIDDEN_SIZE,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "gradient_clip_max_norm": GRAD_CLIP_MAX_NORM,
            "improvement_epsilon": IMPROVEMENT_EPS,
            "loss": "pooled masked standardized MSE",
            "optimizer": "AdamW",
        },
        "split_access": {
            "train": True,
            "validation": True,
            "final_external_evaluation": False,
        },
        "predictive_performance_computed": {
            "train_loss": True,
            "validation": True,
            "final_external_evaluation": False,
        },
        "upstream": {
            "protocol_v1": {
                "path": str(PROTOCOL_V1),
                "sha256": sha256_file(PROTOCOL_V1),
            },
            "protocol_v1_1": {
                "path": str(PROTOCOL_V1_1),
                "sha256": sha256_file(PROTOCOL_V1_1),
            },
            "feature_order": {
                "path": str(FEATURE_JSON),
                "sha256": sha256_file(FEATURE_JSON),
            },
            "scalers": {
                "path": str(SCALER_JSON),
                "sha256": sha256_file(SCALER_JSON),
            },
            "authoritative_grud_source": {
                "path": str(AUTHORITATIVE_GRUD),
                "sha256": sha256_file(AUTHORITATIVE_GRUD),
            },
            "authoritative_cis_source": {
                "path": str(AUTHORITATIVE_CIS),
                "sha256": sha256_file(AUTHORITATIVE_CIS),
            },
        },
        "input_assets_read": input_assets,
        "checkpoint_registry": {
            "path": str(REGISTRY_JSON),
            "sha256": sha256_file(REGISTRY_JSON),
        },
        "training_summary": {
            "path": str(TRAINING_SUMMARY_CSV),
            "sha256": sha256_file(TRAINING_SUMMARY_CSV),
        },
        "validation_task_metrics": {
            "path": str(VALIDATION_METRICS_CSV),
            "sha256": sha256_file(VALIDATION_METRICS_CSV),
        },
        "validation_ensemble_task_metrics": {
            "path": str(VALIDATION_ENSEMBLE_METRICS_CSV),
            "sha256": sha256_file(VALIDATION_ENSEMBLE_METRICS_CSV),
        },
        "validation_model_summary": {
            "path": str(VALIDATION_SUMMARY_CSV),
            "sha256": sha256_file(VALIDATION_SUMMARY_CSV),
        },
        "hard_validation": {
            "path": str(HARD_QA_CSV),
            "sha256": sha256_file(HARD_QA_CSV),
        },
        "total_training_seconds": total_seconds,
        "next_stage": (
            "Stage4C-4 one-shot nominal FINAL_EXTERNAL_EVALUATION using frozen six-checkpoint registry; no retraining."
            if hard_pass
            else "STOP: inspect Stage4C-3 hard validation."
        ),
    }
    RUN_INFO_JSON.write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[6/6] Final report")
    print()
    print("=" * 120)
    print("Stage4C-3 RESULT")
    print("=" * 120)
    print(f"hard_validation_pass = {hard_pass}")
    print("FINAL_EXTERNAL_EVALUATION read = False")
    print("hyperparameter_search = False")
    print("architecture_search = False")
    print()
    print("FROZEN CHECKPOINTS")
    print(
        summary_df[
            [
                "model",
                "seed",
                "best_epoch",
                "best_validation_pooled_scaled_mse",
                "completed_epochs",
                "trainable_parameters",
            ]
        ].to_string(index=False)
    )
    print()
    print("VALIDATION 3-SEED ENSEMBLE")
    print(
        model_summary_df.to_string(index=False)
    )
    print()
    print(f"Checkpoint registry = {REGISTRY_JSON}")
    print(f"Metrics dir         = {METRIC_DIR}")
    print(f"Logs dir            = {LOG_DIR}")
    print(f"Run info            = {RUN_INFO_JSON}")
    print("=" * 120)

    if not hard_pass:
        raise RuntimeError(
            "Stage4C-3 HARD VALIDATION FAILED. Do NOT open FINAL_EXTERNAL_EVALUATION."
        )


if __name__ == "__main__":
    main()
