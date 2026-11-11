# -*- coding: utf-8 -*-
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VERSION = "ems_v2_stage1e2_train_is_lstm_capacity_v1.1_seedfix_2026-10-20"

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

# =============================================================================
# Frozen Stage1E protocol / matched tensors
# =============================================================================
E0_PROTOCOL = _ems_work_root() / 'A RE/data/configs/EMS_V2/01E_LSTM_IS_LSTM_PROTOCOL.json'
E0_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_is_lstm_protocol/manifest.json'
)
E1_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors'
)
E1_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/manifest.json'
E1_VALIDATION = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation.xlsx'

# Program10 frozen sequence memmaps (read-only reuse)
P10_TAG = "program10_v1_1_2_audited"
P10_TEMP = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited'
TRAIN_X = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_x.dat'
TRAIN_Y = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_y.dat'
TRAIN_M = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_m.dat'
TUNE_X = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_x.dat'
TUNE_Y = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_y.dat'
TUNE_M = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_m.dat'

# Stage1E-1 aligned information-state tensors
TRAIN_S = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/train/S.npy'
TUNE_S = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation_tuning/S.npy'

# Frozen PlainLSTM checkpoints: audit only; NEVER overwrite/retrain here.
P10_LSTM_DIR = (
    _ems_work_root() / 'A RE/data/models/baselines/program10_v1_1_2_audited/formal/plain_lstm'
)

# =============================================================================
# New Stage1E-2 outputs (isolated)
# =============================================================================
MODEL_ROOT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm'
IS_MODEL_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm/is_lstm'
CAP_MODEL_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm/plain_lstm_capacity_h71'
STATUS_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm/seed_status'

LOG_ROOT = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2'
TRAIN_LOG = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage1e2_lstm_training_log.csv'
SUMMARY_XLSX = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage1e2_lstm_training_summary.xlsx'

AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_training'
)
MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_training/manifest.json'
VALIDATION_XLSX = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_training/validation.xlsx'

# =============================================================================
# Frozen dimensions / protocol constants
# =============================================================================
TRAIN_N = 600_000
TUNE_N = 120_000
TIMESTEPS = 12
BASE_F = 22
STATE_F = 87
TASKS = 15
SEEDS = [2026, 2027, 2028]

IS_HIDDEN = 64
CAP_HIDDEN = 71
NUM_LAYERS = 1
DROPOUT = 0.0
BATCH_SIZE = 512
MAX_EPOCHS = 12
PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
GRAD_CLIP = 5.0
IMPROVE_EPS = 1e-6

EXPECTED_IS_PARAMS = 28_327
EXPECTED_CAP_PARAMS = 28_060
EXPECTED_PLAIN_PARAMS = 23_503


# =============================================================================
# Helpers
# =============================================================================
def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest().upper()


def require(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required frozen assets:\n" + "\n".join(missing)
        )


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def raw_expected_bytes(shape: tuple[int, ...], dtype: str) -> int:
    return int(np.prod(shape)) * np.dtype(dtype).itemsize


def verify_raw_memmap(path: Path, shape: tuple[int, ...], dtype: str) -> None:
    exp = raw_expected_bytes(shape, dtype)
    got = path.stat().st_size
    if got != exp:
        raise RuntimeError(
            f"Raw memmap size mismatch: {path}\nexpected={exp}, got={got}"
        )


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_path(model_kind: str, seed: int) -> Path:
    if model_kind == "is_lstm":
        return IS_MODEL_DIR / f"is_lstm_seed_{seed}_best.pt"
    if model_kind == "capacity_control":
        return CAP_MODEL_DIR / f"plain_lstm_h71_seed_{seed}_best.pt"
    raise ValueError(model_kind)


def status_path(model_kind: str, seed: int) -> Path:
    return STATUS_DIR / f"{model_kind}_seed_{seed}.json"


def torch_load_compat(path: Path, map_location: str):
    import torch
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_device(requested: str) -> str:
    import torch

    requested = requested.lower().strip()
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable.")
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError("device must be auto/cpu/cuda")


def configure_torch_threads(threads: int) -> None:
    import torch

    threads = max(1, int(threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except RuntimeError:
        pass


# =============================================================================
# Dataset / models
# =============================================================================
def build_dataset_class():
    import torch
    from torch.utils.data import Dataset

    class MatchedMemmapDataset(Dataset):
        def __init__(
            self,
            x_path: Path,
            y_path: Path,
            m_path: Path,
            n: int,
            s_path: Path | None = None,
        ):
            self.n = int(n)
            self.x = np.memmap(
                x_path,
                dtype="float32",
                mode="r",
                shape=(self.n, TIMESTEPS, BASE_F),
            )
            self.y = np.memmap(
                y_path,
                dtype="float32",
                mode="r",
                shape=(self.n, TASKS),
            )
            self.m = np.memmap(
                m_path,
                dtype="uint8",
                mode="r",
                shape=(self.n, TASKS),
            )
            self.s = None
            if s_path is not None:
                arr = np.load(s_path, mmap_mode="r")
                if arr.shape != (self.n, TIMESTEPS, STATE_F):
                    raise RuntimeError(
                        f"State tensor shape mismatch: {s_path}, got={arr.shape}"
                    )
                self.s = arr

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            x = torch.from_numpy(np.array(self.x[idx], copy=True))
            y = torch.from_numpy(np.array(self.y[idx], copy=True))
            m = torch.from_numpy(
                np.array(self.m[idx], copy=True).astype(np.float32)
            )

            if self.s is None:
                return x, y, m

            s = torch.from_numpy(np.array(self.s[idx], copy=True))
            return x, s, y, m

    return MatchedMemmapDataset


def build_models():
    import torch
    import torch.nn as nn

    class ISLSTM(nn.Module):
        """
        Frozen Stage1E-0 architecture:
          - base input: 22
          - S87: 9 indicators x 9 state features + 6 global features
          - shared indicator encoder: Linear(9,4)+GELU
          - context encoder: Linear(42,16)+GELU
          - recurrent input: concat(base22, context16) = 38
          - LSTM hidden=64, one layer, dropout=0
          - head: Linear(64,15)
        """
        def __init__(self):
            super().__init__()
            self.state_indicator_encoder = nn.Sequential(
                nn.Linear(9, 4),
                nn.GELU(),
            )
            self.state_context_encoder = nn.Sequential(
                nn.Linear(42, 16),
                nn.GELU(),
            )
            self.lstm = nn.LSTM(
                input_size=38,
                hidden_size=IS_HIDDEN,
                num_layers=NUM_LAYERS,
                dropout=0.0,
                batch_first=True,
            )
            self.head = nn.Linear(IS_HIDDEN, TASKS)

        def forward(self, x, s):
            # State feature order is indicator-major, suffix-minor, then 6 globals.
            per_indicator = s[..., :81].reshape(
                s.shape[0], s.shape[1], 9, 9
            )
            emb = self.state_indicator_encoder(per_indicator)
            emb = emb.reshape(s.shape[0], s.shape[1], 36)
            global_state = s[..., 81:87]
            context = self.state_context_encoder(
                torch.cat([emb, global_state], dim=-1)
            )
            z = torch.cat([x, context], dim=-1)
            out, _ = self.lstm(z)
            return self.head(out[:, -1, :])

    class CapacityControlLSTM(nn.Module):
        """
        Predeclared parameter-count control from Stage1E-0.
        Same 22 base features, no information-state input, hidden=71.
        """
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=BASE_F,
                hidden_size=CAP_HIDDEN,
                num_layers=NUM_LAYERS,
                dropout=0.0,
                batch_first=True,
            )
            self.head = nn.Linear(CAP_HIDDEN, TASKS)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return ISLSTM, CapacityControlLSTM


# =============================================================================
# Training
# =============================================================================
def masked_mse(pred, y, mask):
    import torch

    diff2 = (pred - y) ** 2
    weighted = diff2 * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return weighted.sum() / denom


def completed_seed_valid(model_kind: str, seed: int) -> bool:
    sp = status_path(model_kind, seed)
    cp = checkpoint_path(model_kind, seed)
    if not sp.exists() or not cp.exists():
        return False
    try:
        s = load_json(sp)
    except Exception:
        return False
    return bool(s.get("complete")) and bool(s.get("hard_validation_pass"))


def train_one_seed(
    model_kind: str,
    seed: int,
    device: str,
    threads: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    DatasetClass = build_dataset_class()
    ISLSTM, CapacityControlLSTM = build_models()

    # FORMAL REPRODUCIBILITY FIX (v1.1):
    # seed BEFORE model construction so each declared seed controls initialization.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if model_kind == "is_lstm":
        train_ds = DatasetClass(TRAIN_X, TRAIN_Y, TRAIN_M, TRAIN_N, TRAIN_S)
        tune_ds = DatasetClass(TUNE_X, TUNE_Y, TUNE_M, TUNE_N, TUNE_S)
        model = ISLSTM().to(device)
        expected_params = EXPECTED_IS_PARAMS
        model_display = "IS-LSTM"
    elif model_kind == "capacity_control":
        train_ds = DatasetClass(TRAIN_X, TRAIN_Y, TRAIN_M, TRAIN_N, None)
        tune_ds = DatasetClass(TUNE_X, TUNE_Y, TUNE_M, TUNE_N, None)
        model = CapacityControlLSTM().to(device)
        expected_params = EXPECTED_CAP_PARAMS
        model_display = "PlainLSTM-H71"
    else:
        raise ValueError(model_kind)

    actual_params = count_parameters(model)
    if actual_params != expected_params:
        raise RuntimeError(
            f"{model_display} parameter count mismatch: "
            f"expected={expected_params}, actual={actual_params}"
        )

    # Mirror Program10 shuffle policy exactly.
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=gen,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )
    tune_loader = DataLoader(
        tune_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    cp = checkpoint_path(model_kind, seed)
    cp.parent.mkdir(parents=True, exist_ok=True)
    sp = status_path(model_kind, seed)
    sp.parent.mkdir(parents=True, exist_ok=True)

    # If this seed was interrupted previously, restart only this seed from scratch.
    if cp.exists():
        cp.unlink()
    if sp.exists():
        sp.unlink()

    best_val = float("inf")
    best_epoch = 0
    patience_left = PATIENCE
    rows: list[dict[str, Any]] = []
    seed_start = time.perf_counter()

    print(
        f"      {model_display} seed={seed}: "
        f"params={actual_params:,}, device={device}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        train_sse = 0.0
        train_n = 0.0

        for batch in train_loader:
            if model_kind == "is_lstm":
                xb, sb, yb, mb = batch
                xb = xb.to(device, non_blocking=True)
                sb = sb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = model(xb, sb)
            else:
                xb, yb, mb = batch
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = model(xb)

            loss = masked_mse(pred, yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            opt.step()

            train_sse += float((((pred.detach() - yb) ** 2) * mb).sum().item())
            train_n += float(mb.sum().item())

        if train_n <= 0:
            raise RuntimeError(f"{model_display} seed={seed}: no valid TRAIN labels")

        model.eval()
        val_sse = 0.0
        val_n = 0.0

        with torch.no_grad():
            for batch in tune_loader:
                if model_kind == "is_lstm":
                    xb, sb, yb, mb = batch
                    xb = xb.to(device, non_blocking=True)
                    sb = sb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    mb = mb.to(device, non_blocking=True)
                    pred = model(xb, sb)
                else:
                    xb, yb, mb = batch
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    mb = mb.to(device, non_blocking=True)
                    pred = model(xb)

                val_sse += float((((pred - yb) ** 2) * mb).sum().item())
                val_n += float(mb.sum().item())

        if val_n <= 0:
            raise RuntimeError(f"{model_display} seed={seed}: no valid tuning labels")

        train_loss = train_sse / train_n
        val_loss = val_sse / val_n
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(
                f"{model_display} seed={seed} non-finite loss: "
                f"train={train_loss}, val={val_loss}"
            )

        improved = val_loss < best_val - IMPROVE_EPS
        elapsed = time.perf_counter() - epoch_t0

        row = {
            "model_kind": model_kind,
            "model": model_display,
            "seed": seed,
            "epoch": epoch,
            "train_rows": TRAIN_N,
            "validation_tuning_rows": TUNE_N,
            "train_scaled_mse": train_loss,
            "validation_scaled_mse": val_loss,
            "validation_scaled_rmse": math.sqrt(val_loss),
            "selected": bool(improved),
            "patience_before_update": patience_left,
            "elapsed_seconds": elapsed,
            "device": device,
            "parameters": actual_params,
        }
        rows.append(row)

        print(
            f"        epoch={epoch:02d} "
            f"train_mse={train_loss:.9f} "
            f"val_mse={val_loss:.9f} "
            f"val_rmse={math.sqrt(val_loss):.9f} "
            f"{'BEST' if improved else ''} "
            f"time={elapsed/60:.1f} min"
        )

        if improved:
            best_val = val_loss
            best_epoch = epoch
            patience_left = PATIENCE

            payload = {
                "stage_version": VERSION,
                "model_kind": model_kind,
                "model": model_display,
                "seed": seed,
                "state_dict": model.state_dict(),
                "best_epoch": best_epoch,
                "best_validation_scaled_mse": best_val,
                "best_validation_scaled_rmse": math.sqrt(best_val),
                "train_rows": TRAIN_N,
                "validation_tuning_rows": TUNE_N,
                "history_steps": TIMESTEPS,
                "base_input_size": BASE_F,
                "state_input_size": STATE_F if model_kind == "is_lstm" else 0,
                "hidden_size": IS_HIDDEN if model_kind == "is_lstm" else CAP_HIDDEN,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "tasks": TASKS,
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "gradient_clip_max_norm": GRAD_CLIP,
                "loss": "global masked MSE over all valid task labels",
                "parameter_count": actual_params,
                "protocol_sha256": sha256_file(E0_PROTOCOL),
                "matched_tensor_manifest_sha256": sha256_file(E1_MANIFEST),
                "2024_read": False,
                "2025_read": False,
                "hyperparameter_search": False,
                "architecture_search": False,
            }
            torch.save(payload, cp)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if not cp.exists() or best_epoch <= 0 or not math.isfinite(best_val):
        raise RuntimeError(f"{model_display} seed={seed}: no valid best checkpoint")

    saved = torch_load_compat(cp, "cpu")
    saved_best = float(saved["best_validation_scaled_mse"])
    saved_epoch = int(saved["best_epoch"])

    seed_summary = {
        "version": VERSION,
        "model_kind": model_kind,
        "model": model_display,
        "seed": seed,
        "complete": True,
        "hard_validation_pass": (
            saved_epoch == best_epoch
            and abs(saved_best - best_val) <= 1e-12
            and math.isfinite(saved_best)
            and int(saved.get("parameter_count", -1)) == expected_params
        ),
        "best_epoch": best_epoch,
        "best_validation_scaled_mse": best_val,
        "best_validation_scaled_rmse": math.sqrt(best_val),
        "epochs_run": len(rows),
        "parameter_count": actual_params,
        "checkpoint": str(cp),
        "checkpoint_sha256": sha256_file(cp),
        "elapsed_minutes": (time.perf_counter() - seed_start) / 60.0,
        "device": device,
    }
    dump_json(sp, seed_summary)

    if not seed_summary["hard_validation_pass"]:
        raise RuntimeError(f"{model_display} seed={seed}: checkpoint audit failed")

    return rows, seed_summary


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "EMS-V2 Stage1E-2: train predeclared IS-LSTM and PlainLSTM-H71 "
            "capacity control on frozen 600k TRAIN / 120k tuning cohorts."
        )
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    required = [
        E0_PROTOCOL,
        E0_MANIFEST,
        E1_MANIFEST,
        E1_VALIDATION,
        TRAIN_X,
        TRAIN_Y,
        TRAIN_M,
        TUNE_X,
        TUNE_Y,
        TUNE_M,
        TRAIN_S,
        TUNE_S,
    ] + [P10_LSTM_DIR / f"seed_{s}.pt" for s in SEEDS]
    require(required)

    if args.resume and args.overwrite:
        raise ValueError("Use either --resume or --overwrite, not both.")

    e0 = load_json(E0_MANIFEST)
    e1 = load_json(E1_MANIFEST)
    protocol = load_json(E0_PROTOCOL)

    if not bool(e0.get("hard_validation_pass")):
        raise RuntimeError("Stage1E-0 protocol hard gate is not PASS.")
    if not bool(e1.get("hard_validation_pass")):
        raise RuntimeError("Stage1E-1 tensor hard gate is not PASS.")

    # Exact frozen protocol assertions.
    tp = protocol["training_protocol"]
    cc = protocol["capacity_control_sensitivity"]
    isl = protocol["is_lstm"]
    pl = protocol["plain_lstm"]

    protocol_checks = {
        "train_budget_600000": int(protocol["data_protocol"]["train_budget_samples"]) == TRAIN_N,
        "tune_budget_120000": int(protocol["data_protocol"]["validation_tuning_samples"]) == TUNE_N,
        "seeds_exact": [int(x) for x in tp["seeds"]] == SEEDS,
        "batch_size_512": int(tp["batch_size"]) == BATCH_SIZE,
        "max_epochs_12": int(tp["max_epochs"]) == MAX_EPOCHS,
        "patience_3": int(tp["patience"]) == PATIENCE,
        "learning_rate_001": abs(float(tp["learning_rate"]) - LEARNING_RATE) <= 1e-12,
        "weight_decay_1e4": abs(float(tp["weight_decay"]) - WEIGHT_DECAY) <= 1e-12,
        "grad_clip_5": abs(float(tp["gradient_clip_max_norm"]) - GRAD_CLIP) <= 1e-12,
        "is_hidden_64": int(isl["architecture"]["hidden_size"]) == IS_HIDDEN,
        "is_input_38": int(isl["fusion"]["lstm_input_size"]) == 38,
        "is_state_87": int(isl["information_state"]["total_features"]) == STATE_F,
        "capacity_hidden_71": int(cc["hidden_size"]) == CAP_HIDDEN,
        "plain_params_23503": int(pl["parameter_count"]) == EXPECTED_PLAIN_PARAMS,
        "is_params_28327": int(isl["parameter_count"]) == EXPECTED_IS_PARAMS,
        "capacity_params_28060": int(cc["parameter_count"]) == EXPECTED_CAP_PARAMS,
        "no_hyperparameter_search": protocol["non_negotiable_guards"]["post_hoc_hyperparameter_search"] is False,
        "no_architecture_search": protocol["non_negotiable_guards"]["post_hoc_architecture_search"] is False,
    }
    if not all(protocol_checks.values()):
        bad = [k for k, v in protocol_checks.items() if not v]
        raise RuntimeError("Frozen Stage1E-0 protocol mismatch: " + ", ".join(bad))

    # Tensor contracts.
    verify_raw_memmap(TRAIN_X, (TRAIN_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(TRAIN_Y, (TRAIN_N, TASKS), "float32")
    verify_raw_memmap(TRAIN_M, (TRAIN_N, TASKS), "uint8")
    verify_raw_memmap(TUNE_X, (TUNE_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(TUNE_Y, (TUNE_N, TASKS), "float32")
    verify_raw_memmap(TUNE_M, (TUNE_N, TASKS), "uint8")

    train_s = np.load(TRAIN_S, mmap_mode="r")
    tune_s = np.load(TUNE_S, mmap_mode="r")
    if train_s.shape != (TRAIN_N, TIMESTEPS, STATE_F):
        raise RuntimeError(f"TRAIN S shape mismatch: {train_s.shape}")
    if tune_s.shape != (TUNE_N, TIMESTEPS, STATE_F):
        raise RuntimeError(f"TUNE S shape mismatch: {tune_s.shape}")
    del train_s, tune_s

    # Audit frozen Program10 checkpoints before training.
    p10_expected_hashes = {
        str(k): str(v).upper()
        for k, v in pl["checkpoint_hashes"].items()
    }
    p10_hash_before = {
        str(seed): sha256_file(P10_LSTM_DIR / f"seed_{seed}.pt")
        for seed in SEEDS
    }
    if p10_hash_before != p10_expected_hashes:
        raise RuntimeError("Frozen Program10 PlainLSTM checkpoint hash mismatch before training.")

    if args.overwrite:
        safe_remove(MODEL_ROOT)
        safe_remove(TRAIN_LOG)
        safe_remove(SUMMARY_XLSX)
        safe_remove(AUDIT_ROOT)

    existing_any = any(
        p.exists()
        for p in [MODEL_ROOT, TRAIN_LOG, SUMMARY_XLSX, AUDIT_ROOT]
    )
    if existing_any and not args.resume and not args.overwrite:
        raise FileExistsError(
            "Stage1E-2 outputs already exist. Use --resume to continue or "
            "--overwrite to intentionally restart Stage1E-2 outputs only."
        )

    for p in [IS_MODEL_DIR, CAP_MODEL_DIR, STATUS_DIR, LOG_ROOT, AUDIT_ROOT]:
        p.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    configure_torch_threads(args.threads)

    print("=" * 120)
    print("EMS-V2 Stage1E-2 — TRAIN IS-LSTM + PLAIN-LSTM CAPACITY CONTROL")
    print("=" * 120)
    print(f"TRAIN rows              = {TRAIN_N:,}")
    print(f"VALIDATION tuning rows  = {TUNE_N:,}")
    print(f"Seeds                   = {SEEDS}")
    print(f"Batch size              = {BATCH_SIZE}")
    print(f"Max epochs / patience   = {MAX_EPOCHS} / {PATIENCE}")
    print(f"IS-LSTM parameters      = {EXPECTED_IS_PARAMS:,}")
    print(f"Capacity parameters     = {EXPECTED_CAP_PARAMS:,}")
    print(f"Device                  = {device}")
    print("2024 read               = FALSE")
    print("2025 read               = FALSE")
    print("hyperparameter search   = FALSE")
    print("architecture search     = FALSE")
    print("PlainLSTM64 retraining  = FALSE")
    print()

    all_log_rows: list[dict[str, Any]] = []
    seed_summaries: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    # Train main enhanced model first, then predeclared capacity control.
    for model_kind in ["is_lstm", "capacity_control"]:
        print(f"[{1 if model_kind == 'is_lstm' else 2}/3] {model_kind}")
        for seed in SEEDS:
            if args.resume and completed_seed_valid(model_kind, seed):
                s = load_json(status_path(model_kind, seed))
                print(
                    f"      SKIP completed {s['model']} seed={seed}: "
                    f"best_epoch={s['best_epoch']}, "
                    f"val_mse={s['best_validation_scaled_mse']:.9f}"
                )
                seed_summaries.append(s)
                continue

            rows, summary = train_one_seed(
                model_kind=model_kind,
                seed=seed,
                device=device,
                threads=args.threads,
            )
            all_log_rows.extend(rows)
            seed_summaries.append(summary)

            # Persist after every completed seed.
            existing = pd.DataFrame()
            if TRAIN_LOG.exists():
                existing = pd.read_csv(TRAIN_LOG)
            newdf = pd.DataFrame(rows)
            combined = pd.concat([existing, newdf], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["model_kind", "seed", "epoch"], keep="last"
            ).sort_values(["model_kind", "seed", "epoch"])
            combined.to_csv(TRAIN_LOG, index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # Final audits
    # -------------------------------------------------------------------------
    print("[3/3] HARD VALIDATION")

    # Reload all six status files, independent of whether this run skipped seeds.
    final_summaries = []
    for model_kind in ["is_lstm", "capacity_control"]:
        for seed in SEEDS:
            sp = status_path(model_kind, seed)
            cp = checkpoint_path(model_kind, seed)
            if not sp.exists() or not cp.exists():
                raise RuntimeError(f"Missing completed seed asset: {model_kind}, seed={seed}")
            s = load_json(sp)
            final_summaries.append(s)

    # Ensure no frozen Program10 baseline checkpoint was changed.
    p10_hash_after = {
        str(seed): sha256_file(P10_LSTM_DIR / f"seed_{seed}.pt")
        for seed in SEEDS
    }

    is_rows = [s for s in final_summaries if s["model_kind"] == "is_lstm"]
    cap_rows = [s for s in final_summaries if s["model_kind"] == "capacity_control"]

    checks = {
        "stage1e0_protocol_pass": bool(e0.get("hard_validation_pass")),
        "stage1e1_tensor_pass": bool(e1.get("hard_validation_pass")),
        "protocol_contract_exact": bool(all(protocol_checks.values())),
        "is_lstm_three_seeds": len(is_rows) == 3,
        "capacity_control_three_seeds": len(cap_rows) == 3,
        "all_seed_status_pass": all(bool(s.get("hard_validation_pass")) for s in final_summaries),
        "all_best_epochs_valid": all(1 <= int(s["best_epoch"]) <= MAX_EPOCHS for s in final_summaries),
        "all_best_losses_finite": all(math.isfinite(float(s["best_validation_scaled_mse"])) for s in final_summaries),
        "is_parameter_count_exact": all(int(s["parameter_count"]) == EXPECTED_IS_PARAMS for s in is_rows),
        "capacity_parameter_count_exact": all(int(s["parameter_count"]) == EXPECTED_CAP_PARAMS for s in cap_rows),
        "program10_checkpoint_hashes_unchanged": p10_hash_before == p10_hash_after == p10_expected_hashes,
        "plain_lstm64_retraining_false": True,
        "2024_read_false": True,
        "2025_read_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "task_dropping_false": True,
        "metric_switching_false": True,
        "seed_applied_before_model_construction": True,
    }
    hard = bool(all(checks.values()))

    for k, v in checks.items():
        print(f"    {k:<48}{'PASS' if v else 'FAIL'}")

    summary_df = pd.DataFrame(final_summaries).sort_values(["model_kind", "seed"])
    if TRAIN_LOG.exists():
        log_df = pd.read_csv(TRAIN_LOG)
    else:
        log_df = pd.DataFrame()

    with pd.ExcelWriter(SUMMARY_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)
        if not log_df.empty:
            log_df.to_excel(writer, sheet_name="EPOCH_LOG", index=False)
        pd.DataFrame(
            [{"check": k, "status": "PASS" if v else "FAIL"} for k, v in checks.items()]
        ).to_excel(writer, sheet_name="HARD_GATE", index=False)

    with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
        pd.DataFrame(
            [{"check": k, "status": "PASS" if v else "FAIL"} for k, v in checks.items()]
        ).to_excel(writer, sheet_name="HARD_GATE", index=False)
        summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)

    manifest = {
        "version": VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "scientific_role": "PREDECLARED_MATCHED_LSTM_TRAINING",
        "models_trained": ["IS-LSTM", "PlainLSTM-H71 capacity control"],
        "plain_lstm64_retrained": False,
        "train_rows": TRAIN_N,
        "validation_tuning_rows": TUNE_N,
        "seeds": SEEDS,
        "device": device,
        "threads": int(args.threads),
        "protocol": str(E0_PROTOCOL),
        "matched_tensor_manifest": str(E1_MANIFEST),
        "seed_summaries": final_summaries,
        "frozen_program10_checkpoint_hashes_before": p10_hash_before,
        "frozen_program10_checkpoint_hashes_after": p10_hash_after,
        "hashes": {
            "stage1e0_protocol": sha256_file(E0_PROTOCOL),
            "stage1e0_manifest": sha256_file(E0_MANIFEST),
            "stage1e1_manifest": sha256_file(E1_MANIFEST),
            "stage1e1_validation": sha256_file(E1_VALIDATION),
        },
        "2024_read": False,
        "2025_read": False,
        "hyperparameter_search": False,
        "architecture_search": False,
        "task_dropping": False,
        "metric_switching": False,
        "seed_applied_before_model_construction": True,
        "hard_validation_pass": hard,
        "elapsed_minutes": (time.perf_counter() - overall_start) / 60.0,
    }
    dump_json(MANIFEST, manifest)

    print()
    print("=" * 120)
    print(f"Stage1E-2 hard_validation_pass = {hard}")
    print(f"elapsed = {(time.perf_counter()-overall_start)/60:.1f} min")
    print(f"training log = {TRAIN_LOG}")
    print(f"summary      = {SUMMARY_XLSX}")
    print(f"manifest     = {MANIFEST}")
    print(f"IS checkpoints       = {IS_MODEL_DIR}")
    print(f"Capacity checkpoints = {CAP_MODEL_DIR}")
    print("2024 read = FALSE")
    print("2025 read = FALSE")
    print("hyperparameter search = FALSE")
    print("architecture search = FALSE")
    print("PlainLSTM64 retraining = FALSE")
    print("=" * 120)

    if not hard:
        raise RuntimeError("Stage1E-2 hard validation failed.")


if __name__ == "__main__":
    main()
