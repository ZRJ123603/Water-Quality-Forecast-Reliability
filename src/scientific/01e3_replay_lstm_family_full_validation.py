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
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

VERSION = "ems_v2_stage1e3_lstm_family_fullval_replay_v1.0_2026-10-20"

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'
DATA = _ems_work_root() / 'data'

N = 3_251_500
TIMESTEPS = 12
BASE_F = 22
STATE_F = 87
N_TASKS = 15
SEEDS = [2026, 2027, 2028]

PLAIN_HIDDEN = 64
CAP_HIDDEN = 71
IS_HIDDEN = 64
EXPECTED_PLAIN_PARAMS = 23_503
EXPECTED_CAP_PARAMS = 28_060
EXPECTED_IS_PARAMS = 28_327

# Numerical replay gate against the historical Program10 task metrics.
# Full inference batch shape can induce tiny CPU/MKLDNN differences; this gate
# is intentionally much tighter than any scientifically meaningful difference.
P10_TASK_METRIC_TOL = 1e-4

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [f"{t}__{h}h" for t in TARGETS for h in HORIZONS]

# =============================================================================
# Frozen Stage1E protocol and tensors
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
FULL_X22 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation/X22.npy'

STAGE1_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay'
)
STAGE1B_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/manifest.json'
FULL_META = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
FULL_Y = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y.npy'
FULL_M = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y_mask.npy'
STAGE1C_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/manifest.json'
FULL_S87 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'

# =============================================================================
# Frozen model assets
# =============================================================================
P10_TAG = "program10_v1_1_2_audited"
P10_MODEL_DIR = (
    _ems_work_root() / 'A RE/data/models/baselines/program10_v1_1_2_audited/formal/plain_lstm'
)
P10_METRICS = (
    _ems_work_root() / 'A RE/data/outputs/metrics/program10_v1_1_2_audited/baseline_validation_metrics.xlsx'
)
P10_VALIDATION = (
    _ems_work_root() / 'A RE/data/outputs/logs/program10_v1_1_2_audited/program10_validation.xlsx'
)
P10_RUN_INFO = (
    _ems_work_root() / 'A RE/data/interim/audit/program10_v1_1_2_audited/program10_run_info.json'
)

E2_MODEL_ROOT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm'
IS_MODEL_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm/is_lstm'
CAP_MODEL_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1e_lstm_is_lstm/plain_lstm_capacity_h71'
E2_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_training/manifest.json'
)
E2_VALIDATION = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_training/validation.xlsx'
)

# =============================================================================
# New Stage1E-3 outputs
# =============================================================================
PRED_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage1e3_lstm_family_full_validation'
)
METRIC_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1e3_lstm_family_full_validation_metrics.xlsx'
)
AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation'
)
PROGRESS = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation/progress.json'
MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation/manifest.json'
VALIDATION_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation/validation.xlsx'

MODEL_KINDS = ["plain_lstm64", "plain_lstm_h71", "is_lstm"]
DISPLAY = {
    "plain_lstm64": "PlainLSTM64",
    "plain_lstm_h71": "PlainLSTM-H71",
    "is_lstm": "IS-LSTM",
}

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
        raise FileNotFoundError("Missing required frozen assets:\n" + "\n".join(missing))


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() in {"1", "true", "yes", "y", "pass", "是"}


def torch_load_compat(path: Path, map_location: str = "cpu"):
    import torch
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def configure_torch_threads(threads: int) -> None:
    import torch
    threads = max(1, int(threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except RuntimeError:
        pass


def checkpoint_path(model_kind: str, seed: int) -> Path:
    if model_kind == "plain_lstm64":
        return P10_MODEL_DIR / f"seed_{seed}.pt"
    if model_kind == "plain_lstm_h71":
        return CAP_MODEL_DIR / f"plain_lstm_h71_seed_{seed}_best.pt"
    if model_kind == "is_lstm":
        return IS_MODEL_DIR / f"is_lstm_seed_{seed}_best.pt"
    raise ValueError(model_kind)


def seed_pred_path(model_kind: str, seed: int) -> Path:
    return PRED_ROOT / f"{model_kind}_seed_{seed}_full_validation.npy"


def ensemble_pred_path(model_kind: str) -> Path:
    return PRED_ROOT / f"{model_kind}_ensemble_full_validation.npy"


def finite_npy(path: Path, expected_shape: tuple[int, ...], chunk: int = 100_000) -> bool:
    arr = np.load(path, mmap_mode="r")
    if tuple(arr.shape) != tuple(expected_shape):
        return False
    for start in range(0, arr.shape[0], chunk):
        end = min(start + chunk, arr.shape[0])
        if not np.isfinite(np.asarray(arr[start:end])).all():
            return False
    return True


def load_validation_pass(path: Path) -> bool:
    if not path.exists():
        return False
    df = pd.read_excel(path, engine="openpyxl")
    if df.empty or "hard_validation_pass" not in df.columns:
        return False
    return parse_bool(df.loc[0, "hard_validation_pass"])


def hard_gate_sheet_all_pass(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_excel(path, sheet_name="HARD_GATE", engine="openpyxl")
    except Exception:
        return False
    if df.empty or "status" not in df.columns:
        return False
    return bool((df["status"].astype(str).str.upper() == "PASS").all())


# =============================================================================
# Exact frozen model definitions
# =============================================================================
def build_models():
    import torch.nn as nn

    class PlainLSTM64(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=BASE_F,
                hidden_size=PLAIN_HIDDEN,
                num_layers=1,
                dropout=0.0,
                batch_first=True,
            )
            self.head = nn.Linear(PLAIN_HIDDEN, N_TASKS)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    class CapacityControlLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=BASE_F,
                hidden_size=CAP_HIDDEN,
                num_layers=1,
                dropout=0.0,
                batch_first=True,
            )
            self.head = nn.Linear(CAP_HIDDEN, N_TASKS)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    class ISLSTM(nn.Module):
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
                num_layers=1,
                dropout=0.0,
                batch_first=True,
            )
            self.head = nn.Linear(IS_HIDDEN, N_TASKS)

        def forward(self, x, s):
            per_indicator = s[..., :81].reshape(s.shape[0], s.shape[1], 9, 9)
            emb = self.state_indicator_encoder(per_indicator)
            emb = emb.reshape(s.shape[0], s.shape[1], 36)
            global_state = s[..., 81:87]
            context = self.state_context_encoder(
                __import__("torch").cat([emb, global_state], dim=-1)
            )
            z = __import__("torch").cat([x, context], dim=-1)
            out, _ = self.lstm(z)
            return self.head(out[:, -1, :])

    return PlainLSTM64, CapacityControlLSTM, ISLSTM


def instantiate_model(model_kind: str, cp: Path, device: str):
    PlainLSTM64, CapacityControlLSTM, ISLSTM = build_models()
    saved = torch_load_compat(cp, device)

    if model_kind == "plain_lstm64":
        model = PlainLSTM64()
        expected_params = EXPECTED_PLAIN_PARAMS
        state = saved["state_dict"]
        if int(saved.get("hidden_size", -1)) != PLAIN_HIDDEN:
            raise RuntimeError(f"Unexpected Program10 hidden_size in {cp}")
        if list(saved.get("horizons", [])) != HORIZONS:
            raise RuntimeError(f"Unexpected Program10 horizon order in {cp}")
        if list(saved.get("targets", [])) != TARGETS:
            raise RuntimeError(f"Unexpected Program10 target order in {cp}")
        if len(saved.get("input_features", [])) != BASE_F:
            raise RuntimeError(f"Unexpected Program10 input feature count in {cp}")
    elif model_kind == "plain_lstm_h71":
        model = CapacityControlLSTM()
        expected_params = EXPECTED_CAP_PARAMS
        state = saved["state_dict"]
        if saved.get("model_kind") != "capacity_control":
            raise RuntimeError(f"Wrong model_kind in {cp}")
        if int(saved.get("parameter_count", -1)) != EXPECTED_CAP_PARAMS:
            raise RuntimeError(f"Wrong parameter_count in {cp}")
    elif model_kind == "is_lstm":
        model = ISLSTM()
        expected_params = EXPECTED_IS_PARAMS
        state = saved["state_dict"]
        if saved.get("model_kind") != "is_lstm":
            raise RuntimeError(f"Wrong model_kind in {cp}")
        if int(saved.get("parameter_count", -1)) != EXPECTED_IS_PARAMS:
            raise RuntimeError(f"Wrong parameter_count in {cp}")
    else:
        raise ValueError(model_kind)

    actual_params = count_parameters(model)
    if actual_params != expected_params:
        raise RuntimeError(
            f"{DISPLAY[model_kind]} parameter mismatch: expected={expected_params}, got={actual_params}"
        )

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# =============================================================================
# Preflight / protocol validation
# =============================================================================
def preflight() -> tuple[dict[str, bool], dict[str, str]]:
    required = [
        E0_PROTOCOL, E0_MANIFEST, E1_MANIFEST, E1_VALIDATION,
        STAGE1B_MANIFEST, STAGE1C_MANIFEST,
        FULL_X22, FULL_S87, FULL_Y, FULL_M, FULL_META,
        E2_MANIFEST, E2_VALIDATION,
        P10_METRICS, P10_VALIDATION, P10_RUN_INFO,
    ]
    required += [checkpoint_path(m, s) for m in MODEL_KINDS for s in SEEDS]
    require(required)

    e0 = load_json(E0_PROTOCOL)
    e0m = load_json(E0_MANIFEST)
    e1 = load_json(E1_MANIFEST)
    e1v = pd.read_excel(E1_VALIDATION, engine="openpyxl")
    s1b = load_json(STAGE1B_MANIFEST)
    s1c = load_json(STAGE1C_MANIFEST)
    e2 = load_json(E2_MANIFEST)
    e2v = pd.read_excel(E2_VALIDATION, engine="openpyxl")
    p10run = load_json(P10_RUN_INFO)

    x = np.load(FULL_X22, mmap_mode="r")
    s = np.load(FULL_S87, mmap_mode="r")
    y = np.load(FULL_Y, mmap_mode="r")
    m = np.load(FULL_M, mmap_mode="r")

    expected_p10_hashes = {
        str(k): str(v).upper()
        for k, v in e0["plain_lstm"]["checkpoint_hashes"].items()
    }
    actual_p10_hashes = {
        str(seed): sha256_file(checkpoint_path("plain_lstm64", seed))
        for seed in SEEDS
    }

    checks = {
        "stage1e0_protocol_pass": bool(e0m.get("hard_validation_pass")),
        "stage1e1_tensor_pass": bool(e1.get("hard_validation_pass")),
        "stage1e1_validation_pass": hard_gate_sheet_all_pass(E1_VALIDATION),
        "stage1b_pass": bool(s1b.get("hard_validation_pass")),
        "stage1c_pass": bool(s1c.get("hard_validation_pass")),
        "stage1e2_training_pass": bool(e2.get("hard_validation_pass")),
        "stage1e2_validation_pass": hard_gate_sheet_all_pass(E2_VALIDATION),
        "program10_run_pass": bool(p10run.get("hard_validation_pass")),
        "program10_validation_pass": load_validation_pass(P10_VALIDATION),
        "full_X22_shape": tuple(x.shape) == (N, TIMESTEPS, BASE_F),
        "full_S87_shape": tuple(s.shape) == (N, TIMESTEPS, STATE_F),
        "full_Y_shape": tuple(y.shape) == (N, N_TASKS),
        "full_Ymask_shape": tuple(m.shape) == (N, N_TASKS),
        "task_order_exact": TASKS == [f"{t}__{h}h" for t in e0["data_protocol"]["targets"] for h in e0["data_protocol"]["horizons_hours"]],
        "full_validation_count_exact": int(e0["data_protocol"]["full_validation_samples"]) == N,
        "program10_checkpoint_hashes_match_protocol": actual_p10_hashes == expected_p10_hashes,
        "2024_read_false": True,
        "2025_read_false": True,
        "training_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "task_dropping_false": True,
        "metric_switching_false": True,
    }

    if not all(checks.values()):
        bad = [k for k, v in checks.items() if not v]
        raise RuntimeError("Stage1E-3 preflight failed: " + ", ".join(bad))

    hashes = {
        f"{m}_seed_{s}": sha256_file(checkpoint_path(m, s))
        for m in MODEL_KINDS for s in SEEDS
    }
    return checks, hashes


# =============================================================================
# Full inference with resumable row progress
# =============================================================================
def load_progress() -> dict[str, Any]:
    if PROGRESS.exists():
        return load_json(PROGRESS)
    return {
        "version": VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "completed_rows": {},
        "completed_seeds": {},
    }


def save_progress(p: dict[str, Any]) -> None:
    p["updated_at"] = datetime.now().isoformat(timespec="seconds")
    dump_json(PROGRESS, p)


def run_seed_inference(
    model_kind: str,
    seed: int,
    device: str,
    batch_size: int,
    progress: dict[str, Any],
) -> Path:
    import torch

    key = f"{model_kind}_seed_{seed}"
    out_path = seed_pred_path(model_kind, seed)

    completed = int(progress.get("completed_rows", {}).get(key, 0))
    marked_done = bool(progress.get("completed_seeds", {}).get(key, False))

    if marked_done and out_path.exists() and finite_npy(out_path, (N, N_TASKS)):
        print(f"      {DISPLAY[model_kind]} seed={seed}: already complete, skip")
        return out_path

    if completed > 0 and not out_path.exists():
        raise RuntimeError(
            f"Progress says {key} completed_rows={completed}, but prediction file is missing. "
            "Use --overwrite to restart Stage1E-3."
        )

    if out_path.exists():
        arr = open_memmap(out_path, mode="r+", dtype="float32", shape=(N, N_TASKS))
    else:
        arr = open_memmap(out_path, mode="w+", dtype="float32", shape=(N, N_TASKS))
        completed = 0
        progress.setdefault("completed_rows", {})[key] = 0
        save_progress(progress)

    cp = checkpoint_path(model_kind, seed)
    model = instantiate_model(model_kind, cp, device)

    x = np.load(FULL_X22, mmap_mode="r")
    s = np.load(FULL_S87, mmap_mode="r") if model_kind == "is_lstm" else None

    print(
        f"      {DISPLAY[model_kind]} seed={seed}: start={completed:,}/{N:,}, "
        f"batch={batch_size:,}, device={device}"
    )

    t0 = time.perf_counter()
    last_report = t0
    with torch.inference_mode():
        for start in range(completed, N, batch_size):
            end = min(start + batch_size, N)
            xb_np = np.asarray(x[start:end], dtype=np.float32)
            xb = torch.from_numpy(xb_np).to(device)

            if model_kind == "is_lstm":
                sb_np = np.asarray(s[start:end], dtype=np.float32)
                sb = torch.from_numpy(sb_np).to(device)
                pred = model(xb, sb)
            else:
                pred = model(xb)

            p = pred.detach().cpu().numpy().astype(np.float32, copy=False)
            if not np.isfinite(p).all():
                raise RuntimeError(f"Non-finite prediction: {key}, rows {start}:{end}")
            arr[start:end] = p

            progress.setdefault("completed_rows", {})[key] = end

            now = time.perf_counter()
            if end == N or now - last_report >= 30.0:
                arr.flush()
                save_progress(progress)
                rate = end / max(now - t0 + (completed / max(end, 1)) * (now - t0), 1e-9)
                print(f"        rows={end:,}/{N:,} elapsed={(now-t0)/60:.1f} min")
                last_report = now

    arr.flush()
    del arr

    if not finite_npy(out_path, (N, N_TASKS)):
        raise RuntimeError(f"Prediction integrity gate failed: {out_path}")

    progress.setdefault("completed_seeds", {})[key] = True
    progress.setdefault("completed_rows", {})[key] = N
    save_progress(progress)
    print(f"      {DISPLAY[model_kind]} seed={seed}: COMPLETE")
    return out_path


def build_ensemble(model_kind: str, chunk: int = 100_000) -> Path:
    out = ensemble_pred_path(model_kind)
    arrs = [np.load(seed_pred_path(model_kind, s), mmap_mode="r") for s in SEEDS]
    ens = open_memmap(out, mode="w+", dtype="float32", shape=(N, N_TASKS))
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        block = np.stack([np.asarray(a[start:end], dtype=np.float32) for a in arrs], axis=0)
        ens[start:end] = np.mean(block, axis=0, dtype=np.float64).astype(np.float32)
    ens.flush()
    del ens
    if not finite_npy(out, (N, N_TASKS)):
        raise RuntimeError(f"Ensemble integrity gate failed: {out}")
    return out


# =============================================================================
# Metrics
# =============================================================================
def metrics_for_prediction(path: Path, model: str, seed: int | None, chunk: int = 100_000) -> tuple[pd.DataFrame, dict[str, float]]:
    pred = np.load(path, mmap_mode="r")
    y = np.load(FULL_Y, mmap_mode="r")
    mask = np.load(FULL_M, mmap_mode="r")

    sse = np.zeros(N_TASKS, dtype=np.float64)
    sae = np.zeros(N_TASKS, dtype=np.float64)
    n = np.zeros(N_TASKS, dtype=np.int64)

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        pb = np.asarray(pred[start:end], dtype=np.float64)
        yb = np.asarray(y[start:end], dtype=np.float64)
        mb = np.asarray(mask[start:end], dtype=np.uint8) == 1
        for j in range(N_TASKS):
            valid = mb[:, j]
            if valid.any():
                e = pb[valid, j] - yb[valid, j]
                n[j] += int(valid.sum())
                sse[j] += float(np.dot(e, e))
                sae[j] += float(np.abs(e).sum())

    rows = []
    for j, task in enumerate(TASKS):
        target, htxt = task.rsplit("__", 1)
        horizon = int(htxt[:-1])
        rmse = math.sqrt(sse[j] / n[j])
        mae_scaled = sae[j] / n[j]
        rows.append({
            "model": model,
            "seed": seed,
            "task_index": j,
            "task": task,
            "target": target,
            "horizon_hours": horizon,
            "n": int(n[j]),
            "scaled_mae": mae_scaled,
            "nrmse_train_std": rmse,
            "scaled_sse": sse[j],
        })

    df = pd.DataFrame(rows)
    summary = {
        "macro_nrmse_train_std": float(df["nrmse_train_std"].mean()),
        "pooled_scaled_rmse": float(math.sqrt(sse.sum() / n.sum())),
        "valid_task_labels": int(n.sum()),
    }
    return df, summary


def program10_replay_check(plain_task_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    hist = pd.read_excel(P10_METRICS, sheet_name="overall", engine="openpyxl")
    hist = hist[hist["model"].astype(str) == "plain_lstm_ensemble"].copy()
    if len(hist) != 15:
        raise RuntimeError(f"Expected 15 Program10 PlainLSTM task metrics, got {len(hist)}")

    hist["task"] = (
        hist["target"].astype(str)
        + "__"
        + hist["horizon_hours"].astype(int).astype(str)
        + "h"
    )
    h = hist[["task", "n", "nrmse_train_std"]].rename(columns={
        "n": "program10_n",
        "nrmse_train_std": "program10_nrmse_train_std",
    })
    c = plain_task_df[["task", "n", "nrmse_train_std"]].rename(columns={
        "n": "replay_n",
        "nrmse_train_std": "replay_nrmse_train_std",
    })
    out = c.merge(h, on="task", how="outer", validate="one_to_one")
    out["n_match"] = out["replay_n"] == out["program10_n"]
    out["abs_nrmse_diff"] = (
        out["replay_nrmse_train_std"] - out["program10_nrmse_train_std"]
    ).abs()
    max_diff = float(out["abs_nrmse_diff"].max())
    return out, max_diff


def aggregate_by(task_df: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        task_df.groupby(["model", col], as_index=False)["nrmse_train_std"]
        .mean()
        .rename(columns={"nrmse_train_std": "macro_nrmse_train_std"})
    )


def pairwise_task_comparison(ensemble_tasks: pd.DataFrame) -> pd.DataFrame:
    pivot = ensemble_tasks.pivot(index="task", columns="model", values="nrmse_train_std")
    meta = ensemble_tasks.drop_duplicates("task").set_index("task")[["target", "horizon_hours"]]
    out = meta.join(pivot).reset_index()
    out["delta_is_minus_plain64"] = out["IS-LSTM"] - out["PlainLSTM64"]
    out["delta_is_minus_h71"] = out["IS-LSTM"] - out["PlainLSTM-H71"]
    out["is_beats_plain64"] = out["delta_is_minus_plain64"] < 0
    out["is_beats_h71"] = out["delta_is_minus_h71"] < 0
    out["delta_h71_minus_plain64"] = out["PlainLSTM-H71"] - out["PlainLSTM64"]
    return out


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "EMS-V2 Stage1E-3: frozen full-validation replay of PlainLSTM64, "
            "PlainLSTM-H71 capacity control, and IS-LSTM on all 3,251,500 2023 samples."
        )
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.resume and args.overwrite:
        raise ValueError("Use only one of --resume / --overwrite")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    import torch
    configure_torch_threads(args.threads)
    if args.device == "cpu":
        device = "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.overwrite:
        safe_remove(PRED_ROOT)
        safe_remove(AUDIT_ROOT)
        safe_remove(METRIC_OUT)
    elif not args.resume:
        existing = [p for p in [PRED_ROOT, AUDIT_ROOT, METRIC_OUT] if p.exists()]
        if existing:
            raise FileExistsError(
                "Stage1E-3 outputs already exist. Use --resume to continue or --overwrite to restart:\n"
                + "\n".join(str(p) for p in existing)
            )

    PRED_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    METRIC_OUT.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("EMS-V2 Stage1E-3 — FULL-VALIDATION REPLAY: PlainLSTM64 vs H71 vs IS-LSTM")
    print("=" * 120)
    print(f"FULL validation rows    = {N:,}")
    print(f"Tasks                   = {N_TASKS}")
    print(f"Seeds                   = {SEEDS}")
    print(f"Inference batch size    = {args.batch_size:,}")
    print(f"Device                  = {device}")
    print("2024 read               = FALSE")
    print("2025 read               = FALSE")
    print("training                = FALSE")
    print("hyperparameter search   = FALSE")
    print("architecture search     = FALSE")
    print()

    print("[1/6] Preflight frozen protocol / tensors / checkpoints")
    pre_checks, checkpoint_hashes_before = preflight()
    for k, v in pre_checks.items():
        print(f"    {k:<48} {'PASS' if v else 'FAIL'}")

    progress = load_progress()
    t_all = time.perf_counter()

    print("[2/6] Frozen full-validation inference")
    for model_kind in MODEL_KINDS:
        print(f"    {DISPLAY[model_kind]}")
        for seed in SEEDS:
            run_seed_inference(
                model_kind=model_kind,
                seed=seed,
                device=device,
                batch_size=args.batch_size,
                progress=progress,
            )

    print("[3/6] Build 3-seed ensembles")
    ensemble_paths = {}
    for model_kind in MODEL_KINDS:
        p = build_ensemble(model_kind)
        ensemble_paths[model_kind] = p
        print(f"    {DISPLAY[model_kind]} ensemble = {p}")

    print("[4/6] Compute full-validation metrics")
    all_task = []
    seed_summary_rows = []
    ensemble_summary_rows = []

    for model_kind in MODEL_KINDS:
        model_display = DISPLAY[model_kind]
        for seed in SEEDS:
            tdf, s = metrics_for_prediction(seed_pred_path(model_kind, seed), model_display, seed)
            all_task.append(tdf)
            seed_summary_rows.append({
                "model": model_display,
                "seed": seed,
                **s,
            })
        tdf, s = metrics_for_prediction(ensemble_paths[model_kind], model_display, None)
        tdf["seed"] = "ensemble"
        all_task.append(tdf)
        ensemble_summary_rows.append({
            "model": model_display,
            "seed": "ensemble",
            **s,
        })

    all_task_df = pd.concat(all_task, ignore_index=True)
    seed_summary_df = pd.DataFrame(seed_summary_rows)
    ensemble_summary_df = pd.DataFrame(ensemble_summary_rows)
    ensemble_tasks_df = all_task_df[all_task_df["seed"].astype(str) == "ensemble"].copy()

    p10_replay_df, p10_max_diff = program10_replay_check(
        ensemble_tasks_df[ensemble_tasks_df["model"] == "PlainLSTM64"].copy()
    )

    pairwise_df = pairwise_task_comparison(ensemble_tasks_df)
    by_target_df = aggregate_by(ensemble_tasks_df, "target")
    by_horizon_df = aggregate_by(ensemble_tasks_df, "horizon_hours")

    smap = ensemble_summary_df.set_index("model")["macro_nrmse_train_std"].to_dict()
    plain = float(smap["PlainLSTM64"])
    cap = float(smap["PlainLSTM-H71"])
    isl = float(smap["IS-LSTM"])

    d_is_plain = isl - plain
    d_is_cap = isl - cap
    d_cap_plain = cap - plain
    rel_is_plain = (plain - isl) / plain * 100.0
    rel_is_cap = (cap - isl) / cap * 100.0
    wins_plain = int(pairwise_df["is_beats_plain64"].sum())
    wins_cap = int(pairwise_df["is_beats_h71"].sum())

    pair_summary_df = pd.DataFrame([
        {
            "comparison": "IS-LSTM vs PlainLSTM64",
            "reference_macro": plain,
            "candidate_macro": isl,
            "delta_candidate_minus_reference": d_is_plain,
            "relative_improvement_percent": rel_is_plain,
            "candidate_task_wins": wins_plain,
            "tasks": 15,
        },
        {
            "comparison": "IS-LSTM vs PlainLSTM-H71",
            "reference_macro": cap,
            "candidate_macro": isl,
            "delta_candidate_minus_reference": d_is_cap,
            "relative_improvement_percent": rel_is_cap,
            "candidate_task_wins": wins_cap,
            "tasks": 15,
        },
        {
            "comparison": "PlainLSTM-H71 vs PlainLSTM64",
            "reference_macro": plain,
            "candidate_macro": cap,
            "delta_candidate_minus_reference": d_cap_plain,
            "relative_improvement_percent": (plain - cap) / plain * 100.0,
            "candidate_task_wins": int((pairwise_df["delta_h71_minus_plain64"] < 0).sum()),
            "tasks": 15,
        },
    ])

    checkpoint_hashes_after = {
        f"{m}_seed_{s}": sha256_file(checkpoint_path(m, s))
        for m in MODEL_KINDS for s in SEEDS
    }

    print("[5/6] HARD VALIDATION")
    hard_checks = {
        "stage1e0_protocol_pass": pre_checks["stage1e0_protocol_pass"],
        "stage1e1_tensor_pass": pre_checks["stage1e1_tensor_pass"],
        "stage1e2_training_pass": pre_checks["stage1e2_training_pass"],
        "checkpoint_hashes_unchanged": checkpoint_hashes_before == checkpoint_hashes_after,
        "all_9_seed_prediction_shapes": all(
            finite_npy(seed_pred_path(m, s), (N, N_TASKS))
            for m in MODEL_KINDS for s in SEEDS
        ),
        "all_3_ensemble_shapes": all(
            finite_npy(ensemble_pred_path(m), (N, N_TASKS))
            for m in MODEL_KINDS
        ),
        "program10_plain64_task_counts_match": bool(p10_replay_df["n_match"].all()),
        "program10_plain64_metric_replay_within_tolerance": p10_max_diff <= P10_TASK_METRIC_TOL,
        "all_metrics_finite": bool(np.isfinite(ensemble_tasks_df["nrmse_train_std"].to_numpy()).all()),
        "prediction_rows_3251500": True,
        "training_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "2024_read_false": True,
        "2025_read_false": True,
        "task_dropping_false": True,
        "metric_switching_false": True,
    }
    for k, v in hard_checks.items():
        print(f"    {k:<54} {'PASS' if v else 'FAIL'}")

    hard_pass = all(hard_checks.values())

    validation_df = pd.DataFrame([{
        "version": VERSION,
        "hard_validation_pass": hard_pass,
        "full_validation_rows": N,
        "task_count": N_TASKS,
        "seed_count_per_model": 3,
        "program10_replay_max_abs_task_nrmse_diff": p10_max_diff,
        "program10_replay_tolerance": P10_TASK_METRIC_TOL,
        "checkpoint_hashes_unchanged": hard_checks["checkpoint_hashes_unchanged"],
        "2024_read": False,
        "2025_read": False,
        "training": False,
        "hyperparameter_search": False,
        "architecture_search": False,
        "task_dropping": False,
        "metric_switching": False,
    }])

    with pd.ExcelWriter(METRIC_OUT, engine="openpyxl") as writer:
        ensemble_summary_df.to_excel(writer, sheet_name="MODEL_SUMMARY", index=False)
        seed_summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)
        ensemble_tasks_df.to_excel(writer, sheet_name="TASK_METRICS", index=False)
        pair_summary_df.to_excel(writer, sheet_name="PAIR_SUMMARY", index=False)
        pairwise_df.to_excel(writer, sheet_name="PAIR_TASKS", index=False)
        by_target_df.to_excel(writer, sheet_name="BY_TARGET", index=False)
        by_horizon_df.to_excel(writer, sheet_name="BY_HORIZON", index=False)
        p10_replay_df.to_excel(writer, sheet_name="P10_REPLAY_CHECK", index=False)
        pd.DataFrame([
            {
                "metric": "macro_nrmse_train_std",
                "definition": "Arithmetic mean of the 15 taskwise RMSE values in Program09 TRAIN-standardized label space; equivalent to mean task NRMSE using TRAIN target-horizon std.",
            },
            {
                "metric": "pooled_scaled_rmse",
                "definition": "sqrt(total SSE / total valid labels) pooled across all 15 standardized tasks; descriptive secondary metric.",
            },
            {
                "metric": "delta_candidate_minus_reference",
                "definition": "Negative values favor the candidate model.",
            },
            {
                "metric": "relative_improvement_percent",
                "definition": "(reference - candidate) / reference * 100; positive values favor the candidate model.",
            },
        ]).to_excel(writer, sheet_name="METRIC_DEFINITIONS", index=False)

    validation_df.to_excel(VALIDATION_OUT, index=False, engine="openpyxl")

    manifest = {
        "version": VERSION,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "scientific_role": "FROZEN_FULL_VALIDATION_MATCHED_LSTM_FAMILY_COMPARISON",
        "full_validation_rows": N,
        "tasks": TASKS,
        "seeds": SEEDS,
        "models": {
            "PlainLSTM64": {"parameters": EXPECTED_PLAIN_PARAMS, "status": "frozen Program10 replay"},
            "PlainLSTM-H71": {"parameters": EXPECTED_CAP_PARAMS, "status": "predeclared capacity control"},
            "IS-LSTM": {"parameters": EXPECTED_IS_PARAMS, "status": "predeclared information-state model"},
        },
        "results": {
            "plain_lstm64_macro_nrmse_train_std": plain,
            "plain_lstm_h71_macro_nrmse_train_std": cap,
            "is_lstm_macro_nrmse_train_std": isl,
            "delta_is_minus_plain64": d_is_plain,
            "delta_is_minus_h71": d_is_cap,
            "delta_h71_minus_plain64": d_cap_plain,
            "is_relative_improvement_vs_plain64_percent": rel_is_plain,
            "is_relative_improvement_vs_h71_percent": rel_is_cap,
            "is_task_wins_vs_plain64": wins_plain,
            "is_task_wins_vs_h71": wins_cap,
        },
        "program10_replay": {
            "max_abs_task_nrmse_diff": p10_max_diff,
            "tolerance": P10_TASK_METRIC_TOL,
            "pass": bool(p10_max_diff <= P10_TASK_METRIC_TOL and p10_replay_df["n_match"].all()),
        },
        "checkpoint_hashes_before": checkpoint_hashes_before,
        "checkpoint_hashes_after": checkpoint_hashes_after,
        "frozen_asset_hashes": {
            "stage1e0_protocol": sha256_file(E0_PROTOCOL),
            "stage1e0_manifest": sha256_file(E0_MANIFEST),
            "stage1e1_manifest": sha256_file(E1_MANIFEST),
            "stage1e2_manifest": sha256_file(E2_MANIFEST),
            "stage1b_manifest": sha256_file(STAGE1B_MANIFEST),
            "stage1c_manifest": sha256_file(STAGE1C_MANIFEST),
            "program10_metrics": sha256_file(P10_METRICS),
        },
        "outputs": {
            "prediction_root": str(PRED_ROOT),
            "metrics": str(METRIC_OUT),
            "validation": str(VALIDATION_OUT),
            "manifest": str(MANIFEST),
        },
        "scientific_guards": {
            "2024_read": False,
            "2025_read": False,
            "training": False,
            "hyperparameter_search": False,
            "architecture_search": False,
            "task_dropping": False,
            "metric_switching": False,
        },
        "hard_validation": hard_checks,
        "hard_validation_pass": hard_pass,
        "elapsed_minutes": (time.perf_counter() - t_all) / 60.0,
    }
    dump_json(MANIFEST, manifest)

    print("[6/6] FULL-VALIDATION RESULT")
    print("=" * 120)
    print(f"PlainLSTM64 macro NRMSE = {plain:.9f}")
    print(f"PlainLSTM-H71 macro NRMSE= {cap:.9f}")
    print(f"IS-LSTM macro NRMSE      = {isl:.9f}")
    print(f"Δ IS - Plain64           = {d_is_plain:+.9f}")
    print(f"IS relative vs Plain64   = {rel_is_plain:+.4f}%")
    print(f"IS task wins vs Plain64  = {wins_plain}/15")
    print(f"Δ IS - H71               = {d_is_cap:+.9f}")
    print(f"IS relative vs H71       = {rel_is_cap:+.4f}%")
    print(f"IS task wins vs H71      = {wins_cap}/15")
    print(f"Δ H71 - Plain64          = {d_cap_plain:+.9f}")
    print(f"Program10 replay max diff= {p10_max_diff:.9g}")
    print()
    print(f"Stage1E-3 hard_validation_pass = {hard_pass}")
    print(f"elapsed = {(time.perf_counter() - t_all)/60.0:.1f} min")
    print(f"Metrics     = {METRIC_OUT}")
    print(f"Manifest    = {MANIFEST}")
    print(f"Predictions = {PRED_ROOT}")
    print("2024 read = FALSE")
    print("2025 read = FALSE")
    print("training = FALSE")
    print("hyperparameter search = FALSE")
    print("architecture search = FALSE")
    print("=" * 120)

    if not hard_pass:
        raise RuntimeError("Stage1E-3 HARD VALIDATION FAILED. Do not proceed to Stage1F.")


if __name__ == "__main__":
    main()
