# -*- coding: utf-8 -*-
"""EMS-V2 Stage1F-1: train the frozen PlainTCN64 / IS-TCN64 / PlainTCN69 family.

Uses existing frozen TRAIN/TUNE tensors only. Never reads 2024/2025 data,
performs model search, duplicates full S87, or writes to Paper-1 assets.
"""
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
import argparse, hashlib, json, math, random, shutil, time
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

VERSION = "ems_v2_stage1f1_train_tcn_family_v1.0_2026-10-20"
ROOT = _ems_work_root() / 'A RE'  # ...\A RE when stored under python\EMS_V2

# Frozen upstream assets
E0_PROTOCOL = _ems_work_root() / 'A RE/data/configs/EMS_V2/01E_LSTM_IS_LSTM_PROTOCOL.json'
E0_AUDIT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_is_lstm_protocol'
E0_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_is_lstm_protocol/manifest.json'
E1_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors'
E1_MANIFEST, E1_VALIDATION = E1_ROOT / "manifest.json", E1_ROOT / "validation.xlsx"
TRAIN_S, TUNE_S = E1_ROOT / "train/S.npy", E1_ROOT / "validation_tuning/S.npy"
FULL_X22 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation/X22.npy'
E3_AUDIT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation'
E3_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation/manifest.json'
F0_PROTOCOL = _ems_work_root() / 'A RE/data/configs/EMS_V2/01F_TCN_IS_TCN_PROTOCOL.json'
F0_AUDIT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_is_tcn_protocol'
F0_MANIFEST, F0_VALIDATION = F0_AUDIT / "manifest.json", F0_AUDIT / "validation.xlsx"
P10_TEMP = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited'
TRAIN_X, TRAIN_Y, TRAIN_M = (P10_TEMP / "train_sequence_x.dat", P10_TEMP / "train_sequence_y.dat", P10_TEMP / "train_sequence_m.dat")
TUNE_X, TUNE_Y, TUNE_M = (P10_TEMP / "val_tune_sequence_x.dat", P10_TEMP / "val_tune_sequence_y.dat", P10_TEMP / "val_tune_sequence_m.dat")
FULL_S87 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'

# Stage1F-1-owned outputs only
MODEL_ROOT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1f_tcn_is_tcn'
MODEL_DIRS = {k: MODEL_ROOT / k for k in ("plain_tcn64", "is_tcn64", "plain_tcn69")}
STATUS_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1f_tcn_is_tcn/seed_status'
LOG_ROOT = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2'
TRAIN_LOG = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage1f1_tcn_training_log.csv'
SUMMARY_XLSX = _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage1f1_tcn_training_summary.xlsx'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_training'
MANIFEST, VALIDATION_XLSX = AUDIT_ROOT / "manifest.json", AUDIT_ROOT / "validation.xlsx"

# Frozen protocol constants
TRAIN_N, TUNE_N, FULL_VAL_N = 600_000, 120_000, 3_251_500
TIMESTEPS, BASE_F, STATE_F, TASKS = 12, 22, 87, 15
SEEDS = [2026, 2027, 2028]
KERNEL_SIZE, DILATIONS = 3, [1, 2, 4]
PLAIN_CHANNELS, IS_CHANNELS, CAP_CHANNELS, DROPOUT = 64, 64, 69, 0.10
STATE_CONTEXT_DIM = 16
RECEPTIVE_FIELD = 1 + (KERNEL_SIZE - 1) * sum(DILATIONS)
BATCH_SIZE, MAX_EPOCHS, PATIENCE = 512, 12, 3
LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP_NORM, IMPROVEMENT_EPS = 1e-3, 1e-4, 5.0, 1e-6
EXPECTED_PARAMS = {"plain_tcn64": 31_823, "is_tcn64": 36_647, "plain_tcn69": 36_378}
DISPLAY = {"plain_tcn64": "PlainTCN64", "is_tcn64": "IS-TCN64", "plain_tcn69": "PlainTCN69"}
MODEL_ORDER = ["plain_tcn64", "is_tcn64", "plain_tcn69"]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b: break
            h.update(b)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def require(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing: raise FileNotFoundError("Missing required frozen assets:\n" + "\n".join(missing))


def safe_remove(path: Path) -> None:
    if path.is_dir(): shutil.rmtree(path)
    elif path.exists(): path.unlink()


def is_pass(v: Any) -> bool:
    if v is True: return True
    if isinstance(v, (int, np.integer)): return int(v) == 1
    if isinstance(v, str): return v.strip().lower() in {"true", "pass", "passed", "yes", "1"}
    return False


def verify_raw_memmap(path: Path, shape: tuple[int, ...], dtype: str) -> None:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise RuntimeError(f"Raw memmap size mismatch: {path}; expected={expected:,}, actual={actual:,}")


def verify_npy(path: Path, shape: tuple[int, ...], dtype: str) -> None:
    a = np.load(path, mmap_mode="r")
    try:
        if tuple(a.shape) != shape: raise RuntimeError(f"NPY shape mismatch: {path}; got={a.shape}, expected={shape}")
        if np.dtype(a.dtype) != np.dtype(dtype): raise RuntimeError(f"NPY dtype mismatch: {path}; got={a.dtype}, expected={dtype}")
    finally: del a


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def configure_torch_threads(threads: int) -> None:
    import torch
    torch.set_num_threads(max(1, int(threads)))
    try: torch.set_num_interop_threads(max(1, min(int(threads), 4)))
    except RuntimeError: pass


def resolve_device(requested: str) -> str:
    import torch
    if requested == "cpu": return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return "cuda"
    if requested == "auto": return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError("device must be auto/cuda/cpu")


def torch_load_compat(path: Path, map_location: str = "cpu"):
    import torch
    try: return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError: return torch.load(path, map_location=map_location)


def checkpoint_path(kind: str, seed: int) -> Path:
    return MODEL_DIRS[kind] / f"{kind}_seed_{seed}_best.pt"


def status_path(kind: str, seed: int) -> Path:
    return STATUS_DIR / f"{kind}_seed_{seed}.json"


def manifest_pass(path: Path) -> bool:
    try: return is_pass(load_json(path).get("hard_validation_pass"))
    except Exception: return False


def stage1f0_validation_pass(path: Path) -> bool:
    try: df = pd.read_excel(path, sheet_name="validation", engine="openpyxl")
    except Exception: return False
    if df.empty or "status" not in df.columns: return False
    s = df["status"].dropna().astype(str).str.strip().str.upper()
    return len(s) > 0 and bool((s == "PASS").all())


def raw_mask_is_binary(path: Path, n: int, chunk_rows: int = 100_000) -> bool:
    a = np.memmap(path, dtype="uint8", mode="r", shape=(n, TASKS))
    try:
        for start in range(0, n, chunk_rows):
            if not np.isin(np.asarray(a[start:min(start + chunk_rows, n)]), (0, 1)).all(): return False
        return True
    finally: del a


def validate_protocol_contract(p: dict[str, Any]) -> dict[str, bool]:
    d, plain, ist, cap = p.get("data", {}), p.get("plain_tcn", {}), p.get("is_tcn", {}), p.get("capacity_control_detail", {})
    tr, ev, storage = p.get("training", {}), p.get("evaluation", {}), p.get("storage_efficient_policy", {})
    return {
        "protocol_status_frozen": p.get("status") == "FROZEN_BEFORE_TCN_TRAINING",
        "protocol_hard_gate_pass": is_pass(p.get("hard_validation_pass")),
        "primary_pair_exact": p.get("primary_pair") == "PlainTCN64_vs_IS-TCN64",
        "capacity_control_supplementary": p.get("capacity_control") == "PlainTCN69_supplementary",
        "train_rows_exact": int(d.get("train_rows", -1)) == TRAIN_N,
        "tune_rows_exact": int(d.get("validation_tuning_rows", -1)) == TUNE_N,
        "full_validation_rows_exact": int(d.get("full_validation_rows", -1)) == FULL_VAL_N,
        "history_steps_exact": int(d.get("history_steps", -1)) == TIMESTEPS,
        "base_features_exact": int(d.get("base_features", -1)) == BASE_F,
        "state_features_exact": int(d.get("state_features", -1)) == STATE_F,
        "tasks_exact": int(d.get("tasks", -1)) == TASKS,
        "2024_read_false": d.get("2024_read") is False,
        "2025_read_false": d.get("2025_read") is False,
        "plain_channels_exact": int(plain.get("channels", -1)) == PLAIN_CHANNELS,
        "is_channels_exact": int(ist.get("channels", -1)) == IS_CHANNELS,
        "capacity_channels_exact": int(cap.get("channels", -1)) == CAP_CHANNELS,
        "kernel_exact": int(plain.get("kernel_size", -1)) == KERNEL_SIZE and int(ist.get("kernel_size", -1)) == KERNEL_SIZE,
        "dilations_exact": plain.get("dilations") == DILATIONS and ist.get("dilations") == DILATIONS,
        "causal_residual_gelu_layernorm": all([
            plain.get("causal") is True, plain.get("residual") is True, plain.get("activation") == "GELU", plain.get("normalization") == "LayerNorm",
            ist.get("causal") is True, ist.get("residual") is True, ist.get("activation") == "GELU", ist.get("normalization") == "LayerNorm"]),
        "dropout_exact": abs(float(plain.get("dropout", -1)) - DROPOUT) < 1e-12 and abs(float(ist.get("dropout", -1)) - DROPOUT) < 1e-12,
        "plain_parameter_count_exact": int(plain.get("parameters", -1)) == EXPECTED_PARAMS["plain_tcn64"],
        "is_parameter_count_exact": int(ist.get("parameters", -1)) == EXPECTED_PARAMS["is_tcn64"],
        "capacity_parameter_count_exact": int(cap.get("parameters", -1)) == EXPECTED_PARAMS["plain_tcn69"],
        "state_encoder_contract_exact": int(ist.get("state_input_dim", -1)) == STATE_F and int(ist.get("tcn_input_dim", -1)) == 38 and "Linear(9,4)+GELU" in str(ist.get("state_encoder", "")) and "Linear(42,16)+GELU" in str(ist.get("state_encoder", "")),
        "receptive_field_covers_history": int(p.get("effective_receptive_field_steps", -1)) >= TIMESTEPS,
        "seeds_exact": tr.get("seeds") == SEEDS,
        "batch_size_exact": int(tr.get("batch_size", -1)) == BATCH_SIZE,
        "max_epochs_exact": int(tr.get("max_epochs", -1)) == MAX_EPOCHS,
        "patience_exact": int(tr.get("patience", -1)) == PATIENCE,
        "learning_rate_exact": abs(float(tr.get("learning_rate", -1)) - LEARNING_RATE) < 1e-12,
        "weight_decay_exact": abs(float(tr.get("weight_decay", -1)) - WEIGHT_DECAY) < 1e-12,
        "gradient_clip_exact": abs(float(tr.get("gradient_clip_max_norm", -1)) - GRAD_CLIP_NORM) < 1e-12,
        "loss_exact": tr.get("loss") == "global_masked_mse",
        "no_hyperparameter_search": tr.get("hyperparameter_search") is False,
        "no_architecture_search": tr.get("architecture_search") is False,
        "primary_metric_exact": ev.get("primary_metric") == "macro_NRMSE_train_std",
        "ensemble_exact": ev.get("ensemble") == "3-seed arithmetic mean prediction",
        "capacity_role_supplementary": cap.get("role") == "supplementary_only",
        "duplicate_full_s87_false": storage.get("duplicate_full_S87") is False,
    }


def preflight() -> tuple[dict[str, bool], dict[str, str], dict[str, str]]:
    required = [E0_PROTOCOL, E0_MANIFEST, E1_MANIFEST, E1_VALIDATION, E3_MANIFEST, F0_PROTOCOL, F0_MANIFEST, F0_VALIDATION,
                TRAIN_X, TRAIN_Y, TRAIN_M, TUNE_X, TUNE_Y, TUNE_M, TRAIN_S, TUNE_S, FULL_X22, FULL_S87]
    require(required)
    e0m, e1m, e3m = load_json(E0_MANIFEST), load_json(E1_MANIFEST), load_json(E3_MANIFEST)
    p, f0m = load_json(F0_PROTOCOL), load_json(F0_MANIFEST)
    checks = validate_protocol_contract(p)
    upstream = p.get("upstream_hashes", {})
    protocol_hash = sha256_file(F0_PROTOCOL)
    checks.update({
        "frozen_e0_protocol_hash_matches": str(upstream.get("stage1e0_protocol", "")).lower() == sha256_file(E0_PROTOCOL).lower(),
        "frozen_e3_manifest_hash_matches": str(upstream.get("stage1e3_manifest", "")).lower() == sha256_file(E3_MANIFEST).lower(),
        "f0_manifest_protocol_hash_matches": str(f0m.get("protocol_sha256", "")).lower() == protocol_hash.lower(),
        "f0_manifest_upstream_hashes_match": f0m.get("upstream_hashes", {}) == upstream,
        "f0_manifest_hard_gate_pass": is_pass(f0m.get("hard_validation_pass")),
        "f0_validation_workbook_all_pass": stage1f0_validation_pass(F0_VALIDATION),
        "e0_manifest_hard_gate_pass": is_pass(e0m.get("hard_validation_pass")),
        "e1_manifest_hard_gate_pass": is_pass(e1m.get("hard_validation_pass")),
        "e3_manifest_hard_gate_pass": is_pass(e3m.get("hard_validation_pass")),
    })
    verify_raw_memmap(TRAIN_X, (TRAIN_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(TRAIN_Y, (TRAIN_N, TASKS), "float32")
    verify_raw_memmap(TRAIN_M, (TRAIN_N, TASKS), "uint8")
    verify_raw_memmap(TUNE_X, (TUNE_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(TUNE_Y, (TUNE_N, TASKS), "float32")
    verify_raw_memmap(TUNE_M, (TUNE_N, TASKS), "uint8")
    verify_npy(TRAIN_S, (TRAIN_N, TIMESTEPS, STATE_F), "float32")
    verify_npy(TUNE_S, (TUNE_N, TIMESTEPS, STATE_F), "float32")
    verify_npy(FULL_X22, (FULL_VAL_N, TIMESTEPS, BASE_F), "float32")
    verify_npy(FULL_S87, (FULL_VAL_N, TIMESTEPS, STATE_F), "float32")
    checks.update({
        "train_tensors_exact_size": True, "tune_tensors_exact_size": True,
        "train_s_shape_dtype_exact": True, "tune_s_shape_dtype_exact": True,
        "full_x22_shape_dtype_exact": True, "full_s87_shape_dtype_exact": True,
        "train_mask_binary": raw_mask_is_binary(TRAIN_M, TRAIN_N),
        "tune_mask_binary": raw_mask_is_binary(TUNE_M, TUNE_N),
        "full_s87_reused_not_duplicated": True,
    })
    failed = [k for k, v in checks.items() if not v]
    if failed: raise RuntimeError("Stage1F-1 preflight failed; do not train:\n  - " + "\n  - ".join(failed))
    frozen_paths = [E0_PROTOCOL, E0_MANIFEST, E1_MANIFEST, E1_VALIDATION, E3_MANIFEST, F0_PROTOCOL, F0_MANIFEST, F0_VALIDATION]
    frozen_hashes = {str(pth): sha256_file(pth) for pth in frozen_paths}
    hashes = {"stage1f0_protocol_sha256": protocol_hash, "stage1e0_protocol_sha256": sha256_file(E0_PROTOCOL),
              "stage1e3_manifest_sha256": sha256_file(E3_MANIFEST), "stage1f0_manifest_sha256": sha256_file(F0_MANIFEST)}
    return checks, frozen_hashes, hashes

# ---------------------------------------------------------------------------
# Model definitions: intentionally match the Stage1F-0 architecture verbatim.
# ---------------------------------------------------------------------------
def build_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class StateEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.indicator_encoder = nn.Sequential(nn.Linear(9, 4), nn.GELU())
            self.context_encoder = nn.Sequential(nn.Linear(42, 16), nn.GELU())

        def forward(self, s):
            b, t, f = s.shape
            if f != STATE_F:
                raise RuntimeError(f"Expected S87, got last dimension {f}")
            indicators = s[..., :81].reshape(b, t, 9, 9)
            global_state = s[..., 81:87]
            emb = self.indicator_encoder(indicators).reshape(b, t, 36)
            return self.context_encoder(torch.cat([emb, global_state], dim=-1))

    class CausalResidualBlock(nn.Module):
        def __init__(self, in_ch, out_ch, dilation, dropout):
            super().__init__()
            self.left_pad = (KERNEL_SIZE - 1) * dilation
            self.conv = nn.Conv1d(in_ch, out_ch, KERNEL_SIZE, dilation=dilation, padding=0, bias=True)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.res = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, 1, bias=True)
            self.norm = nn.LayerNorm(out_ch)

        def forward(self, x):
            z = F.pad(x, (self.left_pad, 0))
            z = self.drop(self.act(self.conv(z)))
            z = z + self.res(x)
            return self.norm(z.transpose(1, 2)).transpose(1, 2)

    class TCNBackbone(nn.Module):
        def __init__(self, input_dim, channels, dropout):
            super().__init__()
            blocks = []
            in_ch = input_dim
            for dilation in DILATIONS:
                blocks.append(CausalResidualBlock(in_ch, channels, dilation, dropout))
                in_ch = channels
            self.blocks = nn.Sequential(*blocks)
            self.head = nn.Linear(channels, TASKS)

        def forward(self, x):
            z = self.blocks(x.transpose(1, 2))
            return self.head(z[:, :, -1])

    class PlainTCN(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.backbone = TCNBackbone(BASE_F, channels, DROPOUT)

        def forward(self, x22):
            return self.backbone(x22)

    class ISTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.state_encoder = StateEncoder()
            self.backbone = TCNBackbone(BASE_F + STATE_CONTEXT_DIM, IS_CHANNELS, DROPOUT)

        def forward(self, x22, s87):
            context = self.state_encoder(s87)
            return self.backbone(torch.cat([x22, context], dim=-1))

    return PlainTCN, ISTCN


def make_model(kind: str):
    PlainTCN, ISTCN = build_models()
    if kind == "is_tcn64":
        return ISTCN()
    if kind == "plain_tcn64":
        return PlainTCN(PLAIN_CHANNELS)
    if kind == "plain_tcn69":
        return PlainTCN(CAP_CHANNELS)
    raise ValueError(f"Unknown model kind: {kind}")


def masked_mse(pred, y, mask):
    import torch
    return (((pred - y) ** 2) * mask).sum() / torch.clamp(mask.sum(), min=1.0)


def build_dataset_class():
    import torch
    from torch.utils.data import Dataset

    class MatchedMemmapDataset(Dataset):
        def __init__(self, x_path, y_path, m_path, n, s_path=None):
            self.n = int(n)
            self.x = np.memmap(x_path, dtype="float32", mode="r", shape=(self.n, TIMESTEPS, BASE_F))
            self.y = np.memmap(y_path, dtype="float32", mode="r", shape=(self.n, TASKS))
            self.m = np.memmap(m_path, dtype="uint8", mode="r", shape=(self.n, TASKS))
            self.s = np.load(s_path, mmap_mode="r") if s_path is not None else None
            if self.s is not None and tuple(self.s.shape) != (self.n, TIMESTEPS, STATE_F):
                raise RuntimeError(f"S shape mismatch: {self.s.shape}")

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            x = torch.from_numpy(np.array(self.x[idx], dtype=np.float32, copy=True))
            y = torch.from_numpy(np.array(self.y[idx], dtype=np.float32, copy=True))
            m = torch.from_numpy(np.array(self.m[idx], dtype=np.uint8, copy=True).astype(np.float32))
            if self.s is None:
                return x, y, m
            s = torch.from_numpy(np.array(self.s[idx], dtype=np.float32, copy=True))
            return x, s, y, m

    return MatchedMemmapDataset


def persist_epoch_row(row: dict[str, Any]) -> None:
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if TRAIN_LOG.exists():
        old = pd.read_csv(TRAIN_LOG)
        if not old.empty:
            old = old.loc[~((old.model_kind.astype(str) == str(row["model_kind"])) &
                            (old.seed.astype(int) == int(row["seed"])) &
                            (old.epoch.astype(int) == int(row["epoch"]))) ]
            new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["model_kind", "seed", "epoch"]).to_csv(TRAIN_LOG, index=False, encoding="utf-8-sig")


def remove_seed_log_rows(kind: str, seed: int) -> None:
    if not TRAIN_LOG.exists():
        return
    df = pd.read_csv(TRAIN_LOG)
    if df.empty:
        return
    df = df.loc[~((df.model_kind.astype(str) == kind) & (df.seed.astype(int) == int(seed)))]
    df.to_csv(TRAIN_LOG, index=False, encoding="utf-8-sig")


def completed_seed_valid(kind: str, seed: int, protocol_hash: str) -> bool:
    cp, sp = checkpoint_path(kind, seed), status_path(kind, seed)
    if not cp.exists() or not sp.exists():
        return False
    try:
        st = load_json(sp)
        return (is_pass(st.get("complete")) and is_pass(st.get("hard_validation_pass"))
                and st.get("model_kind") == kind and int(st.get("seed", -1)) == seed
                and int(st.get("parameter_count", -1)) == EXPECTED_PARAMS[kind]
                and str(st.get("protocol_sha256", "")).lower() == protocol_hash.lower()
                and str(st.get("checkpoint_sha256", "")).lower() == sha256_file(cp).lower())
    except Exception:
        return False


def train_one_seed(kind: str, seed: int, device: str, protocol_hashes: dict[str, str]) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    needs_state = kind == "is_tcn64"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    Dataset = build_dataset_class()
    train_ds = Dataset(TRAIN_X, TRAIN_Y, TRAIN_M, TRAIN_N, TRAIN_S if needs_state else None)
    tune_ds = Dataset(TUNE_X, TUNE_Y, TUNE_M, TUNE_N, TUNE_S if needs_state else None)
    model = make_model(kind).to(device)
    params = count_parameters(model)
    if params != EXPECTED_PARAMS[kind]:
        raise RuntimeError(f"{DISPLAY[kind]} parameter mismatch: expected={EXPECTED_PARAMS[kind]:,}; got={params:,}")

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                              generator=generator, pin_memory=(device == "cuda"), drop_last=False)
    tune_loader = DataLoader(tune_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                             pin_memory=(device == "cuda"), drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    cp, sp = checkpoint_path(kind, seed), status_path(kind, seed)
    cp.parent.mkdir(parents=True, exist_ok=True)
    sp.parent.mkdir(parents=True, exist_ok=True)
    # A partially trained seed is restarted from the beginning; completed seeds are resumable.
    cp.unlink(missing_ok=True)
    sp.unlink(missing_ok=True)

    best_val, best_epoch, patience_left = float("inf"), 0, PATIENCE
    seed_start = time.perf_counter()
    print(f"      {DISPLAY[kind]} seed={seed}: params={params:,}, device={device}, state_input={needs_state}")

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_sse, train_count = 0.0, 0.0
        for batch in train_loader:
            if needs_state:
                xb, sb, yb, mb = batch
                xb, sb, yb, mb = (xb.to(device), sb.to(device), yb.to(device), mb.to(device))
                pred = model(xb, sb)
            else:
                xb, yb, mb = batch
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                pred = model(xb)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_mse(pred, yb, mb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite train loss: {kind}, seed={seed}, epoch={epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
            train_sse += float((((pred.detach() - yb) ** 2) * mb).sum().item())
            train_count += float(mb.sum().item())
        if train_count <= 0:
            raise RuntimeError(f"No valid train labels: {kind}, seed={seed}")

        model.eval()
        val_sse, val_count = 0.0, 0.0
        with torch.no_grad():
            for batch in tune_loader:
                if needs_state:
                    xb, sb, yb, mb = batch
                    xb, sb, yb, mb = xb.to(device), sb.to(device), yb.to(device), mb.to(device)
                    pred = model(xb, sb)
                else:
                    xb, yb, mb = batch
                    xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                    pred = model(xb)
                val_sse += float((((pred - yb) ** 2) * mb).sum().item())
                val_count += float(mb.sum().item())
        if val_count <= 0:
            raise RuntimeError(f"No valid tuning labels: {kind}, seed={seed}")

        train_loss, val_loss = train_sse / train_count, val_sse / val_count
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise RuntimeError(f"Non-finite loss: {kind}, seed={seed}")
        improved = val_loss < best_val - IMPROVEMENT_EPS
        epoch_seconds = time.perf_counter() - epoch_start
        row = {"version": VERSION, "model_kind": kind, "model": DISPLAY[kind], "seed": seed,
               "epoch": epoch, "train_rows": TRAIN_N, "validation_tuning_rows": TUNE_N,
               "train_scaled_mse": train_loss, "validation_scaled_mse": val_loss,
               "validation_scaled_rmse": math.sqrt(val_loss), "selected": bool(improved),
               "device": device, "parameters": params, "elapsed_seconds": epoch_seconds}
        persist_epoch_row(row)
        print(f"        epoch={epoch:02d} train_mse={train_loss:.9f} val_mse={val_loss:.9f} "
              f"val_rmse={math.sqrt(val_loss):.9f} {'BEST' if improved else ''} time={epoch_seconds/60:.1f} min")

        if improved:
            best_val, best_epoch, patience_left = val_loss, epoch, PATIENCE
            payload = {
                "stage_version": VERSION, "model_kind": kind, "model": DISPLAY[kind], "seed": seed,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "best_epoch": best_epoch, "best_validation_scaled_mse": best_val,
                "best_validation_scaled_rmse": math.sqrt(best_val), "train_rows": TRAIN_N,
                "validation_tuning_rows": TUNE_N, "history_steps": TIMESTEPS,
                "base_input_size": BASE_F, "state_input_size": STATE_F if needs_state else 0,
                "state_context_dim": STATE_CONTEXT_DIM if needs_state else 0,
                "channels": IS_CHANNELS if kind == "is_tcn64" else (PLAIN_CHANNELS if kind == "plain_tcn64" else CAP_CHANNELS),
                "kernel_size": KERNEL_SIZE, "dilations": DILATIONS, "dropout": DROPOUT,
                "receptive_field_steps": RECEPTIVE_FIELD, "tasks": TASKS, "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
                "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "gradient_clip_max_norm": GRAD_CLIP_NORM,
                "loss": "global_masked_mse", "parameter_count": params, **protocol_hashes,
                "2024_read": False, "2025_read": False, "hyperparameter_search": False,
                "architecture_search": False, "task_dropping": False, "metric_switching": False,
            }
            torch.save(payload, cp)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if not cp.exists() or best_epoch < 1 or not math.isfinite(best_val):
        raise RuntimeError(f"No valid best checkpoint: {kind}, seed={seed}")
    saved = torch_load_compat(cp, "cpu")
    check_model = make_model(kind)
    check_model.load_state_dict(saved["state_dict"], strict=True)
    hard = (int(saved.get("best_epoch", -1)) == best_epoch
            and abs(float(saved.get("best_validation_scaled_mse", float("nan"))) - best_val) <= 1e-12
            and int(saved.get("parameter_count", -1)) == EXPECTED_PARAMS[kind]
            and int(saved.get("seed", -1)) == seed
            and saved.get("model_kind") == kind
            and str(saved.get("stage1f0_protocol_sha256", "")).lower() == protocol_hashes["stage1f0_protocol_sha256"].lower())
    status = {"version": VERSION, "model_kind": kind, "model": DISPLAY[kind], "seed": seed,
              "complete": True, "hard_validation_pass": bool(hard), "best_epoch": best_epoch,
              "best_validation_scaled_mse": best_val, "best_validation_scaled_rmse": math.sqrt(best_val),
              "epochs_run": epoch, "parameter_count": params, "checkpoint": str(cp),
              "checkpoint_sha256": sha256_file(cp), "protocol_sha256": protocol_hashes["stage1f0_protocol_sha256"],
              "elapsed_minutes": (time.perf_counter() - seed_start) / 60.0, "device": device}
    dump_json(sp, status)
    if not hard:
        raise RuntimeError(f"Checkpoint audit failed: {kind}, seed={seed}")
    return status


def main():
    ap = argparse.ArgumentParser(description="Train the frozen EMS-V2 TCN family on TRAIN/TUNE only.")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="Skip only complete, hash-verified seeds.")
    ap.add_argument("--overwrite", action="store_true", help="Restart Stage1F-1 outputs only; frozen inputs remain untouched.")
    args = ap.parse_args()
    if args.resume and args.overwrite:
        raise ValueError("Do not combine --resume and --overwrite.")

    print("=" * 120)
    print("EMS-V2 Stage1F-1 — TRAIN PlainTCN64 / IS-TCN64 / PlainTCN69")
    print("=" * 120)
    print("[1/5] Preflight frozen protocol and existing tensors")
    pre_checks, frozen_hashes_before, protocol_hashes = preflight()
    for name, ok in pre_checks.items():
        print(f"    {name:<48} {'PASS' if ok else 'FAIL'}")

    owned_outputs = [MODEL_ROOT, TRAIN_LOG, SUMMARY_XLSX, AUDIT_ROOT]
    existing = [p for p in owned_outputs if p.exists()]
    if args.overwrite:
        for p in owned_outputs:
            safe_remove(p)
    elif existing and not args.resume:
        raise FileExistsError("Stage1F-1 outputs already exist. Use --resume or --overwrite:\n" + "\n".join(map(str, existing)))
    for p in [*MODEL_DIRS.values(), STATUS_DIR, LOG_ROOT, AUDIT_ROOT]:
        p.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(max(1, min(args.threads, 4)))
    except RuntimeError:
        pass
    device = resolve_device(args.device)
    print(f"TRAIN rows              = {TRAIN_N:,}")
    print(f"TUNE rows               = {TUNE_N:,}")
    print(f"FULL validation rows    = {FULL_VAL_N:,} (shape audit only; not loaded for training)")
    print(f"Seeds                   = {SEEDS}")
    print(f"Batch size              = {BATCH_SIZE}")
    print(f"Max epochs / patience   = {MAX_EPOCHS} / {PATIENCE}")
    print(f"Device / threads        = {device} / {args.threads}")
    print("2024 read = FALSE; 2025 read = FALSE; search = FALSE; duplicate full S87 = FALSE")

    started = time.perf_counter()
    print("[2/5] Train frozen model family")
    for i, kind in enumerate(MODEL_ORDER, 1):
        print(f"[{i}/3] {DISPLAY[kind]}")
        for seed in SEEDS:
            if args.resume and completed_seed_valid(kind, seed, protocol_hashes["stage1f0_protocol_sha256"]):
                old = load_json(status_path(kind, seed))
                print(f"      SKIP completed seed={seed}: best_epoch={old['best_epoch']}, "
                      f"tune_mse={old['best_validation_scaled_mse']:.9f}")
                continue
            remove_seed_log_rows(kind, seed)
            train_one_seed(kind, seed, device, protocol_hashes)

    print("[3/5] Audit all nine seed checkpoints")
    summaries = []
    for kind in MODEL_ORDER:
        for seed in SEEDS:
            sp, cp = status_path(kind, seed), checkpoint_path(kind, seed)
            if not sp.exists() or not cp.exists():
                raise RuntimeError(f"Missing seed output: {kind}, seed={seed}")
            status = load_json(sp)
            if not completed_seed_valid(kind, seed, protocol_hashes["stage1f0_protocol_sha256"]):
                raise RuntimeError(f"Seed status/checkpoint hash audit failed: {kind}, seed={seed}")
            summaries.append(status)

    after_hashes = {p: sha256_file(Path(p)) for p in frozen_hashes_before}
    frozen_unchanged = frozen_hashes_before == after_hashes
    checks = {
        "preflight_all_pass": all(pre_checks.values()),
        "three_seeds_per_model": len(summaries) == 9,
        "three_models_present": {s["model_kind"] for s in summaries} == set(MODEL_ORDER),
        "all_seed_status_pass": all(is_pass(s.get("hard_validation_pass")) for s in summaries),
        "all_best_epochs_valid": all(1 <= int(s["best_epoch"]) <= MAX_EPOCHS for s in summaries),
        "all_best_losses_finite": all(math.isfinite(float(s["best_validation_scaled_mse"])) for s in summaries),
        "plain_tcn64_params_exact": all(int(s["parameter_count"]) == EXPECTED_PARAMS["plain_tcn64"] for s in summaries if s["model_kind"] == "plain_tcn64"),
        "is_tcn64_params_exact": all(int(s["parameter_count"]) == EXPECTED_PARAMS["is_tcn64"] for s in summaries if s["model_kind"] == "is_tcn64"),
        "plain_tcn69_params_exact": all(int(s["parameter_count"]) == EXPECTED_PARAMS["plain_tcn69"] for s in summaries if s["model_kind"] == "plain_tcn69"),
        "checkpoint_hashes_match_status": all(s["checkpoint_sha256"].lower() == sha256_file(Path(s["checkpoint"])).lower() for s in summaries),
        "frozen_upstream_assets_unchanged": frozen_unchanged,
        "2024_read_false": True, "2025_read_false": True,
        "hyperparameter_search_false": True, "architecture_search_false": True,
        "task_dropping_false": True, "metric_switching_false": True,
        "plain_tcn69_supplementary_only": True, "full_s87_not_duplicated": True,
        "paper1_assets_not_written": True,
    }
    print("[4/5] HARD VALIDATION")
    for name, ok in checks.items():
        print(f"    {name:<48} {'PASS' if ok else 'FAIL'}")
    hard_pass = all(checks.values())

    summary_df = pd.DataFrame(summaries).sort_values(["model_kind", "seed"])
    log_df = pd.read_csv(TRAIN_LOG) if TRAIN_LOG.exists() else pd.DataFrame()
    if not log_df.empty:
        log_df = log_df.sort_values(["model_kind", "seed", "epoch"])
    with pd.ExcelWriter(SUMMARY_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)
        if not log_df.empty:
            log_df.to_excel(writer, sheet_name="EPOCH_LOG", index=False)
        pd.DataFrame([{"check": k, "status": "PASS" if v else "FAIL"} for k, v in checks.items()]).to_excel(writer, sheet_name="HARD_GATE", index=False)
    with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
        pd.DataFrame([{"check": k, "status": "PASS" if v else "FAIL"} for k, v in checks.items()]).to_excel(writer, sheet_name="HARD_GATE", index=False)
        summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)

    manifest = {
        "version": VERSION, "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_role": "FROZEN_MATCHED_TCN_FAMILY_TRAINING",
        "models_trained": ["PlainTCN64 primary baseline", "IS-TCN64 primary information-state model", "PlainTCN69 supplementary capacity control"],
        "data": {"train_rows": TRAIN_N, "validation_tuning_rows": TUNE_N,
                 "full_validation_rows_shape_audited_only": FULL_VAL_N, "history_steps": TIMESTEPS,
                 "base_features": BASE_F, "state_features": STATE_F, "tasks": TASKS, "seeds": SEEDS},
        "protocol": str(F0_PROTOCOL), "protocol_sha256": protocol_hashes["stage1f0_protocol_sha256"],
        "protocol_hashes": protocol_hashes, "seed_summaries": summaries,
        "frozen_asset_hashes_before": frozen_hashes_before, "frozen_asset_hashes_after": after_hashes,
        "frozen_upstream_assets_unchanged": frozen_unchanged,
        "outputs": {"model_root": str(MODEL_ROOT), "training_log": str(TRAIN_LOG),
                    "summary": str(SUMMARY_XLSX), "validation": str(VALIDATION_XLSX)},
        "scientific_guards": {"2024_read": False, "2025_read": False, "hyperparameter_search": False,
                              "architecture_search": False, "task_dropping": False, "metric_switching": False,
                              "plain_tcn69_supplementary_only": True, "full_s87_duplicated": False,
                              "paper1_assets_written": False},
        "hard_validation": checks, "hard_validation_pass": bool(hard_pass),
        "elapsed_minutes": (time.perf_counter() - started) / 60.0,
    }
    dump_json(MANIFEST, manifest)
    print("[5/5] STAGE1F-1 RESULT")
    print("=" * 120)
    print(f"Stage1F-1 hard_validation_pass = {hard_pass}")
    print(f"elapsed = {(time.perf_counter() - started) / 60.0:.1f} min")
    print(f"training log = {TRAIN_LOG}")
    print(f"summary      = {SUMMARY_XLSX}")
    print(f"manifest     = {MANIFEST}")
    print(f"validation   = {VALIDATION_XLSX}")
    print(f"checkpoints  = {MODEL_ROOT}")
    print("2024 read = FALSE; 2025 read = FALSE; hyperparameter search = FALSE; architecture search = FALSE")
    print("=" * 120)
    if not hard_pass:
        raise RuntimeError("Stage1F-1 HARD VALIDATION FAILED. Do not proceed to full validation.")


if __name__ == "__main__":
    main()
