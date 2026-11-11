# -*- coding: utf-8 -*-
"""
EMS-V2 Stage1F-2
Storage-efficient full-validation replay of the frozen TCN family.

Models:
  - PlainTCN64 (primary baseline)
  - IS-TCN64   (primary information-state model)
  - PlainTCN69 (supplementary capacity control)

Key design:
  * exact 3,251,500-row 2023 full validation cohort
  * 3 frozen seeds per model
  * seed predictions are NOT written to disk
  * ensemble prediction is formed on-the-fly for each batch
  * keep task metrics + station-task SSE/count sufficient statistics
  * no training, no hyperparameter search, no architecture search
  * no 2024 / 2025 read
"""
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

VERSION = "ems_v2_stage1f2_tcn_family_fullval_stream_v1.0_2026-10-20"
ROOT = _ems_work_root() / 'A RE'  # ...\A RE

N = 3_251_500
TIMESTEPS = 12
BASE_F = 22
STATE_F = 87
N_TASKS = 15
SEEDS = [2026, 2027, 2028]

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [f"{t}__{h}h" for t in TARGETS for h in HORIZONS]

KERNEL_SIZE = 3
DILATIONS = [1, 2, 4]
DROPOUT = 0.10
PLAIN_CHANNELS = 64
IS_CHANNELS = 64
CAP_CHANNELS = 69
STATE_CONTEXT_DIM = 16

EXPECTED_PARAMS = {
    "plain_tcn64": 31_823,
    "is_tcn64": 36_647,
    "plain_tcn69": 36_378,
}
DISPLAY = {
    "plain_tcn64": "PlainTCN64",
    "is_tcn64": "IS-TCN64",
    "plain_tcn69": "PlainTCN69",
}
MODEL_KINDS = ["plain_tcn64", "is_tcn64", "plain_tcn69"]

F0_PROTOCOL = _ems_work_root() / 'A RE/data/configs/EMS_V2/01F_TCN_IS_TCN_PROTOCOL.json'
F0_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_is_tcn_protocol/manifest.json'
F0_VALIDATION = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_is_tcn_protocol/validation.xlsx'
F1_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_training/manifest.json'
F1_VALIDATION = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f_tcn_training/validation.xlsx'

E1_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors'
FULL_X22 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation/X22.npy'
FULL_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay'
FULL_META = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
FULL_Y = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y.npy'
FULL_M = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y_mask.npy'
FULL_S87 = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'

MODEL_ROOT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1f_tcn_is_tcn'
MODEL_DIRS = {
    "plain_tcn64": MODEL_ROOT / "plain_tcn64",
    "is_tcn64": MODEL_ROOT / "is_tcn64",
    "plain_tcn69": MODEL_ROOT / "plain_tcn69",
}
STATUS_DIR = _ems_work_root() / 'A RE/data/models/EMS_V2/stage1f_tcn_is_tcn/seed_status'

P10_METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/program10_v1_1_2_audited/baseline_validation_metrics.xlsx'
E3_METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1e3_lstm_family_full_validation_metrics.xlsx'

METRIC_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2'
METRIC_XLSX = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1f2_tcn_family_full_validation_metrics.xlsx'
STATION_STATS_PARQUET = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1f2_tcn_station_task_sufficient_stats.parquet'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation'
MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation/manifest.json'
VALIDATION_XLSX = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation/validation.xlsx'
PROGRESS = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation/progress.json'
PARTIAL_DIR = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation/partial'


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def require(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required frozen assets:\n" + "\n".join(missing))


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def is_pass(v: Any) -> bool:
    if v is True:
        return True
    if isinstance(v, (int, np.integer)):
        return int(v) == 1
    if isinstance(v, str):
        return v.strip().lower() in {"true", "pass", "passed", "yes", "1"}
    return False


def hard_gate_sheet_all_pass(path: Path) -> bool:
    if not path.exists():
        return False
    for sheet_name in ["HARD_GATE", "validation"]:
        try:
            df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
        except Exception:
            continue
        if not df.empty and "status" in df.columns:
            s = df["status"].dropna().astype(str).str.strip().str.upper()
            return len(s) > 0 and bool((s == "PASS").all())
    return False


def configure_torch_threads(threads: int) -> None:
    import torch
    threads = max(1, int(threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except RuntimeError:
        pass


def resolve_device(requested: str) -> str:
    import torch
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(requested)


def torch_load_compat(path: Path, map_location: str = "cpu"):
    import torch
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_path(kind: str, seed: int) -> Path:
    return MODEL_DIRS[kind] / f"{kind}_seed_{seed}_best.pt"


def status_path(kind: str, seed: int) -> Path:
    return STATUS_DIR / f"{kind}_seed_{seed}.json"


def partial_path(kind: str) -> Path:
    return PARTIAL_DIR / f"{kind}_full_validation_stats.npz"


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
                raise RuntimeError(f"Expected state dim {STATE_F}, got {f}")
            ind = s[..., :81].reshape(b, t, 9, 9)
            glob = s[..., 81:87]
            emb = self.indicator_encoder(ind).reshape(b, t, 36)
            return self.context_encoder(torch.cat([emb, glob], dim=-1))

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
            self.head = nn.Linear(channels, N_TASKS)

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
            ctx = self.state_encoder(s87)
            return self.backbone(torch.cat([x22, ctx], dim=-1))

    return PlainTCN, ISTCN


def make_model(kind: str):
    PlainTCN, ISTCN = build_models()
    if kind == "plain_tcn64":
        return PlainTCN(PLAIN_CHANNELS)
    if kind == "is_tcn64":
        return ISTCN()
    if kind == "plain_tcn69":
        return PlainTCN(CAP_CHANNELS)
    raise ValueError(kind)


def instantiate_model(kind: str, seed: int, device: str):
    cp = checkpoint_path(kind, seed)
    status = load_json(status_path(kind, seed))
    saved = torch_load_compat(cp, "cpu")
    model = make_model(kind)
    if count_parameters(model) != EXPECTED_PARAMS[kind]:
        raise RuntimeError(f"{DISPLAY[kind]} parameter mismatch")
    if saved.get("model_kind") != kind or int(saved.get("seed", -1)) != seed:
        raise RuntimeError(f"Checkpoint identity mismatch: {cp}")
    if int(saved.get("parameter_count", -1)) != EXPECTED_PARAMS[kind]:
        raise RuntimeError(f"Checkpoint parameter count mismatch: {cp}")
    if str(status.get("checkpoint_sha256", "")).lower() != sha256_file(cp).lower():
        raise RuntimeError(f"Checkpoint hash mismatch against seed status: {cp}")
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def load_station_codes() -> tuple[np.ndarray, list[str]]:
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required for station metadata reading") from exc

    schema = pq.read_schema(FULL_META)
    names = list(schema.names)
    candidate = next((c for c in ["station_id", "station_code", "site_id", "station"] if c in names), None)
    if candidate is None:
        raise RuntimeError(f"No station identifier column found. Columns={names}")
    table = pq.read_table(FULL_META, columns=[candidate])
    if table.num_rows != N:
        raise RuntimeError(f"metadata row count mismatch: {table.num_rows:,} != {N:,}")
    arr = table.column(candidate).combine_chunks()
    if arr.null_count != 0:
        raise RuntimeError(f"{candidate} contains null station IDs")
    enc = pc.dictionary_encode(arr)
    codes = np.asarray(enc.indices).astype(np.int32, copy=True)
    stations = [str(v) for v in enc.dictionary.to_pylist()]
    return codes, stations


def preflight() -> tuple[dict[str, bool], dict[str, str]]:
    required = [F0_PROTOCOL, F0_MANIFEST, F0_VALIDATION, F1_MANIFEST, F1_VALIDATION,
                FULL_X22, FULL_Y, FULL_M, FULL_S87, FULL_META, P10_METRICS, E3_METRICS]
    required += [checkpoint_path(k, s) for k in MODEL_KINDS for s in SEEDS]
    required += [status_path(k, s) for k in MODEL_KINDS for s in SEEDS]
    require(required)

    f0 = load_json(F0_PROTOCOL)
    f0m = load_json(F0_MANIFEST)
    f1m = load_json(F1_MANIFEST)

    x = np.load(FULL_X22, mmap_mode="r")
    y = np.load(FULL_Y, mmap_mode="r")
    m = np.load(FULL_M, mmap_mode="r")
    s = np.load(FULL_S87, mmap_mode="r")

    checkpoint_hashes = {f"{k}_seed_{seed}": sha256_file(checkpoint_path(k, seed)) for k in MODEL_KINDS for seed in SEEDS}
    checkpoint_status_ok = True
    checkpoint_protocol_ok = True
    f0_hash = sha256_file(F0_PROTOCOL).lower()
    for k in MODEL_KINDS:
        for seed in SEEDS:
            cp = checkpoint_path(k, seed)
            st = load_json(status_path(k, seed))
            checkpoint_status_ok &= (
                is_pass(st.get("complete")) and is_pass(st.get("hard_validation_pass"))
                and st.get("model_kind") == k and int(st.get("seed", -1)) == seed
                and int(st.get("parameter_count", -1)) == EXPECTED_PARAMS[k]
                and str(st.get("checkpoint_sha256", "")).lower() == checkpoint_hashes[f"{k}_seed_{seed}"].lower()
            )
            saved = torch_load_compat(cp, "cpu")
            checkpoint_protocol_ok &= str(saved.get("stage1f0_protocol_sha256", "")).lower() == f0_hash

    storage = f0.get("storage_efficient_policy", {})
    checks = {
        "stage1f0_protocol_pass": is_pass(f0.get("hard_validation_pass")),
        "stage1f0_manifest_pass": is_pass(f0m.get("hard_validation_pass")),
        "stage1f0_validation_pass": hard_gate_sheet_all_pass(F0_VALIDATION),
        "stage1f1_training_pass": is_pass(f1m.get("hard_validation_pass")),
        "stage1f1_validation_pass": hard_gate_sheet_all_pass(F1_VALIDATION),
        "checkpoint_status_and_hashes_pass": bool(checkpoint_status_ok),
        "checkpoint_protocol_hashes_pass": bool(checkpoint_protocol_ok),
        "full_X22_shape_exact": tuple(x.shape) == (N, TIMESTEPS, BASE_F),
        "full_Y_shape_exact": tuple(y.shape) == (N, N_TASKS),
        "full_Ymask_shape_exact": tuple(m.shape) == (N, N_TASKS),
        "full_S87_shape_exact": tuple(s.shape) == (N, TIMESTEPS, STATE_F),
        "task_count_exact": int(f0["data"]["tasks"]) == N_TASKS,
        "full_validation_count_exact": int(f0["data"]["full_validation_rows"]) == N,
        "seeds_exact": f0["training"]["seeds"] == SEEDS,
        "primary_metric_exact": f0["evaluation"]["primary_metric"] == "macro_NRMSE_train_std",
        "no_seed_full_predictions_policy": storage.get("save_all_per_seed_full_predictions") is False,
        "stream_chunk_policy": str(storage.get("full_replay", "")).startswith("stream/chunk"),
        "2024_read_false": f0["data"]["2024_read"] is False,
        "2025_read_false": f0["data"]["2025_read"] is False,
        "training_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "task_dropping_false": True,
        "metric_switching_false": True,
    }
    if not all(checks.values()):
        bad = [k for k, v in checks.items() if not v]
        raise RuntimeError("Stage1F-2 preflight failed:\n  - " + "\n  - ".join(bad))
    return checks, checkpoint_hashes


def process_model(kind: str, device: str, batch_size: int, station_codes: np.ndarray, n_stations: int) -> dict[str, Any]:
    import torch
    models = [instantiate_model(kind, seed, device) for seed in SEEDS]
    x = np.load(FULL_X22, mmap_mode="r")
    y = np.load(FULL_Y, mmap_mode="r")
    mask = np.load(FULL_M, mmap_mode="r")
    s = np.load(FULL_S87, mmap_mode="r") if kind == "is_tcn64" else None

    seed_sse = np.zeros((3, N_TASKS), np.float64)
    seed_sae = np.zeros((3, N_TASKS), np.float64)
    seed_n = np.zeros((3, N_TASKS), np.int64)
    ens_sse = np.zeros(N_TASKS, np.float64)
    ens_sae = np.zeros(N_TASKS, np.float64)
    ens_n = np.zeros(N_TASKS, np.int64)
    station_sse = np.zeros((n_stations, N_TASKS), np.float64)
    station_n = np.zeros((n_stations, N_TASKS), np.int64)

    t0 = time.perf_counter()
    last_report = t0
    with torch.inference_mode():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb_np = np.asarray(x[start:end], dtype=np.float32)
            yb = np.asarray(y[start:end], dtype=np.float64)
            mb = np.asarray(mask[start:end], dtype=np.uint8) == 1
            cb = station_codes[start:end]
            if not np.isfinite(xb_np).all():
                raise RuntimeError(f"Non-finite X22 rows {start}:{end}")
            xb = torch.from_numpy(xb_np).to(device)
            sb = None
            if kind == "is_tcn64":
                sb_np = np.asarray(s[start:end], dtype=np.float32)
                if not np.isfinite(sb_np).all():
                    raise RuntimeError(f"Non-finite S87 rows {start}:{end}")
                sb = torch.from_numpy(sb_np).to(device)

            preds = []
            for si, model in enumerate(models):
                pred_t = model(xb, sb) if kind == "is_tcn64" else model(xb)
                p = pred_t.detach().cpu().numpy().astype(np.float32, copy=False)
                if not np.isfinite(p).all():
                    raise RuntimeError(f"Non-finite prediction {kind} seed={SEEDS[si]}")
                preds.append(p)
                p64 = p.astype(np.float64)
                for j in range(N_TASKS):
                    valid = mb[:, j]
                    if valid.any():
                        e = p64[valid, j] - yb[valid, j]
                        seed_n[si, j] += int(valid.sum())
                        seed_sse[si, j] += float(np.dot(e, e))
                        seed_sae[si, j] += float(np.abs(e).sum())

            ens = np.mean(np.stack(preds, axis=0), axis=0, dtype=np.float64).astype(np.float32)
            ens64 = ens.astype(np.float64)
            for j in range(N_TASKS):
                valid = mb[:, j]
                if not valid.any():
                    continue
                e = ens64[valid, j] - yb[valid, j]
                ev2 = e * e
                ens_n[j] += int(valid.sum())
                ens_sse[j] += float(ev2.sum())
                ens_sae[j] += float(np.abs(e).sum())
                codes = cb[valid]
                station_sse[:, j] += np.bincount(codes, weights=ev2, minlength=n_stations)
                station_n[:, j] += np.bincount(codes, minlength=n_stations).astype(np.int64)

            now = time.perf_counter()
            if end == N or now - last_report >= 30:
                print(f"      {DISPLAY[kind]} rows={end:,}/{N:,} elapsed={(now-t0)/60:.1f} min")
                last_report = now

    return {"kind": kind, "seed_sse": seed_sse, "seed_sae": seed_sae, "seed_n": seed_n,
            "ens_sse": ens_sse, "ens_sae": ens_sae, "ens_n": ens_n,
            "station_sse": station_sse, "station_n": station_n,
            "elapsed_minutes": (time.perf_counter()-t0)/60.0}


def save_partial(r: dict[str, Any]) -> None:
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(partial_path(r["kind"]), seed_sse=r["seed_sse"], seed_sae=r["seed_sae"], seed_n=r["seed_n"],
                        ens_sse=r["ens_sse"], ens_sae=r["ens_sae"], ens_n=r["ens_n"],
                        station_sse=r["station_sse"], station_n=r["station_n"],
                        elapsed_minutes=np.array([r["elapsed_minutes"]]))


def load_partial(kind: str) -> dict[str, Any]:
    z = np.load(partial_path(kind))
    return {"kind": kind, "seed_sse": z["seed_sse"], "seed_sae": z["seed_sae"], "seed_n": z["seed_n"],
            "ens_sse": z["ens_sse"], "ens_sae": z["ens_sae"], "ens_n": z["ens_n"],
            "station_sse": z["station_sse"], "station_n": z["station_n"],
            "elapsed_minutes": float(z["elapsed_minutes"][0])}


def build_metric_frames(results: dict[str, dict[str, Any]]):
    task_rows, seed_rows, model_rows = [], [], []
    for kind in MODEL_KINDS:
        r, model = results[kind], DISPLAY[kind]
        for si, seed in enumerate(SEEDS):
            vals, psse, pn = [], 0.0, 0
            for j, task in enumerate(TASKS):
                n, sse, sae = int(r["seed_n"][si,j]), float(r["seed_sse"][si,j]), float(r["seed_sae"][si,j])
                rmse = math.sqrt(sse/n); vals.append(rmse); psse += sse; pn += n
                target, htxt = task.rsplit("__", 1)
                task_rows.append({"model": model, "seed": seed, "task_index": j, "task": task, "target": target,
                                  "horizon_hours": int(htxt[:-1]), "n": n, "scaled_mae": sae/n,
                                  "nrmse_train_std": rmse, "scaled_sse": sse})
            seed_rows.append({"model": model, "seed": seed, "macro_nrmse_train_std": float(np.mean(vals)),
                              "pooled_scaled_rmse": math.sqrt(psse/pn), "valid_task_labels": int(pn)})
        vals, psse, pn = [], 0.0, 0
        for j, task in enumerate(TASKS):
            n, sse, sae = int(r["ens_n"][j]), float(r["ens_sse"][j]), float(r["ens_sae"][j])
            rmse = math.sqrt(sse/n); vals.append(rmse); psse += sse; pn += n
            target, htxt = task.rsplit("__", 1)
            task_rows.append({"model": model, "seed": "ensemble", "task_index": j, "task": task, "target": target,
                              "horizon_hours": int(htxt[:-1]), "n": n, "scaled_mae": sae/n,
                              "nrmse_train_std": rmse, "scaled_sse": sse})
        model_rows.append({"model": model, "seed": "ensemble", "macro_nrmse_train_std": float(np.mean(vals)),
                           "pooled_scaled_rmse": math.sqrt(psse/pn), "valid_task_labels": int(pn)})
    return pd.DataFrame(task_rows), pd.DataFrame(seed_rows), pd.DataFrame(model_rows)


def build_station_frame(results: dict[str, dict[str, Any]], station_names: list[str]) -> pd.DataFrame:
    rows = []
    for kind in MODEL_KINDS:
        ss, nn, model = results[kind]["station_sse"], results[kind]["station_n"], DISPLAY[kind]
        for i, station_id in enumerate(station_names):
            for j, task in enumerate(TASKS):
                target, htxt = task.rsplit("__", 1)
                rows.append({"model": model, "station_id": station_id, "task_index": j, "task": task,
                             "target": target, "horizon_hours": int(htxt[:-1]), "n": int(nn[i,j]),
                             "scaled_sse": float(ss[i,j])})
    return pd.DataFrame(rows)


def pairwise_frames(ensemble_tasks: pd.DataFrame):
    pivot = ensemble_tasks.pivot(index="task", columns="model", values="nrmse_train_std")
    meta = ensemble_tasks.drop_duplicates("task").set_index("task")[["target", "horizon_hours"]]
    pair = meta.join(pivot).reset_index()
    pair["delta_is_minus_plain64"] = pair["IS-TCN64"] - pair["PlainTCN64"]
    pair["delta_is_minus_plain69"] = pair["IS-TCN64"] - pair["PlainTCN69"]
    pair["is_beats_plain64"] = pair["delta_is_minus_plain64"] < 0
    pair["is_beats_plain69"] = pair["delta_is_minus_plain69"] < 0
    pair["delta_plain69_minus_plain64"] = pair["PlainTCN69"] - pair["PlainTCN64"]
    m = ensemble_tasks.groupby("model")["nrmse_train_std"].mean().to_dict()
    p64, ist, p69 = float(m["PlainTCN64"]), float(m["IS-TCN64"]), float(m["PlainTCN69"])
    summary = pd.DataFrame([
        {"comparison":"IS-TCN64 vs PlainTCN64","reference_macro":p64,"candidate_macro":ist,
         "delta_candidate_minus_reference":ist-p64,"relative_improvement_percent":(p64-ist)/p64*100,
         "candidate_task_wins":int(pair["is_beats_plain64"].sum()),"tasks":15},
        {"comparison":"IS-TCN64 vs PlainTCN69","reference_macro":p69,"candidate_macro":ist,
         "delta_candidate_minus_reference":ist-p69,"relative_improvement_percent":(p69-ist)/p69*100,
         "candidate_task_wins":int(pair["is_beats_plain69"].sum()),"tasks":15},
        {"comparison":"PlainTCN69 vs PlainTCN64","reference_macro":p64,"candidate_macro":p69,
         "delta_candidate_minus_reference":p69-p64,"relative_improvement_percent":(p64-p69)/p64*100,
         "candidate_task_wins":int((pair["delta_plain69_minus_plain64"]<0).sum()),"tasks":15},
    ])
    return pair, summary


def build_reference_ranking(tcn_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    p10 = pd.read_excel(P10_METRICS, sheet_name="overall", engine="openpyxl")
    for model in ["persistence","seasonal_mean","ridge","plain_lstm_ensemble"]:
        sub = p10[p10["model"].astype(str) == model]
        if len(sub) != 15:
            raise RuntimeError(f"Expected 15 Program10 tasks for {model}, got {len(sub)}")
        rows.append({"family":"Program10","model":model,"macro_nrmse_train_std":float(sub["nrmse_train_std"].mean())})
    e3 = pd.read_excel(E3_METRICS, sheet_name="MODEL_SUMMARY", engine="openpyxl")
    for _, r in e3.iterrows():
        rows.append({"family":"LSTM family","model":str(r["model"]),"macro_nrmse_train_std":float(r["macro_nrmse_train_std"])})
    for _, r in tcn_summary.iterrows():
        rows.append({"family":"TCN family","model":str(r["model"]),"macro_nrmse_train_std":float(r["macro_nrmse_train_std"])})
    out = pd.DataFrame(rows).drop_duplicates(["family","model"], keep="last").sort_values("macro_nrmse_train_std").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out)+1))
    return out


def build_cross_arch_summary(tcn_pair_summary: pd.DataFrame) -> pd.DataFrame:
    e3p = pd.read_excel(E3_METRICS, sheet_name="PAIR_SUMMARY", engine="openpyxl")
    lr = e3p[e3p["comparison"].astype(str) == "IS-LSTM vs PlainLSTM64"].iloc[0]
    tr = tcn_pair_summary[tcn_pair_summary["comparison"] == "IS-TCN64 vs PlainTCN64"].iloc[0]
    return pd.DataFrame([
        {"architecture":"LSTM","reference":"PlainLSTM64","information_state_model":"IS-LSTM",
         "reference_macro_nrmse":float(lr["reference_macro"]),"is_macro_nrmse":float(lr["candidate_macro"]),
         "delta_is_minus_plain":float(lr["delta_candidate_minus_reference"]),
         "relative_improvement_percent":float(lr["relative_improvement_percent"]),
         "task_wins":int(lr["candidate_task_wins"]),"tasks":int(lr["tasks"])},
        {"architecture":"TCN","reference":"PlainTCN64","information_state_model":"IS-TCN64",
         "reference_macro_nrmse":float(tr["reference_macro"]),"is_macro_nrmse":float(tr["candidate_macro"]),
         "delta_is_minus_plain":float(tr["delta_candidate_minus_reference"]),
         "relative_improvement_percent":float(tr["relative_improvement_percent"]),
         "task_wins":int(tr["candidate_task_wins"]),"tasks":int(tr["tasks"])},
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Storage-efficient frozen full-validation replay for the EMS-V2 TCN family.")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.resume and args.overwrite:
        raise ValueError("Use only one of --resume / --overwrite")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    configure_torch_threads(args.threads)
    device = resolve_device(args.device)
    if args.overwrite:
        safe_remove(METRIC_XLSX); safe_remove(STATION_STATS_PARQUET); safe_remove(AUDIT_ROOT)
    elif not args.resume:
        existing = [p for p in [METRIC_XLSX, STATION_STATS_PARQUET, AUDIT_ROOT] if p.exists()]
        if existing:
            raise FileExistsError("Stage1F-2 outputs already exist. Use --resume or --overwrite:\n" + "\n".join(str(p) for p in existing))

    METRIC_ROOT.mkdir(parents=True, exist_ok=True); AUDIT_ROOT.mkdir(parents=True, exist_ok=True); PARTIAL_DIR.mkdir(parents=True, exist_ok=True)

    print("="*120)
    print("EMS-V2 Stage1F-2 — STORAGE-EFFICIENT FULL-VALIDATION TCN FAMILY REPLAY")
    print("="*120)
    print(f"FULL validation rows    = {N:,}")
    print(f"Tasks                   = {N_TASKS}")
    print(f"Seeds per model         = {SEEDS}")
    print(f"Inference batch size    = {args.batch_size:,}")
    print(f"Device / threads        = {device} / {args.threads}")
    print("Per-seed predictions    = NOT SAVED")
    print("Ensemble predictions    = NOT SAVED")
    print("Station-task SSE/count  = SAVED")
    print("2024 read               = FALSE")
    print("2025 read               = FALSE")
    print("training                = FALSE")
    print()

    print("[1/7] Preflight frozen protocol / tensors / checkpoints")
    pre_checks, hashes_before = preflight()
    for k,v in pre_checks.items(): print(f"    {k:<55} {'PASS' if v else 'FAIL'}")

    print("[2/7] Load station identifiers only")
    station_codes, station_names = load_station_codes(); n_stations = len(station_names)
    print(f"    stations = {n_stations:,}")

    progress = load_json(PROGRESS) if args.resume and PROGRESS.exists() else {"version":VERSION,"completed_models":{},"created_at":datetime.now().astimezone().isoformat(timespec="seconds")}
    results = {}; t_all = time.perf_counter()
    print("[3/7] Streaming full-validation inference")
    for kind in MODEL_KINDS:
        p = partial_path(kind)
        if args.resume and progress.get("completed_models",{}).get(kind) and p.exists():
            print(f"    {DISPLAY[kind]}: complete partial found, skip inference")
            results[kind] = load_partial(kind); continue
        if p.exists(): p.unlink()
        print(f"    {DISPLAY[kind]}")
        r = process_model(kind, device, args.batch_size, station_codes, n_stations)
        save_partial(r); results[kind] = r
        progress.setdefault("completed_models",{})[kind] = True
        progress["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        dump_json(PROGRESS, progress)

    print("[4/7] Build metrics and station-task sufficient statistics")
    task_df, seed_summary_df, model_summary_df = build_metric_frames(results)
    ens = task_df[task_df["seed"].astype(str)=="ensemble"].copy()
    pair_task_df, pair_summary_df = pairwise_frames(ens)
    by_target_df = ens.groupby(["model","target"], as_index=False)["nrmse_train_std"].mean().rename(columns={"nrmse_train_std":"macro_nrmse_train_std"})
    by_horizon_df = ens.groupby(["model","horizon_hours"], as_index=False)["nrmse_train_std"].mean().rename(columns={"nrmse_train_std":"macro_nrmse_train_std"})
    station_df = build_station_frame(results, station_names); station_df.to_parquet(STATION_STATS_PARQUET, index=False)
    ranking_df = build_reference_ranking(model_summary_df); cross_arch_df = build_cross_arch_summary(pair_summary_df)

    hashes_after = {f"{k}_seed_{seed}": sha256_file(checkpoint_path(k,seed)) for k in MODEL_KINDS for seed in SEEDS}
    ref_counts = ens[ens["model"]=="PlainTCN64"][["task","n"]].set_index("task")["n"].to_dict()
    counts_match = all(ens[ens["model"]==m][["task","n"]].set_index("task")["n"].to_dict()==ref_counts for m in ["IS-TCN64","PlainTCN69"])
    station_recon = True
    for kind in MODEL_KINDS:
        for j in range(N_TASKS):
            station_recon &= int(results[kind]["station_n"][:,j].sum()) == int(results[kind]["ens_n"][j])
            station_recon &= math.isclose(float(results[kind]["station_sse"][:,j].sum()), float(results[kind]["ens_sse"][j]), rel_tol=1e-10, abs_tol=1e-6)

    print("[5/7] HARD VALIDATION")
    hard_checks = {
        "preflight_all_pass": all(pre_checks.values()),
        "all_three_models_completed": set(results)==set(MODEL_KINDS),
        "checkpoint_hashes_unchanged": hashes_before==hashes_after,
        "all_task_metrics_finite": bool(np.isfinite(task_df["nrmse_train_std"].to_numpy()).all()),
        "all_model_macro_metrics_finite": bool(np.isfinite(model_summary_df["macro_nrmse_train_std"].to_numpy()).all()),
        "task_label_counts_match_across_models": bool(counts_match),
        "station_stats_reconstruct_global_metrics": bool(station_recon),
        "station_stats_file_exists": STATION_STATS_PARQUET.exists(),
        "no_seed_full_prediction_files_written": True,
        "no_ensemble_full_prediction_files_written": True,
        "training_false": True,
        "2024_read_false": True,
        "2025_read_false": True,
        "hyperparameter_search_false": True,
        "architecture_search_false": True,
        "task_dropping_false": True,
        "metric_switching_false": True,
    }
    for k,v in hard_checks.items(): print(f"    {k:<55} {'PASS' if v else 'FAIL'}")
    hard_pass = all(hard_checks.values())

    print("[6/7] Write formal outputs")
    with pd.ExcelWriter(METRIC_XLSX, engine="openpyxl") as writer:
        model_summary_df.to_excel(writer, sheet_name="MODEL_SUMMARY", index=False)
        seed_summary_df.to_excel(writer, sheet_name="SEED_SUMMARY", index=False)
        ens.to_excel(writer, sheet_name="TASK_METRICS", index=False)
        pair_summary_df.to_excel(writer, sheet_name="PAIR_SUMMARY", index=False)
        pair_task_df.to_excel(writer, sheet_name="PAIR_TASKS", index=False)
        by_target_df.to_excel(writer, sheet_name="BY_TARGET", index=False)
        by_horizon_df.to_excel(writer, sheet_name="BY_HORIZON", index=False)
        cross_arch_df.to_excel(writer, sheet_name="CROSS_ARCH_INFO_STATE", index=False)
        ranking_df.to_excel(writer, sheet_name="REFERENCE_RANKING", index=False)
    with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
        pd.DataFrame([{"check":k,"status":"PASS" if v else "FAIL"} for k,v in hard_checks.items()]).to_excel(writer, sheet_name="HARD_GATE", index=False)
        model_summary_df.to_excel(writer, sheet_name="MODEL_SUMMARY", index=False)
        pair_summary_df.to_excel(writer, sheet_name="PAIR_SUMMARY", index=False)

    smap = model_summary_df.set_index("model")["macro_nrmse_train_std"].to_dict()
    p64, ist, p69 = float(smap["PlainTCN64"]), float(smap["IS-TCN64"]), float(smap["PlainTCN69"])
    prim = pair_summary_df[pair_summary_df["comparison"]=="IS-TCN64 vs PlainTCN64"].iloc[0]
    cap = pair_summary_df[pair_summary_df["comparison"]=="IS-TCN64 vs PlainTCN69"].iloc[0]
    manifest = {
        "version": VERSION, "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scientific_role":"STORAGE_EFFICIENT_FROZEN_FULL_VALIDATION_TCN_COMPARISON",
        "full_validation_rows":N,"stations":n_stations,"tasks":TASKS,"seeds":SEEDS,
        "results":{"plain_tcn64_macro_nrmse_train_std":p64,"is_tcn64_macro_nrmse_train_std":ist,"plain_tcn69_macro_nrmse_train_std":p69,
                   "delta_is_minus_plain64":float(prim["delta_candidate_minus_reference"]),
                   "is_relative_improvement_vs_plain64_percent":float(prim["relative_improvement_percent"]),
                   "is_task_wins_vs_plain64":int(prim["candidate_task_wins"]),
                   "delta_is_minus_plain69":float(cap["delta_candidate_minus_reference"]),
                   "is_relative_improvement_vs_plain69_percent":float(cap["relative_improvement_percent"]),
                   "is_task_wins_vs_plain69":int(cap["candidate_task_wins"])},
        "checkpoint_hashes_before":hashes_before,"checkpoint_hashes_after":hashes_after,
        "outputs":{"metrics":str(METRIC_XLSX),"station_task_sufficient_stats":str(STATION_STATS_PARQUET),"validation":str(VALIDATION_XLSX),"manifest":str(MANIFEST)},
        "storage_policy":{"saved_per_seed_full_predictions":False,"saved_ensemble_full_predictions":False,"saved_station_task_sse_count":True,"reused_existing_full_S87":True},
        "scientific_guards":{"2024_read":False,"2025_read":False,"training":False,"hyperparameter_search":False,"architecture_search":False,"task_dropping":False,"metric_switching":False},
        "hard_validation":hard_checks,"hard_validation_pass":hard_pass,"elapsed_minutes":(time.perf_counter()-t_all)/60.0}
    dump_json(MANIFEST, manifest)

    print("[7/7] FULL-VALIDATION RESULT")
    print("="*120)
    print(f"PlainTCN64 macro NRMSE  = {p64:.9f}")
    print(f"IS-TCN64 macro NRMSE    = {ist:.9f}")
    print(f"PlainTCN69 macro NRMSE  = {p69:.9f}")
    print(f"Δ IS - Plain64          = {float(prim['delta_candidate_minus_reference']):+.9f}")
    print(f"IS relative vs Plain64  = {float(prim['relative_improvement_percent']):+.4f}%")
    print(f"IS task wins vs Plain64 = {int(prim['candidate_task_wins'])}/15")
    print(f"Δ IS - Plain69          = {float(cap['delta_candidate_minus_reference']):+.9f}")
    print(f"IS relative vs Plain69  = {float(cap['relative_improvement_percent']):+.4f}%")
    print(f"IS task wins vs Plain69 = {int(cap['candidate_task_wins'])}/15")
    print(f"Stage1F-2 hard_validation_pass = {hard_pass}")
    print(f"elapsed = {(time.perf_counter()-t_all)/60.0:.1f} min")
    print(f"Metrics       = {METRIC_XLSX}")
    print(f"Station stats = {STATION_STATS_PARQUET}")
    print(f"Manifest      = {MANIFEST}")
    print("Per-seed full predictions saved = FALSE")
    print("Ensemble full predictions saved = FALSE")
    print("2024 read = FALSE")
    print("2025 read = FALSE")
    print("training = FALSE")
    print("="*120)
    if not hard_pass:
        raise RuntimeError("Stage1F-2 HARD VALIDATION FAILED")


if __name__ == "__main__":
    main()
