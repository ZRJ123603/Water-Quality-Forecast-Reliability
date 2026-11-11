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
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program11
# 11_train_main_forecast_model.py
#
# 研究目标
# -----------------------------------------------------------------------------
# 在 Program09 已固定并标准化的：
#   TRAIN      = 2022
#   VALIDATION = 2023
#   TEST       = 2024 (LOCKED)
# 上训练“观测时效感知”的多目标、多时域主预测模型。
#
# 关键科研边界
# -----------------------------------------------------------------------------
# 1) 本程序只读取 TRAIN + VALIDATION。
# 2) 本程序故意不定义 TEST index / TEST state 路径，也不创建 TEST view。
# 3) 主模型的创新点不是“使用了TCN”本身，而是：
#      - 显式使用 observation_age / information_delay /
#        time_since_last_valid / update / revision / missing-run 等异步状态；
#      - 对每个水质指标学习“观测可靠度门控”，再进行时序编码；
#      - 同时预测 5 target × 3 horizon = 15 个回归任务。
# 4) 为了保证与 Program10 PlainLSTM 的公平可解释比较：
#      - 使用同一 TRAIN budget 与 VALIDATION tuning budget；
#      - 使用相同 TRAIN-only label scaler；
#      - 主损失仍采用 pooled masked standardized MSE；
#      - 不在 Program11 同时引入额外的任务重加权损失。
# 5) 候选结构只通过 2023 VALIDATION tuning subset 选择。
# 6) 冻结 frozen_model_config.json 后，Program11 仍不读取 2024 TEST；
#    独立 TEST 评价统一留到 Program12。
#
# 模型结构：AsyncStateTCN
# -----------------------------------------------------------------------------
# 每个指标：
#   标准化 model_value_24h
#      +
#   missing / stale / update / new / revision /
#   age / delay / time_since_last_valid / consecutive_missing
#      ↓
#   learned reliability gate
#      ↓
#   indicator state token
#
# 9个指标 token + 全局状态/周期时间特征
#      ↓
#   causal TCN
#      ↓
#   15 task heads
#
# 说明：
# - TCN 只是时序骨干；
# - 真正需要在论文中验证的，是“异步信息显式建模”是否带来增益；
# - 该增益将在 Program12 与 Program16 中通过 paired comparison / ablation 证明。
# =============================================================================


# =============================================================================
# 路径
# =============================================================================

PROJECT_ROOT = _ems_work_root() / '.'

MODEL_INPUT_DIR = _ems_work_root() / 'data/model_input'
CONFIG_DIR = _ems_work_root() / 'data/configs'
MODEL_DIR = _ems_work_root() / 'data/models/main_model'
PRED_DIR = _ems_work_root() / 'data/outputs/predictions'
METRIC_DIR = _ems_work_root() / 'data/outputs/metrics'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
FIGURE_DIR = _ems_work_root() / 'data/outputs/figures'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program11'

TRAIN_INDEX = _ems_work_root() / 'data/model_input/sample_index_train.parquet'
VAL_INDEX = _ems_work_root() / 'data/model_input/sample_index_validation.parquet'
TRAIN_STATE_DIR = _ems_work_root() / 'data/model_input/train/state_shards'
VAL_STATE_DIR = _ems_work_root() / 'data/model_input/validation/state_shards'

PROGRAM09_VALIDATION = _ems_work_root() / 'data/outputs/logs/program09_validation.xlsx'
PROGRAM10_VALIDATION = _ems_work_root() / 'data/outputs/logs/program10_validation.xlsx'

SCALER_PATH = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
ORIGINAL_FEATURE_DICT = _ems_work_root() / 'data/configs/feature_dictionary.xlsx'
BASELINE_CONFIG = _ems_work_root() / 'data/configs/baseline_config_v2.xlsx'

FINAL_FEATURE_CONFIG = _ems_work_root() / 'data/configs/final_feature_config.xlsx'
SEARCH_SPACE_CONFIG = _ems_work_root() / 'data/configs/main_model_search_space.xlsx'

SEARCH_RESULTS_PATH = _ems_work_root() / 'data/outputs/logs/main_model_search_results.xlsx'
VALIDATION_PATH = _ems_work_root() / 'data/outputs/logs/program11_validation.xlsx'
SELECTION_METRICS_PATH = _ems_work_root() / 'data/outputs/metrics/main_validation_selection_metrics.xlsx'
TRAINING_CURVE_PATH = _ems_work_root() / 'data/outputs/figures/main_training_curves.png'
RUN_INFO_PATH = _ems_work_root() / 'data/interim/audit/program11_run_info.json'

# 重要：本程序故意没有 TEST_INDEX / TEST_STATE_DIR 常量。

PROGRAM_VERSION = "program11_v1.0_2026-08-08"

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASK_KEYS = [f"{t}__{h}h" for t in TARGETS for h in HORIZONS]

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

HISTORY_STEPS_MAX = 12
HISTORY_INTERVAL_HOURS = 4
HISTORY_SPAN_HOURS = 44

PER_INDICATOR_REQUIRED_SUFFIXES = [
    "model_value_24h",
    "model_missing_mask_24h",
    "stale_mask_24h",
    "update_flag",
    "new_observation_flag",
    "revision_update_flag",
    "observation_age_hours",
    "information_delay_hours",
    "time_since_last_valid_hours",
    "consecutive_missing_steps",
]

GLOBAL_REQUIRED_FEATURES = [
    "core_valid_indicator_count",
    "core_updated_indicator_count",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]


# =============================================================================
# 通用工具
# =============================================================================

def ensure_dirs() -> None:
    for p in [
        MODEL_DIR,
        PRED_DIR,
        METRIC_DIR,
        LOG_DIR,
        FIGURE_DIR,
        AUDIT_DIR,
        TEMP_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() in {
        "1", "true", "yes", "y", "是", "include", "纳入"
    }


def parse_int_list(v: Any) -> list[int]:
    return [
        int(float(x.strip()))
        for x in str(v).replace(";", ",").split(",")
        if x.strip()
    ]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_if_exists(path: Path) -> str | None:
    return sha256_file(path) if path.exists() else None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass
    except ImportError:
        pass


def choose_device(device_cfg: str) -> str:
    import torch

    d = str(device_cfg).strip().lower()
    if d == "cpu":
        return "cpu"
    if d == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求CUDA，但当前PyTorch未检测到CUDA。")
        return "cuda"
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise RuntimeError(f"未知device配置：{device_cfg}")


def open_duckdb(
    db_path: Path,
    threads: int,
    memory_limit: str,
    temp_directory: Path,
):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "Program11需要duckdb。请运行：python -m pip install duckdb"
        ) from exc

    temp_directory.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(temp_directory)}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def read_key_value_sheet(path: Path, sheet_name: str) -> dict[str, Any]:
    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    return {
        str(r["key"]).strip(): r["value"]
        for _, r in df.iterrows()
        if str(r.get("key", "")).strip()
        and str(r.get("key", "")).strip().lower() != "nan"
    }


# =============================================================================
# 配置生成
# =============================================================================

def desired_feature_name_set() -> set[str]:
    out: set[str] = set(GLOBAL_REQUIRED_FEATURES)
    for ind in INDICATORS:
        for suffix in PER_INDICATOR_REQUIRED_SUFFIXES:
            out.add(f"{ind}__{suffix}")
    return out


def infer_role(feature_name: str) -> str:
    if feature_name.endswith("__model_value_24h"):
        return "value"
    if feature_name.endswith("__model_missing_mask_24h"):
        return "missing"
    if feature_name.endswith("__stale_mask_24h"):
        return "stale"
    if feature_name.endswith("__update_flag"):
        return "update"
    if feature_name.endswith("__new_observation_flag"):
        return "new_observation"
    if feature_name.endswith("__revision_update_flag"):
        return "revision"
    if feature_name.endswith("__observation_age_hours"):
        return "age"
    if feature_name.endswith("__information_delay_hours"):
        return "delay"
    if feature_name.endswith("__time_since_last_valid_hours"):
        return "time_since_valid"
    if feature_name.endswith("__consecutive_missing_steps"):
        return "missing_run"
    if feature_name in {"hour_sin", "hour_cos", "doy_sin", "doy_cos"}:
        return "time"
    return "global_state"


def expected_transform(feature_name: str) -> str:
    if feature_name.endswith(
        (
            "__observation_age_hours",
            "__information_delay_hours",
            "__time_since_last_valid_hours",
            "__consecutive_missing_steps",
        )
    ):
        return "Program09 log1p + TRAIN z-score"
    if feature_name.endswith("__model_value_24h"):
        return "Program09 TRAIN z-score"
    if feature_name in {
        "core_valid_indicator_count",
        "core_updated_indicator_count",
    }:
        return "Program09 TRAIN z-score"
    return "passthrough"


def write_default_feature_config(overwrite: bool) -> None:
    if FINAL_FEATURE_CONFIG.exists() and not overwrite:
        print(f"特征配置已存在：{FINAL_FEATURE_CONFIG}")
        return

    desired = desired_feature_name_set()

    if ORIGINAL_FEATURE_DICT.exists():
        src = pd.read_excel(
            ORIGINAL_FEATURE_DICT,
            sheet_name="features",
            engine="openpyxl",
        )
        available = src["feature_name"].astype(str).tolist()
        meta_by_name = {
            str(r["feature_name"]): r
            for _, r in src.iterrows()
        }
    else:
        available = sorted(desired)
        meta_by_name = {}

    rows = []
    order = 0

    # 先按指标、固定语义顺序排列，保证跨运行稳定。
    ordered_names = []
    for ind in INDICATORS:
        for suffix in PER_INDICATOR_REQUIRED_SUFFIXES:
            ordered_names.append(f"{ind}__{suffix}")
    ordered_names.extend(GLOBAL_REQUIRED_FEATURES)

    for name in ordered_names:
        meta = meta_by_name.get(name, {})
        indicator = ""
        if "__" in name:
            indicator = name.split("__", 1)[0]

        include = name in desired and name in set(available)
        reason = (
            "主模型预声明异步/时效输入"
            if include
            else "源特征字典中不存在，运行时硬门禁将阻止正式训练"
        )

        rows.append({
            "order": order,
            "feature_name": name,
            "indicator": indicator,
            "feature_role": infer_role(name),
            "include": int(include),
            "expected_transform": expected_transform(name),
            "reason": reason,
            "source_main_model_include": (
                meta.get("main_model_include", "")
                if isinstance(meta, dict)
                else ""
            ),
        })
        order += 1

    notes = pd.DataFrame([
        {
            "item": "innovation boundary",
            "description": (
                "创新边界是显式利用观测年龄、信息时延、更新/修订、连续缺测等"
                "异步状态；TCN本身不作为创新点。"
            ),
        },
        {
            "item": "station embedding",
            "description": (
                "Program11主分析默认不加入station_id embedding，避免把站点记忆"
                "与异步信息贡献混在一起；未见站点能力留到Program17独立验证。"
            ),
        },
        {
            "item": "redundant masks",
            "description": (
                "不同时纳入observed/source_missing/fresh_mask等高度冗余状态；"
                "主分析保留model_missing + stale + update/new/revision等预声明状态。"
            ),
        },
        {
            "item": "scaling",
            "description": (
                "Program11不重新拟合任何输入/标签scaler；直接使用Program09的TRAIN-only结果。"
            ),
        },
    ])

    with pd.ExcelWriter(FINAL_FEATURE_CONFIG, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(
            writer,
            sheet_name="features",
            index=False,
        )
        notes.to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )


def write_default_search_space(overwrite: bool) -> None:
    if SEARCH_SPACE_CONFIG.exists() and not overwrite:
        print(f"搜索空间配置已存在：{SEARCH_SPACE_CONFIG}")
        return

    runtime_rows = [
        {"key": "formal_train_budget_samples", "value": 600000,
         "notes": "必须与Program10 baseline formal train budget一致。"},
        {"key": "formal_validation_tuning_samples", "value": 120000,
         "notes": "必须与Program10 validation tuning budget一致。"},
        {"key": "pilot_station_count", "value": 30,
         "notes": "与Program10 PILOT一致。"},
        {"key": "pilot_train_budget_samples", "value": 20000,
         "notes": "与Program10 PILOT一致。"},
        {"key": "pilot_validation_eval_samples", "value": 15000,
         "notes": "PILOT逐样本预测预算。"},
        {"key": "pilot_validation_tuning_samples", "value": 6000,
         "notes": "与Program10 PILOT tuning一致。"},
        {"key": "search_seed", "value": 2026,
         "notes": "候选结构搜索固定单一seed，避免搜索成本失控。"},
        {"key": "search_max_epochs", "value": 8,
         "notes": "候选结构搜索最大epoch。"},
        {"key": "search_patience", "value": 2,
         "notes": "仅2023 validation tuning用于早停。"},
        {"key": "final_max_epochs", "value": 14,
         "notes": "冻结结构后每个最终seed最大epoch。"},
        {"key": "final_patience", "value": 4,
         "notes": "最终seed仍只用2023 validation tuning early stopping。"},
        {"key": "final_seeds", "value": "2026,2027,2028",
         "notes": "正式Program11至少3个seed。"},
        {"key": "batch_size", "value": 512,
         "notes": "CPU/GPU内存不足时可降到256；属于计算参数，不改变数据划分。"},
        {"key": "gradient_clip_norm", "value": 1.0,
         "notes": "防梯度爆炸。"},
        {"key": "lr_plateau_factor", "value": 0.5,
         "notes": "ReduceLROnPlateau。"},
        {"key": "lr_plateau_patience", "value": 1,
         "notes": "ReduceLROnPlateau。"},
        {"key": "min_learning_rate", "value": 1e-5,
         "notes": "学习率下限。"},
        {"key": "prediction_chunk_days", "value": 2,
         "notes": "主模型特征多，按2天分块控制内存。"},
        {"key": "device", "value": "auto",
         "notes": "auto/cpu/cuda。"},
        {"key": "loss_mode", "value": "pooled_masked_scaled_mse",
         "notes": "保持与Program10 PlainLSTM同类损失定义，避免同时改结构和损失。"},
    ]

    candidates = pd.DataFrame([
        {
            "candidate_id": "A12_64_L2_D010",
            "active": 1,
            "history_steps": 12,
            "d_model": 64,
            "tcn_blocks": 2,
            "kernel_size": 3,
            "dropout": 0.10,
            "indicator_dim": 8,
            "gate_hidden": 16,
            "head_hidden": 64,
            "learning_rate": 1.0e-3,
            "weight_decay": 1.0e-4,
            "description": "12步/64维/2层，主候选",
        },
        {
            "candidate_id": "B08_64_L2_D010",
            "active": 1,
            "history_steps": 8,
            "d_model": 64,
            "tcn_blocks": 2,
            "kernel_size": 3,
            "dropout": 0.10,
            "indicator_dim": 8,
            "gate_hidden": 16,
            "head_hidden": 64,
            "learning_rate": 1.0e-3,
            "weight_decay": 1.0e-4,
            "description": "比较较短历史窗口",
        },
        {
            "candidate_id": "C12_96_L2_D015",
            "active": 1,
            "history_steps": 12,
            "d_model": 96,
            "tcn_blocks": 2,
            "kernel_size": 3,
            "dropout": 0.15,
            "indicator_dim": 10,
            "gate_hidden": 20,
            "head_hidden": 80,
            "learning_rate": 7.0e-4,
            "weight_decay": 1.0e-4,
            "description": "比较隐藏维度和dropout",
        },
        {
            "candidate_id": "D12_64_L3_D020",
            "active": 1,
            "history_steps": 12,
            "d_model": 64,
            "tcn_blocks": 3,
            "kernel_size": 3,
            "dropout": 0.20,
            "indicator_dim": 8,
            "gate_hidden": 16,
            "head_hidden": 64,
            "learning_rate": 5.0e-4,
            "weight_decay": 1.0e-4,
            "description": "比较更深TCN和更强dropout",
        },
    ])

    notes = pd.DataFrame([
        {
            "item": "search protocol",
            "description": (
                "候选模型使用同一TRAIN budget、同一validation tuning subset、同一search seed；"
                "仅依据best validation pooled masked scaled MSE选择。"
            ),
        },
        {
            "item": "fair comparison",
            "description": (
                "主模型仍采用Program09固定数据、TRAIN-only scaler和Program10同量级训练预算；"
                "不读取2024 TEST。"
            ),
        },
        {
            "item": "freeze",
            "description": (
                "候选结构选定后立即写frozen_model_config.json；之后最终3 seeds不得再改变结构。"
            ),
        },
    ])

    with pd.ExcelWriter(SEARCH_SPACE_CONFIG, engine="openpyxl") as writer:
        pd.DataFrame(runtime_rows).to_excel(
            writer,
            sheet_name="runtime",
            index=False,
        )
        candidates.to_excel(
            writer,
            sheet_name="candidates",
            index=False,
        )
        notes.to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )


def prepare_configs(overwrite: bool) -> None:
    ensure_dirs()
    write_default_feature_config(overwrite)
    write_default_search_space(overwrite)
    print()
    print("Program11配置准备完成：")
    print(f"  {FINAL_FEATURE_CONFIG}")
    print(f"  {SEARCH_SPACE_CONFIG}")
    print("请人工打开核对后，再运行PILOT。")


# =============================================================================
# 配置读取与硬规则
# =============================================================================

@dataclass
class RuntimeConfig:
    formal_train_budget_samples: int
    formal_validation_tuning_samples: int
    pilot_station_count: int
    pilot_train_budget_samples: int
    pilot_validation_eval_samples: int
    pilot_validation_tuning_samples: int
    search_seed: int
    search_max_epochs: int
    search_patience: int
    final_max_epochs: int
    final_patience: int
    final_seeds: list[int]
    batch_size: int
    gradient_clip_norm: float
    lr_plateau_factor: float
    lr_plateau_patience: int
    min_learning_rate: float
    prediction_chunk_days: int
    device: str
    loss_mode: str


def read_runtime_config() -> RuntimeConfig:
    raw = read_key_value_sheet(SEARCH_SPACE_CONFIG, "runtime")

    cfg = RuntimeConfig(
        formal_train_budget_samples=int(float(raw["formal_train_budget_samples"])),
        formal_validation_tuning_samples=int(float(raw["formal_validation_tuning_samples"])),
        pilot_station_count=int(float(raw["pilot_station_count"])),
        pilot_train_budget_samples=int(float(raw["pilot_train_budget_samples"])),
        pilot_validation_eval_samples=int(float(raw["pilot_validation_eval_samples"])),
        pilot_validation_tuning_samples=int(float(raw["pilot_validation_tuning_samples"])),
        search_seed=int(float(raw["search_seed"])),
        search_max_epochs=int(float(raw["search_max_epochs"])),
        search_patience=int(float(raw["search_patience"])),
        final_max_epochs=int(float(raw["final_max_epochs"])),
        final_patience=int(float(raw["final_patience"])),
        final_seeds=parse_int_list(raw["final_seeds"]),
        batch_size=int(float(raw["batch_size"])),
        gradient_clip_norm=float(raw["gradient_clip_norm"]),
        lr_plateau_factor=float(raw["lr_plateau_factor"]),
        lr_plateau_patience=int(float(raw["lr_plateau_patience"])),
        min_learning_rate=float(raw["min_learning_rate"]),
        prediction_chunk_days=int(float(raw["prediction_chunk_days"])),
        device=str(raw["device"]).strip().lower(),
        loss_mode=str(raw["loss_mode"]).strip().lower(),
    )

    if len(cfg.final_seeds) < 3:
        raise RuntimeError("Program11正式配置要求final_seeds至少3个。")

    if cfg.loss_mode != "pooled_masked_scaled_mse":
        raise RuntimeError(
            "Program11 v1.0固定loss_mode=pooled_masked_scaled_mse，"
            "避免与PlainLSTM比较时同时改变结构和loss。"
        )

    return cfg


def read_candidate_configs() -> list[dict[str, Any]]:
    df = pd.read_excel(
        SEARCH_SPACE_CONFIG,
        sheet_name="candidates",
        engine="openpyxl",
    )
    df["active_bool"] = df["active"].map(parse_bool)
    df = df.loc[df["active_bool"]].copy()

    if len(df) < 3:
        raise RuntimeError("Program11候选结构至少需要3个active方案。")

    out = []
    for r in df.itertuples(index=False):
        item = {
            "candidate_id": str(r.candidate_id),
            "history_steps": int(r.history_steps),
            "d_model": int(r.d_model),
            "tcn_blocks": int(r.tcn_blocks),
            "kernel_size": int(r.kernel_size),
            "dropout": float(r.dropout),
            "indicator_dim": int(r.indicator_dim),
            "gate_hidden": int(r.gate_hidden),
            "head_hidden": int(r.head_hidden),
            "learning_rate": float(r.learning_rate),
            "weight_decay": float(r.weight_decay),
        }

        if not (4 <= item["history_steps"] <= HISTORY_STEPS_MAX):
            raise RuntimeError(
                f"{item['candidate_id']} history_steps必须在4~12之间。"
            )
        if item["kernel_size"] < 2:
            raise RuntimeError(
                f"{item['candidate_id']} kernel_size至少为2。"
            )
        out.append(item)

    return out


def read_feature_config() -> pd.DataFrame:
    df = pd.read_excel(
        FINAL_FEATURE_CONFIG,
        sheet_name="features",
        engine="openpyxl",
    )

    required = {
        "order", "feature_name", "indicator",
        "feature_role", "include",
    }
    if not required.issubset(df.columns):
        raise RuntimeError(
            f"final_feature_config.xlsx缺列：{required - set(df.columns)}"
        )

    df["include_bool"] = df["include"].map(parse_bool)
    df = (
        df.loc[df["include_bool"]]
        .sort_values("order")
        .reset_index(drop=True)
    )

    names = df["feature_name"].astype(str).tolist()

    expected = desired_feature_name_set()
    missing_expected = sorted(expected - set(names))
    extra = sorted(set(names) - expected)

    if missing_expected:
        raise RuntimeError(
            "final_feature_config缺少预声明异步主特征：\n"
            + "\n".join(missing_expected)
        )
    if extra:
        raise RuntimeError(
            "final_feature_config出现未预声明额外特征。"
            "为避免事后加特征，请先明确科研理由后修改Program11版本：\n"
            + "\n".join(extra)
        )

    if len(names) != len(set(names)):
        raise RuntimeError("final_feature_config存在重复feature_name。")

    return df


def read_baseline_budgets() -> dict[str, int]:
    raw = read_key_value_sheet(BASELINE_CONFIG, "config")
    return {
        "formal_train": int(float(raw["train_budget_samples"])),
        "formal_val_tune": int(float(raw["validation_tuning_samples"])),
        "pilot_stations": int(float(raw["pilot_station_count"])),
        "pilot_train": int(float(raw["pilot_train_budget_samples"])),
        "pilot_val_eval": int(float(raw["pilot_validation_eval_samples"])),
        "pilot_val_tune": int(float(raw["pilot_validation_tuning_samples"])),
    }


def validate_inputs_and_guards(
    runtime: RuntimeConfig,
    feature_df: pd.DataFrame,
) -> dict[str, Any]:
    required_paths = [
        TRAIN_INDEX,
        VAL_INDEX,
        PROGRAM09_VALIDATION,
        PROGRAM10_VALIDATION,
        SCALER_PATH,
        BASELINE_CONFIG,
        FINAL_FEATURE_CONFIG,
        SEARCH_SPACE_CONFIG,
    ]

    missing = [str(p) for p in required_paths if not p.exists()]
    if not TRAIN_STATE_DIR.exists():
        missing.append(str(TRAIN_STATE_DIR))
    if not VAL_STATE_DIR.exists():
        missing.append(str(VAL_STATE_DIR))

    if missing:
        raise FileNotFoundError(
            "Program11缺少必要输入：\n" + "\n".join(missing)
        )

    p09 = pd.read_excel(PROGRAM09_VALIDATION, engine="openpyxl")
    p10 = pd.read_excel(PROGRAM10_VALIDATION, engine="openpyxl")

    if "hard_validation_pass" not in p09.columns or not parse_bool(
        p09.loc[0, "hard_validation_pass"]
    ):
        raise RuntimeError("Program09 hard_validation_pass != TRUE，禁止Program11。")

    if "hard_validation_pass" not in p10.columns or not parse_bool(
        p10.loc[0, "hard_validation_pass"]
    ):
        raise RuntimeError("Program10 hard_validation_pass != TRUE，禁止Program11。")

    baseline = read_baseline_budgets()
    budget_checks = {
        "formal_train_budget_matches_baseline": (
            runtime.formal_train_budget_samples == baseline["formal_train"]
        ),
        "formal_validation_tuning_matches_baseline": (
            runtime.formal_validation_tuning_samples == baseline["formal_val_tune"]
        ),
        "pilot_station_count_matches_baseline": (
            runtime.pilot_station_count == baseline["pilot_stations"]
        ),
        "pilot_train_budget_matches_baseline": (
            runtime.pilot_train_budget_samples == baseline["pilot_train"]
        ),
        "pilot_validation_eval_matches_baseline": (
            runtime.pilot_validation_eval_samples == baseline["pilot_val_eval"]
        ),
        "pilot_validation_tuning_matches_baseline": (
            runtime.pilot_validation_tuning_samples == baseline["pilot_val_tune"]
        ),
    }

    if not all(budget_checks.values()):
        bad = [k for k, v in budget_checks.items() if not v]
        raise RuntimeError(
            "Program11训练预算必须与Program10一致，以下项目不一致：\n"
            + "\n".join(bad)
        )

    return {
        **budget_checks,
        "program09_hard_validation_pass": True,
        "program10_hard_validation_pass": True,
        "configured_feature_count": int(len(feature_df)),
    }


# =============================================================================
# DuckDB views / scope / budget
# =============================================================================

def create_views(con: Any) -> None:
    train_glob = qpath(TRAIN_STATE_DIR / "**" / "*.parquet")
    val_glob = qpath(VAL_STATE_DIR / "**" / "*.parquet")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW train_index AS
        SELECT * FROM read_parquet('{qpath(TRAIN_INDEX)}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW val_index AS
        SELECT * FROM read_parquet('{qpath(VAL_INDEX)}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW train_states AS
        SELECT *
        FROM read_parquet('{train_glob}', hive_partitioning=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW val_states AS
        SELECT *
        FROM read_parquet('{val_glob}', hive_partitioning=true)
        """
    )

    # 科研硬规则：没有test view。


def validate_state_features(
    con: Any,
    feature_df: pd.DataFrame,
) -> dict[str, Any]:
    feature_names = feature_df["feature_name"].astype(str).tolist()

    tr_cols = set(
        con.execute("DESCRIBE train_states")
        .df()["column_name"].astype(str)
    )
    va_cols = set(
        con.execute("DESCRIBE val_states")
        .df()["column_name"].astype(str)
    )

    missing_train = [f for f in feature_names if f not in tr_cols]
    missing_val = [f for f in feature_names if f not in va_cols]

    if missing_train or missing_val:
        raise RuntimeError(
            "Program11配置特征与Program09 state shards不一致。\n"
            f"TRAIN缺失：{missing_train[:20]}\n"
            f"VALIDATION缺失：{missing_val[:20]}"
        )

    group_presence = {
        "has_value": any(x.endswith("__model_value_24h") for x in feature_names),
        "has_missing": any(x.endswith("__model_missing_mask_24h") for x in feature_names),
        "has_update": any(x.endswith("__update_flag") for x in feature_names),
        "has_new_observation": any(x.endswith("__new_observation_flag") for x in feature_names),
        "has_revision": any(x.endswith("__revision_update_flag") for x in feature_names),
        "has_age": any(x.endswith("__observation_age_hours") for x in feature_names),
        "has_delay": any(x.endswith("__information_delay_hours") for x in feature_names),
        "has_time_since_valid": any(x.endswith("__time_since_last_valid_hours") for x in feature_names),
        "has_missing_run": any(x.endswith("__consecutive_missing_steps") for x in feature_names),
        "has_time_features": all(x in feature_names for x in ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]),
    }

    if not all(group_presence.values()):
        bad = [k for k, v in group_presence.items() if not v]
        raise RuntimeError(
            "Program11缺少必要的异步/时效特征组："
            + ", ".join(bad)
        )

    return {
        "train_feature_names_match": True,
        "validation_feature_names_match": True,
        **group_presence,
    }


def create_scope_and_budgets(
    con: Any,
    runtime: RuntimeConfig,
    pilot: bool,
) -> dict[str, int]:
    con.execute("DROP TABLE IF EXISTS scope_stations")

    if pilot:
        con.execute(
            f"""
            CREATE TABLE scope_stations AS
            WITH tr AS (
                SELECT station_id, count(*) n
                FROM train_index
                GROUP BY station_id
            ),
            va AS (
                SELECT station_id, count(*) n
                FROM val_index
                GROUP BY station_id
            )
            SELECT tr.station_id
            FROM tr
            INNER JOIN va USING(station_id)
            WHERE tr.n > 0 AND va.n > 0
            ORDER BY md5(CAST(tr.station_id AS VARCHAR))
            LIMIT {runtime.pilot_station_count}
            """
        )
    else:
        con.execute(
            """
            CREATE TABLE scope_stations AS
            SELECT DISTINCT station_id
            FROM train_index
            """
        )

    con.execute("DROP TABLE IF EXISTS scoped_train")
    con.execute(
        """
        CREATE TABLE scoped_train AS
        SELECT i.sample_id
        FROM train_index i
        INNER JOIN scope_stations s USING(station_id)
        """
    )

    con.execute("DROP TABLE IF EXISTS scoped_val")
    con.execute(
        """
        CREATE TABLE scoped_val AS
        SELECT i.sample_id
        FROM val_index i
        INNER JOIN scope_stations s USING(station_id)
        """
    )

    train_cap = (
        runtime.pilot_train_budget_samples
        if pilot else runtime.formal_train_budget_samples
    )
    val_eval_cap = (
        runtime.pilot_validation_eval_samples
        if pilot else 0
    )
    val_tune_cap = (
        runtime.pilot_validation_tuning_samples
        if pilot else runtime.formal_validation_tuning_samples
    )

    train_total = int(
        con.execute("SELECT count(*) FROM scoped_train").fetchone()[0]
    )
    val_total = int(
        con.execute("SELECT count(*) FROM scoped_val").fetchone()[0]
    )

    train_cap = min(train_cap, train_total)

    con.execute("DROP TABLE IF EXISTS train_budget")
    con.execute(
        f"""
        CREATE TABLE train_budget AS
        SELECT sample_id
        FROM scoped_train
        ORDER BY md5(CAST(sample_id AS VARCHAR))
        LIMIT {train_cap}
        """
    )

    con.execute("DROP TABLE IF EXISTS validation_eval")
    if val_eval_cap and val_eval_cap < val_total:
        con.execute(
            f"""
            CREATE TABLE validation_eval AS
            SELECT sample_id
            FROM scoped_val
            ORDER BY md5(CAST(sample_id AS VARCHAR))
            LIMIT {val_eval_cap}
            """
        )
    else:
        con.execute(
            """
            CREATE TABLE validation_eval AS
            SELECT sample_id
            FROM scoped_val
            """
        )

    val_eval_n = int(
        con.execute("SELECT count(*) FROM validation_eval").fetchone()[0]
    )
    val_tune_cap = min(val_tune_cap, val_eval_n)

    con.execute("DROP TABLE IF EXISTS validation_tuning")
    con.execute(
        f"""
        CREATE TABLE validation_tuning AS
        SELECT sample_id
        FROM validation_eval
        ORDER BY md5(CAST(sample_id AS VARCHAR))
        LIMIT {val_tune_cap}
        """
    )

    overlap = int(
        con.execute(
            """
            SELECT count(*)
            FROM train_budget t
            INNER JOIN validation_eval v USING(sample_id)
            """
        ).fetchone()[0]
    )

    return {
        "scope_stations": int(
            con.execute("SELECT count(*) FROM scope_stations").fetchone()[0]
        ),
        "scoped_train_total": train_total,
        "scoped_val_total": val_total,
        "train_budget": int(
            con.execute("SELECT count(*) FROM train_budget").fetchone()[0]
        ),
        "validation_eval": val_eval_n,
        "validation_tuning": int(
            con.execute("SELECT count(*) FROM validation_tuning").fetchone()[0]
        ),
        "train_validation_overlap": overlap,
    }


# =============================================================================
# 标签与特征结构
# =============================================================================

def load_scaler() -> dict[str, Any]:
    return json.loads(SCALER_PATH.read_text(encoding="utf-8"))


def task_specs(scaler: dict[str, Any]) -> list[dict[str, Any]]:
    out = []

    for target in TARGETS:
        for h in HORIZONS:
            key = f"{target}__{h}h"

            if key not in scaler["label_scalers"]:
                raise RuntimeError(
                    f"scaler_parameters_v1.json缺少label scaler：{key}"
                )

            s = scaler["label_scalers"][key]

            out.append({
                "key": key,
                "target": target,
                "horizon": h,
                "label_col": f"{target}__label_{h}h",
                "label_scaled_col": f"{target}__label_scaled_{h}h",
                "mask_col": f"{target}__label_mask_{h}h",
                "target_time_col": f"target_time_{h}h",
                "mean": float(s["mean"]),
                "std": float(s["std"]),
                "p01_train": float(s["p01_train"]),
                "p99_train": float(s["p99_train"]),
            })

    if len(out) != 15:
        raise RuntimeError(f"Program11输出任务必须为15，实际={len(out)}")

    return out


@dataclass
class FeatureSpec:
    feature_names: list[str]
    indicators: list[str]
    value_index: dict[str, int]
    state_index: dict[str, list[int]]
    global_index: list[int]
    role_by_feature: dict[str, str]


def build_feature_spec(feature_df: pd.DataFrame) -> FeatureSpec:
    names = feature_df["feature_name"].astype(str).tolist()
    role = dict(
        zip(
            feature_df["feature_name"].astype(str),
            feature_df["feature_role"].astype(str),
        )
    )
    name_to_idx = {name: i for i, name in enumerate(names)}

    value_index = {}
    state_index = {}

    for ind in INDICATORS:
        value = f"{ind}__model_value_24h"
        if value not in name_to_idx:
            raise RuntimeError(f"缺少主数值特征：{value}")
        value_index[ind] = name_to_idx[value]

        states = []
        for suffix in PER_INDICATOR_REQUIRED_SUFFIXES:
            if suffix == "model_value_24h":
                continue
            name = f"{ind}__{suffix}"
            if name not in name_to_idx:
                raise RuntimeError(f"缺少指标状态特征：{name}")
            states.append(name_to_idx[name])
        state_index[ind] = states

    indicator_feature_names = {
        f"{ind}__{suffix}"
        for ind in INDICATORS
        for suffix in PER_INDICATOR_REQUIRED_SUFFIXES
    }

    global_index = [
        i for i, name in enumerate(names)
        if name not in indicator_feature_names
    ]

    if len(global_index) != len(GLOBAL_REQUIRED_FEATURES):
        raise RuntimeError(
            "Program11全局特征数量与预声明不一致："
            f"expected={len(GLOBAL_REQUIRED_FEATURES)}, actual={len(global_index)}"
        )

    return FeatureSpec(
        feature_names=names,
        indicators=list(INDICATORS),
        value_index=value_index,
        state_index=state_index,
        global_index=global_index,
        role_by_feature=role,
    )


# =============================================================================
# 时序SQL与memmap
# =============================================================================

def selected_time_bounds(
    con: Any,
    table_name: str,
    index_view: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    row = con.execute(
        f"""
        SELECT
            min(i.decision_time) AS tmin,
            max(i.decision_time) AS tmax
        FROM {index_view} i
        INNER JOIN {table_name} b USING(sample_id)
        """
    ).df().iloc[0]

    if pd.isna(row["tmin"]) or pd.isna(row["tmax"]):
        raise RuntimeError(f"{table_name}没有样本。")

    return pd.Timestamp(row["tmin"]), pd.Timestamp(row["tmax"])


def iter_time_chunks(
    tmin: pd.Timestamp,
    tmax: pd.Timestamp,
    chunk_days: int,
):
    cur = pd.Timestamp(tmin).floor("D")
    stop = pd.Timestamp(tmax) + pd.Timedelta(hours=4)
    step = pd.Timedelta(days=max(1, int(chunk_days)))

    while cur < stop:
        nxt = min(cur + step, stop)
        yield cur, nxt
        cur = nxt


def sequence_aliases(feature_count: int) -> list[str]:
    return [
        f"x__t{ti:02d}__f{fi:03d}"
        for ti in range(HISTORY_STEPS_MAX)
        for fi in range(feature_count)
    ]


def sequence_query(
    table_name: str,
    index_view: str,
    state_view: str,
    feature_names: list[str],
    tasks: list[dict[str, Any]],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
) -> str:
    # 为chunk开始处提供完整44h历史context。
    state_start = chunk_start - pd.Timedelta(hours=HISTORY_SPAN_HOURS)

    lag_exprs = []
    aliases = []

    for ti in range(HISTORY_STEPS_MAX):
        lag_n = HISTORY_STEPS_MAX - 1 - ti
        for fi, f in enumerate(feature_names):
            alias = f"x__t{ti:02d}__f{fi:03d}"
            aliases.append(alias)
            lag_exprs.append(
                f'lag("{f}", {lag_n}) OVER w AS "{alias}"'
            )

    label_exprs = []
    for t in tasks:
        label_exprs.extend([
            f'i."{t["label_scaled_col"]}"',
            f'i."{t["label_col"]}"',
            f'i."{t["mask_col"]}"',
        ])

    target_times = []
    for h in HORIZONS:
        target_times.append(f'i."target_time_{h}h"')

    return f"""
        WITH base AS (
            SELECT *
            FROM {state_view}
            WHERE decision_time >= TIMESTAMP '{state_start.strftime("%Y-%m-%d %H:%M:%S")}'
              AND decision_time <  TIMESTAMP '{chunk_end.strftime("%Y-%m-%d %H:%M:%S")}'
        ),
        lagged AS (
            SELECT
                station_id,
                decision_time,
                lag(decision_time, 11) OVER w AS lag11_time,
                {", ".join(lag_exprs)}
            FROM base
            WINDOW w AS (
                PARTITION BY station_id
                ORDER BY decision_time
            )
        )
        SELECT
            i.sample_id,
            i.station_id,
            i.decision_time,
            {", ".join(target_times)},
            {", ".join(label_exprs)},
            l.lag11_time,
            {", ".join(f'l."{a}"' for a in aliases)}
        FROM {index_view} i
        INNER JOIN {table_name} b USING(sample_id)
        INNER JOIN lagged l
          ON i.station_id=l.station_id
         AND i.decision_time=l.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime("%Y-%m-%d %H:%M:%S")}'
          AND i.decision_time <  TIMESTAMP '{chunk_end.strftime("%Y-%m-%d %H:%M:%S")}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
    """


def build_sequence_memmaps(
    con: Any,
    runtime: RuntimeConfig,
    table_name: str,
    index_view: str,
    state_view: str,
    feature_spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    out_prefix: Path,
) -> dict[str, Any]:
    n = int(
        con.execute(f"SELECT count(*) FROM {table_name}").fetchone()[0]
    )
    f = len(feature_spec.feature_names)
    k = len(tasks)

    x_path = Path(str(out_prefix) + "_x.dat")
    y_path = Path(str(out_prefix) + "_y.dat")
    m_path = Path(str(out_prefix) + "_m.dat")

    for p in [x_path, y_path, m_path]:
        safe_remove(p)

    X = np.memmap(
        x_path,
        dtype="float32",
        mode="w+",
        shape=(n, HISTORY_STEPS_MAX, f),
    )
    Y = np.memmap(
        y_path,
        dtype="float32",
        mode="w+",
        shape=(n, k),
    )
    M = np.memmap(
        m_path,
        dtype="uint8",
        mode="w+",
        shape=(n, k),
    )

    tmin, tmax = selected_time_bounds(con, table_name, index_view)
    aliases = sequence_aliases(f)

    offset = 0
    gap_errors = 0

    for chunk_start, chunk_end in iter_time_chunks(
        tmin,
        tmax,
        runtime.prediction_chunk_days,
    ):
        df = con.execute(
            sequence_query(
                table_name,
                index_view,
                state_view,
                feature_spec.feature_names,
                tasks,
                chunk_start,
                chunk_end,
            )
        ).df()

        if df.empty:
            continue

        dt = pd.to_datetime(df["decision_time"])
        lag11 = pd.to_datetime(df["lag11_time"])
        gap_errors += int(
            (
                (dt - lag11)
                != pd.Timedelta(hours=HISTORY_SPAN_HOURS)
            ).sum()
        )

        x = (
            df[aliases]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(len(df), HISTORY_STEPS_MAX, f)
        )

        y = np.column_stack([
            df[t["label_scaled_col"]].to_numpy(dtype=np.float32)
            for t in tasks
        ])
        m = np.column_stack([
            df[t["mask_col"]].fillna(0).to_numpy(dtype=np.uint8)
            for t in tasks
        ])

        end = offset + len(df)

        if end > n:
            raise RuntimeError("sequence memmap写入超出预期长度。")

        X[offset:end] = x
        Y[offset:end] = np.nan_to_num(y, nan=0.0)
        M[offset:end] = m

        offset = end

    X.flush()
    Y.flush()
    M.flush()

    if offset != n:
        raise RuntimeError(
            f"sequence memmap行数不一致：expected={n}, actual={offset}"
        )

    if gap_errors != 0:
        raise RuntimeError(
            f"Program11发现 {gap_errors} 个12步历史时间间隔错误。"
        )

    return {
        "x_path": x_path,
        "y_path": y_path,
        "m_path": m_path,
        "n": n,
        "steps": HISTORY_STEPS_MAX,
        "features": f,
        "tasks": k,
        "gap_errors": gap_errors,
    }


class MemmapDataset:
    """
    简单torch Dataset封装。
    """

    def __init__(
        self,
        meta: dict[str, Any],
    ) -> None:
        import torch

        self.torch = torch
        self.meta = meta

        self.X = np.memmap(
            meta["x_path"],
            dtype="float32",
            mode="r",
            shape=(
                meta["n"],
                meta["steps"],
                meta["features"],
            ),
        )
        self.Y = np.memmap(
            meta["y_path"],
            dtype="float32",
            mode="r",
            shape=(meta["n"], meta["tasks"]),
        )
        self.M = np.memmap(
            meta["m_path"],
            dtype="uint8",
            mode="r",
            shape=(meta["n"], meta["tasks"]),
        )

    def __len__(self) -> int:
        return int(self.meta["n"])

    def __getitem__(self, idx: int):
        # np.array(..., copy=True)避免只读memmap传入torch的warning。
        return (
            self.torch.from_numpy(np.array(self.X[idx], copy=True)),
            self.torch.from_numpy(np.array(self.Y[idx], copy=True)),
            self.torch.from_numpy(
                np.array(self.M[idx], copy=True).astype(np.float32)
            ),
        )


# =============================================================================
# 模型
# =============================================================================

def build_model(
    feature_spec: FeatureSpec,
    candidate: dict[str, Any],
    output_dim: int,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CausalConv1d(nn.Module):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            dilation: int,
        ) -> None:
            super().__init__()
            self.left_pad = (kernel_size - 1) * dilation
            self.conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=0,
            )

        def forward(self, x):
            x = F.pad(x, (self.left_pad, 0))
            return self.conv(x)

    class ResidualTCNBlock(nn.Module):
        def __init__(
            self,
            channels: int,
            kernel_size: int,
            dilation: int,
            dropout: float,
        ) -> None:
            super().__init__()

            self.conv1 = CausalConv1d(
                channels, channels, kernel_size, dilation
            )
            self.norm1 = nn.GroupNorm(1, channels)
            self.conv2 = CausalConv1d(
                channels, channels, kernel_size, dilation
            )
            self.norm2 = nn.GroupNorm(1, channels)
            self.dropout = nn.Dropout(dropout)
            self.act = nn.GELU()

        def forward(self, x):
            residual = x

            y = self.conv1(x)
            y = self.norm1(y)
            y = self.act(y)
            y = self.dropout(y)

            y = self.conv2(y)
            y = self.norm2(y)
            y = self.act(y)
            y = self.dropout(y)

            return self.act(y + residual)

    class AsyncStateTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            self.history_steps = int(candidate["history_steps"])
            self.indicators = feature_spec.indicators
            self.value_index = feature_spec.value_index
            self.state_index = feature_spec.state_index
            self.global_index = feature_spec.global_index

            indicator_dim = int(candidate["indicator_dim"])
            gate_hidden = int(candidate["gate_hidden"])
            d_model = int(candidate["d_model"])
            head_hidden = int(candidate["head_hidden"])
            dropout = float(candidate["dropout"])

            self.gates = nn.ModuleDict()
            self.indicator_encoders = nn.ModuleDict()

            for ind in self.indicators:
                state_dim = len(self.state_index[ind])

                self.gates[ind] = nn.Sequential(
                    nn.Linear(state_dim, gate_hidden),
                    nn.GELU(),
                    nn.Linear(gate_hidden, 1),
                    nn.Sigmoid(),
                )

                self.indicator_encoders[ind] = nn.Sequential(
                    nn.Linear(state_dim + 1, indicator_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )

            combined_dim = (
                len(self.indicators) * indicator_dim
                + len(self.global_index)
            )

            self.input_projection = nn.Sequential(
                nn.Linear(combined_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.tcn = nn.ModuleList([
                ResidualTCNBlock(
                    channels=d_model,
                    kernel_size=int(candidate["kernel_size"]),
                    dilation=2 ** block_idx,
                    dropout=dropout,
                )
                for block_idx in range(int(candidate["tcn_blocks"]))
            ])

            self.heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, head_hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(head_hidden, 1),
                )
                for _ in range(output_dim)
            ])

        def forward(self, x):
            # x: [B, 12, F]
            x = x[:, -self.history_steps:, :]

            tokens = []

            for ind in self.indicators:
                value = x[:, :, self.value_index[ind]].unsqueeze(-1)
                states = x[:, :, self.state_index[ind]]

                reliability = self.gates[ind](states)
                gated_value = value * reliability

                token = self.indicator_encoders[ind](
                    torch.cat([gated_value, states], dim=-1)
                )
                tokens.append(token)

            global_state = x[:, :, self.global_index]
            z = torch.cat(tokens + [global_state], dim=-1)

            z = self.input_projection(z)  # [B,T,C]
            z = z.transpose(1, 2)         # [B,C,T]

            for block in self.tcn:
                z = block(z)

            h = z[:, :, -1]

            outputs = [
                head(h)
                for head in self.heads
            ]

            return torch.cat(outputs, dim=1)

    return AsyncStateTCN()


def masked_multitask_loss(pred, target, mask):
    """
    与Program10 PlainLSTM同类：
      pooled masked MSE on TRAIN-standardized labels.
    """
    import torch

    valid = mask > 0.5
    denom = valid.sum()

    if int(denom.item()) <= 0:
        # 理论上Program08保证每个样本至少有一个label；
        # 仍保留防御式分支。
        return (pred * 0.0).sum()

    diff2 = (pred - target) ** 2
    return (diff2 * mask).sum() / denom


def count_parameters(model) -> int:
    return int(
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )


# =============================================================================
# 训练 / 评估
# =============================================================================

def evaluate_model(
    model,
    loader,
    device: str,
    task_keys: list[str],
) -> dict[str, Any]:
    import torch

    model.eval()

    total_sse = 0.0
    total_n = 0.0

    task_sse = np.zeros(len(task_keys), dtype=np.float64)
    task_n = np.zeros(len(task_keys), dtype=np.float64)

    nonfinite_predictions = 0

    with torch.no_grad():
        for xb, yb, mb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)

            pred = model(xb)

            nonfinite_predictions += int(
                (~torch.isfinite(pred)).sum().item()
            )

            diff2 = (pred - yb) ** 2
            weighted = diff2 * mb

            total_sse += float(weighted.sum().item())
            total_n += float(mb.sum().item())

            task_sse += (
                weighted.sum(dim=0).detach().cpu().numpy()
            )
            task_n += mb.sum(dim=0).detach().cpu().numpy()

    if total_n <= 0:
        raise RuntimeError("evaluate_model没有有效标签。")

    task_mse = {
        key: (
            float(task_sse[i] / task_n[i])
            if task_n[i] > 0
            else math.nan
        )
        for i, key in enumerate(task_keys)
    }

    return {
        "overall_mse": float(total_sse / total_n),
        "task_mse": task_mse,
        "valid_label_count": int(total_n),
        "nonfinite_predictions": int(nonfinite_predictions),
    }


def train_one_seed(
    train_meta: dict[str, Any],
    val_meta: dict[str, Any],
    feature_spec: FeatureSpec,
    candidate: dict[str, Any],
    runtime: RuntimeConfig,
    tasks: list[dict[str, Any]],
    seed: int,
    max_epochs: int,
    patience: int,
    checkpoint_path: Path,
    log_path: Path | None,
    device: str,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    set_seed(seed)

    train_ds = MemmapDataset(train_meta)
    val_ds = MemmapDataset(val_meta)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=runtime.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
        generator=generator,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=runtime.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    model = build_model(
        feature_spec,
        candidate,
        output_dim=len(tasks),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(candidate["learning_rate"]),
        weight_decay=float(candidate["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=runtime.lr_plateau_factor,
        patience=runtime.lr_plateau_patience,
        min_lr=runtime.min_learning_rate,
    )

    best_val = math.inf
    best_epoch = 0
    epochs_without_improve = 0
    log_rows = []

    start = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()

        train_sse = 0.0
        train_n = 0.0

        for xb, yb, mb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            pred = model(xb)

            if not torch.isfinite(pred).all():
                raise RuntimeError(
                    f"seed={seed}, epoch={epoch} 出现非有限预测。"
                )

            loss = masked_multitask_loss(pred, yb, mb)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"seed={seed}, epoch={epoch} 出现NaN/Inf loss。"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                runtime.gradient_clip_norm,
            )

            optimizer.step()

            with torch.no_grad():
                diff2 = (pred - yb) ** 2
                train_sse += float((diff2 * mb).sum().item())
                train_n += float(mb.sum().item())

        train_loss = train_sse / max(train_n, 1.0)

        val_eval = evaluate_model(
            model,
            val_loader,
            device,
            [t["key"] for t in tasks],
        )
        val_loss = float(val_eval["overall_mse"])

        scheduler.step(val_loss)

        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "seed": seed,
            "candidate_id": candidate["candidate_id"],
            "epoch": epoch,
            "train_scaled_mse": train_loss,
            "validation_scaled_mse": val_loss,
            "learning_rate": current_lr,
            "valid_label_count": val_eval["valid_label_count"],
            "nonfinite_predictions": val_eval["nonfinite_predictions"],
        }

        for key, value in val_eval["task_mse"].items():
            row[f"val_mse__{key}"] = value

        log_rows.append(row)

        improved = val_loss < (best_val - 1e-9)

        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improve = 0

            checkpoint_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            torch.save(
                {
                    "program_version": PROGRAM_VERSION,
                    "architecture": "AsyncStateTCN",
                    "innovation_boundary": (
                        "explicit asynchronous observation-state use "
                        "and learned per-indicator reliability gating"
                    ),
                    "seed": seed,
                    "candidate": candidate,
                    "feature_names": feature_spec.feature_names,
                    "task_keys": [t["key"] for t in tasks],
                    "best_epoch": best_epoch,
                    "best_validation_scaled_mse": best_val,
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improve += 1

        print(
            f"        seed={seed} "
            f"candidate={candidate['candidate_id']} "
            f"epoch={epoch:02d} "
            f"train={train_loss:.6f} "
            f"val={val_loss:.6f} "
            f"lr={current_lr:.2e}"
        )

        if epochs_without_improve >= patience:
            break

    elapsed = time.time() - start

    if not checkpoint_path.exists():
        raise RuntimeError(
            f"没有生成最佳checkpoint：{checkpoint_path}"
        )

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log_rows).to_csv(
            log_path,
            index=False,
            encoding="utf-8-sig",
        )

    return {
        "seed": seed,
        "candidate_id": candidate["candidate_id"],
        "best_epoch": best_epoch,
        "best_validation_scaled_mse": best_val,
        "epochs_ran": len(log_rows),
        "parameter_count": count_parameters(model),
        "training_seconds": float(elapsed),
        "device": device,
        "checkpoint_path": str(checkpoint_path),
        "log_rows": log_rows,
    }


# =============================================================================
# 候选结构搜索与冻结
# =============================================================================

def run_candidate_search(
    train_meta: dict[str, Any],
    val_meta: dict[str, Any],
    feature_spec: FeatureSpec,
    candidates: list[dict[str, Any]],
    runtime: RuntimeConfig,
    tasks: list[dict[str, Any]],
    device: str,
    pilot: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    search_dir = TEMP_DIR / (
        "search_pilot" if pilot else "search_formal"
    )
    safe_remove(search_dir)
    search_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for idx, candidate in enumerate(candidates, start=1):
        print(
            f"      [{idx}/{len(candidates)}] 搜索候选 "
            f"{candidate['candidate_id']}……"
        )

        ckpt = search_dir / f"{candidate['candidate_id']}.pt"

        result = train_one_seed(
            train_meta=train_meta,
            val_meta=val_meta,
            feature_spec=feature_spec,
            candidate=candidate,
            runtime=runtime,
            tasks=tasks,
            seed=runtime.search_seed,
            max_epochs=runtime.search_max_epochs,
            patience=runtime.search_patience,
            checkpoint_path=ckpt,
            log_path=None,
            device=device,
        )

        rows.append({
            "candidate_id": candidate["candidate_id"],
            "search_seed": runtime.search_seed,
            "history_steps": candidate["history_steps"],
            "d_model": candidate["d_model"],
            "tcn_blocks": candidate["tcn_blocks"],
            "kernel_size": candidate["kernel_size"],
            "dropout": candidate["dropout"],
            "indicator_dim": candidate["indicator_dim"],
            "gate_hidden": candidate["gate_hidden"],
            "head_hidden": candidate["head_hidden"],
            "learning_rate": candidate["learning_rate"],
            "weight_decay": candidate["weight_decay"],
            "best_epoch": result["best_epoch"],
            "best_validation_scaled_mse": (
                result["best_validation_scaled_mse"]
            ),
            "parameter_count": result["parameter_count"],
            "training_seconds": result["training_seconds"],
            "device": device,
        })

    search_df = (
        pd.DataFrame(rows)
        .sort_values(
            ["best_validation_scaled_mse", "parameter_count"],
            ascending=[True, True],
        )
        .reset_index(drop=True)
    )

    best_id = str(search_df.loc[0, "candidate_id"])
    selected = next(
        c for c in candidates
        if c["candidate_id"] == best_id
    )

    return selected, search_df


def write_search_results(
    search_df: pd.DataFrame,
    selected: dict[str, Any],
    pilot: bool,
) -> Path:
    path = (
        LOG_DIR / "main_model_search_results_pilot.xlsx"
        if pilot else SEARCH_RESULTS_PATH
    )

    decision = pd.DataFrame([
        {
            "selected_candidate_id": selected["candidate_id"],
            "selection_metric": "validation pooled masked scaled MSE",
            "selection_split": "2023 VALIDATION tuning",
            "test_used": False,
            "candidate_count": len(search_df),
        }
    ])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        search_df.to_excel(
            writer,
            sheet_name="candidate_search",
            index=False,
        )
        decision.to_excel(
            writer,
            sheet_name="selection_decision",
            index=False,
        )

    return path


def freeze_config(
    selected: dict[str, Any],
    feature_spec: FeatureSpec,
    runtime: RuntimeConfig,
    tasks: list[dict[str, Any]],
    budget_info: dict[str, int],
    pilot: bool,
) -> Path:
    model_root = MODEL_DIR / "pilot" if pilot else MODEL_DIR
    model_root.mkdir(parents=True, exist_ok=True)

    path = model_root / "frozen_model_config.json"

    payload = {
        "program": "11_train_main_forecast_model.py",
        "program_version": PROGRAM_VERSION,
        "mode": "pilot" if pilot else "formal",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "architecture_name": "AsyncStateTCN",
        "innovation_boundary": (
            "explicit asynchronous observation-state modeling "
            "with learned per-indicator reliability gating; "
            "TCN backbone itself is not claimed as the innovation"
        ),
        "selected_on": "2023 VALIDATION tuning subset only",
        "test_locked": True,
        "test_loaded": False,
        "selected_candidate": selected,
        "feature_names": feature_spec.feature_names,
        "task_keys": [t["key"] for t in tasks],
        "output_dim": len(tasks),
        "history_interval_hours": HISTORY_INTERVAL_HOURS,
        "max_history_steps_materialized": HISTORY_STEPS_MAX,
        "actual_full_history_span_hours": HISTORY_SPAN_HOURS,
        "loss_mode": runtime.loss_mode,
        "budget_info": budget_info,
        "final_seeds": runtime.final_seeds,
        "hashes": {
            "train_index_sha256": sha256_if_exists(TRAIN_INDEX),
            "validation_index_sha256": sha256_if_exists(VAL_INDEX),
            "scaler_sha256": sha256_if_exists(SCALER_PATH),
            "feature_config_sha256": sha256_if_exists(FINAL_FEATURE_CONFIG),
            "search_space_sha256": sha256_if_exists(SEARCH_SPACE_CONFIG),
            "program09_validation_sha256": sha256_if_exists(PROGRAM09_VALIDATION),
            "program10_validation_sha256": sha256_if_exists(PROGRAM10_VALIDATION),
        },
    }

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return path


# =============================================================================
# 最终3 seeds
# =============================================================================

def load_checkpoint_model(
    checkpoint_path: Path,
    feature_spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    device: str,
):
    import torch

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    candidate = dict(ckpt["candidate"])

    model = build_model(
        feature_spec,
        candidate,
        output_dim=len(tasks),
    ).to(device)

    model.load_state_dict(
        ckpt["state_dict"],
        strict=True,
    )
    model.eval()

    return model, ckpt


def train_final_seeds(
    train_meta: dict[str, Any],
    val_meta: dict[str, Any],
    feature_spec: FeatureSpec,
    selected: dict[str, Any],
    runtime: RuntimeConfig,
    tasks: list[dict[str, Any]],
    device: str,
    pilot: bool,
    seed_override: int | None,
) -> tuple[list[dict[str, Any]], Path]:
    model_root = MODEL_DIR / "pilot" if pilot else MODEL_DIR
    model_root.mkdir(parents=True, exist_ok=True)

    seeds = (
        [int(seed_override)]
        if seed_override is not None
        else list(runtime.final_seeds)
    )

    summaries = []

    for idx, seed in enumerate(seeds, start=1):
        print(f"      [{idx}/{len(seeds)}] 最终训练 seed={seed}……")

        suffix = "_pilot" if pilot else ""

        checkpoint_path = (
            model_root / f"best_seed{seed}.pt"
        )
        log_path = (
            LOG_DIR
            / f"main_training_log_seed{seed}{suffix}.csv"
        )

        result = train_one_seed(
            train_meta=train_meta,
            val_meta=val_meta,
            feature_spec=feature_spec,
            candidate=selected,
            runtime=runtime,
            tasks=tasks,
            seed=seed,
            max_epochs=runtime.final_max_epochs,
            patience=runtime.final_patience,
            checkpoint_path=checkpoint_path,
            log_path=log_path,
            device=device,
        )

        config_path = (
            model_root / f"model_config_seed{seed}.json"
        )

        config_payload = {
            "program_version": PROGRAM_VERSION,
            "mode": "pilot" if pilot else "formal",
            "seed": seed,
            "candidate": selected,
            "feature_names": feature_spec.feature_names,
            "task_keys": [t["key"] for t in tasks],
            "best_epoch": result["best_epoch"],
            "best_validation_scaled_mse": (
                result["best_validation_scaled_mse"]
            ),
            "parameter_count": result["parameter_count"],
            "training_seconds": result["training_seconds"],
            "device": device,
            "checkpoint_sha256": sha256_if_exists(checkpoint_path),
            "test_loaded": False,
        }

        config_path.write_text(
            json.dumps(
                config_payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        result["config_path"] = str(config_path)
        result["log_path"] = str(log_path)
        summaries.append(result)

    seed_summary_path = (
        LOG_DIR / "main_seed_summary_pilot.xlsx"
        if pilot else LOG_DIR / "main_seed_summary.xlsx"
    )

    pd.DataFrame([
        {k: v for k, v in r.items() if k != "log_rows"}
        for r in summaries
    ]).to_excel(
        seed_summary_path,
        index=False,
        engine="openpyxl",
    )

    return summaries, seed_summary_path


# =============================================================================
# 训练曲线
# =============================================================================

def plot_training_curves(
    seed_summaries: list[dict[str, Any]],
    pilot: bool,
) -> Path:
    import matplotlib.pyplot as plt

    path = (
        FIGURE_DIR / "main_training_curves_pilot.png"
        if pilot else TRAINING_CURVE_PATH
    )

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    for item in seed_summaries:
        df = pd.DataFrame(item["log_rows"])
        seed = int(item["seed"])

        ax.plot(
            df["epoch"],
            df["train_scaled_mse"],
            linewidth=1.4,
            label=f"seed {seed} train",
        )
        ax.plot(
            df["epoch"],
            df["validation_scaled_mse"],
            linewidth=1.4,
            linestyle="--",
            label=f"seed {seed} validation",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked scaled MSE")
    ax.set_title(
        "Program11 main model training / validation curves"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)

    return path


# =============================================================================
# 全2023 VALIDATION逐样本预测
# =============================================================================

def prediction_paths(
    seeds: list[int],
    pilot: bool,
) -> tuple[dict[int, Path], Path]:
    suffix = "_pilot" if pilot else ""

    seed_paths = {
        seed: (
            PRED_DIR
            / f"main_validation_predictions_seed{seed}{suffix}.parquet"
        )
        for seed in seeds
    }

    ensemble_path = (
        PRED_DIR
        / f"main_validation_predictions_ensemble{suffix}.parquet"
    )

    return seed_paths, ensemble_path


def inverse_scaled(
    scaled: np.ndarray,
    task: dict[str, Any],
) -> np.ndarray:
    return scaled * task["std"] + task["mean"]


def run_validation_predictions(
    con: Any,
    runtime: RuntimeConfig,
    feature_spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    seed_summaries: list[dict[str, Any]],
    device: str,
    pilot: bool,
) -> dict[str, Any]:
    import torch

    seeds = [int(x["seed"]) for x in seed_summaries]
    seed_paths, ensemble_path = prediction_paths(seeds, pilot)

    work_dir = TEMP_DIR / (
        "prediction_shards_pilot"
        if pilot else "prediction_shards_formal"
    )
    safe_remove(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    models = {}
    for seed in seeds:
        model_root = MODEL_DIR / "pilot" if pilot else MODEL_DIR
        ckpt_path = model_root / f"best_seed{seed}.pt"
        model, _ = load_checkpoint_model(
            ckpt_path,
            feature_spec,
            tasks,
            device,
        )
        models[seed] = model

    tmin, tmax = selected_time_bounds(
        con,
        "validation_eval",
        "val_index",
    )

    f = len(feature_spec.feature_names)
    aliases = sequence_aliases(f)

    seed_shards: dict[int, list[Path]] = {
        seed: [] for seed in seeds
    }
    ensemble_shards: list[Path] = []

    task_sse_scaled = {
        seed: np.zeros(len(tasks), dtype=np.float64)
        for seed in seeds
    }
    task_n = np.zeros(len(tasks), dtype=np.float64)

    ensemble_sse_scaled = np.zeros(len(tasks), dtype=np.float64)

    total_rows = 0
    gap_errors = 0
    missing_prediction_errors = 0

    for chunk_id, (chunk_start, chunk_end) in enumerate(
        iter_time_chunks(
            tmin,
            tmax,
            runtime.prediction_chunk_days,
        )
    ):
        df = con.execute(
            sequence_query(
                "validation_eval",
                "val_index",
                "val_states",
                feature_spec.feature_names,
                tasks,
                chunk_start,
                chunk_end,
            )
        ).df()

        if df.empty:
            continue

        dt = pd.to_datetime(df["decision_time"])
        lag11 = pd.to_datetime(df["lag11_time"])
        gap_errors += int(
            (
                (dt - lag11)
                != pd.Timedelta(hours=HISTORY_SPAN_HOURS)
            ).sum()
        )

        X = (
            df[aliases]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(len(df), HISTORY_STEPS_MAX, f)
        )

        x_tensor = torch.from_numpy(X).to(device)

        scaled_predictions: dict[int, np.ndarray] = {}

        with torch.no_grad():
            for seed, model in models.items():
                pred = model(x_tensor).detach().cpu().numpy()

                if not np.isfinite(pred).all():
                    bad = int((~np.isfinite(pred)).sum())
                    missing_prediction_errors += bad

                scaled_predictions[seed] = pred

        # task labels / masks
        y_scaled = np.column_stack([
            df[t["label_scaled_col"]]
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
            for t in tasks
        ])
        masks = np.column_stack([
            df[t["mask_col"]]
            .fillna(0)
            .to_numpy(dtype=np.float64)
            for t in tasks
        ])

        if chunk_id == 0:
            task_n += masks.sum(axis=0)
        else:
            task_n += masks.sum(axis=0)

        for seed in seeds:
            diff2 = (
                scaled_predictions[seed].astype(np.float64)
                - y_scaled
            ) ** 2
            task_sse_scaled[seed] += (
                diff2 * masks
            ).sum(axis=0)

        ensemble_scaled = np.mean(
            np.stack(
                [scaled_predictions[s] for s in seeds],
                axis=0,
            ),
            axis=0,
        )

        ensemble_diff2 = (
            ensemble_scaled.astype(np.float64)
            - y_scaled
        ) ** 2
        ensemble_sse_scaled += (
            ensemble_diff2 * masks
        ).sum(axis=0)

        key_cols = [
            "sample_id",
            "station_id",
            "decision_time",
            "target_time_4h",
            "target_time_12h",
            "target_time_24h",
        ]

        base = df[key_cols].copy()

        for t in tasks:
            base[t["label_col"]] = df[t["label_col"]]
            base[t["mask_col"]] = df[t["mask_col"]]

        # 每个seed的逐样本预测
        for seed in seeds:
            seed_df = base[key_cols].copy()

            for j, t in enumerate(tasks):
                seed_df[f"main_pred__{t['key']}"] = inverse_scaled(
                    scaled_predictions[seed][:, j],
                    t,
                )

            shard_path = (
                work_dir / f"seed{seed}_{chunk_id:05d}.parquet"
            )
            seed_df.to_parquet(
                shard_path,
                index=False,
                engine="pyarrow",
                compression="zstd",
            )
            seed_shards[seed].append(shard_path)

        # ensemble保留label/mask，Program12可直接做paired evaluation
        ensemble_df = base.copy()

        for j, t in enumerate(tasks):
            ensemble_df[f"main_pred__{t['key']}"] = inverse_scaled(
                ensemble_scaled[:, j],
                t,
            )

        ensemble_df["ensemble_member_count"] = len(seeds)

        ensemble_shard = (
            work_dir / f"ensemble_{chunk_id:05d}.parquet"
        )
        ensemble_df.to_parquet(
            ensemble_shard,
            index=False,
            engine="pyarrow",
            compression="zstd",
        )
        ensemble_shards.append(ensemble_shard)

        total_rows += len(df)

        print(
            f"        validation chunk {chunk_id:04d} "
            f"rows={len(df):,} total={total_rows:,}"
        )

    # 合并shards。这里用DuckDB COPY，避免一次性载入完整2023。
    for seed in seeds:
        if not seed_shards[seed]:
            raise RuntimeError(f"seed={seed}没有生成validation prediction shard。")

        safe_remove(seed_paths[seed])
        glob = qpath(work_dir / f"seed{seed}_*.parquet")

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_parquet('{glob}')
            )
            TO '{qpath(seed_paths[seed])}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    if not ensemble_shards:
        raise RuntimeError("没有生成ensemble validation prediction shard。")

    safe_remove(ensemble_path)
    ensemble_glob = qpath(work_dir / "ensemble_*.parquet")

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet('{ensemble_glob}')
        )
        TO '{qpath(ensemble_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 逐样本完整性
    pred_rows = int(
        con.execute(
            f"""
            SELECT count(*)
            FROM read_parquet('{qpath(ensemble_path)}')
            """
        ).fetchone()[0]
    )
    pred_unique = int(
        con.execute(
            f"""
            SELECT count(DISTINCT sample_id)
            FROM read_parquet('{qpath(ensemble_path)}')
            """
        ).fetchone()[0]
    )

    # selection metrics（仍是scaled MSE，只用于模型开发记录）
    metric_rows = []

    for seed in seeds:
        for j, t in enumerate(tasks):
            mse = (
                float(task_sse_scaled[seed][j] / task_n[j])
                if task_n[j] > 0
                else math.nan
            )
            metric_rows.append({
                "model": f"main_seed_{seed}",
                "target": t["target"],
                "horizon_hours": t["horizon"],
                "scaled_mse": mse,
                "valid_labels": int(task_n[j]),
            })

    for j, t in enumerate(tasks):
        mse = (
            float(ensemble_sse_scaled[j] / task_n[j])
            if task_n[j] > 0
            else math.nan
        )
        metric_rows.append({
            "model": "main_ensemble",
            "target": t["target"],
            "horizon_hours": t["horizon"],
            "scaled_mse": mse,
            "valid_labels": int(task_n[j]),
        })

    metric_df = pd.DataFrame(metric_rows)

    metric_path = (
        METRIC_DIR / "main_validation_selection_metrics_pilot.xlsx"
        if pilot else SELECTION_METRICS_PATH
    )
    metric_df.to_excel(
        metric_path,
        index=False,
        engine="openpyxl",
    )

    return {
        "seeds": seeds,
        "seed_paths": {k: str(v) for k, v in seed_paths.items()},
        "ensemble_path": str(ensemble_path),
        "metric_path": str(metric_path),
        "prediction_rows": pred_rows,
        "prediction_unique_sample_ids": pred_unique,
        "gap_errors": gap_errors,
        "missing_prediction_errors": missing_prediction_errors,
        "metric_df": metric_df,
    }


# =============================================================================
# Program11硬验证
# =============================================================================

def write_validation(
    runtime: RuntimeConfig,
    budget_info: dict[str, int],
    input_guards: dict[str, Any],
    feature_guards: dict[str, Any],
    feature_spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    selected: dict[str, Any],
    seed_summaries: list[dict[str, Any]],
    prediction_info: dict[str, Any],
    frozen_path: Path,
    search_path: Path,
    pilot: bool,
    seed_override: int | None,
) -> tuple[pd.DataFrame, Path]:
    configured_seeds = (
        [seed_override]
        if seed_override is not None
        else runtime.final_seeds
    )

    seed_count = len(seed_summaries)

    all_checkpoints = all(
        Path(x["checkpoint_path"]).exists()
        for x in seed_summaries
    )
    all_logs = all(
        Path(x["log_path"]).exists()
        for x in seed_summaries
    )
    all_configs = all(
        Path(x["config_path"]).exists()
        for x in seed_summaries
    )

    all_best_epochs_valid = all(
        int(x["best_epoch"]) >= 1
        and math.isfinite(float(x["best_validation_scaled_mse"]))
        for x in seed_summaries
    )

    expected_seed_requirement = (
        seed_override is None
    )
    at_least_3_seeds = seed_count >= 3

    validation_rows_match = (
        prediction_info["prediction_rows"]
        == budget_info["validation_eval"]
    )
    prediction_unique = (
        prediction_info["prediction_unique_sample_ids"]
        == prediction_info["prediction_rows"]
    )

    core_pass = bool(
        input_guards["program09_hard_validation_pass"]
        and input_guards["program10_hard_validation_pass"]
        and all(
            v for k, v in input_guards.items()
            if k.endswith("_matches_baseline")
        )
        and feature_guards["train_feature_names_match"]
        and feature_guards["validation_feature_names_match"]
        and all(
            feature_guards[k]
            for k in [
                "has_value",
                "has_missing",
                "has_update",
                "has_new_observation",
                "has_revision",
                "has_age",
                "has_delay",
                "has_time_since_valid",
                "has_missing_run",
                "has_time_features",
            ]
        )
        and budget_info["train_validation_overlap"] == 0
        and len(feature_spec.feature_names) > 0
        and len(tasks) == 15
        and len(candidates) >= 3
        and frozen_path.exists()
        and search_path.exists()
        and all_checkpoints
        and all_logs
        and all_configs
        and all_best_epochs_valid
        and validation_rows_match
        and prediction_unique
        and prediction_info["gap_errors"] == 0
        and prediction_info["missing_prediction_errors"] == 0
    )

    # 单seed诊断模式有意不允许成为“Program11正式通过”。
    hard_pass = bool(
        core_pass
        and expected_seed_requirement
        and at_least_3_seeds
    )

    row = {
        "program_version": PROGRAM_VERSION,
        "mode": "pilot" if pilot else "formal",
        "single_seed_diagnostic_mode": seed_override is not None,
        "scope_stations": budget_info["scope_stations"],
        "train_budget_samples": budget_info["train_budget"],
        "validation_eval_samples": budget_info["validation_eval"],
        "validation_tuning_samples": budget_info["validation_tuning"],
        "train_validation_sample_id_overlap": (
            budget_info["train_validation_overlap"]
        ),
        "feature_count": len(feature_spec.feature_names),
        "required_async_feature_groups_present": all(
            feature_guards[k]
            for k in [
                "has_missing",
                "has_update",
                "has_new_observation",
                "has_revision",
                "has_age",
                "has_delay",
                "has_time_since_valid",
                "has_missing_run",
            ]
        ),
        "output_task_count": len(tasks),
        "output_task_count_is_15": len(tasks) == 15,
        "candidate_count": len(candidates),
        "candidate_count_at_least_3": len(candidates) >= 3,
        "selected_candidate_id": selected["candidate_id"],
        "selection_split": "2023 validation tuning",
        "selected_by_validation_only": True,
        "frozen_config_written": frozen_path.exists(),
        "final_seed_count": seed_count,
        "final_seed_count_at_least_3": at_least_3_seeds,
        "best_checkpoint_all_seeds": all_checkpoints,
        "training_log_all_seeds": all_logs,
        "model_config_all_seeds": all_configs,
        "best_epoch_from_validation_all_seeds": all_best_epochs_valid,
        "prediction_rows": prediction_info["prediction_rows"],
        "prediction_unique_sample_ids": (
            prediction_info["prediction_unique_sample_ids"]
        ),
        "prediction_rows_match_validation_eval": validation_rows_match,
        "prediction_sample_id_unique": prediction_unique,
        "sequence_gap_errors": prediction_info["gap_errors"],
        "missing_prediction_errors": (
            prediction_info["missing_prediction_errors"]
        ),
        "test_index_loaded": False,
        "test_state_loaded": False,
        "test_used_for_model_selection": False,
        "program09_scaler_retrained": False,
        "validation_scaler_refit": False,
        "test_scaler_refit": False,
        "same_train_budget_as_program10": bool(
            input_guards["formal_train_budget_matches_baseline"]
            if not pilot
            else input_guards["pilot_train_budget_matches_baseline"]
        ),
        "hard_validation_pass": hard_pass,
    }

    hard_df = pd.DataFrame([row])

    feature_audit = pd.DataFrame([
        {
            "feature_name": name,
            "feature_index": i,
            "feature_role": feature_spec.role_by_feature.get(name, ""),
        }
        for i, name in enumerate(feature_spec.feature_names)
    ])

    seed_df = pd.DataFrame([
        {
            k: v
            for k, v in x.items()
            if k != "log_rows"
        }
        for x in seed_summaries
    ])

    metric_df = prediction_info["metric_df"]

    path = (
        LOG_DIR / "program11_validation_pilot.xlsx"
        if pilot else VALIDATION_PATH
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        hard_df.to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )
        feature_audit.to_excel(
            writer,
            sheet_name="feature_audit",
            index=False,
        )
        seed_df.to_excel(
            writer,
            sheet_name="seed_summary",
            index=False,
        )
        metric_df.to_excel(
            writer,
            sheet_name="task_validation_mse",
            index=False,
        )

    return hard_df, path


# =============================================================================
# 审计JSON
# =============================================================================

def write_run_info(
    runtime: RuntimeConfig,
    budget_info: dict[str, int],
    feature_spec: FeatureSpec,
    selected: dict[str, Any],
    seed_summaries: list[dict[str, Any]],
    prediction_info: dict[str, Any],
    validation_df: pd.DataFrame,
    frozen_path: Path,
    search_path: Path,
    pilot: bool,
    device: str,
) -> Path:
    path = (
        AUDIT_DIR / "program11_run_info_pilot.json"
        if pilot else RUN_INFO_PATH
    )

    payload = {
        "program": "11_train_main_forecast_model.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "mode": "pilot" if pilot else "formal",
        "device": device,
        "runtime_config": asdict(runtime),
        "budget_info": budget_info,
        "selected_candidate": selected,
        "feature_names": feature_spec.feature_names,
        "seed_summary": [
            {
                k: v for k, v in x.items()
                if k != "log_rows"
            }
            for x in seed_summaries
        ],
        "scientific_guards": [
            "TRAIN=2022 and VALIDATION=2023 are inherited unchanged from Program09",
            "2024 TEST is not defined/read in Program11",
            "all input and label scaling are inherited from Program09 TRAIN-only scalers",
            "same deterministic TRAIN budget and validation tuning budget as Program10",
            "candidate selection uses 2023 validation tuning only",
            "main loss remains pooled masked standardized MSE for fair comparison",
            "asynchronous age/delay/update/revision/missing-run states are explicit inputs",
            "frozen_model_config is written before independent TEST evaluation",
            "at least 3 final seeds are required for a formal PASS",
        ],
        "hashes": {
            "train_index_sha256": sha256_if_exists(TRAIN_INDEX),
            "validation_index_sha256": sha256_if_exists(VAL_INDEX),
            "scaler_sha256": sha256_if_exists(SCALER_PATH),
            "feature_config_sha256": sha256_if_exists(FINAL_FEATURE_CONFIG),
            "search_space_sha256": sha256_if_exists(SEARCH_SPACE_CONFIG),
            "frozen_config_sha256": sha256_if_exists(frozen_path),
            "search_results_sha256": sha256_if_exists(search_path),
            "ensemble_prediction_sha256": (
                sha256_if_exists(
                    Path(prediction_info["ensemble_path"])
                )
            ),
        },
        "test_index_loaded": False,
        "test_state_loaded": False,
        "test_used_for_model_selection": False,
        "hard_validation_pass": bool(
            validation_df.loc[0, "hard_validation_pass"]
        ),
    }

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return path


# =============================================================================
# 输出清理
# =============================================================================

def output_paths_for_run(
    runtime: RuntimeConfig,
    pilot: bool,
    seed_override: int | None,
) -> list[Path]:
    suffix = "_pilot" if pilot else ""

    if seed_override is not None:
        seeds = [int(seed_override)]
    else:
        seeds = list(runtime.final_seeds)

    model_root = MODEL_DIR / "pilot" if pilot else MODEL_DIR

    paths: list[Path] = [
        (
            LOG_DIR / "main_model_search_results_pilot.xlsx"
            if pilot else SEARCH_RESULTS_PATH
        ),
        (
            LOG_DIR / "program11_validation_pilot.xlsx"
            if pilot else VALIDATION_PATH
        ),
        (
            METRIC_DIR / "main_validation_selection_metrics_pilot.xlsx"
            if pilot else SELECTION_METRICS_PATH
        ),
        (
            FIGURE_DIR / "main_training_curves_pilot.png"
            if pilot else TRAINING_CURVE_PATH
        ),
        (
            AUDIT_DIR / "program11_run_info_pilot.json"
            if pilot else RUN_INFO_PATH
        ),
        (
            LOG_DIR / "main_seed_summary_pilot.xlsx"
            if pilot else LOG_DIR / "main_seed_summary.xlsx"
        ),
        model_root / "frozen_model_config.json",
    ]

    for seed in seeds:
        paths.extend([
            model_root / f"best_seed{seed}.pt",
            model_root / f"model_config_seed{seed}.json",
            LOG_DIR / f"main_training_log_seed{seed}{suffix}.csv",
            PRED_DIR / f"main_validation_predictions_seed{seed}{suffix}.parquet",
        ])

    paths.append(
        PRED_DIR / f"main_validation_predictions_ensemble{suffix}.parquet"
    )

    return paths


# =============================================================================
# 主流程
# =============================================================================

def run(
    pilot: bool,
    overwrite: bool,
    threads: int,
    memory_limit: str,
    seed_override: int | None,
) -> None:
    ensure_dirs()

    runtime = read_runtime_config()
    feature_df = read_feature_config()
    candidates = read_candidate_configs()

    input_guards = validate_inputs_and_guards(
        runtime,
        feature_df,
    )

    outputs = output_paths_for_run(
        runtime,
        pilot,
        seed_override,
    )
    existing = [p for p in outputs if p.exists()]

    if existing and not overwrite:
        raise FileExistsError(
            "Program11输出已存在。确认重跑请添加 --overwrite：\n"
            + "\n".join(str(p) for p in existing[:30])
        )

    if overwrite:
        for p in outputs:
            safe_remove(p)

    db_path = TEMP_DIR / (
        "program11_pilot.duckdb"
        if pilot else "program11_formal.duckdb"
    )
    duck_temp = TEMP_DIR / (
        "duckdb_temp_pilot"
        if pilot else "duckdb_temp_formal"
    )

    safe_remove(db_path)
    safe_remove(duck_temp)

    con = open_duckdb(
        db_path,
        threads,
        memory_limit,
        duck_temp,
    )

    try:
        print("=" * 100)
        print("Program11：观测时效感知多目标多时域主模型")
        print(f"版本：{PROGRAM_VERSION}")
        print(
            "核心规则：只读TRAIN + VALIDATION；"
            "2024 TEST完全锁定，不定义、不读取。"
        )
        print("=" * 100)

        print("[1/9] 创建TRAIN/VALIDATION只读view并复核异步特征……")
        create_views(con)

        feature_guards = validate_state_features(
            con,
            feature_df,
        )

        feature_spec = build_feature_spec(feature_df)
        scaler = load_scaler()
        tasks = task_specs(scaler)

        print(
            f"      主模型输入特征={len(feature_spec.feature_names)}；"
            f"输出任务={len(tasks)}"
        )

        print("[2/9] 建立与Program10一致的scope与训练/验证预算……")
        budget_info = create_scope_and_budgets(
            con,
            runtime,
            pilot,
        )

        print(
            f"      模式={'PILOT' if pilot else 'FORMAL'}；"
            f"scope stations={budget_info['scope_stations']:,}；"
            f"train budget={budget_info['train_budget']:,}；"
            f"validation eval={budget_info['validation_eval']:,}；"
            f"validation tuning={budget_info['validation_tuning']:,}"
        )

        if budget_info["train_validation_overlap"] != 0:
            raise RuntimeError(
                "TRAIN与VALIDATION sample_id出现重叠，禁止继续。"
            )

        print("[3/9] 构建TRAIN / VALIDATION tuning 12步序列memmap……")
        memmap_root = TEMP_DIR / (
            "memmap_pilot" if pilot else "memmap_formal"
        )
        safe_remove(memmap_root)
        memmap_root.mkdir(parents=True, exist_ok=True)

        train_meta = build_sequence_memmaps(
            con,
            runtime,
            "train_budget",
            "train_index",
            "train_states",
            feature_spec,
            tasks,
            memmap_root / "train",
        )

        val_meta = build_sequence_memmaps(
            con,
            runtime,
            "validation_tuning",
            "val_index",
            "val_states",
            feature_spec,
            tasks,
            memmap_root / "validation_tuning",
        )

        print("[4/9] 候选结构搜索：只使用2023 VALIDATION tuning……")
        device = choose_device(runtime.device)
        print(f"      device={device}")

        selected, search_df = run_candidate_search(
            train_meta,
            val_meta,
            feature_spec,
            candidates,
            runtime,
            tasks,
            device,
            pilot,
        )

        search_path = write_search_results(
            search_df,
            selected,
            pilot,
        )

        print(
            f"      选中候选：{selected['candidate_id']}；"
            f"best validation MSE="
            f"{search_df.loc[0, 'best_validation_scaled_mse']:.6f}"
        )

        print("[5/9] 冻结最终结构配置；仍不读取2024 TEST……")
        frozen_path = freeze_config(
            selected,
            feature_spec,
            runtime,
            tasks,
            budget_info,
            pilot,
        )
        print(f"      frozen config：{frozen_path}")

        print("[6/9] 使用冻结结构训练最终随机种子……")
        seed_summaries, seed_summary_path = train_final_seeds(
            train_meta,
            val_meta,
            feature_spec,
            selected,
            runtime,
            tasks,
            device,
            pilot,
            seed_override,
        )

        curve_path = plot_training_curves(
            seed_summaries,
            pilot,
        )

        print("[7/9] 生成逐样本2023 VALIDATION预测与ensemble……")
        prediction_info = run_validation_predictions(
            con,
            runtime,
            feature_spec,
            tasks,
            seed_summaries,
            device,
            pilot,
        )

        print("[8/9] 执行Program11硬验证……")
        validation_df, validation_path = write_validation(
            runtime,
            budget_info,
            input_guards,
            feature_guards,
            feature_spec,
            tasks,
            candidates,
            selected,
            seed_summaries,
            prediction_info,
            frozen_path,
            search_path,
            pilot,
            seed_override,
        )

        print("[9/9] 写入复现审计……")
        run_info = write_run_info(
            runtime,
            budget_info,
            feature_spec,
            selected,
            seed_summaries,
            prediction_info,
            validation_df,
            frozen_path,
            search_path,
            pilot,
            device,
        )

        hard_pass = bool(
            validation_df.loc[0, "hard_validation_pass"]
        )

        print()
        print("=" * 100)
        print(
            "Program11执行完成"
            + ("（PILOT）" if pilot else "")
        )
        print(f"搜索结果：{search_path}")
        print(f"冻结配置：{frozen_path}")
        print(f"训练曲线：{curve_path}")
        print(f"seed汇总：{seed_summary_path}")
        print(
            "ensemble VALIDATION预测："
            f"{prediction_info['ensemble_path']}"
        )
        print(f"硬验证：{validation_path}")
        print(f"运行审计：{run_info}")
        print(f"device：{device}")
        print(f"hard_validation_pass：{hard_pass}")
        print("2024 TEST读取：FALSE")

        if seed_override is not None:
            print()
            print(
                "注意：本次使用 --seed 单seed诊断模式，"
                "不会满足正式Program11的“>=3 seeds”门禁。"
            )

        print("=" * 100)

        if not hard_pass:
            if seed_override is not None:
                print(
                    "单seed诊断已完成，但禁止据此进入Program12。"
                    "请去掉--seed，运行完整3-seed流程。"
                )
            else:
                raise RuntimeError(
                    "Program11硬验证未通过，禁止进入Program12。"
                )

    finally:
        try:
            con.close()
        except Exception:
            pass


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Program11：训练观测时效感知的多目标多时域主预测模型"
        )
    )

    parser.add_argument(
        "--prepare-config",
        action="store_true",
        help="生成final_feature_config.xlsx与main_model_search_space.xlsx",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="PILOT：与Program10相同30站/小预算，用于先验跑通",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖Program11同模式已有输出；prepare-config时也用于覆盖配置",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="DuckDB线程数，默认2",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default="3GB",
        help="DuckDB memory_limit，默认3GB",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "可选：单seed诊断模式。"
            "正式Program11请不要加此参数，因为最终门禁要求>=3 seeds。"
        ),
    )

    args = parser.parse_args()

    if args.prepare_config:
        prepare_configs(args.overwrite)
        return

    if not FINAL_FEATURE_CONFIG.exists() or not SEARCH_SPACE_CONFIG.exists():
        raise FileNotFoundError(
            "Program11配置尚未生成。请先运行：\n"
            "python data\\python\\11_train_main_forecast_model.py --prepare-config"
        )

    run(
        pilot=args.pilot,
        overwrite=args.overwrite,
        threads=args.threads,
        memory_limit=args.memory_limit,
        seed_override=args.seed,
    )


if __name__ == "__main__":
    main()