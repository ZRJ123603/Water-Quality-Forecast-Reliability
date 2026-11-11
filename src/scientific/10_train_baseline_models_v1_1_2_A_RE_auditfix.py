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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program10
# 10_train_baseline_models.py
#
# 目标
# -----------------------------------------------------------------------------
# 在 Program09 已锁定的：
#   TRAIN      = 2022
#   VALIDATION = 2023
#   TEST       = 2024 (LOCKED)
# 上建立足够强、可解释、可复现的基线体系。
#
# 默认基线：
#   1) Persistence
#   2) TrainSeasonalMean（月×小时，仅TRAIN拟合）
#   3) Ridge（12步窗口统计特征）
#   4) PlainLSTM（values + missing masks + 必要周期时间特征）
#
# 关键科研规则
# -----------------------------------------------------------------------------
# A. Program10 完全不读取 2024 TEST。
# B. Ridge 与 PlainLSTM 使用同一 train_budget sample_id 集合。
# C. LSTM 不使用 age/delay/revision/update/freshness 等主模型专属异步机制；
#    只使用：
#       9个 model_value_24h
#       9个 model_missing_mask_24h
#       hour_sin/hour_cos/doy_sin/doy_cos
# D. 深度基线运行至少3个随机种子；最终比较使用三种子ensemble mean，
#    同时保留每个种子的整体指标。
# E. Validation 可用于 early stopping / baseline hyperparameter selection，
#    但绝不触碰 TEST。
# F. 输出逐样本 validation 预测；指标全部使用物理单位。
# G. NRMSE 明确定义：
#       NRMSE_train_std = RMSE / TRAIN label std
#    同时附：
#       NRMSE_train_p99_p01 = RMSE / (TRAIN P99 - P01)
# H. 不对指标作“为了提高结果”的事后删样本。
# =============================================================================


# Project layout:
#   Authoritative, frozen Program09 inputs:
#       <PROJECT_ROOT>\data\...
#   All new Program10 v1.1 scripts/configs/outputs:
#       <PROJECT_ROOT>\A RE\...
# The original assets are read-only; no input files are copied or modified.
PROJECT_ROOT = _ems_work_root() / 'A RE'  # ...\A RE
SOURCE_ROOT = _ems_work_root() / '.'                 # ...\SurfaceWater_Async_RiskWarning

# Frozen Program09 inputs: read from the original project tree.
MODEL_INPUT_DIR = _ems_work_root() / 'data/model_input'
SOURCE_CONFIG_DIR = _ems_work_root() / 'data/configs'
SOURCE_LOG_DIR = _ems_work_root() / 'data/outputs/logs'

TRAIN_INDEX = _ems_work_root() / 'data/model_input/sample_index_train.parquet'
VAL_INDEX = _ems_work_root() / 'data/model_input/sample_index_validation.parquet'
TRAIN_STATE_DIR = _ems_work_root() / 'data/model_input/train/state_shards'
VAL_STATE_DIR = _ems_work_root() / 'data/model_input/validation/state_shards'
PROGRAM09_VALIDATION = _ems_work_root() / 'data/outputs/logs/program09_validation.xlsx'
SCALER_PATH = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
FEATURE_DICT_PATH = _ems_work_root() / 'data/configs/feature_dictionary_scaled_v1.xlsx'

# Program10 v1.1 writable assets: all confined to A RE.
CONFIG_DIR = _ems_work_root() / 'A RE/data/configs'
PROGRAM10_TAG = "program10_v1_1_2_audited"
MODEL_DIR = _ems_work_root() / 'A RE/data/models/baselines/program10_v1_1_2_audited'
PRED_DIR = _ems_work_root() / 'A RE/data/outputs/predictions/program10_v1_1_2_audited'
METRIC_DIR = _ems_work_root() / 'A RE/data/outputs/metrics/program10_v1_1_2_audited'
LOG_DIR = _ems_work_root() / 'A RE/data/outputs/logs/program10_v1_1_2_audited'
AUDIT_DIR = _ems_work_root() / 'A RE/data/interim/audit/program10_v1_1_2_audited'
TEMP_DIR = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited'

# This config is created/read only inside A RE. Do not use --overwrite-config
# unless intentionally resetting this new version's config.
BASELINE_CONFIG = _ems_work_root() / 'A RE/data/configs/baseline_config_v2.xlsx'
BASELINE_CONFIG = _ems_work_root() / 'A RE/data/configs/baseline_config_v2.xlsx'

PREDICTION_PATH = _ems_work_root() / 'A RE/data/outputs/predictions/program10_v1_1_2_audited/baseline_validation_predictions.parquet'
METRICS_PATH = _ems_work_root() / 'A RE/data/outputs/metrics/program10_v1_1_2_audited/baseline_validation_metrics.xlsx'
TRAINING_LOG_PATH = _ems_work_root() / 'A RE/data/outputs/logs/program10_v1_1_2_audited/baseline_training_log.csv'
VALIDATION_PATH = _ems_work_root() / 'A RE/data/outputs/logs/program10_v1_1_2_audited/program10_validation.xlsx'
RUN_INFO_PATH = _ems_work_root() / 'A RE/data/interim/audit/program10_v1_1_2_audited/program10_run_info.json'

PROGRAM_VERSION = "program10_v1.1.2_A_RE_auditfix_2026-10-19"

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]

HORIZONS = [4, 12, 24]

MODELS_FOR_MAIN_METRICS = [
    "persistence",
    "seasonal_mean",
    "ridge",
    "plain_lstm_ensemble",
]

FORBIDDEN_LSTM_FEATURE_TOKENS = (
    "observation_age",
    "information_delay",
    "time_since_last_valid",
    "revision",
    "update_flag",
    "fresh_mask",
    "stale_mask",
    "new_observation",
    "consecutive_missing",
)

TIME_FEATURES = [
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]


# =============================================================================
# 工具
# =============================================================================

def ensure_dirs() -> None:
    for p in [
        CONFIG_DIR,
        MODEL_DIR,
        PRED_DIR,
        METRIC_DIR,
        LOG_DIR,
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
        int(x.strip())
        for x in str(v).replace(";", ",").split(",")
        if x.strip()
    ]


def parse_float_list(v: Any) -> list[float]:
    return [
        float(x.strip())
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


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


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
            "Program10需要duckdb。请运行：python -m pip install duckdb"
        ) from exc

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(temp_directory)}'")
    con.execute("SET preserve_insertion_order=false")
    return con


# =============================================================================
# 配置
# =============================================================================

def write_default_config(overwrite: bool) -> None:
    if BASELINE_CONFIG.exists() and not overwrite:
        print(f"配置已存在：{BASELINE_CONFIG}")
        return

    rows = [
        {"key": "models", "value": "persistence,seasonal_mean,ridge,plain_lstm",
         "notes": "Program10固定四类基线。"},
        {"key": "train_budget_samples", "value": 600000,
         "notes": "正式Ridge和PlainLSTM使用同一确定性TRAIN预算；后续可做full-train敏感性。"},
        {"key": "validation_tuning_samples", "value": 120000,
         "notes": "仅用于Ridge alpha选择和LSTM early stopping。"},
        {"key": "pilot_station_count", "value": 30,
         "notes": "PILOT选取TRAIN/VALIDATION均有样本的30站。"},
        {"key": "pilot_train_budget_samples", "value": 20000,
         "notes": "PILOT训练预算。"},
        {"key": "pilot_validation_eval_samples", "value": 15000,
         "notes": "PILOT逐样本验证预测预算；正式为完整2023验证集。"},
        {"key": "pilot_validation_tuning_samples", "value": 6000,
         "notes": "PILOT调参/早停验证预算。"},
        {"key": "ridge_alpha_grid", "value": "0.1,1.0,10.0",
         "notes": "只用VALIDATION tuning subset选择。"},
        {"key": "lstm_hidden_size", "value": 64,
         "notes": "PlainLSTM隐藏维度。"},
        {"key": "lstm_num_layers", "value": 1,
         "notes": "保持plain baseline，不加复杂机制。"},
        {"key": "lstm_dropout", "value": 0.0,
         "notes": "单层LSTM默认0。"},
        {"key": "lstm_batch_size", "value": 512,
         "notes": "三个种子统一。"},
        {"key": "lstm_max_epochs", "value": 12,
         "notes": "三个种子统一最大epoch。"},
        {"key": "lstm_patience", "value": 3,
         "notes": "VALIDATION tuning subset early stopping。"},
        {"key": "lstm_learning_rate", "value": 0.001,
         "notes": "固定学习率；后续主模型也应在预声明范围内比较。"},
        {"key": "lstm_weight_decay", "value": 0.0001,
         "notes": "轻量L2正则。"},
        {"key": "lstm_seeds", "value": "2026,2027,2028",
         "notes": "至少3个随机种子。"},
        {"key": "prediction_chunk_days", "value": 7,
         "notes": "正式验证预测按7天分块，避免内存峰值。"},
        {"key": "device", "value": "auto",
         "notes": "auto/cpu/cuda。"},
        {"key": "save_lstm_seed_predictions", "value": False,
         "notes": "默认只保存ensemble逐样本预测；每个seed保存整体指标。"},
        {"key": "nrmse_primary", "value": "train_std",
         "notes": "主NRMSE=RMSE/TRAIN label std，防止测试分布泄漏。"},
    ]

    notes = pd.DataFrame([
        {
            "item": "TEST lock",
            "description": (
                "Program10不创建test view、不读取test index、不读取test state。"
                "所有baseline模型选择仅基于2022 TRAIN + 2023 VALIDATION。"
            ),
        },
        {
            "item": "Persistence",
            "description": (
                "各预测时域均预测为决策时刻该目标最新24h新鲜值；"
                "若当前值不可用，则使用对应target×horizon的TRAIN预算样本标签均值作为预声明fallback。"
            ),
        },
        {
            "item": "SeasonalMean",
            "description": (
                "使用完整TRAIN标签，按目标标签target_time的month×hour拟合均值；"
                "格点不足时回退对应任务完整TRAIN全局均值。"
            ),
        },
        {
            "item": "Ridge",
            "description": (
                "使用12步窗口的current/mean/std/delta/missing-rate等统计特征；"
                "alpha只通过2023 validation tuning subset选择。"
            ),
        },
        {
            "item": "PlainLSTM",
            "description": (
                "输入仅为9个24h新鲜水质值、9个missing mask和4个周期时间特征；"
                "不使用age/delay/revision/update/freshness等主模型专属时效机制。"
            ),
        },
        {
            "item": "Deep seeds",
            "description": (
                "PlainLSTM固定运行3个种子；主比较使用3-seed ensemble mean，"
                "并单独报告每个seed整体结果。"
            ),
        },
        {
            "item": "Training budget",
            "description": (
                "Ridge与PlainLSTM使用同一确定性TRAIN sample_id预算，"
                "避免主模型和基线因训练样本量不一致造成不公平。"
            ),
        },
        {
            "item": "NRMSE",
            "description": (
                "主要NRMSE使用TRAIN标签标准差归一化；"
                "另输出TRAIN P99-P01归一化结果作为敏感性指标。"
            ),
        },
    ])

    with pd.ExcelWriter(BASELINE_CONFIG, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="config", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def read_config() -> dict[str, Any]:
    if not BASELINE_CONFIG.exists():
        raise FileNotFoundError(
            f"缺少 {BASELINE_CONFIG}。请先运行 --prepare-config。"
        )

    df = pd.read_excel(
        BASELINE_CONFIG,
        sheet_name="config",
        engine="openpyxl",
    )
    raw = {
        str(r["key"]).strip(): r["value"]
        for _, r in df.iterrows()
    }

    cfg = {
        "models": [
            x.strip()
            for x in str(raw["models"]).split(",")
            if x.strip()
        ],
        "train_budget_samples": int(float(raw["train_budget_samples"])),
        "validation_tuning_samples": int(float(raw["validation_tuning_samples"])),
        "pilot_station_count": int(float(raw["pilot_station_count"])),
        "pilot_train_budget_samples": int(float(raw["pilot_train_budget_samples"])),
        "pilot_validation_eval_samples": int(float(raw["pilot_validation_eval_samples"])),
        "pilot_validation_tuning_samples": int(float(raw["pilot_validation_tuning_samples"])),
        "ridge_alpha_grid": parse_float_list(raw["ridge_alpha_grid"]),
        "lstm_hidden_size": int(float(raw["lstm_hidden_size"])),
        "lstm_num_layers": int(float(raw["lstm_num_layers"])),
        "lstm_dropout": float(raw["lstm_dropout"]),
        "lstm_batch_size": int(float(raw["lstm_batch_size"])),
        "lstm_max_epochs": int(float(raw["lstm_max_epochs"])),
        "lstm_patience": int(float(raw["lstm_patience"])),
        "lstm_learning_rate": float(raw["lstm_learning_rate"]),
        "lstm_weight_decay": float(raw["lstm_weight_decay"]),
        "lstm_seeds": parse_int_list(raw["lstm_seeds"]),
        "prediction_chunk_days": int(float(raw["prediction_chunk_days"])),
        "device": str(raw["device"]).strip().lower(),
        "save_lstm_seed_predictions": parse_bool(raw["save_lstm_seed_predictions"]),
        "nrmse_primary": str(raw["nrmse_primary"]).strip(),
    }

    required_models = {
        "persistence",
        "seasonal_mean",
        "ridge",
        "plain_lstm",
    }
    if set(cfg["models"]) != required_models:
        raise RuntimeError(
            "Program10固定要求四类基线："
            "persistence, seasonal_mean, ridge, plain_lstm"
        )

    if len(cfg["lstm_seeds"]) < 3:
        raise RuntimeError("PlainLSTM至少需要3个随机种子。")

    if cfg["nrmse_primary"] != "train_std":
        raise RuntimeError("当前Program10固定nrmse_primary=train_std。")

    return cfg


# =============================================================================
# 输入验证 / 依赖
# =============================================================================

def validate_inputs() -> None:
    required = [
        TRAIN_INDEX,
        VAL_INDEX,
        PROGRAM09_VALIDATION,
        SCALER_PATH,
        FEATURE_DICT_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]

    if not TRAIN_STATE_DIR.exists():
        missing.append(str(TRAIN_STATE_DIR))
    if not VAL_STATE_DIR.exists():
        missing.append(str(VAL_STATE_DIR))

    if missing:
        raise FileNotFoundError(
            "Program10缺少Program09正式输出：\n"
            + "\n".join(missing)
        )

    v = pd.read_excel(PROGRAM09_VALIDATION, engine="openpyxl")

    if (
        "hard_validation_pass" not in v.columns
        or not parse_bool(v.loc[0, "hard_validation_pass"])
    ):
        raise RuntimeError(
            "Program09 hard_validation_pass != TRUE，禁止Program10。"
        )

    if (
        "test_locked_for_model_selection" in v.columns
        and not parse_bool(v.loc[0, "test_locked_for_model_selection"])
    ):
        raise RuntimeError(
            "Program09未锁定TEST，禁止Program10。"
        )


def require_ml_dependencies() -> None:
    missing = []

    try:
        import sklearn  # noqa: F401
        import joblib  # noqa: F401
    except ImportError:
        missing.append("scikit-learn joblib")

    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")

    if missing:
        raise RuntimeError(
            "Program10缺少机器学习依赖："
            + ", ".join(missing)
            + "\n请在当前Python 3.12环境安装后重试。"
        )


# =============================================================================
# DuckDB views / schema discovery
# =============================================================================

def create_views(con: Any) -> None:
    train_glob = qpath(TRAIN_STATE_DIR / "**" / "*.parquet")
    val_glob = qpath(VAL_STATE_DIR / "**" / "*.parquet")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW train_index AS
        SELECT *
        FROM read_parquet('{qpath(TRAIN_INDEX)}')
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW val_index AS
        SELECT *
        FROM read_parquet('{qpath(VAL_INDEX)}')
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

    # 注意：Program10故意不创建test view。


@dataclass
class FeatureSpec:
    indicators: list[str]
    value_cols: list[str]
    missing_cols: list[str]
    time_cols: list[str]
    sequence_features: list[str]
    ridge_feature_names: list[str]


def discover_feature_spec(con: Any) -> FeatureSpec:
    cols = (
        con.execute("DESCRIBE train_states")
        .df()["column_name"]
        .astype(str)
        .tolist()
    )
    colset = set(cols)

    value_cols = sorted(
        [c for c in cols if c.endswith("__model_value_24h")]
    )

    if len(value_cols) != 9:
        raise RuntimeError(
            f"预期9个 __model_value_24h，实际发现 {len(value_cols)}：{value_cols}"
        )

    indicators = [
        c[: -len("__model_value_24h")]
        for c in value_cols
    ]

    missing_cols = []
    for ind in indicators:
        candidates = [
            f"{ind}__model_missing_mask_24h",
            f"{ind}__model_missing_mask",
        ]
        found = [c for c in candidates if c in colset]
        if not found:
            raise RuntimeError(
                f"缺少 {ind} 对应的24h model missing mask。"
            )
        missing_cols.append(found[0])

    time_cols = [c for c in TIME_FEATURES if c in colset]
    if len(time_cols) != 4:
        raise RuntimeError(
            f"缺少周期时间特征。发现：{time_cols}"
        )

    sequence_features = value_cols + missing_cols + time_cols

    bad = [
        f for f in sequence_features
        if any(tok in f for tok in FORBIDDEN_LSTM_FEATURE_TOKENS)
        and "missing_mask" not in f
    ]
    if bad:
        raise RuntimeError(
            "PlainLSTM误包含主模型专属异步特征："
            + ", ".join(bad)
        )

    ridge_names = []
    for ind in indicators:
        ridge_names.extend([
            f"{ind}__current",
            f"{ind}__mean12",
            f"{ind}__std12",
            f"{ind}__delta12",
            f"{ind}__missing_rate12",
            f"{ind}__current_missing",
        ])
    ridge_names.extend(time_cols)

    return FeatureSpec(
        indicators=indicators,
        value_cols=value_cols,
        missing_cols=missing_cols,
        time_cols=time_cols,
        sequence_features=sequence_features,
        ridge_feature_names=ridge_names,
    )


# =============================================================================
# scope / budgets
# =============================================================================

def create_scope_and_budgets(
    con: Any,
    cfg: dict[str, Any],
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
            LIMIT {cfg["pilot_station_count"]}
            """
        )
    else:
        # FORMAL: include all TRAIN stations and all VALIDATION stations.
        # This preserves the full 2023 validation cohort, including stations
        # that did not appear in the 2022 training index.
        con.execute(
            """
            CREATE TABLE scope_stations AS
            SELECT station_id
            FROM (
                SELECT station_id FROM train_index
                UNION
                SELECT station_id FROM val_index
            ) AS all_split_stations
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
        cfg["pilot_train_budget_samples"]
        if pilot
        else cfg["train_budget_samples"]
    )

    val_eval_cap = (
        cfg["pilot_validation_eval_samples"]
        if pilot
        else 0
    )

    val_tune_cap = (
        cfg["pilot_validation_tuning_samples"]
        if pilot
        else cfg["validation_tuning_samples"]
    )

    con.execute("DROP TABLE IF EXISTS train_budget")
    train_total = int(
        con.execute("SELECT count(*) FROM scoped_train").fetchone()[0]
    )
    effective_train_cap = min(train_cap, train_total)

    con.execute(
        f"""
        CREATE TABLE train_budget AS
        SELECT sample_id
        FROM scoped_train
        ORDER BY md5(CAST(sample_id AS VARCHAR))
        LIMIT {effective_train_cap}
        """
    )

    con.execute("DROP TABLE IF EXISTS validation_eval")
    val_total = int(
        con.execute("SELECT count(*) FROM scoped_val").fetchone()[0]
    )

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
    effective_val_tune_cap = min(val_tune_cap, val_eval_n)

    con.execute("DROP TABLE IF EXISTS validation_tuning")
    con.execute(
        f"""
        CREATE TABLE validation_tuning AS
        SELECT sample_id
        FROM validation_eval
        ORDER BY md5(CAST(sample_id AS VARCHAR))
        LIMIT {effective_val_tune_cap}
        """
    )

    return {
        "scope_stations": int(
            con.execute("SELECT count(*) FROM scope_stations").fetchone()[0]
        ),
        "train_budget": int(
            con.execute("SELECT count(*) FROM train_budget").fetchone()[0]
        ),
        "validation_eval": val_eval_n,
        "validation_tuning": int(
            con.execute("SELECT count(*) FROM validation_tuning").fetchone()[0]
        ),
        "scoped_train_total": train_total,
        "scoped_val_total": val_total,
    }


# =============================================================================
# scaler / target metadata
# =============================================================================

def load_scalers() -> dict[str, Any]:
    return json.loads(SCALER_PATH.read_text(encoding="utf-8"))


def target_task_specs(
    scaler: dict[str, Any],
) -> list[dict[str, Any]]:
    tasks = []

    for target in TARGETS:
        for h in HORIZONS:
            key = f"{target}__{h}h"
            if key not in scaler["label_scalers"]:
                raise RuntimeError(
                    f"scaler_parameters_v1.json缺少label scaler：{key}"
                )
            s = scaler["label_scalers"][key]
            tasks.append({
                "target": target,
                "horizon": h,
                "key": key,
                "label_col": f"{target}__label_{h}h",
                "label_scaled_col": f"{target}__label_scaled_{h}h",
                "mask_col": f"{target}__label_mask_{h}h",
                "target_time_col": f"target_time_{h}h",
                "mean": float(s["mean"]),
                "std": float(s["std"]),
                "p01": float(s["p01_train"]),
                "p99": float(s["p99_train"]),
            })

    return tasks


def inverse_label(
    scaled: np.ndarray,
    task: dict[str, Any],
) -> np.ndarray:
    return scaled * task["std"] + task["mean"]


# =============================================================================
# Seasonal mean
# =============================================================================

def fit_seasonal_means(
    con: Any,
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    print("[1/8] 拟合Persistence TRAIN-budget fallback与全TRAIN seasonal mean……")

    out: dict[str, Any] = {}

    for task in tasks:
        label = task["label_col"]
        mask = task["mask_col"]
        tt = task["target_time_col"]

        # SeasonalMean uses all admissible TRAIN labels, not the smaller
        # Ridge/PlainLSTM training budget.
        df = con.execute(
            f"""
            SELECT
                extract(month from "{tt}")::INTEGER AS month,
                extract(hour from "{tt}")::INTEGER AS hour,
                avg("{label}") AS mean_value,
                count(*)::BIGINT AS n
            FROM train_index i
            WHERE "{mask}"=1
              AND "{label}" IS NOT NULL
            GROUP BY 1,2
            ORDER BY 1,2
            """
        ).df()

        # Global fallback for SeasonalMean: all TRAIN labels.
        full_train_fallback = con.execute(
            f"""
            SELECT avg("{label}") AS fallback_mean
            FROM train_index i
            WHERE "{mask}"=1
              AND "{label}" IS NOT NULL
            """
        ).df().iloc[0]["fallback_mean"]

        # Persistence fallback follows the frozen protocol: use the same
        # deterministic TRAIN sample budget used by Ridge and PlainLSTM.
        persistence_budget_fallback = con.execute(
            f"""
            SELECT avg("{label}") AS fallback_mean
            FROM train_index i
            INNER JOIN train_budget b USING(sample_id)
            WHERE "{mask}"=1
              AND "{label}" IS NOT NULL
            """
        ).df().iloc[0]["fallback_mean"]

        if pd.isna(full_train_fallback):
            raise RuntimeError(
                f"TRAIN全量标签无法计算SeasonalMean fallback：{task['key']}"
            )
        if pd.isna(persistence_budget_fallback):
            raise RuntimeError(
                f"TRAIN budget无法计算Persistence fallback：{task['key']}"
            )

        lookup = {
            f"{int(r.month):02d}-{int(r.hour):02d}": float(r.mean_value)
            for r in df.itertuples(index=False)
        }

        out[task["key"]] = {
            "fallback_train_label_mean": float(full_train_fallback),
            "persistence_fallback_train_budget_mean": float(persistence_budget_fallback),
            "month_hour_mean": lookup,
        }

    return out


# =============================================================================
# Ridge rolling features
# =============================================================================

def ridge_window_select(
    spec: FeatureSpec,
    state_view: str,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
) -> str:
    filters = []
    if start_ts is not None:
        filters.append(
            f"decision_time >= TIMESTAMP '{start_ts.strftime('%Y-%m-%d %H:%M:%S')}'"
        )
    if end_ts is not None:
        filters.append(
            f"decision_time < TIMESTAMP '{end_ts.strftime('%Y-%m-%d %H:%M:%S')}'"
        )

    where = (
        "WHERE " + " AND ".join(filters)
        if filters
        else ""
    )

    exprs = [
        "station_id",
        "decision_time",
    ]

    for ind, value_col, missing_col in zip(
        spec.indicators,
        spec.value_cols,
        spec.missing_cols,
    ):
        exprs.extend([
            f'"{value_col}" AS "{ind}__current"',
            (
                f'coalesce(avg(CASE WHEN "{missing_col}"=0 '
                f'THEN "{value_col}" END) OVER w, 0.0) '
                f'AS "{ind}__mean12"'
            ),
            (
                f'coalesce(stddev_samp(CASE WHEN "{missing_col}"=0 '
                f'THEN "{value_col}" END) OVER w, 0.0) '
                f'AS "{ind}__std12"'
            ),
            (
                f'("{value_col}" - '
                f'first_value("{value_col}") OVER w) '
                f'AS "{ind}__delta12"'
            ),
            (
                f'avg(CAST("{missing_col}" AS DOUBLE)) OVER w '
                f'AS "{ind}__missing_rate12"'
            ),
            f'"{missing_col}" AS "{ind}__current_missing"',
        ])

    for c in spec.time_cols:
        exprs.append(f'"{c}"')

    return f"""
        SELECT
            {", ".join(exprs)}
        FROM {state_view}
        {where}
        WINDOW w AS (
            PARTITION BY station_id
            ORDER BY decision_time
            ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
        )
    """


def tabular_dataset_for_table(
    con: Any,
    table_name: str,
    index_view: str,
    state_view: str,
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
) -> pd.DataFrame:
    label_cols = []
    for t in tasks:
        label_cols.extend([
            f'i."{t["label_scaled_col"]}"',
            f'i."{t["label_col"]}"',
            f'i."{t["mask_col"]}"',
        ])

    ridge_cols = [
        f'r."{c}"'
        for c in spec.ridge_feature_names
    ]

    q = f"""
        WITH r AS (
            {ridge_window_select(spec, state_view)}
        )
        SELECT
            i.sample_id,
            i.station_id,
            i.decision_time,
            {", ".join(label_cols)},
            {", ".join(ridge_cols)}
        FROM {index_view} i
        INNER JOIN {table_name} b USING(sample_id)
        INNER JOIN r
          ON i.station_id=r.station_id
         AND i.decision_time=r.decision_time
        ORDER BY i.sample_id
    """
    return con.execute(q).df()


def fit_ridge_models(
    con: Any,
    cfg: dict[str, Any],
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    model_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print("[2/8] 训练Ridge传统机器学习基线并选择alpha……")

    try:
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_squared_error
        import joblib
    except ImportError as exc:
        raise RuntimeError(
            "需要 scikit-learn 与 joblib。"
        ) from exc

    train_df = tabular_dataset_for_table(
        con,
        "train_budget",
        "train_index",
        "train_states",
        spec,
        tasks,
    )

    tune_df = tabular_dataset_for_table(
        con,
        "validation_tuning",
        "val_index",
        "val_states",
        spec,
        tasks,
    )

    X_train = (
        train_df[spec.ridge_feature_names]
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    X_tune = (
        tune_df[spec.ridge_feature_names]
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    ridge_dir = model_root / "ridge"
    ridge_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, Any] = {}
    logs = []

    for task in tasks:
        ytr = train_df[task["label_scaled_col"]].to_numpy(dtype=np.float32)
        mtr = train_df[task["mask_col"]].to_numpy(dtype=np.int8) == 1
        yva = tune_df[task["label_scaled_col"]].to_numpy(dtype=np.float32)
        mva = tune_df[task["mask_col"]].to_numpy(dtype=np.int8) == 1

        if mtr.sum() < 1000 or mva.sum() < 100:
            raise RuntimeError(
                f"Ridge {task['key']}有效标签不足："
                f"train={mtr.sum()}, val_tune={mva.sum()}"
            )

        best_alpha = None
        best_rmse = float("inf")
        best_model = None

        for alpha in cfg["ridge_alpha_grid"]:
            t0 = time.time()
            model = Ridge(alpha=alpha, solver="lsqr")
            model.fit(X_train[mtr], ytr[mtr])
            pred = model.predict(X_tune[mva])
            rmse = float(
                math.sqrt(mean_squared_error(yva[mva], pred))
            )

            logs.append({
                "model": "ridge",
                "task": task["key"],
                "seed": None,
                "epoch": None,
                "alpha": alpha,
                "train_rows": int(mtr.sum()),
                "validation_tuning_rows": int(mva.sum()),
                "validation_scaled_rmse": rmse,
                "elapsed_seconds": time.time() - t0,
                "selected": False,
            })

            if rmse < best_rmse:
                best_rmse = rmse
                best_alpha = alpha
                best_model = model

        assert best_model is not None

        for row in reversed(logs):
            if (
                row["model"] == "ridge"
                and row["task"] == task["key"]
                and row["alpha"] == best_alpha
            ):
                row["selected"] = True
                break

        model_path = ridge_dir / f"{task['key']}.joblib"
        joblib.dump(best_model, model_path)

        models[task["key"]] = {
            "model": best_model,
            "alpha": best_alpha,
            "scaled_validation_tuning_rmse": best_rmse,
            "path": str(model_path),
        }

    return models, logs


# =============================================================================
# Sequence memmap builder
# =============================================================================

def selected_time_bounds(
    con: Any,
    table_name: str,
    index_view: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    r = con.execute(
        f"""
        SELECT
            min(i.decision_time) AS tmin,
            max(i.decision_time) AS tmax
        FROM {index_view} i
        INNER JOIN {table_name} b USING(sample_id)
        """
    ).df().iloc[0]

    return pd.Timestamp(r["tmin"]), pd.Timestamp(r["tmax"])


def iter_time_chunks(
    start: pd.Timestamp,
    end: pd.Timestamp,
    days: int,
):
    cur = pd.Timestamp(start).floor("D")
    final = pd.Timestamp(end) + pd.Timedelta(hours=4)

    while cur < final:
        nxt = min(
            cur + pd.Timedelta(days=days),
            final,
        )
        yield cur, nxt
        cur = nxt


def sequence_query(
    table_name: str,
    index_view: str,
    state_view: str,
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
) -> str:
    state_start = chunk_start - pd.Timedelta(hours=44)

    lag_exprs = []
    feature_aliases = []

    # time-major order：t-44h,...,t
    for lag_k in range(11, -1, -1):
        for fi, col in enumerate(spec.sequence_features):
            alias = f"x__t{11-lag_k:02d}__f{fi:02d}"
            if lag_k == 0:
                lag_exprs.append(
                    f'"{col}" AS "{alias}"'
                )
            else:
                lag_exprs.append(
                    f'lag("{col}", {lag_k}) OVER w AS "{alias}"'
                )
            feature_aliases.append(alias)

    label_exprs = []
    for t in tasks:
        label_exprs.extend([
            f'i."{t["label_scaled_col"]}"',
            f'i."{t["label_col"]}"',
            f'i."{t["mask_col"]}"',
        ])

    alias_select = ", ".join(
        [f'l."{a}"' for a in feature_aliases]
    )

    return f"""
        WITH base AS (
            SELECT *
            FROM {state_view}
            WHERE decision_time >= TIMESTAMP '{state_start.strftime("%Y-%m-%d %H:%M:%S")}'
              AND decision_time < TIMESTAMP '{chunk_end.strftime("%Y-%m-%d %H:%M:%S")}'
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
            i.target_time_4h,
            i.target_time_12h,
            i.target_time_24h,
            {", ".join(label_exprs)},
            l.lag11_time,
            {alias_select}
        FROM {index_view} i
        INNER JOIN {table_name} b USING(sample_id)
        INNER JOIN lagged l
          ON i.station_id=l.station_id
         AND i.decision_time=l.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime("%Y-%m-%d %H:%M:%S")}'
          AND i.decision_time < TIMESTAMP '{chunk_end.strftime("%Y-%m-%d %H:%M:%S")}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
    """


def sequence_feature_aliases(spec: FeatureSpec) -> list[str]:
    aliases = []
    for ti in range(12):
        for fi in range(len(spec.sequence_features)):
            aliases.append(f"x__t{ti:02d}__f{fi:02d}")
    return aliases


def build_sequence_memmaps(
    con: Any,
    cfg: dict[str, Any],
    table_name: str,
    index_view: str,
    state_view: str,
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    out_prefix: Path,
) -> dict[str, Any]:
    n = int(
        con.execute(
            f"SELECT count(*) FROM {table_name}"
        ).fetchone()[0]
    )

    f = len(spec.sequence_features)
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
        shape=(n, 12, f),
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

    tmin, tmax = selected_time_bounds(
        con,
        table_name,
        index_view,
    )

    aliases = sequence_feature_aliases(spec)

    offset = 0
    gap_errors = 0

    for chunk_start, chunk_end in iter_time_chunks(
        tmin,
        tmax,
        cfg["prediction_chunk_days"],
    ):
        df = con.execute(
            sequence_query(
                table_name,
                index_view,
                state_view,
                spec,
                tasks,
                chunk_start,
                chunk_end,
            )
        ).df()

        if df.empty:
            continue

        lag11 = pd.to_datetime(df["lag11_time"])
        dt = pd.to_datetime(df["decision_time"])
        gap_errors += int(
            ((dt - lag11) != pd.Timedelta(hours=44)).sum()
        )

        x = (
            df[aliases]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(len(df), 12, f)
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
        X[offset:end] = x
        Y[offset:end] = np.nan_to_num(y, nan=0.0)
        M[offset:end] = m
        offset = end

    X.flush()
    Y.flush()
    M.flush()

    if offset != n:
        raise RuntimeError(
            f"sequence memmap行数不一致：expected={n}, written={offset}"
        )

    if gap_errors != 0:
        raise RuntimeError(
            f"发现 {gap_errors} 个LSTM 12步时间间隔错误。"
        )

    return {
        "x_path": x_path,
        "y_path": y_path,
        "m_path": m_path,
        "n": n,
        "timesteps": 12,
        "features": f,
        "tasks": k,
        "gap_errors": gap_errors,
    }


# =============================================================================
# PlainLSTM
# =============================================================================

def resolve_device(cfg: dict[str, Any]) -> str:
    import torch

    requested = cfg["device"]

    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求cuda，但当前torch检测不到CUDA。")
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    raise RuntimeError("device必须为 auto/cpu/cuda。")


def train_plain_lstm(
    cfg: dict[str, Any],
    train_mm: dict[str, Any],
    val_mm: dict[str, Any],
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    model_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    print("[3/8] 训练PlainLSTM三随机种子基线……")

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    device = resolve_device(cfg)

    class MemmapDataset(Dataset):
        def __init__(self, meta: dict[str, Any]):
            self.meta = meta
            self.x = np.memmap(
                meta["x_path"],
                dtype="float32",
                mode="r",
                shape=(
                    meta["n"],
                    meta["timesteps"],
                    meta["features"],
                ),
            )
            self.y = np.memmap(
                meta["y_path"],
                dtype="float32",
                mode="r",
                shape=(meta["n"], meta["tasks"]),
            )
            self.m = np.memmap(
                meta["m_path"],
                dtype="uint8",
                mode="r",
                shape=(meta["n"], meta["tasks"]),
            )

        def __len__(self):
            return self.meta["n"]

        def __getitem__(self, idx):
            return (
                torch.from_numpy(np.array(self.x[idx], copy=True)),
                torch.from_numpy(np.array(self.y[idx], copy=True)),
                torch.from_numpy(
                    np.array(self.m[idx], copy=True).astype(np.float32)
                ),
            )

    class PlainLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=len(spec.sequence_features),
                hidden_size=cfg["lstm_hidden_size"],
                num_layers=cfg["lstm_num_layers"],
                dropout=(
                    cfg["lstm_dropout"]
                    if cfg["lstm_num_layers"] > 1
                    else 0.0
                ),
                batch_first=True,
            )
            self.head = nn.Linear(
                cfg["lstm_hidden_size"],
                len(tasks),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    def masked_mse(pred, y, mask):
        diff2 = (pred - y) ** 2
        weighted = diff2 * mask
        denom = torch.clamp(mask.sum(), min=1.0)
        return weighted.sum() / denom

    train_ds = MemmapDataset(train_mm)
    val_ds = MemmapDataset(val_mm)

    lstm_dir = model_root / "plain_lstm"
    lstm_dir.mkdir(parents=True, exist_ok=True)

    seed_models = []
    logs = []

    for seed in cfg["lstm_seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        gen = torch.Generator()
        gen.manual_seed(seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg["lstm_batch_size"],
            shuffle=True,
            num_workers=0,
            generator=gen,
            pin_memory=(device == "cuda"),
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=cfg["lstm_batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )

        model = PlainLSTM().to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lstm_learning_rate"],
            weight_decay=cfg["lstm_weight_decay"],
        )

        best_val = float("inf")
        best_epoch = 0
        patience_left = cfg["lstm_patience"]
        checkpoint = lstm_dir / f"seed_{seed}.pt"

        for epoch in range(1, cfg["lstm_max_epochs"] + 1):
            t0 = time.time()
            model.train()
            train_squared_error_sum = 0.0
            train_valid_label_count = 0.0

            for xb, yb, mb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = masked_mse(pred, yb, mb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )
                opt.step()

                train_squared_error_sum += float(
                    (((pred.detach() - yb) ** 2) * mb).sum().item()
                )
                train_valid_label_count += float(mb.sum().item())

            model.eval()
            val_squared_error_sum = 0.0
            val_valid_label_count = 0.0

            with torch.no_grad():
                for xb, yb, mb in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    mb = mb.to(device, non_blocking=True)

                    pred = model(xb)

                    val_squared_error_sum += float(
                        (((pred - yb) ** 2) * mb).sum().item()
                    )
                    val_valid_label_count += float(mb.sum().item())

            if train_valid_label_count <= 0:
                raise RuntimeError(
                    f"PlainLSTM seed={seed} TRAIN没有有效标签，无法训练。"
                )
            if val_valid_label_count <= 0:
                raise RuntimeError(
                    f"PlainLSTM seed={seed} validation tuning没有有效标签，无法早停。"
                )

            # Aggregate globally over valid labels. Averaging batch means would
            # give small/low-coverage batches the same weight as full batches.
            train_loss = train_squared_error_sum / train_valid_label_count
            val_loss = val_squared_error_sum / val_valid_label_count
            if not math.isfinite(val_loss):
                raise RuntimeError(
                    f"PlainLSTM seed={seed} validation loss非有限值：{val_loss}"
                )

            improved = val_loss < best_val - 1e-6

            logs.append({
                "model": "plain_lstm",
                "task": "multi_task_15_heads",
                "seed": seed,
                "epoch": epoch,
                "alpha": None,
                "train_rows": train_mm["n"],
                "validation_tuning_rows": val_mm["n"],
                "train_scaled_mse": train_loss,
                "validation_scaled_mse": val_loss,
                "validation_scaled_rmse": math.sqrt(val_loss),
                "elapsed_seconds": time.time() - t0,
                "selected": bool(improved),
                "device": device,
            })

            if improved:
                best_val = val_loss
                best_epoch = epoch
                patience_left = cfg["lstm_patience"]

                torch.save(
                    {
                        "program_version": PROGRAM_VERSION,
                        "seed": seed,
                        "input_features": spec.sequence_features,
                        "targets": TARGETS,
                        "horizons": HORIZONS,
                        "state_dict": model.state_dict(),
                        "hidden_size": cfg["lstm_hidden_size"],
                        "num_layers": cfg["lstm_num_layers"],
                        "dropout": cfg["lstm_dropout"],
                        "best_epoch": best_epoch,
                        "best_validation_scaled_mse": best_val,
                    },
                    checkpoint,
                )
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        saved = torch.load(
            checkpoint,
            map_location=device,
        )
        model.load_state_dict(saved["state_dict"])
        model.eval()

        seed_models.append({
            "seed": seed,
            "model": model,
            "path": str(checkpoint),
            "best_epoch": saved["best_epoch"],
            "best_validation_scaled_mse": saved["best_validation_scaled_mse"],
        })

    return seed_models, logs, device


# =============================================================================
# Validation prediction
# =============================================================================

def physical_persistence_from_row(
    current_scaled: np.ndarray,
    current_missing: np.ndarray,
    feature_scaler: dict[str, Any],
    task: dict[str, Any],
) -> np.ndarray:
    physical = (
        current_scaled * float(feature_scaler["std"])
        + float(feature_scaler["mean"])
    )
    fallback = float(task["mean"])

    out = physical.astype(np.float64, copy=True)
    out[current_missing == 1] = fallback
    return out


def seasonal_predict(
    target_times: pd.Series,
    seasonal_task: dict[str, Any],
) -> np.ndarray:
    ts = pd.to_datetime(target_times)
    fallback = float(
        seasonal_task["fallback_train_label_mean"]
    )
    lookup = seasonal_task["month_hour_mean"]

    preds = np.full(len(ts), fallback, dtype=np.float64)

    keys = (
        ts.dt.month.astype(str).str.zfill(2)
        + "-"
        + ts.dt.hour.astype(str).str.zfill(2)
    )

    for key, idx in keys.groupby(keys).groups.items():
        val = lookup.get(key)
        if val is not None:
            preds[np.asarray(list(idx), dtype=int)] = float(val)

    return preds


def validation_chunk_query(
    con: Any,
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # tabular features
    label_exprs = []
    target_time_exprs = []

    for t in tasks:
        label_exprs.extend([
            f'i."{t["label_col"]}"',
            f'i."{t["mask_col"]}"',
        ])

    for h in HORIZONS:
        target_time_exprs.append(
            f'i."target_time_{h}h"'
        )

    ridge_cols = [
        f'r."{c}"'
        for c in spec.ridge_feature_names
    ]

    state_start = chunk_start - pd.Timedelta(hours=44)

    rolling_sql = ridge_window_select(
        spec,
        "val_states",
        state_start,
        chunk_end,
    )

    tab_df = con.execute(
        f"""
        WITH r AS (
            {rolling_sql}
        )
        SELECT
            i.sample_id,
            i.station_id,
            i.decision_time,
            {", ".join(target_time_exprs)},
            {", ".join(label_exprs)},
            {", ".join(ridge_cols)}
        FROM val_index i
        INNER JOIN validation_eval e USING(sample_id)
        INNER JOIN r
          ON i.station_id=r.station_id
         AND i.decision_time=r.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime("%Y-%m-%d %H:%M:%S")}'
          AND i.decision_time < TIMESTAMP '{chunk_end.strftime("%Y-%m-%d %H:%M:%S")}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
        """
    ).df()

    seq_df = con.execute(
        sequence_query(
            "validation_eval",
            "val_index",
            "val_states",
            spec,
            tasks,
            chunk_start,
            chunk_end,
        )
    ).df()

    return tab_df, seq_df


def run_validation_predictions(
    con: Any,
    cfg: dict[str, Any],
    spec: FeatureSpec,
    tasks: list[dict[str, Any]],
    scaler: dict[str, Any],
    seasonal: dict[str, Any],
    ridge_models: dict[str, Any],
    lstm_models: list[dict[str, Any]],
    device: str,
    pilot: bool,
) -> tuple[Path, dict[str, Any]]:
    print("[4/8] 生成逐样本2023 VALIDATION预测；不读取2024 TEST……")

    import torch

    pred_work_dir = TEMP_DIR / (
        "prediction_shards_pilot"
        if pilot
        else "prediction_shards"
    )
    safe_remove(pred_work_dir)
    pred_work_dir.mkdir(parents=True, exist_ok=True)

    aliases = sequence_feature_aliases(spec)
    f = len(spec.sequence_features)

    tmin, tmax = selected_time_bounds(
        con,
        "validation_eval",
        "val_index",
    )

    seed_acc: dict[tuple[int, str], dict[str, float]] = {}

    shard_paths = []
    chunk_id = 0
    total_rows = 0
    gap_errors = 0
    missing_prediction_errors = 0

    for chunk_start, chunk_end in iter_time_chunks(
        tmin,
        tmax,
        cfg["prediction_chunk_days"],
    ):
        tab_df, seq_df = validation_chunk_query(
            con,
            chunk_start,
            chunk_end,
            spec,
            tasks,
        )

        if tab_df.empty:
            continue

        if len(tab_df) != len(seq_df):
            raise RuntimeError(
                f"validation chunk行数不一致：tab={len(tab_df)}, seq={len(seq_df)}"
            )

        key_cols = ["sample_id", "station_id", "decision_time"]

        tab_keys = tab_df[key_cols].astype(str)
        seq_keys = seq_df[key_cols].astype(str)

        if not tab_keys.equals(seq_keys):
            raise RuntimeError(
                "validation tabular与sequence样本顺序不一致。"
            )

        gap_errors += int(
            (
                pd.to_datetime(seq_df["decision_time"])
                - pd.to_datetime(seq_df["lag11_time"])
                != pd.Timedelta(hours=44)
            ).sum()
        )

        X_ridge = (
            tab_df[spec.ridge_feature_names]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )

        X_seq = (
            seq_df[aliases]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(len(seq_df), 12, f)
        )

        out = pd.DataFrame({
            "sample_id": tab_df["sample_id"],
            "station_id": tab_df["station_id"],
            "decision_time": tab_df["decision_time"],
        })

        for h in HORIZONS:
            out[f"target_time_{h}h"] = tab_df[f"target_time_{h}h"]
            month = pd.to_datetime(
                tab_df[f"target_time_{h}h"]
            ).dt.month
            out[f"season_{h}h"] = month.map(season_from_month)

        with torch.no_grad():
            xt = torch.from_numpy(X_seq).to(device)
            seed_scaled = []

            for item in lstm_models:
                p = (
                    item["model"](xt)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                seed_scaled.append(p)

        ensemble_scaled = np.mean(
            np.stack(seed_scaled, axis=0),
            axis=0,
        )

        for ti, task in enumerate(tasks):
            label = task["label_col"]
            mask = task["mask_col"]

            y = tab_df[label].to_numpy(dtype=np.float64)
            m = tab_df[mask].fillna(0).to_numpy(dtype=np.uint8)

            out[label] = y
            out[mask] = m

            target = task["target"]
            horizon = task["horizon"]

            current_col = f"{target}__current"
            current_missing_col = f"{target}__current_missing"
            input_scaler_key = f"{target}__model_value_24h"

            if input_scaler_key not in scaler["feature_scalers"]:
                raise RuntimeError(
                    f"缺少输入scaler：{input_scaler_key}"
                )

            persistence_task = dict(task)
            persistence_task["mean"] = seasonal[task["key"]][
                "persistence_fallback_train_budget_mean"
            ]

            persistence = physical_persistence_from_row(
                tab_df[current_col].to_numpy(dtype=np.float64),
                tab_df[current_missing_col].to_numpy(dtype=np.uint8),
                scaler["feature_scalers"][input_scaler_key],
                persistence_task,
            )

            seasonal_pred = seasonal_predict(
                tab_df[task["target_time_col"]],
                seasonal[task["key"]],
            )

            ridge_scaled = ridge_models[task["key"]]["model"].predict(
                X_ridge
            )
            ridge_physical = inverse_label(
                ridge_scaled,
                task,
            )

            lstm_physical = inverse_label(
                ensemble_scaled[:, ti],
                task,
            )

            out[f"pred__persistence__{task['key']}"] = persistence
            out[f"pred__seasonal_mean__{task['key']}"] = seasonal_pred
            out[f"pred__ridge__{task['key']}"] = ridge_physical
            out[f"pred__plain_lstm_ensemble__{task['key']}"] = lstm_physical

            if cfg["save_lstm_seed_predictions"]:
                for si, item in enumerate(lstm_models):
                    sp = inverse_label(
                        seed_scaled[si][:, ti],
                        task,
                    )
                    out[
                        f"pred__plain_lstm_seed_{item['seed']}__{task['key']}"
                    ] = sp

            valid = m == 1
            if valid.any():
                yv = y[valid]

                # 三个seed整体指标累加，不必强制保存逐样本seed预测。
                for si, item in enumerate(lstm_models):
                    pv = inverse_label(
                        seed_scaled[si][valid, ti],
                        task,
                    )
                    k = (item["seed"], task["key"])
                    acc = seed_acc.setdefault(
                        k,
                        {
                            "n": 0.0,
                            "sum_abs": 0.0,
                            "sum_sq": 0.0,
                            "sum_y": 0.0,
                            "sum_y2": 0.0,
                        },
                    )
                    err = pv - yv
                    acc["n"] += float(len(yv))
                    acc["sum_abs"] += float(np.abs(err).sum())
                    acc["sum_sq"] += float((err ** 2).sum())
                    acc["sum_y"] += float(yv.sum())
                    acc["sum_y2"] += float((yv ** 2).sum())

            for model_name in MODELS_FOR_MAIN_METRICS:
                col = f"pred__{model_name}__{task['key']}"
                vals = out[col].to_numpy()
                bad = valid & ~np.isfinite(vals)
                missing_prediction_errors += int(bad.sum())

        shard = pred_work_dir / f"chunk_{chunk_id:04d}.parquet"
        out.to_parquet(
            shard,
            index=False,
            compression="zstd",
        )
        shard_paths.append(shard)
        chunk_id += 1
        total_rows += len(out)

    if gap_errors != 0:
        raise RuntimeError(
            f"验证集sequence时间间隔错误：{gap_errors}"
        )

    if missing_prediction_errors != 0:
        raise RuntimeError(
            f"存在有效标签但基线预测缺失：{missing_prediction_errors}"
        )

    final_path = (
        PRED_DIR / (
            "baseline_validation_predictions_pilot.parquet"
            if pilot
            else "baseline_validation_predictions.parquet"
        )
    )
    safe_remove(final_path)

    glob = qpath(pred_work_dir / "*.parquet")

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet('{glob}')
            ORDER BY decision_time, station_id, sample_id
        )
        TO '{qpath(final_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    seed_metrics_rows = []

    for item in lstm_models:
        seed = item["seed"]

        for task in tasks:
            acc = seed_acc[(seed, task["key"])]
            n = acc["n"]
            mae = acc["sum_abs"] / n
            rmse = math.sqrt(acc["sum_sq"] / n)
            sst = acc["sum_y2"] - (acc["sum_y"] ** 2 / n)
            r2 = (
                1.0 - acc["sum_sq"] / sst
                if sst > 0
                else math.nan
            )

            seed_metrics_rows.append({
                "model": "plain_lstm",
                "seed": seed,
                "target": task["target"],
                "horizon_hours": task["horizon"],
                "n": int(n),
                "mae": mae,
                "rmse": rmse,
                "nrmse_train_std": rmse / task["std"],
                "nrmse_train_p99_p01": (
                    rmse / (task["p99"] - task["p01"])
                    if task["p99"] > task["p01"]
                    else math.nan
                ),
                "r2": r2,
            })

    return final_path, {
        "validation_rows": total_rows,
        "gap_errors": gap_errors,
        "missing_prediction_errors": missing_prediction_errors,
        "seed_metrics": pd.DataFrame(seed_metrics_rows),
        "prediction_shards": len(shard_paths),
    }


# =============================================================================
# Metrics
# =============================================================================

def metric_query(
    pred_path: Path,
    task: dict[str, Any],
    model_name: str,
    group_col: str | None = None,
) -> pd.DataFrame:
    import duckdb

    label = task["label_col"]
    mask = task["mask_col"]
    pred = f"pred__{model_name}__{task['key']}"

    if group_col is None:
        group_select = ""
        group_by = ""
    else:
        group_select = f'"{group_col}" AS group_value,'
        group_by = "GROUP BY 1"

    con = duckdb.connect()

    try:
        df = con.execute(
            f"""
            SELECT
                {group_select}
                count(*)::BIGINT AS n,
                avg(abs("{pred}" - "{label}")) AS mae,
                sqrt(avg(power("{pred}" - "{label}", 2))) AS rmse,
                CASE
                    WHEN (
                        sum(power("{label}", 2))
                        - power(sum("{label}"), 2) / count(*)
                    ) > 0
                    THEN 1.0
                         - sum(power("{pred}" - "{label}", 2))
                           / (
                                sum(power("{label}", 2))
                                - power(sum("{label}"), 2) / count(*)
                             )
                    ELSE NULL
                END AS r2
            FROM read_parquet('{qpath(pred_path)}')
            WHERE "{mask}"=1
              AND "{label}" IS NOT NULL
              AND "{pred}" IS NOT NULL
            {group_by}
            """
        ).df()
    finally:
        con.close()

    return df


def build_metrics(
    pred_path: Path,
    tasks: list[dict[str, Any]],
    seed_metrics_df: pd.DataFrame,
    pilot: bool,
) -> Path:
    print("[5/8] 计算MAE/RMSE/NRMSE/R²，并按目标/时域/站点/季节汇总……")

    overall_rows = []
    station_frames = []
    season_frames = []

    for task in tasks:
        for model_name in MODELS_FOR_MAIN_METRICS:
            ov = metric_query(
                pred_path,
                task,
                model_name,
                None,
            )

            if ov.empty:
                raise RuntimeError(
                    f"没有可用metric：{model_name}, {task['key']}"
                )

            r = ov.iloc[0].to_dict()
            rmse = float(r["rmse"])

            overall_rows.append({
                "model": model_name,
                "target": task["target"],
                "horizon_hours": task["horizon"],
                "n": int(r["n"]),
                "mae": float(r["mae"]),
                "rmse": rmse,
                "nrmse_train_std": rmse / task["std"],
                "nrmse_train_p99_p01": (
                    rmse / (task["p99"] - task["p01"])
                    if task["p99"] > task["p01"]
                    else math.nan
                ),
                "r2": float(r["r2"]) if pd.notna(r["r2"]) else math.nan,
            })

            st = metric_query(
                pred_path,
                task,
                model_name,
                "station_id",
            )
            st["model"] = model_name
            st["target"] = task["target"]
            st["horizon_hours"] = task["horizon"]
            st["nrmse_train_std"] = st["rmse"] / task["std"]
            station_frames.append(st)

            season_col = f"season_{task['horizon']}h"
            se = metric_query(
                pred_path,
                task,
                model_name,
                season_col,
            )
            se["model"] = model_name
            se["target"] = task["target"]
            se["horizon_hours"] = task["horizon"]
            se["nrmse_train_std"] = se["rmse"] / task["std"]
            season_frames.append(se)

    overall_df = pd.DataFrame(overall_rows)
    station_df = pd.concat(station_frames, ignore_index=True)
    season_df = pd.concat(season_frames, ignore_index=True)

    out = (
        METRIC_DIR / (
            "baseline_validation_metrics_pilot.xlsx"
            if pilot
            else "baseline_validation_metrics.xlsx"
        )
    )

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        overall_df.to_excel(
            writer,
            sheet_name="overall",
            index=False,
        )
        seed_metrics_df.to_excel(
            writer,
            sheet_name="lstm_seed_overall",
            index=False,
        )
        station_df.to_excel(
            writer,
            sheet_name="by_station",
            index=False,
        )
        season_df.to_excel(
            writer,
            sheet_name="by_season",
            index=False,
        )

        pd.DataFrame([
            {
                "metric": "NRMSE_train_std",
                "definition": "RMSE / corresponding TRAIN target-horizon label standard deviation",
            },
            {
                "metric": "NRMSE_train_p99_p01",
                "definition": "RMSE / (TRAIN P99 - TRAIN P01)",
            },
            {
                "metric": "R2",
                "definition": "1 - SSE/SST on VALIDATION",
            },
        ]).to_excel(
            writer,
            sheet_name="metric_definitions",
            index=False,
        )

    return out


# =============================================================================
# Validation / run info
# =============================================================================

def write_validation(
    con: Any,
    cfg: dict[str, Any],
    budget_info: dict[str, int],
    spec: FeatureSpec,
    prediction_info: dict[str, Any],
    pred_path: Path,
    ridge_models: dict[str, Any],
    lstm_models: list[dict[str, Any]],
    pilot: bool,
) -> pd.DataFrame:
    print("[6/8] 执行Program10硬验证……")

    pred_n = int(
        con.execute(
            f"""
            SELECT count(*)
            FROM read_parquet('{qpath(pred_path)}')
            """
        ).fetchone()[0]
    )
    pred_unique = int(
        con.execute(
            f"""
            SELECT count(DISTINCT sample_id)
            FROM read_parquet('{qpath(pred_path)}')
            """
        ).fetchone()[0]
    )

    prediction_id_mismatch = int(
        con.execute(
            f"""
            SELECT count(*) FROM (
                (SELECT sample_id FROM validation_eval
                 EXCEPT
                 SELECT sample_id FROM read_parquet('{qpath(pred_path)}'))
                UNION ALL
                (SELECT sample_id FROM read_parquet('{qpath(pred_path)}')
                 EXCEPT
                 SELECT sample_id FROM validation_eval)
            ) AS id_diff
            """
        ).fetchone()[0]
    )

    train_val_overlap = int(
        con.execute(
            """
            SELECT count(*)
            FROM train_budget t
            INNER JOIN validation_eval v USING(sample_id)
            """
        ).fetchone()[0]
    )

    forbidden_lstm_features = [
        f for f in spec.sequence_features
        if any(tok in f for tok in FORBIDDEN_LSTM_FEATURE_TOKENS)
        and "missing_mask" not in f
    ]

    row = {
        "program_version": PROGRAM_VERSION,
        "mode": "pilot" if pilot else "formal",
        "scope_stations": budget_info["scope_stations"],
        "train_budget_samples": budget_info["train_budget"],
        "validation_eval_samples": budget_info["validation_eval"],
        "validation_tuning_samples": budget_info["validation_tuning"],
        "prediction_rows": pred_n,
        "prediction_unique_sample_ids": pred_unique,
        "prediction_rows_match_validation_eval": (
            pred_n == budget_info["validation_eval"]
        ),
        "prediction_sample_id_unique": (
            pred_unique == pred_n
        ),
        "prediction_sample_id_set_mismatch": prediction_id_mismatch,
        # This field describes the formal run only. A PILOT intentionally
        # evaluates a subset, so it must report False rather than masquerade
        # as a full-cohort validation run.
        "formal_validation_uses_all_scoped_validation_samples": (
            (not pilot)
            and budget_info["validation_eval"] == budget_info["scoped_val_total"]
        ),
        "train_validation_sample_id_overlap": train_val_overlap,
        "persistence_present": True,
        "seasonal_mean_present": True,
        "ridge_tasks_trained": len(ridge_models),
        "ridge_all_15_tasks_trained": len(ridge_models) == 15,
        "plain_lstm_seed_count": len(lstm_models),
        "plain_lstm_at_least_3_seeds": len(lstm_models) >= 3,
        "plain_lstm_sequence_steps": 12,
        "plain_lstm_sequence_feature_count": len(spec.sequence_features),
        "plain_lstm_forbidden_async_feature_count": len(forbidden_lstm_features),
        "sequence_gap_errors": prediction_info["gap_errors"],
        "missing_prediction_errors": prediction_info["missing_prediction_errors"],
        "test_index_loaded": False,
        "test_state_loaded": False,
        "test_used_for_model_selection": False,
        "random_split_used": False,
        "program09_scaler_retrained": False,
        "same_train_budget_for_ridge_and_lstm": True,
        "hard_validation_pass": bool(
            pred_n == budget_info["validation_eval"]
            and pred_unique == pred_n
            and prediction_id_mismatch == 0
            and (pilot or budget_info["validation_eval"] == budget_info["scoped_val_total"])
            and train_val_overlap == 0
            and len(ridge_models) == 15
            and len(lstm_models) >= 3
            and len(forbidden_lstm_features) == 0
            and prediction_info["gap_errors"] == 0
            and prediction_info["missing_prediction_errors"] == 0
        ),
    }

    df = pd.DataFrame([row])

    out = (
        LOG_DIR / (
            "program10_validation_pilot.xlsx"
            if pilot
            else "program10_validation.xlsx"
        )
    )
    df.to_excel(out, index=False, engine="openpyxl")
    return df


def write_training_log(
    rows: list[dict[str, Any]],
    pilot: bool,
) -> Path:
    out = (
        LOG_DIR / (
            "baseline_training_log_pilot.csv"
            if pilot
            else "baseline_training_log.csv"
        )
    )
    pd.DataFrame(rows).to_csv(
        out,
        index=False,
        encoding="utf-8-sig",
    )
    return out


def write_run_info(
    cfg: dict[str, Any],
    budget_info: dict[str, int],
    spec: FeatureSpec,
    validation_df: pd.DataFrame,
    pred_path: Path,
    metric_path: Path,
    pilot: bool,
    device: str,
) -> Path:
    out = (
        AUDIT_DIR / (
            "program10_run_info_pilot.json"
            if pilot
            else "program10_run_info.json"
        )
    )

    payload = {
        "program": "10_train_baseline_models.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "mode": "pilot" if pilot else "formal",
        "budget_info": budget_info,
        "config": cfg,
        "device": device,
        "sequence_features": spec.sequence_features,
        "ridge_features": spec.ridge_feature_names,
        "scientific_guards": [
            "2024 TEST not loaded",
            "TRAIN/VALIDATION fixed by Program09",
            "same deterministic TRAIN budget for Ridge and PlainLSTM",
            "Persistence fallback uses TRAIN-budget target mean",
            "SeasonalMean fitted on all TRAIN labels only",
            "PlainLSTM excludes age/delay/revision/update/freshness mechanisms",
            "PlainLSTM runs at least 3 seeds",
            "all reported validation metrics in physical units",
            "NRMSE denominator comes from TRAIN only",
        ],
        "hashes": {
            "train_index_sha256": sha256_if_exists(TRAIN_INDEX),
            "validation_index_sha256": sha256_if_exists(VAL_INDEX),
            "program09_validation_sha256": sha256_if_exists(PROGRAM09_VALIDATION),
            "scaler_sha256": sha256_if_exists(SCALER_PATH),
            "baseline_config_sha256": sha256_if_exists(BASELINE_CONFIG),
            "prediction_sha256": sha256_if_exists(pred_path),
            "metrics_sha256": sha256_if_exists(metric_path),
        },
        "hard_validation_pass": bool(
            validation_df.loc[0, "hard_validation_pass"]
        ),
    }

    out.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return out


# =============================================================================
# 主流程
# =============================================================================

def run(
    con: Any,
    cfg: dict[str, Any],
    pilot: bool,
    overwrite: bool,
) -> None:
    suffix = "_pilot" if pilot else ""

    pred_path = PRED_DIR / f"baseline_validation_predictions{suffix}.parquet"
    metric_path = METRIC_DIR / f"baseline_validation_metrics{suffix}.xlsx"
    validation_path = LOG_DIR / f"program10_validation{suffix}.xlsx"
    training_log_path = LOG_DIR / f"baseline_training_log{suffix}.csv"
    model_root = MODEL_DIR / ("pilot" if pilot else "formal")

    outputs = [
        pred_path,
        metric_path,
        validation_path,
        training_log_path,
        model_root,
        TEMP_DIR / (
            "prediction_shards_pilot"
            if pilot else "prediction_shards"
        ),
        TEMP_DIR / (
            "train_sequence_pilot_x.dat"
            if pilot else "train_sequence_x.dat"
        ),
        TEMP_DIR / (
            "train_sequence_pilot_y.dat"
            if pilot else "train_sequence_y.dat"
        ),
        TEMP_DIR / (
            "train_sequence_pilot_m.dat"
            if pilot else "train_sequence_m.dat"
        ),
        TEMP_DIR / (
            "val_tune_sequence_pilot_x.dat"
            if pilot else "val_tune_sequence_x.dat"
        ),
        TEMP_DIR / (
            "val_tune_sequence_pilot_y.dat"
            if pilot else "val_tune_sequence_y.dat"
        ),
        TEMP_DIR / (
            "val_tune_sequence_pilot_m.dat"
            if pilot else "val_tune_sequence_m.dat"
        ),
    ]

    existing = [p for p in outputs if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Program10输出已存在。如确认重跑请添加 --overwrite：\n"
            + "\n".join(str(p) for p in existing)
        )

    if overwrite:
        for p in outputs:
            safe_remove(p)

    model_root.mkdir(parents=True, exist_ok=True)

    spec = discover_feature_spec(con)
    scaler = load_scalers()
    tasks = target_task_specs(scaler)

    budget_info = create_scope_and_budgets(
        con,
        cfg,
        pilot,
    )

    print(
        f"运行模式：{'PILOT' if pilot else 'FORMAL'}；"
        f"scope stations={budget_info['scope_stations']:,}；"
        f"train budget={budget_info['train_budget']:,}；"
        f"validation eval={budget_info['validation_eval']:,}；"
        f"validation tuning={budget_info['validation_tuning']:,}"
    )

    seasonal = fit_seasonal_means(
        con,
        tasks,
    )

    persistence_dir = model_root / "persistence"
    persistence_dir.mkdir(parents=True, exist_ok=True)
    (persistence_dir / "persistence_config.json").write_text(
        json.dumps(
            {
                "rule": (
                    "use decision-time target current 24h-fresh physical value; "
                    "if unavailable use target-horizon TRAIN-budget label mean"
                ),
                "targets": TARGETS,
                "horizons": HORIZONS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    seasonal_dir = model_root / "seasonal_mean"
    seasonal_dir.mkdir(parents=True, exist_ok=True)
    (seasonal_dir / "seasonal_mean_config.json").write_text(
        json.dumps(
            seasonal,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    ridge_models, ridge_logs = fit_ridge_models(
        con,
        cfg,
        spec,
        tasks,
        model_root,
    )

    print("      构建PlainLSTM TRAIN sequence memmap……")
    train_prefix = TEMP_DIR / (
        "train_sequence_pilot"
        if pilot
        else "train_sequence"
    )
    train_mm = build_sequence_memmaps(
        con,
        cfg,
        "train_budget",
        "train_index",
        "train_states",
        spec,
        tasks,
        train_prefix,
    )

    print("      构建PlainLSTM VALIDATION tuning sequence memmap……")
    val_prefix = TEMP_DIR / (
        "val_tune_sequence_pilot"
        if pilot
        else "val_tune_sequence"
    )
    val_mm = build_sequence_memmaps(
        con,
        cfg,
        "validation_tuning",
        "val_index",
        "val_states",
        spec,
        tasks,
        val_prefix,
    )

    lstm_models, lstm_logs, device = train_plain_lstm(
        cfg,
        train_mm,
        val_mm,
        spec,
        tasks,
        model_root,
    )

    training_log = write_training_log(
        ridge_logs + lstm_logs,
        pilot,
    )

    pred_path, prediction_info = run_validation_predictions(
        con,
        cfg,
        spec,
        tasks,
        scaler,
        seasonal,
        ridge_models,
        lstm_models,
        device,
        pilot,
    )

    metric_path = build_metrics(
        pred_path,
        tasks,
        prediction_info["seed_metrics"],
        pilot,
    )

    validation_df = write_validation(
        con,
        cfg,
        budget_info,
        spec,
        prediction_info,
        pred_path,
        ridge_models,
        lstm_models,
        pilot,
    )

    print("[7/8] 写入模型配置、训练日志与复现审计……")

    if not bool(validation_df.loc[0, "hard_validation_pass"]):
        raise RuntimeError(
            "Program10硬验证未通过，禁止进入Program11。"
        )

    run_info = write_run_info(
        cfg,
        budget_info,
        spec,
        validation_df,
        pred_path,
        metric_path,
        pilot,
        device,
    )

    print("[8/8] Program10最终门禁通过。")

    print()
    print("=" * 100)
    print(
        "Program10执行完成"
        + ("（PILOT）" if pilot else "")
    )
    print(f"逐样本VALIDATION预测：{pred_path}")
    print(f"VALIDATION指标：{metric_path}")
    print(f"训练日志：{training_log}")
    print(
        f"硬验证："
        f"{LOG_DIR / ('program10_validation_pilot.xlsx' if pilot else 'program10_validation.xlsx')}"
    )
    print(f"运行审计：{run_info}")
    print(f"PlainLSTM device：{device}")
    print()
    print("进入Program11前必须满足：")
    print("1. Persistence / SeasonalMean / Ridge / PlainLSTM四类基线齐全；")
    print("2. 15个target×horizon任务均有预测；")
    print("3. PlainLSTM >= 3个种子；")
    print("4. validation逐样本预测完整且sample_id唯一；")
    print("5. Program10未读取2024 TEST；")
    print("6. PlainLSTM未使用主模型专属age/delay/revision/update/freshness机制；")
    print("7. hard_validation_pass = TRUE。")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Program10：统一训练Persistence、季节均值、Ridge和PlainLSTM基线"
        )
    )

    parser.add_argument("--prepare-config", action="store_true")
    parser.add_argument("--overwrite-config", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")

    args = parser.parse_args()

    ensure_dirs()

    print("=" * 100)
    print("Program10：统一训练朴素、传统机器学习和序列基线")
    print(f"版本：{PROGRAM_VERSION}")
    print(f"新版工程根目录（输出）：{PROJECT_ROOT}")
    print(f"原始项目根目录（冻结输入，只读）：{SOURCE_ROOT}")
    print(f"输入数据目录：{MODEL_INPUT_DIR}")
    print(f"输出隔离标签：{PROGRAM10_TAG}")
    print(f"threads={args.threads}；memory_limit={args.memory_limit}")
    print(
        "核心规则：2022 TRAIN + 2023 VALIDATION；"
        "2024 TEST完全锁定，不读取。"
    )
    print("=" * 100)

    if args.prepare_config:
        write_default_config(
            overwrite=args.overwrite_config
        )
        print("Program10配置准备完成")
        print(f"配置：{BASELINE_CONFIG}")
        print(f"本版本输出隔离目录：{PROGRAM10_TAG}")
        print()
        print("默认基线：")
        print("- Persistence")
        print("- TRAIN-only SeasonalMean")
        print("- Ridge")
        print("- PlainLSTM（3 seeds）")
        print()
        print("先检查配置，再运行 --pilot。")
        return

    validate_inputs()
    require_ml_dependencies()
    cfg = read_config()

    db_path = TEMP_DIR / "program10_work.duckdb"
    duck_tmp = TEMP_DIR / "duckdb_tmp"

    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(duck_tmp)
    duck_tmp.mkdir(parents=True, exist_ok=True)

    con = open_duckdb(
        db_path,
        args.threads,
        args.memory_limit,
        duck_tmp,
    )

    try:
        create_views(con)
        run(
            con,
            cfg,
            pilot=args.pilot,
            overwrite=args.overwrite,
        )
    finally:
        con.close()
        safe_remove(db_path)
        safe_remove(Path(str(db_path) + ".wal"))
        safe_remove(duck_tmp)


if __name__ == "__main__":
    main()