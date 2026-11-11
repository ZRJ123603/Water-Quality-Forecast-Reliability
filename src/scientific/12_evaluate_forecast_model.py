from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program12
# 12_evaluate_forecast_model.py
#
# 目的
# -----------------------------------------------------------------------------
# 第一次正式解锁 2024 TEST，对 Program10 冻结基线与 Program11 冻结主模型执行：
#   1) 独立逐样本 TEST 推理；
#   2) 物理单位 MAE / RMSE / R2 / NRMSE；
#   3) 完全相同有效样本上的 paired comparison；
#   4) 以站点为聚类单位的 paired cluster bootstrap 置信区间；
#   5) 站点 / 流域 / 月份 / 季节 / 当前有效指标数分组评价；
#   6) 输入冻结注册表、哈希审计与 Program12 硬门禁。
#
# 科研边界
# -----------------------------------------------------------------------------
# A. Program12 只做 inference + evaluation，严禁训练、refit、early stopping、调参。
# B. TEST 结果不得反向修改 Program10/11；若模型表现不理想，也必须如实报告。
# C. 主分析 scope = Program10/11 相同的 TRAIN-seen stations。
# D. PlainLSTM 与 AsyncStateTCN 都使用 3-seed ensemble 做主比较。
# E. 每个 target x horizon 的所有模型只在同一 common paired sample 上比较。
# F. NRMSE 分母固定来自 Program09 TRAIN 标签统计，绝不使用 TEST 标准差。
# G. Bootstrap 以 station 为 cluster，完整保留站内重叠窗口的时间相关性，
#    避免把高频重叠窗口当作 IID 样本。
# =============================================================================


PROJECT_ROOT = _ems_work_root() / '.'
PYTHON_DIR = _ems_code_root() / 'data/python'
MODEL_INPUT_DIR = _ems_work_root() / 'data/model_input'
CONFIG_DIR = _ems_work_root() / 'data/configs'
BASELINE_MODEL_DIR = _ems_work_root() / 'data/models/baselines/formal'
MAIN_MODEL_DIR = _ems_work_root() / 'data/models/main_model'
PRED_DIR = _ems_work_root() / 'data/outputs/predictions'
METRIC_DIR = _ems_work_root() / 'data/outputs/metrics'
FIGURE_DIR = _ems_work_root() / 'data/outputs/figures'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program12'

PROGRAM10_PATH = _ems_code_root() / 'data/python/10_train_baseline_models.py'
PROGRAM11_PATH = _ems_code_root() / 'data/python/11_train_main_forecast_model.py'

TRAIN_INDEX = _ems_work_root() / 'data/model_input/sample_index_train.parquet'
TEST_INDEX = _ems_work_root() / 'data/model_input/sample_index_test.parquet'
TEST_STATE_DIR = _ems_work_root() / 'data/model_input/test/state_shards'

SCALER_PATH = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
BASELINE_CONFIG = _ems_work_root() / 'data/configs/baseline_config_v2.xlsx'
FINAL_FEATURE_CONFIG = _ems_work_root() / 'data/configs/final_feature_config.xlsx'
PROGRAM12_CONFIG = _ems_work_root() / 'data/configs/program12_evaluation_config.xlsx'
FROZEN_MAIN_CONFIG = _ems_work_root() / 'data/models/main_model/frozen_model_config.json'

PROGRAM09_VALIDATION = _ems_work_root() / 'data/outputs/logs/program09_validation.xlsx'
PROGRAM10_VALIDATION = _ems_work_root() / 'data/outputs/logs/program10_validation.xlsx'
PROGRAM11_VALIDATION = _ems_work_root() / 'data/outputs/logs/program11_validation.xlsx'
PROGRAM10A_AUDIT = _ems_work_root() / 'data/outputs/logs/program10_scientific_audit.xlsx'
PROGRAM11_RUN_INFO = _ems_work_root() / 'data/interim/audit/program11_run_info.json'

PREDICTION_PATH = _ems_work_root() / 'data/outputs/predictions/all_models_test2024.parquet'
REGRESSION_METRICS_PATH = _ems_work_root() / 'data/outputs/metrics/regression_metrics_test2024.xlsx'
GROUPED_METRICS_PATH = _ems_work_root() / 'data/outputs/metrics/horizon_target_station_metrics.xlsx'
BOOTSTRAP_PATH = _ems_work_root() / 'data/outputs/metrics/bootstrap_confidence_intervals.xlsx'
PAIRED_COMPARISON_PATH = _ems_work_root() / 'data/outputs/metrics/paired_model_comparison_test2024.xlsx'

PRED_VS_TRUTH_FIG = _ems_work_root() / 'data/outputs/figures/prediction_vs_truth.png'
ERROR_BY_HORIZON_FIG = _ems_work_root() / 'data/outputs/figures/error_by_horizon.png'
IMPROVEMENT_HEATMAP_FIG = _ems_work_root() / 'data/outputs/figures/model_improvement_heatmap.png'

VALIDATION_PATH = _ems_work_root() / 'data/outputs/logs/program12_validation.xlsx'
RUN_INFO_PATH = _ems_work_root() / 'data/interim/audit/program12_run_info.json'
FROZEN_INPUT_REGISTRY = _ems_work_root() / 'data/interim/audit/program12_frozen_input_registry.json'

PROGRAM_VERSION = "program12_v1.1_2026-08-09"

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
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

MODEL_NAMES = [
    "persistence",
    "seasonal_mean",
    "ridge",
    "plain_lstm_ensemble",
    "async_state_tcn_ensemble",
]
MAIN_MODEL_NAME = "async_state_tcn_ensemble"
DEFAULT_PRIMARY_COMPARATOR = "plain_lstm_ensemble"

HISTORY_STEPS = 12
HISTORY_SPAN_HOURS = 44


# =============================================================================
# 通用工具
# =============================================================================

def ensure_dirs() -> None:
    for p in [PRED_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR, AUDIT_DIR, TEMP_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def parse_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() in {"1", "true", "yes", "y", "是", "pass"}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_if_exists(path: Path) -> str | None:
    return sha256_file(path) if path.exists() and path.is_file() else None


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少{label}：{path}")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def import_module_from_path(name: str, path: Path):
    require_file(path, name)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法导入：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def finite_numpy(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())


# =============================================================================
# Program12 配置：必须在 TEST 解锁前生成并固定
# =============================================================================

@dataclass
class EvalConfig:
    prediction_chunk_days: int
    batch_size: int
    device: str
    bootstrap_reps: int
    bootstrap_seed: int
    ci_level: float
    bootstrap_cluster: str
    plot_samples_per_task: int
    primary_comparator: str
    scope_rule: str


def write_default_config(overwrite: bool = False) -> None:
    if PROGRAM12_CONFIG.exists() and not overwrite:
        print(f"Program12配置已存在：{PROGRAM12_CONFIG}")
        return

    rows = [
        {"key": "prediction_chunk_days", "value": 2,
         "notes": "按2天分块推理，控制96特征主模型在CPU上的内存峰值。"},
        {"key": "batch_size", "value": 512,
         "notes": "只影响计算资源，不改变样本、模型或统计定义。"},
        {"key": "device", "value": "auto",
         "notes": "auto/cpu/cuda；不影响冻结权重。"},
        {"key": "bootstrap_reps", "value": 1000,
         "notes": "正式95%置信区间建议1000次。"},
        {"key": "bootstrap_seed", "value": 2026,
         "notes": "固定bootstrap随机种子，确保可复算。"},
        {"key": "ci_level", "value": 0.95,
         "notes": "双侧百分位置信区间。"},
        {"key": "bootstrap_cluster", "value": "station",
         "notes": "以站点整体为cluster重采样，完整保留站内重叠时间窗口相关性；禁止IID逐行bootstrap。"},
        {"key": "plot_samples_per_task", "value": 2500,
         "notes": "仅用于图形抽样，不影响任何数值指标。"},
        {"key": "primary_comparator", "value": DEFAULT_PRIMARY_COMPARATOR,
         "notes": "主模型最重要的公平对手：PlainLSTM 3-seed ensemble。"},
        {"key": "scope_rule", "value": "train_seen_stations",
         "notes": "主时间泛化实验沿用Program10/11的TRAIN-seen站点；未见站点留到Program17。"},
    ]

    notes = pd.DataFrame([
        {"item": "TEST unlock", "description": "Program12是首次正式独立TEST评价程序；--prepare-config与--preflight均不读取TEST内容。"},
        {"item": "no tuning", "description": "TEST只用于一次性推理与统计评价，严禁重训、refit scaler、选epoch或超参数。"},
        {"item": "paired sample", "description": "每个target×horizon所有模型使用完全相同的有效标签样本。"},
        {"item": "deep ensemble fairness", "description": "PlainLSTM与AsyncStateTCN均按各自冻结3-seed ensemble比较。"},
        {"item": "bootstrap", "description": "主CI采用paired station-cluster bootstrap；站内所有高频重叠窗口作为整体保留。"},
        {"item": "NRMSE", "description": "NRMSE_train_std=RMSE/TRAIN task std；另报TRAIN P99-P01归一化。"},
        {"item": "post-test rule", "description": "无论2024结果好坏，禁止依据TEST返回Program11修改模型。"},
    ])

    with pd.ExcelWriter(PROGRAM12_CONFIG, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="config", index=False)
        notes.to_excel(writer, sheet_name="protocol", index=False)


def read_config() -> EvalConfig:
    require_file(PROGRAM12_CONFIG, "Program12评价配置")
    df = pd.read_excel(PROGRAM12_CONFIG, sheet_name="config", engine="openpyxl")
    raw = {str(r["key"]).strip(): r["value"] for _, r in df.iterrows()}
    cfg = EvalConfig(
        prediction_chunk_days=int(float(raw["prediction_chunk_days"])),
        batch_size=int(float(raw["batch_size"])),
        device=str(raw["device"]).strip().lower(),
        bootstrap_reps=int(float(raw["bootstrap_reps"])),
        bootstrap_seed=int(float(raw["bootstrap_seed"])),
        ci_level=float(raw["ci_level"]),
        bootstrap_cluster=str(raw["bootstrap_cluster"]).strip().lower(),
        plot_samples_per_task=int(float(raw["plot_samples_per_task"])),
        primary_comparator=str(raw["primary_comparator"]).strip(),
        scope_rule=str(raw["scope_rule"]).strip().lower(),
    )
    if cfg.bootstrap_reps < 200:
        raise RuntimeError("正式Program12要求bootstrap_reps >= 200；建议1000。")
    if not (0.8 < cfg.ci_level < 1.0):
        raise RuntimeError("ci_level应位于(0.8,1.0)。")
    if cfg.bootstrap_cluster != "station":
        raise RuntimeError("Program12 v1.1主协议固定bootstrap_cluster=station，禁止TEST后切换统计单位。")
    if cfg.primary_comparator != DEFAULT_PRIMARY_COMPARATOR:
        raise RuntimeError("Program12主比较固定PlainLSTM ensemble，避免TEST后改变主要对手。")
    if cfg.scope_rule != "train_seen_stations":
        raise RuntimeError("Program12主分析固定TRAIN-seen station scope；未见站点留到Program17。")
    return cfg


# =============================================================================
# 上游门禁 / 冻结审计（preflight不读取TEST内容）
# =============================================================================

def read_hard_validation(path: Path, sheet: str | None = None) -> bool:
    require_file(path, "上游硬验证")
    if sheet is None:
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    if "hard_validation_pass" not in df.columns:
        return False
    return parse_bool(df.loc[0, "hard_validation_pass"])


def baseline_seeds_from_config() -> list[int]:
    require_file(BASELINE_CONFIG, "baseline_config_v2.xlsx")
    df = pd.read_excel(BASELINE_CONFIG, sheet_name="config", engine="openpyxl")
    raw = {str(r["key"]).strip(): r["value"] for _, r in df.iterrows()}
    seeds = [int(float(x.strip())) for x in str(raw["lstm_seeds"]).replace(";", ",").split(",") if x.strip()]
    return seeds


def tasks_from_scaler(scaler: dict[str, Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for target in TARGETS:
        for h in HORIZONS:
            key = f"{target}__{h}h"
            if key not in scaler.get("label_scalers", {}):
                raise RuntimeError(f"scaler缺少label task：{key}")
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


def upstream_preflight() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    required = [
        PROGRAM10_PATH,
        PROGRAM11_PATH,
        TRAIN_INDEX,
        TEST_INDEX,
        SCALER_PATH,
        BASELINE_CONFIG,
        FINAL_FEATURE_CONFIG,
        FROZEN_MAIN_CONFIG,
        PROGRAM09_VALIDATION,
        PROGRAM10_VALIDATION,
        PROGRAM11_VALIDATION,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if not TEST_STATE_DIR.exists():
        missing.append(str(TEST_STATE_DIR))
    if missing:
        raise FileNotFoundError("Program12缺少必要输入：\n" + "\n".join(missing))

    p09_pass = read_hard_validation(PROGRAM09_VALIDATION)
    p10_pass = read_hard_validation(PROGRAM10_VALIDATION)
    p11_pass = read_hard_validation(PROGRAM11_VALIDATION, sheet="hard_gate")

    scaler = load_json(SCALER_PATH)
    frozen = load_json(FROZEN_MAIN_CONFIG)
    tasks = tasks_from_scaler(scaler)

    checks: list[dict[str, Any]] = []
    def add(name: str, status: bool, detail: Any = "") -> None:
        checks.append({"check": name, "status": "PASS" if status else "FAIL", "detail": detail})

    add("program09_hard_validation", p09_pass)
    add("program10_hard_validation", p10_pass)
    add("program11_hard_validation", p11_pass)
    add("scaler_fit_split_train", str(scaler.get("fit_split", "")).lower() == "train", scaler.get("fit_split"))
    add("scaler_validation_refit_false", not parse_bool(scaler.get("validation_refit_performed", False)))
    add("scaler_test_refit_false", not parse_bool(scaler.get("test_refit_performed", False)))
    add("frozen_mode_formal", frozen.get("mode") == "formal", frozen.get("mode"))
    add("frozen_test_locked", bool(frozen.get("test_locked", False)))
    add("frozen_test_not_loaded", not bool(frozen.get("test_loaded", True)))
    add("frozen_output_dim_15", int(frozen.get("output_dim", -1)) == 15, frozen.get("output_dim"))
    add("frozen_feature_count_96", len(frozen.get("feature_names", [])) == 96, len(frozen.get("feature_names", [])))
    add("frozen_history_span_44h", int(frozen.get("actual_full_history_span_hours", -1)) == 44)

    expected_tasks = [t["key"] for t in tasks]
    add("frozen_task_order_matches", frozen.get("task_keys") == expected_tasks)

    scaler_hash = sha256_file(SCALER_PATH)
    train_hash = sha256_file(TRAIN_INDEX)
    frozen_hashes = frozen.get("hashes", {})
    add("scaler_hash_matches_frozen", scaler_hash == frozen_hashes.get("scaler_sha256"), scaler_hash)
    add("train_index_hash_matches_frozen", train_hash == frozen_hashes.get("train_index_sha256"), train_hash)

    final_seeds = [int(x) for x in frozen.get("final_seeds", [])]
    add("main_model_at_least_3_seeds", len(final_seeds) >= 3, final_seeds)

    # Program11 run_info在冻结时记录了frozen config哈希；用于检查冻结文件未被事后修改。
    if PROGRAM11_RUN_INFO.exists():
        p11_info = load_json(PROGRAM11_RUN_INFO)
        expected_frozen_hash = p11_info.get("hashes", {}).get("frozen_config_sha256")
        current_frozen_hash = sha256_file(FROZEN_MAIN_CONFIG)
        add("frozen_config_hash_matches_program11_run", expected_frozen_hash == current_frozen_hash,
            current_frozen_hash)
    else:
        add("program11_run_info_present", False, str(PROGRAM11_RUN_INFO))

    # 主模型checkpoint与其seed配置哈希核对。
    for seed in final_seeds:
        ckpt = MAIN_MODEL_DIR / f"best_seed{seed}.pt"
        cfgp = MAIN_MODEL_DIR / f"model_config_seed{seed}.json"
        ok = ckpt.exists() and cfgp.exists()
        detail = ""
        if ok:
            j = load_json(cfgp)
            actual = sha256_file(ckpt)
            expected = j.get("checkpoint_sha256")
            ok = bool(expected) and actual == expected
            detail = actual
        add(f"main_checkpoint_seed{seed}_hash", ok, detail)

    # 基线完整性：不重新训练，只加载Program10冻结产物。
    baseline_seeds = baseline_seeds_from_config()
    add("plain_lstm_at_least_3_seeds", len(baseline_seeds) >= 3, baseline_seeds)
    for seed in baseline_seeds:
        add(f"plain_lstm_seed{seed}_exists", (BASELINE_MODEL_DIR / "plain_lstm" / f"seed_{seed}.pt").exists())
    add("seasonal_mean_config_exists", (BASELINE_MODEL_DIR / "seasonal_mean" / "seasonal_mean_config.json").exists())
    add("persistence_config_exists", (BASELINE_MODEL_DIR / "persistence" / "persistence_config.json").exists())
    for task in tasks:
        add(f"ridge_{task['key']}_exists", (BASELINE_MODEL_DIR / "ridge" / f"{task['key']}.joblib").exists())

    preflight_df = pd.DataFrame(checks)
    if not bool((preflight_df["status"] == "PASS").all()):
        failed = preflight_df.loc[preflight_df["status"] != "PASS"]
        raise RuntimeError("Program12 preflight未通过：\n" + failed.to_string(index=False))

    meta = {
        "frozen": frozen,
        "scaler": scaler,
        "main_seeds": final_seeds,
        "baseline_seeds": baseline_seeds,
        "expected_scope_stations": int(frozen.get("budget_info", {}).get("scope_stations", -1)),
    }
    return meta, preflight_df, scaler, tasks


# =============================================================================
# 冻结输入注册表：首次TEST推理前写入，后续只能完全一致重跑
# =============================================================================

def build_input_registry(cfg: EvalConfig, meta: dict[str, Any], include_test_hash: bool) -> dict[str, Any]:
    baseline_seeds = meta["baseline_seeds"]
    main_seeds = meta["main_seeds"]

    hashes: dict[str, Any] = {
        "program10_source": sha256_if_exists(PROGRAM10_PATH),
        "program11_source": sha256_if_exists(PROGRAM11_PATH),
        "program12_config": sha256_if_exists(PROGRAM12_CONFIG),
        "train_index": sha256_if_exists(TRAIN_INDEX),
        "scaler": sha256_if_exists(SCALER_PATH),
        "baseline_config": sha256_if_exists(BASELINE_CONFIG),
        "final_feature_config": sha256_if_exists(FINAL_FEATURE_CONFIG),
        "frozen_main_config": sha256_if_exists(FROZEN_MAIN_CONFIG),
        "program09_validation": sha256_if_exists(PROGRAM09_VALIDATION),
        "program10_validation": sha256_if_exists(PROGRAM10_VALIDATION),
        "program11_validation": sha256_if_exists(PROGRAM11_VALIDATION),
        "seasonal_mean_config": sha256_if_exists(BASELINE_MODEL_DIR / "seasonal_mean" / "seasonal_mean_config.json"),
        "persistence_config": sha256_if_exists(BASELINE_MODEL_DIR / "persistence" / "persistence_config.json"),
    }
    for seed in baseline_seeds:
        hashes[f"plain_lstm_seed_{seed}"] = sha256_if_exists(BASELINE_MODEL_DIR / "plain_lstm" / f"seed_{seed}.pt")
    for seed in main_seeds:
        hashes[f"main_seed_{seed}"] = sha256_if_exists(MAIN_MODEL_DIR / f"best_seed{seed}.pt")
    for target in TARGETS:
        for h in HORIZONS:
            key = f"{target}__{h}h"
            hashes[f"ridge_{key}"] = sha256_if_exists(BASELINE_MODEL_DIR / "ridge" / f"{key}.joblib")

    if include_test_hash:
        # 仅在正式Program12开始时计算；--preflight不会读取TEST内容。
        hashes["test_index"] = sha256_if_exists(TEST_INDEX)
        # 对state shards使用路径+文件大小+mtime清单摘要，避免再次完整读取数十GB。
        shard_records = []
        for p in sorted(TEST_STATE_DIR.rglob("*.parquet")):
            st = p.stat()
            shard_records.append(f"{p.relative_to(TEST_STATE_DIR)}|{st.st_size}|{st.st_mtime_ns}")
        manifest_text = "\n".join(shard_records)
        hashes["test_state_manifest_metadata_sha256"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        hashes["test_state_shard_count"] = len(shard_records)

    return {
        "program": "12_evaluate_forecast_model.py",
        "version": PROGRAM_VERSION,
        "registered_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": asdict(cfg),
        "model_names": MODEL_NAMES,
        "main_seeds": main_seeds,
        "baseline_seeds": baseline_seeds,
        "hashes": hashes,
    }


def freeze_or_verify_registry(cfg: EvalConfig, meta: dict[str, Any]) -> dict[str, Any]:
    current = build_input_registry(cfg, meta, include_test_hash=True)
    if not FROZEN_INPUT_REGISTRY.exists():
        FROZEN_INPUT_REGISTRY.write_text(
            json.dumps(current, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"      已在首次TEST读取前冻结Program12输入注册表：{FROZEN_INPUT_REGISTRY}")
        return current

    previous = load_json(FROZEN_INPUT_REGISTRY)
    if previous.get("protocol") != current.get("protocol") or previous.get("hashes") != current.get("hashes"):
        raise RuntimeError(
            "检测到Program12首次TEST注册后，模型/配置/数据输入发生变化。\n"
            "为保护独立TEST效力，禁止以--overwrite绕过。请保留原冻结输入并查明差异。"
        )
    return previous


# =============================================================================
# DuckDB / 2024 TEST scope
# =============================================================================

def open_duckdb(threads: int, memory_limit: str):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("Program12需要duckdb。") from exc

    db_path = TEMP_DIR / "program12_work.duckdb"
    duck_tmp = TEMP_DIR / "duckdb_tmp"
    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(duck_tmp)
    duck_tmp.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(duck_tmp)}'")
    con.execute("SET preserve_insertion_order=false")
    return con, db_path, duck_tmp


def create_test_views(con: Any) -> dict[str, Any]:
    state_glob = qpath(TEST_STATE_DIR / "**" / "*.parquet")
    con.execute(f"CREATE OR REPLACE VIEW train_index AS SELECT * FROM read_parquet('{qpath(TRAIN_INDEX)}')")
    con.execute(f"CREATE OR REPLACE VIEW test_index AS SELECT * FROM read_parquet('{qpath(TEST_INDEX)}')")
    con.execute(
        f"CREATE OR REPLACE VIEW test_states AS SELECT * FROM read_parquet('{state_glob}', hive_partitioning=true)"
    )

    con.execute("CREATE OR REPLACE TABLE scope_stations AS SELECT DISTINCT station_id FROM train_index")
    con.execute(
        """
        CREATE OR REPLACE TABLE test_eval AS
        SELECT i.sample_id
        FROM test_index i
        INNER JOIN scope_stations s USING(station_id)
        """
    )

    row = con.execute(
        """
        SELECT
            (SELECT count(*) FROM scope_stations) AS scope_definition_stations,
            count(*) AS test_eval_rows,
            count(DISTINCT i.station_id) AS test_eval_stations,
            min(i.decision_time) AS min_decision_time,
            max(i.decision_time) AS max_decision_time,
            sum(CASE WHEN extract(year from i.decision_time) <> 2024 THEN 1 ELSE 0 END) AS non2024_rows,
            sum(CASE WHEN i.target_time_4h <> i.decision_time + INTERVAL '4 hours' THEN 1 ELSE 0 END) AS target_4h_offset_errors,
            sum(CASE WHEN i.target_time_12h <> i.decision_time + INTERVAL '12 hours' THEN 1 ELSE 0 END) AS target_12h_offset_errors,
            sum(CASE WHEN i.target_time_24h <> i.decision_time + INTERVAL '24 hours' THEN 1 ELSE 0 END) AS target_24h_offset_errors
        FROM test_index i
        INNER JOIN test_eval e USING(sample_id)
        """
    ).df().iloc[0].to_dict()
    return row


def selected_time_bounds(con: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    r = con.execute(
        """
        SELECT min(i.decision_time) tmin, max(i.decision_time) tmax
        FROM test_index i INNER JOIN test_eval e USING(sample_id)
        """
    ).df().iloc[0]
    return pd.Timestamp(r["tmin"]), pd.Timestamp(r["tmax"])


def iter_time_chunks(tmin: pd.Timestamp, tmax: pd.Timestamp, chunk_days: int):
    cur = pd.Timestamp(tmin).floor("D")
    stop = pd.Timestamp(tmax) + pd.Timedelta(hours=4)
    step = pd.Timedelta(days=max(1, int(chunk_days)))
    while cur < stop:
        nxt = min(cur + step, stop)
        yield cur, nxt
        cur = nxt


# =============================================================================
# 模型加载
# =============================================================================

def choose_device(choice: str) -> str:
    import torch
    c = choice.lower()
    if c == "cpu":
        return "cpu"
    if c == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求CUDA，但当前不可用。")
        return "cuda"
    if c == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise RuntimeError(f"未知device：{choice}")


def load_plain_lstm_checkpoint(path: Path, device: str):
    import torch
    from torch import nn

    ckpt = torch.load(path, map_location=device, weights_only=False)
    input_features = ckpt.get("input_features")
    if not isinstance(input_features, list) or not input_features:
        raise RuntimeError(f"PlainLSTM checkpoint缺少input_features：{path}")
    n_tasks = len(ckpt.get("targets", TARGETS)) * len(ckpt.get("horizons", HORIZONS))
    if n_tasks != 15:
        raise RuntimeError(f"PlainLSTM输出任务数不是15：{n_tasks}")

    class PlainLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            layers = int(ckpt["num_layers"])
            self.lstm = nn.LSTM(
                input_size=len(input_features),
                hidden_size=int(ckpt["hidden_size"]),
                num_layers=layers,
                dropout=(float(ckpt.get("dropout", 0.0)) if layers > 1 else 0.0),
                batch_first=True,
            )
            self.head = nn.Linear(int(ckpt["hidden_size"]), n_tasks)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    model = PlainLSTM().to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt, input_features


def load_all_models(con: Any, cfg: EvalConfig, meta: dict[str, Any], scaler: dict[str, Any], tasks: list[dict[str, Any]]):
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Program12需要joblib/scikit-learn加载Ridge。") from exc

    p10 = import_module_from_path("program10_for_program12", PROGRAM10_PATH)
    p11 = import_module_from_path("program11_for_program12", PROGRAM11_PATH)

    # Program10 discover_feature_spec只依赖schema；创建空别名保证完全沿用训练时特征顺序。
    con.execute("CREATE OR REPLACE VIEW train_states AS SELECT * FROM test_states LIMIT 0")
    baseline_spec = p10.discover_feature_spec(con)

    seasonal_path = BASELINE_MODEL_DIR / "seasonal_mean" / "seasonal_mean_config.json"
    seasonal = load_json(seasonal_path)

    ridge_models = {
        t["key"]: joblib.load(BASELINE_MODEL_DIR / "ridge" / f"{t['key']}.joblib")
        for t in tasks
    }

    device = choose_device(cfg.device)

    plain_models = []
    plain_input_features: list[str] | None = None
    for seed in meta["baseline_seeds"]:
        model, ckpt, input_features = load_plain_lstm_checkpoint(
            BASELINE_MODEL_DIR / "plain_lstm" / f"seed_{seed}.pt", device
        )
        if plain_input_features is None:
            plain_input_features = list(input_features)
        elif list(input_features) != plain_input_features:
            raise RuntimeError("PlainLSTM不同seed的input_features不一致。")
        plain_models.append({"seed": int(seed), "model": model, "ckpt": ckpt})

    frozen = meta["frozen"]
    main_feature_names = list(frozen["feature_names"])
    feature_df = pd.DataFrame({
        "feature_name": main_feature_names,
        "feature_role": [p11.infer_role(x) for x in main_feature_names],
    })
    main_spec = p11.build_feature_spec(feature_df)

    main_models = []
    for seed in meta["main_seeds"]:
        model, ckpt = p11.load_checkpoint_model(
            MAIN_MODEL_DIR / f"best_seed{seed}.pt", main_spec, tasks, device
        )
        if dict(ckpt.get("candidate", {})) != dict(frozen.get("selected_candidate", {})):
            raise RuntimeError(f"主模型seed={seed} candidate与frozen_model_config不一致。")
        main_models.append({"seed": int(seed), "model": model, "ckpt": ckpt})

    assert plain_input_features is not None
    missing_plain = [f for f in plain_input_features if f not in main_feature_names]
    if missing_plain:
        raise RuntimeError("PlainLSTM特征不是Program11主特征的子集：" + ", ".join(missing_plain))
    plain_indices = [main_feature_names.index(f) for f in plain_input_features]

    return {
        "p10": p10,
        "p11": p11,
        "baseline_spec": baseline_spec,
        "seasonal": seasonal,
        "ridge_models": ridge_models,
        "plain_models": plain_models,
        "plain_input_features": plain_input_features,
        "plain_indices": plain_indices,
        "main_spec": main_spec,
        "main_feature_names": main_feature_names,
        "main_models": main_models,
        "device": device,
    }


# =============================================================================
# TEST特征构造 / 推理
# =============================================================================

def sequence_aliases(feature_count: int) -> list[str]:
    return [f"x__t{ti:02d}__f{fi:03d}" for ti in range(HISTORY_STEPS) for fi in range(feature_count)]


def main_sequence_query(
    feature_names: list[str],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
) -> str:
    state_start = chunk_start - pd.Timedelta(hours=HISTORY_SPAN_HOURS)
    lag_exprs: list[str] = []
    aliases: list[str] = []
    for ti in range(HISTORY_STEPS):
        lag_n = HISTORY_STEPS - 1 - ti
        for fi, f in enumerate(feature_names):
            alias = f"x__t{ti:02d}__f{fi:03d}"
            aliases.append(alias)
            lag_exprs.append(f'lag("{f}", {lag_n}) OVER w AS "{alias}"')

    return f"""
        WITH base AS (
            SELECT * FROM test_states
            WHERE decision_time >= TIMESTAMP '{state_start.strftime('%Y-%m-%d %H:%M:%S')}'
              AND decision_time <  TIMESTAMP '{chunk_end.strftime('%Y-%m-%d %H:%M:%S')}'
        ),
        lagged AS (
            SELECT
                station_id,
                decision_time,
                lag(decision_time, 11) OVER w AS lag11_time,
                {', '.join(lag_exprs)}
            FROM base
            WINDOW w AS (PARTITION BY station_id ORDER BY decision_time)
        )
        SELECT
            i.sample_id,
            i.station_id,
            i.decision_time,
            l.lag11_time,
            {', '.join(f'l."{a}"' for a in aliases)}
        FROM test_index i
        INNER JOIN test_eval e USING(sample_id)
        INNER JOIN lagged l
          ON i.station_id=l.station_id
         AND i.decision_time=l.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime('%Y-%m-%d %H:%M:%S')}'
          AND i.decision_time <  TIMESTAMP '{chunk_end.strftime('%Y-%m-%d %H:%M:%S')}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
    """


def test_tabular_chunk_query(
    con: Any,
    p10: Any,
    baseline_spec: Any,
    tasks: list[dict[str, Any]],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
) -> pd.DataFrame:
    state_start = chunk_start - pd.Timedelta(hours=HISTORY_SPAN_HOURS)
    rolling_sql = p10.ridge_window_select(
        baseline_spec, "test_states", state_start, chunk_end
    )

    label_exprs = []
    for t in tasks:
        label_exprs.extend([f'i."{t["label_col"]}"', f'i."{t["mask_col"]}"'])

    target_times = [f'i."target_time_{h}h"' for h in HORIZONS]
    ridge_cols = [f'r."{c}"' for c in baseline_spec.ridge_feature_names]

    fresh_count_expr = " + ".join(
        [f'(1 - CAST(sm."{ind}__model_missing_mask_24h" AS INTEGER))' for ind in INDICATORS]
    )
    stale_count_expr = " + ".join(
        [f'CAST(sm."{ind}__stale_mask_24h" AS INTEGER)' for ind in INDICATORS]
    )

    q = f"""
        WITH r AS (
            {rolling_sql}
        )
        SELECT
            i.sample_id,
            i.station_id,
            i.decision_time,
            sm.province,
            sm.basin,
            sm.section_name,
            ({fresh_count_expr}) AS fresh_indicator_count,
            ({stale_count_expr}) AS stale_indicator_count,
            {', '.join(target_times)},
            {', '.join(label_exprs)},
            {', '.join(ridge_cols)}
        FROM test_index i
        INNER JOIN test_eval e USING(sample_id)
        INNER JOIN r
          ON i.station_id=r.station_id
         AND i.decision_time=r.decision_time
        INNER JOIN test_states sm
          ON i.station_id=sm.station_id
         AND i.decision_time=sm.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime('%Y-%m-%d %H:%M:%S')}'
          AND i.decision_time <  TIMESTAMP '{chunk_end.strftime('%Y-%m-%d %H:%M:%S')}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
    """
    return con.execute(q).df()


def predict_model_list(models: list[dict[str, Any]], X: np.ndarray, batch_size: int, device: str) -> list[np.ndarray]:
    import torch
    out = [np.empty((len(X), 15), dtype=np.float32) for _ in models]
    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))
        xb = torch.from_numpy(np.asarray(X[start:stop], dtype=np.float32)).to(device)
        with torch.no_grad():
            for mi, item in enumerate(models):
                y = item["model"](xb).detach().cpu().numpy().astype(np.float32, copy=False)
                out[mi][start:stop] = y
    return out


def init_seed_accumulators(model_items: list[dict[str, Any]]) -> dict[int, dict[str, np.ndarray]]:
    return {
        int(item["seed"]): {
            "n": np.zeros(15, dtype=np.int64),
            "sae": np.zeros(15, dtype=np.float64),
            "sse": np.zeros(15, dtype=np.float64),
        }
        for item in model_items
    }


def update_seed_accumulators(
    acc: dict[int, dict[str, np.ndarray]],
    model_items: list[dict[str, Any]],
    seed_scaled: list[np.ndarray],
    tab_df: pd.DataFrame,
    tasks: list[dict[str, Any]],
) -> None:
    for si, item in enumerate(model_items):
        seed = int(item["seed"])
        for ti, task in enumerate(tasks):
            y = tab_df[task["label_col"]].to_numpy(dtype=np.float64)
            m = tab_df[task["mask_col"]].fillna(0).to_numpy(dtype=np.uint8) == 1
            pred = seed_scaled[si][:, ti].astype(np.float64) * task["std"] + task["mean"]
            valid = m & np.isfinite(y) & np.isfinite(pred)
            if valid.any():
                e = pred[valid] - y[valid]
                acc[seed]["n"][ti] += int(valid.sum())
                acc[seed]["sae"][ti] += np.abs(e).sum(dtype=np.float64)
                acc[seed]["sse"][ti] += np.square(e).sum(dtype=np.float64)


def run_test_inference(
    con: Any,
    cfg: EvalConfig,
    meta: dict[str, Any],
    scaler: dict[str, Any],
    tasks: list[dict[str, Any]],
    model_bundle: dict[str, Any],
    overwrite: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    print("[3/9] 在冻结输入上生成2024 TEST逐样本预测（无训练/无调参）……")

    if PREDICTION_PATH.exists() and not overwrite:
        raise FileExistsError(
            f"Program12预测已存在：{PREDICTION_PATH}\n"
            "如仅需完全相同输入的复算，可添加 --overwrite；冻结注册表必须完全一致。"
        )

    shard_dir = TEMP_DIR / "prediction_shards"
    if overwrite:
        safe_remove(PREDICTION_PATH)
        safe_remove(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    p10 = model_bundle["p10"]
    baseline_spec = model_bundle["baseline_spec"]
    seasonal = model_bundle["seasonal"]
    ridge_models = model_bundle["ridge_models"]
    plain_models = model_bundle["plain_models"]
    main_models = model_bundle["main_models"]
    main_feature_names = model_bundle["main_feature_names"]
    plain_indices = model_bundle["plain_indices"]
    device = model_bundle["device"]

    aliases = sequence_aliases(len(main_feature_names))
    tmin, tmax = selected_time_bounds(con)

    plain_seed_acc = init_seed_accumulators(plain_models)
    main_seed_acc = init_seed_accumulators(main_models)

    total_rows = 0
    gap_errors = 0
    missing_prediction_errors = 0
    chunk_id = 0

    for chunk_start, chunk_end in iter_time_chunks(tmin, tmax, cfg.prediction_chunk_days):
        tab = test_tabular_chunk_query(
            con, p10, baseline_spec, tasks, chunk_start, chunk_end
        )
        if tab.empty:
            continue

        seq = con.execute(main_sequence_query(main_feature_names, chunk_start, chunk_end)).df()
        if len(tab) != len(seq):
            raise RuntimeError(f"TEST chunk行数不一致：tab={len(tab)}, seq={len(seq)}")

        keys = ["sample_id", "station_id", "decision_time"]
        if not tab[keys].astype(str).equals(seq[keys].astype(str)):
            raise RuntimeError("TEST tabular与sequence样本顺序不一致。")

        gaps = pd.to_datetime(seq["decision_time"]) - pd.to_datetime(seq["lag11_time"])
        gap_errors += int((gaps != pd.Timedelta(hours=44)).sum())

        X_main = (
            seq[aliases]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(len(seq), HISTORY_STEPS, len(main_feature_names))
        )
        X_plain = X_main[:, :, plain_indices]

        plain_seed_scaled = predict_model_list(plain_models, X_plain, cfg.batch_size, device)
        main_seed_scaled = predict_model_list(main_models, X_main, cfg.batch_size, device)

        if any(not finite_numpy(a) for a in plain_seed_scaled + main_seed_scaled):
            raise RuntimeError("深度模型TEST预测出现NaN/Inf。")

        update_seed_accumulators(plain_seed_acc, plain_models, plain_seed_scaled, tab, tasks)
        update_seed_accumulators(main_seed_acc, main_models, main_seed_scaled, tab, tasks)

        plain_ens_scaled = np.mean(np.stack(plain_seed_scaled, axis=0), axis=0)
        main_ens_scaled = np.mean(np.stack(main_seed_scaled, axis=0), axis=0)

        out = tab[[
            "sample_id", "station_id", "decision_time", "province", "basin", "section_name",
            "fresh_indicator_count", "stale_indicator_count",
            "target_time_4h", "target_time_12h", "target_time_24h",
        ]].copy()

        for h in HORIZONS:
            tt = pd.to_datetime(tab[f"target_time_{h}h"])
            out[f"target_month_{h}h"] = tt.dt.month.astype(np.int16)
            out[f"target_season_{h}h"] = tt.dt.month.map(season_from_month)

        X_ridge = tab[baseline_spec.ridge_feature_names].fillna(0.0).to_numpy(dtype=np.float32)

        for ti, task in enumerate(tasks):
            y = tab[task["label_col"]].to_numpy(dtype=np.float64)
            m = tab[task["mask_col"]].fillna(0).to_numpy(dtype=np.uint8)
            out[task["label_col"]] = y
            out[task["mask_col"]] = m

            target = task["target"]
            key = task["key"]

            input_scaler_key = f"{target}__model_value_24h"
            if input_scaler_key not in scaler["feature_scalers"]:
                raise RuntimeError(f"缺少输入scaler：{input_scaler_key}")

            persistence_task = dict(task)
            persistence_task["mean"] = float(seasonal[key]["fallback_train_label_mean"])
            persistence = p10.physical_persistence_from_row(
                tab[f"{target}__current"].to_numpy(dtype=np.float64),
                tab[f"{target}__current_missing"].to_numpy(dtype=np.uint8),
                scaler["feature_scalers"][input_scaler_key],
                persistence_task,
            )
            seasonal_pred = p10.seasonal_predict(tab[task["target_time_col"]], seasonal[key])
            ridge_scaled = ridge_models[key].predict(X_ridge)
            ridge_pred = ridge_scaled.astype(np.float64) * task["std"] + task["mean"]
            plain_pred = plain_ens_scaled[:, ti].astype(np.float64) * task["std"] + task["mean"]
            main_pred = main_ens_scaled[:, ti].astype(np.float64) * task["std"] + task["mean"]

            pred_map = {
                "persistence": persistence,
                "seasonal_mean": seasonal_pred,
                "ridge": ridge_pred,
                "plain_lstm_ensemble": plain_pred,
                "async_state_tcn_ensemble": main_pred,
            }
            for model_name, pred in pred_map.items():
                if not np.isfinite(pred).all():
                    missing_prediction_errors += int((~np.isfinite(pred)).sum())
                out[f"pred__{model_name}__{key}"] = pred.astype(np.float32)

        shard_path = shard_dir / f"test2024_chunk_{chunk_id:04d}.parquet"
        con.register("program12_chunk_df", out)
        con.execute(
            f"COPY program12_chunk_df TO '{qpath(shard_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.unregister("program12_chunk_df")

        total_rows += len(out)
        chunk_id += 1
        print(
            f"      chunk={chunk_id:03d}  {chunk_start} -> {chunk_end}  "
            f"rows={len(out):,}  cumulative={total_rows:,}"
        )

    if chunk_id == 0:
        raise RuntimeError("没有生成任何TEST prediction shard。")

    shard_glob = qpath(shard_dir / "*.parquet")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{shard_glob}', union_by_name=true)) "
        f"TO '{qpath(PREDICTION_PATH)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    seed_rows = []
    for family, acc in [
        ("plain_lstm", plain_seed_acc),
        ("async_state_tcn", main_seed_acc),
    ]:
        for seed, a in acc.items():
            for ti, task in enumerate(tasks):
                n = int(a["n"][ti])
                seed_rows.append({
                    "model_family": family,
                    "seed": seed,
                    "target": task["target"],
                    "horizon_hours": task["horizon"],
                    "task": task["key"],
                    "n": n,
                    "mae": (float(a["sae"][ti] / n) if n else math.nan),
                    "rmse": (float(math.sqrt(a["sse"][ti] / n)) if n else math.nan),
                    "nrmse_train_std": (float(math.sqrt(a["sse"][ti] / n) / task["std"]) if n else math.nan),
                })

    info = {
        "prediction_rows": total_rows,
        "prediction_chunks": chunk_id,
        "sequence_gap_errors": gap_errors,
        "missing_prediction_errors": missing_prediction_errors,
        "device": device,
    }
    return info, pd.DataFrame(seed_rows)


# =============================================================================
# 统一paired sample上的回归指标
# =============================================================================

def prediction_column(model_name: str, task_key: str) -> str:
    return f"pred__{model_name}__{task_key}"


def finite_sql(col: str) -> str:
    return f'("{col}" IS NOT NULL AND "{col}" = "{col}" AND abs("{col}") < 1e300)'


def common_filter_sql(task: dict[str, Any]) -> str:
    label = task["label_col"]
    mask = task["mask_col"]
    parts = [f'"{mask}"=1', finite_sql(label)]
    for m in MODEL_NAMES:
        parts.append(finite_sql(prediction_column(m, task["key"])))
    return " AND ".join(parts)


def sufficient_query(
    con: Any,
    task: dict[str, Any],
    group_expr: str | None,
    group_name: str,
) -> pd.DataFrame:
    y = task["label_col"]
    common = common_filter_sql(task)
    truth = f'"{task["mask_col"]}"=1 AND {finite_sql(y)}'

    model_exprs = []
    for m in MODEL_NAMES:
        p = prediction_column(m, task["key"])
        model_exprs.extend([
            f'SUM(CASE WHEN {common} THEN abs("{p}" - "{y}") ELSE 0 END)::DOUBLE AS "sae__{m}"',
            f'SUM(CASE WHEN {common} THEN power("{p}" - "{y}", 2) ELSE 0 END)::DOUBLE AS "sse__{m}"',
        ])

    if group_expr is None:
        select_group = f"'{group_name}' AS group_value,"
        group_clause = ""
    else:
        select_group = f"{group_expr} AS group_value,"
        group_clause = " GROUP BY 1"

    sql = f"""
        SELECT
            {select_group}
            SUM(CASE WHEN {truth} THEN 1 ELSE 0 END)::BIGINT AS truth_valid_n,
            SUM(CASE WHEN {common} THEN 1 ELSE 0 END)::BIGINT AS common_n,
            SUM(CASE WHEN {common} THEN "{y}" ELSE 0 END)::DOUBLE AS sum_y,
            SUM(CASE WHEN {common} THEN power("{y}", 2) ELSE 0 END)::DOUBLE AS sum_y2,
            {', '.join(model_exprs)}
        FROM read_parquet('{qpath(PREDICTION_PATH)}')
        {group_clause}
    """
    return con.execute(sql).df()


def metrics_from_sufficient(
    suff: pd.DataFrame,
    task: dict[str, Any],
    group_type: str,
) -> pd.DataFrame:
    rows = []
    for r in suff.itertuples(index=False):
        n = int(r.common_n or 0)
        truth_n = int(r.truth_valid_n or 0)
        sum_y = float(r.sum_y or 0.0)
        sum_y2 = float(r.sum_y2 or 0.0)
        sst = sum_y2 - (sum_y * sum_y / n) if n > 0 else math.nan
        for m in MODEL_NAMES:
            sae = float(getattr(r, f"sae__{m}") or 0.0)
            sse = float(getattr(r, f"sse__{m}") or 0.0)
            mae = sae / n if n else math.nan
            mse = sse / n if n else math.nan
            rmse = math.sqrt(mse) if n and mse >= 0 else math.nan
            r2 = (1.0 - sse / sst) if n and sst > 1e-15 else math.nan
            rows.append({
                "group_type": group_type,
                "group_value": r.group_value,
                "model": m,
                "target": task["target"],
                "horizon_hours": task["horizon"],
                "task": task["key"],
                "truth_valid_n": truth_n,
                "n": n,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "nrmse_train_std": (rmse / task["std"] if n else math.nan),
                "nrmse_train_p99_p01": (
                    rmse / (task["p99"] - task["p01"])
                    if n and (task["p99"] - task["p01"]) > 1e-15 else math.nan
                ),
                "scaled_mse": (mse / (task["std"] ** 2) if n else math.nan),
            })
    return pd.DataFrame(rows)


def compute_regression_and_grouped_metrics(
    con: Any,
    tasks: list[dict[str, Any]],
    seed_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    print("[4/9] 计算物理单位回归指标、paired counts与分组结果……")

    overall_frames = []
    station_frames = []
    basin_frames = []
    month_frames = []
    season_frames = []
    fresh_frames = []
    station_suff_by_task: dict[str, pd.DataFrame] = {}
    paired_count_rows = []

    for idx, task in enumerate(tasks, start=1):
        print(f"      metrics [{idx:02d}/15] {task['key']}")

        ov_suff = sufficient_query(con, task, None, "ALL")
        overall_frames.append(metrics_from_sufficient(ov_suff, task, "overall"))
        paired_count_rows.append({
            "target": task["target"],
            "horizon_hours": task["horizon"],
            "task": task["key"],
            "truth_valid_n": int(ov_suff.loc[0, "truth_valid_n"]),
            "common_paired_n": int(ov_suff.loc[0, "common_n"]),
            "all_models_complete_on_truth": int(ov_suff.loc[0, "truth_valid_n"]) == int(ov_suff.loc[0, "common_n"]),
        })

        st_suff = sufficient_query(con, task, "station_id", "station")
        station_suff_by_task[task["key"]] = st_suff.copy()
        station_frames.append(metrics_from_sufficient(st_suff, task, "station"))

        ba_suff = sufficient_query(con, task, "coalesce(CAST(basin AS VARCHAR), '<NA>')", "basin")
        basin_frames.append(metrics_from_sufficient(ba_suff, task, "basin"))

        month_col = f"target_month_{task['horizon']}h"
        mo_suff = sufficient_query(con, task, f'CAST("{month_col}" AS VARCHAR)', "month")
        month_frames.append(metrics_from_sufficient(mo_suff, task, "month"))

        season_col = f"target_season_{task['horizon']}h"
        se_suff = sufficient_query(con, task, f'CAST("{season_col}" AS VARCHAR)', "season")
        season_frames.append(metrics_from_sufficient(se_suff, task, "season"))

        fr_suff = sufficient_query(con, task, "CAST(fresh_indicator_count AS VARCHAR)", "fresh_indicator_count")
        fresh_frames.append(metrics_from_sufficient(fr_suff, task, "fresh_indicator_count"))

    overall = pd.concat(overall_frames, ignore_index=True)
    grouped = {
        "by_station": pd.concat(station_frames, ignore_index=True),
        "by_basin": pd.concat(basin_frames, ignore_index=True),
        "by_month": pd.concat(month_frames, ignore_index=True),
        "by_season": pd.concat(season_frames, ignore_index=True),
        "by_fresh_count": pd.concat(fresh_frames, ignore_index=True),
    }
    paired_counts = pd.DataFrame(paired_count_rows)

    # 跨任务不能直接混合物理单位RMSE，因此总体只汇总无量纲/任务宏平均指标。
    macro = (
        overall.groupby("model", as_index=False)
        .agg(
            mean_nrmse_train_std=("nrmse_train_std", "mean"),
            median_nrmse_train_std=("nrmse_train_std", "median"),
            mean_r2=("r2", "mean"),
            mean_scaled_mse=("scaled_mse", "mean"),
            tasks=("task", "nunique"),
        )
        .sort_values("mean_nrmse_train_std")
        .reset_index(drop=True)
    )

    by_horizon_norm = (
        overall.groupby(["model", "horizon_hours"], as_index=False)
        .agg(
            mean_nrmse_train_std=("nrmse_train_std", "mean"),
            mean_r2=("r2", "mean"),
            mean_scaled_mse=("scaled_mse", "mean"),
            targets=("target", "nunique"),
        )
    )

    with pd.ExcelWriter(REGRESSION_METRICS_PATH, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="task_metrics", index=False)
        macro.to_excel(writer, sheet_name="macro_by_model", index=False)
        by_horizon_norm.to_excel(writer, sheet_name="normalized_by_horizon", index=False)
        seed_metrics.to_excel(writer, sheet_name="deep_seed_task_metrics", index=False)
        paired_counts.to_excel(writer, sheet_name="paired_counts", index=False)
        pd.DataFrame([
            {"metric": "MAE", "definition": "mean absolute error in original physical unit"},
            {"metric": "RMSE", "definition": "root mean squared error in original physical unit"},
            {"metric": "R2", "definition": "1-SSE/SST on 2024 independent TEST common paired samples"},
            {"metric": "NRMSE_train_std", "definition": "RMSE / corresponding 2022 TRAIN task label std"},
            {"metric": "NRMSE_train_p99_p01", "definition": "RMSE / (TRAIN P99-P01)"},
            {"metric": "scaled_mse", "definition": "physical MSE / TRAIN task std^2"},
            {"metric": "macro metrics", "definition": "mean across 15 task-level dimensionless metrics; physical RMSE is never pooled across different water-quality units"},
        ]).to_excel(writer, sheet_name="metric_definitions", index=False)

    with pd.ExcelWriter(GROUPED_METRICS_PATH, engine="openpyxl") as writer:
        for sheet, df in grouped.items():
            df.to_excel(writer, sheet_name=sheet[:31], index=False)

    return overall, grouped, station_suff_by_task, paired_counts


# =============================================================================
# Paired station-cluster bootstrap
# =============================================================================

def safe_quantile(x: np.ndarray, q: float) -> float:
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else math.nan


def bootstrap_ci(
    tasks: list[dict[str, Any]],
    station_suff_by_task: dict[str, pd.DataFrame],
    cfg: EvalConfig,
    overall_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[5/9] 执行paired station-cluster bootstrap置信区间……")
    alpha = 1.0 - cfg.ci_level
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    metric_ci_rows = []
    pair_ci_rows = []

    point_lookup = overall_metrics.set_index(["task", "model"]).to_dict("index")

    for ti, task in enumerate(tasks):
        df = station_suff_by_task[task["key"]].copy()
        df = df.loc[df["common_n"] > 0].reset_index(drop=True)
        s = len(df)
        if s < 20:
            raise RuntimeError(f"{task['key']}可用站点cluster不足20：{s}")

        n = df["common_n"].to_numpy(dtype=np.float64)
        sy = df["sum_y"].to_numpy(dtype=np.float64)
        sy2 = df["sum_y2"].to_numpy(dtype=np.float64)

        rng = np.random.default_rng(cfg.bootstrap_seed + ti)
        # 1000 x ~1900 约15MB，且同一索引矩阵用于所有模型，确保paired bootstrap。
        idx = rng.integers(0, s, size=(cfg.bootstrap_reps, s), endpoint=False)
        bn = n[idx].sum(axis=1)
        bsy = sy[idx].sum(axis=1)
        bsy2 = sy2[idx].sum(axis=1)
        bsst = bsy2 - (bsy * bsy / np.maximum(bn, 1.0))

        boot_metrics: dict[str, dict[str, np.ndarray]] = {}
        for model in MODEL_NAMES:
            sae = df[f"sae__{model}"].to_numpy(dtype=np.float64)
            sse = df[f"sse__{model}"].to_numpy(dtype=np.float64)
            bsae = sae[idx].sum(axis=1)
            bsse = sse[idx].sum(axis=1)
            bmae = bsae / np.maximum(bn, 1.0)
            brmse = np.sqrt(bsse / np.maximum(bn, 1.0))
            br2 = np.where(bsst > 1e-15, 1.0 - bsse / bsst, np.nan)
            bnrmse = brmse / task["std"]
            boot_metrics[model] = {"mae": bmae, "rmse": brmse, "r2": br2, "nrmse_train_std": bnrmse}

            point = point_lookup[(task["key"], model)]
            metric_ci_rows.append({
                "model": model,
                "target": task["target"],
                "horizon_hours": task["horizon"],
                "task": task["key"],
                "cluster_unit": "station",
                "clusters": s,
                "bootstrap_reps": cfg.bootstrap_reps,
                "ci_level": cfg.ci_level,
                "mae_point": point["mae"],
                "mae_ci_low": safe_quantile(bmae, lo_q),
                "mae_ci_high": safe_quantile(bmae, hi_q),
                "rmse_point": point["rmse"],
                "rmse_ci_low": safe_quantile(brmse, lo_q),
                "rmse_ci_high": safe_quantile(brmse, hi_q),
                "r2_point": point["r2"],
                "r2_ci_low": safe_quantile(br2, lo_q),
                "r2_ci_high": safe_quantile(br2, hi_q),
                "nrmse_train_std_point": point["nrmse_train_std"],
                "nrmse_ci_low": safe_quantile(bnrmse, lo_q),
                "nrmse_ci_high": safe_quantile(bnrmse, hi_q),
            })

        main = boot_metrics[MAIN_MODEL_NAME]
        main_point = point_lookup[(task["key"], MAIN_MODEL_NAME)]
        for baseline in [m for m in MODEL_NAMES if m != MAIN_MODEL_NAME]:
            base = boot_metrics[baseline]
            base_point = point_lookup[(task["key"], baseline)]

            delta_rmse = main["rmse"] - base["rmse"]
            rel_rmse = (base["rmse"] - main["rmse"]) / np.where(base["rmse"] > 0, base["rmse"], np.nan) * 100.0
            delta_mae = main["mae"] - base["mae"]
            rel_mae = (base["mae"] - main["mae"]) / np.where(base["mae"] > 0, base["mae"], np.nan) * 100.0

            point_delta_rmse = main_point["rmse"] - base_point["rmse"]
            point_rel_rmse = (base_point["rmse"] - main_point["rmse"]) / base_point["rmse"] * 100.0
            point_delta_mae = main_point["mae"] - base_point["mae"]
            point_rel_mae = (base_point["mae"] - main_point["mae"]) / base_point["mae"] * 100.0

            rel_rmse_low = safe_quantile(rel_rmse, lo_q)
            rel_rmse_high = safe_quantile(rel_rmse, hi_q)
            pair_ci_rows.append({
                "baseline": baseline,
                "main_model": MAIN_MODEL_NAME,
                "target": task["target"],
                "horizon_hours": task["horizon"],
                "task": task["key"],
                "cluster_unit": "station",
                "clusters": s,
                "bootstrap_reps": cfg.bootstrap_reps,
                "delta_rmse_main_minus_baseline": point_delta_rmse,
                "delta_rmse_ci_low": safe_quantile(delta_rmse, lo_q),
                "delta_rmse_ci_high": safe_quantile(delta_rmse, hi_q),
                "relative_rmse_improvement_pct": point_rel_rmse,
                "relative_rmse_improvement_ci_low": rel_rmse_low,
                "relative_rmse_improvement_ci_high": rel_rmse_high,
                "rmse_improvement_ci_excludes_zero": bool(rel_rmse_low > 0 or rel_rmse_high < 0),
                "bootstrap_probability_rmse_improvement_gt0": float(np.nanmean(rel_rmse > 0)),
                "delta_mae_main_minus_baseline": point_delta_mae,
                "delta_mae_ci_low": safe_quantile(delta_mae, lo_q),
                "delta_mae_ci_high": safe_quantile(delta_mae, hi_q),
                "relative_mae_improvement_pct": point_rel_mae,
                "relative_mae_improvement_ci_low": safe_quantile(rel_mae, lo_q),
                "relative_mae_improvement_ci_high": safe_quantile(rel_mae, hi_q),
            })

        del idx

    metric_ci = pd.DataFrame(metric_ci_rows)
    paired_ci = pd.DataFrame(pair_ci_rows)

    with pd.ExcelWriter(BOOTSTRAP_PATH, engine="openpyxl") as writer:
        metric_ci.to_excel(writer, sheet_name="metric_ci", index=False)
        paired_ci.to_excel(writer, sheet_name="paired_improvement_ci", index=False)
        pd.DataFrame([{
            "bootstrap_unit": "station cluster",
            "paired": True,
            "repetitions": cfg.bootstrap_reps,
            "seed": cfg.bootstrap_seed,
            "ci_level": cfg.ci_level,
            "reason": "all overlapping 4h windows within a station are kept together; avoids IID assumption",
            "test_used_for_protocol_selection": False,
        }]).to_excel(writer, sheet_name="protocol", index=False)

    return metric_ci, paired_ci


# =============================================================================
# Paired model comparison workbook
# =============================================================================

def build_paired_comparison(
    overall: pd.DataFrame,
    paired_counts: pd.DataFrame,
    paired_ci: pd.DataFrame,
    cfg: EvalConfig,
) -> pd.DataFrame:
    print("[6/9] 生成主模型与冻结基线的paired comparison……")

    lookup = overall.set_index(["task", "model"]).to_dict("index")
    count_lookup = paired_counts.set_index("task").to_dict("index")
    rows = []
    for target in TARGETS:
        for h in HORIZONS:
            task = f"{target}__{h}h"
            main = lookup[(task, MAIN_MODEL_NAME)]
            for baseline in [m for m in MODEL_NAMES if m != MAIN_MODEL_NAME]:
                base = lookup[(task, baseline)]
                rows.append({
                    "baseline": baseline,
                    "main_model": MAIN_MODEL_NAME,
                    "target": target,
                    "horizon_hours": h,
                    "task": task,
                    "n_common": count_lookup[task]["common_paired_n"],
                    "baseline_mae": base["mae"],
                    "main_mae": main["mae"],
                    "mae_improvement_pct": (base["mae"] - main["mae"]) / base["mae"] * 100.0,
                    "baseline_rmse": base["rmse"],
                    "main_rmse": main["rmse"],
                    "rmse_improvement_pct": (base["rmse"] - main["rmse"]) / base["rmse"] * 100.0,
                    "baseline_nrmse": base["nrmse_train_std"],
                    "main_nrmse": main["nrmse_train_std"],
                    "baseline_r2": base["r2"],
                    "main_r2": main["r2"],
                    "main_wins_rmse": bool(main["rmse"] < base["rmse"]),
                    "main_wins_mae": bool(main["mae"] < base["mae"]),
                })

    comp = pd.DataFrame(rows)
    ci_cols = [
        "baseline", "task",
        "relative_rmse_improvement_ci_low", "relative_rmse_improvement_ci_high",
        "rmse_improvement_ci_excludes_zero", "bootstrap_probability_rmse_improvement_gt0",
        "relative_mae_improvement_ci_low", "relative_mae_improvement_ci_high",
    ]
    comp = comp.merge(paired_ci[ci_cols], on=["baseline", "task"], how="left")

    summary = (
        comp.groupby("baseline", as_index=False)
        .agg(
            tasks=("task", "nunique"),
            rmse_wins=("main_wins_rmse", "sum"),
            mae_wins=("main_wins_mae", "sum"),
            median_rmse_improvement_pct=("rmse_improvement_pct", "median"),
            mean_rmse_improvement_pct=("rmse_improvement_pct", "mean"),
            ci_supported_rmse_improvements=("rmse_improvement_ci_excludes_zero", "sum"),
        )
    )

    with pd.ExcelWriter(PAIRED_COMPARISON_PATH, engine="openpyxl") as writer:
        comp.to_excel(writer, sheet_name="task_comparisons", index=False)
        summary.to_excel(writer, sheet_name="summary_by_baseline", index=False)
        comp.loc[comp["baseline"] == cfg.primary_comparator].to_excel(
            writer, sheet_name="primary_vs_plain_lstm", index=False
        )

    return comp


# =============================================================================
# 图形（诊断图；正式投稿图由Program20统一整理）
# =============================================================================

def make_figures(con: Any, overall: pd.DataFrame, comp: pd.DataFrame, cfg: EvalConfig) -> None:
    print("[7/9] 生成TEST诊断图……")
    import matplotlib.pyplot as plt

    # 1) 15个task的主模型prediction vs truth抽样散点。
    fig, axes = plt.subplots(5, 3, figsize=(14, 18))
    for ri, target in enumerate(TARGETS):
        for ci, h in enumerate(HORIZONS):
            task = f"{target}__{h}h"
            label = f"{target}__label_{h}h"
            mask = f"{target}__label_mask_{h}h"
            pred = prediction_column(MAIN_MODEL_NAME, task)
            q = f"""
                SELECT "{label}" AS y, "{pred}" AS p
                FROM read_parquet('{qpath(PREDICTION_PATH)}')
                WHERE "{mask}"=1
                  AND {finite_sql(label)}
                  AND {finite_sql(pred)}
                ORDER BY hash(sample_id)
                LIMIT {cfg.plot_samples_per_task}
            """
            d = con.execute(q).df()
            ax = axes[ri, ci]
            ax.scatter(d["y"], d["p"], s=5, alpha=0.25)
            if len(d):
                lo = float(min(d["y"].min(), d["p"].min()))
                hi = float(max(d["y"].max(), d["p"].max()))
                ax.plot([lo, hi], [lo, hi], linewidth=1)
            ax.set_title(f"{target} | {h}h")
            ax.set_xlabel("Truth")
            ax.set_ylabel("Prediction")
    fig.suptitle("AsyncStateTCN ensemble: 2024 independent TEST", y=1.002)
    fig.tight_layout()
    fig.savefig(PRED_VS_TRUTH_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) 各模型按horizon的平均NRMSE（跨target只聚合无量纲NRMSE）。
    hdf = (
        overall.groupby(["model", "horizon_hours"], as_index=False)
        .agg(mean_nrmse=("nrmse_train_std", "mean"))
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for m in MODEL_NAMES:
        d = hdf.loc[hdf["model"] == m].sort_values("horizon_hours")
        ax.plot(d["horizon_hours"], d["mean_nrmse"], marker="o", label=m)
    ax.set_xlabel("Forecast horizon (h)")
    ax.set_ylabel("Mean NRMSE (TRAIN std normalized)")
    ax.set_title("2024 TEST error by forecast horizon")
    ax.set_xticks(HORIZONS)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ERROR_BY_HORIZON_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3) 主模型 vs PlainLSTM 的15任务RMSE相对改善热图。
    p = comp.loc[comp["baseline"] == cfg.primary_comparator].copy()
    matrix = np.full((len(TARGETS), len(HORIZONS)), np.nan)
    for i, target in enumerate(TARGETS):
        for j, h in enumerate(HORIZONS):
            r = p.loc[(p["target"] == target) & (p["horizon_hours"] == h)]
            if len(r):
                matrix[i, j] = float(r.iloc[0]["rmse_improvement_pct"])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(matrix, aspect="auto")
    ax.set_xticks(range(len(HORIZONS)), [f"{h}h" for h in HORIZONS])
    ax.set_yticks(range(len(TARGETS)), TARGETS)
    ax.set_title("RMSE improvement vs PlainLSTM ensemble (%)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Relative RMSE improvement (%)")
    fig.tight_layout()
    fig.savefig(IMPROVEMENT_HEATMAP_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 最终硬门禁 / 审计
# =============================================================================

def write_validation_and_run_info(
    con: Any,
    cfg: EvalConfig,
    meta: dict[str, Any],
    preflight_df: pd.DataFrame,
    test_info: dict[str, Any],
    inference_info: dict[str, Any],
    paired_counts: pd.DataFrame,
    comp: pd.DataFrame,
    registry: dict[str, Any],
) -> pd.DataFrame:
    print("[8/9] 执行Program12独立TEST硬门禁与审计……")

    pred_check = con.execute(
        f"""
        SELECT count(*) AS n, count(DISTINCT sample_id) AS u
        FROM read_parquet('{qpath(PREDICTION_PATH)}')
        """
    ).df().iloc[0]

    expected_scope = int(meta["expected_scope_stations"])
    scope_definition = int(test_info["scope_definition_stations"])
    paired_complete = bool(paired_counts["all_models_complete_on_truth"].all())
    all_tasks_present = int(paired_counts["task"].nunique()) == 15
    all_truth_nonzero = bool((paired_counts["truth_valid_n"] > 0).all())

    checks = [
        ("upstream_preflight_all_pass", bool((preflight_df["status"] == "PASS").all()), ""),
        ("program12_input_registry_frozen", FROZEN_INPUT_REGISTRY.exists(), str(FROZEN_INPUT_REGISTRY)),
        ("test_decision_year_2024_only", int(test_info["non2024_rows"] or 0) == 0, test_info["non2024_rows"]),
        ("scope_definition_matches_frozen", scope_definition == expected_scope, f"actual={scope_definition}, expected={expected_scope}"),
        ("test_eval_nonempty", int(test_info["test_eval_rows"]) > 0, test_info["test_eval_rows"]),
        ("target_time_offsets_correct", sum(int(test_info[k] or 0) for k in ["target_4h_offset_errors", "target_12h_offset_errors", "target_24h_offset_errors"]) == 0, ""),
        ("prediction_rows_match_test_eval", int(pred_check["n"]) == int(test_info["test_eval_rows"]), f"pred={pred_check['n']}, test={test_info['test_eval_rows']}"),
        ("prediction_sample_id_unique", int(pred_check["u"]) == int(pred_check["n"]), f"n={pred_check['n']}, unique={pred_check['u']}"),
        ("sequence_gap_errors_zero", int(inference_info["sequence_gap_errors"]) == 0, inference_info["sequence_gap_errors"]),
        ("missing_prediction_errors_zero", int(inference_info["missing_prediction_errors"]) == 0, inference_info["missing_prediction_errors"]),
        ("all_15_tasks_present", all_tasks_present, paired_counts["task"].nunique()),
        ("all_tasks_have_truth", all_truth_nonzero, ""),
        ("all_models_same_paired_samples", paired_complete, ""),
        ("main_model_3plus_seeds", len(meta["main_seeds"]) >= 3, meta["main_seeds"]),
        ("plain_lstm_3plus_seeds", len(meta["baseline_seeds"]) >= 3, meta["baseline_seeds"]),
        ("bootstrap_is_paired_station_cluster", cfg.bootstrap_cluster == "station", cfg.bootstrap_cluster),
        ("bootstrap_reps_sufficient", cfg.bootstrap_reps >= 200, cfg.bootstrap_reps),
        ("scaler_refit_on_test_false", True, "hard-coded evaluation-only path"),
        ("model_training_in_program12_false", True, "no optimizer/train() code path"),
        ("test_early_stopping_false", True, "frozen checkpoints only"),
        ("test_hyperparameter_selection_false", True, "protocol frozen before TEST"),
    ]

    hard_pass = all(bool(x[1]) for x in checks)
    hard_df = pd.DataFrame([{k: v for k, v in [
        ("program_version", PROGRAM_VERSION),
        ("mode", "test2024"),
        ("scope_definition_stations", scope_definition),
        ("test_eval_stations", int(test_info["test_eval_stations"])),
        ("test_eval_rows", int(test_info["test_eval_rows"])),
        ("prediction_rows", int(pred_check["n"])),
        ("prediction_unique_sample_ids", int(pred_check["u"])),
        ("test_min_decision_time", test_info["min_decision_time"]),
        ("test_max_decision_time", test_info["max_decision_time"]),
        ("sequence_gap_errors", inference_info["sequence_gap_errors"]),
        ("missing_prediction_errors", inference_info["missing_prediction_errors"]),
        ("main_seed_count", len(meta["main_seeds"])),
        ("plain_lstm_seed_count", len(meta["baseline_seeds"])),
        ("bootstrap_reps", cfg.bootstrap_reps),
        ("hard_validation_pass", hard_pass),
    ]}])
    check_df = pd.DataFrame([{"check": a, "status": "PASS" if b else "FAIL", "detail": c} for a, b, c in checks])

    hash_rows = []
    for k, v in registry.get("hashes", {}).items():
        hash_rows.append({"artifact": k, "hash_or_value": v})
    for p in [PREDICTION_PATH, REGRESSION_METRICS_PATH, GROUPED_METRICS_PATH, BOOTSTRAP_PATH, PAIRED_COMPARISON_PATH]:
        if p.exists():
            hash_rows.append({"artifact": str(p.relative_to(PROJECT_ROOT)), "hash_or_value": sha256_file(p)})
    hash_df = pd.DataFrame(hash_rows)

    with pd.ExcelWriter(VALIDATION_PATH, engine="openpyxl") as writer:
        hard_df.to_excel(writer, sheet_name="hard_gate", index=False)
        check_df.to_excel(writer, sheet_name="checks", index=False)
        preflight_df.to_excel(writer, sheet_name="upstream_preflight", index=False)
        paired_counts.to_excel(writer, sheet_name="paired_counts", index=False)
        hash_df.to_excel(writer, sheet_name="artifact_hashes", index=False)
        pd.DataFrame([{
            "main_rule": "2024 TEST is evaluation-only and must never feed back into model tuning",
            "bootstrap_unit": "station",
            "paired": True,
            "repetitions": cfg.bootstrap_reps,
            "ci_level": cfg.ci_level,
            "primary_comparator": cfg.primary_comparator,
        }]).to_excel(writer, sheet_name="protocol", index=False)

    run_info = {
        "program": "12_evaluate_forecast_model.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "mode": "test2024",
        "test_accessed": True,
        "test_used_for_evaluation_only": True,
        "test_used_for_training": False,
        "test_used_for_hyperparameter_selection": False,
        "test_scaler_refit": False,
        "protocol": asdict(cfg),
        "test_info": {k: str(v) if isinstance(v, (pd.Timestamp, datetime)) else v for k, v in test_info.items()},
        "inference_info": inference_info,
        "main_seeds": meta["main_seeds"],
        "baseline_seeds": meta["baseline_seeds"],
        "outputs": {
            "predictions": str(PREDICTION_PATH),
            "regression_metrics": str(REGRESSION_METRICS_PATH),
            "grouped_metrics": str(GROUPED_METRICS_PATH),
            "bootstrap_ci": str(BOOTSTRAP_PATH),
            "paired_comparison": str(PAIRED_COMPARISON_PATH),
            "prediction_vs_truth": str(PRED_VS_TRUTH_FIG),
            "error_by_horizon": str(ERROR_BY_HORIZON_FIG),
            "improvement_heatmap": str(IMPROVEMENT_HEATMAP_FIG),
            "validation": str(VALIDATION_PATH),
        },
        "scientific_guards": [
            "first independent 2024 TEST evaluation after upstream model freeze",
            "no model fitting/refitting/early stopping in Program12",
            "same TRAIN-seen station scope as Program10/11",
            "same common paired samples for all models within each task",
            "TRAIN-only NRMSE denominators",
            "paired station-cluster bootstrap instead of IID row bootstrap",
            "2024 TEST results must not be used to revise Program11",
        ],
        "hard_validation_pass": hard_pass,
    }
    RUN_INFO_PATH.write_text(json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if not hard_pass:
        failed = check_df.loc[check_df["status"] != "PASS"]
        raise RuntimeError("Program12硬门禁未通过：\n" + failed.to_string(index=False))

    return hard_df


# =============================================================================
# 主流程
# =============================================================================

def run_test2024(cfg: EvalConfig, threads: int, memory_limit: str, overwrite: bool) -> None:
    ensure_dirs()

    print("=" * 100)
    print("Program12：2024独立TEST回归评价、冻结基线比较与统计不确定性")
    print(f"版本：{PROGRAM_VERSION}")
    print("核心规则：TEST只评价，不训练、不refit、不选epoch、不调参；结果不得反馈修改Program11。")
    print("=" * 100)

    print("[1/9] 执行TEST解锁前upstream/frozen preflight……")
    meta, preflight_df, scaler, tasks = upstream_preflight()
    print(f"      Program09/10/11门禁通过；主模型seeds={meta['main_seeds']}；PlainLSTM seeds={meta['baseline_seeds']}")

    # registry必须在真正创建TEST DuckDB view之前冻结。
    registry = freeze_or_verify_registry(cfg, meta)

    con, db_path, duck_tmp = open_duckdb(threads, memory_limit)
    success = False
    try:
        print("[2/9] 首次正式解锁2024 TEST并建立TRAIN-seen station scope……")
        test_info = create_test_views(con)
        print(
            f"      scope definition={int(test_info['scope_definition_stations']):,} stations；"
            f"TEST eval={int(test_info['test_eval_rows']):,} rows / {int(test_info['test_eval_stations']):,} stations"
        )

        models = load_all_models(con, cfg, meta, scaler, tasks)
        print(f"      device={models['device']}；5类模型；深度模型均为3-seed ensemble主比较")

        inference_info, seed_metrics = run_test_inference(
            con, cfg, meta, scaler, tasks, models, overwrite
        )

        overall, grouped, station_suff, paired_counts = compute_regression_and_grouped_metrics(
            con, tasks, seed_metrics
        )

        metric_ci, paired_ci = bootstrap_ci(tasks, station_suff, cfg, overall)
        comp = build_paired_comparison(overall, paired_counts, paired_ci, cfg)
        make_figures(con, overall, comp, cfg)

        hard_df = write_validation_and_run_info(
            con, cfg, meta, preflight_df, test_info, inference_info,
            paired_counts, comp, registry
        )

        print("[9/9] Program12最终门禁通过。")
        print()
        print("=" * 100)
        print("Program12执行完成：2024 independent TEST 已正式评价并封存")
        print(f"逐样本TEST预测：{PREDICTION_PATH}")
        print(f"回归指标：{REGRESSION_METRICS_PATH}")
        print(f"分组指标：{GROUPED_METRICS_PATH}")
        print(f"Bootstrap CI：{BOOTSTRAP_PATH}")
        print(f"Paired comparison：{PAIRED_COMPARISON_PATH}")
        print(f"硬验证：{VALIDATION_PATH}")
        print(f"运行审计：{RUN_INFO_PATH}")
        print(f"hard_validation_pass：{bool(hard_df.loc[0, 'hard_validation_pass'])}")
        print()
        print("重要：从此刻起，不得根据2024 TEST表现返回Program11修改结构、超参数、特征或epoch。")
        print("下一步只有在Program12结果审计通过后，才能进入Program13风险标签构建。")
        print("=" * 100)
        success = True
    finally:
        con.close()
        if success:
            safe_remove(db_path)
            safe_remove(Path(str(db_path) + ".wal"))
            safe_remove(duck_tmp)


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Program12：独立2024 TEST回归评价、基线比较与paired cluster bootstrap"
    )
    parser.add_argument("--mode", default=None, choices=["test2024"], help="正式独立TEST运行模式")
    parser.add_argument("--prepare-config", action="store_true", help="只生成Program12协议配置；不读取TEST内容")
    parser.add_argument("--preflight", action="store_true", help="只检查冻结模型/配置/上游门禁；不读取TEST内容")
    parser.add_argument("--overwrite-config", action="store_true", help="仅在TEST首次解锁前允许重建Program12配置")
    parser.add_argument("--overwrite", action="store_true", help="仅允许冻结输入完全一致时复算Program12输出")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")
    args = parser.parse_args()

    ensure_dirs()

    if args.prepare_config:
        if FROZEN_INPUT_REGISTRY.exists() and args.overwrite_config:
            raise RuntimeError("Program12 TEST注册表已存在，禁止在TEST解锁后覆盖评价协议配置。")
        write_default_config(overwrite=args.overwrite_config)
        print()
        print("Program12评价协议配置已生成；该操作未读取TEST内容：")
        print(f"  {PROGRAM12_CONFIG}")
        print("请人工核对后运行 --preflight。")
        return

    if args.preflight:
        if not PROGRAM12_CONFIG.exists():
            raise FileNotFoundError("请先运行 --prepare-config 生成Program12评价协议。")
        cfg = read_config()
        meta, df, _, _ = upstream_preflight()
        out = LOG_DIR / "program12_preflight.xlsx"
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="preflight", index=False)
            pd.DataFrame([asdict(cfg)]).to_excel(writer, sheet_name="protocol", index=False)
        print("Program12 preflight PASS；未读取TEST index/state内容。")
        print(f"预检记录：{out}")
        print(f"冻结主模型：{FROZEN_MAIN_CONFIG}")
        print(f"预期TRAIN-seen scope stations：{meta['expected_scope_stations']}")
        return

    if args.mode != "test2024":
        raise RuntimeError(
            "Program12不会自动触碰TEST。请按顺序：\n"
            "1) --prepare-config\n2) --preflight\n3) --mode test2024"
        )

    if not PROGRAM12_CONFIG.exists():
        raise FileNotFoundError("缺少Program12评价协议。请先运行 --prepare-config。")
    cfg = read_config()
    run_test2024(cfg, args.threads, args.memory_limit, args.overwrite)


if __name__ == "__main__":
    main()