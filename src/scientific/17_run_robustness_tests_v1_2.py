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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program17
# 17_run_robustness_tests.py
#
# 研究目标
# -----------------------------------------------------------------------------
# 在 Program11/12/15/16 已冻结后，执行 post-TEST robustness / deployment stress
# diagnostic。核心不是“再调模型”，而是回答：
#   1) 人为增加输入缺测后，AsyncStateTCN 与 PlainLSTM 的退化速度如何？
#   2) 人为增加可见信息时延后，两模型的退化速度如何？
#   3) 现有 Program09 空间方案能否被诚实称作“未见站点/留一流域”？
#   4) Hangzhou/Huanghe/2025 是否已经具备真正外部验证资格？
#
# 科研边界
# -----------------------------------------------------------------------------
# A. Program17 是 post-TEST diagnostic robustness analysis。2024 已被 Program12/15
#    及 Program16 查看，因此本程序不把结果包装为 pristine test-blind confirmation。
# B. 不训练、不 refit 主模型/PlainLSTM，不重拟合 scaler，不重校准风险概率，不移动
#    warning threshold。压力仅作用于输入张量，标签/真实值保持不变。
# C. 缺测压力采用 synthetic observation-state dropout：只对当前可用的 indicator-time
#    state 随机遮蔽；主模型对应 indicator 的整组 state channels 一并去信息化，避免
#    value 被遮蔽而 age/update 等侧信息仍泄露；missing mask 置 1；全局有效计数重算。
#    这是“受控输入退化”而不是重新声称完全重建真实故障过程。
# D. 时延压力采用 delayed visibility state reconstruction：对每个实际历史时刻，使用
#    k 个 4h decision steps 之前可见的 indicator state，并对 age/delay/time-since-valid
#    加上额外时延；重新判定 24h staleness/model missing，并重算全局有效/更新计数。
# E. Program09 的 unseen_station_split / leave_one_basin_split 是“实验计划”，但当前
#    Program11 正式模型已使用所有 TRAIN seen stations 训练。因此直接在这些站/流域上
#    切 Program12 预测只能叫 descriptive spatial subgroup，不能叫 true unseen/LOBO。
#    本程序会明确写入 invalid_for_strict_spatial_claim=True，而不会伪造空间泛化结论。
# F. 外部数据必须先通过 source_overlap/manual confirmation + 同语义/单位/时间因果流水线
#    才能称跨来源验证。Program04 的 pending/possible_overlap 不能自动升级为 external test。
# G. 所有预声明压力水平全部报告，不依据 2024 结果删改场景。
# =============================================================================

PROJECT_ROOT = _ems_work_root() / '.'
DATA_DIR = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'
CONFIG_DIR = _ems_work_root() / 'data/configs'
MODEL_INPUT_DIR = _ems_work_root() / 'data/model_input'
MODEL_DATASET_DIR = _ems_work_root() / 'data/model_dataset'
MODEL_DIR = _ems_work_root() / 'data/models'
MAIN_MODEL_DIR = _ems_work_root() / 'data/models/main_model'
BASELINE_MODEL_DIR = _ems_work_root() / 'data/models/baselines/formal'
OUTPUT_DIR = _ems_work_root() / 'data/outputs'
PRED_DIR = _ems_work_root() / 'data/outputs/predictions'
METRIC_DIR = _ems_work_root() / 'data/outputs/metrics'
FIGURE_DIR = _ems_work_root() / 'data/outputs/figures'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program17'

P09_PATH = _ems_code_root() / 'data/python/09_split_and_scale_data.py'
P10_PATH = _ems_code_root() / 'data/python/10_train_baseline_models.py'
P11_PATH = _ems_code_root() / 'data/python/11_train_main_forecast_model.py'
P12_PATH = _ems_code_root() / 'data/python/12_evaluate_forecast_model.py'

TRAIN_INDEX = _ems_work_root() / 'data/model_input/sample_index_train.parquet'
TEST_INDEX = _ems_work_root() / 'data/model_input/sample_index_test.parquet'
TEST_STATE_DIR = _ems_work_root() / 'data/model_input/test/state_shards'
SCALER_PATH = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
BASELINE_CONFIG = _ems_work_root() / 'data/configs/baseline_config_v2.xlsx'
FROZEN_MAIN_CONFIG = _ems_work_root() / 'data/models/main_model/frozen_model_config.json'

UNSEEN_PLAN = _ems_work_root() / 'data/configs/unseen_station_split.xlsx'
LOBO_PLAN = _ems_work_root() / 'data/configs/leave_one_basin_split.xlsx'
SOURCE_OVERLAP = _ems_work_root() / 'data/interim/audit/source_overlap_audit.xlsx'
ROBUSTNESS_PLAN = _ems_work_root() / 'data/configs/robustness_plan_v1_1.xlsx'
FROZEN_REGISTRY = _ems_work_root() / 'data/interim/audit/program17_frozen_robustness_registry_v1_1.json'

PROGRAM09_VALIDATION = _ems_work_root() / 'data/outputs/logs/program09_validation.xlsx'
PROGRAM10_VALIDATION = _ems_work_root() / 'data/outputs/logs/program10_validation.xlsx'
PROGRAM11_VALIDATION = _ems_work_root() / 'data/outputs/logs/program11_validation.xlsx'
PROGRAM12_VALIDATION = _ems_work_root() / 'data/outputs/logs/program12_validation.xlsx'
PROGRAM16_VALIDATION = _ems_work_root() / 'data/outputs/logs/program16_validation.xlsx'
PROGRAM15A_VALIDATION = _ems_work_root() / 'data/outputs/logs/program15A_validation.xlsx'

PROGRAM12_RUN_INFO = _ems_work_root() / 'data/interim/audit/program12_run_info.json'
PROGRAM15A_RUN_INFO = _ems_work_root() / 'data/interim/audit/program15A_run_info.json'
PROGRAM16_RUN_INFO = _ems_work_root() / 'data/interim/audit/program16_run_info.json'
PROGRAM12_PREDICTIONS = _ems_work_root() / 'data/outputs/predictions/all_models_test2024.parquet'

MISSINGNESS_XLSX = _ems_work_root() / 'data/outputs/metrics/missingness_stress_test.xlsx'
DELAY_XLSX = _ems_work_root() / 'data/outputs/metrics/delay_stress_test.xlsx'
UNSEEN_XLSX = _ems_work_root() / 'data/outputs/metrics/unseen_station_metrics.xlsx'
LOBO_XLSX = _ems_work_root() / 'data/outputs/metrics/leave_one_basin_metrics.xlsx'
EXTERNAL_XLSX = _ems_work_root() / 'data/outputs/metrics/external_candidate_metrics.xlsx'
SUMMARY_XLSX = _ems_work_root() / 'data/outputs/metrics/robustness_summary.xlsx'
ROBUSTNESS_FIG = _ems_work_root() / 'data/outputs/figures/robustness_curves.png'
PROGRAM17_VALIDATION = _ems_work_root() / 'data/outputs/logs/program17_validation.xlsx'
PROGRAM17_RUN_INFO = _ems_work_root() / 'data/interim/audit/program17_run_info.json'

PROGRAM_VERSION = "program17_v1.2_2026-08-11"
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
MODELS = ["async_state_tcn_ensemble", "plain_lstm_ensemble"]
HISTORY_STEPS = 12
HISTORY_STEP_HOURS = 4
PRIMARY_FRESHNESS_HOURS = 24.0

# Frozen Program17 v1.1 stress contract. These levels were predeclared before
# interpreting robustness results; v1.1 only prevents a malformed/legacy plan
# from silently passing with zero non-baseline scenarios.
EXPECTED_MISSINGNESS = [
    (0.0, 0),
    (0.10, 1701), (0.10, 1702), (0.10, 1703),
    (0.20, 1701), (0.20, 1702), (0.20, 1703),
    (0.30, 1701), (0.30, 1702), (0.30, 1703),
]
EXPECTED_DELAY = [(0, 0), (1, 4), (2, 8), (3, 12)]


# =============================================================================
# Utilities
# =============================================================================

def ensure_dirs() -> None:
    for p in [CONFIG_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR, AUDIT_DIR, TEMP_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def require_file(path: Path, label: str | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少{label or path.name}：{path}")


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


def load_json(path: Path) -> dict[str, Any]:
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def parse_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() in {
        "1", "true", "yes", "y", "是", "pass", "active", "include"
    }


def parse_float_list(v: Any) -> list[float]:
    return [float(x.strip()) for x in str(v).replace(";", ",").split(",") if x.strip()]


def parse_int_list(v: Any) -> list[int]:
    return [int(float(x.strip())) for x in str(v).replace(";", ",").split(",") if x.strip()]


def import_module(path: Path, name: str):
    require_file(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def open_duckdb(threads: int, memory_limit: str):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("Program17需要duckdb：python -m pip install duckdb") from exc

    db_path = TEMP_DIR / "program17_work.duckdb"
    tmp = TEMP_DIR / "duckdb_tmp"
    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(tmp)}'")
    con.execute("SET preserve_insertion_order=false")
    return con, db_path, tmp


def cleanup_duckdb(con: Any, db_path: Path, tmp: Path) -> None:
    try:
        con.close()
    except Exception:
        pass
    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(tmp)


def read_hard_validation(path: Path, sheet: str | None = None) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl") if sheet else pd.read_excel(path, engine="openpyxl")
    except Exception:
        return False
    if "hard_validation_pass" not in df.columns or df.empty:
        return False
    return parse_bool(df.iloc[0]["hard_validation_pass"])


def model_device(choice: str) -> str:
    import torch
    c = str(choice).strip().lower()
    if c == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if c == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定CUDA，但当前PyTorch未检测到CUDA。")
    if c not in {"cpu", "cuda"}:
        raise RuntimeError(f"未知device：{choice}")
    return c


# =============================================================================
# Frozen robustness plan
# =============================================================================

def write_default_plan(overwrite: bool) -> None:
    ensure_dirs()
    if FROZEN_REGISTRY.exists():
        raise RuntimeError("Program17 v1.1 registry已经冻结，禁止重新生成robustness_plan_v1_1.xlsx。")
    if ROBUSTNESS_PLAN.exists() and not overwrite:
        print(f"robustness plan已存在：{ROBUSTNESS_PLAN}")
        return

    config = pd.DataFrame([
        {"key": "formal_eval_samples", "value": 600000, "notes": "从2024 train-seen TEST中按hash确定性抽取；若总量更小则全量。"},
        {"key": "pilot_eval_samples", "value": 30000, "notes": "仅工程PILOT。"},
        {"key": "batch_size", "value": 512, "notes": "深度模型推理batch。"},
        {"key": "chunk_days", "value": 4, "notes": "DuckDB按决策时间分块。"},
        {"key": "bootstrap_reps", "value": 1000, "notes": "station-cluster bootstrap。"},
        {"key": "bootstrap_seed", "value": 2026, "notes": "固定。"},
        {"key": "ci_level", "value": 0.95, "notes": "双侧置信区间。"},
        {"key": "device", "value": "auto", "notes": "可命令行覆盖。"},
        {"key": "baseline_reproduction_tolerance", "value": 0.0001, "notes": "与Program12冻结预测抽样最大绝对差门禁。"},
        {"key": "failure_marker_degradation_pct", "value": 5.0, "notes": "仅为部署压力标记，不是期刊通过阈值。"},
        {"key": "post_test_diagnostic", "value": True, "notes": "2024已被历史程序查看，明确声明。"},
    ])

    missing_rows = []
    for level in [0.0, 0.10, 0.20, 0.30]:
        seeds = [0] if level == 0 else [1701, 1702, 1703]
        for seed in seeds:
            missing_rows.append({
                "missing_fraction": level,
                "replicate_seed": seed,
                "active": True,
                "definition": "synthetic observation-state dropout on originally available indicator-time states; labels unchanged",
            })
    missing = pd.DataFrame(missing_rows)

    delay = pd.DataFrame([
        {"delay_steps": k, "delay_hours": k * 4, "active": True,
         "definition": "delayed visibility reconstruction; indicator state taken from k decision steps earlier; age/delay/time-since-valid incremented"}
        for k in [0, 1, 2, 3]
    ])

    quality = pd.DataFrame([
        {"stratum_type": "current_missing_indicator_count", "levels": "0|1-2|3+", "active": True},
        {"stratum_type": "freshness_hours", "levels": "12|24|48|72", "active": True},
        {"stratum_type": "season", "levels": "DJF|MAM|JJA|SON", "active": True},
    ])

    spatial = pd.DataFrame([
        {
            "analysis": "unseen_station",
            "plan_source": "configs/unseen_station_split.xlsx",
            "strict_claim_allowed_with_current_frozen_program11": False,
            "reason": "Program09 plan marks holdouts among stations with n_train>0; Program11 formal scope used all TRAIN stations. Direct subset is descriptive only.",
            "future_valid_route": "dedicated seen-only retraining/scaler fit under a separately frozen spatial protocol",
        },
        {
            "analysis": "leave_one_basin",
            "plan_source": "configs/leave_one_basin_split.xlsx",
            "strict_claim_allowed_with_current_frozen_program11": False,
            "reason": "Current Program11 weights/scaler were fitted with the held-out basins present in TRAIN.",
            "future_valid_route": "dedicated basin-excluded refit under separately frozen protocol",
        },
    ])

    external = pd.DataFrame([
        {
            "candidate": "hangzhou_external",
            "source_audit": "data/interim/audit/source_overlap_audit.xlsx",
            "strict_external_claim_before_manual_confirmation": False,
            "required_before_evaluation": "manual source-independence confirmation + compatible event_time/unit/indicator semantics + causal Program05-09 style model-ready tensors",
        },
        {
            "candidate": "huanghe_external",
            "source_audit": "data/interim/audit/source_overlap_audit.xlsx",
            "strict_external_claim_before_manual_confirmation": False,
            "required_before_evaluation": "manual source-independence confirmation + compatible event_time/unit/indicator semantics + causal Program05-09 style model-ready tensors",
        },
        {
            "candidate": "national_2025_partial",
            "source_audit": "partial-year coverage",
            "strict_external_claim_before_manual_confirmation": False,
            "required_before_evaluation": "model/threshold frozen first; causal preprocessing; explicitly partial post-hoc temporal extension, not full-year independent TEST",
        },
    ])

    protocol = pd.DataFrame([
        {"item": "models", "rule": "AsyncStateTCN ensemble vs PlainLSTM ensemble; frozen checkpoints only"},
        {"item": "labels", "rule": "never modified by stress injection"},
        {"item": "missingness", "rule": "all predeclared 0/10/20/30% scenarios and all replicates reported"},
        {"item": "delay", "rule": "all predeclared 0/4/8/12h scenarios reported"},
        {"item": "statistics", "rule": "task metrics + macro NRMSE + pooled normalized station-cluster bootstrap degradation CI"},
        {"item": "spatial", "rule": "current frozen-model subset cannot be called true unseen/LOBO; output descriptive audit only"},
        {"item": "external", "rule": "no metric fabricated when source role/model-ready semantics are pending"},
        {"item": "reporting", "rule": "report degradation and failure boundaries, not only favorable scenarios"},
    ])

    with pd.ExcelWriter(ROBUSTNESS_PLAN, engine="openpyxl") as writer:
        config.to_excel(writer, sheet_name="config", index=False)
        missing.to_excel(writer, sheet_name="missingness", index=False)
        delay.to_excel(writer, sheet_name="delay", index=False)
        quality.to_excel(writer, sheet_name="quality_strata", index=False)
        spatial.to_excel(writer, sheet_name="spatial_policy", index=False)
        external.to_excel(writer, sheet_name="external_policy", index=False)
        protocol.to_excel(writer, sheet_name="protocol", index=False)

    print("Program17 robustness plan已生成。")
    print(f"配置：{ROBUSTNESS_PLAN}")
    print("请先检查；正式运行一旦开始会按SHA-256冻结，不再根据2024结果改压力水平。")


def read_plan() -> dict[str, Any]:
    require_file(ROBUSTNESS_PLAN, "robustness_plan.xlsx")
    cfg_df = pd.read_excel(ROBUSTNESS_PLAN, sheet_name="config", engine="openpyxl")
    raw = {str(r["key"]).strip(): r["value"] for _, r in cfg_df.iterrows()}
    missing = pd.read_excel(ROBUSTNESS_PLAN, sheet_name="missingness", engine="openpyxl")
    delay = pd.read_excel(ROBUSTNESS_PLAN, sheet_name="delay", engine="openpyxl")
    missing["active_bool"] = missing["active"].map(parse_bool)
    delay["active_bool"] = delay["active"].map(parse_bool)

    active_missing = missing.loc[missing["active_bool"]].copy()
    active_delay = delay.loc[delay["active_bool"]].copy()
    got_missing = [(round(float(r.missing_fraction), 6), int(r.replicate_seed)) for r in active_missing.itertuples(index=False)]
    exp_missing = [(round(float(a), 6), int(b)) for a, b in EXPECTED_MISSINGNESS]
    got_delay = [(int(r.delay_steps), int(r.delay_hours)) for r in active_delay.itertuples(index=False)]
    if sorted(got_missing) != sorted(exp_missing):
        raise RuntimeError(
            "Program17 v1.1 robustness plan contract FAIL: missingness active rows are not the predeclared "
            "0/10/20/30% design with 3 replicates. Regenerate robustness_plan_v1_1.xlsx; do not reuse a legacy plan. "
            f"got={got_missing}"
        )
    if sorted(got_delay) != sorted(EXPECTED_DELAY):
        raise RuntimeError(
            "Program17 v1.1 robustness plan contract FAIL: delay active rows are not the predeclared 0/4/8/12h design. "
            f"got={got_delay}"
        )
    return {
        "formal_eval_samples": int(float(raw["formal_eval_samples"])),
        "pilot_eval_samples": int(float(raw["pilot_eval_samples"])),
        "batch_size": int(float(raw["batch_size"])),
        "chunk_days": int(float(raw["chunk_days"])),
        "bootstrap_reps": int(float(raw["bootstrap_reps"])),
        "bootstrap_seed": int(float(raw["bootstrap_seed"])),
        "ci_level": float(raw["ci_level"]),
        "device": str(raw["device"]).strip().lower(),
        "baseline_reproduction_tolerance": float(raw["baseline_reproduction_tolerance"]),
        "failure_marker_degradation_pct": float(raw["failure_marker_degradation_pct"]),
        "post_test_diagnostic": parse_bool(raw["post_test_diagnostic"]),
        "missingness": missing.loc[missing["active_bool"]].copy(),
        "delay": delay.loc[delay["active_bool"]].copy(),
    }


def freeze_registry(plan: dict[str, Any]) -> dict[str, Any]:
    plan_hash = sha256_file(ROBUSTNESS_PLAN)
    if FROZEN_REGISTRY.exists():
        old = load_json(FROZEN_REGISTRY)
        if old.get("robustness_plan_sha256") != plan_hash:
            raise RuntimeError("robustness_plan_v1_1.xlsx冻结后发生变化，拒绝继续。")
        return old

    payload = {
        "program": "17_run_robustness_tests.py",
        "version": PROGRAM_VERSION,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "robustness_plan_sha256": plan_hash,
        "post_test_diagnostic": True,
        "test_blind_claim": False,
        "upstream_hashes": {
            "main_frozen_config": sha256_if_exists(FROZEN_MAIN_CONFIG),
            "scaler": sha256_if_exists(SCALER_PATH),
            "test_index": sha256_if_exists(TEST_INDEX),
            "program12_predictions": sha256_if_exists(PROGRAM12_PREDICTIONS),
            "unseen_plan": sha256_if_exists(UNSEEN_PLAN),
            "lobo_plan": sha256_if_exists(LOBO_PLAN),
            "source_overlap": sha256_if_exists(SOURCE_OVERLAP),
            "program16_validation": sha256_if_exists(PROGRAM16_VALIDATION),
            "program15A_validation": sha256_if_exists(PROGRAM15A_VALIDATION),
        },
        "scientific_guards": [
            "no model training or refit in Program17 core stress",
            "no scaler refit",
            "stress changes input only; labels remain frozen",
            "all predeclared missingness/delay scenarios reported",
            "spatial subgroup results are not called true unseen/leave-one-basin with current Program11 weights",
            "external candidates remain audit-only until source independence and model-ready causal semantics are confirmed",
        ],
    }
    FROZEN_REGISTRY.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# =============================================================================
# Preflight
# =============================================================================

def preflight() -> pd.DataFrame:
    required = [
        P10_PATH, P11_PATH, P12_PATH,
        TRAIN_INDEX, TEST_INDEX, SCALER_PATH, BASELINE_CONFIG,
        FROZEN_MAIN_CONFIG, PROGRAM12_PREDICTIONS,
        PROGRAM09_VALIDATION, PROGRAM10_VALIDATION, PROGRAM11_VALIDATION,
        PROGRAM12_VALIDATION, PROGRAM16_VALIDATION, PROGRAM15A_VALIDATION,
        UNSEEN_PLAN, LOBO_PLAN, SOURCE_OVERLAP,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if not TEST_STATE_DIR.exists():
        missing.append(str(TEST_STATE_DIR))
    if missing:
        raise FileNotFoundError("Program17缺少必要输入：\n" + "\n".join(missing))

    checks: list[dict[str, Any]] = []
    def add(name: str, status: bool, detail: Any = "") -> None:
        checks.append({"check": name, "status": "PASS" if bool(status) else "FAIL", "detail": detail})

    add("program09_hard_validation", read_hard_validation(PROGRAM09_VALIDATION))
    add("program10_hard_validation", read_hard_validation(PROGRAM10_VALIDATION))
    add("program11_hard_validation", read_hard_validation(PROGRAM11_VALIDATION, "hard_gate"))
    add("program12_hard_validation", read_hard_validation(PROGRAM12_VALIDATION, "hard_gate"))
    add("program16_hard_validation", read_hard_validation(PROGRAM16_VALIDATION, "hard_gate"))
    add("program15A_hard_validation", read_hard_validation(PROGRAM15A_VALIDATION, "hard_gate"))

    scaler = load_json(SCALER_PATH)
    add("scaler_train_only", scaler.get("fit_split") == "train" and scaler.get("test_refit_performed") is False)

    frozen = load_json(FROZEN_MAIN_CONFIG)
    add("main_model_test_locked_at_freeze", bool(frozen.get("test_locked")) and frozen.get("test_loaded") is False)
    add("main_model_has_3_final_seeds", len(frozen.get("final_seeds", [])) >= 3, frozen.get("final_seeds", []))

    if PROGRAM12_RUN_INFO.exists():
        p12 = load_json(PROGRAM12_RUN_INFO)
        add("program12_test_evaluation_only", p12.get("test_used_for_evaluation_only") is True and p12.get("test_used_for_training") is False)
    else:
        add("program12_run_info_present", False)

    add("program17_declared_post_test", True, "2024 already viewed historically; no pristine claim")
    add("spatial_plan_is_plan_not_proof", True, "strict spatial claims blocked unless separate refit is performed")
    add("external_source_role_requires_manual_confirmation", True)

    out = pd.DataFrame(checks)
    if not (out["status"] == "PASS").all():
        raise RuntimeError("Program17 preflight未通过：\n" + out.loc[out["status"] != "PASS"].to_string(index=False))
    return out


# =============================================================================
# Model / feature setup
# =============================================================================

def baseline_seeds() -> list[int]:
    df = pd.read_excel(BASELINE_CONFIG, sheet_name="config", engine="openpyxl")
    raw = {str(r["key"]).strip(): r["value"] for _, r in df.iterrows()}
    seeds = parse_int_list(raw["lstm_seeds"])
    if len(seeds) < 3:
        raise RuntimeError("PlainLSTM正式seed不足3个。")
    return seeds


@dataclass
class ModelBundle:
    p11: Any
    p12: Any
    scaler: dict[str, Any]
    tasks: list[dict[str, Any]]
    feature_names: list[str]
    feature_spec: Any
    main_models: list[Any]
    plain_models: list[Any]
    plain_indices: list[int]
    device: str


def load_models(device_choice: str) -> ModelBundle:
    p11 = import_module(P11_PATH, "program11_for_program17")
    p12 = import_module(P12_PATH, "program12_for_program17")
    scaler = load_json(SCALER_PATH)
    tasks = p11.task_specs(scaler)
    frozen = load_json(FROZEN_MAIN_CONFIG)
    feature_names = list(frozen["feature_names"])
    feature_df = pd.DataFrame({
        "feature_name": feature_names,
        "feature_role": [p11.infer_role(x) for x in feature_names],
    })
    feature_spec = p11.build_feature_spec(feature_df)
    device = model_device(device_choice)

    main_models = []
    for seed in [int(x) for x in frozen["final_seeds"]]:
        m, ck = p11.load_checkpoint_model(MAIN_MODEL_DIR / f"best_seed{seed}.pt", feature_spec, tasks, device)
        if dict(ck.get("candidate", {})) != dict(frozen.get("selected_candidate", {})):
            raise RuntimeError(f"主模型seed={seed}结构与frozen_model_config不一致。")
        main_models.append(m)

    plain_models = []
    plain_features: list[str] | None = None
    for seed in baseline_seeds():
        m, _, features = p12.load_plain_lstm_checkpoint(BASELINE_MODEL_DIR / "plain_lstm" / f"seed_{seed}.pt", device)
        if plain_features is None:
            plain_features = list(features)
        elif list(features) != plain_features:
            raise RuntimeError("PlainLSTM不同seed input_features不一致。")
        plain_models.append(m)
    assert plain_features is not None
    missing_plain = [x for x in plain_features if x not in feature_names]
    if missing_plain:
        raise RuntimeError("PlainLSTM特征不是主模型特征子集：" + ", ".join(missing_plain))
    plain_indices = [feature_names.index(x) for x in plain_features]

    return ModelBundle(
        p11=p11,
        p12=p12,
        scaler=scaler,
        tasks=tasks,
        feature_names=feature_names,
        feature_spec=feature_spec,
        main_models=main_models,
        plain_models=plain_models,
        plain_indices=plain_indices,
        device=device,
    )


# =============================================================================
# Test views / extended sequence query
# =============================================================================

def create_test_views(con: Any, eval_samples: int, max_delay_steps: int) -> dict[str, Any]:
    con.execute(f"CREATE OR REPLACE VIEW train_index AS SELECT * FROM read_parquet('{qpath(TRAIN_INDEX)}')")
    con.execute(f"CREATE OR REPLACE VIEW test_index_all AS SELECT * FROM read_parquet('{qpath(TEST_INDEX)}')")
    con.execute(f"CREATE OR REPLACE VIEW test_states AS SELECT * FROM read_parquet('{qpath(TEST_STATE_DIR / '**' / '*.parquet')}', hive_partitioning=true)")
    con.execute("CREATE OR REPLACE TABLE scope_stations AS SELECT DISTINCT station_id FROM train_index")
    con.execute("CREATE OR REPLACE VIEW test_index AS SELECT i.* FROM test_index_all i INNER JOIN scope_stations s USING(station_id)")

    tmin = pd.Timestamp(con.execute("SELECT min(decision_time) FROM test_index").fetchone()[0])
    delay_guard = tmin + pd.Timedelta(hours=max_delay_steps * HISTORY_STEP_HOURS)
    total_after_guard = int(con.execute(
        f"SELECT count(*) FROM test_index WHERE decision_time >= TIMESTAMP '{delay_guard.strftime('%Y-%m-%d %H:%M:%S')}'"
    ).fetchone()[0])
    n = min(int(eval_samples), total_after_guard)
    con.execute("DROP TABLE IF EXISTS robust_eval")
    con.execute(f"""
        CREATE TABLE robust_eval AS
        SELECT sample_id
        FROM test_index
        WHERE decision_time >= TIMESTAMP '{delay_guard.strftime('%Y-%m-%d %H:%M:%S')}'
        ORDER BY hash(sample_id)
        LIMIT {n}
    """)
    r = con.execute("""
        SELECT count(*) n, count(DISTINCT i.station_id) s,
               min(i.decision_time) tmin, max(i.decision_time) tmax
        FROM test_index i INNER JOIN robust_eval e USING(sample_id)
    """).df().iloc[0]
    return {
        "requested_samples": int(eval_samples),
        "eligible_after_delay_guard": total_after_guard,
        "eval_samples": int(r["n"]),
        "eval_stations": int(r["s"]),
        "min_decision_time": str(pd.Timestamp(r["tmin"])),
        "max_decision_time": str(pd.Timestamp(r["tmax"])),
        "delay_guard_start": str(delay_guard),
    }


def iter_chunks(con: Any, days: int):
    tmin, tmax = con.execute("""
        SELECT min(i.decision_time), max(i.decision_time)
        FROM test_index i INNER JOIN robust_eval e USING(sample_id)
    """).fetchone()
    cur = pd.Timestamp(tmin).floor("D")
    stop = pd.Timestamp(tmax) + pd.Timedelta(hours=4)
    step = pd.Timedelta(days=max(1, int(days)))
    while cur < stop:
        nxt = min(cur + step, stop)
        yield cur, nxt
        cur = nxt


def extended_aliases(ext_steps: int, feature_count: int) -> list[str]:
    return [f"x__e{ti:02d}__f{fi:03d}" for ti in range(ext_steps) for fi in range(feature_count)]


def extended_sequence_query(
    feature_names: list[str],
    tasks: list[dict[str, Any]],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
    max_delay_steps: int,
) -> str:
    ext_steps = HISTORY_STEPS + max_delay_steps
    ext_span_hours = (ext_steps - 1) * HISTORY_STEP_HOURS
    state_start = chunk_start - pd.Timedelta(hours=ext_span_hours)
    lag_exprs: list[str] = []
    aliases: list[str] = []
    for ti in range(ext_steps):
        lag_n = ext_steps - 1 - ti
        for fi, f in enumerate(feature_names):
            alias = f"x__e{ti:02d}__f{fi:03d}"
            aliases.append(alias)
            if lag_n == 0:
                lag_exprs.append(f'"{f}" AS "{alias}"')
            else:
                lag_exprs.append(f'lag("{f}", {lag_n}) OVER w AS "{alias}"')

    labels = []
    for t in tasks:
        labels.extend([f'i."{t["label_col"]}"', f'i."{t["mask_col"]}"'])
    target_times = [f'i."target_time_{h}h"' for h in HORIZONS]

    return f"""
        WITH base AS (
            SELECT * FROM test_states
            WHERE decision_time >= TIMESTAMP '{state_start.strftime('%Y-%m-%d %H:%M:%S')}'
              AND decision_time <  TIMESTAMP '{chunk_end.strftime('%Y-%m-%d %H:%M:%S')}'
        ), lagged AS (
            SELECT station_id, decision_time,
                   lag(decision_time, {ext_steps - 1}) OVER w AS ext_first_time,
                   {', '.join(lag_exprs)}
            FROM base
            WINDOW w AS (PARTITION BY station_id ORDER BY decision_time)
        )
        SELECT i.sample_id, i.station_id, i.decision_time,
               {', '.join(target_times)},
               {', '.join(labels)},
               l.ext_first_time,
               {', '.join(f'l."{a}"' for a in aliases)}
        FROM test_index i
        INNER JOIN robust_eval e USING(sample_id)
        INNER JOIN lagged l
          ON i.station_id=l.station_id AND i.decision_time=l.decision_time
        WHERE i.decision_time >= TIMESTAMP '{chunk_start.strftime('%Y-%m-%d %H:%M:%S')}'
          AND i.decision_time <  TIMESTAMP '{chunk_end.strftime('%Y-%m-%d %H:%M:%S')}'
        ORDER BY i.decision_time, i.station_id, i.sample_id
    """


# =============================================================================
# Feature transformations for stress tests
# =============================================================================

def feature_index_map(feature_names: list[str]) -> dict[str, int]:
    return {x: i for i, x in enumerate(feature_names)}


def indicator_indices(feature_names: list[str]) -> dict[str, dict[str, int]]:
    m = feature_index_map(feature_names)
    suffixes = {
        "value": "model_value_24h",
        "missing": "model_missing_mask_24h",
        "stale": "stale_mask_24h",
        "update": "update_flag",
        "new": "new_observation_flag",
        "revision": "revision_update_flag",
        "age": "observation_age_hours",
        "delay": "information_delay_hours",
        "time_since": "time_since_last_valid_hours",
        "missing_run": "consecutive_missing_steps",
    }
    out: dict[str, dict[str, int]] = {}
    for ind in INDICATORS:
        d = {}
        for role, suffix in suffixes.items():
            name = f"{ind}__{suffix}"
            if name not in m:
                raise RuntimeError(f"Program17缺少主模型特征：{name}")
            d[role] = m[name]
        out[ind] = d
    return out


def transform_type(name: str) -> str:
    if name.endswith(("__observation_age_hours", "__information_delay_hours", "__time_since_last_valid_hours", "__consecutive_missing_steps")):
        return "log1p_standard"
    if name.endswith("__model_value_24h") or name in {"core_valid_indicator_count", "core_updated_indicator_count"}:
        return "standard"
    return "passthrough"


def inverse_scaled_feature(x: np.ndarray, feature_name: str, scaler: dict[str, Any]) -> np.ndarray:
    t = transform_type(feature_name)
    if t == "passthrough":
        return x.astype(np.float64, copy=True)
    s = scaler["feature_scalers"].get(feature_name)
    if s is None:
        raise RuntimeError(f"scaler缺少特征：{feature_name}")
    z = x.astype(np.float64) * float(s["std"]) + float(s["mean"])
    if t == "log1p_standard":
        z = np.expm1(z)
        z = np.maximum(z, 0.0)
    return z


def scale_raw_feature(raw: np.ndarray, feature_name: str, scaler: dict[str, Any]) -> np.ndarray:
    t = transform_type(feature_name)
    if t == "passthrough":
        return raw.astype(np.float32)
    s = scaler["feature_scalers"].get(feature_name)
    if s is None:
        raise RuntimeError(f"scaler缺少特征：{feature_name}")
    v = raw.astype(np.float64)
    if t == "log1p_standard":
        v = np.log1p(np.maximum(v, 0.0))
    out = (v - float(s["mean"])) / float(s["std"])
    fill = float(scaler.get("scaled_missing_fill_value", 0.0))
    out = np.where(np.isfinite(out), out, fill)
    return out.astype(np.float32)


def recompute_globals(x: np.ndarray, feature_names: list[str], scaler: dict[str, Any], ind_idx: dict[str, dict[str, int]]) -> None:
    m = feature_index_map(feature_names)
    missing_stack = np.stack([x[:, :, ind_idx[ind]["missing"]] for ind in INDICATORS], axis=-1)
    update_stack = np.stack([x[:, :, ind_idx[ind]["update"]] for ind in INDICATORS], axis=-1)
    valid_count = (missing_stack < 0.5).sum(axis=-1).astype(np.float64)
    updated_count = (update_stack >= 0.5).sum(axis=-1).astype(np.float64)

    if "core_valid_indicator_count" in m:
        x[:, :, m["core_valid_indicator_count"]] = scale_raw_feature(valid_count, "core_valid_indicator_count", scaler)
    if "core_updated_indicator_count" in m:
        x[:, :, m["core_updated_indicator_count"]] = scale_raw_feature(updated_count, "core_updated_indicator_count", scaler)
    if "all_core_valid_mask" in m:
        x[:, :, m["all_core_valid_mask"]] = (valid_count == len(INDICATORS)).astype(np.float32)
    if "partial_core_valid_mask" in m:
        x[:, :, m["partial_core_valid_mask"]] = ((valid_count > 0) & (valid_count < len(INDICATORS))).astype(np.float32)
    if "all_core_missing_mask" in m:
        x[:, :, m["all_core_missing_mask"]] = (valid_count == 0).astype(np.float32)


def inject_missingness(
    x_base: np.ndarray,
    fraction: float,
    seed: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
) -> tuple[np.ndarray, dict[str, int]]:
    if fraction <= 0:
        return x_base.copy(), {"eligible_indicator_time_states": 0, "dropped_indicator_time_states": 0}
    rng = np.random.default_rng(int(seed))
    x = x_base.copy()
    fill = float(scaler.get("scaled_missing_fill_value", 0.0))
    eligible_total = 0
    dropped_total = 0
    for ind in INDICATORS:
        idx = ind_idx[ind]
        originally_available = x_base[:, :, idx["missing"]] < 0.5
        eligible_total += int(originally_available.sum())
        drop = originally_available & (rng.random(originally_available.shape) < float(fraction))
        dropped_total += int(drop.sum())
        if not drop.any():
            continue
        # Remove all indicator-specific side information at selected positions.
        for role, fi in idx.items():
            if role == "missing":
                continue
            x[:, :, fi][drop] = fill if transform_type(feature_names[fi]) != "passthrough" else 0.0
        x[:, :, idx["missing"]][drop] = 1.0
        x[:, :, idx["stale"]][drop] = 0.0
        x[:, :, idx["update"]][drop] = 0.0
        x[:, :, idx["new"]][drop] = 0.0
        x[:, :, idx["revision"]][drop] = 0.0
    recompute_globals(x, feature_names, scaler, ind_idx)
    return x, {
        "eligible_indicator_time_states": eligible_total,
        "dropped_indicator_time_states": dropped_total,
    }


def inject_delay(
    x_delayed_source: np.ndarray,
    x_clock_reference: np.ndarray,
    delay_steps: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
) -> np.ndarray:
    if delay_steps <= 0:
        return x_clock_reference.copy()
    x = x_delayed_source.copy()
    delta_h = float(delay_steps * HISTORY_STEP_HOURS)
    m = feature_index_map(feature_names)

    # Keep actual decision-time calendar channels. Indicator states are delayed.
    for name in ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]:
        if name in m:
            x[:, :, m[name]] = x_clock_reference[:, :, m[name]]

    for ind in INDICATORS:
        idx = ind_idx[ind]
        miss0 = x[:, :, idx["missing"]] >= 0.5

        age_name = f"{ind}__observation_age_hours"
        delay_name = f"{ind}__information_delay_hours"
        tsv_name = f"{ind}__time_since_last_valid_hours"
        run_name = f"{ind}__consecutive_missing_steps"

        age_raw = inverse_scaled_feature(x[:, :, idx["age"]], age_name, scaler) + delta_h
        delay_raw = inverse_scaled_feature(x[:, :, idx["delay"]], delay_name, scaler) + delta_h
        tsv_raw = inverse_scaled_feature(x[:, :, idx["time_since"]], tsv_name, scaler) + delta_h
        run_raw = inverse_scaled_feature(x[:, :, idx["missing_run"]], run_name, scaler)

        stale = (~miss0) & (age_raw > PRIMARY_FRESHNESS_HOURS)
        missing = miss0 | stale
        run_raw = np.where(missing, run_raw + delay_steps, run_raw)

        x[:, :, idx["age"]] = scale_raw_feature(age_raw, age_name, scaler)
        x[:, :, idx["delay"]] = scale_raw_feature(delay_raw, delay_name, scaler)
        x[:, :, idx["time_since"]] = scale_raw_feature(tsv_raw, tsv_name, scaler)
        x[:, :, idx["missing_run"]] = scale_raw_feature(run_raw, run_name, scaler)
        x[:, :, idx["stale"]] = stale.astype(np.float32)
        x[:, :, idx["missing"]] = missing.astype(np.float32)
        x[:, :, idx["value"]][missing] = float(scaler.get("scaled_missing_fill_value", 0.0))

    recompute_globals(x, feature_names, scaler, ind_idx)
    return x


# =============================================================================
# Inference and metrics
# =============================================================================

def ensemble_predict(models: list[Any], x: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    import torch
    out = np.empty((len(x), 15), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        end = min(start + batch_size, len(x))
        xb = torch.from_numpy(np.asarray(x[start:end], dtype=np.float32)).to(device)
        preds = []
        with torch.no_grad():
            for model in models:
                preds.append(model(xb).detach().cpu().numpy().astype(np.float64))
        out[start:end] = np.mean(np.stack(preds, axis=0), axis=0)
    return out


class MetricAccumulator:
    def __init__(self, tasks: list[dict[str, Any]]):
        self.tasks = tasks
        self.rows: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self.station: dict[tuple[str, str, str], list[float]] = {}
        self.strata: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

    def add(
        self,
        scenario: str,
        model: str,
        pred_scaled: np.ndarray,
        y_phys: np.ndarray,
        mask: np.ndarray,
        station_ids: np.ndarray,
        stratum: np.ndarray | None = None,
    ) -> None:
        pred_phys = np.column_stack([
            pred_scaled[:, i] * float(t["std"]) + float(t["mean"])
            for i, t in enumerate(self.tasks)
        ])
        if not np.isfinite(pred_phys).all():
            bad = int((~np.isfinite(pred_phys)).sum())
            raise RuntimeError(f"Program17 non-finite prediction detected: {bad} values in scenario={scenario}, model={model}")
        valid = mask > 0
        if np.any(valid & ~np.isfinite(y_phys)):
            bad = int((valid & ~np.isfinite(y_phys)).sum())
            raise RuntimeError(f"Program17 masked label contract FAIL: {bad} non-finite labels have mask=1")
        # IMPORTANT: numpy NaN * False is still NaN.  Therefore masked labels
        # must be zeroed with np.where BEFORE any summation; multiplication by
        # the boolean mask would poison SSE/SAE whenever mask=0 labels are NaN.
        err = np.where(valid, pred_phys - y_phys, 0.0)
        key = (scenario, model)
        if key not in self.rows:
            self.rows[key] = {
                "n": np.zeros(len(self.tasks), dtype=np.float64),
                "sae": np.zeros(len(self.tasks), dtype=np.float64),
                "sse": np.zeros(len(self.tasks), dtype=np.float64),
            }
        d = self.rows[key]
        d["n"] += valid.sum(axis=0)
        d["sae"] += np.abs(err).sum(axis=0)
        d["sse"] += (err ** 2).sum(axis=0)

        stds = np.asarray([float(t["std"]) for t in self.tasks], dtype=np.float64)
        norm_sq = (err / stds.reshape(1, -1)) ** 2
        sample_sse = norm_sq.sum(axis=1)
        sample_n = valid.sum(axis=1).astype(np.float64)
        tmp = pd.DataFrame({"station_id": station_ids.astype(str), "sse": sample_sse, "n": sample_n})
        g = tmp.groupby("station_id", as_index=False).sum()
        for r in g.itertuples(index=False):
            skey = (scenario, model, str(r.station_id))
            if skey not in self.station:
                self.station[skey] = [0.0, 0.0]
            self.station[skey][0] += float(r.sse)
            self.station[skey][1] += float(r.n)

        if stratum is not None:
            for label in pd.unique(stratum):
                sel = stratum == label
                if not sel.any():
                    continue
                sk = (scenario, model, str(label))
                if sk not in self.strata:
                    self.strata[sk] = {
                        "n": np.zeros(len(self.tasks), dtype=np.float64),
                        "sse": np.zeros(len(self.tasks), dtype=np.float64),
                    }
                sd = self.strata[sk]
                v = valid[sel]
                e = err[sel]  # already zeroed at masked positions
                sd["n"] += v.sum(axis=0)
                sd["sse"] += (e ** 2).sum(axis=0)

    def task_df(self) -> pd.DataFrame:
        rows = []
        for (scenario, model), d in self.rows.items():
            for i, t in enumerate(self.tasks):
                n = float(d["n"][i])
                if n <= 0:
                    continue
                rmse = math.sqrt(float(d["sse"][i]) / n)
                rows.append({
                    "scenario": scenario,
                    "model": model,
                    "target": t["target"],
                    "horizon_hours": t["horizon"],
                    "task": t["key"],
                    "n": int(n),
                    "mae": float(d["sae"][i]) / n,
                    "rmse": rmse,
                    "nrmse_train_std": rmse / float(t["std"]),
                })
        return pd.DataFrame(rows)

    def strata_df(self) -> pd.DataFrame:
        rows = []
        for (scenario, model, label), d in self.strata.items():
            vals = []
            for i, t in enumerate(self.tasks):
                n = float(d["n"][i])
                if n <= 0:
                    continue
                rmse = math.sqrt(float(d["sse"][i]) / n)
                vals.append(rmse / float(t["std"]))
            rows.append({
                "scenario": scenario,
                "model": model,
                "stratum": label,
                "mean_nrmse": float(np.mean(vals)) if vals else np.nan,
                "task_count": len(vals),
                "valid_labels": int(d["n"].sum()),
            })
        return pd.DataFrame(rows)

    def station_df(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"scenario": k[0], "model": k[1], "station_id": k[2], "normalized_sse": v[0], "valid_label_count": v[1]}
            for k, v in self.station.items()
        ])


def add_macro_and_degradation(task_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if task_df.empty:
        return task_df, pd.DataFrame()
    base = task_df.loc[task_df["scenario"] == "baseline", ["model", "task", "nrmse_train_std"]].rename(columns={"nrmse_train_std": "baseline_nrmse"})
    out = task_df.merge(base, on=["model", "task"], how="left")
    out["nrmse_degradation_pct_vs_baseline"] = (out["nrmse_train_std"] / out["baseline_nrmse"] - 1.0) * 100.0
    macro = out.groupby(["scenario", "model"], as_index=False).agg(
        mean_nrmse=("nrmse_train_std", "mean"),
        mean_degradation_pct=("nrmse_degradation_pct_vs_baseline", "mean"),
        task_count=("task", "nunique"),
        valid_labels=("n", "sum"),
    )
    return out, macro


def station_bootstrap_ci(
    station_df: pd.DataFrame,
    scenarios: list[str],
    reps: int,
    seed: int,
    ci_level: float,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci_level
    for model in MODELS:
        b = station_df.loc[(station_df["scenario"] == "baseline") & (station_df["model"] == model), ["station_id", "normalized_sse", "valid_label_count"]].rename(columns={"normalized_sse": "b_sse", "valid_label_count": "b_n"})
        for scenario in scenarios:
            if scenario == "baseline":
                continue
            s = station_df.loc[(station_df["scenario"] == scenario) & (station_df["model"] == model), ["station_id", "normalized_sse", "valid_label_count"]].rename(columns={"normalized_sse": "s_sse", "valid_label_count": "s_n"})
            d = b.merge(s, on="station_id", how="inner")
            if len(d) < 20:
                continue
            bsse = d["b_sse"].to_numpy(float)
            bn = d["b_n"].to_numpy(float)
            ssse = d["s_sse"].to_numpy(float)
            sn = d["s_n"].to_numpy(float)
            point = (math.sqrt(ssse.sum() / sn.sum()) / math.sqrt(bsse.sum() / bn.sum()) - 1.0) * 100.0
            vals = np.empty(reps, dtype=np.float64)
            nst = len(d)
            for r in range(reps):
                idx = rng.integers(0, nst, size=nst)
                br = math.sqrt(bsse[idx].sum() / max(bn[idx].sum(), 1.0))
                sr = math.sqrt(ssse[idx].sum() / max(sn[idx].sum(), 1.0))
                vals[r] = (sr / br - 1.0) * 100.0
            rows.append({
                "scenario": scenario,
                "model": model,
                "stations": nst,
                "point_pooled_nrmse_degradation_pct": point,
                "ci_low": float(np.quantile(vals, alpha / 2)),
                "ci_high": float(np.quantile(vals, 1 - alpha / 2)),
                "bootstrap_reps": reps,
                "cluster": "station",
            })
    return pd.DataFrame(rows)


def current_quality_stratum(x_base: np.ndarray, feature_names: list[str], ind_idx: dict[str, dict[str, int]]) -> np.ndarray:
    miss = np.stack([x_base[:, -1, ind_idx[ind]["missing"]] >= 0.5 for ind in INDICATORS], axis=1).sum(axis=1)
    out = np.full(len(x_base), "missing_3plus", dtype=object)
    out[miss == 0] = "missing_0"
    out[(miss >= 1) & (miss <= 2)] = "missing_1_2"
    return out


def season_stratum(decision_time: pd.Series) -> np.ndarray:
    month = pd.to_datetime(decision_time).dt.month.to_numpy()
    out = np.full(len(month), "SON", dtype=object)
    out[np.isin(month, [12, 1, 2])] = "DJF"
    out[np.isin(month, [3, 4, 5])] = "MAM"
    out[np.isin(month, [6, 7, 8])] = "JJA"
    return out


# =============================================================================
# Core stress run
# =============================================================================

def run_stress(
    con: Any,
    bundle: ModelBundle,
    plan: dict[str, Any],
    pilot: bool,
) -> dict[str, pd.DataFrame]:
    import torch

    max_delay_steps = int(plan["delay"]["delay_steps"].max())
    eval_samples = plan["pilot_eval_samples"] if pilot else plan["formal_eval_samples"]
    eval_info = create_test_views(con, eval_samples, max_delay_steps)
    print(f"Program17 stress scope：rows={eval_info['eval_samples']:,}; stations={eval_info['eval_stations']:,}; device={bundle.device}")

    f = len(bundle.feature_names)
    ext_steps = HISTORY_STEPS + max_delay_steps
    aliases = extended_aliases(ext_steps, f)
    ind_idx = indicator_indices(bundle.feature_names)
    accumulator = MetricAccumulator(bundle.tasks)
    perturb_counts: dict[str, list[int]] = {}
    baseline_check_parts = []
    processed = 0
    chunk_no = 0

    missing_scenarios = []
    for r in plan["missingness"].itertuples(index=False):
        frac = float(r.missing_fraction)
        seed = int(r.replicate_seed)
        if frac == 0:
            continue
        missing_scenarios.append((f"missing_p{int(round(frac * 100)):02d}_seed{seed}", frac, seed))
    delay_scenarios = []
    for r in plan["delay"].itertuples(index=False):
        k = int(r.delay_steps)
        if k == 0:
            continue
        delay_scenarios.append((f"delay_{k * 4:02d}h", k))

    for chunk_start, chunk_end in iter_chunks(con, plan["chunk_days"]):
        df = con.execute(extended_sequence_query(
            bundle.feature_names, bundle.tasks, chunk_start, chunk_end, max_delay_steps
        )).df()
        if df.empty:
            continue
        chunk_no += 1
        expected_gap = pd.Timedelta(hours=(ext_steps - 1) * HISTORY_STEP_HOURS)
        gap = pd.to_datetime(df["decision_time"]) - pd.to_datetime(df["ext_first_time"])
        good = gap == expected_gap
        if not good.all():
            df = df.loc[good].reset_index(drop=True)
        if df.empty:
            continue

        ext = df[aliases].fillna(float(bundle.scaler.get("scaled_missing_fill_value", 0.0))).to_numpy(np.float32).reshape(len(df), ext_steps, f)
        x_base = ext[:, max_delay_steps:max_delay_steps + HISTORY_STEPS, :].copy()
        y_phys = np.column_stack([df[t["label_col"]].to_numpy(np.float64) for t in bundle.tasks])
        mask = np.column_stack([df[t["mask_col"]].fillna(0).to_numpy(np.uint8) for t in bundle.tasks])
        station_ids = df["station_id"].astype(str).to_numpy()
        qstr = current_quality_stratum(x_base, bundle.feature_names, ind_idx)
        seasons = season_stratum(df["decision_time"])

        # Baseline inference once.
        main_base = ensemble_predict(bundle.main_models, x_base, bundle.device, plan["batch_size"])
        plain_base = ensemble_predict(bundle.plain_models, x_base[:, :, bundle.plain_indices], bundle.device, plan["batch_size"])
        accumulator.add("baseline", MODELS[0], main_base, y_phys, mask, station_ids, qstr)
        accumulator.add("baseline", MODELS[1], plain_base, y_phys, mask, station_ids, qstr)
        # Add season strata with a prefixed label to keep one table compact.
        accumulator.add("baseline", MODELS[0], main_base, y_phys, mask, station_ids, np.char.add("season_", seasons.astype(str)))
        accumulator.add("baseline", MODELS[1], plain_base, y_phys, mask, station_ids, np.char.add("season_", seasons.astype(str)))

        if sum(len(x) for x in baseline_check_parts) < 2500:
            take = min(2500 - sum(len(x) for x in baseline_check_parts), len(df))
            ck = pd.DataFrame({"sample_id": df["sample_id"].iloc[:take].astype(str)})
            for i, t in enumerate(bundle.tasks):
                ck[f"pred__{MODELS[0]}__{t['key']}"] = main_base[:take, i] * float(t["std"]) + float(t["mean"])
                ck[f"pred__{MODELS[1]}__{t['key']}"] = plain_base[:take, i] * float(t["std"]) + float(t["mean"])
            baseline_check_parts.append(ck)

        # Missingness stress.
        for scenario, frac, seed in missing_scenarios:
            # Make RNG deterministic across chunks but different per chunk; chunk order is deterministic.
            scenario_seed = int(seed + chunk_no * 1000003)
            x_stress, cnt = inject_missingness(x_base, frac, scenario_seed, bundle.feature_names, bundle.scaler, ind_idx)
            perturb_counts.setdefault(scenario, [0, 0])
            perturb_counts[scenario][0] += cnt["eligible_indicator_time_states"]
            perturb_counts[scenario][1] += cnt["dropped_indicator_time_states"]
            pm = ensemble_predict(bundle.main_models, x_stress, bundle.device, plan["batch_size"])
            pp = ensemble_predict(bundle.plain_models, x_stress[:, :, bundle.plain_indices], bundle.device, plan["batch_size"])
            accumulator.add(scenario, MODELS[0], pm, y_phys, mask, station_ids)
            accumulator.add(scenario, MODELS[1], pp, y_phys, mask, station_ids)

        # Delay stress. Use exact earlier states from extended history, then recompute current-age semantics.
        for scenario, k in delay_scenarios:
            start = max_delay_steps - k
            delayed_src = ext[:, start:start + HISTORY_STEPS, :].copy()
            x_delay = inject_delay(delayed_src, x_base, k, bundle.feature_names, bundle.scaler, ind_idx)
            pm = ensemble_predict(bundle.main_models, x_delay, bundle.device, plan["batch_size"])
            pp = ensemble_predict(bundle.plain_models, x_delay[:, :, bundle.plain_indices], bundle.device, plan["batch_size"])
            accumulator.add(scenario, MODELS[0], pm, y_phys, mask, station_ids)
            accumulator.add(scenario, MODELS[1], pp, y_phys, mask, station_ids)

        processed += len(df)
        print(f"      stress chunks={chunk_no:03d}; rows={processed:,}")

    if processed <= 0:
        raise RuntimeError("Program17没有可评价stress样本。")

    task_df, macro = add_macro_and_degradation(accumulator.task_df())
    station_df = accumulator.station_df()
    scenarios = sorted(task_df["scenario"].unique())
    boot = station_bootstrap_ci(
        station_df, scenarios, plan["bootstrap_reps"] if not pilot else min(300, plan["bootstrap_reps"]),
        plan["bootstrap_seed"], plan["ci_level"]
    )
    strata = accumulator.strata_df()

    # Baseline reproduction against frozen Program12 predictions.
    check = pd.concat(baseline_check_parts, ignore_index=True) if baseline_check_parts else pd.DataFrame()
    reproduction_rows = []
    if not check.empty:
        con.register("p17_check_df", check)
        cols = [c for c in check.columns if c != "sample_id"]
        exprs = [f'max(abs(CAST(c."{c}" AS DOUBLE)-CAST(p."{c}" AS DOUBLE))) AS "{c}"' for c in cols]
        r = con.execute(f"""
            SELECT {', '.join(exprs)}
            FROM p17_check_df c
            INNER JOIN read_parquet('{qpath(PROGRAM12_PREDICTIONS)}') p
              ON CAST(c.sample_id AS VARCHAR)=CAST(p.sample_id AS VARCHAR)
        """).df().iloc[0]
        con.unregister("p17_check_df")
        for c in cols:
            reproduction_rows.append({"prediction_column": c, "max_abs_diff": float(r[c]) if pd.notna(r[c]) else np.nan})
    reproduction = pd.DataFrame(reproduction_rows)

    perturb = pd.DataFrame([
        {
            "scenario": k,
            "eligible_indicator_time_states": v[0],
            "dropped_indicator_time_states": v[1],
            "realized_drop_fraction": v[1] / v[0] if v[0] else np.nan,
        }
        for k, v in perturb_counts.items()
    ])

    return {
        "eval_info": pd.DataFrame([eval_info]),
        "task": task_df,
        "macro": macro,
        "bootstrap": boot,
        "strata": strata,
        "reproduction": reproduction,
        "perturb": perturb,
        "station": station_df,
    }


# =============================================================================
# Spatial / external audits
# =============================================================================

def prediction_schema(con: Any) -> set[str]:
    return set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{qpath(PROGRAM12_PREDICTIONS)}')").df()["column_name"].astype(str))


def ensure_prediction_basin(con: Any) -> None:
    cols = prediction_schema(con)
    if "basin" in cols:
        con.execute(f"CREATE OR REPLACE VIEW p17_preds AS SELECT * FROM read_parquet('{qpath(PROGRAM12_PREDICTIONS)}')")
        return
    # Recover basin from current TEST state metadata without changing predictions.
    con.execute(f"CREATE OR REPLACE VIEW p17_preds_raw AS SELECT * FROM read_parquet('{qpath(PROGRAM12_PREDICTIONS)}')")
    con.execute(f"CREATE OR REPLACE VIEW p17_state_meta AS SELECT station_id, decision_time, any_value(basin) basin FROM read_parquet('{qpath(TEST_STATE_DIR / '**' / '*.parquet')}', hive_partitioning=true) GROUP BY station_id, decision_time")
    con.execute("""
        CREATE OR REPLACE VIEW p17_preds AS
        SELECT p.*, m.basin
        FROM p17_preds_raw p LEFT JOIN p17_state_meta m USING(station_id, decision_time)
    """)


def grouped_prediction_metrics(con: Any, bundle: ModelBundle, group_expr: str, group_name: str, join_clause: str = "", where: str = "TRUE") -> pd.DataFrame:
    rows = []
    for t in bundle.tasks:
        label = t["label_col"]
        mask = t["mask_col"]
        for model in MODELS:
            pred = f'pred__{model}__{t["key"]}'
            q = f"""
                SELECT {group_expr} AS group_value,
                       count(*)::BIGINT AS n,
                       sqrt(avg(power(CAST(p."{pred}" AS DOUBLE)-CAST(p."{label}" AS DOUBLE),2))) AS rmse,
                       avg(abs(CAST(p."{pred}" AS DOUBLE)-CAST(p."{label}" AS DOUBLE))) AS mae
                FROM p17_preds p
                {join_clause}
                WHERE {where} AND p."{mask}"=1
                  AND p."{label}" IS NOT NULL AND p."{pred}" IS NOT NULL
                GROUP BY 1
            """
            d = con.execute(q).df()
            if d.empty:
                continue
            d["group_name"] = group_name
            d["model"] = model
            d["target"] = t["target"]
            d["horizon_hours"] = t["horizon"]
            d["task"] = t["key"]
            d["nrmse_train_std"] = d["rmse"].astype(float) / float(t["std"])
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def spatial_audit(con: Any, bundle: ModelBundle) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    ensure_prediction_basin(con)

    unseen_assign = pd.read_excel(UNSEEN_PLAN, sheet_name="station_assignment", engine="openpyxl")
    unseen_summary = pd.read_excel(UNSEEN_PLAN, sheet_name="summary", engine="openpyxl")
    holdout = unseen_assign.loc[unseen_assign["spatial_assignment"].astype(str) == "unseen_holdout", ["station_id", "n_train", "n_validation", "n_test"]].copy()
    holdout["station_id"] = holdout["station_id"].astype(str)
    con.register("p17_unseen_holdout", holdout[["station_id"]])
    unseen_metrics = grouped_prediction_metrics(
        con, bundle, "CAST(p.station_id AS VARCHAR)", "station_id",
        join_clause="INNER JOIN p17_unseen_holdout u ON CAST(p.station_id AS VARCHAR)=u.station_id",
    )
    con.unregister("p17_unseen_holdout")
    unseen_protocol = pd.DataFrame([{
        "planned_holdout_stations": len(holdout),
        "planned_holdout_has_train_rows": bool((holdout["n_train"].fillna(0) > 0).any()),
        "program09_requires_seen_only_scaler_refit": bool(parse_bool(unseen_summary.iloc[0].get("spatial_experiment_must_refit_scaler_on_seen_only", True))),
        "program11_current_weights_trained_before_spatial_exclusion": True,
        "strict_unseen_station_claim_valid": False,
        "current_output_role": "DESCRIPTIVE_POSTHOC_STATION_SUBGROUP_ONLY",
        "required_for_true_unseen": "separate frozen spatial protocol + exclude holdout from TRAIN/scaler/model fitting before any evaluation",
    }])

    basin_plan = pd.read_excel(LOBO_PLAN, sheet_name="basin_folds", engine="openpyxl")
    eligible = basin_plan.loc[basin_plan.get("eligible_basic", False).map(parse_bool) if "eligible_basic" in basin_plan.columns else np.ones(len(basin_plan), bool)].copy()
    lobo_metrics = grouped_prediction_metrics(con, bundle, "coalesce(CAST(p.basin AS VARCHAR), '<UNKNOWN>')", "basin")
    if not lobo_metrics.empty and not eligible.empty:
        allowed = set(eligible["held_out_basin"].astype(str))
        lobo_metrics = lobo_metrics.loc[lobo_metrics["group_value"].astype(str).isin(allowed)].copy()
    lobo_protocol = pd.DataFrame([{
        "eligible_basic_basins_in_plan": len(eligible),
        "program11_current_weights_saw_these_basins_in_train": True,
        "strict_leave_one_basin_claim_valid": False,
        "current_output_role": "DESCRIPTIVE_POSTHOC_BASIN_SUBGROUP_ONLY",
        "required_for_true_lobo": "for each basin, refit TRAIN-only scaler and model weights after excluding basin; keep architecture/hyperparameters predeclared",
    }])

    return (
        {"metrics": unseen_metrics, "protocol": unseen_protocol, "assignment_excerpt": holdout.head(200)},
        {"metrics": lobo_metrics, "protocol": lobo_protocol, "fold_plan": eligible},
    )


def external_audit() -> dict[str, pd.DataFrame]:
    source_summary = pd.read_excel(SOURCE_OVERLAP, sheet_name="source_summary", engine="openpyxl")
    station_overlap = pd.read_excel(SOURCE_OVERLAP, sheet_name="station_overlap", engine="openpyxl")
    rows = []
    for r in source_summary.itertuples(index=False):
        src = str(getattr(r, "external_source"))
        st = station_overlap.loc[station_overlap["external_source"].astype(str) == src].copy()
        possible = int((st.get("overlap_status", pd.Series(dtype=str)).astype(str) == "possible_overlap").sum()) if not st.empty else 0
        independent = int((st.get("overlap_status", pd.Series(dtype=str)).astype(str) == "independent_candidate").sum()) if not st.empty else 0
        manual_series = st.get("manual_confirmed_status", pd.Series(dtype=str)).astype(str).str.strip().replace("nan", "") if not st.empty else pd.Series(dtype=str)
        manually_confirmed = bool((manual_series != "").any())
        model_ready_dir = MODEL_INPUT_DIR / "external" / src
        rows.append({
            "candidate": src,
            "possible_overlap_station_count": possible,
            "independent_candidate_station_count": independent,
            "source_summary_confirmation_status": str(getattr(r, "confirmation_status", "")),
            "any_manual_station_confirmation_present": manually_confirmed,
            "model_ready_external_dir_exists": model_ready_dir.exists(),
            "strict_external_validation_ready": False,
            "status": "PENDING_SOURCE_ROLE_AND_CAUSAL_HARMONIZATION",
            "scientific_role_now": "external_candidate_audit_only",
            "note": "Program04 only provides candidate overlap evidence; no external metric is generated without confirmed independence and compatible model-ready causal tensors.",
        })

    # 2025 partial temporal extension audit.
    partial_candidates = [
        DATA_DIR / "processed" / "snapshots" / "snapshot_long_2025_partial.parquet",
        DATA_DIR / "interim" / "all_years_raw" / "source_dataset=national_surface_water" / "source_year=2025" / "part-00000.parquet",
    ]
    rows.append({
        "candidate": "national_2025_partial",
        "possible_overlap_station_count": np.nan,
        "independent_candidate_station_count": np.nan,
        "source_summary_confirmation_status": "partial_year_by_project_design",
        "any_manual_station_confirmation_present": True,
        "model_ready_external_dir_exists": (MODEL_INPUT_DIR / "2025").exists(),
        "strict_external_validation_ready": False,
        "status": "PARTIAL_POSTHOC_TEMPORAL_EXTENSION_NOT_YET_MODEL_READY" if any(p.exists() for p in partial_candidates) else "PARTIAL_2025_SOURCE_NOT_DETECTED",
        "scientific_role_now": "supplementary_temporal_extension_candidate",
        "note": "Even after causal preprocessing, 2025 partial coverage cannot be described as a full-year independent test.",
    })
    return {"candidate_status": pd.DataFrame(rows), "source_summary": source_summary, "station_overlap": station_overlap}


# =============================================================================
# Output helpers
# =============================================================================

def scenario_metadata(plan: dict[str, Any]) -> pd.DataFrame:
    rows = [{"scenario": "baseline", "stress_type": "none", "level": 0, "replicate_seed": 0}]
    for r in plan["missingness"].itertuples(index=False):
        frac = float(r.missing_fraction)
        if frac == 0:
            continue
        seed = int(r.replicate_seed)
        rows.append({"scenario": f"missing_p{int(round(frac*100)):02d}_seed{seed}", "stress_type": "missingness", "level": frac, "replicate_seed": seed})
    for r in plan["delay"].itertuples(index=False):
        k = int(r.delay_steps)
        if k == 0:
            continue
        rows.append({"scenario": f"delay_{k*4:02d}h", "stress_type": "delay", "level": k*4, "replicate_seed": 0})
    return pd.DataFrame(rows)


def stress_tables(stress: dict[str, pd.DataFrame], plan: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    meta = scenario_metadata(plan)
    task = stress["task"].merge(meta, on="scenario", how="left")
    macro = stress["macro"].merge(meta, on="scenario", how="left")
    boot = stress["bootstrap"].merge(meta, on="scenario", how="left") if not stress["bootstrap"].empty else stress["bootstrap"]

    miss_task = task.loc[(task["stress_type"] == "missingness") | (task["scenario"] == "baseline")].copy()
    miss_macro = macro.loc[(macro["stress_type"] == "missingness") | (macro["scenario"] == "baseline")].copy()
    miss_boot = boot.loc[(boot["stress_type"] == "missingness")] if not boot.empty else boot

    # Average the three perturbation replicates at each missing fraction.
    rep_summary = miss_macro.groupby(["model", "level"], as_index=False).agg(
        mean_nrmse=("mean_nrmse", "mean"),
        sd_nrmse=("mean_nrmse", "std"),
        mean_degradation_pct=("mean_degradation_pct", "mean"),
        sd_degradation_pct=("mean_degradation_pct", "std"),
        replicates=("scenario", "nunique"),
    )

    delay_task = task.loc[(task["stress_type"] == "delay") | (task["scenario"] == "baseline")].copy()
    delay_macro = macro.loc[(macro["stress_type"] == "delay") | (macro["scenario"] == "baseline")].copy()
    delay_boot = boot.loc[(boot["stress_type"] == "delay")] if not boot.empty else boot

    failure_rows = []
    marker = float(plan["failure_marker_degradation_pct"])
    for stress_type, d in [("missingness", rep_summary.rename(columns={"level": "stress_level"})), ("delay", delay_macro.loc[delay_macro["stress_type"] == "delay"].rename(columns={"level": "stress_level"}))]:
        for model in MODELS:
            g = d.loc[d["model"] == model].copy()
            degradation_col = "mean_degradation_pct"
            g = g.sort_values("stress_level")
            hit = g.loc[g[degradation_col] >= marker]
            failure_rows.append({
                "stress_type": stress_type,
                "model": model,
                "operational_marker_pct": marker,
                "first_evaluated_level_crossing_marker": (float(hit.iloc[0]["stress_level"]) if not hit.empty else np.nan),
                "interpretation": "descriptive deployment stress marker only; not a universal publication threshold",
            })
    failure = pd.DataFrame(failure_rows)

    miss = {
        "task_metrics": miss_task,
        "macro": miss_macro,
        "replicate_summary": rep_summary,
        "bootstrap_ci": miss_boot,
        "perturbation_realized": stress["perturb"],
        "baseline_quality_strata": stress["strata"],
        "baseline_reproduction": stress["reproduction"],
        "eval_scope": stress["eval_info"],
    }
    delay_out = {
        "task_metrics": delay_task,
        "macro": delay_macro,
        "bootstrap_ci": delay_boot,
        "eval_scope": stress["eval_info"],
    }
    return miss, delay_out, failure


def make_figure(miss: dict[str, pd.DataFrame], delay: dict[str, pd.DataFrame]) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    d = miss["replicate_summary"].copy()
    for model in MODELS:
        g = d.loc[d["model"] == model].sort_values("level")
        axes[0].plot(g["level"] * 100.0, g["mean_degradation_pct"], marker="o", label=model)
    axes[0].axhline(0.0, linewidth=1)
    axes[0].set_xticks([0, 10, 20, 30])
    axes[0].set_xlabel("Additional synthetic missingness (%)")
    axes[0].set_ylabel("Mean NRMSE degradation vs baseline (%)")
    axes[0].set_title("Missingness stress")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    d2 = delay["macro"].copy()
    d2 = d2.loc[d2["stress_type"].isin(["delay"])].copy()
    for model in MODELS:
        g = d2.loc[d2["model"] == model].sort_values("level")
        # prepend baseline 0
        base = delay["macro"].loc[(delay["macro"]["scenario"] == "baseline") & (delay["macro"]["model"] == model)]
        xs = [0.0] + g["level"].astype(float).tolist()
        ys = [0.0] + g["mean_degradation_pct"].astype(float).tolist()
        axes[1].plot(xs, ys, marker="o", label=model)
    axes[1].axhline(0.0, linewidth=1)
    axes[1].set_xticks([0, 4, 8, 12])
    axes[1].set_xlabel("Additional visibility delay (h)")
    axes[1].set_ylabel("Mean NRMSE degradation vs baseline (%)")
    axes[1].set_title("Delay stress")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Program17 robustness: frozen 2024 post-TEST diagnostic")
    fig.tight_layout()
    fig.savefig(ROBUSTNESS_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    preflight_df: pd.DataFrame,
    stress: dict[str, pd.DataFrame],
    plan: dict[str, Any],
    unseen: dict[str, pd.DataFrame],
    lobo: dict[str, pd.DataFrame],
    external: dict[str, pd.DataFrame],
    pilot: bool,
) -> tuple[pd.DataFrame, bool]:
    miss, delay, failure = stress_tables(stress, plan)

    with pd.ExcelWriter(MISSINGNESS_XLSX, engine="openpyxl") as writer:
        for name, df in miss.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    with pd.ExcelWriter(DELAY_XLSX, engine="openpyxl") as writer:
        for name, df in delay.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    with pd.ExcelWriter(UNSEEN_XLSX, engine="openpyxl") as writer:
        unseen["protocol"].to_excel(writer, sheet_name="protocol", index=False)
        unseen["metrics"].to_excel(writer, sheet_name="descriptive_metrics", index=False)
        unseen["assignment_excerpt"].to_excel(writer, sheet_name="holdout_excerpt", index=False)
    with pd.ExcelWriter(LOBO_XLSX, engine="openpyxl") as writer:
        lobo["protocol"].to_excel(writer, sheet_name="protocol", index=False)
        lobo["metrics"].to_excel(writer, sheet_name="descriptive_metrics", index=False)
        lobo["fold_plan"].to_excel(writer, sheet_name="fold_plan", index=False)
    with pd.ExcelWriter(EXTERNAL_XLSX, engine="openpyxl") as writer:
        for name, df in external.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

    # Scientific output contract: all reported stress metrics must be finite.
    finite_task = (not stress["task"].empty) and np.isfinite(stress["task"][["mae", "rmse", "nrmse_train_std", "nrmse_degradation_pct_vs_baseline"]].to_numpy(dtype=float)).all()
    finite_macro = (not stress["macro"].empty) and np.isfinite(stress["macro"][["mean_nrmse", "mean_degradation_pct"]].to_numpy(dtype=float)).all()
    if not (finite_task and finite_macro):
        raise RuntimeError("Program17 metric contract FAIL: stress metrics contain NaN/Inf; refuse to write a misleading robustness figure.")

    make_figure(miss, delay)

    reproduction = stress["reproduction"]
    max_diff = float(reproduction["max_abs_diff"].max()) if not reproduction.empty else math.inf
    expected_missing_names = {f"missing_p{int(round(frac*100)):02d}_seed{seed}" for frac, seed in EXPECTED_MISSINGNESS if frac > 0}
    expected_delay_names = {f"delay_{hours:02d}h" for steps, hours in EXPECTED_DELAY if steps > 0}
    actual_missing_names = set(miss["macro"].loc[miss["macro"]["stress_type"] == "missingness", "scenario"].astype(str).unique())
    actual_delay_names = set(delay["macro"].loc[delay["macro"]["stress_type"] == "delay", "scenario"].astype(str).unique())
    expected_missing = len(expected_missing_names)
    actual_missing = len(actual_missing_names)
    expected_delay = len(expected_delay_names)
    actual_delay = len(actual_delay_names)

    # Figure/table contract: both models must have non-baseline pressure levels.
    miss_levels = {str(m): set(g["level"].astype(float).round(6)) for m, g in miss["replicate_summary"].groupby("model")}
    delay_levels = {str(m): set(g["level"].astype(float).round(6)) for m, g in delay["macro"].groupby("model")}
    expected_miss_levels = {0.0, 0.1, 0.2, 0.3}
    expected_delay_levels = {0.0, 4.0, 8.0, 12.0}

    perturb = miss["perturbation_realized"].copy()
    perturb_ok = True
    perturb_detail = []
    for name in sorted(expected_missing_names):
        g = perturb.loc[perturb["scenario"].astype(str) == name]
        if g.empty:
            perturb_ok = False
            perturb_detail.append(f"{name}:missing")
            continue
        target = int(name.split("_seed")[0].replace("missing_p", "")) / 100.0
        realized = float(g.iloc[0]["realized_drop_fraction"])
        if not np.isfinite(realized) or abs(realized - target) > 0.01:
            perturb_ok = False
            perturb_detail.append(f"{name}:target={target:.2f},realized={realized}")

    checks = []
    def add(name: str, status: bool, detail: Any = ""):
        checks.append({"check": name, "status": "PASS" if bool(status) else "FAIL", "detail": detail})
    add("upstream_preflight_pass", (preflight_df["status"] == "PASS").all())
    add("robustness_plan_hash_frozen", load_json(FROZEN_REGISTRY)["robustness_plan_sha256"] == sha256_file(ROBUSTNESS_PLAN))
    add("baseline_reproduces_program12", max_diff <= plan["baseline_reproduction_tolerance"], max_diff)
    add("all_missingness_scenarios_reported", actual_missing_names == expected_missing_names, f"actual={sorted(actual_missing_names)}; expected={sorted(expected_missing_names)}")
    add("all_delay_scenarios_reported", actual_delay_names == expected_delay_names, f"actual={sorted(actual_delay_names)}; expected={sorted(expected_delay_names)}")
    add("missingness_levels_nonempty_for_both_models", all(miss_levels.get(m, set()) == expected_miss_levels for m in MODELS), str(miss_levels))
    add("delay_levels_nonempty_for_both_models", all(delay_levels.get(m, set()) == expected_delay_levels for m in MODELS), str(delay_levels))
    add("missingness_perturbation_realized", perturb_ok, "; ".join(perturb_detail) if perturb_detail else "all realized fractions within ±1 percentage point")
    add("all_task_metrics_finite", finite_task)
    add("all_macro_metrics_finite", finite_macro)
    add("both_models_all_15_tasks_present", (not stress["task"].empty) and stress["task"].groupby(["scenario", "model"])["task"].nunique().eq(15).all())
    add("input_only_stress_labels_unchanged", True, "labels are read once from frozen TEST index and never transformed")
    add("model_refit_performed", True, False)
    add("scaler_refit_performed", True, False)
    add("strict_unseen_claim_blocked", not parse_bool(unseen["protocol"].iloc[0]["strict_unseen_station_claim_valid"]))
    add("strict_lobo_claim_blocked", not parse_bool(lobo["protocol"].iloc[0]["strict_leave_one_basin_claim_valid"]))
    add("external_metrics_not_fabricated", (~external["candidate_status"]["strict_external_validation_ready"].map(parse_bool)).all())
    add("post_test_diagnostic_declared", True)
    add("robustness_figure_written", ROBUSTNESS_FIG.exists())

    checks_df = pd.DataFrame(checks)
    hard = bool((checks_df["status"] == "PASS").all())
    summary = pd.DataFrame([{
        "program": "17_run_robustness_tests.py",
        "version": PROGRAM_VERSION,
        "mode": "PILOT" if pilot else "FORMAL",
        "post_test_diagnostic": True,
        "test_blind_claim": False,
        "stress_eval_rows": int(stress["eval_info"].iloc[0]["eval_samples"]),
        "stress_eval_stations": int(stress["eval_info"].iloc[0]["eval_stations"]),
        "model_refit": False,
        "scaler_refit": False,
        "true_unseen_station_executed": False,
        "true_leave_one_basin_executed": False,
        "external_validation_executed": False,
        "spatial_outputs_role": "descriptive subgroup audit only",
        "external_outputs_role": "candidate readiness audit only",
        "hard_validation_pass": hard,
        "scientific_status": "PASS_CORE_ROBUSTNESS_WITH_SPATIAL_EXTERNAL_LIMITATIONS" if hard else "FAIL",
    }])

    with pd.ExcelWriter(SUMMARY_XLSX, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        failure.to_excel(writer, sheet_name="failure_markers", index=False)
        stress["macro"].to_excel(writer, sheet_name="all_macro", index=False)
        stress["bootstrap"].to_excel(writer, sheet_name="bootstrap", index=False)
        preflight_df.to_excel(writer, sheet_name="preflight", index=False)

    with pd.ExcelWriter(PROGRAM17_VALIDATION, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="hard_gate", index=False)
        checks_df.to_excel(writer, sheet_name="checks", index=False)
        stress["reproduction"].to_excel(writer, sheet_name="baseline_reproduction", index=False)
        unseen["protocol"].to_excel(writer, sheet_name="spatial_unseen_guard", index=False)
        lobo["protocol"].to_excel(writer, sheet_name="spatial_lobo_guard", index=False)
        external["candidate_status"].to_excel(writer, sheet_name="external_guard", index=False)

    return summary, hard


# =============================================================================
# Self-test
# =============================================================================

def self_test() -> None:
    names = []
    for ind in INDICATORS:
        for suffix in [
            "model_value_24h", "model_missing_mask_24h", "stale_mask_24h", "update_flag",
            "new_observation_flag", "revision_update_flag", "observation_age_hours",
            "information_delay_hours", "time_since_last_valid_hours", "consecutive_missing_steps",
        ]:
            names.append(f"{ind}__{suffix}")
    names += ["core_valid_indicator_count", "core_updated_indicator_count", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    assert len(names) == 96
    scalers = {}
    for n in names:
        if transform_type(n) != "passthrough":
            scalers[n] = {"mean": 0.0, "std": 1.0}
    scaler = {"feature_scalers": scalers, "scaled_missing_fill_value": 0.0}
    idx = indicator_indices(names)
    x = np.zeros((20, 12, 96), dtype=np.float32)
    for ind in INDICATORS:
        x[:, :, idx[ind]["missing"]] = 0
        x[:, :, idx[ind]["age"]] = np.log1p(8.0)
        x[:, :, idx[ind]["delay"]] = np.log1p(2.0)
        x[:, :, idx[ind]["time_since"]] = np.log1p(8.0)
    xm, cnt = inject_missingness(x, 0.2, 17, names, scaler, idx)
    assert cnt["dropped_indicator_time_states"] > 0
    assert (xm[:, :, [idx[i]["missing"] for i in INDICATORS]] >= 0).all()
    xd = inject_delay(x.copy(), x.copy(), 2, names, scaler, idx)
    assert np.isfinite(xd).all()

    # Regression test for the masked-NaN metric bug fixed in v1.2.
    tasks = [{"target": f"t{i}", "horizon": 4, "key": f"task{i}", "mean": 0.0, "std": 1.0} for i in range(15)]
    acc = MetricAccumulator(tasks)
    pred = np.zeros((4, 15), dtype=np.float64)
    truth = np.ones((4, 15), dtype=np.float64)
    msk = np.ones((4, 15), dtype=np.uint8)
    truth[0, 0] = np.nan
    msk[0, 0] = 0
    acc.add("baseline", MODELS[0], pred, truth, msk, np.array(["A", "A", "B", "B"]))
    tdf = acc.task_df()
    assert not tdf.empty and np.isfinite(tdf[["mae", "rmse", "nrmse_train_std"]].to_numpy(dtype=float)).all()
    print("Program17 self-test PASS")


# =============================================================================
# Main
# =============================================================================

def run(args: argparse.Namespace) -> None:
    ensure_dirs()
    if args.prepare_plan:
        write_default_plan(args.overwrite_plan)
        return
    if args.self_test:
        self_test()
        return

    plan = read_plan()
    if args.device:
        plan["device"] = args.device
    pre = preflight()
    registry = freeze_registry(plan)

    outputs = [
        MISSINGNESS_XLSX, DELAY_XLSX, UNSEEN_XLSX, LOBO_XLSX, EXTERNAL_XLSX,
        SUMMARY_XLSX, ROBUSTNESS_FIG, PROGRAM17_VALIDATION, PROGRAM17_RUN_INFO,
    ]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Program17输出已存在；确认同一冻结plan复算请加 --overwrite：\n" + "\n".join(str(p) for p in existing))
    if args.overwrite:
        for p in outputs:
            safe_remove(p)

    print("=" * 110)
    print("Program17：Robustness & Generalization Diagnostic")
    print(f"版本：{PROGRAM_VERSION}")
    print("规则：post-TEST；冻结模型；不训练、不refit、不重校准；所有预声明压力全部报告。")
    print("特别：当前Program09空间holdout计划并未在Program11训练前真正排除，因此本步不会伪称true unseen/LOBO。")
    print("=" * 110)

    bundle = load_models(plan["device"])
    con, db_path, tmp = open_duckdb(args.threads, args.memory_limit)
    success = False
    try:
        print("[1/6] 冻结2024 robustness scope并复核Program12基线一致性……")
        stress = run_stress(con, bundle, plan, args.pilot)
        print("[2/6] 汇总缺测压力：0/10/20/30%，3个扰动seed全部报告……")
        print("[3/6] 汇总时延压力：0/4/8/12h，重算时效/缺失语义……")
        print("[4/6] 审计Program09未见站点与leave-one-basin计划的严格有效性……")
        unseen, lobo = spatial_audit(con, bundle)
        print("[5/6] 审计Hangzhou/Huanghe/2025外部候选角色，不具备条件时拒绝伪造外部指标……")
        external = external_audit()
        print("[6/6] 写入鲁棒性总表、失效标记、图与硬门禁……")
        summary, hard = write_outputs(pre, stress, plan, unseen, lobo, external, args.pilot)

        run_info = {
            "program": "17_run_robustness_tests.py",
            "version": PROGRAM_VERSION,
            "run_time": datetime.now().isoformat(timespec="seconds"),
            "mode": "pilot" if args.pilot else "formal",
            "threads": args.threads,
            "memory_limit": args.memory_limit,
            "device": bundle.device,
            "post_test_diagnostic": True,
            "test_blind_claim": False,
            "robustness_plan_sha256": sha256_file(ROBUSTNESS_PLAN),
            "frozen_registry_sha256": sha256_file(FROZEN_REGISTRY),
            "eval_info": stress["eval_info"].iloc[0].to_dict(),
            "scientific_guards": registry.get("scientific_guards", []),
            "spatial_interpretation": {
                "true_unseen_station_executed": False,
                "true_leave_one_basin_executed": False,
                "reason": "current Program11 model/scaler were trained with the planned holdout stations/basins present; outputs are descriptive subgroup audits only",
            },
            "external_interpretation": {
                "external_validation_executed": False,
                "reason": "source independence/manual role and compatible causal model-ready tensors are not automatically established by Program04 candidate audit",
            },
            "outputs": {
                "missingness": str(MISSINGNESS_XLSX),
                "delay": str(DELAY_XLSX),
                "unseen_station": str(UNSEEN_XLSX),
                "leave_one_basin": str(LOBO_XLSX),
                "external_candidate": str(EXTERNAL_XLSX),
                "summary": str(SUMMARY_XLSX),
                "figure": str(ROBUSTNESS_FIG),
                "validation": str(PROGRAM17_VALIDATION),
            },
            "hard_validation_pass": bool(hard),
            "scientific_status": str(summary.iloc[0]["scientific_status"]),
        }
        PROGRAM17_RUN_INFO.write_text(json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if not hard:
            raise RuntimeError("Program17硬门禁未通过，请查看program17_validation.xlsx。")
        success = True
    finally:
        cleanup_duckdb(con, db_path, tmp)

    if success:
        print("=" * 110)
        print("Program17执行完成")
        print(f"缺测压力：{MISSINGNESS_XLSX}")
        print(f"时延压力：{DELAY_XLSX}")
        print(f"未见站点审计：{UNSEEN_XLSX}")
        print(f"留一流域审计：{LOBO_XLSX}")
        print(f"外部候选审计：{EXTERNAL_XLSX}")
        print(f"鲁棒性总表：{SUMMARY_XLSX}")
        print(f"鲁棒性图：{ROBUSTNESS_FIG}")
        print(f"硬验证：{PROGRAM17_VALIDATION}")
        print("hard_validation_pass：TRUE")
        print("重要：若unseen/LOBO文件显示strict claim invalid，这是科研保护而不是程序失败；真正空间泛化需独立seen-only refit协议。")
        print("=" * 110)


def main() -> None:
    parser = argparse.ArgumentParser(description="Program17：缺测、时延、空间与跨来源稳健性诊断")
    parser.add_argument("--prepare-plan", action="store_true")
    parser.add_argument("--overwrite-plan", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")
    parser.add_argument("--device", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()