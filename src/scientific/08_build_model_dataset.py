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
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# =============================================================================
# 程序08：构建未缩放多时域监督学习数据集
# 文件：08_build_model_dataset.py
#
# 科研定位
# -----------------------------------------------------------------------------
# Program07/07B 已经建立并验证：
#
#   1) causal online panel：
#        每个 decision_time 只包含当时真正可见的信息；
#
#   2) revision-as-of：
#        revision 新版本只有在 revision_time 之后才能改变在线状态；
#
#   3) freshness：
#        observed != fresh。
#        Program07B 表明 24 h 可作为主新鲜度阈值，
#        12/48/72 h 用于敏感性分析。
#
# Program08 的核心任务不是“把表导出成CSV”，而是：
#
#   A. 构建不缩放的逐时刻模型状态；
#   B. 用 sample_index 定义 12 步历史窗口；
#   C. 绑定未来 4/12/24 h 的真实回归标签；
#   D. 明确 label_mask；
#   E. 保留 freshness / age / delay / missing / revision 信息；
#   F. 不在本程序做标准化，不制造风险标签；
#   G. 不把 stale value 当作主模型当前测量值。
#   H. 为 DO / NH3-N / TP / CODMn / TN 五个候选目标都生成标签证据；
#      Program08不在PILOT阶段提前排除TN，最终目标由全量样本证据决定。
#
# 历史输入统一表述：
#   “4h分辨率连续12步历史状态序列，包含当前decision_time”
#   即 t-44h, t-40h, ..., t，共12步，首尾实际跨度44h。
#
# -----------------------------------------------------------------------------
# 重要工程设计：零复制滑动窗口（zero-copy window indexing）
# -----------------------------------------------------------------------------
# 原始方案若把 12 步窗口完整复制到每个样本，会把 1200 万级状态数据
# 膨胀约 12 倍，存储与I/O代价巨大。
#
# 因此本程序采用：
#
#   data/model_dataset/unscaled_samples/
#       -> 按 year/month 分片保存“未缩放逐时刻状态”
#
#   sample_index_all.parquet
#       -> 每个样本保存 input_start / input_end / 未来标签
#
# 模型加载时按 station_id + decision_time 从状态分片提取连续12步。
# 这在数学上等价于物化窗口，但避免12倍重复存储，并且更容易追溯。
#
# -----------------------------------------------------------------------------
# 标签定义
# -----------------------------------------------------------------------------
# 标签不是 Program07 的在线 last-known value。
#
# 回归标签使用 Program06 unique_observations 中：
#
#   event_time == target_time
#   final_quality_flag == valid
#   final_value
#
# 即“事后最终稳定的真实观测值”作为监督标签。
#
# final_value 只允许作为未来监督标签，绝不作为历史输入。
# =============================================================================


PROJECT_ROOT = _ems_work_root() / '.'

ONLINE_PANEL_PATH = (
    _ems_work_root() / 'data/processed/online_panel/online_panel_4h.parquet'
)

UNIQUE_OBS_PATH = (
    _ems_work_root() / 'data/processed/observations/unique_observations.parquet'
)

REVISION_PATH = (
    _ems_work_root() / 'data/processed/observations/observation_revision_history.parquet'
)

CONFIG_DIR = _ems_work_root() / 'data/configs'
MODEL_DATASET_DIR = _ems_work_root() / 'data/model_dataset'

MODEL_TASK_CONFIG_PATH = _ems_work_root() / 'data/configs/model_task_config.xlsx'
FEATURE_DICTIONARY_PATH = _ems_work_root() / 'data/configs/feature_dictionary.xlsx'

TABLE_DIR = _ems_work_root() / 'data/outputs/tables'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program08_duckdb'

PROGRAM_VERSION = "program08_v1.3_2026-08-08"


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

DEFAULT_TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
]

DEFAULT_HORIZONS = [4, 12, 24]
DEFAULT_FRESHNESS = [12, 24, 48, 72]


# =============================================================================
# 基础工具
# =============================================================================

def ensure_dirs() -> None:
    for p in [
        CONFIG_DIR,
        MODEL_DATASET_DIR,
        TABLE_DIR,
        LOG_DIR,
        AUDIT_DIR,
        TEMP_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip().lower() in {
        "1", "true", "yes", "y", "是", "纳入", "include",
    }


def split_semicolon_ints(value: Any) -> list[int]:
    return [
        int(float(x.strip()))
        for x in str(value).split(";")
        if x.strip()
    ]


def split_semicolon_strings(value: Any) -> list[str]:
    return [
        x.strip()
        for x in str(value).split(";")
        if x.strip()
    ]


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
            "程序08需要DuckDB。请运行：python -m pip install duckdb"
        ) from exc

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads = {max(1, int(threads))}")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{qpath(temp_directory)}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def sql_timestamp(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def quote_sql_strings(values: list[str]) -> str:
    return ", ".join(
        "'" + v.replace("'", "''") + "'"
        for v in values
    )


# =============================================================================
# 输出路径
# =============================================================================

def output_paths(pilot: bool) -> dict[str, Path]:
    if pilot:
        root = MODEL_DATASET_DIR / "pilot"
        prefix = "program08_pilot"
    else:
        root = MODEL_DATASET_DIR
        prefix = "program08"

    return {
        "root": root,
        "state_dir": root / "unscaled_samples",
        "sample_index_parquet": root / "sample_index_all.parquet",
        "sample_index_csv": root / "sample_index_all.csv",
        "target_selection": (
            TABLE_DIR
            / (
                "target_selection_table_pilot.xlsx"
                if pilot
                else "target_selection_table.xlsx"
            )
        ),
        "sample_count": (
            TABLE_DIR
            / (
                "sample_count_by_target_horizon_pilot.xlsx"
                if pilot
                else "sample_count_by_target_horizon.xlsx"
            )
        ),
        "timeline_audit": (
            LOG_DIR
            / (
                "sample_timeline_audit_pilot.xlsx"
                if pilot
                else "sample_timeline_audit.xlsx"
            )
        ),
        "validation": (
            LOG_DIR
            / (
                "program08_validation_pilot.xlsx"
                if pilot
                else "program08_validation.xlsx"
            )
        ),
        "run_info": (
            AUDIT_DIR
            / (
                "program08_run_info_pilot.json"
                if pilot
                else "program08_run_info.json"
            )
        ),
        "manifest": root / "unscaled_samples_manifest.csv",
    }


# =============================================================================
# 输入检查
# =============================================================================

def validate_inputs() -> None:
    missing = []
    for p in [
        ONLINE_PANEL_PATH,
        UNIQUE_OBS_PATH,
        REVISION_PATH,
    ]:
        if not p.exists():
            missing.append(str(p))

    if missing:
        raise FileNotFoundError(
            "程序08缺少必要输入：\n"
            + "\n".join(missing)
        )


def create_views(con: Any) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW panel AS
        SELECT *
        FROM read_parquet('{qpath(ONLINE_PANEL_PATH)}')
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW unique_obs AS
        SELECT *
        FROM read_parquet('{qpath(UNIQUE_OBS_PATH)}')
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW revisions AS
        SELECT *
        FROM read_parquet('{qpath(REVISION_PATH)}')
        """
    )


# =============================================================================
# 配置与特征字典
# =============================================================================

def default_feature_dictionary() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for indicator in INDICATORS:
        specs = [
            (
                "raw_causal_value",
                "float",
                0,
                "Program07 causally available last-known value; trace/robustness only.",
            ),
            (
                "model_value_24h",
                "float",
                1,
                "Primary numeric value; NaN unless observed and age<=24h.",
            ),
            (
                "observed_mask",
                "uint8",
                1,
                "Program07 current causal state has a valid numeric value.",
            ),
            (
                "source_missing_mask",
                "uint8",
                1,
                "Program07 current state missing/invalid mask.",
            ),
            (
                "fresh_mask_12h",
                "uint8",
                0,
                "Sensitivity freshness mask.",
            ),
            (
                "fresh_mask_24h",
                "uint8",
                1,
                "Primary freshness mask.",
            ),
            (
                "fresh_mask_48h",
                "uint8",
                0,
                "Sensitivity freshness mask.",
            ),
            (
                "fresh_mask_72h",
                "uint8",
                0,
                "Sensitivity freshness mask.",
            ),
            (
                "stale_mask_24h",
                "uint8",
                1,
                "Observed causal state exists but age>24h.",
            ),
            (
                "model_missing_mask_24h",
                "uint8",
                1,
                "1 when primary 24h model_value is unavailable.",
            ),
            (
                "update_flag",
                "uint8",
                1,
                "Any online state update since previous decision point.",
            ),
            (
                "new_observation_flag",
                "uint8",
                1,
                "Update is a newly observed event_time.",
            ),
            (
                "revision_update_flag",
                "uint8",
                1,
                "Update is a revision of the same observation.",
            ),
            (
                "observation_age_hours",
                "float",
                1,
                "Decision time minus event_time; explicit state aging.",
            ),
            (
                "information_delay_hours",
                "float",
                1,
                "Delay from event_time to the version becoming causally visible.",
            ),
            (
                "time_since_last_valid_hours",
                "float",
                1,
                "Time since latest valid event_time.",
            ),
            (
                "consecutive_missing_steps",
                "int",
                1,
                "Consecutive decision steps without a currently valid source state.",
            ),
            (
                "missing_run_left_censored",
                "uint8",
                1,
                "Missing run started before the station's available panel scope.",
            ),
        ]

        for suffix, dtype, include, description in specs:
            rows.append({
                "feature_name": f"{indicator}__{suffix}",
                "indicator": indicator,
                "feature_group": "indicator_dynamic",
                "dtype": dtype,
                "main_model_include": include,
                "scaling_in_program08": "none",
                "description": description,
            })

    global_features = [
        (
            "core_valid_indicator_count",
            "int",
            1,
            "Number of indicators with a causally available valid current state.",
        ),
        (
            "core_updated_indicator_count",
            "int",
            1,
            "Number of indicators updated at this decision point.",
        ),
        (
            "all_core_valid_mask",
            "uint8",
            1,
            "All 9 current causal source states are valid.",
        ),
        (
            "partial_core_valid_mask",
            "uint8",
            1,
            "Some but not all current causal source states are valid.",
        ),
        (
            "all_core_missing_mask",
            "uint8",
            1,
            "No core indicator has a valid current causal source state.",
        ),
        (
            "hour_sin",
            "float",
            1,
            "Cyclic hour-of-day encoding.",
        ),
        (
            "hour_cos",
            "float",
            1,
            "Cyclic hour-of-day encoding.",
        ),
        (
            "doy_sin",
            "float",
            1,
            "Cyclic day-of-year encoding.",
        ),
        (
            "doy_cos",
            "float",
            1,
            "Cyclic day-of-year encoding.",
        ),
    ]

    for name, dtype, include, description in global_features:
        rows.append({
            "feature_name": name,
            "indicator": "",
            "feature_group": "global_dynamic",
            "dtype": dtype,
            "main_model_include": include,
            "scaling_in_program08": "none",
            "description": description,
        })

    return pd.DataFrame(rows)


def write_default_configs(overwrite: bool) -> None:
    if (
        MODEL_TASK_CONFIG_PATH.exists()
        and FEATURE_DICTIONARY_PATH.exists()
        and not overwrite
    ):
        return

    config_rows = [
        {
            "key": "interval_hours",
            "value": 4,
            "notes": "必须与Program07 online_panel_4h一致。",
        },
        {
            "key": "history_steps",
            "value": 12,
            "notes": (
                "4h分辨率连续12步历史状态序列，包含decision_time本身。"
            ),
        },
        {
            "key": "history_interval_hours",
            "value": 4,
            "notes": (
                "相邻历史状态间隔4h；与Program07决策网格一致。"
            ),
        },
        {
            "key": "history_elapsed_span_hours",
            "value": 44,
            "notes": (
                "12个状态点从t-44h到t，首尾实际跨度44h；"
                "论文统一表述为“4h分辨率连续12步历史状态序列”，"
                "不再称作48h实际覆盖窗口。"
            ),
        },
        {
            "key": "window_includes_decision_time",
            "value": 1,
            "notes": (
                "输入序列为t-44h,t-40h,...,t，共12步；"
                "不使用decision_time之后的信息。"
            ),
        },
        {
            "key": "forecast_horizons_hours",
            "value": "4;12;24",
            "notes": "分别对应未来1/3/6个4h步。",
        },
        {
            "key": "primary_freshness_hours",
            "value": 24,
            "notes": (
                "Program07B数据驱动主阈值；"
                "stale值保留追溯但主model_value置NaN。"
            ),
        },
        {
            "key": "sensitivity_freshness_hours",
            "value": "12;48;72",
            "notes": "Program17用于新鲜度敏感性实验。",
        },
        {
            "key": "label_quality_flags",
            "value": "valid",
            "notes": (
                "主回归标签仅使用最终稳定且quality_flag=valid的真实观测。"
            ),
        },
        {
            "key": "sample_requires_any_label",
            "value": 1,
            "notes": (
                "至少一个 target×horizon 标签可用才写入训练样本索引；"
                "不删除异步输入行。"
            ),
        },
        {
            "key": "main_start",
            "value": "2022-01-01 00:00:00",
            "notes": "主分析起点。",
        },
        {
            "key": "main_end",
            "value": "2024-12-31 20:00:00",
            "notes": "主分析终点。",
        },
        {
            "key": "pilot_station_count",
            "value": 20,
            "notes": "小样本阶段确定性选取20站。",
        },
        {
            "key": "pilot_start",
            "value": "2022-01-01 00:00:00",
            "notes": "小样本起点。",
        },
        {
            "key": "pilot_end",
            "value": "2022-03-31 20:00:00",
            "notes": "连续3个月小样本终点。",
        },
        {
            "key": "audit_sample_count",
            "value": 10,
            "notes": "至少5个，默认10个逐时刻人工审计样本。",
        },
    ]

    target_rows = []

    # Program08只负责构建“候选目标标签与证据”，不在这里最终锁死论文目标。
    # 五个候选目标都生成+4/+12/+24h标签，便于正式全量后比较。
    # 原四个目标仍标记为 main_target_default=1；
    # TN标记为候选但默认不进入主模型，最终由全量证据再决定。
    for indicator in [
        "dissolved_oxygen",
        "ammonia_nitrogen",
        "total_phosphorus",
        "permanganate_index",
    ]:
        target_rows.append({
            "indicator": indicator,
            "include": 1,
            "main_target_default": 1,
            "role": "candidate_target_default_main",
            "reason": (
                "Prespecified main candidate from project design; "
                "Program08 builds full label evidence before final model selection."
            ),
        })

    target_rows.append({
        "indicator": "total_nitrogen",
        "include": 1,
        "main_target_default": 0,
        "role": "candidate_target_evidence_only",
        "reason": (
            "Added in v1.2 for unbiased target-availability comparison because "
            "Program06/06B/07B show revision/freshness behavior comparable to "
            "CODMn/NH3-N/TP. Final inclusion is deferred to full-data evidence."
        ),
    })

    target_rows.extend([
        {
            "indicator": "water_temperature",
            "include": 0,
            "main_target_default": 0,
            "role": "input_only_default",
            "reason": "Retained as input; not a default regression target.",
        },
        {
            "indicator": "ph",
            "include": 0,
            "main_target_default": 0,
            "role": "input_only_default",
            "reason": "Retained as input; not a default regression target.",
        },
        {
            "indicator": "conductivity",
            "include": 0,
            "main_target_default": 0,
            "role": "input_only_default",
            "reason": "Retained as input; not a default regression target.",
        },
        {
            "indicator": "turbidity",
            "include": 0,
            "main_target_default": 0,
            "role": "input_only_default",
            "reason": "Retained as input; not a default regression target.",
        },
    ])

    notes = pd.DataFrame([
        {
            "item": "input freshness",
            "description": (
                "主模型数值使用24h fresh mask；"
                "12/48/72h只作为敏感性mask保留。"
            ),
        },
        {
            "item": "stale values",
            "description": (
                "stale raw causal value不删除，但主model_value置NaN；"
                "age/stale mask继续作为输入。"
            ),
        },
        {
            "item": "labels",
            "description": (
                "future label来自Program06最终稳定真实观测，"
                "仅作为监督目标，不进入历史输入。"
            ),
        },
        {
            "item": "history sequence",
            "description": (
                "4h分辨率连续12步，包含当前decision_time；"
                "实际首尾跨度44h。论文不再称作48h实际覆盖窗口。"
            ),
        },
        {
            "item": "candidate targets",
            "description": (
                "Program08 v1.2为DO/NH3-N/TP/CODMn/TN五个候选目标生成标签；"
                "原四目标仍是默认主模型候选，TN仅用于全量证据比较，"
                "最终目标在Program09前根据全量样本量/年份/站点覆盖决定。"
            ),
        },
        {
            "item": "window storage",
            "description": (
                "采用逐时刻状态分片+sample_index的零复制窗口索引，"
                "避免12倍数据复制。"
            ),
        },
    ])

    with pd.ExcelWriter(
        MODEL_TASK_CONFIG_PATH,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame(config_rows).to_excel(
            writer,
            sheet_name="config",
            index=False,
        )
        pd.DataFrame(target_rows).to_excel(
            writer,
            sheet_name="targets",
            index=False,
        )
        notes.to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )

    feature_df = default_feature_dictionary()

    feature_notes = pd.DataFrame([
        {
            "rule": "main_model_include=1",
            "meaning": "Program09/10主模型默认纳入。",
        },
        {
            "rule": "main_model_include=0",
            "meaning": (
                "保留用于追溯或敏感性分析，不默认进入主模型。"
            ),
        },
        {
            "rule": "scaling_in_program08=none",
            "meaning": "Program08禁止标准化；Program09才拟合scaler。",
        },
    ])

    with pd.ExcelWriter(
        FEATURE_DICTIONARY_PATH,
        engine="openpyxl",
    ) as writer:
        feature_df.to_excel(
            writer,
            sheet_name="features",
            index=False,
        )
        feature_notes.to_excel(
            writer,
            sheet_name="rules",
            index=False,
        )


def read_config() -> dict[str, Any]:
    if not MODEL_TASK_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"缺少 {MODEL_TASK_CONFIG_PATH}，请先运行 --prepare-config。"
        )

    if not FEATURE_DICTIONARY_PATH.exists():
        raise FileNotFoundError(
            f"缺少 {FEATURE_DICTIONARY_PATH}，请先运行 --prepare-config。"
        )

    config_df = pd.read_excel(
        MODEL_TASK_CONFIG_PATH,
        sheet_name="config",
        engine="openpyxl",
    )

    target_df = pd.read_excel(
        MODEL_TASK_CONFIG_PATH,
        sheet_name="targets",
        engine="openpyxl",
    )

    values = {}
    for _, row in config_df.iterrows():
        key = str(row["key"]).strip()
        if key and key.lower() != "nan":
            values[key] = row["value"]

    targets = (
        target_df.loc[
            target_df["include"].map(parse_bool),
            "indicator",
        ]
        .astype(str)
        .tolist()
    )

    if "main_target_default" in target_df.columns:
        main_targets = (
            target_df.loc[
                target_df["main_target_default"].map(parse_bool),
                "indicator",
            ]
            .astype(str)
            .tolist()
        )
    else:
        # 向后兼容旧配置：若无该列，则当前include目标都视作默认主目标。
        main_targets = list(targets)

    invalid_targets = [
        t for t in targets
        if t not in INDICATORS
    ]
    if invalid_targets:
        raise RuntimeError(
            f"targets配置包含未知指标：{invalid_targets}"
        )

    if not targets:
        raise RuntimeError("targets配置中没有 include=1 的目标。")

    interval = int(float(values.get("interval_hours", 4)))
    history_steps = int(float(values.get("history_steps", 12)))
    history_interval_hours = int(
        float(values.get("history_interval_hours", interval))
    )
    configured_span = int(
        float(
            values.get(
                "history_elapsed_span_hours",
                interval * (history_steps - 1),
            )
        )
    )
    calculated_span = interval * (history_steps - 1)

    if history_interval_hours != interval:
        raise RuntimeError(
            "history_interval_hours必须与Program07决策间隔一致。"
        )

    if configured_span != calculated_span:
        raise RuntimeError(
            "history_elapsed_span_hours与history_steps/interval_hours不一致："
            f"配置={configured_span}h，计算={calculated_span}h。"
        )

    horizons = split_semicolon_ints(
        values.get("forecast_horizons_hours", "4;12;24")
    )

    primary_freshness = int(
        float(values.get("primary_freshness_hours", 24))
    )
    sensitivity = split_semicolon_ints(
        values.get(
            "sensitivity_freshness_hours",
            "12;48;72",
        )
    )

    all_freshness = sorted(
        set([primary_freshness] + sensitivity)
    )

    if interval != 4:
        raise RuntimeError(
            "当前输入是 online_panel_4h.parquet，"
            "Program08要求 interval_hours=4。"
        )

    if history_steps <= 1:
        raise RuntimeError("history_steps必须>1。")

    if any(h <= 0 for h in horizons):
        raise RuntimeError("forecast horizon必须为正数。")

    if any(h % interval != 0 for h in horizons):
        raise RuntimeError(
            "所有forecast horizon必须是4h决策间隔的整数倍。"
        )

    return {
        "interval_hours": interval,
        "history_steps": history_steps,
        "history_interval_hours": history_interval_hours,
        "history_elapsed_span_hours": calculated_span,
        "window_includes_decision_time": parse_bool(
            values.get("window_includes_decision_time", 1)
        ),
        "horizons": horizons,
        "primary_freshness": primary_freshness,
        "freshness_thresholds": all_freshness,
        "label_quality_flags": split_semicolon_strings(
            values.get("label_quality_flags", "valid")
        ),
        "sample_requires_any_label": parse_bool(
            values.get("sample_requires_any_label", 1)
        ),
        "main_start": pd.Timestamp(
            values.get("main_start", "2022-01-01 00:00:00")
        ),
        "main_end": pd.Timestamp(
            values.get("main_end", "2024-12-31 20:00:00")
        ),
        "pilot_station_count": int(
            float(values.get("pilot_station_count", 20))
        ),
        "pilot_start": pd.Timestamp(
            values.get("pilot_start", "2022-01-01 00:00:00")
        ),
        "pilot_end": pd.Timestamp(
            values.get("pilot_end", "2022-03-31 20:00:00")
        ),
        "audit_sample_count": max(
            5,
            int(float(values.get("audit_sample_count", 10))),
        ),
        "targets": targets,
        "main_targets": main_targets,
    }


# =============================================================================
# 运行范围
# =============================================================================

def build_scope(
    con: Any,
    cfg: dict[str, Any],
    pilot: bool,
) -> dict[str, Any]:
    if pilot:
        start = cfg["pilot_start"]
        end = cfg["pilot_end"]
        station_count = cfg["pilot_station_count"]

        con.execute("DROP TABLE IF EXISTS scope_stations")
        con.execute(
            f"""
            CREATE TABLE scope_stations AS
            SELECT station_id
            FROM (
                SELECT DISTINCT station_id
                FROM panel
                WHERE decision_time >= TIMESTAMP '{sql_timestamp(start)}'
                  AND decision_time <= TIMESTAMP '{sql_timestamp(end)}'
            )
            ORDER BY hash(station_id)
            LIMIT {station_count}
            """
        )
    else:
        start = cfg["main_start"]
        end = cfg["main_end"]

        con.execute("DROP TABLE IF EXISTS scope_stations")
        con.execute(
            """
            CREATE TABLE scope_stations AS
            SELECT DISTINCT station_id
            FROM panel
            """
        )

    station_count_actual = int(
        con.execute(
            "SELECT COUNT(*) FROM scope_stations"
        ).fetchone()[0]
    )

    panel_rows = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM panel p
            INNER JOIN scope_stations s
                ON p.station_id=s.station_id
            WHERE p.decision_time >= TIMESTAMP '{sql_timestamp(start)}'
              AND p.decision_time <= TIMESTAMP '{sql_timestamp(end)}'
            """
        ).fetchone()[0]
    )

    return {
        "start": start,
        "end": end,
        "stations": station_count_actual,
        "panel_rows": panel_rows,
    }


# =============================================================================
# 未缩放逐时刻状态
# =============================================================================

def state_select_sql(
    cfg: dict[str, Any],
    scope: dict[str, Any],
) -> str:
    primary = cfg["primary_freshness"]
    fresh_thresholds = cfg["freshness_thresholds"]

    cols = [
        "p.station_id",
        "p.province",
        "p.basin",
        "p.section_name",
        "p.decision_time",
        "CAST(EXTRACT(YEAR FROM p.decision_time) AS INTEGER) AS decision_year",
        "CAST(EXTRACT(MONTH FROM p.decision_time) AS INTEGER) AS decision_month",
        "p.core_valid_indicator_count",
        "p.core_updated_indicator_count",
        (
            "CASE WHEN p.panel_station_status='all_core_valid' "
            "THEN 1 ELSE 0 END::UTINYINT AS all_core_valid_mask"
        ),
        (
            "CASE WHEN p.panel_station_status='partial_core_valid' "
            "THEN 1 ELSE 0 END::UTINYINT AS partial_core_valid_mask"
        ),
        (
            "CASE WHEN p.panel_station_status='all_core_missing' "
            "THEN 1 ELSE 0 END::UTINYINT AS all_core_missing_mask"
        ),
        (
            "sin(2*pi()*EXTRACT(HOUR FROM p.decision_time)/24.0) "
            "AS hour_sin"
        ),
        (
            "cos(2*pi()*EXTRACT(HOUR FROM p.decision_time)/24.0) "
            "AS hour_cos"
        ),
        (
            "sin(2*pi()*(EXTRACT(DOY FROM p.decision_time)-1)/365.25) "
            "AS doy_sin"
        ),
        (
            "cos(2*pi()*(EXTRACT(DOY FROM p.decision_time)-1)/365.25) "
            "AS doy_cos"
        ),
    ]

    for indicator in INDICATORS:
        src = indicator

        cols.append(
            f'p."{src}__value" '
            f'AS "{indicator}__raw_causal_value"'
        )

        cols.append(
            f"""
            CASE
                WHEN p."{src}__observed_mask"=1
                 AND p."{src}__observation_age_hours" <= {primary}
                THEN p."{src}__value"
                ELSE NULL
            END AS "{indicator}__model_value_{primary}h"
            """
        )

        cols.append(
            f'p."{src}__observed_mask" '
            f'AS "{indicator}__observed_mask"'
        )

        cols.append(
            f'p."{src}__missing_mask" '
            f'AS "{indicator}__source_missing_mask"'
        )

        for h in fresh_thresholds:
            cols.append(
                f"""
                CASE
                    WHEN p."{src}__observed_mask"=1
                     AND p."{src}__observation_age_hours" <= {h}
                    THEN 1 ELSE 0
                END::UTINYINT
                AS "{indicator}__fresh_mask_{h}h"
                """
            )

        cols.append(
            f"""
            CASE
                WHEN p."{src}__observed_mask"=1
                 AND p."{src}__observation_age_hours" > {primary}
                THEN 1 ELSE 0
            END::UTINYINT
            AS "{indicator}__stale_mask_{primary}h"
            """
        )

        cols.append(
            f"""
            CASE
                WHEN p."{src}__observed_mask"=1
                 AND p."{src}__observation_age_hours" <= {primary}
                THEN 0 ELSE 1
            END::UTINYINT
            AS "{indicator}__model_missing_mask_{primary}h"
            """
        )

        passthrough = [
            "update_flag",
            "new_observation_flag",
            "revision_update_flag",
            "observation_age_hours",
            "information_delay_hours",
            "time_since_last_valid_hours",
            "consecutive_missing_steps",
            "missing_run_left_censored",
        ]

        for suffix in passthrough:
            cols.append(
                f'p."{src}__{suffix}" '
                f'AS "{indicator}__{suffix}"'
            )

    return f"""
    SELECT
        {", ".join(cols)}
    FROM panel p
    INNER JOIN scope_stations s
        ON p.station_id=s.station_id
    WHERE
        p.decision_time >= TIMESTAMP '{sql_timestamp(scope["start"])}'
        AND p.decision_time <= TIMESTAMP '{sql_timestamp(scope["end"])}'
    """


def build_state_shards(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
    paths: dict[str, Path],
    overwrite: bool,
) -> dict[str, Any]:
    print("[1/10] 构建24h主新鲜度+12/48/72h敏感性未缩放状态……")

    state_dir = paths["state_dir"]

    if state_dir.exists():
        if overwrite:
            safe_remove(state_dir)
        else:
            raise FileExistsError(
                f"未缩放状态目录已存在：{state_dir}"
            )

    state_dir.mkdir(parents=True, exist_ok=True)

    query = state_select_sql(
        cfg,
        scope,
    )

    # DuckDB写CSV不支持ENCODING选项；默认输出UTF-8。
    con.execute(
        f"""
        COPY (
            {query}
        )
        TO '{qpath(state_dir)}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            PARTITION_BY (decision_year, decision_month)
        )
        """
    )

    state_glob = qpath(state_dir / "**" / "*.parquet")

    row_count = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet(
                '{state_glob}',
                hive_partitioning=true
            )
            """
        ).fetchone()[0]
    )

    files = sorted(
        state_dir.rglob("*.parquet")
    )

    manifest_rows = []
    for p in files:
        try:
            import pyarrow.parquet as pq
            rows = pq.ParquetFile(p).metadata.num_rows
        except Exception:
            rows = None

        manifest_rows.append({
            "relative_path": str(
                p.relative_to(paths["root"])
            ),
            "rows": rows,
            "size_bytes": p.stat().st_size,
        })

    pd.DataFrame(manifest_rows).to_csv(
        paths["manifest"],
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "state_rows": row_count,
        "state_files": len(files),
        "state_glob": state_glob,
    }


# =============================================================================
# 标签真值
# =============================================================================

def build_label_truth(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
) -> dict[str, Any]:
    print("[2/10] 构建未来真实标签真值表……")

    targets = cfg["targets"]
    quality_sql = quote_sql_strings(
        cfg["label_quality_flags"]
    )

    max_h = max(cfg["horizons"])
    label_start = scope["start"] + pd.Timedelta(
        hours=min(cfg["horizons"])
    )
    label_end = scope["end"] + pd.Timedelta(
        hours=max_h
    )

    duplicate_keys = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT
                    u.station_id,
                    u.indicator,
                    u.event_time,
                    COUNT(*) AS n
                FROM unique_obs u
                INNER JOIN scope_stations s
                    ON u.station_id=s.station_id
                WHERE
                    u.indicator IN ({quote_sql_strings(targets)})
                    AND u.event_time >= TIMESTAMP '{sql_timestamp(label_start)}'
                    AND u.event_time <= TIMESTAMP '{sql_timestamp(label_end)}'
                GROUP BY
                    u.station_id,
                    u.indicator,
                    u.event_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )

    if duplicate_keys != 0:
        raise RuntimeError(
            "标签真值出现 station_id+indicator+event_time 重复："
            f"{duplicate_keys}"
        )

    value_exprs = []
    for target in targets:
        value_exprs.append(
            f"""
            max(
                CASE
                    WHEN u.indicator='{target}'
                     AND u.final_quality_flag IN ({quality_sql})
                     AND u.final_value IS NOT NULL
                    THEN u.final_value
                END
            ) AS "{target}__label"
            """
        )

    con.execute(
        "DROP TABLE IF EXISTS label_truth_wide"
    )

    con.execute(
        f"""
        CREATE TABLE label_truth_wide AS
        SELECT
            u.station_id,
            u.event_time,
            {", ".join(value_exprs)}
        FROM unique_obs u
        INNER JOIN scope_stations s
            ON u.station_id=s.station_id
        WHERE
            u.indicator IN ({quote_sql_strings(targets)})
            AND u.event_time >= TIMESTAMP '{sql_timestamp(label_start)}'
            AND u.event_time <= TIMESTAMP '{sql_timestamp(label_end)}'
        GROUP BY u.station_id, u.event_time
        """
    )

    truth_rows = int(
        con.execute(
            "SELECT COUNT(*) FROM label_truth_wide"
        ).fetchone()[0]
    )

    return {
        "label_truth_rows": truth_rows,
        "duplicate_label_keys": duplicate_keys,
        "label_start": label_start,
        "label_end": label_end,
    }


# =============================================================================
# 样本窗口索引
# =============================================================================

def build_sample_index(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
    paths: dict[str, Path],
    overwrite: bool,
) -> dict[str, Any]:
    print("[3/10] 建立连续12步历史窗口与4/12/24h标签……")

    out_path = paths["sample_index_parquet"]
    if out_path.exists():
        if overwrite:
            out_path.unlink()
        else:
            raise FileExistsError(
                f"样本索引已存在：{out_path}"
            )

    interval_h = cfg["interval_hours"]
    steps = cfg["history_steps"]
    history_span_h = interval_h * (steps - 1)
    max_h = max(cfg["horizons"])

    latest_decision = scope["end"] - pd.Timedelta(
        hours=max_h
    )

    con.execute(
        "DROP TABLE IF EXISTS eligible_windows"
    )

    con.execute(
        f"""
        CREATE TABLE eligible_windows AS
        WITH seq AS (
            SELECT
                p.station_id,
                p.decision_time,
                lag(
                    p.decision_time,
                    {steps - 1}
                ) OVER (
                    PARTITION BY p.station_id
                    ORDER BY p.decision_time
                ) AS start_time_candidate
            FROM panel p
            INNER JOIN scope_stations s
                ON p.station_id=s.station_id
            WHERE
                p.decision_time >= TIMESTAMP '{sql_timestamp(scope["start"])}'
                AND p.decision_time <= TIMESTAMP '{sql_timestamp(scope["end"])}'
        )
        SELECT
            station_id,
            decision_time,
            start_time_candidate AS input_start,
            decision_time AS input_end
        FROM seq
        WHERE
            start_time_candidate
                = decision_time - INTERVAL '{history_span_h} hours'
            AND decision_time <= TIMESTAMP '{sql_timestamp(latest_decision)}'
        """
    )

    potential_windows = int(
        con.execute(
            "SELECT COUNT(*) FROM eligible_windows"
        ).fetchone()[0]
    )

    joins = []
    select_cols = [
        (
            "'SMP_' || substr("
            "md5(w.station_id || '|' || "
            "strftime(w.decision_time, '%Y-%m-%d %H:%M:%S')),"
            "1,20) AS sample_id"
        ),
        "w.station_id",
        "w.decision_time",
        "w.input_start",
        "w.input_end",
        f"{steps}::INTEGER AS history_steps",
        f"{interval_h}::INTEGER AS history_interval_hours",
        f"{history_span_h}::INTEGER AS history_elapsed_span_hours",
        "CAST(EXTRACT(YEAR FROM w.decision_time) AS INTEGER) AS decision_year",
        "CAST(EXTRACT(MONTH FROM w.decision_time) AS INTEGER) AS decision_month",
    ]

    label_mask_exprs = []

    for horizon in cfg["horizons"]:
        alias = f"l{horizon}"
        joins.append(
            f"""
            LEFT JOIN label_truth_wide {alias}
                ON w.station_id={alias}.station_id
               AND {alias}.event_time
                    = w.decision_time + INTERVAL '{horizon} hours'
            """
        )

        select_cols.append(
            f"""
            w.decision_time + INTERVAL '{horizon} hours'
            AS target_time_{horizon}h
            """
        )

        for target in cfg["targets"]:
            label_col = (
                f"{target}__label_{horizon}h"
            )
            mask_col = (
                f"{target}__label_mask_{horizon}h"
            )

            select_cols.append(
                f'{alias}."{target}__label" AS "{label_col}"'
            )
            select_cols.append(
                f"""
                CASE
                    WHEN {alias}."{target}__label" IS NOT NULL
                    THEN 1 ELSE 0
                END::UTINYINT
                AS "{mask_col}"
                """
            )
            label_mask_exprs.append(
                f"""
                CASE
                    WHEN {alias}."{target}__label" IS NOT NULL
                    THEN 1 ELSE 0
                END
                """
            )

    any_label_expr = " + ".join(
        f"({x})"
        for x in label_mask_exprs
    )

    inner_query = f"""
        SELECT
            {", ".join(select_cols)},
            ({any_label_expr})::INTEGER
                AS label_available_count
        FROM eligible_windows w
        {" ".join(joins)}
    """

    if cfg["sample_requires_any_label"]:
        final_query = f"""
            SELECT *
            FROM (
                {inner_query}
            ) q
            WHERE label_available_count > 0
            ORDER BY station_id, decision_time
        """
    else:
        final_query = f"""
            SELECT *
            FROM (
                {inner_query}
            ) q
            ORDER BY station_id, decision_time
        """

    con.execute(
        f"""
        COPY (
            {final_query}
        )
        TO '{qpath(out_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    retained_samples = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{qpath(out_path)}')
            """
        ).fetchone()[0]
    )

    return {
        "potential_windows": potential_windows,
        "retained_samples": retained_samples,
        "history_span_hours": history_span_h,
        "latest_decision_time": latest_decision,
    }


def write_slim_csv_index(
    con: Any,
    cfg: dict[str, Any],
    paths: dict[str, Path],
    overwrite: bool,
    skip_csv: bool,
) -> None:
    print("[4/10] 输出样本索引CSV……")

    if skip_csv:
        print("      --skip-csv-index 已启用，跳过大体量CSV。")
        return

    out = paths["sample_index_csv"]
    if out.exists():
        if overwrite:
            out.unlink()
        else:
            raise FileExistsError(
                f"CSV样本索引已存在：{out}"
            )

    cols = [
        "sample_id",
        "station_id",
        "decision_time",
        "input_start",
        "input_end",
        "history_steps",
        "history_interval_hours",
        "history_elapsed_span_hours",
        "decision_year",
        "decision_month",
    ]

    cols.extend(
        f"target_time_{h}h"
        for h in cfg["horizons"]
    )
    cols.append("label_available_count")

    select_sql = ", ".join(
        f'"{c}"'
        for c in cols
    )

    con.execute(
        f"""
        COPY (
            SELECT {select_sql}
            FROM read_parquet(
                '{qpath(paths["sample_index_parquet"])}'
            )
        )
        TO '{qpath(out)}'
        (
            HEADER,
            DELIMITER ','
        )
        """
    )


# =============================================================================
# 目标/样本统计
# =============================================================================

def build_count_tables(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
    paths: dict[str, Path],
    sample_stats: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("[5/10] 汇总不同目标/时域/年份/站点样本量……")
    print("      v1.3优化：单次扫描样本索引，先按station+year聚合15个任务。")

    index_path = qpath(
        paths["sample_index_parquet"]
    )

    task_specs = []
    aggregate_exprs = []

    for target in cfg["targets"]:
        for horizon in cfg["horizons"]:
            mask_col = (
                f"{target}__label_mask_{horizon}h"
            )
            alias = (
                f"m__{target}__{horizon}h"
            )
            task_specs.append(
                {
                    "target": target,
                    "horizon_hours": int(horizon),
                    "mask_alias": alias,
                }
            )
            aggregate_exprs.append(
                f'sum("{mask_col}")::BIGINT AS "{alias}"'
            )

    # 只对千万级sample_index做一次重扫描。
    station_year = con.execute(
        f"""
        SELECT
            station_id,
            decision_year,
            count(*)::BIGINT AS retained_sample_rows,
            {", ".join(aggregate_exprs)}
        FROM read_parquet('{index_path}')
        GROUP BY station_id, decision_year
        ORDER BY station_id, decision_year
        """
    ).df()

    if station_year.empty:
        raise RuntimeError(
            "Program08没有可用于样本量汇总的记录。"
        )

    potential = int(
        sample_stats["potential_windows"]
    )

    overall_rows = []
    year_rows = []
    station_rows = []

    total_retained = int(
        station_year["retained_sample_rows"].sum()
    )

    for spec in task_specs:
        target = spec["target"]
        horizon = spec["horizon_hours"]
        mask_alias = spec["mask_alias"]

        labels_total = int(
            station_year[mask_alias].fillna(0).sum()
        )
        stations_total = int(
            station_year.groupby("station_id")[mask_alias]
            .sum()
            .gt(0)
            .sum()
        )

        overall_rows.append(
            {
                "target": target,
                "horizon_hours": horizon,
                "retained_sample_rows": total_retained,
                "label_available_samples": labels_total,
                "stations_with_labels": stations_total,
                "potential_complete_windows": potential,
                "label_availability_vs_potential_rate": (
                    labels_total / max(1, potential)
                ),
            }
        )

        for year, g in station_year.groupby(
            "decision_year",
            sort=True,
        ):
            year_rows.append(
                {
                    "decision_year": int(year),
                    "target": target,
                    "horizon_hours": horizon,
                    "retained_sample_rows": int(
                        g["retained_sample_rows"].sum()
                    ),
                    "label_available_samples": int(
                        g[mask_alias].fillna(0).sum()
                    ),
                    "stations_with_labels": int(
                        g.groupby("station_id")[mask_alias]
                        .sum()
                        .gt(0)
                        .sum()
                    ),
                }
            )

        for station_id, g in station_year.groupby(
            "station_id",
            sort=False,
        ):
            station_rows.append(
                {
                    "station_id": station_id,
                    "target": target,
                    "horizon_hours": horizon,
                    "retained_sample_rows": int(
                        g["retained_sample_rows"].sum()
                    ),
                    "label_available_samples": int(
                        g[mask_alias].fillna(0).sum()
                    ),
                }
            )

    overall = pd.DataFrame(overall_rows)
    by_year = pd.DataFrame(year_rows)
    by_station = pd.DataFrame(station_rows)

    with pd.ExcelWriter(
        paths["sample_count"],
        engine="openpyxl",
    ) as writer:
        overall.to_excel(
            writer,
            sheet_name="overall",
            index=False,
        )
        by_year.to_excel(
            writer,
            sheet_name="by_year",
            index=False,
        )
        by_station.to_excel(
            writer,
            sheet_name="by_station",
            index=False,
        )

    print(
        f"      station-year聚合行数={len(station_year):,}；"
        f"任务数={len(task_specs)}；"
        f"retained={total_retained:,}"
    )

    return overall, by_year, by_station


def build_target_selection_table(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
    paths: dict[str, Path],
    overall_counts: pd.DataFrame,
) -> pd.DataFrame:
    print("[6/10] 生成目标选择证据表……")
    print("      v1.3优化：freshness/observation/revision均采用一次聚合扫描。")

    primary = cfg["primary_freshness"]

    fresh_exprs = []
    for indicator in INDICATORS:
        fresh_exprs.append(
            f"""
            avg(
                CASE
                    WHEN p."{indicator}__observed_mask"=1
                     AND p."{indicator}__observation_age_hours" <= {primary}
                    THEN 1.0 ELSE 0.0
                END
            ) AS "{indicator}"
            """
        )

    fresh_row = con.execute(
        f"""
        SELECT
            {", ".join(fresh_exprs)}
        FROM panel p
        INNER JOIN scope_stations s
            ON p.station_id=s.station_id
        WHERE
            p.decision_time >= TIMESTAMP '{sql_timestamp(scope["start"])}'
            AND p.decision_time <= TIMESTAMP '{sql_timestamp(scope["end"])}'
        """
    ).df().iloc[0].to_dict()

    obs_df = con.execute(
        f"""
        SELECT
            u.indicator,
            count(*)::BIGINT AS unique_observations_in_scope
        FROM unique_obs u
        INNER JOIN scope_stations s
            ON u.station_id=s.station_id
        WHERE
            u.indicator IN ({quote_sql_strings(INDICATORS)})
            AND u.event_time >= TIMESTAMP '{sql_timestamp(scope["start"])}'
            AND u.event_time <= TIMESTAMP '{sql_timestamp(scope["end"])}'
        GROUP BY u.indicator
        """
    ).df()

    rev_df = con.execute(
        f"""
        SELECT
            r.indicator,
            count(*)::BIGINT AS revision_events_in_scope
        FROM revisions r
        INNER JOIN scope_stations s
            ON r.station_id=s.station_id
        WHERE
            r.indicator IN ({quote_sql_strings(INDICATORS)})
            AND r.event_time >= TIMESTAMP '{sql_timestamp(scope["start"])}'
            AND r.event_time <= TIMESTAMP '{sql_timestamp(scope["end"])}'
        GROUP BY r.indicator
        """
    ).df()

    obs_map = dict(
        zip(
            obs_df["indicator"],
            obs_df["unique_observations_in_scope"],
        )
    )
    rev_map = dict(
        zip(
            rev_df["indicator"],
            rev_df["revision_events_in_scope"],
        )
    )

    rows = []

    for indicator in INDICATORS:
        obs_count = int(obs_map.get(indicator, 0))
        revision_count = int(rev_map.get(indicator, 0))
        fresh24 = float(
            fresh_row.get(indicator, 0.0) or 0.0
        )

        row = {
            "indicator": indicator,
            "candidate_target": int(
                indicator in cfg["targets"]
            ),
            "main_target_default": int(
                indicator in cfg["main_targets"]
            ),
            "fresh_24h_panel_rate": fresh24,
            "unique_observations_in_scope": obs_count,
            "revision_events_in_scope": revision_count,
            "revision_events_per_unique_observation": (
                float(revision_count) / obs_count
                if obs_count
                else math.nan
            ),
        }

        if indicator in cfg["targets"]:
            subset = overall_counts.loc[
                overall_counts["target"].eq(indicator)
            ]

            for horizon in cfg["horizons"]:
                hrow = subset.loc[
                    subset["horizon_hours"].eq(horizon)
                ]
                if not hrow.empty:
                    row[
                        f"label_available_{horizon}h"
                    ] = int(
                        hrow.iloc[0][
                            "label_available_samples"
                        ]
                    )
                    row[
                        f"label_rate_vs_potential_{horizon}h"
                    ] = float(
                        hrow.iloc[0][
                            "label_availability_vs_potential_rate"
                        ]
                    )

        rows.append(row)

    target_df = pd.DataFrame(rows)

    notes = pd.DataFrame([
        {
            "rule": "candidate_target",
            "meaning": (
                "Program08为该指标生成完整未来标签与样本证据；"
                "并不等于最终论文一定采用。"
            ),
        },
        {
            "rule": "main_target_default",
            "meaning": (
                "当前默认主模型候选。v1.3中TN为candidate_target=1但"
                "main_target_default=0，待正式全量证据后再决定。"
            ),
        },
        {
            "rule": "fresh_24h_panel_rate",
            "meaning": (
                "输入端24h新鲜状态覆盖率，不等于标签可用率。"
            ),
        },
        {
            "rule": "label",
            "meaning": (
                "标签必须在未来target_time存在精确event_time真实观测，"
                "且final_quality_flag=valid。"
            ),
        },
    ])

    with pd.ExcelWriter(
        paths["target_selection"],
        engine="openpyxl",
    ) as writer:
        target_df.to_excel(
            writer,
            sheet_name="target_evidence",
            index=False,
        )
        notes.to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )

    return target_df


# =============================================================================
# 人工时间线审计
# =============================================================================

def build_timeline_audit(
    con: Any,
    cfg: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, Any]:
    print("[7/10] 导出至少5个完整样本逐时刻人工核查……")

    n = cfg["audit_sample_count"]

    samples = con.execute(
        f"""
        SELECT *
        FROM read_parquet(
            '{qpath(paths["sample_index_parquet"])}'
        )
        ORDER BY hash(
            sample_id,
            station_id,
            decision_time
        )
        LIMIT {n}
        """
    ).df()

    if samples.empty:
        raise RuntimeError(
            "没有可用于人工审计的样本。"
        )

    con.register(
        "audit_samples_df",
        samples[
            [
                "sample_id",
                "station_id",
                "input_start",
                "input_end",
                "decision_time",
            ]
        ],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE audit_samples AS
        SELECT * FROM audit_samples_df
        """
    )

    timeline_select = [
        "a.sample_id",
        "p.station_id",
        "p.decision_time AS input_time",
    ]

    # 人工审计重点展示4个默认/实际目标的输入状态；
    # 若用户修改目标，也按当前配置动态输出。
    for indicator in cfg["targets"]:
        timeline_select.extend([
            f'p."{indicator}__value" '
            f'AS "{indicator}__raw_causal_value"',
            f'p."{indicator}__observed_mask" '
            f'AS "{indicator}__observed_mask"',
            f'p."{indicator}__observation_age_hours" '
            f'AS "{indicator}__age_hours"',
            (
                f'CASE WHEN p."{indicator}__observed_mask"=1 '
                f'AND p."{indicator}__observation_age_hours"'
                f' <= {cfg["primary_freshness"]} '
                f'THEN 1 ELSE 0 END '
                f'AS "{indicator}__fresh24"'
            ),
            f'p."{indicator}__update_flag" '
            f'AS "{indicator}__update"',
            f'p."{indicator}__revision_update_flag" '
            f'AS "{indicator}__revision"',
        ])

    timeline = con.execute(
        f"""
        SELECT
            {", ".join(timeline_select)}
        FROM audit_samples a
        INNER JOIN panel p
            ON a.station_id=p.station_id
           AND p.decision_time >= a.input_start
           AND p.decision_time <= a.input_end
        ORDER BY a.sample_id, p.decision_time
        """
    ).df()

    timeline_count = (
        timeline.groupby("sample_id")
        .size()
        .reset_index(name="input_steps_found")
    )

    sample_summary = samples.merge(
        timeline_count,
        on="sample_id",
        how="left",
    )

    # 标签源追溯：只对少量审计样本展开成长表。
    label_request_rows = []

    for _, row in samples.iterrows():
        for target in cfg["targets"]:
            for h in cfg["horizons"]:
                label_request_rows.append({
                    "sample_id": row["sample_id"],
                    "station_id": row["station_id"],
                    "target": target,
                    "horizon_hours": h,
                    "target_time": row[
                        f"target_time_{h}h"
                    ],
                    "sample_index_label_value": row[
                        f"{target}__label_{h}h"
                    ],
                    "sample_index_label_mask": row[
                        f"{target}__label_mask_{h}h"
                    ],
                })

    label_request_df = pd.DataFrame(
        label_request_rows
    )

    con.register(
        "label_request_df",
        label_request_df,
    )

    label_trace = con.execute(
        """
        SELECT
            r.sample_id,
            r.station_id,
            r.target,
            r.horizon_hours,
            r.target_time,
            r.sample_index_label_value,
            r.sample_index_label_mask,
            u.observation_key AS label_observation_key,
            u.event_time AS label_event_time,
            u.first_seen_time AS label_first_seen_time,
            u.final_value AS label_final_value,
            u.final_quality_flag AS label_final_quality_flag,
            u.last_source_file AS label_last_source_file
        FROM label_request_df r
        LEFT JOIN unique_obs u
            ON r.station_id=u.station_id
           AND r.target=u.indicator
           AND r.target_time=u.event_time
        ORDER BY
            r.sample_id,
            r.horizon_hours,
            r.target
        """
    ).df()

    with pd.ExcelWriter(
        paths["timeline_audit"],
        engine="openpyxl",
    ) as writer:
        sample_summary.to_excel(
            writer,
            sheet_name="sample_summary",
            index=False,
        )
        timeline.to_excel(
            writer,
            sheet_name="input_timeline",
            index=False,
        )
        label_trace.to_excel(
            writer,
            sheet_name="label_trace",
            index=False,
        )

    complete_samples = int(
        (
            sample_summary["input_steps_found"]
            == cfg["history_steps"]
        ).sum()
    )

    return {
        "audit_samples": len(sample_summary),
        "audit_complete_samples": complete_samples,
    }


# =============================================================================
# 验证
# =============================================================================

def validate_program08(
    con: Any,
    cfg: dict[str, Any],
    scope: dict[str, Any],
    paths: dict[str, Path],
    state_stats: dict[str, Any],
    label_stats: dict[str, Any],
    sample_stats: dict[str, Any],
    audit_stats: dict[str, Any],
) -> pd.DataFrame:
    print("[8/10] 执行Program08硬性窗口/标签验证……")

    index_path = qpath(
        paths["sample_index_parquet"]
    )
    state_glob = state_stats["state_glob"]

    sample_rows = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{index_path}')
            """
        ).fetchone()[0]
    )

    unique_sample_ids = int(
        con.execute(
            f"""
            SELECT COUNT(DISTINCT sample_id)
            FROM read_parquet('{index_path}')
            """
        ).fetchone()[0]
    )

    interval_h = cfg["interval_hours"]
    steps = cfg["history_steps"]
    expected_span = interval_h * (steps - 1)

    window_time_error = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{index_path}')
            WHERE
                input_end <> decision_time
                OR input_start
                   <> decision_time - INTERVAL '{expected_span} hours'
                OR history_steps <> {steps}
                OR history_interval_hours <> {interval_h}
                OR history_elapsed_span_hours <> {expected_span}
            """
        ).fetchone()[0]
    )

    target_time_error_exprs = []
    for h in cfg["horizons"]:
        target_time_error_exprs.append(
            f"""
            target_time_{h}h
            <> decision_time + INTERVAL '{h} hours'
            """
        )

    target_time_errors = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{index_path}')
            WHERE {" OR ".join(target_time_error_exprs)}
            """
        ).fetchone()[0]
    )

    label_mask_mismatch_exprs = []
    for target in cfg["targets"]:
        for h in cfg["horizons"]:
            label_col = f"{target}__label_{h}h"
            mask_col = f"{target}__label_mask_{h}h"
            label_mask_mismatch_exprs.append(
                f"""
                (
                    ("{mask_col}"=1 AND "{label_col}" IS NULL)
                    OR
                    ("{mask_col}"=0 AND "{label_col}" IS NOT NULL)
                )
                """
            )

    label_mask_mismatch = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{index_path}')
            WHERE {" OR ".join(label_mask_mismatch_exprs)}
            """
        ).fetchone()[0]
    )

    primary = cfg["primary_freshness"]

    freshness_error_terms = []
    for indicator in INDICATORS:
        freshness_error_terms.append(
            f"""
            CASE
                WHEN
                    (
                        "{indicator}__fresh_mask_{primary}h"=1
                        AND (
                            "{indicator}__observed_mask"<>1
                            OR "{indicator}__observation_age_hours" > {primary}
                            OR "{indicator}__model_value_{primary}h" IS NULL
                        )
                    )
                    OR
                    (
                        "{indicator}__model_value_{primary}h" IS NOT NULL
                        AND "{indicator}__fresh_mask_{primary}h"<>1
                    )
                THEN 1 ELSE 0
            END
            """
        )

    freshness_errors = int(
        con.execute(
            f"""
            SELECT
                COALESCE(
                    sum(
                        {" + ".join(freshness_error_terms)}
                    ),
                    0
                )::BIGINT
            FROM read_parquet(
                '{state_glob}',
                hive_partitioning=true
            )
            """
        ).fetchone()[0]
    )

    any_label_zero = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{index_path}')
            WHERE label_available_count <= 0
            """
        ).fetchone()[0]
    )

    checks = {
        "program_version": PROGRAM_VERSION,
        "scope_start": scope["start"],
        "scope_end": scope["end"],
        "scope_stations": int(scope["stations"]),
        "state_rows": int(state_stats["state_rows"]),
        "sample_rows": sample_rows,
        "unique_sample_ids": unique_sample_ids,
        "sample_id_unique": sample_rows == unique_sample_ids,
        "window_time_error_rows": window_time_error,
        "target_time_error_rows": target_time_errors,
        "label_mask_mismatch_rows": label_mask_mismatch,
        "primary_freshness_logic_error_rows": freshness_errors,
        "samples_with_zero_labels": any_label_zero,
        "duplicate_label_truth_keys": int(
            label_stats["duplicate_label_keys"]
        ),
        "audit_samples": int(
            audit_stats["audit_samples"]
        ),
        "audit_complete_samples": int(
            audit_stats["audit_complete_samples"]
        ),
        "at_least_5_complete_manual_audit_samples": (
            int(audit_stats["audit_complete_samples"]) >= 5
        ),
        "scaling_performed": False,
        "risk_label_generated": False,
        "future_label_used_as_input": False,
        "label_truth_definition": (
            "exact target_time final_value with final_quality_flag=valid"
        ),
        "primary_freshness_hours": primary,
        "hard_validation_pass": (
            sample_rows > 0
            and sample_rows == unique_sample_ids
            and window_time_error == 0
            and target_time_errors == 0
            and label_mask_mismatch == 0
            and freshness_errors == 0
            and any_label_zero == 0
            and int(label_stats["duplicate_label_keys"]) == 0
            and int(audit_stats["audit_complete_samples"]) >= 5
        ),
    }

    df = pd.DataFrame([checks])

    df.to_excel(
        paths["validation"],
        index=False,
        engine="openpyxl",
    )

    return df


# =============================================================================
# Run info
# =============================================================================

def write_run_info(
    cfg: dict[str, Any],
    pilot: bool,
    scope: dict[str, Any],
    paths: dict[str, Path],
    state_stats: dict[str, Any],
    label_stats: dict[str, Any],
    sample_stats: dict[str, Any],
    validation: pd.DataFrame,
) -> None:
    payload = {
        "program": "08_build_model_dataset.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(
            timespec="seconds"
        ),
        "mode": "pilot" if pilot else "formal",
        "inputs": {
            "online_panel": str(ONLINE_PANEL_PATH),
            "unique_observations": str(UNIQUE_OBS_PATH),
            "revision_history": str(REVISION_PATH),
            "model_task_config": str(
                MODEL_TASK_CONFIG_PATH
            ),
            "feature_dictionary": str(
                FEATURE_DICTIONARY_PATH
            ),
        },
        "outputs": {
            "unscaled_state_shards": str(
                paths["state_dir"]
            ),
            "sample_index_parquet": str(
                paths["sample_index_parquet"]
            ),
            "sample_index_csv": str(
                paths["sample_index_csv"]
            ),
            "target_selection_table": str(
                paths["target_selection"]
            ),
            "sample_count_by_target_horizon": str(
                paths["sample_count"]
            ),
            "sample_timeline_audit": str(
                paths["timeline_audit"]
            ),
            "validation": str(
                paths["validation"]
            ),
        },
        "configuration": {
            "interval_hours": cfg["interval_hours"],
            "history_steps": cfg["history_steps"],
            "history_interval_hours": cfg["history_interval_hours"],
            "history_elapsed_span_hours": cfg["history_elapsed_span_hours"],
            "history_sequence_definition": (
                "12 consecutive 4h states from t-44h to t, including decision_time"
            ),
            "window_includes_decision_time": (
                cfg["window_includes_decision_time"]
            ),
            "forecast_horizons_hours": cfg["horizons"],
            "primary_freshness_hours": (
                cfg["primary_freshness"]
            ),
            "freshness_thresholds_hours": (
                cfg["freshness_thresholds"]
            ),
            "candidate_targets": cfg["targets"],
            "main_targets_default": cfg["main_targets"],
            "label_quality_flags": (
                cfg["label_quality_flags"]
            ),
        },
        "scope": {
            k: str(v) if isinstance(v, pd.Timestamp) else v
            for k, v in scope.items()
        },
        "state_stats": state_stats,
        "label_stats": {
            k: str(v) if isinstance(v, pd.Timestamp) else v
            for k, v in label_stats.items()
        },
        "sample_stats": {
            k: str(v) if isinstance(v, pd.Timestamp) else v
            for k, v in sample_stats.items()
        },
        "hard_validation_pass": bool(
            validation.loc[0, "hard_validation_pass"]
        ),
        "scientific_guards": [
            "no scaling in Program08",
            "no risk labels in Program08",
            "no future label used as input",
            "primary numeric input is masked when observation age >24h",
            "12/48/72h freshness masks retained for sensitivity analysis",
            "stale raw causal values retained only for traceability/robustness",
            "future labels use exact event_time and ex-post stabilized final_value",
            "all training windows contain exactly 12 consecutive 4h decision states from t-44h to t",
            "window ends at decision_time and contains no later input state",
            "sample windows are zero-copy indexed rather than physically duplicated",
        ],
    }

    paths["run_info"].write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


# =============================================================================
# 主运行流程
# =============================================================================

def run_program(
    con: Any,
    cfg: dict[str, Any],
    pilot: bool,
    overwrite: bool,
    skip_csv_index: bool,
) -> None:
    paths = output_paths(pilot)
    paths["root"].mkdir(
        parents=True,
        exist_ok=True,
    )

    formal_outputs = [
        paths["state_dir"],
        paths["sample_index_parquet"],
        paths["sample_index_csv"],
        paths["target_selection"],
        paths["sample_count"],
        paths["timeline_audit"],
        paths["validation"],
        paths["run_info"],
        paths["manifest"],
    ]

    existing = [
        p for p in formal_outputs
        if p.exists()
    ]

    if existing and not overwrite:
        raise FileExistsError(
            "Program08输出已存在。如确认重跑请添加 --overwrite：\n"
            + "\n".join(str(p) for p in existing)
        )

    if overwrite:
        for p in formal_outputs:
            safe_remove(p)
        paths["root"].mkdir(
            parents=True,
            exist_ok=True,
        )

    scope = build_scope(
        con,
        cfg,
        pilot=pilot,
    )

    print(
        f"运行模式：{'PILOT' if pilot else 'FORMAL'}；"
        f"站点={scope['stations']:,}；"
        f"范围={scope['start']} → {scope['end']}"
    )

    state_stats = build_state_shards(
        con,
        cfg,
        scope,
        paths,
        overwrite=overwrite,
    )

    label_stats = build_label_truth(
        con,
        cfg,
        scope,
    )

    sample_stats = build_sample_index(
        con,
        cfg,
        scope,
        paths,
        overwrite=overwrite,
    )

    write_slim_csv_index(
        con,
        cfg,
        paths,
        overwrite=overwrite,
        skip_csv=skip_csv_index,
    )

    overall_counts, _, _ = build_count_tables(
        con,
        cfg,
        scope,
        paths,
        sample_stats,
    )

    build_target_selection_table(
        con,
        cfg,
        scope,
        paths,
        overall_counts,
    )

    audit_stats = build_timeline_audit(
        con,
        cfg,
        paths,
    )

    validation = validate_program08(
        con,
        cfg,
        scope,
        paths,
        state_stats,
        label_stats,
        sample_stats,
        audit_stats,
    )

    if not bool(
        validation.loc[
            0,
            "hard_validation_pass",
        ]
    ):
        raise RuntimeError(
            "Program08硬验证未通过。禁止进入Program09。"
        )

    print("[9/10] 写入运行审计说明……")
    write_run_info(
        cfg,
        pilot,
        scope,
        paths,
        state_stats,
        label_stats,
        sample_stats,
        validation,
    )

    print("[10/10] Program08最终检查完成。")

    print()
    print("=" * 100)
    print(
        "程序08执行完成"
        + ("（PILOT）" if pilot else "")
    )
    print(f"未缩放状态分片：{paths['state_dir']}")
    print(
        f"完整样本索引Parquet："
        f"{paths['sample_index_parquet']}"
    )
    if skip_csv_index:
        print("CSV索引：已按命令跳过")
    else:
        print(
            f"样本索引CSV："
            f"{paths['sample_index_csv']}"
        )
    print(
        f"目标选择证据："
        f"{paths['target_selection']}"
    )
    print(
        f"目标/时域样本数："
        f"{paths['sample_count']}"
    )
    print(
        f"逐时刻人工审计："
        f"{paths['timeline_audit']}"
    )
    print(
        f"硬验证："
        f"{paths['validation']}"
    )
    print()
    print("关键统计：")
    print(
        f"1. scope state rows = "
        f"{state_stats['state_rows']:,}"
    )
    print(
        f"2. potential complete windows = "
        f"{sample_stats['potential_windows']:,}"
    )
    print(
        f"3. retained samples = "
        f"{sample_stats['retained_samples']:,}"
    )
    print(
        f"4. manual complete samples = "
        f"{audit_stats['audit_complete_samples']}"
    )
    print(
        "5. hard_validation_pass = TRUE"
    )
    print()
    print("进入Program09前标准：")
    print("- 所有窗口严格12步连续4h；")
    print("- 输入结束时间=decision_time；")
    print("- 未来标签时间严格为+4/+12/+24h；")
    print("- label_mask与真实标签可用性一致；")
    print("- 24h freshness逻辑无矛盾；")
    print("- 至少5个样本完成人工时间线核查；")
    print("- Program08未做任何标准化。")
    print("=" * 100)


# =============================================================================
# main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "程序08：定义目标、特征并建立未缩放多时域样本窗口"
        )
    )

    parser.add_argument(
        "--prepare-config",
        action="store_true",
        help=(
            "生成model_task_config.xlsx和feature_dictionary.xlsx后停止。"
        ),
    )

    parser.add_argument(
        "--overwrite-config",
        action="store_true",
        help="覆盖Program08配置文件。",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="使用20站×连续3个月小样本运行。",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=max(
            1,
            min(os.cpu_count() or 4, 4),
        ),
    )

    parser.add_argument(
        "--memory-limit",
        default="3GB",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--skip-csv-index",
        action="store_true",
        help=(
            "正式大样本若不希望生成超大CSV，可跳过；"
            "sample_index_all.parquet仍完整生成。"
        ),
    )

    args = parser.parse_args()

    ensure_dirs()
    validate_inputs()

    print("=" * 100)
    print("程序08：未缩放多时域监督学习数据集")
    print(f"版本：{PROGRAM_VERSION}")
    print(f"threads={args.threads}；memory_limit={args.memory_limit}")
    print(
        "原则：24h主新鲜度；12/48/72h敏感性；"
        "未来标签仅作监督；Program08不标准化。"
    )
    print("=" * 100)

    if args.prepare_config:
        write_default_configs(
            overwrite=args.overwrite_config
        )
        print("Program08配置准备完成")
        print(
            f"模型任务配置：{MODEL_TASK_CONFIG_PATH}"
        )
        print(
            f"特征字典：{FEATURE_DICTIONARY_PATH}"
        )
        print()
        print("默认：")
        print("- 4h决策间隔")
        print("- 4h分辨率连续12步历史状态（t-44h,...,t；实际跨度44h）")
        print("- +4/+12/+24h预测")
        print("- 24h主freshness")
        print("- 12/48/72h敏感性mask")
        print(
            "- 候选目标标签：DO / NH3-N / TP / CODMn / TN"
        )
        print(
            "- 默认主模型候选仍为：DO / NH3-N / TP / CODMn；TN待全量证据比较"
        )
        print(
            "确认配置后，先运行 --pilot。"
        )
        return

    cfg = read_config()

    db_path = TEMP_DIR / "program08_work.duckdb"
    duck_temp = TEMP_DIR / "duckdb_tmp"

    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(duck_temp)
    duck_temp.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = open_duckdb(
        db_path,
        threads=args.threads,
        memory_limit=args.memory_limit,
        temp_directory=duck_temp,
    )

    try:
        create_views(con)

        run_program(
            con,
            cfg,
            pilot=args.pilot,
            overwrite=args.overwrite,
            skip_csv_index=args.skip_csv_index,
        )

    finally:
        con.close()
        safe_remove(db_path)
        safe_remove(
            Path(str(db_path) + ".wal")
        )
        safe_remove(duck_temp)


if __name__ == "__main__":
    main()