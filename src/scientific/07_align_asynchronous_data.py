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
# 程序07：异步观测因果对齐 / 在线状态面板构建
# 文件：07_align_asynchronous_data.py
#
# 科研定位
# -----------------------------------------------------------------------------
# 本程序不是普通“插值/补齐”。
#
# 核心任务：
#   在固定 decision_time 网格上，只使用当时已经真实可获得的信息，
#   构建适用于后续预测/风险预警的 causal as-of online panel。
#
# 必须遵守：
#
#   causal_available_time = max(event_time, first_seen_time)
#
# 对发生 revision 的观测：
#   - 初始版本只能从 causal_available_time 开始使用；
#   - revision 新版本只能从 revision_time 开始使用；
#   - 绝不把 final_value 倒灌到 revision 发生之前的历史决策时刻；
#   - 绝不使用未来快照修改过去在线状态。
#
# 这一步是防止 look-ahead leakage 的关键门禁。
#
# Program06C v1.1 已确认：
#   - >1h 的 first_seen < event_time 因果异常已清零；
#   - 仅保留 0~1h nominal-time lead；
#   - 因此初始版本使用 max(event_time, first_seen_time) 是严格保守规则。
#
# 与原操作手册相比，本版增加了一个必要输入：
#
#   observation_revision_history.parquet
#
# 原因：
#   仅凭 unique_observations.parquet 中的 first_value / final_value，
#   无法重建某一个历史 decision_time 当时到底可见的是初始值还是修订值。
#   因此 SCI 二区及以上目标下，必须使用 revision history 做 event-sourcing。
#
# 本程序：
#   - 不插值；
#   - 不前向填充值来伪造新观测；
#   - 不后向填充；
#   - 不用 final_value 构造历史特征；
#   - 缺失保留；
#   - 通过 mask、age、delay、missing-run 等特征显式表达异步性。
# =============================================================================


PROJECT_ROOT = _ems_work_root() / '.'

OBS_DIR = _ems_work_root() / 'data/processed/observations'
CONFIG_DIR = _ems_work_root() / 'data/configs'
PANEL_DIR = _ems_work_root() / 'data/processed/online_panel'
TABLE_DIR = _ems_work_root() / 'data/outputs/tables'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program07_duckdb'

UNIQUE_PATH = _ems_work_root() / 'data/processed/observations/unique_observations.parquet'
REVISION_PATH = _ems_work_root() / 'data/processed/observations/observation_revision_history.parquet'

DECISION_CONFIG_PATH = _ems_work_root() / 'data/configs/decision_time_config.xlsx'
STATION_REGISTRY_PATH = _ems_work_root() / 'data/configs/station_registry_confirmed.xlsx'

QUALITY_SUMMARY_PATH = _ems_work_root() / 'data/outputs/tables/online_panel_quality_summary.xlsx'
MANUAL_AUDIT_PATH = _ems_work_root() / 'data/outputs/logs/online_panel_manual_audit.xlsx'
VALIDATION_PATH = _ems_work_root() / 'data/outputs/logs/program07_validation.xlsx'
RUN_INFO_PATH = _ems_work_root() / 'data/interim/audit/program07_run_info.json'

PROGRAM_VERSION = "program07_v1.0_2026-08-07"

DEFAULT_INTERVAL_HOURS = 4
DEFAULT_START = "2022-01-01 00:00:00"
DEFAULT_END = "2024-12-31 20:00:00"
DEFAULT_ANCHOR = "2000-01-01 00:00:00"

VALID_QUALITY_FLAGS = ("valid", "suspect_extreme")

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

INDICATOR_LABELS = {
    "water_temperature": "Water temperature",
    "ph": "pH",
    "dissolved_oxygen": "Dissolved oxygen",
    "conductivity": "Conductivity",
    "turbidity": "Turbidity",
    "permanganate_index": "Permanganate index",
    "ammonia_nitrogen": "Ammonia nitrogen",
    "total_phosphorus": "Total phosphorus",
    "total_nitrogen": "Total nitrogen",
}


# =============================================================================
# 基础工具
# =============================================================================

def ensure_dirs() -> None:
    for p in [
        CONFIG_DIR,
        PANEL_DIR,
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
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    text = str(value).strip().lower()
    return text in {
        "1", "true", "yes", "y", "include",
        "included", "confirmed", "是", "确认", "纳入",
    }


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
            "程序07需要DuckDB。请先运行：python -m pip install duckdb"
        ) from exc

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads = {max(1, int(threads))}")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{qpath(temp_directory)}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def sql_timestamp(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def interval_label(hours: int) -> str:
    return f"{hours}h"


def panel_path(hours: int) -> Path:
    return PANEL_DIR / f"online_panel_{interval_label(hours)}.parquet"


def index_path() -> Path:
    return PANEL_DIR / "online_panel_index.csv"


def temp_indicator_panel_path(indicator: str) -> Path:
    return TEMP_DIR / f"panel_{indicator}.parquet"


# =============================================================================
# 输入检查与视图
# =============================================================================

def validate_required_inputs() -> None:
    missing = []
    if not UNIQUE_PATH.exists():
        missing.append(str(UNIQUE_PATH))
    if not REVISION_PATH.exists():
        missing.append(str(REVISION_PATH))

    if missing:
        raise FileNotFoundError(
            "缺少程序06必要输入：\n" + "\n".join(missing)
        )


def create_base_views(con: Any) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW unique_obs AS
        SELECT *
        FROM read_parquet('{qpath(UNIQUE_PATH)}')
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW revision_history AS
        SELECT *
        FROM read_parquet('{qpath(REVISION_PATH)}')
        """
    )


# =============================================================================
# 配置准备
# =============================================================================

def write_default_decision_config(overwrite: bool) -> None:
    if DECISION_CONFIG_PATH.exists() and not overwrite:
        return

    rows = [
        {
            "key": "interval_hours",
            "value": DEFAULT_INTERVAL_HOURS,
            "notes": (
                "固定决策间隔。Program06显示真实观测间隔中位数约4h，"
                "因此4h作为主分析起点。最终分析后不要随意改。"
            ),
        },
        {
            "key": "decision_start",
            "value": DEFAULT_START,
            "notes": (
                "主建模决策窗起点。2021为部分覆盖年，因此主分析默认从2022开始。"
            ),
        },
        {
            "key": "decision_end",
            "value": DEFAULT_END,
            "notes": (
                "主建模决策窗终点。2025为部分覆盖年，因此主分析默认到2024结束。"
            ),
        },
        {
            "key": "grid_anchor",
            "value": DEFAULT_ANCHOR,
            "notes": "固定时间网格锚点；用于保证所有站点决策时刻一致。",
        },
        {
            "key": "valid_quality_flags",
            "value": "valid;suspect_extreme",
            "notes": (
                "与Program06 usable_for_downstream一致：suspect_extreme保留数值，"
                "但后续可做鲁棒性剔除实验。"
            ),
        },
        {
            "key": "minor_nominal_lead_tolerance_hours",
            "value": 1,
            "notes": (
                "仅用于审计说明，不用于提前放行数据。实际可用时间始终取"
                "max(event_time, first_seen_time)。"
            ),
        },
        {
            "key": "main_period_note",
            "value": "2022-2024",
            "notes": (
                "2021/2025保留用于数据机制/鲁棒性分析，不默认并入主训练决策网格。"
            ),
        },
    ]

    notes = [
        {
            "item": "核心原则",
            "description": (
                "所有历史特征均按as-of方式构建；不能使用decision_time之后的"
                "first_seen或revision。"
            ),
        },
        {
            "item": "revision",
            "description": (
                "历史状态使用observation_revision_history逐版本重建；"
                "不允许直接用final_value回填历史。"
            ),
        },
        {
            "item": "缺失",
            "description": (
                "没有当时可用值时保留缺失，通过mask/age/missing-run表达；"
                "本程序不插值。"
            ),
        },
        {
            "item": "时间范围",
            "description": (
                "默认主模型面板为2022-2024。若论文设计改变，必须先修改配置并"
                "记录理由，再统一重跑07之后全部程序。"
            ),
        },
    ]

    with pd.ExcelWriter(
        DECISION_CONFIG_PATH,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame(rows).to_excel(
            writer,
            sheet_name="config",
            index=False,
        )
        pd.DataFrame(notes).to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )


def build_station_registry(
    con: Any,
    overwrite: bool,
) -> pd.DataFrame:
    if STATION_REGISTRY_PATH.exists() and not overwrite:
        return pd.read_excel(
            STATION_REGISTRY_PATH,
            sheet_name="stations",
            engine="openpyxl",
        )

    print("[PREP] 从Program06精确station_id生成站点注册表……")

    # 9个指标共享相同station/event键，因此使用水温一列即可避免9倍扫描。
    registry = con.execute(
        """
        WITH ref AS (
            SELECT
                station_id,
                station_key_exact,
                province,
                basin,
                section_name,
                event_time,
                first_seen_time,
                last_seen_time
            FROM unique_obs
            WHERE indicator = 'water_temperature'
              AND station_id IS NOT NULL
        )
        SELECT
            station_id,
            any_value(station_key_exact) AS station_key_exact,
            any_value(province) AS province,
            any_value(basin) AS basin,
            any_value(section_name) AS section_name,
            count(*) AS observation_time_points,
            min(event_time) AS first_event_time,
            max(event_time) AS last_event_time,
            min(first_seen_time) AS first_seen_time,
            max(last_seen_time) AS last_seen_time,
            count(
                DISTINCT concat_ws(
                    '|',
                    coalesce(province, ''),
                    coalesce(basin, ''),
                    coalesce(section_name, ''),
                    coalesce(station_key_exact, '')
                )
            ) AS metadata_variant_count
        FROM ref
        GROUP BY station_id
        ORDER BY province, basin, section_name, station_id
        """
    ).df()

    registry["metadata_consistent"] = (
        registry["metadata_variant_count"] == 1
    )
    registry["include"] = registry["metadata_consistent"].astype(int)
    registry["confirmation_status"] = registry[
        "metadata_consistent"
    ].map(
        {
            True: "auto_confirmed_exact_station_id",
            False: "manual_review_required",
        }
    )
    registry["confirmation_notes"] = registry[
        "metadata_consistent"
    ].map(
        {
            True: (
                "Program05使用官方代码或province+basin+section_name精确键；"
                "无模糊合并，且Program06元数据一致。"
            ),
            False: (
                "同一station_id出现多组元数据；默认include=0，必须人工核验。"
            ),
        }
    )

    notes = pd.DataFrame([
        {
            "rule": "include=1",
            "meaning": "纳入Program07在线面板。",
        },
        {
            "rule": "include=0",
            "meaning": "不纳入；必须先人工检查站点元数据。",
        },
        {
            "rule": "auto_confirmed_exact_station_id",
            "meaning": (
                "站点ID来自Program05精确键，不使用模糊匹配；"
                "且Program06中该ID元数据唯一。"
            ),
        },
        {
            "rule": "manual_review_required",
            "meaning": (
                "同一ID元数据不唯一，禁止自动并入主模型面板。"
            ),
        },
    ])

    with pd.ExcelWriter(
        STATION_REGISTRY_PATH,
        engine="openpyxl",
    ) as writer:
        registry.to_excel(
            writer,
            sheet_name="stations",
            index=False,
        )
        notes.to_excel(
            writer,
            sheet_name="rules",
            index=False,
        )

    return registry


def prepare_config(
    con: Any,
    overwrite: bool,
) -> None:
    write_default_decision_config(overwrite=overwrite)
    registry = build_station_registry(
        con,
        overwrite=overwrite,
    )

    manual_count = int(
        (registry["confirmation_status"] == "manual_review_required").sum()
    )
    included_count = int(
        registry["include"].map(parse_bool).sum()
    )

    print()
    print("=" * 100)
    print("程序07配置准备完成")
    print(f"决策配置：{DECISION_CONFIG_PATH}")
    print(f"站点注册表：{STATION_REGISTRY_PATH}")
    print(f"自动纳入站点：{included_count:,}")
    print(f"需要人工核验站点：{manual_count:,}")
    print()
    print("请先检查：")
    print("1. decision_time_config.xlsx 中 interval_hours=4；")
    print("2. 主决策窗默认2022-2024；")
    print("3. station_registry_confirmed.xlsx 中是否存在 manual_review_required。")
    print("确认后再运行正式对齐。")
    print("=" * 100)


# =============================================================================
# 读取配置 / 注册站点
# =============================================================================

def read_decision_config() -> dict[str, Any]:
    if not DECISION_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"缺少决策配置：{DECISION_CONFIG_PATH}\n"
            "请先运行 --prepare-config。"
        )

    df = pd.read_excel(
        DECISION_CONFIG_PATH,
        sheet_name="config",
        engine="openpyxl",
    )

    if "key" not in df.columns or "value" not in df.columns:
        raise RuntimeError(
            "decision_time_config.xlsx 的 config sheet 必须包含 key/value 列。"
        )

    values = {}
    for _, row in df.iterrows():
        key = str(row["key"]).strip()
        if key and key.lower() != "nan":
            values[key] = row["value"]

    interval = int(float(values.get(
        "interval_hours",
        DEFAULT_INTERVAL_HOURS,
    )))
    if interval <= 0:
        raise ValueError("interval_hours必须为正整数。")

    start = pd.Timestamp(
        values.get("decision_start", DEFAULT_START)
    )
    end = pd.Timestamp(
        values.get("decision_end", DEFAULT_END)
    )
    anchor = pd.Timestamp(
        values.get("grid_anchor", DEFAULT_ANCHOR)
    )

    if start >= end:
        raise ValueError(
            f"decision_start必须早于decision_end：{start} >= {end}"
        )

    qflags_raw = str(
        values.get(
            "valid_quality_flags",
            "valid;suspect_extreme",
        )
    )
    valid_qflags = [
        x.strip()
        for x in qflags_raw.split(";")
        if x.strip()
    ]

    return {
        "interval_hours": interval,
        "decision_start": start,
        "decision_end": end,
        "grid_anchor": anchor,
        "valid_quality_flags": valid_qflags,
        "minor_nominal_lead_tolerance_hours": float(
            values.get(
                "minor_nominal_lead_tolerance_hours",
                1,
            )
        ),
    }


def load_station_registry(con: Any) -> pd.DataFrame:
    if not STATION_REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"缺少站点注册表：{STATION_REGISTRY_PATH}\n"
            "请先运行 --prepare-config。"
        )

    registry = pd.read_excel(
        STATION_REGISTRY_PATH,
        sheet_name="stations",
        engine="openpyxl",
    )

    required = {
        "station_id",
        "province",
        "basin",
        "section_name",
        "include",
        "confirmation_status",
    }
    missing = required - set(registry.columns)
    if missing:
        raise RuntimeError(
            f"station_registry_confirmed.xlsx 缺少字段：{sorted(missing)}"
        )

    registry["include_bool"] = registry["include"].map(parse_bool)

    manual_included = registry.loc[
        registry["include_bool"]
        & registry["confirmation_status"].eq("manual_review_required")
    ]

    if not manual_included.empty:
        raise RuntimeError(
            "站点注册表中存在 confirmation_status=manual_review_required "
            "但 include=1 的站点。请先人工确认或将include改为0。"
        )

    included = registry.loc[
        registry["include_bool"]
    ].copy()

    if included.empty:
        raise RuntimeError("站点注册表没有任何 include=1 的站点。")

    included["station_id"] = included["station_id"].astype(str)

    con.register(
        "registry_input_df",
        included[
            [
                "station_id",
                "province",
                "basin",
                "section_name",
                "confirmation_status",
            ]
        ],
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE registry_included AS
        SELECT
            CAST(station_id AS VARCHAR) AS station_id,
            CAST(province AS VARCHAR) AS province,
            CAST(basin AS VARCHAR) AS basin,
            CAST(section_name AS VARCHAR) AS section_name,
            CAST(confirmation_status AS VARCHAR) AS confirmation_status
        FROM registry_input_df
        """
    )

    return included


# =============================================================================
# 站点范围与决策网格
# =============================================================================

def build_station_scope(
    con: Any,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    print("[1/10] 建立纳入站点的因果活动时间范围……")

    start_s = sql_timestamp(cfg["decision_start"])
    end_s = sql_timestamp(cfg["decision_end"])

    con.execute("DROP TABLE IF EXISTS station_scope")
    con.execute(
        f"""
        CREATE TABLE station_scope AS
        WITH ref AS (
            SELECT
                u.station_id,
                min(
                    CASE
                        WHEN u.first_seen_time > u.event_time
                            THEN u.first_seen_time
                        ELSE u.event_time
                    END
                ) AS active_start_raw,
                max(u.last_seen_time) AS active_end_raw
            FROM unique_obs u
            INNER JOIN registry_included r
                ON u.station_id = r.station_id
            WHERE u.indicator = 'water_temperature'
            GROUP BY u.station_id
        )
        SELECT
            r.station_id,
            r.province,
            r.basin,
            r.section_name,
            greatest(
                ref.active_start_raw,
                TIMESTAMP '{start_s}'
            ) AS active_start,
            least(
                ref.active_end_raw,
                TIMESTAMP '{end_s}'
            ) AS active_end
        FROM registry_included r
        INNER JOIN ref
            ON r.station_id = ref.station_id
        WHERE
            ref.active_end_raw >= TIMESTAMP '{start_s}'
            AND ref.active_start_raw <= TIMESTAMP '{end_s}'
        """
    )

    scope = con.execute(
        """
        SELECT
            count(*) AS stations,
            min(active_start) AS min_active_start,
            max(active_end) AS max_active_end,
            sum(
                CASE WHEN active_start <= active_end THEN 1 ELSE 0 END
            ) AS valid_active_ranges
        FROM station_scope
        """
    ).df()

    print(
        f"      active stations = {int(scope.loc[0, 'stations']):,}"
    )
    return scope


def build_decision_grid(
    con: Any,
    cfg: dict[str, Any],
) -> int:
    print("[2/10] 建立固定decision_time网格……")

    start_s = sql_timestamp(cfg["decision_start"])
    end_s = sql_timestamp(cfg["decision_end"])
    interval_h = int(cfg["interval_hours"])

    con.execute("DROP TABLE IF EXISTS decision_grid")

    # 固定全局锚点：配置起点必须本身处于最终决策网格。
    # 本研究默认2022-01-01 00:00，4小时递增。
    con.execute(
        f"""
        CREATE TABLE decision_grid AS
        WITH times AS (
            SELECT
                generate_series AS decision_time
            FROM generate_series(
                TIMESTAMP '{start_s}',
                TIMESTAMP '{end_s}',
                INTERVAL '{interval_h} hours'
            )
        )
        SELECT
            s.station_id,
            t.decision_time
        FROM station_scope s
        CROSS JOIN times t
        WHERE
            t.decision_time >= s.active_start
            AND t.decision_time <= s.active_end
        ORDER BY s.station_id, t.decision_time
        """
    )

    n = int(
        con.execute(
            "SELECT COUNT(*) FROM decision_grid"
        ).fetchone()[0]
    )

    dup = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT station_id, decision_time, COUNT(*) AS n
                FROM decision_grid
                GROUP BY station_id, decision_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )

    if dup != 0:
        raise RuntimeError(
            f"decision_grid存在重复station_id+decision_time：{dup}"
        )

    print(f"      decision grid rows = {n:,}")
    return n


# =============================================================================
# 单指标因果状态事件
# =============================================================================

def build_indicator_state_changes(
    con: Any,
    indicator: str,
    cfg: dict[str, Any],
) -> dict[str, int]:
    """
    将 Program06 unique observation + revision history 转换成“在线状态变化事件”。

    关键点：
    1. initial state:
         state_change_time=max(event_time, first_seen_time)
    2. revision state:
         state_change_time=max(event_time, revision_time)
    3. 同一时刻如果多个观测同时可用，选择 event_time 最新者；
    4. 后到的旧观测不会覆盖已经可用的新观测；
    5. revision只有在该观测仍是当前最新event_time时才改变在线状态。
    """
    end_s = sql_timestamp(cfg["decision_end"])

    print(
        f"      [{indicator}] 构建event-sourced在线状态变化……"
    )

    con.execute("DROP TABLE IF EXISTS state_changes_current")

    con.execute(
        f"""
        CREATE TABLE state_changes_current AS
        WITH version_events AS (
            -- 初始发布版本
            SELECT
                u.observation_key,
                u.source_dataset,
                u.station_id,
                u.indicator,
                u.event_time,
                u.first_seen_time,
                u.last_seen_time,

                CASE
                    WHEN u.first_seen_time > u.event_time
                        THEN u.first_seen_time
                    ELSE u.event_time
                END AS state_change_time,

                0::BIGINT AS source_version_id,
                'initial'::VARCHAR AS source_version_type,

                u.first_value AS state_value,
                u.first_quality_flag AS state_quality_flag,

                u.first_source_file AS source_file,
                u.first_raw_row_number AS raw_row_number,

                epoch(
                    (
                        CASE
                            WHEN u.first_seen_time > u.event_time
                                THEN u.first_seen_time
                            ELSE u.event_time
                        END
                    ) - u.event_time
                ) / 3600.0 AS information_delay_hours,

                (
                    u.first_seen_time < u.event_time
                    AND epoch(u.event_time - u.first_seen_time) / 3600.0 <= 1.0
                ) AS minor_nominal_time_lead,

                0::BIGINT AS event_priority

            FROM unique_obs u
            INNER JOIN station_scope ss
                ON u.station_id = ss.station_id
            WHERE
                u.indicator = '{indicator}'
                AND u.event_time IS NOT NULL
                AND u.first_seen_time IS NOT NULL
                AND (
                    CASE
                        WHEN u.first_seen_time > u.event_time
                            THEN u.first_seen_time
                        ELSE u.event_time
                    END
                ) <= TIMESTAMP '{end_s}'

            UNION ALL

            -- 后续revision版本
            SELECT
                r.observation_key,
                r.source_dataset,
                r.station_id,
                r.indicator,
                r.event_time,
                u.first_seen_time,
                u.last_seen_time,

                CASE
                    WHEN r.revision_time > r.event_time
                        THEN r.revision_time
                    ELSE r.event_time
                END AS state_change_time,

                CAST(r.revision_id AS BIGINT) AS source_version_id,
                'revision'::VARCHAR AS source_version_type,

                r.new_value AS state_value,
                r.new_quality_flag AS state_quality_flag,

                r.source_file AS source_file,
                r.raw_row_number AS raw_row_number,

                epoch(
                    (
                        CASE
                            WHEN r.revision_time > r.event_time
                                THEN r.revision_time
                            ELSE r.event_time
                        END
                    ) - r.event_time
                ) / 3600.0 AS information_delay_hours,

                false AS minor_nominal_time_lead,

                CAST(r.revision_id AS BIGINT) AS event_priority

            FROM revision_history r
            INNER JOIN unique_obs u
                ON r.observation_key = u.observation_key
            INNER JOIN station_scope ss
                ON r.station_id = ss.station_id
            WHERE
                r.indicator = '{indicator}'
                AND r.event_time IS NOT NULL
                AND r.revision_time IS NOT NULL
                AND (
                    CASE
                        WHEN r.revision_time > r.event_time
                            THEN r.revision_time
                        ELSE r.event_time
                    END
                ) <= TIMESTAMP '{end_s}'
        ),

        running AS (
            SELECT
                *,
                max(event_time) OVER (
                    PARTITION BY station_id, indicator
                    ORDER BY
                        state_change_time,
                        event_time,
                        event_priority,
                        observation_key
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS running_latest_event_time
            FROM version_events
        ),

        candidates AS (
            SELECT *
            FROM running
            WHERE event_time = running_latest_event_time
        ),

        same_time_ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY
                        station_id,
                        indicator,
                        state_change_time
                    ORDER BY
                        event_time DESC,
                        event_priority DESC,
                        observation_key DESC
                ) AS same_time_rank
            FROM candidates
        ),

        dedup AS (
            SELECT *
            FROM same_time_ranked
            WHERE same_time_rank = 1
        )

        SELECT
            observation_key,
            source_dataset,
            station_id,
            indicator,
            event_time,
            first_seen_time,
            last_seen_time,
            state_change_time,
            source_version_id,
            source_version_type,
            state_value,
            state_quality_flag,
            source_file,
            raw_row_number,
            information_delay_hours,
            minor_nominal_time_lead,

            row_number() OVER (
                PARTITION BY station_id, indicator
                ORDER BY
                    state_change_time,
                    event_time,
                    source_version_id,
                    observation_key
            ) AS state_seq

        FROM dedup
        """
    )

    rows = int(
        con.execute(
            "SELECT COUNT(*) FROM state_changes_current"
        ).fetchone()[0]
    )

    duplicate_times = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT
                    station_id,
                    state_change_time,
                    COUNT(*) AS n
                FROM state_changes_current
                GROUP BY station_id, state_change_time
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )

    negative_delay = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM state_changes_current
            WHERE information_delay_hours < 0
            """
        ).fetchone()[0]
    )

    if duplicate_times != 0:
        raise RuntimeError(
            f"{indicator} state_changes存在重复站点-变化时刻：{duplicate_times}"
        )
    if negative_delay != 0:
        raise RuntimeError(
            f"{indicator} state_changes存在负information delay：{negative_delay}"
        )

    return {
        "state_change_rows": rows,
        "duplicate_state_change_times": duplicate_times,
        "negative_information_delay_rows": negative_delay,
    }


# =============================================================================
# 单指标 decision-time 面板
# =============================================================================

def build_indicator_panel(
    con: Any,
    indicator: str,
    cfg: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    out_path = temp_indicator_panel_path(indicator)
    if out_path.exists():
        if overwrite:
            out_path.unlink()
        else:
            raise FileExistsError(
                f"临时指标面板已存在：{out_path}"
            )

    valid_flags_sql = ", ".join(
        "'" + x.replace("'", "''") + "'"
        for x in cfg["valid_quality_flags"]
    )

    prefix = indicator

    # 对当前最新状态和“历史最后一次有效状态”分别做ASOF。
    # 第二个ASOF只用于计算time_since_last_valid。
    query = f"""
        WITH current_aligned AS (
            SELECT
                g.station_id,
                g.decision_time,

                s.observation_key,
                s.event_time,
                s.state_change_time,
                s.source_version_id,
                s.source_version_type,
                s.state_value,
                s.state_quality_flag,
                s.information_delay_hours,
                s.state_seq,

                CASE
                    WHEN
                        s.observation_key IS NOT NULL
                        AND s.state_value IS NOT NULL
                        AND s.state_quality_flag IN ({valid_flags_sql})
                    THEN 1 ELSE 0
                END AS observed_mask

            FROM decision_grid g

            ASOF LEFT JOIN state_changes_current s
                ON g.station_id = s.station_id
               AND g.decision_time >= s.state_change_time
        ),

        valid_aligned AS (
            SELECT
                g.station_id,
                g.decision_time,
                v.event_time AS last_valid_event_time

            FROM decision_grid g

            ASOF LEFT JOIN (
                SELECT *
                FROM state_changes_current
                WHERE
                    state_value IS NOT NULL
                    AND state_quality_flag IN ({valid_flags_sql})
            ) v
                ON g.station_id = v.station_id
               AND g.decision_time >= v.state_change_time
        ),

        joined AS (
            SELECT
                c.*,
                v.last_valid_event_time
            FROM current_aligned c
            LEFT JOIN valid_aligned v
                USING (station_id, decision_time)
        ),

        numbered AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY station_id
                    ORDER BY decision_time
                ) AS panel_row_no,

                lag(state_seq) OVER (
                    PARTITION BY station_id
                    ORDER BY decision_time
                ) AS previous_state_seq,

                lag(observation_key) OVER (
                    PARTITION BY station_id
                    ORDER BY decision_time
                ) AS previous_observation_key,

                max(
                    CASE
                        WHEN observed_mask = 1
                        THEN row_number_placeholder
                        ELSE NULL
                    END
                ) OVER (
                    PARTITION BY station_id
                    ORDER BY decision_time
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS placeholder_last_valid

            FROM (
                SELECT
                    *,
                    row_number() OVER (
                        PARTITION BY station_id
                        ORDER BY decision_time
                    ) AS row_number_placeholder
                FROM joined
            ) q
        ),

        enriched AS (
            SELECT
                *,
                max(
                    CASE
                        WHEN observed_mask = 1
                        THEN panel_row_no
                        ELSE NULL
                    END
                ) OVER (
                    PARTITION BY station_id
                    ORDER BY decision_time
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                ) AS last_valid_panel_row_no
            FROM numbered
        )

        SELECT
            station_id,
            decision_time,

            CASE
                WHEN observed_mask = 1
                THEN state_value
                ELSE NULL
            END AS "{prefix}__value",

            observed_mask::UTINYINT
                AS "{prefix}__observed_mask",

            (1 - observed_mask)::UTINYINT
                AS "{prefix}__missing_mask",

            CASE
                WHEN state_seq IS NULL THEN 0
                WHEN previous_state_seq IS NULL THEN 1
                WHEN state_seq <> previous_state_seq THEN 1
                ELSE 0
            END::UTINYINT
                AS "{prefix}__update_flag",

            CASE
                WHEN state_seq IS NULL THEN 0
                WHEN previous_state_seq IS NULL
                    THEN CAST(state_seq AS BIGINT)
                WHEN state_seq >= previous_state_seq
                    THEN CAST(state_seq - previous_state_seq AS BIGINT)
                ELSE 0
            END
                AS "{prefix}__update_count",

            CASE
                WHEN state_seq IS NULL THEN 0
                WHEN previous_state_seq IS NULL THEN 1
                WHEN state_seq <> previous_state_seq
                     AND observation_key IS DISTINCT FROM
                         previous_observation_key
                    THEN 1
                ELSE 0
            END::UTINYINT
                AS "{prefix}__new_observation_flag",

            CASE
                WHEN state_seq IS NULL THEN 0
                WHEN previous_state_seq IS NULL THEN 0
                WHEN state_seq <> previous_state_seq
                     AND observation_key IS NOT DISTINCT FROM
                         previous_observation_key
                    THEN 1
                ELSE 0
            END::UTINYINT
                AS "{prefix}__revision_update_flag",

            CASE
                WHEN event_time IS NULL THEN NULL
                ELSE epoch(decision_time - event_time) / 3600.0
            END
                AS "{prefix}__observation_age_hours",

            information_delay_hours
                AS "{prefix}__information_delay_hours",

            CASE
                WHEN last_valid_event_time IS NULL THEN NULL
                ELSE epoch(
                    decision_time - last_valid_event_time
                ) / 3600.0
            END
                AS "{prefix}__time_since_last_valid_hours",

            CASE
                WHEN observed_mask = 1 THEN 0
                WHEN last_valid_panel_row_no IS NULL
                    THEN panel_row_no
                ELSE panel_row_no - last_valid_panel_row_no
            END::BIGINT
                AS "{prefix}__consecutive_missing_steps",

            CASE
                WHEN observed_mask = 0
                     AND last_valid_panel_row_no IS NULL
                    THEN 1
                ELSE 0
            END::UTINYINT
                AS "{prefix}__missing_run_left_censored",

            observation_key
                AS "{prefix}__source_observation_key",

            source_version_id
                AS "{prefix}__source_version_id"

        FROM enriched
        ORDER BY station_id, decision_time
    """

    con.execute(
        f"""
        COPY (
            {query}
        )
        TO '{qpath(out_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    rows = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{qpath(out_path)}')
            """
        ).fetchone()[0]
    )

    future_leak = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{qpath(out_path)}')
            WHERE "{prefix}__observation_age_hours" < -1e-9
            """
        ).fetchone()[0]
    )

    if future_leak != 0:
        raise RuntimeError(
            f"{indicator} 面板出现未来event_time泄漏：{future_leak}"
        )

    return {
        "indicator": indicator,
        "panel_rows": rows,
        "future_event_leak_rows": future_leak,
        "temp_path": str(out_path),
    }


# =============================================================================
# 合并9指标宽表
# =============================================================================

def panel_feature_columns(indicator: str) -> list[str]:
    suffixes = [
        "value",
        "observed_mask",
        "missing_mask",
        "update_flag",
        "update_count",
        "new_observation_flag",
        "revision_update_flag",
        "observation_age_hours",
        "information_delay_hours",
        "time_since_last_valid_hours",
        "consecutive_missing_steps",
        "missing_run_left_censored",
        "source_observation_key",
        "source_version_id",
    ]
    return [
        f"{indicator}__{suffix}"
        for suffix in suffixes
    ]


def merge_indicator_panels(
    con: Any,
    cfg: dict[str, Any],
    overwrite: bool,
) -> Path:
    print("[4/10] 合并9指标为station_id+decision_time唯一宽面板……")

    out_path = panel_path(
        int(cfg["interval_hours"])
    )

    if out_path.exists():
        if overwrite:
            out_path.unlink()
        else:
            raise FileExistsError(
                f"正式面板已存在：{out_path}"
            )

    base_indicator = INDICATORS[0]
    base_path = temp_indicator_panel_path(base_indicator)

    select_cols = [
        "b.station_id",
        "b.decision_time",
        "ss.province",
        "ss.basin",
        "ss.section_name",
    ]

    joins = []

    aliases = {}
    for idx, indicator in enumerate(INDICATORS):
        alias = f"p{idx}"
        aliases[indicator] = alias
        p = temp_indicator_panel_path(indicator)

        if not p.exists():
            raise FileNotFoundError(
                f"缺少指标临时面板：{p}"
            )

        if idx == 0:
            continue

        joins.append(
            f"""
            INNER JOIN read_parquet('{qpath(p)}') {alias}
                ON b.station_id = {alias}.station_id
               AND b.decision_time = {alias}.decision_time
            """
        )

    # base indicator列
    for col in panel_feature_columns(base_indicator):
        select_cols.append(
            f'b."{col}"'
        )

    # 其他指标列
    for idx, indicator in enumerate(INDICATORS[1:], start=1):
        alias = f"p{idx}"
        for col in panel_feature_columns(indicator):
            select_cols.append(
                f'{alias}."{col}"'
            )

    valid_count_expr = " + ".join(
        f'coalesce("{ind}__observed_mask", 0)'
        for ind in INDICATORS
    )
    update_count_expr = " + ".join(
        f'coalesce("{ind}__update_flag", 0)'
        for ind in INDICATORS
    )

    joined_inner = f"""
        SELECT
            {", ".join(select_cols)}
        FROM read_parquet('{qpath(base_path)}') b
        {" ".join(joins)}
        INNER JOIN station_scope ss
            ON b.station_id = ss.station_id
    """

    final_query = f"""
        WITH wide AS (
            {joined_inner}
        )
        SELECT
            *,

            ({valid_count_expr})::UTINYINT
                AS core_valid_indicator_count,

            ({update_count_expr})::UTINYINT
                AS core_updated_indicator_count,

            CASE
                WHEN ({valid_count_expr}) = 9
                    THEN 'all_core_valid'
                WHEN ({valid_count_expr}) = 0
                    THEN 'all_core_missing'
                ELSE 'partial_core_valid'
            END AS panel_station_status

        FROM wide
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

    return out_path


# =============================================================================
# 验证
# =============================================================================

def validate_final_panel(
    con: Any,
    out_path: Path,
    grid_rows: int,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    print("[5/10] 执行Program07因果/唯一性硬验证……")

    total = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{qpath(out_path)}')
            """
        ).fetchone()[0]
    )

    unique_keys = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT station_id, decision_time
                FROM read_parquet('{qpath(out_path)}')
            )
            """
        ).fetchone()[0]
    )

    checks: dict[str, Any] = {
        "program_version": PROGRAM_VERSION,
        "panel_rows": total,
        "decision_grid_rows": int(grid_rows),
        "station_decision_unique_rows": unique_keys,
        "panel_row_count_matches_grid": total == grid_rows,
        "station_decision_unique": unique_keys == total,
        "final_value_used_to_backfill_history": False,
        "causal_available_time_rule": "max(event_time, first_seen_time)",
        "revision_asof_rule": "revision value usable only when revision_time <= decision_time",
        "interpolation_performed": False,
        "forward_fill_as_new_observation_performed": False,
    }

    total_future_age = 0
    total_mask_mismatch = 0
    total_negative_last_valid = 0
    total_negative_updates = 0

    for indicator in INDICATORS:
        prefix = indicator

        row = con.execute(
            f"""
            SELECT
                sum(
                    CASE
                        WHEN "{prefix}__observation_age_hours" < -1e-9
                        THEN 1 ELSE 0
                    END
                ) AS future_age,

                sum(
                    CASE
                        WHEN
                            "{prefix}__observed_mask"
                            + "{prefix}__missing_mask" <> 1
                        THEN 1 ELSE 0
                    END
                ) AS mask_mismatch,

                sum(
                    CASE
                        WHEN "{prefix}__time_since_last_valid_hours" < -1e-9
                        THEN 1 ELSE 0
                    END
                ) AS negative_last_valid,

                sum(
                    CASE
                        WHEN "{prefix}__update_count" < 0
                        THEN 1 ELSE 0
                    END
                ) AS negative_update_count

            FROM read_parquet('{qpath(out_path)}')
            """
        ).fetchone()

        future_age = int(row[0] or 0)
        mask_mismatch = int(row[1] or 0)
        negative_last = int(row[2] or 0)
        negative_update = int(row[3] or 0)

        checks[f"{indicator}_future_event_leak_rows"] = future_age
        checks[f"{indicator}_mask_mismatch_rows"] = mask_mismatch
        checks[
            f"{indicator}_negative_time_since_last_valid_rows"
        ] = negative_last
        checks[
            f"{indicator}_negative_update_count_rows"
        ] = negative_update

        total_future_age += future_age
        total_mask_mismatch += mask_mismatch
        total_negative_last_valid += negative_last
        total_negative_updates += negative_update

    checks["all_indicators_future_event_leak_rows"] = total_future_age
    checks["all_indicators_mask_mismatch_rows"] = total_mask_mismatch
    checks[
        "all_indicators_negative_time_since_last_valid_rows"
    ] = total_negative_last_valid
    checks["all_indicators_negative_update_count_rows"] = (
        total_negative_updates
    )

    checks["hard_causal_validation_pass"] = (
        checks["panel_row_count_matches_grid"]
        and checks["station_decision_unique"]
        and total_future_age == 0
        and total_mask_mismatch == 0
        and total_negative_last_valid == 0
        and total_negative_updates == 0
    )

    validation = pd.DataFrame([checks])

    validation.to_excel(
        VALIDATION_PATH,
        index=False,
        engine="openpyxl",
    )

    return validation


# =============================================================================
# 汇总 / Index / 人工审计
# =============================================================================

def write_panel_index(
    con: Any,
    out_path: Path,
) -> pd.DataFrame:
    print("[6/10] 写入online_panel_index.csv……")

    index_df = con.execute(
        f"""
        SELECT
            station_id,
            any_value(province) AS province,
            any_value(basin) AS basin,
            any_value(section_name) AS section_name,
            min(decision_time) AS first_decision_time,
            max(decision_time) AS last_decision_time,
            count(*) AS panel_rows,
            avg(core_valid_indicator_count) AS mean_valid_indicators,
            avg(
                CASE WHEN core_valid_indicator_count = 9
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_valid_rate,
            avg(
                CASE WHEN core_valid_indicator_count = 0
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_missing_rate
        FROM read_parquet('{qpath(out_path)}')
        GROUP BY station_id
        ORDER BY province, basin, section_name, station_id
        """
    ).df()

    index_df.to_csv(
        index_path(),
        index=False,
        encoding="utf-8-sig",
    )

    return index_df


def build_quality_summary(
    con: Any,
    out_path: Path,
    cfg: dict[str, Any],
    state_stats: list[dict[str, Any]],
    panel_stats: list[dict[str, Any]],
    validation: pd.DataFrame,
    index_df: pd.DataFrame,
) -> None:
    print("[7/10] 生成在线面板质量汇总……")

    overall = con.execute(
        f"""
        SELECT
            count(*) AS panel_rows,
            count(DISTINCT station_id) AS stations,
            min(decision_time) AS first_decision_time,
            max(decision_time) AS last_decision_time,
            avg(core_valid_indicator_count) AS mean_valid_indicators,
            avg(core_updated_indicator_count) AS mean_updated_indicators,
            avg(
                CASE WHEN panel_station_status='all_core_valid'
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_valid_rate,
            avg(
                CASE WHEN panel_station_status='partial_core_valid'
                     THEN 1.0 ELSE 0.0 END
            ) AS partial_core_valid_rate,
            avg(
                CASE WHEN panel_station_status='all_core_missing'
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_missing_rate
        FROM read_parquet('{qpath(out_path)}')
        """
    ).df()

    overall["interval_hours"] = int(cfg["interval_hours"])
    overall["decision_start_config"] = cfg["decision_start"]
    overall["decision_end_config"] = cfg["decision_end"]
    overall["program_version"] = PROGRAM_VERSION

    indicator_rows = []
    for indicator in INDICATORS:
        p = indicator
        row = con.execute(
            f"""
            SELECT
                '{indicator}' AS indicator,
                avg("{p}__observed_mask") AS observed_rate,
                avg("{p}__missing_mask") AS missing_rate,
                avg("{p}__update_flag") AS update_rate,
                avg("{p}__new_observation_flag")
                    AS new_observation_update_rate,
                avg("{p}__revision_update_flag")
                    AS revision_update_rate,

                median(
                    CASE WHEN "{p}__observed_mask"=1
                         THEN "{p}__observation_age_hours" END
                ) AS median_observation_age_hours,

                quantile_cont(
                    CASE WHEN "{p}__observed_mask"=1
                         THEN "{p}__observation_age_hours" END,
                    0.90
                ) AS p90_observation_age_hours,

                median(
                    CASE WHEN "{p}__source_observation_key" IS NOT NULL
                         THEN "{p}__information_delay_hours" END
                ) AS median_information_delay_hours,

                quantile_cont(
                    CASE WHEN "{p}__source_observation_key" IS NOT NULL
                         THEN "{p}__information_delay_hours" END,
                    0.90
                ) AS p90_information_delay_hours,

                median("{p}__consecutive_missing_steps")
                    AS median_consecutive_missing_steps,

                quantile_cont(
                    "{p}__consecutive_missing_steps",
                    0.95
                ) AS p95_consecutive_missing_steps,

                avg("{p}__missing_run_left_censored")
                    AS left_censored_missing_run_rate

            FROM read_parquet('{qpath(out_path)}')
            """
        ).df()
        indicator_rows.append(row)

    by_indicator = pd.concat(
        indicator_rows,
        ignore_index=True,
    )

    by_year = con.execute(
        f"""
        SELECT
            CAST(EXTRACT(YEAR FROM decision_time) AS INTEGER)
                AS decision_year,
            count(*) AS panel_rows,
            count(DISTINCT station_id) AS stations,
            avg(core_valid_indicator_count) AS mean_valid_indicators,
            avg(core_updated_indicator_count) AS mean_updated_indicators,
            avg(
                CASE WHEN core_valid_indicator_count=9
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_valid_rate,
            avg(
                CASE WHEN core_valid_indicator_count=0
                     THEN 1.0 ELSE 0.0 END
            ) AS all_core_missing_rate
        FROM read_parquet('{qpath(out_path)}')
        GROUP BY decision_year
        ORDER BY decision_year
        """
    ).df()

    station_low_coverage = (
        index_df.sort_values(
            [
                "all_core_valid_rate",
                "mean_valid_indicators",
                "panel_rows",
            ],
            ascending=[True, True, False],
        )
        .head(500)
        .reset_index(drop=True)
    )

    state_df = pd.DataFrame(state_stats)
    panel_df = pd.DataFrame(panel_stats)

    rules = pd.DataFrame([
        {
            "rule": "causal_available_time",
            "definition": "max(event_time, first_seen_time)",
            "purpose": "0~1h nominal lead不能提前进入模型。",
        },
        {
            "rule": "revision_asof",
            "definition": "new revision value only after revision_time",
            "purpose": "禁止final_value倒灌。",
        },
        {
            "rule": "latest_visible_observation",
            "definition": (
                "Among observations causally available by decision_time, "
                "use the largest event_time; latest revision version only "
                "if that revision is already available."
            ),
            "purpose": "严格在线状态重建。",
        },
        {
            "rule": "missing",
            "definition": "retain missing; no interpolation",
            "purpose": "异步信息本身作为特征。",
        },
        {
            "rule": "suspect_extreme",
            "definition": "numeric retained and observed_mask=1",
            "purpose": "主分析保留；Program17做鲁棒性剔除。",
        },
    ])

    with pd.ExcelWriter(
        QUALITY_SUMMARY_PATH,
        engine="openpyxl",
    ) as writer:
        overall.to_excel(
            writer,
            sheet_name="overall",
            index=False,
        )
        by_indicator.to_excel(
            writer,
            sheet_name="by_indicator",
            index=False,
        )
        by_year.to_excel(
            writer,
            sheet_name="by_year",
            index=False,
        )
        station_low_coverage.to_excel(
            writer,
            sheet_name="station_low_coverage",
            index=False,
        )
        state_df.to_excel(
            writer,
            sheet_name="state_build_stats",
            index=False,
        )
        panel_df.to_excel(
            writer,
            sheet_name="indicator_panel_stats",
            index=False,
        )
        validation.to_excel(
            writer,
            sheet_name="validation",
            index=False,
        )
        rules.to_excel(
            writer,
            sheet_name="causal_rules",
            index=False,
        )


def build_manual_audit(
    con: Any,
    out_path: Path,
) -> None:
    print("[8/10] 导出人工审计样本……")

    # 30个稳定哈希样本，不使用ORDER BY random()，避免大表随机排序。
    random_panel = con.execute(
        f"""
        SELECT *
        FROM read_parquet('{qpath(out_path)}')
        ORDER BY hash(station_id, decision_time)
        LIMIT 30
        """
    ).df()

    nominal_lead = con.execute(
        """
        SELECT
            observation_key,
            station_id,
            province,
            basin,
            section_name,
            indicator,
            event_time,
            first_seen_time,
            epoch(event_time - first_seen_time) / 3600.0
                AS nominal_lead_hours,
            first_value_raw,
            first_value,
            first_quality_flag,
            first_source_file,
            first_raw_row_number
        FROM unique_obs
        WHERE
            first_seen_time < event_time
            AND epoch(event_time - first_seen_time) / 3600.0 <= 1.0
        ORDER BY nominal_lead_hours DESC,
                 station_id,
                 indicator
        LIMIT 30
        """
    ).df()

    revision_samples = con.execute(
        """
        SELECT
            r.observation_key,
            r.station_id,
            u.province,
            u.basin,
            u.section_name,
            r.indicator,
            r.event_time,
            u.first_seen_time,
            r.revision_time,
            r.revision_id,
            r.old_value_raw,
            r.old_value,
            r.old_quality_flag,
            r.new_value_raw,
            r.new_value,
            r.new_quality_flag,
            r.source_file,
            r.raw_row_number
        FROM revision_history r
        LEFT JOIN unique_obs u
            ON r.observation_key = u.observation_key
        ORDER BY hash(
            r.observation_key,
            r.revision_time
        )
        LIMIT 30
        """
    ).df()

    cross_year = con.execute(
        """
        SELECT
            observation_key,
            station_id,
            province,
            basin,
            section_name,
            indicator,
            event_time,
            first_seen_time,
            first_source_year,
            first_source_file,
            first_raw_row_number,
            first_value_raw,
            first_quality_flag
        FROM unique_obs
        WHERE
            CAST(EXTRACT(YEAR FROM event_time) AS INTEGER)
            <> first_source_year
        ORDER BY
            abs(
                epoch(first_seen_time - event_time) / 3600.0
            ) DESC
        LIMIT 30
        """
    ).df()

    long_delay = con.execute(
        """
        SELECT
            observation_key,
            station_id,
            province,
            basin,
            section_name,
            indicator,
            event_time,
            first_seen_time,
            epoch(first_seen_time - event_time) / 3600.0
                AS first_seen_delay_hours,
            first_source_year,
            first_source_file,
            first_raw_row_number,
            first_value_raw,
            first_quality_flag
        FROM unique_obs
        WHERE first_seen_time >= event_time
        ORDER BY first_seen_delay_hours DESC
        LIMIT 30
        """
    ).df()

    with pd.ExcelWriter(
        MANUAL_AUDIT_PATH,
        engine="openpyxl",
    ) as writer:
        random_panel.to_excel(
            writer,
            sheet_name="random_panel_30",
            index=False,
        )
        nominal_lead.to_excel(
            writer,
            sheet_name="nominal_lead_cases",
            index=False,
        )
        revision_samples.to_excel(
            writer,
            sheet_name="revision_asof_cases",
            index=False,
        )
        cross_year.to_excel(
            writer,
            sheet_name="cross_year_cases",
            index=False,
        )
        long_delay.to_excel(
            writer,
            sheet_name="long_delay_cases",
            index=False,
        )


# =============================================================================
# Run info
# =============================================================================

def write_run_info(
    cfg: dict[str, Any],
    out_path: Path,
    grid_rows: int,
    state_stats: list[dict[str, Any]],
    panel_stats: list[dict[str, Any]],
    validation: pd.DataFrame,
) -> None:
    payload = {
        "program": "07_align_asynchronous_data.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "unique_observations": str(UNIQUE_PATH),
            "observation_revision_history": str(REVISION_PATH),
            "decision_time_config": str(DECISION_CONFIG_PATH),
            "station_registry_confirmed": str(STATION_REGISTRY_PATH),
        },
        "outputs": {
            "online_panel": str(out_path),
            "online_panel_index": str(index_path()),
            "quality_summary": str(QUALITY_SUMMARY_PATH),
            "manual_audit": str(MANUAL_AUDIT_PATH),
            "validation": str(VALIDATION_PATH),
        },
        "configuration": {
            "interval_hours": int(cfg["interval_hours"]),
            "decision_start": str(cfg["decision_start"]),
            "decision_end": str(cfg["decision_end"]),
            "grid_anchor": str(cfg["grid_anchor"]),
            "valid_quality_flags": cfg["valid_quality_flags"],
        },
        "decision_grid_rows": int(grid_rows),
        "state_stats": state_stats,
        "indicator_panel_stats": panel_stats,
        "hard_validation_pass": bool(
            validation.loc[
                0,
                "hard_causal_validation_pass",
            ]
        ),
        "scientific_guards": [
            "no interpolation",
            "no backward fill",
            "final_value is not used to reconstruct past online states",
            "initial version available at max(event_time, first_seen_time)",
            "revision version available only at/after revision_time",
            "latest causally available event_time selected",
            "missing values retained with explicit masks",
            "observation age, information delay, and missing run are explicit features",
            "source_observation_key + source_version_id preserve traceability",
        ],
    }

    RUN_INFO_PATH.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


# =============================================================================
# 正式运行
# =============================================================================

def run_alignment(
    con: Any,
    cfg: dict[str, Any],
    overwrite: bool,
) -> None:
    out_path = panel_path(
        int(cfg["interval_hours"])
    )

    outputs = [
        out_path,
        index_path(),
        QUALITY_SUMMARY_PATH,
        MANUAL_AUDIT_PATH,
        VALIDATION_PATH,
        RUN_INFO_PATH,
    ]

    if any(p.exists() for p in outputs) and not overwrite:
        existing = [str(p) for p in outputs if p.exists()]
        raise FileExistsError(
            "Program07输出已存在。如确认重跑请添加 --overwrite：\n"
            + "\n".join(existing)
        )

    if overwrite:
        for p in outputs:
            safe_remove(p)
        for indicator in INDICATORS:
            safe_remove(temp_indicator_panel_path(indicator))

    load_station_registry(con)
    build_station_scope(con, cfg)
    grid_rows = build_decision_grid(con, cfg)

    if grid_rows <= 0:
        raise RuntimeError("决策网格为空，检查时间范围与站点注册表。")

    state_stats: list[dict[str, Any]] = []
    panel_stats: list[dict[str, Any]] = []

    print("[3/10] 按9个核心指标构建严格as-of在线状态……")

    for idx, indicator in enumerate(INDICATORS, start=1):
        print()
        print(
            f"    [{idx}/9] {indicator} "
            f"({INDICATOR_LABELS[indicator]})"
        )

        stats = build_indicator_state_changes(
            con,
            indicator,
            cfg,
        )
        stats["indicator"] = indicator
        state_stats.append(stats)

        pstats = build_indicator_panel(
            con,
            indicator,
            cfg,
            overwrite=overwrite,
        )
        panel_stats.append(pstats)

        print(
            f"          state changes={stats['state_change_rows']:,}; "
            f"panel rows={pstats['panel_rows']:,}; "
            f"future leak={pstats['future_event_leak_rows']}"
        )

        con.execute(
            "DROP TABLE IF EXISTS state_changes_current"
        )

    out_path = merge_indicator_panels(
        con,
        cfg,
        overwrite=overwrite,
    )

    validation = validate_final_panel(
        con,
        out_path,
        grid_rows,
        cfg,
    )

    if not bool(
        validation.loc[
            0,
            "hard_causal_validation_pass",
        ]
    ):
        raise RuntimeError(
            "Program07硬因果验证未通过。禁止进入Program08。"
        )

    index_df = write_panel_index(
        con,
        out_path,
    )

    build_quality_summary(
        con,
        out_path,
        cfg,
        state_stats,
        panel_stats,
        validation,
        index_df,
    )

    build_manual_audit(
        con,
        out_path,
    )

    print("[9/10] 写入运行审计说明……")
    write_run_info(
        cfg,
        out_path,
        grid_rows,
        state_stats,
        panel_stats,
        validation,
    )

    print("[10/10] 清理Program07临时指标面板……")
    for indicator in INDICATORS:
        safe_remove(
            temp_indicator_panel_path(indicator)
        )

    print()
    print("=" * 100)
    print("程序07执行完成")
    print(f"在线面板：{out_path}")
    print(f"面板索引：{index_path()}")
    print(f"质量汇总：{QUALITY_SUMMARY_PATH}")
    print(f"人工审计：{MANUAL_AUDIT_PATH}")
    print(f"硬验证：{VALIDATION_PATH}")
    print(f"运行说明：{RUN_INFO_PATH}")
    print()
    print("通过标准：")
    print("1. station_id + decision_time 唯一；")
    print("2. panel_rows = decision_grid_rows；")
    print("3. 所有指标 observation_age_hours >= 0；")
    print("4. observed_mask + missing_mask = 1；")
    print("5. 不存在负 time_since_last_valid / update_count；")
    print("6. final_value 未用于历史回填；")
    print("7. revision只能在revision_time之后影响在线状态；")
    print(
        "8. hard_causal_validation_pass = TRUE 后，"
        "才允许进入Program08。"
    )
    print("=" * 100)


# =============================================================================
# 主程序
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "程序07：在固定decision_time上构建严格因果as-of异步在线状态面板"
        )
    )

    parser.add_argument(
        "--prepare-config",
        action="store_true",
        help=(
            "先生成decision_time_config.xlsx和"
            "station_registry_confirmed.xlsx，然后停止。"
        ),
    )

    parser.add_argument(
        "--overwrite-config",
        action="store_true",
        help="重新生成Program07配置/站点注册表。",
    )

    parser.add_argument(
        "--interval-hours",
        type=int,
        default=None,
        help=(
            "运行时核对决策间隔。若与配置文件不一致则报错；"
            "推荐传入4以显式确认。"
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(os.cpu_count() or 4, 4)),
        help="DuckDB线程数；3GB内存建议2。",
    )

    parser.add_argument(
        "--memory-limit",
        default="3GB",
        help="DuckDB内存上限，默认3GB。",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖Program07正式输出。",
    )

    args = parser.parse_args()

    ensure_dirs()
    validate_required_inputs()

    db_path = TEMP_DIR / "program07_work.duckdb"
    duck_temp = TEMP_DIR / "duckdb_tmp"

    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(duck_temp)
    duck_temp.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("程序07：异步观测严格因果as-of在线面板")
    print(f"版本：{PROGRAM_VERSION}")
    print(f"threads={args.threads}；memory_limit={args.memory_limit}")
    print("原则：不插值、不倒灌final_value、revision按发布时间生效。")
    print("=" * 100)

    con = open_duckdb(
        db_path=db_path,
        threads=args.threads,
        memory_limit=args.memory_limit,
        temp_directory=duck_temp,
    )

    try:
        create_base_views(con)

        if args.prepare_config:
            prepare_config(
                con,
                overwrite=args.overwrite_config,
            )
            return

        cfg = read_decision_config()

        if (
            args.interval_hours is not None
            and int(args.interval_hours)
            != int(cfg["interval_hours"])
        ):
            raise RuntimeError(
                "命令行 --interval-hours 与 decision_time_config.xlsx "
                "不一致。\n"
                f"命令行={args.interval_hours}；"
                f"配置={cfg['interval_hours']}。\n"
                "为保证论文可复现，请修改配置后统一重跑，"
                "不要只在命令行临时改变。"
            )

        print(
            f"决策间隔：{cfg['interval_hours']} h；"
            f"主决策窗：{cfg['decision_start']} → {cfg['decision_end']}"
        )
        print(
            "因果可用时间：max(event_time, first_seen_time)"
        )

        run_alignment(
            con,
            cfg,
            overwrite=args.overwrite,
        )

    finally:
        con.close()

        safe_remove(db_path)
        safe_remove(Path(str(db_path) + ".wal"))
        safe_remove(duck_temp)


if __name__ == "__main__":
    main()