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
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# =============================================================================
# 程序05：标准化清洗国家地表水年度数据
# 文件：05_clean_water_quality_data.py
#
# 设计原则
# -----------------------------------------------------------------------------
# 1. 只做“标准化清洗”，不插值、不前向填充、不平滑、不删除原始记录；
# 2. 保留 source_file + raw_row_number + *_raw，实现逐行可追溯；
# 3. event_time 与 snapshot_time 分开：
#       - 完整日期时间：直接解析；
#       - MM-DD HH:MM：依据 source_year 恢复年份；
#       - 因果年份保护：若缺年份候选时间 > snapshot_time + 1小时，则回退一年；
#       - 0~1小时的轻微“名义时间领先”保留原 event_time，并显式标记；
#       - 完整四位年份时间不自动改年，只对 >1小时的未来时间做可疑标记；
#       - 空白 / ??：保留缺失，不猜测；
# 4. 特殊值依据程序04B全量审计：
#       --   -> NaN, reported_unavailable
#       *    -> NaN, structural_not_reported
#       9999 -> 仅对已审计确认出现哨兵模式的指标
#               turbidity / conductivity 置 NaN, sentinel_9999
# 5. 单位只做已确认的“同单位标准化”，本程序不做无证据的单位换算；
# 6. 物理不可能值可置 NaN，但原始值仍保留；“suspect_extreme”只标记不删除；
# 7. 站点不做模糊合并。没有官方代码时，以
#       province + basin + section_name
#    的精确规范化组合生成稳定 station_id。
#
# 输出仍沿用操作手册命名 snapshot_long_YYYY.parquet，
# 但实际是“每行一个站点-快照记录”的标准化宽表，避免将780万行膨胀成数千万行。
# =============================================================================


PROJECT_ROOT = _ems_work_root() / '.'

INPUT_ROOT = (
    _ems_work_root() / 'data/interim/all_years_raw'
)
OUTPUT_SNAPSHOT_DIR = (
    _ems_work_root() / 'data/processed/snapshots'
)
OUTPUT_LOG_DIR = (
    _ems_work_root() / 'data/outputs/logs'
)
OUTPUT_AUDIT_DIR = (
    _ems_work_root() / 'data/interim/audit'
)

YEARS = [2021, 2022, 2023, 2024, 2025]
PARTIAL_YEARS = {2021, 2025}

PROGRAM_VERSION = "program05_v1.3_2026-08-07"

DEFAULT_BATCH_SIZE = 100_000

# 程序06C全量时间因果审计显示：
# - 小幅 first_seen < event_time 异常全部落在 0~0.75 h；
# - 1~72 h 区间为空；
# - 严重异常集中在约 110~167 h，贴近旧版“+7天”容忍上限。
# 因此 v1.3 对“缺失年份的 MM-DD HH:MM”采用 1小时因果容忍阈值。
CAUSAL_YEAR_RESTORE_TOLERANCE = pd.Timedelta(hours=1)

INVALID_TIME_PLACEHOLDERS = {
    "??", "--", "---", "*", "nan", "nat",
    "null", "none", "n/a", "na",
}

# -----------------------------------------------------------------------------
# 字段映射：只映射程序04已经审计出的核心字段。
# 任何未知字段不参与数值清洗，但原始Parquet不会被修改。
# -----------------------------------------------------------------------------

META_FIELD_ALIASES: dict[str, list[str]] = {
    "province": ["省份", "省", "province"],
    "basin": ["流域", "basin"],
    "section_name": [
        "断面名称", "断面", "站点名称",
        "测站名称", "监测点名称",
        "section_name", "station_name",
    ],
    "section_code": [
        "断面代码", "断面编码",
        "站点代码", "站点编码",
        "section_code", "station_id", "station_code",
    ],
    "event_time_raw": [
        "监测时间", "采样时间", "检测时间",
        "测定时间", "数据时间", "event_time",
    ],
    "water_quality_class": [
        "水质类别", "水质等级", "water_quality_class",
    ],
    "station_status_raw": [
        "站点情况", "站点状态", "运行状态", "station_status",
    ],
}

# standard_field -> aliases / confirmed unit / physical rules / broad suspect range
INDICATOR_SPECS: dict[str, dict[str, Any]] = {
    "water_temperature": {
        "aliases": ["水温(℃)", "水温（℃）", "水温"],
        "unit_standard": "℃",
        "unit_original_expected": "℃",
        "conversion_rule_id": "identity_C",
        "nonnegative": False,
        "physical_min": -10.0,
        "physical_max": 100.0,
        "suspect_min": -2.0,
        "suspect_max": 45.0,
    },
    "ph": {
        "aliases": ["pH(无量纲)", "PH(无量纲)", "pH", "PH", "pH值"],
        "unit_standard": "dimensionless",
        "unit_original_expected": "无量纲",
        "conversion_rule_id": "identity_dimensionless",
        "nonnegative": False,
        "physical_min": 0.0,
        "physical_max": 14.0,
        "suspect_min": 4.0,
        "suspect_max": 11.0,
    },
    "dissolved_oxygen": {
        "aliases": ["溶解氧(mg/L)", "溶解氧（mg/L）", "溶解氧"],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 30.0,
    },
    "conductivity": {
        "aliases": [
            "电导率(μS/cm)", "电导率（μS/cm）",
            "电导率(µS/cm)", "电导率（µS/cm）",
            "电导率",
        ],
        "unit_standard": "μS/cm",
        "unit_original_expected": "μS/cm",
        "conversion_rule_id": "identity_uS_cm",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 100000.0,
    },
    "turbidity": {
        "aliases": ["浊度(NTU)", "浊度（NTU）", "浊度"],
        "unit_standard": "NTU",
        "unit_original_expected": "NTU",
        "conversion_rule_id": "identity_NTU",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 5000.0,
    },
    "permanganate_index": {
        "aliases": [
            "高锰酸盐指数(mg/L)",
            "高锰酸盐指数（mg/L）",
            "高锰酸盐指数",
        ],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 100.0,
    },
    "ammonia_nitrogen": {
        "aliases": ["氨氮(mg/L)", "氨氮（mg/L）", "氨氮"],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 50.0,
    },
    "total_phosphorus": {
        "aliases": ["总磷(mg/L)", "总磷（mg/L）", "总磷"],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 20.0,
    },
    "total_nitrogen": {
        "aliases": ["总氮(mg/L)", "总氮（mg/L）", "总氮"],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 100.0,
    },
    "chlorophyll_a": {
        "aliases": [
            "叶绿素a(mg/L)", "叶绿素A(mg/L)",
            "叶绿素a（mg/L）", "叶绿素A（mg/L）",
            "叶绿素α(mg/L)", "叶绿素α（mg/L）",
            "叶绿素a", "叶绿素A", "叶绿素α",
        ],
        "unit_standard": "mg/L",
        "unit_original_expected": "mg/L",
        "conversion_rule_id": "identity_mg_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        # 只作为宽松审计阈值，不据此删除
        "suspect_min": None,
        "suspect_max": 10.0,
    },
    "algae_density": {
        "aliases": [
            "藻密度(cells/L)", "藻密度（cells/L）",
            "藻密度",
        ],
        "unit_standard": "cells/L",
        "unit_original_expected": "cells/L",
        "conversion_rule_id": "identity_cells_L",
        "nonnegative": True,
        "physical_min": 0.0,
        "physical_max": None,
        "suspect_min": None,
        "suspect_max": 1.0e10,
    },
}

# 程序04B证据支持：9999只在这两个指标中呈现“哨兵值模式”。
SENTINEL_9999_FIELDS = {
    "conductivity",
    "turbidity",
}


# =============================================================================
# 基础工具
# =============================================================================

def normalize_name(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = (
        text.replace("（", "(")
        .replace("）", ")")
        .replace("µ", "μ")
    )
    text = re.sub(r"\s+", "", text)
    return text.lower()


def normalize_station_component(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", "", text)
    return text


def find_alias_column(
    available_columns: list[str],
    aliases: list[str],
) -> str | None:
    normalized_available = {
        normalize_name(column): column
        for column in available_columns
    }

    matches = []
    for alias in aliases:
        key = normalize_name(alias)
        if key in normalized_available:
            matches.append(normalized_available[key])

    matches = list(dict.fromkeys(matches))

    if len(matches) > 1:
        raise RuntimeError(
            f"字段映射出现歧义：aliases={aliases}，匹配={matches}"
        )

    return matches[0] if matches else None


def national_year_parquet(year: int) -> Path:
    return (
        INPUT_ROOT
        / "source_dataset=national_surface_water"
        / f"source_year={year}"
        / "part-00000.parquet"
    )


def output_snapshot_path(year: int) -> Path:
    suffix = "_partial" if year in PARTIAL_YEARS else ""
    return (
        OUTPUT_SNAPSHOT_DIR
        / f"snapshot_long_{year}{suffix}.parquet"
    )


def ensure_output_dirs() -> None:
    OUTPUT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_AUDIT_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=100_000)
def station_id_from_key(key: str) -> str:
    digest = hashlib.sha1(
        key.encode("utf-8")
    ).hexdigest()[:16]
    return f"NAT_{digest}"


def build_station_id_series(
    province: pd.Series,
    basin: pd.Series,
    section_name: pd.Series,
    section_code: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    p = province.astype("string").fillna("").map(
        normalize_station_component
    )
    b = basin.astype("string").fillna("").map(
        normalize_station_component
    )
    s = section_name.astype("string").fillna("").map(
        normalize_station_component
    )

    if section_code is not None:
        c = section_code.astype("string").fillna("").map(
            normalize_station_component
        )
    else:
        c = pd.Series("", index=province.index, dtype="string")

    keys = pd.Series("", index=province.index, dtype="string")
    methods = pd.Series(
        "region_plus_name_exact",
        index=province.index,
        dtype="string",
    )

    has_code = c.ne("")
    keys.loc[has_code] = "code::" + c.loc[has_code]
    methods.loc[has_code] = "official_code_exact"

    no_code = ~has_code
    keys.loc[no_code] = (
        "region_name::"
        + p.loc[no_code]
        + "|"
        + b.loc[no_code]
        + "|"
        + s.loc[no_code]
    )

    station_ids = keys.map(station_id_from_key)

    missing_name = s.eq("")
    station_ids.loc[missing_name] = pd.NA
    methods.loc[missing_name] = "missing_section_name"

    return station_ids, keys, methods


# =============================================================================
# 时间标准化
# =============================================================================

def parse_snapshot_time(
    series: pd.Series,
) -> pd.Series:
    try:
        return pd.to_datetime(
            series,
            format="mixed",
            errors="coerce",
        )
    except (TypeError, ValueError):
        return pd.to_datetime(
            series,
            errors="coerce",
        )


def parse_event_time(
    raw_series: pd.Series,
    source_year: int,
    snapshot_time: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    返回：
      event_time
      event_time_parse_status
      event_time_year_source
    """
    raw = raw_series.astype("string").str.strip()

    parsed = pd.Series(
        pd.NaT,
        index=raw.index,
        dtype="datetime64[ns]",
    )
    status = pd.Series(
        "parse_failed",
        index=raw.index,
        dtype="string",
    )
    year_source = pd.Series(
        "none",
        index=raw.index,
        dtype="string",
    )

    missing = raw.isna() | raw.eq("")
    placeholder = (
        raw.fillna("")
        .str.lower()
        .isin(INVALID_TIME_PLACEHOLDERS)
        & ~missing
    )

    status.loc[missing] = "missing"
    status.loc[placeholder] = "invalid_placeholder"

    # 完整时间
    full_parts = raw.str.extract(
        r"^(?P<year>\d{4})[/-]"
        r"(?P<month>\d{1,2})[/-]"
        r"(?P<day>\d{1,2})\s+"
        r"(?P<hour>\d{1,2}):"
        r"(?P<minute>\d{2})"
        r"(?::(?P<second>\d{2}))?$"
    )
    full_mask = (
        full_parts["year"].notna()
        & ~missing
        & ~placeholder
    )

    if full_mask.any():
        second = pd.to_numeric(
            full_parts.loc[full_mask, "second"],
            errors="coerce",
        ).fillna(0)

        full_dt = pd.to_datetime(
            {
                "year": pd.to_numeric(
                    full_parts.loc[full_mask, "year"],
                    errors="coerce",
                ),
                "month": pd.to_numeric(
                    full_parts.loc[full_mask, "month"],
                    errors="coerce",
                ),
                "day": pd.to_numeric(
                    full_parts.loc[full_mask, "day"],
                    errors="coerce",
                ),
                "hour": pd.to_numeric(
                    full_parts.loc[full_mask, "hour"],
                    errors="coerce",
                ),
                "minute": pd.to_numeric(
                    full_parts.loc[full_mask, "minute"],
                    errors="coerce",
                ),
                "second": second,
            },
            errors="coerce",
        )

        valid_idx = full_dt.index[full_dt.notna()]
        parsed.loc[valid_idx] = full_dt.loc[valid_idx]
        status.loc[valid_idx] = "parsed_full_datetime"
        year_source.loc[valid_idx] = "original_value"

    # 省略年份：MM-DD HH:MM
    partial_parts = raw.str.extract(
        r"^(?P<month>\d{1,2})[-/]"
        r"(?P<day>\d{1,2})\s+"
        r"(?P<hour>\d{1,2}):"
        r"(?P<minute>\d{2})"
        r"(?::(?P<second>\d{2}))?$"
    )

    partial_mask = (
        partial_parts["month"].notna()
        & parsed.isna()
        & ~missing
        & ~placeholder
    )

    if partial_mask.any():
        second = pd.to_numeric(
            partial_parts.loc[partial_mask, "second"],
            errors="coerce",
        ).fillna(0)

        partial_dt = pd.to_datetime(
            {
                "year": pd.Series(
                    source_year,
                    index=partial_parts.loc[partial_mask].index,
                ),
                "month": pd.to_numeric(
                    partial_parts.loc[partial_mask, "month"],
                    errors="coerce",
                ),
                "day": pd.to_numeric(
                    partial_parts.loc[partial_mask, "day"],
                    errors="coerce",
                ),
                "hour": pd.to_numeric(
                    partial_parts.loc[partial_mask, "hour"],
                    errors="coerce",
                ),
                "minute": pd.to_numeric(
                    partial_parts.loc[partial_mask, "minute"],
                    errors="coerce",
                ),
                "second": second,
            },
            errors="coerce",
        )

        valid_idx = partial_dt.index[partial_dt.notna()]
        parsed.loc[valid_idx] = partial_dt.loc[valid_idx]
        status.loc[valid_idx] = "year_restored_from_source_year"
        year_source.loc[valid_idx] = "source_year"

        # v1.3 因果年份保护：
        # 仅针对“原始时间缺失年份”的 MM-DD HH:MM。
        #
        # 程序06C证据显示，旧版允许 candidate 最多领先 snapshot 7天，
        # 会把少量上一年度旧观测错误恢复到当前 source_year。
        #
        # 新规则：
        #   candidate <= snapshot_time + 1h：保留 source_year；
        #   candidate >  snapshot_time + 1h：回退一年。
        #
        # 这里不把 0~1h 的小领先当成年份错误，因为06C显示其真实分布
        # 仅为数分钟至45分钟，且 1~72h 区间完全为空。
        snap = snapshot_time.loc[valid_idx]
        candidate = parsed.loc[valid_idx]

        rollover_mask = (
            snap.notna()
            & candidate.notna()
            & (
                candidate
                > snap + CAUSAL_YEAR_RESTORE_TOLERANCE
            )
        )

        rollover_idx = rollover_mask.index[
            rollover_mask
        ]

        if len(rollover_idx) > 0:
            parsed.loc[rollover_idx] = (
                parsed.loc[rollover_idx]
                - pd.DateOffset(years=1)
            )
            status.loc[rollover_idx] = (
                "year_restored_previous_year_from_causal_guard"
            )
            year_source.loc[rollover_idx] = (
                "source_year_minus_1_from_causal_guard"
            )

    # 保守兜底，仅解析剩余有明确年份的格式。
    remaining = (
        parsed.isna()
        & ~missing
        & ~placeholder
    )

    if remaining.any():
        text = raw.loc[remaining]

        # 只允许包含四位年份的剩余格式进入 fallback，
        # 避免 pandas 使用系统当前年份补齐。
        contains_year = text.str.contains(
            r"\b\d{4}\b",
            regex=True,
            na=False,
        )

        fallback_input = text.loc[contains_year]
        if len(fallback_input) > 0:
            try:
                fallback = pd.to_datetime(
                    fallback_input,
                    format="mixed",
                    errors="coerce",
                )
            except (TypeError, ValueError):
                fallback = pd.to_datetime(
                    fallback_input,
                    errors="coerce",
                )

            valid_idx = fallback.index[
                fallback.notna()
            ]
            parsed.loc[valid_idx] = fallback.loc[valid_idx]
            status.loc[valid_idx] = "parsed_fallback_full_year"
            year_source.loc[valid_idx] = "original_value"

    # 因果时间标记（不删除、不自动改写完整年份时间）：
    # 1) 0~1h 小幅领先：保留event_time，标记为名义时间领先候选；
    # 2) >1h 的残余未来时间：标记为因果可疑。
    #
    # 对缺年份的MM-DD HH:MM，>1h 情况已在上方回退一年；
    # 因此这里若仍出现 >1h，通常来自原始值本身含四位年份或其他明确年份格式，
    # 不允许程序擅自改年。
    nominal_lead_mask = (
        parsed.notna()
        & snapshot_time.notna()
        & (parsed > snapshot_time)
        & (
            parsed
            <= snapshot_time + CAUSAL_YEAR_RESTORE_TOLERANCE
        )
    )
    status.loc[nominal_lead_mask] = (
        status.loc[nominal_lead_mask]
        + "|minor_nominal_time_lead"
    )

    future_mask = (
        parsed.notna()
        & snapshot_time.notna()
        & (
            parsed
            > snapshot_time + CAUSAL_YEAR_RESTORE_TOLERANCE
        )
    )
    status.loc[future_mask] = (
        status.loc[future_mask]
        + "|future_relative_snapshot_suspect"
    )

    return parsed, status, year_source


# =============================================================================
# 站点状态
# =============================================================================

def normalize_station_status(
    series: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    raw = series.astype("string").str.strip()

    normalized = pd.Series(
        "other",
        index=raw.index,
        dtype="string",
    )
    row_flag = pd.Series(
        "status_unknown",
        index=raw.index,
        dtype="string",
    )
    exclusion_reason = pd.Series(
        "",
        index=raw.index,
        dtype="string",
    )

    missing = raw.isna() | raw.eq("")
    normal = raw.eq("正常")
    maintenance = raw.str.contains(
        "维护",
        na=False,
    )
    unavailable = raw.str.contains(
        "不具备运行条件",
        na=False,
    )
    stopped = raw.str.contains(
        "停运|停止运行|停站",
        regex=True,
        na=False,
    )

    normalized.loc[missing] = "unknown"
    normalized.loc[normal] = "normal"
    normalized.loc[maintenance] = "maintenance"
    normalized.loc[unavailable] = "unavailable"
    normalized.loc[stopped] = "stopped"

    row_flag.loc[normal] = "valid"
    row_flag.loc[
        maintenance | unavailable | stopped
    ] = "status_invalid"

    exclusion_reason.loc[maintenance] = "station_maintenance"
    exclusion_reason.loc[unavailable] = (
        "station_not_operational"
    )
    exclusion_reason.loc[stopped] = "station_stopped"
    exclusion_reason.loc[missing] = "station_status_missing"

    return normalized, row_flag, exclusion_reason


# =============================================================================
# 指标数值清洗
# =============================================================================

def clean_indicator(
    raw_series: pd.Series,
    field_name: str,
    spec: dict[str, Any],
) -> tuple[
    pd.Series,
    pd.Series,
    pd.Series,
    Counter,
]:
    raw = raw_series.astype("string").str.strip()

    cleaned = pd.Series(
        pd.NA,
        index=raw.index,
        dtype="Float64",
    )
    quality = pd.Series(
        "conversion_failed",
        index=raw.index,
        dtype="string",
    )
    reason = pd.Series(
        "non_numeric_unrecognized",
        index=raw.index,
        dtype="string",
    )

    missing = raw.isna() | raw.eq("")
    dash = raw.str.match(
        r"^[-—–]+$",
        na=False,
    )
    star = raw.str.match(
        r"^\*+$",
        na=False,
    )

    # 特殊占位值
    quality.loc[missing] = "missing"
    reason.loc[missing] = "raw_blank_or_null"

    quality.loc[dash & ~missing] = "reported_unavailable"
    reason.loc[dash & ~missing] = "raw_dash"

    quality.loc[star & ~missing] = "structural_not_reported"
    reason.loc[star & ~missing] = "raw_star"

    numeric_input = (
        raw
        .str.replace(",", "", regex=False)
        .str.replace("＜", "<", regex=False)
        .str.replace("＞", ">", regex=False)
    )

    # 阈值型文本（如 <0.01）不擅自取0.01或半检出限。
    threshold_text = numeric_input.str.match(
        r"^[<>≤≥]",
        na=False,
    )
    quality.loc[
        threshold_text
        & ~missing
        & ~dash
        & ~star
    ] = "conversion_failed"
    reason.loc[
        threshold_text
        & ~missing
        & ~dash
        & ~star
    ] = "threshold_text_requires_manual_rule"

    numeric = pd.to_numeric(
        numeric_input.where(
            ~missing
            & ~dash
            & ~star
            & ~threshold_text
        ),
        errors="coerce",
    ).astype("Float64")

    numeric_valid = numeric.notna()

    cleaned.loc[numeric_valid] = numeric.loc[numeric_valid]
    quality.loc[numeric_valid] = "valid"
    reason.loc[numeric_valid] = ""

    # 9999：只在程序04B证据支持的字段中作为哨兵值处理。
    if field_name in SENTINEL_9999_FIELDS:
        sentinel = numeric.eq(9999)
        cleaned.loc[sentinel] = pd.NA
        quality.loc[sentinel] = "sentinel_9999"
        reason.loc[sentinel] = (
            "audit_confirmed_9999_sentinel_pattern"
        )

    # 物理不可能值：可从建模数值中排除，但保留 *_raw。
    physical_impossible = pd.Series(
        False,
        index=raw.index,
    )

    physical_min = spec.get("physical_min")
    physical_max = spec.get("physical_max")

    if physical_min is not None:
        physical_impossible |= (
            cleaned.notna()
            & (cleaned < float(physical_min))
        )

    if physical_max is not None:
        physical_impossible |= (
            cleaned.notna()
            & (cleaned > float(physical_max))
        )

    cleaned.loc[physical_impossible] = pd.NA
    quality.loc[physical_impossible] = "physically_impossible"
    reason.loc[physical_impossible] = (
        "outside_broad_physical_bounds"
    )

    # 宽松“可疑极端值”只做标记，不删除数值。
    suspect = pd.Series(
        False,
        index=raw.index,
    )

    suspect_min = spec.get("suspect_min")
    suspect_max = spec.get("suspect_max")

    if suspect_min is not None:
        suspect |= (
            cleaned.notna()
            & (cleaned < float(suspect_min))
        )

    if suspect_max is not None:
        suspect |= (
            cleaned.notna()
            & (cleaned > float(suspect_max))
        )

    quality.loc[suspect] = "suspect_extreme"
    reason.loc[suspect] = (
        "broad_screening_threshold_only_not_deleted"
    )

    counts = Counter(
        quality.value_counts(dropna=False).to_dict()
    )

    return cleaned, quality, reason, counts


# =============================================================================
# 映射与批处理
# =============================================================================

def resolve_columns(
    available_columns: list[str],
) -> tuple[
    dict[str, str | None],
    dict[str, str | None],
]:
    meta_map = {
        target: find_alias_column(
            available_columns,
            aliases,
        )
        for target, aliases in META_FIELD_ALIASES.items()
    }

    indicator_map = {
        field_name: find_alias_column(
            available_columns,
            spec["aliases"],
        )
        for field_name, spec in INDICATOR_SPECS.items()
    }

    return meta_map, indicator_map


def get_source_series(
    df: pd.DataFrame,
    source_column: str | None,
    default: Any = pd.NA,
) -> pd.Series:
    if source_column and source_column in df.columns:
        return df[source_column]

    return pd.Series(
        default,
        index=df.index,
    )


def process_batch(
    df: pd.DataFrame,
    year: int,
    meta_map: dict[str, str | None],
    indicator_map: dict[str, str | None],
) -> tuple[
    pd.DataFrame,
    dict[str, Counter],
    pd.DataFrame,
    pd.DataFrame,
]:
    out = pd.DataFrame(index=df.index)

    # -------------------------------------------------------------------------
    # 追溯字段
    # -------------------------------------------------------------------------
    for col in [
        "source_dataset",
        "source_year",
        "coverage_status",
        "source_file",
        "source_sheet",
        "file_hash",
        "raw_row_number",
    ]:
        if col in df.columns:
            out[col] = df[col]
        else:
            out[col] = pd.NA

    # 强制来源年份，避免源列异常。
    out["source_year"] = year
    out["coverage_status"] = (
        "partial"
        if year in PARTIAL_YEARS
        else "main_period"
    )

    # -------------------------------------------------------------------------
    # 标准元字段
    # -------------------------------------------------------------------------
    out["province"] = get_source_series(
        df,
        meta_map.get("province"),
    ).astype("string")

    out["basin"] = get_source_series(
        df,
        meta_map.get("basin"),
    ).astype("string")

    out["section_name"] = get_source_series(
        df,
        meta_map.get("section_name"),
    ).astype("string")

    section_code_source = meta_map.get("section_code")
    if section_code_source:
        out["section_code"] = get_source_series(
            df,
            section_code_source,
        ).astype("string")
        section_code_series: pd.Series | None = out["section_code"]
    else:
        out["section_code"] = pd.NA
        section_code_series = None

    out["water_quality_class"] = get_source_series(
        df,
        meta_map.get("water_quality_class"),
    ).astype("string")

    out["station_status_raw"] = get_source_series(
        df,
        meta_map.get("station_status_raw"),
    ).astype("string")

    (
        out["station_status_normalized"],
        out["row_quality_flag"],
        out["row_exclusion_reason"],
    ) = normalize_station_status(
        out["station_status_raw"]
    )

    (
        out["station_id"],
        out["station_key_exact"],
        out["station_id_method"],
    ) = build_station_id_series(
        out["province"],
        out["basin"],
        out["section_name"],
        section_code_series,
    )

    # -------------------------------------------------------------------------
    # 时间
    # -------------------------------------------------------------------------
    if "snapshot_time" in df.columns:
        out["snapshot_time_raw"] = (
            df["snapshot_time"]
            .astype("string")
        )
        out["snapshot_time"] = parse_snapshot_time(
            df["snapshot_time"]
        )
    else:
        out["snapshot_time_raw"] = pd.NA
        out["snapshot_time"] = pd.NaT

    event_source = meta_map.get("event_time_raw")
    out["event_time_raw"] = get_source_series(
        df,
        event_source,
    ).astype("string")

    (
        out["event_time"],
        out["event_time_parse_status"],
        out["event_time_year_source"],
    ) = parse_event_time(
        out["event_time_raw"],
        source_year=year,
        snapshot_time=out["snapshot_time"],
    )

    out["event_time_missing"] = out[
        "event_time"
    ].isna()

    # -------------------------------------------------------------------------
    # 指标
    # -------------------------------------------------------------------------
    quality_counts: dict[str, Counter] = {}
    conversion_error_frames: list[pd.DataFrame] = []

    for field_name, spec in INDICATOR_SPECS.items():
        source_col = indicator_map.get(field_name)

        raw_col_name = f"{field_name}_raw"
        qf_col_name = f"{field_name}_quality_flag"
        reason_col_name = f"{field_name}_missing_reason"

        raw_series = get_source_series(
            df,
            source_col,
        )
        out[raw_col_name] = raw_series.astype("string")

        if source_col is None:
            out[field_name] = pd.Series(
                pd.NA,
                index=df.index,
                dtype="Float64",
            )
            out[qf_col_name] = "missing_source_column"
            out[reason_col_name] = "source_column_not_found"

            quality_counts[field_name] = Counter(
                {"missing_source_column": len(df)}
            )
            continue

        (
            cleaned,
            quality,
            missing_reason,
            counts,
        ) = clean_indicator(
            raw_series,
            field_name,
            spec,
        )

        out[field_name] = cleaned
        out[qf_col_name] = quality
        out[reason_col_name] = missing_reason
        quality_counts[field_name] = counts

        error_mask = quality.isin(
            [
                "conversion_failed",
                "physically_impossible",
                "sentinel_9999",
            ]
        )

        if error_mask.any():
            conversion_error_frames.append(
                pd.DataFrame({
                    "source_year": year,
                    "source_file": out.loc[
                        error_mask,
                        "source_file",
                    ],
                    "raw_row_number": out.loc[
                        error_mask,
                        "raw_row_number",
                    ],
                    "snapshot_time": out.loc[
                        error_mask,
                        "snapshot_time",
                    ],
                    "event_time_raw": out.loc[
                        error_mask,
                        "event_time_raw",
                    ],
                    "section_name": out.loc[
                        error_mask,
                        "section_name",
                    ],
                    "indicator": field_name,
                    "source_column": source_col,
                    "raw_value": out.loc[
                        error_mask,
                        raw_col_name,
                    ],
                    "cleaned_value": out.loc[
                        error_mask,
                        field_name,
                    ],
                    "quality_flag": out.loc[
                        error_mask,
                        qf_col_name,
                    ],
                    "reason": out.loc[
                        error_mask,
                        reason_col_name,
                    ],
                })
            )

    # -------------------------------------------------------------------------
    # 模型排除候选（只记录，不删除主表）
    # -------------------------------------------------------------------------
    excluded_mask = (
        out["row_quality_flag"].ne("valid")
        | out["event_time"].isna()
        | out["station_id"].isna()
    )

    excluded = pd.DataFrame({
        "source_year": year,
        "source_file": out.loc[
            excluded_mask,
            "source_file",
        ],
        "raw_row_number": out.loc[
            excluded_mask,
            "raw_row_number",
        ],
        "snapshot_time": out.loc[
            excluded_mask,
            "snapshot_time",
        ],
        "event_time_raw": out.loc[
            excluded_mask,
            "event_time_raw",
        ],
        "event_time": out.loc[
            excluded_mask,
            "event_time",
        ],
        "section_name": out.loc[
            excluded_mask,
            "section_name",
        ],
        "station_status_raw": out.loc[
            excluded_mask,
            "station_status_raw",
        ],
        "row_quality_flag": out.loc[
            excluded_mask,
            "row_quality_flag",
        ],
        "row_exclusion_reason": out.loc[
            excluded_mask,
            "row_exclusion_reason",
        ],
    })

    if not excluded.empty:
        reason = pd.Series(
            "",
            index=excluded.index,
            dtype="string",
        )

        status_bad = excluded[
            "row_quality_flag"
        ].ne("valid")
        time_bad = excluded[
            "event_time"
        ].isna()

        reason.loc[status_bad] = (
            "row_status_not_normal"
        )
        reason.loc[time_bad & reason.eq("")] = (
            "event_time_missing"
        )
        reason.loc[
            time_bad & ~reason.eq("")
        ] = (
            reason.loc[
                time_bad & ~reason.eq("")
            ]
            + "|event_time_missing"
        )

        excluded["model_exclusion_candidate_reason"] = reason

    conversion_errors = (
        pd.concat(
            conversion_error_frames,
            ignore_index=True,
        )
        if conversion_error_frames
        else pd.DataFrame()
    )

    return (
        out.reset_index(drop=True),
        quality_counts,
        conversion_errors,
        excluded.reset_index(drop=True),
    )


# =============================================================================
# 追溯抽查：使用哈希选取稳定的“伪随机”50条
# =============================================================================

def trace_hash(
    source_file: Any,
    raw_row_number: Any,
) -> int:
    text = f"{source_file}|{raw_row_number}"
    digest = hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()[:16]
    return int(digest, 16)


def update_traceability_sample(
    reservoir: list[tuple[int, dict[str, Any]]],
    cleaned_batch: pd.DataFrame,
    n: int = 50,
) -> None:
    needed_columns = [
        "source_file",
        "raw_row_number",
        "snapshot_time_raw",
        "snapshot_time",
        "event_time_raw",
        "event_time",
        "event_time_parse_status",
        "province",
        "basin",
        "section_name",
        "station_id",
        "station_status_raw",
        "row_quality_flag",
    ]

    for field_name in INDICATOR_SPECS:
        needed_columns.extend([
            f"{field_name}_raw",
            field_name,
            f"{field_name}_quality_flag",
        ])

    sample_source = cleaned_batch[
        [c for c in needed_columns if c in cleaned_batch.columns]
    ]

    # 每批只取哈希值最小的若干候选，避免逐行保留所有记录。
    hashes = pd.Series(
        [
            trace_hash(sf, rr)
            for sf, rr in zip(
                cleaned_batch["source_file"],
                cleaned_batch["raw_row_number"],
            )
        ],
        index=cleaned_batch.index,
        dtype="uint64",
    )

    candidate_idx = hashes.nsmallest(
        min(n, len(hashes))
    ).index

    for idx in candidate_idx:
        record = sample_source.loc[
            idx
        ].to_dict()
        h = int(hashes.loc[idx])
        reservoir.append((h, record))

    reservoir.sort(
        key=lambda item: item[0]
    )
    del reservoir[n:]


# =============================================================================
# 年度清洗
# =============================================================================

def clean_year(
    year: int,
    batch_size: int,
    overwrite: bool,
) -> dict[str, Any]:
    input_path = national_year_parquet(year)
    output_path = output_snapshot_path(year)

    if not input_path.exists():
        raise FileNotFoundError(
            f"未找到程序03年度分区：{input_path}"
        )

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"输出已存在：{output_path}\n"
            "如确认需要重跑，请添加 --overwrite"
        )

    # 删除旧的当前年度日志，避免追加到历史重跑结果。
    conversion_log_path = (
        OUTPUT_LOG_DIR
        / f"conversion_error_log_{year}.csv"
    )
    excluded_log_path = (
        OUTPUT_LOG_DIR
        / f"excluded_record_log_{year}.csv"
    )
    trace_path = (
        OUTPUT_LOG_DIR
        / f"traceability_sample_{year}.xlsx"
    )

    for path in [
        conversion_log_path,
        excluded_log_path,
        trace_path,
    ]:
        if path.exists():
            path.unlink()

    parquet_file = pq.ParquetFile(
        input_path
    )
    available_columns = list(
        parquet_file.schema_arrow.names
    )

    meta_map, indicator_map = resolve_columns(
        available_columns
    )

    # 关键字段检查
    required_meta = [
        "province",
        "basin",
        "section_name",
        "event_time_raw",
        "water_quality_class",
        "station_status_raw",
    ]

    missing_required = [
        key
        for key in required_meta
        if meta_map.get(key) is None
    ]

    if missing_required:
        raise RuntimeError(
            f"{year} 年缺少关键字段映射："
            f"{missing_required}\n"
            f"实际字段：{available_columns}"
        )

    missing_indicators = [
        field_name
        for field_name, source_col
        in indicator_map.items()
        if source_col is None
    ]

    if missing_indicators:
        print(
            f"[{year}] 注意：以下指标源列未找到，"
            f"将保留为空：{missing_indicators}"
        )

    # 汇总
    input_rows = parquet_file.metadata.num_rows
    output_rows = 0
    time_status_counter: Counter = Counter()
    row_quality_counter: Counter = Counter()
    indicator_quality_counter: dict[
        str, Counter
    ] = {
        field_name: Counter()
        for field_name in INDICATOR_SPECS
    }

    writer: pq.ParquetWriter | None = None
    trace_reservoir: list[
        tuple[int, dict[str, Any]]
    ] = []

    conversion_header_written = False
    excluded_header_written = False

    print(
        f"[{year}] 开始清洗："
        f"输入 {input_rows:,} 行，"
        f"batch_size={batch_size:,}"
    )

    processed = 0

    try:
        for batch_no, batch in enumerate(
            parquet_file.iter_batches(
                batch_size=batch_size,
            ),
            start=1,
        ):
            df = batch.to_pandas()

            (
                cleaned,
                quality_counts,
                conversion_errors,
                excluded,
            ) = process_batch(
                df,
                year,
                meta_map,
                indicator_map,
            )

            # 统计
            output_rows += len(cleaned)
            processed += len(cleaned)

            time_status_counter.update(
                cleaned[
                    "event_time_parse_status"
                ]
                .astype(str)
                .value_counts()
                .to_dict()
            )

            row_quality_counter.update(
                cleaned[
                    "row_quality_flag"
                ]
                .astype(str)
                .value_counts()
                .to_dict()
            )

            for field_name, counts in quality_counts.items():
                indicator_quality_counter[
                    field_name
                ].update(counts)

            # 追溯抽样
            update_traceability_sample(
                trace_reservoir,
                cleaned,
                n=50,
            )

            # 写年度标准化Parquet
            table = pa.Table.from_pandas(
                cleaned,
                preserve_index=False,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                )

            writer.write_table(table)

            # 写转换错误日志
            if not conversion_errors.empty:
                conversion_errors.to_csv(
                    conversion_log_path,
                    mode="a",
                    header=not conversion_header_written,
                    index=False,
                    encoding="utf-8-sig",
                )
                conversion_header_written = True

            # 写模型排除候选日志
            if not excluded.empty:
                excluded.to_csv(
                    excluded_log_path,
                    mode="a",
                    header=not excluded_header_written,
                    index=False,
                    encoding="utf-8-sig",
                )
                excluded_header_written = True

            print(
                f"    batch {batch_no:03d}："
                f"累计 {processed:,}/{input_rows:,}"
            )

    finally:
        if writer is not None:
            writer.close()

    if output_rows != input_rows:
        raise RuntimeError(
            f"{year} 年行数不一致："
            f"input={input_rows:,}, output={output_rows:,}"
        )

    # 如果某日志没有事件，也生成有表头的空CSV。
    if not conversion_log_path.exists():
        pd.DataFrame(
            columns=[
                "source_year",
                "source_file",
                "raw_row_number",
                "snapshot_time",
                "event_time_raw",
                "section_name",
                "indicator",
                "source_column",
                "raw_value",
                "cleaned_value",
                "quality_flag",
                "reason",
            ]
        ).to_csv(
            conversion_log_path,
            index=False,
            encoding="utf-8-sig",
        )

    if not excluded_log_path.exists():
        pd.DataFrame(
            columns=[
                "source_year",
                "source_file",
                "raw_row_number",
                "snapshot_time",
                "event_time_raw",
                "event_time",
                "section_name",
                "station_status_raw",
                "row_quality_flag",
                "row_exclusion_reason",
                "model_exclusion_candidate_reason",
            ]
        ).to_csv(
            excluded_log_path,
            index=False,
            encoding="utf-8-sig",
        )

    # 追溯抽查输出
    trace_df = pd.DataFrame(
        [
            record
            for _, record
            in sorted(
                trace_reservoir,
                key=lambda x: x[0],
            )
        ]
    )
    trace_df.to_excel(
        trace_path,
        index=False,
        engine="openpyxl",
    )

    # 年度清洗汇总
    summary = {
        "program_version": PROGRAM_VERSION,
        "source_year": year,
        "coverage_status": (
            "partial"
            if year in PARTIAL_YEARS
            else "main_period"
        ),
        "input_rows": int(input_rows),
        "output_rows": int(output_rows),
        "row_count_match": bool(
            input_rows == output_rows
        ),
        "output_path": str(output_path),
        "conversion_error_log": str(
            conversion_log_path
        ),
        "excluded_record_log": str(
            excluded_log_path
        ),
        "traceability_sample": str(
            trace_path
        ),
        "time_status_counter": dict(
            time_status_counter
        ),
        "row_quality_counter": dict(
            row_quality_counter
        ),
        "indicator_quality_counter": {
            k: dict(v)
            for k, v
            in indicator_quality_counter.items()
        },
        "meta_mapping": meta_map,
        "indicator_mapping": indicator_map,
    }

    print(
        f"[{year}] 完成："
        f"{output_rows:,} 行；"
        f"输出={output_path}"
    )

    return summary


# =============================================================================
# 清洗汇总工作簿
# =============================================================================

def _read_existing_sheet(
    summary_path: Path,
    sheet_name: str,
) -> pd.DataFrame:
    if not summary_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_excel(
            summary_path,
            sheet_name=sheet_name,
            engine="openpyxl",
        )
    except Exception:
        return pd.DataFrame()


def _merge_by_year(
    existing: pd.DataFrame,
    new_df: pd.DataFrame,
) -> pd.DataFrame:
    if new_df.empty:
        return existing.copy()

    if existing.empty:
        result = new_df.copy()
    else:
        years = set(
            pd.to_numeric(
                new_df["source_year"],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .tolist()
        )

        old_year_num = pd.to_numeric(
            existing["source_year"],
            errors="coerce",
        )

        kept = existing.loc[
            ~old_year_num.isin(years)
        ].copy()

        result = pd.concat(
            [kept, new_df],
            ignore_index=True,
        )

    if (
        not result.empty
        and "source_year" in result.columns
    ):
        result = (
            result
            .sort_values("source_year")
            .reset_index(drop=True)
        )

    return result


def build_summary_workbook(
    summaries: list[dict[str, Any]],
) -> Path:
    """
    v1.3继承v1.2汇总修正：
    - year_summary、indicator_quality、time_quality、
      field_mapping_applied 都会保留已经完成的其他年份；
    - 重跑某一年时，只替换该年度对应记录；
    - 不再出现“后跑年份覆盖前一年指标质量表”的问题。
    """
    summary_path = (
        OUTPUT_LOG_DIR
        / "cleaning_summary.xlsx"
    )

    existing_year = _read_existing_sheet(
        summary_path,
        "year_summary",
    )
    existing_indicator = _read_existing_sheet(
        summary_path,
        "indicator_quality",
    )
    existing_time = _read_existing_sheet(
        summary_path,
        "time_quality",
    )
    existing_mapping = _read_existing_sheet(
        summary_path,
        "field_mapping_applied",
    )

    new_year_rows = []
    indicator_rows = []
    time_rows = []
    mapping_rows = []

    for summary in summaries:
        year = summary["source_year"]

        time_counter = summary[
            "time_status_counter"
        ]
        row_counter = summary[
            "row_quality_counter"
        ]

        event_time_valid = sum(
            count
            for status, count
            in time_counter.items()
            if not (
                "missing" in status
                or "invalid_placeholder" in status
                or "parse_failed" in status
            )
        )

        new_year_rows.append({
            "source_year": year,
            "coverage_status": summary[
                "coverage_status"
            ],
            "input_rows": summary[
                "input_rows"
            ],
            "output_rows": summary[
                "output_rows"
            ],
            "row_count_match": summary[
                "row_count_match"
            ],
            "event_time_valid_rows": int(
                event_time_valid
            ),
            "event_time_valid_rate": (
                event_time_valid
                / summary["output_rows"]
                if summary["output_rows"]
                else 0.0
            ),
            "row_status_valid": int(
                row_counter.get(
                    "valid",
                    0,
                )
            ),
            "row_status_invalid": int(
                row_counter.get(
                    "status_invalid",
                    0,
                )
            ),
            "row_status_unknown": int(
                row_counter.get(
                    "status_unknown",
                    0,
                )
            ),
            "output_path": summary[
                "output_path"
            ],
        })

        for field_name, counts in summary[
            "indicator_quality_counter"
        ].items():
            total = sum(counts.values())

            for quality_flag, count in sorted(
                counts.items()
            ):
                indicator_rows.append({
                    "source_year": year,
                    "indicator": field_name,
                    "unit_standard": (
                        INDICATOR_SPECS[
                            field_name
                        ][
                            "unit_standard"
                        ]
                    ),
                    "quality_flag": quality_flag,
                    "count": int(count),
                    "rate": (
                        count / total
                        if total
                        else 0.0
                    ),
                })

        for status, count in sorted(
            summary[
                "time_status_counter"
            ].items()
        ):
            time_rows.append({
                "source_year": year,
                "event_time_parse_status": status,
                "count": int(count),
                "rate": (
                    count
                    / summary["output_rows"]
                    if summary["output_rows"]
                    else 0.0
                ),
            })

        for field_name, source_column in summary[
            "indicator_mapping"
        ].items():
            spec = INDICATOR_SPECS[
                field_name
            ]
            mapping_rows.append({
                "source_year": year,
                "standard_field": field_name,
                "source_column": source_column,
                "unit_original_confirmed": (
                    spec[
                        "unit_original_expected"
                    ]
                ),
                "unit_standard": spec[
                    "unit_standard"
                ],
                "conversion_rule_id": spec[
                    "conversion_rule_id"
                ],
                "conversion_action": (
                    "identity_no_numeric_scaling"
                ),
            })

    new_year_df = pd.DataFrame(
        new_year_rows
    )
    new_indicator_df = pd.DataFrame(
        indicator_rows
    )
    new_time_df = pd.DataFrame(
        time_rows
    )
    new_mapping_df = pd.DataFrame(
        mapping_rows
    )

    combined_year = _merge_by_year(
        existing_year,
        new_year_df,
    )
    combined_indicator = _merge_by_year(
        existing_indicator,
        new_indicator_df,
    )
    combined_time = _merge_by_year(
        existing_time,
        new_time_df,
    )
    combined_mapping = _merge_by_year(
        existing_mapping,
        new_mapping_df,
    )

    special_rules_df = pd.DataFrame([
        {
            "raw_pattern": "--",
            "applicable_fields": "all indicators",
            "numeric_action": "NaN",
            "quality_flag": "reported_unavailable",
            "evidence_status": "confirmed_for_numeric_cleaning",
            "notes": (
                "程序04B显示与维护/不具备运行条件高度相关；"
                "不解释为0。"
            ),
        },
        {
            "raw_pattern": "*",
            "applicable_fields": "all indicators",
            "numeric_action": "NaN",
            "quality_flag": "structural_not_reported",
            "evidence_status": "confirmed_for_numeric_cleaning",
            "notes": (
                "程序04B显示叶绿素a/藻密度长期结构性出现；"
                "不等同整站故障。"
            ),
        },
        {
            "raw_pattern": "9999",
            "applicable_fields": "conductivity;turbidity",
            "numeric_action": "NaN",
            "quality_flag": "sentinel_9999",
            "evidence_status": "confirmed_for_numeric_cleaning",
            "notes": (
                "仅对程序04B已观察到哨兵模式的指标应用；"
                "不跨指标泛化。"
            ),
        },
        {
            "raw_pattern": "<x / >x / ≤x / ≥x",
            "applicable_fields": "all indicators",
            "numeric_action": "NaN",
            "quality_flag": "conversion_failed",
            "evidence_status": "pending_semantic_rule",
            "notes": (
                "不自动取检出限、半检出限或阈值本身；"
                "保留原值等待后续规则。"
            ),
        },
    ])

    unit_rules_df = pd.DataFrame([
        {
            "standard_field": field_name,
            "unit_original_confirmed": spec[
                "unit_original_expected"
            ],
            "unit_standard": spec[
                "unit_standard"
            ],
            "conversion_rule_id": spec[
                "conversion_rule_id"
            ],
            "conversion_action": (
                "identity_no_numeric_scaling"
            ),
            "confirmation_status": "confirmed",
        }
        for field_name, spec
        in INDICATOR_SPECS.items()
    ])

    try:
        with pd.ExcelWriter(
            summary_path,
            engine="openpyxl",
        ) as writer:
            combined_year.to_excel(
                writer,
                sheet_name="year_summary",
                index=False,
            )
            combined_indicator.to_excel(
                writer,
                sheet_name="indicator_quality",
                index=False,
            )
            combined_time.to_excel(
                writer,
                sheet_name="time_quality",
                index=False,
            )
            combined_mapping.to_excel(
                writer,
                sheet_name="field_mapping_applied",
                index=False,
            )
            unit_rules_df.to_excel(
                writer,
                sheet_name="unit_rules",
                index=False,
            )
            special_rules_df.to_excel(
                writer,
                sheet_name="special_value_rules",
                index=False,
            )
    except PermissionError as exc:
        raise PermissionError(
            f"无法写入 {summary_path}。"
            "请先关闭WPS/Excel中的 cleaning_summary.xlsx，"
            "然后使用 --summary-only 重新生成汇总；"
            "不需要重新清洗年度Parquet。"
        ) from exc

    return summary_path


def summarize_existing_cleaned_year(
    year: int,
    batch_size: int,
) -> dict[str, Any]:
    """
    从已经成功生成的 snapshot_long_YYYY.parquet 重建年度汇总。
    用于“Parquet已完成，但 cleaning_summary.xlsx 因被WPS占用而写入失败”的情况。
    不重新清洗，也不重写标准化Parquet。
    """
    cleaned_path = output_snapshot_path(year)
    raw_path = national_year_parquet(year)

    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"未找到已清洗年度Parquet：{cleaned_path}"
        )

    if not raw_path.exists():
        raise FileNotFoundError(
            f"未找到原始年度Parquet：{raw_path}"
        )

    cleaned_pf = pq.ParquetFile(
        cleaned_path
    )
    raw_pf = pq.ParquetFile(
        raw_path
    )

    available = list(
        cleaned_pf.schema_arrow.names
    )

    required = [
        "event_time_parse_status",
        "row_quality_flag",
    ]
    required.extend(
        f"{field_name}_quality_flag"
        for field_name in INDICATOR_SPECS
    )

    missing = [
        col for col in required
        if col not in available
    ]
    if missing:
        raise RuntimeError(
            "已清洗Parquet缺少v1.1/v1.2要求字段："
            f"{missing}"
        )

    time_counter: Counter = Counter()
    row_counter: Counter = Counter()
    indicator_counter: dict[str, Counter] = {
        field_name: Counter()
        for field_name in INDICATOR_SPECS
    }

    read_columns = required

    print(
        f"[{year}] summary-only："
        f"扫描已清洗Parquet {cleaned_pf.metadata.num_rows:,} 行"
    )

    processed = 0
    for batch_no, batch in enumerate(
        cleaned_pf.iter_batches(
            batch_size=batch_size,
            columns=read_columns,
        ),
        start=1,
    ):
        df = batch.to_pandas()
        processed += len(df)

        time_counter.update(
            df["event_time_parse_status"]
            .astype(str)
            .value_counts()
            .to_dict()
        )
        row_counter.update(
            df["row_quality_flag"]
            .astype(str)
            .value_counts()
            .to_dict()
        )

        for field_name in INDICATOR_SPECS:
            qcol = f"{field_name}_quality_flag"
            indicator_counter[
                field_name
            ].update(
                df[qcol]
                .astype(str)
                .value_counts()
                .to_dict()
            )

        print(
            f"    summary batch {batch_no:03d}："
            f"累计 {processed:,}/"
            f"{cleaned_pf.metadata.num_rows:,}"
        )

    raw_columns = list(
        raw_pf.schema_arrow.names
    )
    _, indicator_map = resolve_columns(
        raw_columns
    )
    meta_map, _ = resolve_columns(
        raw_columns
    )

    return {
        "program_version": PROGRAM_VERSION,
        "source_year": year,
        "coverage_status": (
            "partial"
            if year in PARTIAL_YEARS
            else "main_period"
        ),
        "input_rows": int(
            raw_pf.metadata.num_rows
        ),
        "output_rows": int(
            cleaned_pf.metadata.num_rows
        ),
        "row_count_match": bool(
            raw_pf.metadata.num_rows
            == cleaned_pf.metadata.num_rows
        ),
        "output_path": str(
            cleaned_path
        ),
        "conversion_error_log": str(
            OUTPUT_LOG_DIR
            / f"conversion_error_log_{year}.csv"
        ),
        "excluded_record_log": str(
            OUTPUT_LOG_DIR
            / f"excluded_record_log_{year}.csv"
        ),
        "traceability_sample": str(
            OUTPUT_LOG_DIR
            / f"traceability_sample_{year}.xlsx"
        ),
        "time_status_counter": dict(
            time_counter
        ),
        "row_quality_counter": dict(
            row_counter
        ),
        "indicator_quality_counter": {
            k: dict(v)
            for k, v in indicator_counter.items()
        },
        "meta_mapping": meta_map,
        "indicator_mapping": indicator_map,
    }


def write_run_info(
    summaries: list[dict[str, Any]],
) -> Path:
    path = (
        OUTPUT_AUDIT_DIR
        / "program05_cleaning_run_info.json"
    )

    payload = {
        "program": "05_clean_water_quality_data.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(
            timespec="seconds"
        ),
        "years_processed": [
            s["source_year"]
            for s in summaries
        ],
        "principles": [
            "no interpolation",
            "no forward/backward fill",
            "no source row deletion",
            "raw values retained",
            "event_time separated from snapshot_time",
            "partial date year restored from source_year with 1-hour causal year guard",
            "partial-date candidate > snapshot_time + 1h -> source_year minus 1",
            "0-1h nominal time lead retained and flagged; no automatic time shift",
            "explicit full-year future timestamps are flagged, never automatically rewritten",
            "-- -> NaN / reported_unavailable",
            "* -> NaN / structural_not_reported",
            "9999 -> NaN only for conductivity and turbidity",
            "physically impossible numeric values -> NaN while raw is retained",
            "suspect_extreme values are retained and only flagged",
            "station IDs use exact keys only; no fuzzy merge",
        ],
    }

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return path


# =============================================================================
# 主程序
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "程序05：字段统一、时间解析、数值标准化、"
            "质量标记和年度标准化输出"
        )
    )
    parser.add_argument(
        "--year",
        type=int,
        required=True,
        choices=YEARS,
        help="处理年份：2021/2022/2023/2024/2025",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="每批读取行数，默认100000。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已经存在的该年度标准化输出。",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "不重新清洗；从已生成的年度标准化Parquet"
            "重建/补写 cleaning_summary.xlsx。"
        ),
    )
    args = parser.parse_args()

    ensure_output_dirs()

    print("=" * 90)
    print("程序05：标准化清洗国家地表水年度数据")
    print(f"版本：{PROGRAM_VERSION}")
    print("原则：不插值、不删除原始行、保留原始值与质量标记")
    print("时间规则：缺年份候选 > snapshot_time + 1h 时回退一年；0~1h仅标记")
    print(f"处理年份：{args.year}")
    print(
        "模式：summary-only"
        if args.summary_only
        else "模式：clean + summary"
    )
    print("=" * 90)

    if args.summary_only:
        summary = summarize_existing_cleaned_year(
            year=args.year,
            batch_size=max(
                10_000,
                args.batch_size,
            ),
        )
    else:
        summary = clean_year(
            year=args.year,
            batch_size=max(
                10_000,
                args.batch_size,
            ),
            overwrite=args.overwrite,
        )

    summary_path = build_summary_workbook(
        [summary]
    )
    run_info_path = write_run_info(
        [summary]
    )

    print()
    print("=" * 90)

    if args.summary_only:
        print("程序05汇总恢复完成")
        print(
            "注意：未重新清洗年度Parquet，"
            "仅从已有结果恢复/合并汇总。"
        )
    else:
        print("程序05执行完成")

    print(f"标准化数据：{summary['output_path']}")
    print(f"清洗汇总：{summary_path}")
    print(
        "转换/异常日志："
        f"{summary['conversion_error_log']}"
    )
    print(
        "模型排除候选日志："
        f"{summary['excluded_record_log']}"
    )
    print(
        "50条追溯抽查："
        f"{summary['traceability_sample']}"
    )
    print(f"运行说明：{run_info_path}")
    print()
    print("注意：")
    print("1. 本程序未做任何插值或时间对齐；")
    print("2. 主标准化表保留全部原始记录；")
    print("3. suspect_extreme 只标记，不自动删除；")
    print("4. 下一步程序06才构建 observation timeline。")
    print("=" * 90)


if __name__ == "__main__":
    main()