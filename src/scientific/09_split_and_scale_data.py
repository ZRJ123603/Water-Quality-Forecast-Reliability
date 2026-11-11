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
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = _ems_work_root() / '.'

MODEL_DATASET_DIR = _ems_work_root() / 'data/model_dataset'
MODEL_INPUT_DIR = _ems_work_root() / 'data/model_input'
CONFIG_DIR = _ems_work_root() / 'data/configs'
TABLE_DIR = _ems_work_root() / 'data/outputs/tables'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program09_duckdb'

UNSCALED_STATE_DIR = _ems_work_root() / 'data/model_dataset/unscaled_samples'
SAMPLE_INDEX_PATH = _ems_work_root() / 'data/model_dataset/sample_index_all.parquet'
STATE_MANIFEST_PATH = _ems_work_root() / 'data/model_dataset/unscaled_samples_manifest.csv'

FEATURE_DICTIONARY_PATH = _ems_work_root() / 'data/configs/feature_dictionary.xlsx'
PROGRAM08_VALIDATION_PATH = _ems_work_root() / 'data/outputs/logs/program08_validation.xlsx'

SPLIT_CONFIG_PATH = _ems_work_root() / 'data/configs/data_split_v2.xlsx'

PROGRAM_VERSION = "program09_v1.1_2026-08-08"

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]

PASSTHROUGH_PATTERNS = (
    "__observed_mask",
    "__source_missing_mask",
    "__fresh_mask_",
    "__stale_mask_",
    "__model_missing_mask_",
    "__update_flag",
    "__new_observation_flag",
    "__revision_update_flag",
    "__missing_run_left_censored",
)

LOG1P_PATTERNS = (
    "__observation_age_hours",
    "__information_delay_hours",
    "__time_since_last_valid_hours",
    "__consecutive_missing_steps",
)

PASSTHROUGH_GLOBAL = {
    "all_core_valid_mask",
    "partial_core_valid_mask",
    "all_core_missing_mask",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
}

GLOBAL_STANDARD_FEATURES = {
    "core_valid_indicator_count",
    "core_updated_indicator_count",
}


def ensure_dirs() -> None:
    for p in [
        MODEL_INPUT_DIR,
        CONFIG_DIR,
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
        "1", "true", "yes", "y", "是", "include", "纳入"
    }


def sql_ts(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def open_duckdb(db_path: Path, threads: int, memory_limit: str, temp_dir: Path):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "程序09需要DuckDB。请运行：python -m pip install duckdb"
        ) from exc

    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads = {max(1, int(threads))}")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{qpath(temp_dir)}'")
    con.execute("SET preserve_insertion_order = false")
    return con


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


def write_default_config(overwrite: bool) -> None:
    if SPLIT_CONFIG_PATH.exists() and not overwrite:
        print(f"配置已存在：{SPLIT_CONFIG_PATH}")
        return

    rows = [
        {"key": "split_strategy", "value": "annual_strict_2022_2023_2024",
         "notes": "主分析：2022训练、2023验证、2024独立测试。"},
        {"key": "train_start", "value": "2022-01-01 00:00:00",
         "notes": "最早训练样本仍受Program08 12步窗口约束。"},
        {"key": "train_end", "value": "2022-12-29 00:00:00",
         "notes": "留出72h年度边界purge。"},
        {"key": "validation_start", "value": "2023-01-01 00:00:00",
         "notes": "验证集完整年度起点。"},
        {"key": "validation_end", "value": "2023-12-29 00:00:00",
         "notes": "留出72h年度边界purge。"},
        {"key": "test_start", "value": "2024-01-01 00:00:00",
         "notes": "测试集完整未来年度起点。"},
        {"key": "test_end", "value": "2024-12-31 20:00:00",
         "notes": "实际受Program08最后可用decision_time限制。"},
        {"key": "purge_hours", "value": 72,
         "notes": "44h历史跨度+24h最长预测=68h，向上取整72h。"},
        {"key": "history_elapsed_span_hours", "value": 44,
         "notes": "来自Program08：t-44h,...,t，共12步。"},
        {"key": "max_forecast_horizon_hours", "value": 24,
         "notes": "Program08最大预测时域。"},
        {"key": "scaler_fit_split", "value": "train",
         "notes": "只能TRAIN拟合；validation/test只transform。"},
        {"key": "scaled_missing_fill_value", "value": 0.0,
         "notes": "连续特征缩放后缺失填0，同时保留missing/fresh/stale mask。"},
        {"key": "unseen_station_fraction", "value": 0.10,
         "notes": "仅生成空间泛化实验计划，不改变主时间切分。"},
        {"key": "pilot_station_count", "value": 30,
         "notes": "PILOT使用跨三年均有样本的确定性30站。"},
    ]

    notes = pd.DataFrame([
        {"item": "main temporal split",
         "description": "2022 TRAIN / 2023 VALIDATION / 2024 LOCKED TEST；2024不得反复用于调参。"},
        {"item": "purge",
         "description": "72h purge避免前一集合未来标签支持区间与下一集合历史输入区间重叠。"},
        {"item": "scaling",
         "description": "水质值z-score；age/delay/time_since_last_valid/consecutive_missing先log1p再z-score；mask和周期sin/cos不缩放。"},
        {"item": "state context",
         "description": "validation/test状态分片可包含各自最早样本所需44h历史context，但这些context不属于前一集合训练样本。"},
        {"item": "spatial robustness",
         "description": "未见站点/留一流域只生成方案；真正执行时必须在seen对象上重新fit scaler。"},
    ])

    with pd.ExcelWriter(SPLIT_CONFIG_PATH, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="config", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def read_config() -> dict[str, Any]:
    if not SPLIT_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"缺少配置：{SPLIT_CONFIG_PATH}。请先运行 --prepare-config。"
        )

    df = pd.read_excel(
        SPLIT_CONFIG_PATH,
        sheet_name="config",
        engine="openpyxl",
    )
    values = {str(r["key"]).strip(): r["value"] for _, r in df.iterrows()}

    cfg = {
        "split_strategy": str(values["split_strategy"]),
        "train_start": pd.Timestamp(values["train_start"]),
        "train_end": pd.Timestamp(values["train_end"]),
        "validation_start": pd.Timestamp(values["validation_start"]),
        "validation_end": pd.Timestamp(values["validation_end"]),
        "test_start": pd.Timestamp(values["test_start"]),
        "test_end": pd.Timestamp(values["test_end"]),
        "purge_hours": int(float(values["purge_hours"])),
        "history_span_hours": int(float(values["history_elapsed_span_hours"])),
        "max_horizon_hours": int(float(values["max_forecast_horizon_hours"])),
        "scaler_fit_split": str(values["scaler_fit_split"]).strip().lower(),
        "missing_fill_value": float(values["scaled_missing_fill_value"]),
        "unseen_station_fraction": float(values["unseen_station_fraction"]),
        "pilot_station_count": int(float(values["pilot_station_count"])),
    }

    if cfg["scaler_fit_split"] != "train":
        raise RuntimeError("Program09硬规则：scaler_fit_split必须为train。")

    if cfg["purge_hours"] < (
        cfg["history_span_hours"] + cfg["max_horizon_hours"]
    ):
        raise RuntimeError(
            "purge_hours不足：必须 >= history_elapsed_span_hours + max_forecast_horizon_hours。"
        )

    if not (
        cfg["train_start"] <= cfg["train_end"]
        < cfg["validation_start"] <= cfg["validation_end"]
        < cfg["test_start"] <= cfg["test_end"]
    ):
        raise RuntimeError("时间切分配置顺序错误。")

    return cfg


def validate_inputs() -> None:
    required = [
        SAMPLE_INDEX_PATH,
        FEATURE_DICTIONARY_PATH,
        PROGRAM08_VALIDATION_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]

    if not UNSCALED_STATE_DIR.exists():
        missing.append(str(UNSCALED_STATE_DIR))

    if missing:
        raise FileNotFoundError(
            "Program09缺少必要输入：\n" + "\n".join(missing)
        )

    v = pd.read_excel(PROGRAM08_VALIDATION_PATH, engine="openpyxl")
    if "hard_validation_pass" not in v.columns:
        raise RuntimeError(
            "program08_validation.xlsx缺少hard_validation_pass字段。"
        )
    if not parse_bool(v.loc[0, "hard_validation_pass"]):
        raise RuntimeError(
            "Program08 hard_validation_pass != TRUE，禁止Program09。"
        )


def load_feature_dictionary() -> pd.DataFrame:
    df = pd.read_excel(
        FEATURE_DICTIONARY_PATH,
        sheet_name="features",
        engine="openpyxl",
    )

    required_cols = {"feature_name", "main_model_include"}
    if not required_cols.issubset(df.columns):
        raise RuntimeError(
            f"feature_dictionary缺列：{required_cols - set(df.columns)}"
        )

    df["main_model_include_bool"] = df["main_model_include"].map(parse_bool)
    return df


def feature_transform_type(name: str) -> str:
    if name in PASSTHROUGH_GLOBAL:
        return "passthrough"
    if name in GLOBAL_STANDARD_FEATURES:
        return "standard"
    if any(p in name for p in LOG1P_PATTERNS):
        return "log1p_standard"
    if "__model_value_24h" in name:
        return "standard"
    if any(p in name for p in PASSTHROUGH_PATTERNS):
        return "passthrough"
    return "passthrough"


def paths_for_mode(pilot: bool) -> dict[str, Path]:
    root = MODEL_INPUT_DIR / ("pilot" if pilot else "")
    root.mkdir(parents=True, exist_ok=True)

    return {
        "root": root,
        "train_dir": root / "train",
        "validation_dir": root / "validation",
        "test_dir": root / "test",
        "train_index": root / "sample_index_train.parquet",
        "validation_index": root / "sample_index_validation.parquet",
        "test_index": root / "sample_index_test.parquet",
        "train_csv": root / "sample_index_train.csv",
        "validation_csv": root / "sample_index_validation.csv",
        "test_csv": root / "sample_index_test.csv",
        "summary": TABLE_DIR / (
            "split_sample_summary_pilot.xlsx"
            if pilot else "split_sample_summary.xlsx"
        ),
        "validation": LOG_DIR / (
            "program09_validation_pilot.xlsx"
            if pilot else "program09_validation.xlsx"
        ),
        "run_info": AUDIT_DIR / (
            "program09_run_info_pilot.json"
            if pilot else "program09_run_info.json"
        ),
        "scaler": CONFIG_DIR / (
            "scaler_parameters_pilot.json"
            if pilot else "scaler_parameters_v1.json"
        ),
        "feature_dict_scaled": CONFIG_DIR / (
            "feature_dictionary_scaled_pilot.xlsx"
            if pilot else "feature_dictionary_scaled_v1.xlsx"
        ),
        "unseen_station": CONFIG_DIR / (
            "unseen_station_split_pilot.xlsx"
            if pilot else "unseen_station_split.xlsx"
        ),
        "basin_split": CONFIG_DIR / (
            "leave_one_basin_split_pilot.xlsx"
            if pilot else "leave_one_basin_split.xlsx"
        ),
    }


def create_views(con: Any) -> str:
    state_glob = qpath(UNSCALED_STATE_DIR / "**" / "*.parquet")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW sample_index AS
        SELECT *
        FROM read_parquet('{qpath(SAMPLE_INDEX_PATH)}')
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW states AS
        SELECT *
        FROM read_parquet('{state_glob}', hive_partitioning=true)
        """
    )
    return state_glob


def create_scope_stations(
    con: Any,
    cfg: dict[str, Any],
    pilot: bool,
) -> int:
    con.execute("DROP TABLE IF EXISTS scope_stations")

    if not pilot:
        con.execute(
            """
            CREATE TABLE scope_stations AS
            SELECT DISTINCT station_id
            FROM sample_index
            """
        )
    else:
        con.execute(
            f"""
            CREATE TABLE scope_stations AS
            WITH c AS (
                SELECT
                    station_id,
                    sum(CASE
                        WHEN decision_time >= TIMESTAMP '{sql_ts(cfg["train_start"])}'
                         AND decision_time <= TIMESTAMP '{sql_ts(cfg["train_end"])}'
                        THEN 1 ELSE 0 END) AS n_train,
                    sum(CASE
                        WHEN decision_time >= TIMESTAMP '{sql_ts(cfg["validation_start"])}'
                         AND decision_time <= TIMESTAMP '{sql_ts(cfg["validation_end"])}'
                        THEN 1 ELSE 0 END) AS n_validation,
                    sum(CASE
                        WHEN decision_time >= TIMESTAMP '{sql_ts(cfg["test_start"])}'
                         AND decision_time <= TIMESTAMP '{sql_ts(cfg["test_end"])}'
                        THEN 1 ELSE 0 END) AS n_test
                FROM sample_index
                GROUP BY station_id
            )
            SELECT station_id
            FROM c
            WHERE n_train > 0
              AND n_validation > 0
              AND n_test > 0
            ORDER BY hash(station_id)
            LIMIT {cfg["pilot_station_count"]}
            """
        )

    return int(
        con.execute("SELECT COUNT(*) FROM scope_stations").fetchone()[0]
    )


def split_where(split: str, cfg: dict[str, Any]) -> str:
    if split == "train":
        start, end = cfg["train_start"], cfg["train_end"]
    elif split == "validation":
        start, end = cfg["validation_start"], cfg["validation_end"]
    elif split == "test":
        start, end = cfg["test_start"], cfg["test_end"]
    else:
        raise ValueError(split)

    return (
        f"decision_time >= TIMESTAMP '{sql_ts(start)}' "
        f"AND decision_time <= TIMESTAMP '{sql_ts(end)}'"
    )


def build_raw_split_tables(
    con: Any,
    cfg: dict[str, Any],
) -> dict[str, int]:
    print("[1/9] 按年度严格切分TRAIN/VALIDATION/TEST并应用72h purge……")

    counts = {}
    for split in ["train", "validation", "test"]:
        con.execute(f"DROP TABLE IF EXISTS idx_{split}_raw")
        con.execute(
            f"""
            CREATE TABLE idx_{split}_raw AS
            SELECT i.*
            FROM sample_index i
            INNER JOIN scope_stations s
                ON i.station_id=s.station_id
            WHERE {split_where(split, cfg)}
            """
        )
        counts[split] = int(
            con.execute(
                f"SELECT COUNT(*) FROM idx_{split}_raw"
            ).fetchone()[0]
        )

    return counts


def build_split_state_ranges(con: Any) -> None:
    for split in ["train", "validation", "test"]:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {split}_station_ranges AS
            SELECT
                station_id,
                min(input_start) AS state_start,
                max(input_end) AS state_end
            FROM idx_{split}_raw
            GROUP BY station_id
            """
        )


def fit_feature_scalers(
    con: Any,
    feature_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    print("[2/9] 仅使用TRAIN拟合输入特征scaler……")

    main_features = (
        feature_df.loc[
            feature_df["main_model_include_bool"],
            "feature_name",
        ]
        .astype(str)
        .tolist()
    )

    state_columns = set(
        con.execute("DESCRIBE states").df()["column_name"].astype(str)
    )
    missing = [f for f in main_features if f not in state_columns]
    if missing:
        raise RuntimeError(
            "feature_dictionary中的主模型特征在Program08状态分片中不存在：\n"
            + "\n".join(missing[:30])
        )

    scalable = [
        f
        for f in main_features
        if feature_transform_type(f) in {"standard", "log1p_standard"}
    ]
    if not scalable:
        raise RuntimeError("没有找到需要拟合scaler的连续特征。")

    stats_exprs = []

    for i, f in enumerate(scalable):
        t = feature_transform_type(f)
        x = (
            f'ln(1 + "{f}")'
            if t == "log1p_standard"
            else f'"{f}"'
        )

        stats_exprs.extend([
            f'avg({x}) AS "f{i}__mean"',
            f'stddev_samp({x}) AS "f{i}__std"',
            f'quantile_cont({x}, 0.01) AS "f{i}__p01"',
            f'quantile_cont({x}, 0.50) AS "f{i}__p50"',
            f'quantile_cont({x}, 0.99) AS "f{i}__p99"',
            f'count({x}) AS "f{i}__n"',
        ])

    row = con.execute(
        f"""
        SELECT
            {", ".join(stats_exprs)}
        FROM states st
        INNER JOIN train_station_ranges r
            ON st.station_id=r.station_id
           AND st.decision_time >= r.state_start
           AND st.decision_time <= r.state_end
        """
    ).df().iloc[0]

    feature_scalers: dict[str, Any] = {}
    scaler_rows = []

    for i, f in enumerate(scalable):
        mean = row[f"f{i}__mean"]
        std = row[f"f{i}__std"]
        p01 = row[f"f{i}__p01"]
        p50 = row[f"f{i}__p50"]
        p99 = row[f"f{i}__p99"]
        n = int(row[f"f{i}__n"] or 0)

        if pd.isna(mean):
            raise RuntimeError(f"TRAIN无法拟合特征 {f}：没有有效值。")

        constant = pd.isna(std) or float(std) <= 1e-12
        if constant:
            std = 1.0

        item = {
            "transform": feature_transform_type(f),
            "mean": float(mean),
            "std": float(std),
            "p01_train": None if pd.isna(p01) else float(p01),
            "p50_train": None if pd.isna(p50) else float(p50),
            "p99_train": None if pd.isna(p99) else float(p99),
            "n_nonmissing_train": n,
            "scaled_missing_fill_value": cfg["missing_fill_value"],
            "constant_feature_guard": bool(constant),
        }

        feature_scalers[f] = item
        scaler_rows.append({"feature_name": f, **item})

    transform_rows = []
    for f in main_features:
        transform_rows.append({
            "feature_name": f,
            "transform": feature_transform_type(f),
            "main_model_include": 1,
        })

    merged = pd.DataFrame(transform_rows).merge(
        pd.DataFrame(scaler_rows),
        on=["feature_name", "transform"],
        how="left",
    )

    return feature_scalers, merged


def fit_label_scalers(
    con: Any,
) -> tuple[dict[str, Any], pd.DataFrame]:
    print("[3/9] 仅使用TRAIN拟合5目标×3时域label scaler……")

    scalers: dict[str, Any] = {}
    rows = []

    for target in TARGETS:
        for h in HORIZONS:
            label_col = f"{target}__label_{h}h"
            mask_col = f"{target}__label_mask_{h}h"
            key = f"{target}__{h}h"

            r = con.execute(
                f"""
                SELECT
                    avg("{label_col}") AS mean,
                    stddev_samp("{label_col}") AS std,
                    quantile_cont("{label_col}", 0.01) AS p01,
                    quantile_cont("{label_col}", 0.50) AS p50,
                    quantile_cont("{label_col}", 0.99) AS p99,
                    count("{label_col}") AS n
                FROM idx_train_raw
                WHERE "{mask_col}"=1
                  AND "{label_col}" IS NOT NULL
                """
            ).df().iloc[0]

            if pd.isna(r["mean"]):
                raise RuntimeError(f"TRAIN标签为空：{key}")

            std = r["std"]
            constant = pd.isna(std) or float(std) <= 1e-12
            if constant:
                std = 1.0

            item = {
                "transform": "standard",
                "mean": float(r["mean"]),
                "std": float(std),
                "p01_train": None if pd.isna(r["p01"]) else float(r["p01"]),
                "p50_train": None if pd.isna(r["p50"]) else float(r["p50"]),
                "p99_train": None if pd.isna(r["p99"]) else float(r["p99"]),
                "n_train": int(r["n"] or 0),
                "constant_guard": bool(constant),
            }
            scalers[key] = item
            rows.append({
                "target": target,
                "horizon_hours": h,
                **item,
            })

    return scalers, pd.DataFrame(rows)


def write_scaler_json(
    path: Path,
    cfg: dict[str, Any],
    feature_scalers: dict[str, Any],
    label_scalers: dict[str, Any],
    pilot: bool,
) -> None:
    payload = {
        "program_version": PROGRAM_VERSION,
        "mode": "pilot" if pilot else "formal",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "fit_split": "train",
        "validation_refit_performed": False,
        "test_refit_performed": False,
        "scaled_missing_fill_value": cfg["missing_fill_value"],
        "feature_scalers": feature_scalers,
        "label_scalers": label_scalers,
        "binary_and_cyclic_features_scaled": False,
        "class_weight_status": (
            "not_applicable_in_program09; risk labels are created later"
        ),
    }

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_scaled_state_select(
    feature_df: pd.DataFrame,
    feature_scalers: dict[str, Any],
    cfg: dict[str, Any],
) -> str:
    main_features = (
        feature_df.loc[
            feature_df["main_model_include_bool"],
            "feature_name",
        ]
        .astype(str)
        .tolist()
    )

    cols = [
        "st.station_id",
        "st.province",
        "st.basin",
        "st.section_name",
        "st.decision_time",
    ]

    for f in main_features:
        t = feature_transform_type(f)

        if t == "passthrough":
            cols.append(f'st."{f}" AS "{f}"')
            continue

        s = feature_scalers[f]
        mean = repr(float(s["mean"]))
        std = repr(float(s["std"]))
        fill = repr(float(cfg["missing_fill_value"]))

        x = (
            f'ln(1 + st."{f}")'
            if t == "log1p_standard"
            else f'st."{f}"'
        )

        cols.append(
            f"""
            CASE
                WHEN st."{f}" IS NULL THEN {fill}
                ELSE ({x} - {mean}) / {std}
            END AS "{f}"
            """
        )

    return ", ".join(cols)


def write_split_state_shards(
    con: Any,
    split: str,
    out_dir: Path,
    feature_df: pd.DataFrame,
    feature_scalers: dict[str, Any],
    cfg: dict[str, Any],
) -> int:
    safe_remove(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    select_cols = build_scaled_state_select(
        feature_df,
        feature_scalers,
        cfg,
    )

    con.execute(
        f"""
        COPY (
            SELECT
                {select_cols},
                CAST(EXTRACT(YEAR FROM st.decision_time) AS INTEGER) AS state_year,
                CAST(EXTRACT(MONTH FROM st.decision_time) AS INTEGER) AS state_month
            FROM states st
            INNER JOIN {split}_station_ranges r
                ON st.station_id=r.station_id
               AND st.decision_time >= r.state_start
               AND st.decision_time <= r.state_end
        )
        TO '{qpath(out_dir)}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            PARTITION_BY (state_year, state_month)
        )
        """
    )

    glob = qpath(out_dir / "**" / "*.parquet")
    return int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{glob}', hive_partitioning=true)
            """
        ).fetchone()[0]
    )


def scaled_index_query(
    split: str,
    label_scalers: dict[str, Any],
) -> str:
    extras = []

    for target in TARGETS:
        for h in HORIZONS:
            key = f"{target}__{h}h"
            s = label_scalers[key]
            mean = repr(float(s["mean"]))
            std = repr(float(s["std"]))
            label_col = f"{target}__label_{h}h"
            mask_col = f"{target}__label_mask_{h}h"
            scaled_col = f"{target}__label_scaled_{h}h"

            extras.append(
                f"""
                CASE
                    WHEN "{mask_col}"=1 AND "{label_col}" IS NOT NULL
                    THEN ("{label_col}" - {mean}) / {std}
                    ELSE NULL
                END AS "{scaled_col}"
                """
            )

    return f"""
        SELECT
            *,
            {", ".join(extras)}
        FROM idx_{split}_raw
        ORDER BY station_id, decision_time
    """


def write_split_indexes(
    con: Any,
    paths: dict[str, Path],
    label_scalers: dict[str, Any],
    skip_csv: bool,
) -> dict[str, int]:
    print("[4/9] 写入train/validation/test样本索引并仅使用TRAIN scaler转换标签……")

    counts = {}

    for split in ["train", "validation", "test"]:
        p = paths[f"{split}_index"]
        safe_remove(p)

        q = scaled_index_query(split, label_scalers)

        con.execute(
            f"""
            COPY ({q})
            TO '{qpath(p)}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        counts[split] = int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{qpath(p)}')"
            ).fetchone()[0]
        )

        if not skip_csv:
            csv_path = paths[f"{split}_csv"]
            safe_remove(csv_path)
            con.execute(
                f"""
                COPY (
                    SELECT
                        sample_id,
                        station_id,
                        decision_time,
                        input_start,
                        input_end,
                        target_time_4h,
                        target_time_12h,
                        target_time_24h,
                        label_available_count
                    FROM read_parquet('{qpath(p)}')
                )
                TO '{qpath(csv_path)}'
                (HEADER, DELIMITER ',')
                """
            )

    return counts


def build_station_metadata(con: Any) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE station_meta AS
        SELECT
            station_id,
            any_value(province) AS province,
            any_value(basin) AS basin,
            any_value(section_name) AS section_name
        FROM states
        GROUP BY station_id
        """
    )


def build_spatial_split_plans(
    con: Any,
    cfg: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    print("[5/9] 生成未见站点与leave-one-basin空间泛化方案……")

    build_station_metadata(con)

    station_counts = con.execute(
        """
        WITH tr AS (
            SELECT station_id, count(*) AS n_train
            FROM idx_train_raw GROUP BY station_id
        ),
        va AS (
            SELECT station_id, count(*) AS n_validation
            FROM idx_validation_raw GROUP BY station_id
        ),
        te AS (
            SELECT station_id, count(*) AS n_test
            FROM idx_test_raw GROUP BY station_id
        )
        SELECT
            m.station_id,
            m.province,
            m.basin,
            m.section_name,
            coalesce(tr.n_train,0) AS n_train,
            coalesce(va.n_validation,0) AS n_validation,
            coalesce(te.n_test,0) AS n_test
        FROM station_meta m
        INNER JOIN scope_stations s
            ON m.station_id=s.station_id
        LEFT JOIN tr ON m.station_id=tr.station_id
        LEFT JOIN va ON m.station_id=va.station_id
        LEFT JOIN te ON m.station_id=te.station_id
        """
    ).df()

    eligible = station_counts.loc[
        (station_counts["n_train"] > 0)
        & (station_counts["n_validation"] > 0)
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "无法构建unseen station方案：没有TRAIN+VALIDATION均有样本的站。"
        )

    eligible["_hash"] = eligible["station_id"].astype(str).map(
        lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()
    )
    eligible = eligible.sort_values("_hash").reset_index(drop=True)

    holdout_n = max(
        1,
        int(round(len(eligible) * cfg["unseen_station_fraction"]))
    )
    holdout_ids = set(
        eligible.head(holdout_n)["station_id"].astype(str)
    )

    station_counts["spatial_assignment"] = station_counts["station_id"].astype(str).map(
        lambda x: "unseen_holdout" if x in holdout_ids else "seen_development"
    )
    station_counts["requires_refit_scaler_for_spatial_experiment"] = True
    station_counts["selection_rule"] = (
        "deterministic_sha256_among_stations_with_train_and_validation_samples"
    )

    unseen_summary = pd.DataFrame([{
        "eligible_stations": len(eligible),
        "unseen_station_fraction": cfg["unseen_station_fraction"],
        "unseen_station_count": holdout_n,
        "seen_station_count": len(eligible) - holdout_n,
        "selection_used_test_performance": False,
        "main_temporal_split_unchanged": True,
        "spatial_experiment_must_refit_scaler_on_seen_only": True,
    }])

    with pd.ExcelWriter(
        paths["unseen_station"],
        engine="openpyxl",
    ) as writer:
        station_counts.to_excel(
            writer,
            sheet_name="station_assignment",
            index=False,
        )
        unseen_summary.to_excel(
            writer,
            sheet_name="summary",
            index=False,
        )

    basin = (
        station_counts.groupby("basin", dropna=False)
        .agg(
            stations=("station_id", "nunique"),
            train_samples=("n_train", "sum"),
            validation_samples=("n_validation", "sum"),
            test_samples=("n_test", "sum"),
        )
        .reset_index()
    )

    basin["fold_name"] = [
        f"leave_one_basin_{i+1:03d}"
        for i in range(len(basin))
    ]
    basin["held_out_basin"] = basin["basin"]
    basin["eligible_basic"] = (
        (basin["stations"] >= 10)
        & (basin["test_samples"] >= 1000)
    )
    basin["requires_refit_scaler_without_heldout_basin"] = True
    basin["selection_used_test_performance"] = False

    with pd.ExcelWriter(
        paths["basin_split"],
        engine="openpyxl",
    ) as writer:
        basin.to_excel(
            writer,
            sheet_name="basin_folds",
            index=False,
        )
        pd.DataFrame([
            {
                "rule": "leave-one-basin",
                "description": (
                    "每个fold整体holdout一个流域；真正执行时必须排除该流域并重新fit scaler/embedding。"
                ),
            },
            {
                "rule": "eligible_basic",
                "description": (
                    "仅用于样本规模可运行性提示，不得依据模型测试效果事后挑选流域。"
                ),
            },
        ]).to_excel(
            writer,
            sheet_name="notes",
            index=False,
        )


def write_scaled_state_shards(
    con: Any,
    feature_df: pd.DataFrame,
    feature_scalers: dict[str, Any],
    cfg: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, int]:
    print("[6/9] 使用TRAIN scaler生成train/validation/test标准化状态分片……")

    counts = {}
    for split in ["train", "validation", "test"]:
        out_dir = paths[f"{split}_dir"] / "state_shards"
        counts[split] = write_split_state_shards(
            con,
            split,
            out_dir,
            feature_df,
            feature_scalers,
            cfg,
        )
    return counts


def validate_splits(
    con: Any,
    cfg: dict[str, Any],
    paths: dict[str, Path],
    split_counts: dict[str, int],
    state_counts: dict[str, int],
) -> pd.DataFrame:
    print("[7/9] 执行时间边界、sample_id与scaler泄漏硬验证……")

    overlap_train_val = int(
        con.execute(
            """
            SELECT count(*)
            FROM idx_train_raw a
            INNER JOIN idx_validation_raw b USING(sample_id)
            """
        ).fetchone()[0]
    )

    overlap_train_test = int(
        con.execute(
            """
            SELECT count(*)
            FROM idx_train_raw a
            INNER JOIN idx_test_raw b USING(sample_id)
            """
        ).fetchone()[0]
    )

    overlap_val_test = int(
        con.execute(
            """
            SELECT count(*)
            FROM idx_validation_raw a
            INNER JOIN idx_test_raw b USING(sample_id)
            """
        ).fetchone()[0]
    )

    boundary = con.execute(
        """
        SELECT
            (SELECT max(target_time_24h) FROM idx_train_raw)
                AS max_train_target_24h,
            (SELECT min(input_start) FROM idx_validation_raw)
                AS min_validation_input_start,
            (SELECT max(target_time_24h) FROM idx_validation_raw)
                AS max_validation_target_24h,
            (SELECT min(input_start) FROM idx_test_raw)
                AS min_test_input_start
        """
    ).df().iloc[0]

    train_val_support_disjoint = (
        pd.Timestamp(boundary["max_train_target_24h"])
        < pd.Timestamp(boundary["min_validation_input_start"])
    )
    val_test_support_disjoint = (
        pd.Timestamp(boundary["max_validation_target_24h"])
        < pd.Timestamp(boundary["min_test_input_start"])
    )

    scaler_payload = json.loads(
        paths["scaler"].read_text(encoding="utf-8")
    )
    scaler_fit_train_only = (
        scaler_payload.get("fit_split") == "train"
        and scaler_payload.get("validation_refit_performed") is False
        and scaler_payload.get("test_refit_performed") is False
    )

    output_index_counts_match = True
    for split in ["train", "validation", "test"]:
        n = int(
            con.execute(
                f"""
                SELECT count(*)
                FROM read_parquet('{qpath(paths[f"{split}_index"])}')
                """
            ).fetchone()[0]
        )
        if n != split_counts[split]:
            output_index_counts_match = False

    row = {
        "program_version": PROGRAM_VERSION,
        "split_strategy": cfg["split_strategy"],
        "purge_hours": cfg["purge_hours"],
        "train_samples": split_counts["train"],
        "validation_samples": split_counts["validation"],
        "test_samples": split_counts["test"],
        "train_state_rows": state_counts["train"],
        "validation_state_rows": state_counts["validation"],
        "test_state_rows": state_counts["test"],
        "train_validation_sample_id_overlap": overlap_train_val,
        "train_test_sample_id_overlap": overlap_train_test,
        "validation_test_sample_id_overlap": overlap_val_test,
        "max_train_target_time_24h": boundary["max_train_target_24h"],
        "min_validation_input_start": boundary["min_validation_input_start"],
        "train_validation_support_disjoint": bool(train_val_support_disjoint),
        "max_validation_target_time_24h": boundary["max_validation_target_24h"],
        "min_test_input_start": boundary["min_test_input_start"],
        "validation_test_support_disjoint": bool(val_test_support_disjoint),
        "scaler_fit_train_only": bool(scaler_fit_train_only),
        "validation_refit_performed": False,
        "test_refit_performed": False,
        "output_index_counts_match": bool(output_index_counts_match),
        "test_locked_for_model_selection": True,
        "random_split_used": False,
        "per_year_scaler_used": False,
        "hard_validation_pass": bool(
            overlap_train_val == 0
            and overlap_train_test == 0
            and overlap_val_test == 0
            and train_val_support_disjoint
            and val_test_support_disjoint
            and scaler_fit_train_only
            and output_index_counts_match
            and all(split_counts[s] > 0 for s in split_counts)
        ),
    }

    df = pd.DataFrame([row])
    df.to_excel(paths["validation"], index=False, engine="openpyxl")
    return df


def build_summary(
    con: Any,
    paths: dict[str, Path],
    split_counts: dict[str, int],
    feature_scaler_df: pd.DataFrame,
    label_scaler_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> None:
    print("[8/9] 生成split_sample_summary与标准化特征说明……")
    print("      v1.1：修复DuckDB GROUP BY兼容性，并减少target×horizon重复扫描。")

    overall = pd.DataFrame([
        {"split": "train", "samples": split_counts["train"]},
        {"split": "validation", "samples": split_counts["validation"]},
        {"split": "test", "samples": split_counts["test"]},
    ])

    # 每个split只扫描一次，统一汇总15个label mask。
    task_rows = []

    for split in ["train", "validation", "test"]:
        exprs = []
        specs = []

        for target in TARGETS:
            for h in HORIZONS:
                mask_col = f"{target}__label_mask_{h}h"
                alias = f"m__{target}__{h}h"
                exprs.append(
                    f'coalesce(sum("{mask_col}"), 0)::BIGINT AS "{alias}"'
                )
                specs.append((target, h, alias))

        row = con.execute(
            f"""
            SELECT
                {", ".join(exprs)}
            FROM idx_{split}_raw
            """
        ).df().iloc[0]

        for target, h, alias in specs:
            n = int(row[alias] or 0)

            task_rows.append({
                "split": split,
                "target": target,
                "horizon_hours": h,
                "label_available_samples": n,
                "split_sample_rows": split_counts[split],
                "label_rate_within_split": (
                    n / split_counts[split]
                    if split_counts[split]
                    else math.nan
                ),
            })

    task_df = pd.DataFrame(task_rows)

    # DuckDB兼容写法：三个UNION分支均按第2列分组，
    # 避免部分版本无法在GROUP BY中解析SELECT别名decision_year。
    year_df = con.execute(
        """
        SELECT
            'train' AS split,
            extract(year from decision_time)::INTEGER AS decision_year,
            count(*)::BIGINT AS samples
        FROM idx_train_raw
        GROUP BY 2

        UNION ALL

        SELECT
            'validation' AS split,
            extract(year from decision_time)::INTEGER AS decision_year,
            count(*)::BIGINT AS samples
        FROM idx_validation_raw
        GROUP BY 2

        UNION ALL

        SELECT
            'test' AS split,
            extract(year from decision_time)::INTEGER AS decision_year,
            count(*)::BIGINT AS samples
        FROM idx_test_raw
        GROUP BY 2

        ORDER BY decision_year, split
        """
    ).df()

    with pd.ExcelWriter(paths["summary"], engine="openpyxl") as writer:
        overall.to_excel(
            writer,
            sheet_name="split_overall",
            index=False,
        )
        task_df.to_excel(
            writer,
            sheet_name="target_horizon",
            index=False,
        )
        year_df.to_excel(
            writer,
            sheet_name="by_year",
            index=False,
        )
        feature_scaler_df.to_excel(
            writer,
            sheet_name="feature_scalers",
            index=False,
        )
        label_scaler_df.to_excel(
            writer,
            sheet_name="label_scalers",
            index=False,
        )
        validation_df.to_excel(
            writer,
            sheet_name="leakage_audit",
            index=False,
        )

    with pd.ExcelWriter(
        paths["feature_dict_scaled"],
        engine="openpyxl",
    ) as writer:
        feature_scaler_df.to_excel(
            writer,
            sheet_name="features",
            index=False,
        )
        pd.DataFrame([
            {
                "rule": "fit source",
                "description": "所有均值/标准差/分位数仅来自TRAIN。",
            },
            {
                "rule": "missing",
                "description": (
                    "需要缩放的连续特征缺失后填0；"
                    "missing/fresh/stale状态由显式mask保留。"
                ),
            },
            {
                "rule": "validation/test",
                "description": "只transform，不重新fit。",
            },
        ]).to_excel(
            writer,
            sheet_name="rules",
            index=False,
        )


def write_run_info(
    paths: dict[str, Path],
    cfg: dict[str, Any],
    pilot: bool,
    scope_stations: int,
    split_counts: dict[str, int],
    validation_df: pd.DataFrame,
) -> None:
    hashes = {
        "sample_index_all_parquet_sha256": sha256_if_exists(SAMPLE_INDEX_PATH),
        "feature_dictionary_sha256": sha256_if_exists(FEATURE_DICTIONARY_PATH),
        "program08_validation_sha256": sha256_if_exists(PROGRAM08_VALIDATION_PATH),
        "state_manifest_sha256": sha256_if_exists(STATE_MANIFEST_PATH),
        "split_config_sha256": sha256_if_exists(SPLIT_CONFIG_PATH),
        "scaler_json_sha256": sha256_if_exists(paths["scaler"]),
    }

    payload = {
        "program": "09_split_and_scale_data.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "mode": "pilot" if pilot else "formal",
        "scope_stations": scope_stations,
        "split_config": {
            k: str(v) if isinstance(v, pd.Timestamp) else v
            for k, v in cfg.items()
        },
        "split_counts": split_counts,
        "hashes": hashes,
        "scientific_guards": [
            "strict annual temporal split",
            "72h purge at annual boundaries",
            "train-only scaler fitting",
            "validation/test transform only",
            "2024 locked test",
            "no random split",
            "no per-year scaler",
            "binary masks and cyclic features not standardized",
            "spatial split plans require independent scaler refit when executed",
        ],
        "hard_validation_pass": bool(
            validation_df.loc[0, "hard_validation_pass"]
        ),
    }

    paths["run_info"].write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def run_program(
    con: Any,
    cfg: dict[str, Any],
    feature_df: pd.DataFrame,
    pilot: bool,
    overwrite: bool,
    skip_csv: bool,
) -> None:
    paths = paths_for_mode(pilot)

    outputs = [
        paths["train_dir"],
        paths["validation_dir"],
        paths["test_dir"],
        paths["train_index"],
        paths["validation_index"],
        paths["test_index"],
        paths["train_csv"],
        paths["validation_csv"],
        paths["test_csv"],
        paths["summary"],
        paths["validation"],
        paths["run_info"],
        paths["scaler"],
        paths["feature_dict_scaled"],
        paths["unseen_station"],
        paths["basin_split"],
    ]

    existing = [p for p in outputs if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Program09输出已存在。如确认重跑请添加 --overwrite：\n"
            + "\n".join(str(p) for p in existing)
        )

    if overwrite:
        for p in outputs:
            safe_remove(p)

    scope_station_count = create_scope_stations(
        con,
        cfg,
        pilot,
    )

    print(
        f"运行模式：{'PILOT' if pilot else 'FORMAL'}；"
        f"scope stations={scope_station_count:,}"
    )

    split_counts = build_raw_split_tables(con, cfg)
    build_split_state_ranges(con)

    feature_scalers, feature_scaler_df = fit_feature_scalers(
        con,
        feature_df,
        cfg,
    )

    label_scalers, label_scaler_df = fit_label_scalers(con)

    write_scaler_json(
        paths["scaler"],
        cfg,
        feature_scalers,
        label_scalers,
        pilot,
    )

    output_counts = write_split_indexes(
        con,
        paths,
        label_scalers,
        skip_csv,
    )

    if output_counts != split_counts:
        raise RuntimeError(
            f"split index行数不一致：raw={split_counts}, output={output_counts}"
        )

    build_spatial_split_plans(con, cfg, paths)

    state_counts = write_scaled_state_shards(
        con,
        feature_df,
        feature_scalers,
        cfg,
        paths,
    )

    validation_df = validate_splits(
        con,
        cfg,
        paths,
        split_counts,
        state_counts,
    )

    if not bool(validation_df.loc[0, "hard_validation_pass"]):
        raise RuntimeError(
            "Program09硬验证未通过。禁止进入Program10。"
        )

    build_summary(
        con,
        paths,
        split_counts,
        feature_scaler_df,
        label_scaler_df,
        validation_df,
    )

    print("[9/9] 写入哈希、运行审计和最终门禁……")
    write_run_info(
        paths,
        cfg,
        pilot,
        scope_station_count,
        split_counts,
        validation_df,
    )

    print()
    print("=" * 100)
    print(
        "程序09执行完成"
        + ("（PILOT）" if pilot else "")
    )
    print(f"TRAIN samples      = {split_counts['train']:,}")
    print(f"VALIDATION samples = {split_counts['validation']:,}")
    print(f"TEST samples       = {split_counts['test']:,}")
    print(f"scaler：{paths['scaler']}")
    print(f"split汇总：{paths['summary']}")
    print(f"硬验证：{paths['validation']}")
    print(f"未见站点方案：{paths['unseen_station']}")
    print(f"留一流域方案：{paths['basin_split']}")
    print()
    print("进入Program10前标准：")
    print("1. train/validation/test sample_id 两两不重复；")
    print("2. TRAIN最大24h标签时间 < VALIDATION最早input_start；")
    print("3. VALIDATION最大24h标签时间 < TEST最早input_start；")
    print("4. scaler只由TRAIN拟合；")
    print("5. validation/test没有重新拟合scaler；")
    print("6. 2024测试集锁定，不用于模型选择；")
    print("7. hard_validation_pass = TRUE。")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "程序09：固定训练/验证/测试划分，并仅用训练集拟合预处理参数"
        )
    )

    parser.add_argument("--prepare-config", action="store_true")
    parser.add_argument("--overwrite-config", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="使用30站跨2022-2024的小样本验证切分与scaler逻辑。",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-csv-index",
        action="store_true",
        help="跳过大体量CSV，仅保留完整Parquet索引。",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")

    args = parser.parse_args()

    ensure_dirs()

    print("=" * 100)
    print("程序09：严格时间切分、72h purge与训练集专属标准化")
    print(f"版本：{PROGRAM_VERSION}")
    print(f"threads={args.threads}；memory_limit={args.memory_limit}")
    print(
        "原则：2022 TRAIN；2023 VALIDATION；2024 LOCKED TEST；"
        "scaler仅TRAIN拟合。"
    )
    print("=" * 100)

    if args.prepare_config:
        write_default_config(
            overwrite=args.overwrite_config
        )
        print("Program09配置准备完成")
        print(f"配置：{SPLIT_CONFIG_PATH}")
        print()
        print("默认主切分：")
        print("- TRAIN：2022-01-01 → 2022-12-29 00:00")
        print("- PURGE：2022-12-29 04:00 → 2022-12-31 20:00")
        print("- VALIDATION：2023-01-01 → 2023-12-29 00:00")
        print("- PURGE：2023-12-29 04:00 → 2023-12-31 20:00")
        print("- TEST：2024-01-01 → Program08最后可用decision_time")
        print("- scaler：TRAIN only")
        print("- 2024：locked test")
        print()
        print("确认配置后先运行 --pilot。")
        return

    validate_inputs()
    cfg = read_config()
    feature_df = load_feature_dictionary()

    db_path = TEMP_DIR / "program09_work.duckdb"
    duck_tmp = TEMP_DIR / "duckdb_tmp"

    safe_remove(db_path)
    safe_remove(Path(str(db_path) + ".wal"))
    safe_remove(duck_tmp)
    duck_tmp.mkdir(parents=True, exist_ok=True)

    con = open_duckdb(
        db_path,
        threads=args.threads,
        memory_limit=args.memory_limit,
        temp_dir=duck_tmp,
    )

    try:
        create_views(con)

        run_program(
            con,
            cfg,
            feature_df,
            pilot=args.pilot,
            overwrite=args.overwrite,
            skip_csv=args.skip_csv_index,
        )

    finally:
        con.close()
        safe_remove(db_path)
        safe_remove(Path(str(db_path) + ".wal"))
        safe_remove(duck_tmp)


if __name__ == "__main__":
    main()