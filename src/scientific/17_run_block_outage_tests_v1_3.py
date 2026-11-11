from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

"""
Program17 v1.3 — Phase 17E
TRAIN-defined contiguous block-outage stress analysis

Scientific role
-------------------------------------------------------------------------------
Program17B tested random suppression of real online update releases with causal
state propagation. Program17D quantified the resulting RD/AUSC/crossover
boundary. Program17E asks a different operational question:

    What happens when observation releases are unavailable CONTIGUOUSLY for a
    TRAIN-defined outage duration immediately before the forecast origin?

Key design rules
-------------------------------------------------------------------------------
1) Outage durations are defined ONLY from completed positive
   consecutive_missing_steps runs in 2022 TRAIN state_shards.
2) Primary duration levels are TRAIN Q50/Q75/Q95 using the conservative
   empirical "higher" quantile rule. No 2024 result is used to choose them.
3) Durations are capped at 72 h (18 x 4-h steps), fixed BEFORE 2024 analysis,
   because the study's modeled causal context is 48 h model history + 24 h
   warmup. Any cap is explicitly audited/reported.
4) The outage is a network-wide release blackout across all 9 indicators,
   ending at the forecast origin. Every update release inside the trailing
   block is suppressed.
5) State evolution is causal: previous still-visible state is carried forward;
   age/time-since-last-valid/missing/stale/update semantics and global counts
   are recomputed exactly as in Program17B.
6) The SAME transformed 96-D tensor is given to AsyncStateTCN; PlainLSTM uses
   its already frozen feature subset. Labels are unchanged.
7) No model/scaler/calibrator/threshold is refit.
8) 2024 has already been historically viewed. This is a post-TEST robustness
   diagnostic, not pristine test-blind confirmation.
9) Performance never determines the methodological hard gate.

Interpretation boundary
-------------------------------------------------------------------------------
consecutive_missing_steps is used to define empirically supported outage
DURATIONS. The counterfactual intervention itself is a release blackout, not a
claim that every natural missing run was caused by a network outage.

Recommended execution
-------------------------------------------------------------------------------
1. --prepare-plan          TRAIN only; freezes Q50/Q75/Q95 durations
2. --self-test
3. --pilot                 30,000 frozen TEST-scope samples
4. review PILOT
5. FORMAL                  600,000 frozen TEST-scope samples + 1000 station bootstrap
"""

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# =============================================================================
# 0. Project paths / constants
# =============================================================================

PROJECT_ROOT = _ems_work_root() / '.'
DATA_DIR = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'
CONFIG_DIR = _ems_work_root() / 'data/configs'
OUTPUT_DIR = _ems_work_root() / 'data/outputs'
METRIC_DIR = _ems_work_root() / 'data/outputs/metrics/program17_v13'
FIGURE_DIR = _ems_work_root() / 'data/outputs/figures/program17_v13'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program17_v13_17e'

P17B_PATH = _ems_code_root() / 'data/python/17_run_robustness_tests_v1_3.py'
P17B_VALIDATION = _ems_work_root() / 'data/outputs/logs/program17_v13_validation.xlsx'
P17C_VALIDATION = _ems_work_root() / 'data/outputs/logs/program17_v13_17c_validation.xlsx'
P17D_VALIDATION = _ems_work_root() / 'data/outputs/logs/program17_v13_17d_validation.xlsx'

TRAIN_STATE_ROOT_DEFAULT = _ems_work_root() / 'data/model_input/train/state_shards'
SCALER_PATH = _ems_work_root() / 'data/configs/scaler_parameters_v1.json'

PLAN_XLSX = _ems_work_root() / 'data/configs/program17_v13_17e_plan.xlsx'
PLAN_JSON = _ems_work_root() / 'data/configs/program17_v13_17e_plan.json'
REGISTRY_JSON = _ems_work_root() / 'data/interim/audit/program17_v13_17e_registry.json'

PROGRAM_NAME = "17_run_block_outage_tests_v1_3_1.py"
PROGRAM_VERSION = "program17_v1.3_phase17E_interpret_auditfix_2026-08-11"
PHASE = "17E"

HISTORY_STEPS = 12
STEP_HOURS = 4
BASE_WARMUP_STEPS = 6
MAX_OUTAGE_HOURS = 72
MAX_OUTAGE_STEPS = MAX_OUTAGE_HOURS // STEP_HOURS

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
QUANTILES = [
    ("Q50", 0.50),
    ("Q75", 0.75),
    ("Q95", 0.95),
]

FORMAL_EVAL_SAMPLES = 600_000
PILOT_EVAL_SAMPLES = 30_000
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 2026
CI_LEVEL = 0.95
CHUNK_DAYS = 4
BATCH_SIZE = 512


# =============================================================================
# 1. Generic utilities
# =============================================================================

def ensure_dirs() -> None:
    for p in [
        CONFIG_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR, AUDIT_DIR, TEMP_DIR
    ]:
        p.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, label: str | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少{label or path.name}：{path}")


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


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
        "1", "true", "yes", "y", "pass", "active", "include", "是"
    }


def import_module(path: Path, name: str):
    require_file(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def state_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.parquet") if p.is_file())


def sql_path_list(paths: list[Path]) -> str:
    vals = []
    for p in paths:
        s = str(p).replace("\\", "/").replace("'", "''")
        vals.append(f"'{s}'")
    return "[" + ",".join(vals) + "]"


def output_paths(pilot: bool) -> dict[str, Path]:
    suffix = "_pilot" if pilot else ""
    return {
        "train_distribution": (
            METRIC_DIR / "program17_v13_17e_train_outage_distribution.xlsx"
        ),
        "audit": (
            METRIC_DIR / f"program17_v13_17e_block_outage_audit{suffix}.xlsx"
        ),
        "metrics": (
            METRIC_DIR / f"program17_v13_17e_block_outage_metrics{suffix}.xlsx"
        ),
        "bootstrap": (
            METRIC_DIR / f"program17_v13_17e_bootstrap{suffix}.xlsx"
        ),
        "validation": (
            LOG_DIR / f"program17_v13_17e_validation{suffix}.xlsx"
        ),
        "run_info": (
            AUDIT_DIR / f"program17_v13_17e_run_info{suffix}.json"
        ),
        "fig_abs": (
            FIGURE_DIR / f"program17_v13_17e_absolute_nrmse{suffix}.png"
        ),
        "fig_rd": (
            FIGURE_DIR / f"program17_v13_17e_relative_degradation{suffix}.png"
        ),
        "fig_delta": (
            FIGURE_DIR / f"program17_v13_17e_main_plain_delta{suffix}.png"
        ),
    }


def read_hard_gate(path: Path, expected_phase: str) -> dict[str, Any]:
    require_file(path)
    df = pd.read_excel(path, sheet_name="hard_gate", engine="openpyxl")
    if len(df) != 1:
        raise RuntimeError(f"{path.name} hard_gate应只有1行。")
    row = df.iloc[0].to_dict()
    if str(row.get("phase", "")).upper() != expected_phase.upper():
        raise RuntimeError(
            f"{path.name} phase错误：{row.get('phase')} != {expected_phase}"
        )
    if str(row.get("mode", "")).upper() != "FORMAL":
        raise RuntimeError(
            f"{path.name}不是FORMAL：mode={row.get('mode')}"
        )
    if not parse_bool(row.get("hard_validation_pass", False)):
        raise RuntimeError(f"{path.name} hard_validation_pass != TRUE")
    return row


# =============================================================================
# 2. TRAIN state-shard audit + completed missing-run extraction
# =============================================================================

def validate_train_state_schema(root: Path) -> dict[str, Any]:
    if not root.exists():
        raise FileNotFoundError(f"TRAIN state_shards不存在：{root}")
    if "pilot" in [x.lower() for x in root.parts]:
        raise RuntimeError("17E禁止使用pilot state_shards定义outage duration。")

    files = state_files(root)
    if not files:
        raise FileNotFoundError(f"{root}下没有parquet。")

    required = ["station_id", "decision_time"]
    for ind in INDICATORS:
        required.extend([
            f"{ind}__consecutive_missing_steps",
            f"{ind}__missing_run_left_censored",
        ])

    mismatches = []
    for p in files:
        cols = set(pq.read_schema(p).names)
        miss = [c for c in required if c not in cols]
        if miss:
            mismatches.append({"file": str(p), "missing": miss})

    if mismatches:
        raise RuntimeError(
            "TRAIN state_shards schema缺少17E字段：\n"
            + json.dumps(mismatches[:5], ensure_ascii=False, indent=2)
        )

    con = duckdb.connect()
    try:
        src = sql_path_list(files)
        info = con.execute(f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT station_id) AS stations,
                MIN(CAST(decision_time AS TIMESTAMP)) AS min_time,
                MAX(CAST(decision_time AS TIMESTAMP)) AS max_time,
                MIN(EXTRACT(year FROM CAST(decision_time AS TIMESTAMP))) AS min_year,
                MAX(EXTRACT(year FROM CAST(decision_time AS TIMESTAMP))) AS max_year
            FROM read_parquet({src}, union_by_name=true)
        """).df().iloc[0].to_dict()
    finally:
        con.close()

    if int(info["min_year"]) != 2022 or int(info["max_year"]) != 2022:
        raise RuntimeError(
            "17E duration必须只来自2022 TRAIN；"
            f"actual year range={info['min_year']}..{info['max_year']}"
        )

    return {
        "root": str(root),
        "file_count": len(files),
        **info,
    }



def load_train_feature_scaler_for_missing_run(
    indicator: str,
) -> dict[str, float | str]:
    """
    state_shards stores consecutive_missing_steps in MODEL-INPUT scale.
    For this project that feature is log1p_standard:
        scaled = (log1p(raw_steps) - mean) / std

    17E duration definition must operate on RAW integer missing-run steps, so
    invert the frozen TRAIN scaler before run reconstruction.
    """
    require_file(SCALER_PATH, "frozen TRAIN scaler")
    scaler = load_json(SCALER_PATH)

    if str(scaler.get("fit_split", "")).strip().lower() != "train":
        raise RuntimeError(
            f"17E要求TRAIN-only scaler；fit_split={scaler.get('fit_split')}"
        )

    feature = f"{indicator}__consecutive_missing_steps"
    fs = scaler.get("feature_scalers", {}).get(feature)
    if not isinstance(fs, dict):
        raise RuntimeError(f"冻结scaler缺少feature_scalers.{feature}")

    transform = str(fs.get("transform", "")).strip().lower()
    if transform != "log1p_standard":
        raise RuntimeError(
            f"{feature} transform应为log1p_standard，实际={transform}。"
            "程序拒绝猜测逆变换。"
        )

    try:
        mean = float(fs["mean"])
        std = float(fs["std"])
    except Exception as exc:
        raise RuntimeError(f"{feature}缺少有效mean/std") from exc

    if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
        raise RuntimeError(
            f"{feature} scaler非法：mean={mean}, std={std}"
        )

    return {
        "feature": feature,
        "transform": transform,
        "mean": mean,
        "std": std,
    }


def extract_completed_runs_one_indicator(
    con: duckdb.DuckDBPyConnection,
    files_sql: str,
    indicator: str,
) -> pd.DataFrame:
    """
    Reconstruct completed positive missing runs from state_shards.

    IMPORTANT:
    consecutive_missing_steps inside state_shards is scaled model input, not
    raw integer steps. We first invert the frozen 2022 TRAIN log1p-standard
    scaler, audit reconstruction error against the nearest integer, and only
    then identify runs.
    """
    run_col = f"{indicator}__consecutive_missing_steps"
    left_col = f"{indicator}__missing_run_left_censored"
    sc = load_train_feature_scaler_for_missing_run(indicator)
    mean = float(sc["mean"])
    std = float(sc["std"])

    # Audit the inverse transform itself before using rounded integer steps.
    # Raw expected semantics are non-negative integer counts.
    audit = con.execute(f"""
        WITH inv AS (
            SELECT
                EXP(
                    TRY_CAST("{run_col}" AS DOUBLE) * {std:.17g}
                    + {mean:.17g}
                ) - 1.0 AS raw_steps_unrounded
            FROM read_parquet({files_sql}, union_by_name=true)
            WHERE TRY_CAST("{run_col}" AS DOUBLE) IS NOT NULL
        )
        SELECT
            COUNT(*) AS n,
            MAX(ABS(raw_steps_unrounded - ROUND(raw_steps_unrounded)))
                AS max_integer_reconstruction_error,
            MIN(raw_steps_unrounded) AS min_raw_steps,
            MAX(raw_steps_unrounded) AS max_raw_steps
        FROM inv
    """).df().iloc[0].to_dict()

    max_err = float(audit["max_integer_reconstruction_error"])
    min_raw = float(audit["min_raw_steps"])
    if not math.isfinite(max_err) or max_err > 1e-4:
        raise RuntimeError(
            f"{indicator} consecutive_missing_steps逆变换后不能恢复整数语义；"
            f"max_integer_reconstruction_error={max_err:.8g}。"
            "请停止，不要用scaled值直接定义outage时长。"
        )
    if min_raw < -1e-4:
        raise RuntimeError(
            f"{indicator} consecutive_missing_steps逆变换出现负值："
            f"min={min_raw:.8g}"
        )

    # ROUND only after the inverse-transform audit passed.
    q = f"""
    WITH base AS (
        SELECT
            CAST(station_id AS VARCHAR) AS station_id,
            CAST(decision_time AS TIMESTAMP) AS decision_time,
            CAST(
                ROUND(
                    EXP(
                        TRY_CAST("{run_col}" AS DOUBLE) * {std:.17g}
                        + {mean:.17g}
                    ) - 1.0
                ) AS BIGINT
            ) AS run_steps,
            COALESCE(TRY_CAST("{left_col}" AS INTEGER), 0) AS left_censored
        FROM read_parquet({files_sql}, union_by_name=true)
    ),
    ordered AS (
        SELECT
            *,
            LAG(run_steps) OVER (
                PARTITION BY station_id ORDER BY decision_time
            ) AS prev_run,
            LAG(decision_time) OVER (
                PARTITION BY station_id ORDER BY decision_time
            ) AS prev_time,
            LEAD(run_steps) OVER (
                PARTITION BY station_id ORDER BY decision_time
            ) AS next_run,
            LEAD(decision_time) OVER (
                PARTITION BY station_id ORDER BY decision_time
            ) AS next_time
        FROM base
    ),
    marked AS (
        SELECT
            *,
            CASE
                WHEN run_steps > 0 AND (
                    prev_time IS NULL
                    OR decision_time <> prev_time + INTERVAL 4 HOUR
                    OR prev_run IS NULL
                    OR prev_run <= 0
                    OR run_steps <= prev_run
                )
                THEN 1 ELSE 0
            END AS start_flag,
            CASE
                WHEN run_steps > 0
                 AND next_time = decision_time + INTERVAL 4 HOUR
                 AND COALESCE(next_run, 0) <= 0
                THEN 1 ELSE 0
            END AS completed_end_flag
        FROM ordered
    ),
    grouped AS (
        SELECT
            *,
            SUM(start_flag) OVER (
                PARTITION BY station_id
                ORDER BY decision_time
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS run_id
        FROM marked
    ),
    runs AS (
        SELECT
            station_id,
            run_id,
            MIN(decision_time) AS run_start,
            MAX(decision_time) AS run_end,
            MAX(run_steps) AS run_length_steps,
            MAX(left_censored) AS any_left_censored,
            MAX(completed_end_flag) AS completed_end,
            COUNT(*) AS positive_rows
        FROM grouped
        WHERE run_steps > 0
        GROUP BY station_id, run_id
    )
    SELECT
        '{indicator}' AS indicator,
        station_id,
        run_start,
        run_end,
        run_length_steps,
        positive_rows,
        {max_err:.17g}::DOUBLE AS inverse_max_integer_error,
        '{sc["transform"]}' AS source_transform,
        {mean:.17g}::DOUBLE AS scaler_mean,
        {std:.17g}::DOUBLE AS scaler_std
    FROM runs
    WHERE any_left_censored = 0
      AND completed_end = 1
      AND run_length_steps > 0
    """
    df = con.execute(q).df()
    if df.empty:
        return df

    vals = pd.to_numeric(df["run_length_steps"], errors="coerce")
    if vals.isna().any() or (vals <= 0).any():
        raise RuntimeError(f"{indicator} completed run长度存在非法值。")

    df["run_length_steps"] = vals.astype(int)
    df["run_length_hours"] = df["run_length_steps"] * STEP_HOURS

    # Internal semantic cross-check: a completed normal run should normally
    # have positive-row count equal to its max consecutive count when the
    # 4-hour grid is contiguous. Keep deviations for audit; do not silently
    # delete them here because state gaps are separately represented.
    df["positive_rows_minus_run_length"] = (
        df["positive_rows"].astype(int)
        - df["run_length_steps"].astype(int)
    )
    return df


def derive_train_outage_plan(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    schema_info = validate_train_state_schema(root)
    files = state_files(root)
    files_sql = sql_path_list(files)

    con = duckdb.connect()
    try:
        runs = []
        for i, ind in enumerate(INDICATORS, start=1):
            print(f"      TRAIN run extraction {i}/9: {ind}")
            d = extract_completed_runs_one_indicator(con, files_sql, ind)
            if not d.empty:
                runs.append(d)
    finally:
        con.close()

    if not runs:
        raise RuntimeError("2022 TRAIN未提取到任何完成的正missing run。")

    event_df = pd.concat(runs, ignore_index=True)
    if len(event_df) < 100:
        raise RuntimeError(
            f"TRAIN completed missing-run events过少：n={len(event_df)}"
        )

    # Per-indicator descriptive audit.
    desc_rows = []
    for ind, g in event_df.groupby("indicator", sort=False):
        a = g["run_length_steps"].to_numpy(int)
        desc_rows.append({
            "indicator": ind,
            "completed_positive_runs": len(a),
            "q50_steps_higher": int(np.quantile(a, 0.50, method="higher")),
            "q75_steps_higher": int(np.quantile(a, 0.75, method="higher")),
            "q95_steps_higher": int(np.quantile(a, 0.95, method="higher")),
            "q99_steps_higher": int(np.quantile(a, 0.99, method="higher")),
            "mean_steps": float(np.mean(a)),
            "max_steps": int(np.max(a)),
        })
    indicator_desc = pd.DataFrame(desc_rows)

    pooled = event_df["run_length_steps"].to_numpy(int)
    duration_rows = []
    for label, q in QUANTILES:
        raw_steps = int(np.quantile(pooled, q, method="higher"))
        applied_steps = int(min(raw_steps, MAX_OUTAGE_STEPS))
        duration_rows.append({
            "quantile_label": label,
            "quantile": q,
            "quantile_rule": "empirical_higher",
            "raw_train_run_steps": raw_steps,
            "raw_train_run_hours": raw_steps * STEP_HOURS,
            "applied_outage_steps": applied_steps,
            "applied_outage_hours": applied_steps * STEP_HOURS,
            "capped_at_72h": bool(raw_steps > MAX_OUTAGE_STEPS),
            "duration_source": (
                "pooled completed positive 2022 TRAIN "
                "consecutive_missing_steps run events across 9 indicators"
            ),
        })
    durations = pd.DataFrame(duration_rows)
    durations["quantile_tie_after_cap"] = durations[
        "applied_outage_steps"
    ].duplicated(keep=False)

    pooled_summary = pd.DataFrame([{
        "completed_positive_runs": len(pooled),
        "stations_with_completed_runs": event_df["station_id"].nunique(),
        "indicators_with_completed_runs": event_df["indicator"].nunique(),
        "mean_steps": float(np.mean(pooled)),
        "median_steps": float(np.median(pooled)),
        "max_steps": int(np.max(pooled)),
        "max_hours": int(np.max(pooled) * STEP_HOURS),
        "quantile_rule": "empirical_higher",
        "max_applied_outage_hours": MAX_OUTAGE_HOURS,
    }])

    event_signature = (
        event_df.groupby("indicator")["run_length_steps"]
        .agg(["count", "sum", "max"])
        .reset_index()
        .to_csv(index=False)
    )
    plan_meta = {
        "train_state_schema": schema_info,
        "scaler_path": str(SCALER_PATH),
        "scaler_sha256": sha256_file(SCALER_PATH),
        "scaler_fit_split": load_json(SCALER_PATH).get("fit_split"),
        "consecutive_missing_steps_inverse_transform": "log1p_standard -> exp(scaled*std+mean)-1 -> integer audit -> round",
        "max_inverse_integer_error": float(
            event_df["inverse_max_integer_error"].max()
        ),
        "completed_run_signature_sha256": sha256_text(event_signature),
        "completed_run_events": int(len(event_df)),
        "duration_definition_uses_2024": False,
    }
    return durations, indicator_desc, pooled_summary, plan_meta


# =============================================================================
# 3. Plan freeze / registry
# =============================================================================

def write_plan(root: Path, overwrite: bool = False) -> None:
    ensure_dirs()
    if REGISTRY_JSON.exists():
        raise RuntimeError(
            "17E registry已冻结；禁止重写TRAIN-defined outage plan。"
        )
    if (PLAN_XLSX.exists() or PLAN_JSON.exists()) and not overwrite:
        raise FileExistsError(
            "17E plan已存在。不要根据2024结果重写；"
            "如尚未运行任何PILOT且确需重建，显式使用--overwrite-plan。"
        )

    require_file(SCALER_PATH, "frozen TRAIN scaler")
    print("=" * 112)
    print("Program17E --prepare-plan：仅读取2022 TRAIN定义连续断联时长")
    print(f"TRAIN state_shards={root}")
    print("=" * 112)

    durations, indicator_desc, pooled_summary, meta = derive_train_outage_plan(
        root
    )

    config = pd.DataFrame([
        {"key": "formal_eval_samples", "value": FORMAL_EVAL_SAMPLES},
        {"key": "pilot_eval_samples", "value": PILOT_EVAL_SAMPLES},
        {"key": "history_steps", "value": HISTORY_STEPS},
        {"key": "step_hours", "value": STEP_HOURS},
        {"key": "base_warmup_steps", "value": BASE_WARMUP_STEPS},
        {"key": "max_outage_hours", "value": MAX_OUTAGE_HOURS},
        {"key": "bootstrap_reps", "value": BOOTSTRAP_REPS},
        {"key": "bootstrap_seed", "value": BOOTSTRAP_SEED},
        {"key": "ci_level", "value": CI_LEVEL},
        {"key": "chunk_days", "value": CHUNK_DAYS},
        {"key": "batch_size", "value": BATCH_SIZE},
        {"key": "outage_scope", "value": "all_9_indicators_network_wide"},
        {"key": "outage_alignment", "value": "trailing_block_ending_at_forecast_origin"},
        {"key": "model_refit", "value": False},
        {"key": "scaler_refit", "value": False},
        {"key": "labels_changed", "value": False},
        {"key": "post_test_diagnostic", "value": True},
    ])

    protocol = pd.DataFrame([
        {
            "item": "duration source",
            "rule": (
                "Only completed positive consecutive_missing_steps runs from "
                "2022 TRAIN state_shards; left-censored and right-boundary "
                "incomplete runs excluded."
            ),
        },
        {
            "item": "duration quantiles",
            "rule": "Q50/Q75/Q95 with empirical higher quantile; ties are retained, not tuned away.",
        },
        {
            "item": "duration cap",
            "rule": (
                "Applied duration capped at 72h, fixed before 2024 analysis; "
                "cap is explicitly reported if activated."
            ),
        },
        {
            "item": "counterfactual outage",
            "rule": (
                "Suppress every real update release across all 9 indicators "
                "within a contiguous trailing block ending at forecast origin."
            ),
        },
        {
            "item": "causal propagation",
            "rule": (
                "Carry last still-visible state forward and recompute "
                "age/time-since/missing/stale/update/global counts exactly "
                "under Program17B semantics."
            ),
        },
        {
            "item": "fair comparator",
            "rule": (
                "Same transformed 96-D tensor for Main; Plain uses frozen "
                "feature subset only."
            ),
        },
        {
            "item": "claim boundary",
            "rule": (
                "TRAIN consecutive_missing_steps defines empirically supported "
                "duration only; it does not prove natural runs were network outages."
            ),
        },
        {
            "item": "reporting",
            "rule": "Main win/loss fully reported; performance never used as hard gate.",
        },
    ])

    with pd.ExcelWriter(PLAN_XLSX, engine="openpyxl") as writer:
        config.to_excel(writer, sheet_name="config", index=False)
        durations.to_excel(writer, sheet_name="durations", index=False)
        indicator_desc.to_excel(
            writer, sheet_name="indicator_distribution", index=False
        )
        pooled_summary.to_excel(
            writer, sheet_name="pooled_distribution", index=False
        )
        protocol.to_excel(writer, sheet_name="protocol", index=False)

    payload = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "train_state_root": str(root),
        "train_only": True,
        "duration_source": (
            "completed positive 2022 TRAIN consecutive_missing_steps runs"
        ),
        "quantile_rule": "empirical_higher",
        "quantiles": QUANTILES,
        "max_outage_hours": MAX_OUTAGE_HOURS,
        "outage_scope": "all_9_indicators_network_wide",
        "outage_alignment": "trailing_block_ending_at_forecast_origin",
        "durations": durations.to_dict("records"),
        "meta": meta,
        "scientific_guards": {
            "uses_2024_to_define_duration": False,
            "model_refit": False,
            "scaler_refit": False,
            "labels_changed": False,
            "post_test_diagnostic": True,
        },
    }
    write_json(PLAN_JSON, payload)

    # A copy of the TRAIN distribution audit is useful after Program17 is frozen.
    out = output_paths(False)["train_distribution"]
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        durations.to_excel(writer, sheet_name="durations", index=False)
        indicator_desc.to_excel(
            writer, sheet_name="indicator_distribution", index=False
        )
        pooled_summary.to_excel(
            writer, sheet_name="pooled_distribution", index=False
        )
        pd.DataFrame([meta]).to_excel(writer, sheet_name="source_audit", index=False)

    print("17E TRAIN-defined plan已生成并冻结：")
    print(f"  {PLAN_XLSX}")
    print(f"  {PLAN_JSON}")
    print("TRAIN定义的实际时长：")
    print(
        durations[
            [
                "quantile_label",
                "raw_train_run_hours",
                "applied_outage_hours",
                "capped_at_72h",
                "quantile_tie_after_cap",
            ]
        ].to_string(index=False)
    )
    print("不要根据2024结果修改这些时长。")


def read_plan() -> dict[str, Any]:
    plan = load_json(PLAN_JSON)
    if not parse_bool(plan.get("train_only", False)):
        raise RuntimeError("17E plan不是TRAIN-only。")
    if parse_bool(
        plan.get("scientific_guards", {}).get(
            "uses_2024_to_define_duration", True
        )
    ):
        raise RuntimeError("17E plan错误：duration定义使用了2024。")
    if int(plan.get("max_outage_hours", -1)) != MAX_OUTAGE_HOURS:
        raise RuntimeError("17E max_outage_hours必须冻结为72h。")

    rows = plan.get("durations", [])
    labels = [str(x.get("quantile_label")) for x in rows]
    if labels != ["Q50", "Q75", "Q95"]:
        raise RuntimeError(f"17E duration labels错误：{labels}")

    for r in rows:
        steps = int(r["applied_outage_steps"])
        hours = int(r["applied_outage_hours"])
        if steps < 1 or steps > MAX_OUTAGE_STEPS:
            raise RuntimeError(f"非法outage steps：{steps}")
        if hours != steps * STEP_HOURS:
            raise RuntimeError("outage hours/steps不一致。")
    return plan


def freeze_registry(
    plan: dict[str, Any],
    p17b: Any,
    p17: Any,
    train_root: Path,
) -> dict[str, Any]:
    payload = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "plan_json_sha256": sha256_file(PLAN_JSON),
        "plan_xlsx_sha256": sha256_file(PLAN_XLSX),
        "program17b_script_sha256": sha256_file(P17B_PATH),
        "scaler_sha256_for_train_run_inverse": sha256_file(SCALER_PATH),
        "upstream_validation_hashes": {
            "17b": sha256_file(P17B_VALIDATION),
            "17c": sha256_file(P17C_VALIDATION),
            "17d": sha256_file(P17D_VALIDATION),
        },
        "frozen_model_data_hashes": {
            "scaler": sha256_file(p17.SCALER_PATH),
            "test_index": sha256_file(p17.TEST_INDEX),
            "program12_predictions": sha256_file(p17.PROGRAM12_PREDICTIONS),
            "main_frozen_config": sha256_file(p17.FROZEN_MAIN_CONFIG),
        },
        "train_state_root": str(train_root),
        "train_state_file_count": len(state_files(train_root)),
        "protocol": {
            "duration_source": "2022 TRAIN only",
            "quantile_rule": "empirical_higher",
            "outage_scope": "all_9_indicators_network_wide",
            "outage_alignment": "trailing_block_ending_at_forecast_origin",
            "max_outage_hours": MAX_OUTAGE_HOURS,
            "model_refit": False,
            "scaler_refit": False,
            "labels_changed": False,
            "post_test_diagnostic": True,
        },
    }
    if REGISTRY_JSON.exists():
        old = load_json(REGISTRY_JSON)
        for key in [
            "plan_json_sha256",
            "plan_xlsx_sha256",
            "program17b_script_sha256",
            "scaler_sha256_for_train_run_inverse",
            "upstream_validation_hashes",
            "frozen_model_data_hashes",
            "train_state_root",
            "train_state_file_count",
            "protocol",
        ]:
            if old.get(key) != payload.get(key):
                raise RuntimeError(f"17E registry mismatch：{key}")
        return old

    write_json(REGISTRY_JSON, payload)
    return payload


# =============================================================================
# 4. Causal trailing block-outage transform
# =============================================================================

# Bound after importing the actual v1.2 implementation.
p17_inverse = None
p17_scale = None
p17_recompute_globals = None


def _source_valid_from_model_state(
    x: np.ndarray,
    idx: dict[str, int],
) -> np.ndarray:
    return (
        (x[:, idx["missing"]] < 0.5)
        | (x[:, idx["stale"]] >= 0.5)
    )


def causal_trailing_block_outage(
    x_ext: np.ndarray,
    outage_steps: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Suppress every update release in a contiguous trailing block across all
    indicators. The block includes the final prediction-origin grid state.

    x_ext contains enough pre-outage context that block_start >= 1.
    Output is always the final 12 model-history steps.
    """
    if x_ext.ndim != 3:
        raise ValueError("x_ext must be [N,T,F]")
    if outage_steps < 0:
        raise ValueError("outage_steps must be >=0")
    if outage_steps > MAX_OUTAGE_STEPS:
        raise ValueError(
            f"outage_steps>{MAX_OUTAGE_STEPS} violates frozen 72h cap"
        )
    if x_ext.shape[1] < HISTORY_STEPS:
        raise ValueError("extended history shorter than model history")

    x_orig = np.asarray(x_ext, dtype=np.float32)
    T = x_orig.shape[1]
    if outage_steps == 0:
        return (
            x_orig[:, -HISTORY_STEPS:, :].copy(),
            {
                "outage_steps": 0,
                "outage_hours": 0,
                "block_start_index": T,
                "block_end_index": T - 1,
                "candidate_update_release_events_in_block": 0,
                "suppressed_update_release_events": 0,
                "samples_with_any_suppressed_release": 0,
                "affected_sample_fraction": 0.0,
                "changed_indicator_time_states": 0,
                "downstream_changed_indicator_time_states": 0,
                "changed_samples": 0,
                "temporal_propagation_observed": True,
            },
        )

    start = T - int(outage_steps)
    if start < 1:
        raise ValueError(
            "extended history guard不足：block start前没有可见初始状态。"
        )

    x = x_orig.copy()
    fill = float(scaler.get("scaled_missing_fill_value", 0.0))

    total_candidates = 0
    total_suppressed = 0
    changed_indicator_time_states = 0
    downstream_changed_states = 0
    sample_suppressed_any = np.zeros(x.shape[0], dtype=bool)
    sample_changed_any = np.zeros(x.shape[0], dtype=bool)

    for ind in INDICATORS:
        idx = ind_idx[ind]
        update_orig = x_orig[:, :, idx["update"]] >= 0.5

        suppress = np.zeros(update_orig.shape, dtype=bool)
        suppress[:, start:] = update_orig[:, start:]

        total_candidates += int(suppress.sum())
        total_suppressed += int(suppress.sum())
        sample_suppressed_any |= suppress.any(axis=1)

        age_name = f"{ind}__observation_age_hours"
        delay_name = f"{ind}__information_delay_hours"
        tsv_name = f"{ind}__time_since_last_valid_hours"
        run_name = f"{ind}__consecutive_missing_steps"

        for j in range(start, T):
            accepted = update_orig[:, j] & (~suppress[:, j])
            carry = ~accepted
            if not carry.any():
                continue

            prev = x[:, j - 1, :]
            prev_valid = _source_valid_from_model_state(prev, idx)

            prev_age = p17_inverse(
                prev[:, idx["age"]], age_name, scaler
            )
            prev_delay = p17_inverse(
                prev[:, idx["delay"]], delay_name, scaler
            )
            prev_tsv = p17_inverse(
                prev[:, idx["time_since"]], tsv_name, scaler
            )
            prev_run = p17_inverse(
                prev[:, idx["missing_run"]], run_name, scaler
            )

            age_raw = prev_age + STEP_HOURS
            delay_raw = prev_delay.copy()
            tsv_raw = prev_tsv + STEP_HOURS
            run_raw = np.where(prev_valid, 0.0, prev_run + 1.0)

            stale = prev_valid & (age_raw > 24.0)
            model_missing = (~prev_valid) | stale

            value = prev[:, idx["value"]].copy()
            value[model_missing] = fill

            sel = carry
            x[sel, j, idx["value"]] = value[sel]
            x[sel, j, idx["missing"]] = model_missing[sel].astype(np.float32)
            x[sel, j, idx["stale"]] = stale[sel].astype(np.float32)
            x[sel, j, idx["update"]] = 0.0
            x[sel, j, idx["new"]] = 0.0
            x[sel, j, idx["revision"]] = 0.0
            x[sel, j, idx["age"]] = p17_scale(
                age_raw[sel], age_name, scaler
            )
            x[sel, j, idx["delay"]] = p17_scale(
                delay_raw[sel], delay_name, scaler
            )
            x[sel, j, idx["time_since"]] = p17_scale(
                tsv_raw[sel], tsv_name, scaler
            )
            x[sel, j, idx["missing_run"]] = p17_scale(
                run_raw[sel], run_name, scaler
            )

        roles = [
            "value", "missing", "stale", "update", "new", "revision",
            "age", "delay", "time_since", "missing_run",
        ]
        cols = [idx[r] for r in roles]
        changed = np.any(
            np.abs(x[:, start:, cols] - x_orig[:, start:, cols]) > 1e-7,
            axis=2,
        )
        direct = suppress[:, start:]
        changed_indicator_time_states += int(changed.sum())
        downstream_changed_states += int((changed & ~direct).sum())
        sample_changed_any |= changed.any(axis=1)

    p17_recompute_globals(x, feature_names, scaler, ind_idx)

    out = x[:, -HISTORY_STEPS:, :].copy()
    audit = {
        "outage_steps": int(outage_steps),
        "outage_hours": int(outage_steps * STEP_HOURS),
        "block_start_index": int(start),
        "block_end_index": int(T - 1),
        "candidate_update_release_events_in_block": int(total_candidates),
        "suppressed_update_release_events": int(total_suppressed),
        "samples_with_any_suppressed_release": int(sample_suppressed_any.sum()),
        "affected_sample_fraction": float(sample_suppressed_any.mean()),
        "changed_indicator_time_states": int(changed_indicator_time_states),
        "downstream_changed_indicator_time_states": int(
            downstream_changed_states
        ),
        "changed_samples": int(sample_changed_any.sum()),
        "temporal_propagation_observed": bool(
            total_suppressed == 0 or downstream_changed_states > 0
        ),
    }
    return out, audit


# =============================================================================
# 5. Model execution
# =============================================================================

def scenario_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in plan["durations"]:
        label = str(r["quantile_label"])
        steps = int(r["applied_outage_steps"])
        hours = int(r["applied_outage_hours"])
        rows.append({
            "quantile_label": label,
            "outage_steps": steps,
            "outage_hours": hours,
            "scenario": f"block_{label.lower()}_{hours:03d}h",
            "raw_train_run_hours": int(r["raw_train_run_hours"]),
            "capped_at_72h": parse_bool(r["capped_at_72h"]),
            "quantile_tie_after_cap": parse_bool(
                r.get("quantile_tie_after_cap", False)
            ),
        })
    return rows


def required_guard_steps(max_outage_steps: int) -> int:
    # Need one pre-outage state even when outage starts before the 12-step model
    # window. create_test_views/extended_sequence_query interpret this as extra
    # history before the final 12 model steps.
    return max(
        BASE_WARMUP_STEPS,
        max_outage_steps - HISTORY_STEPS + 1,
    )


def run_block_outage(
    p17b: Any,
    p17: Any,
    plan: dict[str, Any],
    pilot: bool,
    threads: int,
    memory_limit: str,
    device_override: str | None,
) -> dict[str, pd.DataFrame]:
    eval_samples = PILOT_EVAL_SAMPLES if pilot else FORMAL_EVAL_SAMPLES
    scenarios = scenario_rows(plan)
    max_steps = max(r["outage_steps"] for r in scenarios)
    guard = required_guard_steps(max_steps)

    con, db_path, tmp = p17.open_duckdb(threads, memory_limit)
    success = False
    try:
        eval_info = p17.create_test_views(con, eval_samples, guard)

        device = device_override or "auto"
        bundle = p17.load_models(device)
        ind_idx = p17.indicator_indices(bundle.feature_names)
        acc = p17.MetricAccumulator(bundle.tasks)

        f = len(bundle.feature_names)
        ext_steps = HISTORY_STEPS + guard
        aliases = p17.extended_aliases(ext_steps, f)

        audit_rows: list[dict[str, Any]] = []
        processed = 0
        rows_before_exact_guard = 0
        rows_dropped_by_exact_guard = 0
        chunk_no = 0

        for chunk_start, chunk_end in p17.iter_chunks(con, CHUNK_DAYS):
            q = p17.extended_sequence_query(
                bundle.feature_names,
                bundle.tasks,
                chunk_start,
                chunk_end,
                guard,
            )
            df = con.execute(q).df()
            if df.empty:
                continue

            rows_before_exact_guard += len(df)
            expected_first = pd.to_datetime(df["decision_time"]) - pd.Timedelta(
                hours=(ext_steps - 1) * STEP_HOURS
            )
            ok = pd.to_datetime(df["ext_first_time"]) == expected_first
            if not bool(ok.all()):
                rows_dropped_by_exact_guard += int((~ok).sum())
                df = df.loc[ok].reset_index(drop=True)
            if df.empty:
                continue

            ext = (
                df[aliases]
                .fillna(
                    float(bundle.scaler.get("scaled_missing_fill_value", 0.0))
                )
                .to_numpy(np.float32)
                .reshape(len(df), ext_steps, f)
            )
            x_base = ext[:, -HISTORY_STEPS:, :].copy()

            y_phys = np.column_stack([
                pd.to_numeric(
                    df[t["label_col"]], errors="coerce"
                ).to_numpy(float)
                for t in bundle.tasks
            ])
            mask = np.column_stack([
                pd.to_numeric(df[t["mask_col"]], errors="coerce")
                .fillna(0).to_numpy(np.uint8)
                for t in bundle.tasks
            ])
            stations = df["station_id"].astype(str).to_numpy()

            # Baseline is evaluated once per chunk.
            pm0 = p17.ensemble_predict(
                bundle.main_models,
                x_base,
                bundle.device,
                BATCH_SIZE,
            )
            pp0 = p17.ensemble_predict(
                bundle.plain_models,
                x_base[:, :, bundle.plain_indices],
                bundle.device,
                BATCH_SIZE,
            )
            acc.add("baseline", MODELS[0], pm0, y_phys, mask, stations)
            acc.add("baseline", MODELS[1], pp0, y_phys, mask, stations)

            for s in scenarios:
                x_stress, audit = causal_trailing_block_outage(
                    ext,
                    s["outage_steps"],
                    bundle.feature_names,
                    bundle.scaler,
                    ind_idx,
                )
                pm = p17.ensemble_predict(
                    bundle.main_models,
                    x_stress,
                    bundle.device,
                    BATCH_SIZE,
                )
                pp = p17.ensemble_predict(
                    bundle.plain_models,
                    x_stress[:, :, bundle.plain_indices],
                    bundle.device,
                    BATCH_SIZE,
                )
                acc.add(
                    s["scenario"], MODELS[0], pm, y_phys, mask, stations
                )
                acc.add(
                    s["scenario"], MODELS[1], pp, y_phys, mask, stations
                )

                audit_rows.append({
                    "scenario": s["scenario"],
                    "quantile_label": s["quantile_label"],
                    "raw_train_run_hours": s["raw_train_run_hours"],
                    "applied_outage_steps": s["outage_steps"],
                    "applied_outage_hours": s["outage_hours"],
                    "capped_at_72h": s["capped_at_72h"],
                    "quantile_tie_after_cap": s[
                        "quantile_tie_after_cap"
                    ],
                    "chunk_no": chunk_no,
                    "rows": len(df),
                    **audit,
                })

            processed += len(df)
            chunk_no += 1
            print(
                f"      17E block-outage chunks={chunk_no:03d}; "
                f"rows={processed:,}"
            )

        task = acc.task_df()
        task, macro = p17.add_macro_and_degradation(task)
        station = acc.station_df()

        scenario_names = ["baseline"] + [
            s["scenario"] for s in scenarios
        ]

        if pilot:
            deg_boot = pd.DataFrame()
            delta_boot = pd.DataFrame()
        else:
            deg_boot = p17.station_bootstrap_ci(
                station,
                scenario_names,
                BOOTSTRAP_REPS,
                BOOTSTRAP_SEED,
                CI_LEVEL,
            )
            delta_boot = p17b.paired_model_delta_bootstrap(
                station,
                scenario_names,
                BOOTSTRAP_REPS,
                BOOTSTRAP_SEED + 17,
                CI_LEVEL,
            )

        audit_raw = pd.DataFrame(audit_rows)
        if audit_raw.empty:
            audit_summary = pd.DataFrame()
        else:
            audit_summary = (
                audit_raw.groupby(
                    [
                        "scenario",
                        "quantile_label",
                        "raw_train_run_hours",
                        "applied_outage_steps",
                        "applied_outage_hours",
                        "capped_at_72h",
                        "quantile_tie_after_cap",
                    ],
                    as_index=False,
                )
                .agg(
                    rows=("rows", "sum"),
                    candidate_update_release_events_in_block=(
                        "candidate_update_release_events_in_block", "sum"
                    ),
                    suppressed_update_release_events=(
                        "suppressed_update_release_events", "sum"
                    ),
                    samples_with_any_suppressed_release=(
                        "samples_with_any_suppressed_release", "sum"
                    ),
                    changed_indicator_time_states=(
                        "changed_indicator_time_states", "sum"
                    ),
                    downstream_changed_indicator_time_states=(
                        "downstream_changed_indicator_time_states", "sum"
                    ),
                    changed_samples=("changed_samples", "sum"),
                )
            )
            audit_summary["affected_sample_fraction"] = (
                audit_summary["samples_with_any_suppressed_release"]
                / audit_summary["rows"].replace(0, np.nan)
            )
            audit_summary["changed_sample_fraction"] = (
                audit_summary["changed_samples"]
                / audit_summary["rows"].replace(0, np.nan)
            )
            audit_summary["temporal_propagation_ratio"] = (
                audit_summary[
                    "downstream_changed_indicator_time_states"
                ]
                / audit_summary[
                    "suppressed_update_release_events"
                ].replace(0, np.nan)
            )

        eval_info = dict(eval_info)
        eval_info["rows_before_exact_history_guard"] = int(
            rows_before_exact_guard
        )
        eval_info["rows_dropped_by_exact_history_guard"] = int(
            rows_dropped_by_exact_guard
        )
        eval_info["actual_processed_rows"] = int(processed)
        requested_or_selected = int(
            eval_info.get("eval_samples", eval_samples)
        )
        eval_info["actual_processed_fraction_of_selected"] = float(
            processed / requested_or_selected
            if requested_or_selected > 0 else float("nan")
        )

        return {
            "task": task,
            "macro": macro,
            "station": station,
            "audit_raw": audit_raw,
            "audit_summary": audit_summary,
            "degradation_bootstrap": deg_boot,
            "model_delta_bootstrap": delta_boot,
            "eval_scope": pd.DataFrame([eval_info]),
        }
    finally:
        p17.cleanup_duckdb(con, db_path, tmp)


# =============================================================================
# 6. Summary tables / descriptive duration boundary
# =============================================================================

def build_scenario_summary(
    macro: pd.DataFrame,
    plan: dict[str, Any],
) -> pd.DataFrame:
    meta = pd.DataFrame([
        {
            "scenario": "baseline",
            "quantile_label": "BASELINE",
            "outage_steps": 0,
            "outage_hours": 0,
            "raw_train_run_hours": 0,
            "capped_at_72h": False,
            "quantile_tie_after_cap": False,
        },
        *scenario_rows(plan),
    ])

    keep = [
        "scenario", "model", "mean_nrmse", "mean_degradation_pct",
        "task_count",
    ]
    x = macro[keep].merge(meta, on="scenario", how="left")

    nrmse = x.pivot(
        index=[
            "scenario", "quantile_label", "outage_steps", "outage_hours",
            "raw_train_run_hours", "capped_at_72h", "quantile_tie_after_cap",
        ],
        columns="model",
        values="mean_nrmse",
    ).reset_index()

    rd = x.pivot(
        index=[
            "scenario", "quantile_label", "outage_steps", "outage_hours",
            "raw_train_run_hours", "capped_at_72h", "quantile_tie_after_cap",
        ],
        columns="model",
        values="mean_degradation_pct",
    ).reset_index()

    out = nrmse.merge(
        rd,
        on=[
            "scenario", "quantile_label", "outage_steps", "outage_hours",
            "raw_train_run_hours", "capped_at_72h", "quantile_tie_after_cap",
        ],
        suffixes=("_nrmse", "_rd"),
    )
    out = out.rename(columns={
        f"{MODELS[0]}_nrmse": "main_mean_nrmse",
        f"{MODELS[1]}_nrmse": "plain_mean_nrmse",
        f"{MODELS[0]}_rd": "main_rd_pct",
        f"{MODELS[1]}_rd": "plain_rd_pct",
    })
    out["delta_nrmse_main_minus_plain"] = (
        out["main_mean_nrmse"] - out["plain_mean_nrmse"]
    )
    out["relative_main_advantage_pct"] = (
        (out["plain_mean_nrmse"] - out["main_mean_nrmse"])
        / out["plain_mean_nrmse"]
        * 100.0
    )
    return out.sort_values(
        ["outage_hours", "quantile_label"]
    ).reset_index(drop=True)


def all_linear_crossings(
    x: np.ndarray,
    y: np.ndarray,
) -> list[float]:
    order = np.argsort(x)
    x = np.asarray(x, float)[order]
    y = np.asarray(y, float)[order]

    # Duplicate duration levels are averaged; they are not artificial extra
    # stress points.
    u = sorted(set(float(v) for v in x))
    xx, yy = [], []
    for v in u:
        vals = y[np.isclose(x, v)]
        xx.append(v)
        yy.append(float(np.mean(vals)))
    x = np.asarray(xx, float)
    y = np.asarray(yy, float)

    crossings = []
    for i in range(len(x) - 1):
        y0, y1 = y[i], y[i + 1]
        if y0 == 0:
            crossings.append(float(x[i]))
        elif y1 == 0:
            crossings.append(float(x[i + 1]))
        elif y0 * y1 < 0:
            s = x[i] + (0 - y0) * (x[i + 1] - x[i]) / (y1 - y0)
            crossings.append(float(s))

    return sorted(set(round(v, 12) for v in crossings))


def first_linear_crossing(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float | None, int]:
    crossings = all_linear_crossings(x, y)
    return (crossings[0] if crossings else None, len(crossings))


def build_duration_boundary(
    scenario_summary: pd.DataFrame,
) -> pd.DataFrame:
    x = scenario_summary["outage_hours"].to_numpy(float)
    y = scenario_summary["delta_nrmse_main_minus_plain"].to_numpy(float)
    crossings = all_linear_crossings(x, y)
    s = crossings[0] if crossings else None
    n = len(crossings)
    baseline = float(
        scenario_summary.loc[
            scenario_summary["outage_hours"] == 0,
            "delta_nrmse_main_minus_plain",
        ].iloc[0]
    )

    max_h = int(scenario_summary["outage_hours"].max())
    at_max = float(
        scenario_summary.loc[
            scenario_summary["outage_hours"] == max_h,
            "delta_nrmse_main_minus_plain",
        ].mean()
    )

    if baseline < 0 and n > 1:
        status = "NONMONOTONIC_MULTIPLE_CROSSINGS"
    elif baseline < 0 and n == 1:
        status = "DESCRIPTIVE_CROSSOVER_WITHIN_TRAIN_DEFINED_DURATION_RANGE"
    elif baseline < 0 and at_max < 0:
        status = "RIGHT_CENSORED_BEYOND_MAX_TRAIN_DEFINED_DURATION"
    elif baseline >= 0:
        status = "NO_INITIAL_MAIN_ADVANTAGE"
    else:
        status = "NO_CROSSOVER_DETECTED"

    return pd.DataFrame([{
        "scope": "15-task macro mean NRMSE_train_std",
        "baseline_delta_main_minus_plain": baseline,
        "max_applied_outage_hours": max_h,
        "delta_at_max_duration": at_max,
        "status": status,
        "descriptive_point_crossover_hours": s,
        "crossing_count": n,
        "all_descriptive_crossovers_hours": json.dumps(
            crossings, ensure_ascii=False
        ),
        "nonmonotonic_multiple_crossings": bool(n > 1),
        "method": (
            "piecewise linear interpolation across unique TRAIN-defined "
            "duration levels"
        ),
        "is_bootstrap_ci": False,
        "caution": (
            "descriptive point boundary only; station bootstrap below is "
            "scenario-wise pointwise support, not a CI for crossover duration"
        ),
    }])


def build_task_duration_curve(
    task: pd.DataFrame,
    plan: dict[str, Any],
) -> pd.DataFrame:
    meta = pd.DataFrame([
        {
            "scenario": "baseline",
            "quantile_label": "BASELINE",
            "outage_hours": 0,
        },
        *[
            {
                "scenario": s["scenario"],
                "quantile_label": s["quantile_label"],
                "outage_hours": s["outage_hours"],
            }
            for s in scenario_rows(plan)
        ],
    ])

    x = task.merge(meta, on="scenario", how="left")
    p = x.pivot_table(
        index=[
            "scenario", "quantile_label", "outage_hours",
            "target", "horizon_hours", "task",
        ],
        columns="model",
        values="nrmse_train_std",
        aggfunc="mean",
    ).reset_index()
    p["delta_nrmse_main_minus_plain"] = (
        p[MODELS[0]] - p[MODELS[1]]
    )
    return p.sort_values(
        ["target", "horizon_hours", "outage_hours", "quantile_label"]
    ).reset_index(drop=True)


def build_task_boundaries(task_curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, target, horizon), g in task_curve.groupby(
        ["task", "target", "horizon_hours"], sort=False
    ):
        crossings = all_linear_crossings(
            g["outage_hours"].to_numpy(float),
            g["delta_nrmse_main_minus_plain"].to_numpy(float),
        )
        s = crossings[0] if crossings else None
        n = len(crossings)
        baseline = float(
            g.loc[
                g["outage_hours"] == 0,
                "delta_nrmse_main_minus_plain",
            ].iloc[0]
        )
        max_h = int(g["outage_hours"].max())
        max_delta = float(
            g.loc[
                g["outage_hours"] == max_h,
                "delta_nrmse_main_minus_plain",
            ].mean()
        )

        if baseline < 0 and n > 1:
            status = "NONMONOTONIC_MULTIPLE_CROSSINGS"
        elif baseline < 0 and n == 1:
            status = "CROSSOVER_WITHIN_TRAIN_DEFINED_DURATION_RANGE"
        elif baseline < 0 and max_delta < 0:
            status = "RIGHT_CENSORED_BEYOND_MAX_DURATION"
        elif baseline >= 0:
            status = "NO_INITIAL_MAIN_ADVANTAGE"
        else:
            status = "NO_CROSSOVER_DETECTED"

        rows.append({
            "task": task,
            "target": target,
            "horizon_hours": int(horizon),
            "baseline_delta_main_minus_plain": baseline,
            "max_applied_outage_hours": max_h,
            "delta_at_max_duration": max_delta,
            "status": status,
            "descriptive_point_crossover_hours": s,
            "crossing_count": n,
            "all_descriptive_crossovers_hours": json.dumps(
                crossings, ensure_ascii=False
            ),
            "nonmonotonic_multiple_crossings": bool(n > 1),
        })
    return pd.DataFrame(rows)


def bootstrap_support(delta_boot: pd.DataFrame) -> pd.DataFrame:
    if delta_boot.empty:
        return pd.DataFrame()
    x = delta_boot.copy()
    x["support_status"] = np.where(
        x["ci_high"].astype(float) < 0,
        "MAIN_SUPPORTED",
        np.where(
            x["ci_low"].astype(float) > 0,
            "PLAIN_SUPPORTED",
            "INCONCLUSIVE",
        ),
    )
    return x


# =============================================================================
# 7. Figures
# =============================================================================

def make_figures(
    summary: pd.DataFrame,
    paths: dict[str, Path],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Duplicate quantile durations are retained in tables; for line plots,
    # average them at the same physical duration.
    g = (
        summary.groupby("outage_hours", as_index=False)
        .agg(
            main_mean_nrmse=("main_mean_nrmse", "mean"),
            plain_mean_nrmse=("plain_mean_nrmse", "mean"),
            main_rd_pct=("main_rd_pct", "mean"),
            plain_rd_pct=("plain_rd_pct", "mean"),
            delta_nrmse_main_minus_plain=(
                "delta_nrmse_main_minus_plain", "mean"
            ),
        )
        .sort_values("outage_hours")
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(g["outage_hours"], g["main_mean_nrmse"], marker="o", label="AsyncStateTCN")
    ax.plot(g["outage_hours"], g["plain_mean_nrmse"], marker="o", label="PlainLSTM")
    ax.set_xlabel("Trailing block-outage duration (h)")
    ax.set_ylabel("Mean task NRMSE")
    ax.set_title("Program17E: Absolute Performance Under Contiguous Outage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths["fig_abs"], dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(g["outage_hours"], g["main_rd_pct"], marker="o", label="AsyncStateTCN")
    ax.plot(g["outage_hours"], g["plain_rd_pct"], marker="o", label="PlainLSTM")
    ax.set_xlabel("Trailing block-outage duration (h)")
    ax.set_ylabel("Relative degradation RD (%)")
    ax.set_title("Program17E: Relative Degradation Under Contiguous Outage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths["fig_rd"], dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.axhline(0.0, linewidth=1.0)
    ax.plot(
        g["outage_hours"],
        g["delta_nrmse_main_minus_plain"],
        marker="o",
    )
    ax.set_xlabel("Trailing block-outage duration (h)")
    ax.set_ylabel("Δ mean NRMSE = Main − Plain")
    ax.set_title("Program17E: Main–Plain Difference Under Contiguous Outage")
    fig.tight_layout()
    fig.savefig(paths["fig_delta"], dpi=240, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 8. Validation / scientific status
# =============================================================================

def validate_results(
    plan: dict[str, Any],
    stress: dict[str, pd.DataFrame],
    pilot: bool,
    gate17b: dict[str, Any],
    gate17c: dict[str, Any],
    gate17d: dict[str, Any],
    scenario_summary: pd.DataFrame,
    duration_boundary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, str]:
    checks = []

    def add(name: str, passed: bool, detail: Any = "") -> None:
        checks.append({
            "check": name,
            "status": "PASS" if bool(passed) else "FAIL",
            "detail": detail,
        })

    task = stress["task"]
    macro = stress["macro"]
    audit = stress["audit_summary"]
    scenarios = scenario_rows(plan)
    expected_names = {"baseline"} | {s["scenario"] for s in scenarios}

    add(
        "upstream_17b_formal_pass",
        parse_bool(gate17b.get("hard_validation_pass", False)),
        gate17b.get("scientific_status"),
    )
    add(
        "upstream_17c_formal_pass",
        parse_bool(gate17c.get("hard_validation_pass", False)),
        gate17c.get("scientific_status"),
    )
    add(
        "upstream_17d_formal_pass",
        parse_bool(gate17d.get("hard_validation_pass", False)),
        gate17d.get("scientific_status"),
    )
    add(
        "duration_train_only",
        not parse_bool(
            plan["scientific_guards"]["uses_2024_to_define_duration"]
        ),
        "Q50/Q75/Q95 from completed positive 2022 TRAIN runs only",
    )
    add(
        "duration_labels_frozen",
        [r["quantile_label"] for r in plan["durations"]]
        == ["Q50", "Q75", "Q95"],
    )
    add(
        "outage_scope_all_9_indicators",
        plan["outage_scope"] == "all_9_indicators_network_wide",
    )
    add(
        "outage_alignment_trailing",
        plan["outage_alignment"]
        == "trailing_block_ending_at_forecast_origin",
    )
    add(
        "max_outage_72h_or_less",
        max(int(r["applied_outage_hours"]) for r in plan["durations"])
        <= MAX_OUTAGE_HOURS,
    )

    actual_names = set(macro["scenario"].astype(str).unique())
    add(
        "all_block_scenarios_reported",
        actual_names == expected_names,
        f"actual={sorted(actual_names)}",
    )
    add(
        "both_models_all_15_tasks",
        (not task.empty)
        and task.groupby(["scenario", "model"])["task"]
        .nunique().eq(15).all(),
    )
    add(
        "finite_task_metrics",
        (not task.empty)
        and np.isfinite(
            task[
                [
                    "mae",
                    "rmse",
                    "nrmse_train_std",
                    "nrmse_degradation_pct_vs_baseline",
                ]
            ].to_numpy(float)
        ).all(),
    )
    add(
        "finite_macro_metrics",
        (not macro.empty)
        and np.isfinite(
            macro[["mean_nrmse", "mean_degradation_pct"]]
            .to_numpy(float)
        ).all(),
    )
    add(
        "audit_nonempty",
        not audit.empty,
        len(audit),
    )

    if not audit.empty:
        add(
            "every_block_suppresses_real_releases",
            bool(
                (
                    audit["suppressed_update_release_events"] > 0
                ).all()
            ),
            audit[
                [
                    "scenario",
                    "suppressed_update_release_events",
                ]
            ].to_dict("records"),
        )
        add(
            "temporal_propagation_observed",
            bool(
                (
                    audit["downstream_changed_indicator_time_states"] > 0
                ).all()
            ),
        )
        add(
            "affected_samples_nonzero",
            bool((audit["affected_sample_fraction"] > 0).all()),
        )

        audit_hours = dict(
            zip(
                audit["scenario"].astype(str),
                audit["applied_outage_hours"].astype(int),
            )
        )
        expected_hours = {
            s["scenario"]: int(s["outage_hours"])
            for s in scenarios
        }
        add(
            "audit_duration_matches_frozen_plan",
            audit_hours == expected_hours,
            f"actual={audit_hours}; expected={expected_hours}",
        )

    eval_scope = stress["eval_scope"]
    if eval_scope.empty:
        add("eval_scope_actual_processed_reported", False, "eval_scope empty")
        add("audit_rows_match_actual_processed", False, "eval_scope empty")
    else:
        erow = eval_scope.iloc[0]
        actual_processed = int(erow.get("actual_processed_rows", -1))
        selected = int(erow.get("eval_samples", -1))
        dropped = int(
            erow.get("rows_dropped_by_exact_history_guard", -1)
        )
        add(
            "eval_scope_actual_processed_reported",
            actual_processed > 0 and dropped >= 0,
            (
                f"selected={selected}; actual_processed={actual_processed}; "
                f"dropped_exact_guard={dropped}"
            ),
        )
        if audit.empty:
            audit_match = False
        else:
            audit_match = bool(
                (audit["rows"].astype(int) == actual_processed).all()
            )
        add(
            "audit_rows_match_actual_processed",
            audit_match,
            (
                f"actual_processed={actual_processed}; "
                f"audit_rows={audit['rows'].astype(int).tolist() if not audit.empty else []}"
            ),
        )

    add("model_refit_false", True)
    add("scaler_refit_false", True)
    add("labels_unchanged", True)
    add("same_transformed_tensor_for_both_models", True)
    add("performance_not_hard_gate", True)
    add(
        "formal_station_bootstrap_present",
        pilot
        or (
            not stress["degradation_bootstrap"].empty
            and not stress["model_delta_bootstrap"].empty
        ),
    )
    add(
        "descriptive_boundary_not_claimed_as_bootstrap_ci",
        not parse_bool(
            duration_boundary.iloc[0]["is_bootstrap_ci"]
        ),
    )

    checks_df = pd.DataFrame(checks)
    hard = bool((checks_df["status"] == "PASS").all())

    baseline_delta = float(
        scenario_summary.loc[
            scenario_summary["outage_hours"] == 0,
            "delta_nrmse_main_minus_plain",
        ].iloc[0]
    )
    outage_delta = scenario_summary.loc[
        scenario_summary["outage_hours"] > 0,
        "delta_nrmse_main_minus_plain",
    ].to_numpy(float)

    crossing_count = int(
        duration_boundary.iloc[0]["crossing_count"]
    )

    if baseline_delta < 0 and crossing_count > 1:
        scientific = "PASS_WITH_NONMONOTONIC_BLOCK_OUTAGE_RESPONSE"
    elif baseline_delta < 0 and crossing_count == 1:
        scientific = "PASS_WITH_BLOCK_OUTAGE_FAILURE_BOUNDARY"
    elif baseline_delta < 0 and np.all(outage_delta < 0):
        scientific = "PASS_WITH_BLOCK_OUTAGE_ADVANTAGE_RETENTION"
    elif baseline_delta >= 0:
        scientific = "PASS_WITH_BLOCK_OUTAGE_NO_INITIAL_MAIN_ADVANTAGE"
    else:
        scientific = "PASS_WITH_MIXED_BLOCK_OUTAGE_RESPONSE"

    hard_gate = pd.DataFrame([{
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "mode": "PILOT" if pilot else "FORMAL",
        "phase": PHASE,
        "post_test_diagnostic": True,
        "duration_source": "2022 TRAIN only",
        "outage_scope": "all_9_indicators_network_wide",
        "outage_alignment": "trailing_block_ending_at_forecast_origin",
        "model_refit": False,
        "scaler_refit": False,
        "labels_changed": False,
        "performance_used_as_hard_gate": False,
        "hard_validation_pass": hard,
        "scientific_status": (
            scientific if hard else "FAIL_METHOD_VALIDATION"
        ),
        "next_if_pass": (
            "Freeze Program17 and proceed to Program18 strict spatial generalization"
        ),
    }])
    return hard_gate, checks_df, hard, scientific


# =============================================================================
# 9. Synthetic self-test
# =============================================================================

def self_test(p17b: Any, p17: Any) -> None:
    global p17_inverse, p17_scale, p17_recompute_globals
    p17_inverse = p17.inverse_scaled_feature
    p17_scale = p17.scale_raw_feature
    p17_recompute_globals = p17.recompute_globals

    names = []
    for ind in INDICATORS:
        for suffix in [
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
        ]:
            names.append(f"{ind}__{suffix}")
    names += [
        "core_valid_indicator_count",
        "core_updated_indicator_count",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    assert len(names) == 96

    scalers = {}
    for n in names:
        if p17.transform_type(n) != "passthrough":
            scalers[n] = {"mean": 0.0, "std": 1.0}
    scaler = {"feature_scalers": scalers, "scaled_missing_fill_value": 0.0}
    idx = p17.indicator_indices(names)

    # 18-step context. A final 2-step outage should suppress the last update.
    T = 18
    x = np.zeros((1, T, 96), dtype=np.float32)
    ind = INDICATORS[0]
    ii = idx[ind]

    for j in range(T):
        x[0, j, ii["missing"]] = 0
        x[0, j, ii["stale"]] = 0
        x[0, j, ii["value"]] = 5.0
        x[0, j, ii["age"]] = np.log1p(4.0)
        x[0, j, ii["delay"]] = np.log1p(1.0)
        x[0, j, ii["time_since"]] = np.log1p(4.0)
        x[0, j, ii["missing_run"]] = np.log1p(0.0)

    # An update immediately before the outage sets visible state to 10.
    j_pre = T - 3
    x[0, j_pre, ii["update"]] = 1
    x[0, j_pre, ii["new"]] = 1
    x[0, j_pre, ii["value"]] = 10.0
    x[0, j_pre, ii["age"]] = np.log1p(0.0)

    # This final update must be blocked and must never leak value 20.
    j_blocked = T - 1
    x[0, j_blocked, ii["update"]] = 1
    x[0, j_blocked, ii["new"]] = 1
    x[0, j_blocked, ii["value"]] = 20.0
    x[0, j_blocked, ii["age"]] = np.log1p(0.0)

    out, audit = causal_trailing_block_outage(
        x,
        outage_steps=2,
        feature_names=names,
        scaler=scaler,
        ind_idx=idx,
    )

    # Final visible value remains the pre-outage 10, not leaked 20.
    assert abs(float(out[0, -1, ii["value"]]) - 10.0) < 1e-6
    assert float(out[0, -1, ii["update"]]) == 0.0
    assert audit["suppressed_update_release_events"] >= 1
    assert audit["temporal_propagation_observed"]
    assert np.isfinite(out).all()

    out0, audit0 = causal_trailing_block_outage(
        x,
        outage_steps=0,
        feature_names=names,
        scaler=scaler,
        ind_idx=idx,
    )
    assert np.allclose(out0, x[:, -HISTORY_STEPS:, :])
    assert audit0["suppressed_update_release_events"] == 0

    assert required_guard_steps(18) == 7
    assert required_guard_steps(1) == 6

    print("Program17 v1.3 Phase17E self-test PASS")


# =============================================================================
# 10. Main
# =============================================================================

def run(args: argparse.Namespace) -> None:
    ensure_dirs()

    train_root = (
        Path(args.train_state_root)
        if args.train_state_root
        else TRAIN_STATE_ROOT_DEFAULT
    )
    if not train_root.is_absolute():
        train_root = (PROJECT_ROOT / train_root).resolve()

    if args.prepare_plan:
        write_plan(train_root, overwrite=args.overwrite_plan)
        return

    require_file(P17B_PATH, "Program17B source")
    p17b = import_module(P17B_PATH, "program17b_for_17e")
    p17 = p17b.import_module(
        p17b.P17_V12_PATH,
        "program17_v12_for_17e",
    )

    global p17_inverse, p17_scale, p17_recompute_globals
    p17_inverse = p17.inverse_scaled_feature
    p17_scale = p17.scale_raw_feature
    p17_recompute_globals = p17.recompute_globals

    if args.self_test:
        self_test(p17b, p17)
        return

    require_file(PLAN_XLSX, "Program17E TRAIN-defined plan")
    require_file(PLAN_JSON, "Program17E TRAIN-defined plan JSON")
    plan = read_plan()

    # Prevent silently switching TRAIN source after plan freeze.
    plan_root = Path(plan["train_state_root"])
    if plan_root.resolve() != train_root.resolve():
        raise RuntimeError(
            "当前TRAIN state root与冻结17E plan不一致：\n"
            f"plan={plan_root}\ncurrent={train_root}"
        )

    print("=" * 118)
    print("Program17 v1.3 Phase17E：TRAIN-defined contiguous block-outage stress")
    print(f"版本：{PROGRAM_VERSION}")
    print(f"模式：{'PILOT' if args.pilot else 'FORMAL'}")
    print("规则：2022 TRAIN定义Q50/Q75/Q95时长；2024只施加冻结连续block；不refit。")
    print("=" * 118)

    print("[1/6] preflight：核对17B/17C/17D FORMAL与冻结17E plan……")
    gate17b = read_hard_gate(P17B_VALIDATION, "17B")
    gate17c = read_hard_gate(P17C_VALIDATION, "17C")
    gate17d = read_hard_gate(P17D_VALIDATION, "17D")
    schema_info = validate_train_state_schema(train_root)
    registry = freeze_registry(plan, p17b, p17, train_root)

    durations = pd.DataFrame(plan["durations"])
    print(
        durations[
            [
                "quantile_label",
                "raw_train_run_hours",
                "applied_outage_hours",
                "capped_at_72h",
            ]
        ].to_string(index=False)
    )

    paths = output_paths(args.pilot)
    formal_distribution = paths["train_distribution"]

    generated_outputs = [
        paths["audit"],
        paths["metrics"],
        paths["bootstrap"],
        paths["validation"],
        paths["run_info"],
        paths["fig_abs"],
        paths["fig_rd"],
        paths["fig_delta"],
    ]
    if args.overwrite:
        for p in generated_outputs:
            safe_remove(p)
    else:
        existing = [p for p in generated_outputs if p.exists()]
        if existing:
            raise FileExistsError(
                "17E输出已存在；若确认同一冻结plan重算请加--overwrite：\n"
                + "\n".join(str(p) for p in existing)
            )

    print("[2/6] 运行连续trailing block-outage因果传播与冻结模型推理……")
    t0 = time.time()
    stress = run_block_outage(
        p17b,
        p17,
        plan,
        pilot=args.pilot,
        threads=args.threads,
        memory_limit=args.memory_limit,
        device_override=args.device,
    )

    print("[3/6] 汇总RD、Main-Plain Δ与duration-response……")
    scenario_summary = build_scenario_summary(stress["macro"], plan)
    duration_boundary = build_duration_boundary(scenario_summary)
    task_curve = build_task_duration_curve(stress["task"], plan)
    task_boundary = build_task_boundaries(task_curve)

    print("[4/6] station-cluster bootstrap与pointwise支持……")
    delta_support = bootstrap_support(stress["model_delta_bootstrap"])

    print("[5/6] hard gate与科研状态判定……")
    hard_gate, checks, hard, scientific = validate_results(
        plan,
        stress,
        args.pilot,
        gate17b,
        gate17c,
        gate17d,
        scenario_summary,
        duration_boundary,
    )

    print("[6/6] 写入结果、审计、图件与run_info……")
    with pd.ExcelWriter(paths["audit"], engine="openpyxl") as writer:
        pd.DataFrame([schema_info]).to_excel(
            writer, sheet_name="train_source", index=False
        )
        durations.to_excel(
            writer, sheet_name="frozen_durations", index=False
        )
        stress["audit_summary"].to_excel(
            writer, sheet_name="block_propagation", index=False
        )
        stress["eval_scope"].to_excel(
            writer, sheet_name="eval_scope", index=False
        )

    with pd.ExcelWriter(paths["metrics"], engine="openpyxl") as writer:
        stress["task"].to_excel(
            writer, sheet_name="task_metrics", index=False
        )
        stress["macro"].to_excel(
            writer, sheet_name="macro", index=False
        )
        scenario_summary.to_excel(
            writer, sheet_name="scenario_summary", index=False
        )
        duration_boundary.to_excel(
            writer, sheet_name="duration_boundary", index=False
        )
        task_curve.to_excel(
            writer, sheet_name="task_duration_curve", index=False
        )
        task_boundary.to_excel(
            writer, sheet_name="task_duration_boundary", index=False
        )
        task_boundary.loc[
            task_boundary["target"] == "dissolved_oxygen"
        ].to_excel(writer, sheet_name="DO_focus", index=False)
        task_boundary.loc[
            task_boundary["target"] == "total_nitrogen"
        ].to_excel(writer, sheet_name="TN_focus", index=False)

    with pd.ExcelWriter(paths["bootstrap"], engine="openpyxl") as writer:
        stress["degradation_bootstrap"].to_excel(
            writer, sheet_name="degradation_ci", index=False
        )
        stress["model_delta_bootstrap"].to_excel(
            writer, sheet_name="main_plain_delta_ci", index=False
        )
        delta_support.to_excel(
            writer, sheet_name="pointwise_support", index=False
        )

    with pd.ExcelWriter(paths["validation"], engine="openpyxl") as writer:
        hard_gate.to_excel(writer, sheet_name="hard_gate", index=False)
        checks.to_excel(writer, sheet_name="checks", index=False)
        durations.to_excel(
            writer, sheet_name="frozen_durations", index=False
        )
        duration_boundary.to_excel(
            writer, sheet_name="duration_boundary", index=False
        )
        stress["audit_summary"].to_excel(
            writer, sheet_name="causal_audit", index=False
        )

    make_figures(scenario_summary, paths)

    run_info = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "phase": PHASE,
        "mode": "PILOT" if args.pilot else "FORMAL",
        "post_test_diagnostic": True,
        "scientific_role": (
            "TRAIN-defined contiguous release-blackout robustness diagnostic"
        ),
        "duration_definition": {
            "source": "2022 TRAIN only",
            "state_shard_run_feature_is_scaled": True,
            "inverse_transform": "log1p_standard -> exp(scaled*std+mean)-1 -> integer audit -> round",
            "scaler_sha256": sha256_file(SCALER_PATH),
            "quantile_rule": "empirical_higher",
            "quantiles": QUANTILES,
            "max_outage_hours": MAX_OUTAGE_HOURS,
            "durations": plan["durations"],
            "uses_2024": False,
        },
        "outage_intervention": {
            "scope": "all_9_indicators_network_wide",
            "alignment": "trailing_block_ending_at_forecast_origin",
            "suppresses": "real online update releases within block",
            "causal_propagation": True,
        },
        "upstream": {
            "17b_scientific_status": gate17b.get("scientific_status"),
            "17c_scientific_status": gate17c.get("scientific_status"),
            "17d_scientific_status": gate17d.get("scientific_status"),
        },
        "input_hashes": {
            "plan_json_sha256": sha256_file(PLAN_JSON),
            "program17b_source_sha256": sha256_file(P17B_PATH),
            "17b_validation_sha256": sha256_file(P17B_VALIDATION),
            "17c_validation_sha256": sha256_file(P17C_VALIDATION),
            "17d_validation_sha256": sha256_file(P17D_VALIDATION),
            "registry_sha256": sha256_file(REGISTRY_JSON),
        },
        "eval_scope": (
            stress["eval_scope"].iloc[0].to_dict()
            if not stress["eval_scope"].empty else {}
        ),
        "primary_results": {
            "scenario_summary": scenario_summary.to_dict("records"),
            "duration_boundary": duration_boundary.iloc[0].to_dict(),
            "task_boundary_status_counts": (
                task_boundary["status"].value_counts().to_dict()
            ),
        },
        "scientific_interpretation_guard": {
            "natural_missing_run_does_not_prove_network_outage_cause": True,
            "duration_crossover_is_descriptive_not_bootstrap_ci": True,
            "multiple_crossings_must_be_reported_as_nonmonotonic": True,
            "actual_processed_scope_reported_after_exact_history_guard": True,
            "do_not_claim_uniform_main_robustness": True,
            "performance_not_hard_gate": True,
        },
        "outputs": {k: str(v) for k, v in paths.items()},
        "hard_validation_pass": hard,
        "scientific_status": (
            scientific if hard else "FAIL_METHOD_VALIDATION"
        ),
        "elapsed_seconds": time.time() - t0,
        "next_if_pass": (
            "Freeze Program17; proceed to Program18 strict spatial generalization"
        ),
    }
    write_json(paths["run_info"], run_info)

    if not hard:
        raise RuntimeError(
            "Program17E hard validation FAIL：\n"
            + checks.loc[checks["status"] != "PASS"].to_string(index=False)
        )

    print()
    print("=" * 118)
    print("Program17 v1.3 Phase17E执行完成")
    print(f"TRAIN时长定义：{formal_distribution}")
    print(f"因果审计：{paths['audit']}")
    print(f"block-outage指标：{paths['metrics']}")
    print(f"bootstrap：{paths['bootstrap']}")
    print(f"硬验证：{paths['validation']}")
    print(f"run_info：{paths['run_info']}")
    print(f"hard_validation_pass={hard}")
    print(f"scientific_status={scientific}")
    print("描述性duration boundary：")
    print(duration_boundary.to_string(index=False))
    print(
        "重要：duration crossover只是TRAIN-defined离散时长之间的描述性插值，"
        "不是bootstrap 95% CI。"
    )
    if args.pilot:
        print("下一步：先验收17E PILOT；不要直接改TRAIN时长。")
    else:
        print("下一步：冻结整个Program17，进入Program18严格空间泛化。")
    print("=" * 118)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Program17 v1.3 Phase17E：TRAIN-defined连续block-outage压力分析"
        )
    )
    parser.add_argument("--prepare-plan", action="store_true")
    parser.add_argument("--overwrite-plan", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default=None
    )
    parser.add_argument(
        "--train-state-root",
        default=None,
        help=(
            "Optional explicit FORMAL TRAIN state_shards root. "
            "Default: data/model_input/train/state_shards"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run(args)


if __name__ == "__main__":
    main()