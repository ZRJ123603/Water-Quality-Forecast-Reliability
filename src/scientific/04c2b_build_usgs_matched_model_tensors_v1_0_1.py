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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ==================================================================================================
# EMS-V2 Stage4C-2B
# Build matched USGS tensors for GRU-D / CIS-GRU-D / PlainLSTM / IS-LSTM.
#
# This program DOES NOT fit a predictive model and DOES NOT compute predictive performance.
# It only:
#   - verifies frozen upstream protocols/assets,
#   - constructs the exact matched input tensors,
#   - fits TRAIN-only scalers,
#   - applies those scalers to VALIDATION and FINAL_EXTERNAL_EVALUATION,
#   - writes hard QA / manifest assets.
#
# Scientific guards:
#   - formal 12-site cohort is fixed;
#   - eight 7-day windows are fixed;
#   - TRAIN=2022Q1/Q2/Q3, VALIDATION=2022Q4, FINAL=2023Q1-Q4;
#   - no final-evaluation statistic enters any scaler;
#   - no performance-based sample/site/horizon selection.
# ==================================================================================================


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

PROTOCOL_V1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1.json'
)
PROTOCOL_V1_1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1_1.json'
)
STAGE4C1_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_dataset/manifest_v1.json'
)

DECISION_STATES = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_decision_states_v1.parquet'
)
SUPERVISED_ORIGINS = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_supervised_origins_v1.parquet'
)

OUT_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1'
CONFIG_ROOT = _ems_work_root() / 'A RE/data/configs/EMS_V2'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_tensor_audit'
MANIFEST_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_tensors'

SCALER_JSON = _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'
FEATURE_JSON = _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
SCALER_AUDIT_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_tensor_audit/scaler_audit_v1.csv'
SPLIT_AUDIT_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_tensor_audit/split_tensor_audit_v1.csv'
HARD_QA_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_tensor_audit/hard_validation_v1.csv'
MANIFEST_JSON = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_tensors/manifest_v1.json'


VARIABLES = [
    "water_temperature",
    "specific_conductance",
    "dissolved_oxygen",
    "ph",
    "turbidity",
]

STATE_SUFFIXES = [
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

GLOBAL_STATE_FEATURES = [
    "core_valid_indicator_count",
    "core_updated_indicator_count",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]

STATE_FEATURES = [
    f"{v}__{suffix}"
    for v in VARIABLES
    for suffix in STATE_SUFFIXES
] + GLOBAL_STATE_FEATURES

LSTM_FEATURES = (
    [f"{v}__model_value_24h" for v in VARIABLES]
    + [f"{v}__model_missing_mask_24h" for v in VARIABLES]
    + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
)

HORIZONS = [4, 12, 24]
HISTORY_STEPS = 12
GRID_HOURS = 4
FRESH_HOURS = 24.0
GRID_POINTS_PER_WINDOW = 42

SPLIT_WINDOWS = {
    "TRAIN": ["2022Q1", "2022Q2", "2022Q3"],
    "VALIDATION": ["2022Q4"],
    "FINAL_EXTERNAL_EVALUATION": ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
}

EXPECTED_SAMPLE_COUNTS = {
    "TRAIN": 1080,
    "VALIDATION": 360,
    "FINAL_EXTERNAL_EVALUATION": 1440,
}

EXPECTED_LABEL_MASK_TOTALS = {
    "TRAIN": {4: 1057, 12: 987, 24: 882},
    "VALIDATION": {4: 360, 12: 336, 24: 300},
    "FINAL_EXTERNAL_EVALUATION": {4: 1426, 12: 1332, 24: 1191},
}

SPLIT_DIRNAME = {
    "TRAIN": "train",
    "VALIDATION": "validation",
    "FINAL_EXTERNAL_EVALUATION": "final_external_evaluation",
}

BINARY_STATE_SUFFIXES = {
    "model_missing_mask_24h",
    "stale_mask_24h",
    "update_flag",
    "new_observation_flag",
    "revision_update_flag",
}

LOG1P_STATE_SUFFIXES = {
    "observation_age_hours",
    "information_delay_hours",
    "time_since_last_valid_hours",
    "consecutive_missing_steps",
}

STANDARD_GLOBALS = {
    "core_valid_indicator_count",
    "core_updated_indicator_count",
}

CYCLIC_GLOBALS = {
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build EMS-V2 Stage4C-2B matched USGS tensors."
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Intentionally regenerate Stage4C-2B outputs. Raw/upstream assets are never modified.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure helper-function tests and exit; reads no project data.",
    )
    return p.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def bool_value(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None:
        return False
    if isinstance(v, float) and np.isnan(v):
        return False
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n", "", "nan", "none"}:
        return False
    raise ValueError(f"Cannot parse bool value: {v!r}")


def sample_mean_std(x: np.ndarray) -> tuple[float, float, bool, int]:
    z = np.asarray(x, dtype=np.float64)
    z = z[np.isfinite(z)]
    if z.size == 0:
        raise RuntimeError("Cannot fit scaler: zero finite TRAIN observations.")
    mean = float(np.mean(z))
    if z.size >= 2:
        std_raw = float(np.std(z, ddof=1))
    else:
        std_raw = float("nan")
    constant = (not np.isfinite(std_raw)) or std_raw <= 1e-12
    std = 1.0 if constant else std_raw
    return mean, std, bool(constant), int(z.size)


def scale_standard(
    x: np.ndarray,
    mean: float,
    std: float,
    *,
    missing_fill: float = 0.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    out = np.full(a.shape, float(missing_fill), dtype=np.float32)
    m = np.isfinite(a)
    if np.any(m):
        out[m] = ((a[m] - float(mean)) / float(std)).astype(np.float32)
    return out


def scale_log1p_standard(
    x: np.ndarray,
    mean: float,
    std: float,
    *,
    missing_fill: float = 0.0,
) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    out = np.full(a.shape, float(missing_fill), dtype=np.float32)
    m = np.isfinite(a)
    if np.any(a[m] < 0):
        raise RuntimeError("Negative value encountered in log1p state feature.")
    if np.any(m):
        out[m] = ((np.log1p(a[m]) - float(mean)) / float(std)).astype(np.float32)
    return out


def canonical_delta(m: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    m = np.asarray(m, dtype=np.uint8)
    if m.ndim != 2:
        raise ValueError("M must be [time, variable].")
    if len(times) != m.shape[0]:
        raise ValueError("times/M length mismatch.")

    out = np.zeros(m.shape, dtype=np.float32)
    if len(times) <= 1:
        return out

    # IMPORTANT: do not infer datetime integer units from DatetimeIndex.asi8.
    # Depending on pandas/Arrow versions, the backing resolution may be ns/us.
    # TimedeltaIndex.total_seconds() is unit-invariant and preserves the frozen
    # scientific meaning: elapsed hours on the actual 4-h decision timeline.
    idx = pd.DatetimeIndex(times)
    dt_hours = np.asarray(
        (idx[1:] - idx[:-1]).total_seconds(),
        dtype=np.float64,
    ) / 3600.0

    if np.any(dt_hours <= 0):
        raise RuntimeError("Non-positive decision-time gap.")
    if not np.allclose(dt_hours, GRID_HOURS, atol=1e-9):
        raise RuntimeError(f"Decision grid is not exactly {GRID_HOURS} h: {dt_hours}")

    for t in range(1, len(times)):
        dt = float(dt_hours[t - 1])
        observed_previous = m[t - 1] == 1
        out[t, observed_previous] = dt
        out[t, ~observed_previous] = out[t - 1, ~observed_previous] + dt

    return out


def cyclic_time_features(times: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    # Frozen external-network implementation:
    # hour cycle = 24 h; annual cycle = 365.25 d.
    idx = pd.DatetimeIndex(times)
    hour = (
        idx.hour.to_numpy(dtype=np.float64)
        + idx.minute.to_numpy(dtype=np.float64) / 60.0
        + idx.second.to_numpy(dtype=np.float64) / 3600.0
    )
    doy = idx.dayofyear.to_numpy(dtype=np.float64) - 1.0

    hour_angle = 2.0 * np.pi * hour / 24.0
    doy_angle = 2.0 * np.pi * doy / 365.25

    return {
        "hour_sin": np.sin(hour_angle).astype(np.float32),
        "hour_cos": np.cos(hour_angle).astype(np.float32),
        "doy_sin": np.sin(doy_angle).astype(np.float32),
        "doy_cos": np.cos(doy_angle).astype(np.float32),
    }


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def ensure_output_policy(overwrite: bool) -> None:
    outputs = [
        OUT_ROOT,
        SCALER_JSON,
        FEATURE_JSON,
        SCALER_AUDIT_CSV,
        SPLIT_AUDIT_CSV,
        HARD_QA_CSV,
        MANIFEST_JSON,
    ]
    existing = [p for p in outputs if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage4C-2B outputs already exist. Refusing to overwrite.\n"
            "Use --overwrite only for an intentional exact rebuild.\n"
            + "\n".join(str(x) for x in existing)
        )
    if overwrite:
        for p in outputs:
            safe_remove(p)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)


def verify_stage4c1_manifest_asset(
    manifest: dict[str, Any],
    path: Path,
) -> None:
    outputs = manifest.get("outputs", {})
    entry = outputs.get(str(path))
    if entry is None:
        raise RuntimeError(
            f"Stage4C-1 manifest does not contain expected output asset: {path}"
        )
    expected = str(entry.get("sha256", "")).lower()
    observed = sha256_file(path).lower()
    if expected != observed:
        raise RuntimeError(
            f"Stage4C-1 asset hash mismatch:\n{path}\nexpected={expected}\nobserved={observed}"
        )


def validate_upstream() -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    required = [
        PROTOCOL_V1,
        PROTOCOL_V1_1,
        STAGE4C1_MANIFEST,
        DECISION_STATES,
        SUPERVISED_ORIGINS,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen upstream asset(s):\n" + "\n".join(missing))

    p1 = load_json(PROTOCOL_V1)
    p11 = load_json(PROTOCOL_V1_1)
    dsm = load_json(STAGE4C1_MANIFEST)

    if p1.get("status") != "FROZEN_BEFORE_STAGE4C2_TENSOR_BUILD_AND_MODEL_FITTING":
        raise RuntimeError("Stage4C-2 v1 parent protocol status is not frozen.")
    if p11.get("status") != "FROZEN_IMPLEMENTATION_CLARIFICATION_BEFORE_TENSOR_BUILD_AND_MODEL_FITTING":
        raise RuntimeError("Stage4C-2 v1.1 clarification status is not frozen.")
    if not bool(p11.get("hard_validation_pass")):
        raise RuntimeError("Stage4C-2 v1.1 hard_validation_pass != True.")
    if not bool(dsm.get("hard_validation_pass")):
        raise RuntimeError("Stage4C-1 manifest hard_validation_pass != True.")

    parent_hash = str(p11.get("parent_protocol_sha256", "")).lower()
    if parent_hash != sha256_file(PROTOCOL_V1).lower():
        raise RuntimeError("Stage4C-2 v1 parent hash no longer matches v1.1 clarification.")

    verify_stage4c1_manifest_asset(dsm, DECISION_STATES)
    verify_stage4c1_manifest_asset(dsm, SUPERVISED_ORIGINS)

    formal_sites = list(p1["formal_cohort"]["site_ids"])
    if len(formal_sites) != 12 or len(set(formal_sites)) != 12:
        raise RuntimeError("Frozen formal cohort is not exactly 12 unique sites.")

    return p11, dsm, formal_sites


def load_inputs(formal_sites: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = pd.read_parquet(DECISION_STATES)
    origins = pd.read_parquet(SUPERVISED_ORIGINS)

    if len(states) != 20_160:
        raise RuntimeError(f"Stage4C-1 decision-state row count changed: {len(states)} != 20160")
    if len(origins) != 7_968:
        raise RuntimeError(f"Stage4C-1 origin row count changed: {len(origins)} != 7968")

    for col in ["decision_time", "source_time"]:
        states[col] = pd.to_datetime(states[col], utc=True, errors="coerce")
    for col in ["origin_time", "sequence_start_time", "target_time"]:
        origins[col] = pd.to_datetime(origins[col], utc=True, errors="coerce")

    if states["decision_time"].isna().any():
        raise RuntimeError("Unparseable Stage4C-1 decision_time.")
    if origins["origin_time"].isna().any():
        raise RuntimeError("Unparseable Stage4C-1 origin_time.")

    observed_sites = set(states["monitoring_location_id"].astype(str))
    if observed_sites != set(formal_sites):
        raise RuntimeError(
            f"Decision-state site set differs from frozen cohort.\n"
            f"observed={sorted(observed_sites)}\nexpected={sorted(formal_sites)}"
        )

    if set(states["variable_group"].astype(str)) != set(VARIABLES):
        raise RuntimeError(
            "Stage4C-1 variable set/order contract mismatch. "
            f"Observed={sorted(states['variable_group'].astype(str).unique())}"
        )

    if set(origins["horizon_hours"].astype(int).unique()) != set(HORIZONS):
        raise RuntimeError("Stage4C-1 horizon set changed.")

    origins["target_valid_bool"] = origins["target_valid"].map(bool_value)

    return states, origins


def build_segment(
    g: pd.DataFrame,
    *,
    site: str,
    window: str,
    split: str,
) -> dict[str, Any]:
    per_var = {}
    common_times = None

    for var in VARIABLES:
        x = (
            g.loc[g["variable_group"].astype(str) == var]
            .sort_values("decision_time")
            .reset_index(drop=True)
            .copy()
        )
        if len(x) != GRID_POINTS_PER_WINDOW:
            raise RuntimeError(
                f"{site}/{window}/{var}: expected {GRID_POINTS_PER_WINDOW} rows, found {len(x)}"
            )

        times = pd.DatetimeIndex(x["decision_time"])
        if common_times is None:
            common_times = times
        elif not common_times.equals(times):
            raise RuntimeError(f"{site}/{window}: variable decision grids differ.")

        source = pd.DatetimeIndex(x["source_time"])
        raw = pd.to_numeric(x["value"], errors="coerce").to_numpy(dtype=np.float64)
        age = pd.to_numeric(x["age_hours"], errors="coerce").to_numpy(dtype=np.float64)

        has_source = ~pd.isna(source)
        if np.any(has_source & ~np.isfinite(raw)):
            raise RuntimeError(f"{site}/{window}/{var}: finite source_time with nonfinite selected value.")

        # Never permit future source information.
        valid_source = ~source.isna()
        if np.any(source[valid_source] > times[valid_source]):
            raise RuntimeError(f"{site}/{window}/{var}: future source timestamp detected.")

        update = np.zeros(len(x), dtype=np.uint8)
        for t in range(1, len(x)):
            cur_valid = not pd.isna(source[t])
            prev_valid = not pd.isna(source[t - 1])
            if cur_valid and (
                (not prev_valid)
                or pd.Timestamp(source[t]) > pd.Timestamp(source[t - 1])
            ):
                update[t] = 1

        # A source timestamp may not move backward.
        for t in range(1, len(x)):
            if (not pd.isna(source[t])) and (not pd.isna(source[t - 1])):
                if pd.Timestamp(source[t]) < pd.Timestamp(source[t - 1]):
                    raise RuntimeError(f"{site}/{window}/{var}: source timestamp moved backward.")

        missing24 = (
            (~np.isfinite(raw))
            | (~np.isfinite(age))
            | (age > FRESH_HOURS)
        ).astype(np.uint8)

        stale24 = (
            np.isfinite(raw)
            & np.isfinite(age)
            & (age > FRESH_HOURS)
        ).astype(np.uint8)

        model_value24 = raw.copy()
        model_value24[missing24 == 1] = np.nan

        consecutive_missing = np.zeros(len(x), dtype=np.float64)
        run = 0
        for t in range(len(x)):
            if update[t] == 1:
                run = 0
            else:
                run += 1
            consecutive_missing[t] = float(run)

        per_var[var] = {
            "raw": raw,
            "age": age,
            "source": source,
            "update": update,
            "M": (update & np.isfinite(raw).astype(np.uint8)).astype(np.uint8),
            "model_missing_mask_24h": missing24,
            "stale_mask_24h": stale24,
            "model_value_24h": model_value24,
            "new_observation_flag": update.copy(),
            "revision_update_flag": np.zeros(len(x), dtype=np.uint8),
            "information_delay_hours": np.zeros(len(x), dtype=np.float64),
            "time_since_last_valid_hours": age.copy(),
            "consecutive_missing_steps": consecutive_missing,
        }

    assert common_times is not None

    M = np.stack([per_var[v]["M"] for v in VARIABLES], axis=1).astype(np.uint8)
    Delta = canonical_delta(M, common_times)

    cyc = cyclic_time_features(common_times)

    core_valid = (
        len(VARIABLES)
        - np.stack(
            [per_var[v]["model_missing_mask_24h"] for v in VARIABLES],
            axis=1,
        ).sum(axis=1)
    ).astype(np.float64)

    core_updated = M.sum(axis=1).astype(np.float64)

    raw_state: dict[str, np.ndarray] = {}
    for v in VARIABLES:
        raw_state[f"{v}__model_missing_mask_24h"] = per_var[v]["model_missing_mask_24h"].astype(np.float64)
        raw_state[f"{v}__stale_mask_24h"] = per_var[v]["stale_mask_24h"].astype(np.float64)
        raw_state[f"{v}__update_flag"] = per_var[v]["update"].astype(np.float64)
        raw_state[f"{v}__new_observation_flag"] = per_var[v]["new_observation_flag"].astype(np.float64)
        raw_state[f"{v}__revision_update_flag"] = per_var[v]["revision_update_flag"].astype(np.float64)
        raw_state[f"{v}__observation_age_hours"] = per_var[v]["age"].astype(np.float64)
        raw_state[f"{v}__information_delay_hours"] = per_var[v]["information_delay_hours"].astype(np.float64)
        raw_state[f"{v}__time_since_last_valid_hours"] = per_var[v]["time_since_last_valid_hours"].astype(np.float64)
        raw_state[f"{v}__consecutive_missing_steps"] = per_var[v]["consecutive_missing_steps"].astype(np.float64)

    raw_state["core_valid_indicator_count"] = core_valid
    raw_state["core_updated_indicator_count"] = core_updated
    for k, arr in cyc.items():
        raw_state[k] = arr.astype(np.float64)

    if set(raw_state) != set(STATE_FEATURES):
        raise RuntimeError(f"Internal state feature contract mismatch for {site}/{window}.")

    return {
        "site": site,
        "window": window,
        "split": split,
        "times": common_times,
        "per_var": per_var,
        "M": M,
        "Delta": Delta,
        "raw_state": raw_state,
    }


def build_all_segments(
    states: pd.DataFrame,
    formal_sites: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    segments: dict[tuple[str, str], dict[str, Any]] = {}

    expected_windows = {
        w: split
        for split, windows in SPLIT_WINDOWS.items()
        for w in windows
    }

    for site in formal_sites:
        site_df = states.loc[states["monitoring_location_id"].astype(str) == site]
        observed_windows = set(site_df["window"].astype(str).unique())
        if observed_windows != set(expected_windows):
            raise RuntimeError(
                f"{site}: window set mismatch. observed={sorted(observed_windows)} "
                f"expected={sorted(expected_windows)}"
            )

        for window, split in expected_windows.items():
            g = site_df.loc[site_df["window"].astype(str) == window]
            split_values = set(g["split"].astype(str).unique())
            if split_values != {split}:
                raise RuntimeError(
                    f"{site}/{window}: split mismatch {split_values} != {split}"
                )
            segments[(site, window)] = build_segment(
                g,
                site=site,
                window=window,
                split=split,
            )

    if len(segments) != 12 * 8:
        raise RuntimeError(f"Expected 96 site-window segments, found {len(segments)}.")

    return segments


def fit_grud_scaler(
    segments: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    out = {}
    for j, v in enumerate(VARIABLES):
        values = []
        for seg in segments.values():
            if seg["split"] != "TRAIN":
                continue
            raw = seg["per_var"][v]["raw"]
            m = seg["M"][:, j].astype(bool)
            values.append(raw[m])
        z = np.concatenate(values) if values else np.array([], dtype=np.float64)
        mean, std, constant, n = sample_mean_std(z)
        out[v] = {
            "transform": "standard",
            "fit_split": "TRAIN",
            "fit_population": "valid_4h_update_events_M1",
            "mean": mean,
            "std": std,
            "constant_guard": constant,
            "n_train": n,
        }
    return out


def fit_lstm_value_scaler(
    segments: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    out = {}
    for v in VARIABLES:
        values = []
        for seg in segments.values():
            if seg["split"] != "TRAIN":
                continue
            values.append(seg["per_var"][v]["model_value_24h"])
        z = np.concatenate(values)
        mean, std, constant, n = sample_mean_std(z)
        out[v] = {
            "transform": "standard",
            "fit_split": "TRAIN",
            "fit_population": "finite_model_value_24h_state_rows",
            "mean": mean,
            "std": std,
            "constant_guard": constant,
            "n_train": n,
        }
    return out


def fit_state_scalers(
    segments: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    out = {}

    for name in STATE_FEATURES:
        train_values = np.concatenate(
            [
                seg["raw_state"][name]
                for seg in segments.values()
                if seg["split"] == "TRAIN"
            ]
        )

        if "__" in name:
            suffix = name.split("__", 1)[1]
            if suffix in BINARY_STATE_SUFFIXES:
                out[name] = {
                    "transform": "passthrough",
                    "fit_split": "NONE",
                }
            elif suffix in LOG1P_STATE_SUFFIXES:
                finite = train_values[np.isfinite(train_values)]
                if np.any(finite < 0):
                    raise RuntimeError(f"Negative TRAIN value in log1p feature: {name}")
                transformed = np.log1p(finite)
                mean, std, constant, n = sample_mean_std(transformed)
                out[name] = {
                    "transform": "log1p_standard",
                    "fit_split": "TRAIN",
                    "mean": mean,
                    "std": std,
                    "constant_guard": constant,
                    "n_train": n,
                    "scaled_missing_fill_value": 0.0,
                }
            else:
                raise RuntimeError(f"Unknown per-indicator state feature: {name}")
        else:
            if name in STANDARD_GLOBALS:
                mean, std, constant, n = sample_mean_std(train_values)
                out[name] = {
                    "transform": "standard",
                    "fit_split": "TRAIN",
                    "mean": mean,
                    "std": std,
                    "constant_guard": constant,
                    "n_train": n,
                    "scaled_missing_fill_value": 0.0,
                }
            elif name in CYCLIC_GLOBALS:
                out[name] = {
                    "transform": "passthrough",
                    "fit_split": "NONE",
                }
            else:
                raise RuntimeError(f"Unknown global state feature: {name}")

    return out


def fit_label_scalers(origins: pd.DataFrame) -> dict[str, Any]:
    out = {}
    train = origins.loc[origins["split"].astype(str) == "TRAIN"].copy()

    for h in HORIZONS:
        g = train.loc[
            (train["horizon_hours"].astype(int) == h)
            & train["target_valid_bool"]
        ]
        y = pd.to_numeric(g["target_value"], errors="coerce").to_numpy(dtype=np.float64)
        mean, std, constant, n = sample_mean_std(y)
        out[str(h)] = {
            "target": "dissolved_oxygen",
            "horizon_hours": h,
            "transform": "standard",
            "fit_split": "TRAIN",
            "mean": mean,
            "std": std,
            "constant_guard": constant,
            "n_train": n,
        }

    return out


def transform_state_sequence(
    seg: dict[str, Any],
    state_scalers: dict[str, Any],
) -> np.ndarray:
    cols = []
    for name in STATE_FEATURES:
        raw = seg["raw_state"][name]
        s = state_scalers[name]
        t = s["transform"]

        if t == "passthrough":
            col = np.asarray(raw, dtype=np.float32)
            # The only passthrough features are guaranteed finite.
            if not np.isfinite(col).all():
                raise RuntimeError(
                    f"Nonfinite passthrough state feature {name} in "
                    f"{seg['site']}/{seg['window']}"
                )
        elif t == "standard":
            col = scale_standard(
                raw,
                s["mean"],
                s["std"],
                missing_fill=0.0,
            )
        elif t == "log1p_standard":
            col = scale_log1p_standard(
                raw,
                s["mean"],
                s["std"],
                missing_fill=0.0,
            )
        else:
            raise RuntimeError(f"Unknown state transform {t!r} for {name}")

        cols.append(col)

    S = np.stack(cols, axis=1).astype(np.float32)
    if S.shape != (GRID_POINTS_PER_WINDOW, 51):
        raise RuntimeError(f"S timeline shape mismatch: {S.shape}")
    if not np.isfinite(S).all():
        raise RuntimeError(f"Nonfinite scaled S in {seg['site']}/{seg['window']}")
    return S


def transform_lstm_sequence(
    seg: dict[str, Any],
    lstm_scaler: dict[str, Any],
) -> np.ndarray:
    cols = []

    for v in VARIABLES:
        s = lstm_scaler[v]
        cols.append(
            scale_standard(
                seg["per_var"][v]["model_value_24h"],
                s["mean"],
                s["std"],
                missing_fill=0.0,
            )
        )

    for v in VARIABLES:
        cols.append(
            seg["per_var"][v]["model_missing_mask_24h"].astype(np.float32)
        )

    cyc = cyclic_time_features(seg["times"])
    cols.extend(
        [
            cyc["hour_sin"],
            cyc["hour_cos"],
            cyc["doy_sin"],
            cyc["doy_cos"],
        ]
    )

    B = np.stack(cols, axis=1).astype(np.float32)
    if B.shape != (GRID_POINTS_PER_WINDOW, 14):
        raise RuntimeError(f"LSTM base timeline shape mismatch: {B.shape}")
    if not np.isfinite(B).all():
        raise RuntimeError(f"Nonfinite LSTM base in {seg['site']}/{seg['window']}")
    return B


def transform_grud_X_timeline(
    seg: dict[str, Any],
    grud_scaler: dict[str, Any],
) -> np.ndarray:
    X = np.zeros((GRID_POINTS_PER_WINDOW, len(VARIABLES)), dtype=np.float32)

    for j, v in enumerate(VARIABLES):
        raw = seg["per_var"][v]["raw"]
        m = seg["M"][:, j].astype(bool)
        if np.any(m & ~np.isfinite(raw)):
            raise RuntimeError(f"M=1 with nonfinite raw for {seg['site']}/{seg['window']}/{v}")
        s = grud_scaler[v]
        if np.any(m):
            X[m, j] = (
                (raw[m] - float(s["mean"])) / float(s["std"])
            ).astype(np.float32)

    return X


def origin_key(site: str, window: str, t: pd.Timestamp, h: int) -> tuple[str, str, int, int]:
    return (site, window, int(pd.Timestamp(t).value), int(h))


def build_origin_lookup(origins: pd.DataFrame) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    lookup = {}
    for row in origins.itertuples(index=False):
        key = origin_key(
            str(row.monitoring_location_id),
            str(row.window),
            pd.Timestamp(row.origin_time),
            int(row.horizon_hours),
        )
        if key in lookup:
            raise RuntimeError(f"Duplicate Stage4C-1 origin key: {key}")
        lookup[key] = {
            "target_valid": bool(row.target_valid_bool),
            "target_value": float(row.target_value) if pd.notna(row.target_value) else np.nan,
            "target_time": pd.Timestamp(row.target_time),
        }
    return lookup


def previous_update_raw(
    seg: dict[str, Any],
    *,
    start_idx: int,
    var_idx: int,
) -> float:
    if start_idx <= 0:
        return float("nan")

    m = seg["M"][:start_idx, var_idx]
    positions = np.flatnonzero(m == 1)
    if positions.size == 0:
        return float("nan")

    pos = int(positions[-1])
    v = VARIABLES[var_idx]
    raw = float(seg["per_var"][v]["raw"][pos])
    return raw if np.isfinite(raw) else float("nan")


def build_split_tensors(
    split: str,
    *,
    formal_sites: list[str],
    segments: dict[tuple[str, str], dict[str, Any]],
    origin_lookup: dict[tuple[str, str, int, int], dict[str, Any]],
    grud_scaler: dict[str, Any],
    lstm_scaler: dict[str, Any],
    state_scalers: dict[str, Any],
    label_scalers: dict[str, Any],
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    rows_meta = []
    Xs = []
    Ms = []
    Ds = []
    X0s = []
    Ss = []
    Bs = []
    Ys = []
    Yraws = []
    Ymasks = []

    windows = SPLIT_WINDOWS[split]

    for site in formal_sites:
        for window in windows:
            seg = segments[(site, window)]
            if seg["split"] != split:
                raise RuntimeError(f"Segment split mismatch for {site}/{window}")

            times = seg["times"]
            X_timeline = transform_grud_X_timeline(seg, grud_scaler)
            S_timeline = transform_state_sequence(seg, state_scalers)
            B_timeline = transform_lstm_sequence(seg, lstm_scaler)

            # Use h=4-compatible origin range as the multitask sample universe:
            # idx 11 ... 40 => 30 origins per site-window.
            first_origin_idx = HISTORY_STEPS - 1
            last_origin_idx = GRID_POINTS_PER_WINDOW - 2

            for origin_idx in range(first_origin_idx, last_origin_idx + 1):
                start_idx = origin_idx - HISTORY_STEPS + 1
                stop_idx = origin_idx + 1

                origin_time = pd.Timestamp(times[origin_idx])
                start_time = pd.Timestamp(times[start_idx])

                X = X_timeline[start_idx:stop_idx].copy()
                M = seg["M"][start_idx:stop_idx].astype(np.uint8, copy=True)
                D = seg["Delta"][start_idx:stop_idx].astype(np.float32, copy=True)
                S = S_timeline[start_idx:stop_idx].copy()
                B = B_timeline[start_idx:stop_idx].copy()

                x0 = np.zeros(len(VARIABLES), dtype=np.float32)
                x0_found = np.zeros(len(VARIABLES), dtype=np.uint8)
                for j, v in enumerate(VARIABLES):
                    raw0 = previous_update_raw(seg, start_idx=start_idx, var_idx=j)
                    if np.isfinite(raw0):
                        sc = grud_scaler[v]
                        x0[j] = np.float32(
                            (raw0 - float(sc["mean"])) / float(sc["std"])
                        )
                        x0_found[j] = 1
                    else:
                        # TRAIN empirical mean fallback -> standardized 0.
                        x0[j] = 0.0

                y = np.zeros(len(HORIZONS), dtype=np.float32)
                y_raw = np.full(len(HORIZONS), np.nan, dtype=np.float32)
                y_mask = np.zeros(len(HORIZONS), dtype=np.uint8)
                target_times = []

                for k, h in enumerate(HORIZONS):
                    key = origin_key(site, window, origin_time, h)
                    info = origin_lookup.get(key)
                    expected_target_time = origin_time + pd.Timedelta(hours=h)
                    target_times.append(expected_target_time)

                    if info is None:
                        # Horizon lies outside the frozen 7-day candidate set.
                        continue

                    if pd.Timestamp(info["target_time"]) != expected_target_time:
                        raise RuntimeError(
                            f"Target-time mismatch for {site}/{window}/{origin_time}/h{h}"
                        )

                    if info["target_valid"] and np.isfinite(info["target_value"]):
                        raw_y = float(info["target_value"])
                        sc = label_scalers[str(h)]
                        y_raw[k] = np.float32(raw_y)
                        y[k] = np.float32(
                            (raw_y - float(sc["mean"])) / float(sc["std"])
                        )
                        y_mask[k] = 1

                sample_id = (
                    f"{site}__{window}__"
                    f"{origin_time.strftime('%Y%m%dT%H%M%SZ')}"
                )

                Xs.append(X)
                Ms.append(M)
                Ds.append(D)
                X0s.append(x0)
                Ss.append(S)
                Bs.append(B)
                Ys.append(y)
                Yraws.append(y_raw)
                Ymasks.append(y_mask)

                rows_meta.append(
                    {
                        "sample_id": sample_id,
                        "monitoring_location_id": site,
                        "window": window,
                        "split": split,
                        "origin_time": origin_time,
                        "sequence_start_time": start_time,
                        "history_steps": HISTORY_STEPS,
                        "target_time_4h": target_times[0],
                        "target_time_12h": target_times[1],
                        "target_time_24h": target_times[2],
                        "Y_mask_4h": int(y_mask[0]),
                        "Y_mask_12h": int(y_mask[1]),
                        "Y_mask_24h": int(y_mask[2]),
                        "X_last0_found_count": int(x0_found.sum()),
                    }
                )

    arrays = {
        "X": np.stack(Xs).astype(np.float32),
        "M": np.stack(Ms).astype(np.uint8),
        "Delta": np.stack(Ds).astype(np.float32),
        "X_last0": np.stack(X0s).astype(np.float32),
        "S": np.stack(Ss).astype(np.float32),
        "LSTM_base": np.stack(Bs).astype(np.float32),
        "Y": np.stack(Ys).astype(np.float32),
        "Y_raw": np.stack(Yraws).astype(np.float32),
        "Y_mask": np.stack(Ymasks).astype(np.uint8),
    }
    metadata = pd.DataFrame(rows_meta)

    return arrays, metadata


def all_binary(a: np.ndarray) -> bool:
    return bool(np.isin(a, [0, 1]).all())


def write_split(
    split: str,
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
) -> dict[str, Path]:
    out_dir = OUT_ROOT / SPLIT_DIRNAME[split]
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for name, arr in arrays.items():
        p = out_dir / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        paths[name] = p

    meta_path = out_dir / "metadata.parquet"
    metadata.to_parquet(meta_path, index=False)
    paths["metadata"] = meta_path
    return paths


def build_scaler_audit(
    grud_scaler: dict[str, Any],
    lstm_scaler: dict[str, Any],
    state_scalers: dict[str, Any],
    label_scalers: dict[str, Any],
) -> pd.DataFrame:
    rows = []

    for v, s in grud_scaler.items():
        rows.append({"family": "GRUD_INPUT", "feature": v, **s})

    for v, s in lstm_scaler.items():
        rows.append({"family": "LSTM_MODEL_VALUE_24H", "feature": v, **s})

    for f, s in state_scalers.items():
        rows.append({"family": "INFORMATION_STATE", "feature": f, **s})

    for h, s in label_scalers.items():
        rows.append({"family": "DO_LABEL", "feature": f"dissolved_oxygen__{h}h", **s})

    return pd.DataFrame(rows)


def self_test() -> None:
    m = np.asarray(
        [
            [0],
            [1],
            [0],
            [0],
            [1],
        ],
        dtype=np.uint8,
    )
    t = pd.date_range("2022-01-01T00:00:00Z", periods=5, freq="4h")
    d = canonical_delta(m, t).reshape(-1)
    expected = np.asarray([0, 4, 4, 8, 12], dtype=np.float32)
    if not np.array_equal(d, expected):
        raise RuntimeError(f"Delta self-test failed: {d} != {expected}")

    mean, std, constant, n = sample_mean_std(np.asarray([1.0, 2.0, 3.0]))
    if n != 3 or constant:
        raise RuntimeError("sample_mean_std self-test failed.")
    if not np.isclose(mean, 2.0) or not np.isclose(std, 1.0):
        raise RuntimeError(f"sample_mean_std values wrong: mean={mean}, std={std}")

    z = scale_log1p_standard(
        np.asarray([0.0, np.nan, 3.0]),
        mean=0.0,
        std=1.0,
    )
    if not np.isclose(z[0], 0.0):
        raise RuntimeError("log1p scaling self-test failed at zero.")
    if z[1] != 0.0:
        raise RuntimeError("scaled missing fill self-test failed.")
    if not np.isclose(z[2], np.log(4.0)):
        raise RuntimeError("log1p scaling self-test failed at 3.")

    print("Stage4C-2B helper self-test: PASS")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return

    ensure_output_policy(args.overwrite)

    print("=" * 120)
    print("EMS-V2 Stage4C-2B: BUILD MATCHED USGS MODEL TENSORS")
    print("=" * 120)
    print("Predictive model fitting = FALSE")
    print("Predictive performance   = FALSE")
    print("Scaler fit scope         = TRAIN only")
    print("FINAL eval               = transform only")
    print()

    print("[1/8] Validating frozen Stage4C-2 v1/v1.1 and Stage4C-1 assets...")
    p11, dsm, formal_sites = validate_upstream()

    print("[2/8] Loading Stage4C-1 decision states and supervised origins...")
    states, origins = load_inputs(formal_sites)

    print("[3/8] Reconstructing exact 4-h causal segment semantics...")
    segments = build_all_segments(states, formal_sites)

    print("[4/8] Fitting TRAIN-only input/state/label scalers...")
    grud_scaler = fit_grud_scaler(segments)
    lstm_scaler = fit_lstm_value_scaler(segments)
    state_scalers = fit_state_scalers(segments)
    label_scalers = fit_label_scalers(origins)

    # Strong label-scaler support check against frozen Stage4C-1 counts.
    for h in HORIZONS:
        if int(label_scalers[str(h)]["n_train"]) != EXPECTED_LABEL_MASK_TOTALS["TRAIN"][h]:
            raise RuntimeError(
                f"TRAIN label scaler count h={h} changed: "
                f"{label_scalers[str(h)]['n_train']} != {EXPECTED_LABEL_MASK_TOTALS['TRAIN'][h]}"
            )

    scaler_payload = {
        "program": "EMS-V2 Stage4C-2B",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fit_split": "TRAIN",
        "validation_refit_performed": False,
        "final_external_evaluation_refit_performed": False,
        "sample_std_ddof": 1,
        "constant_std_guard": 1.0,
        "scaled_missing_fill_value": 0.0,
        "grud_input_scaler": grud_scaler,
        "lstm_model_value_24h_scaler": lstm_scaler,
        "information_state_scalers": state_scalers,
        "do_label_scalers_by_horizon": label_scalers,
    }
    SCALER_JSON.write_text(
        json.dumps(scaler_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    feature_payload = {
        "variables": VARIABLES,
        "grud_X_M_Delta_variable_order": VARIABLES,
        "information_state_suffixes": STATE_SUFFIXES,
        "information_state_feature_order": STATE_FEATURES,
        "information_state_feature_count": len(STATE_FEATURES),
        "lstm_base_feature_order": LSTM_FEATURES,
        "lstm_base_feature_count": len(LSTM_FEATURES),
        "target_order": [f"dissolved_oxygen__{h}h" for h in HORIZONS],
        "cyclic_encoding": {
            "timezone": "UTC",
            "hour": "sin/cos(2*pi*decimal_hour/24)",
            "day_of_year": "sin/cos(2*pi*(dayofyear-1)/365.25)",
        },
    }
    FEATURE_JSON.write_text(
        json.dumps(feature_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    origin_lookup = build_origin_lookup(origins)

    print("[5/8] Building TRAIN / VALIDATION / FINAL matched tensors...")
    split_arrays = {}
    split_meta = {}
    split_paths = {}

    for split in [
        "TRAIN",
        "VALIDATION",
        "FINAL_EXTERNAL_EVALUATION",
    ]:
        print(f"  -> {split}")
        arrays, metadata = build_split_tensors(
            split,
            formal_sites=formal_sites,
            segments=segments,
            origin_lookup=origin_lookup,
            grud_scaler=grud_scaler,
            lstm_scaler=lstm_scaler,
            state_scalers=state_scalers,
            label_scalers=label_scalers,
        )
        split_arrays[split] = arrays
        split_meta[split] = metadata
        split_paths[split] = write_split(split, arrays, metadata)

    print("[6/8] Running tensor hard validation...")
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: Any) -> None:
        checks.append(
            {
                "check": name,
                "pass": bool(passed),
                "detail": str(detail),
            }
        )

    add_check("formal_site_count_12", len(formal_sites) == 12, len(formal_sites))
    add_check("state_feature_count_51", len(STATE_FEATURES) == 51, len(STATE_FEATURES))
    add_check("lstm_feature_count_14", len(LSTM_FEATURES) == 14, len(LSTM_FEATURES))

    all_ids_by_split = {}
    split_audit_rows = []

    for split, arrays in split_arrays.items():
        n = EXPECTED_SAMPLE_COUNTS[split]
        meta = split_meta[split]
        all_ids_by_split[split] = set(meta["sample_id"].astype(str))

        expected_shapes = {
            "X": (n, 12, 5),
            "M": (n, 12, 5),
            "Delta": (n, 12, 5),
            "X_last0": (n, 5),
            "S": (n, 12, 51),
            "LSTM_base": (n, 12, 14),
            "Y": (n, 3),
            "Y_raw": (n, 3),
            "Y_mask": (n, 3),
        }

        for name, shp in expected_shapes.items():
            add_check(
                f"{split}_{name}_shape",
                arrays[name].shape == shp,
                f"{arrays[name].shape} expected {shp}",
            )

        add_check(f"{split}_sample_id_unique", meta["sample_id"].is_unique, len(meta))
        add_check(f"{split}_X_finite", np.isfinite(arrays["X"]).all(), "")
        add_check(f"{split}_Delta_finite", np.isfinite(arrays["Delta"]).all(), "")
        add_check(f"{split}_X_last0_finite", np.isfinite(arrays["X_last0"]).all(), "")
        add_check(f"{split}_S_finite", np.isfinite(arrays["S"]).all(), "")
        add_check(f"{split}_LSTM_base_finite", np.isfinite(arrays["LSTM_base"]).all(), "")
        add_check(f"{split}_Y_finite", np.isfinite(arrays["Y"]).all(), "")
        add_check(f"{split}_M_binary", all_binary(arrays["M"]), "")
        add_check(f"{split}_Y_mask_binary", all_binary(arrays["Y_mask"]), "")
        add_check(f"{split}_Delta_nonnegative", bool((arrays["Delta"] >= 0).all()), "")

        # Y_raw must be finite exactly where Y_mask==1, and NaN where mask==0.
        yraw = arrays["Y_raw"]
        ym = arrays["Y_mask"].astype(bool)
        add_check(
            f"{split}_Y_raw_mask_alignment",
            bool(np.isfinite(yraw[ym]).all() and np.isnan(yraw[~ym]).all()),
            "",
        )

        mask_totals = arrays["Y_mask"].sum(axis=0).astype(int)
        expected_mask_totals = np.asarray(
            [EXPECTED_LABEL_MASK_TOTALS[split][h] for h in HORIZONS],
            dtype=int,
        )
        add_check(
            f"{split}_label_mask_totals",
            np.array_equal(mask_totals, expected_mask_totals),
            f"observed={mask_totals.tolist()} expected={expected_mask_totals.tolist()}",
        )

        split_audit_rows.append(
            {
                "split": split,
                "samples": n,
                "stations": meta["monitoring_location_id"].nunique(),
                "windows": meta["window"].nunique(),
                "M_rate": float(arrays["M"].mean()),
                "Delta_median_hours": float(np.median(arrays["Delta"])),
                "Delta_p95_hours": float(np.quantile(arrays["Delta"], 0.95)),
                "Delta_max_hours": float(np.max(arrays["Delta"])),
                "Y_mask_4h": int(mask_totals[0]),
                "Y_mask_12h": int(mask_totals[1]),
                "Y_mask_24h": int(mask_totals[2]),
                "X_last0_found_mean_count": float(meta["X_last0_found_count"].mean()),
            }
        )

    add_check(
        "train_validation_sample_overlap_zero",
        len(all_ids_by_split["TRAIN"] & all_ids_by_split["VALIDATION"]) == 0,
        len(all_ids_by_split["TRAIN"] & all_ids_by_split["VALIDATION"]),
    )
    add_check(
        "train_final_sample_overlap_zero",
        len(all_ids_by_split["TRAIN"] & all_ids_by_split["FINAL_EXTERNAL_EVALUATION"]) == 0,
        len(all_ids_by_split["TRAIN"] & all_ids_by_split["FINAL_EXTERNAL_EVALUATION"]),
    )
    add_check(
        "validation_final_sample_overlap_zero",
        len(all_ids_by_split["VALIDATION"] & all_ids_by_split["FINAL_EXTERNAL_EVALUATION"]) == 0,
        len(all_ids_by_split["VALIDATION"] & all_ids_by_split["FINAL_EXTERNAL_EVALUATION"]),
    )

    add_check(
        "scaler_fit_train_only",
        scaler_payload["fit_split"] == "TRAIN",
        scaler_payload["fit_split"],
    )
    add_check(
        "validation_refit_false",
        scaler_payload["validation_refit_performed"] is False,
        scaler_payload["validation_refit_performed"],
    )
    add_check(
        "final_refit_false",
        scaler_payload["final_external_evaluation_refit_performed"] is False,
        scaler_payload["final_external_evaluation_refit_performed"],
    )
    add_check(
        "predictive_model_fitting_false",
        True,
        "Tensor construction only.",
    )
    add_check(
        "predictive_performance_computed_false",
        True,
        "No predictions or performance metrics are produced.",
    )

    hard_df = pd.DataFrame(checks)
    hard_pass = bool(hard_df["pass"].all())

    scaler_audit = build_scaler_audit(
        grud_scaler,
        lstm_scaler,
        state_scalers,
        label_scalers,
    )
    split_audit = pd.DataFrame(split_audit_rows)

    scaler_audit.to_csv(SCALER_AUDIT_CSV, index=False)
    split_audit.to_csv(SPLIT_AUDIT_CSV, index=False)
    hard_df.to_csv(HARD_QA_CSV, index=False)

    print("[7/8] Writing manifest with hashes...")
    output_hashes = {}
    for split, paths in split_paths.items():
        output_hashes[split] = {
            name: {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        }

    for name, path in {
        "scaler_json": SCALER_JSON,
        "feature_json": FEATURE_JSON,
        "scaler_audit_csv": SCALER_AUDIT_CSV,
        "split_audit_csv": SPLIT_AUDIT_CSV,
        "hard_validation_csv": HARD_QA_CSV,
    }.items():
        output_hashes[name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    manifest = {
        "program": "EMS-V2 Stage4C-2B",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_role": "matched external USGS tensor construction before predictive model fitting",
        "hard_validation_pass": hard_pass,
        "predictive_model_fitting": False,
        "predictive_performance_computed": False,
        "formal_sites": formal_sites,
        "variables": VARIABLES,
        "state_feature_count": 51,
        "lstm_base_feature_count": 14,
        "history_steps": 12,
        "history_interval_hours": 4,
        "history_elapsed_span_hours": 44,
        "target": "dissolved_oxygen",
        "horizons_hours": HORIZONS,
        "sample_counts": EXPECTED_SAMPLE_COUNTS,
        "expected_label_mask_totals": EXPECTED_LABEL_MASK_TOTALS,
        "upstream": {
            "stage4c2_v1": {
                "path": str(PROTOCOL_V1),
                "sha256": sha256_file(PROTOCOL_V1),
            },
            "stage4c2_v1_1": {
                "path": str(PROTOCOL_V1_1),
                "sha256": sha256_file(PROTOCOL_V1_1),
            },
            "stage4c1_manifest": {
                "path": str(STAGE4C1_MANIFEST),
                "sha256": sha256_file(STAGE4C1_MANIFEST),
            },
            "decision_states": {
                "path": str(DECISION_STATES),
                "sha256": sha256_file(DECISION_STATES),
            },
            "supervised_origins": {
                "path": str(SUPERVISED_ORIGINS),
                "sha256": sha256_file(SUPERVISED_ORIGINS),
            },
        },
        "semantics": {
            "grud_M": (
                "update_flag==1 AND selected value finite; first decision of each frozen 7-day segment has M=0"
            ),
            "grud_Delta": (
                "Delta[0]=0; for t>0 if M[t-1]==1 then Delta[t]=dt else Delta[t]=Delta[t-1]+dt"
            ),
            "grud_X": "TRAIN-standardized raw selected value only where M=1; zero otherwise",
            "grud_X_last0": (
                "most recent M=1 raw value strictly before sequence_start within same frozen window; "
                "TRAIN-mean fallback -> standardized zero"
            ),
            "lstm_base": "5 scaled model_value_24h + 5 missing masks + 4 UTC cyclic time features",
            "information_state": "5 x 9 per-indicator channels + 6 globals = 51",
            "state_long_tail_transform": "log1p + TRAIN z-score; missing after scaling -> 0",
            "label_scaling": "separate TRAIN-only DO scaler per 4/12/24 h horizon",
            "masked_Y_storage": "Y=0 where Y_mask=0; Y_raw=NaN where Y_mask=0",
        },
        "outputs": output_hashes,
        "next_stage": "Stage4C-3 nominal GRU-D / CIS-GRU-D frozen 3-seed training using TRAIN and 2022Q4 VALIDATION only.",
    }
    MANIFEST_JSON.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[8/8] Final report")
    print()
    print("=" * 120)
    print("Stage4C-2B RESULT")
    print("=" * 120)
    print(f"hard_validation_pass = {hard_pass}")
    print("predictive_model_fitting = False")
    print("predictive_performance_computed = False")
    print()
    print("TENSOR SHAPES")
    for split in ["TRAIN", "VALIDATION", "FINAL_EXTERNAL_EVALUATION"]:
        a = split_arrays[split]
        print(
            f"{split:<28} "
            f"X={a['X'].shape} M={a['M'].shape} Delta={a['Delta'].shape} "
            f"X_last0={a['X_last0'].shape} S={a['S'].shape} "
            f"LSTM={a['LSTM_base'].shape} Y={a['Y'].shape}"
        )
    print()
    print("LABEL MASK TOTALS")
    print(split_audit[
        ["split", "Y_mask_4h", "Y_mask_12h", "Y_mask_24h"]
    ].to_string(index=False))
    print()
    print("GRU-D / INFORMATION-STATE SUMMARY")
    print(split_audit[
        ["split", "M_rate", "Delta_median_hours", "Delta_p95_hours", "Delta_max_hours"]
    ].to_string(index=False))
    print()
    print(f"Scaler JSON = {SCALER_JSON}")
    print(f"Feature JSON = {FEATURE_JSON}")
    print(f"Audit dir = {AUDIT_ROOT}")
    print(f"Manifest = {MANIFEST_JSON}")
    print("=" * 120)

    if not hard_pass:
        raise RuntimeError(
            "Stage4C-2B HARD VALIDATION FAILED. Do NOT train models; inspect hard_validation_v1.csv."
        )


if __name__ == "__main__":
    main()
