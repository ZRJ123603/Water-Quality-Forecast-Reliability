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
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

PROTOCOL_JSON = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_external_replication/stage4c_usgs_external_replication_protocol_v1.json'
)

STAGE4B_XLSX = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4b_usgs_raw_probe/stage4b_usgs_raw_probe_v1_4.xlsx'
)

OUT_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit'
MANIFEST_PATH = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_dataset/manifest_v1.json'
)

DECISION_STATES_PARQUET = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_decision_states_v1.parquet'
SUPERVISED_ORIGINS_PARQUET = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_supervised_origins_v1.parquet'

COHORT_AUDIT_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/cohort_audit_v1.csv'
MAPPING_AUDIT_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/mapping_audit_v1.csv'
DECISION_STATE_QC_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/decision_state_qc_v1.csv'
WINDOW_ORIGIN_QC_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/window_origin_qc_v1.csv'
SPLIT_ORIGIN_QC_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/split_origin_qc_v1.csv'
HARD_VALIDATION_CSV = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_dataset_audit/hard_validation_v1.csv'


VARIABLE_ORDER = [
    "water_temperature",
    "specific_conductance",
    "dissolved_oxygen",
    "ph",
    "turbidity",
]

PARAMETER_BY_VARIABLE = {
    "water_temperature": "00010",
    "specific_conductance": "00095",
    "dissolved_oxygen": "00300",
    "ph": "00400",
    "turbidity": "63680",
}

PRIMARY_TARGET = "dissolved_oxygen"
PRIMARY_TARGET_PARAM = "00300"

DECISION_GRID_HOURS = 4
HISTORY_POINTS = 12
HORIZONS_HOURS = [4, 12, 24]
TARGET_MAX_AGE_HOURS = 4.0

WINDOWS = [
    ("2022Q1", "2022-01-08T00:00:00Z", "2022-01-15T00:00:00Z", "TRAIN"),
    ("2022Q2", "2022-04-08T00:00:00Z", "2022-04-15T00:00:00Z", "TRAIN"),
    ("2022Q3", "2022-07-08T00:00:00Z", "2022-07-15T00:00:00Z", "TRAIN"),
    ("2022Q4", "2022-10-08T00:00:00Z", "2022-10-15T00:00:00Z", "VALIDATION"),
    ("2023Q1", "2023-01-08T00:00:00Z", "2023-01-15T00:00:00Z", "FINAL_EXTERNAL_EVALUATION"),
    ("2023Q2", "2023-04-08T00:00:00Z", "2023-04-15T00:00:00Z", "FINAL_EXTERNAL_EVALUATION"),
    ("2023Q3", "2023-07-08T00:00:00Z", "2023-07-15T00:00:00Z", "FINAL_EXTERNAL_EVALUATION"),
    ("2023Q4", "2023-10-08T00:00:00Z", "2023-10-15T00:00:00Z", "FINAL_EXTERNAL_EVALUATION"),
]

EXPECTED_GRID_POINTS_PER_WINDOW = 42

TZ_OFFSET_MAP = {
    "UTC": "+0000",
    "GMT": "+0000",
    "EST": "-0500",
    "EDT": "-0400",
    "CST": "-0600",
    "CDT": "-0500",
    "MST": "-0700",
    "MDT": "-0600",
    "PST": "-0800",
    "PDT": "-0700",
    "AKST": "-0900",
    "AKDT": "-0800",
    "HST": "-1000",
    "HDT": "-0900",
    "AST": "-0400",
    "ADT": "-0300",
    "SST": "-1100",
    "CHST": "+1000",
    "ChST": "+1000",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite Stage4C-1 processed/audit outputs. Raw Stage4B assets are never modified.",
    )
    return ap.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n", "", "nan", "none"}:
        return False
    raise ValueError(f"Cannot parse boolean: {v!r}")


def norm_parameter(v) -> str:
    s = str(v).strip()
    if s.lower() in {"nan", "none", ""}:
        return ""
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    if s.isdigit():
        return s.zfill(5)
    return s


def norm_id(v) -> str:
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def ensure_output_policy(overwrite: bool):
    outputs = [
        DECISION_STATES_PARQUET,
        SUPERVISED_ORIGINS_PARQUET,
        COHORT_AUDIT_CSV,
        MAPPING_AUDIT_CSV,
        DECISION_STATE_QC_CSV,
        WINDOW_ORIGIN_QC_CSV,
        SPLIT_ORIGIN_QC_CSV,
        HARD_VALIDATION_CSV,
        MANIFEST_PATH,
    ]
    existing = [p for p in outputs if p.exists()]
    if existing and not overwrite:
        raise RuntimeError(
            "Stage4C-1 outputs already exist. Refusing to overwrite.\n"
            "Re-run with --overwrite only if you intentionally want to regenerate the same frozen dataset.\n"
            + "\n".join(str(p) for p in existing)
        )
    for p in outputs:
        p.parent.mkdir(parents=True, exist_ok=True)


def read_protocol():
    if not PROTOCOL_JSON.exists():
        raise FileNotFoundError(f"Frozen Stage4C protocol not found: {PROTOCOL_JSON}")
    protocol = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_STAGE4C_MODEL_FITTING":
        raise RuntimeError(f"Unexpected Stage4C protocol status: {protocol.get('status')!r}")
    return protocol


def validate_protocol_against_stage4b(protocol):
    if not STAGE4B_XLSX.exists():
        raise FileNotFoundError(f"Stage4B v1.4 workbook not found: {STAGE4B_XLSX}")

    observed_hash = sha256_file(STAGE4B_XLSX)
    expected_hash = str(protocol.get("stage4b_source_sha256", "")).strip()
    if expected_hash and observed_hash.lower() != expected_hash.lower():
        raise RuntimeError(
            "Stage4B workbook SHA256 no longer matches the frozen Stage4C protocol.\n"
            f"Expected: {expected_hash}\nObserved: {observed_hash}"
        )

    protocol_sites = list(protocol["formal_cohort"]["site_ids"])
    if len(protocol_sites) != 12 or len(set(protocol_sites)) != 12:
        raise RuntimeError("Frozen Stage4C protocol must contain exactly 12 unique sites.")

    site_qc = pd.read_excel(STAGE4B_XLSX, sheet_name="SITE_QC")
    passed = (
        site_qc.loc[site_qc["site_pass"].map(norm_bool), "monitoring_location_id"]
        .astype(str)
        .tolist()
    )
    if set(passed) != set(protocol_sites):
        raise RuntimeError(
            "Stage4B PASS cohort differs from frozen Stage4C protocol.\n"
            f"Stage4B PASS: {passed}\nProtocol: {protocol_sites}"
        )

    return protocol_sites, observed_hash


def parse_rdb_table(path: Path, site_id: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw RDB not found for {site_id}: {path}")

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            comment="#",
            dtype=str,
            low_memory=False,
        )
    except pd.errors.EmptyDataError:
        raise RuntimeError(f"Empty RDB table: {path}")

    required = {"agency_cd", "site_no", "datetime", "tz_cd"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"RDB {path} missing columns: {sorted(missing)}")

    format_row = (
        df["agency_cd"].astype(str).str.match(r"^\d+[A-Za-z]$", na=False)
        & df["site_no"].astype(str).str.match(r"^\d+[A-Za-z]$", na=False)
    )
    df = df.loc[~format_row].copy()

    tz = df["tz_cd"].fillna("").astype(str).str.strip()
    unknown = sorted(set(x for x in tz.unique() if x and x not in TZ_OFFSET_MAP))
    if unknown:
        raise RuntimeError(f"Unsupported timezone codes in {path}: {unknown}")

    offsets = tz.map(TZ_OFFSET_MAP)
    combined = df["datetime"].astype(str).str.strip() + " " + offsets.astype(str)
    dt = pd.to_datetime(combined, errors="coerce", utc=True)
    if dt.isna().any():
        raise RuntimeError(
            f"Failed to parse {int(dt.isna().sum())} timestamps in {path}"
        )
    df["_time_utc"] = dt
    return df


def get_stage4b_tables():
    mapping = pd.read_excel(STAGE4B_XLSX, sheet_name="TS_MAPPING", dtype=str)
    acquisition = pd.read_excel(STAGE4B_XLSX, sheet_name="ACQUISITION_AUDIT", dtype=str)

    mapping["parameter_code"] = mapping["parameter_code"].map(norm_parameter)
    mapping["rdb_ts_id"] = mapping["rdb_ts_id"].map(norm_id)
    mapping["mapping_resolved_bool"] = mapping["mapping_resolved"].map(norm_bool)
    return mapping, acquisition


def validate_site_mappings(mapping: pd.DataFrame, formal_sites: list[str]):
    m = mapping.loc[mapping["monitoring_location_id"].isin(formal_sites)].copy()

    expected_rows = len(formal_sites) * len(VARIABLE_ORDER)
    if len(m) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} mapping rows for frozen cohort; found {len(m)}."
        )
    if not m["mapping_resolved_bool"].all():
        bad = m.loc[~m["mapping_resolved_bool"]]
        raise RuntimeError("Unresolved Stage4B mapping remains:\n" + bad.to_string(index=False))

    for site in formal_sites:
        g = m.loc[m["monitoring_location_id"] == site]
        if set(g["variable_group"]) != set(VARIABLE_ORDER):
            raise RuntimeError(f"{site} does not have exactly the five frozen shared variables.")
        for _, row in g.iterrows():
            expected_param = PARAMETER_BY_VARIABLE[str(row["variable_group"])]
            if str(row["parameter_code"]) != expected_param:
                raise RuntimeError(
                    f"Parameter mismatch for {site}/{row['variable_group']}: "
                    f"{row['parameter_code']} != {expected_param}"
                )
            if not str(row["rdb_ts_id"]).strip():
                raise RuntimeError(f"Missing RDB TS_ID for {site}/{row['variable_group']}")

    return m


def build_acquisition_map(acquisition: pd.DataFrame, formal_sites: list[str]):
    a = acquisition.loc[acquisition["monitoring_location_id"].isin(formal_sites)].copy()
    if len(a) != len(formal_sites):
        raise RuntimeError(
            f"Expected one acquisition row per formal site ({len(formal_sites)}); found {len(a)}."
        )

    out = {}
    for _, row in a.iterrows():
        site = str(row["monitoring_location_id"])
        mode = str(row["acquisition_mode"])
        raw_path = str(row["raw_path"])
        if mode == "FULL_2022_2023_RDB":
            paths = [Path(raw_path)]
        elif mode == "WINDOW_BUNDLE_FALLBACK_AFTER_TECHNICAL_FAILURE":
            paths = [Path(x) for x in raw_path.split(";") if x.strip()]
            if len(paths) != 8:
                raise RuntimeError(f"{site} fallback acquisition must contain 8 RDB paths.")
        else:
            raise RuntimeError(f"Unsupported frozen acquisition mode for {site}: {mode}")

        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Frozen raw asset missing: {p}")

        out[site] = {
            "mode": mode,
            "paths": paths,
            "raw_sha256": ";".join(f"{p.name}:{sha256_file(p)}" for p in paths),
        }
    return out


def extract_selected_observations(
    rdb_df: pd.DataFrame,
    *,
    site_id: str,
    variable_group: str,
    parameter_code: str,
    rdb_ts_id: str,
):
    value_col = f"{rdb_ts_id}_{parameter_code}"
    if value_col not in rdb_df.columns:
        raise RuntimeError(
            f"Selected RDB column missing for {site_id}/{variable_group}: {value_col}"
        )

    x = pd.DataFrame(
        {
            "obs_time": rdb_df["_time_utc"],
            "value": pd.to_numeric(rdb_df[value_col], errors="coerce"),
        }
    )
    x = x.loc[x["obs_time"].notna() & x["value"].notna()].copy()
    x.sort_values("obs_time", kind="mergesort", inplace=True)

    if x.empty:
        return x, 0

    n_before = len(x)
    x = x.groupby("obs_time", as_index=False, sort=True)["value"].median()
    duplicate_rows_collapsed = int(n_before - len(x))
    return x, duplicate_rows_collapsed


def make_grid(start_iso: str, end_iso: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(start_iso)
    end = pd.Timestamp(end_iso)
    grid = pd.date_range(
        start=start,
        end=end,
        freq=f"{DECISION_GRID_HOURS}h",
        inclusive="left",
    )
    if len(grid) != EXPECTED_GRID_POINTS_PER_WINDOW:
        raise RuntimeError(
            f"Frozen 7-day window should contain {EXPECTED_GRID_POINTS_PER_WINDOW} 4-h grid points; "
            f"found {len(grid)} for {start_iso} -> {end_iso}"
        )
    return grid


def build_variable_decision_states(
    obs: pd.DataFrame,
    *,
    site_id: str,
    window_name: str,
    split: str,
    variable_group: str,
    parameter_code: str,
    rdb_ts_id: str,
    grid: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    duplicate_rows_collapsed: int,
):
    obs_w = obs.loc[(obs["obs_time"] >= start) & (obs["obs_time"] < end)].copy()
    obs_w.sort_values("obs_time", inplace=True)

    left = pd.DataFrame({"decision_time": grid})
    if obs_w.empty:
        state = left.copy()
        state["source_time"] = pd.NaT
        state["value"] = np.nan
    else:
        right = obs_w.rename(columns={"obs_time": "source_time"})[["source_time", "value"]]
        state = pd.merge_asof(
            left.sort_values("decision_time"),
            right.sort_values("source_time"),
            left_on="decision_time",
            right_on="source_time",
            direction="backward",
            allow_exact_matches=True,
        )

    age = (
        (state["decision_time"] - state["source_time"]).dt.total_seconds() / 3600.0
    )
    state["age_hours"] = age.astype(float)
    state["has_prior_observation"] = state["source_time"].notna()
    state["recent_observation_mask"] = (
        state["has_prior_observation"]
        & state["age_hours"].ge(0.0)
        & state["age_hours"].le(float(DECISION_GRID_HOURS))
    ).astype(np.int8)

    if (
        state.loc[state["has_prior_observation"], "source_time"]
        > state.loc[state["has_prior_observation"], "decision_time"]
    ).any():
        raise RuntimeError(f"Future observation leaked into decision state: {site_id}/{window_name}/{variable_group}")

    state.insert(0, "monitoring_location_id", site_id)
    state.insert(1, "window", window_name)
    state.insert(2, "split", split)
    state.insert(3, "variable_group", variable_group)
    state.insert(4, "parameter_code", parameter_code)
    state.insert(5, "rdb_ts_id", rdb_ts_id)
    state["raw_numeric_observations_in_window"] = int(len(obs_w))
    state["duplicate_rows_collapsed_source_asset"] = int(duplicate_rows_collapsed)
    return state


def expected_candidate_count(horizon_hours: int) -> int:
    step = int(horizon_hours // DECISION_GRID_HOURS)
    first_origin_idx = HISTORY_POINTS - 1
    last_origin_idx = EXPECTED_GRID_POINTS_PER_WINDOW - 1 - step
    return max(0, last_origin_idx - first_origin_idx + 1)


def build_origins_for_site_window(states_window: pd.DataFrame, site_id: str, window_name: str, split: str):
    grid = (
        states_window["decision_time"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if len(grid) != EXPECTED_GRID_POINTS_PER_WINDOW:
        raise RuntimeError(f"Unexpected grid length for {site_id}/{window_name}: {len(grid)}")

    target = (
        states_window.loc[states_window["variable_group"] == PRIMARY_TARGET]
        .set_index("decision_time")
        .sort_index()
    )

    rows = []
    for horizon in HORIZONS_HOURS:
        hstep = int(horizon // DECISION_GRID_HOURS)
        first_origin_idx = HISTORY_POINTS - 1
        last_origin_idx = len(grid) - 1 - hstep

        for origin_idx in range(first_origin_idx, last_origin_idx + 1):
            origin_time = grid.iloc[origin_idx]
            target_time = grid.iloc[origin_idx + hstep]
            sequence_start_time = grid.iloc[origin_idx - HISTORY_POINTS + 1]

            tr = target.loc[target_time]
            if isinstance(tr, pd.DataFrame):
                raise RuntimeError(f"Duplicate target state rows at {site_id}/{window_name}/{target_time}")

            target_value = tr["value"]
            target_age = tr["age_hours"]
            target_valid = bool(
                pd.notna(target_value)
                and pd.notna(target_age)
                and float(target_age) >= 0.0
                and float(target_age) <= TARGET_MAX_AGE_HOURS
            )

            hist = states_window.loc[
                (states_window["decision_time"] >= sequence_start_time)
                & (states_window["decision_time"] <= origin_time)
            ]
            if len(hist) != HISTORY_POINTS * len(VARIABLE_ORDER):
                raise RuntimeError(
                    f"Incomplete fixed history tensor for {site_id}/{window_name}/{origin_time}: "
                    f"{len(hist)} rows"
                )

            ages = pd.to_numeric(hist["age_hours"], errors="coerce")
            rows.append(
                {
                    "sample_id": (
                        f"{site_id}__{window_name}__"
                        f"{origin_time.strftime('%Y%m%dT%H%M%SZ')}__h{horizon:02d}"
                    ),
                    "monitoring_location_id": site_id,
                    "window": window_name,
                    "split": split,
                    "origin_time": origin_time,
                    "sequence_start_time": sequence_start_time,
                    "history_points": HISTORY_POINTS,
                    "horizon_hours": horizon,
                    "target_time": target_time,
                    "target_variable": PRIMARY_TARGET,
                    "target_parameter_code": PRIMARY_TARGET_PARAM,
                    "target_value": float(target_value) if pd.notna(target_value) else np.nan,
                    "target_age_hours": float(target_age) if pd.notna(target_age) else np.nan,
                    "target_valid": target_valid,
                    "input_cells": int(len(hist)),
                    "input_cells_with_prior_observation": int(hist["has_prior_observation"].sum()),
                    "input_recent_mask_ones": int(hist["recent_observation_mask"].sum()),
                    "input_missing_without_prior_count": int(hist["value"].isna().sum()),
                    "input_max_finite_age_hours": float(ages.max()) if ages.notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def load_site_window_raw(
    *,
    site_id: str,
    window_name: str,
    acquisition_info: dict,
    cache: dict,
):
    mode = acquisition_info["mode"]
    paths = acquisition_info["paths"]

    if mode == "FULL_2022_2023_RDB":
        p = paths[0]
        key = str(p)
        if key not in cache:
            cache[key] = parse_rdb_table(p, site_id)
        return cache[key]

    matches = [p for p in paths if p.stem == window_name]
    if len(matches) != 1:
        raise RuntimeError(
            f"Fallback bundle for {site_id} does not contain exactly one {window_name}.rdb file."
        )
    p = matches[0]
    key = str(p)
    if key not in cache:
        cache[key] = parse_rdb_table(p, site_id)
    return cache[key]


def build_dataset(formal_sites, mapping, acquisition_map):
    mapping_lookup = {
        (str(r["monitoring_location_id"]), str(r["variable_group"])): r
        for _, r in mapping.iterrows()
    }

    rdb_cache = {}
    decision_parts = []
    origin_parts = []
    decision_qc_rows = []

    total_work = len(formal_sites) * len(WINDOWS)
    work_i = 0

    for site_id in formal_sites:
        acq = acquisition_map[site_id]

        for window_name, start_iso, end_iso, split in WINDOWS:
            work_i += 1
            print(f"  [{work_i:02d}/{total_work}] {site_id} {window_name} ({split})")

            start = pd.Timestamp(start_iso)
            end = pd.Timestamp(end_iso)
            grid = make_grid(start_iso, end_iso)

            rdb_df = load_site_window_raw(
                site_id=site_id,
                window_name=window_name,
                acquisition_info=acq,
                cache=rdb_cache,
            )

            state_parts = []
            for variable in VARIABLE_ORDER:
                mr = mapping_lookup[(site_id, variable)]
                param = norm_parameter(mr["parameter_code"])
                tsid = norm_id(mr["rdb_ts_id"])

                obs, dup_collapsed = extract_selected_observations(
                    rdb_df,
                    site_id=site_id,
                    variable_group=variable,
                    parameter_code=param,
                    rdb_ts_id=tsid,
                )

                state = build_variable_decision_states(
                    obs,
                    site_id=site_id,
                    window_name=window_name,
                    split=split,
                    variable_group=variable,
                    parameter_code=param,
                    rdb_ts_id=tsid,
                    grid=grid,
                    start=start,
                    end=end,
                    duplicate_rows_collapsed=dup_collapsed,
                )
                state_parts.append(state)

                finite_age = pd.to_numeric(state["age_hours"], errors="coerce")
                decision_qc_rows.append(
                    {
                        "monitoring_location_id": site_id,
                        "window": window_name,
                        "split": split,
                        "variable_group": variable,
                        "parameter_code": param,
                        "rdb_ts_id": tsid,
                        "acquisition_mode": acq["mode"],
                        "grid_points": len(state),
                        "raw_numeric_observations_in_window": int(
                            state["raw_numeric_observations_in_window"].iloc[0]
                        ),
                        "decision_values_available": int(state["value"].notna().sum()),
                        "decision_values_unavailable_no_prior": int(state["value"].isna().sum()),
                        "recent_mask_ones": int(state["recent_observation_mask"].sum()),
                        "recent_mask_rate": float(state["recent_observation_mask"].mean()),
                        "median_age_hours": float(finite_age.median()) if finite_age.notna().any() else np.nan,
                        "p95_age_hours": float(finite_age.quantile(0.95)) if finite_age.notna().any() else np.nan,
                        "max_age_hours": float(finite_age.max()) if finite_age.notna().any() else np.nan,
                        "duplicate_rows_collapsed_source_asset": int(dup_collapsed),
                    }
                )

            states_window = pd.concat(state_parts, ignore_index=True)
            decision_parts.append(states_window)
            origin_parts.append(
                build_origins_for_site_window(
                    states_window,
                    site_id=site_id,
                    window_name=window_name,
                    split=split,
                )
            )

    decision_states = pd.concat(decision_parts, ignore_index=True)
    origins = pd.concat(origin_parts, ignore_index=True)
    decision_qc = pd.DataFrame(decision_qc_rows)
    return decision_states, origins, decision_qc


def build_window_origin_qc(origins):
    rows = []
    for (site, window, split, horizon), g in origins.groupby(
        ["monitoring_location_id", "window", "split", "horizon_hours"],
        sort=False,
    ):
        eligible = g["target_valid"].astype(bool)
        rows.append(
            {
                "monitoring_location_id": site,
                "window": window,
                "split": split,
                "horizon_hours": int(horizon),
                "candidate_origins": int(len(g)),
                "expected_candidate_origins": int(expected_candidate_count(int(horizon))),
                "eligible_target_origins": int(eligible.sum()),
                "eligible_target_fraction": float(eligible.mean()) if len(g) else np.nan,
                "median_target_age_hours_eligible": float(
                    g.loc[eligible, "target_age_hours"].median()
                ) if eligible.any() else np.nan,
                "max_target_age_hours_eligible": float(
                    g.loc[eligible, "target_age_hours"].max()
                ) if eligible.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_split_origin_qc(origins):
    rows = []
    for (site, split, horizon), g in origins.groupby(
        ["monitoring_location_id", "split", "horizon_hours"],
        sort=False,
    ):
        eligible = g["target_valid"].astype(bool)
        rows.append(
            {
                "monitoring_location_id": site,
                "split": split,
                "horizon_hours": int(horizon),
                "candidate_origins": int(len(g)),
                "eligible_target_origins": int(eligible.sum()),
                "eligible_target_fraction": float(eligible.mean()) if len(g) else np.nan,
            }
        )

    df = pd.DataFrame(rows)

    totals = (
        origins.groupby(["split", "horizon_hours"], as_index=False)
        .agg(
            candidate_origins=("sample_id", "size"),
            eligible_target_origins=("target_valid", "sum"),
        )
    )
    totals["eligible_target_fraction"] = (
        totals["eligible_target_origins"] / totals["candidate_origins"]
    )
    totals.insert(0, "monitoring_location_id", "__ALL_12_SITES__")

    return pd.concat([df, totals], ignore_index=True)


def hard_validation(
    *,
    formal_sites,
    mapping,
    acquisition_map,
    decision_states,
    origins,
    decision_qc,
    split_origin_qc,
):
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": str(detail)})

    add(
        "formal_cohort_exactly_12",
        len(formal_sites) == 12 and len(set(formal_sites)) == 12,
        len(formal_sites),
    )
    add(
        "all_5_series_mappings_resolved",
        len(mapping) == 60 and mapping["mapping_resolved_bool"].all(),
        f"rows={len(mapping)}",
    )

    modes = pd.Series([acquisition_map[s]["mode"] for s in formal_sites]).value_counts().to_dict()
    add(
        "frozen_acquisition_modes_supported",
        set(modes).issubset(
            {"FULL_2022_2023_RDB", "WINDOW_BUNDLE_FALLBACK_AFTER_TECHNICAL_FAILURE"}
        ),
        modes,
    )

    expected_state_rows = 12 * 8 * 5 * EXPECTED_GRID_POINTS_PER_WINDOW
    add(
        "decision_state_row_count",
        len(decision_states) == expected_state_rows,
        f"observed={len(decision_states)}, expected={expected_state_rows}",
    )

    add(
        "all_site_window_variable_grids_42",
        bool((decision_qc["grid_points"] == EXPECTED_GRID_POINTS_PER_WINDOW).all()),
        decision_qc["grid_points"].value_counts().to_dict(),
    )

    prior = decision_states["has_prior_observation"].astype(bool)
    future_leak = (
        decision_states.loc[prior, "source_time"]
        > decision_states.loc[prior, "decision_time"]
    ).any()
    add(
        "no_future_observation_in_inputs",
        not bool(future_leak),
        f"future_leak={bool(future_leak)}",
    )

    expected_candidates = {
        h: 12 * 8 * expected_candidate_count(h) for h in HORIZONS_HOURS
    }
    observed_candidates = (
        origins.groupby("horizon_hours").size().astype(int).to_dict()
    )
    add(
        "candidate_origin_counts_exact",
        all(observed_candidates.get(h, -1) == expected_candidates[h] for h in HORIZONS_HOURS),
        f"observed={observed_candidates}; expected={expected_candidates}",
    )

    eligible = origins["target_valid"].astype(bool)
    bad_eligible_age = (
        origins.loc[eligible, "target_age_hours"].isna()
        | (origins.loc[eligible, "target_age_hours"] < 0)
        | (origins.loc[eligible, "target_age_hours"] > TARGET_MAX_AGE_HOURS)
    ).any()
    add(
        "eligible_targets_are_contemporaneous",
        not bool(bad_eligible_age),
        f"target_max_age_hours={TARGET_MAX_AGE_HOURS}",
    )

    formal_split_rows = split_origin_qc.loc[
        split_origin_qc["monitoring_location_id"] != "__ALL_12_SITES__"
    ]
    zero_cells = formal_split_rows.loc[
        formal_split_rows["eligible_target_origins"] <= 0
    ]
    add(
        "every_site_split_horizon_has_eligible_targets",
        zero_cells.empty,
        "PASS" if zero_cells.empty else zero_cells.to_dict(orient="records"),
    )

    add(
        "no_predictive_model_outputs_created",
        True,
        "Stage4C-1 creates decision states/origin labels/audits only.",
    )

    hv = pd.DataFrame(checks)
    return hv, bool(hv["pass"].all())


def save_parquet(df: pd.DataFrame, path: Path):
    try:
        df.to_parquet(path, index=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to write Parquet {path}. Ensure pyarrow is installed. Original error: {exc}"
        ) from exc


def main():
    args = parse_args()
    ensure_output_policy(args.overwrite)

    print("=" * 116)
    print("EMS-V2 Stage4C-1: USGS 4-h decision-state dataset construction")
    print("=" * 116)
    print("No network requests. No predictive model fitting. No performance-based site/time selection.")

    print("[1/5] Loading frozen Stage4C protocol and validating Stage4B source...")
    protocol = read_protocol()
    formal_sites, stage4b_hash = validate_protocol_against_stage4b(protocol)

    print("[2/5] Loading frozen Stage4B mappings and acquisition provenance...")
    mapping_all, acquisition = get_stage4b_tables()
    mapping = validate_site_mappings(mapping_all, formal_sites)
    acquisition_map = build_acquisition_map(acquisition, formal_sites)

    cohort_rows = []
    for rank, site in enumerate(formal_sites, start=1):
        ai = acquisition_map[site]
        cohort_rows.append(
            {
                "formal_cohort_order": rank,
                "monitoring_location_id": site,
                "acquisition_mode": ai["mode"],
                "raw_asset_count": len(ai["paths"]),
                "raw_paths": ";".join(str(p) for p in ai["paths"]),
                "raw_sha256": ai["raw_sha256"],
            }
        )
    cohort_audit = pd.DataFrame(cohort_rows)

    print("[3/5] Constructing 4-h decision states from raw asynchronous observations...")
    decision_states, origins, decision_qc = build_dataset(
        formal_sites, mapping, acquisition_map
    )

    print("[4/5] Building supervised-origin and information-state audits...")
    window_origin_qc = build_window_origin_qc(origins)
    split_origin_qc = build_split_origin_qc(origins)

    hv, hard_pass = hard_validation(
        formal_sites=formal_sites,
        mapping=mapping,
        acquisition_map=acquisition_map,
        decision_states=decision_states,
        origins=origins,
        decision_qc=decision_qc,
        split_origin_qc=split_origin_qc,
    )

    print("[5/5] Writing frozen Stage4C-1 dataset assets and manifest...")
    save_parquet(decision_states, DECISION_STATES_PARQUET)
    save_parquet(origins, SUPERVISED_ORIGINS_PARQUET)

    cohort_audit.to_csv(COHORT_AUDIT_CSV, index=False)
    mapping[
        [
            "monitoring_location_id",
            "variable_group",
            "parameter_code",
            "stage4a_series_id",
            "rdb_ts_id",
            "mapping_method",
            "mapping_resolved",
        ]
    ].to_csv(MAPPING_AUDIT_CSV, index=False)
    decision_qc.to_csv(DECISION_STATE_QC_CSV, index=False)
    window_origin_qc.to_csv(WINDOW_ORIGIN_QC_CSV, index=False)
    split_origin_qc.to_csv(SPLIT_ORIGIN_QC_CSV, index=False)
    hv.to_csv(HARD_VALIDATION_CSV, index=False)

    manifest = {
        "stage": "EMS-V2 Stage4C-1",
        "version": "v1",
        "hard_validation_pass": hard_pass,
        "scientific_role": "USGS external-replication decision-state dataset construction before model fitting",
        "network_requests": 0,
        "formal_sites": formal_sites,
        "shared_variables": VARIABLE_ORDER,
        "primary_target": PRIMARY_TARGET,
        "decision_grid_hours": DECISION_GRID_HOURS,
        "history_points": HISTORY_POINTS,
        "history_span_hours": (HISTORY_POINTS - 1) * DECISION_GRID_HOURS,
        "horizons_hours": HORIZONS_HOURS,
        "target_eligibility_rule": (
            f"latest DO observation at target decision time must have age <= {TARGET_MAX_AGE_HOURS:g} h"
        ),
        "duplicate_timestamp_rule": "median of finite values at identical timestamps",
        "input_state_rule": (
            "latest finite selected-series observation at or before each 4-h decision time, "
            "restricted to the exact frozen 7-day window; source timestamp and age retained"
        ),
        "recent_observation_mask_rule": (
            f"1 iff a finite prior observation exists with age <= {DECISION_GRID_HOURS} h; else 0"
        ),
        "stage4c_protocol_path": str(PROTOCOL_JSON),
        "stage4c_protocol_sha256": sha256_file(PROTOCOL_JSON),
        "stage4b_workbook_path": str(STAGE4B_XLSX),
        "stage4b_workbook_sha256": stage4b_hash,
        "outputs": {},
    }

    for p in [
        DECISION_STATES_PARQUET,
        SUPERVISED_ORIGINS_PARQUET,
        COHORT_AUDIT_CSV,
        MAPPING_AUDIT_CSV,
        DECISION_STATE_QC_CSV,
        WINDOW_ORIGIN_QC_CSV,
        SPLIT_ORIGIN_QC_CSV,
        HARD_VALIDATION_CSV,
    ]:
        manifest["outputs"][str(p)] = {
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    totals = split_origin_qc.loc[
        split_origin_qc["monitoring_location_id"] == "__ALL_12_SITES__"
    ].copy()

    print("")
    print("=" * 116)
    print("Stage4C-1 RESULT")
    print("=" * 116)
    print(f"hard_validation_pass = {hard_pass}")
    print(f"formal_sites = {len(formal_sites)}")
    print(f"decision_state_rows = {len(decision_states):,}")
    print(f"candidate_origin_rows = {len(origins):,}")
    print("")
    print("ELIGIBLE TARGET ORIGINS")
    print(
        totals[
            [
                "split",
                "horizon_hours",
                "candidate_origins",
                "eligible_target_origins",
                "eligible_target_fraction",
            ]
        ].to_string(index=False)
    )
    print("")
    print(f"Decision states    = {DECISION_STATES_PARQUET}")
    print(f"Supervised origins = {SUPERVISED_ORIGINS_PARQUET}")
    print(f"Audit directory    = {AUDIT_ROOT}")
    print(f"Manifest           = {MANIFEST_PATH}")
    print("=" * 116)

    if not hard_pass:
        raise RuntimeError(
            "Stage4C-1 HARD VALIDATION FAILED. Inspect hard_validation_v1.csv before model fitting."
        )


if __name__ == "__main__":
    main()
