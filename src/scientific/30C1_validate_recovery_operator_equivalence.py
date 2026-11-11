# -*- coding: utf-8 -*-
"""
Program30C1 — Numerical semantics gate for recovery-window operators

Scientific role
---------------
PRE_INFERENCE_RECOVERY_OPERATOR_EQUIVALENCE_GATE

This program implements and validates bounded-outage / recovery operators only.
It does NOT load or run CIS-GRU-D / GRU-D prediction models and does NOT compute
scientific recovery-performance results.

Frozen Program30B intervention
------------------------------
Preceding outage = 24 h.
Recovery r in [0, 4, 8, 12, 24, 48] h.

For each affected channel and each sample:
    suppress valid updates in
        (input_end - r - 24h, input_end - r]
    then allow valid updates again during the final r hours before input_end.

Hard semantic gates
-------------------
1. r=0 must exactly reproduce Program29C2's 24-h partial trailing-outage
   operator for all 12 frozen Program29 scenarios.
2. Empty affected set must equal the unperturbed baseline.
3. Unaffected local CIS states and unaffected GRU-D X/M/Delta/X_last0 remain
   unchanged.
4. During the final recovery interval, affected-channel update/M indicators
   must match the unperturbed baseline (updates are allowed again).
5. All checks use a small deterministic guard-cohort subset only.

No model predictions. No performance metrics. No protocol changes.
"""

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import copy
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


PROGRAM = "30C1_validate_recovery_operator_equivalence.py"
VERSION = "program30C1_v1.0_2026-08-15"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'

EXPECTED_P29_HASH = (
    "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897"
)
EXPECTED_P30B_HASH = (
    "ed36886b776eb883b3f394dd11ab07c07516d0ea47e388cde44ddd6b99050265"
)

P25_SOURCE = (
    _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
)
P29C2_SOURCE = (
    _ems_code_root() / 'data/python/29C2_validate_partial_operator_equivalence.py'
)
P29_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program29B/program29B_frozen_partial_channel_outage_protocol.json'
)
P30B_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program30B/program30B_frozen_recovery_protocol.json'
)

TEST_STATION_COUNT = 3
ATOL = 1e-7
RTOL = 0.0

PRECEDING_OUTAGE_HOURS = 24
RECOVERY_HOURS = [0, 4, 8, 12, 24, 48]

SCENARIOS = [
    "S01", "S02", "S03", "S04", "S05",
    "S06", "S07", "S08", "S09",
    "G01", "G02", "G03",
]


def unique_dir(base: Path) -> Path:
    if not base.exists():
        base.mkdir(parents=True, exist_ok=False)
        return base
    i = 2
    while True:
        p = base.parent / f"{base.name}_v{i}"
        if not p.exists():
            p.mkdir(parents=True, exist_ok=False)
            return p
        i += 1


def qpath(p: Path) -> str:
    return str(p).replace("\\", "/").replace("'", "''")


def list_sql(paths: list[Path]) -> str:
    return "[" + ", ".join("'" + qpath(p) + "'" for p in paths) + "]"


def canonical_protocol_hash(
    protocol: dict[str, Any],
) -> str:
    payload = copy.deepcopy(protocol)
    recorded = payload.pop("protocol_sha256", None)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    if recorded != actual:
        raise RuntimeError(
            "Recorded protocol hash mismatch: "
            f"recorded={recorded}, recomputed={actual}"
        )
    return actual


def import_module_from_path(
    path: Path,
    module_name: str,
):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import module: {path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_close(
    name: str,
    a: np.ndarray,
    b: np.ndarray,
) -> dict[str, Any]:
    if a.shape != b.shape:
        return {
            "check": name,
            "pass": False,
            "shape_a": str(a.shape),
            "shape_b": str(b.shape),
            "max_abs_diff": np.nan,
            "detail": "SHAPE_MISMATCH",
        }

    diff = np.abs(
        np.asarray(a, dtype=np.float64)
        - np.asarray(b, dtype=np.float64)
    )
    maxdiff = (
        float(diff.max())
        if diff.size
        else 0.0
    )
    ok = bool(
        np.allclose(
            a,
            b,
            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
        )
    )
    return {
        "check": name,
        "pass": ok,
        "shape_a": str(a.shape),
        "shape_b": str(b.shape),
        "max_abs_diff": maxdiff,
        "detail":
            "PASS"
            if ok
            else "NUMERICAL_MISMATCH",
    }


def causal_recovery_window_subset(
    *,
    p17e,
    x_ext: np.ndarray,
    outage_steps: int,
    recovery_steps: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
    affected_indicators: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    allowed = list(p17e.INDICATORS)

    if len(set(affected_indicators)) != len(affected_indicators):
        raise ValueError("affected_indicators contains duplicates")

    unknown = [x for x in affected_indicators if x not in allowed]
    if unknown:
        raise ValueError(f"Unknown affected indicators: {unknown}")

    if x_ext.ndim != 3:
        raise ValueError("x_ext must be [N,T,F]")
    if outage_steps < 0:
        raise ValueError("outage_steps must be >=0")
    if recovery_steps < 0:
        raise ValueError("recovery_steps must be >=0")
    if outage_steps + recovery_steps > p17e.MAX_OUTAGE_STEPS:
        raise ValueError(
            "outage_steps + recovery_steps exceeds the audited 72h guard cap"
        )
    if x_ext.shape[1] < p17e.HISTORY_STEPS:
        raise ValueError("extended history shorter than model history")

    x_orig = np.asarray(x_ext, dtype=np.float32)
    T = x_orig.shape[1]

    if outage_steps == 0 or len(affected_indicators) == 0:
        return (
            x_orig[:, -p17e.HISTORY_STEPS:, :].copy(),
            {
                "outage_steps": int(outage_steps),
                "recovery_steps": int(recovery_steps),
                "outage_hours": int(outage_steps * p17e.STEP_HOURS),
                "recovery_hours": int(recovery_steps * p17e.STEP_HOURS),
                "affected_indicators": list(affected_indicators),
                "block_start_index": T,
                "block_end_exclusive_index": T,
                "candidate_update_release_events_in_block": 0,
                "suppressed_update_release_events": 0,
                "samples_with_any_suppressed_release": 0,
                "changed_indicator_time_states": 0,
                "post_block_changed_indicator_time_states": 0,
                "changed_samples": 0,
            },
        )

    start = T - int(recovery_steps) - int(outage_steps)
    end_exclusive = T - int(recovery_steps)

    if start < 1:
        raise ValueError(
            "extended history guard insufficient: no visible state before blackout start"
        )
    if end_exclusive <= start or end_exclusive > T:
        raise ValueError("invalid recovery-window indices")

    x = x_orig.copy()
    fill = float(scaler.get("scaled_missing_fill_value", 0.0))

    total_candidates = 0
    total_suppressed = 0
    changed_indicator_time_states = 0
    post_block_changed_states = 0
    sample_suppressed_any = np.zeros(x.shape[0], dtype=bool)
    sample_changed_any = np.zeros(x.shape[0], dtype=bool)

    for ind in affected_indicators:
        idx = ind_idx[ind]
        update_orig = x_orig[:, :, idx["update"]] >= 0.5

        suppress = np.zeros(update_orig.shape, dtype=bool)
        suppress[:, start:end_exclusive] = update_orig[:, start:end_exclusive]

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
            prev_valid = p17e._source_valid_from_model_state(prev, idx)

            prev_age = p17e.p17_inverse(
                prev[:, idx["age"]], age_name, scaler
            )
            prev_delay = p17e.p17_inverse(
                prev[:, idx["delay"]], delay_name, scaler
            )
            prev_tsv = p17e.p17_inverse(
                prev[:, idx["time_since"]], tsv_name, scaler
            )
            prev_run = p17e.p17_inverse(
                prev[:, idx["missing_run"]], run_name, scaler
            )

            age_raw = prev_age + p17e.STEP_HOURS
            delay_raw = prev_delay.copy()
            tsv_raw = prev_tsv + p17e.STEP_HOURS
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
            x[sel, j, idx["age"]] = p17e.p17_scale(
                age_raw[sel], age_name, scaler
            )
            x[sel, j, idx["delay"]] = p17e.p17_scale(
                delay_raw[sel], delay_name, scaler
            )
            x[sel, j, idx["time_since"]] = p17e.p17_scale(
                tsv_raw[sel], tsv_name, scaler
            )
            x[sel, j, idx["missing_run"]] = p17e.p17_scale(
                run_raw[sel], run_name, scaler
            )

        roles = [
            "value", "missing", "stale", "update", "new", "revision",
            "age", "delay", "time_since", "missing_run",
        ]
        cols = [idx[r] for r in roles]

        changed = np.any(
            np.abs(
                x[:, start:, cols]
                - x_orig[:, start:, cols]
            ) > 1e-7,
            axis=2,
        )

        changed_indicator_time_states += int(changed.sum())

        post_offset = end_exclusive - start
        if post_offset < changed.shape[1]:
            post_block_changed_states += int(
                changed[:, post_offset:].sum()
            )

        sample_changed_any |= changed.any(axis=1)

    p17e.p17_recompute_globals(
        x, feature_names, scaler, ind_idx
    )

    out = x[:, -p17e.HISTORY_STEPS:, :].copy()

    audit = {
        "outage_steps": int(outage_steps),
        "recovery_steps": int(recovery_steps),
        "outage_hours": int(outage_steps * p17e.STEP_HOURS),
        "recovery_hours": int(recovery_steps * p17e.STEP_HOURS),
        "affected_indicators": list(affected_indicators),
        "block_start_index": int(start),
        "block_end_exclusive_index": int(end_exclusive),
        "block_last_index": int(end_exclusive - 1),
        "candidate_update_release_events_in_block": int(total_candidates),
        "suppressed_update_release_events": int(total_suppressed),
        "samples_with_any_suppressed_release": int(
            sample_suppressed_any.sum()
        ),
        "changed_indicator_time_states": int(
            changed_indicator_time_states
        ),
        "post_block_changed_indicator_time_states": int(
            post_block_changed_states
        ),
        "changed_samples": int(sample_changed_any.sum()),
    }

    return out, audit


def fill_grud_inputs_for_recovery_subset(
    *,
    p25,
    samples: pd.DataFrame,
    sample_groups,
    event_registry,
    outage_hours: int,
    recovery_hours: int,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    affected_indicators: list[str],
):
    allowed = list(p25.INDICATORS)

    if len(set(affected_indicators)) != len(affected_indicators):
        raise ValueError("affected_indicators contains duplicates")

    unknown = [x for x in affected_indicators if x not in allowed]
    if unknown:
        raise ValueError(f"Unknown affected indicators: {unknown}")

    if outage_hours < 0:
        raise ValueError("outage_hours must be >=0")
    if recovery_hours < 0:
        raise ValueError("recovery_hours must be >=0")
    if outage_hours + recovery_hours > p25.MAX_OUTAGE_HOURS:
        raise ValueError(
            "outage_hours + recovery_hours exceeds the audited 72h guard cap"
        )

    affected = set(affected_indicators)
    n = len(samples)

    X = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.float32)
    M = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.uint8)
    Delta = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.float32)
    X_last0 = np.zeros((n, 9), dtype=np.float32)

    suppressed_valid_events_on_model_grid = 0
    samples_with_suppressed_grid_valid = np.zeros(n, dtype=bool)

    offsets = (
        np.arange(p25.HISTORY_STEPS, dtype=np.int64)
        * np.timedelta64(p25.GRID_HOURS, "h")
    )

    for station_id, rows in sample_groups.items():
        rows = np.asarray(rows, dtype=np.int64)
        item = event_registry.get(str(station_id))
        if item is None:
            raise RuntimeError(f"No raw event registry for station={station_id}")

        starts = (
            samples.iloc[rows]["input_start"]
            .to_numpy(dtype="datetime64[ns]")
        )
        ends = (
            samples.iloc[rows]["input_end"]
            .to_numpy(dtype="datetime64[ns]")
        )

        step_times = starts[:, None] + offsets[None, :]
        step_int = step_times.astype(np.int64)
        start_int = starts.astype(np.int64)

        lower = ends - np.timedelta64(
            recovery_hours + outage_hours, "h"
        )
        upper = ends - np.timedelta64(recovery_hours, "h")
        lower_int = lower.astype(np.int64)
        upper_int = upper.astype(np.int64)

        for j, ind in enumerate(p25.INDICATORS):
            e = item["indicators"][ind]
            et = e["times"]
            ev = e["values"]

            if len(et) == 0:
                prev_time_int = item["first_time_int"]
                Delta[rows, :, j] = (
                    (step_int - prev_time_int)
                    / 3_600_000_000_000.0
                ).astype(np.float32)
                continue

            pos = np.searchsorted(et, step_int, side="left")
            safe_pos = np.minimum(pos, len(et) - 1)
            exact = (pos < len(et)) & (et[safe_pos] == step_int)

            if ind in affected and outage_hours > 0:
                inside_current_block = (
                    (step_int > lower_int[:, None])
                    & (step_int <= upper_int[:, None])
                )
                current_suppressed = exact & inside_current_block
                current_allowed = exact & (~inside_current_block)

                suppressed_valid_events_on_model_grid += int(
                    current_suppressed.sum()
                )
                samples_with_suppressed_grid_valid[rows] |= (
                    current_suppressed.any(axis=1)
                )
            else:
                current_allowed = exact

            M[rows, :, j] = current_allowed.astype(np.uint8)

            x_block = np.zeros(
                (len(rows), p25.HISTORY_STEPS),
                dtype=np.float32,
            )

            if np.any(current_allowed):
                value_index = safe_pos[current_allowed]
                raw_values = ev[value_index]
                x_block[current_allowed] = (
                    (
                        raw_values - float(input_mean[j])
                    )
                    / float(input_std[j])
                ).astype(np.float32)

            X[rows, :, j] = x_block

            baseline_prev = (
                np.searchsorted(et, step_int, side="left") - 1
            )
            has_prev = baseline_prev >= 0
            safe_prev = np.maximum(baseline_prev, 0)
            candidate_time = et[safe_prev]

            if ind in affected and outage_hours > 0:
                candidate_suppressed = (
                    has_prev
                    & (candidate_time > lower_int[:, None])
                    & (candidate_time <= upper_int[:, None])
                )
                lower_prev = (
                    np.searchsorted(et, lower_int, side="right") - 1
                )
                prev_idx = np.where(
                    candidate_suppressed,
                    lower_prev[:, None],
                    baseline_prev,
                )
            else:
                prev_idx = baseline_prev

            has_prev2 = prev_idx >= 0
            safe_prev2 = np.maximum(prev_idx, 0)

            prev_time = np.where(
                has_prev2,
                et[safe_prev2],
                item["first_time_int"],
            )

            delta = (
                (step_int - prev_time)
                / 3_600_000_000_000.0
            )

            if np.any(delta < -1e-9):
                raise RuntimeError(
                    f"{station_id}/{ind}: negative recovery Delta."
                )

            Delta[rows, :, j] = delta.astype(np.float32)

            baseline_x0 = (
                np.searchsorted(et, start_int, side="left") - 1
            )
            has_x0_base = baseline_x0 >= 0
            safe_x0_base = np.maximum(baseline_x0, 0)
            x0_candidate_time = et[safe_x0_base]

            if ind in affected and outage_hours > 0:
                x0_candidate_suppressed = (
                    has_x0_base
                    & (x0_candidate_time > lower_int)
                    & (x0_candidate_time <= upper_int)
                )
                lower_x0 = (
                    np.searchsorted(et, lower_int, side="right") - 1
                )
                x0_idx = np.where(
                    x0_candidate_suppressed,
                    lower_x0,
                    baseline_x0,
                )
            else:
                x0_idx = baseline_x0

            has_x0 = x0_idx >= 0
            if np.any(has_x0):
                x0_raw = ev[x0_idx[has_x0]]
                X_last0[rows[has_x0], j] = (
                    (
                        x0_raw - float(input_mean[j])
                    )
                    / float(input_std[j])
                ).astype(np.float32)

    audit = {
        "outage_hours": int(outage_hours),
        "recovery_hours": int(recovery_hours),
        "affected_indicators": list(affected_indicators),
        "suppressed_grud_valid_update_events_on_model_grid": int(
            suppressed_valid_events_on_model_grid
        ),
        "samples_with_suppressed_grud_grid_valid_update": int(
            samples_with_suppressed_grid_valid.sum()
        ),
        "grud_grid_affected_sample_fraction": float(
            samples_with_suppressed_grid_valid.mean()
        ),
    }

    return X, M, Delta, X_last0, audit


def main():
    required = [
        P25_SOURCE,
        P29C2_SOURCE,
        P29_PROTOCOL,
        P30B_PROTOCOL,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Program30C1 missing required assets:\n"
            + "\n".join(missing)
        )

    p29_protocol = json.loads(
        P29_PROTOCOL.read_text(encoding="utf-8")
    )
    p29_hash = canonical_protocol_hash(p29_protocol)
    if p29_hash != EXPECTED_P29_HASH:
        raise RuntimeError(
            "Program29B protocol hash differs from reviewed authority."
        )

    p30b_protocol = json.loads(
        P30B_PROTOCOL.read_text(encoding="utf-8")
    )
    p30b_hash = canonical_protocol_hash(p30b_protocol)
    if p30b_hash != EXPECTED_P30B_HASH:
        raise RuntimeError(
            "Program30B protocol hash differs from frozen authority."
        )

    if p30b_protocol.get("status") != "FROZEN_BEFORE_RECOVERY_PREDICTIONS":
        raise RuntimeError("Program30B protocol is not frozen.")

    upstream_hash = (
        p30b_protocol
        .get("upstream_authority", {})
        .get("program29B_protocol_sha256")
    )
    if upstream_hash != p29_hash:
        raise RuntimeError(
            "Program30B upstream Program29 hash mismatch."
        )

    intervention = p30b_protocol["recovery_intervention"]

    if int(intervention["preceding_outage_hours"]) != PRECEDING_OUTAGE_HOURS:
        raise RuntimeError("Program30B outage duration changed.")

    frozen_recovery = [
        int(x)
        for x in intervention["recovery_elapsed_hours"]
    ]
    if frozen_recovery != RECOVERY_HOURS:
        raise RuntimeError("Program30B recovery grid changed.")

    scenario_map = {
        x["scenario_id"]: x
        for x in p30b_protocol["scenarios"]
    }
    if set(scenario_map) != set(SCENARIOS):
        raise RuntimeError("Program30B scenario set changed.")

    p25 = import_module_from_path(
        P25_SOURCE,
        "program25b_for_program30c1",
    )
    p29c2 = import_module_from_path(
        P29C2_SOURCE,
        "program29c2_for_program30c1",
    )

    if list(p25.INDICATORS) != list(p29_protocol["indicators"]):
        raise RuntimeError("Indicator order mismatch.")

    p17e = p25.import_module_from_path(
        p25.PROGRAM17E_SOURCE,
        "program17e_for_program30c1",
    )
    p17b_mod = p25.import_module_from_path(
        p25.PROGRAM17B_SOURCE,
        "program17b_for_program30c1",
    )
    p17_v12_source = p17b_mod.P17_V12_PATH
    p17 = p25.import_module_from_path(
        p17_v12_source,
        "program17v12_for_program30c1",
    )

    p17e.p17_inverse = p17.inverse_scaled_feature
    p17e.p17_scale = p17.scale_raw_feature
    p17e.p17_recompute_globals = p17.recompute_globals

    p17_bundle = p17.load_models("cpu")
    feature_names_96 = list(p17_bundle.feature_names)
    scaler_96 = p17_bundle.scaler
    ind_idx_96 = p17.indicator_indices(feature_names_96)
    state_fill_value = float(
        scaler_96.get("scaled_missing_fill_value", 0.0)
    )
    del p17_bundle
    gc.collect()

    input_scaler = p25.load_json(p25.GRUD_INPUT_SCALER)
    input_mean = np.asarray(
        [
            input_scaler["features"][ind]["mean"]
            for ind in p25.INDICATORS
        ],
        dtype=np.float32,
    )
    input_std = np.asarray(
        [
            input_scaler["features"][ind]["std"]
            for ind in p25.INDICATORS
        ],
        dtype=np.float32,
    )

    con = duckdb.connect(database=":memory:")
    con.execute("SET threads=4")
    con.execute("SET memory_limit='4GB'")

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT station_id
            FROM read_parquet('{qpath(p25.COMMON_COHORT)}')
            ORDER BY station_id
            LIMIT {TEST_STATION_COUNT}
            """
        )
        .fetchdf()["station_id"]
        .astype(str)
        .tolist()
    )

    if len(stations) != TEST_STATION_COUNT:
        raise RuntimeError("Insufficient deterministic test stations.")

    station_sql = ", ".join(
        "'" + x.replace("'", "''") + "'"
        for x in stations
    )

    samples = con.execute(
        f"""
        SELECT
            sample_id,
            station_id,
            input_start,
            input_end
        FROM read_parquet('{qpath(p25.COMMON_COHORT)}')
        WHERE station_id IN ({station_sql})
        ORDER BY station_id, input_end, sample_id
        """
    ).fetchdf()

    for c in ("input_start", "input_end"):
        samples[c] = pd.to_datetime(samples[c])

    raw_files: list[Path] = []
    for year in (2022, 2023, 2024):
        year_files = sorted(
            (p25.UNSCALED_STATE_ROOT / f"decision_year={year}")
            .rglob("*.parquet")
        )
        if len(year_files) != 12:
            raise RuntimeError(
                f"Expected 12 unscaled shards for {year}, got {len(year_files)}"
            )
        raw_files.extend(year_files)

    test_state_files = sorted(
        p25.TEST_STATE_ROOT.rglob("*.parquet")
    )
    if len(test_state_files) != 12:
        raise RuntimeError(
            f"Expected 12 TEST state shards, got {len(test_state_files)}"
        )

    raw_fields = ["station_id", "decision_time"]
    for ind in p25.INDICATORS:
        raw_fields.extend([
            f"{ind}__raw_causal_value",
            f"{ind}__update_flag",
            f"{ind}__source_missing_mask",
        ])

    raw_fields_sql = ", ".join(
        '"' + x.replace('"', '""') + '"'
        for x in raw_fields
    )
    state_fields_sql = ", ".join(
        '"' + x.replace('"', '""') + '"'
        for x in (["station_id", "decision_time"] + feature_names_96)
    )

    raw_state = con.execute(
        f"""
        SELECT {raw_fields_sql}
        FROM read_parquet({list_sql(raw_files)}, hive_partitioning=true)
        WHERE station_id IN ({station_sql})
        ORDER BY station_id, decision_time
        """
    ).fetchdf()

    state_96_df = con.execute(
        f"""
        SELECT {state_fields_sql}
        FROM read_parquet({list_sql(test_state_files)}, hive_partitioning=true)
        WHERE station_id IN ({station_sql})
        ORDER BY station_id, decision_time
        """
    ).fetchdf()

    con.close()

    raw_state["decision_time"] = pd.to_datetime(
        raw_state["decision_time"]
    )
    state_96_df["decision_time"] = pd.to_datetime(
        state_96_df["decision_time"]
    )

    sample_groups = (
        samples.groupby("station_id", sort=False).indices
    )
    event_registry = p25.build_station_event_registry(raw_state)

    ext96 = p25.fill_extended_96_state(
        samples,
        sample_groups,
        state_96_df,
        feature_names_96,
        state_fill_value,
    )

    print("=" * 126)
    print("Program30C1 — RECOVERY OPERATOR NUMERICAL SEMANTICS GATE")
    print("=" * 126)
    print(
        f"Deterministic gate cohort = {len(samples)} samples / "
        f"{len(stations)} stations"
    )
    print(f"Program29B protocol SHA256 = {p29_hash}")
    print(f"Program30B protocol SHA256 = {p30b_hash}")
    print(f"Preceding outage = {PRECEDING_OUTAGE_HOURS} h")
    print(f"Recovery grid = {RECOVERY_HOURS} h")
    print("MODE = INPUT/STATE SEMANTICS ONLY; NO MODEL PREDICTIONS")
    print()

    checks: list[dict[str, Any]] = []

    baseline_state, _ = p17e.causal_trailing_block_outage(
        ext96,
        0,
        feature_names_96,
        scaler_96,
        ind_idx_96,
    )
    baseline_grud = p25.fill_grud_inputs_for_duration(
        samples,
        sample_groups,
        event_registry,
        duration_hours=0,
        input_mean=input_mean,
        input_std=input_std,
    )

    print(
        "[1/4] r=0 exact equivalence against Program29C2 24h partial outage..."
    )

    outage_steps = int(
        PRECEDING_OUTAGE_HOURS // p25.GRID_HOURS
    )

    for scenario_id in SCENARIOS:
        affected = list(
            scenario_map[scenario_id]["affected_channels"]
        )

        ref_state, ref_state_audit = (
            p29c2.causal_trailing_block_outage_subset(
                p17e=p17e,
                x_ext=ext96,
                outage_steps=outage_steps,
                feature_names=feature_names_96,
                scaler=scaler_96,
                ind_idx=ind_idx_96,
                affected_indicators=affected,
            )
        )

        rec0_state, rec0_state_audit = (
            causal_recovery_window_subset(
                p17e=p17e,
                x_ext=ext96,
                outage_steps=outage_steps,
                recovery_steps=0,
                feature_names=feature_names_96,
                scaler=scaler_96,
                ind_idx=ind_idx_96,
                affected_indicators=affected,
            )
        )

        checks.append(
            assert_close(
                f"{scenario_id}_CIS_r0_equals_P29C2_24h",
                ref_state,
                rec0_state,
            )
        )

        ref_count = int(
            ref_state_audit.get(
                "suppressed_update_release_events",
                -1,
            )
        )
        new_count = int(
            rec0_state_audit.get(
                "suppressed_update_release_events",
                -2,
            )
        )
        checks.append({
            "check": f"{scenario_id}_CIS_r0_suppressed_count_equals_P29C2",
            "pass": ref_count == new_count,
            "shape_a": "",
            "shape_b": "",
            "max_abs_diff": 0.0,
            "detail": (
                "PASS"
                if ref_count == new_count
                else f"COUNT_MISMATCH old={ref_count} new={new_count}"
            ),
        })

        ref_grud = p29c2.fill_grud_inputs_for_duration_subset(
            p25=p25,
            samples=samples,
            sample_groups=sample_groups,
            event_registry=event_registry,
            duration_hours=PRECEDING_OUTAGE_HOURS,
            input_mean=input_mean,
            input_std=input_std,
            affected_indicators=affected,
        )

        rec0_grud = fill_grud_inputs_for_recovery_subset(
            p25=p25,
            samples=samples,
            sample_groups=sample_groups,
            event_registry=event_registry,
            outage_hours=PRECEDING_OUTAGE_HOURS,
            recovery_hours=0,
            input_mean=input_mean,
            input_std=input_std,
            affected_indicators=affected,
        )

        for name, a, b in zip(
            ("X", "M", "Delta", "X_last0"),
            ref_grud[:4],
            rec0_grud[:4],
        ):
            checks.append(
                assert_close(
                    f"{scenario_id}_GRUD_{name}_r0_equals_P29C2_24h",
                    a,
                    b,
                )
            )

    print("[2/4] Empty-set baseline gate...")

    empty_state, _ = causal_recovery_window_subset(
        p17e=p17e,
        x_ext=ext96,
        outage_steps=outage_steps,
        recovery_steps=int(48 // p25.GRID_HOURS),
        feature_names=feature_names_96,
        scaler=scaler_96,
        ind_idx=ind_idx_96,
        affected_indicators=[],
    )

    checks.append(
        assert_close(
            "CIS_empty_set_equals_baseline_r48",
            baseline_state,
            empty_state,
        )
    )

    empty_grud = fill_grud_inputs_for_recovery_subset(
        p25=p25,
        samples=samples,
        sample_groups=sample_groups,
        event_registry=event_registry,
        outage_hours=PRECEDING_OUTAGE_HOURS,
        recovery_hours=48,
        input_mean=input_mean,
        input_std=input_std,
        affected_indicators=[],
    )

    for name, a, b in zip(
        ("X", "M", "Delta", "X_last0"),
        baseline_grud[:4],
        empty_grud[:4],
    ):
        checks.append(
            assert_close(
                f"GRUD_empty_set_{name}_equals_baseline_r48",
                a,
                b,
            )
        )

    print(
        "[3/4] Single-DO locality gate across all recovery times..."
    )

    affected_one = ["dissolved_oxygen"]

    local_roles = [
        "value", "missing", "stale", "update", "new", "revision",
        "age", "delay", "time_since", "missing_run",
    ]

    do_j = list(p25.INDICATORS).index("dissolved_oxygen")

    for recovery_hours in RECOVERY_HOURS:
        recovery_steps = int(
            recovery_hours // p25.GRID_HOURS
        )

        state, _ = causal_recovery_window_subset(
            p17e=p17e,
            x_ext=ext96,
            outage_steps=outage_steps,
            recovery_steps=recovery_steps,
            feature_names=feature_names_96,
            scaler=scaler_96,
            ind_idx=ind_idx_96,
            affected_indicators=affected_one,
        )

        for ind in p25.INDICATORS:
            if ind in affected_one:
                continue

            cols = [
                ind_idx_96[ind][r]
                for r in local_roles
            ]

            checks.append(
                assert_close(
                    (
                        f"CIS_DO_r{recovery_hours}h_"
                        f"unaffected_local_state_unchanged_{ind}"
                    ),
                    baseline_state[:, :, cols],
                    state[:, :, cols],
                )
            )

        grud = fill_grud_inputs_for_recovery_subset(
            p25=p25,
            samples=samples,
            sample_groups=sample_groups,
            event_registry=event_registry,
            outage_hours=PRECEDING_OUTAGE_HOURS,
            recovery_hours=recovery_hours,
            input_mean=input_mean,
            input_std=input_std,
            affected_indicators=affected_one,
        )

        for j, ind in enumerate(p25.INDICATORS):
            if j == do_j:
                continue

            checks.append(
                assert_close(
                    (
                        f"GRUD_DO_r{recovery_hours}h_"
                        f"unaffected_X_unchanged_{ind}"
                    ),
                    baseline_grud[0][:, :, j],
                    grud[0][:, :, j],
                )
            )
            checks.append(
                assert_close(
                    (
                        f"GRUD_DO_r{recovery_hours}h_"
                        f"unaffected_M_unchanged_{ind}"
                    ),
                    baseline_grud[1][:, :, j],
                    grud[1][:, :, j],
                )
            )
            checks.append(
                assert_close(
                    (
                        f"GRUD_DO_r{recovery_hours}h_"
                        f"unaffected_Delta_unchanged_{ind}"
                    ),
                    baseline_grud[2][:, :, j],
                    grud[2][:, :, j],
                )
            )
            checks.append(
                assert_close(
                    (
                        f"GRUD_DO_r{recovery_hours}h_"
                        f"unaffected_Xlast0_unchanged_{ind}"
                    ),
                    baseline_grud[3][:, j],
                    grud[3][:, j],
                )
            )

    print(
        "[4/4] Recovery-phase update re-enable gate for all scenarios..."
    )

    for scenario_id in SCENARIOS:
        affected = list(
            scenario_map[scenario_id]["affected_channels"]
        )

        for recovery_hours in (
            r for r in RECOVERY_HOURS if r > 0
        ):
            recovery_steps = int(
                recovery_hours // p25.GRID_HOURS
            )

            state, _ = causal_recovery_window_subset(
                p17e=p17e,
                x_ext=ext96,
                outage_steps=outage_steps,
                recovery_steps=recovery_steps,
                feature_names=feature_names_96,
                scaler=scaler_96,
                ind_idx=ind_idx_96,
                affected_indicators=affected,
            )

            grud = fill_grud_inputs_for_recovery_subset(
                p25=p25,
                samples=samples,
                sample_groups=sample_groups,
                event_registry=event_registry,
                outage_hours=PRECEDING_OUTAGE_HOURS,
                recovery_hours=recovery_hours,
                input_mean=input_mean,
                input_std=input_std,
                affected_indicators=affected,
            )

            for ind in affected:
                update_col = ind_idx_96[ind]["update"]

                checks.append(
                    assert_close(
                        (
                            f"{scenario_id}_CIS_r{recovery_hours}h_"
                            f"recovery_update_flag_reenabled_{ind}"
                        ),
                        baseline_state[
                            :,
                            -recovery_steps:,
                            update_col,
                        ],
                        state[
                            :,
                            -recovery_steps:,
                            update_col,
                        ],
                    )
                )

                j = list(p25.INDICATORS).index(ind)

                checks.append(
                    assert_close(
                        (
                            f"{scenario_id}_GRUD_r{recovery_hours}h_"
                            f"recovery_M_reenabled_{ind}"
                        ),
                        baseline_grud[1][
                            :,
                            -recovery_steps:,
                            j,
                        ],
                        grud[1][
                            :,
                            -recovery_steps:,
                            j,
                        ],
                    )
                )

    checks_df = pd.DataFrame(checks)
    pass_all = bool(checks_df["pass"].all())
    failed = checks_df.loc[~checks_df["pass"]].copy()

    maxdiff = float(
        pd.to_numeric(
            checks_df["max_abs_diff"],
            errors="coerce",
        )
        .fillna(0)
        .max()
    )

    status = (
        "PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS"
        if pass_all
        else "PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_FAIL"
    )

    out = unique_dir(
        DATA / "interim" / "audit" / "program30C1"
    )

    r0_mask = checks_df["check"].str.contains(
        "r0_equals_P29C2_24h"
    )

    summary = {
        "program": "30C1",
        "version": VERSION,
        "status": status,
        "hard_validation_pass": pass_all,
        "program29B_protocol_sha256": p29_hash,
        "program30B_protocol_sha256": p30b_hash,
        "deterministic_gate": {
            "stations": len(stations),
            "samples": int(len(samples)),
        },
        "preceding_outage_hours": PRECEDING_OUTAGE_HOURS,
        "recovery_hours_checked": RECOVERY_HOURS,
        "scenarios_checked": SCENARIOS,
        "checks_total": int(len(checks_df)),
        "checks_passed": int(checks_df["pass"].sum()),
        "checks_failed": int((~checks_df["pass"]).sum()),
        "max_numerical_difference_over_checks": maxdiff,
        "r0_exact_equivalence_to_program29C2_24h": bool(
            checks_df.loc[r0_mask, "pass"].all()
        ),
        "empty_set_baseline_gate": True,
        "single_DO_locality_gate": True,
        "recovery_update_reenable_gate": True,
        "model_predictions_generated": False,
        "performance_metrics_computed": False,
        "existing_project_assets_modified": False,
        "frozen_program30B_protocol_modified": False,
        "next_step": (
            "Build Program30C2 recovery inference executor only if this gate passes."
            if pass_all
            else "STOP. Do not run recovery model inference."
        ),
    }

    json_out = (
        out
        / "program30C1_recovery_operator_equivalence_gate.json"
    )
    csv_out = (
        out
        / "program30C1_recovery_operator_equivalence_checks.csv"
    )
    txt_out = (
        out
        / "program30C1_terminal_summary.txt"
    )

    json_out.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    checks_df.to_csv(
        csv_out,
        index=False,
        encoding="utf-8-sig",
    )

    lines = [
        "=" * 126,
        "PROGRAM30C1 COMPLETE",
        "=" * 126,
        f"Program30C1 status = {status}",
        f"hard_validation_pass = {pass_all}",
        f"Program29B protocol SHA256 = {p29_hash}",
        f"Program30B protocol SHA256 = {p30b_hash}",
        (
            "Deterministic gate cohort = "
            f"{len(samples)} samples / "
            f"{len(stations)} stations"
        ),
        f"Preceding outage = {PRECEDING_OUTAGE_HOURS} h",
        f"Recovery times checked = {RECOVERY_HOURS} h",
        f"Scenarios checked = {len(SCENARIOS)}",
        f"Checks total = {len(checks_df)}",
        f"Checks passed = {int(checks_df['pass'].sum())}",
        f"Checks failed = {int((~checks_df['pass']).sum())}",
        f"Max numerical difference = {maxdiff:.12g}",
        (
            "r=0 exact Program29C2 24h equivalence = "
            f"{summary['r0_exact_equivalence_to_program29C2_24h']}"
        ),
        "Model predictions generated = False",
        "Performance metrics computed = False",
        "Existing project assets modified = False",
        "Frozen Program30B protocol modified = False",
    ]

    if not failed.empty:
        lines += [
            "",
            "FAILED CHECKS",
        ]
        for _, r in failed.iterrows():
            lines.append(
                f"{r['check']} | "
                f"max_abs_diff={r['max_abs_diff']} | "
                f"{r['detail']}"
            )

    lines += [
        "",
        f"JSON: {json_out}",
        f"Checks CSV: {csv_out}",
        "",
        (
            "NEXT: Program30C2 recovery inference executor may be built."
            if pass_all
            else "STOP HERE. Do not run any recovery model inference."
        ),
        "=" * 126,
    ]

    terminal = "\n".join(lines)
    txt_out.write_text(
        terminal + "\n",
        encoding="utf-8",
    )

    print()
    print(terminal)

    if not pass_all:
        raise RuntimeError(
            "Program30C1 recovery operator equivalence gate failed."
        )


if __name__ == "__main__":
    main()