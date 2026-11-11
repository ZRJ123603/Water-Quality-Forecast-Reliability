# -*- coding: utf-8 -*-
"""
Program29C2 — Numerical equivalence gate for partial-channel outage operators

Purpose
-------
Before any Program29 partial-channel model inference, validate that the new
subset-aware stress operators are a strict semantic extension of Program25:

A. CIS information-state operator
   - affected_channels = all 9  -> numerically reproduces Program17E/Program25
   - affected_channels = empty  -> numerically reproduces d=0 baseline
   - single-channel outage      -> leaves every unaffected channel's local
                                   information-state features unchanged

B. GRU-D input operator
   - affected_channels = all 9  -> numerically reproduces Program25B
   - affected_channels = empty  -> numerically reproduces d=0 baseline
   - single-channel outage      -> leaves X/M/Delta/X_last0 of all unaffected
                                   channels unchanged

This is an EQUIVALENCE/SEMANTICS GATE ONLY.

It does NOT:
- load or run CIS-GRU-D / GRU-D prediction models;
- generate scientific Program29 predictions;
- compute model-performance metrics;
- modify Program25;
- alter the Program29B frozen scenario protocol;
- overwrite any existing project asset.

Only a small deterministic subset of the frozen Program25 guard cohort is used.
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
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

ROOT = _ems_work_root() / '.'
P25_SOURCE = _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
P29_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program29B/program29B_frozen_partial_channel_outage_protocol.json'
)

TEST_STATION_COUNT = 3
ATOL = 1e-7
RTOL = 0.0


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


def canonical_protocol_hash(protocol: dict[str, Any]) -> str:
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
            "Program29B protocol hash mismatch. "
            f"recorded={recorded}, recomputed={actual}"
        )
    return actual


def assert_close(name: str, a: np.ndarray, b: np.ndarray) -> dict:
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
    maxdiff = float(diff.max()) if diff.size else 0.0
    ok = bool(np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True))
    return {
        "check": name,
        "pass": ok,
        "shape_a": str(a.shape),
        "shape_b": str(b.shape),
        "max_abs_diff": maxdiff,
        "detail": "PASS" if ok else "NUMERICAL_MISMATCH",
    }


def causal_trailing_block_outage_subset(
    *,
    p17e,
    x_ext: np.ndarray,
    outage_steps: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
    affected_indicators: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Strict extension of Program17E causal_trailing_block_outage:
    identical logic, except the per-indicator perturbation loop is restricted
    to affected_indicators. Global state is still recomputed from the full
    nine-indicator state by the original p17_recompute_globals helper.
    """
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
    if outage_steps > p17e.MAX_OUTAGE_STEPS:
        raise ValueError(
            f"outage_steps>{p17e.MAX_OUTAGE_STEPS} violates frozen 72h cap"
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
                "outage_hours": int(outage_steps * p17e.STEP_HOURS),
                "affected_indicators": list(affected_indicators),
                "block_start_index": T if outage_steps == 0 else T - int(outage_steps),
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

    for ind in affected_indicators:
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
            np.abs(x[:, start:, cols] - x_orig[:, start:, cols]) > 1e-7,
            axis=2,
        )
        direct = suppress[:, start:]
        changed_indicator_time_states += int(changed.sum())
        downstream_changed_states += int((changed & ~direct).sum())
        sample_changed_any |= changed.any(axis=1)

    # IMPORTANT: do NOT alter p17e.INDICATORS here.
    # The original helper therefore recomputes global features from ALL 9 channels.
    p17e.p17_recompute_globals(x, feature_names, scaler, ind_idx)

    out = x[:, -p17e.HISTORY_STEPS:, :].copy()
    audit = {
        "outage_steps": int(outage_steps),
        "outage_hours": int(outage_steps * p17e.STEP_HOURS),
        "affected_indicators": list(affected_indicators),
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


def fill_grud_inputs_for_duration_subset(
    *,
    p25,
    samples: pd.DataFrame,
    sample_groups,
    event_registry,
    duration_hours: int,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    affected_indicators: list[str],
):
    """
    Strict extension of Program25B fill_grud_inputs_for_duration.

    For each of the original nine channels:
      - if channel is affected, use the exact Program25 duration semantics;
      - otherwise, use the exact d=0 semantics.

    The nine-channel tensor order is NEVER changed.
    """
    allowed = list(p25.INDICATORS)
    if len(set(affected_indicators)) != len(affected_indicators):
        raise ValueError("affected_indicators contains duplicates")
    unknown = [x for x in affected_indicators if x not in allowed]
    if unknown:
        raise ValueError(f"Unknown affected indicators: {unknown}")
    affected = set(affected_indicators)

    n = len(samples)
    X = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.float32)
    M = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.uint8)
    Delta = np.zeros((n, p25.HISTORY_STEPS, 9), dtype=np.float32)
    X_last0 = np.zeros((n, 9), dtype=np.float32)

    suppressed_valid_events = 0
    samples_with_suppressed_valid = np.zeros(n, dtype=bool)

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

        # Keep the original cutoff definition. It is used only for affected channels.
        if duration_hours > 0:
            cutoff = ends - np.timedelta64(duration_hours, "h")
            cutoff_int = cutoff.astype(np.int64)
        else:
            cutoff_int = np.full(
                len(rows),
                np.iinfo(np.int64).max,
                dtype=np.int64,
            )

        for j, ind in enumerate(p25.INDICATORS):
            channel_duration = duration_hours if ind in affected else 0

            e = item["indicators"][ind]
            et = e["times"]
            ev = e["values"]

            if len(et) == 0:
                prev_time_int = item["first_time_int"]
                Delta[rows, :, j] = (
                    (step_int - prev_time_int) / 3_600_000_000_000.0
                ).astype(np.float32)
                continue

            pos = np.searchsorted(et, step_int, side="left")
            safe_pos = np.minimum(pos, len(et) - 1)
            exact = (pos < len(et)) & (et[safe_pos] == step_int)

            if channel_duration > 0:
                current_allowed = (
                    exact
                    & (step_int <= cutoff_int[:, None])
                )
                current_suppressed = (
                    exact
                    & (step_int > cutoff_int[:, None])
                )
                suppressed_valid_events += int(current_suppressed.sum())
                samples_with_suppressed_valid[rows] |= (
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

            if channel_duration > 0:
                cutoff_prev = (
                    np.searchsorted(et, cutoff_int, side="right") - 1
                )
                inside_blackout = step_int > cutoff_int[:, None]
                prev_idx = np.where(
                    inside_blackout,
                    cutoff_prev[:, None],
                    baseline_prev,
                )
            else:
                prev_idx = baseline_prev

            has_prev = prev_idx >= 0
            safe_prev = np.maximum(prev_idx, 0)

            prev_time = np.where(
                has_prev,
                et[safe_prev],
                item["first_time_int"],
            )

            delta = (
                (step_int - prev_time)
                / 3_600_000_000_000.0
            )

            if np.any(delta < -1e-9):
                raise RuntimeError(
                    f"{station_id}/{ind}: negative stressed Delta."
                )

            Delta[rows, :, j] = delta.astype(np.float32)

            baseline_x0 = (
                np.searchsorted(et, start_int, side="left") - 1
            )

            if channel_duration > 0:
                cutoff_before_start = cutoff_int < start_int
                cutoff_x0 = (
                    np.searchsorted(et, cutoff_int, side="right") - 1
                )
                x0_idx = np.where(
                    cutoff_before_start,
                    cutoff_x0,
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
        "duration_hours": int(duration_hours),
        "affected_indicators": list(affected_indicators),
        "suppressed_grud_valid_update_events": int(
            suppressed_valid_events
        ),
        "samples_with_suppressed_grud_valid_update": int(
            samples_with_suppressed_valid.sum()
        ),
        "grud_affected_sample_fraction": float(
            samples_with_suppressed_valid.mean()
        ),
    }

    return X, M, Delta, X_last0, audit


def main():
    if not P25_SOURCE.exists():
        raise SystemExit(f"[ERROR] Missing Program25B source: {P25_SOURCE}")
    if not P29_PROTOCOL.exists():
        raise SystemExit(f"[ERROR] Missing Program29B protocol: {P29_PROTOCOL}")

    out = unique_dir(
        ROOT / "data" / "interim" / "audit" / "program29C2"
    )

    print("=" * 126)
    print("Program29C2 — Numerical equivalence gate for subset-aware outage operators")
    print(f"Output dir : {out}")
    print("MODE       : INPUT-SEMANTICS VALIDATION ONLY; no model predictions")
    print("=" * 126)

    # ------------------------------------------------------------------
    # Frozen Program29B protocol integrity.
    # ------------------------------------------------------------------
    protocol = json.loads(P29_PROTOCOL.read_text(encoding="utf-8"))
    protocol_hash = canonical_protocol_hash(protocol)

    # Import Program25B as a module; __main__ is not executed.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "program25b_for_program29c2",
        P25_SOURCE,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import Program25B source")
    p25 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p25)

    if list(p25.INDICATORS) != list(protocol["indicators"]):
        raise RuntimeError("Program25 indicator order != Program29B frozen order")

    durations = [int(x) for x in protocol["durations_hours"]]
    if durations != list(p25.EXPECTED_DURATIONS):
        raise RuntimeError("Program29B duration grid != Program25 frozen grid")

    # ------------------------------------------------------------------
    # Import exact Program17E + frozen v1.2 helper semantics as Program25B does.
    # ------------------------------------------------------------------
    p17e = p25.import_module_from_path(
        p25.PROGRAM17E_SOURCE,
        "program17e_for_program29c2",
    )
    p17b_mod = p25.import_module_from_path(
        p25.PROGRAM17B_SOURCE,
        "program17b_for_program29c2",
    )
    p17_v12_source = p17b_mod.P17_V12_PATH
    p17 = p25.import_module_from_path(
        p17_v12_source,
        "program17v12_for_program29c2",
    )

    p17e.p17_inverse = p17.inverse_scaled_feature
    p17e.p17_scale = p17.scale_raw_feature
    p17e.p17_recompute_globals = p17.recompute_globals

    # Program17 bundle is used ONLY to recover the exact frozen 96-D feature
    # order + TRAIN scaler. No Program17 predictions are run.
    p17_bundle = p17.load_models("cpu")
    feature_names_96 = list(p17_bundle.feature_names)
    scaler_96 = p17_bundle.scaler
    ind_idx_96 = p17.indicator_indices(feature_names_96)
    state_fill_value = float(
        scaler_96.get("scaled_missing_fill_value", 0.0)
    )
    del p17_bundle
    gc.collect()

    # GRU-D scaler only; no GRU-D models are loaded.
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

    # ------------------------------------------------------------------
    # Deterministic small guard-cohort sample.
    # ------------------------------------------------------------------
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
        raise RuntimeError("Insufficient deterministic test stations")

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
        files = sorted(
            (p25.UNSCALED_STATE_ROOT / f"decision_year={year}")
            .rglob("*.parquet")
        )
        if len(files) != 12:
            raise RuntimeError(
                f"Expected 12 unscaled shards for {year}, got {len(files)}"
            )
        raw_files.extend(files)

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

    raw_state["decision_time"] = pd.to_datetime(raw_state["decision_time"])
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

    print(
        f"Deterministic gate cohort = {len(samples)} samples / "
        f"{len(stations)} stations"
    )

    checks: list[dict] = []

    # ------------------------------------------------------------------
    # 1) All-nine equivalence at every frozen duration.
    # ------------------------------------------------------------------
    all9 = list(p25.INDICATORS)

    for d in durations:
        steps = int(d // p25.GRID_HOURS)

        old_state, old_state_audit = (
            p17e.causal_trailing_block_outage(
                ext96,
                steps,
                feature_names_96,
                scaler_96,
                ind_idx_96,
            )
        )
        new_state, new_state_audit = (
            causal_trailing_block_outage_subset(
                p17e=p17e,
                x_ext=ext96,
                outage_steps=steps,
                feature_names=feature_names_96,
                scaler=scaler_96,
                ind_idx=ind_idx_96,
                affected_indicators=all9,
            )
        )
        checks.append(
            assert_close(
                f"CIS_all9_equivalence_d{d}h",
                old_state,
                new_state,
            )
        )

        old_grud = p25.fill_grud_inputs_for_duration(
            samples,
            sample_groups,
            event_registry,
            duration_hours=d,
            input_mean=input_mean,
            input_std=input_std,
        )
        new_grud = fill_grud_inputs_for_duration_subset(
            p25=p25,
            samples=samples,
            sample_groups=sample_groups,
            event_registry=event_registry,
            duration_hours=d,
            input_mean=input_mean,
            input_std=input_std,
            affected_indicators=all9,
        )

        for name, a, b in zip(
            ("X", "M", "Delta", "X_last0"),
            old_grud[:4],
            new_grud[:4],
        ):
            checks.append(
                assert_close(
                    f"GRUD_all9_{name}_equivalence_d{d}h",
                    a,
                    b,
                )
            )

        # Audit counts should also agree for all-nine extension.
        checks.append({
            "check": f"CIS_all9_suppressed_count_equivalence_d{d}h",
            "pass": (
                int(old_state_audit.get(
                    "suppressed_update_release_events", 0
                ))
                == int(new_state_audit.get(
                    "suppressed_update_release_events", 0
                ))
            ),
            "shape_a": "",
            "shape_b": "",
            "max_abs_diff": 0.0,
            "detail": (
                f"old={old_state_audit.get('suppressed_update_release_events', 0)}; "
                f"new={new_state_audit.get('suppressed_update_release_events', 0)}"
            ),
        })
        checks.append({
            "check": f"GRUD_all9_suppressed_count_equivalence_d{d}h",
            "pass": (
                int(old_grud[4].get(
                    "suppressed_grud_valid_update_events", 0
                ))
                == int(new_grud[4].get(
                    "suppressed_grud_valid_update_events", 0
                ))
            ),
            "shape_a": "",
            "shape_b": "",
            "max_abs_diff": 0.0,
            "detail": (
                f"old={old_grud[4].get('suppressed_grud_valid_update_events', 0)}; "
                f"new={new_grud[4].get('suppressed_grud_valid_update_events', 0)}"
            ),
        })

    # ------------------------------------------------------------------
    # 2) Empty affected set must be exactly baseline, even at 72h request.
    # ------------------------------------------------------------------
    baseline_state, _ = p17e.causal_trailing_block_outage(
        ext96,
        0,
        feature_names_96,
        scaler_96,
        ind_idx_96,
    )
    empty_state, _ = causal_trailing_block_outage_subset(
        p17e=p17e,
        x_ext=ext96,
        outage_steps=int(72 // p25.GRID_HOURS),
        feature_names=feature_names_96,
        scaler=scaler_96,
        ind_idx=ind_idx_96,
        affected_indicators=[],
    )
    checks.append(
        assert_close(
            "CIS_empty_set_equals_baseline_at72h_request",
            baseline_state,
            empty_state,
        )
    )

    baseline_grud = p25.fill_grud_inputs_for_duration(
        samples,
        sample_groups,
        event_registry,
        duration_hours=0,
        input_mean=input_mean,
        input_std=input_std,
    )
    empty_grud = fill_grud_inputs_for_duration_subset(
        p25=p25,
        samples=samples,
        sample_groups=sample_groups,
        event_registry=event_registry,
        duration_hours=72,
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
                f"GRUD_empty_set_{name}_equals_baseline_at72h_request",
                a,
                b,
            )
        )

    # ------------------------------------------------------------------
    # 3) Single-channel locality gate.
    #    Use dissolved oxygen at 24h because it is a core forecast variable,
    #    but this is a semantic gate, not a performance result.
    # ------------------------------------------------------------------
    affected_one = ["dissolved_oxygen"]
    d = 24
    steps = int(d // p25.GRID_HOURS)

    single_state, _ = causal_trailing_block_outage_subset(
        p17e=p17e,
        x_ext=ext96,
        outage_steps=steps,
        feature_names=feature_names_96,
        scaler=scaler_96,
        ind_idx=ind_idx_96,
        affected_indicators=affected_one,
    )

    local_roles = [
        "value", "missing", "stale", "update", "new", "revision",
        "age", "delay", "time_since", "missing_run",
    ]

    for ind in p25.INDICATORS:
        if ind in affected_one:
            continue
        cols = [ind_idx_96[ind][r] for r in local_roles]
        checks.append(
            assert_close(
                f"CIS_single_DO_unaffected_local_state_unchanged_{ind}",
                baseline_state[:, :, cols],
                single_state[:, :, cols],
            )
        )

    single_grud = fill_grud_inputs_for_duration_subset(
        p25=p25,
        samples=samples,
        sample_groups=sample_groups,
        event_registry=event_registry,
        duration_hours=d,
        input_mean=input_mean,
        input_std=input_std,
        affected_indicators=affected_one,
    )

    do_j = list(p25.INDICATORS).index("dissolved_oxygen")
    for j, ind in enumerate(p25.INDICATORS):
        if j == do_j:
            continue
        checks.append(
            assert_close(
                f"GRUD_single_DO_unaffected_X_unchanged_{ind}",
                baseline_grud[0][:, :, j],
                single_grud[0][:, :, j],
            )
        )
        checks.append(
            assert_close(
                f"GRUD_single_DO_unaffected_M_unchanged_{ind}",
                baseline_grud[1][:, :, j],
                single_grud[1][:, :, j],
            )
        )
        checks.append(
            assert_close(
                f"GRUD_single_DO_unaffected_Delta_unchanged_{ind}",
                baseline_grud[2][:, :, j],
                single_grud[2][:, :, j],
            )
        )
        checks.append(
            assert_close(
                f"GRUD_single_DO_unaffected_Xlast0_unchanged_{ind}",
                baseline_grud[3][:, j],
                single_grud[3][:, j],
            )
        )

    checks_df = pd.DataFrame(checks)
    pass_all = bool(checks_df["pass"].all())
    failed = checks_df.loc[~checks_df["pass"]].copy()

    status = (
        "PROGRAM29C2_EQUIVALENCE_GATE_PASS"
        if pass_all
        else "PROGRAM29C2_EQUIVALENCE_GATE_FAIL"
    )

    summary = {
        "program": "29C2",
        "status": status,
        "program29B_protocol_sha256": protocol_hash,
        "test_station_count": len(stations),
        "test_sample_count": int(len(samples)),
        "durations_checked_all9_equivalence": durations,
        "all9_indicator_order": all9,
        "empty_set_baseline_gate": True,
        "single_channel_locality_gate": {
            "channel": "dissolved_oxygen",
            "duration_hours": 24,
        },
        "checks_total": int(len(checks_df)),
        "checks_passed": int(checks_df["pass"].sum()),
        "checks_failed": int((~checks_df["pass"]).sum()),
        "max_numerical_difference_over_checks": float(
            pd.to_numeric(
                checks_df["max_abs_diff"],
                errors="coerce",
            ).fillna(0).max()
        ),
        "model_predictions_generated": False,
        "performance_metrics_computed": False,
        "existing_project_assets_modified": False,
        "frozen_protocol_modified": False,
        "next_step": (
            "Build Program29C partial-channel inference executor only if this gate passes."
            if pass_all
            else "STOP. Do not run Program29 partial-channel inference."
        ),
    }

    json_out = out / "program29C2_equivalence_gate.json"
    csv_out = out / "program29C2_equivalence_checks.csv"
    txt_out = out / "program29C2_terminal_summary.txt"

    json_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checks_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    lines = [
        "PROGRAM29C2 COMPLETE",
        f"Program29C2 status = {status}",
        f"Program29B protocol SHA256 = {protocol_hash}",
        f"Deterministic gate cohort = {len(samples)} samples / {len(stations)} stations",
        f"All-nine equivalence durations = {durations}",
        f"Checks total = {len(checks_df)}",
        f"Checks passed = {int(checks_df['pass'].sum())}",
        f"Checks failed = {int((~checks_df['pass']).sum())}",
        f"Max numerical difference = {summary['max_numerical_difference_over_checks']:.12g}",
        "Model predictions generated = False",
        "Performance metrics computed = False",
        "Existing project assets modified = False",
        "Frozen Program29B protocol modified = False",
    ]

    if not failed.empty:
        lines.append("")
        lines.append("FAILED CHECKS")
        for _, r in failed.iterrows():
            lines.append(
                f"{r['check']} | max_abs_diff={r['max_abs_diff']} | {r['detail']}"
            )

    lines += [
        "",
        f"JSON: {json_out}",
        f"Checks CSV: {csv_out}",
        "",
        (
            "NEXT: Program29C inference executor may be built."
            if pass_all
            else "STOP HERE. Do not run Program29 partial-channel inference."
        ),
    ]
    txt_out.write_text("\n".join(lines), encoding="utf-8")

    print()
    print("=" * 126)
    print("PROGRAM29C2 COMPLETE")
    print("=" * 126)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()