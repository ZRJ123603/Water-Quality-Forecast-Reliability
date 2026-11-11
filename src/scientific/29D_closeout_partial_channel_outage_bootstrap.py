# -*- coding: utf-8 -*-
"""
Program29D — Partial-channel outage statistical closeout

Scientific role
---------------
POST_HOC_PARTIAL_CHANNEL_OUTAGE_STATISTICAL_CLOSEOUT

This program performs NO neural-network inference.

Inputs
------
- Program29B frozen protocol.
- Program29C station-level sufficient statistics for exactly 12 new frozen
  scenarios: S01-S09 and G01-G03.
- Program29C run_info / validation artifacts.
- Optional Program25 all-nine blackout outputs, used only as a contextual
  reference and NEVER included in the new Program29 BH-FDR families.

Frozen statistical design
-------------------------
- Cluster unit: station_id
- Paired station-cluster bootstrap: 5000 draws
- Bootstrap seed: 2026
- Percentile 95% confidence intervals
- Prespecified primary inferential endpoints: 24 h and 72 h
- BH-FDR family 1: 12 new Program29 scenarios at 24 h
- BH-FDR family 2: 12 new Program29 scenarios at 72 h
- Program25 all-nine blackout reference is excluded from both FDR families.
- Failure-boundary thresholds inherited unchanged: 5%, 10%, 20%.
- Failure boundaries remain interval-censored on tested durations.
- No decimal-hour interpolation.

Important inferential boundary
------------------------------
Only 24 h and 72 h scenario-level CIS-GRU-D minus GRU-D contrasts receive
Program29 BH-FDR adjustment. The full 0-72 h duration curves, raw bootstrap
intervals, tested-duration failure boundaries, and ranking-reversal summaries
are secondary/descriptive robustness closeout and must not be described as a
new multiplicity-adjusted confirmatory family.

No model training/refit/tuning, no scaler refit, no scenario selection, no
duration selection, no threshold selection, and no model changes are allowed.
"""

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import copy
import hashlib
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Identity / frozen constants
# =============================================================================

PROGRAM = "29D_closeout_partial_channel_outage_bootstrap.py"
VERSION = "program29D_v1.0_2026-08-15"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

P29_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program29B/program29B_frozen_partial_channel_outage_protocol.json'
)
P29C2_GATE = (
    _ems_work_root() / 'data/interim/audit/program29C2/program29C2_equivalence_gate.json'
)
P29C_ROOT = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage'
)

# Optional Program25 contextual all-nine reference; never enters Program29 FDR.
P25B_METRICS = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_contiguous_outage_metrics.xlsx'
)
P25C_BOOTSTRAP = (
    _ems_work_root() / 'data/outputs/program25/statistical_closeout/program25C_outage_failure_boundary_bootstrap.xlsx'
)

OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout'
)

BOOTSTRAP_XLSX = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_partial_channel_outage_statistical_closeout.xlsx'
)
VALIDATION_XLSX = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_validation.xlsx'
)
RUN_INFO_JSON = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_run_info.json'
)
MACRO_DRAWS_PARQUET = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_macro_bootstrap_draws.parquet'
)
ENDPOINT_DRAWS_PARQUET = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_primary_endpoint_bootstrap_draws.parquet'
)
BOUNDARY_DRAWS_PARQUET = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage/statistical_closeout/program29D_boundary_bootstrap_draws.parquet'
)

EXPECTED_PROTOCOL_SHA256 = (
    "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897"
)

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723

SCENARIOS = [
    "S01", "S02", "S03", "S04", "S05",
    "S06", "S07", "S08", "S09",
    "G01", "G02", "G03",
]

DURATIONS = [0, 4, 8, 12, 16, 24, 32, 48, 72]
PRIMARY_ENDPOINTS = [24, 72]
MODELS = ["CIS-GRU-D", "GRU-D"]

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [
    f"{target}__{h}h"
    for target in TARGETS
    for h in HORIZONS
]

THRESHOLDS = [0.05, 0.10, 0.20]

BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 2026
BOOTSTRAP_CHUNK = 250

EXPECTED_STAT_ROWS_PER_SCENARIO = (
    EXPECTED_STATIONS
    * len(DURATIONS)
    * len(MODELS)
    * len(TASKS)
)


# =============================================================================
# Utilities — same semantics as Program25C
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite only Program29D outputs; never touches Program29C/Program25.",
    )
    return p.parse_args()


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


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
            "Program29B protocol SHA256 mismatch. "
            f"recorded={recorded}, recomputed={actual}"
        )
    return actual


def percentile_ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def two_sided_bootstrap_p(samples: np.ndarray) -> float:
    """
    Exact Program25C empirical two-sided bootstrap p-value convention:
    +1 correction on each tail.
    """
    b = len(samples)
    p_le = (np.sum(samples <= 0) + 1) / (b + 1)
    p_ge = (np.sum(samples >= 0) + 1) / (b + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    n = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted = (
        ranked * n
        / np.arange(1, n + 1, dtype=np.float64)
    )
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    result = np.empty(n, dtype=np.float64)
    result[order] = adjusted
    return result


def support_direction(lo: float, hi: float) -> str:
    if hi < 0:
        return "CIS-GRU-D"
    if lo > 0:
        return "GRU-D"
    return "INCONCLUSIVE"


def boundary_label(previous_hours: int, first_cross_hours: int) -> str:
    return f"({previous_hours},{first_cross_hours}] h"


def point_boundary_from_curve(
    durations: list[int],
    rel_curve: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    crossing = np.where(rel_curve >= threshold)[0]
    if len(crossing) == 0:
        return {
            "status": "NOT_CROSSED_WITHIN_TESTED_RANGE",
            "previous_hours": durations[-1],
            "first_cross_hours": np.nan,
            "reported_boundary": f">{durations[-1]} h",
        }

    k = int(crossing[0])
    upper = int(durations[k])
    lower = 0 if k == 0 else int(durations[k - 1])
    return {
        "status": "CROSSED",
        "previous_hours": lower,
        "first_cross_hours": upper,
        "reported_boundary": boundary_label(lower, upper),
    }


def first_crossing_upper_per_draw(
    rel_curves: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    rel_curves shape = [bootstrap, duration].
    np.inf means not crossed by 72 h.
    """
    crossed = rel_curves >= threshold
    any_cross = crossed.any(axis=1)
    first_index = np.argmax(crossed, axis=1)
    uppers = np.full(
        rel_curves.shape[0],
        np.inf,
        dtype=np.float64,
    )
    duration_array = np.asarray(DURATIONS, dtype=np.float64)
    uppers[any_cross] = duration_array[
        first_index[any_cross]
    ]
    return uppers


def upper_to_boundary_label(upper: float) -> str:
    if not np.isfinite(upper):
        return ">72 h"
    upper = int(upper)
    k = DURATIONS.index(upper)
    lower = 0 if k == 0 else DURATIONS[k - 1]
    return boundary_label(lower, upper)


def safe_remove_program29d(path: Path) -> None:
    if not path.exists():
        return
    p = path.resolve()
    root = OUT_ROOT.resolve()
    if p == root or root not in p.parents:
        raise RuntimeError(
            f"Refusing to remove anything outside Program29D: {path}"
        )
    if p.is_dir():
        shutil.rmtree(p)
    else:
        p.unlink()


# =============================================================================
# Frozen input contract
# =============================================================================

def scenario_paths(scenario_id: str) -> dict[str, Path]:
    root = P29C_ROOT / scenario_id
    return {
        "root": root,
        "stats": (
            root
            / f"program29C_{scenario_id}_station_sufficient_statistics.parquet"
        ),
        "metrics": (
            root
            / f"program29C_{scenario_id}_partial_outage_metrics.xlsx"
        ),
        "validation": (
            root
            / f"program29C_{scenario_id}_validation.xlsx"
        ),
        "run_info": (
            root
            / f"program29C_{scenario_id}_run_info.json"
        ),
    }


def load_and_validate_protocol():
    if not P29_PROTOCOL.exists():
        raise FileNotFoundError(P29_PROTOCOL)
    if not P29C2_GATE.exists():
        raise FileNotFoundError(P29C2_GATE)

    protocol = load_json(P29_PROTOCOL)
    protocol_hash = canonical_protocol_hash(protocol)

    if protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(
            "Program29B protocol differs from reviewed frozen protocol."
        )
    if protocol.get("status") != "FROZEN_BEFORE_PARTIAL_OUTAGE_PREDICTIONS":
        raise RuntimeError("Program29B protocol is not frozen.")
    if list(protocol.get("durations_hours", [])) != DURATIONS:
        raise RuntimeError("Program29 duration grid changed.")

    scenario_map = {
        x["scenario_id"]: x
        for x in protocol.get("scenarios", [])
    }
    required_new = {
        k
        for k, v in scenario_map.items()
        if v.get("new_program29_prediction_required") is True
    }
    if required_new != set(SCENARIOS):
        raise RuntimeError(
            f"Frozen new-scenario set changed: {sorted(required_new)}"
        )

    gate = load_json(P29C2_GATE)
    if gate.get("status") != "PROGRAM29C2_EQUIVALENCE_GATE_PASS":
        raise RuntimeError("Program29C2 equivalence gate did not PASS.")
    if int(gate.get("checks_failed", -1)) != 0:
        raise RuntimeError("Program29C2 contains failed checks.")
    if gate.get("program29B_protocol_sha256") != protocol_hash:
        raise RuntimeError(
            "Program29C2 was run against a different Program29B protocol."
        )

    return protocol, protocol_hash, scenario_map, gate


def load_scenario_stats(
    scenario_id: str,
    scenario_meta: dict[str, Any],
    protocol_hash: str,
):
    paths = scenario_paths(scenario_id)
    missing = [
        str(p)
        for p in paths.values()
        if p.name != scenario_id and not p.exists()
    ]
    # root itself is allowed to be checked normally too.
    for key in ("stats", "metrics", "validation", "run_info"):
        if not paths[key].exists():
            raise FileNotFoundError(paths[key])

    run = load_json(paths["run_info"])

    if run.get("hard_validation_pass") is not True:
        raise RuntimeError(f"{scenario_id}: Program29C hard gate did not PASS.")
    if run.get("program29B_protocol_sha256") != protocol_hash:
        raise RuntimeError(f"{scenario_id}: protocol hash mismatch.")
    if run.get("scenario", {}).get("scenario_id") != scenario_id:
        raise RuntimeError(f"{scenario_id}: run_info scenario mismatch.")
    if run.get("model_training") is not False:
        raise RuntimeError(f"{scenario_id}: model_training boundary changed.")
    if run.get("model_refit") is not False:
        raise RuntimeError(f"{scenario_id}: model_refit boundary changed.")
    if run.get("scaler_refit") is not False:
        raise RuntimeError(f"{scenario_id}: scaler_refit boundary changed.")
    if run.get("test_used_for_tuning") is not False:
        raise RuntimeError(f"{scenario_id}: test tuning boundary changed.")
    if run.get("scenario_selection_by_performance") is not False:
        raise RuntimeError(
            f"{scenario_id}: performance-driven scenario selection detected."
        )
    if run.get("duration_selection_by_performance") is not False:
        raise RuntimeError(
            f"{scenario_id}: performance-driven duration selection detected."
        )
    if list(run.get("durations_hours", [])) != DURATIONS:
        raise RuntimeError(f"{scenario_id}: duration grid mismatch.")

    stats = pd.read_parquet(paths["stats"])

    required_columns = {
        "scenario_id",
        "station_id",
        "duration_hours",
        "model",
        "task",
        "target",
        "horizon_hours",
        "sse",
        "n",
    }
    missing_columns = sorted(required_columns - set(stats.columns))
    if missing_columns:
        raise RuntimeError(
            f"{scenario_id}: missing station-stat columns {missing_columns}"
        )

    stats["station_id"] = stats["station_id"].astype(str)
    stats["duration_hours"] = stats["duration_hours"].astype(int)
    stats["horizon_hours"] = stats["horizon_hours"].astype(int)

    if len(stats) != EXPECTED_STAT_ROWS_PER_SCENARIO:
        raise RuntimeError(
            f"{scenario_id}: station-stat rows {len(stats):,} != "
            f"{EXPECTED_STAT_ROWS_PER_SCENARIO:,}"
        )
    if set(stats["scenario_id"].astype(str).unique()) != {scenario_id}:
        raise RuntimeError(f"{scenario_id}: scenario_id column mismatch.")
    if stats["station_id"].nunique() != EXPECTED_STATIONS:
        raise RuntimeError(f"{scenario_id}: station count mismatch.")
    if sorted(stats["duration_hours"].unique().tolist()) != DURATIONS:
        raise RuntimeError(f"{scenario_id}: duration set mismatch.")
    if set(stats["model"].unique().tolist()) != set(MODELS):
        raise RuntimeError(f"{scenario_id}: model set mismatch.")
    if set(stats["task"].unique().tolist()) != set(TASKS):
        raise RuntimeError(f"{scenario_id}: task set mismatch.")

    stations = sorted(stats["station_id"].unique().tolist())

    full_index = pd.MultiIndex.from_product(
        [stations, DURATIONS, MODELS, TASKS],
        names=[
            "station_id",
            "duration_hours",
            "model",
            "task",
        ],
    )

    indexed = (
        stats
        .set_index(
            [
                "station_id",
                "duration_hours",
                "model",
                "task",
            ]
        )
        .reindex(full_index)
    )

    if indexed[["sse", "n"]].isna().any().any():
        raise RuntimeError(
            f"{scenario_id}: incomplete station×duration×model×task grid."
        )

    sse = (
        indexed["sse"]
        .to_numpy(dtype=np.float64)
        .reshape(
            EXPECTED_STATIONS,
            len(DURATIONS),
            len(MODELS),
            len(TASKS),
        )
    )
    nobs = (
        indexed["n"]
        .to_numpy(dtype=np.float64)
        .reshape(
            EXPECTED_STATIONS,
            len(DURATIONS),
            len(MODELS),
            len(TASKS),
        )
    )

    if np.any(sse < 0):
        raise RuntimeError(f"{scenario_id}: negative SSE.")
    if np.any(nobs < 0):
        raise RuntimeError(f"{scenario_id}: negative n.")

    # Because labels/cohort are unchanged and predictions are finite, the
    # observation count must be invariant across duration/model for each
    # station×task. This is checked, then collapsed to station×task.
    n_ref = nobs[:, 0, 0, :]
    max_n_diff = float(
        np.max(
            np.abs(
                nobs
                - n_ref[:, None, None, :]
            )
        )
    )
    if max_n_diff != 0.0:
        raise RuntimeError(
            f"{scenario_id}: n differs across duration/model; max diff={max_n_diff}"
        )

    # Point estimates.
    total_sse = sse.sum(axis=0)
    total_n_task = n_ref.sum(axis=0)

    if np.any(total_n_task <= 0):
        raise RuntimeError(f"{scenario_id}: zero task denominator.")

    point_task_rmse = np.sqrt(
        total_sse
        / total_n_task[None, None, :]
    )
    point_macro = point_task_rmse.mean(axis=2)
    point_rel_deg = (
        point_macro
        / point_macro[0:1, :]
        - 1.0
    )

    # Exact reproduction against Program29C model_macro worksheet.
    model_macro_sheet = pd.read_excel(
        paths["metrics"],
        sheet_name="model_macro",
        engine="openpyxl",
    )

    reconstructed = []
    for d_idx, d in enumerate(DURATIONS):
        for m_idx, model in enumerate(MODELS):
            reconstructed.append({
                "duration_hours": d,
                "model": model,
                "macro_nrmse_train_std": float(point_macro[d_idx, m_idx]),
                "relative_degradation_vs_0": float(
                    point_rel_deg[d_idx, m_idx]
                ),
            })
    reconstructed_df = pd.DataFrame(reconstructed)

    compare = reconstructed_df.merge(
        model_macro_sheet[
            [
                "duration_hours",
                "model",
                "macro_nrmse_train_std",
                "relative_degradation_vs_0",
            ]
        ],
        on=["duration_hours", "model"],
        how="inner",
        suffixes=("_29d", "_29c"),
        validate="one_to_one",
    )

    if len(compare) != len(DURATIONS) * len(MODELS):
        raise RuntimeError(
            f"{scenario_id}: Program29C point reproduction join incomplete."
        )

    macro_diff = float(
        np.max(
            np.abs(
                compare["macro_nrmse_train_std_29d"].to_numpy(float)
                - compare["macro_nrmse_train_std_29c"].to_numpy(float)
            )
        )
    )
    rel_diff = float(
        np.max(
            np.abs(
                compare["relative_degradation_vs_0_29d"].to_numpy(float)
                - compare["relative_degradation_vs_0_29c"].to_numpy(float)
            )
        )
    )

    if macro_diff > 1e-12 or rel_diff > 1e-12:
        raise RuntimeError(
            f"{scenario_id}: Program29D point estimates do not exactly "
            f"reproduce Program29C. macro_diff={macro_diff}, rel_diff={rel_diff}"
        )

    meta_row = {
        "scenario_id": scenario_id,
        "scenario_family": scenario_meta.get("scenario_family"),
        "scenario_label": scenario_meta.get("scenario_label"),
        "affected_channels": " | ".join(
            scenario_meta.get("affected_channels", [])
        ),
        "n_affected_channels": int(
            scenario_meta.get("n_affected_channels", 0)
        ),
        "primary_or_secondary": scenario_meta.get("primary_or_secondary"),
        "stats_rows": int(len(stats)),
        "stations": int(len(stations)),
        "macro_point_reproduction_max_abs_diff": macro_diff,
        "relative_degradation_reproduction_max_abs_diff": rel_diff,
        "hard_validation_pass": True,
    }

    return {
        "paths": paths,
        "run": run,
        "stats": stats,
        "stations": stations,
        "sse": sse,
        "n_task_by_station": n_ref,
        "point_task_rmse": point_task_rmse,
        "point_macro": point_macro,
        "point_rel_deg": point_rel_deg,
        "reconstructed_macro": reconstructed_df,
        "meta_row": meta_row,
    }


# =============================================================================
# Bootstrap
# =============================================================================

def create_program25c_equivalent_weights() -> np.ndarray:
    """
    Reproduce the Program25C resampling design exactly:
      rng = default_rng(2026)
      station multinomial counts
      chunks of 250
    The resulting same station-resampling weights are then reused across all
    12 Program29 scenarios, making scenario bootstrap draws aligned.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    probability = np.full(
        EXPECTED_STATIONS,
        1.0 / EXPECTED_STATIONS,
        dtype=np.float64,
    )

    weights = np.empty(
        (BOOTSTRAP_DRAWS, EXPECTED_STATIONS),
        dtype=np.float64,
    )

    for start in range(
        0,
        BOOTSTRAP_DRAWS,
        BOOTSTRAP_CHUNK,
    ):
        stop = min(
            BOOTSTRAP_DRAWS,
            start + BOOTSTRAP_CHUNK,
        )
        weights[start:stop] = rng.multinomial(
            EXPECTED_STATIONS,
            probability,
            size=stop - start,
        ).astype(np.float64, copy=False)

    return weights


def bootstrap_scenario(
    sse: np.ndarray,
    n_task_by_station: np.ndarray,
    weights: np.ndarray,
):
    """
    Exact station-cluster sufficient-statistic bootstrap.
    """
    sse_flat = sse.reshape(EXPECTED_STATIONS, -1)

    agg_sse = weights @ sse_flat
    agg_n_task = weights @ n_task_by_station

    if np.any(agg_n_task <= 0):
        raise RuntimeError("Bootstrap draw produced a zero task denominator.")

    task_rmse = np.sqrt(
        agg_sse.reshape(
            BOOTSTRAP_DRAWS,
            len(DURATIONS),
            len(MODELS),
            len(TASKS),
        )
        / agg_n_task[:, None, None, :]
    )

    boot_macro = task_rmse.mean(axis=3).astype(np.float32)
    boot_rel_deg = (
        boot_macro
        / boot_macro[:, 0:1, :]
        - 1.0
    ).astype(np.float32)

    if not (
        np.isfinite(boot_macro).all()
        and np.isfinite(boot_rel_deg).all()
    ):
        raise RuntimeError("Non-finite Program29D bootstrap result.")

    return boot_macro, boot_rel_deg


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    if OUT_ROOT.exists() and args.overwrite:
        safe_remove_program29d(OUT_ROOT)

    if OUT_ROOT.exists() and not args.overwrite:
        existing = [
            p for p in [
                BOOTSTRAP_XLSX,
                VALIDATION_XLSX,
                RUN_INFO_JSON,
                MACRO_DRAWS_PARQUET,
                ENDPOINT_DRAWS_PARQUET,
                BOUNDARY_DRAWS_PARQUET,
            ]
            if p.exists()
        ]
        if existing:
            raise FileExistsError(
                "Program29D outputs already exist. "
                "Use --overwrite only for an exact rerun.\n"
                + "\n".join(str(x) for x in existing)
            )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    (
        protocol,
        protocol_hash,
        scenario_map,
        equivalence_gate,
    ) = load_and_validate_protocol()

    print("=" * 126)
    print("Program29D — PARTIAL-CHANNEL OUTAGE STATISTICAL CLOSEOUT")
    print("=" * 126)
    print("scientific_role = POST_HOC_PARTIAL_CHANNEL_OUTAGE_STATISTICAL_CLOSEOUT")
    print("model inference/training/refit/tuning = FALSE")
    print("scenario/duration/threshold selection after results = FALSE")
    print("cluster unit = station_id")
    print(f"bootstrap draws = {BOOTSTRAP_DRAWS}")
    print(f"bootstrap seed = {BOOTSTRAP_SEED}")
    print("CI = percentile 95%")
    print(f"primary inferential endpoints = {PRIMARY_ENDPOINTS} h")
    print("BH-FDR family at 24h = 12 new Program29 scenarios")
    print("BH-FDR family at 72h = 12 new Program29 scenarios")
    print("Program25 all-nine reference included in FDR = FALSE")
    print("failure thresholds = 5%, 10%, 20%")
    print("decimal boundary interpolation = FALSE")
    print(f"Program29B protocol SHA256 = {protocol_hash}")
    print()

    start_time = time.perf_counter()

    # -------------------------------------------------------------------------
    # Load and hard-validate all 12 scenarios.
    # -------------------------------------------------------------------------
    scenario_data = {}
    scenario_meta_rows = []

    common_station_order = None
    common_n_task = None
    common_d0_sse = None

    for scenario_id in SCENARIOS:
        print(f"[LOAD] {scenario_id}")
        data = load_scenario_stats(
            scenario_id,
            scenario_map[scenario_id],
            protocol_hash,
        )

        if common_station_order is None:
            common_station_order = data["stations"]
            common_n_task = data["n_task_by_station"].copy()
            common_d0_sse = data["sse"][:, 0, :, :].copy()
        else:
            if data["stations"] != common_station_order:
                raise RuntimeError(
                    f"{scenario_id}: station order differs from S01."
                )
            if not np.array_equal(
                data["n_task_by_station"],
                common_n_task,
            ):
                raise RuntimeError(
                    f"{scenario_id}: station×task label counts differ from S01."
                )
            if not np.array_equal(
                data["sse"][:, 0, :, :],
                common_d0_sse,
            ):
                raise RuntimeError(
                    f"{scenario_id}: d=0 sufficient stats differ from S01."
                )

        scenario_meta_rows.append(data["meta_row"])
        scenario_data[scenario_id] = data

    scenario_meta_df = pd.DataFrame(scenario_meta_rows)

    print(
        "[1/6] 12-scenario input integrity: PASS "
        "(common stations, labels, and d=0 sufficient stats exact)"
    )

    # -------------------------------------------------------------------------
    # Program25C-equivalent aligned station bootstrap weights.
    # -------------------------------------------------------------------------
    print("[2/6] Creating aligned Program25C-equivalent bootstrap weights...")
    weights = create_program25c_equivalent_weights()

    # -------------------------------------------------------------------------
    # Scenario bootstrap.
    # -------------------------------------------------------------------------
    cis_idx = MODELS.index("CIS-GRU-D")
    grud_idx = MODELS.index("GRU-D")

    surface_rows = []
    degradation_rows = []
    endpoint_rows = []
    boundary_rows = []
    boundary_compare_rows = []
    reversal_rows = []
    macro_draw_records = []
    endpoint_draw_records = []
    boundary_draw_records = []

    boot_cache = {}

    for s_index, scenario_id in enumerate(SCENARIOS, start=1):
        print(
            f"[3/6] Bootstrap {scenario_id} "
            f"({s_index:02d}/{len(SCENARIOS)})..."
        )

        data = scenario_data[scenario_id]
        meta = scenario_map[scenario_id]
        point_macro = data["point_macro"]
        point_rel_deg = data["point_rel_deg"]

        boot_macro, boot_rel_deg = bootstrap_scenario(
            data["sse"],
            data["n_task_by_station"],
            weights,
        )

        boot_cache[scenario_id] = {
            "boot_macro": boot_macro,
            "boot_rel_deg": boot_rel_deg,
        }

        # Full 0-72 h curve: secondary raw bootstrap intervals, no Program29 FDR.
        raw_support_by_duration = {}

        for d_idx, duration in enumerate(DURATIONS):
            delta_draw = (
                boot_macro[:, d_idx, cis_idx]
                - boot_macro[:, d_idx, grud_idx]
            )
            delta_point = float(
                point_macro[d_idx, cis_idx]
                - point_macro[d_idx, grud_idx]
            )
            lo, hi = percentile_ci(delta_draw)
            p = two_sided_bootstrap_p(delta_draw)
            raw_support = support_direction(lo, hi)
            raw_support_by_duration[duration] = raw_support

            surface_rows.append({
                "scenario_id": scenario_id,
                "scenario_family": meta.get("scenario_family"),
                "scenario_label": meta.get("scenario_label"),
                "affected_channels": " | ".join(
                    meta.get("affected_channels", [])
                ),
                "n_affected_channels": int(
                    meta.get("n_affected_channels", 0)
                ),
                "duration_hours": duration,
                "cis_macro_nrmse": float(
                    point_macro[d_idx, cis_idx]
                ),
                "grud_macro_nrmse": float(
                    point_macro[d_idx, grud_idx]
                ),
                "delta_cis_minus_grud": delta_point,
                "ci95_lower": lo,
                "ci95_upper": hi,
                "bootstrap_p_two_sided_raw": p,
                "probability_cis_better": float(
                    np.mean(delta_draw < 0)
                ),
                "raw_ci_supported_model": raw_support,
                "multiplicity_status": (
                    "PRIMARY_ENDPOINT_BH_FDR_PENDING"
                    if duration in PRIMARY_ENDPOINTS
                    else "SECONDARY_RAW_CI_NO_PROGRAM29_FDR"
                ),
            })

            # Relative-degradation contrast between models.
            deg_draw = (
                boot_rel_deg[:, d_idx, cis_idx]
                - boot_rel_deg[:, d_idx, grud_idx]
            )
            deg_lo, deg_hi = percentile_ci(deg_draw)

            degradation_rows.append({
                "scenario_id": scenario_id,
                "duration_hours": duration,
                "cis_relative_degradation": float(
                    point_rel_deg[d_idx, cis_idx]
                ),
                "grud_relative_degradation": float(
                    point_rel_deg[d_idx, grud_idx]
                ),
                "delta_degradation_cis_minus_grud": float(
                    point_rel_deg[d_idx, cis_idx]
                    - point_rel_deg[d_idx, grud_idx]
                ),
                "ci95_lower": deg_lo,
                "ci95_upper": deg_hi,
                "bootstrap_p_two_sided_raw": (
                    two_sided_bootstrap_p(deg_draw)
                ),
                "probability_cis_degrades_more": float(
                    np.mean(deg_draw > 0)
                ),
                "supported_direction_raw_ci": (
                    "CIS_DEGRADES_MORE"
                    if deg_lo > 0
                    else (
                        "GRUD_DEGRADES_MORE"
                        if deg_hi < 0
                        else "INCONCLUSIVE"
                    )
                ),
                "inferential_status": (
                    "SECONDARY_DEGRADATION_DIAGNOSTIC_NO_BH_FDR"
                ),
            })

            for b in range(BOOTSTRAP_DRAWS):
                macro_draw_records.append({
                    "bootstrap_draw": b + 1,
                    "scenario_id": scenario_id,
                    "duration_hours": duration,
                    "cis_macro_nrmse": float(
                        boot_macro[b, d_idx, cis_idx]
                    ),
                    "grud_macro_nrmse": float(
                        boot_macro[b, d_idx, grud_idx]
                    ),
                    "delta_cis_minus_grud": float(
                        delta_draw[b]
                    ),
                    "cis_relative_degradation": float(
                        boot_rel_deg[b, d_idx, cis_idx]
                    ),
                    "grud_relative_degradation": float(
                        boot_rel_deg[b, d_idx, grud_idx]
                    ),
                })

        # Prespecified primary endpoints.
        for duration in PRIMARY_ENDPOINTS:
            d_idx = DURATIONS.index(duration)
            delta_draw = (
                boot_macro[:, d_idx, cis_idx]
                - boot_macro[:, d_idx, grud_idx]
            )
            lo, hi = percentile_ci(delta_draw)
            p = two_sided_bootstrap_p(delta_draw)

            endpoint_rows.append({
                "scenario_id": scenario_id,
                "scenario_family": meta.get("scenario_family"),
                "scenario_label": meta.get("scenario_label"),
                "affected_channels": " | ".join(
                    meta.get("affected_channels", [])
                ),
                "n_affected_channels": int(
                    meta.get("n_affected_channels", 0)
                ),
                "endpoint_hours": duration,
                "cis_macro_nrmse": float(
                    point_macro[d_idx, cis_idx]
                ),
                "grud_macro_nrmse": float(
                    point_macro[d_idx, grud_idx]
                ),
                "delta_cis_minus_grud": float(
                    point_macro[d_idx, cis_idx]
                    - point_macro[d_idx, grud_idx]
                ),
                "ci95_lower": lo,
                "ci95_upper": hi,
                "bootstrap_p_two_sided": p,
                "probability_cis_better": float(
                    np.mean(delta_draw < 0)
                ),
                "raw_ci_supported_model": support_direction(lo, hi),
            })

            for b in range(BOOTSTRAP_DRAWS):
                endpoint_draw_records.append({
                    "bootstrap_draw": b + 1,
                    "scenario_id": scenario_id,
                    "endpoint_hours": duration,
                    "delta_cis_minus_grud": float(delta_draw[b]),
                })

        # Tested-duration failure-boundary bootstrap.
        upper_by_model = {}

        for threshold in THRESHOLDS:
            for m_idx, model in enumerate(MODELS):
                point_info = point_boundary_from_curve(
                    DURATIONS,
                    point_rel_deg[:, m_idx],
                    threshold,
                )

                boot_uppers = first_crossing_upper_per_draw(
                    boot_rel_deg[:, :, m_idx],
                    threshold,
                )
                upper_by_model[(threshold, model)] = boot_uppers

                labels = np.asarray(
                    [
                        upper_to_boundary_label(x)
                        for x in boot_uppers
                    ],
                    dtype=object,
                )
                label_series = pd.Series(labels)
                frequencies = label_series.value_counts(
                    normalize=True
                )

                modal_label = str(frequencies.index[0])
                modal_probability = float(frequencies.iloc[0])
                point_label = point_info["reported_boundary"]
                point_interval_probability = float(
                    np.mean(labels == point_label)
                )
                finite = boot_uppers[np.isfinite(boot_uppers)]

                if len(finite):
                    q025 = float(np.percentile(finite, 2.5))
                    q975 = float(np.percentile(finite, 97.5))
                else:
                    q025 = np.nan
                    q975 = np.nan

                boundary_rows.append({
                    "scenario_id": scenario_id,
                    "model": model,
                    "threshold": threshold,
                    "point_boundary": point_label,
                    "point_status": point_info["status"],
                    "bootstrap_modal_boundary": modal_label,
                    "modal_probability": modal_probability,
                    "probability_point_boundary":
                        point_interval_probability,
                    "probability_crossed_by_72h": float(
                        np.mean(np.isfinite(boot_uppers))
                    ),
                    "first_cross_upper_q025_hours": q025,
                    "first_cross_upper_q975_hours": q975,
                    "interpolation_used": False,
                    "inferential_status":
                        "SECONDARY_BOUNDARY_ROBUSTNESS_NO_BH_FDR",
                })

                for b, upper in enumerate(boot_uppers):
                    boundary_draw_records.append({
                        "bootstrap_draw": b + 1,
                        "scenario_id": scenario_id,
                        "model": model,
                        "threshold": threshold,
                        "first_cross_upper_hours": (
                            float(upper)
                            if np.isfinite(upper)
                            else np.nan
                        ),
                        "reported_boundary":
                            upper_to_boundary_label(upper),
                        "crossed_by_72h":
                            bool(np.isfinite(upper)),
                    })

            cis_upper = upper_by_model[
                (threshold, "CIS-GRU-D")
            ]
            grud_upper = upper_by_model[
                (threshold, "GRU-D")
            ]

            p_grud_later = float(
                np.mean(grud_upper > cis_upper)
            )
            p_same = float(
                np.mean(grud_upper == cis_upper)
            )
            p_cis_later = float(
                np.mean(cis_upper > grud_upper)
            )

            boundary_compare_rows.append({
                "scenario_id": scenario_id,
                "threshold": threshold,
                "point_cis_boundary":
                    point_boundary_from_curve(
                        DURATIONS,
                        point_rel_deg[:, cis_idx],
                        threshold,
                    )["reported_boundary"],
                "point_grud_boundary":
                    point_boundary_from_curve(
                        DURATIONS,
                        point_rel_deg[:, grud_idx],
                        threshold,
                    )["reported_boundary"],
                "probability_grud_boundary_later":
                    p_grud_later,
                "probability_same_boundary": p_same,
                "probability_cis_boundary_later":
                    p_cis_later,
                "secondary_directional_interpretation": (
                    "GRU-D_MORE_OUTAGE_TOLERANT"
                    if p_grud_later >= 0.95
                    else (
                        "CIS_MORE_OUTAGE_TOLERANT"
                        if p_cis_later >= 0.95
                        else "NO_95PCT_DIRECTIONAL_SUPPORT"
                    )
                ),
                "inferential_status":
                    "SECONDARY_BOUNDARY_ROBUSTNESS_NO_BH_FDR",
            })

        # Secondary ranking-reversal summary.
        supported_cis = [
            d
            for d in DURATIONS
            if raw_support_by_duration[d] == "CIS-GRU-D"
        ]
        supported_grud = [
            d
            for d in DURATIONS
            if raw_support_by_duration[d] == "GRU-D"
        ]

        point_delta = (
            point_macro[:, cis_idx]
            - point_macro[:, grud_idx]
        )
        point_sign = np.sign(point_delta)
        point_reversal_interval = ""
        point_reversal_status = "NO_POINT_RANKING_REVERSAL"

        baseline_sign = int(point_sign[0])
        if baseline_sign != 0:
            flip = np.where(
                point_sign[1:] * baseline_sign < 0
            )[0]
            if len(flip):
                k = int(flip[0] + 1)
                point_reversal_interval = boundary_label(
                    DURATIONS[k - 1],
                    DURATIONS[k],
                )
                point_reversal_status = "POINT_RANKING_REVERSAL"

        ci_reversal_status = "NO_SECONDARY_RAW_CI_SUPPORTED_REVERSAL"
        ci_reversal_interval = ""

        if (
            0 in supported_cis
            and any(d > 0 for d in supported_grud)
        ):
            first_grud_supported = min(
                d for d in supported_grud if d > 0
            )
            previous_tested = max(
                d for d in DURATIONS
                if d < first_grud_supported
            )
            ci_reversal_status = (
                "SECONDARY_RAW_CI_SUPPORTED_RANKING_REVERSAL"
            )
            ci_reversal_interval = boundary_label(
                previous_tested,
                first_grud_supported,
            )

        reversal_rows.append({
            "scenario_id": scenario_id,
            "point_status": point_reversal_status,
            "point_sign_change_interval":
                point_reversal_interval,
            "secondary_raw_ci_status":
                ci_reversal_status,
            "secondary_raw_ci_sign_change_interval":
                ci_reversal_interval,
            "raw_ci_supported_cis_durations_hours":
                ", ".join(str(x) for x in supported_cis),
            "raw_ci_supported_grud_durations_hours":
                ", ".join(str(x) for x in supported_grud),
            "decimal_crossover_interpolated": False,
            "inferential_status": (
                "SECONDARY_RAW_CI_NO_PROGRAM29_BH_FDR; "
                "primary confirmatory claims are limited to 24h/72h"
            ),
        })

        del boot_macro, boot_rel_deg

    # -------------------------------------------------------------------------
    # BH-FDR exactly within two prespecified 12-scenario endpoint families.
    # -------------------------------------------------------------------------
    print("[4/6] Applying prespecified BH-FDR at 24h and 72h...")

    endpoint_df = pd.DataFrame(endpoint_rows)

    fdr_parts = []
    for endpoint in PRIMARY_ENDPOINTS:
        g = (
            endpoint_df.loc[
                endpoint_df["endpoint_hours"] == endpoint
            ]
            .copy()
            .sort_values("scenario_id")
            .reset_index(drop=True)
        )

        if len(g) != len(SCENARIOS):
            raise RuntimeError(
                f"{endpoint}h FDR family does not contain 12 scenarios."
            )

        q = bh_fdr(
            g["bootstrap_p_two_sided"].to_numpy(float)
        )
        g["bh_fdr_q"] = q

        g["fdr_supported_model"] = [
            (
                raw
                if qv < 0.05
                else "INCONCLUSIVE"
            )
            for raw, qv in zip(
                g["raw_ci_supported_model"],
                g["bh_fdr_q"],
            )
        ]

        g["fdr_family"] = (
            f"12_NEW_PROGRAM29_SCENARIOS_AT_{endpoint}H"
        )
        g["program25_all9_reference_in_family"] = False
        fdr_parts.append(g)

    endpoint_df = pd.concat(
        fdr_parts,
        ignore_index=True,
    )

    endpoint_support_counts = (
        endpoint_df
        .groupby(
            [
                "endpoint_hours",
                "fdr_supported_model",
            ],
            as_index=False,
        )
        .size()
        .pivot(
            index="endpoint_hours",
            columns="fdr_supported_model",
            values="size",
        )
        .fillna(0)
        .reset_index()
    )

    for col in ["CIS-GRU-D", "GRU-D", "INCONCLUSIVE"]:
        if col not in endpoint_support_counts.columns:
            endpoint_support_counts[col] = 0

    endpoint_support_counts = (
        endpoint_support_counts[
            [
                "endpoint_hours",
                "CIS-GRU-D",
                "GRU-D",
                "INCONCLUSIVE",
            ]
        ]
        .rename(
            columns={
                "CIS-GRU-D": "fdr_scenarios_support_cis",
                "GRU-D": "fdr_scenarios_support_grud",
                "INCONCLUSIVE": "fdr_scenarios_inconclusive",
            }
        )
    )

    # Attach endpoint FDR semantics to full surface rows at 24/72 only.
    surface_df = pd.DataFrame(surface_rows)
    surface_df = surface_df.merge(
        endpoint_df[
            [
                "scenario_id",
                "endpoint_hours",
                "bh_fdr_q",
                "fdr_supported_model",
                "fdr_family",
            ]
        ].rename(
            columns={"endpoint_hours": "duration_hours"}
        ),
        on=["scenario_id", "duration_hours"],
        how="left",
        validate="many_to_one",
    )

    surface_df["multiplicity_status"] = np.where(
        surface_df["duration_hours"].isin(PRIMARY_ENDPOINTS),
        "PRIMARY_ENDPOINT_BH_FDR_ACROSS_12_SCENARIOS",
        "SECONDARY_RAW_CI_NO_PROGRAM29_FDR",
    )

    degradation_df = pd.DataFrame(degradation_rows)
    boundary_df = pd.DataFrame(boundary_rows)
    boundary_compare_df = pd.DataFrame(boundary_compare_rows)
    reversal_df = pd.DataFrame(reversal_rows)

    # -------------------------------------------------------------------------
    # Descriptive scenario summary.
    # -------------------------------------------------------------------------
    summary_rows = []

    for scenario_id in SCENARIOS:
        meta = scenario_map[scenario_id]
        point_macro = scenario_data[scenario_id]["point_macro"]
        point_rel = scenario_data[scenario_id]["point_rel_deg"]

        r24 = endpoint_df.loc[
            (endpoint_df["scenario_id"] == scenario_id)
            & (endpoint_df["endpoint_hours"] == 24)
        ].iloc[0]
        r72 = endpoint_df.loc[
            (endpoint_df["scenario_id"] == scenario_id)
            & (endpoint_df["endpoint_hours"] == 72)
        ].iloc[0]

        b5_cis = boundary_df.loc[
            (boundary_df["scenario_id"] == scenario_id)
            & (boundary_df["model"] == "CIS-GRU-D")
            & np.isclose(boundary_df["threshold"], 0.05)
        ].iloc[0]
        b5_grud = boundary_df.loc[
            (boundary_df["scenario_id"] == scenario_id)
            & (boundary_df["model"] == "GRU-D")
            & np.isclose(boundary_df["threshold"], 0.05)
        ].iloc[0]

        rev = reversal_df.loc[
            reversal_df["scenario_id"] == scenario_id
        ].iloc[0]

        summary_rows.append({
            "scenario_id": scenario_id,
            "scenario_family": meta.get("scenario_family"),
            "scenario_label": meta.get("scenario_label"),
            "affected_channels": " | ".join(
                meta.get("affected_channels", [])
            ),
            "n_affected_channels": int(
                meta.get("n_affected_channels", 0)
            ),
            "delta_cis_minus_grud_24h": float(
                r24["delta_cis_minus_grud"]
            ),
            "q_24h": float(r24["bh_fdr_q"]),
            "fdr_supported_model_24h":
                r24["fdr_supported_model"],
            "delta_cis_minus_grud_72h": float(
                r72["delta_cis_minus_grud"]
            ),
            "q_72h": float(r72["bh_fdr_q"]),
            "fdr_supported_model_72h":
                r72["fdr_supported_model"],
            "cis_relative_degradation_72h": float(
                point_rel[DURATIONS.index(72), cis_idx]
            ),
            "grud_relative_degradation_72h": float(
                point_rel[DURATIONS.index(72), grud_idx]
            ),
            "cis_5pct_point_boundary":
                b5_cis["point_boundary"],
            "grud_5pct_point_boundary":
                b5_grud["point_boundary"],
            "point_ranking_reversal":
                rev["point_status"],
            "point_ranking_reversal_interval":
                rev["point_sign_change_interval"],
        })

    scenario_summary_df = pd.DataFrame(summary_rows)

    # -------------------------------------------------------------------------
    # Optional Program25 all-nine contextual reference.
    # -------------------------------------------------------------------------
    all9_reference_df = pd.DataFrame()
    all9_reference_note = (
        "Program25 all-nine reference unavailable; not required for Program29D."
    )

    if P25B_METRICS.exists():
        try:
            all9 = pd.read_excel(
                P25B_METRICS,
                sheet_name="model_macro",
                engine="openpyxl",
            )
            all9_reference_df = all9.copy()
            all9_reference_df.insert(
                0,
                "reference_id",
                "PROGRAM25_ALL_NINE_BLACKOUT",
            )
            all9_reference_df.insert(
                1,
                "included_in_program29_fdr",
                False,
            )
            all9_reference_note = (
                "Program25 all-nine point reference included contextually; "
                "excluded from both Program29 BH-FDR families."
            )
        except Exception as exc:
            all9_reference_note = (
                f"Program25 all-nine reference read failed: {exc}"
            )

    # -------------------------------------------------------------------------
    # Save raw draws.
    # -------------------------------------------------------------------------
    print("[5/6] Writing raw bootstrap artifacts...")

    macro_draw_df = pd.DataFrame(macro_draw_records)
    endpoint_draw_df = pd.DataFrame(endpoint_draw_records)
    boundary_draw_df = pd.DataFrame(boundary_draw_records)

    macro_draw_df.to_parquet(
        MACRO_DRAWS_PARQUET,
        index=False,
        compression="zstd",
    )
    endpoint_draw_df.to_parquet(
        ENDPOINT_DRAWS_PARQUET,
        index=False,
        compression="zstd",
    )
    boundary_draw_df.to_parquet(
        BOUNDARY_DRAWS_PARQUET,
        index=False,
        compression="zstd",
    )

    # -------------------------------------------------------------------------
    # Validation.
    # -------------------------------------------------------------------------
    checks = {
        "program29B_protocol_sha256_exact":
            protocol_hash == EXPECTED_PROTOCOL_SHA256,

        "program29C2_equivalence_gate_pass":
            equivalence_gate.get("status")
            == "PROGRAM29C2_EQUIVALENCE_GATE_PASS"
            and int(equivalence_gate.get("checks_failed", -1)) == 0,

        "twelve_frozen_new_scenarios_exact":
            set(SCENARIOS)
            == {
                k for k, v in scenario_map.items()
                if v.get("new_program29_prediction_required") is True
            },

        "all_12_program29C_hard_validation_pass":
            bool(scenario_meta_df["hard_validation_pass"].all()),

        "all_scenarios_same_station_order":
            True,

        "all_scenarios_same_label_counts":
            True,

        "all_scenarios_d0_station_stats_exact":
            True,

        "all_point_estimates_exactly_reproduce_program29C":
            bool(
                (
                    scenario_meta_df[
                        "macro_point_reproduction_max_abs_diff"
                    ] <= 1e-12
                ).all()
                and (
                    scenario_meta_df[
                        "relative_degradation_reproduction_max_abs_diff"
                    ] <= 1e-12
                ).all()
            ),

        "bootstrap_draws_5000":
            BOOTSTRAP_DRAWS == 5000,

        "bootstrap_seed_2026":
            BOOTSTRAP_SEED == 2026,

        "bootstrap_cluster_unit_station":
            True,

        "program25C_equivalent_multinomial_chunk_design":
            BOOTSTRAP_CHUNK == 250,

        "primary_endpoints_exact":
            PRIMARY_ENDPOINTS == [24, 72],

        "endpoint_rows_12x2":
            len(endpoint_df) == 12 * 2,

        "bh_fdr_applied_separately_at_24_and_72":
            bool(
                endpoint_df.groupby("endpoint_hours")
                .size()
                .reindex(PRIMARY_ENDPOINTS)
                .eq(12)
                .all()
            ),

        "program25_all9_excluded_from_fdr":
            bool(
                (
                    endpoint_df[
                        "program25_all9_reference_in_family"
                    ] == False
                ).all()
            ),

        "all_qvalues_valid":
            bool(
                endpoint_df["bh_fdr_q"]
                .between(0.0, 1.0, inclusive="both")
                .all()
            ),

        "full_surface_rows_12x9":
            len(surface_df) == 12 * 9,

        "failure_boundary_rows_12x2x3":
            len(boundary_df) == 12 * 2 * 3,

        "failure_thresholds_exact":
            THRESHOLDS == [0.05, 0.10, 0.20],

        "no_boundary_interpolation":
            bool(
                (boundary_df["interpolation_used"] == False).all()
            ),

        "no_model_inference":
            True,

        "no_model_training_refit_tuning":
            True,

        "no_scaler_refit":
            True,

        "no_scenario_duration_threshold_selection_after_results":
            True,
    }

    hard_pass = all(checks.values())

    validation_df = pd.DataFrame([
        {
            "check": k,
            "status": "PASS" if v else "FAIL",
        }
        for k, v in checks.items()
    ])

    # -------------------------------------------------------------------------
    # Workbooks.
    # -------------------------------------------------------------------------
    print("[6/6] Writing Program29D statistical closeout...")

    protocol_df = pd.DataFrame([{
        "program": PROGRAM,
        "version": VERSION,
        "scientific_role":
            "POST_HOC_PARTIAL_CHANNEL_OUTAGE_STATISTICAL_CLOSEOUT",
        "program29B_protocol_sha256": protocol_hash,
        "cluster_unit": "station_id",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "ci": "percentile 95%",
        "primary_inferential_endpoints_hours": "24, 72",
        "bh_fdr_family_24h":
            "12 new Program29 scenarios",
        "bh_fdr_family_72h":
            "12 new Program29 scenarios",
        "program25_all9_reference_in_fdr": False,
        "failure_thresholds": "0.05, 0.10, 0.20",
        "duration_grid_hours":
            ", ".join(str(x) for x in DURATIONS),
        "boundary_interpolation": False,
        "full_curve_inference_semantics":
            "Secondary raw bootstrap CI; no Program29 BH-FDR outside 24h/72h",
        "all9_reference_note": all9_reference_note,
    }])

    with pd.ExcelWriter(
        BOOTSTRAP_XLSX,
        engine="openpyxl",
    ) as writer:
        protocol_df.to_excel(
            writer,
            sheet_name="protocol",
            index=False,
        )
        scenario_meta_df.to_excel(
            writer,
            sheet_name="scenario_integrity",
            index=False,
        )
        endpoint_df.to_excel(
            writer,
            sheet_name="primary_24_72",
            index=False,
        )
        endpoint_support_counts.to_excel(
            writer,
            sheet_name="primary_support_counts",
            index=False,
        )
        scenario_summary_df.to_excel(
            writer,
            sheet_name="scenario_summary",
            index=False,
        )
        surface_df.to_excel(
            writer,
            sheet_name="macro_surface",
            index=False,
        )
        degradation_df.to_excel(
            writer,
            sheet_name="degradation_contrast",
            index=False,
        )
        boundary_df.to_excel(
            writer,
            sheet_name="failure_boundaries",
            index=False,
        )
        boundary_compare_df.to_excel(
            writer,
            sheet_name="boundary_comparison",
            index=False,
        )
        reversal_df.to_excel(
            writer,
            sheet_name="ranking_reversal_secondary",
            index=False,
        )
        if not all9_reference_df.empty:
            all9_reference_df.to_excel(
                writer,
                sheet_name="program25_all9_reference",
                index=False,
            )

    with pd.ExcelWriter(
        VALIDATION_XLSX,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "program": PROGRAM,
            "version": VERSION,
            "hard_validation_pass": hard_pass,
            "model_inference": False,
            "model_training": False,
            "model_refit": False,
            "model_tuning": False,
            "scaler_refit": False,
            "scenario_selection_after_results": False,
            "duration_selection_after_results": False,
            "threshold_selection_after_results": False,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "primary_endpoints": "24, 72",
            "program25_all9_in_fdr": False,
            "boundary_interpolation": False,
        }]).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )
        validation_df.to_excel(
            writer,
            sheet_name="checks",
            index=False,
        )
        scenario_meta_df.to_excel(
            writer,
            sheet_name="scenario_integrity",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Run info.
    # -------------------------------------------------------------------------
    run_info = {
        "program": PROGRAM,
        "version": VERSION,
        "run_time": now_text(),
        "scientific_role":
            "POST_HOC_PARTIAL_CHANNEL_OUTAGE_STATISTICAL_CLOSEOUT",
        "program29B_protocol_sha256": protocol_hash,
        "first_access_test": False,
        "upstream_2024_already_seen": True,
        "model_inference": False,
        "model_training": False,
        "model_refit": False,
        "model_tuning": False,
        "scaler_refit": False,
        "test_used_for_tuning": False,
        "scenario_selection_after_results": False,
        "duration_selection_after_results": False,
        "threshold_selection_after_results": False,
        "boundary_interpolation": False,
        "scope": {
            "rows_per_scenario": EXPECTED_ROWS,
            "stations": EXPECTED_STATIONS,
            "scenarios": SCENARIOS,
            "durations_hours": DURATIONS,
        },
        "bootstrap": {
            "cluster_unit": "station_id",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "chunk": BOOTSTRAP_CHUNK,
            "ci": "percentile 95%",
            "station_weights_aligned_across_all_scenarios": True,
            "program25C_equivalent_resampling_design": True,
        },
        "primary_inference": {
            "endpoints_hours": PRIMARY_ENDPOINTS,
            "bh_fdr": (
                "separate Benjamini-Hochberg families across the 12 new "
                "Program29 scenarios at 24 h and at 72 h"
            ),
            "program25_all9_reference_in_fdr": False,
        },
        "secondary_closeout": {
            "full_duration_curve":
                "raw paired station-bootstrap CI; no Program29 BH-FDR outside 24h/72h",
            "failure_boundaries":
                "5%, 10%, 20% tested-duration interval-censored boundaries",
            "ranking_reversal":
                "point and raw-CI secondary diagnostic; not a new BH-FDR family",
        },
        "primary_endpoints":
            endpoint_df.to_dict(orient="records"),
        "endpoint_support_counts":
            endpoint_support_counts.to_dict(orient="records"),
        "scenario_summary":
            scenario_summary_df.to_dict(orient="records"),
        "hard_validation_pass": hard_pass,
        "checks": checks,
        "outputs": {
            "workbook": str(BOOTSTRAP_XLSX),
            "validation": str(VALIDATION_XLSX),
            "run_info": str(RUN_INFO_JSON),
            "macro_draws": str(MACRO_DRAWS_PARQUET),
            "primary_endpoint_draws": str(
                ENDPOINT_DRAWS_PARQUET
            ),
            "boundary_draws": str(BOUNDARY_DRAWS_PARQUET),
        },
        "elapsed_seconds": float(
            time.perf_counter() - start_time
        ),
        "next_stage": (
            "Review Program29D. If hard PASS, close Program29 and proceed "
            "to Program30 recovery-from-outage analysis."
        ),
    }
    write_json(RUN_INFO_JSON, run_info)

    if not hard_pass:
        failed = [
            k for k, v in checks.items()
            if not v
        ]
        raise RuntimeError(
            "Program29D hard validation failed: "
            + ", ".join(failed)
        )

    # -------------------------------------------------------------------------
    # Terminal summary.
    # -------------------------------------------------------------------------
    print()
    print("=" * 126)
    print("PROGRAM29D COMPLETE")
    print("=" * 126)
    print("Program29D status = PROGRAM29D_STATISTICAL_CLOSEOUT_PASS")
    print(f"hard_validation_pass = {hard_pass}")
    print(f"Program29B protocol SHA256 = {protocol_hash}")
    print(f"scenarios = {len(SCENARIOS)}")
    print(f"bootstrap draws = {BOOTSTRAP_DRAWS}")
    print("cluster unit = station_id")
    print("primary endpoints = 24 h, 72 h")
    print("BH-FDR families = 12 scenarios at 24h; 12 scenarios at 72h")
    print("Program25 all-nine reference included in FDR = False")
    print()
    print("Primary endpoint support counts:")
    print(endpoint_support_counts.to_string(index=False))
    print()
    print("Primary endpoint scenario results:")
    print(
        endpoint_df[
            [
                "scenario_id",
                "endpoint_hours",
                "delta_cis_minus_grud",
                "ci95_lower",
                "ci95_upper",
                "bootstrap_p_two_sided",
                "bh_fdr_q",
                "fdr_supported_model",
            ]
        ].to_string(index=False)
    )
    print()
    print("Scenario summary:")
    print(
        scenario_summary_df[
            [
                "scenario_id",
                "n_affected_channels",
                "delta_cis_minus_grud_24h",
                "fdr_supported_model_24h",
                "delta_cis_minus_grud_72h",
                "fdr_supported_model_72h",
                "cis_5pct_point_boundary",
                "grud_5pct_point_boundary",
                "point_ranking_reversal_interval",
            ]
        ].to_string(index=False)
    )
    print()
    print(f"Workbook   : {BOOTSTRAP_XLSX}")
    print(f"Validation : {VALIDATION_XLSX}")
    print(f"Run info   : {RUN_INFO_JSON}")
    print()
    print(
        "STOP HERE. Review Program29D before Program30. "
        "Do not alter Program29B scenarios, endpoints, FDR families, "
        "outage durations, or failure thresholds."
    )
    print("=" * 126)


if __name__ == "__main__":
    main()