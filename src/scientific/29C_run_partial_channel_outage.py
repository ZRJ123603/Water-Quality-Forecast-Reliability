# -*- coding: utf-8 -*-
"""
Program29C — Frozen partial-channel outage inference, one scenario per run

Scientific purpose
------------------
Evaluate the prespecified Program29B partial-channel outage scenarios on the
exact Program25A-R 2024 guard-evaluable cohort, using the already frozen
CIS-GRU-D and GRU-D ensembles.

This script is intentionally scenario-scoped:
    python 29C_run_partial_channel_outage.py --scenario S01

The 12 permitted new scenarios were frozen by Program29B BEFORE Program29
performance existed. This script refuses B00/R09 and any non-frozen scenario.

Key scientific safeguards
-------------------------
1) Reads and verifies the exact Program29B protocol SHA256.
2) Requires Program29C2 numerical equivalence gate PASS.
3) Verifies Program25B source SHA256 against the value frozen in Program29B.
4) Uses the exact Program25A-R common guard cohort (2,723,227 rows / 1,723 stations).
5) Reuses the Program25 duration grid exactly:
      0, 4, 8, 12, 16, 24, 32, 48, 72 h
6) d=0 scientific sufficient statistics are reused from the authoritative
   Program25B output; they are NOT regenerated per scenario.
7) A first-batch d=0 prediction reproduction gate is nevertheless run before
   stressed inference is accepted.
8) Partial stress uses the exact subset-aware operators validated by Program29C2.
9) No training, refit, scaler refit, calibration, model change, scenario change,
   duration selection, or performance-driven tuning is performed.
10) Existing Program01-28 / Program25 assets are read only.

Outputs
-------
Each scenario is isolated under:
  data/outputs/program29/partial_channel_outage/<scenario_id>/

The main scientific output is station sufficient statistics. Program29D will
perform the prespecified station-cluster bootstrap and BH-FDR closeout AFTER all
12 frozen scenarios are complete.

Interpretation
--------------
Controlled input-information stress sensitivity only.
Not a causal water-quality intervention and not a claim that grouped channels
share a common physical device.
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
import gc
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
import torch


# =============================================================================
# Program identity / paths
# =============================================================================

PROGRAM = "29C_run_partial_channel_outage.py"
VERSION = "program29C_v1.0_2026-08-14"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'

P25_SOURCE = _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
P29C2_SOURCE = _ems_code_root() / 'data/python/29C2_validate_partial_operator_equivalence.py'

P29_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program29B/program29B_frozen_partial_channel_outage_protocol.json'
)
P29C2_GATE = (
    _ems_work_root() / 'data/interim/audit/program29C2/program29C2_equivalence_gate.json'
)

P29_OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage'
)
P29_TEMP_ROOT = (
    _ems_work_root() / 'data/interim/program29/duckdb_temp'
)

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723
EXPECTED_DURATIONS = [0, 4, 8, 12, 16, 24, 32, 48, 72]
STRESSED_DURATIONS = [4, 8, 12, 16, 24, 32, 48, 72]
EXPECTED_SEEDS = [2026, 2027, 2028]
EXPECTED_CIS_PARAMS = 21_561
EXPECTED_GRUD_PARAMS = 17_761
EXPECTED_NEW_SCENARIOS = {
    "S01", "S02", "S03", "S04", "S05",
    "S06", "S07", "S08", "S09",
    "G01", "G02", "G03",
}


# =============================================================================
# Utilities
# =============================================================================

def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def import_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def safe_remove_within(path: Path, allowed_root: Path) -> None:
    """Delete only inside this new Program29 scenario namespace."""
    p = path.resolve()
    root = allowed_root.resolve()
    if p == root or root not in p.parents:
        raise RuntimeError(
            f"Refusing deletion outside Program29 scenario root: {path}"
        )
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scenario",
        required=True,
        help="Frozen Program29B scenario ID: S01-S09 or G01-G03.",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--memory-limit", default="3GB")
    p.add_argument(
        "--station-batch-size",
        type=int,
        default=16,
        help="Computational batching only; does not alter scientific scope.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Exact rerun of this same frozen scenario only.",
    )
    return p.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Frozen protocol / scenario contract
# =============================================================================

def load_frozen_scenario(scenario_id: str):
    if not P29_PROTOCOL.exists():
        raise FileNotFoundError(P29_PROTOCOL)
    if not P29C2_GATE.exists():
        raise FileNotFoundError(P29C2_GATE)
    if not P25_SOURCE.exists():
        raise FileNotFoundError(P25_SOURCE)
    if not P29C2_SOURCE.exists():
        raise FileNotFoundError(P29C2_SOURCE)

    protocol = load_json(P29_PROTOCOL)
    protocol_hash = canonical_protocol_hash(protocol)

    if protocol_hash != (
        "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897"
    ):
        raise RuntimeError(
            "Program29B protocol differs from the reviewed frozen protocol."
        )

    if protocol.get("status") != "FROZEN_BEFORE_PARTIAL_OUTAGE_PREDICTIONS":
        raise RuntimeError("Program29B protocol is not in frozen status.")

    if list(protocol.get("durations_hours", [])) != EXPECTED_DURATIONS:
        raise RuntimeError("Frozen Program29 duration grid changed.")

    if set(protocol.get("indicators", [])) != {
        "water_temperature",
        "ph",
        "dissolved_oxygen",
        "conductivity",
        "turbidity",
        "permanganate_index",
        "ammonia_nitrogen",
        "total_phosphorus",
        "total_nitrogen",
    }:
        raise RuntimeError("Frozen Program29 indicator set changed.")

    scenario_map = {
        x["scenario_id"]: x
        for x in protocol.get("scenarios", [])
    }

    if set(
        k for k, v in scenario_map.items()
        if v.get("new_program29_prediction_required") is True
    ) != EXPECTED_NEW_SCENARIOS:
        raise RuntimeError("Frozen Program29 new-scenario set changed.")

    scenario_id = scenario_id.upper().strip()
    if scenario_id not in EXPECTED_NEW_SCENARIOS:
        raise ValueError(
            f"Scenario {scenario_id!r} is not a permitted new frozen scenario. "
            "Use S01-S09 or G01-G03."
        )

    scenario = scenario_map[scenario_id]

    if scenario.get("new_program29_prediction_required") is not True:
        raise RuntimeError("Selected scenario is a reference, not a new Program29 run.")

    affected = list(scenario.get("affected_channels", []))
    if len(affected) != int(scenario.get("n_affected_channels", -1)):
        raise RuntimeError("Scenario affected-channel count mismatch.")
    if not affected:
        raise RuntimeError("New Program29 scenario must affect >=1 channel.")

    # Program25 source was hashed prospectively in Program29B.
    expected_p25_hash = (
        protocol.get("scope", {}).get("program25_source_sha256")
    )
    actual_p25_hash = sha256_file(P25_SOURCE)
    if expected_p25_hash != actual_p25_hash:
        raise RuntimeError(
            "Program25B source changed since Program29B freeze.\n"
            f"frozen={expected_p25_hash}\ncurrent={actual_p25_hash}"
        )

    gate = load_json(P29C2_GATE)
    if gate.get("status") != "PROGRAM29C2_EQUIVALENCE_GATE_PASS":
        raise RuntimeError("Program29C2 equivalence gate did not PASS.")
    if int(gate.get("checks_failed", -1)) != 0:
        raise RuntimeError("Program29C2 reports failed equivalence checks.")
    if gate.get("program29B_protocol_sha256") != protocol_hash:
        raise RuntimeError(
            "Program29C2 was not run against the current frozen Program29B protocol."
        )

    return protocol, protocol_hash, scenario, affected, gate


# =============================================================================
# Scenario-specific output helpers
# =============================================================================

def scenario_paths(scenario_id: str) -> dict[str, Path]:
    root = P29_OUT_ROOT / scenario_id
    return {
        "root": root,
        "batch_stats": root / "batch_station_stats",
        "batch_status": root / "batch_status",
        "temp": P29_TEMP_ROOT / scenario_id,
        "station_stats": root / f"program29C_{scenario_id}_station_sufficient_statistics.parquet",
        "metrics": root / f"program29C_{scenario_id}_partial_outage_metrics.xlsx",
        "validation": root / f"program29C_{scenario_id}_validation.xlsx",
        "run_info": root / f"program29C_{scenario_id}_run_info.json",
    }


def batch_paths(paths: dict[str, Path], scenario_id: str, batch_number: int):
    return (
        paths["batch_stats"]
        / f"program29C_{scenario_id}_station_stats_batch_{batch_number:03d}.parquet",
        paths["batch_status"]
        / f"program29C_{scenario_id}_batch_{batch_number:03d}.json",
    )


def completed_batch(
    *,
    paths: dict[str, Path],
    scenario_id: str,
    batch_number: int,
    station_ids: list[str],
    protocol_hash: str,
    affected: list[str],
):
    stats_path, status_path = batch_paths(paths, scenario_id, batch_number)
    if not (stats_path.exists() and status_path.exists()):
        return False, None

    try:
        status = load_json(status_path)
    except Exception:
        return False, None

    ok = (
        status.get("program_version") == VERSION
        and status.get("scenario_id") == scenario_id
        and status.get("protocol_sha256") == protocol_hash
        and status.get("complete") is True
        and int(status.get("batch_number", -1)) == batch_number
        and list(status.get("station_ids", [])) == station_ids
        and list(status.get("affected_channels", [])) == affected
        and list(status.get("stressed_durations_hours", [])) == STRESSED_DURATIONS
    )
    return bool(ok), status


# =============================================================================
# Descriptive ranking-reversal endpoint
# =============================================================================

def ranking_reversal_summary(macro_contrast: pd.DataFrame) -> pd.DataFrame:
    g = (
        macro_contrast[
            ["duration_hours", "delta_cis_minus_grud"]
        ]
        .sort_values("duration_hours")
        .reset_index(drop=True)
    )

    if g.empty:
        raise RuntimeError("Empty macro contrast.")

    baseline_delta = float(g.loc[0, "delta_cis_minus_grud"])
    baseline_sign = int(np.sign(baseline_delta))

    if baseline_sign == 0:
        return pd.DataFrame([{
            "status": "BASELINE_TIE",
            "baseline_delta_cis_minus_grud": baseline_delta,
            "lower_hours": np.nan,
            "upper_hours": np.nan,
            "reported_interval": "NOT_DEFINED_FROM_TIED_BASELINE",
        }])

    vals = g["delta_cis_minus_grud"].to_numpy(float)
    signs = np.sign(vals)

    idx = np.where(signs[1:] * baseline_sign < 0)[0]
    if len(idx) == 0:
        return pd.DataFrame([{
            "status": "NO_RANKING_REVERSAL_WITHIN_TESTED_RANGE",
            "baseline_delta_cis_minus_grud": baseline_delta,
            "lower_hours": 72,
            "upper_hours": np.nan,
            "reported_interval": "NOT_OBSERVED_0_TO_72H",
        }])

    k = int(idx[0] + 1)
    lower = int(g.loc[k - 1, "duration_hours"])
    upper = int(g.loc[k, "duration_hours"])

    return pd.DataFrame([{
        "status": "RANKING_REVERSAL_OBSERVED",
        "baseline_delta_cis_minus_grud": baseline_delta,
        "lower_hours": lower,
        "upper_hours": upper,
        "reported_interval": f"({lower},{upper}] h",
    }])


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    if args.resume and args.overwrite:
        raise ValueError("Use --resume OR --overwrite, not both.")
    if args.station_batch_size < 1:
        raise ValueError("station-batch-size must be >=1")

    (
        protocol,
        protocol_hash,
        scenario,
        affected,
        equivalence_gate,
    ) = load_frozen_scenario(args.scenario)

    scenario_id = str(scenario["scenario_id"])
    scenario_family = str(scenario["scenario_family"])
    scenario_label = str(scenario["scenario_label"])
    affected_text = " | ".join(affected)

    paths = scenario_paths(scenario_id)
    device = resolve_device(args.device)

    # Import exact source authorities.
    p25 = import_from_path(P25_SOURCE, f"program25b_for_{scenario_id}")
    p29c2 = import_from_path(P29C2_SOURCE, f"program29c2_for_{scenario_id}")

    # -------------------------------------------------------------------------
    # Program25 scientific authority checks.
    # -------------------------------------------------------------------------
    required_p25 = [
        p25.P25_PROTOCOL,
        p25.P25A_RUN,
        p25.P25_GUARD_AMENDMENT,
        p25.P25_GUARD_RUN,
        p25.COMMON_COHORT,
        p25.GRUD_CONFIG,
        p25.GRUD_INPUT_SCALER,
        p25.GRUD_CHECKPOINT_DIR,
        p25.GRUD_TEST_PRED,
        p25.GRUD_TEST_METRICS,
        p25.GRUD_TEST_RUN,
        p25.P23_PROTOCOL,
        p25.P23B_MANIFEST,
        p25.CIS_CHECKPOINT_DIR,
        p25.CIS_TEST_PRED,
        p25.CIS_TEST_METRICS,
        p25.CIS_TEST_RUN,
        p25.UNSCALED_STATE_ROOT,
        p25.TEST_STATE_ROOT,
        p25.PROGRAM17E_SOURCE,
        p25.PROGRAM17B_SOURCE,
        p25.STATION_STATS_OUT,
        p25.RUN_INFO_OUT,
    ]
    missing = [str(x) for x in required_p25 if not Path(x).exists()]
    if missing:
        raise FileNotFoundError(
            "Program29C missing required frozen authority:\n"
            + "\n".join(missing)
        )

    p25_run = p25.load_json(p25.RUN_INFO_OUT)
    if not bool(p25_run.get("hard_validation_pass")):
        raise RuntimeError("Authoritative Program25B did not pass.")
    if list(p25_run.get("durations_hours", [])) != EXPECTED_DURATIONS:
        raise RuntimeError("Authoritative Program25B duration grid changed.")

    p25_guard = p25.load_json(p25.P25_GUARD_AMENDMENT)
    amended_scope = p25_guard.get("amended_common_scope", {})
    if int(amended_scope.get("rows", -1)) != EXPECTED_ROWS:
        raise RuntimeError("Program25A-R row count changed.")
    if int(amended_scope.get("stations", -1)) != EXPECTED_STATIONS:
        raise RuntimeError("Program25A-R station count changed.")
    if p25_guard.get("all_durations_use_same_amended_scope") is not True:
        raise RuntimeError("Program25 common duration scope contract changed.")

    p23 = p25.load_json(p25.P23_PROTOCOL)
    p23b = p25.load_json(p25.P23B_MANIFEST)
    cis_run = p25.load_json(p25.CIS_TEST_RUN)
    grud_run = p25.load_json(p25.GRUD_TEST_RUN)
    grud_cfg = p25.load_json(p25.GRUD_CONFIG)
    input_scaler = p25.load_json(p25.GRUD_INPUT_SCALER)

    if not bool(cis_run.get("hard_validation_pass")):
        raise RuntimeError("Program23D did not pass.")
    if not bool(grud_run.get("hard_validation_pass")):
        raise RuntimeError("Program21G did not pass.")

    # -------------------------------------------------------------------------
    # Frozen Program17 state transform + exact 87-D CIS feature extraction.
    # -------------------------------------------------------------------------
    p17e = p25.import_module_from_path(
        p25.PROGRAM17E_SOURCE,
        f"program17e_for_{scenario_id}",
    )
    p17b_mod = p25.import_module_from_path(
        p25.PROGRAM17B_SOURCE,
        f"program17b_for_{scenario_id}",
    )
    p17_v12_source = p17b_mod.P17_V12_PATH
    if not p17_v12_source.exists():
        raise FileNotFoundError(p17_v12_source)

    p17 = p25.import_module_from_path(
        p17_v12_source,
        f"program17v12_for_{scenario_id}",
    )

    p17e.p17_inverse = p17.inverse_scaled_feature
    p17e.p17_scale = p17.scale_raw_feature
    p17e.p17_recompute_globals = p17.recompute_globals

    p17_bundle = p17.load_models("cpu")
    feature_names_96 = list(p17_bundle.feature_names)
    scaler_96 = p17_bundle.scaler

    if len(feature_names_96) != 96:
        raise RuntimeError("Frozen Program17 feature count != 96.")

    state_feature_order = list(
        p23b["tensor"]["feature_order"]
    )
    if len(state_feature_order) != 87:
        raise RuntimeError("Frozen CIS feature count != 87.")

    state_index_87 = []
    for name in state_feature_order:
        if name not in feature_names_96:
            raise RuntimeError(f"CIS feature missing from 96-D state: {name}")
        state_index_87.append(feature_names_96.index(name))

    ind_idx_96 = p17.indicator_indices(feature_names_96)
    state_fill_value = float(
        scaler_96.get("scaled_missing_fill_value", 0.0)
    )

    del p17_bundle
    gc.collect()

    # -------------------------------------------------------------------------
    # Frozen GRU-D scaler + models.
    # -------------------------------------------------------------------------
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
    if (
        np.any(~np.isfinite(input_std))
        or np.any(input_std <= 0)
    ):
        raise RuntimeError("Invalid frozen GRU-D input scaler.")

    grud_hidden = int(
        grud_cfg["model"]["hidden_size"]
        if "model" in grud_cfg
        and "hidden_size" in grud_cfg["model"]
        else grud_cfg.get("hidden_size", 64)
    )
    grud_dropout = float(
        grud_cfg["model"]["dropout"]
        if "model" in grud_cfg
        and "dropout" in grud_cfg["model"]
        else grud_cfg.get("dropout", 0.1)
    )

    grud_models = []
    for seed in EXPECTED_SEEDS:
        ckpt_path = (
            p25.GRUD_CHECKPOINT_DIR
            / f"grud_seed{seed}_best.pt"
        )
        ckpt = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=False,
        )
        model = p25.GRUD(
            hidden_size=grud_hidden,
            dropout=grud_dropout,
        ).to(device)
        model.load_state_dict(
            ckpt["model_state_dict"],
            strict=True,
        )
        model.eval()
        params = int(
            sum(x.numel() for x in model.parameters() if x.requires_grad)
        )
        if grud_hidden == 64 and params != EXPECTED_GRUD_PARAMS:
            raise RuntimeError(f"GRU-D parameter count changed: {params}")
        grud_models.append((seed, model))

    # -------------------------------------------------------------------------
    # Frozen CIS-GRU-D models.
    # -------------------------------------------------------------------------
    cis_train_cfg = p23["training_config"]
    cis_arch = p23["architecture"]

    cis_models = []
    for seed in EXPECTED_SEEDS:
        ckpt_path = (
            p25.CIS_CHECKPOINT_DIR
            / f"cis_grud_seed{seed}_best.pt"
        )
        ckpt = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=False,
        )
        model = p25.CISGRUD(
            hidden_size=int(cis_train_cfg["hidden_size"]),
            dropout=float(cis_train_cfg["dropout"]),
            per_indicator_state_dim=int(
                cis_arch["state_indicator_encoder"]["input_dim"]
            ),
            state_indicator_embed_dim=int(
                cis_arch["state_indicator_encoder"]["output_dim"]
            ),
            state_context_dim=int(
                cis_arch["state_context_encoder"]["output_dim"]
            ),
        ).to(device)
        model.load_state_dict(
            ckpt["model_state_dict"],
            strict=True,
        )
        model.eval()
        params = int(
            sum(x.numel() for x in model.parameters() if x.requires_grad)
        )
        if params != EXPECTED_CIS_PARAMS:
            raise RuntimeError(f"CIS parameter count changed: {params}")
        cis_models.append((seed, model))

    # -------------------------------------------------------------------------
    # Source files — identical to Program25.
    # -------------------------------------------------------------------------
    raw_files = []
    for year in (2022, 2023, 2024):
        files = sorted(
            (
                p25.UNSCALED_STATE_ROOT
                / f"decision_year={year}"
            ).rglob("*.parquet")
        )
        if len(files) != 12:
            raise RuntimeError(
                f"Expected 12 unscaled shards for {year}, got {len(files)}."
            )
        raw_files.extend(files)

    test_state_files = sorted(
        p25.TEST_STATE_ROOT.rglob("*.parquet")
    )
    if len(test_state_files) != 12:
        raise RuntimeError(
            f"Expected 12 TEST state shards, got {len(test_state_files)}."
        )

    # -------------------------------------------------------------------------
    # Output lifecycle — only the selected new Program29 scenario namespace.
    # -------------------------------------------------------------------------
    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["batch_stats"].mkdir(parents=True, exist_ok=True)
    paths["batch_status"].mkdir(parents=True, exist_ok=True)
    paths["temp"].mkdir(parents=True, exist_ok=True)

    final_outputs = [
        paths["station_stats"],
        paths["metrics"],
        paths["validation"],
        paths["run_info"],
    ]

    if args.overwrite:
        safe_remove_within(paths["batch_stats"], paths["root"])
        safe_remove_within(paths["batch_status"], paths["root"])
        for x in final_outputs:
            safe_remove_within(x, paths["root"])
        paths["batch_stats"].mkdir(parents=True, exist_ok=True)
        paths["batch_status"].mkdir(parents=True, exist_ok=True)

    if any(x.exists() for x in final_outputs) and not args.overwrite:
        raise FileExistsError(
            f"Final Program29C outputs already exist for {scenario_id}. "
            "Use --overwrite only for an exact frozen rerun."
        )

    if not args.resume:
        if (
            list(paths["batch_stats"].glob("*.parquet"))
            or list(paths["batch_status"].glob("*.json"))
        ):
            raise FileExistsError(
                f"Partial Program29C outputs exist for {scenario_id}. "
                "Use --resume or --overwrite."
            )

    # -------------------------------------------------------------------------
    # DuckDB / exact common cohort.
    # -------------------------------------------------------------------------
    con = duckdb.connect()
    con.execute(f"SET threads={max(1, int(args.threads))}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(paths['temp'])}'")

    cohort_summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS n,
            COUNT(DISTINCT sample_id) AS unique_samples,
            COUNT(DISTINCT station_id) AS stations,
            MIN(input_end) AS min_input_end,
            MAX(input_end) AS max_input_end
        FROM read_parquet('{qpath(p25.COMMON_COHORT)}')
        """
    ).fetchdf()

    if not (
        int(cohort_summary.loc[0, "n"]) == EXPECTED_ROWS
        and int(cohort_summary.loc[0, "unique_samples"]) == EXPECTED_ROWS
        and int(cohort_summary.loc[0, "stations"]) == EXPECTED_STATIONS
    ):
        raise RuntimeError("Exact Program25 common cohort contract changed.")

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT station_id
            FROM read_parquet('{qpath(p25.COMMON_COHORT)}')
            ORDER BY station_id
            """
        )
        .fetchdf()["station_id"]
        .tolist()
    )

    batch_size = int(args.station_batch_size)
    batch_count = math.ceil(len(stations) / batch_size)

    # -------------------------------------------------------------------------
    # SQL schemas, same authority as Program25B.
    # -------------------------------------------------------------------------
    raw_file_sql = ", ".join(
        f"'{qpath(x)}'" for x in raw_files
    )
    test_file_sql = ", ".join(
        f"'{qpath(x)}'" for x in test_state_files
    )

    raw_fields = ["station_id", "decision_time"]
    for ind in p25.INDICATORS:
        raw_fields.extend([
            f"{ind}__raw_causal_value",
            f"{ind}__update_flag",
            f"{ind}__source_missing_mask",
        ])
    raw_fields_sql = ",\n".join(f'"{x}"' for x in raw_fields)

    state_fields = [
        "station_id",
        "decision_time",
    ] + feature_names_96
    state_fields_sql = ",\n".join(f'"{x}"' for x in state_fields)

    sample_fields = [
        "sample_id",
        "station_id",
        "decision_time",
        "input_start",
        "input_end",
    ]
    for target in p25.TARGETS:
        for h in p25.HORIZONS:
            sample_fields.extend([
                f"{target}__label_scaled_{h}h",
                f"{target}__label_mask_{h}h",
            ])
    sample_fields_sql = ",\n".join(f'"{x}"' for x in sample_fields)

    raw_schema = set(
        con.execute(
            f"""
            DESCRIBE SELECT *
            FROM read_parquet(
                [{raw_file_sql}],
                hive_partitioning=true
            )
            LIMIT 0
            """
        ).fetchdf()["column_name"].astype(str)
    )
    state_schema = set(
        con.execute(
            f"""
            DESCRIBE SELECT *
            FROM read_parquet(
                [{test_file_sql}],
                hive_partitioning=true
            )
            LIMIT 0
            """
        ).fetchdf()["column_name"].astype(str)
    )

    if set(raw_fields) - raw_schema:
        raise RuntimeError(
            f"Raw fields missing: {sorted(set(raw_fields) - raw_schema)}"
        )
    if set(state_fields) - state_schema:
        raise RuntimeError(
            f"96-D state fields missing: {sorted(set(state_fields) - state_schema)}"
        )

    # -------------------------------------------------------------------------
    # Authoritative Program25 d=0 station stats.
    # -------------------------------------------------------------------------
    baseline_stats = con.execute(
        f"""
        SELECT *
        FROM read_parquet('{qpath(p25.STATION_STATS_OUT)}')
        WHERE duration_hours = 0
        """
    ).fetchdf()

    expected_baseline_rows = EXPECTED_STATIONS * 2 * len(p25.TASKS)
    if len(baseline_stats) != expected_baseline_rows:
        raise RuntimeError(
            f"Program25 d=0 baseline station-stat rows changed: "
            f"{len(baseline_stats)} != {expected_baseline_rows}"
        )
    if baseline_stats["station_id"].nunique() != EXPECTED_STATIONS:
        raise RuntimeError("Program25 d=0 baseline station count changed.")

    # -------------------------------------------------------------------------
    # Run header.
    # -------------------------------------------------------------------------
    print("=" * 128)
    print("Program29C — FROZEN PARTIAL-CHANNEL OUTAGE INFERENCE")
    print("=" * 128)
    print("scientific_role = POST_HOC_PARTIAL_CHANNEL_OUTAGE_SENSITIVITY")
    print(f"scenario_id = {scenario_id}")
    print(f"scenario_family = {scenario_family}")
    print(f"scenario_label = {scenario_label}")
    print(f"affected_channels = {affected_text}")
    print(f"n_affected_channels = {len(affected)}")
    print(f"Program29B protocol SHA256 = {protocol_hash}")
    print("Program29C2 equivalence gate = PASS")
    print("first_access_test = FALSE")
    print("model training/refit/tuning/change = FALSE")
    print("scenario/duration selection by performance = FALSE")
    print("d=0 scientific station stats = REUSED FROM AUTHORITATIVE PROGRAM25B")
    print(f"device = {device}")
    print(f"scope rows = {EXPECTED_ROWS:,}")
    print(f"scope stations = {EXPECTED_STATIONS:,}")
    print(f"station batches = {batch_count}")
    print(f"station batch size = {batch_size}")
    print(f"stressed durations = {STRESSED_DURATIONS} h")
    print()
    print(cohort_summary.to_string(index=False))

    total_start = time.perf_counter()
    first_batch_baseline_gate_audit = None

    # -------------------------------------------------------------------------
    # Station batches.
    # -------------------------------------------------------------------------
    for batch_idx in range(batch_count):
        batch_number = batch_idx + 1
        batch_stations = stations[
            batch_idx * batch_size:
            (batch_idx + 1) * batch_size
        ]
        station_ids = [str(x) for x in batch_stations]

        done, old_status = completed_batch(
            paths=paths,
            scenario_id=scenario_id,
            batch_number=batch_number,
            station_ids=station_ids,
            protocol_hash=protocol_hash,
            affected=affected,
        )

        if done and args.resume:
            if batch_number == 1:
                first_batch_baseline_gate_audit = old_status.get(
                    "first_batch_d0_prediction_reproduction_gate"
                )
                if not (
                    first_batch_baseline_gate_audit
                    and first_batch_baseline_gate_audit.get("pass")
                ):
                    raise RuntimeError(
                        "Reused batch 1 lacks a passed d=0 reproduction gate."
                    )

            print(
                f"{scenario_id} batch={batch_number:03d}/{batch_count:03d} "
                f"REUSE rows={int(old_status['sample_rows']):,}"
            )
            continue

        stats_path, status_path = batch_paths(
            paths, scenario_id, batch_number
        )
        safe_remove_within(stats_path, paths["root"])
        safe_remove_within(status_path, paths["root"])

        t_batch = time.perf_counter()

        station_sql = ", ".join(
            "'" + str(x).replace("'", "''") + "'"
            for x in batch_stations
        )

        samples = con.execute(
            f"""
            SELECT {sample_fields_sql}
            FROM read_parquet('{qpath(p25.COMMON_COHORT)}')
            WHERE station_id IN ({station_sql})
            ORDER BY station_id, input_end, sample_id
            """
        ).fetchdf()

        if samples.empty:
            raise RuntimeError(f"Empty sample batch {batch_number}.")

        for col in ("decision_time", "input_start", "input_end"):
            samples[col] = pd.to_datetime(samples[col])

        raw_state = con.execute(
            f"""
            SELECT {raw_fields_sql}
            FROM read_parquet(
                [{raw_file_sql}],
                hive_partitioning=true
            )
            WHERE station_id IN ({station_sql})
            ORDER BY station_id, decision_time
            """
        ).fetchdf()

        state_96_df = con.execute(
            f"""
            SELECT {state_fields_sql}
            FROM read_parquet(
                [{test_file_sql}],
                hive_partitioning=true
            )
            WHERE station_id IN ({station_sql})
            ORDER BY station_id, decision_time
            """
        ).fetchdf()

        if raw_state.empty or state_96_df.empty:
            raise RuntimeError(
                f"Empty state source in batch={batch_number}."
            )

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

        # Labels are frozen and unchanged across stress conditions.
        Y = np.empty((len(samples), 15), dtype=np.float32)
        Y_mask = np.empty((len(samples), 15), dtype=np.uint8)

        task_idx = 0
        for target in p25.TARGETS:
            for h in p25.HORIZONS:
                Y[:, task_idx] = (
                    pd.to_numeric(
                        samples[f"{target}__label_scaled_{h}h"],
                        errors="coerce",
                    )
                    .to_numpy(dtype=np.float32)
                )
                Y_mask[:, task_idx] = (
                    pd.to_numeric(
                        samples[f"{target}__label_mask_{h}h"],
                        errors="coerce",
                    )
                    .fillna(0)
                    .to_numpy(dtype=np.uint8)
                )
                task_idx += 1

        station_array = (
            samples["station_id"].astype(str).to_numpy()
        )

        # ---------------------------------------------------------------------
        # First-batch d=0 runtime reproduction gate.
        # Scientific d=0 stats still come from authoritative Program25B.
        # ---------------------------------------------------------------------
        if batch_number == 1:
            state0_96, _ = (
                p29c2.causal_trailing_block_outage_subset(
                    p17e=p17e,
                    x_ext=ext96,
                    outage_steps=0,
                    feature_names=feature_names_96,
                    scaler=scaler_96,
                    ind_idx=ind_idx_96,
                    affected_indicators=affected,
                )
            )
            S0 = state0_96[:, :, state_index_87].astype(
                np.float32, copy=False
            )

            X0, M0, D0, Xlast0, _ = (
                p29c2.fill_grud_inputs_for_duration_subset(
                    p25=p25,
                    samples=samples,
                    sample_groups=sample_groups,
                    event_registry=event_registry,
                    duration_hours=0,
                    input_mean=input_mean,
                    input_std=input_std,
                    affected_indicators=affected,
                )
            )

            pred_grud0 = p25.predict_grud_ensemble(
                grud_models,
                X0,
                M0,
                D0,
                Xlast0,
                device,
            )
            pred_cis0 = p25.predict_cis_ensemble(
                cis_models,
                X0,
                M0,
                D0,
                S0,
                Xlast0,
                device,
            )

            first_batch_baseline_gate_audit = (
                p25.first_batch_baseline_prediction_gate(
                    con,
                    samples,
                    pred_cis0,
                    pred_grud0,
                )
            )

            if not bool(first_batch_baseline_gate_audit.get("pass")):
                raise RuntimeError(
                    "Program29C first-batch d=0 reproduction gate failed."
                )

            del (
                state0_96, S0, X0, M0, D0, Xlast0,
                pred_grud0, pred_cis0,
            )
            gc.collect()

        stats_rows = []
        duration_audits = []

        # ---------------------------------------------------------------------
        # Frozen partial-channel stressed inference: d > 0 only.
        # ---------------------------------------------------------------------
        for duration in STRESSED_DURATIONS:
            t_duration = time.perf_counter()
            outage_steps = int(duration // p25.GRID_HOURS)

            state12_96, state_audit = (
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

            S = state12_96[:, :, state_index_87].astype(
                np.float32, copy=False
            )

            if S.shape != (len(samples), 12, 87):
                raise RuntimeError(
                    f"CIS state shape mismatch at duration={duration}."
                )

            (
                X,
                M,
                Delta,
                X_last0,
                grud_input_audit,
            ) = p29c2.fill_grud_inputs_for_duration_subset(
                p25=p25,
                samples=samples,
                sample_groups=sample_groups,
                event_registry=event_registry,
                duration_hours=duration,
                input_mean=input_mean,
                input_std=input_std,
                affected_indicators=affected,
            )

            if not (
                np.isfinite(X).all()
                and np.isfinite(Delta).all()
                and np.isfinite(X_last0).all()
                and np.isfinite(S).all()
            ):
                raise RuntimeError(
                    f"Non-finite stressed model input at duration={duration}."
                )
            if np.any(Delta < 0):
                raise RuntimeError(
                    f"Negative Delta at duration={duration}."
                )

            pred_grud = p25.predict_grud_ensemble(
                grud_models,
                X,
                M,
                Delta,
                X_last0,
                device,
            )
            pred_cis = p25.predict_cis_ensemble(
                cis_models,
                X,
                M,
                Delta,
                S,
                X_last0,
                device,
            )

            if not (
                np.isfinite(pred_grud).all()
                and np.isfinite(pred_cis).all()
            ):
                raise RuntimeError(
                    f"Non-finite prediction at duration={duration}."
                )

            rows_cis = p25.station_stats_rows(
                stations=station_array,
                y=Y,
                mask=Y_mask,
                pred=pred_cis,
                model="CIS-GRU-D",
                duration_hours=duration,
            )
            rows_grud = p25.station_stats_rows(
                stations=station_array,
                y=Y,
                mask=Y_mask,
                pred=pred_grud,
                model="GRU-D",
                duration_hours=duration,
            )

            for r in rows_cis:
                r.update({
                    "scenario_id": scenario_id,
                    "scenario_family": scenario_family,
                    "scenario_label": scenario_label,
                    "affected_channels": affected_text,
                    "n_affected_channels": len(affected),
                })
            for r in rows_grud:
                r.update({
                    "scenario_id": scenario_id,
                    "scenario_family": scenario_family,
                    "scenario_label": scenario_label,
                    "affected_channels": affected_text,
                    "n_affected_channels": len(affected),
                })

            stats_rows.extend(rows_cis)
            stats_rows.extend(rows_grud)

            duration_audits.append({
                "scenario_id": scenario_id,
                "duration_hours": int(duration),
                "outage_steps": int(outage_steps),
                "sample_rows": int(len(samples)),
                "state_suppressed_update_release_events": int(
                    state_audit.get(
                        "suppressed_update_release_events", 0
                    )
                ),
                "state_samples_with_any_suppressed_release": int(
                    state_audit.get(
                        "samples_with_any_suppressed_release", 0
                    )
                ),
                "state_affected_sample_fraction": float(
                    state_audit.get(
                        "affected_sample_fraction", 0.0
                    )
                ),
                "state_changed_indicator_time_states": int(
                    state_audit.get(
                        "changed_indicator_time_states", 0
                    )
                ),
                "state_downstream_changed_indicator_time_states": int(
                    state_audit.get(
                        "downstream_changed_indicator_time_states", 0
                    )
                ),
                "state_temporal_propagation_observed": bool(
                    state_audit.get(
                        "temporal_propagation_observed", False
                    )
                ),
                **grud_input_audit,
                "duration_seconds": float(
                    time.perf_counter() - t_duration
                ),
            })

            del (
                state12_96, S,
                X, M, Delta, X_last0,
                pred_grud, pred_cis,
            )
            gc.collect()

        batch_stats = pd.DataFrame(stats_rows)

        expected_batch_stat_rows = (
            len(station_ids)
            * len(STRESSED_DURATIONS)
            * 2
            * len(p25.TASKS)
        )
        if len(batch_stats) != expected_batch_stat_rows:
            raise RuntimeError(
                f"Batch station-stat row mismatch: "
                f"{len(batch_stats)} != {expected_batch_stat_rows}"
            )

        col_order = [
            "scenario_id",
            "scenario_family",
            "scenario_label",
            "affected_channels",
            "n_affected_channels",
            "station_id",
            "duration_hours",
            "model",
            "task",
            "target",
            "horizon_hours",
            "sse",
            "n",
        ]
        batch_stats = batch_stats[col_order]

        batch_stats.to_parquet(
            stats_path,
            index=False,
            compression="zstd",
        )

        status = {
            "program": PROGRAM,
            "program_version": VERSION,
            "scenario_id": scenario_id,
            "scenario_family": scenario_family,
            "scenario_label": scenario_label,
            "protocol_sha256": protocol_hash,
            "equivalence_gate_status": equivalence_gate["status"],
            "batch_number": batch_number,
            "complete": True,
            "completed_at": now_text(),
            "station_ids": station_ids,
            "sample_rows": int(len(samples)),
            "affected_channels": affected,
            "n_affected_channels": len(affected),
            "stressed_durations_hours": STRESSED_DURATIONS,
            "models": ["CIS-GRU-D", "GRU-D"],
            "first_batch_d0_prediction_reproduction_gate": (
                first_batch_baseline_gate_audit
                if batch_number == 1
                else None
            ),
            "model_training": False,
            "model_refit": False,
            "scaler_refit": False,
            "test_used_for_tuning": False,
            "performance_driven_scenario_selection": False,
            "performance_driven_duration_selection": False,
            "duration_interpolation": False,
            "duration_audits": duration_audits,
        }
        write_json(status_path, status)

        print(
            f"{scenario_id} batch={batch_number:03d}/{batch_count:03d} "
            f"stations={len(station_ids):2d} "
            f"rows={len(samples):,} "
            f"batch_time={time.perf_counter()-t_batch:.1f}s "
            f"total={(time.perf_counter()-total_start)/60:.1f}min"
        )

        del (
            samples,
            raw_state,
            state_96_df,
            event_registry,
            ext96,
            Y,
            Y_mask,
            batch_stats,
            stats_rows,
        )
        gc.collect()

    # =========================================================================
    # Merge d=0 Program25 authority + Program29 d>0 scenario statistics.
    # =========================================================================
    print("\n[MERGE] Building scenario station sufficient statistics")

    stats_glob = (
        paths["batch_stats"]
        / f"program29C_{scenario_id}_station_stats_batch_*.parquet"
    )

    # Batch status completeness must be checked before final merge.
    total_processed_samples = 0
    audit_rows = []
    for batch_number in range(1, batch_count + 1):
        _, status_path = batch_paths(
            paths, scenario_id, batch_number
        )
        if not status_path.exists():
            raise RuntimeError(
                f"Missing completed batch status: {status_path}"
            )
        status = load_json(status_path)
        if status.get("complete") is not True:
            raise RuntimeError(
                f"Incomplete batch status: {status_path}"
            )
        total_processed_samples += int(status["sample_rows"])
        if batch_number == 1:
            first_batch_baseline_gate_audit = status.get(
                "first_batch_d0_prediction_reproduction_gate"
            )
        for item in status["duration_audits"]:
            audit_rows.append({
                "batch_number": batch_number,
                **item,
            })

    if total_processed_samples != EXPECTED_ROWS:
        raise RuntimeError(
            f"Processed sample rows {total_processed_samples} != {EXPECTED_ROWS}"
        )

    baseline_select = f"""
        SELECT
            '{scenario_id}' AS scenario_id,
            '{scenario_family.replace("'", "''")}' AS scenario_family,
            '{scenario_label.replace("'", "''")}' AS scenario_label,
            '{affected_text.replace("'", "''")}' AS affected_channels,
            {len(affected)}::INTEGER AS n_affected_channels,
            station_id,
            duration_hours,
            model,
            task,
            target,
            horizon_hours,
            sse,
            n
        FROM read_parquet('{qpath(p25.STATION_STATS_OUT)}')
        WHERE duration_hours = 0
    """

    batch_select = f"""
        SELECT
            scenario_id,
            scenario_family,
            scenario_label,
            affected_channels,
            n_affected_channels,
            station_id,
            duration_hours,
            model,
            task,
            target,
            horizon_hours,
            sse,
            n
        FROM read_parquet('{qpath(stats_glob)}')
    """

    con.execute(
        f"""
        COPY (
            {baseline_select}
            UNION ALL
            {batch_select}
            ORDER BY
                duration_hours,
                model,
                task,
                station_id
        )
        TO '{qpath(paths["station_stats"])}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    station_stats = pd.read_parquet(paths["station_stats"])

    expected_total_stat_rows = (
        EXPECTED_STATIONS
        * len(EXPECTED_DURATIONS)
        * 2
        * len(p25.TASKS)
    )
    if len(station_stats) != expected_total_stat_rows:
        raise RuntimeError(
            f"Final station-stat row count mismatch: "
            f"{len(station_stats)} != {expected_total_stat_rows}"
        )

    # -------------------------------------------------------------------------
    # Aggregate outage audit.
    # -------------------------------------------------------------------------
    audit_raw = pd.DataFrame(audit_rows)

    audit_summary = (
        audit_raw
        .groupby("duration_hours", as_index=False)
        .agg(
            sample_rows=("sample_rows", "sum"),
            state_suppressed_update_release_events=(
                "state_suppressed_update_release_events", "sum"
            ),
            state_samples_with_any_suppressed_release=(
                "state_samples_with_any_suppressed_release", "sum"
            ),
            state_changed_indicator_time_states=(
                "state_changed_indicator_time_states", "sum"
            ),
            state_downstream_changed_indicator_time_states=(
                "state_downstream_changed_indicator_time_states", "sum"
            ),
            suppressed_grud_valid_update_events=(
                "suppressed_grud_valid_update_events", "sum"
            ),
            samples_with_suppressed_grud_valid_update=(
                "samples_with_suppressed_grud_valid_update", "sum"
            ),
            duration_seconds=("duration_seconds", "sum"),
        )
    )

    audit_summary[
        "state_affected_sample_fraction"
    ] = (
        audit_summary[
            "state_samples_with_any_suppressed_release"
        ] / EXPECTED_ROWS
    )
    audit_summary[
        "grud_affected_sample_fraction"
    ] = (
        audit_summary[
            "samples_with_suppressed_grud_valid_update"
        ] / EXPECTED_ROWS
    )

    baseline_audit = pd.DataFrame([{
        "duration_hours": 0,
        "sample_rows": EXPECTED_ROWS,
        "state_suppressed_update_release_events": 0,
        "state_samples_with_any_suppressed_release": 0,
        "state_changed_indicator_time_states": 0,
        "state_downstream_changed_indicator_time_states": 0,
        "suppressed_grud_valid_update_events": 0,
        "samples_with_suppressed_grud_valid_update": 0,
        "duration_seconds": 0.0,
        "state_affected_sample_fraction": 0.0,
        "grud_affected_sample_fraction": 0.0,
    }])
    audit_summary = (
        pd.concat([baseline_audit, audit_summary], ignore_index=True)
        .sort_values("duration_hours")
        .reset_index(drop=True)
    )
    audit_summary.insert(0, "scenario_id", scenario_id)
    audit_summary.insert(1, "affected_channels", affected_text)

    # -------------------------------------------------------------------------
    # Metrics and descriptive tested-duration boundaries.
    # -------------------------------------------------------------------------
    (
        task_metrics,
        macro_metrics,
        macro_contrast,
        target_macro,
        horizon_macro,
    ) = p25.compute_metrics(station_stats)

    boundary_frames = []
    for threshold in (0.05, 0.10, 0.20):
        boundary_frames.append(
            p25.tested_boundary(
                macro_metrics,
                threshold,
            )
        )
    boundaries = pd.concat(
        boundary_frames,
        ignore_index=True,
    )
    boundaries.insert(0, "scenario_id", scenario_id)

    reversal = ranking_reversal_summary(macro_contrast)
    reversal.insert(0, "scenario_id", scenario_id)

    for df in (
        task_metrics,
        macro_metrics,
        macro_contrast,
        target_macro,
        horizon_macro,
    ):
        df.insert(0, "scenario_id", scenario_id)

    # -------------------------------------------------------------------------
    # Hard validation.
    # -------------------------------------------------------------------------
    duration_set = sorted(
        macro_metrics["duration_hours"]
        .unique()
        .astype(int)
        .tolist()
    )
    nonzero_audit = audit_summary.loc[
        audit_summary["duration_hours"] > 0
    ]

    checks = {
        "program29B_protocol_hash_exact":
            protocol_hash
            == "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897",

        "program29C2_equivalence_gate_pass":
            equivalence_gate.get("status")
            == "PROGRAM29C2_EQUIVALENCE_GATE_PASS"
            and int(equivalence_gate.get("checks_failed", -1)) == 0,

        "selected_scenario_is_frozen_new_scenario":
            scenario_id in EXPECTED_NEW_SCENARIOS,

        "exact_processed_sample_rows":
            total_processed_samples == EXPECTED_ROWS,

        "station_stats_exact_station_count":
            station_stats["station_id"].nunique()
            == EXPECTED_STATIONS,

        "duration_grid_exact":
            duration_set == EXPECTED_DURATIONS,

        "models_exact":
            set(macro_metrics["model"].unique())
            == {"CIS-GRU-D", "GRU-D"},

        "every_duration_model_15_tasks":
            bool(
                task_metrics
                .groupby(["duration_hours", "model"])["task"]
                .nunique()
                .eq(15)
                .all()
            ),

        "all_metrics_finite":
            bool(
                np.isfinite(
                    task_metrics[
                        ["nrmse_train_std", "relative_degradation_vs_0"]
                    ].to_numpy(float)
                ).all()
            ),

        "d0_station_stats_reused_from_program25":
            True,

        "first_batch_d0_prediction_reproduction_gate":
            bool(
                first_batch_baseline_gate_audit
                and first_batch_baseline_gate_audit.get("pass")
            ),

        "every_nonzero_duration_suppresses_state_releases":
            bool(
                (
                    nonzero_audit[
                        "state_suppressed_update_release_events"
                    ] > 0
                ).all()
            ),

        "every_nonzero_duration_changes_downstream_state":
            bool(
                (
                    nonzero_audit[
                        "state_downstream_changed_indicator_time_states"
                    ] > 0
                ).all()
            ),

        "every_nonzero_duration_suppresses_grud_valid_events":
            bool(
                (
                    nonzero_audit[
                        "suppressed_grud_valid_update_events"
                    ] > 0
                ).all()
            ),

        "no_decimal_boundary_interpolation":
            bool((boundaries["interpolated"] == False).all()),

        "model_training_false": True,
        "model_refit_false": True,
        "scaler_refit_false": True,
        "test_used_for_tuning_false": True,
        "scenario_selection_by_performance_false": True,
        "duration_selection_by_performance_false": True,
        "model_change_false": True,
        "first_access_test_false": True,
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
    # Write scenario workbook + validation.
    # -------------------------------------------------------------------------
    with pd.ExcelWriter(
        paths["metrics"],
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "scenario_id": scenario_id,
            "scenario_family": scenario_family,
            "scenario_label": scenario_label,
            "affected_channels": affected_text,
            "n_affected_channels": len(affected),
            "protocol_sha256": protocol_hash,
            "d0_source": "AUTHORITATIVE_PROGRAM25B_STATION_STATS",
            "inferential_statistics": "PENDING_PROGRAM29D",
        }]).to_excel(
            writer,
            sheet_name="scenario",
            index=False,
        )
        macro_contrast.to_excel(
            writer, sheet_name="macro_contrast", index=False
        )
        macro_metrics.to_excel(
            writer, sheet_name="model_macro", index=False
        )
        task_metrics.to_excel(
            writer, sheet_name="task_metrics", index=False
        )
        target_macro.to_excel(
            writer, sheet_name="target_macro", index=False
        )
        horizon_macro.to_excel(
            writer, sheet_name="horizon_macro", index=False
        )
        boundaries.to_excel(
            writer, sheet_name="tested_boundaries", index=False
        )
        reversal.to_excel(
            writer, sheet_name="ranking_reversal", index=False
        )
        audit_summary.to_excel(
            writer, sheet_name="outage_audit", index=False
        )

    with pd.ExcelWriter(
        paths["validation"],
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "program": PROGRAM,
            "version": VERSION,
            "scientific_role": "POST_HOC_PARTIAL_CHANNEL_OUTAGE_SENSITIVITY",
            "scenario_id": scenario_id,
            "protocol_sha256": protocol_hash,
            "equivalence_gate": equivalence_gate["status"],
            "first_access_test": False,
            "model_training": False,
            "model_refit": False,
            "scaler_refit": False,
            "test_used_for_tuning": False,
            "scenario_selection_by_performance": False,
            "duration_selection_by_performance": False,
            "duration_interpolation": False,
            "hard_validation_pass": hard_pass,
        }]).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )
        validation_df.to_excel(
            writer, sheet_name="checks", index=False
        )
        cohort_summary.to_excel(
            writer, sheet_name="scope_audit", index=False
        )
        audit_summary.to_excel(
            writer, sheet_name="outage_audit", index=False
        )

    # -------------------------------------------------------------------------
    # Scenario run info.
    # -------------------------------------------------------------------------
    run_info = {
        "program": PROGRAM,
        "version": VERSION,
        "run_time": now_text(),
        "scientific_role": "POST_HOC_PARTIAL_CHANNEL_OUTAGE_SENSITIVITY",
        "scenario": {
            "scenario_id": scenario_id,
            "scenario_family": scenario_family,
            "scenario_label": scenario_label,
            "affected_channels": affected,
            "n_affected_channels": len(affected),
            "primary_or_secondary": scenario.get("primary_or_secondary"),
        },
        "program29B_protocol_sha256": protocol_hash,
        "program29C2_equivalence_gate": {
            "status": equivalence_gate["status"],
            "checks_total": equivalence_gate.get("checks_total"),
            "checks_failed": equivalence_gate.get("checks_failed"),
            "max_numerical_difference":
                equivalence_gate.get(
                    "max_numerical_difference_over_checks"
                ),
        },
        "first_access_test": False,
        "upstream_2024_already_seen": True,
        "2024_read": True,
        "2024_use": "frozen partial-channel controlled robustness sensitivity only",
        "model_training": False,
        "model_refit": False,
        "scaler_refit": False,
        "test_used_for_tuning": False,
        "scenario_selection_by_performance": False,
        "duration_selection_by_performance": False,
        "duration_interpolation": False,
        "model_change": False,
        "exact_scope": {
            "rows": EXPECTED_ROWS,
            "stations": EXPECTED_STATIONS,
            "scope_rule": "Program25A-R exact 72h guard-evaluable common cohort",
        },
        "durations_hours": EXPECTED_DURATIONS,
        "d0_scientific_statistics": {
            "source": str(p25.STATION_STATS_OUT),
            "reused_not_regenerated": True,
        },
        "models": ["CIS-GRU-D", "GRU-D"],
        "partial_stress_operator": {
            "source": str(P29C2_SOURCE),
            "program29C2_gate": str(P29C2_GATE),
            "affected_channels_only": affected,
            "unaffected_local_channel_state_preservation_validated": True,
            "all9_extension_equivalence_validated": True,
        },
        "first_batch_d0_prediction_reproduction_gate":
            first_batch_baseline_gate_audit,
        "descriptive_results": {
            "duration_curve": macro_contrast.to_dict(orient="records"),
            "tested_failure_boundaries":
                boundaries.to_dict(orient="records"),
            "ranking_reversal":
                reversal.to_dict(orient="records"),
        },
        "inferential_status": (
            "PENDING_PROGRAM29D_5000_STATION_CLUSTER_BOOTSTRAP_AND_BH_FDR"
        ),
        "outputs": {
            "station_sufficient_statistics": str(paths["station_stats"]),
            "metrics": str(paths["metrics"]),
            "validation": str(paths["validation"]),
        },
        "hard_validation_pass": hard_pass,
        "elapsed_seconds": float(
            time.perf_counter() - total_start
        ),
        "next_stage": (
            "Complete all 12 frozen Program29C scenarios, then run Program29D "
            "station-cluster bootstrap, BH-FDR, and cross-scenario closeout."
        ),
    }
    write_json(paths["run_info"], run_info)

    if not hard_pass:
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(
            "Program29C hard validation failed: "
            + ", ".join(failed)
        )

    # -------------------------------------------------------------------------
    # Terminal closeout.
    # -------------------------------------------------------------------------
    print("\n" + "=" * 128)
    print("PROGRAM29C SCENARIO COMPLETE")
    print("=" * 128)
    print(f"Program29C status = PROGRAM29C_{scenario_id}_PASS")
    print(f"scenario_id = {scenario_id}")
    print(f"scenario_family = {scenario_family}")
    print(f"affected_channels = {affected_text}")
    print(f"n_affected_channels = {len(affected)}")
    print(f"hard_validation_pass = {hard_pass}")
    print(f"Program29B protocol SHA256 = {protocol_hash}")
    print("Program29C2 equivalence gate = PASS")
    print("d=0 scientific stats reused from Program25B = True")
    print(
        "first-batch d=0 reproduction gate = "
        f"{bool(first_batch_baseline_gate_audit and first_batch_baseline_gate_audit.get('pass'))}"
    )
    print("model training/refit/tuning/change = FALSE")
    print("scenario/duration selection by performance = FALSE")
    print()
    print("Duration-response:")
    print(
        macro_contrast[
            [
                "duration_hours",
                "cis_macro_nrmse",
                "cis_relative_degradation",
                "grud_macro_nrmse",
                "grud_relative_degradation",
                "delta_cis_minus_grud",
            ]
        ].to_string(index=False)
    )
    print()
    print("Descriptive tested-duration failure boundaries:")
    print(
        boundaries[
            [
                "model",
                "threshold",
                "reported_boundary",
                "status",
            ]
        ].to_string(index=False)
    )
    print()
    print("Descriptive ranking reversal:")
    print(
        reversal[
            [
                "status",
                "baseline_delta_cis_minus_grud",
                "reported_interval",
            ]
        ].to_string(index=False)
    )
    print()
    print(f"Station stats: {paths['station_stats']}")
    print(f"Metrics      : {paths['metrics']}")
    print(f"Validation   : {paths['validation']}")
    print(f"Run info     : {paths['run_info']}")
    print()
    print(
        "STOP HERE. Review this scenario before running the next frozen "
        "Program29C scenario. Do not alter the Program29B scenario set."
    )
    print("=" * 128)

    con.close()


if __name__ == "__main__":
    main()