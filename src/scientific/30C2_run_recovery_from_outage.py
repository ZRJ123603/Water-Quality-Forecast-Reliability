# -*- coding: utf-8 -*-
"""
Program30C2 — Frozen recovery-from-outage inference, one scenario per run

Scientific role
---------------
POST_HOC_PARTIAL_CHANNEL_OUTAGE_RECOVERY_SENSITIVITY

Frozen Program30B design
------------------------
- exact Program25A-R / Program29 common cohort:
    2,723,227 samples / 1,723 stations
- exactly 12 frozen Program29 scenarios: S01-S09, G01-G03
- preceding partial-channel outage: 24 h
- recovery elapsed times: [0, 4, 8, 12, 24, 48] h
- r=0 scientific station sufficient statistics are REUSED from the
  authoritative Program29C 24-h condition; they are not regenerated
- new model inference is performed only for r>0:
    [4, 8, 12, 24, 48] h
- bounded blackout interval for recovery r:
    (input_end-r-24h, input_end-r]
- no training/refit/tuning/scaler refit/model change
- no scenario/recovery-time selection by observed performance

Hard safeguards
---------------
1. Verifies exact Program29B and Program30B protocol hashes.
2. Requires Program30C1 recovery-operator equivalence gate PASS.
3. Verifies the exact Program30C1 source SHA256 that produced the reviewed gate.
4. Requires authoritative Program29C scenario PASS and same Program29B hash.
5. Reuses Program29C 24-h station sufficient statistics for r=0.
6. Runs a first-batch ordinary d=0 frozen-prediction reproduction gate.
7. Runs a first-batch r=0 runtime station-stat reproduction gate against
   Program29C's authoritative 24-h batch statistics.
8. Uses the same frozen 3-seed CIS-GRU-D / GRU-D ensembles and same cohort
   batching/data sources as Program29C.

This is controlled input-information recovery sensitivity, not a causal
water-quality intervention and not a field-hardware failure model.

Program30D will perform the prespecified 5000-draw paired station-cluster
bootstrap and four BH-FDR primary families after all 12 Program30C2 scenarios
are complete.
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
# Identity / frozen authorities
# =============================================================================

PROGRAM = "30C2_run_recovery_from_outage.py"
VERSION = "program30C2_v1.2_2026-08-15"
COMPATIBLE_BATCH_VERSIONS = {
    "program30C2_v1.1_2026-08-15",
    "program30C2_v1.2_2026-08-15",
}


ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'

P25_SOURCE = (
    _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
)
P30C1_SOURCE = (
    _ems_code_root() / 'data/python/30C1_validate_recovery_operator_equivalence.py'
)

P29_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program29B/program29B_frozen_partial_channel_outage_protocol.json'
)
P30B_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program30B/program30B_frozen_recovery_protocol.json'
)
P30C1_GATE = (
    _ems_work_root() / 'data/interim/audit/program30C1/program30C1_recovery_operator_equivalence_gate.json'
)

P29_OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program29/partial_channel_outage'
)

OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program30/recovery_from_outage'
)
TEMP_ROOT = (
    _ems_work_root() / 'data/interim/program30/duckdb_temp'
)

EXPECTED_P29_HASH = (
    "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897"
)
EXPECTED_P30B_HASH = (
    "ed36886b776eb883b3f394dd11ab07c07516d0ea47e388cde44ddd6b99050265"
)

# Exact source distributed and passed by Program30C1 in this workflow.
EXPECTED_P30C1_SOURCE_SHA256 = (
    "3e5101a9374f6c880b6ee7e50cb1761b6e8f986db634914a77af1a3294fc191f"
)

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723

EXPECTED_SEEDS = [2026, 2027, 2028]
EXPECTED_CIS_PARAMS = 21_561
EXPECTED_GRUD_PARAMS = 17_761

EXPECTED_SCENARIOS = {
    "S01", "S02", "S03", "S04", "S05",
    "S06", "S07", "S08", "S09",
    "G01", "G02", "G03",
}

PRECEDING_OUTAGE_HOURS = 24
RECOVERY_HOURS = [0, 4, 8, 12, 24, 48]
NEW_RECOVERY_HOURS = [4, 8, 12, 24, 48]

RETURN_THRESHOLDS = [0.05, 0.10, 0.20]


# =============================================================================
# Generic utilities
# =============================================================================

def now_text() -> str:
    return datetime.now().isoformat(
        timespec="seconds"
    )


def qpath(path: Path) -> str:
    return (
        str(path)
        .replace("\\", "/")
        .replace("'", "''")
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_json(
    path: Path,
    obj: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def canonical_protocol_hash(
    protocol: dict[str, Any],
) -> str:
    payload = copy.deepcopy(
        protocol
    )
    recorded = payload.pop(
        "protocol_sha256",
        None,
    )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    actual = hashlib.sha256(
        canonical
    ).hexdigest()

    if recorded != actual:
        raise RuntimeError(
            "Protocol SHA256 mismatch. "
            f"recorded={recorded}, "
            f"recomputed={actual}"
        )
    return actual


def import_from_path(
    path: Path,
    module_name: str,
):
    spec = (
        importlib.util
        .spec_from_file_location(
            module_name,
            path,
        )
    )
    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import module: {path}"
        )

    module = (
        importlib.util
        .module_from_spec(spec)
    )
    sys.modules[
        module_name
    ] = module
    spec.loader.exec_module(
        module
    )
    return module


def safe_remove_within(
    path: Path,
    allowed_root: Path,
) -> None:
    p = path.resolve()
    root = allowed_root.resolve()

    if (
        p == root
        or root not in p.parents
    ):
        raise RuntimeError(
            "Refusing deletion outside "
            f"Program30 scenario root: {path}"
        )

    if p.is_dir():
        shutil.rmtree(
            p,
            ignore_errors=True,
        )
    elif p.exists():
        p.unlink()


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--scenario",
        required=True,
        help=(
            "Frozen Program30B scenario: "
            "S01-S09 or G01-G03."
        ),
    )

    p.add_argument(
        "--device",
        choices=[
            "cpu",
            "cuda",
            "auto",
        ],
        default="cpu",
    )

    p.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    p.add_argument(
        "--memory-limit",
        default="3GB",
    )

    p.add_argument(
        "--station-batch-size",
        type=int,
        default=16,
        help=(
            "Computational batching only; "
            "does not alter scientific scope."
        ),
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Exact rerun of this same frozen "
            "Program30 scenario only."
        ),
    )

    return p.parse_args()


def resolve_device(
    choice: str,
) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")

    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable."
            )
        return torch.device("cuda")

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# =============================================================================
# Frozen Program30 scenario contract
# =============================================================================

def load_frozen_scenario(
    scenario_id: str,
):
    required = [
        P29_PROTOCOL,
        P30B_PROTOCOL,
        P30C1_GATE,
        P25_SOURCE,
        P30C1_SOURCE,
    ]
    missing = [
        str(p)
        for p in required
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Program30C2 missing required "
            "frozen authority:\n"
            + "\n".join(missing)
        )

    p29 = load_json(
        P29_PROTOCOL
    )
    p29_hash = (
        canonical_protocol_hash(
            p29
        )
    )

    if p29_hash != EXPECTED_P29_HASH:
        raise RuntimeError(
            "Program29B protocol differs "
            "from reviewed frozen authority."
        )

    p30b = load_json(
        P30B_PROTOCOL
    )
    p30b_hash = (
        canonical_protocol_hash(
            p30b
        )
    )

    if p30b_hash != EXPECTED_P30B_HASH:
        raise RuntimeError(
            "Program30B protocol differs "
            "from frozen authority."
        )

    if (
        p30b.get("status")
        != "FROZEN_BEFORE_RECOVERY_PREDICTIONS"
    ):
        raise RuntimeError(
            "Program30B protocol is not frozen."
        )

    if (
        p30b
        .get(
            "upstream_authority",
            {},
        )
        .get(
            "program29B_protocol_sha256"
        )
        != p29_hash
    ):
        raise RuntimeError(
            "Program30B upstream Program29B "
            "hash mismatch."
        )

    intervention = (
        p30b[
            "recovery_intervention"
        ]
    )

    if int(
        intervention[
            "preceding_outage_hours"
        ]
    ) != PRECEDING_OUTAGE_HOURS:
        raise RuntimeError(
            "Frozen Program30 preceding outage "
            "duration changed."
        )

    frozen_recovery = [
        int(x)
        for x in intervention[
            "recovery_elapsed_hours"
        ]
    ]

    if frozen_recovery != RECOVERY_HOURS:
        raise RuntimeError(
            "Frozen Program30 recovery grid changed."
        )

    scenario_map = {
        x["scenario_id"]: x
        for x in p30b[
            "scenarios"
        ]
    }

    if set(
        scenario_map
    ) != EXPECTED_SCENARIOS:
        raise RuntimeError(
            "Frozen Program30 scenario set changed."
        )

    scenario_id = (
        scenario_id
        .upper()
        .strip()
    )

    if (
        scenario_id
        not in EXPECTED_SCENARIOS
    ):
        raise ValueError(
            f"Scenario {scenario_id!r} is not "
            "a permitted frozen Program30 scenario."
        )

    scenario = (
        scenario_map[
            scenario_id
        ]
    )

    affected = list(
        scenario[
            "affected_channels"
        ]
    )

    if (
        len(affected)
        != int(
            scenario[
                "n_affected_channels"
            ]
        )
    ):
        raise RuntimeError(
            "Scenario affected-channel count mismatch."
        )

    if not affected:
        raise RuntimeError(
            "Program30 scenario must affect >=1 channel."
        )

    c1_source_hash = (
        sha256_file(
            P30C1_SOURCE
        )
    )

    if (
        c1_source_hash
        != EXPECTED_P30C1_SOURCE_SHA256
    ):
        raise RuntimeError(
            "Program30C1 source changed after the "
            "reviewed equivalence gate.\n"
            f"expected={EXPECTED_P30C1_SOURCE_SHA256}\n"
            f"current ={c1_source_hash}"
        )

    c1_gate = load_json(
        P30C1_GATE
    )

    if (
        c1_gate.get("status")
        != "PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS"
    ):
        raise RuntimeError(
            "Program30C1 recovery operator gate "
            "did not PASS."
        )

    if (
        c1_gate.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Program30C1 hard validation "
            "did not PASS."
        )

    if int(
        c1_gate.get(
            "checks_failed",
            -1,
        )
    ) != 0:
        raise RuntimeError(
            "Program30C1 reports failed checks."
        )

    if (
        c1_gate.get(
            "program29B_protocol_sha256"
        )
        != p29_hash
        or c1_gate.get(
            "program30B_protocol_sha256"
        )
        != p30b_hash
    ):
        raise RuntimeError(
            "Program30C1 was not run against "
            "the current frozen protocols."
        )

    if (
        c1_gate.get(
            "r0_exact_equivalence_to_program29C2_24h"
        )
        is not True
    ):
        raise RuntimeError(
            "Program30C1 r=0 equivalence did not PASS."
        )

    return (
        p29,
        p29_hash,
        p30b,
        p30b_hash,
        scenario,
        affected,
        c1_gate,
        c1_source_hash,
    )


# =============================================================================
# Program29 r=0 authorities
# =============================================================================

def program29_paths(
    scenario_id: str,
) -> dict[str, Path]:
    root = (
        P29_OUT_ROOT
        / scenario_id
    )

    return {
        "root":
            root,

        "station_stats":
            root
            / (
                f"program29C_{scenario_id}_"
                "station_sufficient_statistics.parquet"
            ),

        "run_info":
            root
            / (
                f"program29C_{scenario_id}_"
                "run_info.json"
            ),

        "batch1_stats":
            root
            / "batch_station_stats"
            / (
                f"program29C_{scenario_id}_"
                "station_stats_batch_001.parquet"
            ),
    }


def validate_program29_authority(
    scenario_id: str,
    p29_hash: str,
) -> dict[str, Any]:
    paths = (
        program29_paths(
            scenario_id
        )
    )

    missing = [
        str(p)
        for p in paths.values()
        if (
            isinstance(
                p,
                Path,
            )
            and p.name != scenario_id
            and not p.exists()
        )
    ]

    if missing:
        raise FileNotFoundError(
            "Program30C2 missing authoritative "
            "Program29 scenario assets:\n"
            + "\n".join(missing)
        )

    run = load_json(
        paths["run_info"]
    )

    if (
        run.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Authoritative Program29C scenario "
            "did not hard PASS."
        )

    if (
        run.get(
            "program29B_protocol_sha256"
        )
        != p29_hash
    ):
        raise RuntimeError(
            "Program29C scenario protocol hash "
            "does not match frozen Program29B."
        )

    if (
        run.get(
            "scenario",
            {},
        ).get(
            "scenario_id"
        )
        != scenario_id
    ):
        raise RuntimeError(
            "Program29C scenario ID mismatch."
        )

    if (
        run.get(
            "model_training"
        )
        is not False
        or run.get(
            "model_refit"
        )
        is not False
        or run.get(
            "scaler_refit"
        )
        is not False
        or run.get(
            "test_used_for_tuning"
        )
        is not False
    ):
        raise RuntimeError(
            "Program29C scientific boundary changed."
        )

    return {
        "paths": paths,
        "run": run,
    }


# =============================================================================
# Program30 output helpers
# =============================================================================

def scenario_paths(
    scenario_id: str,
) -> dict[str, Path]:
    root = (
        OUT_ROOT
        / scenario_id
    )

    return {
        "root":
            root,

        "batch_stats":
            root
            / "batch_station_stats",

        "batch_status":
            root
            / "batch_status",

        "temp":
            TEMP_ROOT
            / scenario_id,

        "station_stats":
            root
            / (
                f"program30C2_{scenario_id}_"
                "station_sufficient_statistics.parquet"
            ),

        "metrics":
            root
            / (
                f"program30C2_{scenario_id}_"
                "recovery_metrics.xlsx"
            ),

        "validation":
            root
            / (
                f"program30C2_{scenario_id}_"
                "validation.xlsx"
            ),

        "run_info":
            root
            / (
                f"program30C2_{scenario_id}_"
                "run_info.json"
            ),
    }


def batch_paths(
    paths: dict[str, Path],
    scenario_id: str,
    batch_number: int,
):
    return (
        paths[
            "batch_stats"
        ]
        / (
            f"program30C2_{scenario_id}_"
            f"station_stats_batch_{batch_number:03d}.parquet"
        ),

        paths[
            "batch_status"
        ]
        / (
            f"program30C2_{scenario_id}_"
            f"batch_{batch_number:03d}.json"
        ),
    )


def completed_batch(
    *,
    paths: dict[str, Path],
    scenario_id: str,
    batch_number: int,
    station_ids: list[str],
    p30b_hash: str,
    c1_source_hash: str,
    affected: list[str],
):
    stats_path, status_path = (
        batch_paths(
            paths,
            scenario_id,
            batch_number,
        )
    )

    if not (
        stats_path.exists()
        and status_path.exists()
    ):
        return False, None

    try:
        status = load_json(
            status_path
        )
    except Exception:
        return False, None

    ok = (
        status.get(
            "program_version"
        )
        in COMPATIBLE_BATCH_VERSIONS
        and status.get(
            "scenario_id"
        )
        == scenario_id
        and status.get(
            "program30B_protocol_sha256"
        )
        == p30b_hash
        and status.get(
            "program30C1_source_sha256"
        )
        == c1_source_hash
        and status.get(
            "complete"
        )
        is True
        and int(
            status.get(
                "batch_number",
                -1,
            )
        )
        == batch_number
        and list(
            status.get(
                "station_ids",
                [],
            )
        )
        == station_ids
        and list(
            status.get(
                "affected_channels",
                [],
            )
        )
        == affected
        and list(
            status.get(
                "new_recovery_hours",
                [],
            )
        )
        == NEW_RECOVERY_HOURS
    )

    return bool(ok), status


# =============================================================================
# Runtime r=0 Program29 station-stat reproduction gate
# =============================================================================

def first_batch_r0_station_stat_gate(
    *,
    p25,
    scenario_id: str,
    authority_batch_path: Path,
    stations: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    pred_cis: np.ndarray,
    pred_grud: np.ndarray,
) -> dict[str, Any]:
    new_rows = []

    new_rows.extend(
        p25.station_stats_rows(
            stations=stations,
            y=y,
            mask=mask,
            pred=pred_cis,
            model="CIS-GRU-D",
            duration_hours=
                PRECEDING_OUTAGE_HOURS,
        )
    )

    new_rows.extend(
        p25.station_stats_rows(
            stations=stations,
            y=y,
            mask=mask,
            pred=pred_grud,
            model="GRU-D",
            duration_hours=
                PRECEDING_OUTAGE_HOURS,
        )
    )

    new_df = pd.DataFrame(
        new_rows
    )[
        [
            "station_id",
            "duration_hours",
            "model",
            "task",
            "sse",
            "n",
        ]
    ].copy()

    ref_df = (
        pd.read_parquet(
            authority_batch_path
        )
    )

    ref_df = (
        ref_df.loc[
            ref_df[
                "duration_hours"
            ]
            == PRECEDING_OUTAGE_HOURS,
            [
                "station_id",
                "duration_hours",
                "model",
                "task",
                "sse",
                "n",
            ],
        ]
        .copy()
    )

    for df in (
        new_df,
        ref_df,
    ):
        df[
            "station_id"
        ] = (
            df[
                "station_id"
            ]
            .astype(str)
        )

    keys = [
        "station_id",
        "duration_hours",
        "model",
        "task",
    ]

    new_df = (
        new_df
        .sort_values(keys)
        .reset_index(drop=True)
    )

    ref_df = (
        ref_df
        .sort_values(keys)
        .reset_index(drop=True)
    )

    same_rows = (
        len(new_df)
        == len(ref_df)
    )

    same_keys = (
        same_rows
        and new_df[
            keys
        ].equals(
            ref_df[
                keys
            ]
        )
    )

    same_n = (
        same_rows
        and np.array_equal(
            new_df[
                "n"
            ].to_numpy(
                dtype=np.int64
            ),
            ref_df[
                "n"
            ].to_numpy(
                dtype=np.int64
            ),
        )
    )

    if same_rows:
        sse_diff = np.abs(
            new_df[
                "sse"
            ].to_numpy(
                dtype=np.float64
            )
            - ref_df[
                "sse"
            ].to_numpy(
                dtype=np.float64
            )
        )
        max_abs = float(
            sse_diff.max()
            if sse_diff.size
            else 0.0
        )

        sse_ok = bool(
            np.allclose(
                new_df[
                    "sse"
                ].to_numpy(
                    dtype=np.float64
                ),
                ref_df[
                    "sse"
                ].to_numpy(
                    dtype=np.float64
                ),
                rtol=1e-7,
                atol=5e-6,
            )
        )
    else:
        max_abs = float("nan")
        sse_ok = False

    passed = bool(
        same_rows
        and same_keys
        and same_n
        and sse_ok
    )

    if not passed:
        raise RuntimeError(
            "Program30C2 first-batch r=0 "
            "Program29 24h station-stat "
            "reproduction gate failed."
        )

    return {
        "scenario_id":
            scenario_id,

        "authority":
            str(
                authority_batch_path
            ),

        "rows_compared":
            int(
                len(new_df)
            ),

        "keys_exact":
            bool(same_keys),

        "n_exact":
            bool(same_n),

        "sse_max_abs_diff":
            max_abs,

        "sse_rtol":
            1e-7,

        "sse_atol":
            5e-6,

        "pass":
            True,
    }


# =============================================================================
# Recovery metrics
# =============================================================================

def compute_recovery_metrics(
    *,
    station_stats: pd.DataFrame,
    unperturbed_stats: pd.DataFrame,
):
    grouped = (
        station_stats
        .groupby(
            [
                "recovery_hours",
                "model",
                "task",
                "target",
                "horizon_hours",
            ],
            as_index=False,
        )
        .agg(
            sse=(
                "sse",
                "sum",
            ),
            n=(
                "n",
                "sum",
            ),
            stations=(
                "station_id",
                "nunique",
            ),
        )
    )

    grouped[
        "nrmse_train_std"
    ] = np.sqrt(
        grouped[
            "sse"
        ]
        / grouped[
            "n"
        ]
    )

    r0_task = (
        grouped
        .loc[
            grouped[
                "recovery_hours"
            ] == 0,
            [
                "model",
                "task",
                "nrmse_train_std",
            ],
        ]
        .rename(
            columns={
                "nrmse_train_std":
                    "r0_task_nrmse"
            }
        )
    )

    base = (
        unperturbed_stats
        .groupby(
            [
                "model",
                "task",
                "target",
                "horizon_hours",
            ],
            as_index=False,
        )
        .agg(
            sse=(
                "sse",
                "sum",
            ),
            n=(
                "n",
                "sum",
            ),
        )
    )

    base[
        "unperturbed_task_nrmse"
    ] = np.sqrt(
        base[
            "sse"
        ]
        / base[
            "n"
        ]
    )

    base = base[
        [
            "model",
            "task",
            "unperturbed_task_nrmse",
        ]
    ]

    grouped = grouped.merge(
        r0_task,
        on=[
            "model",
            "task",
        ],
        how="left",
        validate="many_to_one",
    )

    grouped = grouped.merge(
        base,
        on=[
            "model",
            "task",
        ],
        how="left",
        validate="many_to_one",
    )

    grouped[
        "recovery_gain_vs_r0"
    ] = (
        grouped[
            "nrmse_train_std"
        ]
        - grouped[
            "r0_task_nrmse"
        ]
    )

    grouped[
        "residual_degradation_vs_unperturbed"
    ] = (
        grouped[
            "nrmse_train_std"
        ]
        / grouped[
            "unperturbed_task_nrmse"
        ]
        - 1.0
    )

    macro = (
        grouped
        .groupby(
            [
                "recovery_hours",
                "model",
            ],
            as_index=False,
        )
        .agg(
            macro_nrmse_train_std=(
                "nrmse_train_std",
                "mean",
            ),
            tasks=(
                "task",
                "nunique",
            ),
            minimum_task_n=(
                "n",
                "min",
            ),
            stations=(
                "stations",
                "min",
            ),
        )
    )

    base_macro = (
        base
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            unperturbed_macro_nrmse=(
                "unperturbed_task_nrmse",
                "mean",
            )
        )
    )

    r0_macro = (
        macro
        .loc[
            macro[
                "recovery_hours"
            ] == 0,
            [
                "model",
                "macro_nrmse_train_std",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "r0_macro_nrmse"
            }
        )
    )

    macro = macro.merge(
        base_macro,
        on="model",
        how="left",
        validate="many_to_one",
    )

    macro = macro.merge(
        r0_macro,
        on="model",
        how="left",
        validate="many_to_one",
    )

    macro[
        "recovery_gain_vs_r0"
    ] = (
        macro[
            "macro_nrmse_train_std"
        ]
        - macro[
            "r0_macro_nrmse"
        ]
    )

    macro[
        "residual_degradation_vs_unperturbed"
    ] = (
        macro[
            "macro_nrmse_train_std"
        ]
        / macro[
            "unperturbed_macro_nrmse"
        ]
        - 1.0
    )

    denominator = (
        macro[
            "r0_macro_nrmse"
        ]
        - macro[
            "unperturbed_macro_nrmse"
        ]
    )

    macro[
        "recovery_fraction_toward_unperturbed"
    ] = np.where(
        np.abs(
            denominator
        )
        > 1e-12,
        (
            macro[
                "r0_macro_nrmse"
            ]
            - macro[
                "macro_nrmse_train_std"
            ]
        )
        / denominator,
        np.nan,
    )

    cis = (
        macro
        .loc[
            macro[
                "model"
            ] == "CIS-GRU-D",
            [
                "recovery_hours",
                "macro_nrmse_train_std",
                "recovery_gain_vs_r0",
                "residual_degradation_vs_unperturbed",
                "recovery_fraction_toward_unperturbed",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "cis_macro_nrmse",
                "recovery_gain_vs_r0":
                    "cis_recovery_gain_vs_r0",
                "residual_degradation_vs_unperturbed":
                    "cis_residual_degradation",
                "recovery_fraction_toward_unperturbed":
                    "cis_recovery_fraction",
            }
        )
    )

    grud = (
        macro
        .loc[
            macro[
                "model"
            ] == "GRU-D",
            [
                "recovery_hours",
                "macro_nrmse_train_std",
                "recovery_gain_vs_r0",
                "residual_degradation_vs_unperturbed",
                "recovery_fraction_toward_unperturbed",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "grud_macro_nrmse",
                "recovery_gain_vs_r0":
                    "grud_recovery_gain_vs_r0",
                "residual_degradation_vs_unperturbed":
                    "grud_residual_degradation",
                "recovery_fraction_toward_unperturbed":
                    "grud_recovery_fraction",
            }
        )
    )

    contrast = cis.merge(
        grud,
        on="recovery_hours",
        how="inner",
        validate="one_to_one",
    )

    contrast[
        "delta_cis_minus_grud"
    ] = (
        contrast[
            "cis_macro_nrmse"
        ]
        - contrast[
            "grud_macro_nrmse"
        ]
    )

    contrast[
        "delta_recovery_gain_cis_minus_grud"
    ] = (
        contrast[
            "cis_recovery_gain_vs_r0"
        ]
        - contrast[
            "grud_recovery_gain_vs_r0"
        ]
    )

    target_macro = (
        grouped
        .groupby(
            [
                "recovery_hours",
                "model",
                "target",
            ],
            as_index=False,
        )
        .agg(
            target_macro_nrmse=(
                "nrmse_train_std",
                "mean",
            )
        )
    )

    horizon_macro = (
        grouped
        .groupby(
            [
                "recovery_hours",
                "model",
                "horizon_hours",
            ],
            as_index=False,
        )
        .agg(
            horizon_macro_nrmse=(
                "nrmse_train_std",
                "mean",
            )
        )
    )

    return (
        grouped,
        macro,
        contrast,
        target_macro,
        horizon_macro,
    )


def recovery_return_boundaries(
    macro: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for model in [
        "CIS-GRU-D",
        "GRU-D",
    ]:
        g = (
            macro
            .loc[
                macro[
                    "model"
                ] == model
            ]
            .sort_values(
                "recovery_hours"
            )
            .reset_index(
                drop=True
            )
        )

        for threshold in (
            RETURN_THRESHOLDS
        ):
            within = (
                g[
                    "residual_degradation_vs_unperturbed"
                ]
                <= threshold
            ).to_numpy()

            idx = np.where(
                within
            )[0]

            if len(idx) == 0:
                rows.append({
                    "model":
                        model,
                    "threshold":
                        threshold,
                    "status":
                        "NOT_RETURNED_WITHIN_TESTED_RANGE",
                    "lower_recovery_hours":
                        48,
                    "upper_recovery_hours":
                        np.nan,
                    "reported_boundary":
                        ">48 h recovery",
                    "interpolated":
                        False,
                })
                continue

            k = int(
                idx[0]
            )

            if k == 0:
                rows.append({
                    "model":
                        model,
                    "threshold":
                        threshold,
                    "status":
                        "ALREADY_WITHIN_THRESHOLD_AT_R0",
                    "lower_recovery_hours":
                        0,
                    "upper_recovery_hours":
                        0,
                    "reported_boundary":
                        "0 h recovery",
                    "interpolated":
                        False,
                })
                continue

            lower = int(
                g.loc[
                    k - 1,
                    "recovery_hours",
                ]
            )
            upper = int(
                g.loc[
                    k,
                    "recovery_hours",
                ]
            )

            rows.append({
                "model":
                    model,
                "threshold":
                    threshold,
                "status":
                    "RETURNED_WITHIN_THRESHOLD",
                "lower_recovery_hours":
                    lower,
                "upper_recovery_hours":
                    upper,
                "reported_boundary":
                    f"({lower},{upper}] h recovery",
                "interpolated":
                    False,
            })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    if (
        args.resume
        and args.overwrite
    ):
        raise ValueError(
            "Use --resume OR --overwrite, not both."
        )

    if (
        args.station_batch_size
        < 1
    ):
        raise ValueError(
            "station-batch-size must be >=1"
        )

    (
        p29_protocol,
        p29_hash,
        p30b_protocol,
        p30b_hash,
        scenario,
        affected,
        c1_gate,
        c1_source_hash,
    ) = load_frozen_scenario(
        args.scenario
    )

    scenario_id = str(
        scenario[
            "scenario_id"
        ]
    )
    scenario_family = str(
        scenario[
            "scenario_family"
        ]
    )
    scenario_label = str(
        scenario[
            "scenario_label"
        ]
    )
    affected_text = (
        " | ".join(
            affected
        )
    )

    p29_authority = (
        validate_program29_authority(
            scenario_id,
            p29_hash,
        )
    )

    paths = scenario_paths(
        scenario_id
    )

    device = resolve_device(
        args.device
    )

    # -------------------------------------------------------------------------
    # Import exact source authorities.
    # -------------------------------------------------------------------------
    p25 = import_from_path(
        P25_SOURCE,
        f"program25b_for_program30_{scenario_id}",
    )

    p30c1 = import_from_path(
        P30C1_SOURCE,
        f"program30c1_for_program30_{scenario_id}",
    )

    # -------------------------------------------------------------------------
    # Program25 scientific authority.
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

    missing = [
        str(x)
        for x in required_p25
        if not Path(x).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Program30C2 missing Program25 "
            "frozen authority:\n"
            + "\n".join(missing)
        )

    p25_run = p25.load_json(
        p25.RUN_INFO_OUT
    )

    if not bool(
        p25_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Authoritative Program25B did not pass."
        )

    p25_guard = p25.load_json(
        p25.P25_GUARD_AMENDMENT
    )

    amended_scope = (
        p25_guard.get(
            "amended_common_scope",
            {},
        )
    )

    if int(
        amended_scope.get(
            "rows",
            -1,
        )
    ) != EXPECTED_ROWS:
        raise RuntimeError(
            "Program25A-R row count changed."
        )

    if int(
        amended_scope.get(
            "stations",
            -1,
        )
    ) != EXPECTED_STATIONS:
        raise RuntimeError(
            "Program25A-R station count changed."
        )

    if (
        p25_guard.get(
            "all_durations_use_same_amended_scope"
        )
        is not True
    ):
        raise RuntimeError(
            "Program25 common-scope contract changed."
        )

    p23 = p25.load_json(
        p25.P23_PROTOCOL
    )
    p23b = p25.load_json(
        p25.P23B_MANIFEST
    )
    cis_run = p25.load_json(
        p25.CIS_TEST_RUN
    )
    grud_run = p25.load_json(
        p25.GRUD_TEST_RUN
    )
    grud_cfg = p25.load_json(
        p25.GRUD_CONFIG
    )
    input_scaler = p25.load_json(
        p25.GRUD_INPUT_SCALER
    )

    if not bool(
        cis_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program23D did not pass."
        )

    if not bool(
        grud_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program21G did not pass."
        )

    # -------------------------------------------------------------------------
    # Frozen Program17 state transform + exact 87-D CIS extraction.
    # -------------------------------------------------------------------------
    p17e = p25.import_module_from_path(
        p25.PROGRAM17E_SOURCE,
        f"program17e_for_program30_{scenario_id}",
    )

    p17b_mod = p25.import_module_from_path(
        p25.PROGRAM17B_SOURCE,
        f"program17b_for_program30_{scenario_id}",
    )

    p17_v12_source = (
        p17b_mod.P17_V12_PATH
    )

    if not p17_v12_source.exists():
        raise FileNotFoundError(
            p17_v12_source
        )

    p17 = p25.import_module_from_path(
        p17_v12_source,
        f"program17v12_for_program30_{scenario_id}",
    )

    p17e.p17_inverse = (
        p17.inverse_scaled_feature
    )
    p17e.p17_scale = (
        p17.scale_raw_feature
    )
    p17e.p17_recompute_globals = (
        p17.recompute_globals
    )

    p17_bundle = p17.load_models(
        "cpu"
    )

    feature_names_96 = list(
        p17_bundle.feature_names
    )
    scaler_96 = (
        p17_bundle.scaler
    )

    if len(
        feature_names_96
    ) != 96:
        raise RuntimeError(
            "Frozen Program17 feature count !=96."
        )

    state_feature_order = list(
        p23b[
            "tensor"
        ][
            "feature_order"
        ]
    )

    if len(
        state_feature_order
    ) != 87:
        raise RuntimeError(
            "Frozen CIS feature count !=87."
        )

    state_index_87 = []

    for name in (
        state_feature_order
    ):
        if name not in feature_names_96:
            raise RuntimeError(
                "CIS feature missing from "
                f"96-D state: {name}"
            )

        state_index_87.append(
            feature_names_96.index(
                name
            )
        )

    ind_idx_96 = (
        p17.indicator_indices(
            feature_names_96
        )
    )

    state_fill_value = float(
        scaler_96.get(
            "scaled_missing_fill_value",
            0.0,
        )
    )

    del p17_bundle
    gc.collect()

    # -------------------------------------------------------------------------
    # Frozen GRU-D scaler + frozen models.
    # -------------------------------------------------------------------------
    input_mean = np.asarray(
        [
            input_scaler[
                "features"
            ][ind][
                "mean"
            ]
            for ind in p25.INDICATORS
        ],
        dtype=np.float32,
    )

    input_std = np.asarray(
        [
            input_scaler[
                "features"
            ][ind][
                "std"
            ]
            for ind in p25.INDICATORS
        ],
        dtype=np.float32,
    )

    if (
        np.any(
            ~np.isfinite(
                input_std
            )
        )
        or np.any(
            input_std <= 0
        )
    ):
        raise RuntimeError(
            "Invalid frozen GRU-D scaler."
        )

    grud_hidden = int(
        grud_cfg[
            "model"
        ][
            "hidden_size"
        ]
        if (
            "model"
            in grud_cfg
            and "hidden_size"
            in grud_cfg[
                "model"
            ]
        )
        else grud_cfg.get(
            "hidden_size",
            64,
        )
    )

    grud_dropout = float(
        grud_cfg[
            "model"
        ][
            "dropout"
        ]
        if (
            "model"
            in grud_cfg
            and "dropout"
            in grud_cfg[
                "model"
            ]
        )
        else grud_cfg.get(
            "dropout",
            0.1,
        )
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
            hidden_size=
                grud_hidden,
            dropout=
                grud_dropout,
        ).to(device)

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        params = int(
            sum(
                x.numel()
                for x
                in model.parameters()
                if x.requires_grad
            )
        )

        if (
            grud_hidden == 64
            and params
            != EXPECTED_GRUD_PARAMS
        ):
            raise RuntimeError(
                "GRU-D parameter count "
                f"changed: {params}"
            )

        grud_models.append(
            (
                seed,
                model,
            )
        )

    # -------------------------------------------------------------------------
    # Frozen CIS-GRU-D models.
    # -------------------------------------------------------------------------
    cis_train_cfg = (
        p23[
            "training_config"
        ]
    )
    cis_arch = (
        p23[
            "architecture"
        ]
    )

    cis_models = []

    for seed in EXPECTED_SEEDS:
        ckpt_path = (
            p25.CIS_CHECKPOINT_DIR
            / (
                f"cis_grud_seed"
                f"{seed}_best.pt"
            )
        )

        ckpt = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=False,
        )

        model = p25.CISGRUD(
            hidden_size=int(
                cis_train_cfg[
                    "hidden_size"
                ]
            ),
            dropout=float(
                cis_train_cfg[
                    "dropout"
                ]
            ),
            per_indicator_state_dim=int(
                cis_arch[
                    "state_indicator_encoder"
                ][
                    "input_dim"
                ]
            ),
            state_indicator_embed_dim=int(
                cis_arch[
                    "state_indicator_encoder"
                ][
                    "output_dim"
                ]
            ),
            state_context_dim=int(
                cis_arch[
                    "state_context_encoder"
                ][
                    "output_dim"
                ]
            ),
        ).to(device)

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        params = int(
            sum(
                x.numel()
                for x
                in model.parameters()
                if x.requires_grad
            )
        )

        if (
            params
            != EXPECTED_CIS_PARAMS
        ):
            raise RuntimeError(
                "CIS parameter count "
                f"changed: {params}"
            )

        cis_models.append(
            (
                seed,
                model,
            )
        )

    # -------------------------------------------------------------------------
    # State sources identical to Program29.
    # -------------------------------------------------------------------------
    raw_files = []

    for year in (
        2022,
        2023,
        2024,
    ):
        files = sorted(
            (
                p25.UNSCALED_STATE_ROOT
                / f"decision_year={year}"
            ).rglob(
                "*.parquet"
            )
        )

        if len(files) != 12:
            raise RuntimeError(
                f"Expected 12 unscaled shards "
                f"for {year}, got {len(files)}."
            )

        raw_files.extend(
            files
        )

    test_state_files = sorted(
        p25.TEST_STATE_ROOT.rglob(
            "*.parquet"
        )
    )

    if len(
        test_state_files
    ) != 12:
        raise RuntimeError(
            "Expected 12 TEST state shards, "
            f"got {len(test_state_files)}."
        )

    # -------------------------------------------------------------------------
    # Output lifecycle — Program30 selected scenario namespace only.
    # -------------------------------------------------------------------------
    paths[
        "root"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    paths[
        "batch_stats"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    paths[
        "batch_status"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    paths[
        "temp"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    final_outputs = [
        paths[
            "station_stats"
        ],
        paths[
            "metrics"
        ],
        paths[
            "validation"
        ],
        paths[
            "run_info"
        ],
    ]

    if args.overwrite:
        safe_remove_within(
            paths[
                "batch_stats"
            ],
            paths[
                "root"
            ],
        )
        safe_remove_within(
            paths[
                "batch_status"
            ],
            paths[
                "root"
            ],
        )

        for x in (
            final_outputs
        ):
            safe_remove_within(
                x,
                paths[
                    "root"
                ],
            )

        paths[
            "batch_stats"
        ].mkdir(
            parents=True,
            exist_ok=True,
        )
        paths[
            "batch_status"
        ].mkdir(
            parents=True,
            exist_ok=True,
        )

    existing_final_outputs = [
        x
        for x in final_outputs
        if x.exists()
    ]

    if (
        existing_final_outputs
        and not args.overwrite
        and not args.resume
    ):
        raise FileExistsError(
            "Final Program30C2 outputs already "
            f"exist for {scenario_id}. "
            "Use --resume to reuse completed batch inference "
            "after a closeout-only failure, or --overwrite "
            "only for an exact frozen rerun."
        )

    # Closeout-only failures may occur after all batch inference is complete.
    # Under --resume, keep all batch predictions/statistics/status files and
    # rebuild only scenario-level derived closeout products.
    if args.resume and existing_final_outputs:
        for x in existing_final_outputs:
            safe_remove_within(
                x,
                paths["root"],
            )

    if not args.resume:
        if (
            list(
                paths[
                    "batch_stats"
                ].glob(
                    "*.parquet"
                )
            )
            or list(
                paths[
                    "batch_status"
                ].glob(
                    "*.json"
                )
            )
        ):
            raise FileExistsError(
                "Partial Program30C2 outputs "
                f"exist for {scenario_id}. "
                "Use --resume or --overwrite."
            )

    # -------------------------------------------------------------------------
    # DuckDB / exact cohort.
    # -------------------------------------------------------------------------
    con = duckdb.connect()

    con.execute(
        f"SET threads="
        f"{max(1, int(args.threads))}"
    )

    con.execute(
        f"SET memory_limit="
        f"'{args.memory_limit}'"
    )

    con.execute(
        "SET temp_directory="
        f"'{qpath(paths['temp'])}'"
    )

    cohort_summary = (
        con.execute(
            f"""
            SELECT
                COUNT(*) AS n,
                COUNT(DISTINCT sample_id)
                    AS unique_samples,
                COUNT(DISTINCT station_id)
                    AS stations,
                MIN(input_end)
                    AS min_input_end,
                MAX(input_end)
                    AS max_input_end
            FROM read_parquet(
                '{qpath(p25.COMMON_COHORT)}'
            )
            """
        )
        .fetchdf()
    )

    if not (
        int(
            cohort_summary.loc[
                0,
                "n",
            ]
        )
        == EXPECTED_ROWS
        and int(
            cohort_summary.loc[
                0,
                "unique_samples",
            ]
        )
        == EXPECTED_ROWS
        and int(
            cohort_summary.loc[
                0,
                "stations",
            ]
        )
        == EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Exact Program25/29 common "
            "cohort contract changed."
        )

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT station_id
            FROM read_parquet(
                '{qpath(p25.COMMON_COHORT)}'
            )
            ORDER BY station_id
            """
        )
        .fetchdf()[
            "station_id"
        ]
        .tolist()
    )

    batch_size = int(
        args.station_batch_size
    )

    batch_count = math.ceil(
        len(stations)
        / batch_size
    )

    # -------------------------------------------------------------------------
    # SQL schemas.
    # -------------------------------------------------------------------------
    raw_file_sql = ", ".join(
        f"'{qpath(x)}'"
        for x in raw_files
    )

    test_file_sql = ", ".join(
        f"'{qpath(x)}'"
        for x in test_state_files
    )

    raw_fields = [
        "station_id",
        "decision_time",
    ]

    for ind in p25.INDICATORS:
        raw_fields.extend([
            f"{ind}__raw_causal_value",
            f"{ind}__update_flag",
            f"{ind}__source_missing_mask",
        ])

    raw_fields_sql = ",\n".join(
        f'"{x}"'
        for x in raw_fields
    )

    state_fields = [
        "station_id",
        "decision_time",
    ] + feature_names_96

    state_fields_sql = ",\n".join(
        f'"{x}"'
        for x in state_fields
    )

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

    sample_fields_sql = ",\n".join(
        f'"{x}"'
        for x in sample_fields
    )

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
        ).fetchdf()[
            "column_name"
        ].astype(str)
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
        ).fetchdf()[
            "column_name"
        ].astype(str)
    )

    if (
        set(
            raw_fields
        )
        - raw_schema
    ):
        raise RuntimeError(
            "Raw fields missing: "
            + str(
                sorted(
                    set(
                        raw_fields
                    )
                    - raw_schema
                )
            )
        )

    if (
        set(
            state_fields
        )
        - state_schema
    ):
        raise RuntimeError(
            "96-D state fields missing: "
            + str(
                sorted(
                    set(
                        state_fields
                    )
                    - state_schema
                )
            )
        )

    # -------------------------------------------------------------------------
    # Authoritative unperturbed d=0 and Program29 24h/r=0 station stats.
    # -------------------------------------------------------------------------
    unperturbed_stats = (
        con.execute(
            f"""
            SELECT *
            FROM read_parquet(
                '{qpath(p25.STATION_STATS_OUT)}'
            )
            WHERE duration_hours = 0
            """
        )
        .fetchdf()
    )

    expected_base_rows = (
        EXPECTED_STATIONS
        * 2
        * len(
            p25.TASKS
        )
    )

    if len(
        unperturbed_stats
    ) != expected_base_rows:
        raise RuntimeError(
            "Program25 d=0 baseline "
            "station-stat row count changed."
        )

    p29_station_stats_path = (
        p29_authority[
            "paths"
        ][
            "station_stats"
        ]
    )

    r0_stats_authority = (
        con.execute(
            f"""
            SELECT *
            FROM read_parquet(
                '{qpath(p29_station_stats_path)}'
            )
            WHERE duration_hours
                = {PRECEDING_OUTAGE_HOURS}
            """
        )
        .fetchdf()
    )

    if len(
        r0_stats_authority
    ) != expected_base_rows:
        raise RuntimeError(
            "Program29 24h/r0 authority "
            "row count changed."
        )

    if (
        r0_stats_authority[
            "station_id"
        ].nunique()
        != EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Program29 24h/r0 station count changed."
        )

    # -------------------------------------------------------------------------
    # Header.
    # -------------------------------------------------------------------------
    print("=" * 128)
    print(
        "Program30C2 — FROZEN "
        "RECOVERY-FROM-OUTAGE INFERENCE"
    )
    print("=" * 128)

    print(
        "scientific_role = "
        "POST_HOC_PARTIAL_CHANNEL_OUTAGE_"
        "RECOVERY_SENSITIVITY"
    )

    print(
        f"scenario_id = "
        f"{scenario_id}"
    )
    print(
        f"scenario_family = "
        f"{scenario_family}"
    )
    print(
        f"scenario_label = "
        f"{scenario_label}"
    )
    print(
        f"affected_channels = "
        f"{affected_text}"
    )
    print(
        f"n_affected_channels = "
        f"{len(affected)}"
    )

    print(
        f"Program29B protocol SHA256 = "
        f"{p29_hash}"
    )
    print(
        f"Program30B protocol SHA256 = "
        f"{p30b_hash}"
    )
    print(
        "Program30C1 recovery equivalence "
        "gate = PASS"
    )
    print(
        f"Program30C1 source SHA256 = "
        f"{c1_source_hash}"
    )

    print(
        "first_access_test = FALSE"
    )
    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        "scenario/recovery-time selection "
        "by performance = FALSE"
    )
    print(
        "r=0 scientific station stats = "
        "REUSED FROM AUTHORITATIVE "
        "PROGRAM29C 24H"
    )
    print(
        "unperturbed reference = "
        "AUTHORITATIVE PROGRAM25B d=0"
    )

    print(
        f"preceding outage = "
        f"{PRECEDING_OUTAGE_HOURS} h"
    )
    print(
        f"recovery grid = "
        f"{RECOVERY_HOURS} h"
    )
    print(
        f"new inference recovery times = "
        f"{NEW_RECOVERY_HOURS} h"
    )

    print(
        f"device = {device}"
    )
    print(
        f"scope rows = "
        f"{EXPECTED_ROWS:,}"
    )
    print(
        f"scope stations = "
        f"{EXPECTED_STATIONS:,}"
    )
    print(
        f"station batches = "
        f"{batch_count}"
    )
    print(
        f"station batch size = "
        f"{batch_size}"
    )

    print()
    print(
        cohort_summary
        .to_string(
            index=False
        )
    )

    total_start = (
        time.perf_counter()
    )

    first_batch_d0_gate = None
    first_batch_r0_gate = None

    # -------------------------------------------------------------------------
    # Station batches.
    # -------------------------------------------------------------------------
    for batch_idx in range(
        batch_count
    ):
        batch_number = (
            batch_idx + 1
        )

        batch_stations = stations[
            batch_idx
            * batch_size:
            (
                batch_idx + 1
            )
            * batch_size
        ]

        station_ids = [
            str(x)
            for x in batch_stations
        ]

        done, old_status = (
            completed_batch(
                paths=paths,
                scenario_id=
                    scenario_id,
                batch_number=
                    batch_number,
                station_ids=
                    station_ids,
                p30b_hash=
                    p30b_hash,
                c1_source_hash=
                    c1_source_hash,
                affected=
                    affected,
            )
        )

        if (
            done
            and args.resume
        ):
            if batch_number == 1:
                first_batch_d0_gate = (
                    old_status.get(
                        "first_batch_d0_prediction_reproduction_gate"
                    )
                )
                first_batch_r0_gate = (
                    old_status.get(
                        "first_batch_r0_program29_station_stat_gate"
                    )
                )

                if not (
                    first_batch_d0_gate
                    and first_batch_d0_gate.get(
                        "pass"
                    )
                    and first_batch_r0_gate
                    and first_batch_r0_gate.get(
                        "pass"
                    )
                ):
                    raise RuntimeError(
                        "Reused batch 1 lacks "
                        "passed runtime gates."
                    )

            print(
                f"{scenario_id} "
                f"batch={batch_number:03d}/"
                f"{batch_count:03d} "
                f"REUSE rows="
                f"{int(old_status['sample_rows']):,}"
            )
            continue

        stats_path, status_path = (
            batch_paths(
                paths,
                scenario_id,
                batch_number,
            )
        )

        safe_remove_within(
            stats_path,
            paths[
                "root"
            ],
        )
        safe_remove_within(
            status_path,
            paths[
                "root"
            ],
        )

        t_batch = (
            time.perf_counter()
        )

        station_sql = ", ".join(
            "'"
            + str(x).replace(
                "'",
                "''",
            )
            + "'"
            for x
            in batch_stations
        )

        samples = (
            con.execute(
                f"""
                SELECT
                    {sample_fields_sql}
                FROM read_parquet(
                    '{qpath(p25.COMMON_COHORT)}'
                )
                WHERE station_id
                    IN ({station_sql})
                ORDER BY
                    station_id,
                    input_end,
                    sample_id
                """
            )
            .fetchdf()
        )

        if samples.empty:
            raise RuntimeError(
                f"Empty sample batch "
                f"{batch_number}."
            )

        for col in (
            "decision_time",
            "input_start",
            "input_end",
        ):
            samples[
                col
            ] = pd.to_datetime(
                samples[
                    col
                ]
            )

        raw_state = (
            con.execute(
                f"""
                SELECT
                    {raw_fields_sql}
                FROM read_parquet(
                    [{raw_file_sql}],
                    hive_partitioning=true
                )
                WHERE station_id
                    IN ({station_sql})
                ORDER BY
                    station_id,
                    decision_time
                """
            )
            .fetchdf()
        )

        state_96_df = (
            con.execute(
                f"""
                SELECT
                    {state_fields_sql}
                FROM read_parquet(
                    [{test_file_sql}],
                    hive_partitioning=true
                )
                WHERE station_id
                    IN ({station_sql})
                ORDER BY
                    station_id,
                    decision_time
                """
            )
            .fetchdf()
        )

        if (
            raw_state.empty
            or state_96_df.empty
        ):
            raise RuntimeError(
                "Empty state source in "
                f"batch={batch_number}."
            )

        raw_state[
            "decision_time"
        ] = pd.to_datetime(
            raw_state[
                "decision_time"
            ]
        )

        state_96_df[
            "decision_time"
        ] = pd.to_datetime(
            state_96_df[
                "decision_time"
            ]
        )

        sample_groups = (
            samples.groupby(
                "station_id",
                sort=False,
            ).indices
        )

        event_registry = (
            p25.build_station_event_registry(
                raw_state
            )
        )

        ext96 = (
            p25.fill_extended_96_state(
                samples,
                sample_groups,
                state_96_df,
                feature_names_96,
                state_fill_value,
            )
        )

        # Frozen labels.
        Y = np.empty(
            (
                len(samples),
                15,
            ),
            dtype=np.float32,
        )

        Y_mask = np.empty(
            (
                len(samples),
                15,
            ),
            dtype=np.uint8,
        )

        task_idx = 0

        for target in p25.TARGETS:
            for h in p25.HORIZONS:
                Y[
                    :,
                    task_idx
                ] = (
                    pd.to_numeric(
                        samples[
                            f"{target}__label_scaled_{h}h"
                        ],
                        errors="coerce",
                    )
                    .to_numpy(
                        dtype=np.float32
                    )
                )

                Y_mask[
                    :,
                    task_idx
                ] = (
                    pd.to_numeric(
                        samples[
                            f"{target}__label_mask_{h}h"
                        ],
                        errors="coerce",
                    )
                    .fillna(
                        0
                    )
                    .to_numpy(
                        dtype=np.uint8
                    )
                )

                task_idx += 1

        station_array = (
            samples[
                "station_id"
            ]
            .astype(str)
            .to_numpy()
        )

        # ---------------------------------------------------------------------
        # Batch 1 runtime safeguards.
        # ---------------------------------------------------------------------
        if batch_number == 1:
            # Ordinary d=0 frozen prediction reproduction gate, same as Program29.
            state0_96, _ = (
                p17e.causal_trailing_block_outage(
                    ext96,
                    0,
                    feature_names_96,
                    scaler_96,
                    ind_idx_96,
                )
            )

            S0 = (
                state0_96[
                    :,
                    :,
                    state_index_87
                ]
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            (
                X0,
                M0,
                D0,
                Xlast0,
                _,
            ) = (
                p25.fill_grud_inputs_for_duration(
                    samples,
                    sample_groups,
                    event_registry,
                    duration_hours=0,
                    input_mean=
                        input_mean,
                    input_std=
                        input_std,
                )
            )

            pred_grud0 = (
                p25.predict_grud_ensemble(
                    grud_models,
                    X0,
                    M0,
                    D0,
                    Xlast0,
                    device,
                )
            )

            pred_cis0 = (
                p25.predict_cis_ensemble(
                    cis_models,
                    X0,
                    M0,
                    D0,
                    S0,
                    Xlast0,
                    device,
                )
            )

            first_batch_d0_gate = (
                p25.first_batch_baseline_prediction_gate(
                    con,
                    samples,
                    pred_cis0,
                    pred_grud0,
                )
            )

            if not bool(
                first_batch_d0_gate.get(
                    "pass"
                )
            ):
                raise RuntimeError(
                    "Program30C2 first-batch "
                    "ordinary d=0 reproduction "
                    "gate failed."
                )

            # Recovery r=0 runtime gate: must reproduce Program29C 24h.
            outage_steps = int(
                PRECEDING_OUTAGE_HOURS
                // p25.GRID_HOURS
            )

            state_r0_96, _ = (
                p30c1.causal_recovery_window_subset(
                    p17e=p17e,
                    x_ext=ext96,
                    outage_steps=
                        outage_steps,
                    recovery_steps=0,
                    feature_names=
                        feature_names_96,
                    scaler=
                        scaler_96,
                    ind_idx=
                        ind_idx_96,
                    affected_indicators=
                        affected,
                )
            )

            S_r0 = (
                state_r0_96[
                    :,
                    :,
                    state_index_87
                ]
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            (
                X_r0,
                M_r0,
                D_r0,
                Xlast_r0,
                _,
            ) = (
                p30c1.fill_grud_inputs_for_recovery_subset(
                    p25=p25,
                    samples=samples,
                    sample_groups=
                        sample_groups,
                    event_registry=
                        event_registry,
                    outage_hours=
                        PRECEDING_OUTAGE_HOURS,
                    recovery_hours=0,
                    input_mean=
                        input_mean,
                    input_std=
                        input_std,
                    affected_indicators=
                        affected,
                )
            )

            pred_grud_r0 = (
                p25.predict_grud_ensemble(
                    grud_models,
                    X_r0,
                    M_r0,
                    D_r0,
                    Xlast_r0,
                    device,
                )
            )

            pred_cis_r0 = (
                p25.predict_cis_ensemble(
                    cis_models,
                    X_r0,
                    M_r0,
                    D_r0,
                    S_r0,
                    Xlast_r0,
                    device,
                )
            )

            first_batch_r0_gate = (
                first_batch_r0_station_stat_gate(
                    p25=p25,
                    scenario_id=
                        scenario_id,
                    authority_batch_path=
                        p29_authority[
                            "paths"
                        ][
                            "batch1_stats"
                        ],
                    stations=
                        station_array,
                    y=Y,
                    mask=
                        Y_mask,
                    pred_cis=
                        pred_cis_r0,
                    pred_grud=
                        pred_grud_r0,
                )
            )

            del (
                state0_96,
                S0,
                X0,
                M0,
                D0,
                Xlast0,
                pred_grud0,
                pred_cis0,
                state_r0_96,
                S_r0,
                X_r0,
                M_r0,
                D_r0,
                Xlast_r0,
                pred_grud_r0,
                pred_cis_r0,
            )
            gc.collect()

        # ---------------------------------------------------------------------
        # Frozen recovery inference: r>0 only.
        # ---------------------------------------------------------------------
        stats_rows = []
        recovery_audits = []

        outage_steps = int(
            PRECEDING_OUTAGE_HOURS
            // p25.GRID_HOURS
        )

        for recovery_hours in (
            NEW_RECOVERY_HOURS
        ):
            t_recovery = (
                time.perf_counter()
            )

            recovery_steps = int(
                recovery_hours
                // p25.GRID_HOURS
            )

            state12_96, state_audit = (
                p30c1.causal_recovery_window_subset(
                    p17e=p17e,
                    x_ext=ext96,
                    outage_steps=
                        outage_steps,
                    recovery_steps=
                        recovery_steps,
                    feature_names=
                        feature_names_96,
                    scaler=
                        scaler_96,
                    ind_idx=
                        ind_idx_96,
                    affected_indicators=
                        affected,
                )
            )

            S = (
                state12_96[
                    :,
                    :,
                    state_index_87
                ]
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            if (
                S.shape
                != (
                    len(samples),
                    12,
                    87,
                )
            ):
                raise RuntimeError(
                    "CIS state shape mismatch "
                    f"at recovery={recovery_hours}h."
                )

            (
                X,
                M,
                Delta,
                X_last0,
                grud_input_audit,
            ) = (
                p30c1.fill_grud_inputs_for_recovery_subset(
                    p25=p25,
                    samples=samples,
                    sample_groups=
                        sample_groups,
                    event_registry=
                        event_registry,
                    outage_hours=
                        PRECEDING_OUTAGE_HOURS,
                    recovery_hours=
                        recovery_hours,
                    input_mean=
                        input_mean,
                    input_std=
                        input_std,
                    affected_indicators=
                        affected,
                )
            )

            if not (
                np.isfinite(
                    X
                ).all()
                and np.isfinite(
                    Delta
                ).all()
                and np.isfinite(
                    X_last0
                ).all()
                and np.isfinite(
                    S
                ).all()
            ):
                raise RuntimeError(
                    "Non-finite recovery model "
                    f"input at r={recovery_hours}h."
                )

            if np.any(
                Delta < 0
            ):
                raise RuntimeError(
                    "Negative Delta at "
                    f"r={recovery_hours}h."
                )

            pred_grud = (
                p25.predict_grud_ensemble(
                    grud_models,
                    X,
                    M,
                    Delta,
                    X_last0,
                    device,
                )
            )

            pred_cis = (
                p25.predict_cis_ensemble(
                    cis_models,
                    X,
                    M,
                    Delta,
                    S,
                    X_last0,
                    device,
                )
            )

            if not (
                np.isfinite(
                    pred_grud
                ).all()
                and np.isfinite(
                    pred_cis
                ).all()
            ):
                raise RuntimeError(
                    "Non-finite prediction at "
                    f"r={recovery_hours}h."
                )

            rows_cis = (
                p25.station_stats_rows(
                    stations=
                        station_array,
                    y=Y,
                    mask=
                        Y_mask,
                    pred=
                        pred_cis,
                    model=
                        "CIS-GRU-D",
                    duration_hours=
                        recovery_hours,
                )
            )

            rows_grud = (
                p25.station_stats_rows(
                    stations=
                        station_array,
                    y=Y,
                    mask=
                        Y_mask,
                    pred=
                        pred_grud,
                    model=
                        "GRU-D",
                    duration_hours=
                        recovery_hours,
                )
            )

            for r in (
                rows_cis
            ):
                r[
                    "recovery_hours"
                ] = r.pop(
                    "duration_hours"
                )
                r.update({
                    "scenario_id":
                        scenario_id,
                    "scenario_family":
                        scenario_family,
                    "scenario_label":
                        scenario_label,
                    "affected_channels":
                        affected_text,
                    "n_affected_channels":
                        len(affected),
                    "preceding_outage_hours":
                        PRECEDING_OUTAGE_HOURS,
                    "condition_source":
                        "PROGRAM30C2_NEW_RECOVERY_INFERENCE",
                })

            for r in (
                rows_grud
            ):
                r[
                    "recovery_hours"
                ] = r.pop(
                    "duration_hours"
                )
                r.update({
                    "scenario_id":
                        scenario_id,
                    "scenario_family":
                        scenario_family,
                    "scenario_label":
                        scenario_label,
                    "affected_channels":
                        affected_text,
                    "n_affected_channels":
                        len(affected),
                    "preceding_outage_hours":
                        PRECEDING_OUTAGE_HOURS,
                    "condition_source":
                        "PROGRAM30C2_NEW_RECOVERY_INFERENCE",
                })

            stats_rows.extend(
                rows_cis
            )
            stats_rows.extend(
                rows_grud
            )

            recovery_audits.append({
                "scenario_id":
                    scenario_id,

                "recovery_hours":
                    int(
                        recovery_hours
                    ),

                "preceding_outage_hours":
                    PRECEDING_OUTAGE_HOURS,

                "outage_steps":
                    int(
                        outage_steps
                    ),

                "recovery_steps":
                    int(
                        recovery_steps
                    ),

                "sample_rows":
                    int(
                        len(samples)
                    ),

                "state_suppressed_update_release_events":
                    int(
                        state_audit.get(
                            "suppressed_update_release_events",
                            0,
                        )
                    ),

                "state_samples_with_any_suppressed_release":
                    int(
                        state_audit.get(
                            "samples_with_any_suppressed_release",
                            0,
                        )
                    ),

                "state_changed_indicator_time_states":
                    int(
                        state_audit.get(
                            "changed_indicator_time_states",
                            0,
                        )
                    ),

                "state_post_block_changed_indicator_time_states":
                    int(
                        state_audit.get(
                            "post_block_changed_indicator_time_states",
                            0,
                        )
                    ),

                "state_changed_samples":
                    int(
                        state_audit.get(
                            "changed_samples",
                            0,
                        )
                    ),

                **grud_input_audit,

                "recovery_seconds":
                    float(
                        time.perf_counter()
                        - t_recovery
                    ),
            })

            del (
                state12_96,
                S,
                X,
                M,
                Delta,
                X_last0,
                pred_grud,
                pred_cis,
            )
            gc.collect()

        batch_stats = (
            pd.DataFrame(
                stats_rows
            )
        )

        expected_batch_stat_rows = (
            len(
                station_ids
            )
            * len(
                NEW_RECOVERY_HOURS
            )
            * 2
            * len(
                p25.TASKS
            )
        )

        if (
            len(
                batch_stats
            )
            != expected_batch_stat_rows
        ):
            raise RuntimeError(
                "Batch station-stat row "
                f"mismatch: {len(batch_stats)} "
                f"!= {expected_batch_stat_rows}"
            )

        col_order = [
            "scenario_id",
            "scenario_family",
            "scenario_label",
            "affected_channels",
            "n_affected_channels",
            "preceding_outage_hours",
            "recovery_hours",
            "condition_source",
            "station_id",
            "model",
            "task",
            "target",
            "horizon_hours",
            "sse",
            "n",
        ]

        batch_stats = (
            batch_stats[
                col_order
            ]
        )

        batch_stats.to_parquet(
            stats_path,
            index=False,
            compression="zstd",
        )

        status = {
            "program":
                PROGRAM,

            "program_version":
                VERSION,

            "scenario_id":
                scenario_id,

            "scenario_family":
                scenario_family,

            "scenario_label":
                scenario_label,

            "program29B_protocol_sha256":
                p29_hash,

            "program30B_protocol_sha256":
                p30b_hash,

            "program30C1_gate_status":
                c1_gate[
                    "status"
                ],

            "program30C1_source_sha256":
                c1_source_hash,

            "batch_number":
                batch_number,

            "complete":
                True,

            "completed_at":
                now_text(),

            "station_ids":
                station_ids,

            "sample_rows":
                int(
                    len(samples)
                ),

            "affected_channels":
                affected,

            "n_affected_channels":
                len(affected),

            "preceding_outage_hours":
                PRECEDING_OUTAGE_HOURS,

            "new_recovery_hours":
                NEW_RECOVERY_HOURS,

            "models":
                [
                    "CIS-GRU-D",
                    "GRU-D",
                ],

            "first_batch_d0_prediction_reproduction_gate":
                (
                    first_batch_d0_gate
                    if batch_number == 1
                    else None
                ),

            "first_batch_r0_program29_station_stat_gate":
                (
                    first_batch_r0_gate
                    if batch_number == 1
                    else None
                ),

            "model_training":
                False,

            "model_refit":
                False,

            "scaler_refit":
                False,

            "test_used_for_tuning":
                False,

            "performance_driven_scenario_selection":
                False,

            "performance_driven_recovery_time_selection":
                False,

            "recovery_time_interpolation":
                False,

            "recovery_audits":
                recovery_audits,
        }

        write_json(
            status_path,
            status,
        )

        print(
            f"{scenario_id} "
            f"batch={batch_number:03d}/"
            f"{batch_count:03d} "
            f"stations={len(station_ids):2d} "
            f"rows={len(samples):,} "
            f"batch_time="
            f"{time.perf_counter()-t_batch:.1f}s "
            f"total="
            f"{(time.perf_counter()-total_start)/60:.1f}min"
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
    # Merge authoritative Program29 r=0 + new r>0 station stats.
    # =========================================================================
    print(
        "\n[MERGE] Building recovery "
        "station sufficient statistics"
    )

    stats_glob = (
        paths[
            "batch_stats"
        ]
        / (
            f"program30C2_{scenario_id}_"
            "station_stats_batch_*.parquet"
        )
    )

    total_processed_samples = 0
    audit_rows = []

    for batch_number in range(
        1,
        batch_count + 1,
    ):
        _, status_path = (
            batch_paths(
                paths,
                scenario_id,
                batch_number,
            )
        )

        if not status_path.exists():
            raise RuntimeError(
                "Missing completed batch "
                f"status: {status_path}"
            )

        status = load_json(
            status_path
        )

        if (
            status.get(
                "complete"
            )
            is not True
        ):
            raise RuntimeError(
                "Incomplete batch status: "
                f"{status_path}"
            )

        total_processed_samples += int(
            status[
                "sample_rows"
            ]
        )

        if batch_number == 1:
            first_batch_d0_gate = (
                status.get(
                    "first_batch_d0_prediction_reproduction_gate"
                )
            )
            first_batch_r0_gate = (
                status.get(
                    "first_batch_r0_program29_station_stat_gate"
                )
            )

        for item in (
            status[
                "recovery_audits"
            ]
        ):
            audit_rows.append({
                "batch_number":
                    batch_number,
                **item,
            })

    if (
        total_processed_samples
        != EXPECTED_ROWS
    ):
        raise RuntimeError(
            "Processed sample rows "
            f"{total_processed_samples} "
            f"!= {EXPECTED_ROWS}"
        )

    # r=0 authority is Program29C's 24-h condition.
    r0_select = f"""
        SELECT
            '{scenario_id}'
                AS scenario_id,
            '{scenario_family.replace("'", "''")}'
                AS scenario_family,
            '{scenario_label.replace("'", "''")}'
                AS scenario_label,
            '{affected_text.replace("'", "''")}'
                AS affected_channels,
            {len(affected)}::INTEGER
                AS n_affected_channels,
            {PRECEDING_OUTAGE_HOURS}::INTEGER
                AS preceding_outage_hours,
            0::INTEGER
                AS recovery_hours,
            'PROGRAM29C_24H_OUTAGE_REUSED'
                AS condition_source,
            station_id,
            model,
            task,
            target,
            horizon_hours,
            sse,
            n
        FROM read_parquet(
            '{qpath(p29_station_stats_path)}'
        )
        WHERE duration_hours
            = {PRECEDING_OUTAGE_HOURS}
    """

    batch_select = f"""
        SELECT
            scenario_id,
            scenario_family,
            scenario_label,
            affected_channels,
            n_affected_channels,
            preceding_outage_hours,
            recovery_hours,
            condition_source,
            station_id,
            model,
            task,
            target,
            horizon_hours,
            sse,
            n
        FROM read_parquet(
            '{qpath(stats_glob)}'
        )
    """

    con.execute(
        f"""
        COPY (
            {r0_select}
            UNION ALL
            {batch_select}
            ORDER BY
                recovery_hours,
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

    station_stats = pd.read_parquet(
        paths[
            "station_stats"
        ]
    )

    expected_total_stat_rows = (
        EXPECTED_STATIONS
        * len(
            RECOVERY_HOURS
        )
        * 2
        * len(
            p25.TASKS
        )
    )

    if (
        len(
            station_stats
        )
        != expected_total_stat_rows
    ):
        raise RuntimeError(
            "Final station-stat row count "
            f"mismatch: {len(station_stats)} "
            f"!= {expected_total_stat_rows}"
        )

    # -------------------------------------------------------------------------
    # Aggregate recovery intervention audit.
    # -------------------------------------------------------------------------
    audit_raw = pd.DataFrame(
        audit_rows
    )

    audit_summary = (
        audit_raw
        .groupby(
            "recovery_hours",
            as_index=False,
        )
        .agg(
            sample_rows=(
                "sample_rows",
                "sum",
            ),

            state_suppressed_update_release_events=(
                "state_suppressed_update_release_events",
                "sum",
            ),

            state_samples_with_any_suppressed_release=(
                "state_samples_with_any_suppressed_release",
                "sum",
            ),

            state_changed_indicator_time_states=(
                "state_changed_indicator_time_states",
                "sum",
            ),

            state_post_block_changed_indicator_time_states=(
                "state_post_block_changed_indicator_time_states",
                "sum",
            ),

            state_changed_samples=(
                "state_changed_samples",
                "sum",
            ),

            suppressed_grud_valid_update_events_on_model_grid=(
                "suppressed_grud_valid_update_events_on_model_grid",
                "sum",
            ),

            samples_with_suppressed_grud_grid_valid_update=(
                "samples_with_suppressed_grud_grid_valid_update",
                "sum",
            ),

            recovery_seconds=(
                "recovery_seconds",
                "sum",
            ),
        )
    )

    audit_summary[
        "state_affected_sample_fraction"
    ] = (
        audit_summary[
            "state_samples_with_any_suppressed_release"
        ]
        / EXPECTED_ROWS
    )

    audit_summary[
        "grud_grid_affected_sample_fraction"
    ] = (
        audit_summary[
            "samples_with_suppressed_grud_grid_valid_update"
        ]
        / EXPECTED_ROWS
    )

    r0_audit = pd.DataFrame([
        {
            "recovery_hours":
                0,

            "sample_rows":
                EXPECTED_ROWS,

            "state_suppressed_update_release_events":
                np.nan,

            "state_samples_with_any_suppressed_release":
                np.nan,

            "state_changed_indicator_time_states":
                np.nan,

            "state_post_block_changed_indicator_time_states":
                np.nan,

            "state_changed_samples":
                np.nan,

            "suppressed_grud_valid_update_events_on_model_grid":
                np.nan,

            "samples_with_suppressed_grud_grid_valid_update":
                np.nan,

            "recovery_seconds":
                0.0,

            "state_affected_sample_fraction":
                np.nan,

            "grud_grid_affected_sample_fraction":
                np.nan,

            "condition_source":
                "PROGRAM29C_24H_OUTAGE_REUSED",
        }
    ])

    audit_summary[
        "condition_source"
    ] = (
        "PROGRAM30C2_NEW_RECOVERY_INFERENCE"
    )

    audit_summary = (
        pd.concat(
            [
                r0_audit,
                audit_summary,
            ],
            ignore_index=True,
        )
        .sort_values(
            "recovery_hours"
        )
        .reset_index(
            drop=True
        )
    )

    audit_summary.insert(
        0,
        "scenario_id",
        scenario_id,
    )

    audit_summary.insert(
        1,
        "affected_channels",
        affected_text,
    )

    # -------------------------------------------------------------------------
    # Metrics / descriptive recovery boundaries.
    # -------------------------------------------------------------------------
    (
        task_metrics,
        macro_metrics,
        macro_contrast,
        target_macro,
        horizon_macro,
    ) = compute_recovery_metrics(
        station_stats=
            station_stats,
        unperturbed_stats=
            unperturbed_stats,
    )

    return_boundaries = (
        recovery_return_boundaries(
            macro_metrics
        )
    )

    for df in (
        task_metrics,
        macro_metrics,
        macro_contrast,
        target_macro,
        horizon_macro,
        return_boundaries,
    ):
        df.insert(
            0,
            "scenario_id",
            scenario_id,
        )

    # -------------------------------------------------------------------------
    # Exact point r=0 reproduction from Program29 final station stats.
    # -------------------------------------------------------------------------
    r0_final = (
        station_stats.loc[
            station_stats[
                "recovery_hours"
            ] == 0,
            [
                "station_id",
                "model",
                "task",
                "sse",
                "n",
            ],
        ]
        .copy()
        .sort_values(
            [
                "station_id",
                "model",
                "task",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    p29_r0 = (
        r0_stats_authority[
            [
                "station_id",
                "model",
                "task",
                "sse",
                "n",
            ]
        ]
        .copy()
        .sort_values(
            [
                "station_id",
                "model",
                "task",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    r0_final[
        "station_id"
    ] = (
        r0_final[
            "station_id"
        ].astype(str)
    )

    p29_r0[
        "station_id"
    ] = (
        p29_r0[
            "station_id"
        ].astype(str)
    )

    r0_authority_exact = bool(
        r0_final[
            [
                "station_id",
                "model",
                "task",
                "n",
            ]
        ].equals(
            p29_r0[
                [
                    "station_id",
                    "model",
                    "task",
                    "n",
                ]
            ]
        )
        and np.array_equal(
            r0_final[
                "sse"
            ].to_numpy(
                dtype=np.float64
            ),
            p29_r0[
                "sse"
            ].to_numpy(
                dtype=np.float64
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Hard validation.
    # -------------------------------------------------------------------------
    recovery_set = sorted(
        macro_metrics[
            "recovery_hours"
        ]
        .unique()
        .astype(int)
        .tolist()
    )

    new_audit = (
        audit_summary.loc[
            audit_summary[
                "recovery_hours"
            ] > 0
        ]
    )

    checks = {
        "program29B_protocol_hash_exact":
            p29_hash
            == EXPECTED_P29_HASH,

        "program30B_protocol_hash_exact":
            p30b_hash
            == EXPECTED_P30B_HASH,

        "program30C1_gate_pass":
            c1_gate.get(
                "status"
            )
            == "PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS"
            and int(
                c1_gate.get(
                    "checks_failed",
                    -1,
                )
            )
            == 0,

        "program30C1_source_hash_exact":
            c1_source_hash
            == EXPECTED_P30C1_SOURCE_SHA256,

        "authoritative_program29_scenario_pass":
            p29_authority[
                "run"
            ].get(
                "hard_validation_pass"
            )
            is True,

        "selected_scenario_is_frozen":
            scenario_id
            in EXPECTED_SCENARIOS,

        "exact_processed_sample_rows":
            total_processed_samples
            == EXPECTED_ROWS,

        "station_stats_exact_station_count":
            station_stats[
                "station_id"
            ].nunique()
            == EXPECTED_STATIONS,

        "recovery_grid_exact":
            recovery_set
            == RECOVERY_HOURS,

        "models_exact":
            set(
                macro_metrics[
                    "model"
                ].unique()
            )
            == {
                "CIS-GRU-D",
                "GRU-D",
            },

        "every_recovery_model_15_tasks":
            bool(
                task_metrics
                .groupby(
                    [
                        "recovery_hours",
                        "model",
                    ]
                )[
                    "task"
                ]
                .nunique()
                .eq(
                    15
                )
                .all()
            ),

        "all_primary_metrics_finite":
            bool(
                np.isfinite(
                    task_metrics[
                        [
                            "nrmse_train_std",
                            "recovery_gain_vs_r0",
                            "residual_degradation_vs_unperturbed",
                        ]
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )
                .all()
                and np.isfinite(
                    macro_metrics[
                        [
                            "macro_nrmse_train_std",
                            "recovery_gain_vs_r0",
                            "residual_degradation_vs_unperturbed",
                        ]
                    ]
                    .to_numpy(
                        dtype=float
                    )
                )
                .all()
            ),

        "r0_scientific_stats_reused_from_program29":
            r0_authority_exact,

        "first_batch_d0_prediction_reproduction_gate":
            bool(
                first_batch_d0_gate
                and first_batch_d0_gate.get(
                    "pass"
                )
            ),

        "first_batch_r0_program29_station_stat_gate":
            bool(
                first_batch_r0_gate
                and first_batch_r0_gate.get(
                    "pass"
                )
            ),

        "every_new_recovery_condition_suppresses_state_releases":
            bool(
                (
                    new_audit[
                        "state_suppressed_update_release_events"
                    ]
                    > 0
                ).all()
            ),

        "every_new_recovery_condition_changes_state":
            bool(
                (
                    new_audit[
                        "state_changed_indicator_time_states"
                    ]
                    > 0
                ).all()
            ),

        # GRU-D X/M live on the 12-step 44-h model grid. At r=48 h,
        # the frozen 24-h blackout is entirely before input_start, so zero
        # suppressed *on-grid* events is structurally expected. Pre-window
        # outage history may still affect X_last0/Delta.
        "every_recovery_with_blackout_overlap_model_grid_suppresses_grud_grid_events":
            bool(
                (
                    new_audit.loc[
                        new_audit["recovery_hours"]
                        <= int((p25.HISTORY_STEPS - 1) * p25.GRID_HOURS),
                        "suppressed_grud_valid_update_events_on_model_grid",
                    ]
                    > 0
                ).all()
            ),

        "recovery_conditions_fully_before_model_grid_have_zero_grud_grid_suppression":
            bool(
                (
                    new_audit.loc[
                        new_audit["recovery_hours"]
                        > int((p25.HISTORY_STEPS - 1) * p25.GRID_HOURS),
                        "suppressed_grud_valid_update_events_on_model_grid",
                    ]
                    == 0
                ).all()
            ),

        "no_decimal_recovery_boundary_interpolation":
            bool(
                (
                    return_boundaries[
                        "interpolated"
                    ]
                    == False
                ).all()
            ),

        "model_training_false":
            True,

        "model_refit_false":
            True,

        "scaler_refit_false":
            True,

        "test_used_for_tuning_false":
            True,

        "scenario_selection_by_performance_false":
            True,

        "recovery_time_selection_by_performance_false":
            True,

        "model_change_false":
            True,

        "first_access_test_false":
            True,
    }

    hard_pass = all(
        checks.values()
    )

    validation_df = (
        pd.DataFrame([
            {
                "check":
                    k,
                "status":
                    (
                        "PASS"
                        if v
                        else "FAIL"
                    ),
            }
            for k, v
            in checks.items()
        ])
    )

    # -------------------------------------------------------------------------
    # Write metrics + validation.
    # -------------------------------------------------------------------------
    with pd.ExcelWriter(
        paths[
            "metrics"
        ],
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([
            {
                "scenario_id":
                    scenario_id,

                "scenario_family":
                    scenario_family,

                "scenario_label":
                    scenario_label,

                "affected_channels":
                    affected_text,

                "n_affected_channels":
                    len(affected),

                "program29B_protocol_sha256":
                    p29_hash,

                "program30B_protocol_sha256":
                    p30b_hash,

                "program30C1_source_sha256":
                    c1_source_hash,

                "preceding_outage_hours":
                    PRECEDING_OUTAGE_HOURS,

                "recovery_grid_hours":
                    ", ".join(
                        str(x)
                        for x
                        in RECOVERY_HOURS
                    ),

                "r0_source":
                    "AUTHORITATIVE_PROGRAM29C_24H_STATION_STATS",

                "unperturbed_source":
                    "AUTHORITATIVE_PROGRAM25B_D0_STATION_STATS",

                "inferential_statistics":
                    "PENDING_PROGRAM30D",
            }
        ]).to_excel(
            writer,
            sheet_name="scenario",
            index=False,
        )

        macro_contrast.to_excel(
            writer,
            sheet_name="macro_contrast",
            index=False,
        )

        macro_metrics.to_excel(
            writer,
            sheet_name="model_macro",
            index=False,
        )

        task_metrics.to_excel(
            writer,
            sheet_name="task_metrics",
            index=False,
        )

        target_macro.to_excel(
            writer,
            sheet_name="target_macro",
            index=False,
        )

        horizon_macro.to_excel(
            writer,
            sheet_name="horizon_macro",
            index=False,
        )

        return_boundaries.to_excel(
            writer,
            sheet_name="return_boundaries",
            index=False,
        )

        audit_summary.to_excel(
            writer,
            sheet_name="recovery_audit",
            index=False,
        )

    with pd.ExcelWriter(
        paths[
            "validation"
        ],
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([
            {
                "program":
                    PROGRAM,

                "version":
                    VERSION,

                "scientific_role":
                    "POST_HOC_PARTIAL_CHANNEL_OUTAGE_RECOVERY_SENSITIVITY",

                "scenario_id":
                    scenario_id,

                "program29B_protocol_sha256":
                    p29_hash,

                "program30B_protocol_sha256":
                    p30b_hash,

                "program30C1_gate":
                    c1_gate[
                        "status"
                    ],

                "program30C1_source_sha256":
                    c1_source_hash,

                "first_access_test":
                    False,

                "model_training":
                    False,

                "model_refit":
                    False,

                "scaler_refit":
                    False,

                "test_used_for_tuning":
                    False,

                "scenario_selection_by_performance":
                    False,

                "recovery_time_selection_by_performance":
                    False,

                "recovery_time_interpolation":
                    False,

                "hard_validation_pass":
                    hard_pass,
            }
        ]).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )

        validation_df.to_excel(
            writer,
            sheet_name="checks",
            index=False,
        )

        cohort_summary.to_excel(
            writer,
            sheet_name="scope_audit",
            index=False,
        )

        audit_summary.to_excel(
            writer,
            sheet_name="recovery_audit",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Run info.
    # -------------------------------------------------------------------------
    run_info = {
        "program":
            PROGRAM,

        "version":
            VERSION,

        "run_time":
            now_text(),

        "scientific_role":
            "POST_HOC_PARTIAL_CHANNEL_OUTAGE_RECOVERY_SENSITIVITY",

        "scenario": {
            "scenario_id":
                scenario_id,

            "scenario_family":
                scenario_family,

            "scenario_label":
                scenario_label,

            "affected_channels":
                affected,

            "n_affected_channels":
                len(affected),
        },

        "program29B_protocol_sha256":
            p29_hash,

        "program30B_protocol_sha256":
            p30b_hash,

        "program30C1_equivalence_gate": {
            "status":
                c1_gate[
                    "status"
                ],

            "checks_total":
                c1_gate.get(
                    "checks_total"
                ),

            "checks_failed":
                c1_gate.get(
                    "checks_failed"
                ),

            "max_numerical_difference":
                c1_gate.get(
                    "max_numerical_difference_over_checks"
                ),

            "r0_exact_equivalence":
                c1_gate.get(
                    "r0_exact_equivalence_to_program29C2_24h"
                ),

            "source_sha256":
                c1_source_hash,
        },

        "authoritative_program29_r0": {
            "scenario_run_info":
                str(
                    p29_authority[
                        "paths"
                    ][
                        "run_info"
                    ]
                ),

            "station_stats":
                str(
                    p29_station_stats_path
                ),

            "source_duration_hours":
                PRECEDING_OUTAGE_HOURS,

            "mapped_recovery_hours":
                0,

            "reused_not_regenerated":
                True,
        },

        "unperturbed_reference": {
            "station_stats":
                str(
                    p25.STATION_STATS_OUT
                ),

            "duration_hours":
                0,
        },

        "first_access_test":
            False,

        "upstream_2024_already_seen":
            True,

        "2024_read":
            True,

        "2024_use":
            "frozen controlled partial-channel recovery sensitivity only",

        "model_training":
            False,

        "model_refit":
            False,

        "scaler_refit":
            False,

        "test_used_for_tuning":
            False,

        "scenario_selection_by_performance":
            False,

        "recovery_time_selection_by_performance":
            False,

        "recovery_time_interpolation":
            False,

        "model_change":
            False,

        "exact_scope": {
            "rows":
                EXPECTED_ROWS,

            "stations":
                EXPECTED_STATIONS,

            "scope_rule":
                "Program25A-R exact 72h guard-evaluable common cohort",
        },

        "preceding_outage_hours":
            PRECEDING_OUTAGE_HOURS,

        "recovery_hours":
            RECOVERY_HOURS,

        "new_inference_recovery_hours":
            NEW_RECOVERY_HOURS,

        "models":
            [
                "CIS-GRU-D",
                "GRU-D",
            ],

        "recovery_operator": {
            "source":
                str(
                    P30C1_SOURCE
                ),

            "program30C1_gate":
                str(
                    P30C1_GATE
                ),

            "bounded_blackout_interval":
                "(input_end-r-24h, input_end-r]",

            "affected_channels_only":
                affected,

            "r0_exact_program29_24h_equivalence_validated":
                True,
        },

        "first_batch_d0_prediction_reproduction_gate":
            first_batch_d0_gate,

        "first_batch_r0_program29_station_stat_gate":
            first_batch_r0_gate,

        "descriptive_results": {
            "recovery_curve":
                macro_contrast.to_dict(
                    orient="records"
                ),

            "return_boundaries":
                return_boundaries.to_dict(
                    orient="records"
                ),
        },

        "inferential_status":
            "PENDING_PROGRAM30D_5000_STATION_CLUSTER_BOOTSTRAP_AND_FOUR_PRESPECIFIED_BH_FDR_FAMILIES",

        "outputs": {
            "station_sufficient_statistics":
                str(
                    paths[
                        "station_stats"
                    ]
                ),

            "metrics":
                str(
                    paths[
                        "metrics"
                    ]
                ),

            "validation":
                str(
                    paths[
                        "validation"
                    ]
                ),
        },

        "hard_validation_pass":
            hard_pass,

        "closeout_validation_semantics": {
            "model_grid_span_hours":
                int((p25.HISTORY_STEPS - 1) * p25.GRID_HOURS),
            "grud_grid_suppression_rule":
                "Positive on-grid suppression is required only while the frozen blackout overlaps the 12-step GRU-D model grid; zero on-grid suppression is expected when the blackout is fully pre-window.",
            "batch_inference_reused_under_resume":
                bool(args.resume),
            "compatible_batch_versions":
                sorted(COMPATIBLE_BATCH_VERSIONS),
            "scientific_inference_semantics_changed":
                False,
        },

        "checks":
            checks,

        "elapsed_seconds":
            float(
                time.perf_counter()
                - total_start
            ),

        "next_stage": (
            "Review this scenario. If PASS, continue remaining "
            "frozen Program30C2 scenarios. After all 12 are complete, "
            "run Program30D statistical closeout."
        ),
    }

    write_json(
        paths[
            "run_info"
        ],
        run_info,
    )

    if not hard_pass:
        failed = [
            k
            for k, v
            in checks.items()
            if not v
        ]

        raise RuntimeError(
            "Program30C2 hard validation "
            "failed: "
            + ", ".join(
                failed
            )
        )

    # -------------------------------------------------------------------------
    # Terminal closeout.
    # -------------------------------------------------------------------------
    print(
        "\n"
        + "=" * 128
    )
    print(
        "PROGRAM30C2 SCENARIO COMPLETE"
    )
    print(
        "=" * 128
    )

    print(
        f"Program30C2 status = "
        f"PROGRAM30C2_{scenario_id}_PASS"
    )
    print(
        f"scenario_id = "
        f"{scenario_id}"
    )
    print(
        f"scenario_family = "
        f"{scenario_family}"
    )
    print(
        f"affected_channels = "
        f"{affected_text}"
    )
    print(
        f"n_affected_channels = "
        f"{len(affected)}"
    )
    print(
        f"hard_validation_pass = "
        f"{hard_pass}"
    )

    print(
        f"Program29B protocol SHA256 = "
        f"{p29_hash}"
    )
    print(
        f"Program30B protocol SHA256 = "
        f"{p30b_hash}"
    )
    print(
        "Program30C1 equivalence gate = PASS"
    )

    print(
        "r=0 scientific stats reused from "
        "Program29C 24h = True"
    )

    print(
        "first-batch ordinary d=0 "
        "reproduction gate = "
        f"{bool(first_batch_d0_gate and first_batch_d0_gate.get('pass'))}"
    )

    print(
        "first-batch r=0 Program29 "
        "station-stat gate = "
        f"{bool(first_batch_r0_gate and first_batch_r0_gate.get('pass'))}"
    )

    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        "scenario/recovery-time selection "
        "by performance = FALSE"
    )

    print()
    print(
        "Recovery response:"
    )

    print(
        macro_contrast[
            [
                "recovery_hours",
                "cis_macro_nrmse",
                "cis_recovery_gain_vs_r0",
                "cis_residual_degradation",
                "cis_recovery_fraction",
                "grud_macro_nrmse",
                "grud_recovery_gain_vs_r0",
                "grud_residual_degradation",
                "grud_recovery_fraction",
                "delta_cis_minus_grud",
            ]
        ]
        .to_string(
            index=False
        )
    )

    print()
    print(
        "Descriptive return-within-"
        "baseline boundaries:"
    )

    print(
        return_boundaries[
            [
                "model",
                "threshold",
                "reported_boundary",
                "status",
            ]
        ]
        .to_string(
            index=False
        )
    )

    print()
    print(
        f"Station stats: "
        f"{paths['station_stats']}"
    )
    print(
        f"Metrics      : "
        f"{paths['metrics']}"
    )
    print(
        f"Validation   : "
        f"{paths['validation']}"
    )
    print(
        f"Run info     : "
        f"{paths['run_info']}"
    )

    print()
    print(
        "STOP HERE. Review this Program30C2 "
        "scenario before running the next "
        "frozen scenario. Do not alter the "
        "Program30B recovery protocol."
    )
    print(
        "=" * 128
    )

    con.close()


if __name__ == "__main__":
    main()