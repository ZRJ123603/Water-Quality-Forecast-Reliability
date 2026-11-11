from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import gc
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
import torch.nn as nn


# =============================================================================
# Program25B
# Frozen controlled contiguous-outage evaluation
#
# Scientific role
# -----------------------------------------------------------------------------
# POST_HOC_CONTROLLED_OUTAGE_ROBUSTNESS_EVALUATION
#
# This program performs deterministic frozen inference only.
# It does NOT:
#   - train/refit either model
#   - refit any scaler
#   - tune any hyperparameter
#   - change the outage duration grid
#   - select durations by observed performance
#   - interpolate a decimal failure boundary
#
# Models
# -----------------------------------------------------------------------------
#   1) frozen 3-seed CIS-GRU-D ensemble
#   2) frozen 3-seed canonical GRU-D ensemble
#
# Exact scope
# -----------------------------------------------------------------------------
#   Program25A-R exact 72h guard-evaluable common 2024 cohort:
#       2,723,227 samples
#       1,723 stations
#   This is a pre-inference feasibility subset of the original
#   Program12 / Program21G / Program23D 2,730,449-row cohort.
#
# Outage intervention
# -----------------------------------------------------------------------------
#   all 9 core indicators
#   trailing network-wide release blackout
#   interval for d>0: (input_end-d, input_end]
#
# CIS monitoring-state propagation
# -----------------------------------------------------------------------------
#   Reuses the already-audited Program17 v1.3 causal trailing-block transform
#   on the frozen 96-D Program09/11 state tensor, then extracts the exact 87
#   state channels frozen for CIS-GRU-D.
#
# GRU-D reconstruction
# -----------------------------------------------------------------------------
#   X / M / Delta / X_last0 are rebuilt directly from the continuous causal
#   valid-update timeline after suppressing all valid updates inside the same
#   trailing blackout interval.
#
# Program25C will perform the frozen paired station-cluster bootstrap and final
# failure-boundary statistical closeout from the station sufficient statistics
# produced here.
# =============================================================================


PROGRAM = "25B_run_frozen_contiguous_outage_evaluation_v1_3.py"
VERSION = "program25B_v1.3_2026-08-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'

# -----------------------------------------------------------------------------
# Program25A frozen protocol
# -----------------------------------------------------------------------------
P25_PROTOCOL = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/contiguous_outage_failure_boundary_frozen_protocol.json'
)
P25A_RUN = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/program25A_run_info.json'
)

# -----------------------------------------------------------------------------
# Exact common 2024 cohort
# -----------------------------------------------------------------------------
P25_GUARD_ROOT = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/guard_evaluable_cohort'
)
P25_GUARD_AMENDMENT = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/guard_evaluable_cohort/program25A_R_protocol_amendment.json'
)
P25_GUARD_RUN = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/guard_evaluable_cohort/program25A_R_run_info.json'
)

COMMON_COHORT = (
    _ems_work_root() / 'data/interim/program25/contiguous_outage_failure_boundary/guard_evaluable_cohort/program25_exact72h_guard_evaluable_cohort.parquet'
)

# -----------------------------------------------------------------------------
# Program21 GRU-D frozen assets
# -----------------------------------------------------------------------------
P21_FORMAL = (
    _ems_work_root() / 'data/interim/program21/grud_formal'
)
GRUD_CONFIG = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_frozen_config.json'
)
GRUD_INPUT_SCALER = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_input_scaler.json'
)
GRUD_CHECKPOINT_DIR = (
    _ems_work_root() / 'data/outputs/program21/grud_formal/checkpoints'
)
GRUD_TEST_PRED = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/grud_test2024_predictions_ensemble.parquet'
)
GRUD_TEST_METRICS = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/program21G_grud_test2024_metrics.xlsx'
)
GRUD_TEST_RUN = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/program21G_run_info.json'
)

# -----------------------------------------------------------------------------
# Program23 CIS-GRU-D frozen assets
# -----------------------------------------------------------------------------
P23_INTERIM = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud'
)
P23_PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)
P23B_MANIFEST = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
)
CIS_CHECKPOINT_DIR = (
    _ems_work_root() / 'data/outputs/program23/state_aware_grud/checkpoints'
)
CIS_TEST_PRED = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/cis_grud_test2024_predictions_ensemble.parquet'
)
CIS_TEST_METRICS = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/program23D_cis_grud_test2024_metrics.xlsx'
)
CIS_TEST_RUN = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/program23D_run_info.json'
)

# -----------------------------------------------------------------------------
# State sources
# -----------------------------------------------------------------------------
# Raw continuous causal source for GRU-D.
UNSCALED_STATE_ROOT = (
    _ems_work_root() / 'data/model_dataset/unscaled_samples'
)

# Frozen 96-D standardized state for Program17 causal state propagation.
TEST_STATE_ROOT = (
    _ems_work_root() / 'data/model_input/test/state_shards'
)

# Existing, audited Program17 implementation.
PROGRAM17E_SOURCE = (
    _ems_code_root() / 'data/python/17_run_block_outage_tests_v1_3.py'
)
PROGRAM17B_SOURCE = (
    _ems_code_root() / 'data/python/17_run_robustness_tests_v1_3.py'
)

# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------
OUT_ROOT = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage'
)
BATCH_STATS_DIR = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/batch_station_stats'
)
BATCH_STATUS_DIR = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/batch_status'
)
TEMP_DIR = (
    _ems_work_root() / 'data/interim/program25/duckdb_temp_program25B'
)

STATION_STATS_OUT = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_station_sufficient_statistics.parquet'
)
METRICS_OUT = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_contiguous_outage_metrics.xlsx'
)
VALIDATION_OUT = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_validation.xlsx'
)
RUN_INFO_OUT = (
    _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_run_info.json'
)

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723

HISTORY_STEPS = 12
GRID_HOURS = 4
MAX_OUTAGE_HOURS = 72
MAX_OUTAGE_STEPS = 18

# 12 final model steps + 7 guard steps = 19 states from t-72h ... t.
GUARD_STEPS = 7
EXT_STEPS = HISTORY_STEPS + GUARD_STEPS

DEFAULT_STATION_BATCH_SIZE = 16
INFERENCE_BATCH_SIZE = 256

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

EXPECTED_DURATIONS = [
    0, 4, 8, 12, 16, 24, 32, 48, 72
]

SEEDS = [2026, 2027, 2028]
EXPECTED_CIS_PARAMS = 21_561
EXPECTED_GRUD_PARAMS = 17_761


# =============================================================================
# Generic utilities
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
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
        default=DEFAULT_STATION_BATCH_SIZE,
        help="Computational batching only; does not change scientific scope.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
    )
    return p.parse_args()


def now_text():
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
):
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


def require_paths(paths):
    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Program25B missing required frozen assets:\n"
            + "\n".join(missing)
        )


def safe_remove(path: Path):
    if path.is_dir():
        shutil.rmtree(
            path,
            ignore_errors=True,
        )
    elif path.exists():
        path.unlink()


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


def import_module_from_path(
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
        .module_from_spec(
            spec
        )
    )
    sys.modules[
        module_name
    ] = module
    spec.loader.exec_module(
        module
    )
    return module


# =============================================================================
# Frozen model definitions
# =============================================================================

class GRUD(nn.Module):
    def __init__(
        self,
        input_size=9,
        hidden_size=64,
        output_size=15,
        dropout=0.1,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.gamma_x_w = (
            nn.Parameter(
                torch.zeros(
                    input_size
                )
            )
        )
        self.gamma_x_b = (
            nn.Parameter(
                torch.zeros(
                    input_size
                )
            )
        )

        self.gamma_h = nn.Linear(
            input_size,
            hidden_size,
            bias=True,
        )

        self.gru_cell = nn.GRUCell(
            input_size * 2,
            hidden_size,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.head = nn.Linear(
            hidden_size,
            output_size,
        )

    def forward(
        self,
        X,
        M,
        Delta,
        X_last0,
    ):
        batch_size = (
            X.shape[0]
        )

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = X_last0

        x_mean = torch.zeros(
            1,
            self.input_size,
            dtype=X.dtype,
            device=X.device,
        )

        for t in range(
            X.shape[1]
        ):
            x_t = X[:, t, :]
            m_t = M[:, t, :]
            d_t = Delta[:, t, :]

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w
                    * d_t
                    + self.gamma_x_b
                )
            )

            gamma_h = torch.exp(
                -torch.relu(
                    self.gamma_h(
                        d_t
                    )
                )
            )

            h_decay = (
                gamma_h
                * h
            )

            x_decay = (
                gamma_x
                * x_last
                + (
                    1.0
                    - gamma_x
                )
                * x_mean
            )

            x_hat = (
                m_t
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_decay
            )

            h = self.gru_cell(
                torch.cat(
                    [
                        x_hat,
                        m_t,
                    ],
                    dim=-1,
                ),
                h_decay,
            )

            x_last = (
                m_t
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_last
            )

        return self.head(
            self.dropout(
                h
            )
        )


class CISGRUD(nn.Module):
    def __init__(
        self,
        input_size=9,
        hidden_size=64,
        output_size=15,
        dropout=0.1,
        per_indicator_state_dim=9,
        state_indicator_embed_dim=4,
        global_state_dim=6,
        state_context_dim=16,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.per_indicator_state_dim = (
            per_indicator_state_dim
        )
        self.state_indicator_embed_dim = (
            state_indicator_embed_dim
        )

        self.gamma_x_w = nn.Parameter(
            torch.zeros(
                input_size
            )
        )

        self.gamma_x_b = nn.Parameter(
            torch.zeros(
                input_size
            )
        )

        self.gamma_h = nn.Linear(
            input_size,
            hidden_size,
            bias=True,
        )

        self.state_indicator_encoder = (
            nn.Sequential(
                nn.Linear(
                    per_indicator_state_dim,
                    state_indicator_embed_dim,
                ),
                nn.GELU(),
            )
        )

        context_in = (
            9
            * state_indicator_embed_dim
            + global_state_dim
        )

        self.state_context_encoder = (
            nn.Sequential(
                nn.Linear(
                    context_in,
                    state_context_dim,
                ),
                nn.GELU(),
                nn.Dropout(
                    dropout
                ),
            )
        )

        self.gru_cell = nn.GRUCell(
            input_size * 2
            + state_context_dim,
            hidden_size,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.head = nn.Linear(
            hidden_size,
            output_size,
        )

    def forward(
        self,
        X,
        M,
        Delta,
        S,
        X_last0,
    ):
        batch_size = (
            X.shape[0]
        )

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            dtype=X.dtype,
            device=X.device,
        )

        x_last = X_last0

        x_mean = torch.zeros(
            1,
            self.input_size,
            dtype=X.dtype,
            device=X.device,
        )

        for t in range(
            X.shape[1]
        ):
            x_t = X[:, t, :]
            m_t = M[:, t, :]
            d_t = Delta[:, t, :]
            s_t = S[:, t, :]

            gamma_x = torch.exp(
                -torch.relu(
                    self.gamma_x_w
                    * d_t
                    + self.gamma_x_b
                )
            )

            gamma_h = torch.exp(
                -torch.relu(
                    self.gamma_h(
                        d_t
                    )
                )
            )

            h_decay = (
                gamma_h
                * h
            )

            x_decay = (
                gamma_x
                * x_last
                + (
                    1.0
                    - gamma_x
                )
                * x_mean
            )

            x_hat = (
                m_t
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_decay
            )

            indicator_state = (
                s_t[:, :81]
                .reshape(
                    batch_size,
                    9,
                    self.per_indicator_state_dim,
                )
            )

            global_state = (
                s_t[:, 81:]
            )

            indicator_embed = (
                self
                .state_indicator_encoder(
                    indicator_state
                )
            )

            indicator_flat = (
                indicator_embed
                .reshape(
                    batch_size,
                    9
                    * self
                    .state_indicator_embed_dim,
                )
            )

            context = (
                self
                .state_context_encoder(
                    torch.cat(
                        [
                            indicator_flat,
                            global_state,
                        ],
                        dim=-1,
                    )
                )
            )

            h = self.gru_cell(
                torch.cat(
                    [
                        x_hat,
                        m_t,
                        context,
                    ],
                    dim=-1,
                ),
                h_decay,
            )

            x_last = (
                m_t
                * x_t
                + (
                    1.0
                    - m_t
                )
                * x_last
            )

        return self.head(
            self.dropout(
                h
            )
        )


@torch.no_grad()
def predict_grud_ensemble(
    models,
    X,
    M,
    Delta,
    X_last0,
    device,
):
    seed_preds = []

    for _, model in models:
        pred = np.empty(
            (
                len(X),
                15,
            ),
            dtype=np.float32,
        )

        for start in range(
            0,
            len(X),
            INFERENCE_BATCH_SIZE,
        ):
            stop = min(
                len(X),
                start
                + INFERENCE_BATCH_SIZE,
            )

            yhat = model(
                torch.from_numpy(
                    X[start:stop]
                ).to(device),
                torch.from_numpy(
                    M[start:stop]
                    .astype(
                        np.float32
                    )
                ).to(device),
                torch.from_numpy(
                    Delta[start:stop]
                ).to(device),
                torch.from_numpy(
                    X_last0[start:stop]
                ).to(device),
            )

            pred[start:stop] = (
                yhat
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

        seed_preds.append(
            pred
        )

    return np.mean(
        np.stack(
            seed_preds,
            axis=0,
        ),
        axis=0,
    ).astype(
        np.float32
    )


@torch.no_grad()
def predict_cis_ensemble(
    models,
    X,
    M,
    Delta,
    S,
    X_last0,
    device,
):
    seed_preds = []

    for _, model in models:
        pred = np.empty(
            (
                len(X),
                15,
            ),
            dtype=np.float32,
        )

        for start in range(
            0,
            len(X),
            INFERENCE_BATCH_SIZE,
        ):
            stop = min(
                len(X),
                start
                + INFERENCE_BATCH_SIZE,
            )

            yhat = model(
                torch.from_numpy(
                    X[start:stop]
                ).to(device),
                torch.from_numpy(
                    M[start:stop]
                    .astype(
                        np.float32
                    )
                ).to(device),
                torch.from_numpy(
                    Delta[start:stop]
                ).to(device),
                torch.from_numpy(
                    S[start:stop]
                ).to(device),
                torch.from_numpy(
                    X_last0[start:stop]
                ).to(device),
            )

            pred[start:stop] = (
                yhat
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

        seed_preds.append(
            pred
        )

    return np.mean(
        np.stack(
            seed_preds,
            axis=0,
        ),
        axis=0,
    ).astype(
        np.float32
    )


# =============================================================================
# Raw GRU-D event timeline
# =============================================================================

def build_station_event_registry(
    raw_state: pd.DataFrame,
):
    registry = {}

    for station_id, g in raw_state.groupby(
        "station_id",
        sort=False,
    ):
        g = (
            g
            .sort_values(
                "decision_time"
            )
            .reset_index(
                drop=True
            )
        )

        decision_times = (
            pd.to_datetime(
                g["decision_time"]
            )
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        if len(decision_times) == 0:
            continue

        if (
            len(decision_times) > 1
            and np.any(
                np.diff(
                    decision_times
                    .astype(
                        np.int64
                    )
                )
                <= 0
            )
        ):
            raise RuntimeError(
                f"{station_id}: raw causal "
                f"timeline is not strictly increasing."
            )

        station_item = {
            "first_time_int":
                int(
                    decision_times[
                        0
                    ].astype(
                        np.int64
                    )
                ),
            "indicators": {},
        }

        for ind in INDICATORS:
            raw = pd.to_numeric(
                g[
                    f"{ind}"
                    f"__raw_causal_value"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=np.float64
            )

            update = pd.to_numeric(
                g[
                    f"{ind}"
                    f"__update_flag"
                ],
                errors="coerce",
            ).fillna(
                0
            ).to_numpy(
                dtype=np.uint8
            )

            source_missing = (
                pd.to_numeric(
                    g[
                        f"{ind}"
                        f"__source_missing_mask"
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

            valid_event = (
                (update == 1)
                & (
                    source_missing
                    == 0
                )
                & np.isfinite(
                    raw
                )
            )

            event_times = (
                decision_times[
                    valid_event
                ]
                .astype(
                    np.int64
                )
            )

            event_values = (
                raw[
                    valid_event
                ]
                .astype(
                    np.float64
                )
            )

            if (
                len(event_times) > 1
                and np.any(
                    np.diff(
                        event_times
                    )
                    <= 0
                )
            ):
                raise RuntimeError(
                    f"{station_id}/{ind}: "
                    f"valid event timeline is "
                    f"not strictly increasing."
                )

            station_item[
                "indicators"
            ][ind] = {
                "times":
                    event_times,
                "values":
                    event_values,
            }

        registry[
            str(station_id)
        ] = station_item

    return registry


def fill_grud_inputs_for_duration(
    samples: pd.DataFrame,
    sample_groups,
    event_registry,
    *,
    duration_hours: int,
    input_mean: np.ndarray,
    input_std: np.ndarray,
):
    n = len(samples)

    X = np.zeros(
        (
            n,
            HISTORY_STEPS,
            9,
        ),
        dtype=np.float32,
    )

    M = np.zeros(
        (
            n,
            HISTORY_STEPS,
            9,
        ),
        dtype=np.uint8,
    )

    Delta = np.zeros(
        (
            n,
            HISTORY_STEPS,
            9,
        ),
        dtype=np.float32,
    )

    X_last0 = np.zeros(
        (
            n,
            9,
        ),
        dtype=np.float32,
    )

    suppressed_valid_events = 0
    samples_with_suppressed_valid = (
        np.zeros(
            n,
            dtype=bool,
        )
    )

    offsets = (
        np.arange(
            HISTORY_STEPS,
            dtype=np.int64,
        )
        * np.timedelta64(
            GRID_HOURS,
            "h",
        )
    )

    for station_id, rows in (
        sample_groups.items()
    ):
        rows = np.asarray(
            rows,
            dtype=np.int64,
        )

        item = event_registry.get(
            str(station_id)
        )

        if item is None:
            raise RuntimeError(
                f"No raw event registry "
                f"for station={station_id}"
            )

        starts = (
            samples
            .iloc[rows][
                "input_start"
            ]
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        ends = (
            samples
            .iloc[rows][
                "input_end"
            ]
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        step_times = (
            starts[:, None]
            + offsets[None, :]
        )

        step_int = (
            step_times
            .astype(
                np.int64
            )
        )

        start_int = (
            starts
            .astype(
                np.int64
            )
        )

        if duration_hours > 0:
            cutoff = (
                ends
                - np.timedelta64(
                    duration_hours,
                    "h",
                )
            )
            cutoff_int = (
                cutoff
                .astype(
                    np.int64
                )
            )
        else:
            cutoff_int = (
                np.full(
                    len(rows),
                    np.iinfo(
                        np.int64
                    ).max,
                    dtype=np.int64,
                )
            )

        for j, ind in enumerate(
            INDICATORS
        ):
            e = (
                item[
                    "indicators"
                ][ind]
            )

            et = e["times"]
            ev = e["values"]

            if len(et) == 0:
                # No valid event: canonical fallback.
                prev_time_int = (
                    item[
                        "first_time_int"
                    ]
                )

                Delta[
                    rows,
                    :,
                    j,
                ] = (
                    (
                        step_int
                        - prev_time_int
                    )
                    / 3_600_000_000_000.0
                ).astype(
                    np.float32
                )

                continue

            # -------------------------------------------------------------
            # Current accepted valid update at each model step.
            # -------------------------------------------------------------
            pos = np.searchsorted(
                et,
                step_int,
                side="left",
            )

            safe_pos = np.minimum(
                pos,
                len(et) - 1,
            )

            exact = (
                (pos < len(et))
                & (
                    et[
                        safe_pos
                    ]
                    == step_int
                )
            )

            if duration_hours > 0:
                current_allowed = (
                    exact
                    & (
                        step_int
                        <= cutoff_int[
                            :,
                            None,
                        ]
                    )
                )

                current_suppressed = (
                    exact
                    & (
                        step_int
                        > cutoff_int[
                            :,
                            None,
                        ]
                    )
                )

                suppressed_valid_events += int(
                    current_suppressed.sum()
                )

                samples_with_suppressed_valid[
                    rows
                ] |= (
                    current_suppressed
                    .any(
                        axis=1
                    )
                )
            else:
                current_allowed = exact

            M[
                rows,
                :,
                j,
            ] = (
                current_allowed
                .astype(
                    np.uint8
                )
            )

            # IMPORTANT:
            # Do NOT use chained advanced indexing such as
            # X[rows, :, j][mask] = values. Because `rows` is an advanced
            # index, NumPy returns a temporary copy and the write does not
            # propagate back to X. Build the full block and assign it once.
            x_block = np.zeros(
                (
                    len(rows),
                    HISTORY_STEPS,
                ),
                dtype=np.float32,
            )

            if np.any(
                current_allowed
            ):
                value_index = (
                    safe_pos[
                        current_allowed
                    ]
                )

                raw_values = (
                    ev[
                        value_index
                    ]
                )

                x_block[
                    current_allowed
                ] = (
                    (
                        raw_values
                        - float(
                            input_mean[j]
                        )
                    )
                    / float(
                        input_std[j]
                    )
                ).astype(
                    np.float32
                )

            X[
                rows,
                :,
                j,
            ] = x_block

            # -------------------------------------------------------------
            # Delta uses previous accepted valid event strictly before
            # the current step.
            # -------------------------------------------------------------
            baseline_prev = (
                np.searchsorted(
                    et,
                    step_int,
                    side="left",
                )
                - 1
            )

            if duration_hours > 0:
                cutoff_prev = (
                    np.searchsorted(
                        et,
                        cutoff_int,
                        side="right",
                    )
                    - 1
                )

                inside_blackout = (
                    step_int
                    > cutoff_int[
                        :,
                        None,
                    ]
                )

                prev_idx = np.where(
                    inside_blackout,
                    cutoff_prev[
                        :,
                        None,
                    ],
                    baseline_prev,
                )
            else:
                prev_idx = baseline_prev

            has_prev = (
                prev_idx
                >= 0
            )

            safe_prev = np.maximum(
                prev_idx,
                0,
            )

            prev_time = np.where(
                has_prev,
                et[
                    safe_prev
                ],
                item[
                    "first_time_int"
                ],
            )

            delta = (
                (
                    step_int
                    - prev_time
                )
                / 3_600_000_000_000.0
            )

            if np.any(
                delta < -1e-9
            ):
                raise RuntimeError(
                    f"{station_id}/{ind}: "
                    f"negative stressed Delta."
                )

            Delta[
                rows,
                :,
                j,
            ] = (
                delta
                .astype(
                    np.float32
                )
            )

            # -------------------------------------------------------------
            # X_last0: most recent accepted valid event strictly before
            # input_start.
            # -------------------------------------------------------------
            baseline_x0 = (
                np.searchsorted(
                    et,
                    start_int,
                    side="left",
                )
                - 1
            )

            if duration_hours > 0:
                cutoff_before_start = (
                    cutoff_int
                    < start_int
                )

                cutoff_x0 = (
                    np.searchsorted(
                        et,
                        cutoff_int,
                        side="right",
                    )
                    - 1
                )

                x0_idx = np.where(
                    cutoff_before_start,
                    cutoff_x0,
                    baseline_x0,
                )
            else:
                x0_idx = baseline_x0

            has_x0 = (
                x0_idx
                >= 0
            )

            if np.any(
                has_x0
            ):
                x0_raw = (
                    ev[
                        x0_idx[
                            has_x0
                        ]
                    ]
                )

                X_last0[
                    rows[
                        has_x0
                    ],
                    j,
                ] = (
                    (
                        x0_raw
                        - float(
                            input_mean[j]
                        )
                    )
                    / float(
                        input_std[j]
                    )
                ).astype(
                    np.float32
                )

    audit = {
        "duration_hours":
            int(
                duration_hours
            ),
        "suppressed_grud_valid_update_events":
            int(
                suppressed_valid_events
            ),
        "samples_with_suppressed_grud_valid_update":
            int(
                samples_with_suppressed_valid
                .sum()
            ),
        "grud_affected_sample_fraction":
            float(
                samples_with_suppressed_valid
                .mean()
            ),
    }

    return (
        X,
        M,
        Delta,
        X_last0,
        audit,
    )


# =============================================================================
# 96-D state extended-window extraction
# =============================================================================

def fill_extended_96_state(
    samples: pd.DataFrame,
    sample_groups,
    state_df: pd.DataFrame,
    feature_names: list[str],
    fill_value: float,
):
    n = len(samples)
    f = len(feature_names)

    ext = np.empty(
        (
            n,
            EXT_STEPS,
            f,
        ),
        dtype=np.float32,
    )

    offsets = (
        (
            np.arange(
                EXT_STEPS,
                dtype=np.int64,
            )
            - (
                EXT_STEPS
                - 1
            )
        )
        * np.timedelta64(
            GRID_HOURS,
            "h",
        )
    )

    state_groups = {
        str(station_id):
            g.copy()
        for station_id, g
        in state_df.groupby(
            "station_id",
            sort=False,
        )
    }

    for station_id, rows in (
        sample_groups.items()
    ):
        rows = np.asarray(
            rows,
            dtype=np.int64,
        )

        g = state_groups.get(
            str(station_id)
        )

        if g is None:
            raise RuntimeError(
                f"No 96-D TEST state "
                f"for station={station_id}"
            )

        g["decision_time"] = (
            pd.to_datetime(
                g["decision_time"]
            )
        )

        g = (
            g
            .sort_values(
                "decision_time"
            )
            .reset_index(
                drop=True
            )
        )

        times = (
            g[
                "decision_time"
            ]
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        if (
            len(times) > 1
            and np.any(
                np.diff(
                    times.astype(
                        np.int64
                    )
                )
                <= 0
            )
        ):
            raise RuntimeError(
                f"{station_id}: duplicate "
                f"96-D state time."
            )

        ends = (
            samples
            .iloc[rows][
                "input_end"
            ]
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        requested = (
            ends[:, None]
            + offsets[
                None,
                :
            ]
        )

        pos = (
            pd.Index(
                times
            )
            .get_indexer(
                requested
                .reshape(
                    -1
                )
            )
            .reshape(
                len(rows),
                EXT_STEPS,
            )
        )

        if np.any(
            pos < 0
        ):
            bad = int(
                np.sum(
                    pos < 0
                )
            )
            raise RuntimeError(
                f"{station_id}: "
                f"{bad} exact extended "
                f"state rows missing."
            )

        values = (
            g[
                feature_names
            ]
            .fillna(
                fill_value
            )
            .to_numpy(
                dtype=np.float32
            )
        )

        ext[
            rows
        ] = values[
            pos
        ]

    if not np.isfinite(
        ext
    ).all():
        raise RuntimeError(
            "Extended 96-D state contains "
            "non-finite values."
        )

    return ext



# =============================================================================
# Immediate first-batch d=0 frozen-prediction reproduction gate
# =============================================================================

def first_batch_baseline_prediction_gate(
    con,
    samples: pd.DataFrame,
    pred_cis: np.ndarray,
    pred_grud: np.ndarray,
):
    """
    Compare the newly reconstructed d=0 predictions for the FIRST station
    batch against the already-frozen Program23D / Program21G sample-level
    predictions on exactly the same sample_ids.

    This gate runs before any later outage duration or station batch can be
    accepted. It exists specifically to prevent a full-length rerun from
    completing with an undetected baseline reconstruction mismatch.
    """
    sample_ids = samples[
        "sample_id"
    ].astype(
        str
    ).tolist()

    # Register only sample_id/order, avoiding a giant SQL IN list.
    order_df = pd.DataFrame({
        "sample_id":
            samples[
                "sample_id"
            ].astype(
                str
            ),
        "_row_order":
            np.arange(
                len(samples),
                dtype=np.int64,
            ),
    })

    con.register(
        "program25_first_batch_ids",
        order_df,
    )

    cis_cols = ",\n".join(
        [
            f'p."pred__cis_grud_ensemble__{task}" '
            f'AS "cis__{task}"'
            for task in TASKS
        ]
    )

    grud_cols = ",\n".join(
        [
            f'p."pred__grud_ensemble__{task}" '
            f'AS "grud__{task}"'
            for task in TASKS
        ]
    )

    ref_cis = con.execute(
        f"""
        SELECT
            i._row_order,
            {cis_cols}
        FROM program25_first_batch_ids i
        INNER JOIN read_parquet(
            '{qpath(CIS_TEST_PRED)}'
        ) p
          ON CAST(p.sample_id AS VARCHAR)
           = i.sample_id
        ORDER BY i._row_order
        """
    ).fetchdf()

    ref_grud = con.execute(
        f"""
        SELECT
            i._row_order,
            {grud_cols}
        FROM program25_first_batch_ids i
        INNER JOIN read_parquet(
            '{qpath(GRUD_TEST_PRED)}'
        ) p
          ON CAST(p.sample_id AS VARCHAR)
           = i.sample_id
        ORDER BY i._row_order
        """
    ).fetchdf()

    con.unregister(
        "program25_first_batch_ids"
    )

    if (
        len(ref_cis)
        != len(samples)
        or len(ref_grud)
        != len(samples)
    ):
        raise RuntimeError(
            "FIRST-BATCH BASELINE GATE: "
            "reference prediction join is incomplete."
        )

    ref_cis_arr = (
        ref_cis[
            [
                f"cis__{task}"
                for task in TASKS
            ]
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    ref_grud_arr = (
        ref_grud[
            [
                f"grud__{task}"
                for task in TASKS
            ]
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    cis_max_abs = float(
        np.max(
            np.abs(
                pred_cis.astype(
                    np.float32
                )
                - ref_cis_arr
            )
        )
    )

    grud_max_abs = float(
        np.max(
            np.abs(
                pred_grud.astype(
                    np.float32
                )
                - ref_grud_arr
            )
        )
    )

    # Same CPU checkpoints and same float32 ensemble rule should reproduce
    # essentially exactly. A 2e-6 ceiling allows tiny BLAS/kernel roundoff
    # while still rejecting any semantic reconstruction mismatch.
    tolerance = 2e-6

    passed = (
        cis_max_abs <= tolerance
        and grud_max_abs <= tolerance
    )

    print()
    print(
        "FIRST-BATCH d=0 frozen prediction reproduction gate"
    )
    print(
        f"  CIS-GRU-D max_abs_diff = "
        f"{cis_max_abs:.9g}"
    )
    print(
        f"  GRU-D     max_abs_diff = "
        f"{grud_max_abs:.9g}"
    )
    print(
        f"  tolerance               = "
        f"{tolerance:.1e}"
    )
    print(
        "  status                  = "
        + (
            "PASS"
            if passed
            else "FAIL"
        )
    )
    print()

    if not passed:
        raise RuntimeError(
            "FIRST-BATCH d=0 baseline reproduction failed. "
            "Stop before computing the full Program25B trajectory."
        )

    return {
        "cis_max_abs_diff":
            cis_max_abs,
        "grud_max_abs_diff":
            grud_max_abs,
        "tolerance":
            tolerance,
        "pass":
            True,
    }


# =============================================================================
# Station sufficient statistics
# =============================================================================

def station_stats_rows(
    *,
    stations: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    model: str,
    duration_hours: int,
):
    station_ids, station_code = (
        np.unique(
            stations.astype(
                str
            ),
            return_inverse=True,
        )
    )

    rows = []

    for j, task in enumerate(
        TASKS
    ):
        valid = (
            (mask[:, j] == 1)
            & np.isfinite(
                y[:, j]
            )
            & np.isfinite(
                pred[:, j]
            )
        )

        err2 = np.zeros(
            len(stations),
            dtype=np.float64,
        )

        err2[
            valid
        ] = (
            pred[
                valid,
                j,
            ].astype(
                np.float64
            )
            - y[
                valid,
                j,
            ].astype(
                np.float64
            )
        ) ** 2

        count = (
            valid.astype(
                np.float64
            )
        )

        sse_by_station = (
            np.bincount(
                station_code,
                weights=err2,
                minlength=len(
                    station_ids
                ),
            )
        )

        n_by_station = (
            np.bincount(
                station_code,
                weights=count,
                minlength=len(
                    station_ids
                ),
            )
        )

        target, htxt = (
            task.rsplit(
                "__",
                1,
            )
        )

        for k, station_id in enumerate(
            station_ids
        ):
            rows.append({
                "station_id":
                    station_id,
                "duration_hours":
                    int(
                        duration_hours
                    ),
                "model":
                    model,
                "task":
                    task,
                "target":
                    target,
                "horizon_hours":
                    int(
                        htxt[:-1]
                    ),
                "sse":
                    float(
                        sse_by_station[k]
                    ),
                "n":
                    int(
                        round(
                            n_by_station[k]
                        )
                    ),
            })

    return rows


# =============================================================================
# Metrics + descriptive tested-duration boundaries
# =============================================================================

def compute_metrics(
    station_stats: pd.DataFrame,
):
    grouped = (
        station_stats
        .groupby(
            [
                "duration_hours",
                "model",
                "task",
                "target",
                "horizon_hours",
            ],
            as_index=False,
        )
        .agg(
            sse=("sse", "sum"),
            n=("n", "sum"),
            stations=("station_id", "nunique"),
        )
    )

    grouped[
        "nrmse_train_std"
    ] = np.sqrt(
        grouped["sse"]
        / grouped["n"]
    )

    grouped[
        "baseline_task_nrmse"
    ] = (
        grouped
        .loc[
            grouped[
                "duration_hours"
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
                    "baseline_task_nrmse"
            }
        )
        .set_index(
            [
                "model",
                "task",
            ]
        )[
            "baseline_task_nrmse"
        ]
        .reindex(
            pd.MultiIndex.from_frame(
                grouped[
                    [
                        "model",
                        "task",
                    ]
                ]
            )
        )
        .to_numpy()
    )

    grouped[
        "relative_degradation_vs_0"
    ] = (
        grouped[
            "nrmse_train_std"
        ]
        / grouped[
            "baseline_task_nrmse"
        ]
        - 1.0
    )

    macro = (
        grouped
        .groupby(
            [
                "duration_hours",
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

    baseline_macro = (
        macro
        .loc[
            macro[
                "duration_hours"
            ] == 0,
            [
                "model",
                "macro_nrmse_train_std",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "baseline_macro_nrmse"
            }
        )
    )

    macro = macro.merge(
        baseline_macro,
        on="model",
        how="left",
        validate="many_to_one",
    )

    macro[
        "relative_degradation_vs_0"
    ] = (
        macro[
            "macro_nrmse_train_std"
        ]
        / macro[
            "baseline_macro_nrmse"
        ]
        - 1.0
    )

    cis = (
        macro.loc[
            macro["model"]
            == "CIS-GRU-D",
            [
                "duration_hours",
                "macro_nrmse_train_std",
                "relative_degradation_vs_0",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "cis_macro_nrmse",
                "relative_degradation_vs_0":
                    "cis_relative_degradation",
            }
        )
    )

    grud = (
        macro.loc[
            macro["model"]
            == "GRU-D",
            [
                "duration_hours",
                "macro_nrmse_train_std",
                "relative_degradation_vs_0",
            ],
        ]
        .rename(
            columns={
                "macro_nrmse_train_std":
                    "grud_macro_nrmse",
                "relative_degradation_vs_0":
                    "grud_relative_degradation",
            }
        )
    )

    contrast = cis.merge(
        grud,
        on="duration_hours",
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

    target_macro = (
        grouped
        .groupby(
            [
                "duration_hours",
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
                "duration_hours",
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


def tested_boundary(
    macro: pd.DataFrame,
    threshold: float,
):
    rows = []

    for model in [
        "CIS-GRU-D",
        "GRU-D",
    ]:
        g = (
            macro.loc[
                macro[
                    "model"
                ] == model
            ]
            .sort_values(
                "duration_hours"
            )
            .reset_index(
                drop=True
            )
        )

        crossed = (
            g[
                "relative_degradation_vs_0"
            ]
            >= threshold
        )

        crossing_idx = np.where(
            crossed.to_numpy()
        )[0]

        if len(
            crossing_idx
        ) == 0:
            rows.append({
                "model":
                    model,
                "threshold":
                    threshold,
                "status":
                    "NOT_CROSSED_WITHIN_TESTED_RANGE",
                "lower_hours":
                    72,
                "upper_hours":
                    np.nan,
                "reported_boundary":
                    ">72 h",
                "interpolated":
                    False,
            })
            continue

        k = int(
            crossing_idx[0]
        )

        upper = int(
            g.loc[
                k,
                "duration_hours",
            ]
        )

        lower = (
            0
            if k == 0
            else int(
                g.loc[
                    k - 1,
                    "duration_hours",
                ]
            )
        )

        rows.append({
            "model":
                model,
            "threshold":
                threshold,
            "status":
                "CROSSED",
            "lower_hours":
                lower,
            "upper_hours":
                upper,
            "reported_boundary":
                f"({lower},{upper}] h",
            "interpolated":
                False,
        })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Resume helpers
# =============================================================================

def batch_paths(
    batch_number: int,
):
    return (
        BATCH_STATS_DIR
        / (
            f"program25B_station_stats_"
            f"batch_{batch_number:03d}.parquet"
        ),
        BATCH_STATUS_DIR
        / (
            f"batch_{batch_number:03d}.json"
        ),
    )


def completed_batch(
    batch_number: int,
    station_ids: list[str],
):
    stats_path, status_path = (
        batch_paths(
            batch_number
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
        == VERSION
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
        and status.get(
            "station_ids"
        )
        == [
            str(x)
            for x in station_ids
        ]
        and status.get(
            "durations_hours"
        )
        == EXPECTED_DURATIONS
        and status.get(
            "model_refit"
        )
        is False
        and status.get(
            "test_used_for_tuning"
        )
        is False
    )

    return (
        ok,
        status
        if ok
        else None,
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
            "Use --resume OR --overwrite, "
            "not both."
        )

    if (
        args.station_batch_size
        < 1
    ):
        raise ValueError(
            "station-batch-size must be >=1"
        )

    device = resolve_device(
        args.device
    )

    require_paths([
        P25_PROTOCOL,
        P25A_RUN,
        P25_GUARD_AMENDMENT,
        P25_GUARD_RUN,
        COMMON_COHORT,
        GRUD_CONFIG,
        GRUD_INPUT_SCALER,
        GRUD_CHECKPOINT_DIR,
        GRUD_TEST_PRED,
        GRUD_TEST_METRICS,
        GRUD_TEST_RUN,
        P23_PROTOCOL,
        P23B_MANIFEST,
        CIS_CHECKPOINT_DIR,
        CIS_TEST_PRED,
        CIS_TEST_METRICS,
        CIS_TEST_RUN,
        UNSCALED_STATE_ROOT,
        TEST_STATE_ROOT,
        PROGRAM17E_SOURCE,
        PROGRAM17B_SOURCE,
    ])

    # -------------------------------------------------------------------------
    # Frozen protocol guards.
    # -------------------------------------------------------------------------
    p25 = load_json(
        P25_PROTOCOL
    )
    p25a = load_json(
        P25A_RUN
    )
    p25_guard = load_json(
        P25_GUARD_AMENDMENT
    )
    p25_guard_run = load_json(
        P25_GUARD_RUN
    )
    p23 = load_json(
        P23_PROTOCOL
    )
    p23b = load_json(
        P23B_MANIFEST
    )
    cis_run = load_json(
        CIS_TEST_RUN
    )
    grud_run = load_json(
        GRUD_TEST_RUN
    )
    grud_cfg = load_json(
        GRUD_CONFIG
    )
    input_scaler = load_json(
        GRUD_INPUT_SCALER
    )

    durations = [
        int(x)
        for x in p25[
            "duration_grid"
        ]["hours"]
    ]

    if durations != EXPECTED_DURATIONS:
        raise RuntimeError(
            f"Frozen duration grid changed: "
            f"{durations}"
        )

    if p25[
        "duration_grid"
    ][
        "performance_driven_duration_selection"
    ] is not False:
        raise RuntimeError(
            "Performance-driven duration "
            "selection unexpectedly enabled."
        )

    if p25[
        "duration_grid"
    ][
        "interpolation_between_grid_points"
    ] is not False:
        raise RuntimeError(
            "Duration interpolation "
            "unexpectedly enabled."
        )

    if p25[
        "models"
    ][
        "model_change_allowed"
    ] is not False:
        raise RuntimeError(
            "Program25 protocol unexpectedly "
            "allows model change."
        )

    if not bool(
        p25a.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program25A did not pass."
        )

    if not bool(
        p25_guard.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program25A-R guard amendment did not pass."
        )

    if not bool(
        p25_guard_run.get(
            "hard_validation_pass"
        )
    ):
        raise RuntimeError(
            "Program25A-R guard run did not pass."
        )

    amended_scope = p25_guard.get(
        "amended_common_scope",
        {}
    )

    if int(
        amended_scope.get(
            "rows",
            -1,
        )
    ) != EXPECTED_ROWS:
        raise RuntimeError(
            "Program25A-R eligible row count changed."
        )

    if int(
        amended_scope.get(
            "stations",
            -1,
        )
    ) != EXPECTED_STATIONS:
        raise RuntimeError(
            "Program25A-R eligible station count changed."
        )

    if p25_guard.get(
        "all_durations_use_same_amended_scope"
    ) is not True:
        raise RuntimeError(
            "Guard amendment no longer requires a common duration scope."
        )

    if p25_guard.get(
        "performance_used_to_define_amendment"
    ) is not False:
        raise RuntimeError(
            "Guard amendment unexpectedly used model performance."
        )

    if p25_guard.get(
        "guard_state_imputation_allowed"
    ) is not False:
        raise RuntimeError(
            "Guard-state imputation unexpectedly enabled."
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

    if (
        cis_run.get(
            "first_access_test"
        )
        is not False
    ):
        raise RuntimeError(
            "CIS 2024 first-access "
            "boundary changed."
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
            "CIS state feature order "
            "must contain 87 features."
        )

    # -------------------------------------------------------------------------
    # Import Program17 causal transform.
    # -------------------------------------------------------------------------
    p17e = import_module_from_path(
        PROGRAM17E_SOURCE,
        "program17e_for_program25",
    )

    p17b_mod = (
        import_module_from_path(
            PROGRAM17B_SOURCE,
            "program17b_for_program25",
        )
    )

    p17_v12_source = (
        p17b_mod
        .P17_V12_PATH
    )

    if not p17_v12_source.exists():
        raise FileNotFoundError(
            f"Missing Program17 v1.2 source: "
            f"{p17_v12_source}"
        )

    p17 = (
        import_module_from_path(
            p17_v12_source,
            "program17v12_for_program25",
        )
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

    # Load Program17 bundle only to retrieve the exact frozen
    # 96-D feature order and TRAIN-only scaler.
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
            f"Program17 frozen feature count "
            f"is {len(feature_names_96)}, "
            f"expected 96."
        )

    state_index_87 = []

    for name in state_feature_order:
        if name not in feature_names_96:
            raise RuntimeError(
                f"CIS state feature missing "
                f"from frozen 96-D state: "
                f"{name}"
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

    # Release unused Program17 model references.
    del p17_bundle
    gc.collect()

    # -------------------------------------------------------------------------
    # Load GRU-D input scaler and models.
    # -------------------------------------------------------------------------
    input_mean = np.asarray(
        [
            input_scaler[
                "features"
            ][ind]["mean"]
            for ind in INDICATORS
        ],
        dtype=np.float32,
    )

    input_std = np.asarray(
        [
            input_scaler[
                "features"
            ][ind]["std"]
            for ind in INDICATORS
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
            input_std
            <= 0
        )
    ):
        raise RuntimeError(
            "Invalid frozen GRU-D input scaler."
        )

    grud_hidden = int(
        grud_cfg[
            "model"
        ][
            "hidden_size"
        ]
        if "model" in grud_cfg
        and "hidden_size"
        in grud_cfg["model"]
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
        if "model" in grud_cfg
        and "dropout"
        in grud_cfg["model"]
        else grud_cfg.get(
            "dropout",
            0.1,
        )
    )

    grud_models = []

    for seed in SEEDS:
        path = (
            GRUD_CHECKPOINT_DIR
            / f"grud_seed{seed}_best.pt"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing GRU-D checkpoint: {path}"
            )

        ckpt = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

        model = GRUD(
            hidden_size=grud_hidden,
            dropout=grud_dropout,
        ).to(
            device
        )

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        params = int(
            sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )
        )

        if (
            grud_hidden == 64
            and params
            != EXPECTED_GRUD_PARAMS
        ):
            raise RuntimeError(
                f"GRU-D parameter count changed: "
                f"{params}"
            )

        grud_models.append(
            (
                seed,
                model,
            )
        )

    # -------------------------------------------------------------------------
    # Load frozen CIS models.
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

    for seed in SEEDS:
        path = (
            CIS_CHECKPOINT_DIR
            / f"cis_grud_seed{seed}_best.pt"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing CIS checkpoint: {path}"
            )

        ckpt = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

        model = CISGRUD(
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
        ).to(
            device
        )

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        params = int(
            sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )
        )

        if (
            params
            != EXPECTED_CIS_PARAMS
        ):
            raise RuntimeError(
                f"CIS parameter count changed: "
                f"{params}"
            )

        cis_models.append(
            (
                seed,
                model,
            )
        )

    # -------------------------------------------------------------------------
    # Source file discovery.
    # -------------------------------------------------------------------------
    raw_files = []

    for year in [
        2022,
        2023,
        2024,
    ]:
        files = sorted(
            (
                UNSCALED_STATE_ROOT
                / f"decision_year={year}"
            ).rglob(
                "*.parquet"
            )
        )

        if len(files) != 12:
            raise RuntimeError(
                f"Expected 12 unscaled shards "
                f"for {year}, got "
                f"{len(files)}."
            )

        raw_files.extend(
            files
        )

    test_state_files = sorted(
        TEST_STATE_ROOT.rglob(
            "*.parquet"
        )
    )

    if len(
        test_state_files
    ) != 12:
        raise RuntimeError(
            f"Expected 12 TEST state shards, "
            f"got {len(test_state_files)}."
        )

    # -------------------------------------------------------------------------
    # Output lifecycle.
    # -------------------------------------------------------------------------
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    BATCH_STATS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    BATCH_STATUS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_outputs = [
        STATION_STATS_OUT,
        METRICS_OUT,
        VALIDATION_OUT,
        RUN_INFO_OUT,
    ]

    if args.overwrite:
        safe_remove(
            BATCH_STATS_DIR
        )
        safe_remove(
            BATCH_STATUS_DIR
        )

        for path in final_outputs:
            safe_remove(
                path
            )

        BATCH_STATS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )
        BATCH_STATUS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    if (
        any(
            path.exists()
            for path in final_outputs
        )
        and not args.overwrite
    ):
        raise FileExistsError(
            "Program25B final outputs already exist. "
            "Use --overwrite only for an identical frozen rerun."
        )

    if not args.resume:
        if (
            list(
                BATCH_STATS_DIR.glob(
                    "*.parquet"
                )
            )
            or list(
                BATCH_STATUS_DIR.glob(
                    "*.json"
                )
            )
        ):
            raise FileExistsError(
                "Partial Program25B batch outputs exist. "
                "Use --resume or --overwrite."
            )

    # -------------------------------------------------------------------------
    # DuckDB exact cohort audit.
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
        f"SET temp_directory="
        f"'{qpath(TEMP_DIR)}'"
    )

    cohort_summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS n,
            COUNT(DISTINCT sample_id)
                AS unique_samples,
            COUNT(DISTINCT station_id)
                AS stations,
            MIN(input_end) AS min_input_end,
            MAX(input_end) AS max_input_end
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        )
        """
    ).fetchdf()

    if not (
        int(
            cohort_summary.loc[
                0,
                "n",
            ]
        ) == EXPECTED_ROWS
        and int(
            cohort_summary.loc[
                0,
                "unique_samples",
            ]
        ) == EXPECTED_ROWS
        and int(
            cohort_summary.loc[
                0,
                "stations",
            ]
        ) == EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Exact common cohort contract changed."
        )

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT station_id
            FROM read_parquet(
                '{qpath(COMMON_COHORT)}'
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
        f"'{qpath(p)}'"
        for p in raw_files
    )

    test_file_sql = ", ".join(
        f"'{qpath(p)}'"
        for p in test_state_files
    )

    raw_fields = [
        "station_id",
        "decision_time",
    ]

    for ind in INDICATORS:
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

    for target in TARGETS:
        for h in HORIZONS:
            sample_fields.extend([
                f"{target}"
                f"__label_scaled_{h}h",
                f"{target}"
                f"__label_mask_{h}h",
            ])

    sample_fields_sql = ",\n".join(
        f'"{x}"'
        for x in sample_fields
    )

    # Schema hard guards.
    raw_schema = set(
        con.execute(
            f"""
            DESCRIBE
            SELECT *
            FROM read_parquet(
                [{raw_file_sql}],
                hive_partitioning=true
            )
            LIMIT 0
            """
        )
        .fetchdf()[
            "column_name"
        ]
        .astype(
            str
        )
    )

    state_schema = set(
        con.execute(
            f"""
            DESCRIBE
            SELECT *
            FROM read_parquet(
                [{test_file_sql}],
                hive_partitioning=true
            )
            LIMIT 0
            """
        )
        .fetchdf()[
            "column_name"
        ]
        .astype(
            str
        )
    )

    missing_raw = sorted(
        set(
            raw_fields
        )
        - raw_schema
    )

    missing_state = sorted(
        set(
            state_fields
        )
        - state_schema
    )

    if missing_raw:
        raise RuntimeError(
            f"Raw causal fields missing: "
            f"{missing_raw}"
        )

    if missing_state:
        raise RuntimeError(
            f"96-D state fields missing: "
            f"{missing_state}"
        )

    print("=" * 124)
    print(
        "Program25B - FROZEN CONTROLLED "
        "CONTIGUOUS-OUTAGE EVALUATION"
    )
    print("=" * 124)
    print(
        "scientific_role = "
        "POST_HOC_CONTROLLED_OUTAGE_ROBUSTNESS_EVALUATION"
    )
    print(
        "first_access_test = FALSE"
    )
    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        "duration selection by Program25 result = FALSE"
    )
    print(
        "decimal crossover interpolation = FALSE"
    )
    print(
        f"device = {device}"
    )
    print(
        f"scope rows = {EXPECTED_ROWS:,} (Program25A-R exact-72h guard cohort)"
    )
    print(
        f"scope stations = {EXPECTED_STATIONS:,}"
    )
    print(
        f"station batches = {batch_count}"
    )
    print(
        f"station batch size = {batch_size}"
    )
    print(
        f"96-D extended state steps = "
        f"{EXT_STEPS}"
    )
    print(
        "durations = "
        + ", ".join(
            str(x)
            for x in durations
        )
        + " h"
    )
    print()
    print(
        cohort_summary.to_string(
            index=False
        )
    )

    total_start = (
        time.perf_counter()
    )

    first_batch_baseline_gate_audit = None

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
                batch_idx
                + 1
            )
            * batch_size
        ]

        station_ids = [
            str(x)
            for x in batch_stations
        ]

        done, old_status = (
            completed_batch(
                batch_number,
                station_ids,
            )
        )

        if (
            done
            and args.resume
        ):
            print(
                f"batch={batch_number:03d}/"
                f"{batch_count:03d} "
                f"REUSE "
                f"rows="
                f"{int(old_status['sample_rows']):,}"
            )
            continue

        stats_path, status_path = (
            batch_paths(
                batch_number
            )
        )

        safe_remove(
            stats_path
        )
        safe_remove(
            status_path
        )

        t_batch = (
            time.perf_counter()
        )

        station_sql = ", ".join(
            "'"
            + str(x)
            .replace(
                "'",
                "''",
            )
            + "'"
            for x in batch_stations
        )

        samples = con.execute(
            f"""
            SELECT
                {sample_fields_sql}
            FROM read_parquet(
                '{qpath(COMMON_COHORT)}'
            )
            WHERE station_id
                IN ({station_sql})
            ORDER BY
                station_id,
                input_end,
                sample_id
            """
        ).fetchdf()

        if samples.empty:
            raise RuntimeError(
                f"Empty sample batch "
                f"{batch_number}."
            )

        for col in [
            "decision_time",
            "input_start",
            "input_end",
        ]:
            samples[col] = (
                pd.to_datetime(
                    samples[col]
                )
            )

        raw_state = con.execute(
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
        ).fetchdf()

        state_96_df = con.execute(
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
        ).fetchdf()

        if (
            raw_state.empty
            or state_96_df.empty
        ):
            raise RuntimeError(
                f"Empty state source "
                f"in batch={batch_number}."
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
            samples
            .groupby(
                "station_id",
                sort=False,
            )
            .indices
        )

        event_registry = (
            build_station_event_registry(
                raw_state
            )
        )

        ext96 = (
            fill_extended_96_state(
                samples,
                sample_groups,
                state_96_df,
                feature_names_96,
                state_fill_value,
            )
        )

        # Labels are frozen and unchanged across every duration.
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

        for target in TARGETS:
            for h in HORIZONS:
                Y[
                    :,
                    task_idx,
                ] = (
                    pd.to_numeric(
                        samples[
                            f"{target}"
                            f"__label_scaled_{h}h"
                        ],
                        errors="coerce",
                    )
                    .to_numpy(
                        dtype=np.float32
                    )
                )

                Y_mask[
                    :,
                    task_idx,
                ] = (
                    pd.to_numeric(
                        samples[
                            f"{target}"
                            f"__label_mask_{h}h"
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
            .astype(
                str
            )
            .to_numpy()
        )

        stats_rows = []
        duration_audits = []

        for duration in durations:
            t_duration = (
                time.perf_counter()
            )

            outage_steps = (
                int(
                    duration
                    // GRID_HOURS
                )
            )

            if (
                outage_steps
                > MAX_OUTAGE_STEPS
            ):
                raise RuntimeError(
                    "Frozen outage exceeds 72h."
                )

            # -------------------------------------------------------------
            # Exact causal 96-D state perturbation.
            # -------------------------------------------------------------
            state12_96, state_audit = (
                p17e
                .causal_trailing_block_outage(
                    ext96,
                    outage_steps,
                    feature_names_96,
                    scaler_96,
                    ind_idx_96,
                )
            )

            S = (
                state12_96[
                    :,
                    :,
                    state_index_87,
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
                    f"CIS state shape mismatch "
                    f"at duration={duration}."
                )

            # -------------------------------------------------------------
            # Exact GRU-D reconstruction under the same blackout.
            # -------------------------------------------------------------
            (
                X,
                M,
                Delta,
                X_last0,
                grud_input_audit,
            ) = (
                fill_grud_inputs_for_duration(
                    samples,
                    sample_groups,
                    event_registry,
                    duration_hours=duration,
                    input_mean=input_mean,
                    input_std=input_std,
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
                    f"Non-finite stressed model input "
                    f"at duration={duration}."
                )

            if np.any(
                Delta < 0
            ):
                raise RuntimeError(
                    f"Negative Delta "
                    f"at duration={duration}."
                )

            # -------------------------------------------------------------
            # Frozen inference.
            # -------------------------------------------------------------
            pred_grud = (
                predict_grud_ensemble(
                    grud_models,
                    X,
                    M,
                    Delta,
                    X_last0,
                    device,
                )
            )

            pred_cis = (
                predict_cis_ensemble(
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
                    f"Non-finite prediction "
                    f"at duration={duration}."
                )

            # Fail fast: before accepting any later duration or station batch,
            # require exact reproduction of the frozen Program21G/23D d=0
            # predictions on batch 1.
            if (
                batch_number == 1
                and duration == 0
            ):
                first_batch_baseline_gate_audit = (
                    first_batch_baseline_prediction_gate(
                        con,
                        samples,
                        pred_cis,
                        pred_grud,
                    )
                )

            stats_rows.extend(
                station_stats_rows(
                    stations=station_array,
                    y=Y,
                    mask=Y_mask,
                    pred=pred_cis,
                    model="CIS-GRU-D",
                    duration_hours=duration,
                )
            )

            stats_rows.extend(
                station_stats_rows(
                    stations=station_array,
                    y=Y,
                    mask=Y_mask,
                    pred=pred_grud,
                    model="GRU-D",
                    duration_hours=duration,
                )
            )

            duration_audits.append({
                "duration_hours":
                    int(duration),
                "outage_steps":
                    int(
                        outage_steps
                    ),
                "sample_rows":
                    int(
                        len(
                            samples
                        )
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
                "state_affected_sample_fraction":
                    float(
                        state_audit.get(
                            "affected_sample_fraction",
                            0.0,
                        )
                    ),
                "state_changed_indicator_time_states":
                    int(
                        state_audit.get(
                            "changed_indicator_time_states",
                            0,
                        )
                    ),
                "state_downstream_changed_indicator_time_states":
                    int(
                        state_audit.get(
                            "downstream_changed_indicator_time_states",
                            0,
                        )
                    ),
                "state_temporal_propagation_observed":
                    bool(
                        state_audit.get(
                            "temporal_propagation_observed",
                            False,
                        )
                    ),
                **grud_input_audit,
                "duration_seconds":
                    float(
                        time.perf_counter()
                        - t_duration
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

        batch_stats = pd.DataFrame(
            stats_rows
        )

        expected_batch_stat_rows = (
            len(
                station_ids
            )
            * len(
                durations
            )
            * 2
            * 15
        )

        if (
            len(
                batch_stats
            )
            != expected_batch_stat_rows
        ):
            raise RuntimeError(
                f"Batch station-stat row mismatch: "
                f"{len(batch_stats)} != "
                f"{expected_batch_stat_rows}"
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
                    len(
                        samples
                    )
                ),
            "durations_hours":
                durations,
            "models": [
                "CIS-GRU-D",
                "GRU-D",
            ],
            "model_training":
                False,
            "model_refit":
                False,
            "scaler_refit":
                False,
            "test_used_for_tuning":
                False,
            "performance_driven_duration_selection":
                False,
            "duration_interpolation":
                False,
            "duration_audits":
                duration_audits,
        }

        write_json(
            status_path,
            status,
        )

        print(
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

    # -------------------------------------------------------------------------
    # Merge batch station statistics.
    # -------------------------------------------------------------------------
    print(
        "\n[6] Merging station sufficient statistics"
    )

    stats_glob = (
        BATCH_STATS_DIR
        / "program25B_station_stats_batch_*.parquet"
    )

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet(
                '{qpath(stats_glob)}'
            )
            ORDER BY
                duration_hours,
                model,
                task,
                station_id
        )
        TO '{qpath(STATION_STATS_OUT)}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    station_stats = (
        pd.read_parquet(
            STATION_STATS_OUT
        )
    )

    # -------------------------------------------------------------------------
    # Aggregate audits from completed batch status files.
    # -------------------------------------------------------------------------
    audit_rows = []

    total_processed_samples = 0

    for batch_number in range(
        1,
        batch_count + 1,
    ):
        _, status_path = (
            batch_paths(
                batch_number
            )
        )

        status = load_json(
            status_path
        )

        total_processed_samples += int(
            status[
                "sample_rows"
            ]
        )

        for item in (
            status[
                "duration_audits"
            ]
        ):
            audit_rows.append(
                {
                    "batch_number":
                        batch_number,
                    **item,
                }
            )

    audit_raw = pd.DataFrame(
        audit_rows
    )

    audit_summary = (
        audit_raw
        .groupby(
            "duration_hours",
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
            state_downstream_changed_indicator_time_states=(
                "state_downstream_changed_indicator_time_states",
                "sum",
            ),
            suppressed_grud_valid_update_events=(
                "suppressed_grud_valid_update_events",
                "sum",
            ),
            samples_with_suppressed_grud_valid_update=(
                "samples_with_suppressed_grud_valid_update",
                "sum",
            ),
            duration_seconds=(
                "duration_seconds",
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
        "grud_affected_sample_fraction"
    ] = (
        audit_summary[
            "samples_with_suppressed_grud_valid_update"
        ]
        / EXPECTED_ROWS
    )

    # -------------------------------------------------------------------------
    # Metrics.
    # -------------------------------------------------------------------------
    print(
        "\n[7] Computing frozen duration-response metrics"
    )

    (
        task_metrics,
        macro_metrics,
        macro_contrast,
        target_macro,
        horizon_macro,
    ) = compute_metrics(
        station_stats
    )

    boundary_frames = []

    for threshold in [
        0.05,
        0.10,
        0.20,
    ]:
        boundary_frames.append(
            tested_boundary(
                macro_metrics,
                threshold,
            )
        )

    boundaries = pd.concat(
        boundary_frames,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Baseline exact-reproduction checks on the amended exact-72h-guard cohort.
    #
    # IMPORTANT:
    # Program23D / Program21G headline metrics were computed on the original
    # 2,730,449-row cohort. Program25A-R pre-inference feasibility screening
    # removed 7,222 rows solely because they do not have the additional 72-h
    # guard state required by Program25. Therefore d=0 must reproduce the
    # already-frozen sample-level predictions RESTRICTED TO THIS SAME amended
    # cohort, not the original full-cohort headline workbook values.
    # -------------------------------------------------------------------------
    cis0 = (
        task_metrics.loc[
            (
                task_metrics[
                    "duration_hours"
                ] == 0
            )
            & (
                task_metrics[
                    "model"
                ] == "CIS-GRU-D"
            ),
            [
                "task",
                "nrmse_train_std",
            ],
        ]
        .sort_values(
            "task"
        )
        .reset_index(
            drop=True
        )
    )

    grud0 = (
        task_metrics.loc[
            (
                task_metrics[
                    "duration_hours"
                ] == 0
            )
            & (
                task_metrics[
                    "model"
                ] == "GRU-D"
            ),
            [
                "task",
                "nrmse_train_std",
            ],
        ]
        .sort_values(
            "task"
        )
        .reset_index(
            drop=True
        )
    )

    reference_exprs = []

    for j, task in enumerate(
        TASKS
    ):
        target, htxt = task.rsplit(
            "__",
            1,
        )
        h = int(
            htxt[:-1]
        )

        label = (
            f'c."{target}'
            f'__label_scaled_{h}h"'
        )
        mask = (
            f'c."{target}'
            f'__label_mask_{h}h"'
        )
        cis_pred = (
            f'cp."pred__cis_grud_ensemble__{task}"'
        )
        grud_pred = (
            f'gp."pred__grud_ensemble__{task}"'
        )

        cis_valid = (
            f"({mask}=1 "
            f"AND isfinite({label}) "
            f"AND isfinite({cis_pred}))"
        )

        grud_valid = (
            f"({mask}=1 "
            f"AND isfinite({label}) "
            f"AND isfinite({grud_pred}))"
        )

        reference_exprs.extend([
            f"""
            SUM(
                CASE WHEN {cis_valid}
                THEN POW(
                    CAST({cis_pred} AS DOUBLE)
                    - CAST({label} AS DOUBLE),
                    2
                )
                ELSE 0.0 END
            ) AS cis_sse_{j}
            """,
            f"""
            SUM(
                CASE WHEN {cis_valid}
                THEN 1 ELSE 0 END
            ) AS cis_n_{j}
            """,
            f"""
            SUM(
                CASE WHEN {grud_valid}
                THEN POW(
                    CAST({grud_pred} AS DOUBLE)
                    - CAST({label} AS DOUBLE),
                    2
                )
                ELSE 0.0 END
            ) AS grud_sse_{j}
            """,
            f"""
            SUM(
                CASE WHEN {grud_valid}
                THEN 1 ELSE 0 END
            ) AS grud_n_{j}
            """,
        ])

    reference_sql = ",\n".join(
        reference_exprs
    )

    restricted_reference = con.execute(
        f"""
        SELECT
            {reference_sql}
        FROM read_parquet(
            '{qpath(COMMON_COHORT)}'
        ) c
        INNER JOIN read_parquet(
            '{qpath(CIS_TEST_PRED)}'
        ) cp USING(sample_id)
        INNER JOIN read_parquet(
            '{qpath(GRUD_TEST_PRED)}'
        ) gp USING(sample_id)
        """
    ).fetchdf()

    cis_ref_rows = []
    grud_ref_rows = []

    for j, task in enumerate(
        TASKS
    ):
        cis_n = int(
            restricted_reference.loc[
                0,
                f"cis_n_{j}",
            ]
        )
        grud_n = int(
            restricted_reference.loc[
                0,
                f"grud_n_{j}",
            ]
        )

        if cis_n <= 0 or grud_n <= 0:
            raise RuntimeError(
                f"Restricted baseline reference "
                f"has zero valid rows for {task}."
            )

        cis_ref_rows.append({
            "task":
                task,
            "nrmse_train_std":
                float(
                    math.sqrt(
                        float(
                            restricted_reference.loc[
                                0,
                                f"cis_sse_{j}",
                            ]
                        )
                        / cis_n
                    )
                ),
            "n":
                cis_n,
        })

        grud_ref_rows.append({
            "task":
                task,
            "nrmse_train_std":
                float(
                    math.sqrt(
                        float(
                            restricted_reference.loc[
                                0,
                                f"grud_sse_{j}",
                            ]
                        )
                        / grud_n
                    )
                ),
            "n":
                grud_n,
        })

    cis_ref2 = (
        pd.DataFrame(
            cis_ref_rows
        )
        .sort_values(
            "task"
        )
        .reset_index(
            drop=True
        )
    )

    grud_ref2 = (
        pd.DataFrame(
            grud_ref_rows
        )
        .sort_values(
            "task"
        )
        .reset_index(
            drop=True
        )
    )

    if not (
        cis0[
            "task"
        ].tolist()
        == cis_ref2[
            "task"
        ].tolist()
        == grud0[
            "task"
        ].tolist()
        == grud_ref2[
            "task"
        ].tolist()
    ):
        raise RuntimeError(
            "Restricted baseline task order mismatch."
        )

    cis_task_max_abs_diff = float(
        np.max(
            np.abs(
                cis0[
                    "nrmse_train_std"
                ].to_numpy(
                    float
                )
                - cis_ref2[
                    "nrmse_train_std"
                ].to_numpy(
                    float
                )
            )
        )
    )

    grud_task_max_abs_diff = float(
        np.max(
            np.abs(
                grud0[
                    "nrmse_train_std"
                ].to_numpy(
                    float
                )
                - grud_ref2[
                    "nrmse_train_std"
                ].to_numpy(
                    float
                )
            )
        )
    )

    cis0_macro = float(
        cis0[
            "nrmse_train_std"
        ].mean()
    )

    grud0_macro = float(
        grud0[
            "nrmse_train_std"
        ].mean()
    )

    cis_ref_macro = float(
        cis_ref2[
            "nrmse_train_std"
        ].mean()
    )

    grud_ref_macro = float(
        grud_ref2[
            "nrmse_train_std"
        ].mean()
    )

    # -------------------------------------------------------------------------
    # Hard validation.
    # -------------------------------------------------------------------------
    duration_set = sorted(
        macro_metrics[
            "duration_hours"
        ].unique()
        .astype(
            int
        )
        .tolist()
    )

    nonzero_audit = (
        audit_summary.loc[
            audit_summary[
                "duration_hours"
            ] > 0
        ]
    )

    checks = {
        "exact_processed_sample_rows":
            total_processed_samples
            == EXPECTED_ROWS,

        "station_stats_exact_amended_station_count":
            station_stats[
                "station_id"
            ].nunique()
            == EXPECTED_STATIONS,

        "duration_grid_exact":
            duration_set
            == EXPECTED_DURATIONS,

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

        "every_duration_model_15_tasks":
            bool(
                task_metrics
                .groupby(
                    [
                        "duration_hours",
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

        "all_metrics_finite":
            bool(
                np.isfinite(
                    task_metrics[
                        [
                            "nrmse_train_std",
                            "relative_degradation_vs_0",
                        ]
                    ]
                    .to_numpy(
                        float
                    )
                )
                .all()
            ),

        "first_batch_d0_prediction_reproduction_gate":
            bool(
                first_batch_baseline_gate_audit
                and first_batch_baseline_gate_audit.get(
                    "pass"
                )
            ),

        "baseline_cis_task_reproduction":
            cis_task_max_abs_diff
            <= 1e-6,

        "baseline_grud_task_reproduction":
            grud_task_max_abs_diff
            <= 1e-6,

        "baseline_cis_macro_reproduction":
            abs(
                cis0_macro
                - cis_ref_macro
            )
            <= 1e-6,

        "baseline_grud_macro_reproduction":
            abs(
                grud0_macro
                - grud_ref_macro
            )
            <= 1e-6,

        "every_nonzero_duration_suppresses_state_releases":
            bool(
                (
                    nonzero_audit[
                        "state_suppressed_update_release_events"
                    ]
                    > 0
                )
                .all()
            ),

        "every_nonzero_duration_changes_downstream_state":
            bool(
                (
                    nonzero_audit[
                        "state_downstream_changed_indicator_time_states"
                    ]
                    > 0
                )
                .all()
            ),

        "every_nonzero_duration_suppresses_grud_valid_events":
            bool(
                (
                    nonzero_audit[
                        "suppressed_grud_valid_update_events"
                    ]
                    > 0
                )
                .all()
            ),

        "no_decimal_boundary_interpolation":
            bool(
                (
                    boundaries[
                        "interpolated"
                    ]
                    == False
                )
                .all()
            ),

        "model_training_false":
            True,

        "model_refit_false":
            True,

        "scaler_refit_false":
            True,

        "test_used_for_tuning_false":
            True,

        "duration_selection_by_performance_false":
            True,

        "model_change_false":
            True,

        "first_access_test_false":
            True,
    }

    hard_pass = all(
        checks.values()
    )

    validation_df = pd.DataFrame([
        {
            "check":
                key,
            "status":
                "PASS"
                if value
                else "FAIL",
        }
        for key, value
        in checks.items()
    ])

    # -------------------------------------------------------------------------
    # Write workbooks before final fail so diagnostics remain inspectable.
    # -------------------------------------------------------------------------
    with pd.ExcelWriter(
        METRICS_OUT,
        engine="openpyxl",
    ) as writer:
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

        boundaries.to_excel(
            writer,
            sheet_name="tested_boundaries",
            index=False,
        )

        audit_summary.to_excel(
            writer,
            sheet_name="outage_audit",
            index=False,
        )

        pd.DataFrame([{
            "reference_scope":
                "Program25A-R exact-72h-guard common cohort",
            "reference_rows":
                EXPECTED_ROWS,
            "reference_stations":
                EXPECTED_STATIONS,
            "cis_baseline_macro":
                cis0_macro,
            "cis_reference_macro":
                cis_ref_macro,
            "cis_task_max_abs_diff":
                cis_task_max_abs_diff,
            "grud_baseline_macro":
                grud0_macro,
            "grud_reference_macro":
                grud_ref_macro,
            "grud_task_max_abs_diff":
                grud_task_max_abs_diff,
        }]).to_excel(
            writer,
            sheet_name="baseline_reproduction",
            index=False,
        )

    with pd.ExcelWriter(
        VALIDATION_OUT,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "program":
                PROGRAM,
            "version":
                VERSION,
            "scientific_role":
                "POST_HOC_CONTROLLED_OUTAGE_ROBUSTNESS_EVALUATION",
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
            "duration_selection_by_performance":
                False,
            "duration_interpolation":
                False,
            "hard_validation_pass":
                hard_pass,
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

        cohort_summary.to_excel(
            writer,
            sheet_name="scope_audit",
            index=False,
        )

        audit_summary.to_excel(
            writer,
            sheet_name="outage_audit",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Run info.
    # -------------------------------------------------------------------------
    primary_10 = (
        boundaries.loc[
            boundaries[
                "threshold"
            ] == 0.10
        ]
        .copy()
    )

    result_summary = {
        "baseline": {
            "cis_macro_nrmse":
                cis0_macro,
            "grud_macro_nrmse":
                grud0_macro,
            "delta_cis_minus_grud":
                cis0_macro
                - grud0_macro,
        },
        "duration_curve":
            (
                macro_contrast
                .to_dict(
                    orient="records"
                )
            ),
        "descriptive_10pct_boundaries":
            (
                primary_10[
                    [
                        "model",
                        "status",
                        "reported_boundary",
                    ]
                ]
                .to_dict(
                    orient="records"
                )
            ),
        "inferential_boundary_status":
            (
                "PENDING_PROGRAM25C_STATION_CLUSTER_BOOTSTRAP"
            ),
    }

    run_info = {
        "program":
            PROGRAM,
        "version":
            VERSION,
        "run_time":
            now_text(),
        "scientific_role":
            "POST_HOC_CONTROLLED_OUTAGE_ROBUSTNESS_EVALUATION",
        "first_access_test":
            False,
        "upstream_2024_already_seen":
            True,
        "2024_read":
            True,
        "2024_use":
            "frozen controlled robustness evaluation only",
        "model_training":
            False,
        "model_refit":
            False,
        "scaler_refit":
            False,
        "test_used_for_tuning":
            False,
        "duration_selection_by_performance":
            False,
        "duration_interpolation":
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
            "original_full_cohort_rows":
                2730449,
            "excluded_by_exact72h_guard":
                7222,
            "retained_fraction":
                0.997355,
        },
        "durations_hours":
            durations,
        "models": [
            "CIS-GRU-D",
            "GRU-D",
        ],
        "state_propagation": {
            "cis_state":
                "Program17 v1.3 causal trailing block propagation on frozen 96-D state",
            "grud_state":
                "direct reconstruction of X/M/Delta/X_last0 from suppressed valid-update timeline",
        },
        "first_batch_d0_prediction_reproduction_gate":
            first_batch_baseline_gate_audit,
        "result_summary":
            result_summary,
        "outputs": {
            "station_sufficient_statistics":
                str(
                    STATION_STATS_OUT
                ),
            "metrics":
                str(
                    METRICS_OUT
                ),
            "validation":
                str(
                    VALIDATION_OUT
                ),
        },
        "hard_validation_pass":
            hard_pass,
        "elapsed_seconds":
            float(
                time.perf_counter()
                - total_start
            ),
        "next_stage": (
            "Program25C paired station-cluster bootstrap and "
            "failure-boundary statistical closeout."
        ),
    }

    write_json(
        RUN_INFO_OUT,
        run_info,
    )

    if not hard_pass:
        failed = [
            key
            for key, value
            in checks.items()
            if not value
        ]

        raise RuntimeError(
            "Program25B hard validation failed: "
            + ", ".join(
                failed
            )
        )

    print(
        "\n"
        + "=" * 124
    )
    print(
        "Program25B - FROZEN CONTIGUOUS-OUTAGE "
        "EVALUATION COMPLETE"
    )
    print(
        "=" * 124
    )
    print(
        "hard_validation_pass = True"
    )
    print(
        "first_access_test = FALSE"
    )
    print(
        "model training/refit/tuning/change = FALSE"
    )
    print(
        "duration interpolation = FALSE"
    )
    print()
    print(
        f"baseline CIS-GRU-D macro = "
        f"{cis0_macro:.9f}"
    )
    print(
        f"baseline GRU-D macro     = "
        f"{grud0_macro:.9f}"
    )
    print()
    print(
        "Duration-response:"
    )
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
        ].to_string(
            index=False
        )
    )
    print()
    print(
        "Descriptive tested-duration failure boundaries:"
    )
    print(
        boundaries[
            [
                "model",
                "threshold",
                "reported_boundary",
                "status",
            ]
        ].to_string(
            index=False
        )
    )
    print()
    print(
        f"Station stats: "
        f"{STATION_STATS_OUT}"
    )
    print(
        f"Metrics      : "
        f"{METRICS_OUT}"
    )
    print(
        f"Validation   : "
        f"{VALIDATION_OUT}"
    )
    print(
        f"Run info     : "
        f"{RUN_INFO_OUT}"
    )
    print()
    print(
        "NEXT: Program25C paired station-cluster bootstrap. "
        "Do NOT modify models, durations, thresholds, or boundary rules."
    )
    print(
        "=" * 124
    )

    con.close()


if __name__ == "__main__":
    main()