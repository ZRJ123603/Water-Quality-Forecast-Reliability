from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


# ==========================================================================================
# EMS-V2 Stage4C-5
# Frozen USGS controlled contiguous all-channel outage evaluation
#
# Scientific contract
# -------------------
# * Frozen models/checkpoints/scalers only. No fitting, tuning, refit or site selection.
# * All 5 USGS variables are suppressed synchronously.
# * d = 0,4,8,12,16,24,32,48,72 h.
# * For d>0 the blackout interval is (input_end-d, input_end].
# * GRU-D X/M/Delta/X_last0 and CIS 51-D state are causally reconstructed.
# * 72 h extends before the 12-step (44 h) model history, therefore one common,
#   performance-independent guard cohort is frozen for every duration.
# * d=0 MUST reproduce Stage4C-2B tensors and Stage4C-4 predictions before d>0 is accepted.
# ==========================================================================================


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

BUILDER_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/04c2b_build_usgs_matched_model_tensors_v1_0_1.py'
)

NOMINAL_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/04c4_run_usgs_final_nominal_one_shot.py'
)

DECISION_STATES = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_decision_states_v1.parquet'
)

FINAL_ROOT = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/final_external_evaluation'
)

SCALER_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'
)

FEATURE_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
)

REGISTRY_JSON = (
    _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1/frozen_checkpoint_registry_v1.json'
)

STAGE4C4_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_final_nominal_v1/manifest_v1.json'
)

STAGE4C4_PREDICTIONS = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_final_nominal_v1/final_nominal_predictions_v1.parquet'
)

PROGRAM25_EXTRACT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_model_information_state/authoritative_program25_outage_semantics.txt'
)

OUT_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1'
)

PRED_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_contiguous_outage_v1'
)

AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1'
)

GUARD_COHORT_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1/guard_cohort_v1.parquet'
)

HORIZON_METRICS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/outage_horizon_metrics_v1.csv'
)

CURVE_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/outage_macro_curve_v1.csv'
)

STATION_STATS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/station_sufficient_statistics_v1.parquet'
)

BOOTSTRAP_DRAWS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/paired_station_cluster_bootstrap_draws_v1.parquet'
)

BOOTSTRAP_SUMMARY_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/paired_station_cluster_bootstrap_summary_v1.csv'
)

FAILURE_BOUNDARY_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/failure_boundaries_v1.csv'
)

PREDICTIONS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_contiguous_outage_v1/outage_predictions_v1.parquet'
)

HARD_QA_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1/hard_validation_v1.csv'
)

MANIFEST_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1/manifest_v1.json'
)


MODELS = [
    "GRU-D",
    "CIS-GRU-D",
]

SEEDS = [
    2026,
    2027,
    2028,
]

HORIZONS = [
    4,
    12,
    24,
]

DURATIONS = [
    0,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    72,
]

GRID_HOURS = 4
HISTORY_STEPS = 12
MAX_OUTAGE_STEPS = 18

# Each frozen 7-day window contains 42 decision states.
#
# Stage4C-2B candidate origins use indices:
#
#     11 ... 40
#
# = 30 origins per site-window.
#
# 72 h = 18 × 4 h.
#
# Therefore for a 72 h blackout:
#
#     cutoff_index = origin_index - 18
#
# Requiring:
#
#     origin_index >= 18
#
# ensures t-72 h remains inside the frozen 7-day decision-state window.
GUARD_MIN_ORIGIN_INDEX = 18

EXPECTED_FINAL_ROWS = 1440
EXPECTED_SITES = 12
EXPECTED_FINAL_WINDOWS = 4

EXPECTED_GUARD_ORIGINS_PER_SITE_WINDOW = 23

EXPECTED_GUARD_ROWS = (
    EXPECTED_SITES
    * EXPECTED_FINAL_WINDOWS
    * EXPECTED_GUARD_ORIGINS_PER_SITE_WINDOW
)

FRESH_HOURS = 24.0

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 2026

CI_LO = 0.025
CI_HI = 0.975

TENSOR_TOL = 2e-6
PRED_TOL = 2e-6

DEVICE = torch.device("cpu")


# ==========================================================================================
# Generic helpers
# ==========================================================================================


def parse_args() -> argparse.Namespace:

    p = argparse.ArgumentParser()

    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    p.add_argument(
        "--self-test",
        action="store_true",
    )

    return p.parse_args()


def load_json(
    path: Path,
) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )


def sha256_file(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        while True:

            b = f.read(
                chunk_size
            )

            if not b:
                break

            h.update(
                b
            )

    return h.hexdigest()


def import_module(
    path: Path,
    name: str,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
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

    spec.loader.exec_module(
        module
    )

    return module


def safe_remove(
    path: Path,
) -> None:

    if path.is_dir():

        shutil.rmtree(
            path
        )

    elif path.exists():

        path.unlink()


def prepare_outputs(
    overwrite: bool,
) -> None:

    owned = [
        OUT_ROOT,
        PRED_ROOT,
        AUDIT_ROOT,
    ]

    existing = [
        p
        for p in owned
        if p.exists()
    ]

    if (
        existing
        and not overwrite
    ):

        raise FileExistsError(
            "Stage4C-5 output already exists. "
            "Refusing silent rerun.\n"
            + "\n".join(
                str(p)
                for p in existing
            )
        )

    if overwrite:

        for p in owned:

            safe_remove(
                p
            )

    for p in owned:

        p.mkdir(
            parents=True,
            exist_ok=True,
        )


# ==========================================================================================
# Frozen upstream validation
# ==========================================================================================


def validate_upstream():

    required = [
        BUILDER_SOURCE,
        NOMINAL_SOURCE,
        DECISION_STATES,
        SCALER_JSON,
        FEATURE_JSON,
        REGISTRY_JSON,
        STAGE4C4_MANIFEST,
        STAGE4C4_PREDICTIONS,
        PROGRAM25_EXTRACT,

        FINAL_ROOT / "X.npy",
        FINAL_ROOT / "M.npy",
        FINAL_ROOT / "Delta.npy",
        FINAL_ROOT / "X_last0.npy",
        FINAL_ROOT / "S.npy",
        FINAL_ROOT / "Y_raw.npy",
        FINAL_ROOT / "Y_mask.npy",
        FINAL_ROOT / "metadata.parquet",
    ]

    missing = [
        str(p)
        for p in required
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing frozen upstream asset(s):\n"
            + "\n".join(
                missing
            )
        )

    stage4c4 = load_json(
        STAGE4C4_MANIFEST
    )

    if not bool(
        stage4c4.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage4C-4 hard_validation_pass != True."
        )

    if (
        stage4c4.get(
            "model_fitting"
        )
        is not False
    ):

        raise RuntimeError(
            "Stage4C-4 model_fitting contract changed."
        )

    scalers = load_json(
        SCALER_JSON
    )

    if (
        scalers.get(
            "fit_split"
        )
        != "TRAIN"
    ):

        raise RuntimeError(
            "Scaler fit_split is not TRAIN."
        )

    if bool(
        scalers.get(
            "final_external_evaluation_refit_performed"
        )
    ):

        raise RuntimeError(
            "FINAL scaler refit detected."
        )

    feature = load_json(
        FEATURE_JSON
    )

    registry = load_json(
        REGISTRY_JSON
    )

    if (
        registry.get(
            "status"
        )
        != "FROZEN_PRIMARY_PAIR_CHECKPOINTS"
    ):

        raise RuntimeError(
            "Unexpected Stage4C-3 "
            "checkpoint registry status."
        )

    if bool(
        registry.get(
            "final_external_evaluation_read"
        )
    ):

        # This field means Stage4C-3 read FINAL
        # during model training/selection.
        #
        # It MUST remain False.
        raise RuntimeError(
            "Stage4C-3 registry says FINAL "
            "was read during training."
        )

    rows = registry.get(
        "registry",
        [],
    )

    expected = {
        (
            model,
            seed,
        )
        for model in MODELS
        for seed in SEEDS
    }

    observed = {
        (
            str(
                row["model"]
            ),
            int(
                row["seed"]
            ),
        )
        for row in rows
    }

    if observed != expected:

        raise RuntimeError(
            "Frozen checkpoint set mismatch.\n"
            f"observed={sorted(observed)}\n"
            f"expected={sorted(expected)}"
        )

    for row in rows:

        path = Path(
            str(
                row[
                    "checkpoint_path"
                ]
            )
        )

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        if (
            sha256_file(
                path
            )
            != str(
                row[
                    "sha256"
                ]
            )
        ):

            raise RuntimeError(
                "Checkpoint hash changed: "
                f"{row['model']} "
                f"seed={row['seed']}"
            )

    return (
        stage4c4,
        scalers,
        feature,
        registry,
    )


# ==========================================================================================
# FINAL tensors / decision states
# ==========================================================================================


def load_final_tensors() -> dict[str, Any]:

    out = {

        "X":
            np.load(
                FINAL_ROOT / "X.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "M":
            np.load(
                FINAL_ROOT / "M.npy",
                allow_pickle=False,
            ).astype(
                np.uint8
            ),

        "Delta":
            np.load(
                FINAL_ROOT / "Delta.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "X_last0":
            np.load(
                FINAL_ROOT / "X_last0.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "S":
            np.load(
                FINAL_ROOT / "S.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "Y_raw":
            np.load(
                FINAL_ROOT / "Y_raw.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "Y_mask":
            np.load(
                FINAL_ROOT / "Y_mask.npy",
                allow_pickle=False,
            ).astype(
                np.uint8
            ),

        "metadata":
            pd.read_parquet(
                FINAL_ROOT
                / "metadata.parquet"
            ),
    }

    if (
        len(
            out[
                "metadata"
            ]
        )
        != EXPECTED_FINAL_ROWS
    ):

        raise RuntimeError(
            "FINAL row count changed: "
            f"{len(out['metadata'])} "
            f"!= {EXPECTED_FINAL_ROWS}"
        )

    return out


def load_final_states(
    builder,
) -> pd.DataFrame:

    states = pd.read_parquet(
        DECISION_STATES,
        filters=[
            (
                "split",
                "==",
                "FINAL_EXTERNAL_EVALUATION",
            )
        ],
    )

    expected_rows = (
        EXPECTED_SITES
        * EXPECTED_FINAL_WINDOWS
        * 5
        * 42
    )

    if (
        len(
            states
        )
        != expected_rows
    ):

        raise RuntimeError(
            "FINAL decision-state rows changed: "
            f"{len(states)} "
            f"!= {expected_rows}"
        )

    states[
        "decision_time"
    ] = pd.to_datetime(
        states[
            "decision_time"
        ],
        utc=True,
        errors="coerce",
    )

    states[
        "source_time"
    ] = pd.to_datetime(
        states[
            "source_time"
        ],
        utc=True,
        errors="coerce",
    )

    if states[
        "decision_time"
    ].isna().any():

        raise RuntimeError(
            "Unparseable FINAL decision_time."
        )

    if (
        set(
            states[
                "variable_group"
            ].astype(
                str
            )
        )
        != set(
            builder.VARIABLES
        )
    ):

        raise RuntimeError(
            "FINAL variable set changed."
        )

    return states


def build_segments(
    builder,
    states: pd.DataFrame,
):

    segments = {}

    for (
        site,
        window,
        split,
    ), g in states.groupby(
        [
            "monitoring_location_id",
            "window",
            "split",
        ],
        sort=False,
    ):

        site = str(
            site
        )

        window = str(
            window
        )

        split = str(
            split
        )

        if (
            split
            != "FINAL_EXTERNAL_EVALUATION"
        ):

            raise RuntimeError(
                "Non-FINAL state entered Stage4C-5."
            )

        segments[
            (
                site,
                window,
            )
        ] = builder.build_segment(
            g,
            site=site,
            window=window,
            split=split,
        )

    if (
        len(
            segments
        )
        != EXPECTED_SITES
        * EXPECTED_FINAL_WINDOWS
    ):

        raise RuntimeError(
            "Expected 48 FINAL "
            "site-window segments; "
            f"got {len(segments)}."
        )

    return segments


# ==========================================================================================
# Common 72 h guard cohort
# ==========================================================================================


def freeze_guard_cohort(
    final_meta: pd.DataFrame,
    segments: dict,
):

    rows = []
    keep = []

    meta = (
        final_meta
        .reset_index(
            drop=True
        )
        .copy()
    )

    for (
        row_idx,
        row,
    ) in meta.iterrows():

        site = str(
            row[
                "monitoring_location_id"
            ]
        )

        window = str(
            row[
                "window"
            ]
        )

        origin = pd.Timestamp(
            row[
                "origin_time"
            ]
        )

        if origin.tzinfo is None:

            origin = (
                origin
                .tz_localize(
                    "UTC"
                )
            )

        else:

            origin = (
                origin
                .tz_convert(
                    "UTC"
                )
            )

        seg = segments[
            (
                site,
                window,
            )
        ]

        origin_idx = (
            pd.DatetimeIndex(
                seg[
                    "times"
                ]
            )
            .get_indexer(
                [
                    origin
                ]
            )[0]
        )

        if origin_idx < 0:

            raise RuntimeError(
                "Origin not found in "
                "segment grid: "
                f"{site}/{window}/{origin}"
            )

        eligible = (
            int(
                origin_idx
            )
            >= GUARD_MIN_ORIGIN_INDEX
        )

        if eligible:

            keep.append(
                row_idx
            )

        rows.append(
            {
                "final_row_index":
                    int(
                        row_idx
                    ),

                "sample_id":
                    str(
                        row[
                            "sample_id"
                        ]
                    ),

                "monitoring_location_id":
                    site,

                "window":
                    window,

                "origin_time":
                    origin,

                "origin_index_in_42pt_window":
                    int(
                        origin_idx
                    ),

                "guard_72h_supported":
                    bool(
                        eligible
                    ),

                "selection_uses_model_performance":
                    False,
            }
        )

    audit = pd.DataFrame(
        rows
    )

    keep = np.asarray(
        keep,
        dtype=np.int64,
    )

    if (
        len(
            keep
        )
        != EXPECTED_GUARD_ROWS
    ):

        raise RuntimeError(
            "72h guard row count changed: "
            f"{len(keep)} "
            f"!= {EXPECTED_GUARD_ROWS}"
        )

    per_site_window = (
        audit.loc[
            audit[
                "guard_72h_supported"
            ]
        ]
        .groupby(
            [
                "monitoring_location_id",
                "window",
            ]
        )
        .size()
    )

    if not (
        per_site_window
        == EXPECTED_GUARD_ORIGINS_PER_SITE_WINDOW
    ).all():

        raise RuntimeError(
            "Guard cohort is not "
            "exactly 23 origins "
            "per site-window."
        )

    if (
        audit.loc[
            audit[
                "guard_72h_supported"
            ],
            "monitoring_location_id",
        ]
        .nunique()
        != EXPECTED_SITES
    ):

        raise RuntimeError(
            "Guard cohort lost "
            "a formal station."
        )

    return (
        audit,
        keep,
    )


# ==========================================================================================
# Causal outage reconstruction
# ==========================================================================================


def stressed_raw_state(
    builder,
    seg: dict[str, Any],
    cutoff_idx: int,
) -> dict[str, np.ndarray]:

    """
    Suppress every new release after cutoff_idx.

    State at cutoff is retained.

    For q > cutoff:

    update/new-observation = 0
    revision/delay remain structurally neutral
    age and time_since_last_valid increase from
    the source available at cutoff
    24h missing/stale states are recomputed
    consecutive_missing_steps increments
    global valid/updated counts are recomputed
    calendar channels are unchanged
    """

    raw_state = {
        key:
            np.asarray(
                value,
                dtype=np.float64,
            ).copy()
        for (
            key,
            value,
        )
        in seg[
            "raw_state"
        ].items()
    }

    times = pd.DatetimeIndex(
        seg[
            "times"
        ]
    )

    for var in builder.VARIABLES:

        p = seg[
            "per_var"
        ][
            var
        ]

        base_source = (
            p[
                "source"
            ][
                cutoff_idx
            ]
        )

        base_raw = (
            float(
                p[
                    "raw"
                ][
                    cutoff_idx
                ]
            )
            if np.isfinite(
                p[
                    "raw"
                ][
                    cutoff_idx
                ]
            )
            else np.nan
        )

        run = float(
            raw_state[
                f"{var}"
                "__consecutive_missing_steps"
            ][
                cutoff_idx
            ]
        )

        for q in range(
            cutoff_idx + 1,
            len(
                times
            ),
        ):

            raw_state[
                f"{var}"
                "__update_flag"
            ][
                q
            ] = 0.0

            raw_state[
                f"{var}"
                "__new_observation_flag"
            ][
                q
            ] = 0.0

            raw_state[
                f"{var}"
                "__revision_update_flag"
            ][
                q
            ] = 0.0

            raw_state[
                f"{var}"
                "__information_delay_hours"
            ][
                q
            ] = 0.0

            run += 1.0

            raw_state[
                f"{var}"
                "__consecutive_missing_steps"
            ][
                q
            ] = run

            if (
                pd.isna(
                    base_source
                )
                or not np.isfinite(
                    base_raw
                )
            ):

                age = np.nan
                missing24 = 1.0
                stale24 = 0.0

            else:

                age = float(
                    (
                        pd.Timestamp(
                            times[
                                q
                            ]
                        )
                        - pd.Timestamp(
                            base_source
                        )
                    )
                    .total_seconds()
                    / 3600.0
                )

                missing24 = float(
                    (
                        not np.isfinite(
                            age
                        )
                    )
                    or (
                        age
                        > FRESH_HOURS
                    )
                )

                stale24 = float(
                    np.isfinite(
                        age
                    )
                    and (
                        age
                        > FRESH_HOURS
                    )
                )

            raw_state[
                f"{var}"
                "__observation_age_hours"
            ][
                q
            ] = age

            raw_state[
                f"{var}"
                "__time_since_last_valid_hours"
            ][
                q
            ] = age

            raw_state[
                f"{var}"
                "__model_missing_mask_24h"
            ][
                q
            ] = missing24

            raw_state[
                f"{var}"
                "__stale_mask_24h"
            ][
                q
            ] = stale24

    missing_matrix = np.stack(
        [
            raw_state[
                f"{v}"
                "__model_missing_mask_24h"
            ]
            for v in builder.VARIABLES
        ],
        axis=1,
    )

    updated_matrix = np.stack(
        [
            raw_state[
                f"{v}"
                "__update_flag"
            ]
            for v in builder.VARIABLES
        ],
        axis=1,
    )

    raw_state[
        "core_valid_indicator_count"
    ] = (
        len(
            builder.VARIABLES
        )
        - missing_matrix.sum(
            axis=1
        )
    ).astype(
        np.float64
    )

    raw_state[
        "core_updated_indicator_count"
    ] = (
        updated_matrix.sum(
            axis=1
        )
    ).astype(
        np.float64
    )

    cyc = builder.cyclic_time_features(
        times
    )

    for name in [
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
    ]:

        raw_state[
            name
        ] = cyc[
            name
        ].astype(
            np.float64
        )

    return raw_state


def stressed_sample(
    builder,
    seg: dict[str, Any],
    origin_idx: int,
    duration_hours: int,
    grud_scaler: dict[str, Any],
    state_scalers: dict[str, Any],
):

    outage_steps = int(
        duration_hours
        // GRID_HOURS
    )

    if (
        outage_steps
        > MAX_OUTAGE_STEPS
    ):

        raise RuntimeError(
            "Frozen outage exceeds 72 h."
        )

    cutoff_idx = int(
        origin_idx
        - outage_steps
    )

    if cutoff_idx < 0:

        raise RuntimeError(
            "Sample lacks sufficient "
            "72h guard support."
        )

    input_start_idx = int(
        origin_idx
        - HISTORY_STEPS
        + 1
    )

    input_stop_idx = int(
        origin_idx
        + 1
    )

    # ------------------------------------------------------------------
    # GRU-D M
    #
    # Interval:
    #
    #     (cutoff, input_end]
    #
    # Therefore cutoff itself remains available.
    # ------------------------------------------------------------------

    M_full = (
        seg[
            "M"
        ]
        .astype(
            np.uint8,
            copy=True,
        )
    )

    if duration_hours > 0:

        M_full[
            cutoff_idx + 1 :,
            :,
        ] = 0

    # ------------------------------------------------------------------
    # GRU-D X
    #
    # Standardized observed values are retained only where
    # stressed M == 1.
    # ------------------------------------------------------------------

    X_nominal_full = (
        builder
        .transform_grud_X_timeline(
            seg,
            grud_scaler,
        )
    )

    X_full = np.where(
        M_full
        == 1,
        X_nominal_full,
        0.0,
    ).astype(
        np.float32
    )

    # ------------------------------------------------------------------
    # GRU-D Delta
    #
    # Recompute over the complete 7-day causal segment.
    #
    # It is not reset at the 12-step model-input boundary.
    # ------------------------------------------------------------------

    Delta_full = builder.canonical_delta(
        M_full,
        pd.DatetimeIndex(
            seg[
                "times"
            ]
        ),
    )

    # ------------------------------------------------------------------
    # GRU-D X_last0
    #
    # Latest remaining valid M=1 update strictly before input_start.
    #
    # If absent in the frozen segment:
    #
    # TRAIN-mean fallback -> standardized zero.
    # ------------------------------------------------------------------

    X_last0 = np.zeros(
        len(
            builder.VARIABLES
        ),
        dtype=np.float32,
    )

    for (
        j,
        var,
    ) in enumerate(
        builder.VARIABLES
    ):

        positions = np.flatnonzero(
            M_full[
                :input_start_idx,
                j,
            ]
            == 1
        )

        if positions.size:

            pos = int(
                positions[
                    -1
                ]
            )

            raw0 = float(
                seg[
                    "per_var"
                ][
                    var
                ][
                    "raw"
                ][
                    pos
                ]
            )

            if not np.isfinite(
                raw0
            ):

                raise RuntimeError(
                    "Stressed X_last0 "
                    "selected nonfinite "
                    "raw value."
                )

            sc = grud_scaler[
                var
            ]

            X_last0[
                j
            ] = np.float32(
                (
                    raw0
                    - float(
                        sc[
                            "mean"
                        ]
                    )
                )
                / float(
                    sc[
                        "std"
                    ]
                )
            )

        else:

            X_last0[
                j
            ] = 0.0

    # ------------------------------------------------------------------
    # CIS state
    #
    # Full causal reconstruction.
    #
    # No hand-patching of only final-step features.
    # ------------------------------------------------------------------

    if duration_hours == 0:

        stress_seg = seg

    else:

        stress_seg = {
            **seg,

            "raw_state":
                stressed_raw_state(
                    builder,
                    seg,
                    cutoff_idx,
                ),
        }

    S_full = (
        builder
        .transform_state_sequence(
            stress_seg,
            state_scalers,
        )
    )

    X = X_full[
        input_start_idx:
        input_stop_idx
    ].copy()

    M = M_full[
        input_start_idx:
        input_stop_idx
    ].copy()

    Delta = Delta_full[
        input_start_idx:
        input_stop_idx
    ].copy()

    S = S_full[
        input_start_idx:
        input_stop_idx
    ].copy()

    if X.shape != (
        12,
        5,
    ):

        raise RuntimeError(
            f"X shape mismatch: {X.shape}"
        )

    if M.shape != (
        12,
        5,
    ):

        raise RuntimeError(
            f"M shape mismatch: {M.shape}"
        )

    if Delta.shape != (
        12,
        5,
    ):

        raise RuntimeError(
            "Delta shape mismatch: "
            f"{Delta.shape}"
        )

    if X_last0.shape != (
        5,
    ):

        raise RuntimeError(
            "X_last0 shape mismatch: "
            f"{X_last0.shape}"
        )

    if S.shape != (
        12,
        51,
    ):

        raise RuntimeError(
            f"S shape mismatch: {S.shape}"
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
            "Nonfinite stressed tensor detected."
        )

    return {
        "X":
            X,

        "M":
            M,

        "Delta":
            Delta,

        "X_last0":
            X_last0,

        "S":
            S,
    }


def build_duration_tensors(
    builder,
    guard_meta: pd.DataFrame,
    segments: dict,
    duration_hours: int,
    grud_scaler: dict[str, Any],
    state_scalers: dict[str, Any],
):

    pieces = {
        "X":
            [],

        "M":
            [],

        "Delta":
            [],

        "X_last0":
            [],

        "S":
            [],
    }

    for row in guard_meta.itertuples(
        index=False
    ):

        key = (
            str(
                row.monitoring_location_id
            ),
            str(
                row.window
            ),
        )

        seg = segments[
            key
        ]

        origin = pd.Timestamp(
            row.origin_time
        )

        origin_idx = (
            pd.DatetimeIndex(
                seg[
                    "times"
                ]
            )
            .get_indexer(
                [
                    origin
                ]
            )[0]
        )

        if origin_idx < 0:

            raise RuntimeError(
                "Guard origin disappeared "
                "from segment grid."
            )

        sample = stressed_sample(
            builder,
            seg,
            int(
                origin_idx
            ),
            int(
                duration_hours
            ),
            grud_scaler,
            state_scalers,
        )

        for name in pieces:

            pieces[
                name
            ].append(
                sample[
                    name
                ]
            )

    out = {

        "X":
            np.stack(
                pieces[
                    "X"
                ]
            ).astype(
                np.float32
            ),

        "M":
            np.stack(
                pieces[
                    "M"
                ]
            ).astype(
                np.uint8
            ),

        "Delta":
            np.stack(
                pieces[
                    "Delta"
                ]
            ).astype(
                np.float32
            ),

        "X_last0":
            np.stack(
                pieces[
                    "X_last0"
                ]
            ).astype(
                np.float32
            ),

        "S":
            np.stack(
                pieces[
                    "S"
                ]
            ).astype(
                np.float32
            ),
    }

    if (
        len(
            out[
                "X"
            ]
        )
        != EXPECTED_GUARD_ROWS
    ):

        raise RuntimeError(
            "Duration tensor row count changed."
        )

    return out


# ==========================================================================================
# Frozen models / prediction
# ==========================================================================================


def load_frozen_models(
    nominal,
    registry: dict[str, Any],
):

    mapping = {
        (
            str(
                row[
                    "model"
                ]
            ),
            int(
                row[
                    "seed"
                ]
            ),
        ):
            row

        for row
        in registry[
            "registry"
        ]
    }

    models = {}

    for model_name in MODELS:

        models[
            model_name
        ] = []

        for seed in SEEDS:

            row = mapping[
                (
                    model_name,
                    seed,
                )
            ]

            path = Path(
                str(
                    row[
                        "checkpoint_path"
                    ]
                )
            )

            if (
                sha256_file(
                    path
                )
                != str(
                    row[
                        "sha256"
                    ]
                )
            ):

                raise RuntimeError(
                    "Checkpoint hash changed: "
                    f"{model_name}/{seed}"
                )

            ckpt = torch.load(
                path,
                map_location=DEVICE,
                weights_only=False,
            )

            if (
                str(
                    ckpt[
                        "model"
                    ]
                )
                != model_name
            ):

                raise RuntimeError(
                    "Checkpoint model "
                    "identity mismatch."
                )

            if (
                int(
                    ckpt[
                        "seed"
                    ]
                )
                != seed
            ):

                raise RuntimeError(
                    "Checkpoint seed "
                    "identity mismatch."
                )

            model = (
                nominal
                .build_model(
                    model_name
                )
            )

            model.load_state_dict(
                ckpt[
                    "model_state_dict"
                ],
                strict=True,
            )

            model.eval()

            models[
                model_name
            ].append(
                model
            )

    return models


@torch.no_grad()
def predict_ensemble(
    nominal,
    models,
    model_name: str,
    tensors: dict[str, np.ndarray],
):

    data = {
        "X":
            tensors[
                "X"
            ],

        "M":
            tensors[
                "M"
            ].astype(
                np.float32
            ),

        "Delta":
            tensors[
                "Delta"
            ],

        "X_last0":
            tensors[
                "X_last0"
            ],

        "S":
            tensors[
                "S"
            ],
    }

    seed_predictions = []

    for model in models:

        seed_predictions.append(
            nominal.predict_model(
                model,
                model_name,
                data,
                batch_size=512,
            )
        )

    pred = np.mean(
        np.stack(
            seed_predictions,
            axis=0,
        ),
        axis=0,
    ).astype(
        np.float32
    )

    if not np.isfinite(
        pred
    ).all():

        raise RuntimeError(
            f"{model_name}: "
            "nonfinite prediction."
        )

    return pred


# ==========================================================================================
# Point metrics
# ==========================================================================================


def horizon_metrics(
    nominal,
    y_raw,
    y_mask,
    pred_raw,
    label_scalers,
    model_name,
    duration_hours,
):

    df = nominal.horizon_metrics(
        y_raw=y_raw,
        y_mask=y_mask,
        pred_raw=pred_raw,
        label_scalers=label_scalers,
        model=model_name,
        seed=None,
        ensemble=True,
    )

    df[
        "duration_hours"
    ] = int(
        duration_hours
    )

    return df


def build_station_stats(
    guard_meta: pd.DataFrame,
    y_raw: np.ndarray,
    y_mask: np.ndarray,
    pred_raw_map: dict,
):

    site_array = (
        guard_meta[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .to_numpy()
    )

    sites = sorted(
        set(
            site_array
        )
    )

    rows = []

    for duration in DURATIONS:

        for model_name in MODELS:

            pred = pred_raw_map[
                (
                    duration,
                    model_name,
                )
            ]

            for site in sites:

                site_mask = (
                    site_array
                    == site
                )

                for (
                    j,
                    h,
                ) in enumerate(
                    HORIZONS
                ):

                    valid = (
                        site_mask
                        & (
                            y_mask[
                                :,
                                j,
                            ]
                            == 1
                        )
                        & np.isfinite(
                            y_raw[
                                :,
                                j,
                            ]
                        )
                        & np.isfinite(
                            pred[
                                :,
                                j,
                            ]
                        )
                    )

                    err = (
                        pred[
                            valid,
                            j,
                        ]
                        .astype(
                            np.float64
                        )
                        - y_raw[
                            valid,
                            j,
                        ]
                        .astype(
                            np.float64
                        )
                    )

                    rows.append(
                        {
                            "duration_hours":
                                duration,

                            "model":
                                model_name,

                            "monitoring_location_id":
                                site,

                            "horizon_hours":
                                h,

                            "n":
                                int(
                                    valid.sum()
                                ),

                            "sse_raw":
                                float(
                                    np.sum(
                                        err ** 2
                                    )
                                ),
                        }
                    )

    return pd.DataFrame(
        rows
    )


# ==========================================================================================
# Paired station-cluster bootstrap
# ==========================================================================================


def paired_station_cluster_bootstrap(
    station_stats: pd.DataFrame,
    label_scalers: dict[str, Any],
):

    sites = sorted(
        station_stats[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .unique()
        .tolist()
    )

    if (
        len(
            sites
        )
        != EXPECTED_SITES
    ):

        raise RuntimeError(
            "Bootstrap station count changed."
        )

    site_idx = {
        site:
            i

        for (
            i,
            site,
        )
        in enumerate(
            sites
        )
    }

    duration_idx = {
        duration:
            i

        for (
            i,
            duration,
        )
        in enumerate(
            DURATIONS
        )
    }

    model_idx = {
        model:
            i

        for (
            i,
            model,
        )
        in enumerate(
            MODELS
        )
    }

    horizon_idx = {
        horizon:
            i

        for (
            i,
            horizon,
        )
        in enumerate(
            HORIZONS
        )
    }

    shape = (
        len(
            sites
        ),
        len(
            DURATIONS
        ),
        len(
            MODELS
        ),
        len(
            HORIZONS
        ),
    )

    sse = np.zeros(
        shape,
        dtype=np.float64,
    )

    n = np.zeros(
        shape,
        dtype=np.int64,
    )

    for row in station_stats.itertuples(
        index=False
    ):

        i = site_idx[
            str(
                row.monitoring_location_id
            )
        ]

        d = duration_idx[
            int(
                row.duration_hours
            )
        ]

        m = model_idx[
            str(
                row.model
            )
        ]

        h = horizon_idx[
            int(
                row.horizon_hours
            )
        ]

        sse[
            i,
            d,
            m,
            h,
        ] = float(
            row.sse_raw
        )

        n[
            i,
            d,
            m,
            h,
        ] = int(
            row.n
        )

    train_std = np.array(
        [
            float(
                label_scalers[
                    str(
                        h
                    )
                ][
                    "std"
                ]
            )
            for h in HORIZONS
        ],
        dtype=np.float64,
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    cluster_draws = rng.integers(
        0,
        len(
            sites
        ),
        size=(
            BOOTSTRAP_REPS,
            len(
                sites
            ),
        ),
        endpoint=False,
    )

    macro = np.full(
        (
            BOOTSTRAP_REPS,
            len(
                DURATIONS
            ),
            len(
                MODELS
            ),
        ),
        np.nan,
        dtype=np.float64,
    )

    # Same station-resampling draw is used for:
    #
    #     every duration
    #     both models
    #
    # This preserves paired inference.
    for rep in range(
        BOOTSTRAP_REPS
    ):

        draw = cluster_draws[
            rep
        ]

        for (
            duration_i,
            duration,
        ) in enumerate(
            DURATIONS
        ):

            for (
                model_i,
                model_name,
            ) in enumerate(
                MODELS
            ):

                sse_sum = sse[
                    draw,
                    duration_i,
                    model_i,
                    :,
                ].sum(
                    axis=0
                )

                n_sum = n[
                    draw,
                    duration_i,
                    model_i,
                    :,
                ].sum(
                    axis=0
                )

                rmse = np.sqrt(
                    np.divide(
                        sse_sum,
                        n_sum,
                        out=np.full(
                            len(
                                HORIZONS
                            ),
                            np.nan,
                            dtype=np.float64,
                        ),
                        where=(
                            n_sum
                            > 0
                        ),
                    )
                )

                nrmse = (
                    rmse
                    / train_std
                )

                macro[
                    rep,
                    duration_i,
                    model_i,
                ] = float(
                    np.nanmean(
                        nrmse
                    )
                )

    rows = []

    d0_index = duration_idx[
        0
    ]

    for rep in range(
        BOOTSTRAP_REPS
    ):

        for (
            duration_i,
            duration,
        ) in enumerate(
            DURATIONS
        ):

            grud = macro[
                rep,
                duration_i,
                model_idx[
                    "GRU-D"
                ],
            ]

            cis = macro[
                rep,
                duration_i,
                model_idx[
                    "CIS-GRU-D"
                ],
            ]

            grud0 = macro[
                rep,
                d0_index,
                model_idx[
                    "GRU-D"
                ],
            ]

            cis0 = macro[
                rep,
                d0_index,
                model_idx[
                    "CIS-GRU-D"
                ],
            ]

            rows.append(
                {
                    "bootstrap_rep":
                        rep + 1,

                    "duration_hours":
                        duration,

                    "grud_macro_nrmse":
                        grud,

                    "cis_grud_macro_nrmse":
                        cis,

                    "cis_minus_grud_macro_nrmse":
                        cis
                        - grud,

                    "grud_relative_degradation_from_d0":
                        (
                            grud
                            - grud0
                        )
                        / grud0,

                    "cis_relative_degradation_from_d0":
                        (
                            cis
                            - cis0
                        )
                        / cis0,
                }
            )

    draws = pd.DataFrame(
        rows
    )

    quantities = [
        "grud_macro_nrmse",
        "cis_grud_macro_nrmse",
        "cis_minus_grud_macro_nrmse",
        "grud_relative_degradation_from_d0",
        "cis_relative_degradation_from_d0",
    ]

    summary_rows = []

    for duration in DURATIONS:

        g = draws.loc[
            draws[
                "duration_hours"
            ]
            == duration
        ]

        for quantity in quantities:

            arr = g[
                quantity
            ].to_numpy(
                dtype=np.float64
            )

            lo, hi = np.quantile(
                arr,
                [
                    CI_LO,
                    CI_HI,
                ],
            )

            summary_rows.append(
                {
                    "duration_hours":
                        duration,

                    "quantity":
                        quantity,

                    "bootstrap_mean":
                        float(
                            np.mean(
                                arr
                            )
                        ),

                    "bootstrap_median":
                        float(
                            np.median(
                                arr
                            )
                        ),

                    "ci_lower":
                        float(
                            lo
                        ),

                    "ci_upper":
                        float(
                            hi
                        ),

                    "bootstrap_repetitions":
                        BOOTSTRAP_REPS,

                    "bootstrap_seed":
                        BOOTSTRAP_SEED,

                    "cluster_unit":
                        "monitoring_location_id",

                    "paired_across_models_and_durations":
                        True,
                }
            )

    return (
        draws,
        pd.DataFrame(
            summary_rows
        ),
    )


# ==========================================================================================
# Failure boundary
# ==========================================================================================


def tested_duration_boundary(
    curve: pd.DataFrame,
    model_name: str,
    threshold: float,
) -> str:

    g = (
        curve.loc[
            curve[
                "model"
            ]
            == model_name
        ]
        .sort_values(
            "duration_hours"
        )
        .reset_index(
            drop=True
        )
    )

    hit = g.loc[
        (
            g[
                "duration_hours"
            ]
            > 0
        )
        & (
            g[
                "relative_degradation_from_d0"
            ]
            >= threshold
        )
    ]

    if hit.empty:

        return (
            ">72 h within "
            "tested stress range"
        )

    duration = int(
        hit.iloc[
            0
        ][
            "duration_hours"
        ]
    )

    durations = (
        g[
            "duration_hours"
        ]
        .astype(
            int
        )
        .tolist()
    )

    idx = durations.index(
        duration
    )

    previous = durations[
        idx - 1
    ]

    return (
        f"({previous},{duration}] h"
    )


# ==========================================================================================
# Pure self-test
# ==========================================================================================


def self_test() -> None:

    if DURATIONS != [
        0,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        72,
    ]:

        raise RuntimeError(
            "Frozen duration grid changed."
        )

    if (
        GUARD_MIN_ORIGIN_INDEX
        != 18
    ):

        raise RuntimeError(
            "72h guard rule changed."
        )

    if (
        EXPECTED_GUARD_ROWS
        != 1104
    ):

        raise RuntimeError(
            "Expected guard-row "
            "count changed."
        )

    print(
        "Stage4C-5 helper self-test: PASS"
    )

    print(
        "durations =",
        DURATIONS,
    )

    print(
        "72h guard = origin_idx >= 18"
    )

    print(
        "expected guard rows =",
        EXPECTED_GUARD_ROWS,
    )

    print(
        "bootstrap =",
        BOOTSTRAP_REPS,
        "seed =",
        BOOTSTRAP_SEED,
    )


# ==========================================================================================
# Main
# ==========================================================================================


def main() -> None:

    args = parse_args()

    if args.self_test:

        self_test()
        return

    (
        stage4c4,
        scalers,
        feature,
        registry,
    ) = validate_upstream()

    prepare_outputs(
        args.overwrite
    )

    # ------------------------------------------------------------------
    # Reuse the exact frozen Stage4C-2B tensor/state implementation.
    # ------------------------------------------------------------------

    builder = import_module(
        BUILDER_SOURCE,
        "ems_v2_stage4c2b_frozen_helpers",
    )

    # ------------------------------------------------------------------
    # Reuse the exact frozen Stage4C-4 model/inference/metric implementation.
    # ------------------------------------------------------------------

    nominal = import_module(
        NOMINAL_SOURCE,
        "ems_v2_stage4c4_frozen_helpers",
    )

    if (
        list(
            feature[
                "variables"
            ]
        )
        != list(
            builder.VARIABLES
        )
    ):

        raise RuntimeError(
            "Frozen variable order changed."
        )

    if (
        list(
            feature[
                "information_state_feature_order"
            ]
        )
        != list(
            builder.STATE_FEATURES
        )
    ):

        raise RuntimeError(
            "Frozen information-state "
            "order changed."
        )

    grud_scaler = scalers[
        "grud_input_scaler"
    ]

    state_scalers = scalers[
        "information_state_scalers"
    ]

    label_scalers = scalers[
        "do_label_scalers_by_horizon"
    ]

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage4C-5: "
        "FROZEN USGS CONTIGUOUS "
        "ALL-CHANNEL OUTAGE"
    )

    print(
        "=" * 120
    )

    print(
        "model fitting / refit / tuning = FALSE"
    )

    print(
        "checkpoint selection            = FALSE"
    )

    print(
        "performance-based filtering     = FALSE"
    )

    print(
        "durations                       =",
        DURATIONS,
    )

    print(
        "outage interval                 = "
        "(input_end-d, input_end]"
    )

    print(
        "72h guard                       = "
        "origin_idx >= 18"
    )

    print(
        "bootstrap                       = "
        "5000 paired station-cluster draws"
    )

    print()

    # ======================================================================================
    # 1. FINAL assets
    # ======================================================================================

    print(
        "[1/9] Loading frozen FINAL tensors "
        "and FINAL decision-state segments..."
    )

    final = load_final_tensors()

    states = load_final_states(
        builder
    )

    segments = build_segments(
        builder,
        states,
    )

    # ======================================================================================
    # 2. Common guard cohort
    # ======================================================================================

    print(
        "[2/9] Freezing pure time-support "
        "72h guard cohort..."
    )

    (
        guard_audit,
        keep,
    ) = freeze_guard_cohort(
        final[
            "metadata"
        ],
        segments,
    )

    guard_audit.to_parquet(
        GUARD_COHORT_OUT,
        index=False,
    )

    guard_meta = (
        final[
            "metadata"
        ]
        .iloc[
            keep
        ]
        .reset_index(
            drop=True
        )
        .copy()
    )

    y_raw = final[
        "Y_raw"
    ][
        keep
    ]

    y_mask = final[
        "Y_mask"
    ][
        keep
    ]

    print(
        "guard rows   =",
        len(
            guard_meta
        ),
    )

    print(
        "formal sites =",
        guard_meta[
            "monitoring_location_id"
        ].nunique(),
    )

    print(
        "label masks  =",
        y_mask
        .sum(
            axis=0
        )
        .astype(
            int
        )
        .tolist(),
    )

    # ======================================================================================
    # 3. d=0 tensor reproduction
    # ======================================================================================

    print(
        "[3/9] Reconstructing d=0 and "
        "enforcing tensor reproduction gate..."
    )

    d0 = build_duration_tensors(
        builder,
        guard_meta,
        segments,
        0,
        grud_scaler,
        state_scalers,
    )

    tensor_errors = {

        "X":
            float(
                np.max(
                    np.abs(
                        d0[
                            "X"
                        ]
                        - final[
                            "X"
                        ][
                            keep
                        ]
                    )
                )
            ),

        "Delta":
            float(
                np.max(
                    np.abs(
                        d0[
                            "Delta"
                        ]
                        - final[
                            "Delta"
                        ][
                            keep
                        ]
                    )
                )
            ),

        "X_last0":
            float(
                np.max(
                    np.abs(
                        d0[
                            "X_last0"
                        ]
                        - final[
                            "X_last0"
                        ][
                            keep
                        ]
                    )
                )
            ),

        "S":
            float(
                np.max(
                    np.abs(
                        d0[
                            "S"
                        ]
                        - final[
                            "S"
                        ][
                            keep
                        ]
                    )
                )
            ),
    }

    m_exact = bool(
        np.array_equal(
            d0[
                "M"
            ],
            final[
                "M"
            ][
                keep
            ],
        )
    )

    if not m_exact:

        raise RuntimeError(
            "d=0 M reproduction gate FAILED."
        )

    if (
        max(
            tensor_errors.values()
        )
        > TENSOR_TOL
    ):

        raise RuntimeError(
            "d=0 tensor reproduction "
            "gate FAILED: "
            f"{tensor_errors}"
        )

    print(
        "d=0 tensor gate PASS:"
    )

    print(
        tensor_errors
    )

    print(
        "M_exact = True"
    )

    # ======================================================================================
    # 4. Frozen checkpoints and d=0 prediction reproduction
    # ======================================================================================

    print(
        "[4/9] Loading six frozen checkpoints "
        "and enforcing Stage4C-4 prediction gate..."
    )

    frozen_models = (
        load_frozen_models(
            nominal,
            registry,
        )
    )

    pred_z: dict[
        tuple[
            int,
            str,
        ],
        np.ndarray,
    ] = {}

    pred_raw: dict[
        tuple[
            int,
            str,
        ],
        np.ndarray,
    ] = {}

    for model_name in MODELS:

        z = predict_ensemble(
            nominal,
            frozen_models[
                model_name
            ],
            model_name,
            d0,
        )

        pred_z[
            (
                0,
                model_name,
            )
        ] = z

        pred_raw[
            (
                0,
                model_name,
            )
        ] = (
            nominal
            .inverse_predictions(
                z,
                label_scalers,
            )
        )

    ref = pd.read_parquet(
        STAGE4C4_PREDICTIONS
    )

    ref[
        "sample_id"
    ] = (
        ref[
            "sample_id"
        ]
        .astype(
            str
        )
    )

    reference_order = (
        guard_meta[
            "sample_id"
        ]
        .astype(
            str
        )
        .tolist()
    )

    ref = (
        ref
        .set_index(
            "sample_id"
        )
        .loc[
            reference_order
        ]
        .reset_index()
    )

    prediction_errors = {}

    for (
        j,
        h,
    ) in enumerate(
        HORIZONS
    ):

        for (
            model_name,
            slug,
        ) in [
            (
                "GRU-D",
                "grud",
            ),
            (
                "CIS-GRU-D",
                "cis_grud",
            ),
        ]:

            expected = ref[
                f"{slug}"
                f"_ensemble_do_{h}h_scaled"
            ].to_numpy(
                dtype=np.float32
            )

            observed = pred_z[
                (
                    0,
                    model_name,
                )
            ][
                :,
                j,
            ]

            err = float(
                np.max(
                    np.abs(
                        observed
                        - expected
                    )
                )
            )

            prediction_errors[
                f"{model_name}_{h}h"
            ] = err

            if err > PRED_TOL:

                raise RuntimeError(
                    "d=0 Stage4C-4 prediction "
                    "reproduction FAILED for "
                    f"{model_name}/{h}h: "
                    f"max_abs={err}"
                )

    print(
        "d=0 prediction gate PASS; "
        "max_abs =",
        max(
            prediction_errors.values()
        ),
    )

    # ======================================================================================
    # 5. d>0 outage conditions
    # ======================================================================================

    print(
        "[5/9] Running frozen d>0 "
        "outage conditions..."
    )

    duration_audit_rows = []

    for duration in DURATIONS:

        if duration == 0:

            tensors = d0

        else:

            tensors = (
                build_duration_tensors(
                    builder,
                    guard_meta,
                    segments,
                    duration,
                    grud_scaler,
                    state_scalers,
                )
            )

            for model_name in MODELS:

                z = predict_ensemble(
                    nominal,
                    frozen_models[
                        model_name
                    ],
                    model_name,
                    tensors,
                )

                pred_z[
                    (
                        duration,
                        model_name,
                    )
                ] = z

                pred_raw[
                    (
                        duration,
                        model_name,
                    )
                ] = (
                    nominal
                    .inverse_predictions(
                        z,
                        label_scalers,
                    )
                )

        duration_audit_rows.append(
            {
                "duration_hours":
                    duration,

                "rows":
                    len(
                        guard_meta
                    ),

                "sites":
                    int(
                        guard_meta[
                            "monitoring_location_id"
                        ].nunique()
                    ),

                "M_rate":
                    float(
                        tensors[
                            "M"
                        ].mean()
                    ),

                "Delta_median_hours":
                    float(
                        np.median(
                            tensors[
                                "Delta"
                            ]
                        )
                    ),

                "Delta_p95_hours":
                    float(
                        np.quantile(
                            tensors[
                                "Delta"
                            ],
                            0.95,
                        )
                    ),

                "Delta_max_hours":
                    float(
                        np.max(
                            tensors[
                                "Delta"
                            ]
                        )
                    ),
            }
        )

        print(
            f"  d={duration:>2}h  "
            f"M_rate="
            f"{tensors['M'].mean():.6f}  "
            f"Delta_P95="
            f"{np.quantile(tensors['Delta'], 0.95):.3f}"
        )

    # ======================================================================================
    # 6. Point metrics and prediction audit
    # ======================================================================================

    print(
        "[6/9] Computing horizon and "
        "macro point metrics..."
    )

    horizon_frames = []
    prediction_frames = []

    for duration in DURATIONS:

        prediction_block = guard_meta[
            [
                "sample_id",
                "monitoring_location_id",
                "window",
                "origin_time",
            ]
        ].copy()

        prediction_block[
            "duration_hours"
        ] = duration

        for (
            j,
            h,
        ) in enumerate(
            HORIZONS
        ):

            prediction_block[
                f"y_true_do_{h}h_raw"
            ] = y_raw[
                :,
                j,
            ]

            prediction_block[
                f"Y_mask_{h}h"
            ] = y_mask[
                :,
                j,
            ]

        for (
            model_name,
            slug,
        ) in [
            (
                "GRU-D",
                "grud",
            ),
            (
                "CIS-GRU-D",
                "cis_grud",
            ),
        ]:

            raw = pred_raw[
                (
                    duration,
                    model_name,
                )
            ]

            z = pred_z[
                (
                    duration,
                    model_name,
                )
            ]

            horizon_frames.append(
                horizon_metrics(
                    nominal,
                    y_raw,
                    y_mask,
                    raw,
                    label_scalers,
                    model_name,
                    duration,
                )
            )

            for (
                j,
                h,
            ) in enumerate(
                HORIZONS
            ):

                prediction_block[
                    f"{slug}"
                    f"_ensemble_do_{h}h_raw"
                ] = raw[
                    :,
                    j,
                ]

                prediction_block[
                    f"{slug}"
                    f"_ensemble_do_{h}h_scaled"
                ] = z[
                    :,
                    j,
                ]

        prediction_frames.append(
            prediction_block
        )

    horizon_df = pd.concat(
        horizon_frames,
        ignore_index=True,
    )

    horizon_df.to_csv(
        HORIZON_METRICS_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    prediction_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    prediction_df.to_parquet(
        PREDICTIONS_OUT,
        index=False,
    )

    curve = (
        horizon_df
        .groupby(
            [
                "model",
                "duration_hours",
            ],
            as_index=False,
        )
        .agg(
            macro_nrmse_train_std=(
                "nrmse_train_std",
                "mean",
            ),

            macro_mae_raw=(
                "mae_raw",
                "mean",
            ),

            mean_horizon_r2=(
                "r2",
                "mean",
            ),

            total_valid_targets=(
                "n",
                "sum",
            ),
        )
        .sort_values(
            [
                "model",
                "duration_hours",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    d0_map = {
        row.model:
            float(
                row.macro_nrmse_train_std
            )

        for row
        in curve.loc[
            curve[
                "duration_hours"
            ]
            == 0
        ].itertuples(
            index=False
        )
    }

    curve[
        "relative_degradation_from_d0"
    ] = curve.apply(

        lambda row: (
            float(
                row[
                    "macro_nrmse_train_std"
                ]
            )
            - d0_map[
                str(
                    row[
                        "model"
                    ]
                )
            ]
        )
        / d0_map[
            str(
                row[
                    "model"
                ]
            )
        ],

        axis=1,
    )

    contrast_rows = []

    for duration in DURATIONS:

        grud = float(
            curve.loc[
                (
                    curve[
                        "duration_hours"
                    ]
                    == duration
                )
                & (
                    curve[
                        "model"
                    ]
                    == "GRU-D"
                ),
                "macro_nrmse_train_std",
            ].iloc[
                0
            ]
        )

        cis = float(
            curve.loc[
                (
                    curve[
                        "duration_hours"
                    ]
                    == duration
                )
                & (
                    curve[
                        "model"
                    ]
                    == "CIS-GRU-D"
                ),
                "macro_nrmse_train_std",
            ].iloc[
                0
            ]
        )

        contrast_rows.append(
            {
                "duration_hours":
                    duration,

                "cis_minus_grud_macro_nrmse":
                    cis
                    - grud,
            }
        )

    curve = curve.merge(
        pd.DataFrame(
            contrast_rows
        ),
        on="duration_hours",
        how="left",
    )

    # ======================================================================================
    # 7. Station-cluster bootstrap
    # ======================================================================================

    print(
        "[7/9] Running paired station-cluster "
        "bootstrap and failure boundaries..."
    )

    station_df = build_station_stats(
        guard_meta,
        y_raw,
        y_mask,
        pred_raw,
    )

    station_df.to_parquet(
        STATION_STATS_OUT,
        index=False,
    )

    (
        bootstrap_draws,
        bootstrap_summary,
    ) = (
        paired_station_cluster_bootstrap(
            station_df,
            label_scalers,
        )
    )

    bootstrap_draws.to_parquet(
        BOOTSTRAP_DRAWS_OUT,
        index=False,
    )

    bootstrap_summary.to_csv(
        BOOTSTRAP_SUMMARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    contrast_ci = (
        bootstrap_summary.loc[
            bootstrap_summary[
                "quantity"
            ]
            == "cis_minus_grud_macro_nrmse",
            [
                "duration_hours",
                "ci_lower",
                "ci_upper",
            ],
        ]
        .rename(
            columns={
                "ci_lower":
                    "contrast_ci_lower",

                "ci_upper":
                    "contrast_ci_upper",
            }
        )
    )

    curve = curve.merge(
        contrast_ci,
        on="duration_hours",
        how="left",
    )

    curve.to_csv(
        CURVE_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    boundary_rows = []

    for model_name in MODELS:

        for threshold in [
            0.05,
            0.10,
            0.20,
        ]:

            boundary_rows.append(
                {
                    "model":
                        model_name,

                    "relative_degradation_threshold":
                        threshold,

                    "tested_duration_boundary":
                        tested_duration_boundary(
                            curve,
                            model_name,
                            threshold,
                        ),

                    "decimal_interpolation_used":
                        False,
                }
            )

    boundary_df = pd.DataFrame(
        boundary_rows
    )

    boundary_df.to_csv(
        FAILURE_BOUNDARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    # ======================================================================================
    # 8. Hard validation / manifest
    # ======================================================================================

    print(
        "[8/9] Hard validation and manifest..."
    )

    duration_audit = pd.DataFrame(
        duration_audit_rows
    )

    checks = []

    def add_check(
        name: str,
        passed: bool,
        detail: Any = "",
    ):

        checks.append(
            {
                "check":
                    name,

                "pass":
                    bool(
                        passed
                    ),

                "detail":
                    str(
                        detail
                    ),
            }
        )

    add_check(
        "stage4c4_hard_validation_pass",
        bool(
            stage4c4.get(
                "hard_validation_pass"
            )
        ),
    )

    add_check(
        "guard_rows_exact_1104",
        len(
            guard_meta
        )
        == EXPECTED_GUARD_ROWS,
        len(
            guard_meta
        ),
    )

    add_check(
        "guard_sites_exact_12",
        guard_meta[
            "monitoring_location_id"
        ].nunique()
        == EXPECTED_SITES,
        guard_meta[
            "monitoring_location_id"
        ].nunique(),
    )

    add_check(
        "d0_M_exact",
        m_exact,
    )

    add_check(
        "d0_tensor_reproduction",
        max(
            tensor_errors.values()
        )
        <= TENSOR_TOL,
        tensor_errors,
    )

    add_check(
        "d0_prediction_reproduction",
        max(
            prediction_errors.values()
        )
        <= PRED_TOL,
        prediction_errors,
    )

    add_check(
        "all_nine_durations",
        sorted(
            curve[
                "duration_hours"
            ]
            .unique()
            .tolist()
        )
        == DURATIONS,
        sorted(
            curve[
                "duration_hours"
            ]
            .unique()
            .tolist()
        ),
    )

    add_check(
        "same_rows_all_durations",
        bool(
            (
                duration_audit[
                    "rows"
                ]
                == EXPECTED_GUARD_ROWS
            ).all()
        ),
    )

    add_check(
        "same_sites_all_durations",
        bool(
            (
                duration_audit[
                    "sites"
                ]
                == EXPECTED_SITES
            ).all()
        ),
    )

    add_check(
        "all_predictions_finite",
        all(
            np.isfinite(
                prediction
            ).all()

            for prediction
            in pred_z.values()
        ),
    )

    add_check(
        "model_fitting_false",
        True,
    )

    add_check(
        "checkpoint_selection_false",
        True,
    )

    add_check(
        "scaler_refit_false",
        True,
    )

    add_check(
        "performance_based_guard_filtering_false",
        True,
    )

    add_check(
        "decimal_boundary_interpolation_false",
        True,
    )

    add_check(
        "bootstrap_exact_5000",
        bootstrap_draws[
            "bootstrap_rep"
        ].nunique()
        == BOOTSTRAP_REPS,
        bootstrap_draws[
            "bootstrap_rep"
        ].nunique(),
    )

    hard_df = pd.DataFrame(
        checks
    )

    hard_pass = bool(
        hard_df[
            "pass"
        ].all()
    )

    hard_df.to_csv(
        HARD_QA_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    outputs = [
        GUARD_COHORT_OUT,
        HORIZON_METRICS_OUT,
        CURVE_OUT,
        STATION_STATS_OUT,
        BOOTSTRAP_DRAWS_OUT,
        BOOTSTRAP_SUMMARY_OUT,
        FAILURE_BOUNDARY_OUT,
        PREDICTIONS_OUT,
        HARD_QA_OUT,
    ]

    manifest = {

        "program":
            "EMS-V2 Stage4C-5",

        "version":
            "v1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            (
                "PASS_FROZEN"
                if hard_pass
                else "HARD_VALIDATION_FAILED"
            ),

        "hard_validation_pass":
            hard_pass,

        "scientific_role":
            (
                "USGS external-network "
                "controlled observation-process-"
                "shift replication"
            ),

        "model_fitting":
            False,

        "checkpoint_selection":
            False,

        "hyperparameter_search":
            False,

        "scaler_refit":
            False,

        "site_filtering_by_performance":
            False,

        "outage_contract": {

            "type":
                (
                    "synchronous total contiguous "
                    "monitoring blackout"
                ),

            "affected_channels":
                list(
                    builder.VARIABLES
                ),

            "anchor":
                "input_end",

            "interval":
                "(input_end-d, input_end]",

            "durations_hours":
                DURATIONS,

            "causal_state_reconstruction":
                True,

            "final_feature_hand_patch":
                False,

            "delta_recomputed_on_full_frozen_segment":
                True,

            "x_last0_recomputed_from_remaining_pre_sequence_updates":
                True,
        },

        "guard_cohort_contract": {

            "selection_uses_model_performance":
                False,

            "origin_index_minimum":
                GUARD_MIN_ORIGIN_INDEX,

            "rows":
                len(
                    guard_meta
                ),

            "sites":
                int(
                    guard_meta[
                        "monitoring_location_id"
                    ].nunique()
                ),

            "origins_per_site_window":
                EXPECTED_GUARD_ORIGINS_PER_SITE_WINDOW,

            "same_rows_all_durations":
                True,
        },

        "d0_reproduction_gate": {

            "tensor_max_abs":
                tensor_errors,

            "M_exact":
                m_exact,

            "prediction_max_abs_by_model_horizon":
                prediction_errors,

            "tensor_tolerance":
                TENSOR_TOL,

            "prediction_tolerance":
                PRED_TOL,
        },

        "bootstrap_contract": {

            "unit":
                "monitoring_location_id",

            "repetitions":
                BOOTSTRAP_REPS,

            "seed":
                BOOTSTRAP_SEED,

            "ci":
                "percentile 95%",

            "paired_across_models_and_durations":
                True,
        },

        "upstream_hashes": {

            "stage4c2b_builder":
                sha256_file(
                    BUILDER_SOURCE
                ),

            "stage4c4_nominal_source":
                sha256_file(
                    NOMINAL_SOURCE
                ),

            "decision_states":
                sha256_file(
                    DECISION_STATES
                ),

            "scaler_json":
                sha256_file(
                    SCALER_JSON
                ),

            "feature_json":
                sha256_file(
                    FEATURE_JSON
                ),

            "checkpoint_registry":
                sha256_file(
                    REGISTRY_JSON
                ),

            "stage4c4_manifest":
                sha256_file(
                    STAGE4C4_MANIFEST
                ),

            "stage4c4_prediction_audit":
                sha256_file(
                    STAGE4C4_PREDICTIONS
                ),

            "program25_semantics_extract":
                sha256_file(
                    PROGRAM25_EXTRACT
                ),
        },

        "outputs": {

            p.name: {

                "path":
                    str(
                        p
                    ),

                "sha256":
                    sha256_file(
                        p
                    ),
            }

            for p in outputs
        },
    }

    MANIFEST_OUT.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ======================================================================================
    # 9. Final report
    # ======================================================================================

    print(
        "[9/9] Final report"
    )

    print()

    print(
        "=" * 120
    )

    print(
        "Stage4C-5 RESULT"
    )

    print(
        "=" * 120
    )

    print(
        "hard_validation_pass =",
        hard_pass,
    )

    print(
        "guard cohort rows     =",
        len(
            guard_meta
        ),
    )

    print(
        "formal sites          =",
        guard_meta[
            "monitoring_location_id"
        ].nunique(),
    )

    print(
        "model fitting/refit   = False"
    )

    print(
        "site filtering        = False"
    )

    print()

    print(
        "OUTAGE MACRO CURVE"
    )

    show = curve[
        [
            "model",
            "duration_hours",
            "macro_nrmse_train_std",
            "relative_degradation_from_d0",
            "cis_minus_grud_macro_nrmse",
            "contrast_ci_lower",
            "contrast_ci_upper",
        ]
    ]

    print(
        show.to_string(
            index=False
        )
    )

    print()

    print(
        "FAILURE BOUNDARIES"
    )

    print(
        boundary_df.to_string(
            index=False
        )
    )

    print()

    print(
        "d=0 tensor reproduction max abs =",
        max(
            tensor_errors.values()
        ),
    )

    print(
        "d=0 prediction reproduction max abs =",
        max(
            prediction_errors.values()
        ),
    )

    print()

    print(
        "Metrics dir =",
        OUT_ROOT,
    )

    print(
        "Predictions =",
        PREDICTIONS_OUT,
    )

    print(
        "Manifest    =",
        MANIFEST_OUT,
    )

    print(
        "=" * 120
    )

    if not hard_pass:

        raise RuntimeError(
            "Stage4C-5 HARD VALIDATION FAILED. "
            "Do not interpret outage results."
        )


if __name__ == "__main__":

    main()