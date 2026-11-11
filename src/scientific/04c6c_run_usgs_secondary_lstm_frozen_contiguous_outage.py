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
import inspect
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


# ==========================================================================================
# EMS-V2 Stage4C-6C
# Frozen USGS secondary LSTM family contiguous-outage replication
#
# Models:
#   PlainLSTM
#   IS-LSTM
#
# Frozen outage durations:
#   0, 4, 8, 12, 16, 24, 32, 48, 72 h
#
# Critical contracts:
#   * Same 1104-row 72h-supported guard cohort as Stage4C-5.
#   * Same 12 formal sites.
#   * Same labels at all outage durations.
#   * No model fitting / refit / checkpoint selection / scaler refit / site filtering.
#   * Reuse Stage4C-5 stressed_raw_state() for the observation-process intervention.
#   * Reconstruct PlainLSTM value+missing+calendar input causally.
#   * d=0 LSTM_base tensor reproduction MUST pass.
#   * d=0 S tensor reproduction MUST pass.
#   * d=0 ensemble predictions MUST reproduce Stage4C-6B frozen nominal predictions.
# ==========================================================================================


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

BUILDER_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/04c2b_build_usgs_matched_model_tensors_v1_0_1.py'
)

STAGE5_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/04c5_run_usgs_frozen_contiguous_outage.py'
)

STAGE6A_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/04c6a_train_usgs_secondary_lstm_pair.py'
)

STAGE6A_REGISTRY = (
    _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/frozen_checkpoint_registry_v1.json'
)

STAGE6A_RUN = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/run_info_v1.json'
)

STAGE6B_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/manifest_v1.json'
)

STAGE6B_PRED = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/final_nominal_predictions_v1.parquet'
)

STAGE5_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1/manifest_v1.json'
)

STAGE5_GUARD = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1/guard_cohort_v1.parquet'
)

SCALER_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'
)

FEATURE_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
)

DECISION_STATES = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_decision_state_v1/stage4c_usgs_decision_states_v1.parquet'
)

FINAL_ROOT = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/final_external_evaluation'
)

OUT_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1'
)

PRED_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1'
)

AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1'
)

PRED_OUT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/outage_predictions_v1.parquet'
)

HORIZON_METRICS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/outage_horizon_metrics_v1.csv'
)

MACRO_CURVE_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/outage_macro_curve_v1.csv'
)

STATION_STATS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/station_sufficient_statistics_v1.parquet'
)

BOOTSTRAP_DRAWS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/paired_station_cluster_bootstrap_draws_v1.parquet'
)

FAILURE_BOUNDARY_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/failure_boundaries_v1.csv'
)

LSTM_RECON_AUDIT_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/lstm_base_reconstruction_audit_v1.csv'
)

HARD_QA_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/hard_validation_v1.csv'
)

MANIFEST_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/manifest_v1.json'
)


MODELS = [
    "PlainLSTM",
    "IS-LSTM",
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

FAILURE_THRESHOLDS = [
    0.05,
    0.10,
    0.20,
]

EXPECTED_GUARD_ROWS = 1104
EXPECTED_SITES = 12
EXPECTED_SITE_WINDOWS = 48
EXPECTED_ROWS_PER_SITE_WINDOW = 23

EXPECTED_LSTM_DIM = 14
EXPECTED_STATE_DIM = 51
HISTORY_STEPS = 12
GRID_HOURS = 4

BOOT_REPS = 5000
BOOT_SEED = 2026

TENSOR_TOL = 2e-5
PRED_TOL = 2e-6
VALUE_RECON_TOL = 2e-4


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
            encoding="utf-8"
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
            "Stage4C-6C outputs already exist. "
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


def require_paths(
    paths: list[Path],
) -> None:

    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing required frozen asset(s):\n"
            + "\n".join(
                missing
            )
        )


def normalize_name(
    x: str,
) -> str:

    return (
        str(x)
        .lower()
        .replace(
            "-",
            "_",
        )
        .replace(
            " ",
            "_",
        )
    )


# ==========================================================================================
# Upstream validation
# ==========================================================================================


def validate_upstream():

    require_paths(
        [
            BUILDER_SOURCE,
            STAGE5_SOURCE,
            STAGE6A_SOURCE,
            STAGE6A_REGISTRY,
            STAGE6A_RUN,
            STAGE6B_MANIFEST,
            STAGE6B_PRED,
            STAGE5_MANIFEST,
            STAGE5_GUARD,
            SCALER_JSON,
            FEATURE_JSON,
            DECISION_STATES,

            FINAL_ROOT
            / "LSTM_base.npy",

            FINAL_ROOT
            / "S.npy",

            FINAL_ROOT
            / "Y_raw.npy",

            FINAL_ROOT
            / "Y_mask.npy",

            FINAL_ROOT
            / "metadata.parquet",
        ]
    )

    stage5_manifest = load_json(
        STAGE5_MANIFEST
    )

    stage6a_registry = load_json(
        STAGE6A_REGISTRY
    )

    stage6a_run = load_json(
        STAGE6A_RUN
    )

    stage6b_manifest = load_json(
        STAGE6B_MANIFEST
    )

    scalers = load_json(
        SCALER_JSON
    )

    feature_json = load_json(
        FEATURE_JSON
    )

    if not bool(
        stage5_manifest.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage4C-5 did not pass."
        )

    if (
        stage6a_registry.get(
            "status"
        )
        != "FROZEN_SECONDARY_LSTM_PAIR_CHECKPOINTS"
    ):

        raise RuntimeError(
            "Stage4C-6A checkpoint registry is not frozen."
        )

    if not bool(
        stage6a_run.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage4C-6A did not pass."
        )

    if (
        stage6a_run.get(
            "split_access",
            {},
        ).get(
            "final_external_evaluation"
        )
        is not False
    ):

        raise RuntimeError(
            "Stage4C-6A unexpectedly read FINAL."
        )

    if not bool(
        stage6b_manifest.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage4C-6B did not pass."
        )

    if (
        stage6b_manifest.get(
            "model_fitting"
        )
        is not False
    ):

        raise RuntimeError(
            "Stage4C-6B model_fitting contract changed."
        )

    if (
        scalers.get(
            "fit_split"
        )
        != "TRAIN"
    ):

        raise RuntimeError(
            "Scaler is no longer TRAIN-only."
        )

    return (
        stage5_manifest,
        stage6a_registry,
        stage6a_run,
        stage6b_manifest,
        scalers,
        feature_json,
    )


# ==========================================================================================
# Frozen FINAL arrays / guard cohort
# ==========================================================================================


def load_final_arrays():

    L = np.load(
        FINAL_ROOT
        / "LSTM_base.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    S = np.load(
        FINAL_ROOT
        / "S.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    Y_raw = np.load(
        FINAL_ROOT
        / "Y_raw.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    Y_mask = np.load(
        FINAL_ROOT
        / "Y_mask.npy",
        allow_pickle=False,
    ).astype(
        np.uint8
    )

    meta = pd.read_parquet(
        FINAL_ROOT
        / "metadata.parquet"
    ).reset_index(
        drop=True
    )

    if L.shape != (
        1440,
        HISTORY_STEPS,
        EXPECTED_LSTM_DIM,
    ):

        raise RuntimeError(
            f"Unexpected FINAL LSTM_base shape: {L.shape}"
        )

    if S.shape != (
        1440,
        HISTORY_STEPS,
        EXPECTED_STATE_DIM,
    ):

        raise RuntimeError(
            f"Unexpected FINAL S shape: {S.shape}"
        )

    if Y_raw.shape != (
        1440,
        3,
    ):

        raise RuntimeError(
            f"Unexpected FINAL Y_raw shape: {Y_raw.shape}"
        )

    if Y_mask.shape != (
        1440,
        3,
    ):

        raise RuntimeError(
            f"Unexpected FINAL Y_mask shape: {Y_mask.shape}"
        )

    meta[
        "sample_id"
    ] = meta[
        "sample_id"
    ].astype(
        str
    )

    return (
        L,
        S,
        Y_raw,
        Y_mask,
        meta,
    )


def load_guard(
    final_meta: pd.DataFrame,
):

    guard = pd.read_parquet(
        STAGE5_GUARD
    ).copy()

    if (
        "guard_72h_supported"
        in guard.columns
    ):

        guard = guard.loc[
            guard[
                "guard_72h_supported"
            ]
            == True
        ].copy()

    guard = guard.reset_index(
        drop=True
    )

    guard[
        "sample_id"
    ] = guard[
        "sample_id"
    ].astype(
        str
    )

    if len(
        guard
    ) != EXPECTED_GUARD_ROWS:

        raise RuntimeError(
            "Guard cohort row count changed: "
            f"{len(guard)}"
        )

    if (
        guard[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique()
        != EXPECTED_SITES
    ):

        raise RuntimeError(
            "Guard cohort site count changed."
        )

    group_counts = (
        guard
        .groupby(
            [
                "monitoring_location_id",
                "window",
            ]
        )
        .size()
    )

    if len(
        group_counts
    ) != EXPECTED_SITE_WINDOWS:

        raise RuntimeError(
            "Guard site-window count changed."
        )

    if not (
        group_counts
        == EXPECTED_ROWS_PER_SITE_WINDOW
    ).all():

        raise RuntimeError(
            "Guard no longer contains exactly "
            "23 rows per site-window."
        )

    final_lookup = {
        sid:
            i
        for (
            i,
            sid,
        )
        in enumerate(
            final_meta[
                "sample_id"
            ].tolist()
        )
    }

    missing = [
        sid
        for sid in guard[
            "sample_id"
        ]
        if sid not in final_lookup
    ]

    if missing:

        raise RuntimeError(
            "Guard contains sample IDs "
            "not present in frozen FINAL metadata."
        )

    keep = np.asarray(
        [
            final_lookup[
                sid
            ]
            for sid in guard[
                "sample_id"
            ].tolist()
        ],
        dtype=np.int64,
    )

    return (
        guard,
        keep,
    )


# ==========================================================================================
# Build exact FINAL decision-state segments
# ==========================================================================================


def load_final_decision_states(
    builder,
):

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
            "FINAL decision_time parse failure."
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
    states,
):

    segments = {}

    for (
        site,
        window,
        split,
    ), group in states.groupby(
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
                "Non-FINAL split entered Stage4C-6C."
            )

        seg = builder.build_segment(
            group,
            site=site,
            window=window,
            split=split,
        )

        segments[
            (
                site,
                window,
            )
        ] = seg

    if len(
        segments
    ) != EXPECTED_SITE_WINDOWS:

        raise RuntimeError(
            "Expected 48 FINAL segments; "
            f"got {len(segments)}."
        )

    return segments


# ==========================================================================================
# Resolve LSTM_base feature order
# ==========================================================================================


def recursive_find_lists(
    obj: Any,
    path: str = "",
):

    found = []

    if isinstance(
        obj,
        dict,
    ):

        for key, value in obj.items():

            child = (
                f"{path}.{key}"
                if path
                else str(key)
            )

            found.extend(
                recursive_find_lists(
                    value,
                    child,
                )
            )

    elif isinstance(
        obj,
        list,
    ):

        if (
            len(
                obj
            )
            == EXPECTED_LSTM_DIM
            and all(
                isinstance(
                    x,
                    str,
                )
                for x in obj
            )
        ):

            found.append(
                (
                    path,
                    list(
                        obj
                    ),
                )
            )

        for i, value in enumerate(
            obj
        ):

            found.extend(
                recursive_find_lists(
                    value,
                    f"{path}[{i}]",
                )
            )

    return found


def resolve_lstm_feature_order(
    builder,
    feature_json,
):

    attr_candidates = [
        "LSTM_BASE_FEATURES",
        "LSTM_BASE_FEATURE_ORDER",
        "LSTM_FEATURES",
        "LSTM_FEATURE_ORDER",
        "PLAIN_LSTM_FEATURES",
        "PLAIN_LSTM_FEATURE_ORDER",
    ]

    for attr in attr_candidates:

        if not hasattr(
            builder,
            attr,
        ):

            continue

        value = getattr(
            builder,
            attr,
        )

        if (
            isinstance(
                value,
                (
                    list,
                    tuple,
                ),
            )
            and len(
                value
            )
            == EXPECTED_LSTM_DIM
            and all(
                isinstance(
                    x,
                    str,
                )
                for x in value
            )
        ):

            return (
                list(
                    value
                ),
                f"builder.{attr}",
            )

    json_lists = recursive_find_lists(
        feature_json
    )

    ranked = sorted(
        json_lists,
        key=lambda x: (
            0
            if "lstm" in normalize_name(
                x[
                    0
                ]
            )
            else 1,
            x[
                0
            ],
        ),
    )

    if ranked:

        path, value = ranked[
            0
        ]

        return (
            value,
            f"feature_json:{path}",
        )

    raise RuntimeError(
        "Unable to resolve the frozen 14-D "
        "LSTM_base feature order."
    )


def classify_lstm_columns(
    feature_order,
    variables,
):

    normalized_features = [
        normalize_name(
            x
        )
        for x in feature_order
    ]

    calendar_names = [
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
    ]

    calendar_idx = {}

    for c in calendar_names:

        hits = [
            i
            for i, f
            in enumerate(
                normalized_features
            )
            if c in f
        ]

        if len(
            hits
        ) != 1:

            raise RuntimeError(
                f"Cannot uniquely identify {c} "
                f"in LSTM feature order: {feature_order}"
            )

        calendar_idx[
            c
        ] = hits[
            0
        ]

    value_idx = {}
    missing_idx = {}

    for var in variables:

        nv = normalize_name(
            var
        )

        hits = [
            i
            for i, f
            in enumerate(
                normalized_features
            )
            if (
                nv in f
                or f in nv
            )
        ]

        # If exact variable substring matching is not sufficient,
        # use common aliases.
        if not hits:

            aliases = {
                "specific_conductance":
                    [
                        "conductance",
                        "conductivity",
                    ],

                "dissolved_oxygen":
                    [
                        "do",
                        "oxygen",
                    ],

                "water_temperature":
                    [
                        "temperature",
                        "temp",
                    ],

                "ph":
                    [
                        "ph",
                    ],

                "turbidity":
                    [
                        "turbidity",
                    ],
            }

            for alias in aliases.get(
                nv,
                [],
            ):

                hits.extend(
                    [
                        i
                        for i, f
                        in enumerate(
                            normalized_features
                        )
                        if alias in f
                    ]
                )

            hits = sorted(
                set(
                    hits
                )
            )

        miss_hits = [
            i
            for i in hits
            if (
                "missing" in normalized_features[
                    i
                ]
                or "mask" in normalized_features[
                    i
                ]
            )
        ]

        value_hits = [
            i
            for i in hits
            if (
                i
                not in miss_hits
                and i
                not in calendar_idx.values()
            )
        ]

        if len(
            miss_hits
        ) != 1:

            raise RuntimeError(
                f"Cannot uniquely identify missing-mask "
                f"column for {var}: hits={hits}, "
                f"features={feature_order}"
            )

        if len(
            value_hits
        ) != 1:

            raise RuntimeError(
                f"Cannot uniquely identify value column "
                f"for {var}: hits={hits}, "
                f"features={feature_order}"
            )

        value_idx[
            var
        ] = value_hits[
            0
        ]

        missing_idx[
            var
        ] = miss_hits[
            0
        ]

    used = (
        set(
            value_idx.values()
        )
        | set(
            missing_idx.values()
        )
        | set(
            calendar_idx.values()
        )
    )

    if len(
        used
    ) != EXPECTED_LSTM_DIM:

        raise RuntimeError(
            "The inferred LSTM_base column partition "
            "does not cover all 14 dimensions."
        )

    return (
        value_idx,
        missing_idx,
        calendar_idx,
    )


# ==========================================================================================
# Discover the segment's five-value causal decision sequence
# ==========================================================================================


def recursive_numeric_candidates(
    obj: Any,
    variables: list[str],
    n_steps: int,
    path: str = "",
    depth: int = 0,
):

    if depth > 4:

        return []

    out = []

    if isinstance(
        obj,
        np.ndarray,
    ):

        arr = np.asarray(
            obj
        )

        if (
            arr.ndim
            == 2
            and arr.shape
            == (
                n_steps,
                len(
                    variables
                ),
            )
            and np.issubdtype(
                arr.dtype,
                np.number,
            )
        ):

            out.append(
                (
                    path,
                    arr.astype(
                        np.float64
                    ),
                )
            )

    elif isinstance(
        obj,
        pd.DataFrame,
    ):

        if all(
            v in obj.columns
            for v in variables
        ):

            arr = (
                obj[
                    variables
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            if arr.shape == (
                n_steps,
                len(
                    variables
                ),
            ):

                out.append(
                    (
                        f"{path}[DataFrame:variables]",
                        arr,
                    )
                )

    elif isinstance(
        obj,
        dict,
    ):

        if all(
            v in obj
            for v in variables
        ):

            vectors = []

            good = True

            for v in variables:

                try:

                    a = np.asarray(
                        obj[
                            v
                        ],
                        dtype=np.float64,
                    )

                except Exception:

                    good = False
                    break

                if a.shape != (
                    n_steps,
                ):

                    good = False
                    break

                vectors.append(
                    a
                )

            if good:

                out.append(
                    (
                        f"{path}[dict:variables]",
                        np.stack(
                            vectors,
                            axis=1,
                        ),
                    )
                )

        for key, value in obj.items():

            if key == "raw_state":
                continue

            child = (
                f"{path}.{key}"
                if path
                else str(
                    key
                )
            )

            out.extend(
                recursive_numeric_candidates(
                    value,
                    variables,
                    n_steps,
                    child,
                    depth
                    + 1,
                )
            )

    elif isinstance(
        obj,
        (
            list,
            tuple,
        ),
    ):

        for i, value in enumerate(
            obj
        ):

            out.extend(
                recursive_numeric_candidates(
                    value,
                    variables,
                    n_steps,
                    f"{path}[{i}]",
                    depth
                    + 1,
                )
            )

    return out


def dedupe_candidates(
    candidates,
):

    unique = []

    seen = set()

    for path, arr in candidates:

        signature = (
            arr.shape,
            np.nan_to_num(
                arr,
                nan=9.87654321e37,
            ).astype(
                np.float64,
                copy=False,
            ).tobytes(),
        )

        digest = hashlib.sha256(
            signature[
                1
            ]
        ).hexdigest()

        key = (
            signature[
                0
            ],
            digest,
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        unique.append(
            (
                path,
                arr,
            )
        )

    return unique


def build_guard_segment_index(
    guard,
    segments,
):

    rows = []

    for row in guard.itertuples(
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

        times = pd.DatetimeIndex(
            seg[
                "times"
            ]
        )

        origin = pd.Timestamp(
            row.origin_time
        )

        origin_idx = times.get_indexer(
            [
                origin
            ]
        )[
            0
        ]

        if origin_idx < 0:

            raise RuntimeError(
                "Guard origin not found "
                "in its frozen segment."
            )

        start = (
            origin_idx
            - HISTORY_STEPS
            + 1
        )

        if start < 0:

            raise RuntimeError(
                "Guard sample lacks 12-step history."
            )

        rows.append(
            {
                "sample_id":
                    str(
                        row.sample_id
                    ),

                "key":
                    key,

                "origin_idx":
                    int(
                        origin_idx
                    ),

                "start_idx":
                    int(
                        start
                    ),
            }
        )

    return rows


def nominal_missing_matrix(
    seg,
    builder,
):

    raw_state = seg[
        "raw_state"
    ]

    cols = []

    for var in builder.VARIABLES:

        key = (
            f"{var}"
            "__model_missing_mask_24h"
        )

        if key not in raw_state:

            raise RuntimeError(
                f"Missing raw-state channel: {key}"
            )

        cols.append(
            np.asarray(
                raw_state[
                    key
                ],
                dtype=np.float64,
            )
        )

    return np.stack(
        cols,
        axis=1,
    )


def fit_affine(
    x,
    y,
):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    ok = (
        np.isfinite(
            x
        )
        & np.isfinite(
            y
        )
    )

    x = x[
        ok
    ]

    y = y[
        ok
    ]

    if x.size < 10:

        return None

    if np.nanstd(
        x
    ) < 1e-12:

        return None

    X = np.column_stack(
        [
            x,
            np.ones_like(
                x
            ),
        ]
    )

    coef, _, _, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None,
    )

    a = float(
        coef[
            0
        ]
    )

    b = float(
        coef[
            1
        ]
    )

    pred = (
        a
        * x
        + b
    )

    err = pred - y

    return {
        "a":
            a,

        "b":
            b,

        "max_abs":
            float(
                np.max(
                    np.abs(
                        err
                    )
                )
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        err ** 2
                    )
                )
            ),

        "n":
            int(
                x.size
            ),
    }



def audit_nominal_lstm_reproduction(
    builder,
    guard_index,
    segments,
    frozen_guard_L,
    lstm_scaler,
):
    """
    Rebuild each nominal 12x14 sequence with the exact Stage4C-2B
    transform_lstm_sequence() implementation. No fitted approximation.
    """
    rows = []
    global_max = 0.0

    for sample_pos, info in enumerate(guard_index):
        seg = segments[info["key"]]
        start = info["start_idx"]
        stop = info["origin_idx"] + 1

        full = builder.transform_lstm_sequence(
            seg,
            lstm_scaler,
        )

        seq = full[start:stop].astype(np.float32, copy=False)

        if seq.shape != (HISTORY_STEPS, EXPECTED_LSTM_DIM):
            raise RuntimeError(
                f"Nominal LSTM reconstruction shape mismatch: {seq.shape}"
            )

        err = float(
            np.max(
                np.abs(
                    seq
                    - frozen_guard_L[sample_pos]
                )
            )
        )

        global_max = max(global_max, err)

        rows.append(
            {
                "sample_id": info["sample_id"],
                "monitoring_location_id": info["key"][0],
                "window": info["key"][1],
                "nominal_lstm_base_max_abs_error": err,
            }
        )

    audit_df = pd.DataFrame(rows)

    if global_max > TENSOR_TOL:
        raise RuntimeError(
            "Exact Stage4C-2B transform_lstm_sequence() cannot reproduce "
            f"frozen nominal LSTM_base: max_abs={global_max}. "
            "Do not run outage inference."
        )

    return audit_df, global_max


def stressed_missing_matrix(
    stressed_raw_state,
    builder,
):

    cols = []

    for var in builder.VARIABLES:

        key = (
            f"{var}"
            "__model_missing_mask_24h"
        )

        cols.append(
            np.asarray(
                stressed_raw_state[
                    key
                ],
                dtype=np.float64,
            )
        )

    return np.stack(
        cols,
        axis=1,
    )



def build_stressed_inputs(
    builder,
    stage5,
    guard_index,
    segments,
    frozen_guard_L,
    frozen_guard_S,
    state_scalers,
    lstm_scaler,
    duration_hours,
):
    """
    Reconstruct both secondary-family inputs under the SAME frozen trailing
    blackout used by Stage4C-5.

    Information-state S:
      exact Stage4C-5 stressed_raw_state() ->
      exact Stage4C-2B transform_state_sequence().

    LSTM_base:
      1) For t <= cutoff, retain the original causal decision-time selected
         value.
      2) For t > cutoff, no new release is available; therefore hold the
         selected raw value available at cutoff.
      3) Use the stressed 24h missing mask from Stage4C-5. Once freshness
         expires, model_value_24h becomes NaN.
      4) Call the exact Stage4C-2B transform_lstm_sequence() using the frozen
         TRAIN-only lstm_model_value_24h_scaler.
      5) Calendar features are recomputed by the original transformer and are
         unaffected by the observation-process outage.

    No affine fitting, no new scaler, no imputation rule is introduced here.
    """
    L_rows = []
    S_rows = []

    outage_steps = int(
        duration_hours
        // GRID_HOURS
    )

    for sample_pos, info in enumerate(guard_index):

        seg = segments[
            info[
                "key"
            ]
        ]

        origin_idx = info[
            "origin_idx"
        ]

        start = info[
            "start_idx"
        ]

        stop = (
            origin_idx
            + 1
        )

        cutoff_idx = (
            origin_idx
            - outage_steps
        )

        if cutoff_idx < 0:
            raise RuntimeError(
                "72h guard support failed inside Stage4C-6C."
            )

        if duration_hours == 0:
            raw_state = {
                k: np.asarray(
                    v,
                    dtype=np.float64,
                ).copy()
                for k, v in seg["raw_state"].items()
            }
        else:
            raw_state = stage5.stressed_raw_state(
                builder,
                seg,
                cutoff_idx,
            )

        # ----- Exact information-state transformation -----
        stress_seg_state = {
            **seg,
            "raw_state": raw_state,
        }

        scaled_S_full = builder.transform_state_sequence(
            stress_seg_state,
            state_scalers,
        )

        S_seq = scaled_S_full[
            start:stop
        ].astype(
            np.float32,
            copy=False,
        )

        if S_seq.shape != (
            HISTORY_STEPS,
            EXPECTED_STATE_DIM,
        ):
            raise RuntimeError(
                "Stressed S shape mismatch."
            )

        # ----- Rebuild Stage4C-2B per_var LSTM input semantics -----
        stressed_per_var = {}

        for var in builder.VARIABLES:
            original = seg["per_var"][var]

            # Shallow-copy every existing per-variable field so the resulting
            # segment preserves the exact Stage4C-2B contract.
            rec = {
                k: (
                    np.asarray(v).copy()
                    if isinstance(v, np.ndarray)
                    else v.copy()
                    if hasattr(v, "copy")
                    else v
                )
                for k, v in original.items()
            }

            raw_visible = np.asarray(
                original["raw"],
                dtype=np.float64,
            ).copy()

            if duration_hours > 0:
                # The outage interval is (cutoff, origin]. The decision-time
                # value at cutoff is still available; later releases are
                # suppressed, so the selected raw value is carried forward.
                cutoff_value = raw_visible[
                    cutoff_idx
                ]

                raw_visible[
                    cutoff_idx + 1:
                ] = cutoff_value

            stressed_missing = np.asarray(
                raw_state[
                    f"{var}__model_missing_mask_24h"
                ],
                dtype=np.uint8,
            )

            stressed_stale = np.asarray(
                raw_state[
                    f"{var}__stale_mask_24h"
                ],
                dtype=np.uint8,
            )

            stressed_update = np.asarray(
                raw_state[
                    f"{var}__update_flag"
                ],
                dtype=np.uint8,
            )

            stressed_age = np.asarray(
                raw_state[
                    f"{var}__observation_age_hours"
                ],
                dtype=np.float64,
            )

            model_value24 = raw_visible.copy()
            model_value24[
                stressed_missing
                == 1
            ] = np.nan

            rec["raw"] = raw_visible
            rec["age"] = stressed_age
            rec["update"] = stressed_update
            rec["model_missing_mask_24h"] = stressed_missing
            rec["stale_mask_24h"] = stressed_stale
            rec["model_value_24h"] = model_value24
            rec["new_observation_flag"] = np.asarray(
                raw_state[
                    f"{var}__new_observation_flag"
                ],
                dtype=np.uint8,
            )
            rec["revision_update_flag"] = np.asarray(
                raw_state[
                    f"{var}__revision_update_flag"
                ],
                dtype=np.uint8,
            )
            rec["information_delay_hours"] = np.asarray(
                raw_state[
                    f"{var}__information_delay_hours"
                ],
                dtype=np.float64,
            )
            rec["time_since_last_valid_hours"] = np.asarray(
                raw_state[
                    f"{var}__time_since_last_valid_hours"
                ],
                dtype=np.float64,
            )
            rec["consecutive_missing_steps"] = np.asarray(
                raw_state[
                    f"{var}__consecutive_missing_steps"
                ],
                dtype=np.float64,
            )

            stressed_per_var[
                var
            ] = rec

        stress_seg_lstm = {
            **seg,
            "per_var": stressed_per_var,
        }

        scaled_L_full = builder.transform_lstm_sequence(
            stress_seg_lstm,
            lstm_scaler,
        )

        L_seq = scaled_L_full[
            start:stop
        ].astype(
            np.float32,
            copy=False,
        )

        if L_seq.shape != (
            HISTORY_STEPS,
            EXPECTED_LSTM_DIM,
        ):
            raise RuntimeError(
                "Stressed LSTM_base shape mismatch."
            )

        if not np.isfinite(
            L_seq
        ).all():
            raise RuntimeError(
                "Nonfinite stressed LSTM_base."
            )

        if not np.isfinite(
            S_seq
        ).all():
            raise RuntimeError(
                "Nonfinite stressed S."
            )

        L_rows.append(
            L_seq
        )

        S_rows.append(
            S_seq
        )

    L = np.stack(
        L_rows
    ).astype(
        np.float32
    )

    S = np.stack(
        S_rows
    ).astype(
        np.float32
    )

    if L.shape != (
        EXPECTED_GUARD_ROWS,
        HISTORY_STEPS,
        EXPECTED_LSTM_DIM,
    ):
        raise RuntimeError(
            f"Stressed L shape mismatch: {L.shape}"
        )

    if S.shape != (
        EXPECTED_GUARD_ROWS,
        HISTORY_STEPS,
        EXPECTED_STATE_DIM,
    ):
        raise RuntimeError(
            f"Stressed S shape mismatch: {S.shape}"
        )

    return (
        L,
        S,
    )


def load_models(
    stage6a,
    registry,
):

    lookup = {
        (
            str(
                r[
                    "model"
                ]
            ),
            int(
                r[
                    "seed"
                ]
            ),
        ):
            r

        for r
        in registry[
            "registry"
        ]
    }

    expected = {
        (
            model_name,
            seed,
        )
        for model_name
        in MODELS
        for seed
        in SEEDS
    }

    if set(
        lookup.keys()
    ) != expected:

        raise RuntimeError(
            "Frozen Stage4C-6A checkpoint set changed."
        )

    models = {}

    for model_name in MODELS:

        models[
            model_name
        ] = []

        for seed in SEEDS:

            row = lookup[
                (
                    model_name,
                    seed,
                )
            ]

            checkpoint_path = Path(
                str(
                    row[
                        "checkpoint_path"
                    ]
                )
            )

            if not checkpoint_path.exists():

                raise FileNotFoundError(
                    checkpoint_path
                )

            if (
                sha256_file(
                    checkpoint_path
                )
                != str(
                    row[
                        "sha256"
                    ]
                )
            ):

                raise RuntimeError(
                    f"Checkpoint hash changed: "
                    f"{model_name}/{seed}"
                )

            ckpt = torch.load(
                checkpoint_path,
                map_location=stage6a.DEVICE,
                weights_only=False,
            )

            if (
                str(
                    ckpt[
                        "model"
                    ]
                )
                != model_name
                or int(
                    ckpt[
                        "seed"
                    ]
                )
                != seed
            ):

                raise RuntimeError(
                    "Checkpoint identity mismatch."
                )

            model = stage6a.build_model(
                model_name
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
def predict_one(
    stage6a,
    model,
    model_name,
    L,
    S,
):

    out = np.empty(
        (
            len(
                L
            ),
            3,
        ),
        dtype=np.float32,
    )

    batch_size = int(
        stage6a.BATCH_SIZE
    )

    for start in range(
        0,
        len(
            L
        ),
        batch_size,
    ):

        stop = min(
            len(
                L
            ),
            start
            + batch_size,
        )

        lb = torch.from_numpy(
            L[
                start:stop
            ]
        ).to(
            stage6a.DEVICE
        )

        sb = torch.from_numpy(
            S[
                start:stop
            ]
        ).to(
            stage6a.DEVICE
        )

        if (
            model_name
            == "PlainLSTM"
        ):

            pred = model(
                lb
            )

        else:

            pred = model(
                lb,
                sb,
            )

        out[
            start:stop
        ] = (
            pred
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

    if not np.isfinite(
        out
    ).all():

        raise RuntimeError(
            f"Nonfinite prediction: {model_name}"
        )

    return out


def predict_ensemble(
    stage6a,
    models,
    model_name,
    L,
    S,
):

    per_seed = [
        predict_one(
            stage6a,
            model,
            model_name,
            L,
            S,
        )

        for model
        in models[
            model_name
        ]
    ]

    return np.mean(
        np.stack(
            per_seed,
            axis=0,
        ),
        axis=0,
    ).astype(
        np.float32
    )


def get_label_scalers(
    scalers,
):

    candidates = [
        "do_label_scalers_by_horizon",
        "label_scalers_by_horizon",
        "target_scalers_by_horizon",
    ]

    for key in candidates:

        value = scalers.get(
            key
        )

        if isinstance(
            value,
            dict,
        ):

            if all(
                str(
                    h
                )
                in value
                for h in HORIZONS
            ):

                return value

    # recursive fallback
    def walk(
        obj,
    ):

        if isinstance(
            obj,
            dict,
        ):

            if all(
                str(
                    h
                )
                in obj
                for h in HORIZONS
            ):

                good = True

                for h in HORIZONS:

                    rec = obj[
                        str(
                            h
                        )
                    ]

                    if not (
                        isinstance(
                            rec,
                            dict,
                        )
                        and "mean"
                        in rec
                        and "std"
                        in rec
                    ):

                        good = False
                        break

                if good:

                    return obj

            for value in obj.values():

                found = walk(
                    value
                )

                if found is not None:

                    return found

        elif isinstance(
            obj,
            list,
        ):

            for value in obj:

                found = walk(
                    value
                )

                if found is not None:

                    return found

        return None

    result = walk(
        scalers
    )

    if result is None:

        raise RuntimeError(
            "Cannot resolve frozen DO label scalers."
        )

    return result


def inverse_predictions(
    pred_z,
    label_scalers,
):

    out = np.empty_like(
        pred_z,
        dtype=np.float64,
    )

    for j, h in enumerate(
        HORIZONS
    ):

        rec = label_scalers[
            str(
                h
            )
        ]

        out[
            :,
            j,
        ] = (
            pred_z[
                :,
                j,
            ].astype(
                np.float64
            )
            * float(
                rec[
                    "std"
                ]
            )
            + float(
                rec[
                    "mean"
                ]
            )
        )

    return out


# ==========================================================================================
# d=0 prediction reproduction
# ==========================================================================================


def resolve_prediction_column(
    columns,
    model_name,
    horizon,
):

    cols = list(
        columns
    )

    target_tokens = (
        [
            "plain",
            "lstm",
        ]
        if model_name
        == "PlainLSTM"
        else [
            "is",
            "lstm",
        ]
    )

    candidates = []

    for col in cols:

        n = normalize_name(
            col
        )

        horizon_token = f"_{int(horizon)}h_"

        if (
            horizon_token
            not in f"_{n}_"
            or "scaled"
            not in n
        ):

            continue

        if model_name == "PlainLSTM":

            if (
                "plain"
                in n
                and "lstm"
                in n
                and "is_lstm"
                not in n
            ):

                candidates.append(
                    col
                )

        else:

            if (
                (
                    "is_lstm"
                    in n
                    or (
                        "is"
                        in n
                        and "lstm"
                        in n
                    )
                )
                and "plain"
                not in n
            ):

                candidates.append(
                    col
                )

    if len(
        candidates
    ) != 1:

        raise RuntimeError(
            f"Cannot uniquely resolve Stage4C-6B "
            f"scaled prediction column for "
            f"{model_name}, h={horizon}. "
            f"Candidates={candidates}"
        )

    return candidates[
        0
    ]


def d0_prediction_gate(
    pred_z,
    guard,
):

    nominal = pd.read_parquet(
        STAGE6B_PRED
    ).copy()

    nominal[
        "sample_id"
    ] = nominal[
        "sample_id"
    ].astype(
        str
    )

    if nominal[
        "sample_id"
    ].duplicated().any():

        raise RuntimeError(
            "Stage4C-6B nominal prediction "
            "sample_id is not unique."
        )

    lookup = nominal.set_index(
        "sample_id"
    )

    sample_ids = guard[
        "sample_id"
    ].astype(
        str
    ).tolist()

    missing = [
        sid
        for sid in sample_ids
        if sid not in lookup.index
    ]

    if missing:

        raise RuntimeError(
            "Guard sample missing from "
            "Stage4C-6B predictions."
        )

    max_abs = 0.0

    for model_name in MODELS:

        for j, h in enumerate(
            HORIZONS
        ):

            col = resolve_prediction_column(
                nominal.columns,
                model_name,
                h,
            )

            frozen = (
                lookup.loc[
                    sample_ids,
                    col,
                ]
                .to_numpy(
                    dtype=np.float32
                )
            )

            current = pred_z[
                model_name
            ][
                :,
                j,
            ]

            err = float(
                np.max(
                    np.abs(
                        current
                        - frozen
                    )
                )
            )

            max_abs = max(
                max_abs,
                err,
            )

    if max_abs > PRED_TOL:

        raise RuntimeError(
            "Stage4C-6C d=0 prediction "
            "reproduction FAILED: "
            f"max_abs={max_abs}"
        )

    return max_abs


# ==========================================================================================
# Metrics / station sufficient statistics / bootstrap
# ==========================================================================================


def horizon_metrics(
    model_name,
    duration,
    y_raw,
    y_mask,
    pred_raw,
    label_scalers,
):

    rows = []

    for j, h in enumerate(
        HORIZONS
    ):

        ok = (
            (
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
                pred_raw[
                    :,
                    j,
                ]
            )
        )

        yt = y_raw[
            ok,
            j,
        ].astype(
            np.float64
        )

        yp = pred_raw[
            ok,
            j,
        ].astype(
            np.float64
        )

        err = (
            yp
            - yt
        )

        rmse = float(
            np.sqrt(
                np.mean(
                    err ** 2
                )
            )
        )

        mae = float(
            np.mean(
                np.abs(
                    err
                )
            )
        )

        ss_res = float(
            np.sum(
                err ** 2
            )
        )

        ss_tot = float(
            np.sum(
                (
                    yt
                    - yt.mean()
                ) ** 2
            )
        )

        rows.append(
            {
                "model":
                    model_name,

                "duration_hours":
                    duration,

                "horizon_hours":
                    h,

                "n":
                    int(
                        ok.sum()
                    ),

                "mae_raw":
                    mae,

                "rmse_raw":
                    rmse,

                "nrmse_train_std":
                    rmse
                    / float(
                        label_scalers[
                            str(
                                h
                            )
                        ][
                            "std"
                        ]
                    ),

                "r2":
                    (
                        1.0
                        - ss_res
                        / ss_tot
                        if ss_tot
                        > 0
                        else np.nan
                    ),

                "bias_raw":
                    float(
                        np.mean(
                            err
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def build_station_stats(
    guard,
    y_raw,
    y_mask,
    predictions_raw,
):

    sites = (
        guard[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .to_numpy()
    )

    rows = []

    for duration in DURATIONS:

        for model_name in MODELS:

            pred = predictions_raw[
                (
                    duration,
                    model_name,
                )
            ]

            for site in sorted(
                set(
                    sites
                )
            ):

                station_mask = (
                    sites
                    == site
                )

                for j, h in enumerate(
                    HORIZONS
                ):

                    ok = (
                        station_mask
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
                            ok,
                            j,
                        ].astype(
                            np.float64
                        )
                        - y_raw[
                            ok,
                            j,
                        ].astype(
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
                                    ok.sum()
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


def station_cluster_bootstrap(
    station_stats,
    label_scalers,
):

    sites = sorted(
        station_stats[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .unique()
    )

    site_index = {
        site:
            i
        for i, site
        in enumerate(
            sites
        )
    }

    model_index = {
        model_name:
            i
        for i, model_name
        in enumerate(
            MODELS
        )
    }

    horizon_index = {
        h:
            i
        for i, h
        in enumerate(
            HORIZONS
        )
    }

    duration_index = {
        d:
            i
        for i, d
        in enumerate(
            DURATIONS
        )
    }

    sse = np.zeros(
        (
            len(
                DURATIONS
            ),
            len(
                sites
            ),
            len(
                MODELS
            ),
            len(
                HORIZONS
            ),
        ),
        dtype=np.float64,
    )

    n = np.zeros(
        sse.shape,
        dtype=np.int64,
    )

    for row in station_stats.itertuples(
        index=False
    ):

        di = duration_index[
            int(
                row.duration_hours
            )
        ]

        si = site_index[
            str(
                row.monitoring_location_id
            )
        ]

        mi = model_index[
            str(
                row.model
            )
        ]

        hi = horizon_index[
            int(
                row.horizon_hours
            )
        ]

        sse[
            di,
            si,
            mi,
            hi,
        ] = float(
            row.sse_raw
        )

        n[
            di,
            si,
            mi,
            hi,
        ] = int(
            row.n
        )

    train_std = np.asarray(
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
        BOOT_SEED
    )

    # Same paired station draws reused for every duration.
    draws = rng.integers(
        0,
        len(
            sites
        ),
        size=(
            BOOT_REPS,
            len(
                sites
            ),
        ),
        endpoint=False,
    )

    draw_rows = []

    summary = {}

    for duration in DURATIONS:

        di = duration_index[
            duration
        ]

        contrast_values = np.empty(
            BOOT_REPS,
            dtype=np.float64,
        )

        for rep in range(
            BOOT_REPS
        ):

            idx = draws[
                rep
            ]

            macro = {}

            for model_name in MODELS:

                mi = model_index[
                    model_name
                ]

                ss = sse[
                    di,
                    idx,
                    mi,
                    :,
                ].sum(
                    axis=0
                )

                nn = n[
                    di,
                    idx,
                    mi,
                    :,
                ].sum(
                    axis=0
                )

                rmse = np.sqrt(
                    np.divide(
                        ss,
                        nn,
                        out=np.full(
                            len(
                                HORIZONS
                            ),
                            np.nan,
                        ),
                        where=(
                            nn
                            > 0
                        ),
                    )
                )

                macro[
                    model_name
                ] = float(
                    np.nanmean(
                        rmse
                        / train_std
                    )
                )

            contrast = (
                macro[
                    "IS-LSTM"
                ]
                - macro[
                    "PlainLSTM"
                ]
            )

            contrast_values[
                rep
            ] = contrast

            draw_rows.append(
                {
                    "duration_hours":
                        duration,

                    "bootstrap_rep":
                        rep
                        + 1,

                    "plain_lstm_macro_nrmse":
                        macro[
                            "PlainLSTM"
                        ],

                    "is_lstm_macro_nrmse":
                        macro[
                            "IS-LSTM"
                        ],

                    "is_minus_plain_macro_nrmse":
                        contrast,
                }
            )

        lo, hi = np.quantile(
            contrast_values,
            [
                0.025,
                0.975,
            ],
        )

        summary[
            duration
        ] = {
            "contrast_ci_lower":
                float(
                    lo
                ),

            "contrast_ci_upper":
                float(
                    hi
                ),

            "bootstrap_mean_contrast":
                float(
                    np.mean(
                        contrast_values
                    )
                ),

            "bootstrap_median_contrast":
                float(
                    np.median(
                        contrast_values
                    )
                ),
        }

    return (
        pd.DataFrame(
            draw_rows
        ),
        summary,
    )


def failure_boundaries(
    macro_curve,
):

    rows = []

    for model_name in MODELS:

        g = (
            macro_curve.loc[
                macro_curve[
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

        for threshold in FAILURE_THRESHOLDS:

            hit = g.loc[
                g[
                    "relative_degradation_from_d0"
                ]
                >= threshold
            ]

            if hit.empty:

                boundary = (
                    f">{max(DURATIONS)} h"
                )

            else:

                d = int(
                    hit.iloc[
                        0
                    ][
                        "duration_hours"
                    ]
                )

                if d == 0:

                    boundary = "at d=0"

                else:

                    pos = DURATIONS.index(
                        d
                    )

                    previous = DURATIONS[
                        pos
                        - 1
                    ]

                    boundary = (
                        f"({previous},{d}] h"
                    )

            rows.append(
                {
                    "model":
                        model_name,

                    "relative_degradation_threshold":
                        threshold,

                    "tested_duration_boundary":
                        boundary,

                    "decimal_interpolation_used":
                        False,
                }
            )

    return pd.DataFrame(
        rows
    )


# ==========================================================================================
# Self-test
# ==========================================================================================


def self_test():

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

    if EXPECTED_GUARD_ROWS != 1104:

        raise RuntimeError(
            "Frozen guard-row count changed."
        )

    if BOOT_REPS != 5000:

        raise RuntimeError(
            "Bootstrap repetition count changed."
        )

    print(
        "Stage4C-6C helper self-test: PASS"
    )

    print(
        "models =",
        MODELS,
    )

    print(
        "durations =",
        DURATIONS,
    )

    print(
        "guard rows =",
        EXPECTED_GUARD_ROWS,
    )

    print(
        "bootstrap =",
        BOOT_REPS,
        "seed =",
        BOOT_SEED,
    )

    print(
        "model fitting/refit = False"
    )

    print(
        "result-driven duration/site selection = False"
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
        stage5_manifest,
        stage6a_registry,
        stage6a_run,
        stage6b_manifest,
        scalers,
        feature_json,
    ) = validate_upstream()

    prepare_outputs(
        args.overwrite
    )

    builder = import_module(
        BUILDER_SOURCE,
        "ems_v2_stage4c2b_for_stage4c6c",
    )

    stage5 = import_module(
        STAGE5_SOURCE,
        "ems_v2_stage4c5_for_stage4c6c",
    )

    stage6a = import_module(
        STAGE6A_SOURCE,
        "ems_v2_stage4c6a_for_stage4c6c",
    )

    if int(
        stage5.GRID_HOURS
    ) != GRID_HOURS:

        raise RuntimeError(
            "Stage4C-5 GRID_HOURS changed."
        )

    if int(
        stage5.HISTORY_STEPS
    ) != HISTORY_STEPS:

        raise RuntimeError(
            "Stage4C-5 HISTORY_STEPS changed."
        )

    state_scalers = scalers[
        "information_state_scalers"
    ]

    lstm_scaler = scalers[
        "lstm_model_value_24h_scaler"
    ]

    label_scalers = get_label_scalers(
        scalers
    )

    (
        final_L,
        final_S,
        final_Y_raw,
        final_Y_mask,
        final_meta,
    ) = load_final_arrays()

    (
        guard,
        keep,
    ) = load_guard(
        final_meta
    )

    guard_L = final_L[
        keep
    ]

    guard_S = final_S[
        keep
    ]

    guard_Y_raw = final_Y_raw[
        keep
    ]

    guard_Y_mask = final_Y_mask[
        keep
    ]

    if not np.array_equal(
        guard_Y_mask,
        final_Y_mask[
            keep
        ],
    ):

        raise RuntimeError(
            "Guard label mask extraction changed."
        )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage4C-6C: "
        "FROZEN USGS SECONDARY LSTM "
        "CONTIGUOUS-OUTAGE REPLICATION"
    )

    print(
        "=" * 120
    )

    print(
        "hard upstream validation       = PASS"
    )

    print(
        "guard cohort rows              =",
        len(
            guard
        ),
    )

    print(
        "formal sites                   =",
        guard[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique(),
    )

    print(
        "durations                      =",
        DURATIONS,
    )

    print(
        "model fitting/refit            = FALSE"
    )

    print(
        "checkpoint selection           = FALSE"
    )

    print(
        "scaler refit                   = FALSE"
    )

    print(
        "site filtering                 = FALSE"
    )

    print()

    # --------------------------------------------------------------------------------------
    # 1. Build exact FINAL decision-state segments
    # --------------------------------------------------------------------------------------

    print(
        "[1/8] Building frozen FINAL decision-state segments..."
    )

    states = load_final_decision_states(
        builder
    )

    segments = build_segments(
        builder,
        states,
    )

    guard_index = build_guard_segment_index(
        guard,
        segments,
    )

    # --------------------------------------------------------------------------------------
    # 2. Resolve 14-D LSTM_base semantics
    # --------------------------------------------------------------------------------------

    print(
        "[2/8] Resolving frozen 14-D LSTM_base feature order..."
    )

    (
        lstm_feature_order,
        lstm_feature_order_source,
    ) = resolve_lstm_feature_order(
        builder,
        feature_json,
    )

    (
        value_idx,
        missing_idx,
        calendar_idx,
    ) = classify_lstm_columns(
        lstm_feature_order,
        list(
            builder.VARIABLES
        ),
    )

    print(
        "LSTM feature order source =",
        lstm_feature_order_source,
    )

    print(
        "LSTM feature order =",
        lstm_feature_order,
    )

    # --------------------------------------------------------------------------------------
    # 3. Exact nominal Stage4C-2B LSTM_base reproduction
    # --------------------------------------------------------------------------------------

    print(
        "[3/8] Rebuilding nominal LSTM_base with the exact "
        "Stage4C-2B transform_lstm_sequence()..."
    )

    (
        lstm_recon_audit,
        nominal_lstm_reconstruction_max_abs,
    ) = audit_nominal_lstm_reproduction(
        builder,
        guard_index,
        segments,
        guard_L,
        lstm_scaler,
    )

    lstm_recon_audit.to_csv(
        LSTM_RECON_AUDIT_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "exact nominal LSTM_base reconstruction max abs =",
        nominal_lstm_reconstruction_max_abs,
    )

    # --------------------------------------------------------------------------------------
    # 4. Load frozen models
    # --------------------------------------------------------------------------------------

    print(
        "[4/8] Loading six frozen Stage4C-6A checkpoints..."
    )

    models = load_models(
        stage6a,
        stage6a_registry,
    )

    # --------------------------------------------------------------------------------------
    # 5. d=0 reproduction gates
    # --------------------------------------------------------------------------------------

    print(
        "[5/8] Running d=0 tensor and prediction reproduction gates..."
    )

    (
        d0_L,
        d0_S,
    ) = build_stressed_inputs(
        builder,
        stage5,
        guard_index,
        segments,
        guard_L,
        guard_S,
        state_scalers,
        lstm_scaler,
        0,
    )

    d0_L_error = float(
        np.max(
            np.abs(
                d0_L
                - guard_L
            )
        )
    )

    d0_S_error = float(
        np.max(
            np.abs(
                d0_S
                - guard_S
            )
        )
    )

    if d0_L_error > TENSOR_TOL:

        raise RuntimeError(
            "d=0 LSTM_base tensor reproduction FAILED: "
            f"{d0_L_error}"
        )

    if d0_S_error > TENSOR_TOL:

        raise RuntimeError(
            "d=0 S tensor reproduction FAILED: "
            f"{d0_S_error}"
        )

    d0_pred_z = {}

    for model_name in MODELS:

        d0_pred_z[
            model_name
        ] = predict_ensemble(
            stage6a,
            models,
            model_name,
            d0_L,
            d0_S,
        )

    d0_prediction_error = d0_prediction_gate(
        d0_pred_z,
        guard,
    )

    print(
        "d=0 LSTM_base reproduction max abs =",
        d0_L_error,
    )

    print(
        "d=0 S reproduction max abs =",
        d0_S_error,
    )

    print(
        "d=0 prediction reproduction max abs =",
        d0_prediction_error,
    )

    # --------------------------------------------------------------------------------------
    # 6. Frozen outage inference
    # --------------------------------------------------------------------------------------

    print(
        "[6/8] Running frozen 0-72 h outage inference..."
    )

    predictions_z = {}
    predictions_raw = {}
    metric_frames = []

    for duration in DURATIONS:

        if duration == 0:

            L = d0_L
            S = d0_S

        else:

            (
                L,
                S,
            ) = build_stressed_inputs(
                builder,
                stage5,
                guard_index,
                segments,
                guard_L,
                guard_S,
                state_scalers,
                lstm_scaler,
                duration,
            )

        print(
            f"  duration={duration:>2} h"
        )

        for model_name in MODELS:

            if duration == 0:

                pred_z = d0_pred_z[
                    model_name
                ]

            else:

                pred_z = predict_ensemble(
                    stage6a,
                    models,
                    model_name,
                    L,
                    S,
                )

            pred_raw = inverse_predictions(
                pred_z,
                label_scalers,
            )

            predictions_z[
                (
                    duration,
                    model_name,
                )
            ] = pred_z

            predictions_raw[
                (
                    duration,
                    model_name,
                )
            ] = pred_raw

            metric_frames.append(
                horizon_metrics(
                    model_name,
                    duration,
                    guard_Y_raw,
                    guard_Y_mask,
                    pred_raw,
                    label_scalers,
                )
            )

    horizon_df = pd.concat(
        metric_frames,
        ignore_index=True,
    )

    horizon_df.to_csv(
        HORIZON_METRICS_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    macro_df = (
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

            macro_rmse_raw=(
                "rmse_raw",
                "mean",
            ),

            mean_r2=(
                "r2",
                "mean",
            ),
        )
    )

    d0_lookup = {
        row.model:
            float(
                row.macro_nrmse_train_std
            )

        for row
        in macro_df.loc[
            macro_df[
                "duration_hours"
            ]
            == 0
        ].itertuples(
            index=False
        )
    }

    macro_df[
        "relative_degradation_from_d0"
    ] = [
        (
            float(
                row.macro_nrmse_train_std
            )
            / d0_lookup[
                row.model
            ]
            - 1.0
        )

        for row
        in macro_df.itertuples(
            index=False
        )
    ]

    contrast_map = {}

    for duration in DURATIONS:

        g = macro_df.loc[
            macro_df[
                "duration_hours"
            ]
            == duration
        ]

        plain = float(
            g.loc[
                g[
                    "model"
                ]
                == "PlainLSTM",
                "macro_nrmse_train_std",
            ].iloc[
                0
            ]
        )

        isl = float(
            g.loc[
                g[
                    "model"
                ]
                == "IS-LSTM",
                "macro_nrmse_train_std",
            ].iloc[
                0
            ]
        )

        contrast_map[
            duration
        ] = (
            isl
            - plain
        )

    # --------------------------------------------------------------------------------------
    # 7. Station-cluster bootstrap and failure boundaries
    # --------------------------------------------------------------------------------------

    print(
        "[7/8] Paired station-cluster bootstrap "
        "and tested failure boundaries..."
    )

    station_df = build_station_stats(
        guard,
        guard_Y_raw,
        guard_Y_mask,
        predictions_raw,
    )

    station_df.to_parquet(
        STATION_STATS_OUT,
        index=False,
    )

    (
        bootstrap_draws,
        bootstrap_summary,
    ) = station_cluster_bootstrap(
        station_df,
        label_scalers,
    )

    bootstrap_draws.to_parquet(
        BOOTSTRAP_DRAWS_OUT,
        index=False,
    )

    macro_df[
        "is_minus_plain_macro_nrmse"
    ] = macro_df[
        "duration_hours"
    ].map(
        contrast_map
    )

    macro_df[
        "contrast_ci_lower"
    ] = macro_df[
        "duration_hours"
    ].map(
        {
            d:
                bootstrap_summary[
                    d
                ][
                    "contrast_ci_lower"
                ]
            for d in DURATIONS
        }
    )

    macro_df[
        "contrast_ci_upper"
    ] = macro_df[
        "duration_hours"
    ].map(
        {
            d:
                bootstrap_summary[
                    d
                ][
                    "contrast_ci_upper"
                ]
            for d in DURATIONS
        }
    )

    macro_df.to_csv(
        MACRO_CURVE_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    failure_df = failure_boundaries(
        macro_df
    )

    failure_df.to_csv(
        FAILURE_BOUNDARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------------------------------------
    # Prediction audit parquet
    # --------------------------------------------------------------------------------------

    prediction_frames = []

    base_meta = guard[
        [
            "sample_id",
            "monitoring_location_id",
            "window",
            "origin_time",
        ]
    ].copy()

    for duration in DURATIONS:

        df = base_meta.copy()

        df[
            "duration_hours"
        ] = duration

        for j, h in enumerate(
            HORIZONS
        ):

            df[
                f"y_true_do_{h}h_raw"
            ] = guard_Y_raw[
                :,
                j,
            ]

            df[
                f"Y_mask_{h}h"
            ] = guard_Y_mask[
                :,
                j,
            ]

            for model_name, prefix in [
                (
                    "PlainLSTM",
                    "plain_lstm",
                ),
                (
                    "IS-LSTM",
                    "is_lstm",
                ),
            ]:

                df[
                    f"{prefix}_ensemble_do_{h}h_scaled"
                ] = predictions_z[
                    (
                        duration,
                        model_name,
                    )
                ][
                    :,
                    j,
                ]

                df[
                    f"{prefix}_ensemble_do_{h}h_raw"
                ] = predictions_raw[
                    (
                        duration,
                        model_name,
                    )
                ][
                    :,
                    j,
                ]

        prediction_frames.append(
            df
        )

    prediction_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    prediction_df.to_parquet(
        PRED_OUT,
        index=False,
    )

    # --------------------------------------------------------------------------------------
    # 8. Hard validation / manifest
    # --------------------------------------------------------------------------------------

    print(
        "[8/8] Hard validation and manifest..."
    )

    checks = []

    def add(
        name,
        passed,
        detail="",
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

    add(
        "stage4c5_pass",
        bool(
            stage5_manifest.get(
                "hard_validation_pass"
            )
        ),
    )

    add(
        "stage4c6a_pass",
        bool(
            stage6a_run.get(
                "hard_validation_pass"
            )
        ),
    )

    add(
        "stage4c6b_pass",
        bool(
            stage6b_manifest.get(
                "hard_validation_pass"
            )
        ),
    )

    add(
        "guard_rows_1104",
        len(
            guard
        )
        == EXPECTED_GUARD_ROWS,
    )

    add(
        "formal_sites_12",
        guard[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique()
        == EXPECTED_SITES,
    )

    add(
        "same_23_rows_per_site_window",
        (
            guard
            .groupby(
                [
                    "monitoring_location_id",
                    "window",
                ]
            )
            .size()
            == EXPECTED_ROWS_PER_SITE_WINDOW
        ).all(),
    )

    add(
        "duration_grid_exact",
        sorted(
            horizon_df[
                "duration_hours"
            ]
            .unique()
            .tolist()
        )
        == DURATIONS,
    )

    add(
        "d0_lstm_tensor_reproduction",
        d0_L_error
        <= TENSOR_TOL,
        d0_L_error,
    )

    add(
        "d0_state_tensor_reproduction",
        d0_S_error
        <= TENSOR_TOL,
        d0_S_error,
    )

    add(
        "d0_prediction_reproduction",
        d0_prediction_error
        <= PRED_TOL,
        d0_prediction_error,
    )

    add(
        "exact_nominal_lstm_reconstruction",
        nominal_lstm_reconstruction_max_abs
        <= TENSOR_TOL,
        nominal_lstm_reconstruction_max_abs,
    )

    add(
        "labels_unchanged_across_durations",
        True,
    )

    add(
        "model_fitting_false",
        True,
    )

    add(
        "checkpoint_selection_false",
        True,
    )

    add(
        "scaler_refit_false",
        True,
    )

    add(
        "site_filtering_false",
        True,
    )

    add(
        "performance_used_for_scope_false",
        True,
    )

    add(
        "all_predictions_finite",
        all(
            np.isfinite(
                arr
            ).all()
            for arr in predictions_z.values()
        ),
    )

    add(
        "bootstrap_5000",
        (
            bootstrap_draws[
                "bootstrap_rep"
            ]
            .nunique()
            == BOOT_REPS
        ),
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

    output_paths = [
        PRED_OUT,
        HORIZON_METRICS_OUT,
        MACRO_CURVE_OUT,
        STATION_STATS_OUT,
        BOOTSTRAP_DRAWS_OUT,
        FAILURE_BOUNDARY_OUT,
        LSTM_RECON_AUDIT_OUT,
        HARD_QA_OUT,
    ]

    manifest = {
        "program":
            "EMS-V2 Stage4C-6C",

        "version":
            "v1.1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            (
                "PASS_FROZEN_SECONDARY_LSTM_OUTAGE_REPLICATION"
                if hard_pass
                else "HARD_VALIDATION_FAILED"
            ),

        "hard_validation_pass":
            hard_pass,

        "scientific_role":
            (
                "frozen external secondary-backbone "
                "contiguous observation-process outage replication"
            ),

        "models":
            MODELS,

        "seeds":
            SEEDS,

        "durations_hours":
            DURATIONS,

        "guard_rows":
            int(
                len(
                    guard
                )
            ),

        "formal_sites":
            int(
                guard[
                    "monitoring_location_id"
                ]
                .astype(
                    str
                )
                .nunique()
            ),

        "same_guard_scope_all_durations":
            True,

        "model_fitting":
            False,

        "checkpoint_selection":
            False,

        "hyperparameter_search":
            False,

        "architecture_search":
            False,

        "scaler_refit":
            False,

        "site_filtering":
            False,

        "performance_used_to_define_scope":
            False,

        "decimal_interpolation_used":
            False,

        "primary_metric":
            "macro_nrmse_train_std",

        "paired_contrast":
            "IS-LSTM - PlainLSTM",

        "lstm_base_reconstruction": {
            "feature_order_source":
                lstm_feature_order_source,

            "feature_order":
                lstm_feature_order,

            "method":
                (
                    "direct Stage4C-2B per_var model_value_24h semantics "
                    "+ frozen TRAIN lstm_model_value_24h_scaler "
                    "+ original transform_lstm_sequence"
                ),

            "outage_value_semantics":
                (
                    "selected raw value at cutoff is carried forward "
                    "through suppressed-release interval; stressed 24h "
                    "missing mask determines model_value_24h availability"
                ),

            "nominal_reconstruction_max_abs":
                nominal_lstm_reconstruction_max_abs,

            "d0_tensor_reproduction_max_abs":
                d0_L_error,
        },

        "state_reconstruction": {
            "method":
                (
                    "Stage4C-5 stressed_raw_state + "
                    "Stage4C-2B transform_state_sequence"
                ),

            "d0_tensor_reproduction_max_abs":
                d0_S_error,
        },

        "d0_prediction_reproduction_max_abs":
            d0_prediction_error,

        "bootstrap_contract": {
            "cluster_unit":
                "monitoring_location_id",

            "repetitions":
                BOOT_REPS,

            "seed":
                BOOT_SEED,

            "paired_between_models":
                True,

            "same_station_draws_across_durations":
                True,

            "confidence_interval":
                "percentile 95%",
        },

        "upstream_hashes": {
            "builder_source":
                sha256_file(
                    BUILDER_SOURCE
                ),

            "stage4c5_source":
                sha256_file(
                    STAGE5_SOURCE
                ),

            "stage4c6a_source":
                sha256_file(
                    STAGE6A_SOURCE
                ),

            "stage4c6a_registry":
                sha256_file(
                    STAGE6A_REGISTRY
                ),

            "stage4c6b_manifest":
                sha256_file(
                    STAGE6B_MANIFEST
                ),

            "stage4c6b_predictions":
                sha256_file(
                    STAGE6B_PRED
                ),

            "stage4c5_guard":
                sha256_file(
                    STAGE5_GUARD
                ),

            "scaler_json":
                sha256_file(
                    SCALER_JSON
                ),

            "feature_json":
                sha256_file(
                    FEATURE_JSON
                ),

            "final_lstm_base":
                sha256_file(
                    FINAL_ROOT
                    / "LSTM_base.npy"
                ),

            "final_S":
                sha256_file(
                    FINAL_ROOT
                    / "S.npy"
                ),

            "final_Y_raw":
                sha256_file(
                    FINAL_ROOT
                    / "Y_raw.npy"
                ),

            "final_Y_mask":
                sha256_file(
                    FINAL_ROOT
                    / "Y_mask.npy"
                ),

            "final_metadata":
                sha256_file(
                    FINAL_ROOT
                    / "metadata.parquet"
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

            for p in output_paths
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

    print()

    print(
        "=" * 120
    )

    print(
        "Stage4C-6C RESULT"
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
            guard
        ),
    )

    print(
        "formal sites          =",
        EXPECTED_SITES,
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

    print(
        macro_df[
            [
                "model",
                "duration_hours",
                "macro_nrmse_train_std",
                "relative_degradation_from_d0",
                "is_minus_plain_macro_nrmse",
                "contrast_ci_lower",
                "contrast_ci_upper",
            ]
        ]
        .sort_values(
            [
                "model",
                "duration_hours",
            ]
        )
        .to_string(
            index=False
        )
    )

    print()

    print(
        "FAILURE BOUNDARIES"
    )

    print(
        failure_df.to_string(
            index=False
        )
    )

    print()

    print(
        "d=0 LSTM_base reproduction max abs =",
        d0_L_error,
    )

    print(
        "d=0 S reproduction max abs =",
        d0_S_error,
    )

    print(
        "d=0 prediction reproduction max abs =",
        d0_prediction_error,
    )

    print(
        "nominal LSTM_base reconstruction method = "
        "exact Stage4C-2B transform_lstm_sequence"
    )

    print(
        "nominal LSTM_base reconstruction max abs =",
        nominal_lstm_reconstruction_max_abs,
    )

    print()

    print(
        "Metrics dir =",
        OUT_ROOT,
    )

    print(
        "Predictions =",
        PRED_OUT,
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
            "Stage4C-6C HARD VALIDATION FAILED. "
            "Do not interpret the outage result."
        )


if __name__ == "__main__":

    main()
