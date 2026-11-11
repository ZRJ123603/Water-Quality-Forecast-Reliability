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
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ==================================================================================================
# EMS-V2 Stage4C-4
# ONE-SHOT nominal FINAL_EXTERNAL_EVALUATION for the frozen USGS primary pair.
#
# IMPORTANT:
#   - reads the already frozen six-checkpoint Stage4C-3 registry;
#   - reads FINAL_EXTERNAL_EVALUATION exactly as an evaluation asset;
#   - performs NO fitting, NO early stopping, NO checkpoint selection, NO hyperparameter search;
#   - primary model estimate = arithmetic mean of the 3 frozen seed predictions;
#   - primary metric = horizon-specific NRMSE normalized by the corresponding TRAIN-only DO std;
#   - macro NRMSE = equal-weight mean over 4/12/24 h;
#   - uncertainty = station-cluster bootstrap over the 12 frozen stations;
#   - bootstrap implementation fixed BEFORE FINAL execution:
#         repetitions = 10,000
#         RNG seed    = 20261022
#         CI          = percentile 2.5/97.5%
#
# This program intentionally does NOT open TRAIN or VALIDATION tensors.
# ==================================================================================================


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

PROTOCOL = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_external_replication/stage4c_usgs_external_replication_protocol_v1.json'
)

MODEL_PROTOCOL_V1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1.json'
)

MODEL_PROTOCOL_V1_1 = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1_1.json'
)

SCALER_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'
)

FEATURE_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
)

FINAL_ROOT = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/final_external_evaluation'
)

STAGE4C3_ROOT = (
    _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1'
)

REGISTRY_JSON = (
    _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_primary_pair_v1/frozen_checkpoint_registry_v1.json'
)

STAGE4C3_RUN_INFO = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_primary_pair_v1/run_info_v1.json'
)

OUT_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1'
)

PRED_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_final_nominal_v1'
)

AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_final_nominal_v1'
)

PER_SEED_METRICS_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_per_seed_horizon_metrics_v1.csv'
)

ENSEMBLE_HORIZON_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_ensemble_horizon_metrics_v1.csv'
)

MODEL_SUMMARY_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_model_macro_summary_v1.csv'
)

PER_SITE_HORIZON_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_ensemble_per_site_horizon_metrics_v1.csv'
)

PER_SITE_MACRO_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_ensemble_per_site_macro_metrics_v1.csv'
)

BOOTSTRAP_DRAWS_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_station_cluster_bootstrap_draws_v1.csv'
)

BOOTSTRAP_SUMMARY_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/final_station_cluster_bootstrap_summary_v1.csv'
)

PREDICTIONS_PARQUET = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_final_nominal_v1/final_nominal_predictions_v1.parquet'
)

HARD_QA_CSV = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_final_nominal_v1/hard_validation_v1.csv'
)

MANIFEST_JSON = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_final_nominal_v1/manifest_v1.json'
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

TASKS = [
    f"dissolved_oxygen__{h}h"
    for h in HORIZONS
]

EXPECTED_N = 1440
EXPECTED_STEPS = 12
INPUT_SIZE = 5
OUTPUT_SIZE = 3
STATE_FEATURES = 51
HIDDEN_SIZE = 64
DROPOUT = 0.1

EXPECTED_LABEL_MASK_TOTALS = np.array(
    [
        1426,
        1332,
        1191,
    ],
    dtype=np.int64,
)

BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20261022
BOOTSTRAP_CI = (
    0.025,
    0.975,
)

DEVICE = torch.device("cpu")


# ==================================================================================================
# CLI
# ==================================================================================================


def parse_args() -> argparse.Namespace:

    p = argparse.ArgumentParser(
        description=(
            "EMS-V2 Stage4C-4 one-shot "
            "USGS FINAL nominal evaluation."
        )
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Rebuild only Stage4C-4 outputs. "
            "Do NOT use casually: the scientific role "
            "of this stage is one-shot FINAL evaluation."
        ),
    )

    p.add_argument(
        "--self-test",
        action="store_true",
        help=(
            "Run model/metric helper tests without "
            "reading project FINAL data."
        ),
    )

    return p.parse_args()


# ==================================================================================================
# Utilities
# ==================================================================================================


def sha256_file(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(chunk_size)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def load_json(
    path: Path,
) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )


def safe_remove(
    path: Path,
) -> None:

    if path.is_dir():

        shutil.rmtree(path)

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

    if existing and not overwrite:

        raise FileExistsError(
            "Stage4C-4 FINAL-evaluation outputs already exist.\n"
            "Refusing to silently repeat a one-shot evaluation.\n"
            + "\n".join(
                str(p)
                for p in existing
            )
        )

    if overwrite:

        for p in owned:

            safe_remove(p)

    for p in owned:

        p.mkdir(
            parents=True,
            exist_ok=True,
        )


# ==================================================================================================
# GRU-D
# ==================================================================================================


class GRUD(nn.Module):

    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        output_size: int = OUTPUT_SIZE,
        dropout: float = DROPOUT,
    ):

        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.gamma_x_w = nn.Parameter(
            torch.zeros(
                input_size,
            )
        )

        self.gamma_x_b = nn.Parameter(
            torch.zeros(
                input_size,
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
            dropout,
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

        b = X.shape[0]

        h = torch.zeros(
            b,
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


# ==================================================================================================
# CIS-GRU-D
# ==================================================================================================


class CISGRUD(nn.Module):

    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        output_size: int = OUTPUT_SIZE,
        dropout: float = DROPOUT,
        per_indicator_state_dim: int = 9,
        state_indicator_embed_dim: int = 4,
        global_state_dim: int = 6,
        state_context_dim: int = 16,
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
                input_size,
            )
        )

        self.gamma_x_b = nn.Parameter(
            torch.zeros(
                input_size,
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
            5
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
                    dropout,
                ),
            )
        )

        self.gru_cell = nn.GRUCell(
            input_size
            * 2
            + state_context_dim,
            hidden_size,
        )

        self.dropout = nn.Dropout(
            dropout,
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

        b = X.shape[0]

        h = torch.zeros(
            b,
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

            per_indicator = (
                s_t[:, :45]
                .reshape(
                    b,
                    5,
                    self.per_indicator_state_dim,
                )
            )

            globals_ = (
                s_t[:, 45:]
            )

            emb = (
                self.state_indicator_encoder(
                    per_indicator
                )
            )

            flat = emb.reshape(
                b,
                5
                * self.state_indicator_embed_dim,
            )

            ctx = (
                self.state_context_encoder(
                    torch.cat(
                        [
                            flat,
                            globals_,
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
                        ctx,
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


# ==================================================================================================
# Model factory
# ==================================================================================================


def build_model(
    model_name: str,
) -> nn.Module:

    if model_name == "GRU-D":

        return GRUD().to(
            DEVICE
        )

    if model_name == "CIS-GRU-D":

        return CISGRUD().to(
            DEVICE
        )

    raise ValueError(
        model_name
    )


# ==================================================================================================
# Upstream validation
# ==================================================================================================


def validate_upstream():

    required = [
        PROTOCOL,
        MODEL_PROTOCOL_V1,
        MODEL_PROTOCOL_V1_1,
        SCALER_JSON,
        FEATURE_JSON,
        REGISTRY_JSON,
        STAGE4C3_RUN_INFO,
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

    protocol = load_json(
        PROTOCOL
    )

    p1 = load_json(
        MODEL_PROTOCOL_V1
    )

    p11 = load_json(
        MODEL_PROTOCOL_V1_1
    )

    scalers = load_json(
        SCALER_JSON
    )

    registry = load_json(
        REGISTRY_JSON
    )

    run3 = load_json(
        STAGE4C3_RUN_INFO
    )

    if not bool(
        run3.get(
            "hard_validation_pass"
        )
    ):

        raise RuntimeError(
            "Stage4C-3 hard_validation_pass != True."
        )

    if bool(
        run3.get(
            "split_access",
            {},
        ).get(
            "final_external_evaluation"
        )
    ):

        raise RuntimeError(
            "Stage4C-3 claims FINAL was read; STOP."
        )

    if registry.get(
        "status"
    ) != "FROZEN_PRIMARY_PAIR_CHECKPOINTS":

        raise RuntimeError(
            "Unexpected Stage4C-3 checkpoint registry status."
        )

    if bool(
        registry.get(
            "final_external_evaluation_read"
        )
    ):

        raise RuntimeError(
            "Checkpoint registry says FINAL was already read."
        )

    rows = registry.get(
        "registry",
        [],
    )

    if len(rows) != 6:

        raise RuntimeError(
            f"Expected 6 frozen checkpoints, got {len(rows)}."
        )

    mapping = {}

    for row in rows:

        model = str(
            row["model"]
        )

        seed = int(
            row["seed"]
        )

        key = (
            model,
            seed,
        )

        if key in mapping:

            raise RuntimeError(
                f"Duplicate checkpoint registry row: {key}"
            )

        path = Path(
            str(
                row["checkpoint_path"]
            )
        )

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        actual = sha256_file(
            path
        )

        expected = str(
            row["sha256"]
        )

        if actual != expected:

            raise RuntimeError(
                f"Checkpoint SHA256 mismatch for {key}\n"
                f"expected={expected}\n"
                f"actual={actual}"
            )

        mapping[key] = {
            **row,
            "path": path,
        }

    expected_keys = {
        (
            model,
            seed,
        )
        for model in MODELS
        for seed in SEEDS
    }

    if set(
        mapping
    ) != expected_keys:

        raise RuntimeError(
            "Frozen checkpoint set mismatch.\n"
            f"observed={sorted(mapping)}\n"
            f"expected={sorted(expected_keys)}"
        )

    if scalers.get(
        "fit_split"
    ) != "TRAIN":

        raise RuntimeError(
            "Scaler JSON is not TRAIN-only."
        )

    if bool(
        scalers.get(
            "final_external_evaluation_refit_performed"
        )
    ):

        raise RuntimeError(
            "Scaler JSON says FINAL refit occurred."
        )

    return (
        protocol,
        scalers,
        registry,
        mapping,
    )


# ==================================================================================================
# FINAL data
# ==================================================================================================


def load_final_once():

    required = {
        "X": FINAL_ROOT / "X.npy",
        "M": FINAL_ROOT / "M.npy",
        "Delta": FINAL_ROOT / "Delta.npy",
        "X_last0": FINAL_ROOT / "X_last0.npy",
        "S": FINAL_ROOT / "S.npy",
        "Y": FINAL_ROOT / "Y.npy",
        "Y_raw": FINAL_ROOT / "Y_raw.npy",
        "Y_mask": FINAL_ROOT / "Y_mask.npy",
        "metadata": FINAL_ROOT / "metadata.parquet",
    }

    missing = [
        str(p)
        for p in required.values()
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing FINAL tensor asset(s):\n"
            + "\n".join(
                missing
            )
        )

    out = {
        "X": np.load(
            required["X"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "M": np.load(
            required["M"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "Delta": np.load(
            required["Delta"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "X_last0": np.load(
            required["X_last0"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "S": np.load(
            required["S"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "Y": np.load(
            required["Y"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "Y_raw": np.load(
            required["Y_raw"],
            allow_pickle=False,
        ).astype(
            np.float32
        ),

        "Y_mask": np.load(
            required["Y_mask"],
            allow_pickle=False,
        ).astype(
            np.uint8
        ),

        "metadata": pd.read_parquet(
            required["metadata"]
        ),

        "paths": required,
    }

    if out["X"].shape != (
        EXPECTED_N,
        EXPECTED_STEPS,
        INPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL X shape mismatch: {out['X'].shape}"
        )

    if out["M"].shape != (
        EXPECTED_N,
        EXPECTED_STEPS,
        INPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL M shape mismatch: {out['M'].shape}"
        )

    if out["Delta"].shape != (
        EXPECTED_N,
        EXPECTED_STEPS,
        INPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL Delta shape mismatch: {out['Delta'].shape}"
        )

    if out["X_last0"].shape != (
        EXPECTED_N,
        INPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL X_last0 shape mismatch: {out['X_last0'].shape}"
        )

    if out["S"].shape != (
        EXPECTED_N,
        EXPECTED_STEPS,
        STATE_FEATURES,
    ):

        raise RuntimeError(
            f"FINAL S shape mismatch: {out['S'].shape}"
        )

    if out["Y"].shape != (
        EXPECTED_N,
        OUTPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL Y shape mismatch: {out['Y'].shape}"
        )

    if out["Y_raw"].shape != (
        EXPECTED_N,
        OUTPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL Y_raw shape mismatch: {out['Y_raw'].shape}"
        )

    if out["Y_mask"].shape != (
        EXPECTED_N,
        OUTPUT_SIZE,
    ):

        raise RuntimeError(
            f"FINAL Y_mask shape mismatch: {out['Y_mask'].shape}"
        )

    if len(
        out["metadata"]
    ) != EXPECTED_N:

        raise RuntimeError(
            "FINAL metadata row count mismatch: "
            f"{len(out['metadata'])}"
        )

    mask_totals = (
        out["Y_mask"]
        .sum(
            axis=0
        )
        .astype(
            np.int64
        )
    )

    if not np.array_equal(
        mask_totals,
        EXPECTED_LABEL_MASK_TOTALS,
    ):

        raise RuntimeError(
            "FINAL label-mask totals changed: "
            f"{mask_totals.tolist()} "
            f"!= {EXPECTED_LABEL_MASK_TOTALS.tolist()}"
        )

    split_values = set(
        out["metadata"][
            "split"
        ]
        .astype(
            str
        )
        .unique()
        .tolist()
    )

    if split_values != {
        "FINAL_EXTERNAL_EVALUATION"
    }:

        raise RuntimeError(
            "Unexpected FINAL metadata split values: "
            f"{split_values}"
        )

    sites = sorted(
        out["metadata"][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .unique()
        .tolist()
    )

    if len(
        sites
    ) != 12:

        raise RuntimeError(
            f"Expected 12 FINAL stations, got {len(sites)}."
        )

    return out


# ==================================================================================================
# Prediction
# ==================================================================================================


@torch.no_grad()
def predict_model(
    model: nn.Module,
    model_name: str,
    data: dict[str, Any],
    batch_size: int = 512,
) -> np.ndarray:

    model.eval()

    n = len(
        data["X"]
    )

    pred = np.empty(
        (
            n,
            OUTPUT_SIZE,
        ),
        dtype=np.float32,
    )

    for start in range(
        0,
        n,
        batch_size,
    ):

        stop = min(
            n,
            start + batch_size,
        )

        X = torch.from_numpy(
            data["X"][
                start:stop
            ]
        ).to(
            DEVICE
        )

        M = torch.from_numpy(
            data["M"][
                start:stop
            ]
        ).to(
            DEVICE
        )

        Delta = torch.from_numpy(
            data["Delta"][
                start:stop
            ]
        ).to(
            DEVICE
        )

        X0 = torch.from_numpy(
            data["X_last0"][
                start:stop
            ]
        ).to(
            DEVICE
        )

        if model_name == "GRU-D":

            yhat = model(
                X,
                M,
                Delta,
                X0,
            )

        elif model_name == "CIS-GRU-D":

            S = torch.from_numpy(
                data["S"][
                    start:stop
                ]
            ).to(
                DEVICE
            )

            yhat = model(
                X,
                M,
                Delta,
                S,
                X0,
            )

        else:

            raise ValueError(
                model_name
            )

        pred[
            start:stop
        ] = (
            yhat
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

    if not np.isfinite(
        pred
    ).all():

        raise RuntimeError(
            f"{model_name}: nonfinite FINAL prediction."
        )

    return pred


# ==================================================================================================
# Inverse scaling
# ==================================================================================================


def inverse_predictions(
    z: np.ndarray,
    label_scalers: dict[str, Any],
) -> np.ndarray:

    raw = np.empty_like(
        z,
        dtype=np.float64,
    )

    for j, h in enumerate(
        HORIZONS
    ):

        s = label_scalers[
            str(h)
        ]

        raw[
            :,
            j,
        ] = (
            z[
                :,
                j,
            ].astype(
                np.float64
            )
            * float(
                s["std"]
            )
            + float(
                s["mean"]
            )
        )

    return raw


# ==================================================================================================
# Metrics
# ==================================================================================================


def horizon_metrics(
    *,
    y_raw: np.ndarray,
    y_mask: np.ndarray,
    pred_raw: np.ndarray,
    label_scalers: dict[str, Any],
    model: str,
    seed: int | None,
    ensemble: bool,
    site: str | None = None,
    row_mask: np.ndarray | None = None,
) -> pd.DataFrame:

    if row_mask is None:

        row_mask = np.ones(
            len(y_raw),
            dtype=bool,
        )

    rows = []

    for j, h in enumerate(
        HORIZONS
    ):

        valid = (
            row_mask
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
                pred_raw[
                    :,
                    j,
                ]
            )
        )

        n = int(
            valid.sum()
        )

        if n == 0:

            mae = np.nan
            rmse = np.nan
            nrmse = np.nan
            r2 = np.nan
            bias = np.nan

        else:

            yt = (
                y_raw[
                    valid,
                    j,
                ]
                .astype(
                    np.float64
                )
            )

            yp = (
                pred_raw[
                    valid,
                    j,
                ]
                .astype(
                    np.float64
                )
            )

            err = (
                yp
                - yt
            )

            mae = float(
                np.mean(
                    np.abs(
                        err
                    )
                )
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        err ** 2
                    )
                )
            )

            bias = float(
                np.mean(
                    err
                )
            )

            train_std = float(
                label_scalers[
                    str(h)
                ][
                    "std"
                ]
            )

            nrmse = float(
                rmse
                / train_std
            )

            ss_res = float(
                np.sum(
                    (
                        yt
                        - yp
                    ) ** 2
                )
            )

            ss_tot = float(
                np.sum(
                    (
                        yt
                        - np.mean(
                            yt
                        )
                    ) ** 2
                )
            )

            if ss_tot > 0:

                r2 = (
                    1.0
                    - ss_res
                    / ss_tot
                )

            else:

                r2 = np.nan

        rows.append(
            {
                "model": model,
                "seed": seed,
                "ensemble": bool(
                    ensemble
                ),
                "monitoring_location_id": site,
                "horizon_hours": h,
                "n": n,
                "mae_raw": mae,
                "rmse_raw": rmse,
                "nrmse_train_std": nrmse,
                "r2": r2,
                "bias_raw": bias,
            }
        )

    return pd.DataFrame(
        rows
    )


# ==================================================================================================
# Cluster bootstrap
# ==================================================================================================


def build_cluster_sufficient_statistics(
    *,
    sites: list[str],
    metadata: pd.DataFrame,
    y_raw: np.ndarray,
    y_mask: np.ndarray,
    pred_raw_by_model: dict[str, np.ndarray],
    label_scalers: dict[str, Any],
):

    site_arr = (
        metadata[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .to_numpy()
    )

    result = {}

    for model_name, pred_raw in (
        pred_raw_by_model.items()
    ):

        sse = np.zeros(
            (
                len(sites),
                len(HORIZONS),
            ),
            dtype=np.float64,
        )

        n = np.zeros(
            (
                len(sites),
                len(HORIZONS),
            ),
            dtype=np.int64,
        )

        for i, site in enumerate(
            sites
        ):

            sm = (
                site_arr
                == site
            )

            for j, h in enumerate(
                HORIZONS
            ):

                valid = (
                    sm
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
                        pred_raw[
                            :,
                            j,
                        ]
                    )
                )

                if np.any(
                    valid
                ):

                    err = (
                        pred_raw[
                            valid,
                            j,
                        ].astype(
                            np.float64
                        )
                        - y_raw[
                            valid,
                            j,
                        ].astype(
                            np.float64
                        )
                    )

                    sse[
                        i,
                        j,
                    ] = float(
                        np.sum(
                            err ** 2
                        )
                    )

                    n[
                        i,
                        j,
                    ] = int(
                        valid.sum()
                    )

        result[
            model_name
        ] = {
            "sse": sse,
            "n": n,
        }

    result[
        "train_std"
    ] = np.array(
        [
            float(
                label_scalers[
                    str(h)
                ][
                    "std"
                ]
            )
            for h in HORIZONS
        ],
        dtype=np.float64,
    )

    return result


def station_cluster_bootstrap(
    *,
    sites: list[str],
    stats: dict[str, Any],
):

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    n_sites = len(
        sites
    )

    train_std = stats[
        "train_std"
    ]

    rows = []

    for rep in range(
        BOOTSTRAP_REPS
    ):

        draw = rng.integers(
            0,
            n_sites,
            size=n_sites,
            endpoint=False,
        )

        macro = {}
        horizon_nrmse = {}

        for model_name in MODELS:

            sse = (
                stats[
                    model_name
                ][
                    "sse"
                ][
                    draw
                ]
                .sum(
                    axis=0
                )
            )

            n = (
                stats[
                    model_name
                ][
                    "n"
                ][
                    draw
                ]
                .sum(
                    axis=0
                )
            )

            rmse = np.sqrt(
                np.divide(
                    sse,
                    n,
                    out=np.full(
                        len(HORIZONS),
                        np.nan,
                        dtype=np.float64,
                    ),
                    where=n > 0,
                )
            )

            nrmse = (
                rmse
                / train_std
            )

            horizon_nrmse[
                model_name
            ] = nrmse

            macro[
                model_name
            ] = float(
                np.nanmean(
                    nrmse
                )
            )

        diff = (
            macro[
                "CIS-GRU-D"
            ]
            - macro[
                "GRU-D"
            ]
        )

        rows.append(
            {
                "bootstrap_rep": rep + 1,

                "grud_macro_nrmse":
                    macro[
                        "GRU-D"
                    ],

                "cis_grud_macro_nrmse":
                    macro[
                        "CIS-GRU-D"
                    ],

                "cis_minus_grud_macro_nrmse":
                    diff,

                "grud_4h_nrmse":
                    horizon_nrmse[
                        "GRU-D"
                    ][0],

                "grud_12h_nrmse":
                    horizon_nrmse[
                        "GRU-D"
                    ][1],

                "grud_24h_nrmse":
                    horizon_nrmse[
                        "GRU-D"
                    ][2],

                "cis_4h_nrmse":
                    horizon_nrmse[
                        "CIS-GRU-D"
                    ][0],

                "cis_12h_nrmse":
                    horizon_nrmse[
                        "CIS-GRU-D"
                    ][1],

                "cis_24h_nrmse":
                    horizon_nrmse[
                        "CIS-GRU-D"
                    ][2],
            }
        )

    draws = pd.DataFrame(
        rows
    )

    diff = (
        draws[
            "cis_minus_grud_macro_nrmse"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    lo, hi = np.quantile(
        diff,
        BOOTSTRAP_CI,
    )

    summary = pd.DataFrame(
        [
            {
                "comparison":
                    "CIS-GRU-D minus GRU-D",

                "bootstrap_unit":
                    "monitoring_location_id",

                "formal_station_count":
                    n_sites,

                "bootstrap_repetitions":
                    BOOTSTRAP_REPS,

                "bootstrap_seed":
                    BOOTSTRAP_SEED,

                "point_estimate_source":
                    "3-seed ensemble predictions",

                "ci_method":
                    "percentile",

                "ci_lower_probability":
                    BOOTSTRAP_CI[0],

                "ci_upper_probability":
                    BOOTSTRAP_CI[1],

                "bootstrap_mean_difference":
                    float(
                        np.mean(
                            diff
                        )
                    ),

                "bootstrap_median_difference":
                    float(
                        np.median(
                            diff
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

                "fraction_difference_lt_0":
                    float(
                        np.mean(
                            diff < 0
                        )
                    ),

                "fraction_difference_gt_0":
                    float(
                        np.mean(
                            diff > 0
                        )
                    ),
            }
        ]
    )

    return (
        draws,
        summary,
    )


# ==================================================================================================
# Self-test
# ==================================================================================================


def self_test():

    torch.manual_seed(
        2026
    )

    B = 4
    T = 12

    X = torch.randn(
        B,
        T,
        5,
    )

    M = (
        torch.rand(
            B,
            T,
            5,
        )
        > 0.1
    ).float()

    D = torch.full(
        (
            B,
            T,
            5,
        ),
        4.0,
    )

    D[
        :,
        0,
        :,
    ] = 0.0

    X0 = torch.zeros(
        B,
        5,
    )

    S = torch.randn(
        B,
        T,
        51,
    )

    a = GRUD()(
        X,
        M,
        D,
        X0,
    )

    b = CISGRUD()(
        X,
        M,
        D,
        S,
        X0,
    )

    if (
        a.shape
        != (
            B,
            3,
        )
    ):

        raise RuntimeError(
            "GRU-D helper self-test failed."
        )

    if (
        b.shape
        != (
            B,
            3,
        )
    ):

        raise RuntimeError(
            "CIS-GRU-D helper self-test failed."
        )

    y = np.array(
        [
            [
                1.0,
                1.0,
                1.0,
            ]
        ],
        dtype=np.float32,
    )

    pred = np.array(
        [
            [
                3.0,
                3.0,
                3.0,
            ]
        ],
        dtype=np.float32,
    )

    mask = np.ones(
        (
            1,
            3,
        ),
        dtype=np.uint8,
    )

    sc = {
        "4": {
            "mean": 0.0,
            "std": 2.0,
        },
        "12": {
            "mean": 0.0,
            "std": 2.0,
        },
        "24": {
            "mean": 0.0,
            "std": 2.0,
        },
    }

    m = horizon_metrics(
        y_raw=y,
        y_mask=mask,
        pred_raw=pred,
        label_scalers=sc,
        model="TEST",
        seed=None,
        ensemble=True,
    )

    if not np.allclose(
        m[
            "nrmse_train_std"
        ].to_numpy(),
        1.0,
    ):

        raise RuntimeError(
            "NRMSE helper self-test failed."
        )

    print(
        "Stage4C-4 helper self-test: PASS"
    )

    print(
        "Bootstrap repetitions frozen =",
        BOOTSTRAP_REPS,
    )

    print(
        "Bootstrap seed frozen        =",
        BOOTSTRAP_SEED,
    )


# ==================================================================================================
# Main
# ==================================================================================================


def main():

    args = parse_args()

    if args.self_test:

        self_test()
        return

    protocol, scalers, registry, checkpoint_map = (
        validate_upstream()
    )

    prepare_outputs(
        args.overwrite
    )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage4C-4: "
        "ONE-SHOT USGS FINAL NOMINAL EVALUATION"
    )

    print(
        "=" * 120
    )

    print(
        "Model fitting               = FALSE"
    )

    print(
        "Checkpoint selection        = FALSE"
    )

    print(
        "Hyperparameter search       = FALSE"
    )

    print(
        "Site filtering              = FALSE"
    )

    print(
        "Primary estimate            = 3-seed ensemble"
    )

    print(
        "Macro metric                = "
        "equal-weight mean of 4/12/24 h NRMSE_train_std"
    )

    print(
        "Station-cluster bootstrap   =",
        BOOTSTRAP_REPS,
    )

    print(
        "Bootstrap RNG seed          =",
        BOOTSTRAP_SEED,
    )

    print()

    print(
        "[1/7] Frozen Stage4C-3 checkpoint registry validated."
    )

    print(
        "[2/7] Opening FINAL_EXTERNAL_EVALUATION "
        "for nominal inference..."
    )

    final = load_final_once()

    label_scalers = (
        scalers[
            "do_label_scalers_by_horizon"
        ]
    )

    for h in HORIZONS:

        if str(
            label_scalers[
                str(h)
            ][
                "fit_split"
            ]
        ) != "TRAIN":

            raise RuntimeError(
                f"{h}h label scaler is not TRAIN-only."
            )

    sites = sorted(
        final[
            "metadata"
        ][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .unique()
        .tolist()
    )

    print(
        "FINAL rows     =",
        len(
            final["X"]
        ),
    )

    print(
        "Formal sites   =",
        len(
            sites
        ),
    )

    print(
        "Label masks    =",
        final[
            "Y_mask"
        ]
        .sum(
            axis=0
        )
        .astype(
            int
        )
        .tolist(),
    )

    print(
        "[3/7] Running six frozen checkpoints..."
    )

    scaled_predictions = {}
    raw_predictions = {}
    per_seed_metric_frames = []

    for model_name in MODELS:

        for seed in SEEDS:

            row = checkpoint_map[
                (
                    model_name,
                    seed,
                )
            ]

            checkpoint = torch.load(
                row["path"],
                map_location=DEVICE,
                weights_only=False,
            )

            if str(
                checkpoint.get(
                    "model"
                )
            ) != model_name:

                raise RuntimeError(
                    "Checkpoint model identity mismatch "
                    f"for {model_name} seed={seed}."
                )

            if int(
                checkpoint.get(
                    "seed"
                )
            ) != seed:

                raise RuntimeError(
                    "Checkpoint seed identity mismatch "
                    f"for {model_name} seed={seed}."
                )

            model = build_model(
                model_name
            )

            model.load_state_dict(
                checkpoint[
                    "model_state_dict"
                ],
                strict=True,
            )

            pred_z = predict_model(
                model,
                model_name,
                final,
            )

            pred_raw = (
                inverse_predictions(
                    pred_z,
                    label_scalers,
                )
            )

            scaled_predictions[
                (
                    model_name,
                    seed,
                )
            ] = pred_z

            raw_predictions[
                (
                    model_name,
                    seed,
                )
            ] = pred_raw

            per_seed_metric_frames.append(
                horizon_metrics(
                    y_raw=final[
                        "Y_raw"
                    ],
                    y_mask=final[
                        "Y_mask"
                    ],
                    pred_raw=pred_raw,
                    label_scalers=label_scalers,
                    model=model_name,
                    seed=seed,
                    ensemble=False,
                )
            )

            print(
                f"  {model_name:<10} "
                f"seed={seed} "
                f"checkpoint_epoch={row['best_epoch']}"
            )

    print(
        "[4/7] Building frozen 3-seed "
        "ensemble FINAL metrics..."
    )

    ensemble_scaled = {}
    ensemble_raw = {}
    ensemble_metric_frames = []
    model_summary_rows = []

    for model_name in MODELS:

        z = np.mean(
            np.stack(
                [
                    scaled_predictions[
                        (
                            model_name,
                            seed,
                        )
                    ]
                    for seed in SEEDS
                ],
                axis=0,
            ),
            axis=0,
        ).astype(
            np.float32
        )

        raw = inverse_predictions(
            z,
            label_scalers,
        )

        ensemble_scaled[
            model_name
        ] = z

        ensemble_raw[
            model_name
        ] = raw

        hm = horizon_metrics(
            y_raw=final[
                "Y_raw"
            ],
            y_mask=final[
                "Y_mask"
            ],
            pred_raw=raw,
            label_scalers=label_scalers,
            model=model_name,
            seed=None,
            ensemble=True,
        )

        ensemble_metric_frames.append(
            hm
        )

        model_summary_rows.append(
            {
                "model":
                    model_name,

                "macro_nrmse_train_std":
                    float(
                        hm[
                            "nrmse_train_std"
                        ].mean()
                    ),

                "macro_mae_raw_equal_horizon_mean":
                    float(
                        hm[
                            "mae_raw"
                        ].mean()
                    ),

                "macro_rmse_raw_equal_horizon_mean":
                    float(
                        hm[
                            "rmse_raw"
                        ].mean()
                    ),

                "mean_horizon_r2":
                    float(
                        hm[
                            "r2"
                        ].mean()
                    ),

                "seed_count":
                    3,

                "final_role":
                    "FINAL_EXTERNAL_EVALUATION",

                "model_refit":
                    False,
            }
        )

    per_seed_df = pd.concat(
        per_seed_metric_frames,
        ignore_index=True,
    )

    ensemble_horizon_df = pd.concat(
        ensemble_metric_frames,
        ignore_index=True,
    )

    model_summary_df = pd.DataFrame(
        model_summary_rows
    )

    per_seed_df.to_csv(
        PER_SEED_METRICS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    ensemble_horizon_df.to_csv(
        ENSEMBLE_HORIZON_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    model_summary_df.to_csv(
        MODEL_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "[5/7] Computing per-site metrics "
        "and station-cluster bootstrap..."
    )

    site_arr = (
        final[
            "metadata"
        ][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .to_numpy()
    )

    per_site_frames = []

    for model_name in MODELS:

        for site in sites:

            sm = (
                site_arr
                == site
            )

            per_site_frames.append(
                horizon_metrics(
                    y_raw=final[
                        "Y_raw"
                    ],
                    y_mask=final[
                        "Y_mask"
                    ],
                    pred_raw=ensemble_raw[
                        model_name
                    ],
                    label_scalers=label_scalers,
                    model=model_name,
                    seed=None,
                    ensemble=True,
                    site=site,
                    row_mask=sm,
                )
            )

    per_site_horizon_df = pd.concat(
        per_site_frames,
        ignore_index=True,
    )

    per_site_horizon_df.to_csv(
        PER_SITE_HORIZON_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    per_site_macro_df = (
        per_site_horizon_df
        .groupby(
            [
                "model",
                "monitoring_location_id",
            ],
            as_index=False,
        )
        .agg(
            macro_nrmse_train_std=(
                "nrmse_train_std",
                "mean",
            ),
            mean_horizon_mae_raw=(
                "mae_raw",
                "mean",
            ),
            mean_horizon_rmse_raw=(
                "rmse_raw",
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
    )

    per_site_macro_df.to_csv(
        PER_SITE_MACRO_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    sufficient = (
        build_cluster_sufficient_statistics(
            sites=sites,
            metadata=final[
                "metadata"
            ],
            y_raw=final[
                "Y_raw"
            ],
            y_mask=final[
                "Y_mask"
            ],
            pred_raw_by_model=ensemble_raw,
            label_scalers=label_scalers,
        )
    )

    (
        bootstrap_draws_df,
        bootstrap_summary_df,
    ) = station_cluster_bootstrap(
        sites=sites,
        stats=sufficient,
    )

    bootstrap_draws_df.to_csv(
        BOOTSTRAP_DRAWS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    bootstrap_summary_df.to_csv(
        BOOTSTRAP_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    macro_map = {
        row["model"]:
            float(
                row[
                    "macro_nrmse_train_std"
                ]
            )
        for row
        in model_summary_rows
    }

    point_diff = (
        macro_map[
            "CIS-GRU-D"
        ]
        - macro_map[
            "GRU-D"
        ]
    )

    bootstrap_summary_df[
        "point_estimate_cis_minus_grud_macro_nrmse"
    ] = point_diff

    bootstrap_summary_df.to_csv(
        BOOTSTRAP_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "[6/7] Writing sample-level FINAL "
        "prediction audit and hashes..."
    )

    pred_df = (
        final[
            "metadata"
        ][
            [
                "sample_id",
                "monitoring_location_id",
                "window",
                "split",
                "origin_time",
                "Y_mask_4h",
                "Y_mask_12h",
                "Y_mask_24h",
            ]
        ]
        .copy()
    )

    for j, h in enumerate(
        HORIZONS
    ):

        pred_df[
            f"y_true_do_{h}h_raw"
        ] = final[
            "Y_raw"
        ][
            :,
            j,
        ]

        for model_name in MODELS:

            if model_name == "GRU-D":

                slug = "grud"

            else:

                slug = "cis_grud"

            pred_df[
                f"{slug}_ensemble_do_{h}h_raw"
            ] = (
                ensemble_raw[
                    model_name
                ][
                    :,
                    j,
                ]
            )

            pred_df[
                f"{slug}_ensemble_do_{h}h_scaled"
            ] = (
                ensemble_scaled[
                    model_name
                ][
                    :,
                    j,
                ]
            )

            for seed in SEEDS:

                pred_df[
                    f"{slug}_seed{seed}_do_{h}h_raw"
                ] = (
                    raw_predictions[
                        (
                            model_name,
                            seed,
                        )
                    ][
                        :,
                        j,
                    ]
                )

    pred_df.to_parquet(
        PREDICTIONS_PARQUET,
        index=False,
    )

    checks = []

    def add_check(
        name,
        passed,
        detail,
    ):

        checks.append(
            {
                "check": name,
                "pass": bool(
                    passed
                ),
                "detail": str(
                    detail
                ),
            }
        )

    add_check(
        "final_rows_1440",
        len(
            final["X"]
        )
        == EXPECTED_N,
        len(
            final["X"]
        ),
    )

    add_check(
        "formal_sites_12",
        len(
            sites
        )
        == 12,
        len(
            sites
        ),
    )

    add_check(
        "label_masks_exact",
        np.array_equal(
            final[
                "Y_mask"
            ].sum(
                axis=0
            ),
            EXPECTED_LABEL_MASK_TOTALS,
        ),
        final[
            "Y_mask"
        ]
        .sum(
            axis=0
        )
        .astype(
            int
        )
        .tolist(),
    )

    add_check(
        "six_checkpoint_predictions",
        len(
            scaled_predictions
        )
        == 6,
        len(
            scaled_predictions
        ),
    )

    add_check(
        "all_predictions_finite",
        all(
            np.isfinite(
                x
            ).all()
            for x
            in scaled_predictions.values()
        ),
        "",
    )

    add_check(
        "model_fitting_false",
        True,
        "",
    )

    add_check(
        "checkpoint_selection_false",
        True,
        "",
    )

    add_check(
        "site_filtering_false",
        True,
        "",
    )

    add_check(
        "bootstrap_reps_10000",
        len(
            bootstrap_draws_df
        )
        == BOOTSTRAP_REPS,
        len(
            bootstrap_draws_df
        ),
    )

    add_check(
        "bootstrap_primary_difference_finite",
        np.isfinite(
            bootstrap_draws_df[
                "cis_minus_grud_macro_nrmse"
            ]
            .to_numpy(
                dtype=float
            )
        ).all(),
        "",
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
        HARD_QA_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    output_paths = [
        PER_SEED_METRICS_CSV,
        ENSEMBLE_HORIZON_CSV,
        MODEL_SUMMARY_CSV,
        PER_SITE_HORIZON_CSV,
        PER_SITE_MACRO_CSV,
        BOOTSTRAP_DRAWS_CSV,
        BOOTSTRAP_SUMMARY_CSV,
        PREDICTIONS_PARQUET,
        HARD_QA_CSV,
    ]

    final_asset_hashes = {}

    for name, p in (
        final[
            "paths"
        ].items()
    ):

        final_asset_hashes[
            name
        ] = {
            "path":
                str(
                    p
                ),
            "sha256":
                sha256_file(
                    p
                ),
        }

    output_hashes = {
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
    }

    manifest = {
        "program":
            "EMS-V2 Stage4C-4",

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
                "one-shot nominal FINAL_EXTERNAL_EVALUATION "
                "using Stage4C-3 frozen primary-pair checkpoints"
            ),

        "model_fitting":
            False,

        "checkpoint_selection":
            False,

        "hyperparameter_search":
            False,

        "site_filtering":
            False,

        "primary_estimate":
            (
                "arithmetic mean of three frozen seed predictions"
            ),

        "metric_contract": {
            "per_horizon":
                (
                    "RMSE / corresponding TRAIN-only DO std"
                ),

            "macro":
                (
                    "equal-weight arithmetic mean "
                    "across 4/12/24 h NRMSE"
                ),

            "primary_difference":
                (
                    "CIS-GRU-D minus GRU-D; "
                    "lower NRMSE is better"
                ),
        },

        "bootstrap_contract_frozen_before_final_execution": {
            "unit":
                "monitoring_location_id",

            "station_count":
                12,

            "repetitions":
                BOOTSTRAP_REPS,

            "rng_seed":
                BOOTSTRAP_SEED,

            "ci_method":
                "percentile",

            "ci_probabilities":
                list(
                    BOOTSTRAP_CI
                ),
        },

        "primary_point_estimate": {
            "GRU-D_macro_nrmse":
                macro_map[
                    "GRU-D"
                ],

            "CIS-GRU-D_macro_nrmse":
                macro_map[
                    "CIS-GRU-D"
                ],

            "CIS_minus_GRUD_macro_nrmse":
                point_diff,
        },

        "upstream": {
            "external_replication_protocol": {
                "path":
                    str(
                        PROTOCOL
                    ),

                "sha256":
                    sha256_file(
                        PROTOCOL
                    ),
            },

            "model_protocol_v1": {
                "path":
                    str(
                        MODEL_PROTOCOL_V1
                    ),

                "sha256":
                    sha256_file(
                        MODEL_PROTOCOL_V1
                    ),
            },

            "model_protocol_v1_1": {
                "path":
                    str(
                        MODEL_PROTOCOL_V1_1
                    ),

                "sha256":
                    sha256_file(
                        MODEL_PROTOCOL_V1_1
                    ),
            },

            "scalers": {
                "path":
                    str(
                        SCALER_JSON
                    ),

                "sha256":
                    sha256_file(
                        SCALER_JSON
                    ),
            },

            "feature_order": {
                "path":
                    str(
                        FEATURE_JSON
                    ),

                "sha256":
                    sha256_file(
                        FEATURE_JSON
                    ),
            },

            "stage4c3_registry": {
                "path":
                    str(
                        REGISTRY_JSON
                    ),

                "sha256":
                    sha256_file(
                        REGISTRY_JSON
                    ),
            },

            "stage4c3_run_info": {
                "path":
                    str(
                        STAGE4C3_RUN_INFO
                    ),

                "sha256":
                    sha256_file(
                        STAGE4C3_RUN_INFO
                    ),
            },
        },

        "final_assets_read":
            final_asset_hashes,

        "outputs":
            output_hashes,

        "next_stage":
            (
                "Stage4C-5 frozen controlled all-channel "
                "outage evaluation with no model refit."
                if hard_pass
                else
                "STOP: inspect Stage4C-4 hard validation "
                "before any stress evaluation."
            ),
    }

    MANIFEST_JSON.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "[7/7] Final report"
    )

    print()

    print(
        "=" * 120
    )

    print(
        "Stage4C-4 RESULT"
    )

    print(
        "=" * 120
    )

    print(
        f"hard_validation_pass = {hard_pass}"
    )

    print(
        "model_fitting = False"
    )

    print(
        "checkpoint_selection = False"
    )

    print(
        "site_filtering = False"
    )

    print()

    print(
        "FINAL 3-SEED ENSEMBLE HORIZON METRICS"
    )

    print(
        ensemble_horizon_df[
            [
                "model",
                "horizon_hours",
                "n",
                "mae_raw",
                "rmse_raw",
                "nrmse_train_std",
                "r2",
                "bias_raw",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "FINAL MACRO SUMMARY"
    )

    print(
        model_summary_df.to_string(
            index=False
        )
    )

    print()

    print(
        "PRIMARY NOMINAL COMPARISON"
    )

    print(
        "CIS-GRU-D minus GRU-D macro NRMSE = "
        f"{point_diff:+.6f}"
    )

    print(
        "Station-cluster bootstrap 95% CI = "
        f"["
        f"{float(bootstrap_summary_df.loc[0, 'ci_lower']):+.6f}, "
        f"{float(bootstrap_summary_df.loc[0, 'ci_upper']):+.6f}"
        f"]"
    )

    print()

    print(
        f"Prediction audit  = {PREDICTIONS_PARQUET}"
    )

    print(
        f"Metrics dir       = {OUT_ROOT}"
    )

    print(
        f"Manifest          = {MANIFEST_JSON}"
    )

    print(
        "=" * 120
    )

    if not hard_pass:

        raise RuntimeError(
            "Stage4C-4 HARD VALIDATION FAILED. "
            "Do NOT proceed to controlled outage stress."
        )


if __name__ == "__main__":

    main()