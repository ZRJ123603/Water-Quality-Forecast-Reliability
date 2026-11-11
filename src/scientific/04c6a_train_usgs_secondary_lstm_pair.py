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
import math
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ==========================================================================================
# EMS-V2 Stage4C-6A
# Frozen USGS secondary family:
# PlainLSTM vs IS-LSTM
#
# TRAIN + VALIDATION ONLY.
# FINAL_EXTERNAL_EVALUATION MUST NOT BE OPENED.
# ==========================================================================================

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

PROTOCOL = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_external_replication/stage4c_usgs_external_replication_protocol_v1.json'
)

MODEL_PROTOCOL = (
    _ems_work_root() / 'A RE/data/interim/protocol/EMS_V2/stage4c_usgs_model_information_state/stage4c2_usgs_model_information_state_protocol_v1_1.json'
)

SCALER_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'
)

FEATURE_JSON = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_feature_order_v1.json'
)

TENSOR_ROOT = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1'
)

TRAIN_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/train'
VALID_ROOT = _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/validation'

MODEL_ROOT = (
    _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1'
)

METRIC_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1'
)

LOG_ROOT = (
    _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1'
)

AUDIT_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1'
)

REGISTRY_OUT = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/frozen_checkpoint_registry_v1.json'

SEED_METRICS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/validation_per_seed_metrics_v1.csv'
)

ENSEMBLE_METRICS_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/validation_ensemble_metrics_v1.csv'
)

MACRO_SUMMARY_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/validation_macro_summary_v1.csv'
)

TRAINING_LOG_OUT = (
    _ems_work_root() / 'A RE/data/outputs/logs/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/training_log_v1.csv'
)

HARD_QA_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/hard_validation_v1.csv'
)

RUN_INFO_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/run_info_v1.json'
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


EXPECTED_TRAIN = 1080
EXPECTED_VALID = 360

TIMESTEPS = 12
PLAIN_INPUT_DIM = 14
STATE_DIM = 51
OUTPUT_DIM = 3

HIDDEN_SIZE = 64
NUM_LAYERS = 1
RECURRENT_DROPOUT = 0.0

STATE_PER_INDICATOR_DIM = 9
STATE_INDICATOR_EMBED = 4
GLOBAL_STATE_DIM = 6
STATE_CONTEXT_DIM = 16
STATE_CONTEXT_DROPOUT = 0.1

BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 12
PATIENCE = 3

GRAD_CLIP = 5.0
MIN_IMPROVEMENT = 1e-8

EXPECTED_TRAIN_MASK = np.array(
    [
        1057,
        987,
        882,
    ],
    dtype=np.int64,
)

EXPECTED_VALID_MASK = np.array(
    [
        360,
        336,
        300,
    ],
    dtype=np.int64,
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ==========================================================================================
# Helpers
# ==========================================================================================


def parse_args():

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


def load_json(path: Path):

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
    chunk_size=8 * 1024 * 1024,
):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(
                chunk_size
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def safe_remove(path: Path):

    if path.is_dir():

        shutil.rmtree(path)

    elif path.exists():

        path.unlink()


def prepare_outputs(overwrite):

    owned = [
        MODEL_ROOT,
        METRIC_ROOT,
        LOG_ROOT,
        AUDIT_ROOT,
    ]

    existing = [
        p
        for p in owned
        if p.exists()
    ]

    if existing and not overwrite:

        raise FileExistsError(
            "Stage4C-6A outputs already exist.\n"
            "Refusing silent rerun.\n"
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


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    try:

        torch.use_deterministic_algorithms(
            True
        )

    except Exception:

        pass


def require_assets():

    required = [
        PROTOCOL,
        MODEL_PROTOCOL,
        SCALER_JSON,
        FEATURE_JSON,

        TRAIN_ROOT / "LSTM_base.npy",
        TRAIN_ROOT / "S.npy",
        TRAIN_ROOT / "Y.npy",
        TRAIN_ROOT / "Y_mask.npy",

        VALID_ROOT / "LSTM_base.npy",
        VALID_ROOT / "S.npy",
        VALID_ROOT / "Y.npy",
        VALID_ROOT / "Y_mask.npy",
    ]

    missing = [
        str(p)
        for p in required
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing required frozen assets:\n"
            + "\n".join(
                missing
            )
        )


# ==========================================================================================
# Dataset
# ==========================================================================================


def load_split(
    root: Path,
    expected_n: int,
):

    L = np.load(
        root / "LSTM_base.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    S = np.load(
        root / "S.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    Y = np.load(
        root / "Y.npy",
        allow_pickle=False,
    ).astype(
        np.float32
    )

    M = np.load(
        root / "Y_mask.npy",
        allow_pickle=False,
    ).astype(
        np.uint8
    )

    if L.shape != (
        expected_n,
        TIMESTEPS,
        PLAIN_INPUT_DIM,
    ):

        raise RuntimeError(
            f"{root.name} LSTM shape changed: "
            f"{L.shape}"
        )

    if S.shape != (
        expected_n,
        TIMESTEPS,
        STATE_DIM,
    ):

        raise RuntimeError(
            f"{root.name} S shape changed: "
            f"{S.shape}"
        )

    if Y.shape != (
        expected_n,
        OUTPUT_DIM,
    ):

        raise RuntimeError(
            f"{root.name} Y shape changed: "
            f"{Y.shape}"
        )

    if M.shape != (
        expected_n,
        OUTPUT_DIM,
    ):

        raise RuntimeError(
            f"{root.name} Y_mask shape changed: "
            f"{M.shape}"
        )

    if not np.isfinite(L).all():

        raise RuntimeError(
            f"{root.name} LSTM contains nonfinite values."
        )

    if not np.isfinite(S).all():

        raise RuntimeError(
            f"{root.name} S contains nonfinite values."
        )

    valid = (
        M
        == 1
    )

    if not np.isfinite(
        Y[
            valid
        ]
    ).all():

        raise RuntimeError(
            f"{root.name} eligible labels contain nonfinite values."
        )

    return (
        L,
        S,
        Y,
        M,
    )


# ==========================================================================================
# Models
# ==========================================================================================


class PlainLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=PLAIN_INPUT_DIM,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=RECURRENT_DROPOUT,
        )

        self.head = nn.Linear(
            HIDDEN_SIZE,
            OUTPUT_DIM,
        )

    def forward(
        self,
        L,
        S=None,
    ):

        out, _ = self.lstm(
            L
        )

        h = out[
            :,
            -1,
            :,
        ]

        return self.head(
            h
        )


class ISLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.indicator_encoder = nn.Sequential(

            nn.Linear(
                STATE_PER_INDICATOR_DIM,
                STATE_INDICATOR_EMBED,
            ),

            nn.GELU(),
        )

        context_input_dim = (
            5
            * STATE_INDICATOR_EMBED
            + GLOBAL_STATE_DIM
        )

        self.context_encoder = nn.Sequential(

            nn.Linear(
                context_input_dim,
                STATE_CONTEXT_DIM,
            ),

            nn.GELU(),

            nn.Dropout(
                STATE_CONTEXT_DROPOUT
            ),
        )

        self.lstm = nn.LSTM(
            input_size=(
                PLAIN_INPUT_DIM
                + STATE_CONTEXT_DIM
            ),
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=RECURRENT_DROPOUT,
        )

        self.head = nn.Linear(
            HIDDEN_SIZE,
            OUTPUT_DIM,
        )

    def encode_state(
        self,
        S,
    ):

        b, t, f = S.shape

        if f != STATE_DIM:

            raise RuntimeError(
                f"Unexpected S dim: {f}"
            )

        per_indicator = S[
            :,
            :,
            :45,
        ].reshape(
            b,
            t,
            5,
            STATE_PER_INDICATOR_DIM,
        )

        globals_ = S[
            :,
            :,
            45:,
        ]

        emb = self.indicator_encoder(
            per_indicator
        )

        emb = emb.reshape(
            b,
            t,
            5
            * STATE_INDICATOR_EMBED,
        )

        context = self.context_encoder(

            torch.cat(
                [
                    emb,
                    globals_,
                ],
                dim=-1,
            )
        )

        return context

    def forward(
        self,
        L,
        S,
    ):

        context = self.encode_state(
            S
        )

        fused = torch.cat(
            [
                L,
                context,
            ],
            dim=-1,
        )

        out, _ = self.lstm(
            fused
        )

        h = out[
            :,
            -1,
            :,
        ]

        return self.head(
            h
        )


def build_model(model_name):

    if model_name == "PlainLSTM":

        return PlainLSTM().to(
            DEVICE
        )

    if model_name == "IS-LSTM":

        return ISLSTM().to(
            DEVICE
        )

    raise ValueError(
        model_name
    )


# ==========================================================================================
# Loss / evaluation
# ==========================================================================================


def masked_sse_count(
    pred,
    target,
    mask,
):

    valid = (
        (
            mask
            > 0.5
        )
        & torch.isfinite(
            target
        )
        & torch.isfinite(
            pred
        )
    )

    count = int(
        valid.sum().item()
    )

    if count == 0:

        return (
            None,
            0,
        )

    error = (
        pred[
            valid
        ]
        - target[
            valid
        ]
    )

    sse = torch.sum(
        error ** 2
    )

    return (
        sse,
        count,
    )


def evaluate_mse(
    model,
    L,
    S,
    Y,
    M,
):

    model.eval()

    total_sse = 0.0
    total_n = 0

    with torch.no_grad():

        for start in range(
            0,
            len(L),
            BATCH_SIZE,
        ):

            stop = min(
                len(L),
                start
                + BATCH_SIZE,
            )

            lb = torch.from_numpy(
                L[
                    start:stop
                ]
            ).to(
                DEVICE
            )

            sb = torch.from_numpy(
                S[
                    start:stop
                ]
            ).to(
                DEVICE
            )

            yb = torch.from_numpy(
                Y[
                    start:stop
                ]
            ).to(
                DEVICE
            )

            mb = torch.from_numpy(
                M[
                    start:stop
                ].astype(
                    np.float32
                )
            ).to(
                DEVICE
            )

            if isinstance(
                model,
                PlainLSTM,
            ):

                pred = model(
                    lb
                )

            else:

                pred = model(
                    lb,
                    sb,
                )

            sse, count = (
                masked_sse_count(
                    pred,
                    yb,
                    mb,
                )
            )

            if count:

                total_sse += float(
                    sse.item()
                )

                total_n += count

    if total_n == 0:

        raise RuntimeError(
            "Validation contains zero eligible labels."
        )

    return (
        total_sse
        / total_n
    )


@torch.no_grad()
def predict(
    model,
    L,
    S,
):

    model.eval()

    out = np.empty(
        (
            len(L),
            OUTPUT_DIM,
        ),
        dtype=np.float32,
    )

    for start in range(
        0,
        len(L),
        BATCH_SIZE,
    ):

        stop = min(
            len(L),
            start
            + BATCH_SIZE,
        )

        lb = torch.from_numpy(
            L[
                start:stop
            ]
        ).to(
            DEVICE
        )

        sb = torch.from_numpy(
            S[
                start:stop
            ]
        ).to(
            DEVICE
        )

        if isinstance(
            model,
            PlainLSTM,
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
            "Prediction contains nonfinite values."
        )

    return out


# ==========================================================================================
# Training
# ==========================================================================================


def train_one_seed(
    model_name,
    seed,
    train_data,
    valid_data,
):

    set_seed(
        seed
    )

    (
        train_L,
        train_S,
        train_Y,
        train_M,
    ) = train_data

    (
        valid_L,
        valid_S,
        valid_Y,
        valid_M,
    ) = valid_data

    model = build_model(
        model_name
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    dataset = TensorDataset(

        torch.from_numpy(
            train_L
        ),

        torch.from_numpy(
            train_S
        ),

        torch.from_numpy(
            train_Y
        ),

        torch.from_numpy(
            train_M.astype(
                np.float32
            )
        ),
    )

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )

    best_val = math.inf
    best_epoch = None
    best_state = None

    no_improvement = 0
    logs = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        total_sse = 0.0
        total_n = 0

        for (
            lb,
            sb,
            yb,
            mb,
        ) in loader:

            lb = lb.to(
                DEVICE
            )

            sb = sb.to(
                DEVICE
            )

            yb = yb.to(
                DEVICE
            )

            mb = mb.to(
                DEVICE
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            if model_name == "PlainLSTM":

                pred = model(
                    lb
                )

            else:

                pred = model(
                    lb,
                    sb,
                )

            sse, count = (
                masked_sse_count(
                    pred,
                    yb,
                    mb,
                )
            )

            if count == 0:

                continue

            loss = (
                sse
                / count
            )

            if not torch.isfinite(
                loss
            ):

                raise RuntimeError(
                    "Nonfinite training loss."
                )

            loss.backward()

            grad_norm = (
                torch.nn.utils
                .clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP,
                )
            )

            if not torch.isfinite(
                torch.as_tensor(
                    grad_norm
                )
            ):

                raise RuntimeError(
                    "Nonfinite gradient norm."
                )

            optimizer.step()

            total_sse += float(
                sse.detach().item()
            )

            total_n += count

        if total_n == 0:

            raise RuntimeError(
                "Training epoch has zero valid labels."
            )

        train_mse = (
            total_sse
            / total_n
        )

        valid_mse = evaluate_mse(
            model,
            valid_L,
            valid_S,
            valid_Y,
            valid_M,
        )

        improved = (
            valid_mse
            < best_val
            - MIN_IMPROVEMENT
        )

        logs.append(
            {
                "model":
                    model_name,

                "seed":
                    seed,

                "epoch":
                    epoch,

                "train_pooled_scaled_mse":
                    train_mse,

                "validation_pooled_scaled_mse":
                    valid_mse,

                "improved":
                    improved,
            }
        )

        print(
            f"  {model_name:<9} "
            f"seed={seed} "
            f"epoch={epoch:02d} "
            f"train={train_mse:.6f} "
            f"valid={valid_mse:.6f}"
            + (
                " *"
                if improved
                else ""
            )
        )

        if improved:

            best_val = valid_mse

            best_epoch = epoch

            best_state = {
                key:
                    value
                    .detach()
                    .cpu()
                    .clone()

                for key, value
                in model.state_dict().items()
            }

            no_improvement = 0

        else:

            no_improvement += 1

        if (
            no_improvement
            >= PATIENCE
        ):

            break

    if best_state is None:

        raise RuntimeError(
            "No best checkpoint captured."
        )

    model.load_state_dict(
        best_state,
        strict=True,
    )

    slug = (
        model_name
        .replace(
            "-",
            "_",
        )
        .lower()
    )

    checkpoint_path = (
        MODEL_ROOT
        / f"{slug}_seed{seed}_best.pt"
    )

    checkpoint = {
        "model":
            model_name,

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "best_validation_pooled_scaled_mse":
            best_val,

        "architecture": {

            "plain_input_dim":
                PLAIN_INPUT_DIM,

            "state_dim":
                STATE_DIM,

            "hidden_size":
                HIDDEN_SIZE,

            "num_layers":
                NUM_LAYERS,

            "recurrent_dropout":
                RECURRENT_DROPOUT,

            "state_indicator_embed":
                (
                    STATE_INDICATOR_EMBED
                    if model_name
                    == "IS-LSTM"
                    else None
                ),

            "state_context_dim":
                (
                    STATE_CONTEXT_DIM
                    if model_name
                    == "IS-LSTM"
                    else None
                ),

            "state_context_dropout":
                (
                    STATE_CONTEXT_DROPOUT
                    if model_name
                    == "IS-LSTM"
                    else None
                ),
        },

        "training": {

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "max_epochs":
                MAX_EPOCHS,

            "patience":
                PATIENCE,

            "grad_clip":
                GRAD_CLIP,
        },

        "model_state_dict":
            best_state,
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    pred = predict(
        model,
        valid_L,
        valid_S,
    )

    return (
        model,
        pred,
        checkpoint_path,
        best_epoch,
        best_val,
        logs,
    )


# ==========================================================================================
# Metrics
# ==========================================================================================


def scaled_metrics(
    pred,
    target,
    mask,
    model_name,
    seed,
    ensemble,
):

    rows = []

    for (
        j,
        horizon,
    ) in enumerate(
        HORIZONS
    ):

        valid = (
            (
                mask[
                    :,
                    j,
                ]
                == 1
            )
            & np.isfinite(
                target[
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

        yt = target[
            valid,
            j,
        ].astype(
            np.float64
        )

        yp = pred[
            valid,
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

        r2 = (
            1.0
            - ss_res
            / ss_tot

            if ss_tot
            > 0

            else np.nan
        )

        rows.append(
            {
                "model":
                    model_name,

                "seed":
                    seed,

                "ensemble":
                    ensemble,

                "horizon_hours":
                    horizon,

                "n":
                    int(
                        valid.sum()
                    ),

                "scaled_rmse":
                    rmse,

                "scaled_mae":
                    mae,

                "scaled_r2":
                    r2,
            }
        )

    return pd.DataFrame(
        rows
    )


# ==========================================================================================
# Self-test
# ==========================================================================================


def self_test():

    torch.manual_seed(
        2026
    )

    L = torch.randn(
        4,
        12,
        14,
    )

    S = torch.randn(
        4,
        12,
        51,
    )

    a = PlainLSTM()(
        L
    )

    b = ISLSTM()(
        L,
        S,
    )

    if a.shape != (
        4,
        3,
    ):

        raise RuntimeError(
            "PlainLSTM self-test failed."
        )

    if b.shape != (
        4,
        3,
    ):

        raise RuntimeError(
            "IS-LSTM self-test failed."
        )

    print(
        "Stage4C-6A helper self-test: PASS"
    )

    print(
        "PlainLSTM input = 14"
    )

    print(
        "IS-LSTM fused input = 30"
    )

    print(
        "seeds =",
        SEEDS,
    )

    print(
        "FINAL_EXTERNAL_EVALUATION access = FALSE"
    )


# ==========================================================================================
# Main
# ==========================================================================================


def main():

    args = parse_args()

    if args.self_test:

        self_test()
        return

    require_assets()

    prepare_outputs(
        args.overwrite
    )

    load_json(
        PROTOCOL
    )

    load_json(
        MODEL_PROTOCOL
    )

    scalers = load_json(
        SCALER_JSON
    )

    load_json(
        FEATURE_JSON
    )

    if (
        scalers.get(
            "fit_split"
        )
        != "TRAIN"
    ):

        raise RuntimeError(
            "Scaler contract changed."
        )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage4C-6A: "
        "FROZEN USGS SECONDARY LSTM FAMILY"
    )

    print(
        "=" * 120
    )

    print(
        "models                         =",
        MODELS,
    )

    print(
        "seeds                          =",
        SEEDS,
    )

    print(
        "TRAIN/VALID only               = TRUE"
    )

    print(
        "FINAL_EXTERNAL_EVALUATION read = FALSE"
    )

    print(
        "hyperparameter search          = FALSE"
    )

    print(
        "architecture search            = FALSE"
    )

    print(
        "device                         =",
        DEVICE,
    )

    print()

    print(
        "[1/5] Loading TRAIN and VALIDATION tensors..."
    )

    train_data = load_split(
        TRAIN_ROOT,
        EXPECTED_TRAIN,
    )

    valid_data = load_split(
        VALID_ROOT,
        EXPECTED_VALID,
    )

    train_mask = (
        train_data[
            3
        ]
        .sum(
            axis=0
        )
        .astype(
            np.int64
        )
    )

    valid_mask = (
        valid_data[
            3
        ]
        .sum(
            axis=0
        )
        .astype(
            np.int64
        )
    )

    if not np.array_equal(
        train_mask,
        EXPECTED_TRAIN_MASK,
    ):

        raise RuntimeError(
            "TRAIN mask totals changed: "
            f"{train_mask.tolist()}"
        )

    if not np.array_equal(
        valid_mask,
        EXPECTED_VALID_MASK,
    ):

        raise RuntimeError(
            "VALID mask totals changed: "
            f"{valid_mask.tolist()}"
        )

    print(
        "TRAIN LSTM/S =",
        train_data[
            0
        ].shape,
        train_data[
            1
        ].shape,
    )

    print(
        "VALID LSTM/S =",
        valid_data[
            0
        ].shape,
        valid_data[
            1
        ].shape,
    )

    print(
        "TRAIN masks =",
        train_mask.tolist(),
    )

    print(
        "VALID masks =",
        valid_mask.tolist(),
    )

    print()

    print(
        "[2/5] Training six frozen checkpoints..."
    )

    registry_rows = []
    log_rows = []
    seed_metric_frames = []

    predictions = {}

    for model_name in MODELS:

        for seed in SEEDS:

            (
                model,
                pred,
                checkpoint_path,
                best_epoch,
                best_val,
                logs,
            ) = train_one_seed(
                model_name,
                seed,
                train_data,
                valid_data,
            )

            predictions[
                (
                    model_name,
                    seed,
                )
            ] = pred

            log_rows.extend(
                logs
            )

            seed_metric_frames.append(
                scaled_metrics(
                    pred,
                    valid_data[
                        2
                    ],
                    valid_data[
                        3
                    ],
                    model_name,
                    seed,
                    False,
                )
            )

            registry_rows.append(
                {
                    "model":
                        model_name,

                    "seed":
                        seed,

                    "best_epoch":
                        best_epoch,

                    "best_validation_pooled_scaled_mse":
                        best_val,

                    "checkpoint_path":
                        str(
                            checkpoint_path
                        ),

                    "sha256":
                        sha256_file(
                            checkpoint_path
                        ),

                    "trainable_parameters":
                        int(
                            sum(
                                p.numel()

                                for p
                                in model.parameters()

                                if p.requires_grad
                            )
                        ),
                }
            )

    pd.DataFrame(
        log_rows
    ).to_csv(
        TRAINING_LOG_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    seed_metrics = pd.concat(
        seed_metric_frames,
        ignore_index=True,
    )

    seed_metrics.to_csv(
        SEED_METRICS_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "[3/5] Building 3-seed VALIDATION ensembles..."
    )

    ensemble_frames = []
    macro_rows = []

    for model_name in MODELS:

        ensemble_pred = np.mean(
            np.stack(
                [
                    predictions[
                        (
                            model_name,
                            seed,
                        )
                    ]

                    for seed
                    in SEEDS
                ],
                axis=0,
            ),
            axis=0,
        ).astype(
            np.float32
        )

        metrics = scaled_metrics(
            ensemble_pred,
            valid_data[
                2
            ],
            valid_data[
                3
            ],
            model_name,
            None,
            True,
        )

        ensemble_frames.append(
            metrics
        )

        macro_rows.append(
            {
                "model":
                    model_name,

                "macro_scaled_rmse":
                    float(
                        metrics[
                            "scaled_rmse"
                        ].mean()
                    ),

                "macro_scaled_mae":
                    float(
                        metrics[
                            "scaled_mae"
                        ].mean()
                    ),

                "mean_scaled_r2":
                    float(
                        metrics[
                            "scaled_r2"
                        ].mean()
                    ),

                "seed_count":
                    3,
            }
        )

    ensemble_metrics = pd.concat(
        ensemble_frames,
        ignore_index=True,
    )

    macro_summary = pd.DataFrame(
        macro_rows
    )

    ensemble_metrics.to_csv(
        ENSEMBLE_METRICS_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    macro_summary.to_csv(
        MACRO_SUMMARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "[4/5] Hard validation and checkpoint freeze..."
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
        "train_rows_1080",
        len(
            train_data[
                0
            ]
        )
        == EXPECTED_TRAIN,
    )

    add(
        "valid_rows_360",
        len(
            valid_data[
                0
            ]
        )
        == EXPECTED_VALID,
    )

    add(
        "train_mask_totals_exact",
        np.array_equal(
            train_mask,
            EXPECTED_TRAIN_MASK,
        ),
    )

    add(
        "valid_mask_totals_exact",
        np.array_equal(
            valid_mask,
            EXPECTED_VALID_MASK,
        ),
    )

    add(
        "six_checkpoints",
        len(
            registry_rows
        )
        == 6,
    )

    add(
        "final_external_evaluation_read_false",
        True,
    )

    add(
        "hyperparameter_search_false",
        True,
    )

    add(
        "architecture_search_false",
        True,
    )

    add(
        "scaler_refit_false",
        True,
    )

    add(
        "all_validation_predictions_finite",
        all(
            np.isfinite(
                pred
            ).all()

            for pred
            in predictions.values()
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

    registry = {
        "program":
            "EMS-V2 Stage4C-6A",

        "version":
            "v1",

        "status":
            (
                "FROZEN_SECONDARY_LSTM_PAIR_CHECKPOINTS"
                if hard_pass
                else "HARD_VALIDATION_FAILED"
            ),

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "models":
            MODELS,

        "seeds":
            SEEDS,

        "final_external_evaluation_read":
            False,

        "hyperparameter_search":
            False,

        "architecture_search":
            False,

        "registry":
            registry_rows,
    }

    REGISTRY_OUT.write_text(
        json.dumps(
            registry,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    run_info = {
        "program":
            "EMS-V2 Stage4C-6A",

        "version":
            "v1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "hard_validation_pass":
            hard_pass,

        "scientific_role":
            (
                "frozen external secondary-family "
                "TRAIN/VALID fitting"
            ),

        "split_access": {
            "train":
                True,

            "validation":
                True,

            "final_external_evaluation":
                False,
        },

        "model_fitting":
            True,

        "hyperparameter_search":
            False,

        "architecture_search":
            False,

        "site_filtering":
            False,

        "scaler_refit":
            False,

        "fixed_training_contract": {

            "hidden_size":
                HIDDEN_SIZE,

            "num_layers":
                NUM_LAYERS,

            "batch_size":
                BATCH_SIZE,

            "max_epochs":
                MAX_EPOCHS,

            "patience":
                PATIENCE,

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "grad_clip":
                GRAD_CLIP,

            "seeds":
                SEEDS,
        },
    }

    RUN_INFO_OUT.write_text(
        json.dumps(
            run_info,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "[5/5] Final report"
    )

    print()

    print(
        "=" * 120
    )

    print(
        "Stage4C-6A RESULT"
    )

    print(
        "=" * 120
    )

    print(
        "hard_validation_pass =",
        hard_pass,
    )

    print(
        "FINAL_EXTERNAL_EVALUATION read = False"
    )

    print()

    print(
        "VALIDATION 3-SEED ENSEMBLE"
    )

    print(
        ensemble_metrics[
            [
                "model",
                "horizon_hours",
                "n",
                "scaled_rmse",
                "scaled_mae",
                "scaled_r2",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "VALIDATION MACRO SUMMARY"
    )

    print(
        macro_summary.to_string(
            index=False
        )
    )

    print()

    print(
        "FROZEN CHECKPOINTS"
    )

    print(
        pd.DataFrame(
            registry_rows
        )[
            [
                "model",
                "seed",
                "best_epoch",
                "best_validation_pooled_scaled_mse",
                "trainable_parameters",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "Registry =",
        REGISTRY_OUT,
    )

    print(
        "Run info =",
        RUN_INFO_OUT,
    )

    print(
        "=" * 120
    )

    if not hard_pass:

        raise RuntimeError(
            "Stage4C-6A HARD VALIDATION FAILED. "
            "Do not proceed to FINAL secondary-family evaluation."
        )


if __name__ == "__main__":

    main()
