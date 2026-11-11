# -*- coding: utf-8 -*-

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import ast
import hashlib
import json
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.format import open_memmap


VERSION = "ems_v2_stage1d_frozen_fullval_replay_v1.0_2026-10-19"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
ARE = _ems_work_root() / 'A RE'

SEEDS = [2026, 2027, 2028]   # random seeds, NOT calendar years
N = 3_251_500
PRED_TOL = 1e-5

TASKS = [
    f"{target}__{h}h"
    for target in [
        "dissolved_oxygen",
        "ammonia_nitrogen",
        "total_phosphorus",
        "permanganate_index",
        "total_nitrogen",
    ]
    for h in [4, 12, 24]
]


# =============================================================================
# Historical exact source scripts
# =============================================================================

P21_SCRIPT = (
    _ems_code_root() / 'data/python/21F_train_grud_formal_3seeds.py'
)

P23_SCRIPT = (
    _ems_code_root() / 'data/python/23C_train_cis_grud_3seeds.py'
)


# =============================================================================
# Full-validation tensors
# =============================================================================

STAGE_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay'
)

GRUD_FULL = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation'
)

CIS_FULL_S = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'
)

STAGE1B_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/manifest.json'
)

STAGE1C_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/manifest.json'
)

FULL_META = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
)


# =============================================================================
# Historical Program21
# =============================================================================

P21_ROOT = (
    _ems_work_root() / 'data/interim/program21/grud_formal'
)

P21_FROZEN = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_frozen_config.json'
)

P21_OLD_VAL = (
    _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation'
)

P21_OLD_META = (
    _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation/metadata.parquet'
)

P21_OUTPUT = (
    _ems_work_root() / 'data/outputs/program21/grud_formal'
)

P21_CKPT = (
    _ems_work_root() / 'data/outputs/program21/grud_formal/checkpoints'
)

P21_OLD_PRED = (
    _ems_work_root() / 'data/outputs/program21/grud_formal/validation_predictions'
)


# =============================================================================
# Historical Program23
# =============================================================================

P23_ROOT = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud'
)

P23_PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)

P23_OLD_S = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation/S.npy'
)

P23_OUTPUT = (
    _ems_work_root() / 'data/outputs/program23/state_aware_grud'
)

P23_CKPT = (
    _ems_work_root() / 'data/outputs/program23/state_aware_grud/checkpoints'
)

P23_OLD_PRED = (
    _ems_work_root() / 'data/outputs/program23/state_aware_grud/validation_predictions'
)


# =============================================================================
# New outputs
# =============================================================================

OUT = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage1d_grud_cis_full_validation'
)

METRIC_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1d_grud_cis_full_validation_metrics.xlsx'
)

AUDIT_OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1d_grud_cis_full_validation'
)

PROGRESS = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1d_grud_cis_full_validation/progress.json'
)

MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1d_grud_cis_full_validation/manifest.json'
)


# =============================================================================
# Helpers
# =============================================================================

def load_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_json(path, obj):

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


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for b in iter(
            lambda:
            f.read(
                8 * 1024 * 1024
            ),
            b"",
        ):

            h.update(b)

    return h.hexdigest()


def qpath(path):

    return (
        str(path)
        .replace("\\", "/")
        .replace("'", "''")
    )


def safe_remove(path):

    if path.is_dir():

        shutil.rmtree(
            path,
            ignore_errors=True,
        )

    elif path.exists():

        path.unlink()


def require(paths):

    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing required assets:\n"
            +
            "\n".join(
                missing
            )
        )


# =============================================================================
# Extract EXACT class definition from historical source script
# =============================================================================

def extract_class(
    source_path,
    class_name,
    extra_namespace=None,
):

    source = source_path.read_text(
        encoding="utf-8"
    )

    tree = ast.parse(
        source,
        filename=str(source_path),
    )

    node = None

    for x in tree.body:

        if (
            isinstance(
                x,
                ast.ClassDef,
            )
            and
            x.name == class_name
        ):

            node = x
            break

    if node is None:

        raise RuntimeError(
            f"Class {class_name} "
            f"not found in {source_path}"
        )

    module = ast.Module(
        body=[
            node
        ],
        type_ignores=[],
    )

    ast.fix_missing_locations(
        module
    )

    namespace = {
        "torch":
            torch,

        "nn":
            nn,
    }

    if extra_namespace:

        namespace.update(
            extra_namespace
        )

    exec(
        compile(
            module,
            filename=str(source_path),
            mode="exec",
        ),
        namespace,
    )

    return namespace[
        class_name
    ]


# =============================================================================
# Historical/new prediction paths
# =============================================================================

def old_pred_path(
    model,
    seed,
):

    if model == "GRU-D":

        return (
            P21_OLD_PRED
            /
            f"grud_validation_predictions_seed{seed}.npy"
        )

    return (
        P23_OLD_PRED
        /
        f"cis_grud_validation_predictions_seed{seed}.npy"
    )


def new_pred_path(
    model,
    seed,
):

    prefix = (
        "grud"
        if model == "GRU-D"
        else "cis_grud"
    )

    return (
        OUT
        /
        f"{prefix}_full_validation_seed{seed}.npy"
    )


def ensemble_path(
    model,
):

    prefix = (
        "grud"
        if model == "GRU-D"
        else "cis_grud"
    )

    return (
        OUT
        /
        f"{prefix}_full_validation_ensemble.npy"
    )


# =============================================================================
# Build frozen models
# =============================================================================

def build_models(
    device,
):

    GRUD = extract_class(
        P21_SCRIPT,
        "GRUD",
    )

    CISGRUD = extract_class(
        P23_SCRIPT,
        "CISGRUD",
        {
            "EXPECTED_INDICATORS":
                9,
        },
    )

    p21 = load_json(
        P21_FROZEN
    )

    p23 = load_json(
        P23_PROTOCOL
    )

    cfg21 = p21[
        "model_config"
    ]

    cfg23 = p23[
        "training_config"
    ]

    arch23 = p23[
        "architecture"
    ]

    seeds21 = [
        int(x)
        for x in p21[
            "formal_seed_policy"
        ]
    ]

    seeds23 = [
        int(x)
        for x in cfg23[
            "seeds"
        ]
    ]

    if seeds21 != SEEDS:

        raise RuntimeError(
            f"Program21 seeds changed: "
            f"{seeds21}"
        )

    if seeds23 != SEEDS:

        raise RuntimeError(
            f"Program23 seeds changed: "
            f"{seeds23}"
        )

    models = {
        "GRU-D":
            {},

        "CIS-GRU-D":
            {},
    }

    checkpoint_paths = []

    for seed in SEEDS:

        g_path = (
            P21_CKPT
            /
            f"grud_seed{seed}_best.pt"
        )

        c_path = (
            P23_CKPT
            /
            f"cis_grud_seed{seed}_best.pt"
        )

        require(
            [
                g_path,
                c_path,
            ]
        )

        # -----------------------------
        # GRU-D
        # -----------------------------

        g = GRUD(
            input_size=int(
                cfg21[
                    "input_size"
                ]
            ),

            hidden_size=int(
                cfg21[
                    "hidden_size"
                ]
            ),

            output_size=int(
                cfg21[
                    "output_size"
                ]
            ),

            dropout=float(
                cfg21[
                    "dropout"
                ]
            ),
        ).to(
            device
        )

        gp = torch.load(
            g_path,
            map_location=device,
            weights_only=False,
        )

        if int(
            gp.get(
                "seed",
                -1,
            )
        ) != seed:

            raise RuntimeError(
                f"GRU-D checkpoint "
                f"seed mismatch: {seed}"
            )

        g.load_state_dict(
            gp[
                "model_state_dict"
            ],
            strict=True,
        )

        g.eval()

        # -----------------------------
        # CIS-GRU-D
        # -----------------------------

        c = CISGRUD(
            input_size=9,

            hidden_size=int(
                cfg23[
                    "hidden_size"
                ]
            ),

            output_size=15,

            dropout=float(
                cfg23[
                    "dropout"
                ]
            ),

            per_indicator_state_dim=int(
                arch23[
                    "state_indicator_encoder"
                ][
                    "input_dim"
                ]
            ),

            state_indicator_embed_dim=int(
                arch23[
                    "state_indicator_encoder"
                ][
                    "output_dim"
                ]
            ),

            global_state_dim=6,

            state_context_dim=int(
                arch23[
                    "state_context_encoder"
                ][
                    "output_dim"
                ]
            ),
        ).to(
            device
        )

        cp = torch.load(
            c_path,
            map_location=device,
            weights_only=False,
        )

        if int(
            cp.get(
                "seed",
                -1,
            )
        ) != seed:

            raise RuntimeError(
                f"CIS-GRU-D checkpoint "
                f"seed mismatch: {seed}"
            )

        c.load_state_dict(
            cp[
                "model_state_dict"
            ],
            strict=True,
        )

        c.eval()

        models[
            "GRU-D"
        ][seed] = g

        models[
            "CIS-GRU-D"
        ][seed] = c

        checkpoint_paths.extend(
            [
                g_path,
                c_path,
            ]
        )

    return (
        models,
        p21,
        p23,
        checkpoint_paths,
    )


# =============================================================================
# Tensor helpers
# =============================================================================

def to_tensor(
    x,
    device,
):

    return torch.from_numpy(
        np.array(
            x,
            dtype=np.float32,
            copy=True,
        )
    ).to(
        device
    )


@torch.inference_mode()
def infer_block(
    models,
    X,
    M,
    D,
    X0,
    S,
    start,
    stop,
    device,
):

    x = to_tensor(
        X[
            start:stop
        ],
        device,
    )

    m = to_tensor(
        M[
            start:stop
        ],
        device,
    )

    d = to_tensor(
        D[
            start:stop
        ],
        device,
    )

    x0 = to_tensor(
        X0[
            start:stop
        ],
        device,
    )

    s = to_tensor(
        S[
            start:stop
        ],
        device,
    )

    output = {
        "GRU-D":
            {},

        "CIS-GRU-D":
            {},
    }

    for seed in SEEDS:

        output[
            "GRU-D"
        ][seed] = (
            models[
                "GRU-D"
            ][seed](
                x,
                m,
                d,
                x0,
            )
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        output[
            "CIS-GRU-D"
        ][seed] = (
            models[
                "CIS-GRU-D"
            ][seed](
                x,
                m,
                d,
                s,
                x0,
            )
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

    return output


# =============================================================================
# Historical 120k preflight
# =============================================================================

def legacy_preflight(
    models,
    device,
    batch_size,
):

    print(
        "[1] Historical 120k "
        "checkpoint replay preflight"
    )

    X = np.load(
        P21_OLD_VAL
        / "X.npy",
        mmap_mode="r",
    )

    M = np.load(
        P21_OLD_VAL
        / "M.npy",
        mmap_mode="r",
    )

    D = np.load(
        P21_OLD_VAL
        / "Delta.npy",
        mmap_mode="r",
    )

    X0 = np.load(
        P21_OLD_VAL
        / "X_last0.npy",
        mmap_mode="r",
    )

    S = np.load(
        P23_OLD_S,
        mmap_mode="r",
    )

    n = int(
        X.shape[0]
    )

    if n != 120_000:

        raise RuntimeError(
            f"Historical row count "
            f"changed: {n}"
        )

    refs = {}

    for model in [
        "GRU-D",
        "CIS-GRU-D",
    ]:

        refs[
            model
        ] = {}

        for seed in SEEDS:

            path = old_pred_path(
                model,
                seed,
            )

            require(
                [
                    path
                ]
            )

            refs[
                model
            ][seed] = np.load(
                path,
                mmap_mode="r",
            )

    max_diff = {
        model:
            {
                seed:
                    0.0
                for seed in SEEDS
            }
        for model in refs
    }

    exact = {
        model:
            {
                seed:
                    True
                for seed in SEEDS
            }
        for model in refs
    }

    for start in range(
        0,
        n,
        batch_size,
    ):

        stop = min(
            n,
            start
            +
            batch_size,
        )

        pred = infer_block(
            models,
            X,
            M,
            D,
            X0,
            S,
            start,
            stop,
            device,
        )

        for model in refs:

            for seed in SEEDS:

                a = pred[
                    model
                ][seed]

                b = np.asarray(
                    refs[
                        model
                    ][seed][
                        start:stop
                    ]
                )

                exact[
                    model
                ][seed] &= bool(
                    np.array_equal(
                        a,
                        b,
                    )
                )

                diff = float(
                    np.max(
                        np.abs(
                            a.astype(
                                np.float64
                            )
                            -
                            b.astype(
                                np.float64
                            )
                        )
                    )
                )

                max_diff[
                    model
                ][seed] = max(
                    max_diff[
                        model
                    ][seed],
                    diff,
                )

    rows = []

    for model in refs:

        for seed in SEEDS:

            passed = (
                max_diff[
                    model
                ][seed]
                <=
                PRED_TOL
            )

            print(
                f"    {model:<10} "
                f"seed={seed} "
                f"exact="
                f"{exact[model][seed]} "
                f"max_abs_diff="
                f"{max_diff[model][seed]:.3e} "
                f"PASS={passed}"
            )

            rows.append(
                {
                    "stage":
                        "legacy_preflight",

                    "model":
                        model,

                    "seed":
                        seed,

                    "exact_equal":
                        exact[
                            model
                        ][seed],

                    "max_abs_diff":
                        max_diff[
                            model
                        ][seed],

                    "within_tolerance":
                        passed,
                }
            )

    df = pd.DataFrame(
        rows
    )

    if not bool(
        df[
            "within_tolerance"
        ].all()
    ):

        raise RuntimeError(
            "Historical checkpoint "
            "replay failed."
        )

    return df


# =============================================================================
# Full inference
# =============================================================================

def allocate_predictions(
    resume,
):

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = {}

    for model in [
        "GRU-D",
        "CIS-GRU-D",
    ]:

        out[
            model
        ] = {}

        for seed in SEEDS:

            path = new_pred_path(
                model,
                seed,
            )

            if resume:

                require(
                    [
                        path
                    ]
                )

                arr = np.load(
                    path,
                    mmap_mode="r+",
                )

            else:

                if path.exists():

                    raise FileExistsError(
                        f"Prediction already "
                        f"exists:\n{path}"
                    )

                arr = open_memmap(
                    path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(
                        N,
                        15,
                    ),
                )

            if (
                arr.shape
                !=
                (
                    N,
                    15,
                )
            ):

                raise RuntimeError(
                    f"Prediction shape "
                    f"error: {path}"
                )

            out[
                model
            ][seed] = arr

    return out


def full_replay(
    models,
    device,
    batch_size,
    resume,
):

    X = np.load(
        GRUD_FULL
        / "X.npy",
        mmap_mode="r",
    )

    M = np.load(
        GRUD_FULL
        / "M.npy",
        mmap_mode="r",
    )

    D = np.load(
        GRUD_FULL
        / "Delta.npy",
        mmap_mode="r",
    )

    X0 = np.load(
        GRUD_FULL
        / "X_last0.npy",
        mmap_mode="r",
    )

    S = np.load(
        CIS_FULL_S,
        mmap_mode="r",
    )

    shapes = {
        "X":
            X.shape,

        "M":
            M.shape,

        "Delta":
            D.shape,

        "X_last0":
            X0.shape,

        "S":
            S.shape,
    }

    expected = {
        "X":
            (
                N,
                12,
                9,
            ),

        "M":
            (
                N,
                12,
                9,
            ),

        "Delta":
            (
                N,
                12,
                9,
            ),

        "X_last0":
            (
                N,
                9,
            ),

        "S":
            (
                N,
                12,
                87,
            ),
    }

    if shapes != expected:

        raise RuntimeError(
            f"Full tensor shapes "
            f"changed:\n{shapes}"
        )

    predictions = (
        allocate_predictions(
            resume
        )
    )

    if resume:

        progress = load_json(
            PROGRESS
        )

        start_row = int(
            progress.get(
                "completed_rows",
                0,
            )
        )

    else:

        progress = {
            "version":
                VERSION,

            "completed_rows":
                0,

            "model_training":
                False,

            "hyperparameter_search":
                False,

            "2024_read":
                False,

            "2025_read":
                False,
        }

        start_row = 0

    print()

    print(
        "[2] Full-validation replay"
    )

    print(
        f"    start row  = "
        f"{start_row:,}"
    )

    print(
        f"    batch size = "
        f"{batch_size:,}"
    )

    t0 = time.perf_counter()

    batch_no = 0

    for start in range(
        start_row,
        N,
        batch_size,
    ):

        stop = min(
            N,
            start
            +
            batch_size,
        )

        pred = infer_block(
            models,
            X,
            M,
            D,
            X0,
            S,
            start,
            stop,
            device,
        )

        for model in predictions:

            for seed in SEEDS:

                predictions[
                    model
                ][seed][
                    start:stop
                ] = pred[
                    model
                ][seed]

        batch_no += 1

        if (
            batch_no % 20 == 0
            or
            stop == N
        ):

            for model in predictions:

                for seed in SEEDS:

                    predictions[
                        model
                    ][seed].flush()

            progress[
                "completed_rows"
            ] = int(
                stop
            )

            progress[
                "last_update"
            ] = (
                pd.Timestamp.now()
                .isoformat()
            )

            write_json(
                PROGRESS,
                progress,
            )

        if (
            batch_no % 50 == 0
            or
            stop == N
        ):

            elapsed = (
                time.perf_counter()
                -
                t0
            )

            processed = (
                stop
                -
                start_row
            )

            rate = (
                processed
                /
                max(
                    elapsed,
                    1e-9,
                )
            )

            eta = (
                N
                -
                stop
            ) / max(
                rate,
                1e-9,
            )

            print(
                f"    rows="
                f"{stop:,}/{N:,} "
                f"({100*stop/N:.1f}%) "
                f"elapsed="
                f"{elapsed/60:.1f} min "
                f"ETA="
                f"{eta/60:.1f} min"
            )

    return predictions


# =============================================================================
# Ensembles
# =============================================================================

def make_ensembles(
    predictions,
):

    ensembles = {}

    for model in [
        "GRU-D",
        "CIS-GRU-D",
    ]:

        path = ensemble_path(
            model
        )

        if path.exists():

            path.unlink()

        out = open_memmap(
            path,
            mode="w+",
            dtype=np.float32,
            shape=(
                N,
                15,
            ),
        )

        for start in range(
            0,
            N,
            50_000,
        ):

            stop = min(
                N,
                start
                +
                50_000,
            )

            tmp = np.zeros(
                (
                    stop
                    -
                    start,
                    15,
                ),
                dtype=np.float64,
            )

            for seed in SEEDS:

                tmp += np.asarray(
                    predictions[
                        model
                    ][seed][
                        start:stop
                    ],
                    dtype=np.float64,
                )

            out[
                start:stop
            ] = (
                tmp / 3.0
            ).astype(
                np.float32
            )

        out.flush()

        ensembles[
            model
        ] = out

    return ensembles


# =============================================================================
# Legacy subset mapping and post-full check
# =============================================================================

def legacy_mapping():

    con = duckdb.connect()

    try:

        df = con.execute(
            f"""
            WITH old_meta AS (

                SELECT

                    row_number()
                    OVER () - 1
                        AS old_row,

                    sample_id

                FROM read_parquet(
                    '{qpath(P21_OLD_META)}'
                )

            )

            SELECT

                o.old_row,

                n.tensor_row
                    AS new_row

            FROM old_meta AS o

            LEFT JOIN read_parquet(
                '{qpath(FULL_META)}'
            ) AS n

            USING(sample_id)

            ORDER BY
                o.old_row
            """
        ).fetchdf()

    finally:

        con.close()

    if (
        len(df) != 120_000
        or
        df[
            "new_row"
        ].isna().any()
    ):

        raise RuntimeError(
            "Legacy/full mapping failed."
        )

    # Extra audit: historical 120k rows must map one-to-one
    # onto 120k unique rows in the full cohort.
    new_rows = df[
        "new_row"
    ].to_numpy(
        dtype=np.int64
    )

    if (
        len(
            np.unique(
                new_rows
            )
        )
        != 120_000
    ):

        raise RuntimeError(
            "Legacy/full mapping is not one-to-one."
        )

    if (
        np.any(
            new_rows < 0
        )
        or
        np.any(
            new_rows >= N
        )
    ):

        raise RuntimeError(
            "Legacy/full mapping contains "
            "out-of-range tensor rows."
        )

    return new_rows


def post_full_check(
    predictions,
):

    rows = []

    mapping = legacy_mapping()

    print()

    print(
        "[3] Post-full legacy "
        "prediction check"
    )

    for model in predictions:

        for seed in SEEDS:

            old = np.load(
                old_pred_path(
                    model,
                    seed,
                ),
                mmap_mode="r",
            )

            new = np.asarray(
                predictions[
                    model
                ][seed][
                    mapping
                ]
            )

            exact = bool(
                np.array_equal(
                    old,
                    new,
                )
            )

            max_diff = float(
                np.max(
                    np.abs(
                        old.astype(
                            np.float64
                        )
                        -
                        new.astype(
                            np.float64
                        )
                    )
                )
            )

            passed = (
                max_diff
                <=
                PRED_TOL
            )

            print(
                f"    {model:<10} "
                f"seed={seed} "
                f"exact={exact} "
                f"max_abs_diff="
                f"{max_diff:.3e} "
                f"PASS={passed}"
            )

            rows.append(
                {
                    "stage":
                        "post_full_subset",

                    "model":
                        model,

                    "seed":
                        seed,

                    "exact_equal":
                        exact,

                    "max_abs_diff":
                        max_diff,

                    "within_tolerance":
                        passed,
                }
            )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Metrics
# =============================================================================

def task_metrics(
    label,
    pred,
    Y,
    YM,
):

    n = np.zeros(
        15,
        dtype=np.int64,
    )

    abs_sum = np.zeros(
        15,
        dtype=np.float64,
    )

    sq_sum = np.zeros(
        15,
        dtype=np.float64,
    )

    y_sum = np.zeros(
        15,
        dtype=np.float64,
    )

    y2_sum = np.zeros(
        15,
        dtype=np.float64,
    )

    for start in range(
        0,
        N,
        100_000,
    ):

        stop = min(
            N,
            start
            +
            100_000,
        )

        y = np.asarray(
            Y[
                start:stop
            ],
            dtype=np.float64,
        )

        m = np.asarray(
            YM[
                start:stop
            ]
        )

        p = np.asarray(
            pred[
                start:stop
            ],
            dtype=np.float64,
        )

        for j in range(
            15
        ):

            valid = (
                (m[:, j] == 1)
                &
                np.isfinite(
                    y[:, j]
                )
                &
                np.isfinite(
                    p[:, j]
                )
            )

            yy = y[
                valid,
                j,
            ]

            pp = p[
                valid,
                j,
            ]

            if len(
                yy
            ) == 0:

                continue

            error = (
                pp
                -
                yy
            )

            n[j] += len(
                yy
            )

            abs_sum[j] += float(
                np.sum(
                    np.abs(
                        error
                    )
                )
            )

            sq_sum[j] += float(
                np.sum(
                    error
                    *
                    error
                )
            )

            y_sum[j] += float(
                np.sum(
                    yy
                )
            )

            y2_sum[j] += float(
                np.sum(
                    yy
                    *
                    yy
                )
            )

    rows = []

    for j, task in enumerate(
        TASKS
    ):

        if n[j] == 0:

            mae = rmse = r2 = np.nan

        else:

            mae = float(
                abs_sum[j]
                /
                n[j]
            )

            rmse = float(
                np.sqrt(
                    sq_sum[j]
                    /
                    n[j]
                )
            )

            sst = (
                y2_sum[j]
                -
                (
                    y_sum[j]
                    *
                    y_sum[j]
                    /
                    n[j]
                )
            )

            r2 = (
                float(
                    1.0
                    -
                    sq_sum[j]
                    /
                    sst
                )
                if sst > 0
                else np.nan
            )

        rows.append(
            {
                "model":
                    label,

                "task":
                    task,

                "n":
                    int(
                        n[j]
                    ),

                "scaled_mae":
                    mae,

                "scaled_rmse":
                    rmse,

                "scaled_r2":
                    r2,

                "sse":
                    float(
                        sq_sum[j]
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Main
# =============================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.resume
        and
        args.overwrite
    ):

        raise ValueError(
            "Use --resume OR --overwrite."
        )

    require(
        [
            P21_SCRIPT,
            P23_SCRIPT,
            P21_FROZEN,
            P23_PROTOCOL,
            STAGE1B_MANIFEST,
            STAGE1C_MANIFEST,
            FULL_META,
            CIS_FULL_S,
            P21_OLD_META,
            P23_OLD_S,
        ]
    )

    b = load_json(
        STAGE1B_MANIFEST
    )

    c = load_json(
        STAGE1C_MANIFEST
    )

    if not b.get(
        "hard_validation_pass"
    ):

        raise RuntimeError(
            "Stage1B did not pass."
        )

    if not c.get(
        "hard_validation_pass"
    ):

        raise RuntimeError(
            "Stage1C did not pass."
        )

    if args.overwrite:

        safe_remove(
            OUT
        )

        safe_remove(
            AUDIT_OUT
        )

        safe_remove(
            METRIC_OUT
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUDIT_OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRIC_OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cpu"
    )

    torch.set_num_threads(
        max(
            1,
            args.threads,
        )
    )

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage1D - "
        "FROZEN GRU-D / CIS-GRU-D "
        "FULL 2023 VALIDATION REPLAY"
    )

    print(
        "=" * 120
    )

    print(
        f"device                = "
        f"{device}"
    )

    print(
        f"torch threads         = "
        f"{torch.get_num_threads()}"
    )

    print(
        f"full validation rows  = "
        f"{N:,}"
    )

    print(
        "seeds                 = "
        "2026 / 2027 / 2028 "
        "(random seeds)"
    )

    print(
        "training              = FALSE"
    )

    print(
        "hyperparameter search = FALSE"
    )

    print(
        "2024 read             = FALSE"
    )

    print(
        "2025 read             = FALSE"
    )

    models, p21, p23, ckpts = (
        build_models(
            device
        )
    )

    hashes_before = {
        str(p):
            sha256_file(
                p
            )
        for p in ckpts
    }

    frozen_batch = int(
        p21[
            "model_config"
        ][
            "batch_size"
        ]
    )

    if frozen_batch != int(
        p23[
            "training_config"
        ][
            "batch_size"
        ]
    ):

        raise RuntimeError(
            "Program21/23 batch "
            "contract differs."
        )

    # Historical model-definition/checkpoint preflight.
    preflight = legacy_preflight(
        models,
        device,
        frozen_batch,
    )

    # Full replay.
    predictions = full_replay(
        models,
        device,
        args.batch_size,
        args.resume,
    )

    print()

    print(
        "[2b] Building "
        "3-seed ensembles"
    )

    ensembles = make_ensembles(
        predictions
    )

    post = post_full_check(
        predictions
    )

    if not bool(
        post[
            "within_tolerance"
        ].all()
    ):

        raise RuntimeError(
            "Full replay does not reproduce "
            "historical 120k predictions "
            "within tolerance."
        )

    # Metrics.
    print()

    print(
        "[4] Computing "
        "full-validation metrics"
    )

    Y = np.load(
        GRUD_FULL
        / "Y.npy",
        mmap_mode="r",
    )

    YM = np.load(
        GRUD_FULL
        / "Y_mask.npy",
        mmap_mode="r",
    )

    metric_frames = []

    for model in [
        "GRU-D",
        "CIS-GRU-D",
    ]:

        for seed in SEEDS:

            metric_frames.append(
                task_metrics(
                    f"{model}_seed{seed}",
                    predictions[
                        model
                    ][seed],
                    Y,
                    YM,
                )
            )

        metric_frames.append(
            task_metrics(
                f"{model}_ensemble",
                ensembles[
                    model
                ],
                Y,
                YM,
            )
        )

    task_df = pd.concat(
        metric_frames,
        ignore_index=True,
    )

    summary_rows = []

    for model, g in task_df.groupby(
        "model",
        sort=False,
    ):

        summary_rows.append(
            {
                "model":
                    model,

                "macro_scaled_rmse":
                    float(
                        g[
                            "scaled_rmse"
                        ].mean()
                    ),

                "pooled_scaled_rmse":
                    float(
                        np.sqrt(
                            g[
                                "sse"
                            ].sum()
                            /
                            g[
                                "n"
                            ].sum()
                        )
                    ),
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    g_macro = float(
        summary_df.loc[
            summary_df[
                "model"
            ]
            ==
            "GRU-D_ensemble",
            "macro_scaled_rmse",
        ].iloc[0]
    )

    c_macro = float(
        summary_df.loc[
            summary_df[
                "model"
            ]
            ==
            "CIS-GRU-D_ensemble",
            "macro_scaled_rmse",
        ].iloc[0]
    )

    g_task = task_df[
        task_df[
            "model"
        ]
        ==
        "GRU-D_ensemble"
    ][
        [
            "task",
            "scaled_rmse",
        ]
    ].rename(
        columns={
            "scaled_rmse":
                "grud_rmse"
        }
    )

    c_task = task_df[
        task_df[
            "model"
        ]
        ==
        "CIS-GRU-D_ensemble"
    ][
        [
            "task",
            "scaled_rmse",
        ]
    ].rename(
        columns={
            "scaled_rmse":
                "cis_rmse"
        }
    )

    pair_df = g_task.merge(
        c_task,
        on="task",
        validate="one_to_one",
    )

    pair_df[
        "delta_cis_minus_grud"
    ] = (
        pair_df[
            "cis_rmse"
        ]
        -
        pair_df[
            "grud_rmse"
        ]
    )

    task_wins = int(
        (
            pair_df[
                "delta_cis_minus_grud"
            ]
            < 0
        ).sum()
    )

    relative = float(
        (
            g_macro
            -
            c_macro
        )
        /
        g_macro
    )

    primary_df = pd.DataFrame(
        [
            {
                "cohort":
                    "FULL_2023_VALIDATION",

                "n_samples":
                    N,

                "grud_macro_scaled_rmse":
                    g_macro,

                "cis_grud_macro_scaled_rmse":
                    c_macro,

                "delta_cis_minus_grud":
                    c_macro
                    -
                    g_macro,

                "relative_improvement_cis":
                    relative,

                "cis_task_wins_out_of_15":
                    task_wins,

                "selection_use":
                    (
                        "DESCRIPTIVE_FULL_COHORT_"
                        "REPLAY_ONLY"
                    ),
            }
        ]
    )

    hashes_after = {
        str(p):
            sha256_file(
                p
            )
        for p in ckpts
    }

    checkpoint_unchanged = (
        hashes_before
        ==
        hashes_after
    )

    checks = {
        "stage1b_pass":
            True,

        "stage1c_pass":
            True,

        "legacy_preflight_pass":
            bool(
                preflight[
                    "within_tolerance"
                ].all()
            ),

        "post_full_legacy_pass":
            bool(
                post[
                    "within_tolerance"
                ].all()
            ),

        "checkpoint_hashes_unchanged":
            checkpoint_unchanged,

        "prediction_rows_3251500":
            all(
                predictions[
                    model
                ][seed].shape
                ==
                (
                    N,
                    15,
                )
                for model
                in predictions
                for seed
                in SEEDS
            ),

        "ensemble_rows_3251500":
            all(
                ensembles[
                    model
                ].shape
                ==
                (
                    N,
                    15,
                )
                for model
                in ensembles
            ),

        "training_false":
            True,

        "hyperparameter_search_false":
            True,

        "architecture_search_false":
            True,

        "2024_read_false":
            True,

        "2025_read_false":
            True,
    }

    hard_pass = bool(
        all(
            checks.values()
        )
    )

    hard_df = pd.DataFrame(
        [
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
        ]
    )

    with pd.ExcelWriter(
        METRIC_OUT,
        engine="openpyxl",
    ) as writer:

        primary_df.to_excel(
            writer,
            sheet_name="PRIMARY_COMPARISON",
            index=False,
        )

        summary_df.to_excel(
            writer,
            sheet_name="MODEL_SUMMARY",
            index=False,
        )

        task_df.to_excel(
            writer,
            sheet_name="TASK_METRICS",
            index=False,
        )

        pair_df.to_excel(
            writer,
            sheet_name="PAIRED_15_TASKS",
            index=False,
        )

        pd.concat(
            [
                preflight,
                post,
            ],
            ignore_index=True,
        ).to_excel(
            writer,
            sheet_name="LEGACY_REPLAY",
            index=False,
        )

        hard_df.to_excel(
            writer,
            sheet_name="HARD_GATE",
            index=False,
        )

    manifest = {
        "version":
            VERSION,

        "primary_cohort":
            "FULL_2023_VALIDATION",

        "n_samples":
            N,

        "seeds":
            SEEDS,

        "model_source_scripts": {
            "GRU-D":
                str(
                    P21_SCRIPT
                ),

            "CIS-GRU-D":
                str(
                    P23_SCRIPT
                ),
        },

        "model_source_hashes": {
            "GRU-D":
                sha256_file(
                    P21_SCRIPT
                ),

            "CIS-GRU-D":
                sha256_file(
                    P23_SCRIPT
                ),
        },

        "checkpoint_hashes_before":
            hashes_before,

        "checkpoint_hashes_after":
            hashes_after,

        "checkpoint_hashes_unchanged":
            checkpoint_unchanged,

        "primary_comparison":
            primary_df.iloc[
                0
            ].to_dict(),

        "training":
            False,

        "hyperparameter_search":
            False,

        "architecture_search":
            False,

        "2024_read":
            False,

        "2025_read":
            False,

        "hard_validation_pass":
            hard_pass,
    }

    write_json(
        MANIFEST,
        manifest,
    )

    print()

    print(
        "=" * 120
    )

    print(
        "FULL-VALIDATION RESULT"
    )

    print(
        f"GRU-D macro RMSE     = "
        f"{g_macro:.9f}"
    )

    print(
        f"CIS-GRU-D macro RMSE = "
        f"{c_macro:.9f}"
    )

    print(
        f"Δ CIS-GRU-D - GRU-D  = "
        f"{c_macro-g_macro:+.9f}"
    )

    print(
        f"CIS relative change  = "
        f"{100*relative:+.4f}%"
    )

    print(
        f"CIS task wins        = "
        f"{task_wins}/15"
    )

    print()

    print(
        "HARD VALIDATION"
    )

    for k, v in checks.items():

        print(
            f"{k:<44}"
            f"{'PASS' if v else 'FAIL'}"
        )

    print()

    print(
        f"Stage1D hard_validation_pass = "
        f"{hard_pass}"
    )

    print(
        f"Metrics = "
        f"{METRIC_OUT}"
    )

    print(
        f"Manifest = "
        f"{MANIFEST}"
    )

    print(
        f"Predictions = "
        f"{OUT}"
    )

    print(
        "=" * 120
    )

    if not hard_pass:

        raise RuntimeError(
            "Stage1D hard validation failed."
        )


if __name__ == "__main__":

    main()
