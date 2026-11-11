from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
import argparse, hashlib, importlib.util, json, shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch

ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

STAGE6A_SOURCE = _ems_code_root() / 'A RE/python/EMS_V2/04c6a_train_usgs_secondary_lstm_pair.py'
REGISTRY_JSON = _ems_work_root() / 'A RE/data/models/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/frozen_checkpoint_registry_v1.json'
RUN_INFO_6A = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_pair_v1/run_info_v1.json'
SCALER_JSON = _ems_work_root() / 'A RE/data/configs/EMS_V2/stage4c_usgs_tensor_scalers_v1.json'

FINAL_ROOT = (
    _ems_work_root() / 'A RE/data/processed/EMS_V2/stage4c_usgs_matched_tensors_v1/final_external_evaluation'
)

OUT_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1'
PRED_ROOT = _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1'

HORIZON_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/final_nominal_horizon_metrics_v1.csv'
MACRO_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/final_nominal_macro_summary_v1.csv'
STATION_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/station_sufficient_statistics_v1.parquet'
BOOT_DRAWS_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/paired_station_cluster_bootstrap_draws_v1.parquet'
BOOT_SUMMARY_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/paired_station_cluster_bootstrap_summary_v1.csv'
PRED_OUT = _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/final_nominal_predictions_v1.parquet'
HARD_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/hard_validation_v1.csv'
MANIFEST_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_final_nominal_v1/manifest_v1.json'

MODELS = ["PlainLSTM", "IS-LSTM"]
SEEDS = [2026, 2027, 2028]
HORIZONS = [4, 12, 24]

EXPECTED_ROWS = 1440
EXPECTED_SITES = 12
EXPECTED_MASK = np.array([1426, 1332, 1191], dtype=np.int64)

BOOT_REPS = 5000
BOOT_SEED = 2026
BATCH_SIZE = 512


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def load_json(p: Path) -> dict[str, Any]:
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def sha256(p: Path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()

    with p.open("rb") as f:
        while True:
            b = f.read(chunk)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def imp(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    m = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        m
    )

    return m


def rm(p: Path):
    if p.is_dir():
        shutil.rmtree(p)

    elif p.exists():
        p.unlink()


def prepare(overwrite):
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
            "Stage4C-6B outputs already exist:\n"
            + "\n".join(
                map(
                    str,
                    existing,
                )
            )
        )

    if overwrite:
        for p in owned:
            rm(p)

    for p in owned:
        p.mkdir(
            parents=True,
            exist_ok=True,
        )


def validate_upstream():
    req = [
        STAGE6A_SOURCE,
        REGISTRY_JSON,
        RUN_INFO_6A,
        SCALER_JSON,

        FINAL_ROOT / "LSTM_base.npy",
        FINAL_ROOT / "S.npy",
        FINAL_ROOT / "Y_raw.npy",
        FINAL_ROOT / "Y_mask.npy",
        FINAL_ROOT / "metadata.parquet",
    ]

    missing = [
        str(p)
        for p in req
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing frozen upstream asset(s):\n"
            + "\n".join(
                missing
            )
        )

    reg = load_json(
        REGISTRY_JSON
    )

    run = load_json(
        RUN_INFO_6A
    )

    scalers = load_json(
        SCALER_JSON
    )

    if (
        reg.get("status")
        != "FROZEN_SECONDARY_LSTM_PAIR_CHECKPOINTS"
    ):
        raise RuntimeError(
            "Stage4C-6A registry is not frozen."
        )

    if (
        reg.get(
            "final_external_evaluation_read"
        )
        is not False
    ):
        raise RuntimeError(
            "Stage4C-6A registry reports FINAL access."
        )

    if (
        run.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Stage4C-6A hard validation did not pass."
        )

    if (
        run.get(
            "split_access",
            {},
        ).get(
            "final_external_evaluation"
        )
        is not False
    ):
        raise RuntimeError(
            "Stage4C-6A run info reports FINAL access."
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

    rows = reg.get(
        "registry",
        [],
    )

    expected = {
        (
            m,
            s,
        )
        for m in MODELS
        for s in SEEDS
    }

    observed = {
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
        )
        for r in rows
    }

    if observed != expected:
        raise RuntimeError(
            f"Checkpoint set mismatch: {observed}"
        )

    for r in rows:
        p = Path(
            str(
                r[
                    "checkpoint_path"
                ]
            )
        )

        if not p.exists():
            raise FileNotFoundError(
                p
            )

        if (
            sha256(
                p
            )
            != str(
                r[
                    "sha256"
                ]
            )
        ):
            raise RuntimeError(
                "Checkpoint hash changed: "
                f"{r['model']} "
                f"seed={r['seed']}"
            )

    return (
        reg,
        run,
        scalers,
    )


def load_final():
    d = {
        "L":
            np.load(
                FINAL_ROOT
                / "LSTM_base.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "S":
            np.load(
                FINAL_ROOT
                / "S.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "Y_raw":
            np.load(
                FINAL_ROOT
                / "Y_raw.npy",
                allow_pickle=False,
            ).astype(
                np.float32
            ),

        "Y_mask":
            np.load(
                FINAL_ROOT
                / "Y_mask.npy",
                allow_pickle=False,
            ).astype(
                np.uint8
            ),

        "meta":
            pd.read_parquet(
                FINAL_ROOT
                / "metadata.parquet"
            ).reset_index(
                drop=True
            ),
    }

    if d["L"].shape != (
        EXPECTED_ROWS,
        12,
        14,
    ):
        raise RuntimeError(
            f"LSTM_base shape {d['L'].shape}"
        )

    if d["S"].shape != (
        EXPECTED_ROWS,
        12,
        51,
    ):
        raise RuntimeError(
            f"S shape {d['S'].shape}"
        )

    if d["Y_raw"].shape != (
        EXPECTED_ROWS,
        3,
    ):
        raise RuntimeError(
            f"Y_raw shape {d['Y_raw'].shape}"
        )

    if d["Y_mask"].shape != (
        EXPECTED_ROWS,
        3,
    ):
        raise RuntimeError(
            f"Y_mask shape {d['Y_mask'].shape}"
        )

    if len(
        d[
            "meta"
        ]
    ) != EXPECTED_ROWS:
        raise RuntimeError(
            "FINAL metadata row count changed."
        )

    if (
        not np.isfinite(
            d[
                "L"
            ]
        ).all()
        or not np.isfinite(
            d[
                "S"
            ]
        ).all()
    ):
        raise RuntimeError(
            "Nonfinite FINAL inputs."
        )

    masks = (
        d[
            "Y_mask"
        ]
        .sum(
            axis=0
        )
        .astype(
            np.int64
        )
    )

    if not np.array_equal(
        masks,
        EXPECTED_MASK,
    ):
        raise RuntimeError(
            "FINAL masks changed: "
            f"{masks.tolist()}"
        )

    if (
        d[
            "meta"
        ][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique()
        != EXPECTED_SITES
    ):
        raise RuntimeError(
            "FINAL station count changed."
        )

    return d


def load_models(
    stage6a,
    reg,
):
    mp = {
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

        for r in reg[
            "registry"
        ]
    }

    out = {}

    for model_name in MODELS:
        out[
            model_name
        ] = []

        for seed in SEEDS:
            r = mp[
                (
                    model_name,
                    seed,
                )
            ]

            ckpt = torch.load(
                r[
                    "checkpoint_path"
                ],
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
                    "Checkpoint identity mismatch: "
                    f"{model_name}/{seed}"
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

            out[
                model_name
            ].append(
                model
            )

    return out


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
            len(L),
            3,
        ),
        dtype=np.float32,
    )

    for a in range(
        0,
        len(L),
        BATCH_SIZE,
    ):
        b = min(
            len(L),
            a
            + BATCH_SIZE,
        )

        lb = torch.from_numpy(
            L[
                a:b
            ]
        ).to(
            stage6a.DEVICE
        )

        sb = torch.from_numpy(
            S[
                a:b
            ]
        ).to(
            stage6a.DEVICE
        )

        if model_name == "PlainLSTM":
            y = model(
                lb
            )

        else:
            y = model(
                lb,
                sb,
            )

        out[
            a:b
        ] = (
            y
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
            f"{model_name}: "
            "nonfinite prediction."
        )

    return out


def predict_ensemble(
    stage6a,
    models,
    model_name,
    L,
    S,
):
    p = [
        predict_one(
            stage6a,
            m,
            model_name,
            L,
            S,
        )
        for m in models
    ]

    return np.mean(
        np.stack(
            p
        ),
        axis=0,
    ).astype(
        np.float32
    )


def inverse(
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
        sc = label_scalers[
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
                sc[
                    "std"
                ]
            )
            + float(
                sc[
                    "mean"
                ]
            )
        )

    return out


def metrics(
    model_name,
    y,
    mask,
    pred,
    label_scalers,
):
    rows = []

    for j, h in enumerate(
        HORIZONS
    ):
        ok = (
            (
                mask[
                    :,
                    j,
                ]
                == 1
            )
            & np.isfinite(
                y[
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

        yt = y[
            ok,
            j,
        ].astype(
            float
        )

        yp = pred[
            ok,
            j,
        ].astype(
            float
        )

        e = yp - yt

        rmse = float(
            np.sqrt(
                np.mean(
                    e ** 2
                )
            )
        )

        ss_res = float(
            np.sum(
                e ** 2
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

                "horizon_hours":
                    h,

                "n":
                    int(
                        ok.sum()
                    ),

                "mae_raw":
                    float(
                        np.mean(
                            np.abs(
                                e
                            )
                        )
                    ),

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
                            e
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def station_stats(
    meta,
    y,
    mask,
    pred_map,
):
    sites = (
        meta[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .to_numpy()
    )

    rows = []

    for model_name in MODELS:
        pred = pred_map[
            model_name
        ]

        for site in sorted(
            set(
                sites
            )
        ):
            sm = (
                sites
                == site
            )

            for j, h in enumerate(
                HORIZONS
            ):
                ok = (
                    sm
                    & (
                        mask[
                            :,
                            j,
                        ]
                        == 1
                    )
                    & np.isfinite(
                        y[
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

                e = (
                    pred[
                        ok,
                        j,
                    ].astype(
                        float
                    )
                    - y[
                        ok,
                        j,
                    ].astype(
                        float
                    )
                )

                rows.append(
                    {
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
                                    e ** 2
                                )
                            ),
                    }
                )

    return pd.DataFrame(
        rows
    )


def bootstrap(
    stats,
    label_scalers,
):
    sites = sorted(
        stats[
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .unique()
    )

    si = {
        s:
            i
        for i, s
        in enumerate(
            sites
        )
    }

    mi = {
        m:
            i
        for i, m
        in enumerate(
            MODELS
        )
    }

    hi = {
        h:
            i
        for i, h
        in enumerate(
            HORIZONS
        )
    }

    sse = np.zeros(
        (
            len(
                sites
            ),
            2,
            3,
        )
    )

    n = np.zeros(
        (
            len(
                sites
            ),
            2,
            3,
        ),
        dtype=np.int64,
    )

    for r in stats.itertuples(
        index=False
    ):
        i = si[
            str(
                r.monitoring_location_id
            )
        ]

        m = mi[
            str(
                r.model
            )
        ]

        h = hi[
            int(
                r.horizon_hours
            )
        ]

        sse[
            i,
            m,
            h,
        ] = float(
            r.sse_raw
        )

        n[
            i,
            m,
            h,
        ] = int(
            r.n
        )

    std = np.array(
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
        ]
    )

    rng = np.random.default_rng(
        BOOT_SEED
    )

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

    rows = []

    for rep, idx in enumerate(
        draws,
        1,
    ):
        macro = {}

        for model_name in MODELS:
            m = mi[
                model_name
            ]

            ss = sse[
                idx,
                m,
                :,
            ].sum(
                axis=0
            )

            nn = n[
                idx,
                m,
                :,
            ].sum(
                axis=0
            )

            rmse = np.sqrt(
                np.divide(
                    ss,
                    nn,
                    out=np.full(
                        3,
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
                    / std
                )
            )

        rows.append(
            {
                "bootstrap_rep":
                    rep,

                "plain_lstm_macro_nrmse":
                    macro[
                        "PlainLSTM"
                    ],

                "is_lstm_macro_nrmse":
                    macro[
                        "IS-LSTM"
                    ],

                "is_minus_plain_macro_nrmse":
                    (
                        macro[
                            "IS-LSTM"
                        ]
                        - macro[
                            "PlainLSTM"
                        ]
                    ),
            }
        )

    draws_df = pd.DataFrame(
        rows
    )

    summary = []

    for q in [
        "plain_lstm_macro_nrmse",
        "is_lstm_macro_nrmse",
        "is_minus_plain_macro_nrmse",
    ]:
        a = draws_df[
            q
        ].to_numpy(
            float
        )

        lo, hi = np.quantile(
            a,
            [
                0.025,
                0.975,
            ],
        )

        summary.append(
            {
                "quantity":
                    q,

                "bootstrap_mean":
                    float(
                        a.mean()
                    ),

                "bootstrap_median":
                    float(
                        np.median(
                            a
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
                    BOOT_REPS,

                "bootstrap_seed":
                    BOOT_SEED,

                "cluster_unit":
                    "monitoring_location_id",

                "paired_between_models":
                    True,
            }
        )

    return (
        draws_df,
        pd.DataFrame(
            summary
        ),
    )


def self_test():
    assert MODELS == [
        "PlainLSTM",
        "IS-LSTM",
    ]

    assert SEEDS == [
        2026,
        2027,
        2028,
    ]

    assert EXPECTED_ROWS == 1440
    assert BOOT_REPS == 5000

    print(
        "Stage4C-6B helper self-test: PASS"
    )

    print(
        "models =",
        MODELS,
    )

    print(
        "seeds =",
        SEEDS,
    )

    print(
        "FINAL rows =",
        EXPECTED_ROWS,
    )

    print(
        "model fitting = False"
    )

    print(
        "checkpoint selection = False"
    )

    print(
        "scaler refit = False"
    )


def main():
    a = args()

    if a.self_test:
        self_test()
        return

    (
        reg,
        run6a,
        scalers,
    ) = validate_upstream()

    prepare(
        a.overwrite
    )

    stage6a = imp(
        STAGE6A_SOURCE,
        "ems_v2_stage4c6a_frozen_helpers",
    )

    label_scalers = scalers[
        "do_label_scalers_by_horizon"
    ]

    print(
        "=" * 120
    )

    print(
        "EMS-V2 Stage4C-6B: "
        "FROZEN USGS SECONDARY LSTM "
        "FINAL NOMINAL ONE-SHOT"
    )

    print(
        "=" * 120
    )

    print(
        "model fitting/checkpoint selection/"
        "hyperparameter search/scaler refit/"
        "site filtering = FALSE"
    )

    print(
        "FINAL_EXTERNAL_EVALUATION = OPENED NOW"
    )

    print(
        "device =",
        stage6a.DEVICE,
    )

    print(
        "[1/6] Loading frozen FINAL tensors..."
    )

    final = load_final()

    print(
        "FINAL rows =",
        len(
            final[
                "L"
            ]
        ),
    )

    print(
        "sites =",
        final[
            "meta"
        ][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique(),
    )

    print(
        "label masks =",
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
        "[2/6] Loading six frozen Stage4C-6A checkpoints..."
    )

    models = load_models(
        stage6a,
        reg,
    )

    pred_z = {}
    pred_raw = {}

    for model_name in MODELS:
        pred_z[
            model_name
        ] = predict_ensemble(
            stage6a,
            models[
                model_name
            ],
            model_name,
            final[
                "L"
            ],
            final[
                "S"
            ],
        )

        pred_raw[
            model_name
        ] = inverse(
            pred_z[
                model_name
            ],
            label_scalers,
        )

    print(
        "[3/6] Computing FINAL metrics..."
    )

    hdf = pd.concat(
        [
            metrics(
                model_name,
                final[
                    "Y_raw"
                ],
                final[
                    "Y_mask"
                ],
                pred_raw[
                    model_name
                ],
                label_scalers,
            )
            for model_name in MODELS
        ],
        ignore_index=True,
    )

    hdf.to_csv(
        HORIZON_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    macro = (
        hdf
        .groupby(
            "model",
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

    plain = float(
        macro.loc[
            macro[
                "model"
            ]
            == "PlainLSTM",
            "macro_nrmse_train_std",
        ].iloc[
            0
        ]
    )

    isl = float(
        macro.loc[
            macro[
                "model"
            ]
            == "IS-LSTM",
            "macro_nrmse_train_std",
        ].iloc[
            0
        ]
    )

    macro[
        "is_minus_plain_macro_nrmse"
    ] = (
        isl
        - plain
    )

    macro.to_csv(
        MACRO_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "[4/6] Writing prediction audit..."
    )

    pdf = final[
        "meta"
    ][
        [
            "sample_id",
            "monitoring_location_id",
            "window",
            "origin_time",
        ]
    ].copy()

    for j, h in enumerate(
        HORIZONS
    ):
        pdf[
            f"y_true_do_{h}h_raw"
        ] = final[
            "Y_raw"
        ][
            :,
            j,
        ]

        pdf[
            f"Y_mask_{h}h"
        ] = final[
            "Y_mask"
        ][
            :,
            j,
        ]

        pdf[
            f"plain_lstm_ensemble_do_{h}h_scaled"
        ] = pred_z[
            "PlainLSTM"
        ][
            :,
            j,
        ]

        pdf[
            f"is_lstm_ensemble_do_{h}h_scaled"
        ] = pred_z[
            "IS-LSTM"
        ][
            :,
            j,
        ]

        pdf[
            f"plain_lstm_ensemble_do_{h}h_raw"
        ] = pred_raw[
            "PlainLSTM"
        ][
            :,
            j,
        ]

        pdf[
            f"is_lstm_ensemble_do_{h}h_raw"
        ] = pred_raw[
            "IS-LSTM"
        ][
            :,
            j,
        ]

    pdf.to_parquet(
        PRED_OUT,
        index=False,
    )

    print(
        "[5/6] Paired station-cluster bootstrap..."
    )

    sdf = station_stats(
        final[
            "meta"
        ],
        final[
            "Y_raw"
        ],
        final[
            "Y_mask"
        ],
        pred_raw,
    )

    sdf.to_parquet(
        STATION_OUT,
        index=False,
    )

    (
        bdraw,
        bsum,
    ) = bootstrap(
        sdf,
        label_scalers,
    )

    bdraw.to_parquet(
        BOOT_DRAWS_OUT,
        index=False,
    )

    bsum.to_csv(
        BOOT_SUMMARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    contrast = bsum.loc[
        bsum[
            "quantity"
        ]
        == "is_minus_plain_macro_nrmse"
    ].iloc[
        0
    ]

    lo = float(
        contrast[
            "ci_lower"
        ]
    )

    hi = float(
        contrast[
            "ci_upper"
        ]
    )

    print(
        "[6/6] Hard validation and manifest..."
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
        "stage4c6a_pass",
        run6a.get(
            "hard_validation_pass"
        )
        is True,
    )

    add(
        "stage4c6a_final_read_false",
        run6a.get(
            "split_access",
            {},
        ).get(
            "final_external_evaluation"
        )
        is False,
    )

    add(
        "final_rows_1440",
        len(
            final[
                "L"
            ]
        )
        == EXPECTED_ROWS,
    )

    add(
        "formal_sites_12",
        final[
            "meta"
        ][
            "monitoring_location_id"
        ]
        .astype(
            str
        )
        .nunique()
        == EXPECTED_SITES,
    )

    add(
        "final_masks_exact",
        np.array_equal(
            final[
                "Y_mask"
            ]
            .sum(
                axis=0
            )
            .astype(
                np.int64
            ),
            EXPECTED_MASK,
        ),
    )

    add(
        "six_frozen_checkpoints",
        sum(
            len(
                v
            )
            for v in models.values()
        )
        == 6,
    )

    add(
        "all_predictions_finite",
        all(
            np.isfinite(
                v
            ).all()
            for v in pred_z.values()
        ),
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
        "bootstrap_5000",
        bdraw[
            "bootstrap_rep"
        ].nunique()
        == BOOT_REPS,
    )

    hard = pd.DataFrame(
        checks
    )

    hard_pass = bool(
        hard[
            "pass"
        ].all()
    )

    hard.to_csv(
        HARD_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    outputs = [
        HORIZON_OUT,
        MACRO_OUT,
        STATION_OUT,
        BOOT_DRAWS_OUT,
        BOOT_SUMMARY_OUT,
        PRED_OUT,
        HARD_OUT,
    ]

    manifest = {
        "program":
            "EMS-V2 Stage4C-6B",

        "version":
            "v1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            (
                "PASS_FROZEN_FINAL_NOMINAL"
                if hard_pass
                else "HARD_VALIDATION_FAILED"
            ),

        "hard_validation_pass":
            hard_pass,

        "scientific_role":
            (
                "one-shot FINAL nominal evaluation "
                "of frozen secondary LSTM family"
            ),

        "models":
            MODELS,

        "seeds":
            SEEDS,

        "final_external_evaluation_opened":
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

        "primary_metric":
            "macro_nrmse_train_std",

        "primary_contrast":
            "IS-LSTM - PlainLSTM",

        "primary_contrast_point":
            isl
            - plain,

        "primary_contrast_station_cluster_bootstrap_95ci":
            [
                lo,
                hi,
            ],

        "bootstrap_contract": {
            "cluster_unit":
                "monitoring_location_id",

            "repetitions":
                BOOT_REPS,

            "seed":
                BOOT_SEED,

            "paired_between_models":
                True,

            "confidence_interval":
                "percentile 95%",
        },

        "upstream_hashes": {
            "stage4c6a_source":
                sha256(
                    STAGE6A_SOURCE
                ),

            "stage4c6a_registry":
                sha256(
                    REGISTRY_JSON
                ),

            "stage4c6a_run_info":
                sha256(
                    RUN_INFO_6A
                ),

            "scaler_json":
                sha256(
                    SCALER_JSON
                ),

            "final_lstm_base":
                sha256(
                    FINAL_ROOT
                    / "LSTM_base.npy"
                ),

            "final_S":
                sha256(
                    FINAL_ROOT
                    / "S.npy"
                ),

            "final_Y_raw":
                sha256(
                    FINAL_ROOT
                    / "Y_raw.npy"
                ),

            "final_Y_mask":
                sha256(
                    FINAL_ROOT
                    / "Y_mask.npy"
                ),

            "final_metadata":
                sha256(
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
                    sha256(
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

    print()
    print(
        "=" * 120
    )
    print(
        "Stage4C-6B RESULT"
    )
    print(
        "=" * 120
    )

    print(
        "hard_validation_pass =",
        hard_pass,
    )

    print(
        "FINAL rows =",
        len(
            final[
                "L"
            ]
        ),
    )

    print(
        "formal sites =",
        EXPECTED_SITES,
    )

    print(
        "model fitting = False"
    )

    print(
        "scaler refit = False"
    )

    print()
    print(
        "FINAL HORIZON METRICS"
    )

    print(
        hdf[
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
        macro.to_string(
            index=False
        )
    )

    print()
    print(
        "PRIMARY PAIRED CONTRAST"
    )

    print(
        f"IS-LSTM - PlainLSTM macro NRMSE = "
        f"{isl - plain:+.6f}"
    )

    print(
        "station-cluster bootstrap 95% CI = "
        f"[{lo:+.6f}, {hi:+.6f}]"
    )

    print()
    print(
        "Predictions =",
        PRED_OUT,
    )

    print(
        "Manifest =",
        MANIFEST_OUT,
    )

    print(
        "=" * 120
    )

    if not hard_pass:
        raise RuntimeError(
            "Stage4C-6B HARD VALIDATION FAILED."
        )


if __name__ == "__main__":
    main()