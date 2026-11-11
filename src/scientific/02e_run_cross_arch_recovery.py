# -*- coding: utf-8 -*-
from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

"""EMS-V2 Stage2-2C: frozen cross-architecture recovery after partial-channel outage.

Scientific contract
-------------------
- Exact frozen 12 Program29/30 scenarios.
- Preceding outage = 24 h.
- Recovery elapsed r in [0, 4, 8, 12, 24, 48] h.
- r=0 for the four LSTM/TCN models is REUSED from Stage2-2B's authoritative
  24-h partial-channel outage station sufficient statistics (no duplicate inference).
- GRU-D / CIS-GRU-D recovery statistics are REUSED from legacy Program30C2.
- New inference is restricted to r>0 for PlainLSTM64 / IS-LSTM /
  PlainTCN64 / IS-TCN64, using Program30C1's frozen recovery operator.
- No training, refit, tuning, architecture search, full prediction dumps, or
  writes into legacy Program29/30 namespaces.
- Recovery is a separate descriptive reliability property and is excluded from
  the Stage3 primary stress-balanced model-selection score.
"""

import argparse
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


VERSION = "ems_v2_stage2_2c_cross_arch_recovery_v1.0_2026-10-20"

ARE = _ems_work_root() / 'A RE'       # ...\A RE
ROOT = _ems_work_root() / '.'                              # ...\SurfaceWater_Async_RiskWarning
LEGACY = _ems_work_root() / 'data'

STAGE2_PROTOCOL = (
    _ems_work_root() / 'A RE/data/configs/EMS_V2/02A_CROSS_ARCH_OBSERVATION_SHIFT_PROTOCOL.json'
)
STAGE2_0_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_0_cross_arch_protocol/manifest.json'
)
STAGE2_1_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_1_cross_arch_stress_operator_preflight/manifest.json'
)
STAGE2_2A_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2a_all_channel_outage/manifest.json'
)
STAGE2_2A_NEW_STATS = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2a_all_channel_outage/stage2_2a_new_models_station_sufficient_statistics.parquet'
)

STAGE2_2B_OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2b_partial_channel_outage'
)
STAGE2_2B_AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2b_partial_channel_outage'
)

P25_SOURCE = (
    _ems_code_root() / 'data/python/25B_run_frozen_contiguous_outage_evaluation.py'
)
P29_SOURCE = (
    _ems_code_root() / 'data/python/29C_run_partial_channel_outage.py'
)
P29C2_SOURCE = (
    _ems_code_root() / 'data/python/29C2_validate_partial_operator_equivalence.py'
)
P30C1_SOURCE = (
    _ems_code_root() / 'data/python/30C1_validate_recovery_operator_equivalence.py'
)
P30C2_SOURCE = (
    _ems_code_root() / 'data/python/30C2_run_recovery_from_outage.py'
)

P30C1_GATE = (
    _ems_work_root() / 'data/interim/audit/program30C1/program30C1_recovery_operator_equivalence_gate.json'
)

P30B_PROTOCOL = (
    _ems_work_root() / 'data/interim/audit/program30B/program30B_frozen_recovery_protocol.json'
)

EXPECTED_P25_SHA = (
    "f50249763dc9f224d6dfff43f656dc948bbbf762974c16941c5e16765356d4d0"
)
EXPECTED_P30C1_SHA = (
    "3e5101a9374f6c880b6ee7e50cb1761b6e8f986db634914a77af1a3294fc191f"
)

E3_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/01e3_replay_lstm_family_full_validation.py'
)
F1_SOURCE = (
    _ems_code_root() / 'A RE/python/EMS_V2/01f1_train_tcn_family.py'
)

E1_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/manifest.json'
)
E3_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e3_lstm_family_full_validation/manifest.json'
)
F2_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1f2_tcn_family_full_validation/manifest.json'
)

OUT = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2c_recovery'
)
AUDIT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2c_recovery'
)
DUCK_TEMP = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage2_2c_recovery/duckdb_temp'

SCENARIOS = [
    "S01", "S02", "S03", "S04", "S05",
    "S06", "S07", "S08", "S09",
    "G01", "G02", "G03",
]

PRECEDING_OUTAGE_HOURS = 24
RECOVERY_HOURS = [0, 4, 8, 12, 24, 48]
NEW_RECOVERY_HOURS = [4, 8, 12, 24, 48]
PRIMARY_RECOVERY_ENDPOINTS = [4, 24]
RETURN_THRESHOLDS = [0.05, 0.10, 0.20]

SEEDS = [2026, 2027, 2028]

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]

HORIZONS = [4, 12, 24]
TASKS = [
    f"{t}__{h}h"
    for t in TARGETS
    for h in HORIZONS
]

NEW_MODELS = [
    "PlainLSTM64",
    "IS-LSTM",
    "PlainTCN64",
    "IS-TCN64",
]

ALL_MODELS = [
    "GRU-D",
    "CIS-GRU-D",
] + NEW_MODELS

FAMILIES = {
    "GRU-D": ("GRU-D", "CIS-GRU-D"),
    "LSTM": ("PlainLSTM64", "IS-LSTM"),
    "TCN": ("PlainTCN64", "IS-TCN64"),
}


def qpath(p: Path) -> str:
    return (
        str(p)
        .replace("\\", "/")
        .replace("'", "''")
    )


def loadj(p: Path) -> dict[str, Any]:
    return json.loads(
        p.read_text(
            encoding="utf-8"
        )
    )


def dumpj(
    p: Path,
    obj: Any,
):
    p.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    p.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha256(
    p: Path,
    chunk: int = 8 * 1024 * 1024,
) -> str:
    h = hashlib.sha256()

    with p.open("rb") as f:
        for b in iter(
            lambda: f.read(chunk),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def require(paths):
    miss = [
        str(x)
        for x in paths
        if not Path(x).exists()
    ]

    if miss:
        raise FileNotFoundError(
            "Missing frozen assets:\n"
            + "\n".join(miss)
        )


def import_path(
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
            f"Cannot import {path}"
        )

    mod = (
        importlib.util
        .module_from_spec(spec)
    )

    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    return mod


def resolve_device(x: str):
    if x == "cpu":
        return torch.device("cpu")

    if x == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable"
            )

        return torch.device("cuda")

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def checkpoint_hashes(
    e3,
    f1,
):
    out = {}

    for seed in SEEDS:
        out[
            f"PlainLSTM64|{seed}"
        ] = sha256(
            e3.checkpoint_path(
                "plain_lstm64",
                seed,
            )
        )

        out[
            f"IS-LSTM|{seed}"
        ] = sha256(
            e3.checkpoint_path(
                "is_lstm",
                seed,
            )
        )

        out[
            f"PlainTCN64|{seed}"
        ] = sha256(
            f1.checkpoint_path(
                "plain_tcn64",
                seed,
            )
        )

        out[
            f"IS-TCN64|{seed}"
        ] = sha256(
            f1.checkpoint_path(
                "is_tcn64",
                seed,
            )
        )

    return out


def load_ensembles(
    e3,
    f1,
    device,
):
    ens = {
        m: []
        for m in NEW_MODELS
    }

    dev = str(device)

    for seed in SEEDS:
        ens[
            "PlainLSTM64"
        ].append(
            e3.instantiate_model(
                "plain_lstm64",
                e3.checkpoint_path(
                    "plain_lstm64",
                    seed,
                ),
                dev,
            )
        )

        ens[
            "IS-LSTM"
        ].append(
            e3.instantiate_model(
                "is_lstm",
                e3.checkpoint_path(
                    "is_lstm",
                    seed,
                ),
                dev,
            )
        )

        for kind, name in [
            (
                "plain_tcn64",
                "PlainTCN64",
            ),
            (
                "is_tcn64",
                "IS-TCN64",
            ),
        ]:
            cp = f1.checkpoint_path(
                kind,
                seed,
            )

            saved = (
                f1.torch_load_compat(
                    cp,
                    "cpu",
                )
            )

            model = (
                f1.make_model(
                    kind
                )
            )

            if (
                int(
                    saved.get(
                        "seed",
                        -1,
                    )
                )
                != seed
                or saved.get(
                    "model_kind"
                )
                != kind
            ):
                raise RuntimeError(
                    "TCN checkpoint "
                    f"identity mismatch: {cp}"
                )

            if (
                int(
                    saved.get(
                        "parameter_count",
                        -1,
                    )
                )
                != f1.EXPECTED_PARAMS[
                    kind
                ]
            ):
                raise RuntimeError(
                    "TCN parameter count "
                    f"mismatch: {cp}"
                )

            model.load_state_dict(
                saved[
                    "state_dict"
                ],
                strict=True,
            )

            model.to(device)
            model.eval()

            ens[name].append(
                model
            )

    return ens


@torch.no_grad()
def predict_ensemble(
    models,
    name,
    x22,
    s87,
    device,
    batch_size,
):
    total = np.zeros(
        (
            len(x22),
            15,
        ),
        dtype=np.float64,
    )

    for model in models:
        pred = np.empty(
            (
                len(x22),
                15,
            ),
            dtype=np.float32,
        )

        for a in range(
            0,
            len(x22),
            batch_size,
        ):
            b = min(
                a + batch_size,
                len(x22),
            )

            xb = torch.from_numpy(
                np.ascontiguousarray(
                    x22[a:b],
                    dtype=np.float32,
                )
            ).to(device)

            if name in {
                "IS-LSTM",
                "IS-TCN64",
            }:
                sb = torch.from_numpy(
                    np.ascontiguousarray(
                        s87[a:b],
                        dtype=np.float32,
                    )
                ).to(device)

                yh = model(
                    xb,
                    sb,
                )

            else:
                yh = model(
                    xb
                )

            pred[a:b] = (
                yh.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

        if not np.isfinite(
            pred
        ).all():
            raise RuntimeError(
                "Non-finite predictions: "
                f"{name}"
            )

        total += (
            pred.astype(
                np.float64
            )
        )

    return (
        total
        / len(models)
    ).astype(
        np.float32
    )


def stage2b_paths(
    sid: str,
):
    root = (
        STAGE2_2B_OUT
        / sid
    )

    audit = (
        STAGE2_2B_AUDIT
        / sid
    )

    return {
        "new_stats":
            root
            / (
                f"stage2_2b_{sid}_"
                "new_models_station_stats.parquet"
            ),

        "combined":
            root
            / (
                f"stage2_2b_{sid}_"
                "six_model_station_stats.parquet"
            ),

        "manifest":
            audit
            / "manifest.json",
    }


def scenario_paths(
    sid: str,
):
    root = (
        OUT
        / sid
    )

    audit = (
        AUDIT
        / sid
    )

    return {
        "root":
            root,

        "audit":
            audit,

        "batches":
            root
            / "batch_station_stats",

        "status":
            root
            / "batch_status",

        "new_stats":
            root
            / (
                f"stage2_2c_{sid}_"
                "new_models_station_stats.parquet"
            ),

        "combined":
            root
            / (
                f"stage2_2c_{sid}_"
                "six_model_recovery_station_stats.parquet"
            ),

        "metrics":
            root
            / (
                f"stage2_2c_{sid}_"
                "recovery_metrics.xlsx"
            ),

        "manifest":
            audit
            / "manifest.json",

        "validation":
            audit
            / "validation.xlsx",
    }


def batch_paths(
    paths,
    bn: int,
):
    return (
        paths[
            "batches"
        ]
        / (
            f"batch_{bn:03d}.parquet"
        ),

        paths[
            "status"
        ]
        / (
            f"batch_{bn:03d}.json"
        ),
    )


def family_contrasts(
    macro: pd.DataFrame,
) -> pd.DataFrame:
    out = []

    for fam, (
        base,
        info,
    ) in FAMILIES.items():

        aa = (
            macro[
                macro.model
                == base
            ][
                [
                    "recovery_hours",
                    "macro_nrmse",
                ]
            ]
            .rename(
                columns={
                    "macro_nrmse":
                        "base_macro_nrmse"
                }
            )
        )

        bb = (
            macro[
                macro.model
                == info
            ][
                [
                    "recovery_hours",
                    "macro_nrmse",
                ]
            ]
            .rename(
                columns={
                    "macro_nrmse":
                        "info_macro_nrmse"
                }
            )
        )

        z = aa.merge(
            bb,
            on="recovery_hours",
            validate="one_to_one",
        )

        z.insert(
            0,
            "family",
            fam,
        )

        z[
            "base_model"
        ] = base

        z[
            "information_state_model"
        ] = info

        z[
            "delta_info_minus_base"
        ] = (
            z.info_macro_nrmse
            - z.base_macro_nrmse
        )

        z[
            "relative_info_improvement_percent"
        ] = (
            (
                z.base_macro_nrmse
                - z.info_macro_nrmse
            )
            / z.base_macro_nrmse
            * 100.0
        )

        out.append(
            z
        )

    return pd.concat(
        out,
        ignore_index=True,
    )


def return_boundaries(
    macro: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for model, g in (
        macro.groupby(
            "model",
            sort=False,
        )
    ):
        g = g.sort_values(
            "recovery_hours"
        )

        for thr in (
            RETURN_THRESHOLDS
        ):
            ok = g[
                g[
                    "relative_degradation_vs_nominal"
                ]
                <= thr
            ]

            if len(ok):
                first = int(
                    ok.iloc[0]
                    .recovery_hours
                )

                status = (
                    "OBSERVED_GRID_RETURN"
                )

            else:
                first = np.nan

                status = (
                    "NOT_RETURNED_WITHIN_48H"
                )

            rows.append(
                {
                    "model":
                        model,

                    "threshold_relative_degradation":
                        thr,

                    "first_recovery_hours_meeting_threshold":
                        first,

                    "status":
                        status,

                    "no_decimal_interpolation":
                        True,
                }
            )

    return pd.DataFrame(
        rows
    )


def parse_args():
    ap = (
        argparse.ArgumentParser()
    )

    ap.add_argument(
        "--scenario",
        default="ALL",
        choices=[
            "ALL"
        ] + SCENARIOS,
    )

    ap.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    ap.add_argument(
        "--memory-limit",
        default="3GB",
    )

    ap.add_argument(
        "--device",
        choices=[
            "cpu",
            "cuda",
            "auto",
        ],
        default="auto",
    )

    ap.add_argument(
        "--station-batch-size",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--inference-batch-size",
        type=int,
        default=1024,
    )

    ap.add_argument(
        "--resume",
        action="store_true",
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
    )

    return ap.parse_args()


def main():
    a = parse_args()

    t_all = (
        time.perf_counter()
    )

    if (
        a.resume
        and a.overwrite
    ):
        raise ValueError(
            "Use --resume OR "
            "--overwrite, not both"
        )

    if (
        a.station_batch_size < 1
        or a.inference_batch_size < 1
    ):
        raise ValueError(
            "Batch sizes must be positive"
        )

    if (
        a.overwrite
        and a.scenario == "ALL"
    ):
        raise ValueError(
            "For safety, --overwrite "
            "requires a single --scenario"
        )

    selected = (
        SCENARIOS
        if a.scenario == "ALL"
        else [a.scenario]
    )

    device = (
        resolve_device(
            a.device
        )
    )

    torch.set_num_threads(
        max(
            1,
            a.threads,
        )
    )

    require(
        [
            STAGE2_PROTOCOL,
            STAGE2_0_MANIFEST,
            STAGE2_1_MANIFEST,
            STAGE2_2A_MANIFEST,
            STAGE2_2A_NEW_STATS,

            P25_SOURCE,
            P29_SOURCE,
            P29C2_SOURCE,
            P30C1_SOURCE,
            P30C2_SOURCE,
            P30C1_GATE,
            P30B_PROTOCOL,

            E3_SOURCE,
            F1_SOURCE,
            E1_MANIFEST,
            E3_MANIFEST,
            F2_MANIFEST,
        ]
    )

    p20 = loadj(
        STAGE2_0_MANIFEST
    )

    p21 = loadj(
        STAGE2_1_MANIFEST
    )

    p2a = loadj(
        STAGE2_2A_MANIFEST
    )

    if not all(
        x.get(
            "hard_validation_pass"
        ) is True
        for x in [
            p20,
            p21,
            p2a,
        ]
    ):
        raise RuntimeError(
            "A required prior EMS-V2 "
            "stage manifest did not PASS"
        )

    protocol = loadj(
        STAGE2_PROTOCOL
    )

    rp = protocol.get(
        "recovery",
        {},
    )

    if (
        int(
            rp.get(
                "preceding_outage_hours",
                -1,
            )
        )
        != PRECEDING_OUTAGE_HOURS
    ):
        raise RuntimeError(
            "Stage2 recovery preceding-"
            "outage contract changed"
        )

    if (
        list(
            map(
                int,
                rp.get(
                    "recovery_elapsed_hours",
                    [],
                ),
            )
        )
        != RECOVERY_HOURS
    ):
        raise RuntimeError(
            "Stage2 recovery grid changed"
        )

    if (
        list(
            map(
                int,
                rp.get(
                    "primary_recovery_endpoints_hours",
                    [],
                ),
            )
        )
        != PRIMARY_RECOVERY_ENDPOINTS
    ):
        raise RuntimeError(
            "Stage2 recovery primary "
            "endpoints changed"
        )

    if (
        sha256(
            P25_SOURCE
        )
        != EXPECTED_P25_SHA
    ):
        raise RuntimeError(
            "Frozen Program25B "
            "source hash changed"
        )

    if (
        sha256(
            P30C1_SOURCE
        )
        != EXPECTED_P30C1_SHA
    ):
        raise RuntimeError(
            "Frozen Program30C1 "
            "source hash changed"
        )

    c1gate = loadj(
        P30C1_GATE
    )

    if (
        c1gate.get(
            "status"
        )
        != (
            "PROGRAM30C1_"
            "RECOVERY_OPERATOR_"
            "EQUIVALENCE_PASS"
        )
        or int(
            c1gate.get(
                "checks_failed",
                -1,
            )
        )
        != 0
    ):
        raise RuntimeError(
            "Program30C1 recovery "
            "operator equivalence "
            "gate not PASS"
        )

    p25 = import_path(
        P25_SOURCE,
        "p25_stage2_2c",
    )

    p29 = import_path(
        P29_SOURCE,
        "p29_stage2_2c",
    )

    p29c2 = import_path(
        P29C2_SOURCE,
        "p29c2_stage2_2c",
    )

    p30c1 = import_path(
        P30C1_SOURCE,
        "p30c1_stage2_2c",
    )

    p30c2 = import_path(
        P30C2_SOURCE,
        "p30c2_stage2_2c",
    )

    e3 = import_path(
        E3_SOURCE,
        "e3_stage2_2c",
    )

    f1 = import_path(
        F1_SOURCE,
        "f1_stage2_2c",
    )

    require(
        [
            p25.COMMON_COHORT,
            p25.P23B_MANIFEST,
            p25.TEST_STATE_ROOT,
            p25.PROGRAM17E_SOURCE,
            p25.PROGRAM17B_SOURCE,
            p25.STATION_STATS_OUT,
            p25.RUN_INFO_OUT,
        ]
    )

    p25run = loadj(
        p25.RUN_INFO_OUT
    )

    if (
        p25run.get(
            "hard_validation_pass"
        )
        is not True
    ):
        raise RuntimeError(
            "Program25B authority "
            "did not PASS"
        )

    scenario_meta = {}

    for sid in selected:
        (
            _,
            p29_hash,
            sc,
            affected,
            _,
        ) = p29.load_frozen_scenario(
            sid
        )

        b = stage2b_paths(
            sid
        )

        require(
            [
                b["new_stats"],
                b["manifest"],
            ]
        )

        bm = loadj(
            b["manifest"]
        )

        if (
            bm.get(
                "hard_validation_pass"
            )
            is not True
        ):
            raise RuntimeError(
                f"Stage2-2B {sid} "
                "did not PASS"
            )

        if (
            list(
                map(
                    int,
                    bm.get(
                        "primary_endpoints_hours",
                        [],
                    ),
                )
            )
            != [24, 72]
        ):
            raise RuntimeError(
                f"Stage2-2B {sid} "
                "primary endpoints changed"
            )

        lp = (
            p30c2.scenario_paths(
                sid
            )
        )

        require(
            [
                lp["station_stats"],
                lp["run_info"],
            ]
        )

        lr = loadj(
            lp["run_info"]
        )

        if (
            lr.get(
                "hard_validation_pass"
            )
            is not True
        ):
            raise RuntimeError(
                f"Legacy Program30C2 "
                f"{sid} did not PASS"
            )

        if (
            int(
                lr.get(
                    "preceding_outage_hours",
                    -1,
                )
            )
            != PRECEDING_OUTAGE_HOURS
        ):
            raise RuntimeError(
                f"Legacy Program30C2 "
                f"{sid} preceding "
                "outage changed"
            )

        if (
            list(
                map(
                    int,
                    lr.get(
                        "recovery_hours",
                        [],
                    ),
                )
            )
            != RECOVERY_HOURS
        ):
            raise RuntimeError(
                f"Legacy Program30C2 "
                f"{sid} recovery "
                "grid changed"
            )

        scenario_meta[
            sid
        ] = {
            "p29_hash":
                p29_hash,

            "scenario":
                sc,

            "affected":
                list(
                    affected
                ),

            "stage2b_new_stats":
                b[
                    "new_stats"
                ],

            "stage2b_manifest":
                b[
                    "manifest"
                ],

            "legacy_recovery_stats":
                lp[
                    "station_stats"
                ],

            "legacy_recovery_run_info":
                lp[
                    "run_info"
                ],
        }

    print(
        "=" * 124
    )

    print(
        "EMS-V2 Stage2-2C — FORMAL "
        "CROSS-ARCH RECOVERY AFTER "
        "24H PARTIAL-CHANNEL OUTAGE"
    )

    print(
        "=" * 124
    )

    print(
        f"device={device}; "
        f"cohort={EXPECTED_ROWS:,} rows/"
        f"{EXPECTED_STATIONS:,} stations; "
        f"scenarios={selected}"
    )

    print(
        f"preceding outage="
        f"{PRECEDING_OUTAGE_HOURS} h; "
        f"recovery grid={RECOVERY_HOURS}; "
        f"primary endpoints="
        f"{PRIMARY_RECOVERY_ENDPOINTS} h"
    )

    print(
        "GRU-D/CIS-GRU-D: reuse Program30C2; "
        "new models: r=0 reuse Stage2-2B 24h, "
        "new inference only r>0"
    )

    print(
        "training/refit/search=FALSE; "
        "legacy writes=FALSE; "
        "full predictions=FALSE; "
        "recovery excluded from "
        "Stage3 primary score"
    )

    p17e = (
        p25.import_module_from_path(
            p25.PROGRAM17E_SOURCE,
            "p17e_stage2_2c",
        )
    )

    p17b = (
        p25.import_module_from_path(
            p25.PROGRAM17B_SOURCE,
            "p17b_stage2_2c",
        )
    )

    p17 = (
        p25.import_module_from_path(
            p17b.P17_V12_PATH,
            "p17v12_stage2_2c",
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

    bundle = (
        p17.load_models(
            "cpu"
        )
    )

    feature96 = list(
        bundle.feature_names
    )

    scaler96 = (
        bundle.scaler
    )

    ind_idx = (
        p17.indicator_indices(
            feature96
        )
    )

    fill = float(
        scaler96.get(
            "scaled_missing_fill_value",
            0.0,
        )
    )

    del bundle
    gc.collect()

    p23b = loadj(
        p25.P23B_MANIFEST
    )

    state_order = list(
        p23b[
            "tensor"
        ][
            "feature_order"
        ]
    )

    state_idx = [
        feature96.index(x)
        for x in state_order
    ]

    cp0 = (
        e3.torch_load_compat(
            e3.checkpoint_path(
                "plain_lstm64",
                SEEDS[0],
            ),
            "cpu",
        )
    )

    base_order = list(
        cp0[
            "input_features"
        ]
    )

    base_idx = [
        feature96.index(x)
        for x in base_order
    ]

    e1 = loadj(
        E1_MANIFEST
    )

    if (
        len(feature96) != 96
        or len(base_order) != 22
        or len(state_order) != 87
    ):
        raise RuntimeError(
            "Frozen feature dimensions changed"
        )

    if (
        e1.get(
            "base_feature_order"
        )
        != base_order
        or e1.get(
            "state_feature_order"
        )
        != state_order
    ):
        raise RuntimeError(
            "Stage1E feature order mismatch"
        )

    print(
        "[1/6] Frozen input order "
        "and model assets"
    )

    cp_before = (
        checkpoint_hashes(
            e3,
            f1,
        )
    )

    ensembles = (
        load_ensembles(
            e3,
            f1,
            device,
        )
    )

    for m in NEW_MODELS:
        print(
            f"    {m}: "
            "3 seeds loaded"
        )

    state_files = sorted(
        Path(
            p25.TEST_STATE_ROOT
        ).rglob(
            "*.parquet"
        )
    )

    if (
        len(state_files)
        != 12
    ):
        raise RuntimeError(
            "2024 state shard count "
            f"{len(state_files)} != 12"
        )

    state_sql = ", ".join(
        "'"
        + qpath(x)
        + "'"
        for x in state_files
    )

    state_cols = (
        [
            "station_id",
            "decision_time",
        ]
        + feature96
    )

    state_cols_sql = ", ".join(
        '"'
        + x.replace(
            '"',
            '""',
        )
        + '"'
        for x in state_cols
    )

    sample_cols = [
        "sample_id",
        "station_id",
        "decision_time",
        "input_start",
        "input_end",
    ]

    for t in TARGETS:
        for h in HORIZONS:
            sample_cols += [
                f"{t}__label_scaled_{h}h",
                f"{t}__label_mask_{h}h",
            ]

    sample_cols_sql = ", ".join(
        '"'
        + x.replace(
            '"',
            '""',
        )
        + '"'
        for x in sample_cols
    )

    con = duckdb.connect()

    con.execute(
        f"SET threads="
        f"{max(1, a.threads)}"
    )

    con.execute(
        f"SET memory_limit="
        f"'{a.memory_limit}'"
    )

    DUCK_TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    con.execute(
        "SET temp_directory="
        f"'{qpath(DUCK_TEMP)}'"
    )

    cs = (
        con.execute(
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT station_id)
                    AS n_stations
            FROM read_parquet(
                '{qpath(p25.COMMON_COHORT)}'
            )
            """
        )
        .df()
        .iloc[0]
    )

    if (
        int(cs.n_rows)
        != EXPECTED_ROWS
        or int(cs.n_stations)
        != EXPECTED_STATIONS
    ):
        raise RuntimeError(
            "Guard cohort row/station "
            "count changed"
        )

    stations = (
        con.execute(
            f"""
            SELECT DISTINCT
                CAST(station_id AS VARCHAR)
                    AS station_id
            FROM read_parquet(
                '{qpath(p25.COMMON_COHORT)}'
            )
            ORDER BY station_id
            """
        )
        .df()
        .station_id
        .astype(str)
        .to_numpy()
    )

    nb = math.ceil(
        len(stations)
        / a.station_batch_size
    )

    stage2_hash = sha256(
        STAGE2_PROTOCOL
    )

    feature_sig = (
        hashlib.sha256(
            json.dumps(
                {
                    "x22":
                        base_order,

                    "s87":
                        state_order,
                },
                sort_keys=True,
            ).encode()
        )
        .hexdigest()
    )

    nominal_legacy_path = (
        Path(
            p25.STATION_STATS_OUT
        )
    )

    nominal_new_path = (
        STAGE2_2A_NEW_STATS
    )

    all_summaries = []
    all_contrasts = []

    for sid in selected:
        t_scenario = (
            time.perf_counter()
        )

        meta = (
            scenario_meta[
                sid
            ]
        )

        sc = (
            meta[
                "scenario"
            ]
        )

        affected = list(
            meta[
                "affected"
            ]
        )

        affected_text = (
            " | ".join(
                affected
            )
        )

        paths = (
            scenario_paths(
                sid
            )
        )

        if a.overwrite:
            for key in [
                "root",
                "audit",
            ]:
                target = (
                    paths[
                        key
                    ]
                    .resolve()
                )

                allowed = (
                    OUT
                    if key == "root"
                    else AUDIT
                ).resolve()

                if (
                    allowed
                    not in target.parents
                    and target
                    != allowed
                ):
                    raise RuntimeError(
                        "Refusing to remove "
                        "outside Stage2-2C "
                        f"namespace: {target}"
                    )

                if target.exists():
                    shutil.rmtree(
                        target
                    )

        elif (
            not a.resume
            and (
                paths[
                    "root"
                ].exists()
                or paths[
                    "audit"
                ].exists()
            )
        ):
            raise FileExistsError(
                f"Stage2-2C outputs "
                f"exist for {sid}; "
                "use --resume"
            )

        for k in [
            "batches",
            "status",
            "audit",
        ]:
            paths[
                k
            ].mkdir(
                parents=True,
                exist_ok=True,
            )

        print(
            "\n[2/6] Scenario "
            f"{sid}: "
            f"{sc.get('scenario_label', sid)}; "
            f"affected={affected}"
        )

        for bi in range(
            nb
        ):
            bn = bi + 1

            ids = [
                str(x)
                for x in stations[
                    bi
                    * a.station_batch_size:
                    (
                        bi + 1
                    )
                    * a.station_batch_size
                ]
            ]

            sp, jp = batch_paths(
                paths,
                bn,
            )

            if (
                a.resume
                and sp.exists()
                and jp.exists()
            ):
                try:
                    old = loadj(
                        jp
                    )

                    ok = (
                        old.get(
                            "complete"
                        )
                        is True
                        and old.get(
                            "version"
                        )
                        == VERSION
                        and old.get(
                            "scenario_id"
                        )
                        == sid
                        and old.get(
                            "station_ids"
                        )
                        == ids
                        and old.get(
                            "stage2_protocol_sha256"
                        )
                        == stage2_hash
                        and old.get(
                            "checkpoint_hashes"
                        )
                        == cp_before
                        and old.get(
                            "program29_protocol_sha256"
                        )
                        == meta[
                            "p29_hash"
                        ]
                        and list(
                            map(
                                int,
                                old.get(
                                    "recovery_hours",
                                    [],
                                ),
                            )
                        )
                        == NEW_RECOVERY_HOURS
                    )

                except Exception:
                    ok = False

                if ok:
                    print(
                        f"    {sid} "
                        f"batch={bn:03d}/"
                        f"{nb:03d} REUSE"
                    )
                    continue

            if sp.exists():
                sp.unlink()

            if jp.exists():
                jp.unlink()

            tb = (
                time.perf_counter()
            )

            sqlids = ", ".join(
                "'"
                + x.replace(
                    "'",
                    "''",
                )
                + "'"
                for x in ids
            )

            samples = (
                con.execute(
                    f"""
                    SELECT
                        {sample_cols_sql}
                    FROM read_parquet(
                        '{qpath(p25.COMMON_COHORT)}'
                    )
                    WHERE
                        CAST(
                            station_id
                            AS VARCHAR
                        )
                        IN ({sqlids})
                    ORDER BY
                        station_id,
                        input_end,
                        sample_id
                    """
                )
                .fetchdf()
            )

            for c in [
                "decision_time",
                "input_start",
                "input_end",
            ]:
                samples[c] = (
                    pd.to_datetime(
                        samples[c]
                    )
                )

            st = (
                con.execute(
                    f"""
                    SELECT
                        {state_cols_sql}
                    FROM read_parquet(
                        [{state_sql}],
                        hive_partitioning=true
                    )
                    WHERE
                        CAST(
                            station_id
                            AS VARCHAR
                        )
                        IN ({sqlids})
                    ORDER BY
                        station_id,
                        decision_time
                    """
                )
                .fetchdf()
            )

            st[
                "decision_time"
            ] = pd.to_datetime(
                st[
                    "decision_time"
                ]
            )

            groups = (
                samples.groupby(
                    "station_id",
                    sort=False,
                ).indices
            )

            ext = (
                p25.fill_extended_96_state(
                    samples,
                    groups,
                    st,
                    feature96,
                    fill,
                )
            )

            Y = np.empty(
                (
                    len(samples),
                    15,
                ),
                dtype=np.float32,
            )

            M = np.empty(
                (
                    len(samples),
                    15,
                ),
                dtype=np.uint8,
            )

            kk = 0

            for t in TARGETS:
                for h in HORIZONS:
                    Y[:, kk] = (
                        pd.to_numeric(
                            samples[
                                f"{t}__label_scaled_{h}h"
                            ],
                            errors="coerce",
                        )
                        .to_numpy(
                            dtype=np.float32
                        )
                    )

                    M[:, kk] = (
                        pd.to_numeric(
                            samples[
                                f"{t}__label_mask_{h}h"
                            ],
                            errors="coerce",
                        )
                        .fillna(0)
                        .to_numpy(
                            dtype=np.uint8
                        )
                    )

                    kk += 1

            station_arr = (
                samples[
                    "station_id"
                ]
                .astype(str)
                .to_numpy()
            )

            rows = []
            audits = []

            unaffected = [
                x
                for x in p25.INDICATORS
                if x
                not in set(
                    affected
                )
            ]

            unaffected_cols = sorted(
                {
                    int(v)
                    for ind in unaffected
                    for v in (
                        ind_idx[
                            ind
                        ].values()
                    )
                }
            )

            # r=0 recovery must equal
            # Stage2-2B 24h partial outage.
            if bn == 1:
                r0, _ = (
                    p30c1
                    .causal_recovery_window_subset(
                        p17e=p17e,
                        x_ext=ext,
                        outage_steps=(
                            PRECEDING_OUTAGE_HOURS
                            // p25.GRID_HOURS
                        ),
                        recovery_steps=0,
                        feature_names=feature96,
                        scaler=scaler96,
                        ind_idx=ind_idx,
                        affected_indicators=affected,
                    )
                )

                d24, _ = (
                    p29c2
                    .causal_trailing_block_outage_subset(
                        p17e=p17e,
                        x_ext=ext,
                        outage_steps=(
                            PRECEDING_OUTAGE_HOURS
                            // p25.GRID_HOURS
                        ),
                        feature_names=feature96,
                        scaler=scaler96,
                        ind_idx=ind_idx,
                        affected_indicators=affected,
                    )
                )

                if not np.array_equal(
                    r0,
                    d24,
                ):
                    md = float(
                        np.max(
                            np.abs(
                                r0
                                - d24
                            )
                        )
                    )

                    raise RuntimeError(
                        f"{sid}: r=0 recovery "
                        "operator != Stage2-2B "
                        "24h operator; "
                        f"maxdiff={md}"
                    )

                del r0, d24

            for r in (
                NEW_RECOVERY_HOURS
            ):
                sd, op = (
                    p30c1
                    .causal_recovery_window_subset(
                        p17e=p17e,
                        x_ext=ext,
                        outage_steps=(
                            PRECEDING_OUTAGE_HOURS
                            // p25.GRID_HOURS
                        ),
                        recovery_steps=(
                            r
                            // p25.GRID_HOURS
                        ),
                        feature_names=feature96,
                        scaler=scaler96,
                        ind_idx=ind_idx,
                        affected_indicators=affected,
                    )
                )

                if (
                    sd.shape
                    != (
                        len(samples),
                        12,
                        96,
                    )
                    or not np.isfinite(
                        sd
                    ).all()
                ):
                    raise RuntimeError(
                        f"{sid} r={r}: "
                        "invalid reconstructed state"
                    )

                if (
                    unaffected_cols
                    and not np.array_equal(
                        sd[
                            :,
                            :,
                            unaffected_cols,
                        ],
                        ext[
                            :,
                            -12:,
                            :
                        ][
                            :,
                            :,
                            unaffected_cols,
                        ],
                    )
                ):
                    raise RuntimeError(
                        f"{sid} r={r}: "
                        "unaffected local "
                        "channel state changed"
                    )

                x22 = (
                    sd[
                        :,
                        :,
                        base_idx,
                    ]
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )

                s87 = (
                    sd[
                        :,
                        :,
                        state_idx,
                    ]
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )

                if (
                    x22.shape
                    != (
                        len(samples),
                        12,
                        22,
                    )
                    or s87.shape
                    != (
                        len(samples),
                        12,
                        87,
                    )
                ):
                    raise RuntimeError(
                        f"{sid} r={r}: "
                        "X22/S87 shape mismatch"
                    )

                for model_name in (
                    NEW_MODELS
                ):
                    pred = (
                        predict_ensemble(
                            ensembles[
                                model_name
                            ],
                            model_name,
                            x22,
                            s87,
                            device,
                            a.inference_batch_size,
                        )
                    )

                    rr = (
                        p25.station_stats_rows(
                            stations=station_arr,
                            y=Y,
                            mask=M,
                            pred=pred,
                            model=model_name,
                            duration_hours=(
                                PRECEDING_OUTAGE_HOURS
                            ),
                        )
                    )

                    for row in rr:
                        row[
                            "preceding_outage_hours"
                        ] = (
                            PRECEDING_OUTAGE_HOURS
                        )

                        row[
                            "recovery_hours"
                        ] = r

                        row[
                            "condition_source"
                        ] = (
                            "STAGE2_2C_"
                            "NEW_RECOVERY_"
                            "INFERENCE"
                        )

                    rows.extend(
                        rr
                    )

                    del pred

                audits.append(
                    {
                        "recovery_hours":
                            r,

                        "outage_steps":
                            PRECEDING_OUTAGE_HOURS
                            // p25.GRID_HOURS,

                        "recovery_steps":
                            r
                            // p25.GRID_HOURS,

                        "affected_channels":
                            affected,

                        "unaffected_local_channels_exact":
                            True,

                        "suppressed_update_release_events":
                            int(
                                op.get(
                                    "suppressed_update_release_events",
                                    0,
                                )
                            ),

                        "samples_with_any_suppressed_release":
                            int(
                                op.get(
                                    "samples_with_any_suppressed_release",
                                    0,
                                )
                            ),

                        "changed_samples":
                            int(
                                op.get(
                                    "changed_samples",
                                    0,
                                )
                            ),

                        "post_block_changed_indicator_time_states":
                            int(
                                op.get(
                                    "post_block_changed_indicator_time_states",
                                    0,
                                )
                            ),
                    }
                )

                del sd, x22, s87
                gc.collect()

            df = pd.DataFrame(
                rows
            )

            exp = (
                len(ids)
                * len(
                    NEW_RECOVERY_HOURS
                )
                * len(
                    NEW_MODELS
                )
                * 15
            )

            if (
                len(df)
                != exp
            ):
                raise RuntimeError(
                    f"{sid} batch {bn}: "
                    f"stats rows {len(df)} "
                    f"!= {exp}"
                )

            df[
                "scenario_id"
            ] = sid

            df[
                "scenario_family"
            ] = str(
                sc.get(
                    "scenario_family",
                    "",
                )
            )

            df[
                "scenario_label"
            ] = str(
                sc.get(
                    "scenario_label",
                    sid,
                )
            )

            df[
                "affected_channels"
            ] = affected_text

            df[
                "n_affected_channels"
            ] = len(
                affected
            )

            df.to_parquet(
                sp,
                index=False,
                compression="zstd",
            )

            dumpj(
                jp,
                {
                    "version":
                        VERSION,

                    "complete":
                        True,

                    "scenario_id":
                        sid,

                    "batch_number":
                        bn,

                    "station_ids":
                        ids,

                    "sample_rows":
                        len(samples),

                    "stage2_protocol_sha256":
                        stage2_hash,

                    "program29_protocol_sha256":
                        meta[
                            "p29_hash"
                        ],

                    "program30c1_source_sha256":
                        EXPECTED_P30C1_SHA,

                    "feature_signature":
                        feature_sig,

                    "checkpoint_hashes":
                        cp_before,

                    "preceding_outage_hours":
                        PRECEDING_OUTAGE_HOURS,

                    "recovery_hours":
                        NEW_RECOVERY_HOURS,

                    "recovery_audits":
                        audits,

                    "unaffected_local_channel_state_exact":
                        True,

                    "elapsed_minutes":
                        (
                            time.perf_counter()
                            - tb
                        )
                        / 60.0,
                },
            )

            print(
                f"    {sid} "
                f"batch={bn:03d}/"
                f"{nb:03d} DONE "
                f"rows={len(samples):,} "
                f"elapsed="
                f"{(time.perf_counter()-tb)/60:.1f} min"
            )

            del (
                samples,
                st,
                ext,
                Y,
                M,
                df,
                rows,
            )

            gc.collect()

        bfiles = []
        total_rows = 0

        for bn in range(
            1,
            nb + 1,
        ):
            sp, jp = (
                batch_paths(
                    paths,
                    bn,
                )
            )

            require(
                [
                    sp,
                    jp,
                ]
            )

            sj = loadj(
                jp
            )

            if (
                sj.get(
                    "complete"
                )
                is not True
                or sj.get(
                    "scenario_id"
                )
                != sid
            ):
                raise RuntimeError(
                    f"{sid}: incomplete "
                    f"batch {bn}"
                )

            total_rows += int(
                sj[
                    "sample_rows"
                ]
            )

            bfiles.append(
                sp
            )

        if (
            total_rows
            != EXPECTED_ROWS
        ):
            raise RuntimeError(
                f"{sid}: processed sample "
                f"rows {total_rows} "
                f"!= {EXPECTED_ROWS}"
            )

        bfsql = ", ".join(
            "'"
            + qpath(x)
            + "'"
            for x in bfiles
        )

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_parquet(
                    [{bfsql}]
                )
                ORDER BY
                    station_id,
                    recovery_hours,
                    model,
                    target,
                    horizon_hours
            )
            TO '{qpath(paths["new_stats"])}'
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD
            )
            """
        )

        legacy = (
            meta[
                "legacy_recovery_stats"
            ]
        )

        stage2b = (
            meta[
                "stage2b_new_stats"
            ]
        )

        fam_txt = str(
            sc.get(
                "scenario_family",
                "",
            )
        ).replace(
            "'",
            "''",
        )

        label_txt = str(
            sc.get(
                "scenario_label",
                sid,
            )
        ).replace(
            "'",
            "''",
        )

        aff_txt_sql = (
            affected_text.replace(
                "'",
                "''",
            )
        )

        legacy_select = f"""
            SELECT
                scenario_id,
                scenario_family,
                scenario_label,
                affected_channels,
                n_affected_channels,
                preceding_outage_hours,
                recovery_hours,
                condition_source,
                CAST(station_id AS VARCHAR)
                    AS station_id,
                model,
                task,
                target,
                horizon_hours,
                sse,
                n
            FROM read_parquet(
                '{qpath(legacy)}'
            )
            WHERE model IN (
                'GRU-D',
                'CIS-GRU-D'
            )
        """

        r0_select = f"""
            SELECT
                '{sid}'
                    AS scenario_id,
                '{fam_txt}'
                    AS scenario_family,
                '{label_txt}'
                    AS scenario_label,
                '{aff_txt_sql}'
                    AS affected_channels,
                {len(affected)}::INTEGER
                    AS n_affected_channels,
                {PRECEDING_OUTAGE_HOURS}::INTEGER
                    AS preceding_outage_hours,
                0::INTEGER
                    AS recovery_hours,
                'STAGE2_2B_24H_R0_REUSED'
                    AS condition_source,
                CAST(station_id AS VARCHAR)
                    AS station_id,
                model,
                task,
                target,
                horizon_hours,
                sse,
                n
            FROM read_parquet(
                '{qpath(stage2b)}'
            )
            WHERE
                model IN (
                    'PlainLSTM64',
                    'IS-LSTM',
                    'PlainTCN64',
                    'IS-TCN64'
                )
                AND duration_hours
                    = {PRECEDING_OUTAGE_HOURS}
        """

        new_select = f"""
            SELECT
                scenario_id,
                scenario_family,
                scenario_label,
                affected_channels,
                n_affected_channels,
                preceding_outage_hours,
                recovery_hours,
                condition_source,
                CAST(station_id AS VARCHAR)
                    AS station_id,
                model,
                task,
                target,
                horizon_hours,
                sse,
                n
            FROM read_parquet(
                '{qpath(paths["new_stats"])}'
            )
        """

        con.execute(
            f"""
            COPY (
                ({legacy_select})

                UNION ALL

                ({r0_select})

                UNION ALL

                ({new_select})

                ORDER BY
                    recovery_hours,
                    model,
                    task,
                    station_id
            )
            TO '{qpath(paths["combined"])}'
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD
            )
            """
        )

        task = (
            con.execute(
                f"""
                SELECT
                    recovery_hours,
                    model,
                    task,
                    target,
                    horizon_hours,
                    SUM(sse)
                        AS sse,
                    SUM(n)
                        AS n,
                    COUNT(
                        DISTINCT station_id
                    )
                        AS stations
                FROM read_parquet(
                    '{qpath(paths["combined"])}'
                )
                GROUP BY ALL
                ORDER BY
                    recovery_hours,
                    model,
                    target,
                    horizon_hours
                """
            )
            .df()
        )

        task[
            "nrmse"
        ] = np.sqrt(
            task.sse
            / task.n.replace(
                0,
                np.nan,
            )
        )

        macro = (
            task.groupby(
                [
                    "recovery_hours",
                    "model",
                ],
                as_index=False,
            )
            .agg(
                macro_nrmse=(
                    "nrmse",
                    "mean",
                ),
                tasks=(
                    "task",
                    "nunique",
                ),
                stations=(
                    "stations",
                    "min",
                ),
            )
        )

        nom = (
            con.execute(
                f"""
                SELECT
                    model,
                    task,
                    target,
                    horizon_hours,
                    SUM(sse)
                        AS sse,
                    SUM(n)
                        AS n
                FROM (
                    SELECT
                        model,
                        task,
                        target,
                        horizon_hours,
                        sse,
                        n
                    FROM read_parquet(
                        '{qpath(nominal_legacy_path)}'
                    )
                    WHERE
                        duration_hours = 0
                        AND model IN (
                            'GRU-D',
                            'CIS-GRU-D'
                        )

                    UNION ALL

                    SELECT
                        model,
                        task,
                        target,
                        horizon_hours,
                        sse,
                        n
                    FROM read_parquet(
                        '{qpath(nominal_new_path)}'
                    )
                    WHERE
                        duration_hours = 0
                        AND model IN (
                            'PlainLSTM64',
                            'IS-LSTM',
                            'PlainTCN64',
                            'IS-TCN64'
                        )
                )
                GROUP BY ALL
                ORDER BY
                    model,
                    target,
                    horizon_hours
                """
            )
            .df()
        )

        nom[
            "nominal_nrmse"
        ] = np.sqrt(
            nom.sse
            / nom.n.replace(
                0,
                np.nan,
            )
        )

        nom_macro = (
            nom.groupby(
                "model",
                as_index=False,
            )
            .agg(
                nominal_macro_nrmse=(
                    "nominal_nrmse",
                    "mean",
                )
            )
        )

        macro = (
            macro.merge(
                nom_macro,
                on="model",
                how="left",
                validate="many_to_one",
            )
        )

        r0 = (
            macro[
                macro.recovery_hours
                == 0
            ][
                [
                    "model",
                    "macro_nrmse",
                ]
            ]
            .rename(
                columns={
                    "macro_nrmse":
                        "r0_macro_nrmse"
                }
            )
        )

        macro = (
            macro.merge(
                r0,
                on="model",
                how="left",
                validate="many_to_one",
            )
        )

        macro[
            "recovery_gain_vs_r0"
        ] = (
            macro.r0_macro_nrmse
            - macro.macro_nrmse
        )

        macro[
            "absolute_change_vs_nominal"
        ] = (
            macro.macro_nrmse
            - macro.nominal_macro_nrmse
        )

        macro[
            "relative_degradation_vs_nominal"
        ] = (
            macro.macro_nrmse
            / macro.nominal_macro_nrmse
            - 1.0
        )

        denom = (
            macro.r0_macro_nrmse
            - macro.nominal_macro_nrmse
        )

        macro[
            "fraction_r0_degradation_removed"
        ] = np.where(
            denom > 0,
            (
                macro.r0_macro_nrmse
                - macro.macro_nrmse
            )
            / denom,
            np.nan,
        )

        contrast = (
            family_contrasts(
                macro
            )
        )

        boundaries = (
            return_boundaries(
                macro
            )
        )

        primary = (
            macro[
                macro.recovery_hours
                .isin(
                    PRIMARY_RECOVERY_ENDPOINTS
                )
            ]
            .copy()
        )

        primary_contrast = (
            contrast[
                contrast.recovery_hours
                .isin(
                    PRIMARY_RECOVERY_ENDPOINTS
                )
            ]
            .copy()
        )

        cp_after = (
            checkpoint_hashes(
                e3,
                f1,
            )
        )

        hard = {
            "stage2_0_pass":
                p20.get(
                    "hard_validation_pass"
                )
                is True,

            "stage2_1_pass":
                p21.get(
                    "hard_validation_pass"
                )
                is True,

            "stage2_2a_pass":
                p2a.get(
                    "hard_validation_pass"
                )
                is True,

            "stage2_2b_scenario_pass":
                loadj(
                    meta[
                        "stage2b_manifest"
                    ]
                ).get(
                    "hard_validation_pass"
                )
                is True,

            "legacy_program30c2_pass":
                loadj(
                    meta[
                        "legacy_recovery_run_info"
                    ]
                ).get(
                    "hard_validation_pass"
                )
                is True,

            "program30c1_gate_pass":
                c1gate.get(
                    "status"
                )
                == (
                    "PROGRAM30C1_"
                    "RECOVERY_OPERATOR_"
                    "EQUIVALENCE_PASS"
                ),

            "guard_rows_exact":
                total_rows
                == EXPECTED_ROWS,

            "guard_stations_exact":
                int(
                    cs.n_stations
                )
                == EXPECTED_STATIONS,

            "six_models_present":
                set(
                    macro.model
                    .astype(str)
                )
                == set(
                    ALL_MODELS
                ),

            "recovery_grid_exact":
                sorted(
                    macro.recovery_hours
                    .astype(int)
                    .unique()
                    .tolist()
                )
                == RECOVERY_HOURS,

            "every_recovery_model_15_tasks":
                bool(
                    (
                        task.groupby(
                            [
                                "model",
                                "recovery_hours",
                            ]
                        )
                        .task
                        .nunique()
                        == 15
                    )
                    .all()
                ),

            "finite_primary_metrics":
                bool(
                    np.isfinite(
                        macro[
                            [
                                "macro_nrmse",
                                "nominal_macro_nrmse",
                                "r0_macro_nrmse",
                                "recovery_gain_vs_r0",
                                "relative_degradation_vs_nominal",
                            ]
                        ]
                        .to_numpy(
                            dtype=float
                        )
                    )
                    .all()
                ),

            "checkpoint_hashes_unchanged":
                cp_after
                == cp_before,

            "legacy_assets_written_false":
                True,

            "training_refit_search_false":
                True,

            "full_predictions_saved_false":
                True,

            "recovery_excluded_from_stage3_primary_score":
                protocol.get(
                    "stage3_selector_frozen_now",
                    {},
                ).get(
                    "recovery_excluded_from_primary_score"
                )
                is True,
        }

        hp = all(
            hard.values()
        )

        with pd.ExcelWriter(
            paths[
                "metrics"
            ],
            engine="openpyxl",
        ) as w:
            macro.to_excel(
                w,
                sheet_name="MODEL_MACRO",
                index=False,
            )

            contrast.to_excel(
                w,
                sheet_name="FAMILY_CONTRAST",
                index=False,
            )

            primary.to_excel(
                w,
                sheet_name="PRIMARY_4_24H",
                index=False,
            )

            primary_contrast.to_excel(
                w,
                sheet_name="PRIMARY_FAMILY",
                index=False,
            )

            task.to_excel(
                w,
                sheet_name="TASK_METRICS",
                index=False,
            )

            boundaries.to_excel(
                w,
                sheet_name="RETURN_BOUNDARY",
                index=False,
            )

            nom_macro.to_excel(
                w,
                sheet_name="NOMINAL_REFERENCE",
                index=False,
            )

        with pd.ExcelWriter(
            paths[
                "validation"
            ],
            engine="openpyxl",
        ) as w:
            pd.DataFrame(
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
                    in hard.items()
                ]
            ).to_excel(
                w,
                sheet_name="HARD_GATE",
                index=False,
            )

            macro.to_excel(
                w,
                sheet_name="MODEL_MACRO",
                index=False,
            )

            contrast.to_excel(
                w,
                sheet_name="FAMILY_CONTRAST",
                index=False,
            )

        dumpj(
            paths[
                "manifest"
            ],
            {
                "version":
                    VERSION,

                "completed_at":
                    datetime.now()
                    .astimezone()
                    .isoformat(
                        timespec="seconds"
                    ),

                "scenario_id":
                    sid,

                "scenario_family":
                    sc.get(
                        "scenario_family"
                    ),

                "scenario_label":
                    sc.get(
                        "scenario_label"
                    ),

                "affected_channels":
                    affected,

                "hard_validation":
                    hard,

                "hard_validation_pass":
                    hp,

                "rows":
                    EXPECTED_ROWS,

                "stations":
                    EXPECTED_STATIONS,

                "preceding_outage_hours":
                    PRECEDING_OUTAGE_HOURS,

                "recovery_hours":
                    RECOVERY_HOURS,

                "primary_recovery_endpoints_hours":
                    PRIMARY_RECOVERY_ENDPOINTS,

                "legacy_gru_recovery_reused":
                    True,

                "new_model_r0_reused_from_stage2_2b_24h":
                    True,

                "new_model_new_inference_recovery_hours":
                    NEW_RECOVERY_HOURS,

                "new_models_inferred":
                    NEW_MODELS,

                "checkpoint_hashes":
                    cp_before,

                "stage2_protocol_sha256":
                    stage2_hash,

                "program29_protocol_sha256":
                    meta[
                        "p29_hash"
                    ],

                "program30c1_source_sha256":
                    EXPECTED_P30C1_SHA,

                "new_station_stats":
                    str(
                        paths[
                            "new_stats"
                        ]
                    ),

                "six_model_station_stats":
                    str(
                        paths[
                            "combined"
                        ]
                    ),

                "metrics":
                    str(
                        paths[
                            "metrics"
                        ]
                    ),

                "recovery_role":
                    (
                        "separate descriptive "
                        "reliability property; "
                        "excluded from Stage3 "
                        "primary score"
                    ),

                "training":
                    False,

                "refit":
                    False,

                "hyperparameter_search":
                    False,

                "architecture_search":
                    False,

                "full_predictions_saved":
                    False,

                "2024_historically_seen":
                    True,

                "2024_role":
                    (
                        "retrospective post-hoc "
                        "temporal/scenario "
                        "reliability evidence; "
                        "not fresh prospective "
                        "confirmation"
                    ),

                "2025_read":
                    False,

                "elapsed_minutes":
                    (
                        time.perf_counter()
                        - t_scenario
                    )
                    / 60.0,
            },
        )

        all_summaries.append(
            macro.assign(
                scenario_id=sid,
                scenario_family=(
                    sc.get(
                        "scenario_family"
                    )
                ),
                scenario_label=(
                    sc.get(
                        "scenario_label"
                    )
                ),
            )
        )

        all_contrasts.append(
            contrast.assign(
                scenario_id=sid,
                scenario_family=(
                    sc.get(
                        "scenario_family"
                    )
                ),
                scenario_label=(
                    sc.get(
                        "scenario_label"
                    )
                ),
            )
        )

        print(
            f"[3/6] {sid} RESULT "
            f"hard_validation_pass={hp}; "
            f"new stats="
            f"{paths['new_stats']}"
        )

        print(
            macro.pivot(
                index="recovery_hours",
                columns="model",
                values="macro_nrmse",
            )
            .round(6)
            .to_string()
        )

        print(
            "FAMILY CONTRASTS "
            "(IS - base)"
        )

        print(
            contrast[
                [
                    "family",
                    "recovery_hours",
                    "delta_info_minus_base",
                    "relative_info_improvement_percent",
                ]
            ]
            .round(6)
            .to_string(
                index=False
            )
        )

        print(
            "RECOVERY vs r=0 / nominal"
        )

        print(
            macro[
                [
                    "model",
                    "recovery_hours",
                    "recovery_gain_vs_r0",
                    "relative_degradation_vs_nominal",
                ]
            ]
            .round(6)
            .to_string(
                index=False
            )
        )

        if not hp:
            raise RuntimeError(
                f"Stage2-2C scenario "
                f"{sid} HARD "
                "VALIDATION FAILED"
            )

    sm = (
        pd.concat(
            all_summaries,
            ignore_index=True,
        )
        if all_summaries
        else pd.DataFrame()
    )

    ct = (
        pd.concat(
            all_contrasts,
            ignore_index=True,
        )
        if all_contrasts
        else pd.DataFrame()
    )

    if (
        a.scenario == "ALL"
        and len(sm)
    ):
        glob = (
            OUT
            / (
                "stage2_2c_"
                "all_scenarios_summary.xlsx"
            )
        )

        glob.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        primary = (
            sm[
                sm.recovery_hours
                .isin(
                    PRIMARY_RECOVERY_ENDPOINTS
                )
            ]
            .copy()
        )

        primary_ct = (
            ct[
                ct.recovery_hours
                .isin(
                    PRIMARY_RECOVERY_ENDPOINTS
                )
            ]
            .copy()
        )

        with pd.ExcelWriter(
            glob,
            engine="openpyxl",
        ) as w:
            sm.to_excel(
                w,
                sheet_name="SCENARIO_MODEL_MACRO",
                index=False,
            )

            ct.to_excel(
                w,
                sheet_name="SCENARIO_FAMILY_CONTRAST",
                index=False,
            )

            primary.to_excel(
                w,
                sheet_name="PRIMARY_4_24H",
                index=False,
            )

            primary_ct.to_excel(
                w,
                sheet_name="PRIMARY_FAMILY",
                index=False,
            )

        print(
            f"\nGLOBAL SUMMARY = {glob}"
        )

    con.close()

    print(
        "=" * 124
    )

    print(
        "Stage2-2C completed "
        "selected scenarios:",
        selected,
    )

    print(
        "elapsed="
        f"{(time.perf_counter()-t_all)/60:.1f} min"
    )

    print(
        "No legacy writes; "
        "no training/refit/search; "
        "no full predictions; "
        "recovery excluded from "
        "Stage3 primary score"
    )

    print(
        "=" * 124
    )


if __name__ == "__main__":
    main()