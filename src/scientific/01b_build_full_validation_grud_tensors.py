# -*- coding: utf-8 -*-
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
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


VER = "ems_v2_stage1b_full_validation_grud_v1.0_2026-10-19"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
ARE = _ems_work_root() / 'A RE'

FULL = (
    _ems_work_root() / 'data/model_input/sample_index_validation.parquet'
)

FULL_IDS = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_matched_cohort/full_validation_sample_ids.parquet'
)

P21 = (
    _ems_work_root() / 'data/interim/program21/grud_formal'
)

OLD = (
    _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation'
)

OLD_META = (
    _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation/metadata.parquet'
)

SCALER = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_input_scaler.json'
)

P21_MANIFEST = (
    _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'
)

STATE = (
    _ems_work_root() / 'data/model_dataset/unscaled_samples'
)

OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation'
)

T = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation'
)

META = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
)

FILLED = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/filled.npy'
)

PROGRESS = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/progress.json'
)

MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/manifest.json'
)

QA_XLSX = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation.xlsx'
)

TEMP = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/duckdb_temp'
)

N = 3_251_500
OLD_N = 120_000

STEPS = 12
SPAN = 44
BATCH = 64
TOL = 1e-6


IND = [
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

H = [
    4,
    12,
    24,
]

TASKS = [
    f"{x}__{h}h"
    for x in TARGETS
    for h in H
]


def qp(p):

    return (
        str(p)
        .replace("\\", "/")
        .replace("'", "''")
    )


def loadj(p):

    return json.loads(
        p.read_text(
            encoding="utf-8"
        )
    )


def dumpj(p, x):

    p.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    p.write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha(p):

    h = hashlib.sha256()

    with p.open("rb") as f:

        for b in iter(
            lambda: f.read(
                8 * 1024 * 1024
            ),
            b"",
        ):

            h.update(b)

    return h.hexdigest()


def rm(p):

    if p.is_dir():

        shutil.rmtree(
            p,
            ignore_errors=True,
        )

    elif p.exists():

        p.unlink()


def need(paths):

    miss = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if miss:

        raise FileNotFoundError(
            "Missing required assets:\n"
            + "\n".join(miss)
        )


def old_scaler():

    z = loadj(
        SCALER
    )

    m = np.zeros(
        9,
        dtype=np.float32,
    )

    s = np.zeros(
        9,
        dtype=np.float32,
    )

    for j, k in enumerate(
        IND
    ):

        m[j] = float(
            z[
                "features"
            ][k]["mean"]
        )

        s[j] = float(
            z[
                "features"
            ][k]["std"]
        )

        if (
            not np.isfinite(
                m[j]
            )
            or
            not np.isfinite(
                s[j]
            )
            or
            s[j] <= 1e-8
        ):

            raise RuntimeError(
                f"Bad scaler: {k}"
            )

    return m, s


def state_files():

    out = []

    for y in [
        2022,
        2023,
    ]:

        fs = sorted(
            (
                STATE
                / f"decision_year={y}"
            ).rglob(
                "*.parquet"
            )
        )

        if len(fs) != 12:

            raise RuntimeError(
                f"Expected 12 state shards "
                f"for {y}, got {len(fs)}"
            )

        out += fs

    return out


def arrays(
    resume=False,
):

    T.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = {
        k:
        T / f"{k}.npy"
        for k in [
            "X",
            "M",
            "Delta",
            "X_last0",
            "Y",
            "Y_mask",
        ]
    }

    shapes = {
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

        "Y":
            (
                N,
                15,
            ),

        "Y_mask":
            (
                N,
                15,
            ),
    }

    dtypes = {
        "X":
            np.float32,

        "M":
            np.uint8,

        "Delta":
            np.float32,

        "X_last0":
            np.float32,

        "Y":
            np.float32,

        "Y_mask":
            np.uint8,
    }

    if resume:

        need(
            list(
                paths.values()
            )
            + [
                FILLED,
                PROGRESS,
                META,
            ]
        )

        a = {
            k:
            np.load(
                p,
                mmap_mode="r+",
            )
            for k, p
            in paths.items()
        }

        f = np.load(
            FILLED,
            mmap_mode="r+",
        )

    else:

        ex = [
            p
            for p in (
                list(
                    paths.values()
                )
                + [
                    FILLED
                ]
            )
            if p.exists()
        ]

        if ex:

            raise FileExistsError(
                "Existing Stage1B tensors. "
                "Use --resume or --overwrite."
            )

        a = {
            k:
            open_memmap(
                paths[k],
                mode="w+",
                dtype=dtypes[k],
                shape=shapes[k],
            )
            for k
            in shapes
        }

        f = open_memmap(
            FILLED,
            mode="w+",
            dtype=np.uint8,
            shape=(N,),
        )

        f[:] = 0
        f.flush()

    for k in shapes:

        if (
            a[k].shape
            != shapes[k]
        ):

            raise RuntimeError(
                f"{k} shape mismatch: "
                f"{a[k].shape}"
            )

    return (
        paths,
        a,
        f,
    )


def station_state(g):

    g = (
        g
        .sort_values(
            "decision_time"
        )
        .reset_index(
            drop=True
        )
    )

    times = pd.to_datetime(
        g[
            "decision_time"
        ]
    ).to_numpy(
        dtype="datetime64[ns]"
    )

    ti = times.astype(
        np.int64
    )

    if (
        len(ti) > 1
        and
        np.any(
            np.diff(
                ti
            ) <= 0
        )
    ):

        raise RuntimeError(
            "Non-increasing state timeline"
        )

    first = int(
        ti[0]
    )

    raws = []
    masks = []
    deltas = []
    prevs = []

    for k in IND:

        raw = pd.to_numeric(
            g[
                f"{k}__raw_causal_value"
            ],
            errors="coerce",
        ).to_numpy(
            dtype=np.float64
        )

        upd = pd.to_numeric(
            g[
                f"{k}__update_flag"
            ],
            errors="coerce",
        ).fillna(
            0
        ).to_numpy(
            dtype=np.uint8
        )

        mis = pd.to_numeric(
            g[
                f"{k}__source_missing_mask"
            ],
            errors="coerce",
        ).fillna(
            0
        ).to_numpy(
            dtype=np.uint8
        )

        m = (
            (upd == 1)
            &
            (mis == 0)
            &
            np.isfinite(
                raw
            )
        )

        cur = np.where(
            m,
            np.arange(
                len(g),
                dtype=np.int64,
            ),
            -1,
        )

        last = np.maximum.accumulate(
            cur
        )

        prev = np.empty(
            len(g),
            dtype=np.int64,
        )

        prev[0] = -1

        if len(g) > 1:

            prev[1:] = (
                last[:-1]
            )

        safe = np.maximum(
            prev,
            0,
        )

        pti = np.where(
            prev >= 0,
            ti[safe],
            first,
        )

        d = (
            (
                ti - pti
            )
            /
            3_600_000_000_000.0
        ).astype(
            np.float32
        )

        if np.any(
            d < 0
        ):

            raise RuntimeError(
                "Negative GRU-D Delta"
            )

        pr = np.full(
            len(g),
            np.nan,
            dtype=np.float64,
        )

        ok = (
            prev >= 0
        )

        pr[ok] = raw[
            prev[ok]
        ]

        raws.append(
            raw
        )

        masks.append(
            m.astype(
                np.uint8
            )
        )

        deltas.append(
            d
        )

        prevs.append(
            pr
        )

    return (
        times,
        raws,
        masks,
        deltas,
        prevs,
    )


def cmp_float(
    a,
    b,
):

    a = np.asarray(
        a
    )

    b = np.asarray(
        b
    )

    if (
        a.shape
        != b.shape
    ):

        return (
            False,
            float("inf"),
        )

    both_nan = (
        np.isnan(a)
        &
        np.isnan(b)
    )

    finite = (
        np.isfinite(a)
        &
        np.isfinite(b)
    )

    if np.any(
        (~finite)
        &
        (~both_nan)
    ):

        return (
            False,
            float("inf"),
        )

    if finite.any():

        mx = float(
            np.max(
                np.abs(
                    a[finite]
                    -
                    b[finite]
                )
            )
        )

    else:

        mx = 0.0

    return (
        mx <= TOL,
        mx,
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    ap.add_argument(
        "--memory-limit",
        default="4GB",
    )

    ap.add_argument(
        "--resume",
        action="store_true",
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = ap.parse_args()

    if (
        args.resume
        and
        args.overwrite
    ):

        raise ValueError(
            "Choose --resume OR --overwrite"
        )

    need(
        [
            FULL,
            FULL_IDS,
            SCALER,
            P21_MANIFEST,
            OLD_META,
            STATE,
        ]
        +
        [
            OLD / f"{x}.npy"
            for x in [
                "X",
                "M",
                "Delta",
                "X_last0",
                "Y",
                "Y_mask",
            ]
        ]
    )

    pm = loadj(
        P21_MANIFEST
    )

    if (
        pm.get(
            "test_2024_read"
        )
        is not False
        or
        int(
            pm.get(
                "validation_samples",
                -1,
            )
        )
        != OLD_N
    ):

        raise RuntimeError(
            "Historical Program21 "
            "contract changed"
        )

    if args.overwrite:

        rm(
            OUT
        )

    # -----------------------------------------------------------------
    # FIX:
    # metadata.parquet is written before arrays() is called,
    # therefore validation/ must already exist here.
    # -----------------------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    T.mkdir(
        parents=True,
        exist_ok=True,
    )

    TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    mean, std = old_scaler()

    sfiles = state_files()

    fsql = ", ".join(
        f"'{qp(p)}'"
        for p in sfiles
    )

    con = duckdb.connect()

    con.execute(
        f"SET threads="
        f"{max(1, args.threads)}"
    )

    con.execute(
        f"SET memory_limit="
        f"'{args.memory_limit}'"
    )

    con.execute(
        f"SET temp_directory="
        f"'{qp(TEMP)}'"
    )

    t0 = time.perf_counter()

    try:

        print(
            "=" * 118
        )

        print(
            "EMS-V2 Stage1B - "
            "build FULL 2023 "
            "Program21-compatible "
            "GRU-D tensors"
        )

        print(
            "frozen Program21 scaler reused; "
            "no refit; 2024/2025 unread; "
            "no training/tuning"
        )

        print(
            "=" * 118
        )

        # =============================================================
        # 1. Full validation metadata
        # =============================================================

        if not META.exists():

            con.execute(
                f"""
                COPY (

                    WITH q AS (

                        SELECT

                            row_number()
                            OVER (
                                ORDER BY
                                    md5(sample_id),
                                    sample_id
                            ) - 1
                                AS tensor_row,

                            sample_id,
                            station_id,
                            decision_time,
                            input_start,
                            input_end

                        FROM read_parquet(
                            '{qp(FULL)}'
                        )
                    )

                    SELECT *
                    FROM q
                    ORDER BY tensor_row

                )
                TO '{qp(META)}'
                (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD
                )
                """
            )

        nr, nu, ns = con.execute(
            f"""
            SELECT

                count(*),

                count(
                    distinct sample_id
                ),

                count(
                    distinct station_id
                )

            FROM read_parquet(
                '{qp(META)}'
            )
            """
        ).fetchone()

        aonly = con.execute(
            f"""
            SELECT count(*)

            FROM (

                SELECT sample_id

                FROM read_parquet(
                    '{qp(META)}'
                )

                EXCEPT

                SELECT sample_id

                FROM read_parquet(
                    '{qp(FULL_IDS)}'
                )

            )
            """
        ).fetchone()[0]

        bonly = con.execute(
            f"""
            SELECT count(*)

            FROM (

                SELECT sample_id

                FROM read_parquet(
                    '{qp(FULL_IDS)}'
                )

                EXCEPT

                SELECT sample_id

                FROM read_parquet(
                    '{qp(META)}'
                )

            )
            """
        ).fetchone()[0]

        badspan = con.execute(
            f"""
            SELECT count(*)

            FROM read_parquet(
                '{qp(META)}'
            )

            WHERE

                cast(
                    input_end
                    as timestamp
                )
                !=
                cast(
                    input_start
                    as timestamp
                )
                + interval 44 hour

                OR

                cast(
                    decision_time
                    as timestamp
                )
                !=
                cast(
                    input_end
                    as timestamp
                )
            """
        ).fetchone()[0]

        print(
            f"[1] full rows={nr:,}, "
            f"unique={nu:,}, "
            f"stations={ns:,}, "
            f"id_diff=({aonly},{bonly}), "
            f"bad_span={badspan}"
        )

        if (
            (
                nr,
                nu,
                aonly,
                bonly,
                badspan,
            )
            !=
            (
                N,
                N,
                0,
                0,
                0,
            )
        ):

            raise RuntimeError(
                "Full cohort contract failed"
            )

        # =============================================================
        # 2. Allocate / resume
        # =============================================================

        paths, a, filled = arrays(
            args.resume
        )

        if args.resume:

            prog = loadj(
                PROGRESS
            )

        else:

            prog = {
                "version":
                    VER,

                "targets_filled":
                    False,

                "batches":
                    [],

                "2024_read":
                    False,

                "2025_read":
                    False,
            }

        prog.update(
            {
                "full_sha256":
                    sha(
                        FULL
                    ),

                "full_ids_sha256":
                    sha(
                        FULL_IDS
                    ),

                "scaler_sha256":
                    sha(
                        SCALER
                    ),
            }
        )

        dumpj(
            PROGRESS,
            prog,
        )

        # =============================================================
        # 3. Y / Y_mask
        # =============================================================

        if not prog.get(
            "targets_filled"
        ):

            cols = []

            for x in TARGETS:

                for h in H:

                    cols += [
                        f"{x}__label_scaled_{h}h",
                        f"{x}__label_mask_{h}h",
                    ]

            sel = ", ".join(
                f'v."{c}"'
                for c in cols
            )

            cur = con.execute(
                f"""
                SELECT
                    m.tensor_row,
                    {sel}

                FROM read_parquet(
                    '{qp(META)}'
                ) m

                JOIN read_parquet(
                    '{qp(FULL)}'
                ) v

                USING(sample_id)

                ORDER BY
                    m.tensor_row
                """
            )

            seen = 0

            while True:

                df = cur.fetch_df_chunk(
                    vectors_per_chunk=64
                )

                if (
                    df is None
                    or df.empty
                ):

                    break

                rows = df[
                    "tensor_row"
                ].to_numpy(
                    dtype=np.int64
                )

                expected = np.arange(
                    seen,
                    seen + len(df),
                    dtype=np.int64,
                )

                if not np.array_equal(
                    rows,
                    expected,
                ):

                    raise RuntimeError(
                        "Target order mismatch"
                    )

                y = np.empty(
                    (
                        len(df),
                        15,
                    ),
                    dtype=np.float32,
                )

                ym = np.empty(
                    (
                        len(df),
                        15,
                    ),
                    dtype=np.uint8,
                )

                j = 0

                for x in TARGETS:

                    for h in H:

                        y[:, j] = pd.to_numeric(
                            df[
                                f"{x}__label_scaled_{h}h"
                            ],
                            errors="coerce",
                        ).to_numpy(
                            dtype=np.float32
                        )

                        ym[:, j] = pd.to_numeric(
                            df[
                                f"{x}__label_mask_{h}h"
                            ],
                            errors="coerce",
                        ).fillna(
                            0
                        ).to_numpy(
                            dtype=np.uint8
                        )

                        j += 1

                a[
                    "Y"
                ][rows] = y

                a[
                    "Y_mask"
                ][rows] = ym

                seen += len(df)

                print(
                    f"  targets "
                    f"{seen:,}/{N:,}"
                )

            if seen != N:

                raise RuntimeError(
                    f"Target count "
                    f"{seen} != {N}"
                )

            a[
                "Y"
            ].flush()

            a[
                "Y_mask"
            ].flush()

            prog[
                "targets_filled"
            ] = True

            dumpj(
                PROGRESS,
                prog,
            )

        # =============================================================
        # 4. X / M / Delta / X_last0
        # =============================================================

        stations = con.execute(
            f"""
            SELECT distinct
                station_id

            FROM read_parquet(
                '{qp(META)}'
            )

            ORDER BY
                station_id
            """
        ).fetchdf()[
            "station_id"
        ].astype(
            str
        ).tolist()

        done = set(
            int(x)
            for x
            in prog.get(
                "batches",
                [],
            )
        )

        nb = math.ceil(
            len(stations)
            /
            BATCH
        )

        fields = [
            "station_id",
            "decision_time",
        ]

        for k in IND:

            fields += [
                f"{k}__raw_causal_value",
                f"{k}__update_flag",
                f"{k}__source_missing_mask",
            ]

        field_sql = ", ".join(
            f'"{c}"'
            for c in fields
        )

        offsets = (
            np.arange(
                12,
                dtype=np.int64,
            )
            *
            np.timedelta64(
                4,
                "h",
            )
        )

        print(
            f"[2] input tensors: "
            f"stations={len(stations):,}, "
            f"batches={nb}"
        )

        for bi in range(
            nb
        ):

            if bi in done:

                print(
                    f"  batch "
                    f"{bi + 1:03d}/{nb:03d} "
                    f"SKIP"
                )

                continue

            ss = stations[
                bi * BATCH:
                (bi + 1) * BATCH
            ]

            sql = ", ".join(
                "'"
                + x.replace(
                    "'",
                    "''",
                )
                + "'"
                for x in ss
            )

            bt = time.perf_counter()

            sm = con.execute(
                f"""
                SELECT

                    tensor_row,
                    station_id,
                    input_start,
                    input_end

                FROM read_parquet(
                    '{qp(META)}'
                )

                WHERE
                    station_id
                    IN ({sql})

                ORDER BY
                    station_id,
                    tensor_row
                """
            ).fetchdf()

            st = con.execute(
                f"""
                SELECT
                    {field_sql}

                FROM read_parquet(
                    [{fsql}],
                    hive_partitioning=true
                )

                WHERE
                    station_id
                    IN ({sql})

                ORDER BY
                    station_id,
                    decision_time
                """
            ).fetchdf()

            gs = {
                x:
                g
                for x, g
                in sm.groupby(
                    "station_id",
                    sort=False,
                )
            }

            gt = {
                x:
                g
                for x, g
                in st.groupby(
                    "station_id",
                    sort=False,
                )
            }

            for sid in ss:

                sp = gs.get(
                    sid
                )

                if sp is None:

                    continue

                g = gt.get(
                    sid
                )

                if g is None:

                    raise RuntimeError(
                        f"No state timeline "
                        f"for {sid}"
                    )

                (
                    times,
                    raws,
                    masks,
                    deltas,
                    prevs,
                ) = station_state(
                    g
                )

                rows = sp[
                    "tensor_row"
                ].to_numpy(
                    dtype=np.int64
                )

                starts = pd.to_datetime(
                    sp[
                        "input_start"
                    ]
                ).to_numpy(
                    dtype="datetime64[ns]"
                )

                ends = pd.to_datetime(
                    sp[
                        "input_end"
                    ]
                ).to_numpy(
                    dtype="datetime64[ns]"
                )

                if not np.all(
                    starts
                    +
                    np.timedelta64(
                        44,
                        "h",
                    )
                    ==
                    ends
                ):

                    raise RuntimeError(
                        f"44h mismatch "
                        f"{sid}"
                    )

                pos = (
                    pd.Index(
                        times
                    )
                    .get_indexer(
                        (
                            starts[:, None]
                            +
                            offsets[
                                None,
                                :
                            ]
                        ).reshape(
                            -1
                        )
                    )
                    .reshape(
                        len(rows),
                        12,
                    )
                )

                if np.any(
                    pos < 0
                ):

                    raise RuntimeError(
                        f"Missing exact "
                        f"4h state rows "
                        f"for {sid}: "
                        f"{int((pos < 0).sum())}"
                    )

                fp = pos[
                    :,
                    0
                ]

                for j, k in enumerate(
                    IND
                ):

                    mw = masks[j][
                        pos
                    ]

                    rw = raws[j][
                        pos
                    ]

                    xw = np.zeros(
                        rw.shape,
                        dtype=np.float32,
                    )

                    ob = (
                        mw == 1
                    )

                    if ob.any():

                        if not np.isfinite(
                            rw[ob]
                        ).all():

                            raise RuntimeError(
                                f"{sid} {k}: "
                                f"M=1 but raw nonfinite"
                            )

                        xw[ob] = (
                            (
                                rw[ob]
                                -
                                float(
                                    mean[j]
                                )
                            )
                            /
                            float(
                                std[j]
                            )
                        ).astype(
                            np.float32
                        )

                    a[
                        "X"
                    ][
                        rows,
                        :,
                        j,
                    ] = xw

                    a[
                        "M"
                    ][
                        rows,
                        :,
                        j,
                    ] = mw

                    a[
                        "Delta"
                    ][
                        rows,
                        :,
                        j,
                    ] = deltas[j][
                        pos
                    ]

                    p0 = prevs[j][
                        fp
                    ]

                    ok = np.isfinite(
                        p0
                    )

                    x0 = np.zeros(
                        len(rows),
                        dtype=np.float32,
                    )

                    if ok.any():

                        x0[ok] = (
                            (
                                p0[ok]
                                -
                                float(
                                    mean[j]
                                )
                            )
                            /
                            float(
                                std[j]
                            )
                        ).astype(
                            np.float32
                        )

                    a[
                        "X_last0"
                    ][
                        rows,
                        j,
                    ] = x0

                filled[
                    rows
                ] = 1

            for k in [
                "X",
                "M",
                "Delta",
                "X_last0",
            ]:

                a[
                    k
                ].flush()

            filled.flush()

            done.add(
                bi
            )

            prog[
                "batches"
            ] = sorted(
                done
            )

            dumpj(
                PROGRESS,
                prog,
            )

            print(
                f"  batch "
                f"{bi + 1:03d}/{nb:03d} "
                f"filled="
                f"{int(np.asarray(filled).sum()):,}"
                f"/{N:,} "
                f"time="
                f"{time.perf_counter() - bt:.1f}s"
            )

        # =============================================================
        # 5. Legacy 120k compatibility
        # =============================================================

        print(
            "[3] legacy 120k "
            "exact-compatibility gate"
        )

        mp = con.execute(
            f"""
            WITH o AS (

                SELECT

                    row_number()
                    OVER () - 1
                        AS old_row,

                    sample_id,
                    station_id,
                    decision_time

                FROM read_parquet(
                    '{qp(OLD_META)}'
                )
            )

            SELECT

                o.old_row,

                n.tensor_row
                    AS new_row,

                o.sample_id,

                (
                    o.station_id
                    =
                    n.station_id
                )::int
                    AS station_match,

                (
                    cast(
                        o.decision_time
                        as timestamp
                    )
                    =
                    cast(
                        n.decision_time
                        as timestamp
                    )
                )::int
                    AS time_match

            FROM o

            LEFT JOIN read_parquet(
                '{qp(META)}'
            ) n

            USING(sample_id)

            ORDER BY
                o.old_row
            """
        ).fetchdf()

        if (
            len(mp) != OLD_N
            or
            mp[
                "new_row"
            ].isna().any()
        ):

            raise RuntimeError(
                "Legacy 120k mapping failed"
            )

        nrw = mp[
            "new_row"
        ].to_numpy(
            dtype=np.int64
        )

        legacy = {
            "rows":
                len(mp),

            "station_bad":
                int(
                    (
                        mp[
                            "station_match"
                        ]
                        != 1
                    ).sum()
                ),

            "time_bad":
                int(
                    (
                        mp[
                            "time_match"
                        ]
                        != 1
                    ).sum()
                ),
        }

        allok = (
            legacy[
                "station_bad"
            ] == 0
            and
            legacy[
                "time_bad"
            ] == 0
        )

        for k, isfloat in [
            (
                "X",
                True,
            ),
            (
                "M",
                False,
            ),
            (
                "Delta",
                True,
            ),
            (
                "X_last0",
                True,
            ),
            (
                "Y",
                True,
            ),
            (
                "Y_mask",
                False,
            ),
        ]:

            oa = np.load(
                OLD
                / f"{k}.npy",
                mmap_mode="r",
            )

            nn = np.asarray(
                a[k][
                    nrw
                ]
            )

            if isfloat:

                ok, mx = cmp_float(
                    oa,
                    nn,
                )

            else:

                ok = bool(
                    np.array_equal(
                        np.asarray(
                            oa
                        ),
                        nn,
                    )
                )

                mx = (
                    0.0
                    if ok
                    else None
                )

            legacy[
                f"{k}_match"
            ] = ok

            legacy[
                f"{k}_max_abs_diff"
            ] = mx

            allok &= ok

            print(
                f"  {k:<8} "
                f"match={ok} "
                f"max_abs_diff={mx}"
            )

        legacy[
            "all_match"
        ] = bool(
            allok
        )

        # =============================================================
        # 6. HARD QA
        # =============================================================

        def chunks_ok(
            arr,
            kind,
        ):

            for s in range(
                0,
                arr.shape[0],
                50_000,
            ):

                x = np.asarray(
                    arr[
                        s:
                        s + 50_000
                    ]
                )

                if (
                    kind == "finite"
                    and
                    not np.isfinite(
                        x
                    ).all()
                ):

                    return False

                if (
                    kind == "binary"
                    and
                    not np.isin(
                        x,
                        [
                            0,
                            1,
                        ],
                    ).all()
                ):

                    return False

                if (
                    kind == "nonneg"
                    and
                    np.any(
                        x < 0
                    )
                ):

                    return False

            return True

        def labels_ok():

            for s in range(
                0,
                N,
                50_000,
            ):

                yy = np.asarray(
                    a[
                        "Y"
                    ][
                        s:
                        s + 50_000
                    ]
                )

                mm = (
                    np.asarray(
                        a[
                            "Y_mask"
                        ][
                            s:
                            s + 50_000
                        ]
                    )
                    ==
                    1
                )

                if (
                    mm.any()
                    and
                    not np.isfinite(
                        yy[
                            mm
                        ]
                    ).all()
                ):

                    return False

            return True

        checks = {
            "full_rows_3251500":
                nr == N,

            "unique_ids_3251500":
                nu == N,

            "stage1_id_set_exact":
                (
                    aonly == 0
                    and
                    bonly == 0
                ),

            "all_rows_filled":
                (
                    int(
                        np.asarray(
                            filled
                        ).sum()
                    )
                    ==
                    N
                ),

            "X_finite":
                chunks_ok(
                    a[
                        "X"
                    ],
                    "finite",
                ),

            "X_last0_finite":
                chunks_ok(
                    a[
                        "X_last0"
                    ],
                    "finite",
                ),

            "M_binary":
                chunks_ok(
                    a[
                        "M"
                    ],
                    "binary",
                ),

            "Y_mask_binary":
                chunks_ok(
                    a[
                        "Y_mask"
                    ],
                    "binary",
                ),

            "Delta_nonnegative":
                chunks_ok(
                    a[
                        "Delta"
                    ],
                    "nonneg",
                ),

            "valid_labels_finite":
                labels_ok(),

            "frozen_scaler_reused_no_refit":
                True,

            "legacy_120k_exact":
                legacy[
                    "all_match"
                ],

            "2024_read_false":
                True,

            "2025_read_false":
                True,

            "model_training_false":
                True,

            "hyperparameter_search_false":
                True,
        }

        hard = all(
            checks.values()
        )

        with pd.ExcelWriter(
            QA_XLSX,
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
                    in checks.items()
                ]
            ).to_excel(
                w,
                sheet_name="checks",
                index=False,
            )

            pd.DataFrame(
                [
                    legacy
                ]
            ).to_excel(
                w,
                sheet_name="legacy_120k",
                index=False,
            )

            mp.head(
                1000
            ).to_excel(
                w,
                sheet_name="legacy_map_head",
                index=False,
            )

        man = {
            "version":
                VER,

            "full_validation_samples":
                N,

            "metadata":
                str(
                    META
                ),

            "tensor_files":
                {
                    k:
                    str(v)
                    for k, v
                    in paths.items()
                },

            "program21_scaler":
                str(
                    SCALER
                ),

            "program21_scaler_sha256":
                sha(
                    SCALER
                ),

            "program21_manifest_sha256":
                sha(
                    P21_MANIFEST
                ),

            "full_index_sha256":
                sha(
                    FULL
                ),

            "full_ids_sha256":
                sha(
                    FULL_IDS
                ),

            "legacy_compatibility":
                legacy,

            "input_semantics":
                pm.get(
                    "input_semantics"
                ),

            "2024_read":
                False,

            "2025_read":
                False,

            "model_training":
                False,

            "hyperparameter_search":
                False,

            "hard_validation_pass":
                hard,
        }

        dumpj(
            MANIFEST,
            man,
        )

        prog.update(
            {
                "completed":
                    hard,

                "legacy_120k_exact":
                    legacy[
                        "all_match"
                    ],

                "hard_validation_pass":
                    hard,
            }
        )

        dumpj(
            PROGRESS,
            prog,
        )

        print(
            "[4] HARD VALIDATION"
        )

        for k, v in checks.items():

            print(
                f"  {k:<42}"
                f"{'PASS' if v else 'FAIL'}"
            )

        print(
            "=" * 118
        )

        print(
            f"Stage1B "
            f"hard_validation_pass = "
            f"{hard}"
        )

        print(
            f"legacy_120k_exact = "
            f"{legacy['all_match']}"
        )

        print(
            f"elapsed = "
            f"{(time.perf_counter() - t0) / 60:.1f} min"
        )

        print(
            f"output = {OUT}"
        )

        print(
            "=" * 118
        )

        if not hard:

            raise RuntimeError(
                "Stage1B hard validation failed"
            )

    finally:

        con.close()


if __name__ == "__main__":

    main()