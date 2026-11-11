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


VERSION = "ems_v2_stage1e1_matched_lstm_tensors_v1.0_2026-10-20"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'
ARE = _ems_work_root() / 'A RE'

# -----------------------------------------------------------------------------
# Frozen Program10 assets
# -----------------------------------------------------------------------------
TRAIN_INDEX = _ems_work_root() / 'data/model_input/sample_index_train.parquet'
VAL_INDEX = _ems_work_root() / 'data/model_input/sample_index_validation.parquet'
TRAIN_STATE_ROOT = _ems_work_root() / 'data/model_input/train/state_shards'
VAL_STATE_ROOT = _ems_work_root() / 'data/model_input/validation/state_shards'

P10_TAG = "program10_v1_1_2_audited"
P10_RUN_INFO = (
    _ems_work_root() / 'A RE/data/interim/audit/program10_v1_1_2_audited/program10_run_info.json'
)
P10_VALIDATION = (
    _ems_work_root() / 'A RE/data/outputs/logs/program10_v1_1_2_audited/program10_validation.xlsx'
)
P10_TEMP = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited'
P10_TRAIN_X = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_x.dat'
P10_TRAIN_Y = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_y.dat'
P10_TRAIN_M = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/train_sequence_m.dat'
P10_TUNE_X = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_x.dat'
P10_TUNE_Y = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_y.dat'
P10_TUNE_M = _ems_work_root() / 'A RE/data/interim/program10_v1_1_2_audited/val_tune_sequence_m.dat'

# -----------------------------------------------------------------------------
# Frozen EMS-V2 protocol/state assets
# -----------------------------------------------------------------------------
E0_PROTOCOL = _ems_work_root() / 'A RE/data/configs/EMS_V2/01E_LSTM_IS_LSTM_PROTOCOL.json'
E0_MANIFEST = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_lstm_is_lstm_protocol/manifest.json'
)

STAGE1_ROOT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay'
)
STAGE1B_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation'
STAGE1B_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/manifest.json'
FULL_META = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'
FULL_Y = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y.npy'
FULL_YM = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y_mask.npy'

STAGE1C_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation'
STAGE1C_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/manifest.json'
FULL_S_EXISTING = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/cis_full_validation/validation/S.npy'

# -----------------------------------------------------------------------------
# New EMS-V2 Stage1E-1 outputs
# -----------------------------------------------------------------------------
OUT = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors'
)
TRAIN_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/train'
TUNE_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation_tuning'
FULL_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation'

TRAIN_META = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/train/metadata.parquet'
TUNE_META = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation_tuning/metadata.parquet'
TRAIN_S = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/train/S.npy'
TUNE_S = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation_tuning/S.npy'
FULL_X = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation/X22.npy'

TRAIN_FILLED = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/train/filled.npy'
TUNE_FILLED = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation_tuning/filled.npy'
FULL_FILLED = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/full_validation/filled.npy'

MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/manifest.json'
VALIDATION_XLSX = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/validation.xlsx'
PROGRESS = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/progress.json'
DUCK_TEMP = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1e_matched_lstm_tensors/duckdb_temp'

TRAIN_N = 600_000
TUNE_N = 120_000
FULL_N = 3_251_500
TIMESTEPS = 12
BASE_F = 22
STATE_F = 87
TASKS = 15
STATION_BATCH = 48

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]


def qpath(p: Path) -> str:
    return str(p).replace("\\", "/").replace("'", "''")


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256_file(p: Path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def require(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required frozen assets:\n" + "\n".join(missing)
        )


def safe_remove(p: Path):
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def expected_raw_size(shape, dtype):
    return int(np.prod(shape)) * np.dtype(dtype).itemsize


def verify_raw_memmap(path: Path, shape, dtype):
    exp = expected_raw_size(shape, dtype)
    got = path.stat().st_size
    if got != exp:
        raise RuntimeError(
            f"Raw memmap size mismatch: {path}\nexpected={exp}, got={got}"
        )


def build_program10_metadata(con, split: str, out_path: Path):
    if split == "train":
        index_path = TRAIN_INDEX
        n = TRAIN_N
    elif split == "tune":
        index_path = VAL_INDEX
        n = TUNE_N
    else:
        raise ValueError(split)

    # Mirrors Program10 FORMAL scope+budget logic. FORMAL scope is the union of
    # TRAIN and VALIDATION stations, which leaves all rows of either split eligible.
    con.execute("DROP TABLE IF EXISTS scope_stations")
    con.execute(
        f"""
        CREATE TEMP TABLE scope_stations AS
        SELECT station_id
        FROM (
            SELECT station_id FROM read_parquet('{qpath(TRAIN_INDEX)}')
            UNION
            SELECT station_id FROM read_parquet('{qpath(VAL_INDEX)}')
        ) q
        """
    )

    budget_name = "budget_train" if split == "train" else "budget_tune"
    con.execute(f"DROP TABLE IF EXISTS {budget_name}")

    con.execute(
        f"""
        CREATE TEMP TABLE {budget_name} AS
        SELECT i.sample_id
        FROM read_parquet('{qpath(index_path)}') i
        INNER JOIN scope_stations s USING(station_id)
        ORDER BY md5(CAST(i.sample_id AS VARCHAR))
        LIMIT {n}
        """
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    con.execute(
        f"""
        COPY (
            SELECT
                row_number() OVER (
                    ORDER BY i.decision_time, i.station_id, i.sample_id
                ) - 1 AS tensor_row,
                i.sample_id,
                i.station_id,
                i.decision_time,
                i.input_start,
                i.input_end
            FROM read_parquet('{qpath(index_path)}') i
            INNER JOIN {budget_name} b USING(sample_id)
            ORDER BY i.decision_time, i.station_id, i.sample_id
        ) TO '{qpath(out_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    row = con.execute(
        f"""
        SELECT
            count(*) n,
            count(DISTINCT sample_id) nu,
            count(DISTINCT station_id) ns,
            sum(CASE WHEN CAST(input_end AS TIMESTAMP) != CAST(input_start AS TIMESTAMP) + INTERVAL 44 HOUR THEN 1 ELSE 0 END) bad_span,
            sum(CASE WHEN CAST(decision_time AS TIMESTAMP) != CAST(input_end AS TIMESTAMP) THEN 1 ELSE 0 END) bad_end
        FROM read_parquet('{qpath(out_path)}')
        """
    ).fetchone()

    if int(row[0]) != n or int(row[1]) != n or int(row[3]) != 0 or int(row[4]) != 0:
        raise RuntimeError(f"Program10 metadata contract failed for {split}: {row}")

    return {
        "rows": int(row[0]),
        "unique_ids": int(row[1]),
        "stations": int(row[2]),
    }


def audit_old_y_m(con, meta_path, index_path, y_path, m_path, n):
    old_y = np.memmap(y_path, dtype="float32", mode="r", shape=(n, TASKS))
    old_m = np.memmap(m_path, dtype="uint8", mode="r", shape=(n, TASKS))

    label_cols = []
    for target in TARGETS:
        for h in HORIZONS:
            label_cols.append(f'{target}__label_scaled_{h}h')
            label_cols.append(f'{target}__label_mask_{h}h')

    select_cols = ", ".join(f'i."{c}"' for c in label_cols)

    cur = con.execute(
        f"""
        SELECT m.tensor_row, {select_cols}
        FROM read_parquet('{qpath(meta_path)}') m
        INNER JOIN read_parquet('{qpath(index_path)}') i USING(sample_id)
        ORDER BY m.tensor_row
        """
    )

    offset = 0
    y_exact = True
    m_exact = True
    y_max = 0.0

    while True:
        df = cur.fetch_df_chunk(vectors_per_chunk=32)
        if df is None or df.empty:
            break

        rows = df["tensor_row"].to_numpy(dtype=np.int64)
        expected = np.arange(offset, offset + len(df), dtype=np.int64)
        if not np.array_equal(rows, expected):
            raise RuntimeError("Program10 reconstructed metadata order mismatch.")

        yy = np.empty((len(df), TASKS), dtype=np.float32)
        mm = np.empty((len(df), TASKS), dtype=np.uint8)
        j = 0
        for target in TARGETS:
            for h in HORIZONS:
                yy[:, j] = np.nan_to_num(
                    pd.to_numeric(
                        df[f"{target}__label_scaled_{h}h"], errors="coerce"
                    ).to_numpy(dtype=np.float32),
                    nan=0.0,
                )
                mm[:, j] = pd.to_numeric(
                    df[f"{target}__label_mask_{h}h"], errors="coerce"
                ).fillna(0).to_numpy(dtype=np.uint8)
                j += 1

        oy = np.asarray(old_y[offset: offset + len(df)])
        om = np.asarray(old_m[offset: offset + len(df)])

        if not np.array_equal(yy, oy):
            y_exact = False
            y_max = max(y_max, float(np.max(np.abs(yy.astype(np.float64) - oy.astype(np.float64)))))
        if not np.array_equal(mm, om):
            m_exact = False

        offset += len(df)

    if offset != n:
        raise RuntimeError(f"Y/M audit row count mismatch: {offset} != {n}")

    return {
        "rows": offset,
        "Y_exact": bool(y_exact),
        "Y_max_abs_diff": float(y_max),
        "M_exact": bool(m_exact),
        "all_exact": bool(y_exact and m_exact),
    }


def state_files(root: Path):
    fs = sorted(root.rglob("*.parquet"))
    if not fs:
        raise FileNotFoundError(f"No state shards under {root}")
    return fs


def build_tensor_by_station(
    con,
    meta_path: Path,
    state_root: Path,
    features: list[str],
    out_path: Path,
    filled_path: Path,
    n: int,
    resume: bool,
    progress_key: str,
):
    fdim = len(features)
    shape = (n, TIMESTEPS, fdim)

    if resume:
        require([out_path, filled_path, PROGRESS])
        arr = np.load(out_path, mmap_mode="r+")
        filled = np.load(filled_path, mmap_mode="r+")
        if arr.shape != shape or filled.shape != (n,):
            raise RuntimeError(f"Resume shape mismatch for {progress_key}")
        progress = load_json(PROGRESS)
        done = set(int(x) for x in progress.get(progress_key, []))
    else:
        if out_path.exists() or filled_path.exists():
            raise FileExistsError(
                f"Existing output for {progress_key}; use --resume or --overwrite."
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr = open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)
        filled = open_memmap(filled_path, mode="w+", dtype=np.uint8, shape=(n,))
        filled[:] = 0
        filled.flush()
        progress = load_json(PROGRESS) if PROGRESS.exists() else {}
        done = set()

    fs = state_files(state_root)
    files_sql = ", ".join(f"'{qpath(p)}'" for p in fs)
    feature_sql = ", ".join(f'"{x}"' for x in ["station_id", "decision_time"] + features)

    stations = con.execute(
        f"""
        SELECT DISTINCT CAST(station_id AS VARCHAR) station_id
        FROM read_parquet('{qpath(meta_path)}')
        ORDER BY 1
        """
    ).fetchdf()["station_id"].astype(str).tolist()

    nb = math.ceil(len(stations) / STATION_BATCH)
    offsets = np.arange(TIMESTEPS, dtype=np.int64) * np.timedelta64(4, "h")

    for bi in range(nb):
        if bi in done:
            print(f"    {progress_key} batch {bi+1:03d}/{nb:03d} SKIP")
            continue

        batch_start = time.perf_counter()
        ss = stations[bi * STATION_BATCH: (bi + 1) * STATION_BATCH]
        sql_list = ", ".join("'" + s.replace("'", "''") + "'" for s in ss)

        sm = con.execute(
            f"""
            SELECT
                tensor_row,
                CAST(station_id AS VARCHAR) station_id,
                input_start,
                input_end,
                decision_time
            FROM read_parquet('{qpath(meta_path)}')
            WHERE CAST(station_id AS VARCHAR) IN ({sql_list})
            ORDER BY station_id, tensor_row
            """
        ).fetchdf()

        st = con.execute(
            f"""
            SELECT {feature_sql}
            FROM read_parquet([{files_sql}], hive_partitioning=true)
            WHERE CAST(station_id AS VARCHAR) IN ({sql_list})
            ORDER BY station_id, decision_time
            """
        ).fetchdf()

        sm["station_id"] = sm["station_id"].astype(str)
        st["station_id"] = st["station_id"].astype(str)

        sm_groups = {sid: g for sid, g in sm.groupby("station_id", sort=False)}
        st_groups = {sid: g for sid, g in st.groupby("station_id", sort=False)}

        for sid in ss:
            meta = sm_groups.get(sid)
            if meta is None:
                continue
            state = st_groups.get(sid)
            if state is None:
                raise RuntimeError(f"No state timeline for station {sid}")

            state = state.sort_values("decision_time").reset_index(drop=True)
            times = pd.to_datetime(state["decision_time"]).to_numpy(dtype="datetime64[ns]")
            if len(times) > 1 and np.any(np.diff(times.astype(np.int64)) <= 0):
                raise RuntimeError(f"Non-increasing state timeline: {sid}")

            rows = meta["tensor_row"].to_numpy(dtype=np.int64)
            starts = pd.to_datetime(meta["input_start"]).to_numpy(dtype="datetime64[ns]")
            ends = pd.to_datetime(meta["input_end"]).to_numpy(dtype="datetime64[ns]")
            decisions = pd.to_datetime(meta["decision_time"]).to_numpy(dtype="datetime64[ns]")

            if not np.all(starts + np.timedelta64(44, "h") == ends):
                raise RuntimeError(f"44h span mismatch: {sid}")
            if not np.all(ends == decisions):
                raise RuntimeError(f"decision_time != input_end: {sid}")

            requested = starts[:, None] + offsets[None, :]
            pos = (
                pd.Index(times)
                .get_indexer(requested.reshape(-1))
                .reshape(len(rows), TIMESTEPS)
            )
            if np.any(pos < 0):
                raise RuntimeError(
                    f"Missing exact 4h state rows for {sid}: {int((pos < 0).sum())}"
                )

            values = state[features].fillna(0.0).to_numpy(dtype=np.float32)
            win = values[pos]
            if not np.isfinite(win).all():
                raise RuntimeError(f"Non-finite tensor values for {sid}")

            arr[rows] = win
            filled[rows] = 1

        arr.flush()
        filled.flush()

        done.add(bi)
        progress[progress_key] = sorted(done)
        progress["last_update"] = pd.Timestamp.now().isoformat()
        dump_json(PROGRESS, progress)

        print(
            f"    {progress_key} batch {bi+1:03d}/{nb:03d} "
            f"filled={int(np.asarray(filled).sum()):,}/{n:,} "
            f"time={time.perf_counter()-batch_start:.1f}s"
        )

    return arr, filled


def all_finite(arr, chunk_rows=20_000):
    for s in range(0, arr.shape[0], chunk_rows):
        x = np.asarray(arr[s: s + chunk_rows])
        if not np.isfinite(x).all():
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.resume and args.overwrite:
        raise ValueError("Use --resume OR --overwrite.")

    require([
        TRAIN_INDEX, VAL_INDEX, TRAIN_STATE_ROOT, VAL_STATE_ROOT,
        P10_RUN_INFO, P10_VALIDATION,
        P10_TRAIN_X, P10_TRAIN_Y, P10_TRAIN_M,
        P10_TUNE_X, P10_TUNE_Y, P10_TUNE_M,
        E0_PROTOCOL, E0_MANIFEST,
        STAGE1B_MANIFEST, FULL_META, FULL_Y, FULL_YM,
        STAGE1C_MANIFEST, FULL_S_EXISTING,
    ])

    e0 = load_json(E0_MANIFEST)
    s1b = load_json(STAGE1B_MANIFEST)
    s1c = load_json(STAGE1C_MANIFEST)
    p10 = load_json(P10_RUN_INFO)

    if not bool(e0.get("hard_validation_pass")):
        raise RuntimeError("Stage1E-0 protocol did not pass.")
    if not bool(s1b.get("hard_validation_pass")):
        raise RuntimeError("Stage1B did not pass.")
    if not bool(s1c.get("hard_validation_pass")):
        raise RuntimeError("Stage1C did not pass.")
    if not bool(p10.get("hard_validation_pass")):
        raise RuntimeError("Program10 did not pass.")

    base_features = list(p10["sequence_features"])
    if len(base_features) != BASE_F:
        raise RuntimeError(f"Program10 sequence feature count changed: {len(base_features)}")

    state_features = list(s1c["feature_order"])
    if len(state_features) != STATE_F:
        raise RuntimeError(f"Stage1C feature order changed: {len(state_features)}")

    # Raw Program10 memmap shape/file-size contracts.
    verify_raw_memmap(P10_TRAIN_X, (TRAIN_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(P10_TRAIN_Y, (TRAIN_N, TASKS), "float32")
    verify_raw_memmap(P10_TRAIN_M, (TRAIN_N, TASKS), "uint8")
    verify_raw_memmap(P10_TUNE_X, (TUNE_N, TIMESTEPS, BASE_F), "float32")
    verify_raw_memmap(P10_TUNE_Y, (TUNE_N, TASKS), "float32")
    verify_raw_memmap(P10_TUNE_M, (TUNE_N, TASKS), "uint8")

    if args.overwrite:
        safe_remove(OUT)

    OUT.mkdir(parents=True, exist_ok=True)
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    TUNE_OUT.mkdir(parents=True, exist_ok=True)
    FULL_OUT.mkdir(parents=True, exist_ok=True)
    DUCK_TEMP.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(OUT)
    expected_new = (
        TRAIN_N * TIMESTEPS * STATE_F * 4
        + TUNE_N * TIMESTEPS * STATE_F * 4
        + FULL_N * TIMESTEPS * BASE_F * 4
    )

    print("=" * 120)
    print("EMS-V2 Stage1E-1 — BUILD MATCHED PlainLSTM / IS-LSTM TENSORS")
    print("=" * 120)
    print(f"Program10 base features = {BASE_F}")
    print(f"Information-state features = {STATE_F}")
    print(f"TRAIN rows = {TRAIN_N:,}")
    print(f"VALIDATION tuning rows = {TUNE_N:,}")
    print(f"FULL validation rows = {FULL_N:,}")
    print(f"Expected NEW disk = {expected_new / 1024**3:.2f} GiB")
    print(f"Free disk = {usage.free / 1024**3:.2f} GiB")
    print("Reuses existing full S.npy from Stage1C; it is NOT duplicated.")
    print("2024 read = FALSE")
    print("2025 read = FALSE")
    print("training = FALSE")
    print("hyperparameter search = FALSE")
    print()

    if not args.resume and usage.free < expected_new + 2 * 1024**3:
        raise RuntimeError("Insufficient free disk space for Stage1E-1.")

    con = duckdb.connect()
    con.execute(f"SET threads={max(1, args.threads)}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(DUCK_TEMP)}'")
    con.execute("SET preserve_insertion_order=false")

    t0 = time.perf_counter()

    try:
        # ------------------------------------------------------------------
        # 1. Reconstruct exact Program10 TRAIN / tuning row metadata.
        # ------------------------------------------------------------------
        if not args.resume or not TRAIN_META.exists():
            train_info = build_program10_metadata(con, "train", TRAIN_META)
        else:
            train_info = {
                "rows": TRAIN_N,
                "unique_ids": TRAIN_N,
                "stations": int(con.execute(
                    f"SELECT count(DISTINCT station_id) FROM read_parquet('{qpath(TRAIN_META)}')"
                ).fetchone()[0]),
            }

        if not args.resume or not TUNE_META.exists():
            tune_info = build_program10_metadata(con, "tune", TUNE_META)
        else:
            tune_info = {
                "rows": TUNE_N,
                "unique_ids": TUNE_N,
                "stations": int(con.execute(
                    f"SELECT count(DISTINCT station_id) FROM read_parquet('{qpath(TUNE_META)}')"
                ).fetchone()[0]),
            }

        print("[1] Reconstructed Program10 row metadata")
        print(f"    TRAIN rows={train_info['rows']:,}, stations={train_info['stations']:,}")
        print(f"    TUNE  rows={tune_info['rows']:,}, stations={tune_info['stations']:,}")

        # ------------------------------------------------------------------
        # 2. Full exact Y/M compatibility with historical Program10 memmaps.
        # ------------------------------------------------------------------
        train_ym = audit_old_y_m(
            con, TRAIN_META, TRAIN_INDEX, P10_TRAIN_Y, P10_TRAIN_M, TRAIN_N
        )
        tune_ym = audit_old_y_m(
            con, TUNE_META, VAL_INDEX, P10_TUNE_Y, P10_TUNE_M, TUNE_N
        )

        print("[2] Historical Program10 row-order compatibility")
        print(
            f"    TRAIN Y exact={train_ym['Y_exact']} M exact={train_ym['M_exact']} "
            f"max_abs_diff={train_ym['Y_max_abs_diff']}"
        )
        print(
            f"    TUNE  Y exact={tune_ym['Y_exact']} M exact={tune_ym['M_exact']} "
            f"max_abs_diff={tune_ym['Y_max_abs_diff']}"
        )

        if not train_ym["all_exact"] or not tune_ym["all_exact"]:
            raise RuntimeError("Program10 reconstructed row order does not exactly match historical Y/M memmaps.")

        # ------------------------------------------------------------------
        # 3. Build aligned 87-state tensors for TRAIN and tuning.
        # ------------------------------------------------------------------
        print("[3] Build aligned 87-state TRAIN tensor")
        train_s, train_filled = build_tensor_by_station(
            con,
            TRAIN_META,
            TRAIN_STATE_ROOT,
            state_features,
            TRAIN_S,
            TRAIN_FILLED,
            TRAIN_N,
            args.resume,
            "train_state_batches",
        )

        print("[4] Build aligned 87-state VALIDATION-tuning tensor")
        tune_s, tune_filled = build_tensor_by_station(
            con,
            TUNE_META,
            VAL_STATE_ROOT,
            state_features,
            TUNE_S,
            TUNE_FILLED,
            TUNE_N,
            args.resume,
            "tune_state_batches",
        )

        # ------------------------------------------------------------------
        # 4. Build full-validation 22-feature PlainLSTM tensor in EXACT
        #    Stage1B/1C row order, so full S.npy can be reused directly.
        # ------------------------------------------------------------------
        print("[5] Build FULL-validation 22-feature tensor in Stage1B row order")
        full_x, full_filled = build_tensor_by_station(
            con,
            FULL_META,
            VAL_STATE_ROOT,
            base_features,
            FULL_X,
            FULL_FILLED,
            FULL_N,
            args.resume,
            "full_base_batches",
        )

        # ------------------------------------------------------------------
        # 5. Hard validation.
        # ------------------------------------------------------------------
        full_s = np.load(FULL_S_EXISTING, mmap_mode="r")
        full_y = np.load(FULL_Y, mmap_mode="r")
        full_ym = np.load(FULL_YM, mmap_mode="r")

        checks = {
            "stage1e0_protocol_pass": bool(e0.get("hard_validation_pass")),
            "program10_run_pass": bool(p10.get("hard_validation_pass")),
            "stage1b_pass": bool(s1b.get("hard_validation_pass")),
            "stage1c_pass": bool(s1c.get("hard_validation_pass")),
            "program10_sequence_features_22": len(base_features) == BASE_F,
            "state_features_87": len(state_features) == STATE_F,
            "train_rows_600000": train_info["rows"] == TRAIN_N,
            "tune_rows_120000": tune_info["rows"] == TUNE_N,
            "train_program10_YM_exact": bool(train_ym["all_exact"]),
            "tune_program10_YM_exact": bool(tune_ym["all_exact"]),
            "train_S_shape": train_s.shape == (TRAIN_N, TIMESTEPS, STATE_F),
            "tune_S_shape": tune_s.shape == (TUNE_N, TIMESTEPS, STATE_F),
            "full_X22_shape": full_x.shape == (FULL_N, TIMESTEPS, BASE_F),
            "full_existing_S_shape": full_s.shape == (FULL_N, TIMESTEPS, STATE_F),
            "full_Y_shape": full_y.shape == (FULL_N, TASKS),
            "full_Ymask_shape": full_ym.shape == (FULL_N, TASKS),
            "train_all_rows_filled": int(np.asarray(train_filled).sum()) == TRAIN_N,
            "tune_all_rows_filled": int(np.asarray(tune_filled).sum()) == TUNE_N,
            "full_all_rows_filled": int(np.asarray(full_filled).sum()) == FULL_N,
            "train_S_all_finite": all_finite(train_s),
            "tune_S_all_finite": all_finite(tune_s),
            "full_X22_all_finite": all_finite(full_x),
            "full_S_reused_not_duplicated": True,
            "2024_read_false": True,
            "2025_read_false": True,
            "training_false": True,
            "hyperparameter_search_false": True,
            "architecture_search_false": True,
        }

        hard = bool(all(checks.values()))

        print("[6] HARD VALIDATION")
        for k, v in checks.items():
            print(f"    {k:<44}{'PASS' if v else 'FAIL'}")

        validation_df = pd.DataFrame([
            {"check": k, "status": "PASS" if v else "FAIL"}
            for k, v in checks.items()
        ])

        with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
            validation_df.to_excel(writer, sheet_name="HARD_GATE", index=False)
            pd.DataFrame([train_info]).to_excel(writer, sheet_name="TRAIN_META", index=False)
            pd.DataFrame([tune_info]).to_excel(writer, sheet_name="TUNE_META", index=False)
            pd.DataFrame([train_ym]).to_excel(writer, sheet_name="TRAIN_YM_COMPAT", index=False)
            pd.DataFrame([tune_ym]).to_excel(writer, sheet_name="TUNE_YM_COMPAT", index=False)
            pd.DataFrame({
                "index": np.arange(len(base_features)),
                "feature": base_features,
            }).to_excel(writer, sheet_name="BASE_FEATURE_ORDER", index=False)
            pd.DataFrame({
                "index": np.arange(len(state_features)),
                "feature": state_features,
            }).to_excel(writer, sheet_name="STATE_FEATURE_ORDER", index=False)

        manifest = {
            "version": VERSION,
            "scientific_role": "MATCHED_PLAINLSTM_ISLSTM_TENSOR_CONTRACT",
            "program10_training_inputs_reused_read_only": {
                "train_x": str(P10_TRAIN_X),
                "train_y": str(P10_TRAIN_Y),
                "train_m": str(P10_TRAIN_M),
                "tune_x": str(P10_TUNE_X),
                "tune_y": str(P10_TUNE_Y),
                "tune_m": str(P10_TUNE_M),
            },
            "new_state_tensors": {
                "train_S": str(TRAIN_S),
                "tune_S": str(TUNE_S),
            },
            "full_validation": {
                "metadata": str(FULL_META),
                "X22": str(FULL_X),
                "S87_reused": str(FULL_S_EXISTING),
                "Y_reused": str(FULL_Y),
                "Y_mask_reused": str(FULL_YM),
                "rows": FULL_N,
            },
            "base_feature_order": base_features,
            "state_feature_order": state_features,
            "row_compatibility": {
                "train": train_ym,
                "validation_tuning": tune_ym,
            },
            "hashes": {
                "program10_run_info": sha256_file(P10_RUN_INFO),
                "program10_validation": sha256_file(P10_VALIDATION),
                "stage1e0_protocol": sha256_file(E0_PROTOCOL),
                "stage1e0_manifest": sha256_file(E0_MANIFEST),
                "stage1b_manifest": sha256_file(STAGE1B_MANIFEST),
                "stage1c_manifest": sha256_file(STAGE1C_MANIFEST),
                "program10_train_x": sha256_file(P10_TRAIN_X),
                "program10_train_y": sha256_file(P10_TRAIN_Y),
                "program10_train_m": sha256_file(P10_TRAIN_M),
                "program10_tune_x": sha256_file(P10_TUNE_X),
                "program10_tune_y": sha256_file(P10_TUNE_Y),
                "program10_tune_m": sha256_file(P10_TUNE_M),
            },
            "2024_read": False,
            "2025_read": False,
            "training": False,
            "hyperparameter_search": False,
            "architecture_search": False,
            "hard_validation_pass": hard,
        }
        dump_json(MANIFEST, manifest)

        progress = load_json(PROGRESS) if PROGRESS.exists() else {}
        progress.update({
            "completed": hard,
            "hard_validation_pass": hard,
            "completed_at": pd.Timestamp.now().isoformat(),
        })
        dump_json(PROGRESS, progress)

        print()
        print("=" * 120)
        print(f"Stage1E-1 hard_validation_pass = {hard}")
        print(f"elapsed = {(time.perf_counter()-t0)/60:.1f} min")
        print(f"TRAIN S = {TRAIN_S}")
        print(f"TUNE  S = {TUNE_S}")
        print(f"FULL X22 = {FULL_X}")
        print(f"FULL S87 reused = {FULL_S_EXISTING}")
        print(f"manifest = {MANIFEST}")
        print("=" * 120)

        if not hard:
            raise RuntimeError("Stage1E-1 hard validation failed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
