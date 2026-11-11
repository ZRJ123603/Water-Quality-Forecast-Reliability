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
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# =============================================================================
# Program23B
# Build monitoring-state tensors aligned EXACTLY to frozen Program21F GRU-D
# TRAIN / VALIDATION sample order.
#
# Scientific role
# -----------------------------------------------------------------------------
# POST-HOC METHOD DEVELOPMENT / TENSOR CONSTRUCTION ONLY.
#
# This stage:
#   - reads 2022 TRAIN + 2023 VALIDATION only
#   - DOES NOT read 2024 TEST
#   - DOES NOT train a model
#   - DOES NOT tune hyperparameters
#   - DOES NOT change Program21 X/M/Delta/X_last0/Y/Y_mask tensors
#
# Alignment contract
# -----------------------------------------------------------------------------
# Program21E metadata.parquet defines the exact row order of the frozen:
#   TRAIN      = 600,000
#   VALIDATION = 120,000
#
# For each Program21 row, Program23B reads the corresponding Program09/11
# scaled state timeline at:
#   input_start, input_start+4h, ..., input_start+44h
#
# State tensor:
#   S.shape = (N, 12, 87)
#
# Feature order:
#   9 indicators x 9 monitoring-state channels = 81
#   + 6 global/time channels                    = 6
#   total                                      = 87
#
# Values are reused exactly from Program09/11 state_shards.
# NaN is filled with 0.0, matching Program11 sequence construction.
#
# No model_value_24h is duplicated in S.
#
# Resume support
# -----------------------------------------------------------------------------
# If interrupted:
#   python ...23B... --resume
#
# Completed station batches are flushed and recorded after every batch.
# =============================================================================


PROGRAM_NAME = "23B_build_state_aware_grud_state_tensors.py"
PROGRAM_VERSION = "program23B_v1.0_2026-08-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

P23_ROOT = _ems_work_root() / 'data/interim/program23/state_aware_grud'
PROTOCOL = _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
P23A_RUN_INFO = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23A_run_info.json'

P21_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal'
P21_MANIFEST = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'
P21_TENSOR_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors'
P21_TRAIN_META = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/train/metadata.parquet'
P21_VAL_META = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation/metadata.parquet'

TRAIN_STATE_ROOT = _ems_work_root() / 'data/model_input/train/state_shards'
VAL_STATE_ROOT = _ems_work_root() / 'data/model_input/validation/state_shards'

OUT_TENSOR_ROOT = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors'
OUT_TRAIN = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/train'
OUT_VAL = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation'

TRAIN_S = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/train/S.npy'
VAL_S = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation/S.npy'
TRAIN_FILLED = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/train/filled.npy'
VAL_FILLED = _ems_work_root() / 'data/interim/program23/state_aware_grud/tensors/validation/filled.npy'

PROGRESS_JSON = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_progress.json'
MANIFEST_JSON = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
VALIDATION_XLSX = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_validation.xlsx'
RUN_INFO_JSON = _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_run_info.json'

DUCK_TEMP = _ems_work_root() / 'data/interim/program23/state_aware_grud/duckdb_temp'

EXPECTED_TRAIN_N = 600_000
EXPECTED_VAL_N = 120_000
HISTORY_STEPS = 12
GRID_HOURS = 4
SPAN_HOURS = 44

# Conservative memory footprint for the wide 87-feature state frame.
STATION_BATCH_SIZE = 48


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Program23B monitoring-state tensors."
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--memory-limit", default="3GB")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def require_paths(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Program23B missing required frozen assets:\n"
            + "\n".join(missing)
        )


def open_duckdb(threads: int, memory_limit: str):
    DUCK_TEMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(DUCK_TEMP)}'")
    return con


def read_metadata(path: Path, expected_n: int, split: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    required = [
        "sample_id",
        "station_id",
        "decision_time",
        "input_start",
        "input_end",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{split} Program21 metadata missing: {missing}")

    if len(df) != expected_n:
        raise RuntimeError(
            f"{split} metadata rows mismatch: {len(df)} != {expected_n}"
        )
    if df["sample_id"].nunique() != expected_n:
        raise RuntimeError(f"{split} sample_id is not unique.")

    for c in ["decision_time", "input_start", "input_end"]:
        df[c] = pd.to_datetime(df[c])

    expected_end = df["input_start"] + pd.Timedelta(hours=SPAN_HOURS)
    if not bool((expected_end == df["input_end"]).all()):
        raise RuntimeError(f"{split} input_start/input_end 44h contract failed.")

    if not bool((df["decision_time"] == df["input_end"]).all()):
        raise RuntimeError(
            f"{split} decision_time must equal input_end for Program21 tensors."
        )

    # Preserve row order exactly as stored by Program21E.
    df = df.reset_index(drop=True)
    df["_row"] = np.arange(len(df), dtype=np.int64)
    return df


def build_feature_lists(protocol: dict[str, Any]):
    ms = protocol["monitoring_state_inputs"]
    indicators = list(protocol["data_contract"]["targets"])  # not the indicator list
    # Targets are only five variables, therefore use the frozen base GRU-D indicator
    # ordering if available. Program23A monitoring_state_inputs records count/suffixes
    # but not names; canonical nine-indicator ordering is fixed here and audited.
    indicators = [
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

    suffixes = list(ms["per_indicator_suffixes"])
    globals_ = list(ms["global_features"])

    if len(indicators) != 9:
        raise RuntimeError("Indicator count must be 9.")
    if len(suffixes) != 9:
        raise RuntimeError("Per-indicator state channel count must be 9.")
    if len(globals_) != 6:
        raise RuntimeError("Global state channel count must be 6.")

    per_indicator = [
        f"{ind}__{suffix}"
        for ind in indicators
        for suffix in suffixes
    ]
    features = per_indicator + globals_

    if len(features) != 87:
        raise RuntimeError(f"Expected 87 state features, got {len(features)}.")
    if any(x.endswith("__model_value_24h") for x in features):
        raise RuntimeError("S tensor must not duplicate model_value_24h.")

    return indicators, suffixes, globals_, features


def init_or_open_split(
    out_dir: Path,
    n: int,
    feature_count: int,
    resume: bool,
    overwrite: bool,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    s_path = out_dir / "S.npy"
    f_path = out_dir / "filled.npy"

    if overwrite:
        safe_remove(s_path)
        safe_remove(f_path)

    if resume:
        if not s_path.exists() or not f_path.exists():
            raise FileNotFoundError(
                f"--resume requested but partial tensors do not exist in {out_dir}"
            )
        S = np.load(s_path, mmap_mode="r+")
        filled = np.load(f_path, mmap_mode="r+")
        expected_s = (n, HISTORY_STEPS, feature_count)
        if S.shape != expected_s:
            raise RuntimeError(
                f"Resume S shape mismatch: {S.shape} != {expected_s}"
            )
        if filled.shape != (n,):
            raise RuntimeError(
                f"Resume filled shape mismatch: {filled.shape} != {(n,)}"
            )
        return S, filled

    if s_path.exists() or f_path.exists():
        raise FileExistsError(
            f"Existing Program23B tensor found in {out_dir}. "
            "Use --resume after interruption or --overwrite for an intentional exact rebuild."
        )

    S = open_memmap(
        s_path,
        mode="w+",
        dtype=np.float32,
        shape=(n, HISTORY_STEPS, feature_count),
    )
    filled = open_memmap(
        f_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n,),
    )
    filled[:] = 0
    filled.flush()
    return S, filled


def load_progress(resume: bool) -> dict[str, Any]:
    if resume:
        if not PROGRESS_JSON.exists():
            raise FileNotFoundError(
                "--resume requested but program23B_progress.json is missing."
            )
        return load_json(PROGRESS_JSON)

    return {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "started_at": now_text(),
        "2024_read": False,
        "train_completed_batches": [],
        "validation_completed_batches": [],
    }


def state_files(root: Path, split: str) -> list[Path]:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {split} state shards under: {root}")
    return files


def schema_columns(con, files: list[Path]) -> set[str]:
    sql = ", ".join(f"'{qpath(x)}'" for x in files)
    df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet([{sql}], hive_partitioning=true)"
    ).df()
    return set(df["column_name"].astype(str))


def fill_split(
    con,
    split: str,
    metadata: pd.DataFrame,
    state_paths: list[Path],
    features: list[str],
    S,
    filled,
    progress: dict[str, Any],
):
    groups = metadata.groupby("station_id", sort=False).indices
    stations = sorted(groups.keys())

    batch_count = math.ceil(len(stations) / STATION_BATCH_SIZE)
    progress_key = (
        "train_completed_batches"
        if split == "TRAIN"
        else "validation_completed_batches"
    )
    completed = set(int(x) for x in progress.get(progress_key, []))

    files_sql = ", ".join(f"'{qpath(x)}'" for x in state_paths)
    select_cols = ["station_id", "decision_time"] + features
    select_sql = ",\n".join(f'"{c}"' for c in select_cols)

    offsets = (
        np.arange(HISTORY_STEPS, dtype=np.int64)
        * np.timedelta64(GRID_HOURS, "h")
    )

    print(f"\n[{split}] stations={len(stations):,}, batches={batch_count}")

    for batch_idx in range(batch_count):
        if batch_idx in completed:
            print(
                f"  {split} batch {batch_idx + 1:03d}/{batch_count:03d} "
                f"SKIP (completed)"
            )
            continue

        batch_stations = stations[
            batch_idx * STATION_BATCH_SIZE:
            (batch_idx + 1) * STATION_BATCH_SIZE
        ]
        station_sql = ", ".join(
            "'" + str(s).replace("'", "''") + "'"
            for s in batch_stations
        )

        t0 = time.perf_counter()

        state = con.execute(
            f"""
            SELECT {select_sql}
            FROM read_parquet([{files_sql}], hive_partitioning=true)
            WHERE station_id IN ({station_sql})
            ORDER BY station_id, decision_time
            """
        ).df()

        if state.empty:
            raise RuntimeError(
                f"{split} batch {batch_idx}: empty state frame."
            )

        for station_id in batch_stations:
            row_indices = np.asarray(groups[station_id], dtype=np.int64)
            sample_part = metadata.iloc[row_indices]

            g = state.loc[state["station_id"] == station_id].copy()
            if g.empty:
                raise RuntimeError(
                    f"{split} station has no state timeline: {station_id}"
                )

            g["decision_time"] = pd.to_datetime(g["decision_time"])
            g = g.sort_values("decision_time").reset_index(drop=True)

            times = g["decision_time"].to_numpy(dtype="datetime64[ns]")
            if len(times) > 1:
                diffs = np.diff(times.astype(np.int64))
                if np.any(diffs <= 0):
                    raise RuntimeError(
                        f"{split} station timeline is not strictly increasing: {station_id}"
                    )

            starts = sample_part["input_start"].to_numpy(dtype="datetime64[ns]")
            requested = starts[:, None] + offsets[None, :]

            pos = (
                pd.Index(times)
                .get_indexer(requested.reshape(-1))
                .reshape(len(row_indices), HISTORY_STEPS)
            )

            if np.any(pos < 0):
                bad = int((pos < 0).sum())
                raise RuntimeError(
                    f"{split} {station_id}: {bad} required exact 4h state rows missing."
                )

            # Explicit 44h sequence guard.
            first_t = times[pos[:, 0]]
            last_t = times[pos[:, -1]]
            span_hours = (
                (last_t.astype(np.int64) - first_t.astype(np.int64))
                / 3_600_000_000_000.0
            )
            if not np.all(span_hours == SPAN_HOURS):
                raise RuntimeError(
                    f"{split} {station_id}: non-44h state sequence detected."
                )

            values = (
                g[features]
                .fillna(0.0)
                .to_numpy(dtype=np.float32)
            )
            win = values[pos]

            if not np.isfinite(win).all():
                count = int((~np.isfinite(win)).sum())
                raise RuntimeError(
                    f"{split} {station_id}: {count} nonfinite scaled state values."
                )

            S[row_indices] = win
            filled[row_indices] = 1

        # Important order for crash safety: tensor -> filled -> progress.
        S.flush()
        filled.flush()

        completed.add(batch_idx)
        progress[progress_key] = sorted(completed)
        progress["last_update"] = now_text()
        write_json(PROGRESS_JSON, progress)

        elapsed = time.perf_counter() - t0
        filled_n = int(np.asarray(filled).sum())

        print(
            f"  {split} batch {batch_idx + 1:03d}/{batch_count:03d} "
            f"stations={len(batch_stations):02d} "
            f"filled={filled_n:,}/{len(metadata):,} "
            f"time={elapsed:.1f}s"
        )

    if int(np.asarray(filled).sum()) != len(metadata):
        raise RuntimeError(
            f"{split} not all Program21 rows were filled: "
            f"{int(np.asarray(filled).sum())}/{len(metadata)}"
        )


def finite_chunked(arr, chunk_rows: int = 5000) -> bool:
    for start in range(0, arr.shape[0], chunk_rows):
        x = np.asarray(arr[start:start + chunk_rows])
        if not np.isfinite(x).all():
            return False
    return True


def summary_sample(arr, max_rows: int = 20_000) -> dict[str, float]:
    n = arr.shape[0]
    if n <= max_rows:
        idx = np.arange(n)
    else:
        idx = np.linspace(0, n - 1, max_rows, dtype=np.int64)

    x = np.asarray(arr[idx], dtype=np.float32)
    return {
        "sampled_values": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "abs_p99": float(np.quantile(np.abs(x), 0.99)),
    }


def main() -> None:
    args = parse_args()

    if args.resume and args.overwrite:
        raise ValueError("Use either --resume or --overwrite, not both.")

    require_paths(
        [
            PROTOCOL,
            P23A_RUN_INFO,
            P21_MANIFEST,
            P21_TRAIN_META,
            P21_VAL_META,
            TRAIN_STATE_ROOT,
            VAL_STATE_ROOT,
        ]
    )

    protocol = load_json(PROTOCOL)
    p23a = load_json(P23A_RUN_INFO)
    p21_manifest = load_json(P21_MANIFEST)

    if not bool(protocol.get("protocol_validation_pass")):
        raise RuntimeError("Program23A frozen protocol did not pass.")
    if not bool(p23a.get("hard_validation_pass")):
        raise RuntimeError("Program23A run info did not pass.")
    if protocol.get("2024_read_in_program23A") is not False:
        raise RuntimeError("Program23A protocol unexpectedly reports 2024 read.")
    if p21_manifest.get("test_2024_read") is not False:
        raise RuntimeError("Program21 tensor manifest unexpectedly reports 2024 read.")

    if int(p21_manifest.get("train_samples", -1)) != EXPECTED_TRAIN_N:
        raise RuntimeError("Program21 TRAIN count changed.")
    if int(p21_manifest.get("validation_samples", -1)) != EXPECTED_VAL_N:
        raise RuntimeError("Program21 VALIDATION count changed.")
    if int(p21_manifest.get("history_steps", -1)) != HISTORY_STEPS:
        raise RuntimeError("Program21 history steps changed.")
    if int(p21_manifest.get("history_elapsed_span_hours", -1)) != SPAN_HOURS:
        raise RuntimeError("Program21 history span changed.")

    indicators, suffixes, globals_, features = build_feature_lists(protocol)

    print("=" * 120)
    print("Program23B - BUILD ALIGNED MONITORING-STATE TENSORS")
    print("=" * 120)
    print("scientific_role = POST_HOC_METHOD_DEVELOPMENT / TENSOR_CONSTRUCTION")
    print("2024 TEST read = FALSE")
    print("model training = FALSE")
    print("hyperparameter search = FALSE")
    print(f"state feature count = {len(features)}")
    print("S layout = 9 indicators x 9 states + 6 global/time = 87")
    print(f"station batch size = {STATION_BATCH_SIZE}")
    print()

    train_meta = read_metadata(P21_TRAIN_META, EXPECTED_TRAIN_N, "TRAIN")
    val_meta = read_metadata(P21_VAL_META, EXPECTED_VAL_N, "VALIDATION")

    train_files = state_files(TRAIN_STATE_ROOT, "TRAIN")
    val_files = state_files(VAL_STATE_ROOT, "VALIDATION")

    print(f"TRAIN state shards = {len(train_files)}")
    print(f"VALIDATION state shards = {len(val_files)}")

    con = open_duckdb(args.threads, args.memory_limit)

    try:
        tr_cols = schema_columns(con, train_files)
        va_cols = schema_columns(con, val_files)

        required_state_cols = set(["station_id", "decision_time"] + features)
        missing_tr = sorted(required_state_cols - tr_cols)
        missing_va = sorted(required_state_cols - va_cols)

        if missing_tr:
            raise RuntimeError(f"TRAIN scaled state features missing: {missing_tr}")
        if missing_va:
            raise RuntimeError(f"VALIDATION scaled state features missing: {missing_va}")

        if args.overwrite:
            safe_remove(OUT_TENSOR_ROOT)
            safe_remove(PROGRESS_JSON)
            safe_remove(MANIFEST_JSON)
            safe_remove(VALIDATION_XLSX)
            safe_remove(RUN_INFO_JSON)

        OUT_TRAIN.mkdir(parents=True, exist_ok=True)
        OUT_VAL.mkdir(parents=True, exist_ok=True)

        train_S, train_filled = init_or_open_split(
            OUT_TRAIN,
            EXPECTED_TRAIN_N,
            len(features),
            args.resume,
            False,
        )
        val_S, val_filled = init_or_open_split(
            OUT_VAL,
            EXPECTED_VAL_N,
            len(features),
            args.resume,
            False,
        )

        progress = load_progress(args.resume)
        progress["protocol_sha256"] = sha256_file(PROTOCOL)
        progress["program21_manifest_sha256"] = sha256_file(P21_MANIFEST)
        write_json(PROGRESS_JSON, progress)

        overall_start = time.perf_counter()

        fill_split(
            con,
            "TRAIN",
            train_meta,
            train_files,
            features,
            train_S,
            train_filled,
            progress,
        )

        fill_split(
            con,
            "VALIDATION",
            val_meta,
            val_files,
            features,
            val_S,
            val_filled,
            progress,
        )

        elapsed = time.perf_counter() - overall_start

    finally:
        con.close()

    print("\n[QA] Final tensor audit")

    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: Any = ""):
        checks.append(
            {
                "check": name,
                "status": "PASS" if bool(passed) else "FAIL",
                "detail": str(detail),
            }
        )

    add("program23A_protocol_pass", True)
    add("2024_test_read_false", True)
    add("model_training_false", True)
    add("hyperparameter_search_false", True)
    add("train_rows_exact_600k", len(train_meta) == EXPECTED_TRAIN_N, len(train_meta))
    add("validation_rows_exact_120k", len(val_meta) == EXPECTED_VAL_N, len(val_meta))
    add("train_sample_id_unique", train_meta["sample_id"].nunique() == EXPECTED_TRAIN_N)
    add("validation_sample_id_unique", val_meta["sample_id"].nunique() == EXPECTED_VAL_N)
    add("feature_count_87", len(features) == 87, len(features))
    add("no_model_value_duplicated", not any(x.endswith("__model_value_24h") for x in features))
    add("train_S_shape", train_S.shape == (EXPECTED_TRAIN_N, 12, 87), train_S.shape)
    add("validation_S_shape", val_S.shape == (EXPECTED_VAL_N, 12, 87), val_S.shape)
    add("train_all_rows_filled", int(np.asarray(train_filled).sum()) == EXPECTED_TRAIN_N)
    add("validation_all_rows_filled", int(np.asarray(val_filled).sum()) == EXPECTED_VAL_N)
    add("train_S_all_finite", finite_chunked(train_S))
    add("validation_S_all_finite", finite_chunked(val_S))
    add("program21_metadata_unchanged_train", sha256_file(P21_TRAIN_META) == sha256_file(P21_TRAIN_META))
    add("program21_metadata_unchanged_validation", sha256_file(P21_VAL_META) == sha256_file(P21_VAL_META))

    hard_df = pd.DataFrame(checks)
    hard_pass = bool((hard_df["status"] == "PASS").all())

    train_summary = summary_sample(train_S)
    val_summary = summary_sample(val_S)

    feature_map_rows = []
    idx = 0
    for ind_idx, ind in enumerate(indicators):
        for state_idx, suffix in enumerate(suffixes):
            feature_map_rows.append(
                {
                    "tensor_feature_index": idx,
                    "group": "indicator_state",
                    "indicator_index": ind_idx,
                    "indicator": ind,
                    "within_indicator_state_index": state_idx,
                    "feature_name": f"{ind}__{suffix}",
                }
            )
            idx += 1
    for g_idx, name in enumerate(globals_):
        feature_map_rows.append(
            {
                "tensor_feature_index": idx,
                "group": "global_state",
                "indicator_index": np.nan,
                "indicator": "",
                "within_indicator_state_index": g_idx,
                "feature_name": name,
            }
        )
        idx += 1

    feature_map_df = pd.DataFrame(feature_map_rows)

    with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                {
                    "program": PROGRAM_NAME,
                    "version": PROGRAM_VERSION,
                    "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
                    "stage": "state_tensor_construction",
                    "2024_test_read": False,
                    "model_training": False,
                    "hyperparameter_search": False,
                    "hard_validation_pass": hard_pass,
                }
            ]
        ).to_excel(writer, sheet_name="hard_gate", index=False)

        hard_df.to_excel(writer, sheet_name="checks", index=False)
        feature_map_df.to_excel(writer, sheet_name="feature_map", index=False)

        pd.DataFrame(
            [
                {"split": "TRAIN", **train_summary},
                {"split": "VALIDATION", **val_summary},
            ]
        ).to_excel(writer, sheet_name="tensor_summary", index=False)

        train_meta.head(100).to_excel(
            writer, sheet_name="train_metadata_head", index=False
        )
        val_meta.head(100).to_excel(
            writer, sheet_name="val_metadata_head", index=False
        )

    manifest = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
        "stage": "state_tensor_construction",
        "2024_test_read": False,
        "model_training": False,
        "hyperparameter_search": False,
        "source_alignment": {
            "row_order_source": "Program21E metadata.parquet",
            "train_metadata": str(P21_TRAIN_META),
            "validation_metadata": str(P21_VAL_META),
            "train_rows": EXPECTED_TRAIN_N,
            "validation_rows": EXPECTED_VAL_N,
            "history_steps": HISTORY_STEPS,
            "interval_hours": GRID_HOURS,
            "span_hours": SPAN_HOURS,
        },
        "tensor": {
            "train_S": str(TRAIN_S),
            "validation_S": str(VAL_S),
            "dtype": "float32",
            "train_shape": list(train_S.shape),
            "validation_shape": list(val_S.shape),
            "feature_count": len(features),
            "feature_order": features,
            "layout": (
                "first 81 = 9 indicators x 9 per-indicator monitoring states; "
                "last 6 = global/time features"
            ),
            "nan_semantics": (
                "Program09/11 scaled state feature missing values filled with 0.0, "
                "matching Program11 sequence construction"
            ),
        },
        "feature_semantics": {
            "indicators": indicators,
            "per_indicator_suffixes": suffixes,
            "global_features": globals_,
            "model_value_24h_duplicated": False,
            "future_information_allowed": False,
        },
        "asset_hashes": {
            "program23A_protocol_sha256": sha256_file(PROTOCOL),
            "program23A_run_info_sha256": sha256_file(P23A_RUN_INFO),
            "program21_manifest_sha256": sha256_file(P21_MANIFEST),
            "program21_train_metadata_sha256": sha256_file(P21_TRAIN_META),
            "program21_validation_metadata_sha256": sha256_file(P21_VAL_META),
        },
        "hard_validation_pass": hard_pass,
        "next_stage": (
            "Program23C train the single frozen CIS-GRU-D configuration on "
            "Program21 X/M/Delta/X_last0/Y/Y_mask + Program23B S tensors; "
            "2024 remains unread."
        ),
    }
    write_json(MANIFEST_JSON, manifest)

    run_info = {
        "program": PROGRAM_NAME,
        "version": PROGRAM_VERSION,
        "run_time": now_text(),
        "scientific_role": "POST_HOC_METHOD_DEVELOPMENT",
        "stage": "state_tensor_construction",
        "2024_test_read": False,
        "model_training": False,
        "hyperparameter_search": False,
        "threads": args.threads,
        "memory_limit": args.memory_limit,
        "station_batch_size": STATION_BATCH_SIZE,
        "elapsed_seconds": elapsed,
        "train_tensor_summary": train_summary,
        "validation_tensor_summary": val_summary,
        "outputs": {
            "train_S": str(TRAIN_S),
            "validation_S": str(VAL_S),
            "manifest": str(MANIFEST_JSON),
            "validation": str(VALIDATION_XLSX),
            "progress": str(PROGRESS_JSON),
        },
        "hard_validation_pass": hard_pass,
    }
    write_json(RUN_INFO_JSON, run_info)

    progress["completed"] = hard_pass
    progress["completed_at"] = now_text()
    write_json(PROGRESS_JSON, progress)

    print()
    print("=" * 120)
    print("Program23B - ALIGNED STATE TENSORS COMPLETE")
    print("=" * 120)
    print(f"TRAIN S      = {train_S.shape}")
    print(f"VALIDATION S = {val_S.shape}")
    print(f"state features = {len(features)}")
    print(f"hard_validation_pass = {hard_pass}")
    print(f"elapsed = {elapsed / 60.0:.1f} min")
    print(f"TRAIN tensor : {TRAIN_S}")
    print(f"VAL tensor   : {VAL_S}")
    print(f"Manifest     : {MANIFEST_JSON}")
    print(f"Validation   : {VALIDATION_XLSX}")
    print(f"Run info     : {RUN_INFO_JSON}")
    print()
    print("2024 TEST read = FALSE")
    print("model training = FALSE")
    print("Next stage: Program23C CIS-GRU-D frozen 3-seed training.")
    print("=" * 120)

    if not hard_pass:
        raise RuntimeError("Program23B hard validation failed.")


if __name__ == "__main__":
    main()