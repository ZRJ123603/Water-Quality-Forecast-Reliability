
# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
from pathlib import Path
import json
import math
import time

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

ROOT = _ems_work_root() / '.'

FORMAL_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal'
TRAIN_COHORT = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_train_samples_600k.parquet'
VAL_COHORT = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_validation_tuning_120k.parquet'
FROZEN_CONFIG = _ems_work_root() / 'data/interim/program21/grud_formal/grud_frozen_config.json'
STATE_ROOT = _ems_work_root() / 'data/model_dataset/unscaled_samples'

OUT_ROOT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors'
TRAIN_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/train'
VAL_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation'
TRAIN_OUT.mkdir(parents=True, exist_ok=True)
VAL_OUT.mkdir(parents=True, exist_ok=True)

SCALER_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_input_scaler.json'
MANIFEST_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/grud_formal_tensor_manifest.json'
VALIDATION_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/program21E_validation.xlsx'
RUN_INFO_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/program21E_run_info.json'
TRAIN_METADATA_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/train/metadata.parquet'
VAL_METADATA_OUT = _ems_work_root() / 'data/interim/program21/grud_formal/tensors/validation/metadata.parquet'

STATION_BATCH_SIZE = 128

INDICATORS = [
    "water_temperature", "ph", "dissolved_oxygen", "conductivity",
    "turbidity", "permanganate_index", "ammonia_nitrogen",
    "total_phosphorus", "total_nitrogen",
]

TARGETS = [
    "dissolved_oxygen", "ammonia_nitrogen", "total_phosphorus",
    "permanganate_index", "total_nitrogen",
]

HORIZONS = [4, 12, 24]
TASKS = [f"{target}__{h}h" for target in TARGETS for h in HORIZONS]

HISTORY_STEPS = 12
GRID_HOURS = 4
SPAN_HOURS = 44
EXPECTED_TRAIN_N = 600_000
EXPECTED_VAL_N = 120_000

print("=" * 120)
print("Program21E - Build formal national GRU-D tensors")
print("2022 TRAIN + 2023 VALIDATION only")
print("2024 TEST is NOT read")
print("Model training = FALSE")
print("Hyperparameter search = FALSE")
print("=" * 120)

print("\n[1] Path audit")
required = [TRAIN_COHORT, VAL_COHORT, FROZEN_CONFIG, STATE_ROOT]
for p in required:
    print(f"{p.exists()}  {p}")
if not all(p.exists() for p in required):
    raise RuntimeError("Program21E required input missing.")

with open(FROZEN_CONFIG, "r", encoding="utf-8") as f:
    frozen = json.load(f)

if frozen.get("test_2024_read", True):
    raise RuntimeError("Frozen protocol unexpectedly indicates 2024 access.")

print("\n[2] Frozen protocol")
print("post_hoc_baseline =", frozen.get("post_hoc_baseline"))
print("test_used_for_tuning =", frozen.get("test_used_for_tuning"))
print("hyperparameter_search =", frozen.get("hyperparameter_search"))
print("hidden_size =", frozen.get("model_config", {}).get("hidden_size"))

state_files = []
for year in [2022, 2023]:
    year_root = STATE_ROOT / f"decision_year={year}"
    files = sorted(year_root.rglob("*.parquet"))
    if len(files) != 12:
        raise RuntimeError(f"Expected 12 state shards for {year}, got {len(files)}")
    state_files.extend(files)

print("\n[3] State shards")
print("2022 + 2023 shard count =", len(state_files))

file_sql = ", ".join(
    "'" + str(p).replace("\\", "/").replace("'", "''") + "'"
    for p in state_files
)
files_2022 = [p for p in state_files if "decision_year=2022" in str(p)]
file_2022_sql = ", ".join(
    "'" + str(p).replace("\\", "/").replace("'", "''") + "'"
    for p in files_2022
)

con = duckdb.connect()
con.execute("SET threads=2")
con.execute("SET memory_limit='3GB'")

temp_dir = _ems_work_root() / 'data/interim/program21/duckdb_temp'
temp_dir.mkdir(parents=True, exist_ok=True)
temp_sql = str(temp_dir).replace("\\", "/").replace("'", "''")
con.execute(f"SET temp_directory='{temp_sql}'")

print("\n[4] Fitting formal TRAIN-only input scaler from 2022 valid causal arrivals")

agg_exprs = []
for ind in INDICATORS:
    raw = f"{ind}__raw_causal_value"
    upd = f"{ind}__update_flag"
    miss = f"{ind}__source_missing_mask"
    valid = f"{upd}=1 AND {miss}=0 AND {raw} IS NOT NULL AND isfinite({raw})"
    agg_exprs.extend([
        f"AVG(CASE WHEN {valid} THEN {raw} END) AS {ind}__mean",
        f"STDDEV_POP(CASE WHEN {valid} THEN {raw} END) AS {ind}__std",
        f"COUNT(CASE WHEN {valid} THEN 1 END) AS {ind}__n",
    ])

agg_sql = ",\n".join(agg_exprs)
scaler_row = con.execute(
    f"""
    SELECT {agg_sql}
    FROM read_parquet([{file_2022_sql}], hive_partitioning=true)
    """
).fetchdf().iloc[0]

input_mean = np.zeros(len(INDICATORS), dtype=np.float32)
input_std = np.zeros(len(INDICATORS), dtype=np.float32)

scaler_payload = {
    "program": "21E",
    "fit_scope": "all valid causal information arrivals in 2022 TRAIN-era state",
    "validation_used": False,
    "test_2024_used": False,
    "features": {},
}

for j, ind in enumerate(INDICATORS):
    mean = float(scaler_row[f"{ind}__mean"])
    std = float(scaler_row[f"{ind}__std"])
    n = int(scaler_row[f"{ind}__n"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-8 or n <= 0:
        raise RuntimeError(f"Invalid TRAIN scaler for {ind}: mean={mean}, std={std}, n={n}")
    input_mean[j] = mean
    input_std[j] = std
    scaler_payload["features"][ind] = {
        "mean": mean,
        "std": std,
        "n_valid_arrivals": n,
    }
    print(f"{ind:<22}mean={mean:.6f}  std={std:.6f}  n={n:,}")

with open(SCALER_OUT, "w", encoding="utf-8") as f:
    json.dump(scaler_payload, f, ensure_ascii=False, indent=2)

sample_columns = ["sample_id", "station_id", "decision_time", "input_start", "input_end"]
for target in TARGETS:
    for horizon in HORIZONS:
        sample_columns.append(f"{target}__label_scaled_{horizon}h")
        sample_columns.append(f"{target}__label_mask_{horizon}h")
sample_col_sql = ",\n".join(sample_columns)

def load_cohort(path, expected_n, split_name):
    path_sql = str(path).replace("\\", "/").replace("'", "''")
    df = con.execute(
        f"""
        SELECT {sample_col_sql}
        FROM read_parquet('{path_sql}')
        ORDER BY md5(sample_id), sample_id
        """
    ).fetchdf()
    if len(df) != expected_n:
        raise RuntimeError(f"{split_name}: expected {expected_n}, got {len(df)}")
    if df["sample_id"].nunique() != expected_n:
        raise RuntimeError(f"{split_name}: sample_id not unique.")
    for col in ["decision_time", "input_start", "input_end"]:
        df[col] = pd.to_datetime(df[col])
    return df

print("\n[5] Loading frozen sample cohorts")
train_samples = load_cohort(TRAIN_COHORT, EXPECTED_TRAIN_N, "TRAIN")
val_samples = load_cohort(VAL_COHORT, EXPECTED_VAL_N, "VALIDATION")

print("TRAIN samples =", f"{len(train_samples):,}", "stations =", train_samples["station_id"].nunique())
print("VALIDATION samples =", f"{len(val_samples):,}", "stations =", val_samples["station_id"].nunique())

metadata_cols = ["sample_id", "station_id", "decision_time", "input_start", "input_end"]
train_samples[metadata_cols].to_parquet(TRAIN_METADATA_OUT, index=False)
val_samples[metadata_cols].to_parquet(VAL_METADATA_OUT, index=False)

print("\n[6] Allocating memory-mapped tensors")

def allocate_split(out_dir, n):
    paths = {
        "X": out_dir / "X.npy",
        "M": out_dir / "M.npy",
        "Delta": out_dir / "Delta.npy",
        "X_last0": out_dir / "X_last0.npy",
        "Y": out_dir / "Y.npy",
        "Y_mask": out_dir / "Y_mask.npy",
    }
    arrays = {
        "X": open_memmap(paths["X"], mode="w+", dtype=np.float32, shape=(n, HISTORY_STEPS, len(INDICATORS))),
        "M": open_memmap(paths["M"], mode="w+", dtype=np.uint8, shape=(n, HISTORY_STEPS, len(INDICATORS))),
        "Delta": open_memmap(paths["Delta"], mode="w+", dtype=np.float32, shape=(n, HISTORY_STEPS, len(INDICATORS))),
        "X_last0": open_memmap(paths["X_last0"], mode="w+", dtype=np.float32, shape=(n, len(INDICATORS))),
        "Y": open_memmap(paths["Y"], mode="w+", dtype=np.float32, shape=(n, len(TASKS))),
        "Y_mask": open_memmap(paths["Y_mask"], mode="w+", dtype=np.uint8, shape=(n, len(TASKS))),
    }
    return paths, arrays

train_paths, train_arr = allocate_split(TRAIN_OUT, len(train_samples))
val_paths, val_arr = allocate_split(VAL_OUT, len(val_samples))

def fill_targets(samples, arrays, split_name):
    task_idx = 0
    for target in TARGETS:
        for horizon in HORIZONS:
            y_col = f"{target}__label_scaled_{horizon}h"
            m_col = f"{target}__label_mask_{horizon}h"
            y = pd.to_numeric(samples[y_col], errors="coerce").to_numpy(dtype=np.float32)
            m = pd.to_numeric(samples[m_col], errors="coerce").fillna(0).to_numpy(dtype=np.uint8)
            arrays["Y"][:, task_idx] = y
            arrays["Y_mask"][:, task_idx] = m
            task_idx += 1
    arrays["Y"].flush()
    arrays["Y_mask"].flush()
    print(f"{split_name}: targets filled, task_count={task_idx}")

fill_targets(train_samples, train_arr, "TRAIN")
fill_targets(val_samples, val_arr, "VALIDATION")

train_groups = train_samples.groupby("station_id", sort=False).indices
val_groups = val_samples.groupby("station_id", sort=False).indices
all_stations = sorted(set(train_groups.keys()) | set(val_groups.keys()))

print("\n[7] Formal station scope")
print("union stations =", len(all_stations))
print("station batch size =", STATION_BATCH_SIZE)
print("station batches =", math.ceil(len(all_stations) / STATION_BATCH_SIZE))

state_fields = ["station_id", "decision_time"]
for ind in INDICATORS:
    state_fields.extend([
        f"{ind}__raw_causal_value",
        f"{ind}__update_flag",
        f"{ind}__source_missing_mask",
    ])
state_field_sql = ",\n".join(state_fields)

offsets = np.arange(HISTORY_STEPS, dtype=np.int64) * np.timedelta64(GRID_HOURS, "h")

def build_station_feature_state(g):
    g = g.sort_values("decision_time").reset_index(drop=True)
    times = pd.to_datetime(g["decision_time"]).to_numpy(dtype="datetime64[ns]")

    if len(times) == 0:
        raise RuntimeError("Empty station timeline.")

    if len(times) > 1:
        dt_ns = np.diff(times.astype(np.int64))
        if np.any(dt_ns <= 0):
            raise RuntimeError("Non-positive state time gap.")

    n = len(g)
    raw_by_ind = []
    m_by_ind = []
    delta_by_ind = []
    prev_raw_by_ind = []

    time_int = times.astype(np.int64)
    first_time_int = int(time_int[0])

    for ind in INDICATORS:
        raw = pd.to_numeric(
            g[f"{ind}__raw_causal_value"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        update = pd.to_numeric(
            g[f"{ind}__update_flag"],
            errors="coerce",
        ).fillna(0).to_numpy(dtype=np.uint8)

        source_missing = pd.to_numeric(
            g[f"{ind}__source_missing_mask"],
            errors="coerce",
        ).fillna(0).to_numpy(dtype=np.uint8)

        m = (
            (update == 1)
            & (source_missing == 0)
            & np.isfinite(raw)
        )

        current_obs_idx = np.where(
            m,
            np.arange(n, dtype=np.int64),
            -1,
        )
        last_obs_at_or_before = np.maximum.accumulate(current_obs_idx)

        prev_obs_idx = np.empty(n, dtype=np.int64)
        prev_obs_idx[0] = -1
        if n > 1:
            prev_obs_idx[1:] = last_obs_at_or_before[:-1]

        safe_prev_idx = np.maximum(prev_obs_idx, 0)
        prev_time_int = np.where(
            prev_obs_idx >= 0,
            time_int[safe_prev_idx],
            first_time_int,
        )

        delta_hours = (
            (time_int - prev_time_int) / 3_600_000_000_000.0
        ).astype(np.float32)

        if np.any(delta_hours < 0):
            raise RuntimeError("Negative GRU-D delta.")

        prev_raw = np.full(n, np.nan, dtype=np.float64)
        has_prev = prev_obs_idx >= 0
        if np.any(has_prev):
            prev_raw[has_prev] = raw[prev_obs_idx[has_prev]]

        raw_by_ind.append(raw)
        m_by_ind.append(m.astype(np.uint8))
        delta_by_ind.append(delta_hours)
        prev_raw_by_ind.append(prev_raw)

    return times, raw_by_ind, m_by_ind, delta_by_ind, prev_raw_by_ind

def fill_station_samples(
    station_id,
    sample_df,
    row_indices,
    arrays,
    times,
    raw_by_ind,
    m_by_ind,
    delta_by_ind,
    prev_raw_by_ind,
    split_name,
):
    row_indices = np.asarray(row_indices, dtype=np.int64)

    starts = sample_df.iloc[row_indices]["input_start"].to_numpy(dtype="datetime64[ns]")
    ends = sample_df.iloc[row_indices]["input_end"].to_numpy(dtype="datetime64[ns]")

    expected_ends = starts + np.timedelta64(SPAN_HOURS, "h")
    if not np.all(expected_ends == ends):
        raise RuntimeError(f"{split_name} {station_id}: input_end contract mismatch.")

    requested_times = starts[:, None] + offsets[None, :]
    timeline_index = pd.Index(times)
    pos = timeline_index.get_indexer(requested_times.reshape(-1)).reshape(
        len(row_indices), HISTORY_STEPS
    )

    if np.any(pos < 0):
        bad = int(np.sum(pos < 0))
        raise RuntimeError(
            f"{split_name} {station_id}: missing {bad} exact 4h state rows."
        )

    first_pos = pos[:, 0]

    for j, ind in enumerate(INDICATORS):
        raw = raw_by_ind[j]
        m = m_by_ind[j]
        delta = delta_by_ind[j]
        prev_raw = prev_raw_by_ind[j]

        m_win = m[pos]
        raw_win = raw[pos]

        x_win = np.zeros(raw_win.shape, dtype=np.float32)
        observed = m_win == 1

        if np.any(observed):
            observed_raw = raw_win[observed]
            if not np.isfinite(observed_raw).all():
                raise RuntimeError(
                    f"{split_name} {station_id} {ind}: M=1 but raw value is not finite."
                )
            x_win[observed] = (
                (observed_raw - float(input_mean[j])) / float(input_std[j])
            ).astype(np.float32)

        arrays["X"][row_indices, :, j] = x_win
        arrays["M"][row_indices, :, j] = m_win
        arrays["Delta"][row_indices, :, j] = delta[pos]

        prev0 = prev_raw[first_pos]
        found0 = np.isfinite(prev0)
        x0 = np.zeros(len(row_indices), dtype=np.float32)

        if np.any(found0):
            x0[found0] = (
                (prev0[found0] - float(input_mean[j])) / float(input_std[j])
            ).astype(np.float32)

        arrays["X_last0"][row_indices, j] = x0

print("\n[8] Building formal input tensors")

filled_train = np.zeros(len(train_samples), dtype=bool)
filled_val = np.zeros(len(val_samples), dtype=bool)

build_start = time.perf_counter()
batch_count = math.ceil(len(all_stations) / STATION_BATCH_SIZE)

for batch_idx in range(batch_count):
    batch_stations = all_stations[
        batch_idx * STATION_BATCH_SIZE:
        (batch_idx + 1) * STATION_BATCH_SIZE
    ]

    station_sql = ", ".join(
        "'" + str(s).replace("'", "''") + "'"
        for s in batch_stations
    )

    batch_start = time.perf_counter()

    state = con.execute(
        f"""
        SELECT {state_field_sql}
        FROM read_parquet([{file_sql}], hive_partitioning=true)
        WHERE station_id IN ({station_sql})
        ORDER BY station_id, decision_time
        """
    ).fetchdf()

    if state.empty:
        raise RuntimeError(f"State batch {batch_idx + 1} returned no rows.")

    state["decision_time"] = pd.to_datetime(state["decision_time"])

    grouped_state = {
        station_id: g
        for station_id, g in state.groupby("station_id", sort=False)
    }

    for station_id in batch_stations:
        g = grouped_state.get(station_id)
        if g is None:
            raise RuntimeError(f"No causal state found for {station_id}")

        (
            times,
            raw_by_ind,
            m_by_ind,
            delta_by_ind,
            prev_raw_by_ind,
        ) = build_station_feature_state(g)

        if station_id in train_groups:
            rows = train_groups[station_id]
            fill_station_samples(
                station_id,
                train_samples,
                rows,
                train_arr,
                times,
                raw_by_ind,
                m_by_ind,
                delta_by_ind,
                prev_raw_by_ind,
                "TRAIN",
            )
            filled_train[rows] = True

        if station_id in val_groups:
            rows = val_groups[station_id]
            fill_station_samples(
                station_id,
                val_samples,
                rows,
                val_arr,
                times,
                raw_by_ind,
                m_by_ind,
                delta_by_ind,
                prev_raw_by_ind,
                "VALIDATION",
            )
            filled_val[rows] = True

    for key in ["X", "M", "Delta", "X_last0"]:
        train_arr[key].flush()
        val_arr[key].flush()

    batch_seconds = time.perf_counter() - batch_start
    total_seconds = time.perf_counter() - build_start

    print(
        f"batch={batch_idx + 1:02d}/{batch_count:02d}  "
        f"stations={len(batch_stations):3d}  "
        f"state_rows={len(state):,}  "
        f"train_filled={filled_train.sum():,}/{len(filled_train):,}  "
        f"val_filled={filled_val.sum():,}/{len(filled_val):,}  "
        f"batch_time={batch_seconds:.1f}s  "
        f"total_time={total_seconds:.1f}s"
    )

    del state
    del grouped_state

for arrays in [train_arr, val_arr]:
    for arr in arrays.values():
        arr.flush()

def all_finite_chunked(arr, chunk=10_000):
    for start in range(0, arr.shape[0], chunk):
        stop = min(arr.shape[0], start + chunk)
        if not np.isfinite(arr[start:stop]).all():
            return False
    return True

def all_nonnegative_chunked(arr, chunk=10_000):
    for start in range(0, arr.shape[0], chunk):
        stop = min(arr.shape[0], start + chunk)
        if np.any(arr[start:stop] < 0):
            return False
    return True

def all_binary_chunked(arr, chunk=10_000):
    for start in range(0, arr.shape[0], chunk):
        stop = min(arr.shape[0], start + chunk)
        if not np.isin(arr[start:stop], [0, 1]).all():
            return False
    return True

print("\n[9] Formal tensor summary")

train_measurement_rate = float(np.mean(train_arr["M"]))
val_measurement_rate = float(np.mean(val_arr["M"]))

train_delta_flat = train_arr["Delta"].reshape(-1)
val_delta_flat = val_arr["Delta"].reshape(-1)

train_stride = max(1, len(train_delta_flat) // 2_000_000)
val_stride = max(1, len(val_delta_flat) // 1_000_000)

train_delta_sample = np.asarray(
    train_delta_flat[::train_stride],
    dtype=np.float32,
)
val_delta_sample = np.asarray(
    val_delta_flat[::val_stride],
    dtype=np.float32,
)

train_delta_median = float(np.median(train_delta_sample))
train_delta_p95 = float(np.quantile(train_delta_sample, 0.95))
train_delta_max = float(np.max(train_arr["Delta"]))

val_delta_median = float(np.median(val_delta_sample))
val_delta_p95 = float(np.quantile(val_delta_sample, 0.95))
val_delta_max = float(np.max(val_arr["Delta"]))

print("TRAIN X shape =", train_arr["X"].shape)
print("TRAIN M shape =", train_arr["M"].shape)
print("TRAIN Delta shape =", train_arr["Delta"].shape)
print("TRAIN X_last0 shape =", train_arr["X_last0"].shape)
print("TRAIN Y shape =", train_arr["Y"].shape)
print("VALIDATION X shape =", val_arr["X"].shape)
print("VALIDATION M shape =", val_arr["M"].shape)
print("VALIDATION Delta shape =", val_arr["Delta"].shape)
print("VALIDATION X_last0 shape =", val_arr["X_last0"].shape)
print("VALIDATION Y shape =", val_arr["Y"].shape)
print("TRAIN measurement rate =", train_measurement_rate)
print("VALIDATION measurement rate =", val_measurement_rate)
print("TRAIN delta median (sampled) =", train_delta_median)
print("TRAIN delta P95 (sampled) =", train_delta_p95)
print("TRAIN delta max =", train_delta_max)
print("VALIDATION delta median (sampled) =", val_delta_median)
print("VALIDATION delta P95 (sampled) =", val_delta_p95)
print("VALIDATION delta max =", val_delta_max)

print("\n[10] HARD QA")

checks = {
    "train_all_samples_filled": bool(filled_train.all()),
    "validation_all_samples_filled": bool(filled_val.all()),
    "train_X_shape": train_arr["X"].shape == (EXPECTED_TRAIN_N, 12, 9),
    "validation_X_shape": val_arr["X"].shape == (EXPECTED_VAL_N, 12, 9),
    "train_Y_shape": train_arr["Y"].shape == (EXPECTED_TRAIN_N, 15),
    "validation_Y_shape": val_arr["Y"].shape == (EXPECTED_VAL_N, 15),
    "train_X_finite": all_finite_chunked(train_arr["X"]),
    "validation_X_finite": all_finite_chunked(val_arr["X"]),
    "train_X_last0_finite": all_finite_chunked(train_arr["X_last0"]),
    "validation_X_last0_finite": all_finite_chunked(val_arr["X_last0"]),
    "train_M_binary": all_binary_chunked(train_arr["M"]),
    "validation_M_binary": all_binary_chunked(val_arr["M"]),
    "train_Y_mask_binary": all_binary_chunked(train_arr["Y_mask"]),
    "validation_Y_mask_binary": all_binary_chunked(val_arr["Y_mask"]),
    "train_Delta_nonnegative": all_nonnegative_chunked(train_arr["Delta"]),
    "validation_Delta_nonnegative": all_nonnegative_chunked(val_arr["Delta"]),
    "formal_scaler_finite": bool(
        np.isfinite(input_mean).all()
        and np.isfinite(input_std).all()
        and np.all(input_std > 0)
    ),
    "validation_not_used_for_input_scaler": True,
    "2024_test_read_false": True,
    "model_training_false": True,
    "hyperparameter_search_false": True,
}

for k, v in checks.items():
    print(f"{k:<48}{'PASS' if v else 'FAIL'}")

hard_validation_pass = all(checks.values())
if not hard_validation_pass:
    raise RuntimeError("Program21E HARD QA failed.")

manifest = {
    "program": "21E",
    "role": "formal national GRU-D tensor construction",
    "post_hoc_baseline": True,
    "test_2024_read": False,
    "model_training": False,
    "hyperparameter_search": False,
    "train_samples": EXPECTED_TRAIN_N,
    "validation_samples": EXPECTED_VAL_N,
    "history_steps": HISTORY_STEPS,
    "history_interval_hours": GRID_HOURS,
    "history_elapsed_span_hours": SPAN_HOURS,
    "indicators": INDICATORS,
    "tasks": TASKS,
    "train_files": {k: str(v) for k, v in train_paths.items()},
    "validation_files": {k: str(v) for k, v in val_paths.items()},
    "train_metadata": str(TRAIN_METADATA_OUT),
    "validation_metadata": str(VAL_METADATA_OUT),
    "input_scaler": str(SCALER_OUT),
    "input_semantics": {
        "X": "standardized raw causal value only where M=1; zero otherwise",
        "M": (
            "update_flag==1 AND source_missing_mask==0 "
            "AND raw_causal_value finite"
        ),
        "Delta": (
            "canonical GRU-D elapsed time based on the previous valid causal "
            "information arrival on the continuous 2022-2023 station timeline"
        ),
        "X_last0": (
            "most recent valid causal observation strictly before input_start; "
            "TRAIN empirical mean fallback"
        ),
        "observation_age_used": False,
        "information_delay_used": False,
        "revision_identity_used": False,
        "staleness_used": False,
    },
}

with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

validation_df = pd.DataFrame([
    {"check": k, "status": "PASS" if v else "FAIL"}
    for k, v in checks.items()
])

summary_df = pd.DataFrame([{
    "train_samples": EXPECTED_TRAIN_N,
    "validation_samples": EXPECTED_VAL_N,
    "train_measurement_rate": train_measurement_rate,
    "validation_measurement_rate": val_measurement_rate,
    "train_delta_median_sampled": train_delta_median,
    "train_delta_p95_sampled": train_delta_p95,
    "train_delta_max": train_delta_max,
    "validation_delta_median_sampled": val_delta_median,
    "validation_delta_p95_sampled": val_delta_p95,
    "validation_delta_max": val_delta_max,
    "hard_validation_pass": hard_validation_pass,
    "test_2024_read": False,
}])

with pd.ExcelWriter(VALIDATION_OUT, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="summary", index=False)
    validation_df.to_excel(writer, sheet_name="checks", index=False)

run_info = {
    "program": "21E",
    "build_seconds": float(time.perf_counter() - build_start),
    "station_batch_size": STATION_BATCH_SIZE,
    "station_count_union": len(all_stations),
    "train_samples": EXPECTED_TRAIN_N,
    "validation_samples": EXPECTED_VAL_N,
    "input_scaler_fit": (
        "all valid causal information arrivals in 2022 TRAIN-era state"
    ),
    "validation_used_for_input_scaler": False,
    "test_2024_read": False,
    "model_training": False,
    "hyperparameter_search": False,
    "hard_validation_pass": hard_validation_pass,
}

with open(RUN_INFO_OUT, "w", encoding="utf-8") as f:
    json.dump(run_info, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 120)
print("Program21E FORMAL NATIONAL GRU-D TENSOR BUILD: PASS")
print("Scientific status: PASS_FORMAL_TENSORS_FROZEN_NO_TEST_ACCESS")
print("2024 TEST read = FALSE")
print("model training = FALSE")
print("hyperparameter search = FALSE")
print(f"TRAIN tensors: {TRAIN_OUT}")
print(f"VALIDATION tensors: {VAL_OUT}")
print(f"Manifest: {MANIFEST_OUT}")
print("=" * 120)

con.close()