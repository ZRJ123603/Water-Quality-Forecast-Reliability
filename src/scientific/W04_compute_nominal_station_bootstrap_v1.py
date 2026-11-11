
# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

from pathlib import Path
import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc


# ============================================================
# W04: nominal validation station-cluster bootstrap
# No training, no prediction regeneration, no test-set access.
# ============================================================

ROOT = _ems_work_root() / 'A RE'

VAL = (
    _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation'
)

PRED = (
    _ems_work_root() / 'A RE/data/outputs/predictions/EMS_V2/stage1e3_lstm_family_full_validation'
)

METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2'

LSTM_BOOK = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1e3_lstm_family_full_validation_metrics.xlsx'
TCN_BOOK = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1f2_tcn_family_full_validation_metrics.xlsx'

TCN_STATS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage1f2_tcn_station_task_sufficient_stats.parquet'

Y_PATH = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y.npy'
MASK_PATH = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/Y_mask.npy'
META_PATH = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage1_full_validation_replay/grud_full_validation/validation/metadata.parquet'

LSTM_PREDICTIONS = {
    "PlainLSTM64": PRED / "plain_lstm64_ensemble_full_validation.npy",
    "PlainLSTM-H71": PRED / "plain_lstm_h71_ensemble_full_validation.npy",
    "IS-LSTM": PRED / "is_lstm_ensemble_full_validation.npy",
}

OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w04_nominal_station_bootstrap_v1'
N_EXPECTED = 3_251_500
N_TASKS = 15
N_BOOT = 5_000
SEED = 2026
REPLAY_TOL = 5e-5


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def metric_columns(df):
    cols = {norm(c): c for c in df.columns}

    model_col = next(
        (cols[k] for k in (
            "model", "modelname", "modelkind", "modeltype", "modelkey"
        ) if k in cols),
        None,
    )

    task_idx_col = next(
        (cols[k] for k in ("taskindex", "taskid") if k in cols),
        None,
    )

    task_col = next(
        (cols[k] for k in ("task", "taskname") if k in cols),
        None,
    )

    value_col = next(
        (cols[k] for k in (
            "nrmsetrainstd",
            "tasknrmsetrainstd",
            "rmsetrainstd",
            "taskrmsetrainstd",
        ) if k in cols),
        None,
    )

    return model_col, task_idx_col, task_col, value_col


def replay_check(workbook, model_names, calculated, task_meta):
    """
    Compare calculated taskwise RMSE in standardized label space
    with the existing TASK_METRICS sheet.
    """
    result = []
    xls = pd.ExcelFile(workbook)

    sheet = next(
        (s for s in xls.sheet_names if norm(s) == "taskmetrics"),
        None,
    )

    if sheet is None:
        return pd.DataFrame([{
            "workbook": workbook.name,
            "model": m,
            "status": "FAIL_NO_TASK_METRICS_SHEET",
            "max_abs_diff": np.nan,
            "tolerance": REPLAY_TOL,
            "detail": f"Available sheets: {xls.sheet_names}",
        } for m in model_names])

    df = pd.read_excel(workbook, sheet_name=sheet)
    model_col, idx_col, task_col, value_col = metric_columns(df)

    if model_col is None or value_col is None or (
        idx_col is None and task_col is None
    ):
        detail = (
            f"Unrecognized TASK_METRICS schema. "
            f"Columns={list(df.columns)}"
        )
        return pd.DataFrame([{
            "workbook": workbook.name,
            "model": m,
            "status": "FAIL_SCHEMA_UNMATCHED",
            "max_abs_diff": np.nan,
            "tolerance": REPLAY_TOL,
            "detail": detail,
        } for m in model_names])

    task_name_to_index = {
        norm(row.task): int(row.task_index)
        for row in task_meta.itertuples(index=False)
    }

    df = df.copy()
    df["_model_norm"] = df[model_col].map(norm)
    df["_metric_value"] = pd.to_numeric(
        df[value_col], errors="coerce"
    )

    if task_col is not None:
        df["_task_index"] = df[task_col].map(
            lambda x: task_name_to_index.get(norm(x), np.nan)
        )
    else:
        df["_task_index"] = pd.to_numeric(
            df[idx_col], errors="coerce"
        )

    for model in model_names:
        sub = df[df["_model_norm"] == norm(model)].copy()

        if sub.empty:
            result.append({
                "workbook": workbook.name,
                "model": model,
                "status": "FAIL_MODEL_NOT_FOUND",
                "max_abs_diff": np.nan,
                "tolerance": REPLAY_TOL,
                "detail": f"Available models={sorted(df['_model_norm'].dropna().unique())}",
            })
            continue

        sub = sub.dropna(subset=["_task_index", "_metric_value"])
        sub["_task_index"] = sub["_task_index"].astype(int)

        if sub["_task_index"].duplicated().any():
            result.append({
                "workbook": workbook.name,
                "model": model,
                "status": "FAIL_DUPLICATE_TASK_ROWS",
                "max_abs_diff": np.nan,
                "tolerance": REPLAY_TOL,
                "detail": "More than one metric row for a task",
            })
            continue

        expected = calculated[
            calculated["model"] == model
        ].set_index("task_index")["task_rmse_train_std"]

        observed = sub.set_index("_task_index")["_metric_value"]

        if not set(range(N_TASKS)).issubset(expected.index) or not (
            set(range(N_TASKS)).issubset(observed.index)
        ):
            result.append({
                "workbook": workbook.name,
                "model": model,
                "status": "FAIL_TASK_COVERAGE",
                "max_abs_diff": np.nan,
                "tolerance": REPLAY_TOL,
                "detail": (
                    f"Expected tasks={len(expected)}, "
                    f"observed tasks={len(observed)}"
                ),
            })
            continue

        expected = expected.reindex(range(N_TASKS)).to_numpy()
        observed = observed.reindex(range(N_TASKS)).to_numpy()
        diff = np.abs(expected - observed)
        max_diff = float(np.max(diff))

        result.append({
            "workbook": workbook.name,
            "model": model,
            "status": "PASS" if max_diff <= REPLAY_TOL else "FAIL_METRIC_REPLAY",
            "max_abs_diff": max_diff,
            "tolerance": REPLAY_TOL,
            "detail": f"Compared {N_TASKS} taskwise metrics",
        })

    return pd.DataFrame(result)


def main():
    t0 = time.time()

    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty; refusing to overwrite: {OUT}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    for path in [
        Y_PATH, MASK_PATH, META_PATH, TCN_STATS,
        LSTM_BOOK, TCN_BOOK,
        *LSTM_PREDICTIONS.values(),
    ]:
        require_file(path)

    print("[1/7] Load frozen validation arrays")
    Y = np.load(Y_PATH, mmap_mode="r")
    mask = np.load(MASK_PATH, mmap_mode="r")

    if Y.shape != (N_EXPECTED, N_TASKS):
        raise ValueError(f"Unexpected Y shape: {Y.shape}")

    if mask.shape != Y.shape:
        raise ValueError(f"Unexpected Y_mask shape: {mask.shape}")

    print(f"Y shape={Y.shape}, dtype={Y.dtype}")
    print(f"Mask shape={mask.shape}, dtype={mask.dtype}")

    print("[2/7] Validate row order and encode station IDs")
    meta = pq.read_table(
        META_PATH,
        columns=["tensor_row", "station_id"],
    )

    tensor_row = meta["tensor_row"].combine_chunks().to_numpy(
        zero_copy_only=False
    )

    if len(tensor_row) != N_EXPECTED:
        raise ValueError(f"Metadata row count mismatch: {len(tensor_row)}")

    if not np.array_equal(
        tensor_row,
        np.arange(N_EXPECTED, dtype=tensor_row.dtype),
    ):
        raise ValueError(
            "tensor_row is not exactly 0..N-1; refusing to assume row alignment"
        )

    station_array = meta["station_id"].combine_chunks()

    if station_array.null_count:
        raise ValueError("Metadata contains null station IDs")

    encoded = pc.dictionary_encode(station_array)
    station_codes = encoded.indices.to_numpy(
        zero_copy_only=False
    ).astype(np.int32)

    station_ids = [str(x) for x in encoded.dictionary.to_pylist()]
    n_stations = len(station_ids)

    if n_stations != 1946:
        raise ValueError(
            f"Expected 1946 validation stations, got {n_stations}"
        )

    station_to_index = {
        station_id: i for i, station_id in enumerate(station_ids)
    }

    print(f"Rows={N_EXPECTED:,}; stations={n_stations:,}")

    print("[3/7] Read task definitions and TCN sufficient statistics")
    tcn = pd.read_parquet(TCN_STATS)

    required_cols = {
        "model", "station_id", "task_index",
        "task", "target", "horizon_hours", "n", "scaled_sse",
    }

    missing_cols = required_cols - set(tcn.columns)
    if missing_cols:
        raise ValueError(f"TCN statistics missing columns: {missing_cols}")

    if tcn.duplicated(
        ["model", "station_id", "task_index"]
    ).any():
        raise ValueError("Duplicate TCN station-task statistics")

    task_meta = (
        tcn[["task_index", "task", "target", "horizon_hours"]]
        .drop_duplicates()
        .sort_values("task_index")
        .reset_index(drop=True)
    )

    if len(task_meta) != N_TASKS:
        raise ValueError(
            f"Expected {N_TASKS} unique tasks, got {len(task_meta)}"
        )

    if task_meta["task_index"].astype(int).tolist() != list(range(N_TASKS)):
        raise ValueError("Task indices are not exactly 0..14")

    tcn_station_ids = set(tcn["station_id"].astype(str).unique())
    if tcn_station_ids != set(station_ids):
        raise ValueError(
            "TCN and LSTM validation station cohorts do not match exactly"
        )

    print(f"TCN models={sorted(tcn['model'].unique().tolist())}")

    print("[4/7] Build LSTM station-task sufficient statistics")
    n_station_task = np.zeros(
        (n_stations, N_TASKS), dtype=np.int64
    )

    for j in range(N_TASKS):
        valid = np.asarray(mask[:, j]) == 1
        yj = np.asarray(Y[valid, j], dtype=np.float64)

        if not np.isfinite(yj).all():
            raise ValueError(
                f"Non-finite Y values under valid mask, task={j}"
            )

        n_station_task[:, j] = np.bincount(
            station_codes[valid],
            minlength=n_stations,
        )

    lstm_sse = {}
    lstm_n = {}

    for model, pred_path in LSTM_PREDICTIONS.items():
        print(f"  Processing {model}: {pred_path.name}")
        pred = np.load(pred_path, mmap_mode="r")

        if pred.shape != (N_EXPECTED, N_TASKS):
            raise ValueError(f"Unexpected prediction shape: {model} {pred.shape}")

        sse_matrix = np.zeros(
            (n_stations, N_TASKS), dtype=np.float64
        )

        for j in range(N_TASKS):
            valid = np.asarray(mask[:, j]) == 1
            yj = np.asarray(Y[valid, j], dtype=np.float64)
            pj = np.asarray(pred[valid, j], dtype=np.float64)

            if not np.isfinite(pj).all():
                raise ValueError(
                    f"Non-finite predictions under valid mask: {model}, task={j}"
                )

            residual = pj - yj

            sse_matrix[:, j] = np.bincount(
                station_codes[valid],
                weights=residual * residual,
                minlength=n_stations,
            )

        lstm_sse[model] = sse_matrix
        lstm_n[model] = n_station_task.copy()
        del pred

    # Save LSTM station-task sufficient statistics.
    lstm_rows = []

    for model in LSTM_PREDICTIONS:
        for s_idx, station_id in enumerate(station_ids):
            for task_row in task_meta.itertuples(index=False):
                j = int(task_row.task_index)
                lstm_rows.append({
                    "model": model,
                    "station_id": station_id,
                    "task_index": j,
                    "task": task_row.task,
                    "target": task_row.target,
                    "horizon_hours": int(task_row.horizon_hours),
                    "n": int(lstm_n[model][s_idx, j]),
                    "scaled_sse": float(lstm_sse[model][s_idx, j]),
                })

    lstm_stats_df = pd.DataFrame(lstm_rows)
    stats_path = OUT / "w04_lstm_station_task_sufficient_stats.parquet"
    lstm_stats_df.to_parquet(stats_path, index=False)

    print(f"Saved LSTM sufficient statistics: {stats_path}")

    print("[5/7] Assemble model statistics and validate task counts")
    model_sse = dict(lstm_sse)
    model_n = dict(lstm_n)

    for model in sorted(tcn["model"].unique().tolist()):
        model_df = tcn[tcn["model"] == model]

        sse_matrix = np.zeros(
            (n_stations, N_TASKS), dtype=np.float64
        )
        n_matrix = np.zeros(
            (n_stations, N_TASKS), dtype=np.int64
        )

        for row in model_df.itertuples(index=False):
            s_idx = station_to_index[str(row.station_id)]
            j = int(row.task_index)

            sse_matrix[s_idx, j] = float(row.scaled_sse)
            n_matrix[s_idx, j] = int(row.n)

        if not np.array_equal(
            n_matrix.sum(axis=0),
            n_station_task.sum(axis=0),
        ):
            raise ValueError(
                f"TCN label counts do not match LSTM cohort: {model}"
            )

        model_sse[model] = sse_matrix
        model_n[model] = n_matrix

    for model in LSTM_PREDICTIONS:
        if not np.array_equal(
            model_n[model].sum(axis=0),
            n_station_task.sum(axis=0),
        ):
            raise ValueError(f"LSTM label count mismatch: {model}")

    point_task_rows = []

    for model in model_sse:
        total_sse = model_sse[model].sum(axis=0)
        total_n = model_n[model].sum(axis=0)

        task_rmse = np.sqrt(total_sse / total_n)

        for task_row in task_meta.itertuples(index=False):
            j = int(task_row.task_index)
            point_task_rows.append({
                "model": model,
                "task_index": j,
                "task": task_row.task,
                "target": task_row.target,
                "horizon_hours": int(task_row.horizon_hours),
                "n": int(total_n[j]),
                "scaled_sse": float(total_sse[j]),
                "task_rmse_train_std": float(task_rmse[j]),
            })

    point_tasks = pd.DataFrame(point_task_rows)

    point_models = (
        point_tasks.groupby("model", as_index=False)
        .agg(macro_nrmse_train_std=("task_rmse_train_std", "mean"))
    )

    print("\nCalculated nominal point estimates:")
    print(point_models.to_string(index=False))

    print("[6/7] Replay-check against existing official metric workbooks")
    checks = []

    lstm_checks = replay_check(
        LSTM_BOOK,
        list(LSTM_PREDICTIONS.keys()),
        point_tasks,
        task_meta,
    )
    checks.append(lstm_checks)

    tcn_models = sorted(tcn["model"].unique().tolist())
    tcn_checks = replay_check(
        TCN_BOOK,
        tcn_models,
        point_tasks,
        task_meta,
    )
    checks.append(tcn_checks)

    replay = pd.concat(checks, ignore_index=True)

    point_path = OUT / "W04_NOMINAL_POINT_ESTIMATES.xlsx"
    with pd.ExcelWriter(point_path, engine="openpyxl") as writer:
        point_models.to_excel(writer, sheet_name="MODEL_POINT_ESTIMATES", index=False)
        point_tasks.to_excel(writer, sheet_name="TASK_POINT_ESTIMATES", index=False)
        replay.to_excel(writer, sheet_name="REPLAY_CHECK", index=False)

    print(replay.to_string(index=False))

    if not (replay["status"] == "PASS").all():
        print("\nSTOP: metric replay did not pass.")
        print("Point estimates and station statistics were saved.")
        print(f"Review: {point_path}")
        print("No bootstrap confidence intervals have been reported.")
        raise SystemExit(2)

    print("[7/7] Run paired station-cluster bootstrap")
    rng = np.random.default_rng(SEED)
    models = list(model_sse.keys())
    n_model = len(models)

    boot = np.empty((N_BOOT, n_model), dtype=np.float64)

    for b in range(N_BOOT):
        sampled_stations = rng.integers(
            0, n_stations, size=n_stations
        )

        for k, model in enumerate(models):
            sse_sum = model_sse[model][sampled_stations].sum(axis=0)
            n_sum = model_n[model][sampled_stations].sum(axis=0)

            if np.any(n_sum <= 0):
                raise ValueError(
                    f"Zero task sample count in bootstrap draw {b}, model={model}"
                )

            boot[b, k] = np.mean(np.sqrt(sse_sum / n_sum))

        if (b + 1) % 500 == 0:
            print(f"  Bootstrap draws: {b + 1:,}/{N_BOOT:,}")

    point = {
        model: float(
            np.mean(np.sqrt(
                model_sse[model].sum(axis=0)
                / model_n[model].sum(axis=0)
            ))
        )
        for model in models
    }

    model_ci_rows = []

    for k, model in enumerate(models):
        lo, hi = np.quantile(boot[:, k], [0.025, 0.975])
        model_ci_rows.append({
            "model": model,
            "macro_nrmse_train_std": point[model],
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "bootstrap_replicates": N_BOOT,
            "bootstrap_unit": "station",
            "seed": SEED,
        })

    def find_model(target_norm):
        matches = [m for m in models if norm(m) == target_norm]
        return matches[0] if len(matches) == 1 else None

    pair_defs = []

    for family in ("lstm", "tcn"):
        candidate = find_model("is" + family)
        if candidate is None:
            continue

        for reference_norm in (
            "plain" + family + "64",
            "plain" + family + "h71",
        ):
            reference = find_model(reference_norm)
            if reference is not None:
                pair_defs.append((candidate, reference))

    # Include the capacity-control contrast where both models exist.
    for family in ("lstm", "tcn"):
        base = find_model("plain" + family + "64")
        capacity = find_model("plain" + family + "h71")
        if base is not None and capacity is not None:
            pair_defs.append((capacity, base))

    pair_rows = []
    pair_draws = {}

    for candidate, reference in pair_defs:
        ci = models.index(candidate)
        ri = models.index(reference)

        delta_boot = boot[:, ci] - boot[:, ri]
        lo, hi = np.quantile(delta_boot, [0.025, 0.975])

        contrast = f"{candidate} minus {reference}"
        pair_draws[contrast] = delta_boot

        pair_rows.append({
            "contrast": contrast,
            "candidate": candidate,
            "reference": reference,
            "delta_macro_nrmse": point[candidate] - point[reference],
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "interpretation": "Negative delta favors candidate",
            "bootstrap_replicates": N_BOOT,
            "seed": SEED,
        })

    draws_df = pd.DataFrame({
        "bootstrap_id": np.arange(1, N_BOOT + 1),
        **{
            f"macro__{model}": boot[:, k]
            for k, model in enumerate(models)
        },
        **{
            f"delta__{contrast}": values
            for contrast, values in pair_draws.items()
        },
    })

    final_book = OUT / "W04_NOMINAL_STATION_BOOTSTRAP_CI.xlsx"

    with pd.ExcelWriter(final_book, engine="openpyxl") as writer:
        pd.DataFrame(model_ci_rows).to_excel(
            writer, sheet_name="MODEL_CI95", index=False
        )
        pd.DataFrame(pair_rows).to_excel(
            writer, sheet_name="PAIRED_DELTA_CI95", index=False
        )
        point_tasks.to_excel(
            writer, sheet_name="TASK_POINT_ESTIMATES", index=False
        )
        replay.to_excel(
            writer, sheet_name="REPLAY_CHECK", index=False
        )
        draws_df.to_excel(
            writer, sheet_name="BOOTSTRAP_DRAWS", index=False
        )

    run_info = {
        "status": "COMPLETED",
        "analysis": "Nominal validation station-cluster bootstrap",
        "validation_rows": N_EXPECTED,
        "stations": n_stations,
        "tasks": N_TASKS,
        "bootstrap_replicates": N_BOOT,
        "seed": SEED,
        "replay_tolerance": REPLAY_TOL,
        "replay_pass": True,
        "training_performed": False,
        "prediction_regeneration": False,
        "test_2024_read": False,
        "test_2025_read": False,
        "elapsed_seconds": round(time.time() - t0, 2),
        "outputs": {
            "station_stats": str(stats_path),
            "point_estimates": str(point_path),
            "bootstrap_ci": str(final_book),
        },
    }

    (OUT / "W04_run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== W04 NOMINAL BOOTSTRAP COMPLETE ==========")
    print(f"Results: {final_book}")
    print(f"Station statistics: {stats_path}")
    print(f"Run info: {OUT / 'W04_run_info.json'}")
    print(f"Elapsed: {run_info['elapsed_seconds']} seconds")
    print("\nMODEL CI95")
    print(pd.DataFrame(model_ci_rows).to_string(index=False))
    print("\nPAIRED DELTA CI95")
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    main()
