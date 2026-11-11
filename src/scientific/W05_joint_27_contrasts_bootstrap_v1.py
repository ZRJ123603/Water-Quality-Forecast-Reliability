
# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
from pathlib import Path
from datetime import datetime
import hashlib
import json
import platform
import sys

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# W05: Joint station-cluster bootstrap for 27 family contrasts
# Read-only source assets; all outputs are stored separately.
# ============================================================

ROOT = _ems_work_root() / '.'

GRU_STATS = _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_station_sufficient_statistics.parquet'

NEW_STATS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2a_all_channel_outage/stage2_2a_new_models_station_sufficient_statistics.parquet'

OFFICIAL_XLSX = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2a_all_channel_outage/stage2_2a_cross_arch_all_channel_metrics.xlsx'

OUT_DIR = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w05_joint_27_contrasts_bootstrap_v1'

OUT_XLSX = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w05_joint_27_contrasts_bootstrap_v1/W05_JOINT_27_CONTRASTS_CI.xlsx'
OUT_PARQUET = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w05_joint_27_contrasts_bootstrap_v1/W05_JOINT_27_BOOTSTRAP_DRAWS.parquet'
OUT_JSON = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w05_joint_27_contrasts_bootstrap_v1/W05_JOINT_27_RUN_INFO.json'

N_BOOT = 5000
SEED = 2026
BATCH_SIZE = 100
TOL = 5e-5

DURATIONS_EXPECTED = [0, 4, 8, 12, 16, 24, 32, 48, 72]

MODELS = [
    "GRU-D",
    "CIS-GRU-D",
    "PlainLSTM64",
    "IS-LSTM",
    "PlainTCN64",
    "IS-TCN64",
]

FAMILY_PAIRS = {
    "GRU-D": ("GRU-D", "CIS-GRU-D"),
    "LSTM": ("PlainLSTM64", "IS-LSTM"),
    "TCN": ("PlainTCN64", "IS-TCN64"),
}


def stop(message):
    raise RuntimeError(message)


def qpath(path):
    return str(path).replace("\\", "/").replace("'", "''")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    print("=" * 76)
    print("W05: JOINT 27-CONTRAST STATION BOOTSTRAP")
    print("=" * 76)

    for p in [GRU_STATS, NEW_STATS, OFFICIAL_XLSX]:
        if not p.is_file():
            stop(f"Required input not found: {p}")

    # Protect outputs from accidental overwrite.
    existing = [p for p in [OUT_XLSX, OUT_PARQUET, OUT_JSON] if p.exists()]
    if existing:
        stop(
            "Output file(s) already exist. Nothing was overwritten:\n"
            + "\n".join(str(p) for p in existing)
            + "\nUse a new versioned output directory if a rerun is required."
        )

    print("\n[1/7] Read existing sufficient statistics")

    con = duckdb.connect(":memory:")
    try:
        sql = f"""
        SELECT
            CAST(station_id AS VARCHAR) AS station_id,
            CAST(duration_hours AS INTEGER) AS duration_hours,
            CAST(model AS VARCHAR) AS model,
            CAST(task AS VARCHAR) AS task,
            CAST(target AS VARCHAR) AS target,
            CAST(horizon_hours AS INTEGER) AS horizon_hours,
            CAST(sse AS DOUBLE) AS sse,
            CAST(n AS BIGINT) AS n
        FROM read_parquet('{qpath(GRU_STATS)}')
        WHERE model IN ('GRU-D', 'CIS-GRU-D')

        UNION ALL

        SELECT
            CAST(station_id AS VARCHAR),
            CAST(duration_hours AS INTEGER),
            CAST(model AS VARCHAR),
            CAST(task AS VARCHAR),
            CAST(target AS VARCHAR),
            CAST(horizon_hours AS INTEGER),
            CAST(sse AS DOUBLE),
            CAST(n AS BIGINT)
        FROM read_parquet('{qpath(NEW_STATS)}')
        """
        df = con.execute(sql).df()
    finally:
        con.close()

    df["station_id"] = df["station_id"].astype(str)
    df["model"] = df["model"].astype(str)
    df["task"] = df["task"].astype(str)
    df["target"] = df["target"].astype(str)

    stations = sorted(df["station_id"].unique().tolist())
    durations = sorted(df["duration_hours"].unique().tolist())
    tasks = sorted(df["task"].unique().tolist())
    observed_models = sorted(df["model"].unique().tolist())

    print("Rows:", len(df))
    print("Stations:", len(stations))
    print("Durations:", durations)
    print("Tasks:", len(tasks))
    print("Models:", observed_models)

    if len(stations) != 1723:
        stop(f"Expected 1723 stations, found {len(stations)}.")

    if durations != DURATIONS_EXPECTED:
        stop(f"Unexpected duration grid: {durations}")

    if set(observed_models) != set(MODELS):
        stop(f"Unexpected model set: {observed_models}")

    if len(tasks) != 15:
        stop(f"Expected 15 tasks, found {len(tasks)}.")

    if df.duplicated(
        ["station_id", "duration_hours", "model", "task"]
    ).any():
        stop("Duplicate station-duration-model-task keys detected.")

    if not np.isfinite(df["sse"].to_numpy(dtype=np.float64)).all():
        stop("Non-finite SSE values detected.")

    if (df["sse"] < 0).any():
        stop("Negative SSE values detected.")

    if (df["n"] <= 0).any():
        stop("Non-positive sample counts detected.")

    expected_rows = len(stations) * len(durations) * len(MODELS) * len(tasks)

    if len(df) != expected_rows:
        stop(
            f"Incomplete tensor: observed {len(df):,} rows; "
            f"expected {expected_rows:,}."
        )

    # Every station-duration-task key must contain six models
    # with matching sample counts, targets and horizons.
    print("\n[2/7] Validate paired keys and sample counts")

    paired_keys = (
        df.groupby(
            ["station_id", "duration_hours", "task"],
            observed=True,
            sort=False,
        )
        .agg(
            rows=("model", "size"),
            models=("model", "nunique"),
            n_values=("n", "nunique"),
            target_values=("target", "nunique"),
            horizon_values=("horizon_hours", "nunique"),
        )
    )

    alignment_ok = (
        (paired_keys["rows"] == len(MODELS)).all()
        and (paired_keys["models"] == len(MODELS)).all()
        and (paired_keys["n_values"] == 1).all()
        and (paired_keys["target_values"] == 1).all()
        and (paired_keys["horizon_values"] == 1).all()
    )

    print("Paired keys:", len(paired_keys))
    print("All six models present for every key:", bool(alignment_ok))

    if not alignment_ok:
        stop("Cross-model alignment failed.")

    # Use fixed dimension ordering for reproducibility.
    station_idx = {v: i for i, v in enumerate(stations)}
    duration_idx = {v: i for i, v in enumerate(durations)}
    model_idx = {v: i for i, v in enumerate(MODELS)}
    task_idx = {v: i for i, v in enumerate(tasks)}

    ns = len(stations)
    nd = len(durations)
    nm = len(MODELS)
    nt = len(tasks)

    shape = (ns, nd, nm, nt)

    sse = np.full(shape, np.nan, dtype=np.float64)
    n = np.zeros(shape, dtype=np.int64)

    si = df["station_id"].map(station_idx).to_numpy(dtype=np.int64)
    di = df["duration_hours"].map(duration_idx).to_numpy(dtype=np.int64)
    mi = df["model"].map(model_idx).to_numpy(dtype=np.int64)
    ti = df["task"].map(task_idx).to_numpy(dtype=np.int64)

    sse[si, di, mi, ti] = df["sse"].to_numpy(dtype=np.float64)
    n[si, di, mi, ti] = df["n"].to_numpy(dtype=np.int64)

    if not np.isfinite(sse).all() or (n <= 0).any():
        stop("Tensor contains missing or invalid cells.")

    del df, paired_keys

    # Official point estimates use:
    # task RMSE = sqrt(sum_station SSE / sum_station n)
    # macro metric = arithmetic mean of the 15 task RMSE values.
    point_sse = sse.sum(axis=0, dtype=np.float64)
    point_n = n.sum(axis=0, dtype=np.int64)
    point_task_rmse = np.sqrt(point_sse / point_n)
    point_macro = point_task_rmse.mean(axis=-1)

    model_macro_rows = []

    for d_i, duration in enumerate(durations):
        for m_i, model in enumerate(MODELS):
            model_macro_rows.append({
                "duration_hours": duration,
                "model": model,
                "macro_nrmse": float(point_macro[d_i, m_i]),
                "tasks": nt,
                "stations": ns,
            })

    model_macro_df = pd.DataFrame(model_macro_rows)

    print("\n[3/7] Independently replay official 27 point contrasts")

    official = pd.read_excel(
        OFFICIAL_XLSX,
        sheet_name="FAMILY_CONTRAST",
    )

    required_cols = {
        "family",
        "duration_hours",
        "base_model",
        "information_state_model",
        "base_macro_nrmse",
        "info_macro_nrmse",
        "delta_info_minus_base",
    }

    missing_cols = required_cols - set(official.columns)
    if missing_cols:
        stop(f"Official workbook missing columns: {sorted(missing_cols)}")

    official["family"] = official["family"].astype(str).str.strip()
    official["duration_hours"] = official["duration_hours"].astype(int)

    if len(official) != 27:
        stop(f"Expected 27 official contrasts, found {len(official)}.")

    if official.duplicated(["family", "duration_hours"]).any():
        stop("Duplicate official family-duration contrasts.")

    family_counts = official["family"].value_counts().to_dict()
    if family_counts != {"GRU-D": 9, "LSTM": 9, "TCN": 9}:
        stop(f"Unexpected official family coverage: {family_counts}")

    if sorted(official["duration_hours"].unique().tolist()) != durations:
        stop("Official contrast durations do not match the source grid.")

    replay = official.copy()

    calc_base = []
    calc_info = []

    for _, row in replay.iterrows():
        family = row["family"]
        duration = int(row["duration_hours"])

        if family not in FAMILY_PAIRS:
            stop(f"Unknown family in official workbook: {family}")

        expected_pair = FAMILY_PAIRS[family]
        base_model = str(row["base_model"])
        info_model = str(row["information_state_model"])

        if (base_model, info_model) != expected_pair:
            stop(
                f"Unexpected contrast definition for {family}: "
                f"{base_model} vs {info_model}"
            )

        d_i = duration_idx[duration]
        calc_base.append(float(point_macro[d_i, model_idx[base_model]]))
        calc_info.append(float(point_macro[d_i, model_idx[info_model]]))

    replay["calc_base"] = calc_base
    replay["calc_info"] = calc_info
    replay["calc_delta"] = replay["calc_info"] - replay["calc_base"]

    replay["abs_diff_base"] = (
        replay["calc_base"] - replay["base_macro_nrmse"]
    ).abs()

    replay["abs_diff_info"] = (
        replay["calc_info"] - replay["info_macro_nrmse"]
    ).abs()

    replay["abs_diff_delta"] = (
        replay["calc_delta"] - replay["delta_info_minus_base"]
    ).abs()

    max_base_diff = float(replay["abs_diff_base"].max())
    max_info_diff = float(replay["abs_diff_info"].max())
    max_delta_diff = float(replay["abs_diff_delta"].max())

    point_replay_pass = (
        max_base_diff <= TOL
        and max_info_diff <= TOL
        and max_delta_diff <= TOL
    )

    print("Maximum base-model difference:", max_base_diff)
    print("Maximum information-model difference:", max_info_diff)
    print("Maximum contrast difference:", max_delta_diff)
    print("Point replay:", "PASS" if point_replay_pass else "FAIL")

    if not point_replay_pass:
        stop("Point replay failed. Bootstrap was not run.")

    print("\n[4/7] Run 5,000 common station-cluster resamples")

    rng = np.random.default_rng(SEED)

    sse_flat = sse.reshape(ns, -1)
    n_flat = n.reshape(ns, -1)

    boot_macro = np.empty(
        (N_BOOT, nd, nm),
        dtype=np.float64,
    )

    for start in range(0, N_BOOT, BATCH_SIZE):
        b = min(BATCH_SIZE, N_BOOT - start)

        # One station resample per replicate, shared by all models,
        # durations and tasks: this preserves paired comparisons.
        sampled = rng.integers(
            0, ns,
            size=(b, ns),
        )

        weights = np.zeros((b, ns), dtype=np.int16)
        rows = np.repeat(np.arange(b), ns)

        np.add.at(
            weights,
            (rows, sampled.ravel()),
            1,
        )

        sse_b = weights @ sse_flat
        n_b = weights.astype(np.int64) @ n_flat

        sse_b = sse_b.reshape(b, nd, nm, nt)
        n_b = n_b.reshape(b, nd, nm, nt)

        if (n_b <= 0).any():
            stop("A bootstrap replicate has a task with zero sample count.")

        rmse_b = np.sqrt(sse_b / n_b)
        boot_macro[start:start + b] = rmse_b.mean(axis=-1)

        completed = start + b
        if completed % 500 == 0 or completed == N_BOOT:
            print(f"  Completed {completed:,}/{N_BOOT:,}")

    if not np.isfinite(boot_macro).all():
        stop("Non-finite bootstrap macro metrics detected.")

    print("\n[5/7] Build the joint distribution of all 27 contrasts")

    n_contrasts = len(replay)
    boot_delta = np.empty((N_BOOT, n_contrasts), dtype=np.float64)

    point_delta = replay["calc_delta"].to_numpy(dtype=np.float64)

    for j, (_, row) in enumerate(replay.iterrows()):
        d_i = duration_idx[int(row["duration_hours"])]
        b_i = model_idx[str(row["base_model"])]
        i_i = model_idx[str(row["information_state_model"])]

        boot_delta[:, j] = (
            boot_macro[:, d_i, i_i]
            - boot_macro[:, d_i, b_i]
        )

    bootstrap_se = boot_delta.std(axis=0, ddof=1)

    if (bootstrap_se <= 0).any() or not np.isfinite(bootstrap_se).all():
        stop("Invalid Bootstrap standard error for at least one contrast.")

    percentile_low, percentile_high = np.quantile(
        boot_delta,
        [0.025, 0.975],
        axis=0,
    )

    # Approximate max-t simultaneous inference:
    # standardize all centered contrast draws by their Bootstrap SE,
    # take the maximum absolute statistic in each joint replicate,
    # and use its 95th percentile for the entire family of 27 contrasts.
    centered_t = (
        boot_delta - point_delta[None, :]
    ) / bootstrap_se[None, :]

    max_abs_t = np.max(np.abs(centered_t), axis=1)
    max_t_critical = float(np.quantile(max_abs_t, 0.95))

    simultaneous_low = point_delta - max_t_critical * bootstrap_se
    simultaneous_high = point_delta + max_t_critical * bootstrap_se

    print("Number of contrasts:", n_contrasts)
    print("Bootstrap replicates:", N_BOOT)
    print("Max-t 95% critical value:", max_t_critical)

    print("\n[6/7] Assemble results and diagnostics")

    results = replay[
        [
            "family",
            "duration_hours",
            "base_model",
            "information_state_model",
            "base_macro_nrmse",
            "info_macro_nrmse",
            "delta_info_minus_base",
            "calc_delta",
        ]
    ].copy()

    results = results.rename(
        columns={
            "delta_info_minus_base": "official_delta",
            "calc_delta": "replayed_delta",
        }
    )

    results["bootstrap_se"] = bootstrap_se
    results["pointwise_percentile_ci95_low"] = percentile_low
    results["pointwise_percentile_ci95_high"] = percentile_high
    results["max_t_critical_95"] = max_t_critical
    results["simultaneous_ci95_low"] = simultaneous_low
    results["simultaneous_ci95_high"] = simultaneous_high

    results["simultaneous_ci_excludes_zero"] = (
        (simultaneous_low > 0) | (simultaneous_high < 0)
    )

    def interpretation(lo, hi):
        if hi < 0:
            return "Information-state model better; simultaneous CI excludes zero"
        if lo > 0:
            return "Baseline model better; simultaneous CI excludes zero"
        return "Difference not resolved after simultaneous adjustment"

    results["interpretation"] = [
        interpretation(lo, hi)
        for lo, hi in zip(simultaneous_low, simultaneous_high)
    ]

    draws_long = pd.DataFrame({
        "replicate": np.tile(
            np.arange(1, N_BOOT + 1, dtype=np.int32),
            n_contrasts,
        ),
        "contrast_index": np.repeat(
            np.arange(n_contrasts, dtype=np.int16),
            N_BOOT,
        ),
        "family": np.repeat(
            replay["family"].to_numpy(),
            N_BOOT,
        ),
        "duration_hours": np.repeat(
            replay["duration_hours"].to_numpy(dtype=np.int16),
            N_BOOT,
        ),
        "base_model": np.repeat(
            replay["base_model"].to_numpy(),
            N_BOOT,
        ),
        "information_state_model": np.repeat(
            replay["information_state_model"].to_numpy(),
            N_BOOT,
        ),
        "delta_draw": boot_delta.T.reshape(-1),
    })

    diagnostics = pd.DataFrame([
        {
            "item": "bootstrap_replicates",
            "value": N_BOOT,
        },
        {
            "item": "bootstrap_seed",
            "value": SEED,
        },
        {
            "item": "station_count",
            "value": ns,
        },
        {
            "item": "contrast_count",
            "value": n_contrasts,
        },
        {
            "item": "max_t_critical_95",
            "value": max_t_critical,
        },
        {
            "item": "max_abs_t_median",
            "value": float(np.quantile(max_abs_t, 0.50)),
        },
        {
            "item": "max_abs_t_95th_percentile",
            "value": max_t_critical,
        },
        {
            "item": "max_abs_t_99th_percentile",
            "value": float(np.quantile(max_abs_t, 0.99)),
        },
        {
            "item": "point_replay_pass",
            "value": point_replay_pass,
        },
        {
            "item": "point_replay_tolerance",
            "value": TOL,
        },
    ])

    input_hashes = {
        "gru_statistics_sha256": sha256_file(GRU_STATS),
        "lstm_tcn_statistics_sha256": sha256_file(NEW_STATS),
        "official_metrics_sha256": sha256_file(OFFICIAL_XLSX),
    }

    run_info = {
        "run_name": "W05_joint_27_contrasts_bootstrap_v1",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "SUCCESS",
        "point_replay_pass": bool(point_replay_pass),
        "point_replay_tolerance": TOL,
        "point_replay_max_abs_difference": {
            "base": max_base_diff,
            "information_state": max_info_diff,
            "contrast": max_delta_diff,
        },
        "bootstrap_replicates": N_BOOT,
        "bootstrap_seed": SEED,
        "bootstrap_unit": "station",
        "station_count": ns,
        "model_count": nm,
        "task_count": nt,
        "duration_hours": durations,
        "contrast_count": n_contrasts,
        "models": MODELS,
        "family_pairs": {
            k: list(v) for k, v in FAMILY_PAIRS.items()
        },
        "metric_definition": (
            "For each task: sqrt(sum station SSE / sum station n); "
            "macro metric: arithmetic mean across 15 tasks."
        ),
        "bootstrap_scheme": (
            "Common station resampling with replacement across all six models, "
            "nine durations and fifteen tasks; station multiplicity weights."
        ),
        "simultaneous_interval_method": (
            "Approximate max-t simultaneous 95% interval for all 27 contrasts. "
            "Each joint bootstrap contrast deviation is centered at its point "
            "estimate and standardized by that contrast's Bootstrap SD. "
            "The 95th percentile of the replicate-wise maximum absolute statistic "
            "is used as the common critical value. No nested studentization."
        ),
        "max_t_critical_95": max_t_critical,
        "input_sha256": input_hashes,
        "outputs": {
            "workbook": str(OUT_XLSX),
            "bootstrap_draws": str(OUT_PARQUET),
            "run_info": str(OUT_JSON),
        },
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "duckdb_version": duckdb.__version__,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[7/7] Save new results to the independent W05 directory")

    draws_long.to_parquet(OUT_PARQUET, index=False)

    audit_df = pd.DataFrame([
        {
            "item": k,
            "value": json.dumps(v, ensure_ascii=False)
            if isinstance(v, (dict, list))
            else str(v),
        }
        for k, v in run_info.items()
    ])

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        results.to_excel(
            writer,
            sheet_name="SIMULTANEOUS_CI",
            index=False,
        )

        replay.to_excel(
            writer,
            sheet_name="POINT_REPLAY",
            index=False,
        )

        model_macro_df.to_excel(
            writer,
            sheet_name="MODEL_MACRO_POINT",
            index=False,
        )

        diagnostics.to_excel(
            writer,
            sheet_name="BOOTSTRAP_DIAGNOSTICS",
            index=False,
        )

        audit_df.to_excel(
            writer,
            sheet_name="RUN_AUDIT",
            index=False,
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    print("\n========== FINAL SUMMARY ==========")
    print("Point replay: PASS")
    print("Contrasts:", n_contrasts)
    print("Bootstrap draws per contrast:", N_BOOT)
    print("Max-t 95% critical value:", max_t_critical)

    print("\nSIMULTANEOUS CI RESULTS:")
    print(
        results[
            [
                "family",
                "duration_hours",
                "replayed_delta",
                "simultaneous_ci95_low",
                "simultaneous_ci95_high",
                "interpretation",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nSaved workbook:", OUT_XLSX)
    print("Saved Bootstrap draws:", OUT_PARQUET)
    print("Saved run audit:", OUT_JSON)
    print("\nW05 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
