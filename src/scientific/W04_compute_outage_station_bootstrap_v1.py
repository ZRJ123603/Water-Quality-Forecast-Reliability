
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


# ============================================================
# W04: All-channel outage station-cluster bootstrap
# Read existing sufficient statistics only.
# No model training, no prediction regeneration.
# ============================================================

ROOT = _ems_work_root() / 'A RE'

METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2'

SOURCE = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2a_all_channel_outage/stage2_2a_new_models_station_sufficient_statistics.parquet'
)

REFERENCE = (
    _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage2_2a_all_channel_outage/stage2_2a_cross_arch_all_channel_metrics.xlsx'
)

OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/w04_outage_station_bootstrap_v1'

EXPECTED_STATIONS = 1723
EXPECTED_TASKS = 15
EXPECTED_MODELS = {
    "IS-LSTM",
    "PlainLSTM64",
    "IS-TCN64",
    "PlainTCN64",
}
EXPECTED_DURATIONS = [0, 4, 8, 12, 16, 24, 32, 48, 72]

N_BOOT = 5000
SEED = 2026
REPLAY_TOL = 5e-5


def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def discover_reference_metrics(path):
    """
    Attempt to locate a macro-NRMSE table in the existing workbook.
    Never assume that an unmatched workbook is a successful replay.
    """
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()

    xls = pd.ExcelFile(path)
    schema_rows = []
    matched = []

    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)

        schema_rows.append({
            "sheet": sheet,
            "rows": len(df),
            "columns": " | ".join(map(str, df.columns)),
        })

        colmap = {norm(c): c for c in df.columns}

        model_col = next(
            (colmap[k] for k in
             ("model", "modelname", "modelkey", "modeltype")
             if k in colmap),
            None,
        )

        duration_col = next(
            (colmap[k] for k in
             ("durationhours", "durationhour", "outagehours",
              "outagedurationhours", "durationh")
             if k in colmap),
            None,
        )

        task_col = next(
            (colmap[k] for k in ("task", "taskname", "taskindex")
             if k in colmap),
            None,
        )

        # Require a macro-NRMSE-like field, not a task-level metric.
        metric_col = next(
            (c for c in df.columns
             if "macro" in norm(c) and "nrmse" in norm(c)),
            None,
        )

        if model_col is None or duration_col is None or metric_col is None:
            continue

        if task_col is not None:
            # A task-level table is not a direct macro metric replay.
            continue

        tmp = df[[model_col, duration_col, metric_col]].copy()
        tmp.columns = ["model", "duration_hours", "reference_macro_nrmse"]

        tmp["model"] = tmp["model"].astype(str)
        tmp["model_key"] = tmp["model"].map(norm)
        tmp["duration_hours"] = pd.to_numeric(
            tmp["duration_hours"], errors="coerce"
        )
        tmp["reference_macro_nrmse"] = pd.to_numeric(
            tmp["reference_macro_nrmse"], errors="coerce"
        )

        tmp = tmp.dropna(
            subset=["duration_hours", "reference_macro_nrmse"]
        )

        matched.append(tmp)

    if matched:
        return pd.concat(matched, ignore_index=True), pd.DataFrame(schema_rows)

    return pd.DataFrame(), pd.DataFrame(schema_rows)


def main():
    t0 = time.time()

    check(SOURCE.is_file(), f"Missing source: {SOURCE}")

    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty; refusing to overwrite: {OUT}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    print("[1/6] Read station-level sufficient statistics")
    df = pd.read_parquet(SOURCE)

    required = {
        "station_id", "duration_hours", "model", "task",
        "target", "horizon_hours", "sse", "n",
    }
    missing = required - set(df.columns)
    check(not missing, f"Missing columns: {sorted(missing)}")

    df["station_id"] = df["station_id"].astype(str)
    df["model"] = df["model"].astype(str)
    df["task"] = df["task"].astype(str)
    df["duration_hours"] = pd.to_numeric(
        df["duration_hours"], errors="raise"
    ).astype(int)
    df["sse"] = pd.to_numeric(df["sse"], errors="raise")
    df["n"] = pd.to_numeric(df["n"], errors="raise").astype(np.int64)

    stations = sorted(df["station_id"].unique())
    models = sorted(df["model"].unique())
    durations = sorted(df["duration_hours"].unique().tolist())
    tasks = sorted(df["task"].unique())

    check(len(stations) == EXPECTED_STATIONS,
          f"Expected {EXPECTED_STATIONS} stations, got {len(stations)}")
    check(len(tasks) == EXPECTED_TASKS,
          f"Expected {EXPECTED_TASKS} tasks, got {len(tasks)}")
    check(set(models) == EXPECTED_MODELS,
          f"Unexpected model set: {models}")
    check(durations == EXPECTED_DURATIONS,
          f"Unexpected duration grid: {durations}")

    key_cols = ["station_id", "duration_hours", "model", "task"]

    check(not df.duplicated(key_cols).any(),
          "Duplicate station-duration-model-task rows")
    check(np.isfinite(df["sse"]).all(), "Non-finite SSE")
    check((df["sse"] >= 0).all(), "Negative SSE")
    check((df["n"] > 0).all(), "Non-positive sample count")

    expected_rows = (
        len(stations) * len(durations) * len(models) * len(tasks)
    )
    check(len(df) == expected_rows,
          f"Incomplete combinations: {len(df)} vs {expected_rows}")

    print(
        f"Rows={len(df):,}; stations={len(stations):,}; "
        f"models={len(models)}; durations={len(durations)}; tasks={len(tasks)}"
    )

    print("[2/6] Construct station x duration x model x task arrays")
    si = pd.Categorical(df["station_id"], categories=stations).codes
    di = pd.Categorical(df["duration_hours"], categories=durations).codes
    mi = pd.Categorical(df["model"], categories=models).codes
    ti = pd.Categorical(df["task"], categories=tasks).codes

    check(
        min(si.min(), di.min(), mi.min(), ti.min()) >= 0,
        "Unknown category encountered",
    )

    shape = (
        len(stations), len(durations), len(models), len(tasks)
    )

    sse = np.empty(shape, dtype=np.float64)
    n = np.empty(shape, dtype=np.int64)

    sse[si, di, mi, ti] = df["sse"].to_numpy(dtype=np.float64)
    n[si, di, mi, ti] = df["n"].to_numpy(dtype=np.int64)

    # The row-count and uniqueness checks above establish that every
    # station-duration-model-task cell has exactly one source row.
    del df, si, di, mi, ti

    print("[3/6] Calculate macro NRMSE point estimates")
    total_sse = sse.sum(axis=0)
    total_n = n.sum(axis=0)

    task_rmse = np.sqrt(total_sse / total_n)
    point_macro = task_rmse.mean(axis=-1)  # duration x model

    point_rows = []
    task_rows = []

    for d_idx, duration in enumerate(durations):
        for m_idx, model in enumerate(models):
            point_rows.append({
                "duration_hours": duration,
                "model": model,
                "macro_nrmse": float(point_macro[d_idx, m_idx]),
            })

            for t_idx, task in enumerate(tasks):
                task_rows.append({
                    "duration_hours": duration,
                    "model": model,
                    "task": task,
                    "n": int(total_n[d_idx, m_idx, t_idx]),
                    "sse": float(total_sse[d_idx, m_idx, t_idx]),
                    "task_rmse": float(task_rmse[d_idx, m_idx, t_idx]),
                })

    point_df = pd.DataFrame(point_rows)
    task_df = pd.DataFrame(task_rows)

    print(point_df.to_string(index=False))

    print("[4/6] Run paired station-cluster bootstrap")
    rng = np.random.default_rng(SEED)

    n_station = len(stations)
    n_duration = len(durations)
    n_model = len(models)
    n_task = len(tasks)

    # Flatten all duration/model/task cells for efficient batched
    # resampling using station multiplicity weights.
    sse_flat = sse.reshape(n_station, -1)
    n_flat = n.reshape(n_station, -1)

    boot_macro = np.empty(
        (N_BOOT, n_duration, n_model), dtype=np.float64
    )

    batch_size = 100
    station_row_ids = np.arange(batch_size)[:, None]

    for start in range(0, N_BOOT, batch_size):
        b = min(batch_size, N_BOOT - start)

        sampled = rng.integers(
            0, n_station, size=(b, n_station)
        )

        weights = np.zeros((b, n_station), dtype=np.int16)
        rows = np.repeat(np.arange(b), n_station)

        np.add.at(weights, (rows, sampled.ravel()), 1)

        sse_b = weights @ sse_flat
        n_b = weights.astype(np.int64) @ n_flat

        sse_b = sse_b.reshape(b, n_duration, n_model, n_task)
        n_b = n_b.reshape(b, n_duration, n_model, n_task)

        check((n_b > 0).all(),
              "Bootstrap produced a task with zero sample count")

        rmse_b = np.sqrt(sse_b / n_b)
        boot_macro[start:start + b] = rmse_b.mean(axis=-1)

        if (start + b) % 500 == 0 or start + b == N_BOOT:
            print(f"  {start + b:,}/{N_BOOT:,}")

    print("[5/6] Calculate model, paired-difference and degradation intervals")
    model_rows = []

    for d_idx, duration in enumerate(durations):
        for m_idx, model in enumerate(models):
            draws = boot_macro[:, d_idx, m_idx]
            lo, hi = np.quantile(draws, [0.025, 0.975])

            model_rows.append({
                "duration_hours": duration,
                "model": model,
                "macro_nrmse": float(point_macro[d_idx, m_idx]),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "bootstrap_replicates": N_BOOT,
                "bootstrap_unit": "station",
                "seed": SEED,
            })

    model_ci = pd.DataFrame(model_rows)

    model_idx = {model: i for i, model in enumerate(models)}
    duration_idx = {d: i for i, d in enumerate(durations)}

    pairs = [
        ("IS-LSTM", "PlainLSTM64"),
        ("IS-TCN64", "PlainTCN64"),
    ]

    pair_rows = []

    for duration in durations:
        d_idx = duration_idx[duration]

        for candidate, reference in pairs:
            c_idx = model_idx[candidate]
            r_idx = model_idx[reference]

            delta_draws = (
                boot_macro[:, d_idx, c_idx]
                - boot_macro[:, d_idx, r_idx]
            )

            lo, hi = np.quantile(delta_draws, [0.025, 0.975])

            pair_rows.append({
                "duration_hours": duration,
                "contrast": f"{candidate} minus {reference}",
                "candidate": candidate,
                "reference": reference,
                "delta_macro_nrmse": float(
                    point_macro[d_idx, c_idx]
                    - point_macro[d_idx, r_idx]
                ),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "interpretation": "Negative delta favors candidate",
                "bootstrap_replicates": N_BOOT,
                "seed": SEED,
            })

    paired_ci = pd.DataFrame(pair_rows)

    zero_idx = duration_idx[0]
    degradation_rows = []

    for duration in durations:
        if duration == 0:
            continue

        d_idx = duration_idx[duration]

        for m_idx, model in enumerate(models):
            delta_draws = (
                boot_macro[:, d_idx, m_idx]
                - boot_macro[:, zero_idx, m_idx]
            )

            lo, hi = np.quantile(delta_draws, [0.025, 0.975])

            degradation_rows.append({
                "duration_hours": duration,
                "model": model,
                "reference_duration_hours": 0,
                "delta_macro_nrmse": float(
                    point_macro[d_idx, m_idx]
                    - point_macro[zero_idx, m_idx]
                ),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "interpretation": "Positive delta indicates degradation",
                "bootstrap_replicates": N_BOOT,
                "seed": SEED,
            })

    degradation_ci = pd.DataFrame(degradation_rows)

    print("[6/6] Save results and attempt point-estimate replay")
    ref_metrics, ref_schema = discover_reference_metrics(REFERENCE)

    replay_rows = []

    if not ref_metrics.empty:
        ref_metrics = ref_metrics[
            ref_metrics["model_key"].isin(
                [norm(m) for m in models]
            )
        ].copy()

        ref_metrics["duration_hours"] = ref_metrics[
            "duration_hours"
        ].astype(int)

        # Only unique model-duration rows can be used for macro replay.
        duplicated = ref_metrics.duplicated(
            ["model_key", "duration_hours"]
        )

        if duplicated.any():
            replay_status = "AMBIGUOUS_DUPLICATE_REFERENCE_ROWS"
            replay_rows.append({
                "status": replay_status,
                "matched_rows": 0,
                "max_abs_diff": np.nan,
                "tolerance": REPLAY_TOL,
            })
        else:
            lookup = {
                (r.model_key, int(r.duration_hours)):
                    float(r.reference_macro_nrmse)
                for r in ref_metrics.itertuples(index=False)
            }

            diffs = []

            for row in point_df.itertuples(index=False):
                key = (norm(row.model), int(row.duration_hours))
                if key in lookup:
                    diffs.append(
                        abs(float(row.macro_nrmse) - lookup[key])
                    )

            if len(diffs) == len(point_df):
                max_diff = float(max(diffs))
                status = (
                    "PASS" if max_diff <= REPLAY_TOL
                    else "FAIL_METRIC_REPLAY"
                )
            else:
                max_diff = float(max(diffs)) if diffs else np.nan
                status = "PARTIAL_REFERENCE_MATCH"

            replay_rows.append({
                "status": status,
                "matched_rows": len(diffs),
                "expected_rows": len(point_df),
                "max_abs_diff": max_diff,
                "tolerance": REPLAY_TOL,
            })
    else:
        replay_rows.append({
            "status": "REFERENCE_MACRO_METRIC_NOT_AUTOMATICALLY_FOUND",
            "matched_rows": 0,
            "expected_rows": len(point_df),
            "max_abs_diff": np.nan,
            "tolerance": REPLAY_TOL,
        })

    replay_df = pd.DataFrame(replay_rows)

    out_xlsx = OUT / "W04_OUTAGE_STATION_BOOTSTRAP_CI.xlsx"
    out_draws = OUT / "W04_OUTAGE_BOOTSTRAP_DRAWS.parquet"
    run_json = OUT / "W04_outage_run_info.json"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        model_ci.to_excel(
            writer, sheet_name="MODEL_DURATION_CI95", index=False
        )
        paired_ci.to_excel(
            writer, sheet_name="PAIRED_ARCH_DELTA_CI95", index=False
        )
        degradation_ci.to_excel(
            writer, sheet_name="DEGRADATION_VS_0H_CI95", index=False
        )
        point_df.to_excel(
            writer, sheet_name="POINT_ESTIMATES", index=False
        )
        task_df.to_excel(
            writer, sheet_name="TASK_POINT_ESTIMATES", index=False
        )
        replay_df.to_excel(
            writer, sheet_name="POINT_REPLAY", index=False
        )
        if not ref_schema.empty:
            ref_schema.to_excel(
                writer, sheet_name="REFERENCE_SCHEMA", index=False
            )

    # Save the resampling draws separately for reproducibility.
    draw_dict = {}

    for d_idx, duration in enumerate(durations):
        for m_idx, model in enumerate(models):
            draw_dict[f"macro__{model}__{duration}h"] = (
                boot_macro[:, d_idx, m_idx]
            )

    for duration in durations:
        d_idx = duration_idx[duration]

        for candidate, reference in pairs:
            draw_dict[
                f"delta__{candidate}_minus_{reference}__{duration}h"
            ] = (
                boot_macro[:, d_idx, model_idx[candidate]]
                - boot_macro[:, d_idx, model_idx[reference]]
            )

    pd.DataFrame(draw_dict).to_parquet(out_draws, index=False)

    info = {
        "status": "COMPLETED",
        "source": str(SOURCE),
        "reference_workbook": str(REFERENCE),
        "stations": len(stations),
        "models": models,
        "durations_hours": durations,
        "tasks": len(tasks),
        "source_rows": expected_rows,
        "bootstrap_replicates": N_BOOT,
        "bootstrap_unit": "station",
        "seed": SEED,
        "metric": "mean over 15 taskwise sqrt(sum(SSE)/sum(n))",
        "training_performed": False,
        "prediction_regeneration": False,
        "test_2024_or_2025_read": False,
        "point_replay": replay_rows,
        "elapsed_seconds": round(time.time() - t0, 2),
        "outputs": {
            "summary": str(out_xlsx),
            "bootstrap_draws": str(out_draws),
        },
    }

    run_json.write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== W04 OUTAGE BOOTSTRAP COMPLETE ==========")
    print("Summary:", out_xlsx)
    print("Bootstrap draws:", out_draws)
    print("Run info:", run_json)

    print("\nPOINT REPLAY")
    print(replay_df.to_string(index=False))

    print("\nPAIRED ARCHITECTURE DIFFERENCES")
    print(paired_ci.to_string(index=False))

    print("\nDEGRADATION RELATIVE TO 0 HOURS")
    print(degradation_ci.to_string(index=False))


if __name__ == "__main__":
    main()
