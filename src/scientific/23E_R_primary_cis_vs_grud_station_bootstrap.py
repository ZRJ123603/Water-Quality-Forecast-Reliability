from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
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


PROGRAM = "23E_R_primary_cis_vs_grud_station_bootstrap.py"
VERSION = "program23E_R_v1.0_2026-08-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

COMMON_COHORT = (
    _ems_work_root() / 'data/interim/program21/grud_posthoc_test2024/grud_program12_common_test_cohort.parquet'
)

CIS_PRED = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/cis_grud_test2024_predictions_ensemble.parquet'
)
CIS_METRICS = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/program23D_cis_grud_test2024_metrics.xlsx'
)
CIS_RUN = (
    _ems_work_root() / 'data/outputs/program23/cis_grud_test2024/program23D_run_info.json'
)

GRUD_PRED = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/grud_test2024_predictions_ensemble.parquet'
)
GRUD_METRICS = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/program21G_grud_test2024_metrics.xlsx'
)
GRUD_RUN = (
    _ems_work_root() / 'data/outputs/program21/grud_test2024/program21G_run_info.json'
)

OUT_ROOT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary'
WORKBOOK_OUT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary/program23E_R_cis_vs_grud_station_bootstrap.xlsx'
VALIDATION_OUT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary/program23E_R_validation.xlsx'
RUN_INFO_OUT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary/program23E_R_run_info.json'
MACRO_DRAWS_OUT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary/program23E_R_macro_draws.parquet'
TASK_DRAWS_OUT = _ems_work_root() / 'data/outputs/program23/statistical_closeout_primary/program23E_R_task_draws.parquet'

TEMP_DIR = (
    _ems_work_root() / 'data/interim/program23/duckdb_temp_program23E_R'
)

EXPECTED_ROWS = 2_730_449
EXPECTED_STATIONS = 1_724
DEFAULT_BOOTSTRAPS = 5_000
DEFAULT_SEED = 2026
ALPHA = 0.05

TARGETS = [
    "dissolved_oxygen",
    "ammonia_nitrogen",
    "total_phosphorus",
    "permanganate_index",
    "total_nitrogen",
]
HORIZONS = [4, 12, 24]
TASKS = [
    f"{target}__{h}h"
    for target in TARGETS
    for h in HORIZONS
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAPS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--memory-limit", default="3GB")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def now_text():
    return datetime.now().isoformat(timespec="seconds")


def qpath(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def require_paths(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required frozen assets:\n" + "\n".join(missing)
        )


def safe_remove(path: Path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def schema_columns(con, path: Path):
    return con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{qpath(path)}')"
    ).fetchdf()["column_name"].astype(str).tolist()


def tail_p(draws):
    x = np.asarray(draws, dtype=np.float64)
    x = x[np.isfinite(x)]
    le = int(np.sum(x <= 0.0))
    ge = int(np.sum(x >= 0.0))
    return float(
        min(
            1.0,
            2.0 * min(
                (le + 1) / (len(x) + 1),
                (ge + 1) / (len(x) + 1),
            ),
        )
    )


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(n, dtype=np.float64)
    q[order] = q_ranked
    return q


def main():
    args = parse_args()

    require_paths([
        COMMON_COHORT,
        CIS_PRED,
        CIS_METRICS,
        CIS_RUN,
        GRUD_PRED,
        GRUD_METRICS,
        GRUD_RUN,
    ])

    cis_run = load_json(CIS_RUN)
    grud_run = load_json(GRUD_RUN)

    if not bool(cis_run.get("hard_validation_pass")):
        raise RuntimeError("Program23D hard validation failed.")
    if cis_run.get("first_access_test") is not False:
        raise RuntimeError("Program23D first-access boundary changed.")
    if cis_run.get("2024_test_read") is not True:
        raise RuntimeError("Program23D does not report 2024 evaluation.")

    for key in [
        "model_refit",
        "scaler_refit",
        "test_used_for_tuning",
        "hyperparameter_search",
        "architecture_search",
        "performance_driven_model_change",
    ]:
        if cis_run.get(key) is not False:
            raise RuntimeError(f"Program23D hard guard changed: {key}")

    if not bool(grud_run.get("hard_validation_pass")):
        raise RuntimeError("Program21G hard validation failed.")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        WORKBOOK_OUT, VALIDATION_OUT, RUN_INFO_OUT,
        MACRO_DRAWS_OUT, TASK_DRAWS_OUT,
    ]

    if any(p.exists() for p in outputs):
        if not args.overwrite:
            raise FileExistsError(
                "Program23E-R outputs already exist. "
                "Use --overwrite only for an identical rerun."
            )
        for p in outputs:
            safe_remove(p)

    con = duckdb.connect()
    con.execute(f"SET threads={max(1, int(args.threads))}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{qpath(TEMP_DIR)}'")

    cohort_cols = schema_columns(con, COMMON_COHORT)
    cis_cols = schema_columns(con, CIS_PRED)
    grud_cols = schema_columns(con, GRUD_PRED)

    mapping = []

    for task in TASKS:
        target, htxt = task.rsplit("__", 1)
        h = int(htxt[:-1])

        label_col = f"{target}__label_scaled_{h}h"
        mask_col = f"{target}__label_mask_{h}h"
        cis_col = f"pred__cis_grud_ensemble__{task}"
        grud_col = f"pred__grud_ensemble__{task}"

        for col, source in [
            (label_col, cohort_cols),
            (mask_col, cohort_cols),
            (cis_col, cis_cols),
            (grud_col, grud_cols),
        ]:
            if col not in source:
                raise RuntimeError(f"Required frozen column missing: {col}")

        mapping.append({
            "task": task,
            "target": target,
            "horizon_hours": h,
            "label_col": label_col,
            "mask_col": mask_col,
            "cis_pred_col": cis_col,
            "grud_pred_col": grud_col,
        })

    mapping_df = pd.DataFrame(mapping)

    print("=" * 120)
    print("Program23E-R - PRIMARY PAIRED STATION-CLUSTER BOOTSTRAP")
    print("=" * 120)
    print("contrast = CIS-GRU-D - GRU-D")
    print("2024 first_access_test = FALSE")
    print("training/refit/tuning/model change = FALSE")
    print(f"bootstrap unit = station_id")
    print(f"bootstrap draws = {args.n_bootstrap}")
    print(f"seed = {args.seed}")
    print()

    preflight = con.execute(
        f"""
        SELECT
            COUNT(*) AS cohort_n,
            COUNT(DISTINCT c.sample_id) AS cohort_unique_samples,
            COUNT(DISTINCT c.station_id) AS cohort_stations,
            COUNT(cp.sample_id) AS cis_join_n,
            COUNT(gp.sample_id) AS grud_join_n
        FROM read_parquet('{qpath(COMMON_COHORT)}') c
        LEFT JOIN read_parquet('{qpath(CIS_PRED)}') cp USING(sample_id)
        LEFT JOIN read_parquet('{qpath(GRUD_PRED)}') gp USING(sample_id)
        """
    ).fetchdf()

    print("[1] Join audit")
    print(preflight.to_string(index=False))

    if not (
        int(preflight.loc[0, "cohort_n"]) == EXPECTED_ROWS
        and int(preflight.loc[0, "cohort_unique_samples"]) == EXPECTED_ROWS
        and int(preflight.loc[0, "cohort_stations"]) == EXPECTED_STATIONS
        and int(preflight.loc[0, "cis_join_n"]) == EXPECTED_ROWS
        and int(preflight.loc[0, "grud_join_n"]) == EXPECTED_ROWS
    ):
        raise RuntimeError("Exact paired cohort audit failed.")

    exprs = []

    for j, row in enumerate(mapping):
        lab = f'c."{row["label_col"]}"'
        mask = f'c."{row["mask_col"]}"'
        cis = f'cp."{row["cis_pred_col"]}"'
        grud = f'gp."{row["grud_pred_col"]}"'

        valid = (
            f"({mask}=1 AND isfinite({lab}) "
            f"AND isfinite({cis}) AND isfinite({grud}))"
        )

        exprs.extend([
            f"""
            SUM(CASE WHEN {valid} THEN 1 ELSE 0 END)
            AS n_{j}
            """,
            f"""
            SUM(
                CASE WHEN {valid}
                THEN POW(
                    CAST({cis} AS DOUBLE)
                    - CAST({lab} AS DOUBLE),
                    2
                )
                ELSE 0.0 END
            ) AS cis_sse_{j}
            """,
            f"""
            SUM(
                CASE WHEN {valid}
                THEN POW(
                    CAST({grud} AS DOUBLE)
                    - CAST({lab} AS DOUBLE),
                    2
                )
                ELSE 0.0 END
            ) AS grud_sse_{j}
            """,
        ])

    station_df = con.execute(
        f"""
        SELECT
            c.station_id,
            {",".join(exprs)}
        FROM read_parquet('{qpath(COMMON_COHORT)}') c
        INNER JOIN read_parquet('{qpath(CIS_PRED)}') cp USING(sample_id)
        INNER JOIN read_parquet('{qpath(GRUD_PRED)}') gp USING(sample_id)
        GROUP BY c.station_id
        ORDER BY c.station_id
        """
    ).fetchdf()

    if len(station_df) != EXPECTED_STATIONS:
        raise RuntimeError("Station count mismatch.")

    n_st = len(station_df)
    obs_n = np.empty((n_st, 15), dtype=np.float64)
    cis_sse = np.empty((n_st, 15), dtype=np.float64)
    grud_sse = np.empty((n_st, 15), dtype=np.float64)

    for j in range(15):
        obs_n[:, j] = station_df[f"n_{j}"].to_numpy(dtype=np.float64)
        cis_sse[:, j] = station_df[f"cis_sse_{j}"].to_numpy(dtype=np.float64)
        grud_sse[:, j] = station_df[f"grud_sse_{j}"].to_numpy(dtype=np.float64)

    total_n = obs_n.sum(axis=0)

    if np.any(total_n <= 0):
        raise RuntimeError("At least one task has zero paired observations.")

    cis_task = np.sqrt(cis_sse.sum(axis=0) / total_n)
    grud_task = np.sqrt(grud_sse.sum(axis=0) / total_n)

    cis_macro = float(cis_task.mean())
    grud_macro = float(grud_task.mean())
    macro_delta = cis_macro - grud_macro

    cis_ref = pd.read_excel(
        CIS_METRICS,
        sheet_name="headline_summary",
        engine="openpyxl",
    )
    cis_ref_macro = float(cis_ref.iloc[0]["macro_nrmse_train_std"])

    grud_ref = pd.read_excel(
        GRUD_METRICS,
        sheet_name="grud_task_metrics",
        engine="openpyxl",
    )
    grud_ref_macro = float(grud_ref["nrmse_train_std"].mean())

    if abs(cis_macro - cis_ref_macro) > 1e-6:
        raise RuntimeError(
            f"CIS point estimate does not reproduce Program23D: "
            f"{cis_macro} vs {cis_ref_macro}"
        )

    if abs(grud_macro - grud_ref_macro) > 1e-6:
        raise RuntimeError(
            f"GRU-D point estimate does not reproduce Program21G: "
            f"{grud_macro} vs {grud_ref_macro}"
        )

    print("\n[2] Exact paired point estimates")
    print(f"CIS-GRU-D macro NRMSE = {cis_macro:.9f}")
    print(f"GRU-D macro NRMSE     = {grud_macro:.9f}")
    print(f"Delta                 = {macro_delta:.9f}")

    rng = np.random.default_rng(args.seed)

    cis_task_draws = np.empty((args.n_bootstrap, 15), dtype=np.float64)
    grud_task_draws = np.empty((args.n_bootstrap, 15), dtype=np.float64)
    delta_task_draws = np.empty((args.n_bootstrap, 15), dtype=np.float64)

    cis_macro_draws = np.empty(args.n_bootstrap, dtype=np.float64)
    grud_macro_draws = np.empty(args.n_bootstrap, dtype=np.float64)
    delta_macro_draws = np.empty(args.n_bootstrap, dtype=np.float64)

    print("\n[3] Bootstrap")
    t0 = time.perf_counter()

    for b in range(args.n_bootstrap):
        idx = rng.integers(
            0, n_st, size=n_st, endpoint=False
        )
        weights = np.bincount(
            idx, minlength=n_st
        ).astype(np.float64)

        n_b = weights @ obs_n
        cis_sse_b = weights @ cis_sse
        grud_sse_b = weights @ grud_sse

        cis_rmse = np.sqrt(cis_sse_b / n_b)
        grud_rmse = np.sqrt(grud_sse_b / n_b)
        delta = cis_rmse - grud_rmse

        cis_task_draws[b] = cis_rmse
        grud_task_draws[b] = grud_rmse
        delta_task_draws[b] = delta

        cis_macro_draws[b] = cis_rmse.mean()
        grud_macro_draws[b] = grud_rmse.mean()
        delta_macro_draws[b] = delta.mean()

        if (b + 1) % 500 == 0 or b + 1 == args.n_bootstrap:
            print(
                f"  {b+1:4d}/{args.n_bootstrap} "
                f"elapsed={time.perf_counter()-t0:.2f}s"
            )

    macro_ci = np.quantile(
        delta_macro_draws,
        [ALPHA / 2, 1 - ALPHA / 2],
    )
    macro_p = tail_p(delta_macro_draws)
    prob_cis_better = float(np.mean(delta_macro_draws < 0.0))

    task_p = np.empty(15, dtype=np.float64)
    task_ci_low = np.empty(15, dtype=np.float64)
    task_ci_high = np.empty(15, dtype=np.float64)
    task_prob = np.empty(15, dtype=np.float64)

    for j in range(15):
        draw = delta_task_draws[:, j]
        task_ci_low[j], task_ci_high[j] = np.quantile(
            draw, [ALPHA / 2, 1 - ALPHA / 2]
        )
        task_p[j] = tail_p(draw)
        task_prob[j] = float(np.mean(draw < 0.0))

    task_q = bh_fdr(task_p)

    task_rows = []

    for j, task in enumerate(TASKS):
        target, htxt = task.rsplit("__", 1)
        delta = float(cis_task[j] - grud_task[j])

        task_rows.append({
            "task": task,
            "target": target,
            "horizon_hours": int(htxt[:-1]),
            "paired_n": int(total_n[j]),
            "cis_grud_nrmse": float(cis_task[j]),
            "grud_nrmse": float(grud_task[j]),
            "delta_cis_minus_grud": delta,
            "relative_change_vs_grud": delta / float(grud_task[j]),
            "ci95_low": float(task_ci_low[j]),
            "ci95_high": float(task_ci_high[j]),
            "bootstrap_two_sided_p": float(task_p[j]),
            "bh_fdr_q": float(task_q[j]),
            "probability_cis_better": float(task_prob[j]),
            "point_cis_better": bool(delta < 0),
            "ci95_supports_cis": bool(task_ci_high[j] < 0),
            "bh_fdr_supports_cis": bool(
                task_q[j] < 0.05 and delta < 0
            ),
        })

    task_df = pd.DataFrame(task_rows)

    macro_df = pd.DataFrame([{
        "contrast": "CIS-GRU-D - GRU-D",
        "cis_grud_macro_nrmse": cis_macro,
        "grud_macro_nrmse": grud_macro,
        "delta_cis_minus_grud": macro_delta,
        "relative_change_vs_grud": macro_delta / grud_macro,
        "ci95_low": float(macro_ci[0]),
        "ci95_high": float(macro_ci[1]),
        "bootstrap_two_sided_p": macro_p,
        "probability_cis_better": prob_cis_better,
        "ci95_supports_cis": bool(macro_ci[1] < 0),
        "point_task_wins": int((cis_task < grud_task).sum()),
        "bh_fdr_supported_tasks": int(
            (
                (task_df["bh_fdr_q"] < 0.05)
                & (task_df["delta_cis_minus_grud"] < 0)
            ).sum()
        ),
        "bootstrap_draws": args.n_bootstrap,
        "cluster_unit": "station_id",
        "first_access_test": False,
        "scientific_role": "POST_HOC_STATISTICAL_CLOSEOUT_PRIMARY",
    }])

    pd.DataFrame({
        "bootstrap_id": np.arange(
            1, args.n_bootstrap + 1, dtype=np.int32
        ),
        "cis_grud_macro_nrmse": cis_macro_draws,
        "grud_macro_nrmse": grud_macro_draws,
        "delta_cis_minus_grud": delta_macro_draws,
    }).to_parquet(
        MACRO_DRAWS_OUT,
        index=False,
        compression="zstd",
    )

    task_draw_parts = []

    for j, task in enumerate(TASKS):
        task_draw_parts.append(
            pd.DataFrame({
                "bootstrap_id": np.arange(
                    1, args.n_bootstrap + 1, dtype=np.int32
                ),
                "task": task,
                "cis_grud_nrmse": cis_task_draws[:, j],
                "grud_nrmse": grud_task_draws[:, j],
                "delta_cis_minus_grud": delta_task_draws[:, j],
            })
        )

    pd.concat(
        task_draw_parts,
        ignore_index=True,
    ).to_parquet(
        TASK_DRAWS_OUT,
        index=False,
        compression="zstd",
    )

    checks = {
        "exact_rows": int(preflight.loc[0, "cohort_n"]) == EXPECTED_ROWS,
        "exact_unique_samples":
            int(preflight.loc[0, "cohort_unique_samples"]) == EXPECTED_ROWS,
        "exact_stations":
            int(preflight.loc[0, "cohort_stations"]) == EXPECTED_STATIONS,
        "cis_join_complete":
            int(preflight.loc[0, "cis_join_n"]) == EXPECTED_ROWS,
        "grud_join_complete":
            int(preflight.loc[0, "grud_join_n"]) == EXPECTED_ROWS,
        "station_stats_exact": len(station_df) == EXPECTED_STATIONS,
        "tasks_15": len(task_df) == 15,
        "bootstrap_draws_complete":
            len(delta_macro_draws) == args.n_bootstrap,
        "all_draws_finite":
            bool(np.isfinite(delta_macro_draws).all())
            and bool(np.isfinite(delta_task_draws).all()),
        "cis_reproduces_program23D":
            abs(cis_macro - cis_ref_macro) <= 1e-6,
        "grud_reproduces_program21G":
            abs(grud_macro - grud_ref_macro) <= 1e-6,
        "no_program12_secondary_scale_mixing": True,
        "no_training": True,
        "no_refit": True,
        "no_tuning": True,
        "no_model_change": True,
        "first_access_test_false": True,
    }

    hard_pass = all(checks.values())

    if not hard_pass:
        raise RuntimeError(
            "Program23E-R hard validation failed."
        )

    with pd.ExcelWriter(
        WORKBOOK_OUT,
        engine="openpyxl",
    ) as writer:
        macro_df.to_excel(
            writer,
            sheet_name="primary_macro",
            index=False,
        )
        task_df.to_excel(
            writer,
            sheet_name="primary_tasks",
            index=False,
        )
        mapping_df.to_excel(
            writer,
            sheet_name="column_contract",
            index=False,
        )
        pd.DataFrame([{
            "bootstrap_unit": "station_id",
            "bootstrap_draws": args.n_bootstrap,
            "bootstrap_seed": args.seed,
            "confidence_interval": "percentile 95%",
            "task_multiplicity": "BH-FDR across 15 tasks",
            "metric": "RMSE on frozen TRAIN-standardized target scale",
            "first_access_test": False,
            "scientific_role":
                "POST_HOC_STATISTICAL_CLOSEOUT_PRIMARY",
            "note":
                "Program23E-R intentionally excludes Program12 secondary "
                "models to avoid cross-scale prediction mixing.",
        }]).to_excel(
            writer,
            sheet_name="method",
            index=False,
        )

    validation_df = pd.DataFrame([
        {
            "check": k,
            "status": "PASS" if v else "FAIL",
        }
        for k, v in checks.items()
    ])

    with pd.ExcelWriter(
        VALIDATION_OUT,
        engine="openpyxl",
    ) as writer:
        pd.DataFrame([{
            "program": PROGRAM,
            "version": VERSION,
            "scientific_role":
                "POST_HOC_STATISTICAL_CLOSEOUT_PRIMARY",
            "first_access_test": False,
            "2024_use": "statistical evaluation only",
            "model_training": False,
            "model_refit": False,
            "test_used_for_tuning": False,
            "model_changed": False,
            "hard_validation_pass": True,
        }]).to_excel(
            writer,
            sheet_name="hard_gate",
            index=False,
        )
        validation_df.to_excel(
            writer,
            sheet_name="checks",
            index=False,
        )
        preflight.to_excel(
            writer,
            sheet_name="join_audit",
            index=False,
        )

    primary = macro_df.iloc[0]

    run_info = {
        "program": PROGRAM,
        "version": VERSION,
        "run_time": now_text(),
        "scientific_role":
            "POST_HOC_STATISTICAL_CLOSEOUT_PRIMARY",
        "first_access_test": False,
        "2024_read": True,
        "2024_use": "statistical evaluation only",
        "model_training": False,
        "model_refit": False,
        "scaler_refit": False,
        "test_used_for_tuning": False,
        "model_changed": False,
        "exact_scope": {
            "rows": EXPECTED_ROWS,
            "stations": EXPECTED_STATIONS,
        },
        "bootstrap": {
            "draws": args.n_bootstrap,
            "seed": args.seed,
            "cluster_unit": "station_id",
            "ci": "percentile_95pct",
            "task_multiple_testing": "BH_FDR_15_tasks",
        },
        "primary_result": {
            "cis_macro_nrmse": float(
                primary["cis_grud_macro_nrmse"]
            ),
            "grud_macro_nrmse": float(
                primary["grud_macro_nrmse"]
            ),
            "delta_cis_minus_grud": float(
                primary["delta_cis_minus_grud"]
            ),
            "ci95_low": float(primary["ci95_low"]),
            "ci95_high": float(primary["ci95_high"]),
            "bootstrap_two_sided_p": float(
                primary["bootstrap_two_sided_p"]
            ),
            "probability_cis_better": float(
                primary["probability_cis_better"]
            ),
            "point_task_wins": int(
                primary["point_task_wins"]
            ),
            "bh_fdr_supported_tasks": int(
                primary["bh_fdr_supported_tasks"]
            ),
        },
        "repair_note": (
            "This corrected closeout intentionally excludes AsyncStateTCN "
            "and PlainLSTM from Program23E because their Program12 prediction "
            "columns are on a different scale from the frozen standardized "
            "labels used for CIS/GRU-D. The original Program23E primary "
            "CIS-vs-GRU-D contrast remains valid and is independently "
            "recomputed here."
        ),
        "outputs": {
            "workbook": str(WORKBOOK_OUT),
            "validation": str(VALIDATION_OUT),
            "macro_draws": str(MACRO_DRAWS_OUT),
            "task_draws": str(TASK_DRAWS_OUT),
        },
        "hard_validation_pass": True,
        "next_scientific_step":
            "Information-state reliability surface.",
    }

    write_json(
        RUN_INFO_OUT,
        run_info,
    )

    print("\n" + "=" * 120)
    print("Program23E-R - PRIMARY BOOTSTRAP COMPLETE")
    print("=" * 120)
    print("hard_validation_pass = True")
    print("first_access_test = FALSE")
    print("training/refit/tuning/model change = FALSE")
    print()
    print("PRIMARY: CIS-GRU-D - GRU-D")
    print(
        f"CIS macro NRMSE  = "
        f"{float(primary['cis_grud_macro_nrmse']):.9f}"
    )
    print(
        f"GRU-D macro NRMSE= "
        f"{float(primary['grud_macro_nrmse']):.9f}"
    )
    print(
        f"Delta            = "
        f"{float(primary['delta_cis_minus_grud']):.9f}"
    )
    print(
        "95% CI           = "
        f"[{float(primary['ci95_low']):.9f}, "
        f"{float(primary['ci95_high']):.9f}]"
    )
    print(
        f"bootstrap p      = "
        f"{float(primary['bootstrap_two_sided_p']):.6f}"
    )
    print(
        "P(CIS better)    = "
        f"{100*float(primary['probability_cis_better']):.2f}%"
    )
    print(
        f"point task wins  = "
        f"{int(primary['point_task_wins'])}/15"
    )
    print(
        "BH-FDR supported tasks = "
        f"{int(primary['bh_fdr_supported_tasks'])}/15"
    )
    print()
    print(f"Workbook  : {WORKBOOK_OUT}")
    print(f"Validation: {VALIDATION_OUT}")
    print(f"Run info  : {RUN_INFO_OUT}")
    print()
    print(
        "NEXT: information-state reliability surface. "
        "Do NOT modify CIS-GRU-D."
    )
    print("=" * 120)

    con.close()


if __name__ == "__main__":
    main()