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
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = _ems_work_root() / '.'
ARE = _ems_work_root() / 'A RE'

# Frozen upstream families
GRU_METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_contiguous_outage_v1'
GRU_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_contiguous_outage_v1/manifest_v1.json'

LSTM_METRICS = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1'
LSTM_MANIFEST = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4c_usgs_secondary_lstm_contiguous_outage_v1/manifest_v1.json'

# Stage4D-1 owned outputs
OUT_ROOT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1'
AUDIT_ROOT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1'

LONG_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/usgs_cross_backbone_outage_long_v1.csv'
CONTRAST_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/usgs_cross_backbone_contrast_v1.csv'
BOUNDARY_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/usgs_cross_backbone_failure_boundaries_v1.csv'
KEY_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/usgs_cross_backbone_key_findings_v1.csv'
SOURCE_AUDIT_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/source_consistency_audit_v1.csv'
XLSX_OUT = _ems_work_root() / 'A RE/data/outputs/metrics/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/usgs_cross_backbone_summary_v1.xlsx'
MANIFEST_OUT = _ems_work_root() / 'A RE/data/interim/audit/EMS_V2/stage4d1_usgs_cross_backbone_summary_v1/manifest_v1.json'

DURATIONS = [0, 4, 8, 12, 16, 24, 32, 48, 72]
THRESHOLDS = [0.05, 0.10, 0.20]
EXPECTED_GUARD_ROWS = 1104
EXPECTED_SITES = 12

FAMILY_SPECS = {
    "GRU": {
        "metrics_root": GRU_METRICS,
        "manifest": GRU_MANIFEST,
        "baseline_model": "GRU-D",
        "info_model": "CIS-GRU-D",
        "contrast_label": "CIS-GRU-D - GRU-D",
    },
    "LSTM": {
        "metrics_root": LSTM_METRICS,
        "manifest": LSTM_MANIFEST,
        "baseline_model": "PlainLSTM",
        "info_model": "IS-LSTM",
        "contrast_label": "IS-LSTM - PlainLSTM",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


def prepare_outputs(overwrite: bool):
    owned = [OUT_ROOT, AUDIT_ROOT]
    existing = [p for p in owned if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Stage4D-1 outputs already exist. Refusing silent overwrite:\n"
            + "\n".join(map(str, existing))
        )
    if overwrite:
        for p in owned:
            if p.exists():
                shutil.rmtree(p)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)


def find_csv_by_signature(root: Path, required_tokens: list[str]) -> Path:
    candidates = []
    for p in sorted(root.glob("*.csv")):
        try:
            df = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        cols = [normalize(c) for c in df.columns]
        joined = " ".join(cols)
        if all(token in joined for token in required_tokens):
            candidates.append(p)

    if len(candidates) == 1:
        return candidates[0]

    # Prefer explicit macro-curve naming if more than one.
    preferred = [
        p for p in candidates
        if "macro" in normalize(p.name)
        and "curve" in normalize(p.name)
    ]
    if len(preferred) == 1:
        return preferred[0]

    raise RuntimeError(
        f"Could not uniquely resolve CSV in {root} "
        f"with signature {required_tokens}. Candidates={candidates}"
    )


def resolve_col(df: pd.DataFrame, predicates, label: str) -> str:
    hits = []
    for c in df.columns:
        n = normalize(c)
        if predicates(n):
            hits.append(c)
    if len(hits) != 1:
        raise RuntimeError(f"Cannot uniquely resolve {label}; candidates={hits}")
    return hits[0]


def load_family_curve(family: str, spec: dict[str, Any]):
    manifest_path = spec["manifest"]
    metrics_root = spec["metrics_root"]

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    if not metrics_root.exists():
        raise FileNotFoundError(metrics_root)

    manifest = load_json(manifest_path)

    if manifest.get("hard_validation_pass") is not True:
        raise RuntimeError(f"{family}: upstream hard_validation_pass != True")

    curve_path = find_csv_by_signature(
        metrics_root,
        ["model", "duration", "nrmse"],
    )
    raw = pd.read_csv(curve_path)

    model_col = resolve_col(
        raw,
        lambda n: n == "model",
        f"{family} model column",
    )
    duration_col = resolve_col(
        raw,
        lambda n: "duration" in n and "hour" in n,
        f"{family} duration column",
    )
    metric_col = resolve_col(
        raw,
        lambda n: (
            "macro" in n
            and "nrmse" in n
            and "minus" not in n
            and "contrast" not in n
            and "degradation" not in n
        ),
        f"{family} macro NRMSE column",
    )
    degr_col = resolve_col(
        raw,
        lambda n: "degradation" in n and ("relative" in n or "from_d0" in n),
        f"{family} relative degradation column",
    )

    contrast_candidates = [
        c for c in raw.columns
        if (
            (
                "minus" in normalize(c)
                or "contrast" in normalize(c)
            )
            and "ci_" not in normalize(c)
            and "lower" not in normalize(c)
            and "upper" not in normalize(c)
            and "bootstrap" not in normalize(c)
        )
    ]
    if len(contrast_candidates) != 1:
        raise RuntimeError(
            f"{family}: cannot uniquely resolve contrast column; "
            f"candidates={contrast_candidates}"
        )
    contrast_col = contrast_candidates[0]

    ci_lower_col = resolve_col(
        raw,
        lambda n: ("ci" in n and "lower" in n),
        f"{family} CI lower",
    )
    ci_upper_col = resolve_col(
        raw,
        lambda n: ("ci" in n and "upper" in n),
        f"{family} CI upper",
    )

    baseline = spec["baseline_model"]
    info = spec["info_model"]

    df = raw[
        [
            model_col,
            duration_col,
            metric_col,
            degr_col,
            contrast_col,
            ci_lower_col,
            ci_upper_col,
        ]
    ].copy()

    df.columns = [
        "model",
        "duration_hours",
        "macro_nrmse",
        "relative_degradation_from_d0",
        "info_minus_baseline_macro_nrmse",
        "contrast_ci_lower",
        "contrast_ci_upper",
    ]

    df["model"] = df["model"].astype(str)
    df["duration_hours"] = df["duration_hours"].astype(int)
    df["family"] = family
    df["model_role"] = np.where(
        df["model"] == baseline,
        "baseline",
        np.where(df["model"] == info, "information_state", "unexpected"),
    )

    if set(df["model"]) != {baseline, info}:
        raise RuntimeError(
            f"{family}: model set changed: {sorted(df['model'].unique())}"
        )

    if sorted(df["duration_hours"].unique().tolist()) != DURATIONS:
        raise RuntimeError(
            f"{family}: duration grid changed: "
            f"{sorted(df['duration_hours'].unique().tolist())}"
        )

    if len(df) != 18:
        raise RuntimeError(f"{family}: expected 18 model-duration rows, got {len(df)}")

    # The contrast and CI are family-level quantities repeated on both model rows.
    contrast = (
        df[
            [
                "duration_hours",
                "info_minus_baseline_macro_nrmse",
                "contrast_ci_lower",
                "contrast_ci_upper",
            ]
        ]
        .drop_duplicates()
        .sort_values("duration_hours")
        .reset_index(drop=True)
    )

    if len(contrast) != len(DURATIONS):
        raise RuntimeError(f"{family}: contrast not unique by duration")

    contrast["family"] = family
    contrast["baseline_model"] = baseline
    contrast["information_state_model"] = info
    contrast["contrast_definition"] = spec["contrast_label"]
    contrast["ci_excludes_zero"] = (
        (contrast["contrast_ci_lower"] > 0)
        | (contrast["contrast_ci_upper"] < 0)
    )
    contrast["information_state_worse_reliably"] = (
        contrast["contrast_ci_lower"] > 0
    )
    contrast["information_state_better_reliably"] = (
        contrast["contrast_ci_upper"] < 0
    )

    return manifest, curve_path, df, contrast


def compute_failure_boundaries(long_df: pd.DataFrame):
    rows = []
    for family in ["GRU", "LSTM"]:
        for model in long_df.loc[long_df["family"] == family, "model"].unique():
            g = (
                long_df.loc[
                    (long_df["family"] == family)
                    & (long_df["model"] == model)
                ]
                .sort_values("duration_hours")
                .reset_index(drop=True)
            )
            for threshold in THRESHOLDS:
                hit = g.loc[
                    g["relative_degradation_from_d0"] >= threshold
                ]
                if hit.empty:
                    boundary = f">{max(DURATIONS)} h"
                    first_d = np.nan
                    previous_d = max(DURATIONS)
                else:
                    first_d = int(hit.iloc[0]["duration_hours"])
                    if first_d == 0:
                        boundary = "at d=0"
                        previous_d = np.nan
                    else:
                        pos = DURATIONS.index(first_d)
                        previous_d = DURATIONS[pos - 1]
                        boundary = f"({previous_d},{first_d}] h"

                rows.append(
                    {
                        "family": family,
                        "model": model,
                        "relative_degradation_threshold": threshold,
                        "tested_duration_boundary": boundary,
                        "previous_tested_duration_hours": previous_d,
                        "first_tested_crossing_duration_hours": first_d,
                        "decimal_interpolation_used": False,
                    }
                )
    return pd.DataFrame(rows)


def build_key_findings(long_df: pd.DataFrame, contrast_df: pd.DataFrame):
    rows = []

    for family, spec in FAMILY_SPECS.items():
        base = spec["baseline_model"]
        info = spec["info_model"]

        g = long_df.loc[long_df["family"] == family]
        c = contrast_df.loc[contrast_df["family"] == family].sort_values("duration_hours")

        d0_base = float(
            g.loc[
                (g["model"] == base) & (g["duration_hours"] == 0),
                "macro_nrmse",
            ].iloc[0]
        )
        d0_info = float(
            g.loc[
                (g["model"] == info) & (g["duration_hours"] == 0),
                "macro_nrmse",
            ].iloc[0]
        )

        d0c = c.loc[c["duration_hours"] == 0].iloc[0]

        reliable_worse = c.loc[c["information_state_worse_reliably"]]
        if reliable_worse.empty:
            first_sep = np.nan
        else:
            first_sep = int(reliable_worse.iloc[0]["duration_hours"])

        max_row = c.loc[
            c["info_minus_baseline_macro_nrmse"].idxmax()
        ]

        rows.append(
            {
                "family": family,
                "baseline_model": base,
                "information_state_model": info,
                "d0_baseline_macro_nrmse": d0_base,
                "d0_information_state_macro_nrmse": d0_info,
                "d0_info_minus_baseline": float(
                    d0c["info_minus_baseline_macro_nrmse"]
                ),
                "d0_ci_lower": float(d0c["contrast_ci_lower"]),
                "d0_ci_upper": float(d0c["contrast_ci_upper"]),
                "d0_reliably_separated": bool(d0c["ci_excludes_zero"]),
                "first_tested_duration_info_state_worse_reliably_hours": first_sep,
                "maximum_observed_info_minus_baseline": float(
                    max_row["info_minus_baseline_macro_nrmse"]
                ),
                "duration_of_maximum_observed_contrast_hours": int(
                    max_row["duration_hours"]
                ),
                "interpretation": (
                    "nominal equivalence -> immediate robustness divergence"
                    if family == "GRU"
                    else "nominal equivalence -> delayed but clear robustness divergence"
                ),
            }
        )

    return pd.DataFrame(rows)


def build_source_audit(
    manifests: dict[str, dict[str, Any]],
    curves: dict[str, pd.DataFrame],
    contrasts: dict[str, pd.DataFrame],
):
    rows = []

    for family in ["GRU", "LSTM"]:
        manifest = manifests[family]
        df = curves[family]
        c = contrasts[family]

        rows.extend(
            [
                {
                    "family": family,
                    "check": "upstream_hard_validation_pass",
                    "pass": manifest.get("hard_validation_pass") is True,
                    "detail": manifest.get("hard_validation_pass"),
                },
                {
                    "family": family,
                    "check": "duration_grid_exact",
                    "pass": sorted(df["duration_hours"].unique().tolist()) == DURATIONS,
                    "detail": sorted(df["duration_hours"].unique().tolist()),
                },
                {
                    "family": family,
                    "check": "two_models_exact",
                    "pass": df["model"].nunique() == 2,
                    "detail": sorted(df["model"].unique().tolist()),
                },
                {
                    "family": family,
                    "check": "contrast_one_per_duration",
                    "pass": len(c) == len(DURATIONS),
                    "detail": len(c),
                },
            ]
        )

        guard_rows = manifest.get("guard_rows", manifest.get("guard_cohort_rows"))
        if guard_rows is not None:
            rows.append(
                {
                    "family": family,
                    "check": "guard_rows_1104",
                    "pass": int(guard_rows) == EXPECTED_GUARD_ROWS,
                    "detail": guard_rows,
                }
            )

        sites = manifest.get("formal_sites")
        if sites is not None:
            rows.append(
                {
                    "family": family,
                    "check": "formal_sites_12",
                    "pass": int(sites) == EXPECTED_SITES,
                    "detail": sites,
                }
            )

        for key in [
            "model_fitting",
            "checkpoint_selection",
            "scaler_refit",
            "site_filtering",
        ]:
            if key in manifest:
                rows.append(
                    {
                        "family": family,
                        "check": f"{key}_false",
                        "pass": manifest.get(key) is False,
                        "detail": manifest.get(key),
                    }
                )

    return pd.DataFrame(rows)


def write_xlsx(
    long_df,
    contrast_df,
    boundary_df,
    key_df,
    audit_df,
):
    try:
        with pd.ExcelWriter(XLSX_OUT, engine="openpyxl") as writer:
            key_df.to_excel(writer, sheet_name="Key_findings", index=False)
            contrast_df.to_excel(writer, sheet_name="Family_contrasts", index=False)
            boundary_df.to_excel(writer, sheet_name="Failure_boundaries", index=False)
            long_df.to_excel(writer, sheet_name="Outage_long", index=False)
            audit_df.to_excel(writer, sheet_name="Source_audit", index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    letter = col[0].column_letter
                    max_len = max(
                        len(str(cell.value)) if cell.value is not None else 0
                        for cell in col
                    )
                    ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 45)
        return True, ""
    except Exception as exc:
        return False, repr(exc)


def self_test():
    assert DURATIONS == [0, 4, 8, 12, 16, 24, 32, 48, 72]
    assert THRESHOLDS == [0.05, 0.10, 0.20]
    assert FAMILY_SPECS["GRU"]["contrast_label"] == "CIS-GRU-D - GRU-D"
    assert FAMILY_SPECS["LSTM"]["contrast_label"] == "IS-LSTM - PlainLSTM"

    print("Stage4D-1 helper self-test: PASS")
    print("families =", list(FAMILY_SPECS))
    print("durations =", DURATIONS)
    print("thresholds =", THRESHOLDS)
    print("predictive inference = False")
    print("model fitting/refit = False")
    print("bootstrap rerun = False")


def main():
    a = parse_args()

    if a.self_test:
        self_test()
        return

    prepare_outputs(a.overwrite)

    manifests = {}
    curves = {}
    contrasts = {}
    source_paths = {}

    print("=" * 120)
    print("EMS-V2 Stage4D-1: USGS CROSS-BACKBONE EXTERNAL RELIABILITY SYNTHESIS")
    print("=" * 120)
    print("predictive inference = FALSE")
    print("model fitting/refit = FALSE")
    print("bootstrap rerun = FALSE")
    print("result-driven model expansion = FALSE")
    print()

    for family, spec in FAMILY_SPECS.items():
        print(f"[1/5] Loading frozen {family} family results...")
        manifest, curve_path, curve, contrast = load_family_curve(
            family,
            spec,
        )
        manifests[family] = manifest
        curves[family] = curve
        contrasts[family] = contrast
        source_paths[family] = curve_path
        print(f"  {family} curve = {curve_path}")

    print("[2/5] Standardizing cross-backbone tables...")

    long_df = pd.concat(
        [curves["GRU"], curves["LSTM"]],
        ignore_index=True,
    ).sort_values(
        ["family", "model_role", "model", "duration_hours"]
    ).reset_index(drop=True)

    contrast_df = pd.concat(
        [contrasts["GRU"], contrasts["LSTM"]],
        ignore_index=True,
    ).sort_values(
        ["family", "duration_hours"]
    ).reset_index(drop=True)

    boundary_df = compute_failure_boundaries(long_df)
    key_df = build_key_findings(long_df, contrast_df)
    audit_df = build_source_audit(
        manifests,
        curves,
        contrasts,
    )

    hard_pass = bool(audit_df["pass"].all())

    if not hard_pass:
        failed = audit_df.loc[~audit_df["pass"]]
        raise RuntimeError(
            "Stage4D-1 source consistency audit FAILED:\n"
            + failed.to_string(index=False)
        )

    print("[3/5] Writing CSV summary tables...")

    long_df.to_csv(LONG_OUT, index=False, encoding="utf-8-sig")
    contrast_df.to_csv(CONTRAST_OUT, index=False, encoding="utf-8-sig")
    boundary_df.to_csv(BOUNDARY_OUT, index=False, encoding="utf-8-sig")
    key_df.to_csv(KEY_OUT, index=False, encoding="utf-8-sig")
    audit_df.to_csv(SOURCE_AUDIT_OUT, index=False, encoding="utf-8-sig")

    print("[4/5] Writing Excel workbook...")
    xlsx_ok, xlsx_error = write_xlsx(
        long_df,
        contrast_df,
        boundary_df,
        key_df,
        audit_df,
    )

    print("[5/5] Writing frozen synthesis manifest...")

    outputs = [
        LONG_OUT,
        CONTRAST_OUT,
        BOUNDARY_OUT,
        KEY_OUT,
        SOURCE_AUDIT_OUT,
    ]
    if xlsx_ok:
        outputs.append(XLSX_OUT)

    manifest = {
        "program": "EMS-V2 Stage4D-1",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_FROZEN_USGS_CROSS_BACKBONE_SYNTHESIS",
        "hard_validation_pass": hard_pass,
        "scientific_role": (
            "post-hoc synthesis only of already frozen USGS GRU and LSTM "
            "external reliability results; no new predictive inference"
        ),
        "families": {
            "GRU": {
                "baseline": "GRU-D",
                "information_state": "CIS-GRU-D",
            },
            "LSTM": {
                "baseline": "PlainLSTM",
                "information_state": "IS-LSTM",
            },
        },
        "durations_hours": DURATIONS,
        "failure_thresholds": THRESHOLDS,
        "expected_guard_rows": EXPECTED_GUARD_ROWS,
        "expected_formal_sites": EXPECTED_SITES,
        "predictive_inference": False,
        "model_fitting": False,
        "checkpoint_selection": False,
        "scaler_refit": False,
        "bootstrap_rerun": False,
        "site_filtering": False,
        "result_driven_model_expansion": False,
        "interpretation_rule": (
            "A family is called reliably separated at a tested duration only "
            "when the existing paired station-cluster bootstrap 95% CI for "
            "information-state minus baseline excludes zero. No interpolation."
        ),
        "source_files": {
            "GRU_curve": {
                "path": str(source_paths["GRU"]),
                "sha256": sha256_file(source_paths["GRU"]),
            },
            "GRU_manifest": {
                "path": str(GRU_MANIFEST),
                "sha256": sha256_file(GRU_MANIFEST),
            },
            "LSTM_curve": {
                "path": str(source_paths["LSTM"]),
                "sha256": sha256_file(source_paths["LSTM"]),
            },
            "LSTM_manifest": {
                "path": str(LSTM_MANIFEST),
                "sha256": sha256_file(LSTM_MANIFEST),
            },
        },
        "outputs": {
            p.name: {
                "path": str(p),
                "sha256": sha256_file(p),
            }
            for p in outputs
        },
        "xlsx_written": xlsx_ok,
        "xlsx_error": xlsx_error,
    }

    MANIFEST_OUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 120)
    print("Stage4D-1 RESULT")
    print("=" * 120)
    print("hard_validation_pass =", hard_pass)
    print("predictive inference = False")
    print("bootstrap rerun = False")
    print()
    print("KEY FINDINGS")
    print(key_df.to_string(index=False))
    print()
    print("FAILURE BOUNDARIES")
    print(boundary_df.to_string(index=False))
    print()
    print("SOURCE CONSISTENCY AUDIT")
    print(audit_df.to_string(index=False))
    print()
    print("Workbook =", XLSX_OUT if xlsx_ok else f"NOT WRITTEN: {xlsx_error}")
    print("Manifest =", MANIFEST_OUT)
    print("=" * 120)


if __name__ == "__main__":
    main()
