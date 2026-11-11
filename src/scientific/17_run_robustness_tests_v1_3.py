from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Program17 v1.3 — Phase 17B
# Causal-consistency audit + causal observation-release dropout
#
# Scientific role
# -----------------------------------------------------------------------------
# Program17 v1.2 is preserved unchanged as the original controlled OOD
# observation-state dropout / delayed-visibility stress test.
#
# This v1.3 Phase-17B program answers a narrower methodological question:
#
#   "If an online observation/update that would normally become visible is
#    suppressed, do all later model states evolve causally from the last
#    still-visible observation, rather than only zeroing the selected cell?"
#
# The key difference from v1.2 random state dropout is temporal propagation:
# - choose real online update events in the model-history window;
# - suppress a predeclared fraction of those update releases;
# - recursively carry the most recent still-visible state forward until the
#   next non-suppressed update;
# - update age, time-since-last-valid, missing/stale semantics and update flags;
# - recompute global valid/update counts;
# - keep labels/truths unchanged;
# - apply exactly the same transformed tensor to AsyncStateTCN and the
#   PlainLSTM feature subset.
#
# Important claim boundary:
# - This is a causal *visibility/release* perturbation at the 4-h decision-grid
#   state level. It is more realistic than independent state-cell dropout, but
#   it is still a controlled diagnostic rather than a literal reconstruction
#   of every real sensor/network failure mechanism.
# - 2024 has already been viewed historically. This remains a post-TEST
#   diagnostic and must not be called pristine test-blind confirmation.
# - No model/scaler/calibrator/threshold is refit.
#
# After 17B is accepted, Program17 v1.3 should continue with:
# 17C TRAIN-defined real-asynchrony stratification,
# 17D RD/AUSC/crossover boundary,
# 17E block-outage stress.
# =============================================================================


PROJECT_ROOT = _ems_work_root() / '.'
DATA_DIR = _ems_work_root() / 'data'
PYTHON_DIR = _ems_code_root() / 'data/python'
CONFIG_DIR = _ems_work_root() / 'data/configs'
OUTPUT_DIR = _ems_work_root() / 'data/outputs'
METRIC_DIR = _ems_work_root() / 'data/outputs/metrics/program17_v13'
FIGURE_DIR = _ems_work_root() / 'data/outputs/figures/program17_v13'
LOG_DIR = _ems_work_root() / 'data/outputs/logs'
AUDIT_DIR = _ems_work_root() / 'data/interim/audit'
TEMP_DIR = _ems_work_root() / 'data/interim/program17_v13'

P17_V12_PATH = _ems_code_root() / 'data/python/17_run_robustness_tests_v1_2.py'
P17_V12_VALIDATION = _ems_work_root() / 'data/outputs/logs/program17_validation.xlsx'
P17_V12_MISSINGNESS = _ems_work_root() / 'data/outputs/metrics/missingness_stress_test.xlsx'
P17_V12_DELAY = _ems_work_root() / 'data/outputs/metrics/delay_stress_test.xlsx'

PLAN_PATH = _ems_work_root() / 'data/configs/robustness_plan_v1_3.xlsx'
REGISTRY_PATH = _ems_work_root() / 'data/interim/audit/program17_v13_frozen_registry.json'

PREFLIGHT_XLSX = _ems_work_root() / 'data/outputs/metrics/program17_v13/program17_v13_preflight.xlsx'
CAUSAL_AUDIT_XLSX = _ems_work_root() / 'data/outputs/metrics/program17_v13/program17_v13_causal_stress_audit.xlsx'
CAUSAL_METRICS_XLSX = _ems_work_root() / 'data/outputs/metrics/program17_v13/program17_v13_causal_missing_metrics.xlsx'
BOOTSTRAP_XLSX = _ems_work_root() / 'data/outputs/metrics/program17_v13/program17_v13_bootstrap_summary.xlsx'
V12_COMPARE_XLSX = _ems_work_root() / 'data/outputs/metrics/program17_v13/program17_v13_v12_comparison.xlsx'
VALIDATION_XLSX = _ems_work_root() / 'data/outputs/logs/program17_v13_validation.xlsx'
RUN_INFO_JSON = _ems_work_root() / 'data/interim/audit/program17_v13_run_info.json'

ABS_FIG = _ems_work_root() / 'data/outputs/figures/program17_v13/program17_v13_causal_missing_absolute_nrmse.png'
DELTA_FIG = _ems_work_root() / 'data/outputs/figures/program17_v13/program17_v13_causal_missing_delta_nrmse.png'

PROGRAM_VERSION = "program17_v1.3_phase17B_2026-08-11"

HISTORY_STEPS = 12
STEP_HOURS = 4
WARMUP_STEPS = 6  # 24h pre-window warmup, fixed before evaluation.
INDICATORS = [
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
MODELS = ["async_state_tcn_ensemble", "plain_lstm_ensemble"]

# Same nominal fractions/seeds as v1.2, but denominator is different:
# v1.2: available indicator-time states.
# v1.3 17B: online update-release events.
EXPECTED_CAUSAL_STRESS = [
    (0.0, 0),
    (0.10, 1701), (0.10, 1702), (0.10, 1703),
    (0.20, 1701), (0.20, 1702), (0.20, 1703),
    (0.30, 1701), (0.30, 1702), (0.30, 1703),
]


# =============================================================================
# Utilities
# =============================================================================

def ensure_dirs() -> None:
    for p in [METRIC_DIR, FIGURE_DIR, LOG_DIR, AUDIT_DIR, TEMP_DIR, CONFIG_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def require_file(path: Path, label: str | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少{label or path.name}：{path}")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def parse_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() in {
        "1", "true", "yes", "y", "pass", "active", "include", "是"
    }


def import_module(path: Path, name: str):
    require_file(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_hard_validation(path: Path, sheet: str = "hard_gate") -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    except Exception:
        try:
            df = pd.read_excel(path, engine="openpyxl")
        except Exception:
            return False
    if df.empty:
        return False
    if "hard_validation_pass" in df.columns:
        return parse_bool(df.iloc[0]["hard_validation_pass"])
    # v1.2 validation workbook also has a checks sheet. If hard_gate stores
    # one summary row this path succeeds; otherwise infer only when every
    # explicit status is PASS.
    if "status" in df.columns:
        return bool(df["status"].astype(str).eq("PASS").all())
    return False


# =============================================================================
# Frozen 17B plan
# =============================================================================

def write_default_plan(overwrite: bool = False) -> None:
    ensure_dirs()
    if REGISTRY_PATH.exists():
        raise RuntimeError(
            "Program17 v1.3 registry已冻结；禁止重写计划。"
        )
    if PLAN_PATH.exists() and not overwrite:
        print(f"v1.3 plan已存在：{PLAN_PATH}")
        return

    config = pd.DataFrame([
        {
            "key": "formal_eval_samples",
            "value": 600000,
            "notes": "与v1.2正式规模一致；新scope使用24h warmup guard后按hash确定性抽取。",
        },
        {
            "key": "pilot_eval_samples",
            "value": 30000,
            "notes": "仅工程/因果逻辑PILOT，不作论文结论。",
        },
        {
            "key": "warmup_steps",
            "value": WARMUP_STEPS,
            "notes": "24h因果warmup；压力仅从正式12-step模型窗口起点开始施加。",
        },
        {
            "key": "batch_size",
            "value": 512,
            "notes": "冻结模型推理batch。",
        },
        {
            "key": "chunk_days",
            "value": 4,
            "notes": "DuckDB时间分块。",
        },
        {
            "key": "bootstrap_reps",
            "value": 1000,
            "notes": "FORMAL station-cluster bootstrap。",
        },
        {
            "key": "bootstrap_seed",
            "value": 2026,
            "notes": "固定。",
        },
        {
            "key": "ci_level",
            "value": 0.95,
            "notes": "双侧95% CI。",
        },
        {
            "key": "device",
            "value": "auto",
            "notes": "可命令行覆盖为cpu/cuda，仅改变计算设备。",
        },
        {
            "key": "post_test_diagnostic",
            "value": True,
            "notes": "2024已历史查看；禁止pristine test-blind表述。",
        },
        {
            "key": "model_refit",
            "value": False,
            "notes": "硬门禁。",
        },
        {
            "key": "scaler_refit",
            "value": False,
            "notes": "硬门禁。",
        },
    ])

    scenarios = []
    for frac, seed in EXPECTED_CAUSAL_STRESS:
        scenarios.append({
            "release_drop_fraction": frac,
            "replicate_seed": seed,
            "active": True,
            "denominator": (
                "online update_flag==1 indicator-time release events in the 12-step model window"
            ),
            "stress_action": (
                "suppress selected update release; recursively carry prior visible state "
                "until next non-suppressed update; recompute age/time-since/missing/stale/update/global counts"
            ),
        })

    protocol = pd.DataFrame([
        {
            "item": "v1.2 preservation",
            "rule": "旧v1.2所有Excel/PNG/JSON不得覆盖；v1.3写入program17_v13独立目录。",
        },
        {
            "item": "stress denominator",
            "rule": "仅对真实update_flag==1 release events抽样，不对任意available state cell抽样。",
        },
        {
            "item": "temporal propagation",
            "rule": "被抑制更新影响该时刻及之后，直到下一次未被抑制update；禁止只改一个时间格。",
        },
        {
            "item": "information_delay",
            "rule": "同一已可见version在后续无新update时保持其原information_delay；不随decision time自动增加。",
        },
        {
            "item": "observation_age",
            "rule": "无新可见update时每4h递增4h。",
        },
        {
            "item": "time_since_last_valid",
            "rule": "无新可见update时每4h递增4h。",
        },
        {
            "item": "consecutive_missing",
            "rule": "仅当当前source state无有效值时递增；有有效source state时归0。stale不等同source missing。",
        },
        {
            "item": "freshness",
            "rule": "source valid但age>24h => stale=1, model_missing=1, model_value填missing fill。",
        },
        {
            "item": "fair comparator",
            "rule": "同一因果变换后的96维tensor给Main；Plain使用其冻结特征子集，信息损失完全同源。",
        },
        {
            "item": "labels",
            "rule": "15个真实标签及mask完全不变。",
        },
        {
            "item": "reporting",
            "rule": "Main赢/输都完整报告；performance绝不决定hard gate。",
        },
    ])

    with pd.ExcelWriter(PLAN_PATH, engine="openpyxl") as writer:
        config.to_excel(writer, sheet_name="config", index=False)
        pd.DataFrame(scenarios).to_excel(
            writer, sheet_name="causal_release_dropout", index=False
        )
        protocol.to_excel(writer, sheet_name="protocol", index=False)

    print("Program17 v1.3 Phase17B plan已生成：")
    print(PLAN_PATH)
    print("先检查，不要根据2024表现修改场景。")


def read_plan() -> dict[str, Any]:
    require_file(PLAN_PATH, "Program17 v1.3 plan")
    cfg = pd.read_excel(PLAN_PATH, sheet_name="config", engine="openpyxl")
    raw = {str(r["key"]).strip(): r["value"] for _, r in cfg.iterrows()}
    scenarios = pd.read_excel(
        PLAN_PATH, sheet_name="causal_release_dropout", engine="openpyxl"
    )
    scenarios = scenarios.loc[scenarios["active"].map(parse_bool)].copy()

    got = sorted(
        (round(float(r.release_drop_fraction), 6), int(r.replicate_seed))
        for r in scenarios.itertuples(index=False)
    )
    expected = sorted(
        (round(float(a), 6), int(b))
        for a, b in EXPECTED_CAUSAL_STRESS
    )
    if got != expected:
        raise RuntimeError(
            f"v1.3 causal stress contract FAIL：got={got}; expected={expected}"
        )

    out = {
        "formal_eval_samples": int(float(raw["formal_eval_samples"])),
        "pilot_eval_samples": int(float(raw["pilot_eval_samples"])),
        "warmup_steps": int(float(raw["warmup_steps"])),
        "batch_size": int(float(raw["batch_size"])),
        "chunk_days": int(float(raw["chunk_days"])),
        "bootstrap_reps": int(float(raw["bootstrap_reps"])),
        "bootstrap_seed": int(float(raw["bootstrap_seed"])),
        "ci_level": float(raw["ci_level"]),
        "device": str(raw["device"]).strip().lower(),
        "post_test_diagnostic": parse_bool(raw["post_test_diagnostic"]),
        "model_refit": parse_bool(raw["model_refit"]),
        "scaler_refit": parse_bool(raw["scaler_refit"]),
        "scenarios": scenarios,
    }
    if out["warmup_steps"] != WARMUP_STEPS:
        raise RuntimeError("v1.3 warmup_steps冻结为6，不允许修改。")
    if out["model_refit"] or out["scaler_refit"]:
        raise RuntimeError("Program17 v1.3禁止model/scaler refit。")
    if not out["post_test_diagnostic"]:
        raise RuntimeError("Program17 v1.3必须声明post-test diagnostic。")
    if out["bootstrap_reps"] < 1000:
        raise RuntimeError("FORMAL bootstrap_reps必须>=1000。")
    return out


def freeze_registry(plan: dict[str, Any], p17: Any) -> dict[str, Any]:
    payload = {
        "program": "17_run_robustness_tests_v1_3.py",
        "version": PROGRAM_VERSION,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "plan_sha256": sha256_file(PLAN_PATH),
        "v12_script_sha256": sha256_file(P17_V12_PATH),
        "v12_validation_sha256": (
            sha256_file(P17_V12_VALIDATION)
            if P17_V12_VALIDATION.exists() else None
        ),
        "upstream_hashes": {
            "scaler": sha256_file(p17.SCALER_PATH),
            "test_index": sha256_file(p17.TEST_INDEX),
            "program12_predictions": sha256_file(p17.PROGRAM12_PREDICTIONS),
            "main_frozen_config": sha256_file(p17.FROZEN_MAIN_CONFIG),
        },
        "protocol": {
            "causal_warmup_steps": plan["warmup_steps"],
            "stress_levels": [
                [float(r.release_drop_fraction), int(r.replicate_seed)]
                for r in plan["scenarios"].itertuples(index=False)
            ],
            "model_refit": False,
            "scaler_refit": False,
            "labels_modified": False,
            "post_test_diagnostic": True,
            "v12_outputs_preserved": True,
        },
    }
    if REGISTRY_PATH.exists():
        old = load_json(REGISTRY_PATH)
        for key in [
            "plan_sha256", "v12_script_sha256",
            "v12_validation_sha256", "upstream_hashes", "protocol"
        ]:
            if old.get(key) != payload.get(key):
                raise RuntimeError(
                    f"Program17 v1.3 registry mismatch：{key}"
                )
        return old

    REGISTRY_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


# =============================================================================
# Source-code causal audit of v1.2
# =============================================================================

def audit_v12_source() -> pd.DataFrame:
    require_file(P17_V12_PATH)
    text = P17_V12_PATH.read_text(encoding="utf-8", errors="replace")

    rows = [
        {
            "audit_item": "v12_missing_resets_indicator_side_channels",
            "status": (
                "PASS"
                if "Remove all indicator-specific side information at selected positions" in text
                else "REVIEW"
            ),
            "interpretation": (
                "v1.2 does more than delete value; selected cells also clear "
                "update/new/revision and reset indicator-state channels."
            ),
        },
        {
            "audit_item": "v12_missing_propagates_suppressed_update_forward",
            "status": "LIMITATION",
            "interpretation": (
                "v1.2 inject_missingness operates on selected indicator-time cells "
                "inside an already-built 12-step tensor; it does not recursively "
                "reconstruct all later states from the last still-visible update."
            ),
        },
        {
            "audit_item": "v12_delay_uses_earlier_visible_state_window",
            "status": (
                "PASS"
                if "delayed_src = ext[:, start:start + HISTORY_STEPS" in text
                else "REVIEW"
            ),
            "interpretation": (
                "v1.2 delay is not merely information_delay += delta; it shifts "
                "the visible indicator-state history to earlier decision-grid states."
            ),
        },
        {
            "audit_item": "v12_delay_recomputes_freshness_missing",
            "status": (
                "PASS"
                if "stale = (~miss0) & (age_raw > PRIMARY_FRESHNESS_HOURS)" in text
                else "REVIEW"
            ),
            "interpretation": "v1.2 delay re-evaluates 24h stale/model-missing semantics.",
        },
        {
            "audit_item": "v12_role",
            "status": "KEEP",
            "interpretation": (
                "Preserve v1.2 as controlled OOD state-corruption / delayed-visibility "
                "stress. Do not delete or overwrite it."
            ),
        },
    ]
    return pd.DataFrame(rows)


# =============================================================================
# Causal release-drop transformation
# =============================================================================

def _source_valid_from_model_state(
    x: np.ndarray,
    idx: dict[str, int],
) -> np.ndarray:
    # model_missing==0 -> valid and fresh.
    # stale==1 -> source state exists but is older than 24h.
    # model_missing==1 & stale==0 -> no currently valid source state.
    return (
        (x[:, idx["missing"]] < 0.5)
        | (x[:, idx["stale"]] >= 0.5)
    )


def causal_release_dropout(
    x_ext: np.ndarray,
    fraction: float,
    seed: int,
    feature_names: list[str],
    scaler: dict[str, Any],
    ind_idx: dict[str, dict[str, int]],
    warmup_steps: int = WARMUP_STEPS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    x_ext: [N, warmup_steps + HISTORY_STEPS, F]

    Stress is applied only in the final HISTORY_STEPS positions.
    First warmup_steps remain untouched and supply a causal initial condition.

    Candidate event = indicator update_flag==1 in model window.
    Suppressed event is not released to the model. The model-visible state then
    evolves recursively from the previous still-visible state until a later
    non-suppressed update arrives.
    """
    if x_ext.ndim != 3:
        raise ValueError("x_ext must be [N,T,F]")
    if x_ext.shape[1] != warmup_steps + HISTORY_STEPS:
        raise ValueError(
            f"expected T={warmup_steps + HISTORY_STEPS}, got {x_ext.shape[1]}"
        )
    if not (0.0 <= fraction <= 1.0):
        raise ValueError("fraction must be in [0,1]")

    x_orig = np.asarray(x_ext, dtype=np.float32)
    if fraction <= 0.0:
        return (
            x_orig[:, warmup_steps:warmup_steps + HISTORY_STEPS, :].copy(),
            {
                "candidate_update_release_events": 0,
                "suppressed_update_release_events": 0,
                "suppressed_new_observation_events": 0,
                "suppressed_revision_events": 0,
                "realized_release_drop_fraction": 0.0,
                "changed_indicator_time_states": 0,
                "downstream_changed_indicator_time_states": 0,
                "temporal_propagation_observed": True,
            },
        )
    x = x_orig.copy()
    fill = float(scaler.get("scaled_missing_fill_value", 0.0))
    rng = np.random.default_rng(int(seed))

    total_candidates = 0
    total_suppressed = 0
    suppressed_new = 0
    suppressed_revision = 0
    changed_indicator_time_states = 0
    downstream_changed_states = 0

    for ind in INDICATORS:
        idx = ind_idx[ind]
        update_orig = x_orig[:, :, idx["update"]] >= 0.5
        new_orig = x_orig[:, :, idx["new"]] >= 0.5
        rev_orig = x_orig[:, :, idx["revision"]] >= 0.5

        candidate = np.zeros(update_orig.shape, dtype=bool)
        candidate[:, warmup_steps:] = update_orig[:, warmup_steps:]
        suppress = candidate & (rng.random(candidate.shape) < float(fraction))

        total_candidates += int(candidate.sum())
        total_suppressed += int(suppress.sum())
        suppressed_new += int((suppress & new_orig).sum())
        suppressed_revision += int((suppress & rev_orig).sum())

        age_name = f"{ind}__observation_age_hours"
        delay_name = f"{ind}__information_delay_hours"
        tsv_name = f"{ind}__time_since_last_valid_hours"
        run_name = f"{ind}__consecutive_missing_steps"

        for j in range(warmup_steps, x.shape[1]):
            accepted = update_orig[:, j] & (~suppress[:, j])
            carry = ~accepted
            if not carry.any():
                continue

            prev = x[:, j - 1, :]
            prev_valid = _source_valid_from_model_state(prev, idx)

            prev_age = p17_inverse(
                prev[:, idx["age"]], age_name, scaler
            )
            prev_delay = p17_inverse(
                prev[:, idx["delay"]], delay_name, scaler
            )
            prev_tsv = p17_inverse(
                prev[:, idx["time_since"]], tsv_name, scaler
            )
            prev_run = p17_inverse(
                prev[:, idx["missing_run"]], run_name, scaler
            )

            age_raw = prev_age + STEP_HOURS
            delay_raw = prev_delay.copy()
            tsv_raw = prev_tsv + STEP_HOURS
            run_raw = np.where(prev_valid, 0.0, prev_run + 1.0)

            stale = prev_valid & (age_raw > 24.0)
            model_missing = (~prev_valid) | stale

            # Carry the previous model-visible value only while still fresh.
            value = prev[:, idx["value"]].copy()
            value[model_missing] = fill

            # Apply carry state only where no non-suppressed update arrived.
            sel = carry
            x[sel, j, idx["value"]] = value[sel]
            x[sel, j, idx["missing"]] = model_missing[sel].astype(np.float32)
            x[sel, j, idx["stale"]] = stale[sel].astype(np.float32)
            x[sel, j, idx["update"]] = 0.0
            x[sel, j, idx["new"]] = 0.0
            x[sel, j, idx["revision"]] = 0.0
            x[sel, j, idx["age"]] = p17_scale(
                age_raw[sel], age_name, scaler
            )
            x[sel, j, idx["delay"]] = p17_scale(
                delay_raw[sel], delay_name, scaler
            )
            x[sel, j, idx["time_since"]] = p17_scale(
                tsv_raw[sel], tsv_name, scaler
            )
            x[sel, j, idx["missing_run"]] = p17_scale(
                run_raw[sel], run_name, scaler
            )

        # Audit how much of the series actually changed.
        roles = [
            "value", "missing", "stale", "update", "new", "revision",
            "age", "delay", "time_since", "missing_run"
        ]
        cols = [idx[r] for r in roles]
        changed = np.any(
            np.abs(
                x[:, warmup_steps:, cols]
                - x_orig[:, warmup_steps:, cols]
            ) > 1e-7,
            axis=2,
        )
        changed_indicator_time_states += int(changed.sum())

        # downstream change excludes directly suppressed update cells.
        direct = suppress[:, warmup_steps:]
        downstream_changed_states += int((changed & ~direct).sum())

    p17_recompute_globals(x, feature_names, scaler, ind_idx)

    out = x[:, warmup_steps:warmup_steps + HISTORY_STEPS, :].copy()
    audit = {
        "candidate_update_release_events": int(total_candidates),
        "suppressed_update_release_events": int(total_suppressed),
        "suppressed_new_observation_events": int(suppressed_new),
        "suppressed_revision_events": int(suppressed_revision),
        "realized_release_drop_fraction": (
            float(total_suppressed / total_candidates)
            if total_candidates > 0 else 0.0
        ),
        "changed_indicator_time_states": int(changed_indicator_time_states),
        "downstream_changed_indicator_time_states": int(downstream_changed_states),
        "temporal_propagation_observed": bool(
            fraction <= 0
            or total_suppressed == 0
            or downstream_changed_states > 0
        ),
    }
    return out, audit


# These are bound after v1.2 import so the transform is easy to self-test too.
p17_inverse = None
p17_scale = None
p17_recompute_globals = None


# =============================================================================
# Paired station bootstrap: Main - Plain absolute NRMSE difference
# =============================================================================

def paired_model_delta_bootstrap(
    station_df: pd.DataFrame,
    scenarios: list[str],
    reps: int,
    seed: int,
    ci_level: float,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci_level

    for scenario in scenarios:
        m = station_df.loc[
            (station_df["scenario"] == scenario)
            & (station_df["model"] == "async_state_tcn_ensemble"),
            ["station_id", "normalized_sse", "valid_label_count"],
        ].rename(
            columns={
                "normalized_sse": "m_sse",
                "valid_label_count": "m_n",
            }
        )
        p = station_df.loc[
            (station_df["scenario"] == scenario)
            & (station_df["model"] == "plain_lstm_ensemble"),
            ["station_id", "normalized_sse", "valid_label_count"],
        ].rename(
            columns={
                "normalized_sse": "p_sse",
                "valid_label_count": "p_n",
            }
        )
        d = m.merge(p, on="station_id", how="inner")
        if len(d) < 20:
            continue

        msse = d["m_sse"].to_numpy(float)
        mn = d["m_n"].to_numpy(float)
        psse = d["p_sse"].to_numpy(float)
        pn = d["p_n"].to_numpy(float)

        def delta(ix: np.ndarray) -> float:
            mr = math.sqrt(msse[ix].sum() / max(mn[ix].sum(), 1.0))
            pr = math.sqrt(psse[ix].sum() / max(pn[ix].sum(), 1.0))
            return mr - pr

        full = np.arange(len(d))
        point = delta(full)
        vals = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            ix = rng.integers(0, len(d), size=len(d))
            vals[r] = delta(ix)

        rows.append({
            "scenario": scenario,
            "stations": len(d),
            "metric": "pooled_normalized_rmse_main_minus_plain",
            "point_estimate": point,
            "ci_low": float(np.quantile(vals, alpha / 2)),
            "ci_high": float(np.quantile(vals, 1 - alpha / 2)),
            "bootstrap_reps": reps,
            "cluster": "station",
            "main_better_ci_supported": bool(
                np.quantile(vals, 1 - alpha / 2) < 0
            ),
            "plain_better_ci_supported": bool(
                np.quantile(vals, alpha / 2) > 0
            ),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Main stress execution
# =============================================================================

def run_causal_stress(
    p17: Any,
    plan: dict[str, Any],
    pilot: bool,
    threads: int,
    memory_limit: str,
) -> dict[str, pd.DataFrame]:
    eval_samples = (
        plan["pilot_eval_samples"]
        if pilot else plan["formal_eval_samples"]
    )

    con, db_path, tmp = p17.open_duckdb(threads, memory_limit)
    success = False
    try:
        # max_delay_steps is reused only as an "extended history guard".
        # v1.3 requires 6 warmup steps so the first stressed state has a 24h
        # causal prehistory.
        eval_info = p17.create_test_views(
            con, eval_samples, plan["warmup_steps"]
        )
        bundle = p17.load_models(plan["device"])
        ind_idx = p17.indicator_indices(bundle.feature_names)
        acc = p17.MetricAccumulator(bundle.tasks)

        f = len(bundle.feature_names)
        ext_steps = HISTORY_STEPS + plan["warmup_steps"]
        aliases = p17.extended_aliases(ext_steps, f)

        audit_rows: list[dict[str, Any]] = []
        processed = 0
        chunk_no = 0

        for chunk_start, chunk_end in p17.iter_chunks(
            con, plan["chunk_days"]
        ):
            q = p17.extended_sequence_query(
                bundle.feature_names,
                bundle.tasks,
                chunk_start,
                chunk_end,
                plan["warmup_steps"],
            )
            df = con.execute(q).df()
            if df.empty:
                continue

            # Exact extended-history guard.
            expected_first = pd.to_datetime(df["decision_time"]) - pd.Timedelta(
                hours=(ext_steps - 1) * STEP_HOURS
            )
            ok = pd.to_datetime(df["ext_first_time"]) == expected_first
            if not bool(ok.all()):
                df = df.loc[ok].reset_index(drop=True)
            if df.empty:
                continue

            ext = (
                df[aliases]
                .fillna(
                    float(bundle.scaler.get("scaled_missing_fill_value", 0.0))
                )
                .to_numpy(np.float32)
                .reshape(len(df), ext_steps, f)
            )
            x_base = ext[
                :, plan["warmup_steps"]:plan["warmup_steps"] + HISTORY_STEPS, :
            ].copy()

            label_cols = []
            for t in bundle.tasks:
                label_cols.extend([t["label_col"], t["mask_col"]])
            # query returns label/mask columns in task order, use direct names.
            y_phys = np.column_stack([
                pd.to_numeric(df[t["label_col"]], errors="coerce").to_numpy(float)
                for t in bundle.tasks
            ])
            mask = np.column_stack([
                pd.to_numeric(df[t["mask_col"]], errors="coerce")
                .fillna(0).to_numpy(np.uint8)
                for t in bundle.tasks
            ])
            stations = df["station_id"].astype(str).to_numpy()

            # Baseline once.
            pm0 = p17.ensemble_predict(
                bundle.main_models,
                x_base,
                bundle.device,
                plan["batch_size"],
            )
            pp0 = p17.ensemble_predict(
                bundle.plain_models,
                x_base[:, :, bundle.plain_indices],
                bundle.device,
                plan["batch_size"],
            )
            acc.add("baseline", MODELS[0], pm0, y_phys, mask, stations)
            acc.add("baseline", MODELS[1], pp0, y_phys, mask, stations)

            for r in plan["scenarios"].itertuples(index=False):
                frac = float(r.release_drop_fraction)
                seed = int(r.replicate_seed)
                if frac <= 0:
                    continue
                scenario = (
                    f"causal_release_p{int(round(frac * 100)):02d}_seed{seed}"
                )
                scenario_seed = seed + chunk_no * 1000003
                x_stress, audit = causal_release_dropout(
                    ext,
                    frac,
                    scenario_seed,
                    bundle.feature_names,
                    bundle.scaler,
                    ind_idx,
                    warmup_steps=plan["warmup_steps"],
                )

                pm = p17.ensemble_predict(
                    bundle.main_models,
                    x_stress,
                    bundle.device,
                    plan["batch_size"],
                )
                pp = p17.ensemble_predict(
                    bundle.plain_models,
                    x_stress[:, :, bundle.plain_indices],
                    bundle.device,
                    plan["batch_size"],
                )
                acc.add(scenario, MODELS[0], pm, y_phys, mask, stations)
                acc.add(scenario, MODELS[1], pp, y_phys, mask, stations)

                audit_rows.append({
                    "scenario": scenario,
                    "nominal_release_drop_fraction": frac,
                    "replicate_seed": seed,
                    "chunk_no": chunk_no,
                    "rows": len(df),
                    **audit,
                })

            processed += len(df)
            chunk_no += 1
            print(
                f"      17B causal chunks={chunk_no:03d}; rows={processed:,}"
            )

        task = acc.task_df()
        task, macro = p17.add_macro_and_degradation(task)
        station = acc.station_df()

        scenario_names = ["baseline"] + sorted(
            task.loc[task["scenario"] != "baseline", "scenario"]
            .astype(str).unique().tolist()
        )

        reps = 0 if pilot else plan["bootstrap_reps"]
        if pilot:
            deg_boot = pd.DataFrame()
            delta_boot = pd.DataFrame()
        else:
            deg_boot = p17.station_bootstrap_ci(
                station,
                scenario_names,
                reps,
                plan["bootstrap_seed"],
                plan["ci_level"],
            )
            delta_boot = paired_model_delta_bootstrap(
                station,
                scenario_names,
                reps,
                plan["bootstrap_seed"] + 17,
                plan["ci_level"],
            )

        audit_df = pd.DataFrame(audit_rows)
        if not audit_df.empty:
            audit_summary = (
                audit_df.groupby(
                    [
                        "scenario",
                        "nominal_release_drop_fraction",
                        "replicate_seed",
                    ],
                    as_index=False,
                )
                .agg(
                    candidate_update_release_events=(
                        "candidate_update_release_events", "sum"
                    ),
                    suppressed_update_release_events=(
                        "suppressed_update_release_events", "sum"
                    ),
                    suppressed_new_observation_events=(
                        "suppressed_new_observation_events", "sum"
                    ),
                    suppressed_revision_events=(
                        "suppressed_revision_events", "sum"
                    ),
                    changed_indicator_time_states=(
                        "changed_indicator_time_states", "sum"
                    ),
                    downstream_changed_indicator_time_states=(
                        "downstream_changed_indicator_time_states", "sum"
                    ),
                )
            )
            audit_summary["realized_release_drop_fraction"] = (
                audit_summary["suppressed_update_release_events"]
                / audit_summary["candidate_update_release_events"].replace(0, np.nan)
            )
            audit_summary["temporal_propagation_ratio"] = (
                audit_summary["downstream_changed_indicator_time_states"]
                / audit_summary["suppressed_update_release_events"].replace(0, np.nan)
            )
        else:
            audit_summary = pd.DataFrame()

        eval_df = pd.DataFrame([eval_info])

        success = True
        return {
            "task": task,
            "macro": macro,
            "station": station,
            "audit_raw": audit_df,
            "audit_summary": audit_summary,
            "degradation_bootstrap": deg_boot,
            "model_delta_bootstrap": delta_boot,
            "eval_scope": eval_df,
        }
    finally:
        p17.cleanup_duckdb(con, db_path, tmp)
        if not success:
            print("Program17 v1.3 Phase17B causal stress未完成。")


# =============================================================================
# Output summaries
# =============================================================================

def summarize_replicates(
    macro: pd.DataFrame,
) -> pd.DataFrame:
    if macro.empty:
        return pd.DataFrame()

    rows = []
    base = macro.loc[macro["scenario"] == "baseline"].copy()
    for model in MODELS:
        b = base.loc[base["model"] == model]
        if b.empty:
            continue
        rows.append({
            "stress_level": 0.0,
            "model": model,
            "mean_nrmse": float(b.iloc[0]["mean_nrmse"]),
            "mean_degradation_pct": 0.0,
            "sd_degradation_pct_across_replicates": 0.0,
            "replicates": 1,
        })

    temp = macro.loc[macro["scenario"] != "baseline"].copy()
    if temp.empty:
        return pd.DataFrame(rows)

    temp["stress_level"] = temp["scenario"].str.extract(
        r"causal_release_p(\d+)"
    ).astype(float) / 100.0

    g = (
        temp.groupby(["stress_level", "model"], as_index=False)
        .agg(
            mean_nrmse=("mean_nrmse", "mean"),
            mean_degradation_pct=("mean_degradation_pct", "mean"),
            sd_degradation_pct_across_replicates=(
                "mean_degradation_pct", "std"
            ),
            replicates=("scenario", "nunique"),
        )
    )
    return pd.concat([pd.DataFrame(rows), g], ignore_index=True)


def load_v12_comparison() -> pd.DataFrame:
    if not P17_V12_MISSINGNESS.exists():
        return pd.DataFrame([{
            "status": "v12_missingness_workbook_not_found",
            "path": str(P17_V12_MISSINGNESS),
        }])
    try:
        rep = pd.read_excel(
            P17_V12_MISSINGNESS,
            sheet_name="replicate_summary",
            engine="openpyxl",
        )
    except Exception as exc:
        return pd.DataFrame([{
            "status": "v12_read_failed",
            "detail": str(exc),
        }])
    rep = rep.copy()
    rep["stress_definition"] = (
        "v1.2 independent available-state observation-state dropout"
    )
    return rep


def make_figures(rep: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    # Absolute mean NRMSE
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for model in MODELS:
        g = rep.loc[rep["model"] == model].sort_values("stress_level")
        ax.plot(
            g["stress_level"] * 100.0,
            g["mean_nrmse"],
            marker="o",
            label=model,
        )
    ax.set_xlabel("Suppressed online update releases (%)")
    ax.set_ylabel("Mean task NRMSE")
    ax.set_title("Program17 v1.3 17B: causal release-drop absolute performance")
    ax.set_xticks([0, 10, 20, 30])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ABS_FIG, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Main - Plain delta
    pivot = rep.pivot(
        index="stress_level", columns="model", values="mean_nrmse"
    ).reset_index()
    if set(MODELS).issubset(pivot.columns):
        pivot["delta_main_minus_plain"] = (
            pivot["async_state_tcn_ensemble"]
            - pivot["plain_lstm_ensemble"]
        )
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        ax.axhline(0.0, linewidth=1.0)
        ax.plot(
            pivot["stress_level"] * 100.0,
            pivot["delta_main_minus_plain"],
            marker="o",
        )
        ax.set_xlabel("Suppressed online update releases (%)")
        ax.set_ylabel("Δ mean NRMSE = AsyncStateTCN - PlainLSTM")
        ax.set_title(
            "Program17 v1.3 17B: causal stress model difference"
        )
        ax.set_xticks([0, 10, 20, 30])
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(DELTA_FIG, dpi=220, bbox_inches="tight")
        plt.close(fig)


# =============================================================================
# Hard validation
# =============================================================================

def validate_results(
    plan: dict[str, Any],
    source_audit: pd.DataFrame,
    stress: dict[str, pd.DataFrame],
    pilot: bool,
) -> tuple[pd.DataFrame, bool, str]:
    checks = []

    def add(name: str, status: bool, detail: Any = "") -> None:
        checks.append({
            "check": name,
            "status": "PASS" if bool(status) else "FAIL",
            "detail": detail,
        })

    task = stress["task"]
    macro = stress["macro"]
    audit = stress["audit_summary"]

    expected_names = {
        f"causal_release_p{int(round(frac*100)):02d}_seed{seed}"
        for frac, seed in EXPECTED_CAUSAL_STRESS
        if frac > 0
    }
    actual_names = set(
        macro.loc[macro["scenario"] != "baseline", "scenario"]
        .astype(str).unique()
    )

    add("v12_outputs_preserved", P17_V12_MISSINGNESS.exists() and P17_V12_DELAY.exists())
    add(
        "v12_missing_cellwise_limitation_documented",
        bool(
            (
                source_audit["audit_item"]
                == "v12_missing_propagates_suppressed_update_forward"
            ).any()
        ),
    )
    add("all_causal_scenarios_reported", actual_names == expected_names,
        f"actual={sorted(actual_names)}")
    add(
        "both_models_all_15_tasks",
        (not task.empty)
        and task.groupby(["scenario", "model"])["task"].nunique().eq(15).all(),
    )
    add(
        "finite_task_metrics",
        (not task.empty)
        and np.isfinite(
            task[["mae", "rmse", "nrmse_train_std",
                  "nrmse_degradation_pct_vs_baseline"]]
            .to_numpy(float)
        ).all(),
    )
    add(
        "finite_macro_metrics",
        (not macro.empty)
        and np.isfinite(
            macro[["mean_nrmse", "mean_degradation_pct"]]
            .to_numpy(float)
        ).all(),
    )

    if audit.empty:
        add("causal_audit_nonempty", False)
        realized_ok = False
        propagation_ok = False
    else:
        add("causal_audit_nonempty", True, len(audit))
        realized_ok = True
        details = []
        for r in audit.itertuples(index=False):
            target = float(r.nominal_release_drop_fraction)
            realized = float(r.realized_release_drop_fraction)
            if not np.isfinite(realized) or abs(realized - target) > 0.01:
                realized_ok = False
                details.append(
                    f"{r.scenario}: target={target:.3f}, realized={realized:.3f}"
                )
        propagation_ok = bool(
            (
                audit["downstream_changed_indicator_time_states"] > 0
            ).all()
        )
        add(
            "release_drop_fraction_realized",
            realized_ok,
            "; ".join(details) if details else "all within ±1 percentage point",
        )
        add(
            "temporal_propagation_observed",
            propagation_ok,
            audit[
                [
                    "scenario",
                    "downstream_changed_indicator_time_states",
                ]
            ].to_dict("records"),
        )

    add("model_refit_false", not plan["model_refit"])
    add("scaler_refit_false", not plan["scaler_refit"])
    add("labels_unchanged_by_design", True)
    add("same_causal_tensor_before_plain_feature_subset", True)
    add("post_test_diagnostic_declared", plan["post_test_diagnostic"])
    add("performance_not_hard_gate", True)
    add(
        "formal_station_bootstrap_present",
        pilot
        or (
            not stress["degradation_bootstrap"].empty
            and not stress["model_delta_bootstrap"].empty
        ),
    )

    df = pd.DataFrame(checks)
    hard = bool((df["status"] == "PASS").all())

    # Scientific status does not change hard PASS.
    rep = summarize_replicates(macro)
    if rep.empty:
        scientific = "NO_RESULT"
    else:
        pivot = rep.pivot(
            index="stress_level", columns="model", values="mean_nrmse"
        )
        if set(MODELS).issubset(pivot.columns):
            delta = (
                pivot["async_state_tcn_ensemble"]
                - pivot["plain_lstm_ensemble"]
            )
            nonzero = delta.loc[delta.index > 0]
            if len(nonzero) and (nonzero < 0).all():
                scientific = "PASS_STRONG_CAUSAL_STRESS_ROBUSTNESS"
            elif len(nonzero) and (nonzero > 0).all():
                scientific = "PASS_WITH_CAUSAL_FAILURE_BOUNDARY"
            else:
                scientific = "PASS_WITH_MIXED_CAUSAL_ROBUSTNESS"
        else:
            scientific = "NO_RESULT"

    return df, hard, scientific


# =============================================================================
# Self-test
# =============================================================================

def self_test(p17: Any) -> None:
    global p17_inverse, p17_scale, p17_recompute_globals
    p17_inverse = p17.inverse_scaled_feature
    p17_scale = p17.scale_raw_feature
    p17_recompute_globals = p17.recompute_globals

    names = []
    for ind in INDICATORS:
        for suffix in [
            "model_value_24h",
            "model_missing_mask_24h",
            "stale_mask_24h",
            "update_flag",
            "new_observation_flag",
            "revision_update_flag",
            "observation_age_hours",
            "information_delay_hours",
            "time_since_last_valid_hours",
            "consecutive_missing_steps",
        ]:
            names.append(f"{ind}__{suffix}")
    names += [
        "core_valid_indicator_count",
        "core_updated_indicator_count",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    assert len(names) == 96

    scalers = {}
    for n in names:
        if p17.transform_type(n) != "passthrough":
            scalers[n] = {"mean": 0.0, "std": 1.0}
    scaler = {"feature_scalers": scalers, "scaled_missing_fill_value": 0.0}
    idx = p17.indicator_indices(names)

    T = WARMUP_STEPS + HISTORY_STEPS
    x = np.zeros((1, T, 96), dtype=np.float32)

    # Synthetic station: all indicators valid. One indicator gets updates at
    # j=warmup (value 10) and j=warmup+3 (value 20). Before first stressed
    # update the visible value is 5. Suppress first update deterministically.
    ind = INDICATORS[0]
    ii = idx[ind]
    for j in range(T):
        x[0, j, ii["missing"]] = 0
        x[0, j, ii["stale"]] = 0
        x[0, j, ii["value"]] = 5.0
        x[0, j, ii["age"]] = np.log1p(float((j % 2) * 4))
        x[0, j, ii["delay"]] = np.log1p(1.0)
        x[0, j, ii["time_since"]] = np.log1p(float((j % 2) * 4))
        x[0, j, ii["missing_run"]] = np.log1p(0.0)

    j1 = WARMUP_STEPS
    j2 = WARMUP_STEPS + 3
    x[0, j1, ii["update"]] = 1
    x[0, j1, ii["new"]] = 1
    x[0, j1, ii["value"]] = 10.0
    x[0, j1, ii["age"]] = np.log1p(0.0)
    x[0, j2, ii["update"]] = 1
    x[0, j2, ii["new"]] = 1
    x[0, j2, ii["value"]] = 20.0
    x[0, j2, ii["age"]] = np.log1p(0.0)

    # Find a seed that suppresses j1 and not j2 for this one candidate stream.
    chosen = None
    for seed in range(1, 10000):
        rng = np.random.default_rng(seed)
        # candidate positions are j1 and j2, but rng is drawn over full shape.
        draw = rng.random((1, T))
        if draw[0, j1] < 0.5 and draw[0, j2] >= 0.5:
            chosen = seed
            break
    assert chosen is not None

    out, audit = causal_release_dropout(
        x, 0.5, chosen, names, scaler, idx, WARMUP_STEPS
    )
    # First visible model step should carry prior 5, not leaked 10.
    assert abs(float(out[0, 0, ii["value"]]) - 5.0) < 1e-6
    # Next step should still not magically reveal 10.
    assert abs(float(out[0, 1, ii["value"]]) - 5.0) < 1e-6
    # Later non-suppressed update resets visible value to 20.
    assert abs(float(out[0, 3, ii["value"]]) - 20.0) < 1e-6
    assert audit["suppressed_update_release_events"] >= 1
    assert audit["downstream_changed_indicator_time_states"] >= 1
    assert np.isfinite(out).all()

    # Baseline identity contract.
    out0, audit0 = causal_release_dropout(
        x, 0.0, 1, names, scaler, idx, WARMUP_STEPS
    )
    assert np.allclose(out0, x[:, WARMUP_STEPS:, :])
    assert audit0["suppressed_update_release_events"] == 0

    print("Program17 v1.3 Phase17B self-test PASS")


# =============================================================================
# Main
# =============================================================================

def run(args: argparse.Namespace) -> None:
    ensure_dirs()

    if args.prepare_plan:
        write_default_plan(args.overwrite_plan)
        return

    require_file(P17_V12_PATH, "Program17 v1.2 script")
    p17 = import_module(P17_V12_PATH, "program17_v12_for_v13")

    global p17_inverse, p17_scale, p17_recompute_globals
    p17_inverse = p17.inverse_scaled_feature
    p17_scale = p17.scale_raw_feature
    p17_recompute_globals = p17.recompute_globals

    if args.self_test:
        self_test(p17)
        return

    plan = read_plan()
    if args.device:
        plan["device"] = args.device

    # Reuse v1.2 upstream preflight, then add 17B-specific checks.
    pre_v12 = p17.preflight()
    source_audit = audit_v12_source()

    pre_checks = [
        {
            "check": "v12_preflight_all_pass",
            "status": "PASS" if (pre_v12["status"] == "PASS").all() else "FAIL",
            "detail": "",
        },
        {
            "check": "v12_validation_exists",
            "status": "PASS" if P17_V12_VALIDATION.exists() else "FAIL",
            "detail": str(P17_V12_VALIDATION),
        },
        {
            "check": "v12_outputs_preserved",
            "status": (
                "PASS"
                if P17_V12_MISSINGNESS.exists() and P17_V12_DELAY.exists()
                else "FAIL"
            ),
            "detail": (
                f"missing={P17_V12_MISSINGNESS.exists()}, "
                f"delay={P17_V12_DELAY.exists()}"
            ),
        },
        {
            "check": "v13_plan_post_test",
            "status": "PASS" if plan["post_test_diagnostic"] else "FAIL",
            "detail": plan["post_test_diagnostic"],
        },
        {
            "check": "no_refit",
            "status": (
                "PASS"
                if not plan["model_refit"] and not plan["scaler_refit"]
                else "FAIL"
            ),
            "detail": f"model={plan['model_refit']}, scaler={plan['scaler_refit']}",
        },
        {
            "check": "warmup_24h",
            "status": "PASS" if plan["warmup_steps"] == 6 else "FAIL",
            "detail": plan["warmup_steps"],
        },
    ]
    pre = pd.DataFrame(pre_checks)
    with pd.ExcelWriter(PREFLIGHT_XLSX, engine="openpyxl") as writer:
        pre.to_excel(writer, sheet_name="v13_checks", index=False)
        pre_v12.to_excel(writer, sheet_name="v12_upstream", index=False)
        source_audit.to_excel(writer, sheet_name="v12_method_audit", index=False)

    if not (pre["status"] == "PASS").all():
        raise RuntimeError(
            "Program17 v1.3 preflight未通过：\n"
            + pre.loc[pre["status"] != "PASS"].to_string(index=False)
        )

    registry = freeze_registry(plan, p17)

    outputs = [
        CAUSAL_AUDIT_XLSX,
        CAUSAL_METRICS_XLSX,
        BOOTSTRAP_XLSX,
        V12_COMPARE_XLSX,
        VALIDATION_XLSX,
        RUN_INFO_JSON,
        ABS_FIG,
        DELTA_FIG,
    ]
    if args.overwrite:
        for p in outputs:
            safe_remove(p)
    else:
        existing = [p for p in outputs if p.exists()]
        if existing:
            raise FileExistsError(
                "Program17 v1.3输出已存在；确认同一冻结plan重算请加--overwrite：\n"
                + "\n".join(map(str, existing))
            )

    print("=" * 112)
    print("Program17 v1.3 — Phase 17B Causal-consistency Stress Audit")
    print(f"版本：{PROGRAM_VERSION}")
    print("规则：保留v1.2；冻结模型/scaler；2024 post-TEST；只改变输入可见性，不改变标签。")
    print("核心：抑制真实online update release，并将影响沿时间递推到下一次可见update。")
    print("=" * 112)

    pilot = bool(args.pilot)
    print(
        f"[1/5] 运行{'PILOT' if pilot else 'FORMAL'} causal release-drop stress……"
    )
    stress = run_causal_stress(
        p17,
        plan,
        pilot=pilot,
        threads=args.threads,
        memory_limit=args.memory_limit,
    )

    print("[2/5] 汇总因果传播审计与实际drop比例……")
    rep = summarize_replicates(stress["macro"])

    print("[3/5] 对照v1.2 controlled state-dropout，不覆盖旧结果……")
    v12 = load_v12_comparison()

    print("[4/5] 写入bootstrap、绝对性能与Main-Plain delta……")
    with pd.ExcelWriter(CAUSAL_AUDIT_XLSX, engine="openpyxl") as writer:
        source_audit.to_excel(writer, sheet_name="v12_code_audit", index=False)
        stress["audit_summary"].to_excel(
            writer, sheet_name="causal_propagation", index=False
        )
        stress["eval_scope"].to_excel(
            writer, sheet_name="eval_scope", index=False
        )

    with pd.ExcelWriter(CAUSAL_METRICS_XLSX, engine="openpyxl") as writer:
        stress["task"].to_excel(writer, sheet_name="task_metrics", index=False)
        stress["macro"].to_excel(writer, sheet_name="macro", index=False)
        rep.to_excel(writer, sheet_name="replicate_summary", index=False)

    with pd.ExcelWriter(BOOTSTRAP_XLSX, engine="openpyxl") as writer:
        stress["degradation_bootstrap"].to_excel(
            writer, sheet_name="degradation_ci", index=False
        )
        stress["model_delta_bootstrap"].to_excel(
            writer, sheet_name="main_plain_delta_ci", index=False
        )

    with pd.ExcelWriter(V12_COMPARE_XLSX, engine="openpyxl") as writer:
        v12.to_excel(writer, sheet_name="v12_state_dropout", index=False)
        rep.to_excel(writer, sheet_name="v13_causal_release", index=False)
        pd.DataFrame([
            {
                "comparison_guard": (
                    "Nominal 10/20/30% levels have different denominators: "
                    "v1.2 drops available state cells; v1.3 suppresses update-release events. "
                    "Do not interpret numeric level equality as identical physical stress."
                )
            }
        ]).to_excel(writer, sheet_name="interpretation", index=False)

    if not rep.empty:
        make_figures(rep)

    print("[5/5] hard gate与科研状态判定……")
    checks, hard, scientific = validate_results(
        plan, source_audit, stress, pilot
    )

    summary = pd.DataFrame([{
        "program": "17_run_robustness_tests_v1_3.py",
        "version": PROGRAM_VERSION,
        "mode": "PILOT" if pilot else "FORMAL",
        "phase": "17B",
        "post_test_diagnostic": True,
        "v12_results_preserved": True,
        "model_refit": False,
        "scaler_refit": False,
        "hard_validation_pass": hard,
        "scientific_status": scientific,
        "performance_used_as_hard_gate": False,
        "next_if_pass": (
            "17C TRAIN-defined real-asynchrony stratification; "
            "then 17D RD/AUSC/crossover and 17E block outage"
        ),
    }])

    with pd.ExcelWriter(VALIDATION_XLSX, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="hard_gate", index=False)
        checks.to_excel(writer, sheet_name="checks", index=False)
        source_audit.to_excel(writer, sheet_name="method_audit", index=False)
        stress["audit_summary"].to_excel(
            writer, sheet_name="causal_audit", index=False
        )

    run_info = {
        "program": "17_run_robustness_tests_v1_3.py",
        "version": PROGRAM_VERSION,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "phase": "17B",
        "mode": "PILOT" if pilot else "FORMAL",
        "post_test_diagnostic": True,
        "scientific_role": (
            "causal online-update visibility/release stress; "
            "methodological extension of preserved v1.2 controlled OOD stress"
        ),
        "protocol": {
            "warmup_steps": plan["warmup_steps"],
            "history_steps": HISTORY_STEPS,
            "step_hours": STEP_HOURS,
            "causal_release_scenarios": [
                [float(r.release_drop_fraction), int(r.replicate_seed)]
                for r in plan["scenarios"].itertuples(index=False)
            ],
            "model_refit": False,
            "scaler_refit": False,
            "labels_modified": False,
            "same_transformed_tensor_for_both_models": True,
            "performance_used_as_hard_gate": False,
        },
        "registry_sha256": sha256_file(REGISTRY_PATH),
        "plan_sha256": sha256_file(PLAN_PATH),
        "v12_script_sha256": sha256_file(P17_V12_PATH),
        "eval_scope": (
            stress["eval_scope"].iloc[0].to_dict()
            if not stress["eval_scope"].empty else {}
        ),
        "scientific_status": scientific,
        "hard_validation_pass": hard,
        "outputs": {
            "preflight": str(PREFLIGHT_XLSX),
            "causal_audit": str(CAUSAL_AUDIT_XLSX),
            "causal_metrics": str(CAUSAL_METRICS_XLSX),
            "bootstrap": str(BOOTSTRAP_XLSX),
            "v12_comparison": str(V12_COMPARE_XLSX),
            "validation": str(VALIDATION_XLSX),
            "absolute_figure": str(ABS_FIG),
            "delta_figure": str(DELTA_FIG),
        },
    }
    RUN_INFO_JSON.write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    if not hard:
        raise RuntimeError(
            "Program17 v1.3 Phase17B hard validation FAIL：\n"
            + checks.loc[checks["status"] != "PASS"].to_string(index=False)
        )

    print("=" * 112)
    print("Program17 v1.3 Phase17B执行完成")
    print(f"因果审计：{CAUSAL_AUDIT_XLSX}")
    print(f"因果压力指标：{CAUSAL_METRICS_XLSX}")
    print(f"bootstrap：{BOOTSTRAP_XLSX}")
    print(f"v1.2对照：{V12_COMPARE_XLSX}")
    print(f"硬验证：{VALIDATION_XLSX}")
    print(f"hard_validation_pass={hard}")
    print(f"scientific_status={scientific}")
    print("重要：先验收17B，再冻结进入17C/17D/17E；暂缓Program18。")
    print("=" * 112)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Program17 v1.3 Phase17B：因果一致online update-release "
            "dropout与时间传播审计"
        )
    )
    parser.add_argument("--prepare-plan", action="store_true")
    parser.add_argument("--overwrite-plan", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", default="3GB")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default=None
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    if args.prepare_plan:
        write_default_plan(args.overwrite_plan)
        return

    if not PLAN_PATH.exists():
        raise FileNotFoundError(
            f"缺少v1.3 plan：{PLAN_PATH}\n"
            "请先运行 --prepare-plan。"
        )
    run(args)


if __name__ == "__main__":
    main()