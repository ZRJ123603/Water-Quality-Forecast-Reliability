from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# =============================================================================
# Program identity
# =============================================================================

PROGRAM = "32R3A_freeze_usgs_cis_adapter_protocol.py"
VERSION = "program32R3A_v1.0_2026-09-13"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'


# =============================================================================
# Authoritative frozen upstream assets
# =============================================================================

P32B_PROTOCOL = (
    _ems_work_root() / 'data/external/USGS/protocol/program32B_usgs_external_validation_protocol.json'
)

R1_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor'
)

R1_MANIFEST = (
    _ems_work_root() / 'data/external/USGS/program32R/program21_compatible_grud_tensor/program32R1_tensor_manifest.json'
)

P23_ROOT = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud'
)

P23_PROTOCOL = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/state_aware_grud_frozen_protocol.json'
)

P23B_MANIFEST = (
    _ems_work_root() / 'data/interim/program23/state_aware_grud/program23B_state_tensor_manifest.json'
)

SCALER_PATH = (
    _ems_work_root() / 'data/configs/scaler_parameters_v1.json'
)


# =============================================================================
# Output
# =============================================================================

OUT_ROOT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol'
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

PROTOCOL_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_usgs_cis_adapter_protocol.json'
)

MAPPING_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_feature_mapping.xlsx'
)

VALIDATION_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_validation.xlsx'
)

RUN_INFO_OUT = (
    _ems_work_root() / 'data/external/USGS/program32R/cis_adapter_protocol/program32R3A_run_info.json'
)


# =============================================================================
# Frozen CIS feature contract
# =============================================================================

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

USGS_MAPPED_INDICATORS = [
    "water_temperature",
    "ph",
    "dissolved_oxygen",
    "conductivity",
    "turbidity",
]

STRUCTURAL_UNAVAILABLE_INDICATORS = [
    "permanganate_index",
    "ammonia_nitrogen",
    "total_phosphorus",
    "total_nitrogen",
]

PER_INDICATOR_SUFFIXES = [
    "model_missing_mask_24h",
    "stale_mask_24h",
    "update_flag",
    "new_observation_flag",
    "revision_update_flag",
    "observation_age_hours",
    "information_delay_hours",
    "time_since_last_valid_hours",
    "consecutive_missing_steps",
]

GLOBAL_FEATURES = [
    "core_valid_indicator_count",
    "core_updated_indicator_count",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]


# Exact categories frozen BEFORE CIS external inference.
DIRECT_RECONSTRUCTION = "DIRECT_RECONSTRUCTION"
LEGAL_DERIVATION = "LEGAL_DERIVATION"
STRUCTURAL_UNAVAILABLE = "STRUCTURAL_UNAVAILABLE"
UNIDENTIFIABLE_PROVENANCE = "UNIDENTIFIABLE_PROVENANCE"


# =============================================================================
# Helpers
# =============================================================================

def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_json(
    path: Path,
    obj: Any,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )
            if not block:
                break
            h.update(block)

    return h.hexdigest()


def require_paths(
    paths: list[Path],
):
    missing = [
        str(p)
        for p in paths
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Program32R3A missing required frozen assets:\n"
            + "\n".join(missing)
        )


# =============================================================================
# Load authoritative assets
# =============================================================================

print("=" * 120)
print("Program32R3A - Freeze USGS -> CIS-GRU-D 87-dimensional adapter contract")
print("NO S TENSOR / NO CIS MODEL INFERENCE / NO TRAINING / NO REFIT / NO TUNING")
print("=" * 120)

required = [
    P32B_PROTOCOL,
    R1_MANIFEST,
    P23_PROTOCOL,
    P23B_MANIFEST,
    SCALER_PATH,
]

print("\n[1] Required frozen asset audit")

for p in required:
    print(
        f"{p.exists()}  {p}"
    )

require_paths(required)


p32b = load_json(
    P32B_PROTOCOL
)

r1 = load_json(
    R1_MANIFEST
)

p23 = load_json(
    P23_PROTOCOL
)

p23b = load_json(
    P23B_MANIFEST
)

scaler = load_json(
    SCALER_PATH
)


# =============================================================================
# Authoritative feature order
# =============================================================================

print("\n[2] Frozen CIS feature contract audit")

feature_order = list(
    p23b["tensor"]["feature_order"]
)

if len(feature_order) != 87:
    raise RuntimeError(
        f"Expected 87 CIS features, got {len(feature_order)}"
    )


expected_order = [
    f"{indicator}__{suffix}"
    for indicator in INDICATORS
    for suffix in PER_INDICATOR_SUFFIXES
] + GLOBAL_FEATURES


if feature_order != expected_order:
    raise RuntimeError(
        "Program23B feature order differs from frozen Program32R3A expectation."
    )


if not p23.get(
    "protocol_validation_pass",
    False,
):
    raise RuntimeError(
        "Program23A protocol validation did not pass."
    )


if not p23b.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program23B tensor manifest did not pass hard validation."
    )


if not r1.get(
    "hard_validation_pass",
    False,
):
    raise RuntimeError(
        "Program32R1 adapter did not pass hard validation."
    )


print("feature_count              =", len(feature_order))
print("per-indicator state count =", 9)
print("indicator count           =", 9)
print("global state count        =", 6)
print("history_steps             =", p23["data_contract"]["history_steps"])
print("history_interval_hours    =", p23["data_contract"]["history_interval_hours"])
print("history_span_hours        =", p23["data_contract"]["history_span_hours"])


# =============================================================================
# Frozen scaler contract
# =============================================================================

print("\n[3] Frozen Program09 scaler audit")

if scaler.get("fit_split") != "train":
    raise RuntimeError(
        "Program09 scaler is not TRAIN-fitted."
    )

if scaler.get("validation_refit_performed"):
    raise RuntimeError(
        "Validation refit unexpectedly TRUE."
    )

if scaler.get("test_refit_performed"):
    raise RuntimeError(
        "Test refit unexpectedly TRUE."
    )

if float(
    scaler.get(
        "scaled_missing_fill_value"
    )
) != 0.0:
    raise RuntimeError(
        "Expected scaled missing fill value = 0.0."
    )

if scaler.get(
    "binary_and_cyclic_features_scaled"
) is not False:
    raise RuntimeError(
        "Expected binary/cyclic features to be unscaled."
    )


feature_scalers = scaler[
    "feature_scalers"
]


# =============================================================================
# Frozen adapter semantics
# =============================================================================

def mapped_feature_semantics(
    indicator: str,
    suffix: str,
):
    """
    Return:
        class,
        raw_semantics,
        external_encoding,
        scientific_note
    """

    if suffix == "model_missing_mask_24h":

        return (
            LEGAL_DERIVATION,
            (
                "1 unless a valid current causal observation state exists "
                "and observation_age_hours <= 24."
            ),
            (
                "If latest valid USGS event exists and age<=24h: 0; "
                "otherwise: 1."
            ),
            (
                "Exact Program08 24h model-availability semantics."
            ),
        )

    if suffix == "stale_mask_24h":

        return (
            LEGAL_DERIVATION,
            (
                "1 iff observed causal state exists and "
                "observation_age_hours > 24."
            ),
            (
                "If latest valid USGS event exists and age>24h: 1; "
                "otherwise: 0."
            ),
            (
                "A never-observed channel is missing but not stale."
            ),
        )

    if suffix == "update_flag":

        return (
            DIRECT_RECONSTRUCTION,
            (
                "Any visible online state update since the previous "
                "4h decision point."
            ),
            (
                "Reuse exact Program32R1 state-transition rule: "
                "1 when latest finite USGS event selected at current "
                "decision differs from previous decision state."
            ),
            (
                "Uses the same repaired 4h event semantics as X/M/Delta."
            ),
        )

    if suffix == "new_observation_flag":

        return (
            DIRECT_RECONSTRUCTION,
            (
                "Update corresponds to a newly observed event_time."
            ),
            (
                "Set equal to update_flag for the USGS adapter when the "
                "selected latest finite event_time advances."
            ),
            (
                "USGS archive exposes observations but not version-history "
                "revisions; visible state advances are treated as new "
                "observation events."
            ),
        )

    if suffix == "revision_update_flag":

        return (
            UNIDENTIFIABLE_PROVENANCE,
            (
                "1 when the visible state update is a revision of the same "
                "observation."
            ),
            (
                "Encode 0 because no revision event is observable in the "
                "downloaded USGS archive."
            ),
            (
                "This means 'no observable revision event', NOT proof that "
                "the upstream USGS system never revised values."
            ),
        )

    if suffix == "observation_age_hours":

        return (
            LEGAL_DERIVATION,
            (
                "decision_time minus event_time of current observed causal state."
            ),
            (
                "If a latest valid event exists: decision_time - event_time "
                "in hours; otherwise raw NULL."
            ),
            (
                "Apply Program09 log1p_standard; raw NULL becomes scaled 0.0."
            ),
        )

    if suffix == "information_delay_hours":

        return (
            UNIDENTIFIABLE_PROVENANCE,
            (
                "event_time to first causally visible version time."
            ),
            (
                "Raw NULL for USGS because first_seen/release/version "
                "provenance is not present."
            ),
            (
                "Do NOT assume raw delay=0h. Program09 scaled missing "
                "representation is 0.0."
            ),
        )

    if suffix == "time_since_last_valid_hours":

        return (
            LEGAL_DERIVATION,
            (
                "decision_time minus most recent valid event_time."
            ),
            (
                "If any valid USGS event exists: decision_time - latest valid "
                "event_time; otherwise raw NULL."
            ),
            (
                "With no manufactured missing-state events, this can equal "
                "observation_age_hours after the first valid observation."
            ),
        )

    if suffix == "consecutive_missing_steps":

        return (
            LEGAL_DERIVATION,
            (
                "If observed_mask=1: 0. If no previous valid state exists: "
                "panel_row_no. Otherwise panel_row_no-last_valid_panel_row_no."
            ),
            (
                "Use exact 1-based 4h decision-step recurrence. "
                "Before the first valid event: 1,2,3,...; after valid state "
                "exists and remains current: 0."
            ),
            (
                "Apply Program09 log1p_standard using frozen TRAIN scaler."
            ),
        )

    raise RuntimeError(
        f"Unhandled mapped suffix: {suffix}"
    )


def structural_feature_semantics(
    indicator: str,
    suffix: str,
):
    """
    Four Program21 chemistry channels are absent from the USGS common-feature
    system and must remain structurally unavailable.
    """

    if suffix == "model_missing_mask_24h":
        return (
            STRUCTURAL_UNAVAILABLE,
            "Program21 channel does not exist in the USGS mapped feature system.",
            "Constant raw 1.",
            "Structurally unavailable -> model value unavailable.",
        )

    if suffix == "stale_mask_24h":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No observed causal state exists for this channel.",
            "Constant raw 0.",
            "Missing is not equivalent to stale.",
        )

    if suffix == "update_flag":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No source channel exists.",
            "Constant raw 0.",
            "No observable update can occur.",
        )

    if suffix == "new_observation_flag":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No source channel exists.",
            "Constant raw 0.",
            "No observable new event can occur.",
        )

    if suffix == "revision_update_flag":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No source channel exists.",
            "Constant raw 0.",
            "No adapter-visible revision event can occur.",
        )

    if suffix == "observation_age_hours":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No event_time exists for this channel.",
            "Raw NULL -> frozen scaled missing fill 0.0.",
            "Do not invent an age.",
        )

    if suffix == "information_delay_hours":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No source observation or release provenance exists.",
            "Raw NULL -> frozen scaled missing fill 0.0.",
            "Do not invent information delay.",
        )

    if suffix == "time_since_last_valid_hours":
        return (
            STRUCTURAL_UNAVAILABLE,
            "No valid source event exists.",
            "Raw NULL -> frozen scaled missing fill 0.0.",
            "Exact Program07 no-last-valid semantics.",
        )

    if suffix == "consecutive_missing_steps":
        return (
            STRUCTURAL_UNAVAILABLE,
            (
                "Channel has no valid state anywhere on the external station "
                "timeline."
            ),
            (
                "Use 1-based station 4h panel_row_no: 1,2,3,... from external "
                "timeline start."
            ),
            (
                "Then apply frozen Program09 log1p_standard transform."
            ),
        )

    raise RuntimeError(
        f"Unhandled structural suffix: {suffix}"
    )


# =============================================================================
# Construct exact 87-feature mapping
# =============================================================================

print("\n[4] Building frozen 87-feature mapping")

mapping_rows = []


for idx, feature in enumerate(
    feature_order
):

    # -------------------------------------------------------------------------
    # Global features
    # -------------------------------------------------------------------------

    if feature in GLOBAL_FEATURES:

        if feature == "core_valid_indicator_count":

            mapping_class = LEGAL_DERIVATION

            raw_semantics = (
                "Number of the 9 Program21 indicators with a causally "
                "available valid current source state."
            )

            external_encoding = (
                "Count current valid source states among the five mapped USGS "
                "channels; four structural channels contribute zero. "
                "Maximum possible count is 5."
            )

            scientific_note = (
                "Frozen Program09 standardization retained. This intentionally "
                "exposes structural feature-availability shift to CIS-GRU-D."
            )

        elif feature == "core_updated_indicator_count":

            mapping_class = LEGAL_DERIVATION

            raw_semantics = (
                "Number of Program21 indicator states updated at the current "
                "decision point."
            )

            external_encoding = (
                "Sum the nine adapter update_flags; four structural channels "
                "always contribute zero."
            )

            scientific_note = (
                "Frozen Program09 standardization retained."
            )

        elif feature == "hour_sin":

            mapping_class = DIRECT_RECONSTRUCTION

            raw_semantics = (
                "sin(2*pi*hour(decision_time)/24)."
            )

            external_encoding = (
                "Compute directly from frozen 4h decision_time."
            )

            scientific_note = (
                "Passthrough, no scaling."
            )

        elif feature == "hour_cos":

            mapping_class = DIRECT_RECONSTRUCTION

            raw_semantics = (
                "cos(2*pi*hour(decision_time)/24)."
            )

            external_encoding = (
                "Compute directly from frozen 4h decision_time."
            )

            scientific_note = (
                "Passthrough, no scaling."
            )

        elif feature == "doy_sin":

            mapping_class = DIRECT_RECONSTRUCTION

            raw_semantics = (
                "sin(2*pi*(day_of_year-1)/365.25)."
            )

            external_encoding = (
                "Compute directly from frozen 4h decision_time."
            )

            scientific_note = (
                "Passthrough, no scaling."
            )

        elif feature == "doy_cos":

            mapping_class = DIRECT_RECONSTRUCTION

            raw_semantics = (
                "cos(2*pi*(day_of_year-1)/365.25)."
            )

            external_encoding = (
                "Compute directly from frozen 4h decision_time."
            )

            scientific_note = (
                "Passthrough, no scaling."
            )

        else:
            raise RuntimeError(
                f"Unhandled global feature: {feature}"
            )

        indicator = None
        suffix = feature

    # -------------------------------------------------------------------------
    # Indicator-level features
    # -------------------------------------------------------------------------

    else:

        matched_indicator = None

        for indicator_candidate in INDICATORS:
            prefix = (
                indicator_candidate
                + "__"
            )

            if feature.startswith(
                prefix
            ):
                matched_indicator = (
                    indicator_candidate
                )
                break

        if matched_indicator is None:
            raise RuntimeError(
                f"Cannot resolve indicator for feature: {feature}"
            )

        indicator = (
            matched_indicator
        )

        suffix = feature[
            len(indicator)
            +
            2:
        ]


        if suffix not in PER_INDICATOR_SUFFIXES:
            raise RuntimeError(
                f"Unexpected suffix: {feature}"
            )


        if indicator in USGS_MAPPED_INDICATORS:

            (
                mapping_class,
                raw_semantics,
                external_encoding,
                scientific_note,
            ) = mapped_feature_semantics(
                indicator,
                suffix,
            )

        elif indicator in STRUCTURAL_UNAVAILABLE_INDICATORS:

            (
                mapping_class,
                raw_semantics,
                external_encoding,
                scientific_note,
            ) = structural_feature_semantics(
                indicator,
                suffix,
            )

        else:
            raise RuntimeError(
                f"Unclassified indicator: {indicator}"
            )


    # -------------------------------------------------------------------------
    # Frozen transform
    # -------------------------------------------------------------------------

    scaler_info = feature_scalers.get(
        feature
    )


    if scaler_info is None:

        transform = (
            "passthrough"
        )

        train_mean = None
        train_std = None

        scaled_missing_fill = (
            0.0
        )

    else:

        transform = scaler_info[
            "transform"
        ]

        train_mean = float(
            scaler_info[
                "mean"
            ]
        )

        train_std = float(
            scaler_info[
                "std"
            ]
        )

        scaled_missing_fill = float(
            scaler_info[
                "scaled_missing_fill_value"
            ]
        )


    mapping_rows.append(
        {
            "feature_index":
                idx,

            "feature_name":
                feature,

            "indicator":
                indicator,

            "suffix_or_global":
                suffix,

            "mapping_class":
                mapping_class,

            "raw_semantics":
                raw_semantics,

            "USGS_adapter_encoding":
                external_encoding,

            "transform":
                transform,

            "TRAIN_mean":
                train_mean,

            "TRAIN_std":
                train_std,

            "scaled_missing_fill":
                scaled_missing_fill,

            "scientific_note":
                scientific_note,
        }
    )


mapping_df = pd.DataFrame(
    mapping_rows
)


# =============================================================================
# Hard validation
# =============================================================================

print("\n[5] Hard adapter-contract validation")


class_counts = (
    mapping_df[
        "mapping_class"
    ]
    .value_counts()
    .to_dict()
)


expected_class_counts = {
    DIRECT_RECONSTRUCTION:
        14,

    LEGAL_DERIVATION:
        27,

    STRUCTURAL_UNAVAILABLE:
        36,

    UNIDENTIFIABLE_PROVENANCE:
        10,
}


scaled_count = int(
    mapping_df[
        "transform"
    ].isin(
        [
            "standard",
            "log1p_standard",
        ]
    ).sum()
)


passthrough_count = int(
    (
        mapping_df[
            "transform"
        ]
        ==
        "passthrough"
    ).sum()
)


log1p_count = int(
    (
        mapping_df[
            "transform"
        ]
        ==
        "log1p_standard"
    ).sum()
)


standard_count = int(
    (
        mapping_df[
            "transform"
        ]
        ==
        "standard"
    ).sum()
)


checks = {
    "program23_protocol_validation_pass":
        bool(
            p23.get(
                "protocol_validation_pass"
            )
        ),

    "program23B_hard_validation_pass":
        bool(
            p23b.get(
                "hard_validation_pass"
            )
        ),

    "program32R1_hard_validation_pass":
        bool(
            r1.get(
                "hard_validation_pass"
            )
        ),

    "feature_count_exact_87":
        len(
            mapping_df
        )
        ==
        87,

    "feature_order_exact":
        mapping_df[
            "feature_name"
        ].tolist()
        ==
        feature_order,

    "indicator_count_exact_9":
        len(
            INDICATORS
        )
        ==
        9,

    "mapped_indicator_count_exact_5":
        len(
            USGS_MAPPED_INDICATORS
        )
        ==
        5,

    "structural_indicator_count_exact_4":
        len(
            STRUCTURAL_UNAVAILABLE_INDICATORS
        )
        ==
        4,

    "class_counts_exact":
        class_counts
        ==
        expected_class_counts,

    "log1p_feature_count_36":
        log1p_count
        ==
        36,

    "standard_feature_count_2":
        standard_count
        ==
        2,

    "scaled_feature_count_38":
        scaled_count
        ==
        38,

    "passthrough_feature_count_49":
        passthrough_count
        ==
        49,

    "scaled_missing_fill_zero":
        bool(
            (
                mapping_df[
                    "scaled_missing_fill"
                ]
                ==
                0.0
            ).all()
        ),

    "no_raw_zero_delay_assumption":
        bool(
            mapping_df.loc[
                mapping_df[
                    "suffix_or_global"
                ]
                ==
                "information_delay_hours",
                "USGS_adapter_encoding",
            ]
            .str.contains(
                "NULL",
                case=False,
                regex=False,
            )
            .all()
        ),

    "structural_missing_mask_one":
        bool(
            mapping_df.loc[
                (
                    mapping_df[
                        "mapping_class"
                    ]
                    ==
                    STRUCTURAL_UNAVAILABLE
                )
                &
                (
                    mapping_df[
                        "suffix_or_global"
                    ]
                    ==
                    "model_missing_mask_24h"
                ),
                "USGS_adapter_encoding",
            ]
            .str.contains(
                "1",
                regex=False,
            )
            .all()
        ),

    "structural_stale_mask_zero":
        bool(
            mapping_df.loc[
                (
                    mapping_df[
                        "mapping_class"
                    ]
                    ==
                    STRUCTURAL_UNAVAILABLE
                )
                &
                (
                    mapping_df[
                        "suffix_or_global"
                    ]
                    ==
                    "stale_mask_24h"
                ),
                "USGS_adapter_encoding",
            ]
            .str.contains(
                "0",
                regex=False,
            )
            .all()
        ),

    "structural_consecutive_missing_progresses":
        bool(
            mapping_df.loc[
                (
                    mapping_df[
                        "mapping_class"
                    ]
                    ==
                    STRUCTURAL_UNAVAILABLE
                )
                &
                (
                    mapping_df[
                        "suffix_or_global"
                    ]
                    ==
                    "consecutive_missing_steps"
                ),
                "USGS_adapter_encoding",
            ]
            .str.contains(
                "1-based",
                regex=False,
            )
            .all()
        ),

    "no_tensor_construction_in_R3A":
        True,

    "no_model_inference_in_R3A":
        True,

    "no_training_refit_tuning":
        True,
}


hard_validation_pass = bool(
    all(
        checks.values()
    )
)


for k, v in checks.items():

    print(
        f"{k:52s}",
        (
            "PASS"
            if v
            else "FAIL"
        )
    )


print(
    "\nclass counts =",
    class_counts
)

print(
    "log1p_standard features =",
    log1p_count
)

print(
    "standard features       =",
    standard_count
)

print(
    "passthrough features    =",
    passthrough_count
)

print(
    "\nhard_validation_pass =",
    hard_validation_pass
)


if not hard_validation_pass:

    raise RuntimeError(
        "Program32R3A frozen contract validation failed."
    )


# =============================================================================
# Summary tables
# =============================================================================

summary_df = pd.DataFrame(
    [
        {
            "program":
                "32R3A",

            "scientific_role":
                "PRE_INFERENCE_EXTERNAL_CIS_ADAPTER_CONTRACT_FREEZE",

            "CIS_raw_state_dim":
                87,

            "indicator_state_dim":
                81,

            "global_state_dim":
                6,

            "mapped_USGS_channels":
                5,

            "structural_missing_channels":
                4,

            "direct_reconstruction_features":
                class_counts[
                    DIRECT_RECONSTRUCTION
                ],

            "legal_derivation_features":
                class_counts[
                    LEGAL_DERIVATION
                ],

            "structural_unavailable_features":
                class_counts[
                    STRUCTURAL_UNAVAILABLE
                ],

            "unidentifiable_provenance_features":
                class_counts[
                    UNIDENTIFIABLE_PROVENANCE
                ],

            "log1p_standard_features":
                log1p_count,

            "standard_features":
                standard_count,

            "passthrough_features":
                passthrough_count,

            "scaled_missing_fill":
                0.0,

            "information_delay_raw_zero_assumed":
                False,

            "revision_history_inferred":
                False,

            "model_inference":
                False,

            "training":
                False,

            "refit":
                False,

            "tuning":
                False,

            "hard_validation_pass":
                hard_validation_pass,
        }
    ]
)


validation_df = pd.DataFrame(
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
        for k, v in checks.items()
    ]
)


class_summary_df = (
    mapping_df
    .groupby(
        "mapping_class",
        as_index=False,
    )
    .agg(
        feature_count=(
            "feature_name",
            "count",
        )
    )
)


# =============================================================================
# Write mapping workbook
# =============================================================================

print("\n[6] Writing frozen feature-mapping workbook")


with pd.ExcelWriter(
    MAPPING_OUT,
    engine="openpyxl",
) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )

    mapping_df.to_excel(
        writer,
        sheet_name="feature_mapping_87",
        index=False,
    )

    class_summary_df.to_excel(
        writer,
        sheet_name="class_summary",
        index=False,
    )

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )


with pd.ExcelWriter(
    VALIDATION_OUT,
    engine="openpyxl",
) as writer:

    validation_df.to_excel(
        writer,
        sheet_name="hard_validation",
        index=False,
    )

    summary_df.to_excel(
        writer,
        sheet_name="summary",
        index=False,
    )


# =============================================================================
# Frozen protocol JSON
# =============================================================================

protocol = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "frozen_at":
        now_text(),

    "scientific_role":
        "PRE_INFERENCE_EXTERNAL_CIS_ADAPTER_CONTRACT_FREEZE",

    "purpose":
        (
            "Freeze the complete USGS-to-CIS-GRU-D 87-dimensional monitoring-"
            "state adapter before constructing S tensors or running any CIS "
            "external prediction."
        ),

    "post_result_adapter_changes_allowed":
        False,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "model_inference":
        False,

    "station_reselection":
        False,

    "sample_reselection":
        False,

    "base_external_cohort":
        {
            "source":
                "Program32R1 repaired Program21-compatible USGS cohort",

            "R1_manifest":
                str(
                    R1_MANIFEST
                ),

            "R1_hard_validation_pass":
                True,
        },

    "CIS_contract":
        {
            "history_steps":
                12,

            "history_interval_hours":
                4,

            "history_span_hours":
                44,

            "raw_state_dim":
                87,

            "layout":
                "9 indicators x 9 per-indicator states + 6 global/time features",

            "feature_order":
                feature_order,

            "per_indicator_suffixes":
                PER_INDICATOR_SUFFIXES,

            "global_features":
                GLOBAL_FEATURES,
        },

    "USGS_channel_contract":
        {
            "mapped_channels":
                USGS_MAPPED_INDICATORS,

            "structurally_unavailable_channels":
                STRUCTURAL_UNAVAILABLE_INDICATORS,

            "mapped_channel_count":
                5,

            "structural_channel_count":
                4,
        },

    "provenance_contract":
        {
            "first_seen_history_available":
                False,

            "revision_history_available":
                False,

            "information_delay_raw_zero_assumed":
                False,

            "information_delay_encoding":
                (
                    "Raw NULL because unidentifiable; Program09 frozen scaled "
                    "missing representation = 0.0."
                ),

            "revision_update_flag_encoding":
                (
                    "0 because no revision event is observable in the archive; "
                    "must not be interpreted as proof that upstream revisions "
                    "never occurred."
                ),
        },

    "structural_channel_contract":
        {
            "model_missing_mask_24h":
                1,

            "stale_mask_24h":
                0,

            "update_flag":
                0,

            "new_observation_flag":
                0,

            "revision_update_flag":
                0,

            "observation_age_hours":
                "RAW_NULL_TO_SCALED_ZERO",

            "information_delay_hours":
                "RAW_NULL_TO_SCALED_ZERO",

            "time_since_last_valid_hours":
                "RAW_NULL_TO_SCALED_ZERO",

            "consecutive_missing_steps":
                (
                    "1-based station decision-step count from external "
                    "4h timeline start: 1,2,3,..."
                ),
        },

    "mapped_channel_temporal_contract":
        {
            "model_missing_mask_24h":
                (
                    "0 iff a current valid observation state exists and "
                    "observation_age_hours <=24; else 1."
                ),

            "stale_mask_24h":
                (
                    "1 iff a current valid observation state exists and "
                    "observation_age_hours >24; else 0."
                ),

            "update_flag":
                (
                    "Exact Program32R1 4h latest-event state-transition rule."
                ),

            "new_observation_flag":
                (
                    "1 when the visible latest valid event_time advances at "
                    "the current decision point."
                ),

            "observation_age_hours":
                (
                    "decision_time - current latest valid event_time; NULL "
                    "before any valid event exists."
                ),

            "time_since_last_valid_hours":
                (
                    "decision_time - most recent valid event_time; NULL before "
                    "any valid event exists."
                ),

            "consecutive_missing_steps":
                (
                    "0 when observed current source state is valid; before any "
                    "valid state exists use 1-based panel_row_no."
                ),
        },

    "scaling_contract":
        {
            "source":
                str(
                    SCALER_PATH
                ),

            "fit_split":
                "train",

            "validation_refit":
                False,

            "test_refit":
                False,

            "binary_and_cyclic_scaled":
                False,

            "scaled_missing_fill_value":
                0.0,

            "continuous_state_transform":
                (
                    "log1p_standard for observation_age_hours, "
                    "information_delay_hours, time_since_last_valid_hours, "
                    "consecutive_missing_steps"
                ),

            "global_count_transform":
                "standard",

            "binary_transform":
                "passthrough",

            "cyclic_transform":
                "passthrough",
        },

    "mapping_class_counts":
        class_counts,

    "hard_guards":
        {
            "no_CIS_result_read_before_contract_freeze":
                True,

            "no_adapter_change_after_result":
                True,

            "no_information_delay_imputation":
                True,

            "no_first_seen_fabrication":
                True,

            "no_revision_history_fabrication":
                True,

            "no_structural_channel_value_fabrication":
                True,

            "same_R1_sample_cohort_required":
                True,

            "same_4h_timeline_required":
                True,

            "same_12_step_44h_history_required":
                True,
        },

    "asset_hashes":
        {
            "program32B_protocol_sha256":
                sha256_file(
                    P32B_PROTOCOL
                ),

            "program32R1_manifest_sha256":
                sha256_file(
                    R1_MANIFEST
                ),

            "program23_protocol_sha256":
                sha256_file(
                    P23_PROTOCOL
                ),

            "program23B_manifest_sha256":
                sha256_file(
                    P23B_MANIFEST
                ),

            "program09_scaler_sha256":
                sha256_file(
                    SCALER_PATH
                ),
        },

    "mapping_workbook":
        str(
            MAPPING_OUT
        ),

    "hard_validation_pass":
        hard_validation_pass,

    "next_stage":
        (
            "Program32R3B build frozen USGS CIS S.npy tensor aligned exactly "
            "to Program32R1 sample_id ordering. No model inference yet."
        ),
}


write_json(
    PROTOCOL_OUT,
    protocol,
)


# =============================================================================
# Run info
# =============================================================================

run_info = {
    "program":
        PROGRAM,

    "version":
        VERSION,

    "run_time":
        now_text(),

    "status":
        "PASS_USGS_CIS_ADAPTER_CONTRACT_FROZEN",

    "feature_count":
        87,

    "mapped_channels":
        5,

    "structurally_unavailable_channels":
        4,

    "mapping_class_counts":
        class_counts,

    "model_inference":
        False,

    "training":
        False,

    "refit":
        False,

    "tuning":
        False,

    "post_result_adapter_changes_allowed":
        False,

    "hard_validation_pass":
        hard_validation_pass,

    "next_action":
        "RUN_PROGRAM32R3B_BUILD_USGS_CIS_STATE_TENSOR",
}


write_json(
    RUN_INFO_OUT,
    run_info,
)


# =============================================================================
# Final console report
# =============================================================================

print("\n" + "=" * 120)
print("PROGRAM32R3A COMPLETE")
print("=" * 120)

print(
    "Feature count                 :",
    len(
        mapping_df
    )
)

print(
    "DIRECT_RECONSTRUCTION         :",
    class_counts[
        DIRECT_RECONSTRUCTION
    ]
)

print(
    "LEGAL_DERIVATION              :",
    class_counts[
        LEGAL_DERIVATION
    ]
)

print(
    "STRUCTURAL_UNAVAILABLE        :",
    class_counts[
        STRUCTURAL_UNAVAILABLE
    ]
)

print(
    "UNIDENTIFIABLE_PROVENANCE     :",
    class_counts[
        UNIDENTIFIABLE_PROVENANCE
    ]
)

print(
    "Mapped USGS channels          :",
    len(
        USGS_MAPPED_INDICATORS
    )
)

print(
    "Structural missing channels   :",
    len(
        STRUCTURAL_UNAVAILABLE_INDICATORS
    )
)

print(
    "Information delay raw=0 used  :",
    False
)

print(
    "CIS model inference           :",
    False
)

print(
    "Training/refit/tuning         :",
    "FALSE / FALSE / FALSE"
)

print(
    "Hard validation               :",
    hard_validation_pass
)

print(
    "Protocol                      :",
    PROTOCOL_OUT
)

print(
    "Feature mapping               :",
    MAPPING_OUT
)

print(
    "Validation                    :",
    VALIDATION_OUT
)

print(
    "Run info                      :",
    RUN_INFO_OUT
)

print(
    "Next action                   :",
    run_info[
        "next_action"
    ]
)

print("=" * 120)