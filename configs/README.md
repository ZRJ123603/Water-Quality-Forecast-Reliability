# Configuration guide

All existing JSON/XLSX configurations, registries, scalers and model files are preserved byte-for-byte. This guide describes their scope; it does not change configuration keys, paths, training budgets, seeds or inference families.

| Location | Scope and use |
|---|---|
| `compact_reproduction/default.json` | Executable 192-station dataset subset; default 8 stations × 32 2023 validation samples, original seed-2026 checkpoints, 200 station resamples and 12 compact contrasts |
| `compact_reproduction/checkpoints.json` | Actual eight-model national seed-2026 checkpoint paths, including the two width controls |
| `compact_reproduction/usgs_checkpoints/` | Separate local-USGS model pair; not weights for the current 22-station frozen-China external evaluation |
| `paper_protocol/grud_frozen_config.json` | Preserved 2022/2023 fitting and checkpoint-selection protocol, 12 history steps, 9 inputs, 15 outputs, 64 hidden units and seeds 2026/2027/2028 |
| `paper_protocol/01E_LSTM_IS_LSTM_PROTOCOL.json` and `01F_TCN_IS_TCN_PROTOCOL.json` | Matched national model families and width controls; original settings retained |
| `paper_protocol/02A_CROSS_ARCH_OBSERVATION_SHIFT_PROTOCOL.json` | Later guard-cohort, interruption, selective and recovery protocol; includes retrospective status and 2,723,227 origins / 1,723 stations |
| `paper_protocol/contiguous_outage_failure_boundary_frozen_protocol.json` | Earlier pre-guard 2,730,449-origin / 1,724-station protocol. Its counts must not be used as the later common guard cohort |
| `paper_protocol/stage4c*` and local checkpoint registries | Historical locally trained USGS branches, retained for provenance and their actual runtime use |
| `paper_protocol/legacy_routes.json`, `source_index.json`, `asset_provenance.json` | Runtime routes and source/checksum lineage. A source path can name an external historical asset that is not bundled |

The current study's selective-channel BH families contain 12 scenarios at 24 h and 72 h for the GRU pair. Recovery-gain families contain 12 scenarios separately per model at recovery 4 h and 24 h. Current all-channel pointwise intervals and the 18 LSTM/TCN simultaneous sensitivity contrasts are distinct. Older broader families remain in their own frozen files and must not be relabelled.

Use [the current-study mapping](../docs/CURRENT_STUDY.md) and [legacy compatibility notes](../docs/LEGACY_COMPATIBILITY.md) when resolving historical paths. The compact configuration cannot be converted into the full study simply by changing its displayed name or station count.

The original `paper_positioning.journal_target` in `configs/paper_protocol/02A_CROSS_ARCH_OBSERVATION_SHIFT_PROTOCOL.json` is preserved historical metadata, not the current submission target. The whole-file SHA-256 is recorded in asset provenance and is used by the historical recovery workflow when validating saved stage-2 results. Altering only that journal field would change the frozen protocol hash, so the old value is explicitly retained rather than rewriting experimental history.
