# Water-Quality-Forecast-Reliability

Reproducibility repository for evaluating water-quality forecast reliability under asynchronous monitoring, interrupted updates, and post-interruption recovery.

## Research overview

The study reconstructs the monitoring information available to water-quality forecasts and compares information-state augmentation with matched GRU-D, LSTM and TCN baselines. It evaluates nominal forecasting, controlled interruptions, selective-channel interruptions, recovery and reliability boundaries. The repository is journal-neutral.

The current study uses the following protocol. The bundled compact workflow has a smaller scope and does not reproduce the complete study by itself.

| Item | Current study | Bundled executable scope |
|---|---|---|
| China network | 2,045 stations across the 2022–2024 archive | 192-station processed subset |
| Time roles | 2022 TRAIN; 2023 VALIDATION; 2024 retrospective TEST | Compact training uses 2022; default inference uses 2023; no 2024 TEST prediction |
| Forecast definition | 4 h decision grid; 12 history steps; 9 inputs; 5 targets; horizons 4/12/24 h | Same national input/task definitions |
| Primary model pairs | GRU-D / CIS-GRU-D; PlainLSTM64 / IS-LSTM; PlainTCN64 / IS-TCN64 | Original seed-2026 checkpoints; additional capacity controls and traditional baselines retained |
| USGS external evaluation | 22 stations; frozen China-trained three-seed GRU ensembles; no local retraining | Matching archived summaries are included; the runnable 12-site local example uses a separate protocol |

See [current-study mapping and missing assets](docs/CURRENT_STUDY.md), [configuration guide](configs/README.md) and [legacy compatibility](docs/LEGACY_COMPATIBILITY.md). Archived experiments remain identifiable; their names, cohort sizes and results have not been relabelled as new experiments.

## Repository structure

```text
configs/             Frozen historical protocols, scalers and compact checkpoint registries
data/               Processed China subset, original sample indices and separate USGS assets
docs/               Execution order, data dictionary, study mapping and compatibility notes
results/            Preserved formal and historical reference outputs
scripts/            Existing compact command-line entry points
src/                Runtime adapters and preserved scientific implementations
supplementary_data/ Original Supplementary Data S01–S14 workbooks
tests/              Existing automated checks and archived execution evidence
runs/               New compact outputs only; ignored by Git
```

The code, frozen configurations, checkpoints, reference results and existing tests are preserved. [The current file inventory](docs/REPOSITORY_FILES_SHA256.csv) records this checkout; the older `docs/FILE_MANIFEST.csv` remains a historical build record.

## Quick start

Use Python 3.12 and the dependencies in [requirements.txt](requirements.txt). The historical observed environment is recorded in `configs/compact_reproduction/tested_environment.json`; it is not a complete training lockfile. A fresh installation was not executed during this documentation cleanup.

Create and activate a virtual environment, then install the dependencies (Windows PowerShell example):

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_repository.py" -v
python scripts/core_experiments/run_core_reproduction.py
```

The default command rebuilds inputs from the included causal China decision panel and original sample indices, loads the eight original seed2026 neural checkpoints and three frozen traditional baselines, predicts 15 tasks, computes metrics, runs all-channel outage, selective-channel and recovery analyses, and produces compact station-cluster bootstrap/max-t/BH-FDR summaries. All new outputs go to a fresh `runs/` directory. Existing run paths are refused; paper-reference results are never overwritten. `runs/` is ignored by Git.

Archived build evidence records a completed default run: **8 stations, 256 real 2023 VALIDATION samples, 15 tasks, 11 models**. All neural and classical outputs were finite. The original zero-outage input equivalence checks passed. All three original perturbation operators ran. The compact joint inference contains 12 contrasts, 200 station resamples and BH-FDR; it does **not** replace the paper's frozen 27-contrast analysis.

## Data sources, access restrictions and included China data

The complete source panel alone contains 12,102,476 states and occupies 1.62 GB in its existing storage. A real ZSTD level9 probe of its full schema already occupied 513,709,289 bytes after the first 3,600,000 rows, so a compact subset was selected for the approximately500MB target. No floating-point precision was reduced. The current author-approved ceiling is1GB; the complete measurements and file sizes are in `BUILD_SUMMARY.md`.

The subset contains **192 actual stations**, selected by observed-variable/year coverage and stored label availability, then ascending station ID. No prediction or TEST error was used. It includes **1,252,075 causal state rows**, **6,655,977 normalized historical observations**, **47,428 revision records**, and the existing TRAIN/VALIDATION/TEST indices. Nine input variables and five targets at 4/12/24-hour horizons are preserved. Files use lossless Parquet/Zstandard, with the original numeric/time values and data types. Every file is below100MiB; partitions target below50MB.

| Panel year | State rows | Stations | Stored time range |
|---|---:|---:|---|
| 2022 | 415,569 | 192 | 2022-01-01 00:00:00 to 2022-12-31 20:00:00 |
| 2023 | 420,480 | 192 | 2023-01-01 00:00:00 to 2023-12-31 20:00:00 |
| 2024 | 416,026 | 192 | 2024-01-01 00:00:00 to 2024-12-31 20:00:00 |

| Existing split | Sample-index rows | Stations | Stored decision range |
|---|---:|---:|---|
| TRAIN | 188,094 | 192 | 2022-01-10 04:00:00 to 2022-12-29 00:00:00 |
| VALIDATION | 346,108 | 192 | 2023-01-01 00:00:00 to 2023-12-26 00:00:00 |
| TEST | 304,492 | 192 | 2024-01-14 08:00:00 to 2024-12-30 20:00:00 |

The indices retain the original sample IDs, purge decisions, target times and all15 masks. These are Program09 split-index subsets; they must not be confused with the later full natural/guarded2024 analysis cohorts. The default compact evaluation uses the first8 selected stations and their earliest32 fully labeled2023 samples. Original partial-label rows remain in the dataset. The included2024 TEST is **not evaluated by the compact entry**.

Observations retain event_time, first/last seen times, values and quality flags. Revision tables retain revision_time, old/new values and version identity. Event scope is before2025; authentic later revisions of earlier observations remain provenance. `final_value` must not be used as a past-decision input. The runnable chain reads the existing correctly reconstructed panel and invokes the original causal model-input functions. No new observation or timestamp was synthesized, and no timezone conversion was introduced. Raw vendor archives/snapshot files, authentication material and original download caches are excluded.

See [data dictionary](docs/DATA_DICTIONARY.md) and `configs/compact_reproduction/data_selection.json` for exact fields, station rules and counts. This repository contains the code, processed datasets, configurations, and reference results required for the compact reproduction workflow. China observations originate from a commercial historical archive; raw vendor snapshots and download credentials are excluded. Redistribution rights require author confirmation. USGS data derive from the USGS National Water Information System, with site IDs, parameter codes and time windows retained. The actual [LICENSE](LICENSE) leaves code licensing and redistribution permission pending; this checkout does not grant an MIT license.

## Models and scientific implementation

The retained original implementations cover:

- GRU-D and CIS-GRU-D:9 physical indicator inputs, canonical M/Delta/X_last0 and S87 for CIS, with15 outputs.
- PlainLSTM64, IS-LSTM and PlainLSTM-H71:22 base channels; the IS branch encodes the original S87; the H71 capacity control is unchanged.
- PlainTCN64, IS-TCN64 and PlainTCN69:the original matched base/state inputs, causal residual blocks and channel counts.
- Ridge, TRAIN month/hour SeasonalMean and Persistence:the actual audited Program10 feature SQL, saved coefficients/means, fallback rules and metrics.

All56 retained scientific files were traced from requested stages and source dependencies, with function/class ASTs checked against the earlier organized sources. The runtime composes those original functions and classes. It does not introduce alternate toy models. Original historical top-level jobs are not executed when definitions are loaded. Shared models are instantiated from their canonical definitions; coupled original operator sources are retained for provenance. There is no dedicated figure-generation directory or rendering entry.

Model inputs are regenerated through Program08 state construction, Program09 frozen scaling, Program21E canonical GRU tensors, Program23B state ordering and the Program25 extended-state routine. Eight real VALIDATION samples matched the saved original full-input arrays **exactly** for X/M/Delta/X_last0/Y/Y_mask/S87/X22. Original source/data arrays are not a runtime dependency; the comparison is recorded in `tests/input_reconstruction_equivalence.json`.

## Frozen protocols and compact configuration

`configs/paper_protocol/` contains the actual historical frozen model settings, original seeds2026/2027/2028, task/split definitions, statistical settings, registries and provenance. These copied settings were not altered. Some files describe earlier cohorts or superseded branches; consult [the configuration guide](configs/README.md) before selecting a protocol. The 2024 analyses in the current study are retrospective, not an untouched prospective test.

`configs/compact_reproduction/` controls the explicitly compact scope, one original checkpoint seed2026, small station resampling budget and optional one-epoch training. Those settings are not the paper protocol. Frozen original TRAIN-only scalers are reused without refitting to validation/TEST or the small subset.

To actually train all eight original architectures on a small real TRAIN subset and then evaluate VALIDATION:

```bash
python scripts/model_training/train_compact.py --station-count 2 --samples-per-station 4 --no-stress
```

Archived build evidence records this command:32 real TRAIN samples, one epoch for every neural variant, followed by8 validation samples. It uses the original masked-MSE function, original architectures and AdamW; its budget is explicitly compact. New checkpoints are marked `_compact_trained.pt` under `runs/`. A saved compact GRU checkpoint was also reloaded and predicted successfully. No full formal model was retrained, and the formal checkpoints were not overwritten.

`--checkpoint-registry` can load an explicit JSON map from original model names to existing saved checkpoint paths; default paths are repository-relative. Use a fresh output path inside this repository's `runs/`. `--models` can select an original model subset; unavailable paired inference is then explicitly reported.

## Core analyses and references

The default compact scenarios are24-hour all-channel release suppression,24-hour DO-only suppression, and24-hour DO suppression followed by8-hour recovery. The original Program17E,25B,29C2 and30C1 causal operators reconstruct masks, ages/delays, global counts and GRU states. Unaffected channels and original labels remain unchanged. Basic comparison/metrics and station bootstrap use the original functions; max-t arithmetic is executed from the unmodified W05 assignment ASTs, on the explicitly compact contrast family. BH adjustment uses the original inference implementation.

`results/paper_reference/`, `results/core_experiment_summaries/` and `results/external_validation/` are copied **historical formal outputs**, not new reproduction results. They include model comparisons, confidence intervals, joint27/max-t, FDR, natural-state, outage/selective/recovery and separate external products. Large baseline/CI workbooks contribute only original aggregate sheets; raw draws/large per-station details are omitted. The actual S01–S14 workbooks are in `supplementary_data/`; their `Raw_*` sheets contain processed aggregates/protocol fields and were retained after content inspection, not removed by name. These workbooks use an earlier supplementary numbering scheme. [The supplementary-data guide](supplementary_data/README.md) maps verified current-study results without renaming historical sheets. The archived 27-contrast family must not be substituted for the current study’s 18-contrast LSTM/TCN simultaneous sensitivity analysis or for its pointwise intervals.

## USGS external evaluation and separate historical local branch

The current 22-station external evaluation uses frozen China-trained models and unchanged training scalers. Its six pooled NRMSE values and four station-paired summaries match the archived `cis_vs_grud` and `cluster_bootstrap` sheets in `results/external_validation/historical/cis/program32R3C_usgs_cis_grud_metrics.xlsx` at the precision displayed in the current Table S10. The complete matched inputs, predictions and all three-seed weights required to rerun this campaign are not bundled.

The command below instead runs the separate historical local-USGS fixture; it does not reproduce the current 22-station evaluation:

```bash
python scripts/external_validation/run_usgs_fixture.py
```

This verified branch rebuilds the original local-USGS tensors on two stations'2022Q4 validation window, evaluates the genuine5-indicator/S51 GRU pair, and runs zero/8-hour outage checks. It produced60 samples and46 guarded samples. It does not pad USGS features into the national9-indicator schema. The full small12-site processed data, station IDs, parameter codes and eight UTC windows are supplied. The **separate22-site historical transfer** retains its own definitions, source programs and reference results; it is not combined with local training, and its complete historical data/inference were not rerun.

## Full-data use and limits

The same input-building and prediction code accepts an explicit `--data-root` containing `data/china_processed/panel/`, `data/cohort_definitions/{train,validation}/` and an ordered `selected_stations.csv`, with the documented original columns. Increase `--station-count` and `--samples-per-station` or a separate compact configuration to use more actual data. Do not generate substitute fields or assume a subset reproduces the full national results. Large scopes may require the original station-batched formal programs rather than this in-memory compact coordinator.

Exact formal-scale reproduction additionally requires the lawful complete processed inputs, original cohort definitions and all original three-seed checkpoints or original full training. The full scientific sources and frozen protocols are retained under `src/scientific/` and `configs/paper_protocol/`. Their legacy input namespace can be directed to an independent full workspace with `EMS_FULL_PROJECT_ROOT`; there is no hard-coded source-drive fallback. Full historical CLI orchestration remains unverified and some original byte-hash preflights can reject relocated source/metadata. No hash check or expected hash was falsified to force a pass. Full formal training, full national/USGS campaigns, raw-to-panel replay, and exact paper-wide reproduction were not performed. No frozen2024 TEST metric was recomputed.

## Validation and environment

Archived build records report five lightweight acceptance tests. That evidence also records default China inference/three operators/compact joint inference, eight-model compact training, checkpoint reload, the USGS branch, exact native-input agreement and1,800 source-key/event/availability checks. Independent-directory portability passed:the default256-sample/11-model China workflow ran outside the original project, with the original project denied for Python file opens. All three metric/inference CSVs matched byte-for-byte. Evidence is in tests/independence.json. The old build manifest is docs/FILE_MANIFEST.csv; inspect BUILD_SUMMARY.md for that build’s physical size, file counts and remaining gaps. The new inventory is docs/REPOSITORY_FILES_SHA256.csv. Archived PASS records describe their original execution, not proof that every full-study workflow was rerun during this cleanup.

The actually observed host versions are recorded in `configs/compact_reproduction/tested_environment.json`. A fresh environment installation and reconstruction of the historical training lockfile were not tested. No software was installed by this build. No Git LFS is required by the retained file sizes.

This repository uses real processed Chinese surface-water data by default, rather than relying solely on the USGS example. Compact training, prediction, and perturbation analyses are kept separate from the formal paper results; the 192-station subset does not represent full national-scale reproduction. The original project, organized directories, and full asset package remain unchanged.


## Supplementary materials

[Supplementary Data S01–S14](supplementary_data/README.md) are preserved with their original numbering. `Supplementary_Data_S07.xlsx` contains current full-2023 GRU task values (`Raw_I`), nominal macro estimates and confidence intervals (`Raw_E`) and the 5,000-draw/seed-20261025 description (`Guide`). Other workbooks also retain older protocols and results. The current manuscript's Tables S1–S10 are not a one-to-one renaming of these fourteen files. Complete `Table_Source_Data/Frozen_Sheets` sources and raw bootstrap draws are not bundled under that namespace.

## License and citation

[LICENSE](LICENSE) is authoritative: the code license and data redistribution permission remain pending author determination. Existing third-party rights continue to apply. The earlier README's MIT claim was inconsistent with that file and has been corrected without changing the license.

Use [CITATION.cff](CITATION.cff) to identify this software and cite the exact commit used. The listed repository account is not an assertion of the manuscript's author list. The associated study is titled *Evaluating water-quality forecast reliability under asynchronous monitoring and interrupted updates*. Its authors, venue, publication status and DOI are not supplied here; add a paper citation only after verifying a public bibliographic record. No journal-specific submission citation is asserted.
