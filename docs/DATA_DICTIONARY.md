# Data dictionary and provenance

The data are real existing processing outputs selected by fixed station IDs, not generated from manuscript counts. The selected192 stations have all nine variables observed in each of2022/2023/2024, at least32 completely labeled original TRAIN/VALIDATION records and at least32 original TEST records. Among1697 eligible stations, ascending station IDs were copied in groups32 until real lossless-data bytes reached the435MB selection target, within its475MB working cap. This yielded192 stations. The later author instruction permits up to1GB total; the existing approximately500MB candidate was retained. No error, prediction or TEST performance was used.

| Data group | Rows | Fields and meaning |
|---|---:|---|
| Causal panel | 1,252,075 | station_id, decision_time,9 indicator groups with actual values, observed/missing/update/new/revision states, age/delay, last-valid/missing-run descriptors, source observation/version keys; province/basin/section and global counts |
| Normalized observations | 6,655,977 | observation_key, station_id, indicator, event_time, prior-event interval, first/last seen, first/final numeric values, quality/status, revision/snapshot/conflict counts and delays |
| Revision events | 47,428 | observation_key, revision_id/time, old/new values and quality flags, event_time, indicator and source-year/type |
| TRAIN index | 188,094 | original2022 sample IDs and input spans, future target times, raw/scaled labels and15 masks |
| VALIDATION index | 346,108 | original2023 indices, same contract |
| TEST index | 304,492 | original2024 indices retained for provenance; not predicted/evaluated by the compact entry |

Panel coverage:

| Year | Rows | Stations | Range |
|---|---:|---:|---|
| 2022 | 415,569 | 192 | 2022-01-01 00:00:00 to 2022-12-31 20:00:00 |
| 2023 | 420,480 | 192 | 2023-01-01 00:00:00 to 2023-12-31 20:00:00 |
| 2024 | 416,026 | 192 | 2024-01-01 00:00:00 to 2024-12-31 20:00:00 |

China timestamps retain the original timezone-naive storage/parsing convention. USGS timestamps remain UTC-aware. No timestamp conversion, rounding, float downcast or new observation was applied. `__value`, first/final and old/new numeric values remain the source Float64 data; Parquet ZSTD level9 changes storage only. Native neural inputs are subsequently converted to Float32 by the original model-input functions, as in the formal programs.

Historical normalized events can precede2022 for warm-up. Both observation/revision subsets restrict event_time before2025;32 irrelevant2025-event revision rows were excluded so every retained revision key has a retained observation. Real revision timestamps for earlier events may extend into2025 and are retained as provenance/ground-truth history. Such later values must not enter past inputs. The default uses the existing as-of panel, not final_value. Event time, first availability and revision time are distinct concepts; the original07 source for event/version reconstruction is retained. The1800-key check verifies event/first-seen causality for actual saved states, not an independent full revision-stream rebuild.

Unnecessary raw text values, original filenames/raw row numbers and repeated archive metadata were omitted from the normalized event projection. All fields needed by the runnable state/model pipeline are retained. Source archives and unprocessed snapshot files are absent. Station identifiers and values were not fabricated or replaced; the explicit user request permits their local inclusion. Public redistribution rights for commercially archived China data remain to be confirmed by the author.

The nine input variables are water_temperature, ph, dissolved_oxygen, conductivity, turbidity, permanganate_index, ammonia_nitrogen, total_phosphorus and total_nitrogen. The five targets are dissolved_oxygen, ammonia_nitrogen, total_phosphorus, permanganate_index and total_nitrogen at4/12/24 hours (15 ordered tasks). Raw values, masks and original sample IDs preserve the source mappings and purges. The source Program09 TEST index is not the later natural/guarded2024 post-hoc cohort.

Program08/09 materialize135 scaled channels. The original frozen Program11/17 operator feature order selects96; CIS uses the original87 state channels, and the audited LSTM/TCN base selects22. GRU-D separately uses standardized causal valid arrivals X, M, canonical Delta and prior X_last0. All models use12 four-hour history points (44-hour span); the source extended-state operator supplies19 points (72-hour span) for perturbation support. Missing-value filling follows the original saved masks/scaler rules; it is not a synthetic measurement.

USGS local inputs are5 indicators, S51,14 LSTM base channels and3 dissolved-oxygen horizons. The two-station demonstration uses actual data from the12-site local branch. Historical transfer22-site definitions/reference results remain separate. Original raw USGS downloads and the large22-site tensor collection are not bundled.

The14 Supplementary Data workbooks retain their inspected processed aggregate/protocol sheets, including `Raw_*` where appropriate. No raw vendor source table or bootstrap-draw collection was identified in those included sheets. Exact worksheet lists/row counts are in configs/paper_protocol/supplementary_contents.json. The source/code and binary provenance of all retained files is recorded in FILE_MANIFEST.csv.


## Current-study interpretation

The 192-station packaged subset is smaller than the 2,045-station study archive. Stored Program09 TEST indices are distinct from the later natural and 72 h guard-evaluable cohorts. The preserved local 12-site USGS branch uses local training and native five-input/S51/three-output models; the current 22-station external study instead applies frozen China nine-slot/S87/15-output models and scores only the DO outputs, with four structurally unavailable channels. See [current-study mapping](CURRENT_STUDY.md). The original FILE_MANIFEST.csv is a build snapshot; use REPOSITORY_FILES_SHA256.csv for the current files.
