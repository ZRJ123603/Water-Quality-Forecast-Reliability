# Historical core reproduction build summary

Historical build snapshot: 2026-10-28 (Asia/Shanghai). Counts and execution claims below describe that original build. This journal-neutral documentation cleanup preserves its experimental evidence. See [current-study mapping](docs/CURRENT_STUDY.md) and [the current inventory](docs/REPOSITORY_FILES_SHA256.csv) for this checkout.

- Actual files: **371**; actual total: **458,103,824 bytes / 458.104 MB / 436.882 MiB** (including ignored compact runs). Git-upload candidate excluding runs: **455,907,870 bytes**, 267 files. Target≈500MB; latest author ceiling1GB. No file exceeds100MiB; maximum `data/china_processed/observations/part_002.parquet` = **38,403,790 bytes**. No LFS.
- Python files: **71**; preserved scientific sources: **56**, with original function/class ASTs verified. Necessary loaders, model factories, configuration and entry points are present. No dedicated figure-generation entry/folder.
- Real China processed Parquets: **18**; original split-index Parquets: **18**, plus the selected-station CSV and dictionaries. **192 stations**, **1,252,075 states**, **6,655,977 normalized observations**, **47,428 revisions**. Float64/time values preserved; lossless ZSTD. No vendor source archive, full memmap or complete prediction collection.
- Panel rows by year:2022 **415,569**,2023 **420,480**,2024 **416,026**;192 stations in every year. Stored TRAIN/VALIDATION/TEST sample counts: **188,094 /346,108 /304,492**. All original task masks/sample IDs are retained. The compact run does not evaluate2024 TEST.
- USGS data/definition files: **13**; genuine12-site local processed assets are separate from22-site historical-transfer definitions. Historical reference products: **39** files under results; Supplementary Data: **S01–S14, all14 workbooks**, inspected processed/aggregate/protocol sheets retained. Raw_* names were not blindly excluded. No original snapshots or raw bootstrap-draw collection was copied.

## Actual execution and tests

- Default unified command: `python scripts/core_experiments/run_core_reproduction.py` — **PASS**, real China **8 stations/256 VALIDATION samples/15 tasks**.
- Models passed: **GRU-D,CIS-GRU-D,PlainLSTM64,IS-LSTM,PlainLSTM-H71,PlainTCN64,IS-TCN64,PlainTCN69,Ridge,SeasonalMean,Persistence**. Original neural checkpoints were strictly loaded; every prediction shape256×15 was finite. Model implementations were not replaced with toy algorithms.
- Original input functions rebuilt X/M/Delta/X_last0/Y/Y_mask/S87/X22. **All eight arrays exactly matched**8 actual original full-validation tensor rows by sample ID, maximum difference0.
- **24h all-channel outage,24h DO-selective outage and24h+8h recovery PASS**, using original functions. Zero-duration input equivalence passed. Original station-stat/bootstrap/BH and original W05 max-t arithmetic ran on **12 compact contrasts/200 shared station resamples**; formal27-contrast references were not recalculated.
- **Compact neural training PASS** for all eight architectures:32 real2022 TRAIN samples,1 epoch, followed by real2023 prediction/evaluation. A saved compact GRU model was reloaded and predicted successfully. This is explicitly compact training, not formal full-budget training.
- USGS local example **PASS**:2 sites,60 validation samples,46 guarded zero/8h samples. The separate22-site full inference was not rerun.
- **1,800** actual source-key/event/first-availability checks passed. Revision keys have **0** orphan references. **36 Parquet files /8,794,174 rows** were fully decoded and validated, including ordinary file readability of stored TEST data; no TEST performance metric was computed.
- Unit acceptance: **5 tests PASS**,0 failures/errors. Nine observed dependency imports passed; a fresh environment install/historical lockfile reconstruction was not performed.
- **Independent-copy quick start PASS** outside the original project: **261 runtime/reference files, 455,702,106 verified bytes**, original-project Python file opens denied and external data root unavailable. All11 models/3 operators completed on256 samples. Model-task metrics, model comparisons and compact inference CSVs matched the original run **byte-for-byte**.
- Actual file paths/sizes/SHA256 are in docs/FILE_MANIFEST.csv. It includes every final file, including ignored runs; its self hash is marked SELF_REFERENCE. No specified personal/project absolute path or tested credential signature was found in release code/config/reference content. Scientific source/data provenance remains in configs/paper_protocol/asset_provenance.json.

## Remaining limits

The repository independently reproduces the compact China method experiment. The192-site subset is not the full national dataset. Raw-to-panel/revision-stream replay, full formal/triple-seed training, whole-national campaigns, frozen2024 TEST performance, full12-site final evaluation and22-site historical transfer remain **NOT_FULLY_VERIFIED**. Original historical source-hash preflights may reject relocated source/metadata; no expected hash or guard was falsified. The two protocol folders clearly separate immutable historical settings from compact budgets.

Technical ordinary-Git size/file conditions are met. **Code licensing and data redistribution permission remain pending author determination**, as LICENSE records. The previous MIT statement conflicted with LICENSE; the documentation was corrected without granting or changing a license.
