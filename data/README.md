# Real data assets

china_processed/:losslessly stored, genuine192-station historical normalized observations, revision records and complete-field causal panels. cohort_definitions/:original TRAIN/VALIDATION/TEST sample IDs, target masks and purged mappings for those stations. schemas/:actual feature dictionaries and TRAIN-only scalers. usgs_fixture/:small real12-site local processed assets plus distinct local/historical station/window definitions.

The default experiment uses China VALIDATION, not USGS. No simulated measurement, extra padded channel, precision reduction or original archive is supplied. Missing/model-fill behavior is the original masked input construction, not invented observations. Detailed dimensions, years, counts and causal-time rules are in ../docs/DATA_DICTIONARY.md.

China data derive from a commercial historic archive. Inclusion is local author-review assembly; redistribution permission is not established by this package. LICENSE remains pending. Raw vendor snapshot archives/download caches are excluded.


The current study's 22-station USGS external evaluation uses frozen China-trained ensembles without local retraining. `usgs_fixture/local/` and the 12-site demonstration retain their separate historical local-training protocol. Only metadata/protocols and selected results of the 22-station campaign are bundled, not the full matched tensors and predictions. See [the study mapping](../docs/CURRENT_STUDY.md) and [supplementary guide](../supplementary_data/README.md).
