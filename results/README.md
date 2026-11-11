# Historical paper references

paper_reference/, core_experiment_summaries/ and external_validation/ contain actual existing historical outputs, copied or exported sheet-by-sheet from stored outputs. They include nominal comparisons, confidence intervals,27 joint/max-t contrasts, BH-FDR, natural-state, outage/selective/recovery and separate USGS local/historical summaries. The larger baseline/CI workbooks contribute only real aggregate sheets; no raw bootstrap draw array or large per-sample collection is included.

New compact predictions, training checkpoints, metrics and inference are written only to ../runs/ and are ignored by Git. They never overwrite these historical references and must not be presented as exact full-paper reproduction.


## Relation to the current study

The six pooled NRMSE values in `external_validation/historical/cis/program32R3C_usgs_cis_grud_metrics.xlsx`, sheet `cis_vs_grud`, and its four station-paired summaries in `cluster_bootstrap` match the current Table S10 at its displayed precision. The `historical` directory name describes provenance; this 22-station frozen-China campaign is relevant to the current external evaluation. Its paired persistence-only subset has 265,302 origins; the current GRU comparison uses all 265,304 origins. Do not replace either cohort with the other.

`paper_reference/program23E_R_cis_vs_grud_station_bootstrap.xlsx` describes the older 2024 natural-cohort comparison, not the full-2023 nominal result. Current full-2023 GRU task values and macro confidence intervals are retained in `../supplementary_data/Supplementary_Data_S07.xlsx` (`Raw_I`, `Raw_E`, with bootstrap scope in `Guide`). The archived W05 27-contrast family is not the current 18-contrast LSTM/TCN simultaneous sensitivity family. The `external_validation/local` results remain the distinct historical local-training branch. All numerical files remain unchanged.
