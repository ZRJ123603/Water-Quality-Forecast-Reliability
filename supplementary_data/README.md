# Supplementary data and current-study mapping

The fourteen original `Supplementary_Data_S01.xlsx` through `Supplementary_Data_S14.xlsx` workbooks are preserved, including their original `Guide`, display and `Raw_*` sheets. Their numbering belongs to an earlier supplementary organization, not the current manuscript's Tables S1–S10. Historical labels such as "current local USGS" inside the original workbooks describe that earlier build.

Verified links to the current study include:

| Current-study material | Preserved location | Scope |
|---|---|---|
| Full-2023 GRU task estimates (main Table 2) | `Supplementary_Data_S07.xlsx`, `Raw_I` | All 15 task point estimates; original precision retained |
| Full-2023 GRU macro estimates and paired confidence intervals | `Supplementary_Data_S07.xlsx`, `Raw_E`; bootstrap description in `Guide` | 3,251,500 origins, 1,946 stations; 5,000 paired station draws, seed 20261025 |
| LSTM/TCN width controls and model descriptions | `Supplementary_Data_S07.xlsx` and `Supplementary_Data_S08.xlsx` | Use original model/cohort fields; no GRU capacity-control claim is implied |
| Current 22-station external Table S10 | `../results/external_validation/historical/cis/program32R3C_usgs_cis_grud_metrics.xlsx`, `cis_vs_grud` and `cluster_bootstrap` | Six pooled NRMSE values and four station-paired summaries match at the table's displayed precision |

Read `Guide` in each workbook before using other rows; some concern earlier national cohorts, locally trained USGS models, or superseded analyses. Original 2024 task-level inference must not be relabelled as 2023 full-validation task inference. The current full-2023 task contrasts are descriptive, with macro inference reported separately.

The checkout does not include the current Word Supplementary Information, a complete source directory named `Table_Source_Data/Frozen_Sheets`, the raw bootstrap-draw collection, the complete national inputs, or the full 22-station matched tensors and predictions. These remain packaging/reproduction gaps; the corresponding stored summaries are not evidence that the complete campaigns can already be rerun. See [current-study mapping](../docs/CURRENT_STUDY.md).
