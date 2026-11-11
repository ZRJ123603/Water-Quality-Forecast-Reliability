# Current-study protocol and asset mapping

This mapping was checked against the frozen manuscript (version 6) and Supplementary Information (version 5) on 2026-11-11. The associated study is *Evaluating water-quality forecast reliability under asynchronous monitoring and interrupted updates*. This repository remains journal-neutral. Existing experiment files are preserved, including earlier branches; a matching summary is distinguished from a complete rerunnable campaign.

## National study and packaged subset

| Item | Current frozen study | Assets and limits in this checkout |
|---|---|---|
| Archive | 2,045 Chinese monitoring stations, 2022–2024 | Real 192-station processed subset, retained source implementations and archived protocol descriptions |
| Training | 2022 TRAIN; fitting budget 600,000 origins from 1,911 stations | Original training protocol and seed-2026 checkpoints present; packaged TRAIN indices contain 188,094 origins from 192 stations |
| Validation | 2023 VALIDATION; development 120,000 origins / 1,913 stations; full nominal 3,251,500 / 1,946 | Packaged validation indices contain 346,108 origins / 192 stations; default compact selection is 8 stations × 32 samples |
| Retrospective TEST | 2024 natural: 2,730,449 origins / 1,724 stations; common 72 h guard: 2,723,227 / 1,723 | Some stored protocols and aggregate results are present. Original Program09 TEST subset is a different index; compact entry does not evaluate it |
| Forecast inputs | 4 h grid; final 12 steps spanning 44 h; 9 channels; 5 targets × 4/12/24 h = 15 tasks | Original national input functions, scalers and task order retained; 19-state extended histories support the interruption operator |
| Models | GRU-D / CIS-GRU-D; PlainLSTM64 / IS-LSTM; PlainTCN64 / IS-TCN64 | All six architectures and their seed-2026 weights present; PlainLSTM-H71 and PlainTCN69 are separate LSTM/TCN capacity controls |
| Ensembles | Original seeds 2026/2027/2028 | Only seed-2026 national checkpoints are bundled for compact use; registry entries or hash strings for other seeds are not the missing weights themselves |

Nine channels are water temperature, pH, dissolved oxygen, conductivity, turbidity, permanganate index, ammonia nitrogen, total phosphorus and total nitrogen. The five targets are dissolved oxygen, ammonia nitrogen, total phosphorus, permanganate index and total nitrogen. Training transforms remain fixed; validation/TEST refitting is not introduced.

## Experiments and inference

- Full-2023 GRU nominal task estimates are descriptive; macro paired station inference uses 5,000 draws and seed 20261025. `supplementary_data/Supplementary_Data_S07.xlsx`, `Raw_I` and `Raw_E`, contains the task values and macro intervals, with cohort/seed information in `Guide`.
- Controlled all-channel interruptions use durations 0, 4, 8, 12, 16, 24, 32, 48 and 72 h on the common 2024 guard cohort. Current family/duration intervals are pointwise. The supplementary simultaneous sensitivity family has 18 LSTM/TCN contrasts across nine durations. The retained W05 27-contrast output is an earlier broader family, not a replacement for these current claims.
- Selective interruptions cover nine single channels and three prespecified channel groups. The current GRU comparison applies BH-FDR jointly over 12 scenarios separately at 24 h and 72 h; other durations use unadjusted intervals and p values.
- Recovery follows 24 h interruption, at tested recovery times 0, 4, 8, 12, 24 and 48 h. Current recovery-gain inference uses a separate 12-scenario family per model at 4 h and 24 h. Residual degradation and first-return brackets are secondary summaries. Return brackets and outage degradation boundaries have different definitions; no interpolation is introduced.
- The existing compact workflow uses three scenarios, 200 station resamples and 12 compact contrasts. It demonstrates the original functions and does not reproduce any of the complete formal families above. Original sources and statistical results are unchanged.

## Independent 22-station external evaluation

The current external study uses frozen China-trained GRU-D/CIS-GRU-D ensembles, the original training transforms and no USGS training, refitting or tuning. Five USGS parameter codes map into nine national slots: 00010, 00400, 00300, 00095 and 63680. Four channels are structurally unavailable. DO is scored at 4/12/24 h on 265,304 matched station-origin pairs per horizon at 22 stations; acquisition spans 2020–2025. Station comparisons use equal station weights and 5,000 paired station resamples.

The existing `data/usgs_fixture/metadata/historical_transfer_22_sites.csv`, `historical_metadata/program32B_usgs_external_validation_protocol.json`, repaired `program32R3A_usgs_cis_adapter_protocol.json`, manifests and `src/scientific/32R*` sources identify this lineage. The six pooled values in `results/external_validation/historical/cis/program32R3C_usgs_cis_grud_metrics.xlsx`, `cis_vs_grud`, and its four GRU-pair `cluster_bootstrap` rows match the current Table S10 at displayed precision, including intervals and p values. This is a correspondence check on stored outputs, not a new external experiment.

The separate `local_12_sites.csv`, local data, local checkpoints and `04c*` programs describe historical local training with native five-input/S51/three-output models. `scripts/external_validation/run_usgs_fixture.py` executes a small validation example of that branch, not the frozen-China 22-station campaign. Older Common-CIS bridge protocols also remain historical and must not replace the repaired nine-slot/S87 adapter.

## Missing assets and unverified reproduction

1. Complete lawful national panel, original full development/validation/natural/guard cohort indices and full formal training inputs. The included 192-station subset is insufficient for exact national-scale reruns.
2. Seed-2027/2028 weights for all required national model ensembles, or the inputs/environment needed to reproduce their original full training. Existing seed-2026 compact weights are not a three-seed ensemble.
3. Complete 22-station matched tensors, reconstructed states and predictions. Existing manifest paths to the missing files remain provenance; the local 12-site example cannot substitute for them.
4. A complete packaged source directory matching `Table_Source_Data/Frozen_Sheets`, raw bootstrap draws, the current Word SI and a verified one-to-one map for all current Tables S1–S10. Relevant nominal and external summaries already exist in other archived workbooks and are not classified as missing.
5. Validated orchestration for the complete current-study campaigns and historical hash preflights in a relocated workspace. Frozen protocol source paths and hashes were not weakened to make incomplete assets appear available.
6. A reconstructed historical training lockfile, a freshly installed tested environment, a confirmed code license and confirmed China-data redistribution terms. `requirements.txt` and observed versions alone do not establish those conditions.

Only existing automated acceptance tests and explicitly recorded compact checks may be reported as executed during this cleanup. Full training, the 2024 formal campaign, the 22-station campaign and formal bootstrap families are not rerun or altered.
