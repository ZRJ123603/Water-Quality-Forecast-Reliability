# Execution order

These entry points execute compact demonstrations. [Current-study mapping](CURRENT_STUDY.md) identifies which frozen outputs correspond to the current study and which earlier protocols remain for provenance. No command below is a complete national-scale or 22-station external reproduction command.

```mermaid
flowchart TD
  A[Included China normalized observations and revision history] --> B[Original07 as-of reconstruction source retained]
  B --> C[Included real as-of panel; runtime reads this output]
  C --> D[Original08 state fields and09 frozen scaling]
  E[Original TRAIN/VALIDATION indices and15 masks] --> F[Original21E canonical GRU inputs]
  D --> F
  D --> G[Original23B S87 and frozen22-channel base order]
  F --> H[8 original neural variants; load or compact train]
  G --> H
  D --> I[Original audited Ridge / SeasonalMean / Persistence]
  H --> J[Original task metrics and model comparison]
  I --> J
  H --> K[Original all-channel / selective / recovery operators]
  K --> J
  J --> L[Original station-stat/bootstrap/BH functions and W05 max-t arithmetic on compact inputs]
```

1. Read included processed China panels and original split/cohort indices. The default selects8 deterministic stations and32 complete15-task VALIDATION samples per station; no2024 predictions are computed.
2. `python scripts/temporal_reconstruction/check_decision_time_states.py` checks actual observation-key/time availability; reading an existing reconstructed panel is the default causal-state entry. Raw snapshot-to-panel replay is not claimed.
3. `python scripts/data_preparation/build_model_inputs.py` runs original08/09/21E/23B/25B input functions and writes compact input arrays under runs/. The original135-channel processing table, frozen96 order, S87 and X22 are kept distinct.
4. `python scripts/core_experiments/run_core_reproduction.py` loads the supplied one-seed original model parameters and performs all11 nominal comparisons. It also executes the three compact operator scenarios and compact inference.
5. Optional `python scripts/model_training/train_compact.py --station-count 2 --samples-per-station 4 --no-stress` trains the eight original architectures for the explicitly compact budget and predicts. Training uses32 real TRAIN examples in the tested command, one epoch, original masked MSE, AdamW and saved compact budgets. It does not overwrite/reproduce formal checkpoints.
6. `python scripts/prediction/predict_frozen_models.py` runs the same genuine China pipeline without stress operators. An explicit --checkpoint-registry JSON can load saved compact or externally provided original parameters; strict architecture loading applies.
7. Apply the original station-cluster/BH functions and W05 arithmetic to an existing compact run. The following two-command example uses fresh paths; both output directories must be absent before running. The first command creates the input used by the second:

   ```bash
   python scripts/core_experiments/run_core_reproduction.py --output-dir runs/review_core
   python scripts/statistical_inference/run_from_station_statistics.py --input runs/review_core/compact_station_task_statistics.parquet --output-dir runs/review_inference
   ```

   This is a12-contrast/200-resample compact analysis. Archived27-contrast results and the current18-contrast LSTM/TCN simultaneous sensitivity analysis are distinct; the example reproduces neither formal family.
8. `python scripts/external_validation/run_usgs_fixture.py` is independent local-USGS validation:two sites/60 samples, plus46 supported zero/8-hour cases. It does not execute the separate22-site historical-transfer campaign.

Formal sources:05→06→07→08→09 for original processing/splits;21E/21F and23B/23C for national GRU inputs/training;01b/01c/01d full validation; audited Program10 and01e1/01e2/01e3 for LSTM;01f1/01f2 for TCN;25B/29*/30* for causal operators;W04/W05/02f/23E_R for inference;04c* for12-site local and32R* for22-site historical transfer. Required operator authorities from older programs remain because actual source references depend on them. Dedicated figure rendering is omitted.

For full-scale work, provide the legitimate complete processed panels, original indices/cohorts, schemas/scalers and original three-seed weights or training inputs. The compact --data-root uses the documented repository-style panel/index layout. Historical sources use their original logical namespace through an explicitly supplied EMS_FULL_PROJECT_ROOT and may require an independent writable full workspace. No original computer path is assumed. Their full CLI execution and original byte-hash preflights were not certified after relocation; no expected hash/guard was weakened to force success.
