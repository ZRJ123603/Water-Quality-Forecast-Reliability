"""Rebuild national model inputs with the original Program08/09/21E/23B/25B functions."""
from __future__ import annotations
import json, pathlib
import duckdb, numpy as np, pandas as pd
from scientific_loader import ROOT, load

PAPER=ROOT/'configs/paper_protocol'
def read_json(p):return json.loads(pathlib.Path(p).read_text('utf-8'))
def sqlpath(p):return str(p).replace('\\','/').replace("'","''")

def prepare(config,split,output,*,data_root=None,sample_limit=None):
    if split not in ['train','validation']:raise ValueError('Compact execution is restricted to 2022 TRAIN / 2023 VALIDATION; 2024 TEST is bundled but not evaluated.')
    root=pathlib.Path(data_root).resolve() if data_root else ROOT
    stations=pd.read_csv(root/'data/cohort_definitions/selected_stations.csv').station_id.astype(str).tolist()[:int(config['station_count'])]
    con=duckdb.connect();con.execute('SET threads=2');con.execute("SET memory_limit='2GB'")
    con.register('scope_stations',pd.DataFrame({'station_id':stations}))
    panel=sqlpath(root/'data/china_processed/panel/*.parquet')
    con.execute(f"CREATE VIEW panel AS SELECT p.* FROM read_parquet('{panel}') p JOIN scope_stations s USING(station_id) WHERE decision_time < TIMESTAMP '2024-01-01'")
    index=sqlpath(root/f'data/cohort_definitions/{split}/*.parquet')
    take=int(sample_limit or config['samples_per_station'])
    query=f"SELECT * EXCLUDE(rank_in_station) FROM (SELECT i.*,row_number() OVER(PARTITION BY i.station_id ORDER BY decision_time,sample_id) rank_in_station FROM read_parquet('{index}') i JOIN scope_stations s USING(station_id) WHERE label_available_count=15 AND input_end >= TIMESTAMP '2022-01-06') WHERE rank_in_station<={take} ORDER BY station_id,decision_time,sample_id"
    samples=con.execute(query).df().reset_index(drop=True)
    if samples.empty:raise ValueError('No real fully labeled samples satisfy the compact selection.')
    if samples.station_id.nunique()!=len(stations):raise ValueError('Selected station lacks compact split support.')
    expected_year=2022 if split=='train' else 2023
    if set(samples.decision_time.dt.year)!={expected_year}:raise ValueError('Stored split/year mismatch.')
    m08=load('08_build_model_dataset.py');m08.MODEL_TASK_CONFIG_PATH=PAPER/'model_task_config.xlsx';m08.FEATURE_DICTIONARY_PATH=ROOT/'data/schemas/feature_dictionary.xlsx'
    task_config=m08.read_config()
    raw_query=m08.state_select_sql(task_config,{'start':pd.Timestamp('2022-01-01'),'end':pd.Timestamp('2023-12-31 20:00:00')})
    con.execute('CREATE TEMP TABLE raw_state AS '+raw_query)
    raw=con.execute('SELECT * FROM raw_state ORDER BY station_id,decision_time').df()
    scalers=read_json(ROOT/'data/schemas/scaler_parameters_v1.json')
    if scalers['fit_split'].lower()!='train' or scalers['validation_refit_performed'] or scalers['test_refit_performed']:raise ValueError('Frozen TRAIN-only scaler contract violated.')
    m09=load('09_split_and_scale_data.py');m09.FEATURE_DICTIONARY_PATH=ROOT/'data/schemas/feature_dictionary.xlsx'
    features=m09.load_feature_dictionary()
    declared_features=features.loc[features.main_model_include_bool,'feature_name'].astype(str).tolist()
    # Program09 materializes 135 channels. The frozen Program11/17 operator
    # consumes the recorded 96-channel subset; retain that exact saved order.
    feature_names=read_json(PAPER/'frozen_model_config.json')['feature_names']
    if not set(feature_names)<=set(declared_features):raise ValueError('Frozen state features missing from the original dictionary.')
    scaled_query=m09.build_scaled_state_select(features,scalers['feature_scalers'],{'missing_fill_value':scalers['scaled_missing_fill_value']})
    con.execute('CREATE TEMP TABLE scaled_state AS SELECT '+scaled_query+' FROM raw_state st')
    scaled=con.execute('SELECT * FROM scaled_state ORDER BY station_id,decision_time').df()
    if len(feature_names)!=96:raise ValueError('The official main feature contract must contain 96 channels.')
    protocol=read_json(PAPER/'state_aware_grud_frozen_protocol.json');tasks=protocol['data_contract']['tasks']
    build=load('21E_build_grud_formal_tensors.py');gcfg=read_json(PAPER/'grud_frozen_config.json');gs=read_json(PAPER/'grud_formal_input_scaler.json')['features']
    build.HISTORY_STEPS=gcfg['history_steps'];build.SPAN_HOURS=gcfg['history_elapsed_span_hours'];build.TASKS=tasks
    build.offsets=np.arange(build.HISTORY_STEPS,dtype=np.int64)*np.timedelta64(gcfg['history_interval_hours'],'h')
    # Match Program21E's original float32 scaler operands exactly. The stored
    # processed data and scaler JSON retain their original precision.
    build.input_mean=np.array([gs[i]['mean'] for i in build.INDICATORS],dtype=np.float32);build.input_std=np.array([gs[i]['std'] for i in build.INDICATORS],dtype=np.float32)
    directory=pathlib.Path(output)/('inputs_'+split);directory.mkdir(parents=True,exist_ok=False)
    _,data=build.allocate_split(directory,len(samples));build.fill_targets(samples,data,split)
    groups={str(site):np.asarray(rows,dtype=np.int64) for site,rows in samples.groupby('station_id',sort=False).indices.items()}
    for site,g in raw.groupby('station_id',sort=False):
        rows=groups.get(str(site))
        if rows is not None:
            states=build.build_station_feature_state(g)
            build.fill_station_samples(str(site),samples,rows,data,*states,split)
    p25=load('25B_run_frozen_contiguous_outage_evaluation.py');p25.TASKS=tasks
    extended=p25.fill_extended_96_state(samples,groups,scaled,feature_names,float(scalers['scaled_missing_fill_value']))
    _,_,_,state_features=load('23B_build_state_aware_grud_state_tensors.py').build_feature_lists(protocol)
    state_indices=[feature_names.index(n) for n in state_features]
    baseline=load('10_train_baseline_models_v1_1_2_A_RE_auditfix.py');baseline_info=read_json(PAPER/'program10_run_info.json')
    base_features=baseline_info['sequence_features'];base_indices=[feature_names.index(n) for n in base_features]
    data['S']=extended[:,-12:,state_indices].copy();data['LSTM_base']=extended[:,-12:,base_indices].copy()
    for name,arr in data.items():
        if not np.isfinite(arr).all():raise ValueError('Nonfinite reconstructed model array '+name)
    if data['S'].shape!=(len(samples),12,87) or data['LSTM_base'].shape!=(len(samples),12,22):raise ValueError('National input schema mismatch.')
    # Exact stored sample mapping is kept, including all 15 original task masks.
    samples.to_parquet(directory/'sample_metadata.parquet',index=False,compression='zstd')
    con.register('eval_samples',samples)
    con.execute('CREATE VIEW train_states AS SELECT * FROM scaled_state')
    spec=baseline.discover_feature_spec(con);task_specs=baseline.target_task_specs(scalers)
    ridge_frame=baseline.tabular_dataset_for_table(con,'eval_samples','eval_samples','train_states',spec,task_specs)
    ridge_frame=ridge_frame.merge(samples[['sample_id']+[f'target_time_{h}h' for h in [4,12,24]]],on='sample_id',validate='one_to_one').reset_index(drop=True)
    # Source SQL orders by sample_id, so restore exactly the tensor row order.
    ridge_frame=samples[['sample_id']].merge(ridge_frame,on='sample_id',validate='one_to_one')
    con.close()
    return {'data':data,'samples':samples,'raw_state':raw,'scaled_state':scaled,'extended':extended,'groups':groups,'feature_names':feature_names,'state_indices':state_indices,'base_indices':base_indices,'scalers':scalers,'input_mean':build.input_mean,'input_std':build.input_std,'baseline':baseline,'ridge_frame':ridge_frame,'ridge_spec':spec,'tasks':tasks,'task_specs':task_specs,'split':split,'directory':directory,'p25':p25}
