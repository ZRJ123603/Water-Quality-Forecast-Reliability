"""Independent local-USGS validation fixture; never mixes the historical 22-site branch."""
import json,pathlib,time
import numpy as np,pandas as pd,torch
from scientific_loader import ROOT,load
from china_inputs import PAPER,read_json

def run(args):
    root=args.data_root.resolve() if args.data_root else ROOT
    states=pd.read_parquet(root/'data/usgs_fixture/local/stage4c_usgs_decision_states_v1.parquet')
    origins=pd.read_parquet(root/'data/usgs_fixture/local/stage4c_usgs_supervised_origins_v1.parquet')
    sites=sorted(states.monitoring_location_id.astype(str).unique())[:int(args.station_count or 2)]
    states=states.loc[states.monitoring_location_id.isin(sites)&states.window.eq('2022Q4')].copy()
    origins=origins.loc[origins.monitoring_location_id.isin(sites)&origins.window.eq('2022Q4')].copy()
    output=(args.output_dir or ROOT/'runs'/('usgs_'+str(time.time_ns()))).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):raise ValueError('Choose a fresh directory inside this repository runs/.')
    output.mkdir(parents=True)
    builder=load('04c2b_build_usgs_matched_model_tensors_v1_0_1.py');scalers=read_json(PAPER/'stage4c_usgs_tensor_scalers_v1.json')
    segments={(str(site),str(window)):builder.build_segment(g,site=str(site),window=str(window),split='VALIDATION') for (site,window),g in states.groupby(['monitoring_location_id','window'])}
    origins['target_valid_bool']=origins.target_valid.map(builder.bool_value)
    data,meta=builder.build_split_tensors('VALIDATION',formal_sites=sites,segments=segments,origin_lookup=builder.build_origin_lookup(origins),grud_scaler=scalers['grud_input_scaler'],lstm_scaler=scalers['lstm_model_value_24h_scaler'],state_scalers=scalers['information_state_scalers'],label_scalers=scalers['do_label_scalers_by_horizon'])
    pair=load('04c3_train_usgs_primary_pair.py');nominal=load('04c4_run_usgs_final_nominal_one_shot.py');outage=load('04c5_run_usgs_frozen_contiguous_outage.py')
    models={};metrics=[];shape={}
    for name,prefix in [('GRU-D','grud'),('CIS-GRU-D','cis_grud')]:
        checkpoint=torch.load(ROOT/'configs/compact_reproduction/usgs_checkpoints'/(prefix+'_seed_2026.pt'),map_location='cpu',weights_only=True)
        model=pair.build_model(name);model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval();models[name]=model
        pred=outage.predict_ensemble(nominal,[model],name,data);shape[name]=list(pred.shape)
        frame=nominal.horizon_metrics(y_raw=data['Y_raw'],y_mask=data['Y_mask'],pred_raw=nominal.inverse_predictions(pred,scalers['do_label_scalers_by_horizon']),label_scalers=scalers['do_label_scalers_by_horizon'],model=name,seed=2026,ensemble=False);frame['scenario']='nominal';metrics.append(frame)
    positions=np.array([segments[str(row.monitoring_location_id),str(row.window)]['times'].get_indexer([row.origin_time])[0] for row in meta.itertuples()]);keep=np.flatnonzero(positions>=outage.GUARD_MIN_ORIGIN_INDEX)
    for duration in [0,8]:
        pieces=[]
        for row in meta.iloc[keep].itertuples():
            segment=segments[str(row.monitoring_location_id),str(row.window)];idx=int(segment['times'].get_indexer([row.origin_time])[0]);pieces.append(outage.stressed_sample(builder,segment,idx,duration,scalers['grud_input_scaler'],scalers['information_state_scalers']))
        perturbed={name:np.stack([p[name] for p in pieces]) for name in ['X','M','Delta','X_last0','S']}
        if duration==0:
            for name,value in perturbed.items():np.testing.assert_allclose(value,data[name][keep],atol=2e-6,rtol=2e-6)
        for name,model in models.items():
            pred=outage.predict_ensemble(nominal,[model],name,perturbed)
            frame=nominal.horizon_metrics(y_raw=data['Y_raw'][keep],y_mask=data['Y_mask'][keep],pred_raw=nominal.inverse_predictions(pred,scalers['do_label_scalers_by_horizon']),label_scalers=scalers['do_label_scalers_by_horizon'],model=name,seed=2026,ensemble=False);frame['scenario']='guard_outage_'+str(duration)+'h';metrics.append(frame)
    pd.concat(metrics).to_csv(output/'usgs_metrics.csv',index=False);meta.to_parquet(output/'usgs_samples.parquet',index=False,compression='zstd')
    report={'success':True,'dataset':'USGS local-replication validation subset','sites':sites,'samples':len(meta),'guard_samples':len(keep),'models':shape,'original_state_tensor_builder_used':True,'outage_hours':[0,8],'historical_22_site_branch_executed':False,'formal_final_evaluation_recomputed':False}
    (output/'run_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps({'success':True,'dataset':'usgs','output_dir':str(output),'samples':len(meta)}),flush=True);return output
