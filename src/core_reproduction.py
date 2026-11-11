"""Self-contained China compact experiment using preserved scientific functions."""
from __future__ import annotations
import argparse,json,pathlib,time,hashlib,random
import numpy as np,pandas as pd,torch,joblib
from scientific_loader import ROOT,load
from china_inputs import PAPER,prepare,read_json
from national_models import instantiate,load_frozen,predict,forward

NEURAL=['GRU-D','CIS-GRU-D','PlainLSTM64','IS-LSTM','PlainLSTM-H71','PlainTCN64','IS-TCN64','PlainTCN69']
TRADITIONAL=['Ridge','SeasonalMean','Persistence']
PRIMARY=['GRU-D','CIS-GRU-D','PlainLSTM64','IS-LSTM','PlainTCN64','IS-TCN64']

def classical(context):
    original=context['baseline'];frame=context['ridge_frame'];scaler=context['scalers'];spec=context['ridge_spec'];seasonal=read_json(PAPER/'traditional/seasonal_mean_config.json')
    predictions={m:[] for m in TRADITIONAL}
    for task in context['task_specs']:
        key=task['key'];target=task['target'];fallback=dict(task);fallback['mean']=seasonal[key]['persistence_fallback_train_budget_mean']
        raw_persistence=original.physical_persistence_from_row(frame[target+'__current'].to_numpy(),frame[target+'__current_missing'].to_numpy(),scaler['feature_scalers'][target+'__model_value_24h'],fallback)
        raw_seasonal=original.seasonal_predict(frame[task['target_time_col']],seasonal[key])
        ridge=joblib.load(PAPER/'traditional/ridge'/(key+'.joblib'))
        predictions['Ridge'].append(ridge.predict(frame[spec.ridge_feature_names].fillna(0).to_numpy(dtype=np.float32)))
        predictions['Persistence'].append((raw_persistence-task['mean'])/task['std'])
        predictions['SeasonalMean'].append((raw_seasonal-task['mean'])/task['std'])
    out={m:np.stack(v,axis=1) for m,v in predictions.items()}
    if any(not np.isfinite(v).all() for v in out.values()):raise ValueError('Nonfinite classical prediction.')
    return out

def perturb(context,scenario):
    p25=context['p25'];p17=load('17_run_robustness_tests_v1_2.py');p17e=load('17_run_block_outage_tests_v1_3.py')
    p17e.p17_inverse=p17.inverse_scaled_feature;p17e.p17_scale=p17.scale_raw_feature;p17e.p17_recompute_globals=p17.recompute_globals
    indices=p17.indicator_indices(context['feature_names']);registry=p25.build_station_event_registry(context['raw_state']);samples=context['samples'];groups=context['groups'];ext=context['extended'];scalers=context['scalers'];names=context['feature_names'];hours=int(scenario['outage_hours']);affected=scenario.get('affected_indicators',p17e.INDICATORS)
    args=dict(samples=samples,sample_groups=groups,event_registry=registry,input_mean=context['input_mean'],input_std=context['input_std'])
    if scenario['kind']=='outage':
        X,M,D,X0,audit=p25.fill_grud_inputs_for_duration(duration_hours=hours,**args)
        state,state_audit=p17e.causal_trailing_block_outage(ext,hours//4,names,scalers,indices)
    elif scenario['kind']=='selective':
        subset=load('29C2_validate_partial_operator_equivalence.py')
        X,M,D,X0,audit=subset.fill_grud_inputs_for_duration_subset(p25=p25,duration_hours=hours,affected_indicators=affected,**args)
        state,state_audit=subset.causal_trailing_block_outage_subset(p17e=p17e,x_ext=ext,outage_steps=hours//4,feature_names=names,scaler=scalers,ind_idx=indices,affected_indicators=affected)
    elif scenario['kind']=='recovery':
        recovery=load('30C1_validate_recovery_operator_equivalence.py');recovery_hours=int(scenario['recovery_hours'])
        X,M,D,X0,audit=recovery.fill_grud_inputs_for_recovery_subset(p25=p25,outage_hours=hours,recovery_hours=recovery_hours,affected_indicators=affected,**args)
        state,state_audit=recovery.causal_recovery_window_subset(p17e=p17e,x_ext=ext,outage_steps=hours//4,recovery_steps=recovery_hours//4,feature_names=names,scaler=scalers,ind_idx=indices,affected_indicators=affected)
    else:raise ValueError('Unknown compact scenario kind')
    data={**context['data'],'X':X,'M':M,'Delta':D,'X_last0':X0,'S':state[:,:,context['state_indices']],'LSTM_base':state[:,:,context['base_indices']]}
    if any(not np.isfinite(v).all() for v in data.values()):raise ValueError('Nonfinite perturbed input.')
    return data,{'grud':audit,'information_state':state_audit}

def compact_train(models,context,config,output):
    budget=config['train_budget'];seed=int(budget['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    loss_function=load('21F_train_grud_formal_3seeds.py').masked_mse;rows=[];data=context['data'];rng=np.random.default_rng(seed)
    for name,model in models.items():
        model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=float(budget['learning_rate']),weight_decay=float(budget['weight_decay']))
        for epoch in range(int(budget['epochs'])):
            order=rng.permutation(len(data['X']))
            for start in range(0,len(order),int(budget['batch_size'])):
                ids=order[start:start+int(budget['batch_size'])];batch={k:np.asarray(v[ids]) for k,v in data.items()};optimizer.zero_grad()
                pred=forward(model,name,batch);target=torch.from_numpy(np.asarray(batch['Y'],dtype=np.float32));mask=torch.from_numpy(np.asarray(batch['Y_mask'],dtype=np.float32));loss,n=loss_function(pred,target,mask)
                if loss is None:continue
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);optimizer.step();rows.append({'model':name,'epoch':epoch+1,'valid_targets':n,'loss':float(loss.detach())})
        model.eval();torch.save({'model':name,'scope':'compact subset training, not formal checkpoint','seed':seed,'state_dict':model.state_dict(),'budget':budget},output/(name.replace('-','_')+'_compact_trained.pt'))
    pd.DataFrame(rows).to_csv(output/'compact_training_log.csv',index=False)
    return {'status':'PASS','models':list(models),'samples':len(data['X']),'budget':budget,'loss_source':'Original Program21F pooled masked MSE','formal_training_reproduced':False}

def run(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=pathlib.Path,default=ROOT/'configs/compact_reproduction/default.json')
    parser.add_argument('--dataset',choices=['china','usgs'],default='china')
    parser.add_argument('--data-root',type=pathlib.Path,help='Optional external asset root using the documented panel/index contract')
    parser.add_argument('--output-dir',type=pathlib.Path)
    parser.add_argument('--station-count',type=int)
    parser.add_argument('--samples-per-station',type=int)
    parser.add_argument('--models',help='Comma-separated original model names; default all eight neural plus three classical')
    parser.add_argument('--checkpoint-registry',type=pathlib.Path,help='Optional explicit JSON model/path map for saved compact or externally supplied checkpoints')
    parser.add_argument('--train',action='store_true',help='One explicitly compact training budget; does not reproduce formal training')
    parser.add_argument('--no-stress',action='store_true')
    args=parser.parse_args(argv);torch.set_num_threads(1)
    if args.dataset=='usgs':
        from usgs_reproduction import run as run_usgs
        return run_usgs(args)
    config=read_json(args.config)
    if args.station_count:config['station_count']=args.station_count
    if args.samples_per_station:config['samples_per_station']=args.samples_per_station
    selected=args.models.split(',') if args.models else NEURAL+TRADITIONAL
    if args.train and args.checkpoint_registry:parser.error('Choose fresh compact training or explicit checkpoint loading.')
    if set(selected)-set(NEURAL+TRADITIONAL):parser.error('Unknown original model name.')
    if config['station_count']<1 or config['samples_per_station']<1:parser.error('Compact scope must be positive.')
    output=(args.output_dir or ROOT/'runs'/('china_'+str(time.time_ns()))).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):parser.error('Choose a fresh directory inside this repository runs/.')
    if args.data_root and output.is_relative_to(args.data_root.resolve()):parser.error('Do not write into external inputs.')
    output.mkdir(parents=True);report={'dataset':'china','protocol':'compact reproduction, not formal national results','selected_models':selected,'test_2024_evaluated':False,'paper_protocol_modified':False,'stages':{}}
    def save():
        (output/'run_summary.json').write_text(json.dumps(report,indent=2,default=str)+'\n',encoding='utf-8')
    print('Reading real China panel and original 2023 VALIDATION sample mapping',flush=True)
    context=prepare(config,'validation',output,data_root=args.data_root);data=context['data'];report.update(samples=len(data['X']),stations=context['samples'].station_id.nunique(),tasks=len(context['tasks']),input_shapes={k:list(v.shape) for k,v in data.items()})
    report['stages']['input_reconstruction']='PASS: original Program08/09/21E/23B/25B functions on the included processed panel'
    models=instantiate();models={k:v for k,v in models.items() if k in selected}
    if args.train and models:
        # Seed before initialization for an actual reproducible compact fit.
        torch.manual_seed(config['train_budget']['seed']);models={k:v for k,v in instantiate().items() if k in selected}
        train_context=prepare(config,'train',output,data_root=args.data_root,sample_limit=config['train_budget']['samples_per_station'])
        report['stages']['compact_training']=compact_train(models,train_context,config,output)
    elif models:report['stages']['frozen_checkpoints']=load_frozen(models,args.checkpoint_registry)
    metric_source=load('23C_train_cis_grud_3seeds.py');metric_source.TASKS=context['tasks'];metrics=[];station_rows=[];audits={};predictions={}
    def record(name,pred,condition,scenario):
        if pred.shape!=(len(data['X']),15) or not np.isfinite(pred).all():raise ValueError('Nonfinite/dimension-mismatched output '+name)
        table=metric_source.taskwise_metrics(data['Y'],data['Y_mask'],pred);table['model']=name;table['scenario']=scenario;metrics.append(table)
        stats=context['p25'].station_stats_rows(stations=context['samples'].station_id.to_numpy(),y=data['Y'],mask=data['Y_mask'],pred=pred,model=name,duration_hours=condition)
        for row in stats:row['condition']=condition;row['scenario']=scenario
        station_rows.extend(stats)
    for name,model in models.items():
        p=predict(model,name,data);predictions[name]=p;record(name,p,0,'nominal');print('Nominal',name,p.shape,flush=True)
    if any(n in selected for n in TRADITIONAL):
        for name,p in classical(context).items():
            if name in selected:predictions[name]=p;record(name,p,0,'nominal');print('Nominal',name,p.shape,flush=True)
    if not args.no_stress and models:
        zero,audit=perturb(context,{'kind':'outage','outage_hours':0})
        for k in ['X','M','Delta','X_last0','S','LSTM_base']:np.testing.assert_allclose(zero[k],data[k],rtol=2e-6,atol=2e-6)
        report['stages']['zero_duration_input_equivalence']='PASS'
        for condition,scenario in enumerate(config['scenarios'],start=1):
            stressed,audit=perturb(context,scenario);audits[scenario['name']]=audit
            for name,model in models.items():
                if name not in PRIMARY:continue
                record(name,predict(model,name,stressed),condition,scenario['name'])
            print('Scenario',scenario['name'],'PASS',flush=True)
        report['stages']['perturbation_selective_recovery']='PASS: original all-channel, partial-channel and recovery operator functions'
    else:report['stages']['perturbation_selective_recovery']='NOT_RUN: explicitly disabled or no neural model selected'
    pd.concat(metrics,ignore_index=True).to_csv(output/'model_task_metrics.csv',index=False)
    station_stats=pd.DataFrame(station_rows);station_stats.to_parquet(output/'compact_station_task_statistics.parquet',index=False,compression='zstd')
    macro=pd.concat(metrics,ignore_index=True).groupby(['scenario','model'],as_index=False).agg(macro_nrmse_train_std=('scaled_rmse','mean'),tasks=('task','nunique'),minimum_task_n=('n','min'));macro.to_csv(output/'model_comparison.csv',index=False)
    np.savez_compressed(output/'nominal_predictions.npz',**predictions)
    (output/'operator_audits.json').write_text(json.dumps(audits,indent=2,default=str)+'\n',encoding='utf-8')
    from compact_statistics import run as infer
    report['stages']['compact_station_inference']=infer(station_stats,context['tasks'],int(config['bootstrap_draws']),int(config['bootstrap_seed']),output)
    report['models_passed']=[{'name':n,'shape':list(p.shape),'finite':True} for n,p in predictions.items()];report['success']=True;report['output_files']=[p.name for p in output.iterdir() if p.is_file()];save()
    print(json.dumps({'success':True,'output_dir':str(output),'dataset':'china','samples':report['samples'],'stations':report['stations'],'models':len(predictions),'scenarios':len(config['scenarios']) if not args.no_stress else 0}),flush=True)
    return output
