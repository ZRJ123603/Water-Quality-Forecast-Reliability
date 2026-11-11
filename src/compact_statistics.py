"""Apply original paired station-bootstrap/BH and W05 max-t arithmetic to compact outputs."""
import ast
import numpy as np,pandas as pd
from scientific_loader import ROOT,load

PAIRS={'GRU':('GRU-D','CIS-GRU-D'),'LSTM':('PlainLSTM64','IS-LSTM'),'TCN':('PlainTCN64','IS-TCN64')}
def run(station_stats,tasks,draws,seed,output):
    original=load('02f_run_stage2_primary_inference.py')
    complete={name:pair for name,pair in PAIRS.items() if set(pair)<=set(station_stats.model)}
    if not complete:return {'status':'NOT_RUN','reason':'No complete base/information-state pair selected.'}
    models=[m for pair in complete.values() for m in pair]
    frame=station_stats[station_stats.model.isin(models)].copy()
    conditions=sorted(frame.condition.unique());stations=sorted(frame.station_id.unique())
    if len(stations)<2:return {'status':'NOT_RUN','reason':'At least two real station clusters are needed.'}
    keys,sse,n=original.build_condition_arrays(frame,'condition',conditions,models,stations,tasks)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(stations),np.full(len(stations),1/len(stations)),size=draws).astype(np.float64)
    point,boot=original.point_and_boot_macro(weights,keys,sse,n,len(tasks))
    rows=[];deltas=[];points=[]
    for cond in conditions:
        for family,(base,info) in complete.items():
            delta=boot[(info,cond)]-boot[(base,cond)];estimate=point[(info,cond)]-point[(base,cond)]
            rows.append({'family':family,'condition':int(cond),'base_model':base,'information_state_model':info,**original.contrast_summary(delta,estimate)})
            deltas.append(delta);points.append(estimate)
    results=pd.DataFrame(rows);results['bh_fdr_q']=original.bh_adjust(results.p_boot_two_sided.to_numpy())
    # Execute the actual W05 assignments, not a newly transcribed max-t formula.
    path=ROOT/'src/scientific/W05_joint_27_contrasts_bootstrap_v1.py';tree=ast.parse(path.read_text('utf-8'));main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main')
    allowed={'bootstrap_se','percentile_low','percentile_high','centered_t','max_abs_t','max_t_critical','simultaneous_low','simultaneous_high'}
    nodes=[]
    for node in main.body:
        if isinstance(node,ast.Assign):
            names={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
            if names&allowed:nodes.append(node)
    ns={'np':np,'boot_delta':np.stack(deltas,axis=1),'point_delta':np.asarray(points)}
    sd=ns['boot_delta'].std(axis=0,ddof=1)
    if np.any(sd<=0) or not np.isfinite(sd).all():
        max_t_status='NOT_ESTIMABLE: original positive-standard-error requirement not met.'
    else:
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
        results['max_t_critical_95']=ns['max_t_critical'];results['simultaneous_ci95_low']=ns['simultaneous_low'];results['simultaneous_ci95_high']=ns['simultaneous_high'];max_t_status='PASS'
    results['scope']='compact reproduction; not official 27-contrast inference'
    results.to_csv(output/'compact_station_bootstrap_joint_fdr.csv',index=False)
    return {'status':'PASS','stations':len(stations),'draws':draws,'seed':seed,'contrasts':len(results),'max_t':max_t_status,'original_functions':['build_condition_arrays','point_and_boot_macro','contrast_summary','bh_adjust'],'max_t_source':'Unmodified W05 assignment ASTs; inputs are compact contrasts, not the frozen official 27.'}
