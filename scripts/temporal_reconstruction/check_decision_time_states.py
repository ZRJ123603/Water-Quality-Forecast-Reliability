"""Check real as-of state keys against the included normalized observation times."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import duckdb
from scientific_loader import ROOT
from china_inputs import sqlpath
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--limit',type=int,default=200);p.add_argument('--output-dir',type=Path);a=p.parse_args()
    output=(a.output_dir or ROOT/'runs'/('causality_'+str(time.time_ns()))).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):p.error('Use a fresh directory inside this repository runs/.')
    con=duckdb.connect();con.execute("CREATE VIEW panel AS SELECT * FROM read_parquet('"+sqlpath(ROOT/'data/china_processed/panel/*.parquet')+"')");con.execute("CREATE VIEW obs AS SELECT * FROM read_parquet('"+sqlpath(ROOT/'data/china_processed/observations/*.parquet')+"')")
    rows=[]
    for ind in ['water_temperature','ph','dissolved_oxygen','conductivity','turbidity','permanganate_index','ammonia_nitrogen','total_phosphorus','total_nitrogen']:
        query=f'''WITH sample AS (SELECT station_id,decision_time,"{ind}__source_observation_key" observation_key FROM panel WHERE "{ind}__observed_mask"=1 AND decision_time<TIMESTAMP '2024-01-01' ORDER BY station_id,decision_time LIMIT {max(1,a.limit)}) SELECT count(*) AS checked,count(*) FILTER(WHERE o.observation_key IS NULL) AS missing_key,count(*) FILTER(WHERE o.event_time>s.decision_time OR o.first_seen_time>s.decision_time) AS future_source FROM sample s LEFT JOIN obs o ON s.observation_key=o.observation_key'''
        value=con.execute(query).df().iloc[0].to_dict();value['indicator']=ind;rows.append(value)
    con.close();success=all(v['missing_key']==0 and v['future_source']==0 for v in rows)
    output.mkdir(parents=True);(output/'decision_time_checks.json').write_text(json.dumps({'success':success,'scope':'Original observation key/event_time/first_seen_time checks; not a full revision-stream replay','checks':rows},indent=2)+'\n',encoding='utf-8');print(json.dumps({'success':success,'output_dir':str(output),'checked':sum(v['checked'] for v in rows)}))
    if not success:raise SystemExit(1)
