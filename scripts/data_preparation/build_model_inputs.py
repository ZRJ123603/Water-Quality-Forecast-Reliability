import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from scientific_loader import ROOT
from china_inputs import prepare,read_json
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Rebuild actual China GRU/S87/X22 inputs using original functions.');p.add_argument('--split',choices=['train','validation'],default='validation');p.add_argument('--output-dir',type=Path);a=p.parse_args()
    output=(a.output_dir or ROOT/'runs'/('inputs_'+str(time.time_ns()))).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):p.error('Use a fresh directory inside this repository runs/.')
    output.mkdir(parents=True);c=prepare(read_json(ROOT/'configs/compact_reproduction/default.json'),a.split,output)
    print(json.dumps({'success':True,'samples':len(c['samples']),'shapes':{k:list(v.shape) for k,v in c['data'].items()}}))
