import argparse,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import pandas as pd
from scientific_loader import ROOT
from china_inputs import read_json,PAPER
from compact_statistics import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Original station-cluster/bootstrap/BH and W05 max-t arithmetic on compact station summaries');p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path);a=p.parse_args()
    output=(a.output_dir or ROOT/'runs'/('inference_'+str(time.time_ns()))).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):p.error('Use a fresh directory inside this repository runs/.')
    output.mkdir(parents=True);cfg=read_json(ROOT/'configs/compact_reproduction/default.json');tasks=read_json(PAPER/'state_aware_grud_frozen_protocol.json')['data_contract']['tasks'];print(json.dumps(run(pd.read_parquet(a.input),tasks,cfg['bootstrap_draws'],cfg['bootstrap_seed'],output)))
