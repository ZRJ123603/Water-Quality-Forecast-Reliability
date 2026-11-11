"""Instantiate the unchanged paper classes/builders; load one original frozen seed."""
import pathlib
import numpy as np, torch
from scientific_loader import ROOT,load
from china_inputs import PAPER,read_json

def instantiate():
    cfg=read_json(PAPER/'grud_frozen_config.json')['model_config'];protocol=read_json(PAPER/'state_aware_grud_frozen_protocol.json');arch=protocol['architecture']
    grud=load('21F_train_grud_formal_3seeds.py').GRUD(input_size=cfg['input_size'],hidden_size=cfg['hidden_size'],output_size=cfg['output_size'],dropout=cfg['dropout'])
    cis=load('23C_train_cis_grud_3seeds.py').CISGRUD(input_size=9,hidden_size=protocol['training_config']['hidden_size'],output_size=15,dropout=protocol['training_config']['dropout'],per_indicator_state_dim=arch['state_indicator_encoder']['input_dim'],state_indicator_embed_dim=arch['state_indicator_encoder']['output_dim'],global_state_dim=6,state_context_dim=arch['state_context_encoder']['output_dim'])
    plain,capacity,information=load('01e3_replay_lstm_family_full_validation.py').build_models()
    tcn_source=load('01f1_train_tcn_family.py');plain_tcn,is_tcn=tcn_source.build_models()
    return {'GRU-D':grud,'CIS-GRU-D':cis,'PlainLSTM64':plain(),'IS-LSTM':information(),'PlainLSTM-H71':capacity(),'PlainTCN64':plain_tcn(tcn_source.PLAIN_CHANNELS),'IS-TCN64':is_tcn(),'PlainTCN69':plain_tcn(tcn_source.CAP_CHANNELS)}

def load_frozen(models,registry_path=None):
    registry=read_json(registry_path or ROOT/'configs/compact_reproduction/checkpoints.json');records=[]
    for name,model in models.items():
        path=ROOT/registry[name];saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved.get('seed')!=2026:raise ValueError('Unexpected original checkpoint seed '+name)
        model.load_state_dict(saved.get('model_state_dict',saved.get('state_dict')),strict=True);model.eval()
        records.append({'model':name,'seed':2026,'checkpoint':registry[name],'strict_load':True,'scope':saved.get('scope','original frozen checkpoint')})
    return records

def forward(model,name,data):
    tensor={k:torch.from_numpy(np.array(data[k],dtype=np.float32,copy=True)) for k in ['X','M','Delta','X_last0','S','LSTM_base']}
    if name=='GRU-D':return model(tensor['X'],tensor['M'],tensor['Delta'],tensor['X_last0'])
    if name=='CIS-GRU-D':return model(tensor['X'],tensor['M'],tensor['Delta'],tensor['S'],tensor['X_last0'])
    if name in ['IS-LSTM','IS-TCN64']:return model(tensor['LSTM_base'],tensor['S'])
    return model(tensor['LSTM_base'])

def predict(model,name,data):
    model.eval()
    with torch.inference_mode():p=forward(model,name,data).cpu().numpy()
    if p.shape!=(len(data['X']),15) or not np.isfinite(p).all():raise ValueError('Invalid national model output '+name)
    return p
