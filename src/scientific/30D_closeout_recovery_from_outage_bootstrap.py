# -*- coding: utf-8 -*-
"""
Program30D — recovery-from-outage statistical closeout.
No model inference/training/refit/tuning.

Frozen design:
- 12 scenarios: S01-S09, G01-G03
- recovery r=[0,4,8,12,24,48] h after fixed 24 h outage
- primary recovery gain = macro_NRMSE(r)-macro_NRMSE(r=0)
- primary endpoints r=4 h and r=24 h
- four BH-FDR families: CIS@4, GRUD@4, CIS@24, GRUD@24
- paired station-cluster bootstrap, 5000 draws, seed=2026
- percentile 95% CI
- 5/10/20% return-within-baseline boundaries, tested grid only
"""

from __future__ import annotations

# Package-local routing; scientific definitions below are unchanged.
import sys as _ems_sys
from pathlib import Path as _ems_Path
_ems_package = _ems_Path(__file__).resolve().parents[2]
_ems_sys.path.insert(0, str(_ems_package / "src"))
from ems_paths import work_root as _ems_work_root, code_root as _ems_code_root
import argparse, copy, hashlib, json, shutil, time
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

PROGRAM = "30D_closeout_recovery_from_outage_bootstrap.py"
VERSION = "program30D_v1.0_2026-08-16"

ROOT = _ems_work_root() / '.'
DATA = _ems_work_root() / 'data'

P30_PROTOCOL = _ems_work_root() / 'data/interim/audit/program30B/program30B_frozen_recovery_protocol.json'
P30C1_GATE = _ems_work_root() / 'data/interim/audit/program30C1/program30C1_recovery_operator_equivalence_gate.json'
P30C2_ROOT = _ems_work_root() / 'data/outputs/program30/recovery_from_outage'
P25B_STATS = _ems_work_root() / 'data/outputs/program25/contiguous_outage/program25B_station_sufficient_statistics.parquet'

OUT_ROOT = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout'
BOOTSTRAP_XLSX = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_recovery_statistical_closeout.xlsx'
VALIDATION_XLSX = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_validation.xlsx'
RUN_INFO_JSON = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_run_info.json'
MACRO_DRAWS_PARQUET = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_macro_bootstrap_draws.parquet'
PRIMARY_DRAWS_PARQUET = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_primary_recovery_gain_draws.parquet'
BOUNDARY_DRAWS_PARQUET = _ems_work_root() / 'data/outputs/program30/recovery_from_outage/statistical_closeout/program30D_return_boundary_draws.parquet'

EXPECTED_P30_HASH = "ed36886b776eb883b3f394dd11ab07c07516d0ea47e388cde44ddd6b99050265"
EXPECTED_P29_HASH = "67088cf8a1f8a9c86309f39c26fd4cbb45fef1d60a8233a5c18a6d09786e1897"

EXPECTED_ROWS = 2_723_227
EXPECTED_STATIONS = 1_723
SCENARIOS = ["S01","S02","S03","S04","S05","S06","S07","S08","S09","G01","G02","G03"]
RECOVERY = [0,4,8,12,24,48]
PRIMARY = [4,24]
MODELS = ["CIS-GRU-D","GRU-D"]
TARGETS = ["dissolved_oxygen","ammonia_nitrogen","total_phosphorus","permanganate_index","total_nitrogen"]
HORIZONS = [4,12,24]
TASKS = [f"{t}__{h}h" for t in TARGETS for h in HORIZONS]
THRESHOLDS = [0.05,0.10,0.20]
B = 5000
SEED = 2026
CHUNK = 250
EXPECTED_ROWS_SCENARIO = EXPECTED_STATIONS * len(RECOVERY) * len(MODELS) * len(TASKS)
EXPECTED_ROWS_BASE = EXPECTED_STATIONS * len(MODELS) * len(TASKS)

FAMILY_CONTRACT = {
    ("F01_CIS_4H","CIS-GRU-D",4),
    ("F02_GRUD_4H","GRU-D",4),
    ("F03_CIS_24H","CIS-GRU-D",24),
    ("F04_GRUD_24H","GRU-D",24),
}

def args():
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()

def now():
    return datetime.now().isoformat(timespec="seconds")

def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))

def write_json(p: Path, x: Any):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def protocol_hash(x):
    y = copy.deepcopy(x)
    recorded = y.pop("protocol_sha256", None)
    canonical = json.dumps(y, ensure_ascii=False, sort_keys=True, separators=(",",":")).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    if recorded != actual:
        raise RuntimeError(f"Program30B protocol hash mismatch: recorded={recorded}, actual={actual}")
    return actual

def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    a,b = np.percentile(x,[2.5,97.5])
    return float(a), float(b)

def p_two(x):
    x = np.asarray(x,float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    ple = (np.sum(x <= 0)+1)/(n+1)
    pge = (np.sum(x >= 0)+1)/(n+1)
    return float(min(1.0,2.0*min(ple,pge)))

def bh(p):
    p = np.asarray(p,float)
    if np.any(~np.isfinite(p)):
        raise RuntimeError("Non-finite p supplied to BH-FDR.")
    n=len(p); order=np.argsort(p); ranked=p[order]
    q=ranked*n/np.arange(1,n+1,dtype=float)
    q=np.minimum.accumulate(q[::-1])[::-1]
    q=np.minimum(q,1.0)
    out=np.empty(n,float); out[order]=q
    return out

def gain_direction(lo,hi):
    if hi < 0: return "ERROR_REDUCTION"
    if lo > 0: return "ERROR_INCREASE"
    return "INCONCLUSIVE"

def model_direction(lo,hi):
    if hi < 0: return "CIS-GRU-D"
    if lo > 0: return "GRU-D"
    return "INCONCLUSIVE"

def safe_remove(p: Path):
    if not p.exists(): return
    rp=p.resolve(); rr=OUT_ROOT.resolve()
    if rp==rr or rr not in rp.parents:
        raise RuntimeError(f"Refusing delete outside Program30D: {p}")
    if rp.is_dir(): shutil.rmtree(rp)
    else: rp.unlink()

def scenario_paths(s):
    root=P30C2_ROOT/s
    return {
        "stats": root/f"program30C2_{s}_station_sufficient_statistics.parquet",
        "metrics": root/f"program30C2_{s}_recovery_metrics.xlsx",
        "validation": root/f"program30C2_{s}_validation.xlsx",
        "run": root/f"program30C2_{s}_run_info.json",
    }

def validate_protocol():
    for p in [P30_PROTOCOL,P30C1_GATE]:
        if not p.exists(): raise FileNotFoundError(p)
    pr=read_json(P30_PROTOCOL); h=protocol_hash(pr)
    if h != EXPECTED_P30_HASH: raise RuntimeError("Program30B hash differs from frozen authority.")
    if pr.get("status") != "FROZEN_BEFORE_RECOVERY_PREDICTIONS": raise RuntimeError("Program30B not frozen.")
    if pr.get("upstream_authority",{}).get("program29B_protocol_sha256") != EXPECTED_P29_HASH: raise RuntimeError("Program29B hash mismatch.")
    if int(pr.get("scope",{}).get("rows",-1)) != EXPECTED_ROWS: raise RuntimeError("Frozen rows changed.")
    if int(pr.get("scope",{}).get("stations",-1)) != EXPECTED_STATIONS: raise RuntimeError("Frozen stations changed.")
    sm={x["scenario_id"]:x for x in pr.get("scenarios",[])}
    if set(sm)!=set(SCENARIOS): raise RuntimeError("Scenario set changed.")
    if not all(sm[s].get("new_recovery_inference_required") is True for s in SCENARIOS): raise RuntimeError("Scenario inference flag changed.")
    ri=pr.get("recovery_intervention",{})
    if int(ri.get("preceding_outage_hours",-1)) != 24: raise RuntimeError("Outage anchor changed.")
    if list(ri.get("recovery_elapsed_hours",[])) != RECOVERY: raise RuntimeError("Recovery grid changed.")
    m=pr.get("metrics",{}).get("primary_recovery_gain",{})
    if m.get("definition") != "macro_NRMSE(r) - macro_NRMSE(r=0)": raise RuntimeError("Primary metric changed.")
    if m.get("beneficial_direction") != "negative": raise RuntimeError("Beneficial direction changed.")
    if list(m.get("primary_recovery_endpoints_hours",[])) != PRIMARY: raise RuntimeError("Primary endpoints changed.")
    sec=pr.get("metrics",{}).get("secondary",{})
    if list(sec.get("full_recovery_curve_hours",[])) != RECOVERY: raise RuntimeError("Secondary grid changed.")
    if [float(x) for x in sec.get("return_within_baseline_thresholds",[])] != THRESHOLDS: raise RuntimeError("Thresholds changed.")
    bs=pr.get("bootstrap",{})
    if bs.get("cluster_unit")!="station_id" or int(bs.get("draws",-1))!=B or int(bs.get("seed",-1))!=SEED or bs.get("ci")!="percentile 95%" or bs.get("paired_design") is not True:
        raise RuntimeError("Bootstrap design changed.")
    mult=pr.get("multiplicity",{})
    fam=mult.get("primary_fdr_families",[])
    got={(str(x.get("family_id")),str(x.get("model")),int(x.get("recovery_hours"))) for x in fam}
    if got != FAMILY_CONTRACT: raise RuntimeError("Primary FDR families changed.")
    for x in fam:
        if int(x.get("hypotheses",-1))!=12 or list(x.get("members",[]))!=SCENARIOS or x.get("beneficial_direction")!="negative" or x.get("adjustment")!="BH-FDR" or float(x.get("alpha",-1))!=0.05:
            raise RuntimeError(f"FDR family changed: {x.get('family_id')}")
    c1=read_json(P30C1_GATE)
    if c1.get("status")!="PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS" or c1.get("hard_validation_pass") is not True or int(c1.get("checks_failed",-1))!=0:
        raise RuntimeError("Program30C1 gate did not PASS.")
    if c1.get("program30B_protocol_sha256")!=h or c1.get("r0_exact_equivalence_to_program29C2_24h") is not True:
        raise RuntimeError("Program30C1 protocol/r0 authority mismatch.")
    return pr,h,sm,fam,c1

def load_baseline():
    if not P25B_STATS.exists(): raise FileNotFoundError(P25B_STATS)
    d=pd.read_parquet(P25B_STATS)
    req={"station_id","duration_hours","model","task","sse","n"}
    if req-set(d.columns): raise RuntimeError(f"Baseline missing columns: {sorted(req-set(d.columns))}")
    d["station_id"]=d["station_id"].astype(str); d["duration_hours"]=d["duration_hours"].astype(int)
    d=d.loc[d["duration_hours"]==0].copy()
    if len(d)!=EXPECTED_ROWS_BASE or d["station_id"].nunique()!=EXPECTED_STATIONS: raise RuntimeError("Program25B d0 scope changed.")
    if set(d["model"])!=set(MODELS) or set(d["task"])!=set(TASKS): raise RuntimeError("Program25B d0 model/task set changed.")
    stations=sorted(d["station_id"].unique())
    idx=pd.MultiIndex.from_product([stations,MODELS,TASKS],names=["station_id","model","task"])
    z=d.set_index(["station_id","model","task"]).reindex(idx)
    if z[["sse","n"]].isna().any().any(): raise RuntimeError("Incomplete Program25B d0 grid.")
    sse=z["sse"].to_numpy(float).reshape(EXPECTED_STATIONS,len(MODELS),len(TASKS))
    n=z["n"].to_numpy(float).reshape(EXPECTED_STATIONS,len(MODELS),len(TASKS))
    nref=n[:,0,:]
    if np.max(np.abs(n-nref[:,None,:]))!=0: raise RuntimeError("Program25B d0 n differs by model.")
    nt=nref.sum(0)
    point_task=np.sqrt(sse.sum(0)/nt[None,:])
    point_macro=point_task.mean(1)
    return {"stations":stations,"sse":sse,"n":nref,"point_macro":point_macro}

def load_scenario(s,meta,h,base):
    p=scenario_paths(s)
    for x in p.values():
        if not x.exists(): raise FileNotFoundError(x)
    run=read_json(p["run"])
    if run.get("hard_validation_pass") is not True: raise RuntimeError(f"{s}: Program30C2 hard gate not PASS.")
    if run.get("program30B_protocol_sha256")!=h or run.get("program29B_protocol_sha256")!=EXPECTED_P29_HASH: raise RuntimeError(f"{s}: protocol hash mismatch.")
    if run.get("scenario",{}).get("scenario_id")!=s: raise RuntimeError(f"{s}: scenario mismatch.")
    for k in ["model_training","model_refit","scaler_refit","test_used_for_tuning","scenario_selection_by_performance","recovery_time_selection_by_performance","model_change"]:
        if run.get(k) is not False: raise RuntimeError(f"{s}: scientific boundary changed: {k}")
    if list(run.get("recovery_hours",[]))!=RECOVERY: raise RuntimeError(f"{s}: recovery grid mismatch.")
    c1=run.get("program30C1_equivalence_gate",{})
    if c1.get("status")!="PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS" or c1.get("r0_exact_equivalence") is not True: raise RuntimeError(f"{s}: C1 authority missing.")
    a=run.get("authoritative_program29_r0",{})
    if a.get("reused_not_regenerated") is not True or int(a.get("source_duration_hours",-1))!=24 or int(a.get("mapped_recovery_hours",-1))!=0: raise RuntimeError(f"{s}: r0 authority changed.")

    d=pd.read_parquet(p["stats"])
    req={"scenario_id","station_id","preceding_outage_hours","recovery_hours","model","task","sse","n"}
    if req-set(d.columns): raise RuntimeError(f"{s}: missing columns {sorted(req-set(d.columns))}")
    d["station_id"]=d["station_id"].astype(str); d["preceding_outage_hours"]=d["preceding_outage_hours"].astype(int); d["recovery_hours"]=d["recovery_hours"].astype(int)
    if len(d)!=EXPECTED_ROWS_SCENARIO or d["station_id"].nunique()!=EXPECTED_STATIONS: raise RuntimeError(f"{s}: scope changed.")
    if set(d["scenario_id"].astype(str))!={s} or set(d["preceding_outage_hours"])!={24}: raise RuntimeError(f"{s}: scenario/outage mismatch.")
    if sorted(d["recovery_hours"].unique())!=RECOVERY or set(d["model"])!=set(MODELS) or set(d["task"])!=set(TASKS): raise RuntimeError(f"{s}: grid/model/task mismatch.")
    stations=sorted(d["station_id"].unique())
    if stations!=base["stations"]: raise RuntimeError(f"{s}: station order differs from baseline.")
    idx=pd.MultiIndex.from_product([stations,RECOVERY,MODELS,TASKS],names=["station_id","recovery_hours","model","task"])
    z=d.set_index(["station_id","recovery_hours","model","task"]).reindex(idx)
    if z[["sse","n"]].isna().any().any(): raise RuntimeError(f"{s}: incomplete station grid.")
    sse=z["sse"].to_numpy(float).reshape(EXPECTED_STATIONS,len(RECOVERY),len(MODELS),len(TASKS))
    n=z["n"].to_numpy(float).reshape(EXPECTED_STATIONS,len(RECOVERY),len(MODELS),len(TASKS))
    nref=n[:,0,0,:]
    if np.max(np.abs(n-nref[:,None,None,:]))!=0 or not np.array_equal(nref,base["n"]): raise RuntimeError(f"{s}: label counts changed.")
    nt=nref.sum(0)
    task=np.sqrt(sse.sum(0)/nt[None,None,:]); macro=task.mean(2)
    gain=macro-macro[0:1,:]
    residual=macro/base["point_macro"][None,:]-1
    denom=macro[0:1,:]-base["point_macro"][None,:]
    if np.any(np.abs(denom)<=1e-12): raise RuntimeError(f"{s}: zero recovery fraction denominator.")
    frac=(macro[0:1,:]-macro)/denom

    sheet=pd.read_excel(p["metrics"],sheet_name="model_macro",engine="openpyxl")
    rec=[]
    for ri,r in enumerate(RECOVERY):
        for mi,m in enumerate(MODELS):
            rec.append({"recovery_hours":r,"model":m,"macro_nrmse_train_std":float(macro[ri,mi]),"recovery_gain_vs_r0":float(gain[ri,mi]),"residual_degradation_vs_unperturbed":float(residual[ri,mi]),"recovery_fraction_toward_unperturbed":float(frac[ri,mi])})
    rec=pd.DataFrame(rec)
    cols=["macro_nrmse_train_std","recovery_gain_vs_r0","residual_degradation_vs_unperturbed","recovery_fraction_toward_unperturbed"]
    cmp=rec.merge(sheet[["recovery_hours","model"]+cols],on=["recovery_hours","model"],suffixes=("_30d","_30c2"),validate="one_to_one")
    if len(cmp)!=12: raise RuntimeError(f"{s}: point reproduction join incomplete.")
    diffs={c:float(np.max(np.abs(cmp[f"{c}_30d"].to_numpy(float)-cmp[f"{c}_30c2"].to_numpy(float)))) for c in cols}
    if max(diffs.values())>1e-12: raise RuntimeError(f"{s}: Program30C2 point reproduction failed: {diffs}")
    meta_row={"scenario_id":s,"scenario_family":meta.get("scenario_family"),"scenario_label":meta.get("scenario_label"),"affected_channels":" | ".join(meta.get("affected_channels",[])),"n_affected_channels":int(meta.get("n_affected_channels",0)),"stations":EXPECTED_STATIONS,"stats_rows":len(d),"max_point_reproduction_abs_diff":max(diffs.values()),"hard_validation_pass":True}
    return {"sse":sse,"n":nref,"macro":macro,"gain":gain,"residual":residual,"frac":frac,"meta":meta_row}

def make_weights():
    rng=np.random.default_rng(SEED)
    prob=np.full(EXPECTED_STATIONS,1/EXPECTED_STATIONS,float)
    w=np.empty((B,EXPECTED_STATIONS),float)
    for st in range(0,B,CHUNK):
        en=min(B,st+CHUNK)
        w[st:en]=rng.multinomial(EXPECTED_STATIONS,prob,size=en-st).astype(float,copy=False)
    return w

def boot_base(base,w):
    agg=w@base["sse"].reshape(EXPECTED_STATIONS,-1)
    nt=w@base["n"]
    if np.any(nt<=0): raise RuntimeError("Zero baseline bootstrap denominator.")
    task=np.sqrt(agg.reshape(B,len(MODELS),len(TASKS))/nt[:,None,:])
    return task.mean(2).astype(np.float32)

def boot_scenario(d,w,b0):
    agg=w@d["sse"].reshape(EXPECTED_STATIONS,-1)
    nt=w@d["n"]
    if np.any(nt<=0): raise RuntimeError("Zero scenario bootstrap denominator.")
    task=np.sqrt(agg.reshape(B,len(RECOVERY),len(MODELS),len(TASKS))/nt[:,None,None,:])
    macro=task.mean(3).astype(np.float32)
    gain=(macro-macro[:,0:1,:]).astype(np.float32)
    residual=(macro/b0[:,None,:]-1).astype(np.float32)
    denom=macro[:,0:1,:]-b0[:,None,:]
    if np.any(np.abs(denom)<=1e-12): raise RuntimeError("Zero bootstrap recovery fraction denominator.")
    frac=((macro[:,0:1,:]-macro)/denom).astype(np.float32)
    if not all(np.isfinite(x).all() for x in [macro,gain,residual,frac]): raise RuntimeError("Non-finite bootstrap values.")
    return macro,gain,residual,frac

def point_boundary(curve,thr):
    idx=np.where(np.asarray(curve)<=thr)[0]
    if len(idx)==0: return {"status":"NOT_RETURNED_WITHIN_TESTED_RANGE","label":">48 h recovery"}
    k=int(idx[0])
    if k==0: return {"status":"ALREADY_WITHIN_THRESHOLD_AT_R0","label":"0 h recovery"}
    return {"status":"RETURNED_WITHIN_THRESHOLD","label":f"({RECOVERY[k-1]},{RECOVERY[k]}] h recovery"}

def boot_boundary(curves,thr):
    ok=curves<=thr; anyok=ok.any(1); first=np.argmax(ok,1)
    up=np.full(len(curves),np.inf,float); arr=np.asarray(RECOVERY,float); up[anyok]=arr[first[anyok]]
    return up

def up_label(x):
    if not np.isfinite(x): return ">48 h recovery"
    x=int(x)
    if x==0: return "0 h recovery"
    k=RECOVERY.index(x); return f"({RECOVERY[k-1]},{x}] h recovery"

def main():
    a=args()
    if OUT_ROOT.exists() and a.overwrite: safe_remove(OUT_ROOT)
    if OUT_ROOT.exists() and not a.overwrite:
        existing=[x for x in [BOOTSTRAP_XLSX,VALIDATION_XLSX,RUN_INFO_JSON,MACRO_DRAWS_PARQUET,PRIMARY_DRAWS_PARQUET,BOUNDARY_DRAWS_PARQUET] if x.exists()]
        if existing: raise FileExistsError("Program30D outputs already exist. Use --overwrite only for exact rerun.\n"+"\n".join(map(str,existing)))
    OUT_ROOT.mkdir(parents=True,exist_ok=True)

    pr,h,sm,families,c1=validate_protocol()
    base=load_baseline()

    print("="*128)
    print("Program30D — RECOVERY-FROM-OUTAGE STATISTICAL CLOSEOUT")
    print("="*128)
    print("model inference/training/refit/tuning = FALSE")
    print("cluster unit = station_id")
    print("bootstrap draws = 5000; seed = 2026; percentile CI = 95%")
    print("primary endpoints = 4 h, 24 h")
    print("BH-FDR families = CIS@4h; GRUD@4h; CIS@24h; GRUD@24h")
    print("primary recovery gain = macro_NRMSE(r)-macro_NRMSE(r=0); beneficial direction = negative")
    print(f"Program30B protocol SHA256 = {h}")
    print()

    t0=time.perf_counter()
    data={}; metas=[]; common_n=None
    for s in SCENARIOS:
        print(f"[LOAD] {s}")
        x=load_scenario(s,sm[s],h,base)
        if common_n is None: common_n=x["n"].copy()
        elif not np.array_equal(common_n,x["n"]): raise RuntimeError(f"{s}: label counts differ from S01.")
        data[s]=x; metas.append(x["meta"])
    meta_df=pd.DataFrame(metas)
    print("[1/6] 12-scenario input integrity: PASS")

    print("[2/6] Creating aligned Program25C/29D-equivalent station bootstrap weights...")
    w=make_weights(); b0=boot_base(base,w)

    primary_rows=[]; gain_rows=[]; state_rows=[]; contrast_rows=[]; boundary_rows=[]; bcmp_rows=[]
    macro_draws=[]; primary_draws=[]; boundary_draws=[]
    ci_idx=0; gi_idx=1

    for si,s in enumerate(SCENARIOS,1):
        print(f"[3/6] Bootstrap {s} ({si:02d}/12)...")
        x=data[s]; meta=sm[s]
        bm,bg,br,bf=boot_scenario(x,w,b0)

        for ri,r in enumerate(RECOVERY):
            for mi,m in enumerate(MODELS):
                gd=bg[:,ri,mi]; lo,hi=ci(gd)
                pp=1.0 if r==0 else p_two(gd)
                direction="REFERENCE_R0" if r==0 else gain_direction(lo,hi)
                gain_rows.append({"scenario_id":s,"scenario_family":meta.get("scenario_family"),"affected_channels":" | ".join(meta.get("affected_channels",[])),"n_affected_channels":int(meta.get("n_affected_channels",0)),"recovery_hours":r,"model":m,"macro_nrmse":float(x["macro"][ri,mi]),"recovery_gain_vs_r0":float(x["gain"][ri,mi]),"ci95_lower":lo,"ci95_upper":hi,"bootstrap_p_two_sided_raw":pp,"probability_error_reduction":0.0 if r==0 else float(np.mean(gd<0)),"raw_ci_direction":direction})
                rd=br[:,ri,mi]; fd=bf[:,ri,mi]; rlo,rhi=ci(rd); flo,fhi=ci(fd)
                state_rows.append({"scenario_id":s,"recovery_hours":r,"model":m,"residual_degradation_vs_unperturbed":float(x["residual"][ri,mi]),"residual_ci95_lower":rlo,"residual_ci95_upper":rhi,"recovery_fraction":float(x["frac"][ri,mi]),"recovery_fraction_ci95_lower":flo,"recovery_fraction_ci95_upper":fhi,"inferential_status":"SECONDARY_NO_BH_FDR"})
            cd=bm[:,ri,ci_idx]-bm[:,ri,gi_idx]; lo,hi=ci(cd)
            contrast_rows.append({"scenario_id":s,"recovery_hours":r,"delta_cis_minus_grud":float(x["macro"][ri,ci_idx]-x["macro"][ri,gi_idx]),"ci95_lower":lo,"ci95_upper":hi,"bootstrap_p_two_sided_raw":p_two(cd),"probability_cis_better":float(np.mean(cd<0)),"raw_ci_supported_model":model_direction(lo,hi),"inferential_status":"SECONDARY_NO_BH_FDR"})
            for b in range(B):
                macro_draws.append({"bootstrap_draw":b+1,"scenario_id":s,"recovery_hours":r,"cis_macro_nrmse":float(bm[b,ri,ci_idx]),"grud_macro_nrmse":float(bm[b,ri,gi_idx]),"cis_recovery_gain":float(bg[b,ri,ci_idx]),"grud_recovery_gain":float(bg[b,ri,gi_idx]),"cis_residual_degradation":float(br[b,ri,ci_idx]),"grud_residual_degradation":float(br[b,ri,gi_idx])})

        for r in PRIMARY:
            ri=RECOVERY.index(r)
            for mi,m in enumerate(MODELS):
                gd=bg[:,ri,mi]; lo,hi=ci(gd)
                primary_rows.append({"scenario_id":s,"scenario_family":meta.get("scenario_family"),"affected_channels":" | ".join(meta.get("affected_channels",[])),"n_affected_channels":int(meta.get("n_affected_channels",0)),"model":m,"recovery_hours":r,"r0_macro_nrmse":float(x["macro"][0,mi]),"endpoint_macro_nrmse":float(x["macro"][ri,mi]),"recovery_gain":float(x["gain"][ri,mi]),"ci95_lower":lo,"ci95_upper":hi,"bootstrap_p_two_sided":p_two(gd),"probability_error_reduction":float(np.mean(gd<0)),"raw_ci_direction":gain_direction(lo,hi)})
                for b in range(B):
                    primary_draws.append({"bootstrap_draw":b+1,"scenario_id":s,"model":m,"recovery_hours":r,"recovery_gain":float(gd[b])})

        for thr in THRESHOLDS:
            ups={}
            for mi,m in enumerate(MODELS):
                pi=point_boundary(x["residual"][:,mi],thr)
                up=boot_boundary(br[:,:,mi],thr); ups[m]=up
                labels=np.array([up_label(v) for v in up],object); freq=pd.Series(labels).value_counts(normalize=True)
                finite=up[np.isfinite(up)]
                boundary_rows.append({"scenario_id":s,"model":m,"threshold":thr,"point_boundary":pi["label"],"point_status":pi["status"],"bootstrap_modal_boundary":str(freq.index[0]),"modal_probability":float(freq.iloc[0]),"probability_point_boundary":float(np.mean(labels==pi["label"])),"probability_returned_by_48h":float(np.mean(np.isfinite(up))),"first_return_upper_q025_hours":float(np.percentile(finite,2.5)) if len(finite) else np.nan,"first_return_upper_q975_hours":float(np.percentile(finite,97.5)) if len(finite) else np.nan,"interpolation_used":False,"inferential_status":"SECONDARY_NO_BH_FDR"})
                for b,v in enumerate(up):
                    boundary_draws.append({"bootstrap_draw":b+1,"scenario_id":s,"model":m,"threshold":thr,"first_return_upper_hours":float(v) if np.isfinite(v) else np.nan,"reported_boundary":up_label(v),"returned_by_48h":bool(np.isfinite(v))})
            cu=ups["CIS-GRU-D"]; gu=ups["GRU-D"]
            pg=float(np.mean(gu<cu)); ps=float(np.mean(gu==cu)); pc=float(np.mean(cu<gu))
            bcmp_rows.append({"scenario_id":s,"threshold":thr,"point_cis_boundary":point_boundary(x["residual"][:,ci_idx],thr)["label"],"point_grud_boundary":point_boundary(x["residual"][:,gi_idx],thr)["label"],"probability_grud_returns_earlier":pg,"probability_same_boundary":ps,"probability_cis_returns_earlier":pc,"secondary_directional_interpretation":"GRU-D_RETURNS_EARLIER" if pg>=0.95 else ("CIS_RETURNS_EARLIER" if pc>=0.95 else "NO_95PCT_DIRECTIONAL_SUPPORT")})
        del bm,bg,br,bf

    print("[4/6] Applying four frozen BH-FDR families...")
    primary_df=pd.DataFrame(primary_rows); parts=[]
    for fam in families:
        fid=str(fam["family_id"]); m=str(fam["model"]); r=int(fam["recovery_hours"])
        g=primary_df.loc[(primary_df["model"]==m)&(primary_df["recovery_hours"]==r)].copy().sort_values("scenario_id").reset_index(drop=True)
        if len(g)!=12 or set(g["scenario_id"])!=set(SCENARIOS): raise RuntimeError(f"{fid}: FDR family membership changed.")
        g["bh_fdr_q"]=bh(g["bootstrap_p_two_sided"].to_numpy(float)); g["family_id"]=fid
        g["fdr_supported_result"]=[raw if q<0.05 else "INCONCLUSIVE" for raw,q in zip(g["raw_ci_direction"],g["bh_fdr_q"])]
        parts.append(g)
    primary_df=pd.concat(parts,ignore_index=True)

    counts=(primary_df.groupby(["family_id","model","recovery_hours","fdr_supported_result"],as_index=False).size()
            .pivot_table(index=["family_id","model","recovery_hours"],columns="fdr_supported_result",values="size",fill_value=0).reset_index())
    for c in ["ERROR_REDUCTION","ERROR_INCREASE","INCONCLUSIVE"]:
        if c not in counts.columns: counts[c]=0
    counts=counts[["family_id","model","recovery_hours","ERROR_REDUCTION","ERROR_INCREASE","INCONCLUSIVE"]].rename(columns={"ERROR_REDUCTION":"fdr_scenarios_support_error_reduction","ERROR_INCREASE":"fdr_scenarios_support_error_increase","INCONCLUSIVE":"fdr_scenarios_inconclusive"})

    gain_df=pd.DataFrame(gain_rows).merge(primary_df[["scenario_id","model","recovery_hours","family_id","bh_fdr_q","fdr_supported_result"]],on=["scenario_id","model","recovery_hours"],how="left",validate="many_to_one")
    state_df=pd.DataFrame(state_rows); contrast_df=pd.DataFrame(contrast_rows); boundary_df=pd.DataFrame(boundary_rows); bcmp_df=pd.DataFrame(bcmp_rows)

    summaries=[]
    for s in SCENARIOS:
        x=data[s]; meta=sm[s]; row={"scenario_id":s,"scenario_family":meta.get("scenario_family"),"n_affected_channels":int(meta.get("n_affected_channels",0))}
        for mi,m in enumerate(MODELS):
            pre="cis" if m=="CIS-GRU-D" else "grud"
            for r in PRIMARY:
                rr=primary_df.loc[(primary_df["scenario_id"]==s)&(primary_df["model"]==m)&(primary_df["recovery_hours"]==r)].iloc[0]
                row[f"{pre}_gain_{r}h"]=float(rr["recovery_gain"]); row[f"{pre}_q_{r}h"]=float(rr["bh_fdr_q"]); row[f"{pre}_fdr_result_{r}h"]=rr["fdr_supported_result"]
            row[f"{pre}_residual_degradation_48h"]=float(x["residual"][RECOVERY.index(48),mi])
            row[f"{pre}_recovery_fraction_48h"]=float(x["frac"][RECOVERY.index(48),mi])
            row[f"{pre}_5pct_point_return_boundary"]=boundary_df.loc[(boundary_df["scenario_id"]==s)&(boundary_df["model"]==m)&np.isclose(boundary_df["threshold"],0.05),"point_boundary"].iloc[0]
        row["delta_cis_minus_grud_r0"]=float(x["macro"][0,ci_idx]-x["macro"][0,gi_idx])
        row["delta_cis_minus_grud_48h"]=float(x["macro"][RECOVERY.index(48),ci_idx]-x["macro"][RECOVERY.index(48),gi_idx])
        summaries.append(row)
    summary_df=pd.DataFrame(summaries)

    print("[5/6] Writing raw bootstrap artifacts...")
    pd.DataFrame(macro_draws).to_parquet(MACRO_DRAWS_PARQUET,index=False,compression="zstd")
    pd.DataFrame(primary_draws).to_parquet(PRIMARY_DRAWS_PARQUET,index=False,compression="zstd")
    pd.DataFrame(boundary_draws).to_parquet(BOUNDARY_DRAWS_PARQUET,index=False,compression="zstd")

    checks={
        "program30B_protocol_sha256_exact":h==EXPECTED_P30_HASH,
        "program30C1_equivalence_gate_pass":c1.get("status")=="PROGRAM30C1_RECOVERY_OPERATOR_EQUIVALENCE_PASS" and int(c1.get("checks_failed",-1))==0,
        "twelve_frozen_scenarios_exact":set(sm)==set(SCENARIOS),
        "all_12_program30C2_hard_validation_pass":bool(meta_df["hard_validation_pass"].all()),
        "all_point_estimates_exactly_reproduce_program30C2":float(meta_df["max_point_reproduction_abs_diff"].max())<=1e-12,
        "bootstrap_draws_5000":B==5000,
        "bootstrap_seed_2026":SEED==2026,
        "bootstrap_cluster_unit_station":True,
        "program25C_program29D_equivalent_multinomial_chunk_design":CHUNK==250,
        "primary_endpoints_exact":PRIMARY==[4,24],
        "primary_rows_48":len(primary_df)==48,
        "four_fdr_families_exact":set(zip(primary_df["family_id"],primary_df["model"],primary_df["recovery_hours"]))==FAMILY_CONTRACT,
        "each_fdr_family_12":bool(primary_df.groupby("family_id").size().eq(12).all()),
        "all_qvalues_valid":bool(primary_df["bh_fdr_q"].between(0,1,inclusive="both").all()),
        "full_gain_surface_144":len(gain_df)==12*6*2,
        "model_contrast_72":len(contrast_df)==12*6,
        "return_boundaries_72":len(boundary_df)==12*2*3,
        "thresholds_exact":THRESHOLDS==[0.05,0.10,0.20],
        "no_interpolation":bool((boundary_df["interpolation_used"]==False).all()),
        "no_extra_bh_fdr_outside_primary":bool(gain_df.loc[~gain_df["recovery_hours"].isin(PRIMARY),"bh_fdr_q"].isna().all()),
        "no_model_inference_training_refit_tuning":True,
        "no_scenario_recovery_threshold_selection_after_results":True,
    }
    hard=all(checks.values()); val=pd.DataFrame([{"check":k,"status":"PASS" if v else "FAIL"} for k,v in checks.items()])

    print("[6/6] Writing Program30D closeout workbook...")
    proto=pd.DataFrame([{"program":PROGRAM,"version":VERSION,"scientific_role":"POST_HOC_PARTIAL_CHANNEL_OUTAGE_RECOVERY_STATISTICAL_CLOSEOUT","program30B_protocol_sha256":h,"cluster_unit":"station_id","bootstrap_draws":B,"bootstrap_seed":SEED,"ci":"percentile 95%","primary_metric":"macro_NRMSE(r)-macro_NRMSE(r=0)","beneficial_direction":"negative","primary_endpoints":"4, 24","bh_fdr_families":"CIS@4h; GRUD@4h; CIS@24h; GRUD@24h","hypotheses_per_family":12,"return_thresholds":"0.05, 0.10, 0.20","recovery_grid":", ".join(map(str,RECOVERY)),"interpolation":False,"model_inference":False}])
    with pd.ExcelWriter(BOOTSTRAP_XLSX,engine="openpyxl") as wr:
        proto.to_excel(wr,sheet_name="protocol",index=False)
        meta_df.to_excel(wr,sheet_name="scenario_integrity",index=False)
        primary_df.to_excel(wr,sheet_name="primary_recovery",index=False)
        counts.to_excel(wr,sheet_name="primary_support_counts",index=False)
        summary_df.to_excel(wr,sheet_name="scenario_summary",index=False)
        gain_df.to_excel(wr,sheet_name="recovery_gain_surface",index=False)
        state_df.to_excel(wr,sheet_name="recovery_state",index=False)
        contrast_df.to_excel(wr,sheet_name="model_contrast",index=False)
        boundary_df.to_excel(wr,sheet_name="return_boundaries",index=False)
        bcmp_df.to_excel(wr,sheet_name="boundary_comparison",index=False)
    with pd.ExcelWriter(VALIDATION_XLSX,engine="openpyxl") as wr:
        pd.DataFrame([{"program":PROGRAM,"version":VERSION,"hard_validation_pass":hard,"model_inference":False,"model_training":False,"model_refit":False,"model_tuning":False,"scaler_refit":False,"bootstrap_draws":B,"bootstrap_seed":SEED,"primary_endpoints":"4, 24","primary_fdr_families":4,"hypotheses_per_family":12,"recovery_time_interpolation":False}]).to_excel(wr,sheet_name="hard_gate",index=False)
        val.to_excel(wr,sheet_name="checks",index=False)
        meta_df.to_excel(wr,sheet_name="scenario_integrity",index=False)

    info={"program":PROGRAM,"version":VERSION,"run_time":now(),"scientific_role":"POST_HOC_PARTIAL_CHANNEL_OUTAGE_RECOVERY_STATISTICAL_CLOSEOUT","program30B_protocol_sha256":h,"program29B_protocol_sha256":EXPECTED_P29_HASH,"model_inference":False,"model_training":False,"model_refit":False,"model_tuning":False,"scaler_refit":False,"scenario_selection_after_results":False,"recovery_time_selection_after_results":False,"threshold_selection_after_results":False,"recovery_time_interpolation":False,"scope":{"rows_per_scenario":EXPECTED_ROWS,"stations":EXPECTED_STATIONS,"scenarios":SCENARIOS,"recovery_hours":RECOVERY},"bootstrap":{"cluster_unit":"station_id","draws":B,"seed":SEED,"chunk":CHUNK,"ci":"percentile 95%","aligned_weights":True,"program25C_program29D_equivalent":True},"primary_inference":{"metric":"macro_NRMSE(r)-macro_NRMSE(r=0)","beneficial_direction":"negative","endpoints_hours":PRIMARY,"families":"CIS@4h; GRUD@4h; CIS@24h; GRUD@24h","alpha":0.05},"primary_results":primary_df.to_dict(orient="records"),"primary_support_counts":counts.to_dict(orient="records"),"scenario_summary":summary_df.to_dict(orient="records"),"hard_validation_pass":hard,"checks":checks,"outputs":{"workbook":str(BOOTSTRAP_XLSX),"validation":str(VALIDATION_XLSX),"run_info":str(RUN_INFO_JSON),"macro_draws":str(MACRO_DRAWS_PARQUET),"primary_draws":str(PRIMARY_DRAWS_PARQUET),"boundary_draws":str(BOUNDARY_DRAWS_PARQUET)},"elapsed_seconds":float(time.perf_counter()-t0),"next_stage":"If hard PASS, close Program30 and proceed to Program31 grouped CIS ablation."}
    write_json(RUN_INFO_JSON,info)

    if not hard:
        raise RuntimeError("Program30D hard validation failed: "+", ".join(k for k,v in checks.items() if not v))

    print("\n"+"="*128)
    print("PROGRAM30D COMPLETE")
    print("="*128)
    print("Program30D status = PROGRAM30D_STATISTICAL_CLOSEOUT_PASS")
    print(f"hard_validation_pass = {hard}")
    print(f"Program30B protocol SHA256 = {h}")
    print("scenarios = 12")
    print("bootstrap draws = 5000")
    print("primary endpoints = 4 h, 24 h")
    print("BH-FDR families = CIS@4h; GRUD@4h; CIS@24h; GRUD@24h")
    print("\nPrimary recovery support counts:")
    print(counts.to_string(index=False))
    print("\nPrimary recovery results:")
    print(primary_df[["scenario_id","model","recovery_hours","recovery_gain","ci95_lower","ci95_upper","bootstrap_p_two_sided","bh_fdr_q","fdr_supported_result"]].to_string(index=False))
    print("\nWorkbook   :",BOOTSTRAP_XLSX)
    print("Validation :",VALIDATION_XLSX)
    print("Run info   :",RUN_INFO_JSON)
    print("\nSTOP HERE. Review Program30D before Program31.")
    print("="*128)

if __name__ == "__main__":
    main()