"""Aggregate the existing holdout predictions for Looker Studio. No model training."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--run-id',default='august_v2'); args=p.parse_args()
run=ROOT/'runs'/args.run_id
if not (run/'COMPLETE.txt').exists(): raise RuntimeError('Run is incomplete')
scores=pd.read_csv(run/'results_comparison.csv')
loc=pd.read_csv(run/'dim_location.csv')
if loc.LocationID.duplicated().any(): raise ValueError('Duplicate LocationID')
borough=loc.set_index('LocationID').Borough
files=sorted((run/'predictions').glob('*.csv'))
if len(files)!=len(scores): raise ValueError('Number of prediction files does not match scores')
keys=['Model','PickupBorough','Hour','Weekday','DistanceBand','RateCode']
rate={1:'1 - Standard',2:'2 - JFK',3:'3 - Newark',4:'4 - Nassau/Westchester',5:'5 - Negotiated',6:'6 - Group ride',99:'99 - Unknown'}
parts=[]; ref=None; seen=set()
for f in files:
    d=pd.read_csv(f,usecols=['Model','TripKey','PULocationID','Hour','Weekday','trip_distance','RatecodeID','ActualFare','PredictedFare'])
    if d.TripKey.isna().any() or d.TripKey.duplicated().any(): raise ValueError(f'Invalid TripKey in {f.name}')
    if d.Model.nunique()!=1: raise ValueError(f'Mixed models in {f.name}')
    name=d.Model.iloc[0]
    if name in seen: raise ValueError(f'Duplicate model {name}')
    seen.add(name)
    match=scores[scores.Model==name]
    if len(match)!=1: raise ValueError(f'Unknown model {name}')
    m=match.iloc[0]
    if len(d)!=m.n_test: raise ValueError(f'Row count mismatch {name}')
    aligned=d[['TripKey','ActualFare']].sort_values('TripKey').reset_index(drop=True)
    if ref is None: ref=aligned
    elif not aligned.equals(ref): raise ValueError(f'Test rows or actual targets differ: {name}')
    d['PickupBorough']=d.PULocationID.map(borough).fillna('Unknown')
    d['Weekday']=d.Weekday.map({0:'01 Mon',1:'02 Tue',2:'03 Wed',3:'04 Thu',4:'05 Fri',5:'06 Sat',6:'07 Sun'})
    d['DistanceBand']=pd.cut(d.trip_distance,[0,2,5,10,20,np.inf],labels=['01: 0-2','02: >2-5','03: >5-10','04: >10-20','05: >20'],include_lowest=True).astype(str)
    d['RateCode']=d.RatecodeID.map(rate).fillna(d.RatecodeID.astype(str))
    err=d.PredictedFare-d.ActualFare
    if not np.isfinite(err).all(): raise ValueError(f'Invalid errors {name}')
    d['AbsError']=err.abs(); d['SqError']=err**2; d['SignedError']=err; d['Within2']=(err.abs()<=2).astype(int); d['Within5']=(err.abs()<=5).astype(int)
    g=d.groupby(keys,dropna=False,observed=True).agg(N=('TripKey','size'),SumAbsError=('AbsError','sum'),SumSqError=('SqError','sum'),SumResidual=('SignedError','sum'),Within2Count=('Within2','sum'),Within5Count=('Within5','sum'),SumActualFare=('ActualFare','sum'),SumPredictedFare=('PredictedFare','sum')).reset_index()
    mae=g.SumAbsError.sum()/g.N.sum(); rmse=np.sqrt(g.SumSqError.sum()/g.N.sum())
    if not np.isclose(mae,m.MAE,atol=1e-5) or not np.isclose(rmse,m.RMSE,atol=1e-5): raise ValueError(f'Metrics mismatch: {name}')
    print(f'PASS {name}: {len(d):,} predictions -> {len(g):,} groups; MAE={mae:.4f}; RMSE={rmse:.4f}; Within $5={g.Within5Count.sum()/g.N.sum():.2%}')
    parts.append(g)
if set(scores.Model)!=seen: raise ValueError('Models missing')
out=pd.concat(parts,ignore_index=True)
folder=run/'looker'; folder.mkdir(exist_ok=True)
out.to_csv(folder/'looker_errors.csv',index=False,encoding='utf-8-sig')
print(f'DONE: {folder / "looker_errors.csv"}; {len(out):,} rows; {len(out.columns)} columns; {(len(out)+1)*len(out.columns):,} cells')
