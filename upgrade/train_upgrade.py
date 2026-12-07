"""Separate experiment, no writes to submitted project/reports."""
import argparse, gc, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, lightgbm as lgb, joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parent
FEATURES=['trip_distance','PULocationID','DOLocationID','Hour','Weekday','PeakHour','RatecodeID','passenger_count']
TARGET='fare_without_tip'; CATS=['PULocationID','DOLocationID','RatecodeID']; LINEAR_CATS=CATS+['Hour','Weekday']
MODELS=['distance','linear_full','lightgbm','native','rf']
LABELS={'distance':'Linear Distance','linear_full':'Linear Full','lightgbm':'LightGBM','native':'LightGBM Native','rf':'Random Forest'}

def read_data(path, legacy):
    df=pd.read_csv(path,header=None,names=FEATURES+[TARGET]) if legacy else pd.read_csv(path)
    if not set(FEATURES+[TARGET]).issubset(df): raise ValueError('Missing columns: '+str(set(FEATURES+[TARGET])-set(df)))
    if not legacy:
        if not {'TripKey','PickupDate'}.issubset(df): raise ValueError('Verified SQL export must have TripKey and PickupDate')
        if df.TripKey.isna().any() or df.TripKey.duplicated().any(): raise ValueError('Invalid or duplicate TripKey')
        dates=pd.to_datetime(df.PickupDate,errors='raise');
        if not dates.between('2026-08-01','2026-08-31').all(): raise ValueError('Unexpected dates; expected August 2026')
    df['SampleRow']=np.arange(len(df))+1  # row of input; not a warehouse key
    n=len(df); print('Raw:',n)
    for c in FEATURES+[TARGET]: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=FEATURES+[TARGET]).copy()
    filters={TARGET:df[TARGET].between(.01,500),'distance':df.trip_distance.between(.01,100),'passengers':df.passenger_count.between(1,6),'Hour':df.Hour.between(0,23),'Weekday':df.Weekday.between(0,6),'PeakHour':df.PeakHour.isin([0,1])}
    for key,m in filters.items():
        before=len(df); df=df.loc[m.reindex(df.index)].copy(); print(key, 'removed',before-len(df))
    ints=[c for c in FEATURES if c!='trip_distance']
    for c in ints:
        if not (df[c]%1==0).all(): raise ValueError('Noninteger '+c)
        df[c]=df[c].astype('int32')
    df['trip_distance']=df.trip_distance.astype('float32'); df[TARGET]=df[TARGET].astype('float32')
    print('Clean:',len(df),'Mean fare:',df[TARGET].mean(),'Mean distance:',df.trip_distance.mean())
    mismatch=(df.PeakHour != (df.Hour.between(7,9)|df.Hour.between(17,19)).astype(int)).sum()
    if mismatch: raise ValueError(f'PeakHour inconsistent in {mismatch} rows; check SQL dimensions and original data')
    if not legacy:
        if not (pd.to_datetime(df.PickupDate).dt.dayofweek==df.Weekday).all(): raise ValueError('Weekday mismatch with PickupDate')
    return df.reset_index(drop=True),n

def prepare(x,categories):
    x=x[FEATURES].copy()
    for c,vals in categories.items(): x[c]=pd.Categorical(x[c],categories=vals)
    return x

def metrics(y,p):
    mse=mean_squared_error(y,p); return {'MAE':float(mean_absolute_error(y,p)),'MSE':float(mse),'RMSE':float(np.sqrt(mse)),'R2':float(r2_score(y,p))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); p.add_argument('--legacy',action='store_true'); p.add_argument('--input'); p.add_argument('--models',nargs='+',choices=MODELS,default=['distance','linear_full','lightgbm','native']); p.add_argument('--threads',type=int,default=4); p.add_argument('--quick',action='store_true'); p.add_argument('--save-rf',action='store_true'); a=p.parse_args()
    if not a.run_id.replace('-','').replace('_','').isalnum(): raise ValueError('Invalid run ID')
    run=ROOT/'runs'/a.run_id; run.mkdir(parents=True,exist_ok=False); (run/'predictions').mkdir(); (run/'models').mkdir()
    path=Path(a.input) if a.input else ROOT.parent/'project/data/raw/dataset.csv' if a.legacy else ROOT/'input/dataset_verified.csv'
    df,n=read_data(path,a.legacy)
    if a.quick: df=df.sample(n=min(20000,len(df)),random_state=42).reset_index(drop=True)
    train_full,test=train_test_split(df,test_size=.2,random_state=42); train,valid=train_test_split(train_full,test_size=.1,random_state=42); del df,train_full; gc.collect()
    sizes={k:len(v) for k,v in [('train',train),('valid',valid),('test',test)]}; print(sizes)
    manifest={'input':str(path.resolve()),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'legacy':a.legacy,'quick':a.quick,'raw_rows':n,'sizes':sizes,'seed':42,'threads':a.threads,'python':platform.python_version(),'sklearn':sklearn.__version__,'lightgbm':lgb.__version__,'models':a.models}
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    zonefile=ROOT/'input/dim_location.csv'
    if zonefile.exists():
        import shutil; shutil.copy2(zonefile,run/'dim_location.csv')
    xtr=train[FEATURES]; xva=valid[FEATURES]; xte=test[FEATURES]; ytr=train[TARGET]; yva=valid[TARGET]; yte=test[TARGET]
    results=[]
    for name in dict.fromkeys(a.models):
        print('\nTraining',name,flush=True); cats={c:sorted(xtr[c].unique().tolist()) for c in CATS} if name=='native' else {}
        if cats:
            for c,vals in cats.items(): print(c,'unknown valid/test:',int((~xva[c].isin(vals)).sum()),int((~xte[c].isin(vals)).sum()))
        xt,xv,xe=(prepare(x,cats) for x in (xtr,xva,xte)) if cats else (xtr,xva,xte)
        if name=='distance': model=make_pipeline(ColumnTransformer([('distance','passthrough',['trip_distance'])]),LinearRegression())
        elif name=='linear_full': model=make_pipeline(ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore',dtype=np.float32),LINEAR_CATS)],remainder='passthrough',sparse_threshold=1.0),LinearRegression())
        elif name=='rf': model=RandomForestRegressor(n_estimators=10 if a.quick else 100,max_depth=20,min_samples_leaf=5,n_jobs=a.threads,random_state=42)
        else: model=lgb.LGBMRegressor(n_estimators=40 if a.quick else 2000,learning_rate=.05,num_leaves=63,min_child_samples=50,importance_type='gain',n_jobs=a.threads,random_state=42,verbosity=-1)
        t=time.perf_counter()
        if name in ('native','lightgbm'):
            # Keep original default L2 training objective; early stopping explicitly selects MAE only.
            model.set_params(metric='l1'); model.fit(xt,ytr,eval_set=[(xv,yva)],eval_metric='l1',callbacks=[lgb.early_stopping(10 if a.quick else 50,first_metric_only=True,verbose=False)])
        else: model.fit(xt,ytr)
        elapsed=time.perf_counter()-t; pv=model.predict(xv); t=time.perf_counter(); pred=model.predict(xe); infer=time.perf_counter()-t
        row={'Model':LABELS[name],**metrics(yte,pred),'MAE_valid':float(mean_absolute_error(yva,pv)),'TrainSeconds':elapsed,'PredictSeconds':infer,'n_train':len(train),'n_test':len(test),'best_iteration':getattr(model,'best_iteration_',None)}; results.append(row); print(row,flush=True)
        out=test[[c for c in ['SampleRow','TripKey','PickupDate'] if c in test]+FEATURES].copy(); out['Model']=LABELS[name]; out['ActualFare']=yte.to_numpy(); out['PredictedFare']=pred; out['Residual']=out.PredictedFare-out.ActualFare; out['AbsoluteError']=out.Residual.abs(); out['SquaredError']=out.Residual**2
        out['DistanceGroup']=pd.cut(out.trip_distance,[0,2,5,10,20,np.inf],labels=['0–2','>2–5','>5–10','>10–20','>20'],include_lowest=True).astype(str)
        out.to_csv(run/'predictions'/f'{name}.csv',index=False,encoding='utf-8-sig'); out.sample(n=min(20,len(out)),random_state=42).to_csv(run/f'sample_{name}.csv',index=False,encoding='utf-8-sig')
        if name!='rf' or a.save_rf:
            bundle={'model':model,'categories':cats,'features':FEATURES,'model_name':LABELS[name],'metrics':row,'train_values':{c:sorted(xtr[c].unique().tolist()) for c in CATS},'quick':a.quick}
            joblib.dump(bundle,run/'models'/f'{name}.joblib',compress=3); del bundle
        pd.DataFrame(results).to_csv(run/'results_comparison.csv',index=False,encoding='utf-8-sig'); del model,out,xt,xv,xe,pred,pv; gc.collect()
    (run/'COMPLETE.txt').write_text('Completed: '+', '.join(a.models),encoding='utf-8'); print('DONE',run)
if __name__=='__main__': main()
