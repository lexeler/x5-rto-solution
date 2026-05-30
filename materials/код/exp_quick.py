"""Быстрый half-run: LGB×5 + XGB×1 + CatBoost×2, geomean-бленд, ×0.985."""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
np.random.seed(2026); t0=time.time()
exec(open('/home/lexeler/test-next-stage/analysis/exp_calib_test.py').read().split('# ---- бэктест')[0])

def fold(pred_ti,train_max,make_sub=False):
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    Xs,ys=[],[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD);ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp);Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    Xc=X.copy()
    for c in CATS:Xc[c]=Xc[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD);Xv=fv.copy()
    for c in CATS:Xv[c]=Xv[c].astype('category')
    lp=[]
    for s in [2026,7,42,13,99]:
        m=lgb.LGBMRegressor(random_state=s,**LGB);m.fit(Xc,y,categorical_feature=CATS);lp.append(m.predict(Xv))
    lgb_log=np.mean(lp,axis=0); print(f'  LGB×5 [{time.time()-t0:.0f}s]',flush=True)
    Xx=Xc.copy();Xvx=Xv.copy()
    for c in CATS:Xx[c]=Xx[c].cat.codes;Xvx[c]=Xvx[c].cat.codes
    xg=XGBRegressor(random_state=2026,tree_method='hist',**XGB);xg.fit(Xx,y);xgb_log=xg.predict(Xvx)
    cb_log=np.zeros(len(Xvx))
    for s in [2026,42]:
        cb=CatBoostRegressor(loss_function='MAE',depth=7,learning_rate=0.03,n_estimators=1200,random_seed=s,verbose=0,thread_count=-1)
        cb.fit(Xx.values,y); cb_log+=cb.predict(Xvx.values)/2
    print(f'  XGB+CatBoost [{time.time()-t0:.0f}s]',flush=True)
    blend_log=0.5*lgb_log+0.25*xgb_log+0.25*cb_log   # geomean (лог-пространство)
    pred=bv*np.exp(blend_log)
    if tv is not None: print(f'  blend MAPE={mape(pred,tv):.4f}%  (религиозный 3.5601)',flush=True)
    return pred

print('=== бэктест Mar-2024 (LGB5+XGB1+CB2, geomean) ===',flush=True)
fold(14,13)
print('=== финал March-2025 ===',flush=True)
pf=fold(26,25)*0.985
sub=pd.DataFrame({'new_id':stores,'rto':pf}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/solution_2/candidates/test_quick.csv',index=False)
sub.to_csv('/home/lexeler/Downloads/test8.csv',index=False)
b=pd.read_csv('/home/lexeler/Downloads/test_107.csv').sort_values('new_id').reset_index(drop=True)
print(f'corr с test_107={np.corrcoef(sub.rto,b.rto)[0,1]:.5f}  -> Downloads/test8.csv  total {time.time()-t0:.0f}s',flush=True)
