"""Полная cv-калибровка: бэктест LGB×10+XGB×2 -> чистая кривая cv-α -> к полному sub_religious."""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor
np.random.seed(2026); t0=time.time()
exec(open('/home/lexeler/test-next-stage/analysis/exp_calib_test.py').read().split('# ---- бэктест')[0])

def fold_full(pred_ti,train_max):
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    Xs,ys=[],[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD);ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp);Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    for c in CATS:X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD);Xv=fv.copy()
    for c in CATS:Xv[c]=Xv[c].astype('category')
    lp=[]
    for s in [2026,7,42,13,99,1,256,1000,314,42424]:
        m=lgb.LGBMRegressor(random_state=s,**LGB);m.fit(X,y,categorical_feature=CATS);lp.append(m.predict(Xv))
    pl=bv*np.exp(np.mean(lp,axis=0)); print(f'  LGB×10 done [{time.time()-t0:.0f}s]',flush=True)
    Xx=X.copy();Xvx=Xv.copy()
    for c in CATS:Xx[c]=Xx[c].cat.codes;Xvx[c]=Xvx[c].cat.codes
    xp=[]
    for s in [2026,42]:
        xg=XGBRegressor(random_state=s,tree_method='hist',**XGB);xg.fit(Xx,y);xp.append(xg.predict(Xvx))
    px=bv*np.exp(np.mean(xp,axis=0)); print(f'  XGB×2 done [{time.time()-t0:.0f}s]',flush=True)
    return 0.65*pl+0.35*px,tv,fv['cv6'].values.astype(float)

raw,tv,cv=fold_full(14,13)
print(f'  raw blend Mar-2024: MAPE={mape(raw,tv):.4f}%',flush=True)
ok=np.isfinite(raw)&np.isfinite(tv)&(tv>0);r0,t0v,c0=raw[ok],tv[ok],np.nan_to_num(cv[ok],nan=np.nanmedian(cv[np.isfinite(cv)]))
def ba(p,t):
    a=np.linspace(0.95,1.02,141);return a[np.argmin([mape(p*x,t) for x in a])]
edges=np.quantile(c0,np.linspace(0,1,11))
def cb(x,e):return np.clip(np.digitize(x,e[1:-1]),0,9)
b0=cb(c0,edges);alpha_d=np.array([ba(r0[b0==d],t0v[b0==d]) if (b0==d).sum()>30 else 1.0 for d in range(10)])
mod=alpha_d/np.mean(alpha_d)
print(f'  cv-модуляция (full): {np.round(mod,4)}',flush=True)
# финал к полному sub_religious
S26=seasonal(26);PDD26=PD/S26[mon][None,:];fv26,_,_,_=build(26,S26,PDD26)
cv26=np.nan_to_num(fv26['cv6'].values.astype(float),nan=np.nanmedian(c0))
bm=cb(cv26,np.quantile(cv26,np.linspace(0,1,11)))
sub=pd.read_csv('/home/lexeler/test-next-stage/sub_religious.csv').sort_values('new_id').reset_index(drop=True)
am=0.985*mod[bm]; sub['rto']=sub['rto'].values*am
sub.to_csv('/home/lexeler/test-next-stage/solution_2/candidates/test_cvcal_full.csv',index=False)
sub.to_csv('/home/lexeler/Downloads/test8.csv',index=False)
b=pd.read_csv('/home/lexeler/Downloads/test_107.csv').sort_values('new_id').reset_index(drop=True)
print(f'  ФИНАЛ: corr с test_107={np.corrcoef(sub.rto,b.rto)[0,1]:.5f}  alpha {am.min():.4f}..{am.max():.4f}  -> Downloads/test8.csv',flush=True)
print(f'total {time.time()-t0:.0f}s',flush=True)
