"""Финальный пуш: cv-калибровка полного sub_religious + тест 2 новых фичей на бэктесте."""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor
np.random.seed(2026); t0=time.time()
exec(open('/home/lexeler/test-next-stage/analysis/exp_calib_test.py').read().split('# ---- бэктест')[0])  # переиспользуем данные+build из calib

def extra(ti,S,PDD,f):
    L=lambda k:PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    with np.errstate(all='ignore'):
        f['mom_accel']=(L(1)/L(2))/(L(3)/L(4))      # ускорение моментума
        f['cv_x_size']=f['cv6'].values*f['log_level'].values  # волатильность×размер
    return f

def fold(pred_ti,train_max,add):
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    Xs,ys=[],[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD)
        if add: f=extra(ti,S,PDD,f)
        ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp);Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    for c in CATS:X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD)
    if add: fv=extra(pred_ti,S,PDD,fv)
    Xv=fv.copy()
    for c in CATS:Xv[c]=Xv[c].astype('category')
    lp=[]
    for s in [2026,7,42,13,99]:
        m=lgb.LGBMRegressor(random_state=s,**LGB);m.fit(X,y,categorical_feature=CATS);lp.append(m.predict(Xv))
    pl=bv*np.exp(np.mean(lp,axis=0))
    Xx=X.copy();Xvx=Xv.copy()
    for c in CATS:Xx[c]=Xx[c].cat.codes;Xvx[c]=Xvx[c].cat.codes
    xg=XGBRegressor(random_state=2026,tree_method='hist',**XGB);xg.fit(Xx,y);px=bv*np.exp(xg.predict(Xvx))
    return 0.65*pl+0.35*px,tv,fv['cv6'].values.astype(float)

print('=== тест 2 новых фичей на бэктесте Mar-2024 (LGB5+XGB1) ===',flush=True)
raw0,tv,cv=fold(14,13,False); print(f'  53 фичи:        MAPE={mape(raw0,tv):.4f}%  [{time.time()-t0:.0f}s]',flush=True)
raw1,_,_=fold(14,13,True);    print(f'  55 (+mom_accel,+cv*size): MAPE={mape(raw1,tv):.4f}%  дельта {mape(raw1,tv)-mape(raw0,tv):+.4f}',flush=True)

# cv-дециль α на 53-фичевом бэктесте
ok=np.isfinite(raw0)&np.isfinite(tv)&(tv>0);r0,t0v,c0=raw0[ok],tv[ok],np.nan_to_num(cv[ok],nan=np.nanmedian(cv[np.isfinite(cv)]))
def ba(p,t):
    a=np.linspace(0.95,1.02,141);return a[np.argmin([mape(p*x,t) for x in a])]
edges=np.quantile(c0,np.linspace(0,1,11))
def cb(x,e):return np.clip(np.digitize(x,e[1:-1]),0,9)
b0=cb(c0,edges);alpha_d=np.array([ba(r0[b0==d],t0v[b0==d]) if (b0==d).sum()>30 else 1.0 for d in range(10)])
mod=alpha_d/np.mean(alpha_d)   # модуляция вокруг среднего (на март якорь 0.985)
print(f'  cv-дециль модуляция (factor): {np.round(mod,4)}',flush=True)

# финал: применяем к ПОЛНОМУ sub_religious (март-2025)
S26=seasonal(26);PDD26=PD/S26[mon][None,:]
fv26,_,_,_=build(26,S26,PDD26)
cv26=np.nan_to_num(fv26['cv6'].values.astype(float),nan=np.nanmedian(c0))
edges26=np.quantile(cv26,np.linspace(0,1,11)); bm=cb(cv26,edges26)
sub=pd.read_csv('/home/lexeler/test-next-stage/sub_religious.csv').sort_values('new_id').reset_index(drop=True)
alpha_march=0.985*mod[bm]
sub['rto']=sub['rto'].values*alpha_march
import os; os.makedirs('/home/lexeler/test-next-stage/solution_2/candidates',exist_ok=True)
sub.to_csv('/home/lexeler/test-next-stage/solution_2/candidates/test_cvcal.csv',index=False)
sub.to_csv('/home/lexeler/Downloads/test8.csv',index=False)
b=pd.read_csv('/home/lexeler/Downloads/test_107.csv').sort_values('new_id').reset_index(drop=True)
print(f'  cv-калиброванный финал: corr с test_107={np.corrcoef(sub.rto,b.rto)[0,1]:.5f}  alpha от {alpha_march.min():.4f} до {alpha_march.max():.4f}',flush=True)
print(f'  -> Downloads/test8.csv + candidates/test_cvcal.csv   total {time.time()-t0:.0f}s',flush=True)
