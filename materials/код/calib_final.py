"""MAPE-calibration of the pd_mean1 + LGBM model; produce the final calibrated submission."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb

np.random.seed(2026)
t0 = time.time()
train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])

STAT = {'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный',
        'area':'Торговая площадь, категориальный','region':'Регион',
        'population':'Численность населения','households':'Количество домохозяйств',
        'traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час',
        'marketplaces':'Маркетплейсы, доставки, постаматы (100 м)',
        'medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)',
        'stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)',
        'pyaterochki':'Пятерочки (500 м)','cash':'Количество касс',
        'alcohol':'Флаг алкогольной лицензии'}
st = train.sort_values('mi').groupby('new_id').last()
stat = pd.DataFrame({k: st[v].values for k,v in STAT.items()}, index=st.index).reindex(piv.index)
CATS_ST = ['open_age','area','region']

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
PD = M / DAYS[None,:T]
def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

def seasonal(ti):
    S=np.ones(12)
    for m in range(12):
        rr=[]
        for y in sorted(set(yr)):
            yc=[j for j in range(T) if yr[j]==y and j<ti]
            if len(yc)<12: continue
            mc=[j for j in yc if mon[j]==m]
            if not mc: continue
            rr.append(PD[:,mc[0]]/PD[:,yc].mean(axis=1))
        if rr: S[m]=np.median(np.concatenate(rr))
    return S/np.exp(np.mean(np.log(S)))

LGB=dict(objective='regression_l1',num_leaves=31,learning_rate=0.02,feature_fraction=0.7,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=200,n_estimators=900,
    reg_lambda=5.0,verbose=-1,n_jobs=-1)

def build(ti,S,PDD):
    f=pd.DataFrame(index=range(n))
    mt=(ti+base)%12
    L=lambda k: PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last_pd=PD[:,ti-1]
    base_pred=(last_pd/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2); f['tr_1_3']=L(1)/L(3); f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7); f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1)
    rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0)
    rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=L(1)/rec3; f['last_over_rec6']=L(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(L(1))
    f['s_mt']=S[mt]; f['s_ratio']=S[mt]/S[(ti-1+base)%12]
    f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None
    ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio
CATS=['tgt_month']+CATS_ST

def run(pred_ti,train_max,seeds=(2026,7,42)):
    S=seasonal(pred_ti); PDD=PD/S[mon][None,:]
    Xs=[];ys=[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD)
        ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
        Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')
    pr=[]
    for s in seeds:
        m=lgb.LGBMRegressor(random_state=s,**LGB); m.fit(X,y,categorical_feature=CATS)
        pr.append(m.predict(Xv))
    return bv*np.exp(np.mean(pr,axis=0)), tv

def best_alpha(p,t):
    grid=np.arange(0.90,1.1001,0.0025)
    es=[mape(a*p,t) for a in grid]
    i=int(np.argmin(es)); return grid[i],es[i]

print('=== MAPE CALIBRATION across causal folds ===',flush=True)
folds=[(14,'Mar-2024',13),(22,'Nov-2024',21),(23,'Dec-2024',22),(25,'Feb-2025',24)]
alphas=[]
for pti,lab,tmax in folds:
    p,t=run(pti,tmax)
    a,ea=best_alpha(p,t)
    m1=mape(p,t)
    alphas.append(a)
    print(f'  {lab}: MAPE@a=1 {m1:.3f}% ({score(m1):.2f}) | a*={a:.4f} MAPE {ea:.3f}% ({score(ea):.2f}) '
          f'| median(pred/true)={np.median(p/t):.4f}  [{time.time()-t0:.0f}s]',flush=True)

a_use=float(np.median(alphas))
print(f'\nchosen alpha = median of folds = {a_use:.4f}',flush=True)
# robustness: apply a_use to every fold
tot=[]
for pti,lab,tmax in folds:
    pass
print('apply chosen alpha to each fold:')
for (pti,lab,tmax) in folds:
    p,t=run(pti,tmax)
    m0=mape(p,t); mc=mape(a_use*p,t)
    print(f'  {lab}: {m0:.3f}% ({score(m0):.2f}) -> {mc:.3f}% ({score(mc):.2f})')

print('\n=== FINAL March-2025 (calibrated) ===',flush=True)
pf,_=run(26,25)
pf_cal=pf*a_use
sub=pd.DataFrame({'new_id':stores,'rto':pf_cal}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/submission_final.csv',index=False)
print(f'wrote submission_final.csv  alpha={a_use:.4f}  rows={len(sub)}')
print(f'rto: min={sub.rto.min():.0f} median={sub.rto.median():.0f} max={sub.rto.max():.0f}')
print(f'mean(pred/Feb25)={np.mean(pf_cal/M[:,25]):.4f}   total {time.time()-t0:.0f}s')
