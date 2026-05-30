"""pd_mean1 baseline + causal LGBM correction. Honest backtest + March-2025 submission."""
import pandas as pd, numpy as np, calendar, time, sys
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
region_arr = stat['region'].values
CATS_ST = ['open_age','area','region']

def days_of(mi):
    y,m = (mi+base)//12, (mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS = np.array([days_of(j) for j in range(T+2)])
PD_full = M / DAYS[None,:T]

def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

def seasonal(ti):
    S = np.ones(12)
    for m in range(12):
        rr=[]
        for y in sorted(set(yr)):
            yc=[j for j in range(T) if yr[j]==y and j<ti]
            if len(yc)<12: continue
            mc=[j for j in yc if mon[j]==m]
            if not mc: continue
            rr.append(PD_full[:,mc[0]]/PD_full[:,yc].mean(axis=1))
        if rr: S[m]=np.median(np.concatenate(rr))
    return S/np.exp(np.mean(np.log(S)))

LGB = dict(objective='regression_l1', num_leaves=31, learning_rate=0.02,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, min_child_samples=200,
    n_estimators=900, reg_lambda=5.0, verbose=-1, n_jobs=-1, random_state=2026)

def month_days(ti): return DAYS[ti] if ti < len(DAYS) else days_of(ti)

def build_one(ti, S, PDD):
    """features + base(pd_mean1) + target for predicting month ti."""
    f = pd.DataFrame(index=range(n))
    mt = (ti+base)%12
    pdd = PDD
    L = lambda k: pdd[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last = L(1)
    base_pred = last * S[mt] * month_days(ti)
    # trend / level features (scale-free on per-day deseasonalized)
    f['tr_1_2']=L(1)/L(2); f['tr_1_3']=L(1)/L(3); f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7); f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1)
    rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0)
    rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=last/rec3; f['last_over_rec6']=last/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        st6=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)
        f['cv6']=st6/rec6
    f['log_level']=np.log(last)
    f['s_mt']=S[mt]
    f['s_ratio']=S[mt]/S[(ti-1+base)%12]
    f['days_ratio']=month_days(ti)/DAYS[ti-1]
    # region-level seasonal deviation for target month
    dfr=pd.DataFrame({'region':region_arr,'sd':last})  # placeholder join key
    # static
    for k in STAT:
        f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt = M[:,ti] if ti<T else None
    ratio = (tgt/base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio

CATS = ['tgt_month']+CATS_ST

def run(pred_ti, train_max_ti):
    """Train LGBM correction causally on transitions [2, train_max_ti], predict pred_ti."""
    S = seasonal(pred_ti)
    PDD = PD_full / S[mon][None,:]
    Xs=[]; ys=[]
    for ti in range(2, train_max_ti+1):
        f,bp,tg,r = build_one(ti,S,PDD)
        ok = np.isfinite(r) & (r>0.5) & (r<2.0) & np.isfinite(bp)
        Xs.append(f[ok]); ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True); y=np.concatenate(ys)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_ = build_one(pred_ti,S,PDD)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')
    m=lgb.LGBMRegressor(**LGB)
    m.fit(X,y,categorical_feature=CATS)
    corr=m.predict(Xv)
    return bv, bv*np.exp(corr), bv*np.exp(0.5*corr), tv, m

print('=== HONEST CAUSAL BACKTEST: pd_mean1 vs +LGBM correction ===',flush=True)
for pred_ti,label,tmax in [(14,'Mar-2024',13),(22,'Nov-2024',21),(23,'Dec-2024',22),(25,'Feb-2025',24)]:
    bv,full,half,tv,m = run(pred_ti,tmax)
    print(f'  {label}:  pd_mean1={mape(bv,tv):6.3f}% ({score(mape(bv,tv)):.2f})  '
          f'+LGBM={mape(full,tv):6.3f}% ({score(mape(full,tv)):.2f})  '
          f'+LGBM*0.5={mape(half,tv):6.3f}% ({score(mape(half,tv)):.2f})   [{time.time()-t0:.0f}s]',flush=True)

print('\n=== FINAL: predict March-2025 ===',flush=True)
S=seasonal(26); PDD=PD_full/S[mon][None,:]
Xs=[];ys=[]
for ti in range(2,26):
    f,bp,tg,r=build_one(ti,S,PDD)
    ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
    Xs.append(f[ok]);ys.append(np.log(r[ok]))
X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
for c in CATS: X[c]=X[c].astype('category')
fv,bv,_,_=build_one(26,S,PDD)
Xv=fv.copy()
for c in CATS: Xv[c]=Xv[c].astype('category')
m=lgb.LGBMRegressor(**LGB); m.fit(X,y,categorical_feature=CATS)
corr=m.predict(Xv)
pred_base = bv
pred_lgbm = bv*np.exp(corr)
pred_half = bv*np.exp(0.5*corr)
for nm,arr in [('pd_mean1',pred_base),('lgbm',pred_lgbm),('lgbm_half',pred_half)]:
    sub=pd.DataFrame({'new_id':stores,'rto':arr}).sort_values('new_id')
    sub.to_csv(f'/home/lexeler/test-next-stage/sub_{nm}.csv',index=False)
    print(f'  wrote sub_{nm}.csv  mean(pred/Feb25)={np.mean(arr/M[:,25]):.4f}')
print(f'total {time.time()-t0:.0f}s')
