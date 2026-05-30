"""Per-store calibration via causal-fold residuals.
For each store: collect residuals (actual/predicted) across multiple causal folds,
average -> per-store bias multiplier. Apply to March-2025 prediction."""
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
yr  = np.array([(c+base) // 12 for c in piv.columns])
STAT={'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный',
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
BEH={'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке',
     'cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
PD = M / DAYS[None,:T]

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

LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,
    reg_lambda=3.0,verbose=-1,n_jobs=-1)

def build(ti,S,PDD):
    f=pd.DataFrame(index=range(n))
    mt=(ti+base)%12
    L=lambda k: PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last_pd=PD[:,ti-1]
    base_pred=(last_pd/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2);f['tr_1_3']=L(1)/L(3);f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7);f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1)
    rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0)
    rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=L(1)/rec3;f['last_over_rec6']=L(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(L(1))
    f['s_mt']=S[mt];f['s_ratio']=S[mt]/S[(ti-1+base)%12]
    f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    for k in BEH:
        b=BP[k]
        b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan)
        b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan)
        b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan)
        b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1;f[k+'_chg']=b1-b2;f[k+'_chg3']=b1-b3;f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None
    ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio
CATS=['tgt_month']+CATS_ST

def run(pred_ti,train_max,seeds=(2026,7)):
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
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

# Collect per-store residuals on multiple causal folds
folds = [(14,13,'Mar-2024'),(21,20,'Oct-2024'),(22,21,'Nov-2024'),(23,22,'Dec-2024'),(25,24,'Feb-2025')]
residuals = {}
for pti, tmax, lab in folds:
    p, tv = run(pti, tmax)
    r = tv / p  # actual / predicted = optimal multiplier per store
    residuals[lab] = r
    print(f'{lab}: median(act/pred)={np.median(r):.4f}  IQR=[{np.percentile(r,25):.4f}, {np.percentile(r,75):.4f}]  [{time.time()-t0:.0f}s]', flush=True)

# Average residual per store across all causal folds
R = np.stack([residuals[lab] for lab,_,_ in [(l,p,t) for p,t,l in folds]])
print('residual matrix shape:', R.shape)
# Geometric mean per store (log-average then exp)
logR = np.log(R)
per_store_bias = np.exp(np.median(logR, axis=0))  # median for robustness
print(f'per_store_bias: median={np.median(per_store_bias):.4f}  IQR=[{np.percentile(per_store_bias,25):.4f}, {np.percentile(per_store_bias,75):.4f}]')
print(f'  spread: 5%={np.percentile(per_store_bias,5):.3f}, 95%={np.percentile(per_store_bias,95):.3f}')

# Persistence check: corr of bias across folds
print('\nfold-to-fold residual correlation:')
labs = [l for _,_,l in folds]
for i in range(len(labs)):
    for j in range(i+1, len(labs)):
        c = np.corrcoef(np.log(residuals[labs[i]]), np.log(residuals[labs[j]]))[0,1]
        print(f'  {labs[i]} vs {labs[j]}: corr={c:+.3f}')

# Apply per-store bias to March-2025 prediction
print('\n=== applying per-store bias to March-2025 ===', flush=True)
sub = pd.read_csv('/home/lexeler/test-next-stage/sub_ensemble.csv').sort_values('new_id').reset_index(drop=True)
assert (sub['new_id'].values == stores).all()
# Apply with shrinkage (avoid overfitting noise)
for shrink in [1.0, 0.7, 0.5, 0.3]:
    bias_shrunk = np.exp(shrink * np.log(per_store_bias))
    # Combine with global 0.98 already in sub_ensemble? sub_ensemble is the RAW prediction.
    # The leaderboard-tuned best was sub_ensemble × 0.98 = 90.72.
    # Apply per-store bias on top.
    p = sub.copy()
    p['rto'] = p['rto'].values * 0.98 * bias_shrunk
    out = f'/home/lexeler/Downloads/test_per_store_s{int(shrink*10):02d}.csv'
    p.to_csv(out, index=False)
    print(f'  shrink={shrink}: median_mult={np.median(0.98*bias_shrunk):.4f}, range=[{np.percentile(0.98*bias_shrunk,5):.3f}, {np.percentile(0.98*bias_shrunk,95):.3f}] -> {out}')
print(f'total {time.time()-t0:.0f}s')
