"""Heavy ensemble (LGB×10 + XGB×2) with IQR outlier filter on training features.
Backtest Mar-2024 + generate final March-2025 prediction.
Compare against baseline (no IQR filter): Mar-2024 LGB10 MAPE = 3.658%, blend 3.66%."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb
from xgboost import XGBRegressor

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
CATS_ST=['open_age','area','region']
BEH={'promo':'Среднее количество промо товаров в чеке',
     'items':'Среднее количество товаров в чеке',
     'cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS=np.array([days_of(j) for j in range(T+3)])
PD=M/DAYS[None,:T]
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
    f['last_over_rec3']=L(1)/rec3
    f['last_over_rec6']=L(1)/rec6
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

LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,
    reg_lambda=3.0,verbose=-1,n_jobs=-1)
XGB=dict(objective='reg:absoluteerror',max_depth=7,learning_rate=0.03,n_estimators=1200,
        reg_lambda=3.0,subsample=0.8,colsample_bytree=0.7,verbosity=0,n_jobs=-1)

# --- IQR filter as user proposed ---
COLS_IQR = ['log_level', 'cv6', 'last_over_rec3', 'last_over_rec6', 'rec3_over_rec12']
def apply_iqr_filter(X, y, mult=3.0, verbose=True):
    X_clean = X.copy()
    y_clean = y.copy()
    initial = len(X_clean)
    for col in COLS_IQR:
        Q1 = X_clean[col].quantile(0.25)
        Q3 = X_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - mult * IQR
        upper = Q3 + mult * IQR
        mask = (X_clean[col] >= lower) & (X_clean[col] <= upper)
        X_clean = X_clean[mask]
        y_clean = y_clean[mask.values]
    if verbose:
        print(f'  IQR filter: {initial:,} -> {len(X_clean):,}  ({100*(initial-len(X_clean))/initial:.2f}% removed)', flush=True)
    return X_clean.reset_index(drop=True), y_clean

def assemble(train_max,S,PDD):
    Xs=[];ys=[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD)
        ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
        Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    return X,y

def fold_predict(pred_ti, train_max, label):
    print(f'--- {label} (pred_ti={pred_ti}, train_max={train_max}) ---', flush=True)
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    X,y=assemble(train_max,S,PDD)
    print(f'  raw train rows: {len(X):,}', flush=True)
    X,y=apply_iqr_filter(X,y,mult=3.0)

    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')

    out={}
    # LGB ×10 seeds
    lgb_preds=[]
    for s in [2026, 7, 42, 13, 99, 1, 256, 1000, 314, 42424]:
        m=lgb.LGBMRegressor(random_state=s,**LGB)
        m.fit(X,y,categorical_feature=CATS)
        lgb_preds.append(m.predict(Xv))
    out['LGB10']=bv*np.exp(np.mean(lgb_preds,axis=0))
    print(f'  LGB×10 done [{time.time()-t0:.0f}s]', flush=True)

    # XGB ×2 seeds (cats need encoding)
    Xx=X.copy();Xvx=Xv.copy()
    for c in CATS:
        Xx[c]=Xx[c].cat.codes
        Xvx[c]=Xvx[c].cat.codes
    xgb_preds=[]
    for s in [2026, 42]:
        xg=XGBRegressor(random_state=s, tree_method='hist',**XGB)
        xg.fit(Xx,y)
        xgb_preds.append(xg.predict(Xvx))
    out['XGB2']=bv*np.exp(np.mean(xgb_preds,axis=0))
    print(f'  XGB×2 done [{time.time()-t0:.0f}s]', flush=True)

    out['BASE']=bv
    return out, tv

# --- Mar-2024 backtest ---
preds_mar, tv_mar = fold_predict(14, 13, 'Mar-2024 backtest')
for k,p in preds_mar.items():
    print(f'  {k}: MAPE={mape(p,tv_mar):.4f}%  score={score(mape(p,tv_mar)):.2f}', flush=True)

# Blend 0.65 LGB + 0.35 XGB (same weights as baseline heavy)
blend_mar = 0.65*preds_mar['LGB10'] + 0.35*preds_mar['XGB2']
print(f'  BLEND (0.65/0.35): MAPE={mape(blend_mar,tv_mar):.4f}%  score={score(mape(blend_mar,tv_mar)):.2f}', flush=True)
print(f'  (baseline без IQR: blend MAPE 3.659%, LGB10 3.658%, XGB2 3.805%)', flush=True)
print()

# --- Final March-2025 ---
preds_final, _ = fold_predict(26, 25, 'FINAL March-2025')

# Apply same blend
final = 0.65*preds_final['LGB10'] + 0.35*preds_final['XGB2']

sub = pd.DataFrame({'new_id':stores, 'rto':final}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_iqr.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto']*0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_40.csv', index=False)
print(f'wrote sub_iqr.csv (raw) and ~/Downloads/test_40.csv (×0.985)', flush=True)
print(f'mean(pred/Feb25) = {np.mean(final/M[:,25]):.4f}  total {time.time()-t0:.0f}s', flush=True)
