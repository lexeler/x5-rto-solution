"""КОМБО эксперимент: KNN cross-store + time-weighted training + lag 12 + diverse hyperparameters.
+ религиозный календарь + базовый calendar + CPI (всё что уже доказано работает).
Цель: пробить LB 91+.
"""
import pandas as pd, numpy as np, calendar, time
from datetime import date, timedelta
import lightgbm as lgb
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

np.random.seed(2026)
t0 = time.time()

# ===== Religious + Calendar + CPI dictionaries =====
LENT = {
    2023: (date(2023, 2, 27), date(2023, 4, 15)),
    2024: (date(2024, 3, 18), date(2024, 5, 4)),
    2025: (date(2025, 3, 3),  date(2025, 4, 19)),
}
MASLENITSA = {
    2023: (date(2023, 2, 20), date(2023, 2, 26)),
    2024: (date(2024, 3, 11), date(2024, 3, 17)),
    2025: (date(2025, 2, 24), date(2025, 3, 2)),
}
EASTER = {2023: date(2023, 4, 16), 2024: date(2024, 5, 5), 2025: date(2025, 4, 20)}

def lent_days_overlap(target_year, target_month_1based):
    if target_year not in LENT: return 0
    lent_start, lent_end = LENT[target_year]
    month_start = date(target_year, target_month_1based, 1)
    last_day = calendar.monthrange(target_year, target_month_1based)[1]
    month_end = date(target_year, target_month_1based, last_day)
    overlap_start = max(lent_start, month_start)
    overlap_end = min(lent_end, month_end)
    if overlap_end < overlap_start: return 0
    return (overlap_end - overlap_start).days + 1

def maslenitsa_days_overlap(target_year, target_month_1based):
    if target_year not in MASLENITSA: return 0
    ms_start, ms_end = MASLENITSA[target_year]
    month_start = date(target_year, target_month_1based, 1)
    last_day = calendar.monthrange(target_year, target_month_1based)[1]
    month_end = date(target_year, target_month_1based, last_day)
    overlap_start = max(ms_start, month_start)
    overlap_end = min(ms_end, month_end)
    if overlap_end < overlap_start: return 0
    return (overlap_end - overlap_start).days + 1

def days_to_easter(target_year, target_month_1based):
    if target_year not in EASTER: return 999
    last_day = calendar.monthrange(target_year, target_month_1based)[1]
    mid_day = last_day // 2
    mid_date = date(target_year, target_month_1based, mid_day)
    return (EASTER[target_year] - mid_date).days

WORKDAYS = {
    (2023, 1): 17, (2023, 2): 18, (2023, 3): 22, (2023, 4): 20, (2023, 5): 20, (2023, 6): 21,
    (2023, 7): 21, (2023, 8): 23, (2023, 9): 21, (2023, 10): 22, (2023, 11): 21, (2023, 12): 21,
    (2024, 1): 17, (2024, 2): 20, (2024, 3): 20, (2024, 4): 21, (2024, 5): 20, (2024, 6): 19,
    (2024, 7): 23, (2024, 8): 22, (2024, 9): 21, (2024, 10): 23, (2024, 11): 21, (2024, 12): 21,
    (2025, 1): 17, (2025, 2): 20, (2025, 3): 21, (2025, 4): 22, (2025, 5): 18, (2025, 6): 19,
}
CPI_MOM = {
    (2023,1): 0.84, (2023,2): 0.46, (2023,3): 0.37, (2023,4): 0.38, (2023,5): 0.31, (2023,6): 0.37,
    (2023,7): 0.63, (2023,8): 0.28, (2023,9): 0.87, (2023,10): 0.83, (2023,11): 1.11, (2023,12): 0.73,
    (2024,1): 0.86, (2024,2): 0.68, (2024,3): 0.39, (2024,4): 0.50, (2024,5): 0.74, (2024,6): 0.64,
    (2024,7): 1.14, (2024,8): 0.20, (2024,9): 0.48, (2024,10): 0.75, (2024,11): 1.43, (2024,12): 1.32,
    (2025,1): 1.23, (2025,2): 0.81,
}
def cpi_at(y,m): return CPI_MOM.get((y,m), 0.0)

# ===== Load data =====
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

STAT_NUM_FEATS = ['population','households','traffic_ped','traffic_auto','marketplaces','medical',
                   'schools','stops','groceries','pyaterochki','cash','work_hours']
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
def work_days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return WORKDAYS.get((y,m), days_of(mi)*5/7)
DAYS=np.array([days_of(j) for j in range(T+3)])
WDAYS=np.array([work_days_of(j) for j in range(T+3)])
PD=M/DAYS[None,:T]
def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

# ===== IDEA A: Compute KNN cross-store features (precompute once) =====
print(f'[{time.time()-t0:.0f}s] Computing KNN cross-store features...', flush=True)
X_static_num = stat[STAT_NUM_FEATS].values.astype(float)
# Handle NaN
X_static_num = np.nan_to_num(X_static_num, nan=0)
scaler = StandardScaler()
X_static_norm = scaler.fit_transform(X_static_num)

K = 10
nbrs = NearestNeighbors(n_neighbors=K+1, n_jobs=-1).fit(X_static_norm)
_, knn_indices = nbrs.kneighbors(X_static_norm)
knn_indices = knn_indices[:, 1:]  # exclude self
print(f'  KNN ready: {knn_indices.shape} (K={K})', flush=True)

def knn_features_at_time(ti, S):
    """Среднее по K соседям: log(PD[t-1]), PD[t-1]/PD[t-13], cv6"""
    if ti < 1: return None, None, None
    PDD = PD / S[mon][None, :]
    # Per-store base features at ti-1
    log_pd_l1 = np.log(np.maximum(PD[:, ti-1], 1))
    pd_l1 = PD[:, ti-1]
    pd_l13 = PD[:, ti-13] if ti-13 >= 0 else np.full(n, np.nan)
    with np.errstate(all='ignore'):
        yoy_l1_13 = pd_l1 / pd_l13
    cv6 = np.nanstd(np.c_[[PD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan) for k in range(1, 7)]], axis=0) / \
          np.nanmean(np.c_[[PD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan) for k in range(1, 7)]], axis=0)

    # For each store, take mean over its K neighbors
    knn_log_pd  = log_pd_l1[knn_indices].mean(axis=1)
    knn_yoy     = np.nanmean(yoy_l1_13[knn_indices], axis=1)
    knn_cv6     = np.nanmean(cv6[knn_indices], axis=1)
    return knn_log_pd, knn_yoy, knn_cv6

# ===== Seasonal =====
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
    target_year = (ti + base) // 12
    target_month = mt + 1
    L=lambda k: PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last_pd=PD[:,ti-1]
    base_pred=(last_pd/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2);f['tr_1_3']=L(1)/L(3);f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7);f['tr_1_13']=L(1)/L(13)
    # IDEA C: Lag 12 (true YoY same-month)
    f['tr_1_12']=L(1)/L(12) if ti-12 >= 0 else np.nan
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

    # IDEA E: slope/acceleration
    last6_log = np.log(np.maximum(np.c_[[L(k) for k in range(1,7)]].T, 1))  # (n, 6)
    # Slope: simple linear regression coefficient
    x_lin = np.arange(6).reshape(1, -1)
    slope_6m = ((last6_log - last6_log.mean(axis=1, keepdims=True)) * (x_lin - x_lin.mean())).sum(axis=1) / ((x_lin - x_lin.mean())**2).sum()
    f['slope_6m'] = slope_6m

    # IDEA A: KNN cross-store features (precomputed-style via current ti)
    knn_log_pd, knn_yoy, knn_cv6 = knn_features_at_time(ti, S)
    f['knn_log_pd_l1'] = knn_log_pd
    f['knn_yoy_l1_13'] = knn_yoy
    f['knn_cv6']       = knn_cv6
    f['my_vs_knn_log'] = f['log_level'] - f['knn_log_pd_l1']  # как магазин относительно соседей
    f['my_vs_knn_yoy'] = f['tr_1_13'] - f['knn_yoy_l1_13']

    # Calendar
    f['work_days_target']  = WDAYS[ti]
    f['work_days_ratio']   = WDAYS[ti] / WDAYS[ti-1]
    f['weekend_days_target']= DAYS[ti] - WDAYS[ti]

    # CPI
    prev_year, prev_month = target_year, target_month - 1
    if prev_month < 1: prev_year -= 1; prev_month = 12
    f['cpi_lag1']   = cpi_at(prev_year, prev_month)
    cpi_sum = 0
    for k in range(12):
        y, m = target_year, target_month - 1 - k
        while m < 1: m += 12; y -= 1
        cpi_sum += cpi_at(y, m)
    f['cpi_yoy'] = cpi_sum

    # Religious
    f['lent_days']      = lent_days_overlap(target_year, target_month)
    f['lent_fraction']  = f['lent_days'] / DAYS[ti]
    f['maslenitsa_days']= maslenitsa_days_overlap(target_year, target_month)
    f['days_to_easter'] = days_to_easter(target_year, target_month)
    prev_year2, prev_month2 = target_year, target_month - 1
    if prev_month2 < 1: prev_year2 -= 1; prev_month2 = 12
    f['lent_days_prev'] = lent_days_overlap(prev_year2, prev_month2)
    f['masl_days_prev'] = maslenitsa_days_overlap(prev_year2, prev_month2)

    # Behavioral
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

# IDEA D: Diverse hyperparameter sets
LGB_CONFIGS = [
    # (name, params, seeds)
    ('LGB_default', dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,
        bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,
        reg_lambda=3.0,verbose=-1,n_jobs=-1), [2026, 7, 42, 13, 99]),
    ('LGB_slim', dict(objective='regression_l1',num_leaves=31,learning_rate=0.012,feature_fraction=0.7,
        bagging_fraction=0.8,bagging_freq=1,min_child_samples=60,n_estimators=1800,
        reg_lambda=2.0,verbose=-1,n_jobs=-1), [2026, 42]),
    ('LGB_chunky', dict(objective='regression_l1',num_leaves=127,learning_rate=0.02,feature_fraction=0.55,
        bagging_fraction=0.75,bagging_freq=1,min_child_samples=200,n_estimators=1200,
        reg_lambda=5.0,verbose=-1,n_jobs=-1), [2026, 42]),
]
XGB=dict(objective='reg:absoluteerror',max_depth=7,learning_rate=0.03,n_estimators=1200,
        reg_lambda=3.0,subsample=0.8,colsample_bytree=0.7,verbosity=0,n_jobs=-1)

def assemble(train_max,S,PDD):
    Xs=[];ys=[];ws=[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD)
        ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
        Xs.append(f[ok])
        ys.append(np.log(r[ok]))
        # IDEA B: Time-weighted: recent transitions get more weight
        age = (train_max + 1) - ti  # months ago
        weight = np.exp(-age / 12.0)  # half-life 12 months
        ws.append(np.full(ok.sum(), weight))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys);w=np.concatenate(ws)
    return X,y,w

def fold_predict(pred_ti, train_max, label):
    print(f'--- {label} ---', flush=True)
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    X,y,sample_w=assemble(train_max,S,PDD)
    print(f'  train rows: {len(X):,}, features: {X.shape[1]}', flush=True)
    print(f'  sample weight range: {sample_w.min():.3f}..{sample_w.max():.3f}', flush=True)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')

    all_preds = []
    for cfg_name, cfg_params, seeds in LGB_CONFIGS:
        for s in seeds:
            m=lgb.LGBMRegressor(random_state=s,**cfg_params)
            m.fit(X,y, sample_weight=sample_w, categorical_feature=CATS)
            all_preds.append(m.predict(Xv))
        print(f'  {cfg_name} ({len(seeds)} seeds) done [{time.time()-t0:.0f}s]', flush=True)
    out = {'LGB_ALL': bv*np.exp(np.mean(all_preds,axis=0))}

    # XGB
    Xx=X.copy();Xvx=Xv.copy()
    for c in CATS:
        Xx[c]=Xx[c].cat.codes
        Xvx[c]=Xvx[c].cat.codes
    xgb_preds=[]
    for s in [2026, 42]:
        xg=XGBRegressor(random_state=s, tree_method='hist',**XGB)
        xg.fit(Xx, y, sample_weight=sample_w)
        xgb_preds.append(xg.predict(Xvx))
    out['XGB2']=bv*np.exp(np.mean(xgb_preds,axis=0))
    print(f'  XGB×2 done [{time.time()-t0:.0f}s]', flush=True)
    out['BASE']=bv
    return out, tv

# Backtest
preds_mar, tv_mar = fold_predict(14, 13, 'Mar-2024 backtest')
for k,p in preds_mar.items():
    print(f'  {k}: MAPE={mape(p,tv_mar):.4f}%  score={score(mape(p,tv_mar)):.2f}', flush=True)
blend_mar = 0.65*preds_mar['LGB_ALL'] + 0.35*preds_mar['XGB2']
print(f'  BLEND (0.65/0.35): MAPE={mape(blend_mar,tv_mar):.4f}%  score={score(mape(blend_mar,tv_mar)):.2f}', flush=True)
print(f'  baselines: heavy=3.659, calcpi=3.5734, religious=3.5601', flush=True)
print()

# Final
preds_final, _ = fold_predict(26, 25, 'FINAL March-2025')
final = 0.65*preds_final['LGB_ALL'] + 0.35*preds_final['XGB2']
sub = pd.DataFrame({'new_id':stores, 'rto':final}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_combo.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto']*0.985
sub_cal.to_csv('/home/lexeler/test-next-stage/candidates/test_117.csv', index=False)
print(f'wrote sub_combo.csv (raw) and candidates/test_117.csv (×0.985)', flush=True)
print(f'mean(pred/Feb25) = {np.mean(final/M[:,25]):.4f}  total {time.time()-t0:.0f}s', flush=True)
