"""Heavy ensemble + calendar + CPI features.

New features added:
  work_days_target    — рабочих дней в целевом месяце (производственный календарь РФ)
  work_days_ratio     — work_days_target / work_days_prev
  weekend_days_target — выходных дней в целевом месяце
  holiday_weight_t    — суммарный «вес» праздников (8 марта = 1.0, ост. меньше)
  cpi_lag1            — MoM CPI лагом 1 (зашитые значения 2023-2025)
  cpi_lag2            — MoM CPI лагом 2
  cpi_lag3_avg        — среднее CPI MoM за последние 3 месяца
  cpi_yoy             — YoY CPI на прошлый месяц
  rto_per_workday_t-1 — РТО(t-1) / work_days(t-1)

Backtest на Mar-2024 + финал March-2025.
"""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb
from xgboost import XGBRegressor

np.random.seed(2026)
t0 = time.time()

# --- Helper: Russian production calendar (working days per month) ---
# Источник: Минтруд РФ, производственный календарь 2023/2024/2025
# Format: (year, month_1_based) -> working_days
WORKDAYS = {
    (2023, 1): 17, (2023, 2): 18, (2023, 3): 22, (2023, 4): 20, (2023, 5): 20, (2023, 6): 21,
    (2023, 7): 21, (2023, 8): 23, (2023, 9): 21, (2023, 10): 22, (2023, 11): 21, (2023, 12): 21,
    (2024, 1): 17, (2024, 2): 20, (2024, 3): 20, (2024, 4): 21, (2024, 5): 20, (2024, 6): 19,
    (2024, 7): 23, (2024, 8): 22, (2024, 9): 21, (2024, 10): 23, (2024, 11): 21, (2024, 12): 21,
    (2025, 1): 17, (2025, 2): 20, (2025, 3): 21, (2025, 4): 22, (2025, 5): 18, (2025, 6): 19,
}
WEEKEND_AND_HOLIDAY_DAYS = {(y,m): calendar.monthrange(y,m)[1] - WORKDAYS[(y,m)] for (y,m) in WORKDAYS}

# Holiday weight: какой «вес» праздничный месяц имеет для FMCG ритейла
# Это эвристика — для марта высокий вес из-за 8 марта (масса закупок цветов/сладостей/еды),
# для декабря — из-за НГ, для мая — из-за майских праздников и т.п.
HOLIDAY_WEIGHT = {1: 1.5, 2: 0.5, 3: 1.0, 4: 0.4, 5: 1.2, 6: 0.4,
                  7: 0.3, 8: 0.3, 9: 0.3, 10: 0.3, 11: 0.5, 12: 1.5}

# --- Hardcoded Russian CPI MoM (% to previous month), source Rosstat aggregate ---
# Эти значения известны на момент решения (Mar 2025+1 = Apr 2025+ публикация).
# Для предсказания месяца T используем только CPI за месяцы < T (без look-ahead).
CPI_MOM = {
    (2023,1): 0.84, (2023,2): 0.46, (2023,3): 0.37, (2023,4): 0.38, (2023,5): 0.31, (2023,6): 0.37,
    (2023,7): 0.63, (2023,8): 0.28, (2023,9): 0.87, (2023,10): 0.83, (2023,11): 1.11, (2023,12): 0.73,
    (2024,1): 0.86, (2024,2): 0.68, (2024,3): 0.39, (2024,4): 0.50, (2024,5): 0.74, (2024,6): 0.64,
    (2024,7): 1.14, (2024,8): 0.20, (2024,9): 0.48, (2024,10): 0.75, (2024,11): 1.43, (2024,12): 1.32,
    (2025,1): 1.23, (2025,2): 0.81,
}

def cpi_at(year, month):
    return CPI_MOM.get((year, month), 0.0)

def cpi_yoy_at(year, month):
    """Approx YoY = sum of MoM over 12 months ending at (year, month)."""
    s = 0
    for k in range(12):
        m = month - k
        y = year
        while m <= 0:
            m += 12
            y -= 1
        s += cpi_at(y, m)
    return s

# --- Load data ---
train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])  # 0..11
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
def work_days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return WORKDAYS.get((y,m), days_of(mi)*5/7)
DAYS=np.array([days_of(j) for j in range(T+3)])
WDAYS=np.array([work_days_of(j) for j in range(T+3)])
PD=M/DAYS[None,:T]
PD_WD=M/WDAYS[None,:T]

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
    mt=(ti+base)%12  # 0..11
    target_year = (ti + base) // 12
    target_month_1based = mt + 1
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

    # === NEW: calendar features ===
    f['work_days_target']  = WDAYS[ti]
    f['work_days_ratio']   = WDAYS[ti] / WDAYS[ti-1]
    f['weekend_days_target'] = DAYS[ti] - WDAYS[ti]
    f['holiday_weight']    = HOLIDAY_WEIGHT.get(target_month_1based, 0.3)
    f['rto_per_wd_l1']     = PD_WD[:, ti-1]

    # === NEW: CPI features ===
    # CPI на (target_year, target_month_1based - 1) = inflation предыдущего месяца
    prev_year = target_year
    prev_month = target_month_1based - 1
    if prev_month < 1:
        prev_year -= 1
        prev_month = 12
    f['cpi_lag1']     = cpi_at(prev_year, prev_month)
    # CPI на месяц назад от lag1
    prev2_year = prev_year
    prev2_month = prev_month - 1
    if prev2_month < 1:
        prev2_year -= 1
        prev2_month = 12
    f['cpi_lag2']     = cpi_at(prev2_year, prev2_month)
    # 3-month average CPI MoM
    s3 = 0; cnt = 0
    for k in range(1, 4):
        y, m = target_year, target_month_1based - k
        while m < 1: m += 12; y -= 1
        s3 += cpi_at(y, m); cnt += 1
    f['cpi_recent_avg'] = s3 / cnt
    # YoY CPI на prev_month
    f['cpi_yoy_lag1']   = cpi_yoy_at(prev_year, prev_month)
    # acceleration: lag1 - lag2
    f['cpi_accel']      = f['cpi_lag1'] - f['cpi_lag2']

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
    print(f'  train rows: {len(X):,}, features: {X.shape[1]}', flush=True)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')

    out={}
    lgb_preds=[]
    for s in [2026, 7, 42, 13, 99, 1, 256, 1000, 314, 42424]:
        m=lgb.LGBMRegressor(random_state=s,**LGB)
        m.fit(X,y,categorical_feature=CATS)
        lgb_preds.append(m.predict(Xv))
    out['LGB10']=bv*np.exp(np.mean(lgb_preds,axis=0))
    print(f'  LGB×10 done [{time.time()-t0:.0f}s]', flush=True)

    # Feature importance from first model — посмотрим, использует ли модель новые фичи
    if 'first_model' not in fold_predict.__dict__:
        fold_predict.first_model = m
        imp = pd.DataFrame({'feat': X.columns, 'imp': m.feature_importances_}).sort_values('imp', ascending=False)
        print('  Top-20 feature importance:', flush=True)
        for _, row in imp.head(20).iterrows():
            print(f'    {row["feat"]:<22} {row["imp"]:>6}', flush=True)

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

# Mar-2024 backtest
preds_mar, tv_mar = fold_predict(14, 13, 'Mar-2024 backtest')
for k,p in preds_mar.items():
    print(f'  {k}: MAPE={mape(p,tv_mar):.4f}%  score={score(mape(p,tv_mar)):.2f}', flush=True)
blend_mar = 0.65*preds_mar['LGB10'] + 0.35*preds_mar['XGB2']
print(f'  BLEND (0.65/0.35): MAPE={mape(blend_mar,tv_mar):.4f}%  score={score(mape(blend_mar,tv_mar)):.2f}', flush=True)
print(f'  (baseline без новых фич: blend MAPE 3.659%, LGB10 3.658%, XGB2 3.805%)', flush=True)
print()

# Final March-2025
preds_final, _ = fold_predict(26, 25, 'FINAL March-2025')
final = 0.65*preds_final['LGB10'] + 0.35*preds_final['XGB2']
sub = pd.DataFrame({'new_id':stores, 'rto':final}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_calcpi.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto']*0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_48.csv', index=False)
print(f'wrote sub_calcpi.csv (raw) and ~/Downloads/test_48.csv (×0.985)', flush=True)
print(f'mean(pred/Feb25) = {np.mean(final/M[:,25]):.4f}  total {time.time()-t0:.0f}s', flush=True)
