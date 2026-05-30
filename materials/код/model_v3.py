import pandas as pd
import numpy as np
import lightgbm as lgb
import re, time

np.random.seed(2026)
t0 = time.time()

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')

def mape(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float)
    return 100.0 * np.mean(np.abs((yp - yt) / yt))

def score(m):
    return 100.0 * ((100.0 - min(m, 100.0)) / 100.0) ** 2

train['ym'] = train['Год'] * 12 + (train['Месяц'] - 1)
base_ym = train['ym'].min()
train['mi'] = train['ym'] - base_ym

STATIC = ['Рабочие часы в день', 'Дата открытия, категориальный',
          'Торговая площадь, категориальный', 'Регион',
          'Численность населения', 'Количество домохозяйств',
          'Трафик пеший, в час', 'Трафик авто, в час',
          'Маркетплейсы, доставки, постаматы (100 м)', 'Медицинские уч. и аптеки (300 м)',
          'Школы (300 м)', 'Остановки (300 м)', 'Продуктовые магазины (500 м)',
          'Пятерочки (500 м)', 'Количество касс', 'Флаг алкогольной лицензии']

def safe(name):
    t = {'Дата открытия, категориальный': 'open_age_cat',
         'Торговая площадь, категориальный': 'area_cat', 'Регион': 'region',
         'Рабочие часы в день': 'work_hours', 'Численность населения': 'population',
         'Количество домохозяйств': 'households', 'Трафик пеший, в час': 'traffic_ped',
         'Трафик авто, в час': 'traffic_auto',
         'Маркетплейсы, доставки, постаматы (100 м)': 'marketplaces',
         'Медицинские уч. и аптеки (300 м)': 'medical', 'Школы (300 м)': 'schools',
         'Остановки (300 м)': 'stops', 'Продуктовые магазины (500 м)': 'groceries',
         'Пятерочки (500 м)': 'pyaterochki', 'Количество касс': 'cash_registers',
         'Флаг алкогольной лицензии': 'alcohol'}
    return t.get(name, re.sub(r'[^0-9a-zA-Z_]', '_', name))

piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
static_df = train.sort_values('mi').groupby('new_id').last()[STATIC]
static_df.columns = [safe(c) for c in static_df.columns]
CAT_STATIC = ['open_age_cat', 'area_cat', 'region']
for c in CAT_STATIC:
    static_df[c] = static_df[c].astype('category')
region_codes = static_df['region'].cat.codes.values

def build(ti):
    """Features, base level (=lag1), target, target-ratio for month-index ti."""
    P = piv
    def lag(k):
        return P[ti - k] if (ti - k) in P.columns else pd.Series(np.nan, index=stores)
    L = {k: lag(k) for k in [1,2,3,4,5,6,7,11,12,13,14,23,24,25]}
    f = pd.DataFrame(index=stores)
    hist = [c for c in P.columns if c < ti]
    g = lambda lst: P[[c for c in lst if c in P.columns and c < ti]]
    last3 = g([ti-1,ti-2,ti-3]); last6 = g([ti-i for i in range(1,7)])
    last12 = g([ti-i for i in range(1,13)])
    mean3 = last3.mean(axis=1); mean6 = last6.mean(axis=1); mean12 = last12.mean(axis=1)
    base = L[1]
    tgt_m = (ti + base_ym) % 12

    # scale-free features
    f['ratio_l1_l2'] = L[1]/L[2]
    f['ratio_l2_l3'] = L[2]/L[3]
    f['ratio_l1_l3'] = L[1]/L[3]
    f['ratio_l1_l12'] = L[1]/L[12]
    f['ratio_l1_l13'] = L[1]/L[13]
    f['ratio_l2_l13'] = L[2]/L[13]
    f['ratio_l2_l14'] = L[2]/L[14]
    f['ratio_l1_mean3'] = L[1]/mean3
    f['ratio_l1_mean12'] = L[1]/mean12
    f['ratio_mean3_mean12'] = mean3/mean12
    f['ratio_mean6_mean12'] = mean6/mean12
    f['ratio_l12_mean12'] = L[12]/mean12
    f['cv12'] = last12.std(axis=1)/mean12
    f['min12_ratio'] = last12.min(axis=1)/mean12
    f['max12_ratio'] = last12.max(axis=1)/mean12
    # yoy
    yoy = [P[ti-k]/P[ti-k-12] for k in [1,2,3] if (ti-k) in P.columns and (ti-k-12) in P.columns]
    f['yoy_mean'] = (sum(yoy)/len(yoy)) if yoy else np.nan
    f['yoy_l1'] = L[1]/L[13]
    f['yoy_l2'] = L[2]/L[14]
    # *** same-transition seasonal factor: RTO(same month)/RTO(prev month) from prior years ***
    sf = []
    for c in hist:
        if (c + base_ym) % 12 == tgt_m and (c-1) in P.columns and (c-1) < ti:
            sf.append(P[c]/P[c-1])
    f['same_month_sf'] = (sum(sf)/len(sf)) if sf else np.nan
    f['same_month_sf_last'] = sf[-1] if sf else np.nan
    f['n_same_month'] = len(sf)
    # seasonal index (per store) of target month
    seas = []
    for c in hist:
        if (c + base_ym) % 12 == tgt_m:
            yr = (c+base_ym)//12
            yc = [cc for cc in P.columns if (cc+base_ym)//12 == yr and cc < ti]
            if len(yc) >= 6:
                seas.append(P[c]/P[yc].mean(axis=1))
    f['seasonal_idx'] = (sum(seas)/len(seas)) if seas else np.nan
    f['log_mean12'] = np.log(mean12)
    f['log_base'] = np.log(base)
    f['tgt_month'] = pd.Categorical([tgt_m]*len(f), categories=list(range(12)))
    f = f.join(static_df)

    # region-level same-month seasonal factor (computed leak-free: only hist)
    if sf:
        store_sf = sum(sf)/len(sf)
        tmp = pd.DataFrame({'region': region_codes, 'sf': store_sf.values})
        reg_sf = tmp.groupby('region')['sf'].transform('median')
        f['region_same_month_sf'] = reg_sf.values
    else:
        f['region_same_month_sf'] = np.nan

    target = P[ti] if ti in P.columns else None
    ratio = (target/base) if target is not None else None
    return f, base, target, ratio

CATS = ['tgt_month'] + CAT_STATIC

# precompute features for all needed ti
print('building features...', flush=True)
CACHE = {}
for ti in list(range(2, 27)):
    CACHE[ti] = build(ti)
print(f'  done in {time.time()-t0:.0f}s', flush=True)

params = dict(objective='regression_l1', metric='mae', num_leaves=63,
              learning_rate=0.03, feature_fraction=0.75, bagging_fraction=0.8,
              bagging_freq=1, min_child_samples=80, n_estimators=1400,
              reg_lambda=2.0, random_state=2026, verbose=-1, n_jobs=-1)

def fit_predict(val_ti, train_tis):
    Xtr=[]; ytr=[]
    for t in train_tis:
        f, b, tg, r = CACHE[t]
        ok = tg.notna() & (b>0) & (tg>0) & r.between(0.4, 2.5)
        Xtr.append(f[ok]); ytr.append(np.log(r[ok].values))
    Xtr = pd.concat(Xtr, ignore_index=True)
    ytr = np.concatenate(ytr)
    for c in CATS: Xtr[c] = Xtr[c].astype('category')
    fv, bv, tgv, _ = CACHE[val_ti]
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr, ytr, categorical_feature=CATS)
    pred = bv.values * np.exp(m.predict(Xv))
    return m, pred, bv, tgv

print('\n=== BACKTEST: ratio model (target = RTO(t)/RTO(t-1)) ===', flush=True)
ALL = list(range(2, 26))   # transitions Mar23 .. Feb25
for val_ti in [14, 25, 24]:   # Mar24, Feb25, Jan25
    tr = [t for t in ALL if t != val_ti]
    m, pred, bv, tgv = fit_predict(val_ti, tr)
    ok = tgv.notna() & (tgv>0)
    mp = mape(tgv[ok], pred[ok])
    # baselines on same fold
    naive_carry = mape(tgv[ok], bv[ok])
    fv = CACHE[val_ti][0]
    sf_naive = (bv * fv['same_month_sf_last']).values
    msf = mape(tgv[ok], sf_naive[ok])
    reg_naive = (bv * fv['region_same_month_sf']).values
    mreg = mape(tgv[ok], reg_naive[ok])
    ym = f'{(val_ti+base_ym)//12}-{(val_ti+base_ym)%12+1:02d}'
    print(f'  {ym}:  LGBM={mp:6.3f}% (score {score(mp):.2f}) | carry={naive_carry:6.3f}% '
          f'| store-SF={msf:6.3f}% | region-SF={mreg:6.3f}%', flush=True)
    if val_ti == 14:
        imp = pd.Series(m.feature_importances_, index=m.booster_.feature_name()).sort_values(ascending=False)
        print('   top features:', list(imp.head(12).index))

print(f'\ntotal {time.time()-t0:.0f}s')
