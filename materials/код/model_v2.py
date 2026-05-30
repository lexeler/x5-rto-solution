import pandas as pd
import numpy as np
import lightgbm as lgb
import re

np.random.seed(2026)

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
         'Торговая площадь, категориальный': 'area_cat',
         'Регион': 'region', 'Рабочие часы в день': 'work_hours',
         'Численность населения': 'population', 'Количество домохозяйств': 'households',
         'Трафик пеший, в час': 'traffic_ped', 'Трафик авто, в час': 'traffic_auto',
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

def build(ti):
    """Features + base + target_ratio for predicting RTO at month-index ti."""
    P = piv
    def lag(k):
        return P[ti - k] if (ti - k) in P.columns else pd.Series(np.nan, index=stores)
    f = pd.DataFrame(index=stores)
    L = {k: lag(k) for k in [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 24]}
    hist = [c for c in P.columns if c < ti]
    last3 = P[[c for c in hist if c >= ti - 3]]
    last6 = P[[c for c in hist if c >= ti - 6]]
    last12 = P[[c for c in hist if c >= ti - 12]]
    mean3 = last3.mean(axis=1); mean6 = last6.mean(axis=1); mean12 = last12.mean(axis=1)
    # base level for ratio target: blend of lag1 and seasonal-naive
    tgt_m = (ti + base_ym) % 12
    # seasonal-naive base = lag1 * (lag12 / lag13)  (last year's m-1 -> m ratio)
    seas_factor = (L[12] / L[13]).clip(0.5, 2.0)
    base_level = L[1] * seas_factor
    base_level = base_level.fillna(L[1]).fillna(mean3)

    # ---- features (mostly ratios / scale-free) ----
    f['ratio_l1_l2'] = L[1] / L[2]
    f['ratio_l1_l3'] = L[1] / L[3]
    f['ratio_l2_l3'] = L[2] / L[3]
    f['ratio_l1_l12'] = L[1] / L[12]
    f['ratio_l1_l13'] = L[1] / L[13]
    f['ratio_l2_l13'] = L[2] / L[13]
    f['ratio_l2_l14'] = L[2] / L[14]
    f['ratio_l3_l12'] = L[3] / L[12]
    f['ratio_mean3_l1'] = mean3 / L[1]
    f['ratio_mean3_mean12'] = mean3 / mean12
    f['ratio_mean6_mean12'] = mean6 / mean12
    f['ratio_l1_mean12'] = L[1] / mean12
    f['ratio_l12_mean12'] = L[12] / mean12
    f['seas_factor'] = seas_factor
    f['ratio_l1_l24'] = L[1] / L[24]
    f['cv12'] = last12.std(axis=1) / mean12
    f['min12_ratio'] = last12.min(axis=1) / mean12
    f['max12_ratio'] = last12.max(axis=1) / mean12
    # yoy growth
    yoy = []
    for k in [1, 2, 3]:
        a, b = ti - k, ti - k - 12
        if a in P.columns and b in P.columns:
            yoy.append(P[a] / P[b])
    f['yoy_mean'] = (sum(yoy) / len(yoy)) if yoy else np.nan
    f['yoy_last'] = (L[1] / L[13])
    # seasonal index of target month (per store)
    seas = []
    for c in hist:
        cm = (c + base_ym) % 12
        yr = (c + base_ym) // 12
        yr_cols = [cc for cc in P.columns if (cc + base_ym) // 12 == yr and cc < ti]
        if cm == tgt_m and len(yr_cols) >= 6:
            seas.append(P[c] / P[yr_cols].mean(axis=1))
    f['seasonal_idx'] = (sum(seas) / len(seas)) if seas else np.nan
    f['base_over_mean3'] = base_level / mean3
    f['log_mean12'] = np.log(mean12)   # scale info (helps a bit)
    f['tgt_month'] = pd.Categorical([tgt_m] * len(f), categories=list(range(12)))
    f = f.join(static_df)
    target = P[ti] if ti in P.columns else None
    ratio = (target / base_level) if target is not None else None
    return f, base_level, target, ratio

CATS = ['tgt_month'] + CAT_STATIC
params = dict(objective='regression_l1', metric='mae', num_leaves=31,
              learning_rate=0.02, feature_fraction=0.75, bagging_fraction=0.8,
              bagging_freq=1, min_child_samples=100, n_estimators=2000,
              reg_lambda=1.0, random_state=2026, verbose=-1, n_jobs=-1)

def run_fold(val_ti, train_tis):
    Xtr = []; ytr = []
    for t in train_tis:
        f, bl, tg, r = build(t)
        ok = tg.notna() & (bl > 0) & (tg > 0) & r.between(0.3, 3.0)
        Xtr.append(f[ok]); ytr.append(np.log(r[ok]))
    Xtr = pd.concat(Xtr, ignore_index=True)
    ytr = pd.concat(ytr, ignore_index=True)
    for c in CATS:
        Xtr[c] = Xtr[c].astype('category')
    Xv, blv, tgv, _ = build(val_ti)
    for c in CATS:
        Xv[c] = Xv[c].astype('category')
    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr, ytr, categorical_feature=CATS)
    pred = blv.values * np.exp(m.predict(Xv))
    ok = tgv.notna() & (tgv > 0)
    return m, mape(tgv[ok], pred[ok]), blv, pred, tgv, ok

# ---- multi-fold backtest ----
all_tis = list(range(13, 26))   # 2024-02 .. 2025-02
print('=== MULTI-FOLD BACKTEST (ratio model) ===')
results = {}
for val_ti in [14, 22, 23, 24, 25]:   # Mar24, Nov24, Dec24, Jan25, Feb25
    tr = [t for t in all_tis if t != val_ti]
    m, mp, blv, pred, tgv, ok = run_fold(val_ti, tr)
    ym = f'{(val_ti+base_ym)//12}-{(val_ti+base_ym)%12+1:02d}'
    # naive seasonal baseline for the fold
    nv_mape = mape(tgv[ok], blv[ok])
    results[ym] = mp
    print(f'  {ym}: LGBM-ratio MAPE={mp:6.3f}% score={score(mp):6.2f}  | seas-naive base MAPE={nv_mape:6.3f}%')

mar = results.get('2024-03')
print(f'\n>>> KEY: March-2024 proxy  MAPE={mar:.3f}%  ->  score={score(mar):.2f}')
print('\n=== FEATURE IMPORTANCE (last fold) ===')
imp = pd.Series(m.feature_importances_, index=run_fold.__globals__.get("_lastX", m.feature_name_) if False else m.booster_.feature_name())
imp = pd.Series(m.feature_importances_, index=m.booster_.feature_name()).sort_values(ascending=False)
print(imp.head(20))
