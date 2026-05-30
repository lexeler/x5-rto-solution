import pandas as pd
import numpy as np
import lightgbm as lgb

np.random.seed(2026)

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')

def mape(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float)
    return 100.0 * np.mean(np.abs((yp - yt) / yt))

def score(m):
    return 100.0 * ((100.0 - min(m, 100.0)) / 100.0) ** 2

# ---- month index 0..25 ----
train['ym'] = train['Год'] * 12 + (train['Месяц'] - 1)
base = train['ym'].min()
train['mi'] = train['ym'] - base   # 0..25

STATIC = ['Рабочие часы в день', 'Дата открытия, категориальный',
          'Торговая площадь, категориальный', 'Регион',
          'Численность населения', 'Количество домохозяйств',
          'Трафик пеший, в час', 'Трафик авто, в час',
          'Маркетплейсы, доставки, постаматы (100 м)', 'Медицинские уч. и аптеки (300 м)',
          'Школы (300 м)', 'Остановки (300 м)', 'Продуктовые магазины (500 м)',
          'Пятерочки (500 м)', 'Количество касс', 'Флаг алкогольной лицензии']
MONTHLY = ['Среднее количество промо товаров в чеке', 'Среднее количество товаров в чеке',
           'Среднее количество отмен']

# wide RTO pivot
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
# static features (constant per store) - take last row
static_df = train.sort_values('mi').groupby('new_id').last()[STATIC]
# monthly feature pivots
mfp = {f: train.pivot(index='new_id', columns='mi', values=f).sort_index() for f in MONTHLY}

CATS = ['Дата открытия, категориальный', 'Торговая площадь, категориальный', 'Регион', 'tgt_month']
for c in ['Дата открытия, категориальный', 'Торговая площадь, категориальный', 'Регион']:
    static_df[c] = static_df[c].astype('category')

def build_features(ti):
    """Features for predicting RTO at month-index ti (uses only data < ti)."""
    P = piv
    def lag(k):
        return P[ti - k] if (ti - k) in P.columns else pd.Series(np.nan, index=stores)
    f = pd.DataFrame(index=stores)
    for k in [1, 2, 3, 4, 5, 6, 11, 12, 13]:
        f[f'rto_lag{k}'] = lag(k)
    hist = [c for c in P.columns if c < ti]
    H = P[hist]
    last3 = [c for c in hist if c >= ti - 3]
    last6 = [c for c in hist if c >= ti - 6]
    last12 = [c for c in hist if c >= ti - 12]
    f['mean3'] = P[last3].mean(axis=1)
    f['mean6'] = P[last6].mean(axis=1)
    f['mean12'] = P[last12].mean(axis=1)
    f['std3'] = P[last3].std(axis=1)
    f['std12'] = P[last12].std(axis=1)
    f['min12'] = P[last12].min(axis=1)
    f['max12'] = P[last12].max(axis=1)
    f['ratio_l1_l2'] = lag(1) / lag(2)
    f['ratio_l1_l3'] = lag(1) / lag(3)
    f['ratio_l1_l12'] = lag(1) / lag(12)
    f['ratio_l1_l13'] = lag(1) / lag(13)
    f['ratio_l2_l13'] = lag(2) / lag(13)
    f['ratio_mean3_mean12'] = f['mean3'] / f['mean12']
    # yoy: avg of last 3 available yoy ratios
    yoy = []
    for k in [1, 2, 3]:
        a, b = ti - k, ti - k - 12
        if a in P.columns and b in P.columns:
            yoy.append(P[a] / P[b])
    if yoy:
        f['yoy_mean'] = sum(yoy) / len(yoy)
    else:
        f['yoy_mean'] = np.nan
    # seasonal index for target month (per store, from history)
    tgt_m = (ti + base) % 12  # 0..11
    seas = []
    for c in hist:
        cm = (c + base) % 12
        yr = (c + base) // 12
        yr_cols = [cc for cc in P.columns if (cc + base) // 12 == yr and cc < ti]
        if cm == tgt_m and len(yr_cols) >= 6:
            seas.append(P[c] / P[yr_cols].mean(axis=1))
    f['seasonal_idx'] = sum(seas) / len(seas) if seas else np.nan
    # monthly feature lags
    for mf in MONTHLY:
        MP = mfp[mf]
        short = mf.split()[-2] if len(mf.split()) > 1 else mf
        f[f'{short}_lag1'] = MP[ti - 1] if (ti - 1) in MP.columns else np.nan
        f[f'{short}_lag12'] = MP[ti - 12] if (ti - 12) in MP.columns else np.nan
    # static
    f = f.join(static_df)
    f['tgt_month'] = pd.Categorical([tgt_m] * len(f), categories=list(range(12)))
    return f

# build training set: target months ti = 12..25
def make_xy(ti):
    X = build_features(ti)
    y = piv[ti]
    return X, y

# ---- BACKTEST: predict 2024-03 (ti=14) ----
VAL_TI = 14
train_tis = [t for t in range(12, 26) if t != VAL_TI]

Xtr = pd.concat([make_xy(t)[0] for t in train_tis], ignore_index=True)
ytr = pd.concat([make_xy(t)[1] for t in train_tis], ignore_index=True)
Xv, yv = make_xy(VAL_TI)

for c in ['Дата открытия, категориальный', 'Торговая площадь, категориальный', 'Регион', 'tgt_month']:
    Xtr[c] = Xtr[c].astype('category')
    Xv[c] = Xv[c].astype('category')

# sanitize column names to ASCII (LightGBM rejects special chars)
import re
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
    if name in t:
        return t[name]
    return re.sub(r'[^0-9a-zA-Z_]', '_', name)
namemap = {c: safe(c) for c in Xtr.columns}
Xtr = Xtr.rename(columns=namemap)
Xv = Xv.rename(columns=namemap)
CATS = [namemap.get(c, c) for c in CATS]

ytr_log = np.log(ytr)
params = dict(objective='regression_l1', metric='mae', num_leaves=63,
              learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_child_samples=50, n_estimators=1500,
              random_state=2026, verbose=-1)
m = lgb.LGBMRegressor(**params)
m.fit(Xtr, ytr_log, categorical_feature=CATS)
pred = np.exp(m.predict(Xv))

print('=== LGBM backtest on 2024-03 ===')
ok = yv.notna() & (yv > 0)
mp = mape(yv[ok], pred[ok])
print(f'LGBM         MAPE={mp:.3f}%  score={score(mp):.2f}')

# compare with best naive on same month
feb24 = piv[13]; mar23 = piv[2]; feb23 = piv[1]
naive = feb24 * (mar23 / feb23)
mn = mape(yv[ok], naive[ok])
print(f'naive seas   MAPE={mn:.3f}%  score={score(mn):.2f}')

# blend
blend = 0.5 * pred + 0.5 * naive.values
mb = mape(yv[ok], blend[ok])
print(f'blend 50/50  MAPE={mb:.3f}%  score={score(mb):.2f}')

# feature importance
imp = pd.Series(m.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
print('\n=== TOP 15 FEATURE IMPORTANCE ===')
print(imp.head(15))
