import pandas as pd
import numpy as np
import re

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

# monthly behavioral feature pivots
MONTHLY = {'promo': 'Среднее количество промо товаров в чеке',
           'items': 'Среднее количество товаров в чеке',
           'cancels': 'Среднее количество отмен'}
MPIV = {k: train.pivot(index='new_id', columns='mi', values=v).sort_index()
        for k, v in MONTHLY.items()}
static_df = train.sort_values('mi').groupby('new_id').last()[STATIC]
static_df.columns = [safe(c) for c in static_df.columns]
CAT_STATIC = ['open_age_cat', 'area_cat', 'region']
for c in CAT_STATIC:
    static_df[c] = static_df[c].astype('category')
region_codes = static_df['region'].cat.codes.values
CATS = ['tgt_month'] + CAT_STATIC

def build(ti):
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
    yoy = [P[ti-k]/P[ti-k-12] for k in [1,2,3] if (ti-k) in P.columns and (ti-k-12) in P.columns]
    f['yoy_mean'] = (sum(yoy)/len(yoy)) if yoy else np.nan
    f['yoy_l1'] = L[1]/L[13]
    f['yoy_l2'] = L[2]/L[14]
    sf = []
    for c in hist:
        if (c + base_ym) % 12 == tgt_m and (c-1) in P.columns and (c-1) < ti:
            sf.append(P[c]/P[c-1])
    f['same_month_sf'] = (sum(sf)/len(sf)) if sf else np.nan
    f['same_month_sf_last'] = sf[-1] if sf else np.nan
    f['n_same_month'] = len(sf)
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
    # NOTE: monthly behavioral feature lags tested and REMOVED — they worsened MAPE.
    if sf:
        store_sf = sum(sf)/len(sf)
        tmp = pd.DataFrame({'region': region_codes, 'sf': store_sf.values})
        f['region_same_month_sf'] = tmp.groupby('region')['sf'].transform('median').values
    else:
        f['region_same_month_sf'] = np.nan
    target = P[ti] if ti in P.columns else None
    ratio = (target/base) if target is not None else None
    return f, base, target, ratio

CACHE = {ti: build(ti) for ti in range(2, 27)}
