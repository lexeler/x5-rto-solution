"""Apply IQR filter on training features — no training, just diagnostics."""
import pandas as pd, numpy as np, calendar, time

t0 = time.time()
np.random.seed(2026)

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

def build(ti, S, PDD):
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

# Build training data identically to final-fold pipeline (predict March-2025)
S = seasonal(26)
PDD = PD / S[mon][None, :]

X_list, y_list, store_list = [], [], []
for ti in range(2, 26):
    f, bp, tg, r = build(ti, S, PDD)
    ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
    X_list.append(f[ok])
    y_list.append(np.log(r[ok]))
    store_list.append(np.array(stores)[ok])
X = pd.concat(X_list, ignore_index=True)
y = np.concatenate(y_list)
store_ids = np.concatenate(store_list)
print(f'[{time.time()-t0:.0f}s] build done')
print(f'Исходная выборка: {len(X):,} строк')
print()

# Apply IQR filter as user proposed
cols_for_iqr = ['log_level', 'cv6', 'last_over_rec3', 'last_over_rec6', 'rec3_over_rec12']

print('Распределения признаков ДО фильтра:')
print(X[cols_for_iqr].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(4).to_string())
print()

X_clean = X.copy()
y_clean = y.copy()
ids_clean = store_ids.copy()

print('Пошаговый IQR-фильтр (множитель 3×IQR):')
print(f'{"колонка":<22} {"Q1":>10} {"Q3":>10} {"IQR":>10} {"lower":>12} {"upper":>12} {"удалено":>10}')

for col in cols_for_iqr:
    Q1 = X_clean[col].quantile(0.25)
    Q3 = X_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR
    mask = (X_clean[col] >= lower) & (X_clean[col] <= upper)
    removed = (~mask).sum()
    X_clean = X_clean[mask]
    y_clean = y_clean[mask]
    ids_clean = ids_clean[mask.values]
    print(f'{col:<22} {Q1:>10.4f} {Q3:>10.4f} {IQR:>10.4f} {lower:>12.4f} {upper:>12.4f} {removed:>10,}')

print()
print(f'До фильтра:  {len(X):,} строк')
print(f'После:       {len(X_clean):,} строк')
print(f'Удалено:     {len(X)-len(X_clean):,} ({100*(1-len(X_clean)/len(X)):.2f}%)')
print()

# Анализ: какие магазины пострадали чаще
removed_mask_idx = ~X.index.isin(X_clean.index)
removed_stores = store_ids[removed_mask_idx]
unique_removed_stores = pd.Series(removed_stores).value_counts()
print(f'Уникальных магазинов затронуто (хотя бы 1 переход удалён): {len(unique_removed_stores):,} из 18 657')
print(f'  магазины с >5 удалёнными переходами: {(unique_removed_stores > 5).sum():,}')
print(f'  магазины со ВСЕМИ удалёнными переходами (т.е. вне обучения совсем): {(unique_removed_stores == 24).sum():,}')
print()

print('Топ-10 магазинов с наибольшим числом удалённых переходов:')
top10 = unique_removed_stores.head(10)
for sid, cnt in top10.items():
    sz = stat.loc[sid]['area'] if sid in stat.index else '?'
    pop = stat.loc[sid]['population'] if sid in stat.index else 0
    print(f'  store {sid:>5}: удалено {cnt:>3}/24, площадь={sz}, pop={pop:,.0f}')

print()
print('Распределение признаков ПОСЛЕ фильтра:')
print(X_clean[cols_for_iqr].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).round(4).to_string())

# Корреляция таргета у выброшенных и оставшихся
y_kept = y_clean
y_dropped = y[~X.index.isin(X_clean.index)]
print()
print(f'Среднее log(ratio) ОСТАВШИХСЯ:    {y_kept.mean():.4f}  std={y_kept.std():.4f}')
if len(y_dropped) > 0:
    print(f'Среднее log(ratio) УДАЛЁННЫХ:     {y_dropped.mean():.4f}  std={y_dropped.std():.4f}')
print()
print(f'[{time.time()-t0:.0f}s] done')
