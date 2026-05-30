"""Quantile regression ensemble: train LGB at multiple quantiles, optimal blend for MAPE.
MAPE is minimized by the 1/y-weighted median, which is slightly below the standard median.
Multiple quantile models with blending can capture this better."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb

np.random.seed(2026)
t0 = time.time()

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + train['Месяц'] - 1
base_mi = train['ym'].min()
train['mi'] = train['ym'] - base_mi
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base_mi) % 12 for c in piv.columns])
yr  = np.array([(c+base_mi) // 12 for c in piv.columns])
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
CATS_ST = ['open_age','area','region']
BEH = {'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}
def days_of(mi):
    y,m = (mi+base_mi)//12, (mi+base_mi)%12+1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
PD = M / DAYS[None, :T]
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
def build(ti, S, PDD):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base_mi) % 12
    L = lambda k: PDD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan)
    last_pd = PD[:, ti-1]
    base_pred = (last_pd / S[(ti-1+base_mi)%12]) * S[mt] * DAYS[ti]
    f['tr_1_2']=L(1)/L(2); f['tr_1_3']=L(1)/L(3); f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7); f['tr_1_13']=L(1)/L(13)
    rec3 = np.nanmean(np.c_[L(1),L(2),L(3)], axis=1)
    rec6 = np.nanmean(np.c_[[L(k) for k in range(1,7)]], axis=0)
    rec12= np.nanmean(np.c_[[L(k) for k in range(1,13)]], axis=0)
    f['last_over_rec3']=L(1)/rec3; f['last_over_rec6']=L(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]], axis=0)/rec6
    f['log_level']=np.log(L(1))
    f['s_mt']=S[mt]; f['s_ratio']=S[mt]/S[(ti-1+base_mi)%12]
    f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    for k in BEH:
        b = BP[k]
        b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan)
        b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan)
        b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan)
        b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1; f[k+'_chg']=b1-b2; f[k+'_chg3']=b1-b3; f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month'] = pd.Categorical([mt]*n, categories=list(range(12)))
    tgt = M[:, ti] if ti < T else None
    ratio = (tgt/base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio
CATS = ['tgt_month'] + CATS_ST

LGB_BASE = dict(num_leaves=63, learning_rate=0.015, feature_fraction=0.65,
                bagging_fraction=0.8, bagging_freq=1, min_child_samples=120,
                n_estimators=1600, reg_lambda=3.0, verbose=-1, n_jobs=-1)

def quantile_predict(pred_ti, train_max, quantiles):
    S = seasonal(pred_ti); PDD = PD / S[mon][None, :]
    Xs, ys = [], []
    for ti in range(2, train_max+1):
        f, bp, tg, r = build(ti, S, PDD)
        ok = np.isfinite(r) & (r>0.5) & (r<2.0) & np.isfinite(bp)
        Xs.append(f[ok]); ys.append(np.log(r[ok]))
    X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys)
    for c in CATS: X[c] = X[c].astype('category')
    fv, bv, tv, _ = build(pred_ti, S, PDD)
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    preds = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(objective='quantile', alpha=q, random_state=2026, **LGB_BASE)
        m.fit(X, y, categorical_feature=CATS)
        preds[q] = bv * np.exp(m.predict(Xv))
    return preds, tv

print('Training quantile models on Mar-2024 causal fold...', flush=True)
quantiles = [0.35, 0.4, 0.45, 0.5, 0.55]
preds_mar24, tv_mar24 = quantile_predict(14, 13, quantiles)
print(f'  done [{time.time()-t0:.0f}s]')

# Individual quantile MAPE
print('\nIndividual quantile MAPE on Mar-2024:')
for q in quantiles:
    print(f'  q={q}: MAPE={mape(preds_mar24[q], tv_mar24):.4f}%  score={score(mape(preds_mar24[q], tv_mar24)):.2f}')

# Blend: average across quantiles
blend_mean = np.mean([preds_mar24[q] for q in quantiles], axis=0)
print(f'\n  blend MEAN  MAPE={mape(blend_mean, tv_mar24):.4f}%  score={score(mape(blend_mean, tv_mar24)):.2f}')

# Search optimal blend weights
print('\nSearching optimal blend weights...', flush=True)
best = (99, None)
import itertools
# Try all 5-tuples (w1...w5) summing to 1 with step 0.2
grid = np.arange(0, 1.0001, 0.2)
for w in itertools.product(grid, repeat=5):
    if abs(sum(w) - 1) > 0.001: continue
    blend = sum(wi * preds_mar24[q] for wi, q in zip(w, quantiles))
    m = mape(blend, tv_mar24)
    if m < best[0]: best = (m, w)
print(f'  best blend on Mar-2024: weights={best[1]} MAPE={best[0]:.4f}%  score={score(best[0]):.2f}')

# Final March-2025 with optimal blend
print('\nGenerating March-2025...', flush=True)
preds_mar25, _ = quantile_predict(26, 25, quantiles)
final = sum(wi * preds_mar25[q] for wi, q in zip(best[1], quantiles))
sub = pd.DataFrame({'new_id': stores, 'rto': final}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_quantile.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_quantile_cal.csv', index=False)
print(f'wrote sub_quantile.csv, test_quantile_cal.csv  mean(pred/Feb25)={final.mean()/M[:,25].mean():.4f}')
print(f'total {time.time()-t0:.0f}s')
