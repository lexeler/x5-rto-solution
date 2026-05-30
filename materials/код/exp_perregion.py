"""Per-region LightGBM: train a separate model for each region.
Captures region-specific dynamics more aggressively. With 67 regions, avg ~280 stores per region."""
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
        'area':'Торговая площадь, категориальный',
        'population':'Численность населения','households':'Количество домохозяйств',
        'traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час',
        'marketplaces':'Маркетплейсы, доставки, постаматы (100 м)',
        'medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)',
        'stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)',
        'pyaterochki':'Пятерочки (500 м)','cash':'Количество касс',
        'alcohol':'Флаг алкогольной лицензии'}
st = train.sort_values('mi').groupby('new_id').last()
stat = pd.DataFrame({k: st[v].values for k,v in STAT.items()}, index=st.index).reindex(piv.index)
regions = train.groupby('new_id')['Регион'].first().reindex(piv.index).values
unique_regions = np.unique(regions)
print(f'Regions: {len(unique_regions)} unique', flush=True)

CATS_ST = ['open_age', 'area']  # region is per-model now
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

def build(ti, S, PDD, store_mask):
    """Build features for subset of stores (region-specific). store_mask: boolean array."""
    idx = np.where(store_mask)[0]
    f = pd.DataFrame(index=idx)
    mt = (ti + base_mi) % 12
    L = lambda k: PDD[idx, ti-k] if ti-k >= 0 else np.full(len(idx), np.nan)
    last_pd = PD[idx, ti-1]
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
        b = BP[k][idx]
        b1=b[:,ti-1] if ti-1>=0 else np.full(len(idx),np.nan)
        b2=b[:,ti-2] if ti-2>=0 else np.full(len(idx),np.nan)
        b3=b[:,ti-3] if ti-3>=0 else np.full(len(idx),np.nan)
        b13=b[:,ti-13] if ti-13>=0 else np.full(len(idx),np.nan)
        f[k+'_l1']=b1; f[k+'_chg']=b1-b2; f[k+'_chg3']=b1-b3; f[k+'_yoy']=b1-b13
    for k, col in STAT.items():
        f[k] = stat[k].values[idx]
    f['tgt_month'] = pd.Categorical([mt]*len(idx), categories=list(range(12)))
    tgt = M[idx, ti] if ti < T else None
    ratio = (tgt/base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio, idx

CATS = ['tgt_month'] + CATS_ST

LGB = dict(objective='regression_l1', num_leaves=31, learning_rate=0.02,
           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
           min_child_samples=60, n_estimators=800, reg_lambda=3.0,
           verbose=-1, n_jobs=4, random_state=2026)

def per_region_run(pred_ti, train_max):
    S = seasonal(pred_ti); PDD = PD / S[mon][None, :]
    pred_all = np.zeros(n)
    actual_all = M[:, pred_ti] if pred_ti < T else None
    for reg_idx, reg in enumerate(unique_regions):
        store_mask = (regions == reg)
        if store_mask.sum() < 50:  # skip tiny regions, fall back to global
            store_mask_all = np.ones(n, dtype=bool)
            # Train global on tiny region's stores too (fallback)
            pass
        # Build training data for this region (across all training months)
        Xs, ys = [], []
        for ti in range(2, train_max+1):
            f, bp, tg, r, idx = build(ti, S, PDD, store_mask)
            ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
            if ok.sum() > 0:
                Xs.append(f[ok])
                ys.append(np.log(r[ok]))
        if not Xs:
            continue
        X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys)
        for c in CATS: X[c] = X[c].astype('category')
        # Validation features
        fv, bv, tv, _, idx_v = build(pred_ti, S, PDD, store_mask)
        Xv = fv.copy()
        for c in CATS: Xv[c] = Xv[c].astype('category')
        if len(X) < 100:  # too few samples
            continue
        m = lgb.LGBMRegressor(**LGB)
        m.fit(X, y, categorical_feature=CATS)
        pred_log = m.predict(Xv)
        pred_all[idx_v] = bv * np.exp(pred_log)
    return pred_all, actual_all

# Causal backtest on Mar-2024
print('Per-region run on Mar-2024 causal...', flush=True)
pred_mar24, actual_mar24 = per_region_run(14, 13)
# Some stores may have pred=0 if region was skipped — use global fallback there
nonzero = pred_mar24 > 0
mp = mape(pred_mar24[nonzero], actual_mar24[nonzero])
print(f'  Per-region on Mar-2024 (covered {nonzero.sum()}/{n} stores): MAPE = {mp:.4f}%  score={score(mp):.2f}  [{time.time()-t0:.0f}s]')

# Final March-2025
print('\nFinal March-2025 per-region...', flush=True)
pred_mar25, _ = per_region_run(26, 25)
nonzero = pred_mar25 > 0
# Fill missing with sub_ensemble fallback
sub_lgb = pd.read_csv('/home/lexeler/test-next-stage/sub_ensemble.csv').sort_values('new_id').reset_index(drop=True)
fallback = sub_lgb['rto'].values
final_pred = np.where(pred_mar25 > 0, pred_mar25, fallback)
print(f'  Covered {nonzero.sum()}/{n} by per-region, rest fallback to global LGB')

sub = pd.DataFrame({'new_id': stores, 'rto': final_pred}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_perregion.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_perregion_cal.csv', index=False)
print(f'wrote sub_perregion.csv, test_perregion_cal.csv')
print(f'total {time.time()-t0:.0f}s')
