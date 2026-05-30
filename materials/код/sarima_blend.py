"""Test SARIMA-style + LightGBM stacking. Causal backtest on Mar-2024, then generate March-2025 blend."""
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
def mape(p, t): return 100 * np.mean(np.abs(p / t - 1))
def score(m): return 100 * ((100 - min(m, 100)) / 100) ** 2

def seasonal(ti):
    S = np.ones(12)
    for m in range(12):
        rr = []
        for y in sorted(set(yr)):
            yc = [j for j in range(T) if yr[j] == y and j < ti]
            if len(yc) < 12: continue
            mc = [j for j in yc if mon[j] == m]
            if not mc: continue
            rr.append(PD[:, mc[0]] / PD[:, yc].mean(axis=1))
        if rr: S[m] = np.median(np.concatenate(rr))
    return S / np.exp(np.mean(np.log(S)))

LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.015,
           feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
           min_child_samples=120, n_estimators=1600, reg_lambda=3.0,
           verbose=-1, n_jobs=-1)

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
    return f, base_pred, tgt
CATS = ['tgt_month'] + CATS_ST

def lgb_predict(pred_ti, train_max, seeds=(2026, 7)):
    S = seasonal(pred_ti); PDD = PD / S[mon][None, :]
    Xs, ys = [], []
    for ti in range(2, train_max+1):
        f, bp, tg = build(ti, S, PDD)
        r = tg / bp
        ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
        Xs.append(f[ok]); ys.append(np.log(r[ok]))
    X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys)
    for c in CATS: X[c] = X[c].astype('category')
    fv, bv, tv = build(pred_ti, S, PDD)
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    pr = []
    for s in seeds:
        m = lgb.LGBMRegressor(random_state=s, **LGB)
        m.fit(X, y, categorical_feature=CATS)
        pr.append(m.predict(Xv))
    return bv * np.exp(np.mean(pr, axis=0)), tv

# Seasonal naive with drift (SARIMA-like) — additive form
# pred(ti) = M[ti-12] + (M[ti-1] - M[ti-13])
def sarima_pred(ti):
    if ti - 13 < 0:
        return None
    return M[:, ti-12] + (M[:, ti-1] - M[:, ti-13])

# === STEP 1: LGB on Mar-2024 causal ===
print('Running LGB on Mar-2024 causal...', flush=True)
lgb_mar24, actual_mar24 = lgb_predict(14, 13)
print(f'  LGB Mar-2024: MAPE = {mape(lgb_mar24, actual_mar24):.3f}%  [{time.time()-t0:.0f}s]', flush=True)

# === STEP 2: SARIMA-like on Mar-2024 ===
sarima_mar24 = sarima_pred(14)
print(f'  SARIMA-style Mar-2024: MAPE = {mape(sarima_mar24, actual_mar24):.3f}%')

# Correlation of LGB and SARIMA errors (for diversification estimate)
lgb_err = lgb_mar24 - actual_mar24
sar_err = sarima_mar24 - actual_mar24
corr = np.corrcoef(lgb_err, sar_err)[0, 1]
print(f'  corr(LGB error, SARIMA error): {corr:+.3f}')
print('  (lower = better diversification — blend would help more)')

# === STEP 3: Test blend at various ratios on Mar-2024 ===
print('\n=== BLEND TEST on Mar-2024 ===')
ratios = [(1.0,0.0,'pure LGB'), (0.95,0.05,'95/5'), (0.90,0.10,'90/10'),
          (0.85,0.15,'85/15'), (0.80,0.20,'80/20'), (0.70,0.30,'70/30'),
          (0.50,0.50,'50/50'), (0.10,0.90,'10/90'), (0.0,1.0,'pure SARIMA')]
for w_lgb, w_sar, label in ratios:
    blend = w_lgb * lgb_mar24 + w_sar * sarima_mar24
    m = mape(blend, actual_mar24)
    diff_vs_lgb = m - mape(lgb_mar24, actual_mar24)
    marker = ' ← LGB' if w_lgb==1.0 else ' ← teacher' if (w_lgb,w_sar)==(0.9,0.1) else ''
    print(f'  {label:15s}  MAPE={m:6.3f}%  score={score(m):.2f}  Δ={diff_vs_lgb:+.4f}{marker}')

# Also test if calibration α = 0.985 should be applied to the blend
print('\n=== BLEND × 0.985 (with calibration) on Mar-2024 ===')
for w_lgb, w_sar, label in [(0.95,0.05,'95/5'), (0.90,0.10,'90/10'), (0.85,0.15,'85/15')]:
    blend = (w_lgb * lgb_mar24 + w_sar * sarima_mar24) * 0.985
    m = mape(blend, actual_mar24)
    print(f'  {label:8s} × 0.985  MAPE={m:6.3f}%  score={score(m):.2f}')

# === STEP 4: Generate March-2025 blended predictions ===
print('\n=== Generating March-2025 candidates ===')
# Load our best LGB prediction (sub_ensemble = LGB output for March-2025)
sub_lgb = pd.read_csv('/home/lexeler/test-next-stage/sub_ensemble.csv').sort_values('new_id').reset_index(drop=True)
lgb_mar25 = sub_lgb['rto'].values

# SARIMA-style for March-2025 (ti=26): M[14] + (M[25] - M[13])
# = Mar-2024 + (Feb-2025 - Feb-2024)
sarima_mar25 = M[:, 14] + (M[:, 25] - M[:, 13])
print(f'  LGB mean: {lgb_mar25.mean()/1e6:.2f} млн')
print(f'  SARIMA-style mean: {sarima_mar25.mean()/1e6:.2f} млн')

for w_lgb, w_sar, label, name in [(0.95,0.05,'95/5','95-5'), (0.90,0.10,'90/10 (teacher)','90-10'),
                                    (0.85,0.15,'85/15','85-15'), (0.80,0.20,'80/20','80-20')]:
    blend = w_lgb * lgb_mar25 + w_sar * sarima_mar25
    blend_cal = blend * 0.985
    sub = pd.DataFrame({'new_id': stores, 'rto': blend_cal}).sort_values('new_id')
    fn = f'/home/lexeler/Downloads/test_sarima_{name}.csv'
    sub.to_csv(fn, index=False)
    print(f'  {label:25s} → {fn}  mean(pred/Feb25)={blend_cal.mean()/M[:,25].mean():.4f}')

print(f'\nTotal time: {time.time()-t0:.0f}s')
