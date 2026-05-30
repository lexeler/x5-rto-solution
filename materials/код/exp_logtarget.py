"""Predict log(RTO) directly instead of ratio.
Different framing — model learns absolute log-level from scratch with all features.
May add diversification value for stacking."""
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

# Features include MANY log-lag features so model can learn the level
def build_log(ti, mt_for_feats=None):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base_mi) % 12 if mt_for_feats is None else mt_for_feats
    L = lambda k: M[:, ti-k] if ti-k >= 0 else np.full(n, np.nan)
    LD = lambda k: M[:, ti-k]/DAYS[ti-k] if ti-k >= 0 else np.full(n, np.nan)
    # Log lags (strong level info)
    for k in [1, 2, 3, 6, 11, 12, 13, 14, 24]:
        f[f'log_lag{k}'] = np.log(L(k))
        f[f'log_pd_lag{k}'] = np.log(LD(k))
    # Diffs
    f['log_diff_1_2'] = np.log(L(1)) - np.log(L(2))
    f['log_diff_1_13'] = np.log(L(1)) - np.log(L(13))
    # rolling means
    rec3 = np.nanmean(np.c_[[L(k) for k in range(1,4)]], axis=0)
    rec6 = np.nanmean(np.c_[[L(k) for k in range(1,7)]], axis=0)
    rec12= np.nanmean(np.c_[[L(k) for k in range(1,13)]], axis=0)
    f['log_rec3'] = np.log(rec3)
    f['log_rec6'] = np.log(rec6)
    f['log_rec12'] = np.log(rec12)
    f['cv6'] = np.nanstd(np.c_[[L(k) for k in range(1,7)]], axis=0) / rec6
    # calendar
    f['days_target'] = DAYS[ti]
    f['mt'] = mt
    f['year'] = (ti + base_mi) // 12
    f['sin_mt'] = np.sin(2*np.pi*mt/12)
    f['cos_mt'] = np.cos(2*np.pi*mt/12)
    # behavioral
    for k in BEH:
        b = BP[k]
        f[f'{k}_l1'] = b[:, ti-1] if ti-1 >= 0 else np.full(n, np.nan)
        f[f'{k}_chg'] = (b[:, ti-1] - b[:, ti-2]) if ti-2 >= 0 else np.full(n, np.nan)
        f[f'{k}_l12'] = b[:, ti-12] if ti-12 >= 0 else np.full(n, np.nan)
    # static
    for k in STAT: f[k] = stat[k].values
    f['tgt_month'] = pd.Categorical([mt]*n, categories=list(range(12)))
    tgt = M[:, ti] if ti < T else None
    log_target = np.log(tgt) if tgt is not None else None
    return f, tgt, log_target

CATS = ['tgt_month'] + CATS_ST

LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.015,
           feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
           min_child_samples=100, n_estimators=2000, reg_lambda=3.0,
           verbose=-1, n_jobs=-1, random_state=2026)

def run_log(pred_ti, train_max, seeds=(2026, 7)):
    Xs, ys = [], []
    for ti in range(2, train_max+1):
        f, tg, lt = build_log(ti)
        ok = np.isfinite(lt) & np.isfinite(tg)
        Xs.append(f[ok]); ys.append(lt[ok])
    X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys)
    for c in CATS: X[c] = X[c].astype('category')
    fv, tv, _ = build_log(pred_ti)
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    pr = []
    for s in seeds:
        m = lgb.LGBMRegressor(random_state=s, **{k:v for k,v in LGB.items() if k != 'random_state'})
        m.fit(X, y, categorical_feature=CATS)
        pr.append(m.predict(Xv))
    return np.exp(np.mean(pr, axis=0)), tv

print('=== Log-target LGB causal backtest ===', flush=True)
for pti, tmax, lab in [(14, 13, 'Mar-2024'), (22, 21, 'Nov-2024'), (25, 24, 'Feb-2025')]:
    p, tv = run_log(pti, tmax)
    mp = mape(p, tv)
    print(f'  {lab}: MAPE={mp:.4f}%  score={score(mp):.2f}  [{time.time()-t0:.0f}s]', flush=True)

print('\n=== FINAL March-2025 (log-target) ===', flush=True)
p26, _ = run_log(26, 25)
sub = pd.DataFrame({'new_id': stores, 'rto': p26}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_logtarget.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_logtarget_cal.csv', index=False)
print(f'wrote sub_logtarget.csv, test_logtarget_cal.csv  mean(pred/Feb25)={p26.mean()/M[:,25].mean():.4f}')
print(f'total {time.time()-t0:.0f}s')
