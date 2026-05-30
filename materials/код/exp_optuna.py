"""Optuna hyperparameter search for LightGBM ratio model.
Uses single fold (Mar-2024, single seed) to keep trial time manageable."""
import pandas as pd, numpy as np, calendar, time, json
import lightgbm as lgb
import optuna

np.random.seed(2026)
t0 = time.time()
optuna.logging.set_verbosity(optuna.logging.WARNING)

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
    ratio = (tgt / base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio
CATS = ['tgt_month'] + CATS_ST

# Precompute training data for Mar-2024 fold (ti<=13)
pred_ti = 14; train_max = 13
print(f'Preparing training data for Mar-2024 fold...', flush=True)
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
print(f'  train={len(X)} val={len(Xv)}  [{time.time()-t0:.0f}s]', flush=True)

def objective(trial):
    params = {
        'objective': 'regression_l1',
        'verbose': -1,
        'n_jobs': -1,
        'num_leaves': trial.suggest_int('num_leaves', 15, 255),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 0, 7),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 500),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 20.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0),
        'max_depth': trial.suggest_int('max_depth', -1, 16),
        'n_estimators': trial.suggest_int('n_estimators', 500, 3000),
        'random_state': 2026,
    }
    m = lgb.LGBMRegressor(**params)
    m.fit(X, y, categorical_feature=CATS)
    pred = bv * np.exp(m.predict(Xv))
    return mape(pred, tv)

study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=2026))
N_TRIALS = 60
print(f'\nStarting Optuna with {N_TRIALS} trials...', flush=True)
for trial_idx in range(N_TRIALS):
    study.optimize(objective, n_trials=1, show_progress_bar=False)
    best = study.best_value
    last = study.trials[-1].value
    print(f'  trial {trial_idx+1:3d}: MAPE={last:.4f}%  best={best:.4f}%  [{time.time()-t0:.0f}s]', flush=True)

print('\n=== OPTUNA RESULTS ===')
print(f'Best MAPE on Mar-2024: {study.best_value:.4f}%')
print(f'Best params:')
for k, v in study.best_params.items():
    print(f'  {k}: {v}')
with open('/home/lexeler/test-next-stage/analysis/optuna_best.json', 'w') as f:
    json.dump({'best_mape': study.best_value, 'best_params': study.best_params}, f, indent=2)
print('Saved analysis/optuna_best.json')
print(f'Baseline LGB_B: 3.728%')
print(f'Improvement: {3.728 - study.best_value:+.4f}%  ({"YES" if study.best_value < 3.728 else "NO"})')
print(f'\ntotal {time.time()-t0:.0f}s')
