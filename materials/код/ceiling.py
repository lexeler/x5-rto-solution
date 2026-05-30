"""Find realistic ceiling on the March-2024 fold: LGBM + CatBoost + blends."""
import pandas as pd, numpy as np, time, re
import lightgbm as lgb
from catboost import CatBoostRegressor

np.random.seed(2026)
t0 = time.time()
exec(open('/home/lexeler/test-next-stage/analysis/_feats.py').read())  # provides CACHE, CATS, build, mape, score, base_ym

VAL = 14
ALL = list(range(2, 26))
tr = [t for t in ALL if t != VAL]

# assemble train
Xtr=[]; ytr=[]
for t in tr:
    f,b,tg,r = CACHE[t]
    ok = tg.notna() & (b>0) & (tg>0) & r.between(0.4,2.5)
    Xtr.append(f[ok]); ytr.append(np.log(r[ok].values))
Xtr = pd.concat(Xtr, ignore_index=True); ytr = np.concatenate(ytr)
fv,bv,tgv,_ = CACHE[VAL]
ok = tgv.notna() & (tgv>0)

for c in CATS:
    Xtr[c] = Xtr[c].astype('category')
Xv = fv.copy()
for c in CATS:
    Xv[c] = Xv[c].astype('category')

# --- LGBM ---
lgbm = lgb.LGBMRegressor(objective='regression_l1', num_leaves=63, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1, min_child_samples=80,
    n_estimators=1400, reg_lambda=2.0, random_state=2026, verbose=-1, n_jobs=-1)
lgbm.fit(Xtr, ytr, categorical_feature=CATS)
p_lgb = bv.values * np.exp(lgbm.predict(Xv))
print(f'LGBM         MAPE={mape(tgv[ok],p_lgb[ok]):.3f}%  score={score(mape(tgv[ok],p_lgb[ok])):.2f}', flush=True)

# --- CatBoost --- (cat features need int codes / strings, no NaN in cats)
cat_idx = [list(Xtr.columns).index(c) for c in CATS]
Xtr_c = Xtr.copy(); Xv_c = Xv.copy()
for c in CATS:
    Xtr_c[c] = Xtr_c[c].astype(str)
    Xv_c[c] = Xv_c[c].astype(str)
cb = CatBoostRegressor(loss_function='MAE', depth=8, learning_rate=0.04, n_estimators=1800,
    l2_leaf_reg=3.0, random_seed=2026, verbose=0)
cb.fit(Xtr_c, ytr, cat_features=cat_idx)
p_cb = bv.values * np.exp(cb.predict(Xv_c))
print(f'CatBoost     MAPE={mape(tgv[ok],p_cb[ok]):.3f}%  score={score(mape(tgv[ok],p_cb[ok])):.2f}', flush=True)

# --- region-SF baseline ---
p_reg = (bv * fv['region_same_month_sf']).values

# --- blends ---
for name, p in [('LGB+CB 50/50', 0.5*p_lgb+0.5*p_cb),
                ('LGB+CB+reg 40/40/20', 0.4*p_lgb+0.4*p_cb+0.2*p_reg),
                ('LGB+reg 70/30', 0.7*p_lgb+0.3*p_reg),
                ('LGB+CB 60/40', 0.6*p_lgb+0.4*p_cb)]:
    m = mape(tgv[ok], p[ok])
    print(f'{name:22s} MAPE={m:.3f}%  score={score(m):.2f}', flush=True)

# best linear blend search LGB vs CB vs reg
best=(99,None)
for a in np.arange(0,1.01,0.1):
    for b in np.arange(0,1.01-a+1e-9,0.1):
        c=1-a-b
        p=a*p_lgb+b*p_cb+c*p_reg
        m=mape(tgv[ok],p[ok])
        if m<best[0]: best=(m,(round(a,1),round(b,1),round(c,1)))
print(f'\nBEST blend  LGB/CB/reg={best[1]}  MAPE={best[0]:.3f}%  score={score(best[0]):.2f}')
print(f'total {time.time()-t0:.0f}s')
