"""Train enhanced ratio model on all data, backtest March-2024, predict March-2025, write submission."""
import pandas as pd, numpy as np, time
import lightgbm as lgb
from catboost import CatBoostRegressor

np.random.seed(2026)
t0 = time.time()
exec(open('/home/lexeler/test-next-stage/analysis/_feats.py').read())

def assemble(tis):
    X=[]; y=[]
    for t in tis:
        f,b,tg,r = CACHE[t]
        ok = tg.notna() & (b>0) & (tg>0) & r.between(0.4,2.5)
        X.append(f[ok]); y.append(np.log(r[ok].values))
    X = pd.concat(X, ignore_index=True); y = np.concatenate(y)
    for c in CATS: X[c] = X[c].astype('category')
    return X, y

def cat_copy(df):
    d = df.copy()
    for c in CATS: d[c] = d[c].astype(str)
    return d

LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1, min_child_samples=80,
    n_estimators=1400, reg_lambda=2.0, verbose=-1, n_jobs=-1)
CB = dict(loss_function='MAE', depth=8, learning_rate=0.04, n_estimators=1800,
    l2_leaf_reg=3.0, verbose=0)

def train_predict(train_tis, pred_ti, seeds=(2026, 7, 101)):
    """Multi-seed LGBM + CatBoost blend. Returns predicted RTO for pred_ti."""
    Xtr, ytr = assemble(train_tis)
    fv, bv, tgv, _ = CACHE[pred_ti]
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    cat_idx = [list(Xtr.columns).index(c) for c in CATS]
    Xtr_c, Xv_c = cat_copy(Xtr), cat_copy(Xv)
    preds = []
    for s in seeds:
        m = lgb.LGBMRegressor(random_state=s, **LGB)
        m.fit(Xtr, ytr, categorical_feature=CATS)
        preds.append(np.exp(m.predict(Xv)))
        c = CatBoostRegressor(random_seed=s, **CB)
        c.fit(Xtr_c, ytr, cat_features=cat_idx)
        preds.append(np.exp(c.predict(Xv_c)))
    ratio = np.mean(preds, axis=0)
    return bv.values * ratio, bv, tgv

# ---- BACKTEST March 2024 (enhanced features) ----
print('[1] backtest March-2024 ...', flush=True)
tr14 = [t for t in range(2,26) if t != 14]
p14, b14, tg14 = train_predict(tr14, 14)
ok = tg14.notna() & (tg14>0)
mp = mape(tg14[ok], p14[ok])
print(f'    March-2024  MAPE={mp:.3f}%  -> score={score(mp):.2f}   ({time.time()-t0:.0f}s)', flush=True)

# ---- FINAL: train on all transitions, predict March 2025 (ti=26) ----
print('[2] training final model + predicting March-2025 ...', flush=True)
p26, b26, _ = train_predict(list(range(2,26)), 26)

sub = pd.DataFrame({'new_id': stores, 'rto': p26})
sub = sub.sort_values('new_id').reset_index(drop=True)
out = '/home/lexeler/test-next-stage/submission_v1.csv'
sub.to_csv(out, index=False)
print(f'    wrote {out}  rows={len(sub)}  ({time.time()-t0:.0f}s)', flush=True)
print(f'    rto stats: min={sub.rto.min():.0f} median={sub.rto.median():.0f} max={sub.rto.max():.0f}')
print(f'    vs naive Feb-2025 carry: mean ratio = {(sub.rto.values/b26.values).mean():.4f}')
import os
print(f'    file size: {os.path.getsize(out)} bytes')
print(sub.head())
