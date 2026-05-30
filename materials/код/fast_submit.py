"""Fast submission: single LGBM ratio model. Backtest March-2024 + predict March-2025."""
import pandas as pd, numpy as np, time, os
import lightgbm as lgb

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

LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.03,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1, min_child_samples=80,
    n_estimators=1400, reg_lambda=2.0, verbose=-1, n_jobs=-1, random_state=2026)

def fit_pred(train_tis, pred_ti):
    Xtr, ytr = assemble(train_tis)
    fv, bv, tgv, _ = CACHE[pred_ti]
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    m = lgb.LGBMRegressor(**LGB)
    m.fit(Xtr, ytr, categorical_feature=CATS)
    return bv.values * np.exp(m.predict(Xv)), bv, tgv

# backtest March-2024
p14, b14, tg14 = fit_pred([t for t in range(2,26) if t!=14], 14)
ok = tg14.notna() & (tg14>0)
mp = mape(tg14[ok], p14[ok])
print(f'backtest March-2024: MAPE={mp:.3f}%  score={score(mp):.2f}  ({time.time()-t0:.0f}s)', flush=True)

# final: train on all, predict March-2025 (ti=26)
p26, b26, _ = fit_pred(list(range(2,26)), 26)
sub = pd.DataFrame({'new_id': stores, 'rto': p26}).sort_values('new_id').reset_index(drop=True)
out = '/home/lexeler/test-next-stage/submission_v1.csv'
sub.to_csv(out, index=False)
print(f'wrote {out}  rows={len(sub)}  size={os.path.getsize(out)}B  ({time.time()-t0:.0f}s)')
print(f'rto: min={sub.rto.min():.0f} median={sub.rto.median():.0f} max={sub.rto.max():.0f}')
print(f'mean(pred/Feb2025)={np.mean(p26/b26.values):.4f}')
print(sub.head(3).to_string(index=False))
