"""Honest CAUSAL backtest: predict month M using ONLY months < M.
Tests decomposition forecasts: denoised level x global/regional seasonal."""
import pandas as pd, numpy as np

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
M = piv.values.astype(float)                 # stores x 26
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])
region = train.groupby('new_id')['Регион'].first().reindex(piv.index).values

def mape(p, t): return 100*np.mean(np.abs(p/t - 1))
def score(m): return 100*((100-min(m,100))/100)**2

def seasonal_index(ti):
    """Leak-free multiplicative seasonal index per calendar month, from complete years < ti."""
    S = np.ones(12)
    for m in range(12):
        ratios = []
        for y in sorted(set(yr)):
            ycols = [j for j in range(T) if yr[j]==y and j<ti]
            if len(ycols) < 12:        # only complete years
                continue
            mcol = [j for j in ycols if mon[j]==m]
            if not mcol:
                continue
            annual = M[:, ycols].mean(axis=1)
            ratios.append(M[:, mcol[0]] / annual)
        if ratios:
            S[m] = np.median(np.concatenate(ratios))
    return S / np.exp(np.mean(np.log(S)))     # normalize geomean=1

def regional_seasonal(ti, m_target):
    """Leak-free regional seasonal factor for one month (ratio to annual mean), per store."""
    out = pd.Series(np.nan, index=range(n))
    rr = []
    for y in sorted(set(yr)):
        ycols = [j for j in range(T) if yr[j]==y and j<ti]
        if len(ycols) < 12:
            continue
        mcol = [j for j in ycols if mon[j]==m_target]
        if not mcol:
            continue
        annual = M[:, ycols].mean(axis=1)
        rr.append(M[:, mcol[0]] / annual)
    if not rr:
        return None
    store_ratio = np.mean(rr, axis=0)
    df = pd.DataFrame({'region': region, 'r': store_ratio})
    return df.groupby('region')['r'].transform('median').values

def forecasts(ti):
    """Return dict of method -> prediction for month ti, using only data < ti."""
    S = seasonal_index(ti)
    mt = (ti+base) % 12
    res = {}
    # deseasonalize history
    deseas = M.copy()
    for j in range(T):
        deseas[:, j] = M[:, j] / S[mon[j]]
    prev = ti-1
    res['carry_prev'] = M[:, prev]
    # global seasonal on single prev month
    res['prev_x_seas'] = deseas[:, prev] * S[mt]
    # denoised level (mean of last K deseasonalized) x seasonal
    for K in [2, 3, 4, 6]:
        cols = [ti-1-i for i in range(K) if ti-1-i >= 0]
        lvl = deseas[:, cols].mean(axis=1)
        res[f'mean{K}deseas_x_seas'] = lvl * S[mt]
    # last-3 deseas with linear trend extrapolation
    cols = [ti-3, ti-2, ti-1]
    if all(c>=0 for c in cols):
        y3 = deseas[:, cols]
        slope = (y3[:,2]-y3[:,0])/2.0
        lvl = y3[:,2] + slope*1.0   # extrapolate 1 step
        res['trend3_deseas_x_seas'] = np.maximum(lvl, deseas[:,cols].min(axis=1)*0.7) * S[mt]
    # regional seasonal instead of global
    rs = regional_seasonal(ti, mt)
    if rs is not None:
        cols = [ti-1-i for i in range(3) if ti-1-i>=0]
        # deseasonalize by global S, level, then re-apply regional ratio * annual-level
        lvl_deseas = deseas[:, cols].mean(axis=1)   # ~ annual avg level
        res['mean3_x_regionalseas'] = lvl_deseas * rs
    return res, S

print('=== CAUSAL BACKTEST (predict month M from months < M only) ===\n')
targets = {14:'Mar-2024', 20:'Sep-2024', 21:'Oct-2024', 22:'Nov-2024',
           23:'Dec-2024', 24:'Jan-2025', 25:'Feb-2025'}
agg = {}
for ti, label in targets.items():
    fc, S = forecasts(ti)
    actual = M[:, ti]
    print(f'-- {label} (ti={ti}) --')
    for name, pred in sorted(fc.items(), key=lambda kv: mape(kv[1], actual)):
        mp = mape(pred, actual)
        agg.setdefault(name, []).append(mp)
        print(f'   {name:28s} MAPE={mp:6.3f}%  score={score(mp):6.2f}')
    print()

print('=== AVERAGE across all causal folds ===')
for name, lst in sorted(agg.items(), key=lambda kv: np.mean(kv[1])):
    print(f'   {name:28s} avg MAPE={np.mean(lst):6.3f}%  (Mar24={agg[name][0]:.3f}%)')
