"""Causal backtest with per-DAY normalization (handles leap year) + blend search."""
import pandas as pd, numpy as np, calendar

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])
region = train.groupby('new_id')['Регион'].first().reindex(piv.index).values

def days_of(mi):
    y, m = (mi+base)//12, (mi+base)%12 + 1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T)])
# weekend (Sat+Sun) count
def wknd_of(mi):
    y, m = (mi+base)//12, (mi+base)%12 + 1
    c = calendar.monthrange(y, m)[1]
    return sum(1 for d in range(1, c+1) if calendar.weekday(y, m, d) >= 5)
WKND = np.array([wknd_of(j) for j in range(T)])

def mape(p, t): return 100*np.mean(np.abs(p/t - 1))
def score(m): return 100*((100-min(m,100))/100)**2

# per-day RTO
PD = M / DAYS[None, :]

def seasonal_perday(ti):
    """Leak-free per-day seasonal index from complete years < ti."""
    S = np.ones(12)
    for m in range(12):
        ratios = []
        for y in sorted(set(yr)):
            ycols = [j for j in range(T) if yr[j]==y and j<ti]
            if len(ycols) < 12: continue
            mcol = [j for j in ycols if mon[j]==m]
            if not mcol: continue
            annual = PD[:, ycols].mean(axis=1)
            ratios.append(PD[:, mcol[0]] / annual)
        if ratios:
            S[m] = np.median(np.concatenate(ratios))
    return S / np.exp(np.mean(np.log(S)))

def methods(ti):
    S = seasonal_perday(ti)
    mt = (ti+base) % 12
    dtgt = days_of(ti)
    pdd = PD.copy()                 # per-day, deseasonalized
    for j in range(T):
        pdd[:, j] = PD[:, j] / S[mon[j]]
    out = {}
    # per-day deseasonalized level (mean of last K) -> reseasonalize -> x days
    for K in [1, 2, 3, 4]:
        cols = [ti-1-i for i in range(K) if ti-1-i>=0]
        lvl = pdd[:, cols].mean(axis=1)
        out[f'pd_mean{K}'] = lvl * S[mt] * dtgt
    # weighted recent (more weight on last)
    if ti>=3:
        cols = [ti-3, ti-2, ti-1]
        w = np.array([1.,2.,3.]); w/=w.sum()
        lvl = (pdd[:, cols]*w).sum(axis=1)
        out['pd_wmean3'] = lvl * S[mt] * dtgt
    return out, S

print('=== CAUSAL BACKTEST with per-day normalization ===\n')
targets = {14:'Mar-2024', 21:'Oct-2024', 22:'Nov-2024', 23:'Dec-2024', 25:'Feb-2025'}
store_pred = {}   # cache for blend
actuals = {}
for ti, label in targets.items():
    m, S = methods(ti)
    actual = M[:, ti]
    actuals[ti] = actual
    store_pred[ti] = m
    print(f'-- {label} --')
    for name, pred in sorted(m.items(), key=lambda kv: mape(kv[1], actual)):
        print(f'   {name:14s} MAPE={mape(pred,actual):6.3f}%  score={score(mape(pred,actual)):.2f}')
    print()

# blend search on Mar-2024 (key) between pd_mean1, pd_mean2, pd_mean3
ti = 14; a = actuals[ti]; mm = store_pred[ti]
best = (99, None)
for w1 in np.arange(0,1.01,0.1):
    for w2 in np.arange(0,1.01-w1+1e-9,0.1):
        w3 = 1-w1-w2
        p = w1*mm['pd_mean1']+w2*mm['pd_mean2']+w3*mm['pd_mean3']
        e = mape(p, a)
        if e<best[0]: best=(e,(round(w1,1),round(w2,1),round(w3,1)))
print(f'BEST blend pd_mean1/2/3 on Mar-2024: w={best[1]} MAPE={best[0]:.3f}% score={score(best[0]):.2f}')

# apply that blend to all folds
w1,w2,w3 = best[1]
print('\nthat blend across folds:')
for ti,label in targets.items():
    mm=store_pred[ti]
    p=w1*mm['pd_mean1']+w2*mm['pd_mean2']+w3*mm['pd_mean3']
    print(f'   {label}: MAPE={mape(p,actuals[ti]):.3f}%  score={score(mape(p,actuals[ti])):.2f}')
