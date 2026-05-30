"""Probe data for exploitable structure / estimate the irreducible noise floor."""
import pandas as pd, numpy as np

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
M = piv.values.astype(float)            # stores x 26
logM = np.log(M)
n, T = M.shape
months = np.array([(c+base) % 12 for c in piv.columns])
years  = np.array([(c+base)//12 for c in piv.columns])

def mape(a,b): return 100*np.mean(np.abs(a/b-1))

print(f'stores={n}  months={T}')

# ---- 1. per-store fit: log RTO ~ trend + month dummies, leave-one-out residual ----
# design matrix: intercept, trend, 11 month dummies (drop month 0)
X = np.column_stack([np.ones(T), np.arange(T)] +
                    [(months==m).astype(float) for m in range(1,12)])
# in-sample
beta, *_ = np.linalg.lstsq(X, logM.T, rcond=None)   # (14, n)
fit = X @ beta                                       # (T, n)
resid = logM.T - fit
insample_mape = 100*np.mean(np.abs(np.exp(resid)-1))
print(f'\n[1] per-store trend+seasonal fit (in-sample): MAPE={insample_mape:.3f}%')
# leave-one-out for the LAST point of each store (predict month T-1 from months 0..T-2)
Xtr = X[:-1]; Xte = X[-1]
beta2, *_ = np.linalg.lstsq(Xtr, logM[:, :-1].T, rcond=None)
pred_last = np.exp(Xte @ beta2)
loo_mape = mape(pred_last, M[:, -1])
print(f'    predict last month (Feb-2025) from trend+seasonal of months 0..24: MAPE={loo_mape:.3f}%')
# predict month 14 (March-2024) leaving it out
keep = [i for i in range(T) if i != 14]
beta3, *_ = np.linalg.lstsq(X[keep], logM[:, keep].T, rcond=None)
pred14 = np.exp(X[14] @ beta3)
print(f'    predict March-2024 (trend+seas, leave-out): MAPE={mape(pred14, M[:,14]):.3f}%')

# ---- 2. how stable is the Feb->Mar ratio across years ----
r23 = M[:,2]/M[:,1]    # Mar23/Feb23
r24 = M[:,14]/M[:,13]  # Mar24/Feb24
print(f'\n[2] Feb->Mar ratio: 2023 mean={r23.mean():.4f} std={r23.std():.4f}')
print(f'    Feb->Mar ratio: 2024 mean={r24.mean():.4f} std={r24.std():.4f}')
print(f'    |r24/r23 - 1| mean (=store-SF error)={100*np.mean(np.abs(r24/r23-1)):.3f}%')
print(f'    corr(r23, r24)={np.corrcoef(r23, r24)[0,1]:.3f}')
# if predict r25 = mean(r23,r24): error vs unknown truth unknown, but check r24 vs mean(r22.. n/a)
# proxy: predict r24 with mean of... only r23 available -> already 5.9%

# ---- 3. YoY ratio stability ----
yoy_24 = M[:,13]/M[:,1]    # Feb24/Feb23
yoy_25 = M[:,25]/M[:,13]   # Feb25/Feb24
print(f'\n[3] YoY Feb ratio: 2023->2024 mean={yoy_24.mean():.4f} std={yoy_24.std():.4f}')
print(f'    YoY Feb ratio: 2024->2025 mean={yoy_25.mean():.4f} std={yoy_25.std():.4f}')
print(f'    corr(yoy_24, yoy_25)={np.corrcoef(yoy_24, yoy_25)[0,1]:.3f}')

# ---- 4. exact duplicate RTO values (leak check) ----
allv = train['РТО'].values
u, cnt = np.unique(allv, return_counts=True)
print(f'\n[4] RTO values: {len(allv)} total, {len(u)} unique, max repeat={cnt.max()}')

# ---- 5. decimal structure ----
cents = np.round((allv - np.floor(allv))*100).astype(int)
print(f'    cents distribution uniform? unique cents={len(np.unique(cents))}, '
      f'min/max count ratio={np.bincount(cents).min()}/{np.bincount(cents).max()}')

# ---- 6. theoretical best: predict March-2025 ratio with mean(r23,r24) per store ----
# we can't validate 2025, but validate the analogous: predict r24 using r23 only vs
# predict r24 using region-pooled r23
print(f'\n[6] for March-2025 we will have BOTH r23 and r24 -> mean is more stable.')
print(f'    spread between the two years per store: mean|r24-r23|/avg = '
      f'{100*np.mean(np.abs(r24-r23)/((r24+r23)/2)):.3f}%')
