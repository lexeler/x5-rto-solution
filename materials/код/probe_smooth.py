"""Is the deseasonalized series a pure random walk (mean1 optimal) or RW+noise (smoothing helps)?
Test exponential smoothing / Holt vs mean1 on causal folds."""
import pandas as pd, numpy as np, calendar

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base)%12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS=np.array([days_of(j) for j in range(T+2)])
PD=M/DAYS[None,:T]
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

# deseasonalized per-day series (use full-data seasonal, fine for autocorr probe)
S_full=seasonal(T)
D=PD/S_full[mon][None,:]
logD=np.log(D)
dif=np.diff(logD,axis=1)   # month-over-month log change, n x (T-1)

# lag-1 autocorrelation of the changes, per store, then averaged
ac=[]
for i in range(n):
    x=dif[i]; x=x-x.mean()
    c0=np.dot(x,x)
    c1=np.dot(x[:-1],x[1:])
    if c0>0: ac.append(c1/c0)
ac=np.array(ac)
print(f'lag-1 autocorr of deseasonalized log-changes: mean={ac.mean():.3f}  median={np.median(ac):.3f}')
print('  ~0  => pure random walk (last value optimal, no denoising possible)')
print('  <0  => observation noise present (smoothing helps)')
print(f'std of monthly log-change: {dif.std():.4f}  (= per-month volatility)\n')

# ---- causal test: mean1 vs SES vs Holt ----
def ses(series_cols, alpha):
    """simple exp smoothing over given column indices (ascending); return level at end."""
    l=D[:,series_cols[0]].copy()
    for c in series_cols[1:]:
        l=alpha*D[:,c]+(1-alpha)*l
    return l

def holt(series_cols, alpha, beta):
    l=D[:,series_cols[0]].copy()
    b=D[:,series_cols[1]]-D[:,series_cols[0]]
    for c in series_cols[2:]:
        lp=l
        l=alpha*D[:,c]+(1-alpha)*(l+b)
        b=beta*(l-lp)+(1-beta)*b
    return l,b

print('=== CAUSAL: base-level method vs actual (predict month ti) ===')
for ti,label in [(14,'Mar-2024'),(22,'Nov-2024'),(23,'Dec-2024'),(25,'Feb-2025')]:
    S=seasonal(ti)
    Dl=PD/S[mon][None,:]
    cols=list(range(0,ti))            # all months before ti
    mt=(ti+base)%12; dtgt=days_of(ti)
    actual=M[:,ti]
    # mean1
    p_m1=Dl[:,ti-1]*S[mt]*dtgt
    res={'mean1':mape(p_m1,actual)}
    # SES sweep
    for a in [0.3,0.5,0.7,0.85]:
        l=Dl[:,cols[0]].copy()
        for c in cols[1:]: l=a*Dl[:,c]+(1-a)*l
        res[f'SES a={a}']=mape(l*S[mt]*dtgt,actual)
    # Holt sweep
    for a in [0.5,0.7,0.85]:
        for b in [0.1,0.3]:
            l=Dl[:,cols[0]].copy(); bb=Dl[:,cols[1]]-Dl[:,cols[0]]
            for c in cols[2:]:
                lp=l; l=a*Dl[:,c]+(1-a)*(l+bb); bb=b*(l-lp)+(1-b)*bb
            res[f'Holt a={a},b={b}']=mape((l+bb)*S[mt]*dtgt,actual)
    bestname=min(res,key=res.get)
    print(f'  {label}: mean1={res["mean1"]:.3f}%  | best={bestname} {res[bestname]:.3f}% ({score(res[bestname]):.2f})')
    for k in sorted(res,key=res.get)[:4]:
        print(f'       {k:16s} {res[k]:.3f}%')
