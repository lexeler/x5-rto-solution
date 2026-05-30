"""Creative investigation: behavioral lead, common factor, within-month determinism, value structure."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb

np.random.seed(2026)
t0=time.time()
train=pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym']=train['Год']*12+(train['Месяц']-1)
base=train['ym'].min()
train['mi']=train['ym']-base
piv=train.pivot(index='new_id',columns='mi',values='РТО').sort_index()
stores=piv.index.values
M=piv.values.astype(float)
n,T=M.shape
mon=np.array([(c+base)%12 for c in piv.columns])
yr=np.array([(c+base)//12 for c in piv.columns])
def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS=np.array([days_of(j) for j in range(T+2)])
PD=M/DAYS[None,:T]
def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

# behavioral pivots
BEH={'promo':'Среднее количество промо товаров в чеке',
     'items':'Среднее количество товаров в чеке',
     'cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

S_full=np.ones(12)
for m in range(12):
    rr=[]
    for y in sorted(set(yr)):
        yc=[j for j in range(T) if yr[j]==y]
        if len(yc)<12: continue
        mc=[j for j in yc if mon[j]==m]
        if mc: rr.append(PD[:,mc[0]]/PD[:,yc].mean(axis=1))
    if rr: S_full[m]=np.median(np.concatenate(rr))
S_full=S_full/np.exp(np.mean(np.log(S_full)))
D=PD/S_full[mon][None,:]            # deseasonalized per-day
innov=np.log(D[:,1:]/D[:,:-1])      # n x (T-1) log innovations

print('='*60)
print('[A] Does Feb behavioral predict the March-type innovation?')
# pool (store, t): innovation at t  vs behavioral at t-1
rows_inn=[]; feats={}
for k in BEH: feats[k+'_lvl']=[]; feats[k+'_chg']=[]
for t in range(2,T):           # innovation index t-1 in innov array
    inv=innov[:,t-1]
    rows_inn.append(inv)
    for k in BEH:
        b=BP[k]
        feats[k+'_lvl'].append(b[:,t-1])
        feats[k+'_chg'].append(b[:,t-1]-b[:,t-2])
inn=np.concatenate(rows_inn)
for k in feats:
    fv=np.concatenate(feats[k])
    ok=np.isfinite(fv)&np.isfinite(inn)
    c=np.corrcoef(fv[ok],inn[ok])[0,1]
    print(f'   corr(innovation, {k:14s}) = {c:+.4f}')

print()
print('='*60)
print('[B] Common monthly factor: variance of innovation explained by month / region')
reg=train.groupby('new_id')['Регион'].first().reindex(piv.index).astype('category').cat.codes.values
allv=innov.flatten()
tot_var=np.nanvar(allv)
# month fixed effect
mfx=np.zeros_like(innov)
for t in range(innov.shape[1]):
    mfx[:,t]=np.nanmedian(innov[:,t])
resid_m=innov-mfx
print(f'   total innovation var          = {tot_var:.5f}  (std {np.sqrt(tot_var):.4f})')
print(f'   after removing month-median   = {np.nanvar(resid_m):.5f}  (std {np.sqrt(np.nanvar(resid_m)):.4f})')
print(f'   -> month common factor explains {100*(1-np.nanvar(resid_m)/tot_var):.1f}% of innovation variance')
# region x month
resid_rm=resid_m.copy()
for t in range(innov.shape[1]):
    df=pd.DataFrame({'r':reg,'v':resid_m[:,t]})
    med=df.groupby('r')['v'].transform('median').values
    resid_rm[:,t]=resid_m[:,t]-med
print(f'   after removing region x month = {np.nanvar(resid_rm):.5f}  (std {np.sqrt(np.nanvar(resid_rm)):.4f})')
print(f'   -> region adds {100*(np.nanvar(resid_m)-np.nanvar(resid_rm))/tot_var:.1f}% more')
print(f'   IRREDUCIBLE idiosyncratic std = {np.sqrt(np.nanvar(resid_rm)):.4f}  -> ~{0.8*np.sqrt(np.nanvar(resid_rm))*100:.2f}% MAPE floor')

print()
print('='*60)
print('[C] Within-month: how well do FEATURES explain RTO cross-sectionally?')
FEAT=['Среднее количество промо товаров в чеке','Среднее количество товаров в чеке',
      'Среднее количество отмен','Рабочие часы в день','Численность населения',
      'Количество домохозяйств','Трафик пеший, в час','Трафик авто, в час',
      'Маркетплейсы, доставки, постаматы (100 м)','Медицинские уч. и аптеки (300 м)',
      'Школы (300 м)','Остановки (300 м)','Продуктовые магазины (500 м)',
      'Пятерочки (500 м)','Количество касс','Флаг алкогольной лицензии']
d24=train[train['mi']==13]   # Feb 2024
X=d24[FEAT].values; y=d24['РТО'].values
idx=np.arange(len(y)); np.random.shuffle(idx)
tr,te=idx[:14000],idx[14000:]
m=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.05,num_leaves=63,verbose=-1)
m.fit(X[tr],np.log(y[tr]))
pr=np.exp(m.predict(X[te]))
print(f'   LGBM RTO ~ features (one month, no history): MAPE={mape(pr,y[te]):.3f}%')
print('   (if this were ~1-2%, RTO would be near-deterministic from features)')

print()
print('='*60)
print('[D] RTO value structure')
v=train['РТО'].values
cents=np.round((v-np.floor(v))*100).astype(int)
print(f'   unique cent values: {len(np.unique(cents))}/100')
intpart=np.floor(v).astype(np.int64)
for g in [2,5,10,100,1000]:
    print(f'   share divisible by {g}: {100*np.mean(intpart%g==0):.2f}%')
print(f'   total time {time.time()-t0:.0f}s')
