"""v2: regional per-day seasonal index + multi-seed LGBM correction. Honest causal backtest."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb

np.random.seed(2026)
t0 = time.time()
train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1)
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])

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
reg = stat['region'].astype('category')
reg_codes = reg.cat.codes.values
n_reg = len(reg.cat.categories)
CATS_ST = ['open_age','area','region']

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
PD = M / DAYS[None,:T]

def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

def seasonal_global(ti):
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

def seasonal_regional(ti, Sg, k=40.0):
    """Per-region per-month seasonal, shrunk toward global Sg."""
    Sr=np.tile(Sg,(n_reg,1))   # n_reg x 12
    for m in range(12):
        store_ratio=np.full(n,np.nan)
        cnt=np.zeros(n)
        acc=np.zeros(n)
        for y in sorted(set(yr)):
            yc=[j for j in range(T) if yr[j]==y and j<ti]
            if len(yc)<12: continue
            mc=[j for j in yc if mon[j]==m]
            if not mc: continue
            acc+=PD[:,mc[0]]/PD[:,yc].mean(axis=1); cnt+=1
        with np.errstate(all='ignore'):
            store_ratio=acc/cnt
        df=pd.DataFrame({'r':reg_codes,'v':store_ratio}).dropna()
        g=df.groupby('r')['v'].agg(['median','count'])
        for r,row in g.iterrows():
            Sr[r,m]=(row['count']*row['median']+k*Sg[m])/(row['count']+k)
    # renormalize each region geomean=1
    Sr=Sr/np.exp(np.mean(np.log(Sr),axis=1,keepdims=True))
    return Sr

LGB=dict(objective='regression_l1',num_leaves=31,learning_rate=0.02,feature_fraction=0.7,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=200,n_estimators=900,
    reg_lambda=5.0,verbose=-1,n_jobs=-1)

def build(ti,Sg,Sr,PDDg):
    f=pd.DataFrame(index=range(n))
    mt=(ti+base)%12; ml=(ti-1+base)%12
    L=lambda k: PD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last=L(1)
    s_reg_tgt=Sr[reg_codes,mt]; s_reg_last=Sr[reg_codes,ml]
    dtgt=DAYS[ti]
    # base: regional-seasonal forecast
    base_pred=(last/s_reg_last)*s_reg_tgt*dtgt
    # global-seasonal forecast (as feature ratio)
    base_glob=(last/Sg[ml])*Sg[mt]*dtgt
    f['glob_over_reg']=base_glob/base_pred
    pdd=PDDg
    Ld=lambda k: pdd[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    f['tr_1_2']=Ld(1)/Ld(2); f['tr_1_3']=Ld(1)/Ld(3); f['tr_2_3']=Ld(2)/Ld(3)
    f['tr_1_7']=Ld(1)/Ld(7); f['tr_1_13']=Ld(1)/Ld(13)
    rec3=np.nanmean(np.c_[Ld(1),Ld(2),Ld(3)],axis=1)
    rec6=np.nanmean(np.c_[[Ld(k) for k in range(1,7)]],axis=0)
    rec12=np.nanmean(np.c_[[Ld(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=Ld(1)/rec3; f['last_over_rec6']=Ld(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[Ld(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(last)
    f['s_reg_tgt']=s_reg_tgt; f['s_ratio']=s_reg_tgt/s_reg_last
    f['days_ratio']=dtgt/DAYS[ti-1]
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None
    ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio

CATS=['tgt_month']+CATS_ST

def run(pred_ti,train_max,seeds=(2026,7,42)):
    Sg=seasonal_global(pred_ti)
    Sr=seasonal_regional(pred_ti,Sg)
    PDDg=PD/Sg[mon][None,:]
    Xs=[];ys=[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,Sg,Sr,PDDg)
        ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
        Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,Sg,Sr,PDDg)
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')
    preds=[]
    for s in seeds:
        m=lgb.LGBMRegressor(random_state=s,**LGB)
        m.fit(X,y,categorical_feature=CATS)
        preds.append(m.predict(Xv))
    corr=np.mean(preds,axis=0)
    return bv,bv*np.exp(corr),tv

print('=== CAUSAL BACKTEST v2 (regional seasonal + multiseed) ===',flush=True)
for pti,lab,tmax in [(14,'Mar-2024',13),(22,'Nov-2024',21),(23,'Dec-2024',22),(25,'Feb-2025',24)]:
    bv,full,tv=run(pti,tmax)
    print(f'  {lab}: base_reg={mape(bv,tv):.3f}% ({score(mape(bv,tv)):.2f})  '
          f'+LGBM={mape(full,tv):.3f}% ({score(mape(full,tv)):.2f})   [{time.time()-t0:.0f}s]',flush=True)

print('=== FINAL March-2025 ===',flush=True)
bv,full,_=run(26,25)
sub=pd.DataFrame({'new_id':stores,'rto':full}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_v2.csv',index=False)
print(f'wrote sub_v2.csv  mean(pred/Feb25)={np.mean(full/M[:,25]):.4f}  total {time.time()-t0:.0f}s')
