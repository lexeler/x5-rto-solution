"""v4: multi-horizon training augmentation. Train to predict each month from h=1,2,3 months back.
Predict March-2025 with h=1. Honest causal backtest."""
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

STAT={'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный',
      'area':'Торговая площадь, категориальный','region':'Регион',
      'population':'Численность населения','households':'Количество домохозяйств',
      'traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час',
      'marketplaces':'Маркетплейсы, доставки, постаматы (100 м)',
      'medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)',
      'stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)',
      'pyaterochki':'Пятерочки (500 м)','cash':'Количество касс',
      'alcohol':'Флаг алкогольной лицензии'}
st=train.sort_values('mi').groupby('new_id').last()
stat=pd.DataFrame({k:st[v].values for k,v in STAT.items()},index=st.index).reindex(piv.index)
CATS_ST=['open_age','area','region']
BEH={'promo':'Среднее количество промо товаров в чеке',
     'items':'Среднее количество товаров в чеке',
     'cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1
    return calendar.monthrange(y,m)[1]
DAYS=np.array([days_of(j) for j in range(T+3)])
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

LGB=dict(objective='regression_l1',num_leaves=31,learning_rate=0.02,feature_fraction=0.7,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=200,n_estimators=900,
    reg_lambda=5.0,verbose=-1,n_jobs=-1)

def build(ti,anchor,S,PDD):
    """Predict month ti using data up to `anchor` (anchor = last known month). horizon = ti-anchor."""
    h=ti-anchor
    f=pd.DataFrame(index=range(n))
    mt=(ti+base)%12
    # lag j relative to anchor (j=0 is anchor month)
    L=lambda j: PDD[:,anchor-j] if anchor-j>=0 else np.full(n,np.nan)
    last_pd=PD[:,anchor]
    base_pred=(last_pd/S[(anchor+base)%12])*S[mt]*DAYS[ti]
    f['horizon']=h
    f['tr_0_1']=L(0)/L(1);f['tr_0_2']=L(0)/L(2);f['tr_1_2']=L(1)/L(2)
    f['tr_0_6']=L(0)/L(6);f['tr_0_12']=L(0)/L(12)
    rec3=np.nanmean(np.c_[L(0),L(1),L(2)],axis=1)
    rec6=np.nanmean(np.c_[[L(k) for k in range(0,6)]],axis=0)
    rec12=np.nanmean(np.c_[[L(k) for k in range(0,12)]],axis=0)
    f['last_over_rec3']=L(0)/rec3;f['last_over_rec6']=L(0)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(0,6)]],axis=0)/rec6
    f['log_level']=np.log(L(0))
    f['s_mt']=S[mt];f['s_ratio']=S[mt]/S[(anchor+base)%12]
    f['days_ratio']=DAYS[ti]/DAYS[anchor]
    for k in BEH:
        b=BP[k]
        b0=b[:,anchor] if anchor>=0 else np.full(n,np.nan)
        b1=b[:,anchor-1] if anchor-1>=0 else np.full(n,np.nan)
        b12=b[:,anchor-12] if anchor-12>=0 else np.full(n,np.nan)
        f[f'{k}_l0']=b0;f[f'{k}_chg']=b0-b1;f[f'{k}_yoy']=b0-b12
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None
    ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio
CATS=['tgt_month']+CATS_ST

def run(pred_ti,train_max,horizons=(1,2,3),seeds=(2026,7,42)):
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    Xs=[];ys=[]
    for ti in range(2,train_max+1):
        for h in horizons:
            anc=ti-h
            if anc<0: continue
            f,bp,tg,r=build(ti,anc,S,PDD)
            ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
            Xs.append(f[ok]);ys.append(np.log(r[ok]))
    X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,pred_ti-1,S,PDD)   # predict with horizon 1
    Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')
    pr=[]
    for s in seeds:
        m=lgb.LGBMRegressor(random_state=s,**LGB);m.fit(X,y,categorical_feature=CATS)
        pr.append(m.predict(Xv))
    return bv,bv*np.exp(np.mean(pr,axis=0)),tv

print('=== v4: multi-horizon training (h=1,2,3) vs v3 (h=1 only) ===',flush=True)
for pti,lab,tmax in [(14,'Mar-2024',13),(22,'Nov-2024',21),(23,'Dec-2024',22),(25,'Feb-2025',24)]:
    bv,full,tv=run(pti,tmax,horizons=(1,2,3))
    bv1,full1,_=run(pti,tmax,horizons=(1,))
    print(f'  {lab}: h=1only {mape(full1,tv):.3f}% ({score(mape(full1,tv)):.2f})  |  '
          f'h=1,2,3 {mape(full,tv):.3f}% ({score(mape(full,tv)):.2f})   [{time.time()-t0:.0f}s]',flush=True)

print('=== FINAL March-2025 (multi-horizon) ===',flush=True)
bv,full,_=run(26,25,horizons=(1,2,3))
sub=pd.DataFrame({'new_id':stores,'rto':full}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_v4.csv',index=False)
print(f'wrote sub_v4.csv  mean(pred/Feb25)={np.mean(full/M[:,25]):.4f}  total {time.time()-t0:.0f}s')
