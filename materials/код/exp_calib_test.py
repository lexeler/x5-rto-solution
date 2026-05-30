"""Быстрый тест калибровок под MAPE на бэктесте Mar-2024.
Урезанный ансамбль (LGB×5 + XGB×1) -> сырой прогноз. Фит калибровки на половине
магазинов, замер MAPE на отложенной половине. Сравниваем с глобальной alpha."""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor
from sklearn.isotonic import IsotonicRegression
np.random.seed(2026); t0=time.time()

LENT={2023:(date(2023,2,27),date(2023,4,15)),2024:(date(2024,3,18),date(2024,5,4)),2025:(date(2025,3,3),date(2025,4,19))}
MASL={2023:(date(2023,2,20),date(2023,2,26)),2024:(date(2024,3,11),date(2024,3,17)),2025:(date(2025,2,24),date(2025,3,2))}
EAST={2023:date(2023,4,16),2024:date(2024,5,5),2025:date(2025,4,20)}
def lo(P,y,m):
    if y not in P:return 0
    a,b=P[y];s=max(a,date(y,m,1));e=min(b,date(y,m,calendar.monthrange(y,m)[1]));return 0 if e<s else (e-s).days+1
def d2e(y,m):
    if y not in EAST:return 999
    return (EAST[y]-date(y,m,calendar.monthrange(y,m)[1]//2)).days
WD={(2023,1):17,(2023,2):18,(2023,3):22,(2023,4):20,(2023,5):20,(2023,6):21,(2023,7):21,(2023,8):23,(2023,9):21,(2023,10):22,(2023,11):21,(2023,12):21,(2024,1):17,(2024,2):20,(2024,3):20,(2024,4):21,(2024,5):20,(2024,6):19,(2024,7):23,(2024,8):22,(2024,9):21,(2024,10):23,(2024,11):21,(2024,12):21,(2025,1):17,(2025,2):20,(2025,3):21,(2025,4):22,(2025,5):18,(2025,6):19}
CPI={(2023,1):0.84,(2023,2):0.46,(2023,3):0.37,(2023,4):0.38,(2023,5):0.31,(2023,6):0.37,(2023,7):0.63,(2023,8):0.28,(2023,9):0.87,(2023,10):0.83,(2023,11):1.11,(2023,12):0.73,(2024,1):0.86,(2024,2):0.68,(2024,3):0.39,(2024,4):0.50,(2024,5):0.74,(2024,6):0.64,(2024,7):1.14,(2024,8):0.20,(2024,9):0.48,(2024,10):0.75,(2024,11):1.43,(2024,12):1.32,(2025,1):1.23,(2025,2):0.81}
def cpa(y,m):return CPI.get((y,m),0.0)

train=pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym']=train['Год']*12+(train['Месяц']-1);base=train['ym'].min();train['mi']=train['ym']-base
piv=train.pivot(index='new_id',columns='mi',values='РТО').sort_index()
stores=piv.index.values;M=piv.values.astype(float);n,T=M.shape
mon=np.array([(c+base)%12 for c in piv.columns]);yr=np.array([(c+base)//12 for c in piv.columns])
STAT={'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный','area':'Торговая площадь, категориальный','region':'Регион','population':'Численность населения','households':'Количество домохозяйств','traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час','marketplaces':'Маркетплейсы, доставки, постаматы (100 м)','medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)','stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)','pyaterochki':'Пятерочки (500 м)','cash':'Количество касс','alcohol':'Флаг алкогольной лицензии'}
st=train.sort_values('mi').groupby('new_id').last()
stat=pd.DataFrame({k:st[v].values for k,v in STAT.items()},index=st.index).reindex(piv.index)
BEH={'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке','cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}
def don(mi):
    y,m=(mi+base)//12,(mi+base)%12+1;return calendar.monthrange(y,m)[1]
def wdn(mi):
    y,m=(mi+base)//12,(mi+base)%12+1;return WD.get((y,m),don(mi)*5/7)
DAYS=np.array([don(j) for j in range(T+3)]);WDAYS=np.array([wdn(j) for j in range(T+3)]);PD=M/DAYS[None,:T]
def mape(p,t):return 100*np.mean(np.abs(p/t-1))
def seasonal(ti):
    S=np.ones(12)
    for m in range(12):
        rr=[]
        for y in sorted(set(yr)):
            yc=[j for j in range(T) if yr[j]==y and j<ti]
            if len(yc)<12:continue
            mc=[j for j in yc if mon[j]==m]
            if not mc:continue
            rr.append(PD[:,mc[0]]/PD[:,yc].mean(axis=1))
        if rr:S[m]=np.median(np.concatenate(rr))
    return S/np.exp(np.mean(np.log(S)))
def build(ti,S,PDD):
    f=pd.DataFrame(index=range(n));mt=(ti+base)%12;ty=(ti+base)//12;tm=mt+1
    L=lambda k:PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last=PD[:,ti-1];bp=(last/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2);f['tr_1_3']=L(1)/L(3);f['tr_2_3']=L(2)/L(3);f['tr_1_7']=L(1)/L(7);f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1);rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0);rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=L(1)/rec3;f['last_over_rec6']=L(1)/rec6;f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(L(1));f['s_mt']=S[mt];f['s_ratio']=S[mt]/S[(ti-1+base)%12];f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    f['work_days_target']=WDAYS[ti];f['work_days_ratio']=WDAYS[ti]/WDAYS[ti-1];f['weekend_days_target']=DAYS[ti]-WDAYS[ti]
    py,pm=ty,tm-1
    if pm<1:py,pm=py-1,12
    f['cpi_lag1']=cpa(py,pm);f['cpi_yoy']=sum(cpa((py if pm-k>=0 else py-1),((pm-k-1)%12+1)) for k in range(12))
    f['lent_days']=lo(LENT,ty,tm);f['lent_fraction']=f['lent_days']/DAYS[ti];f['maslenitsa_days']=lo(MASL,ty,tm)
    f['days_to_easter']=d2e(ty,tm);f['lent_days_prev']=lo(LENT,py,pm);f['masl_days_prev']=lo(MASL,py,pm)
    for k in BEH:
        b=BP[k];b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan);b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan);b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan);b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1;f[k+'_chg']=b1-b2;f[k+'_chg3']=b1-b3;f[k+'_yoy']=b1-b13
    for k in STAT:f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None;ratio=(tgt/bp) if tgt is not None else None
    return f,bp,tgt,ratio
CATS=['tgt_month','open_age','area','region']
LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,reg_lambda=3.0,verbose=-1,n_jobs=-1)
XGB=dict(objective='reg:absoluteerror',max_depth=7,learning_rate=0.03,n_estimators=1200,reg_lambda=3.0,subsample=0.8,colsample_bytree=0.7,verbosity=0,n_jobs=-1)

# ---- бэктест Mar-2024 (ti=14), train<=13 ----
pred_ti,train_max=14,13
S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
Xs,ys=[],[]
for ti in range(2,train_max+1):
    f,bp,tg,r=build(ti,S,PDD);ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp);Xs.append(f[ok]);ys.append(np.log(r[ok]))
X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
for c in CATS:X[c]=X[c].astype('category')
fv,bv,tv,_=build(pred_ti,S,PDD);Xv=fv.copy()
for c in CATS:Xv[c]=Xv[c].astype('category')
cv6=fv['cv6'].values.astype(float)
print(f'train {X.shape} [{time.time()-t0:.0f}s] обучаю LGB×5...',flush=True)
lgbp=[]
for s in [2026,7,42,13,99]:
    m=lgb.LGBMRegressor(random_state=s,**LGB);m.fit(X,y,categorical_feature=CATS);lgbp.append(m.predict(Xv))
pred_lgb=bv*np.exp(np.mean(lgbp,axis=0))
Xx=X.copy();Xvx=Xv.copy()
for c in CATS:Xx[c]=Xx[c].cat.codes;Xvx[c]=Xvx[c].cat.codes
xg=XGBRegressor(random_state=2026,tree_method='hist',**XGB);xg.fit(Xx,y);pred_xgb=bv*np.exp(xg.predict(Xvx))
raw=0.65*pred_lgb+0.35*pred_xgb
print(f'LGB×5+XGB×1 done [{time.time()-t0:.0f}s]',flush=True)

# ---- калибровки: фит на половине магазинов, замер на другой ----
ok=np.isfinite(raw)&np.isfinite(tv)&(tv>0)
raw,tv2,cv=raw[ok],tv[ok],cv6[ok]
cv=np.nan_to_num(cv,nan=np.nanmedian(cv[np.isfinite(cv)]))
N=len(raw);rng=np.random.RandomState(0);perm=rng.permutation(N);tr=perm[:N//2];te=perm[N//2:]
def best_alpha(p,t):
    a=np.linspace(0.95,1.02,141);return a[np.argmin([mape(p*x,t) for x in a])]
print('\n=== РЕЗУЛЬТАТЫ (MAPE на ОТЛОЖЕННОЙ половине магазинов) ===',flush=True)
print(f'  сырой ×0.985:           {mape(raw[te]*0.985,tv2[te]):.4f}%',flush=True)
a_g=best_alpha(raw[tr],tv2[tr]);print(f'  глобальная α* ({a_g:.3f}):    {mape(raw[te]*a_g,tv2[te]):.4f}%',flush=True)
# cv-дециальная α
edges=np.quantile(cv[tr],np.linspace(0,1,11))
def cv_bin(x):return np.clip(np.digitize(x,edges[1:-1]),0,9)
btr=cv_bin(cv[tr]);bte=cv_bin(cv[te]);alpha_b=np.array([best_alpha(raw[tr][btr==d],tv2[tr][btr==d]) if (btr==d).sum()>30 else a_g for d in range(10)])
pred_cv=raw[te]*alpha_b[bte]
print(f'  α по 10 дециль-cv:       {mape(pred_cv,tv2[te]):.4f}%   (α от {alpha_b.min():.3f} до {alpha_b.max():.3f})',flush=True)
# линейная α(z(cv))
z=(cv-np.mean(cv[tr]))/(np.std(cv[tr])+1e-9)
best=(1e9,None)
for a in np.linspace(0.965,1.0,36):
    for b in np.linspace(-0.04,0.02,31):
        al=a+b*z[tr];m_=mape(raw[tr]*al,tv2[tr])
        if m_<best[0]:best=(m_,(a,b))
a,b=best[1];pred_lin=raw[te]*(a+b*z[te])
print(f'  линейная α(cv) a={a:.3f},b={b:+.3f}: {mape(pred_lin,tv2[te]):.4f}%',flush=True)
# изотоническая predicted->actual (на сыром, без α)
iso=IsotonicRegression(out_of_bounds='clip');iso.fit(raw[tr],tv2[tr]);pred_iso=iso.predict(raw[te])
print(f'  изотоническая:           {mape(pred_iso,tv2[te]):.4f}%',flush=True)
# изотоническая + глоб α
a_i=best_alpha(iso.predict(raw[tr]),tv2[tr]);pred_iso2=iso.predict(raw[te])*a_i
print(f'  изотоническая × α({a_i:.3f}):  {mape(pred_iso2,tv2[te]):.4f}%',flush=True)
print(f'\n  (религиозный полный ансамбль ×0.985 на полном фолде = 3.5601%; тут урезанный LGB×5, baseline своя)',flush=True)
print(f'total {time.time()-t0:.0f}s',flush=True)
