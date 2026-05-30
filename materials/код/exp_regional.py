"""religious + РЕГИОНАЛЬНЫЕ ДИНАМИЧЕСКИЕ признаки (идея из чужих решений).

Добавляем к 53 фичам (без утечки, всё на прошлых данных):
  reg_dev_l1   — PDD магазина / медиана PDD его региона за прошлый месяц (относит. сила)
  reg_rank_l1  — перцентиль магазина внутри региона за прошлый месяц
  reg_mom      — моментум региона: медиана PDD[t-1] / медиана PDD[t-2]
  reg_yoy      — YoY региона: медиана PDD[t-1] / медиана PDD[t-13]
  s_reg_mt     — РЕГИОНАЛЬНЫЙ сезонный индекс целевого месяца
  s_reg_ratio  — региональный сезон / глобальный сезон (регион «сезоннее» среднего?)

Сверяем бэктест Mar-2024 с рекордом religious 3.5601%.
"""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor

np.random.seed(2026); t0=time.time()

LENT={2023:(date(2023,2,27),date(2023,4,15)),2024:(date(2024,3,18),date(2024,5,4)),2025:(date(2025,3,3),date(2025,4,19))}
MASLENITSA={2023:(date(2023,2,20),date(2023,2,26)),2024:(date(2024,3,11),date(2024,3,17)),2025:(date(2025,2,24),date(2025,3,2))}
EASTER={2023:date(2023,4,16),2024:date(2024,5,5),2025:date(2025,4,20)}
def lent_days_overlap(y,m):
    if y not in LENT: return 0
    a,b=LENT[y]; s=max(a,date(y,m,1)); e=min(b,date(y,m,calendar.monthrange(y,m)[1])); return 0 if e<s else (e-s).days+1
def maslenitsa_days_overlap(y,m):
    if y not in MASLENITSA: return 0
    a,b=MASLENITSA[y]; s=max(a,date(y,m,1)); e=min(b,date(y,m,calendar.monthrange(y,m)[1])); return 0 if e<s else (e-s).days+1
def days_to_easter(y,m):
    if y not in EASTER: return 999
    return (EASTER[y]-date(y,m,calendar.monthrange(y,m)[1]//2)).days
WORKDAYS={(2023,1):17,(2023,2):18,(2023,3):22,(2023,4):20,(2023,5):20,(2023,6):21,(2023,7):21,(2023,8):23,(2023,9):21,(2023,10):22,(2023,11):21,(2023,12):21,(2024,1):17,(2024,2):20,(2024,3):20,(2024,4):21,(2024,5):20,(2024,6):19,(2024,7):23,(2024,8):22,(2024,9):21,(2024,10):23,(2024,11):21,(2024,12):21,(2025,1):17,(2025,2):20,(2025,3):21,(2025,4):22,(2025,5):18,(2025,6):19}
CPI_MOM={(2023,1):0.84,(2023,2):0.46,(2023,3):0.37,(2023,4):0.38,(2023,5):0.31,(2023,6):0.37,(2023,7):0.63,(2023,8):0.28,(2023,9):0.87,(2023,10):0.83,(2023,11):1.11,(2023,12):0.73,(2024,1):0.86,(2024,2):0.68,(2024,3):0.39,(2024,4):0.50,(2024,5):0.74,(2024,6):0.64,(2024,7):1.14,(2024,8):0.20,(2024,9):0.48,(2024,10):0.75,(2024,11):1.43,(2024,12):1.32,(2025,1):1.23,(2025,2):0.81}
def cpi_at(y,m): return CPI_MOM.get((y,m),0.0)

train=pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym']=train['Год']*12+(train['Месяц']-1); base=train['ym'].min(); train['mi']=train['ym']-base
piv=train.pivot(index='new_id',columns='mi',values='РТО').sort_index()
stores=piv.index.values; M=piv.values.astype(float); n,T=M.shape
mon=np.array([(c+base)%12 for c in piv.columns]); yr=np.array([(c+base)//12 for c in piv.columns])
STAT={'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный','area':'Торговая площадь, категориальный','region':'Регион','population':'Численность населения','households':'Количество домохозяйств','traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час','marketplaces':'Маркетплейсы, доставки, постаматы (100 м)','medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)','stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)','pyaterochki':'Пятерочки (500 м)','cash':'Количество касс','alcohol':'Флаг алкогольной лицензии'}
st=train.sort_values('mi').groupby('new_id').last()
stat=pd.DataFrame({k:st[v].values for k,v in STAT.items()},index=st.index).reindex(piv.index)
CATS_ST=['open_age','area','region']
reg=stat['region'].astype(str).values           # метки региона по магазину
reg_ser=pd.Series(reg)
BEH={'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке','cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}
def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1; return calendar.monthrange(y,m)[1]
def work_days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1; return WORKDAYS.get((y,m),days_of(mi)*5/7)
DAYS=np.array([days_of(j) for j in range(T+3)]); WDAYS=np.array([work_days_of(j) for j in range(T+3)])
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

def seasonal_region(ti):
    """Региональный сезонный индекс: region x 12, нормирован на geomean=1 по региону."""
    recs=[]
    for y in sorted(set(yr)):
        yc=[j for j in range(T) if yr[j]==y and j<ti]
        if len(yc)<12: continue
        denom=PD[:,yc].mean(axis=1)
        for m in range(12):
            mc=[j for j in yc if mon[j]==m]
            if not mc: continue
            with np.errstate(all='ignore'):
                ratio=PD[:,mc[0]]/denom
            recs.append(pd.DataFrame({'region':reg,'m':m,'r':ratio}))
    df=pd.concat(recs,ignore_index=True)
    Sreg=df.groupby(['region','m'])['r'].median().unstack('m')
    Sreg=Sreg.reindex(columns=range(12))
    # нормировка каждого региона на geomean=1
    with np.errstate(all='ignore'):
        gm=np.exp(np.nanmean(np.log(Sreg.values),axis=1))
    Sreg=Sreg.div(gm,axis=0)
    return Sreg

SREG=None   # region x 12, ставится в fold_predict

def reg_med(vec):
    """медиана вектора по региону, обратно по магазинам."""
    return reg_ser.groupby(reg).transform(lambda s: s).pipe(lambda _: pd.Series(vec).groupby(reg).transform('median')).values

def build(ti,S,PDD):
    f=pd.DataFrame(index=range(n)); mt=(ti+base)%12; ty=(ti+base)//12; tm=mt+1
    L=lambda k: PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last_pd=PD[:,ti-1]; base_pred=(last_pd/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2);f['tr_1_3']=L(1)/L(3);f['tr_2_3']=L(2)/L(3);f['tr_1_7']=L(1)/L(7);f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1);rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0);rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=L(1)/rec3;f['last_over_rec6']=L(1)/rec6;f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'): f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(L(1));f['s_mt']=S[mt];f['s_ratio']=S[mt]/S[(ti-1+base)%12];f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    f['work_days_target']=WDAYS[ti];f['work_days_ratio']=WDAYS[ti]/WDAYS[ti-1];f['weekend_days_target']=DAYS[ti]-WDAYS[ti]
    py,pm=ty,tm-1
    if pm<1: py,pm=py-1,12
    f['cpi_lag1']=cpi_at(py,pm);f['cpi_yoy']=sum(cpi_at((py if pm-k>=0 else py-1),((pm-k-1)%12+1)) for k in range(12))
    f['lent_days']=lent_days_overlap(ty,tm);f['lent_fraction']=f['lent_days']/DAYS[ti];f['maslenitsa_days']=maslenitsa_days_overlap(ty,tm)
    f['days_to_easter']=days_to_easter(ty,tm);f['lent_days_prev']=lent_days_overlap(py,pm);f['masl_days_prev']=maslenitsa_days_overlap(py,pm)
    for k in BEH:
        b=BP[k];b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan);b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan);b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan);b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1;f[k+'_chg']=b1-b2;f[k+'_chg3']=b1-b3;f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))

    # ===== РЕГИОНАЛЬНЫЕ ДИНАМИЧЕСКИЕ ПРИЗНАКИ (новое) =====
    pdd1=PDD[:,ti-1] if ti-1>=0 else np.full(n,np.nan)
    pdd2=PDD[:,ti-2] if ti-2>=0 else np.full(n,np.nan)
    pdd13=PDD[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
    rmed1=pd.Series(pdd1).groupby(reg).transform('median').values
    rmed2=pd.Series(pdd2).groupby(reg).transform('median').values
    rmed13=pd.Series(pdd13).groupby(reg).transform('median').values
    with np.errstate(all='ignore'):
        f['reg_dev_l1']=pdd1/rmed1
        f['reg_mom']=rmed1/rmed2
        f['reg_yoy']=rmed1/rmed13
    f['reg_rank_l1']=pd.Series(pdd1).groupby(reg).rank(pct=True).values
    # региональный сезон целевого месяца
    sreg_mt=SREG[mt].reindex(reg).values if SREG is not None else np.full(n,np.nan)
    sreg_mt=np.where(np.isfinite(sreg_mt), sreg_mt, S[mt])
    f['s_reg_mt']=sreg_mt
    with np.errstate(all='ignore'):
        f['s_reg_ratio']=sreg_mt/S[mt]

    tgt=M[:,ti] if ti<T else None; ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio

CATS=['tgt_month']+CATS_ST
LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,reg_lambda=3.0,verbose=-1,n_jobs=-1)
XGB=dict(objective='reg:absoluteerror',max_depth=7,learning_rate=0.03,n_estimators=1200,reg_lambda=3.0,subsample=0.8,colsample_bytree=0.7,verbosity=0,n_jobs=-1)

def assemble(train_max,S,PDD):
    Xs=[];ys=[]
    for ti in range(2,train_max+1):
        f,bp,tg,r=build(ti,S,PDD); ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
        Xs.append(f[ok]);ys.append(np.log(r[ok]))
    return pd.concat(Xs,ignore_index=True),np.concatenate(ys)

def fold_predict(pred_ti,train_max,label,print_imp=False):
    global SREG
    print(f'--- {label} ---',flush=True)
    S=seasonal(pred_ti);PDD=PD/S[mon][None,:]
    SREG=seasonal_region(pred_ti)
    X,y=assemble(train_max,S,PDD)
    print(f'  train rows: {len(X):,}, features: {X.shape[1]}  [{time.time()-t0:.0f}s]',flush=True)
    for c in CATS: X[c]=X[c].astype('category')
    fv,bv,tv,_=build(pred_ti,S,PDD); Xv=fv.copy()
    for c in CATS: Xv[c]=Xv[c].astype('category')
    lgb_preds=[]; last=None
    for s in [2026,7,42,13,99,1,256,1000,314,42424]:
        m=lgb.LGBMRegressor(random_state=s,**LGB); m.fit(X,y,categorical_feature=CATS); lgb_preds.append(m.predict(Xv)); last=m
    out={'LGB10':bv*np.exp(np.mean(lgb_preds,axis=0))}
    print(f'  LGB×10 done [{time.time()-t0:.0f}s]',flush=True)
    if print_imp:
        imp=pd.DataFrame({'feat':X.columns,'imp':last.feature_importances_}).sort_values('imp',ascending=False)
        print('  Важность РЕГИОНАЛЬНЫХ фичей (gain split count):')
        for col in ['reg_dev_l1','reg_rank_l1','reg_mom','reg_yoy','s_reg_mt','s_reg_ratio']:
            r=imp[imp['feat']==col]; rank=list(imp['feat']).index(col)+1
            if len(r): print(f'    {col}: imp={r["imp"].values[0]}  (ранг {rank}/{len(imp)})',flush=True)
    Xx=X.copy();Xvx=Xv.copy()
    for c in CATS: Xx[c]=Xx[c].cat.codes; Xvx[c]=Xvx[c].cat.codes
    xgb_preds=[]
    for s in [2026,42]:
        xg=XGBRegressor(random_state=s,tree_method='hist',**XGB); xg.fit(Xx,y); xgb_preds.append(xg.predict(Xvx))
    out['XGB2']=bv*np.exp(np.mean(xgb_preds,axis=0))
    print(f'  XGB×2 done [{time.time()-t0:.0f}s]',flush=True)
    out['BASE']=bv
    return out,tv

# ===== БЭКТЕСТ Mar-2024 =====
preds,tv=fold_predict(14,13,'Mar-2024 backtest (+регион)',print_imp=True)
for k,p in preds.items():
    print(f'  {k}: MAPE={mape(p,tv):.4f}%  score={score(mape(p,tv)):.2f}',flush=True)
blend=0.65*preds['LGB10']+0.35*preds['XGB2']
print(f'  BLEND(0.65/0.35): MAPE={mape(blend,tv):.4f}%  score={score(mape(blend,tv)):.2f}',flush=True)
print(f'  >>> religious БЕЗ региона был 3.5601%. Дельта: {mape(blend,tv)-3.5601:+.4f} п.п.',flush=True)
print()

# ===== ФИНАЛ March-2025 =====
preds_f,_=fold_predict(26,25,'FINAL March-2025 (+регион)')
final=0.65*preds_f['LGB10']+0.35*preds_f['XGB2']
sub=pd.DataFrame({'new_id':stores,'rto':final}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_regional.csv',index=False)
import os; os.makedirs('/home/lexeler/test-next-stage/solution_2/candidates',exist_ok=True)
subc=sub.copy(); subc['rto']=subc['rto']*0.985
subc.to_csv('/home/lexeler/test-next-stage/solution_2/candidates/test_regional.csv',index=False)
# сравнение с religious-финалом
try:
    rel=pd.read_csv('/home/lexeler/test-next-stage/sub_religious.csv').sort_values('new_id').reset_index(drop=True)
    c=np.corrcoef(rel.rto, sub.sort_values('new_id').rto)[0,1]
    print(f'corr финала с religious: {c:.5f}',flush=True)
except Exception as e: print('corr skip',e)
print(f'wrote sub_regional.csv + candidates/test_regional.csv (×0.985)  total {time.time()-t0:.0f}s',flush=True)
