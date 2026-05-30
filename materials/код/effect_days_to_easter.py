# -*- coding: utf-8 -*-
"""Как days_to_easter (дни до Пасхи) влияет на прогноз РТО — по модели LightGBM.

Считаем:
  1) PDP (частичная зависимость): гоним days_to_easter по сетке, держим остальные
     признаки как есть, смотрим средний прогноз log(РТО/база) -> переводим в % к РТО.
  2) SHAP-зависимость: вклад days_to_easter в прогноз по обучающим строкам.
Обучаем ОДНУ LightGBM (seed 2026) на полных 446k — как в shap-анализе.
"""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

np.random.seed(2026); t0=time.time()
SERIF='Noto Serif'; MONO='DejaVu Sans Mono'
plt.rcParams['font.family']='Noto Sans'; plt.rcParams['axes.unicode_minus']=False

# ---- календари (как в финальной модели) ----
LENT={2023:(date(2023,2,27),date(2023,4,15)),2024:(date(2024,3,18),date(2024,5,4)),2025:(date(2025,3,3),date(2025,4,19))}
MASLENITSA={2023:(date(2023,2,20),date(2023,2,26)),2024:(date(2024,3,11),date(2024,3,17)),2025:(date(2025,2,24),date(2025,3,2))}
EASTER={2023:date(2023,4,16),2024:date(2024,5,5),2025:date(2025,4,20)}
def _ov(p,y,m):
    if y not in p: return 0
    a,b=p[y]; s=max(a,date(y,m,1)); e=min(b,date(y,m,calendar.monthrange(y,m)[1]))
    return 0 if e<s else (e-s).days+1
def lent_days_in(y,m): return _ov(LENT,y,m)
def masl_days_in(y,m): return _ov(MASLENITSA,y,m)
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
BEH={'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке','cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}
def days_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1; return calendar.monthrange(y,m)[1]
def wd_of(mi):
    y,m=(mi+base)//12,(mi+base)%12+1; return WORKDAYS.get((y,m),days_of(mi)*5/7)
DAYS=np.array([days_of(j) for j in range(T+3)]); WDAYS=np.array([wd_of(j) for j in range(T+3)])
PD=M/DAYS[None,:T]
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
S=seasonal(26); PDD=PD/S[mon][None,:]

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
    f['lent_days']=lent_days_in(ty,tm);f['lent_fraction']=f['lent_days']/DAYS[ti];f['maslenitsa_days']=masl_days_in(ty,tm)
    f['days_to_easter']=days_to_easter(ty,tm);f['lent_days_prev']=lent_days_in(py,pm);f['masl_days_prev']=masl_days_in(py,pm)
    for k in BEH:
        b=BP[k];b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan);b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan);b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan);b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1;f[k+'_chg']=b1-b2;f[k+'_chg3']=b1-b3;f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None; ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio
CATS=['tgt_month','open_age','area','region']

Xs,ys=[],[]
for ti in range(2,26):
    f,bp,tg,r=build(ti,S,PDD); ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
    Xs.append(f[ok]); ys.append(np.log(r[ok]))
X=pd.concat(Xs,ignore_index=True); y=np.concatenate(ys)
for c in CATS: X[c]=X[c].astype('category')
print(f'train {X.shape}, days_to_easter range: {X.days_to_easter.min():.0f}..{X.days_to_easter.max():.0f}  [{time.time()-t0:.0f}s]',flush=True)

LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,reg_lambda=3.0,verbose=-1,n_jobs=-1)
model=lgb.LGBMRegressor(random_state=2026,**LGB); model.fit(X,y,categorical_feature=CATS)
print(f'LGB trained [{time.time()-t0:.0f}s]',flush=True)

# ---------- PDP: средний прогноз при разных days_to_easter ----------
samp = X.sample(40000, random_state=1).reset_index(drop=True)
grid = np.arange(-240,101,5)
pdp=[]
for g in grid:
    s2=samp.copy(); s2['days_to_easter']=g
    pdp.append(model.predict(s2).mean())
pdp=np.array(pdp)                      # средний log(РТО/база)
ref=pdp[np.argmin(np.abs(grid-0))]     # нормируем к days_to_easter=0
eff_pct=(np.exp(pdp-ref)-1)*100        # эффект на РТО, % относительно g=0

mar_val=36
pdp_mar=model.predict(samp.assign(days_to_easter=mar_val)).mean()
print('\n=== PDP: эффект days_to_easter на РТО (отн. значения 0) ===',flush=True)
for g,e in zip(grid,eff_pct):
    if g%20==0: print(f'  days_to_easter={g:5d}: РТО {e:+.2f}%',flush=True)
print(f'\n  МАРТ-2025 (days_to_easter=36): РТО {(np.exp(pdp_mar-ref)-1)*100:+.2f}% (отн. 0)',flush=True)
print(f'  размах эффекта по сетке: {eff_pct.min():+.2f}% .. {eff_pct.max():+.2f}%  (полный размах {eff_pct.max()-eff_pct.min():.2f} п.п.)',flush=True)

# ---------- SHAP-зависимость ----------
import shap
expl=shap.TreeExplainer(model)
samp2=X.sample(30000,random_state=2).reset_index(drop=True)
sv=expl.shap_values(samp2)
j=list(X.columns).index('days_to_easter')
sh=sv[:,j]; xv=samp2['days_to_easter'].values
print('\n=== SHAP days_to_easter (вклад в log-прогноз -> % к РТО) ===',flush=True)
print(f'  средний |вклад|: {np.mean(np.abs(sh)):.5f} log  (~{(np.exp(np.mean(np.abs(sh)))-1)*100:.3f}% к РТО)',flush=True)
for lo,hi in [(-240,-100),(-100,-20),(-20,20),(20,60),(60,100)]:
    m=(xv>=lo)&(xv<hi)
    if m.sum(): print(f'  days_to_easter [{lo:4d};{hi:4d}): n={m.sum():6d}  средний вклад {sh[m].mean():+.5f} log  (~{(np.exp(sh[m].mean())-1)*100:+.3f}% к РТО)',flush=True)

# ---------- график ----------
P={'bg':'#F4EFE5','ink':'#1A1614','muted':'#6C625A','faint':'#B6AB9C','grid':'#DED5C7','bar':'#2C3E50','accent':'#C42B1C','good':'#2D5A3F'}
fig,ax=plt.subplots(figsize=(12.8,7.2)); fig.patch.set_facecolor(P['bg']); ax.set_facecolor(P['bg'])
for sp in ax.spines.values(): sp.set_color(P['faint']); sp.set_linewidth(0.9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(colors=P['muted'],labelsize=13)
fig.subplots_adjust(left=0.10,right=0.96,top=0.80,bottom=0.13)
fig.add_artist(Line2D([0.10,0.15],[0.945,0.945],color=P['accent'],lw=3))
fig.text(0.10,0.895,'Как дни до Пасхи влияют на прогноз РТО',fontfamily=SERIF,fontsize=23,fontweight='bold',color=P['ink'])
fig.text(0.10,0.855,'Модель LightGBM · частичная зависимость · эффект на РТО относительно нейтрали',fontfamily=SERIF,fontsize=14,style='italic',color=P['muted'])
ax.axhline(0,color=P['faint'],lw=1,ls=':')
ax.plot(grid,eff_pct,color=P['bar'],lw=2.6,zorder=3)
ax.scatter([mar_val],[(np.exp(pdp_mar-ref)-1)*100],color=P['accent'],s=90,zorder=5)
ax.annotate(f'март 2025\n(36 дней)  {(np.exp(pdp_mar-ref)-1)*100:+.2f}%',(mar_val,(np.exp(pdp_mar-ref)-1)*100),
            textcoords='offset points',xytext=(14,6),fontsize=13,color=P['accent'],fontweight='bold')
ax.grid(axis='y',color=P['grid'],lw=0.8,zorder=0)
ax.set_xlabel('Дней до Пасхи (отрицательно = Пасха уже прошла)',fontsize=14,color=P['ink'])
ax.set_ylabel('Эффект на РТО, %',fontsize=14,color=P['ink'])
out='/home/lexeler/test-next-stage/solution_2/защита/plots_variants/effect_days_to_easter.png'
import os; os.makedirs(os.path.dirname(out),exist_ok=True)
fig.savefig(out,dpi=150,facecolor=P['bg']); print('\nграфик ->',out,flush=True)
print(f'total {time.time()-t0:.0f}s',flush=True)
