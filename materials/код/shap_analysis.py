"""SHAP analysis on religious LGB model — точное влияние каждой фичи на прогноз."""
import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb

np.random.seed(2026)
t0 = time.time()

# === Same religious feature setup ===
LENT = {2023: (date(2023,2,27), date(2023,4,15)),
        2024: (date(2024,3,18), date(2024,5,4)),
        2025: (date(2025,3,3),  date(2025,4,19))}
MASLENITSA = {2023: (date(2023,2,20), date(2023,2,26)),
              2024: (date(2024,3,11), date(2024,3,17)),
              2025: (date(2025,2,24), date(2025,3,2))}
EASTER = {2023: date(2023,4,16), 2024: date(2024,5,5), 2025: date(2025,4,20)}

def lent_days_overlap(y,m):
    if y not in LENT: return 0
    a,b=LENT[y]; ms=date(y,m,1); ld=calendar.monthrange(y,m)[1]; me=date(y,m,ld)
    s=max(a,ms); e=min(b,me)
    return 0 if e<s else (e-s).days+1
def maslenitsa_days_overlap(y,m):
    if y not in MASLENITSA: return 0
    a,b=MASLENITSA[y]; ms=date(y,m,1); ld=calendar.monthrange(y,m)[1]; me=date(y,m,ld)
    s=max(a,ms); e=min(b,me)
    return 0 if e<s else (e-s).days+1
def days_to_easter(y,m):
    if y not in EASTER: return 999
    ld=calendar.monthrange(y,m)[1]; mid=date(y,m,ld//2)
    return (EASTER[y]-mid).days

WORKDAYS = {
    (2023,1):17,(2023,2):18,(2023,3):22,(2023,4):20,(2023,5):20,(2023,6):21,
    (2023,7):21,(2023,8):23,(2023,9):21,(2023,10):22,(2023,11):21,(2023,12):21,
    (2024,1):17,(2024,2):20,(2024,3):20,(2024,4):21,(2024,5):20,(2024,6):19,
    (2024,7):23,(2024,8):22,(2024,9):21,(2024,10):23,(2024,11):21,(2024,12):21,
    (2025,1):17,(2025,2):20,(2025,3):21,(2025,4):22,(2025,5):18,(2025,6):19}
CPI_MOM = {(2023,1):0.84,(2023,2):0.46,(2023,3):0.37,(2023,4):0.38,(2023,5):0.31,(2023,6):0.37,
    (2023,7):0.63,(2023,8):0.28,(2023,9):0.87,(2023,10):0.83,(2023,11):1.11,(2023,12):0.73,
    (2024,1):0.86,(2024,2):0.68,(2024,3):0.39,(2024,4):0.50,(2024,5):0.74,(2024,6):0.64,
    (2024,7):1.14,(2024,8):0.20,(2024,9):0.48,(2024,10):0.75,(2024,11):1.43,(2024,12):1.32,
    (2025,1):1.23,(2025,2):0.81}
def cpi_at(y,m): return CPI_MOM.get((y,m),0.0)

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + (train['Месяц']-1); base = train['ym'].min(); train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values; M = piv.values.astype(float); n,T = M.shape
mon = np.array([(c+base)%12 for c in piv.columns]); yr  = np.array([(c+base)//12 for c in piv.columns])

STAT={'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный',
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
CATS_ST=['open_age','area','region']
BEH={'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке',
     'cancels':'Среднее количество отмен'}
BP={k:train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

def days_of(mi): y,m=(mi+base)//12,(mi+base)%12+1; return calendar.monthrange(y,m)[1]
def work_days_of(mi): y,m=(mi+base)//12,(mi+base)%12+1; return WORKDAYS.get((y,m), days_of(mi)*5/7)
DAYS=np.array([days_of(j) for j in range(T+3)])
WDAYS=np.array([work_days_of(j) for j in range(T+3)])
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

def build(ti,S,PDD):
    f=pd.DataFrame(index=range(n)); mt=(ti+base)%12; ty=(ti+base)//12; tm=mt+1
    L=lambda k: PDD[:,ti-k] if ti-k>=0 else np.full(n,np.nan)
    last_pd=PD[:,ti-1]
    base_pred=(last_pd/S[(ti-1+base)%12])*S[mt]*DAYS[ti]
    f['tr_1_2']=L(1)/L(2);f['tr_1_3']=L(1)/L(3);f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7);f['tr_1_13']=L(1)/L(13)
    rec3=np.nanmean(np.c_[L(1),L(2),L(3)],axis=1)
    rec6=np.nanmean(np.c_[[L(k) for k in range(1,7)]],axis=0)
    rec12=np.nanmean(np.c_[[L(k) for k in range(1,13)]],axis=0)
    f['last_over_rec3']=L(1)/rec3
    f['last_over_rec6']=L(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]],axis=0)/rec6
    f['log_level']=np.log(L(1))
    f['s_mt']=S[mt];f['s_ratio']=S[mt]/S[(ti-1+base)%12]
    f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    f['work_days_target']=WDAYS[ti]; f['work_days_ratio']=WDAYS[ti]/WDAYS[ti-1]
    f['weekend_days_target']=DAYS[ti]-WDAYS[ti]
    py,pm=ty,tm-1
    if pm<1: py-=1; pm=12
    f['cpi_lag1']=cpi_at(py,pm)
    f['cpi_yoy']=sum(cpi_at(((py if pm-k>=0 else py-1)),((pm-k-1)%12+1)) for k in range(12))
    f['lent_days']=lent_days_overlap(ty,tm)
    f['lent_fraction']=f['lent_days']/DAYS[ti]
    f['maslenitsa_days']=maslenitsa_days_overlap(ty,tm)
    f['days_to_easter']=days_to_easter(ty,tm)
    f['lent_days_prev']=lent_days_overlap(py,pm)
    f['masl_days_prev']=maslenitsa_days_overlap(py,pm)
    for k in BEH:
        b=BP[k]
        b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan)
        b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan)
        b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan)
        b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1;f[k+'_chg']=b1-b2;f[k+'_chg3']=b1-b3;f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month']=pd.Categorical([mt]*n,categories=list(range(12)))
    tgt=M[:,ti] if ti<T else None
    ratio=(tgt/base_pred) if tgt is not None else None
    return f,base_pred,tgt,ratio
CATS=['tgt_month','open_age','area','region']

# Train single LGB with seed 2026 on full data (Mar-2025 prediction)
print(f'[{time.time()-t0:.0f}s] assembling...', flush=True)
S=seasonal(26); PDD=PD/S[mon][None,:]
Xs=[];ys=[]
for ti in range(2,26):
    f,bp,tg,r=build(ti,S,PDD)
    ok=np.isfinite(r)&(r>0.5)&(r<2.0)&np.isfinite(bp)
    Xs.append(f[ok]);ys.append(np.log(r[ok]))
X=pd.concat(Xs,ignore_index=True);y=np.concatenate(ys)
for c in CATS: X[c]=X[c].astype('category')
print(f'[{time.time()-t0:.0f}s] train rows: {len(X)}, features: {X.shape[1]}', flush=True)

LGB=dict(objective='regression_l1',num_leaves=63,learning_rate=0.015,feature_fraction=0.65,
    bagging_fraction=0.8,bagging_freq=1,min_child_samples=120,n_estimators=1600,
    reg_lambda=3.0,verbose=-1,n_jobs=-1)
m=lgb.LGBMRegressor(random_state=2026,**LGB)
m.fit(X,y,categorical_feature=CATS)
print(f'[{time.time()-t0:.0f}s] LGB trained', flush=True)

# Build validation features (Mar 2025)
fv,bv,tv,_=build(26,S,PDD)
Xv=fv.copy()
for c in CATS: Xv[c]=Xv[c].astype('category')

# === SHAP ===
import shap
explainer = shap.TreeExplainer(m)
print(f'[{time.time()-t0:.0f}s] computing SHAP on Mar-2025 (18,657 stores)...', flush=True)
shap_values = explainer.shap_values(Xv)  # (n, n_features)
print(f'[{time.time()-t0:.0f}s] SHAP done, shape:', shap_values.shape, flush=True)

# Compute global feature impact
features = list(Xv.columns)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
mean_shap = shap_values.mean(axis=0)

# Convert to "% impact on prediction"
# Since target = log(ratio), exp(SHAP) - 1 ≈ % impact at small values
# For interpretation: mean_abs_shap in log-space; convert to %
pct_impact = (np.exp(mean_abs_shap) - 1) * 100  # approx % impact magnitude
direction_pct = np.sign(mean_shap) * (np.exp(np.abs(mean_shap)) - 1) * 100

df = pd.DataFrame({
    'feature': features,
    'mean_abs_shap': mean_abs_shap,
    'mean_shap': mean_shap,
    'pct_magnitude': pct_impact,
    'pct_direction': direction_pct,
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

print()
print('=== TOP 20 FEATURES BY SHAP IMPACT ON Mar-2025 PREDICTIONS ===')
print(df.head(20).to_string(index=False))
print()
print('=== РЕЛИГИОЗНЫЕ ФИЧИ ===')
rel_features = ['lent_days','lent_fraction','maslenitsa_days','days_to_easter','lent_days_prev','masl_days_prev']
print(df[df.feature.isin(rel_features)].to_string(index=False))

df.to_csv('/home/lexeler/test-next-stage/solution_2/защита/shap_importance.csv', index=False)
print(f'\nSaved CSV: solution_2/защита/shap_importance.csv')

# === Plot top-15 ===
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False

# Translation map for display
NAMES_RU = {
    'region': 'Регион', 'tgt_month': 'Месяц цели', 'population': 'Население',
    'households': 'Домохозяйства', 'tr_1_7': 'Отношение 1/7', 'tr_1_2': 'Отношение 1/2',
    'rec3_over_rec12': 'Средние 3/12', 'tr_2_3': 'Отношение 2/3', 'items_chg3': 'Товары изм_3мес',
    'items_l1': 'Товары лаг1', 'promo_chg3': 'Промо изм_3мес', 'tr_1_3': 'Отношение 1/3',
    'traffic_ped': 'Трафик пеший', 'promo_l1': 'Промо лаг1', 'last_over_rec3': 'Продажи к 3мес',
    'items_chg': 'Товары изм_мес', 'last_over_rec6': 'Продажи к 6мес', 'traffic_auto': 'Трафик авто',
    'promo_chg': 'Промо изм_мес', 'cv6': 'Разброс 6мес', 'log_level': 'Лог продаж',
    'days_to_easter': '★ Дней до Пасхи', 'lent_days': '★ Пост дни', 'lent_fraction': '★ Пост доля',
    'lent_days_prev': '★ Пост прошлый', 'maslenitsa_days': '★ Масленица дни',
    'masl_days_prev': '★ Масленица прошлая', 'cpi_lag1': 'Инфляция мес',
    'cpi_yoy': 'Инфляция 12мес', 'work_days_target': 'Рабдни цель',
    's_mt': 'Сезон месяца', 's_ratio': 'Отношение сезонов', 'days_ratio': 'Отношение дней',
    'tr_1_13': 'Отношение 1/13', 'open_age': 'Возраст магазина', 'area': 'Площадь',
    'work_hours': 'Рабочие часы', 'cash': 'Количество касс', 'alcohol': 'Флаг алкоголя',
    'marketplaces': 'Маркетплейсы', 'medical': 'Аптеки', 'schools': 'Школы',
    'stops': 'Остановки', 'groceries': 'Продуктовые', 'pyaterochki': 'Пятёрочки',
    'cancels_l1': 'Отмены лаг1', 'cancels_chg': 'Отмены изм_мес',
    'cancels_chg3': 'Отмены изм_3мес', 'cancels_yoy': 'Отмены изм_год',
    'promo_yoy': 'Промо изм_год', 'items_yoy': 'Товары изм_год',
    'work_days_ratio': 'Отнош. рабдней', 'weekend_days_target': 'Выходные цель',
}

top15 = df.head(15).copy()
top15['ru'] = top15['feature'].map(lambda x: NAMES_RU.get(x, x))
top15['is_religious'] = top15['feature'].isin(rel_features)

fig, ax = plt.subplots(figsize=(11, 8))
colors = ['#C42B1C' if r else '#1F4E79' for r in top15['is_religious']]
y_pos = np.arange(len(top15))
ax.barh(y_pos, top15['pct_magnitude'], color=colors, alpha=0.85, edgecolor='white')
ax.set_yticks(y_pos)
ax.set_yticklabels(top15['ru'], fontsize=11)
ax.invert_yaxis()
ax.set_xlabel('Средний вклад в предсказание, %', fontsize=11)
ax.set_title('Top-15 признаков по влиянию на прогноз Mar-2025\n(SHAP-анализ LightGBM, 18 657 магазинов)', fontsize=12, pad=14)

for i, (val, ru, is_rel) in enumerate(zip(top15['pct_magnitude'], top15['ru'], top15['is_religious'])):
    ax.text(val + 0.02, i, f'{val:.2f}%', va='center', fontsize=10,
            color='#C42B1C' if is_rel else '#333333', fontweight='bold')

# Highlight legend
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(facecolor='#1F4E79', label='Стандартные признаки'),
    Patch(facecolor='#C42B1C', label='★ Религиозный календарь'),
], loc='lower right', fontsize=11)

plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/07_shap_importance.png',
            dpi=140, bbox_inches='tight')
plt.close()
print('Saved plot: plots/07_shap_importance.png')
print(f'\nTotal time: {time.time()-t0:.0f}s')
