"""Super model: optuna best params + features_v2 features + 5 seeds.
Then blend with heavy ensemble. Causal backtest + final prediction."""
import pandas as pd, numpy as np, calendar, time, json
import lightgbm as lgb

np.random.seed(2026)
t0 = time.time()

with open('/home/lexeler/test-next-stage/analysis/optuna_best.json') as f:
    optuna_best = json.load(f)['best_params']

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + train['Месяц'] - 1
base_mi = train['ym'].min()
train['mi'] = train['ym'] - base_mi
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base_mi) % 12 for c in piv.columns])
yr  = np.array([(c+base_mi) // 12 for c in piv.columns])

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
CATS_ST = ['open_age','area','region']
BEH = {'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}
HOLIDAYS_PER_MONTH = {1:8, 2:1, 3:1, 4:0, 5:4, 6:1, 7:0, 8:0, 9:0, 10:0, 11:1, 12:0}
def days_of(mi):
    y,m = (mi+base_mi)//12, (mi+base_mi)%12+1
    return calendar.monthrange(y, m)[1]
def weekend_days(mi):
    y, m = (mi+base_mi)//12, (mi+base_mi)%12+1
    days_in = calendar.monthrange(y, m)[1]
    return sum(1 for d in range(1, days_in+1) if calendar.weekday(y, m, d) >= 5)
def first_dow(mi):
    y, m = (mi+base_mi)//12, (mi+base_mi)%12+1
    return calendar.weekday(y, m, 1)
DAYS = np.array([days_of(j) for j in range(T+3)])
WEEKENDS = np.array([weekend_days(j) for j in range(T+3)])
FIRST_DOW = np.array([first_dow(j) for j in range(T+3)])
HOLIDAYS = np.array([HOLIDAYS_PER_MONTH.get(((j+base_mi)%12)+1, 0) for j in range(T+3)])
PD = M / DAYS[None, :T]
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

def region_aggregates(ti):
    region_codes = stat['region'].values
    hist_cols = [j for j in range(T) if j < ti]
    last3 = [c for c in hist_cols if c >= ti - 3]
    last12 = [c for c in hist_cols if c >= ti - 12]
    region_pd_last3 = pd.DataFrame({'region': region_codes, 'v': PD[:, last3].mean(axis=1)}).groupby('region')['v'].transform('mean').values
    region_pd_last12 = pd.DataFrame({'region': region_codes, 'v': PD[:, last12].mean(axis=1)}).groupby('region')['v'].transform('mean').values
    if ti - 12 >= 0 and ti - 24 >= 0:
        region_yoy = pd.DataFrame({'region': region_codes,
                                    'v': PD[:, ti-1] / PD[:, ti-13]}).groupby('region')['v'].transform('median').values
    else:
        region_yoy = np.full(n, np.nan)
    return region_pd_last3, region_pd_last12, region_yoy

def build_v2(ti, S, PDD):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base_mi) % 12
    L = lambda k: PDD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan)
    last_pd = PD[:, ti-1]
    base_pred = (last_pd / S[(ti-1+base_mi)%12]) * S[mt] * DAYS[ti]
    f['tr_1_2']=L(1)/L(2); f['tr_1_3']=L(1)/L(3); f['tr_2_3']=L(2)/L(3)
    f['tr_1_7']=L(1)/L(7); f['tr_1_13']=L(1)/L(13)
    rec3 = np.nanmean(np.c_[L(1),L(2),L(3)], axis=1)
    rec6 = np.nanmean(np.c_[[L(k) for k in range(1,7)]], axis=0)
    rec12= np.nanmean(np.c_[[L(k) for k in range(1,13)]], axis=0)
    f['last_over_rec3']=L(1)/rec3; f['last_over_rec6']=L(1)/rec6
    f['rec3_over_rec12']=rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6']=np.nanstd(np.c_[[L(k) for k in range(1,7)]], axis=0)/rec6
    f['log_level']=np.log(L(1))
    f['s_mt']=S[mt]; f['s_ratio']=S[mt]/S[(ti-1+base_mi)%12]
    f['days_ratio']=DAYS[ti]/DAYS[ti-1]
    for k in BEH:
        b = BP[k]
        b1=b[:,ti-1] if ti-1>=0 else np.full(n,np.nan)
        b2=b[:,ti-2] if ti-2>=0 else np.full(n,np.nan)
        b3=b[:,ti-3] if ti-3>=0 else np.full(n,np.nan)
        b13=b[:,ti-13] if ti-13>=0 else np.full(n,np.nan)
        f[k+'_l1']=b1; f[k+'_chg']=b1-b2; f[k+'_chg3']=b1-b3; f[k+'_yoy']=b1-b13
    for k in STAT: f[k]=stat[k].values
    f['tgt_month'] = pd.Categorical([mt]*n, categories=list(range(12)))
    # V2 ADDITIONS
    f['sin_mt'] = np.sin(2 * np.pi * mt / 12)
    f['cos_mt'] = np.cos(2 * np.pi * mt / 12)
    f['target_days'] = DAYS[ti]
    f['target_weekends'] = WEEKENDS[ti]
    f['target_holidays'] = HOLIDAYS[ti]
    f['target_first_dow'] = FIRST_DOW[ti]
    f['weekends_ratio'] = WEEKENDS[ti] / DAYS[ti]
    f['target_year_idx'] = (ti + base_mi) // 12 - 2023
    f['tr_1_24'] = L(1) / L(24)
    reg_pd_l3, reg_pd_l12, reg_yoy = region_aggregates(ti)
    f['region_pd_last3'] = np.log(reg_pd_l3)
    f['region_pd_last12'] = np.log(reg_pd_l12)
    f['region_yoy'] = reg_yoy
    f['store_vs_region_last3'] = np.log(L(1)) - np.log(reg_pd_l3)
    for k in BEH:
        b = BP[k]
        b1 = b[:, ti-1] if ti-1 >= 0 else np.full(n, np.nan)
        b12 = b[:, ti-12] if ti-12 >= 0 else np.full(n, np.nan)
        f[k+'_ratio_12'] = b1 / (b12 + 1e-9)
    tgt = M[:, ti] if ti < T else None
    ratio = (tgt/base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio
CATS = ['tgt_month'] + CATS_ST

def run_super(pred_ti, train_max, seeds=(2026, 7, 42, 13, 99)):
    S = seasonal(pred_ti); PDD = PD / S[mon][None, :]
    Xs, ys = [], []
    for ti in range(2, train_max+1):
        f, bp, tg, r = build_v2(ti, S, PDD)
        ok = np.isfinite(r) & (r>0.5) & (r<2.0) & np.isfinite(bp)
        Xs.append(f[ok]); ys.append(np.log(r[ok]))
    X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys)
    for c in CATS: X[c] = X[c].astype('category')
    fv, bv, tv, _ = build_v2(pred_ti, S, PDD)
    Xv = fv.copy()
    for c in CATS: Xv[c] = Xv[c].astype('category')
    pr = []
    for s in seeds:
        params = {**optuna_best, 'objective':'regression_l1', 'verbose':-1, 'n_jobs':-1, 'random_state':s}
        m = lgb.LGBMRegressor(**params)
        m.fit(X, y, categorical_feature=CATS)
        pr.append(m.predict(Xv))
    return bv * np.exp(np.mean(pr, axis=0)), tv

print('=== SUPER (v2 features + optuna params + 5 seeds) causal backtest ===', flush=True)
for pti, tmax, lab in [(14,13,'Mar-2024'), (22,21,'Nov-2024'), (25,24,'Feb-2025')]:
    p, tv = run_super(pti, tmax)
    print(f'  {lab}: MAPE={mape(p, tv):.4f}%  score={score(mape(p, tv)):.2f}  [{time.time()-t0:.0f}s]', flush=True)

print('\n=== FINAL March-2025 ===', flush=True)
p26, _ = run_super(26, 25)
sub = pd.DataFrame({'new_id': stores, 'rto': p26}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_super.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_super_cal.csv', index=False)
# Blend with heavy
heavy = pd.read_csv('/home/lexeler/test-next-stage/sub_heavy.csv').sort_values('new_id').reset_index(drop=True)
shared = sub.new_id.values
for w_super in [30, 50, 70]:
    blend = (1-w_super/100)*heavy.rto.values + (w_super/100)*p26
    pd.DataFrame({'new_id': shared, 'rto': blend * 0.985}).sort_values('new_id').to_csv(
        f'/home/lexeler/Downloads/test_superheavy_{w_super:02d}.csv', index=False)
print(f'wrote sub_super.csv, test_super_cal.csv, test_superheavy_{{30,50,70}}.csv')
print(f'mean(pred/Feb25)={p26.mean()/M[:,25].mean():.4f}  total {time.time()-t0:.0f}s')
