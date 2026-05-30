"""Build the jury-facing reproducible notebook (RELIGIOUS variant = LB 90.80).
Heavy ensemble (LGB×10 + XGB×2) + religious calendar features (Lent, Maslenitsa, Easter) + CPI + work days."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t))
def code(t): cells.append(nbf.v4.new_code_cell(t))

md("# Прогноз РТО — март 2025\n\nПрогноз = база (per-day декомпозиция февраля) × ансамбль (LGB×10 + XGB×2, блендинг 65/35) × калибровка 0.985.\n\nКлючевые признаки: лаги/тренды РТО, статика, поведенческие, российский календарь (рабочие дни, CPI), религиозный календарь (Великий пост, Масленица, Пасха).")

md("Версии библиотек.")
code("!pip list")

code("""import pandas as pd, numpy as np, calendar, time
from datetime import date
import lightgbm as lgb
from xgboost import XGBRegressor

SEED = 2026
np.random.seed(SEED)
t0 = time.time()""")

md("## Календарные таблицы (Великий пост, Масленица, Пасха, рабочие дни, CPI)")
code("""# Великий пост (Russian Orthodox Lent)
LENT = {
    2023: (date(2023, 2, 27), date(2023, 4, 15)),
    2024: (date(2024, 3, 18), date(2024, 5, 4)),
    2025: (date(2025, 3, 3),  date(2025, 4, 19)),
}
MASLENITSA = {
    2023: (date(2023, 2, 20), date(2023, 2, 26)),
    2024: (date(2024, 3, 11), date(2024, 3, 17)),
    2025: (date(2025, 2, 24), date(2025, 3, 2)),
}
EASTER = {2023: date(2023, 4, 16), 2024: date(2024, 5, 5), 2025: date(2025, 4, 20)}

def lent_days_overlap(y, m):
    if y not in LENT: return 0
    a, b = LENT[y]
    ms = date(y, m, 1)
    ld = calendar.monthrange(y, m)[1]
    me = date(y, m, ld)
    s = max(a, ms); e = min(b, me)
    return 0 if e < s else (e - s).days + 1

def maslenitsa_days_overlap(y, m):
    if y not in MASLENITSA: return 0
    a, b = MASLENITSA[y]
    ms = date(y, m, 1)
    ld = calendar.monthrange(y, m)[1]
    me = date(y, m, ld)
    s = max(a, ms); e = min(b, me)
    return 0 if e < s else (e - s).days + 1

def days_to_easter(y, m):
    if y not in EASTER: return 999
    ld = calendar.monthrange(y, m)[1]
    mid = date(y, m, ld // 2)
    return (EASTER[y] - mid).days

# Производственный календарь РФ (рабочие дни в месяце)
WORKDAYS = {
    (2023, 1):17,(2023, 2):18,(2023, 3):22,(2023, 4):20,(2023, 5):20,(2023, 6):21,
    (2023, 7):21,(2023, 8):23,(2023, 9):21,(2023,10):22,(2023,11):21,(2023,12):21,
    (2024, 1):17,(2024, 2):20,(2024, 3):20,(2024, 4):21,(2024, 5):20,(2024, 6):19,
    (2024, 7):23,(2024, 8):22,(2024, 9):21,(2024,10):23,(2024,11):21,(2024,12):21,
    (2025, 1):17,(2025, 2):20,(2025, 3):21,(2025, 4):22,(2025, 5):18,(2025, 6):19,
}

# CPI помесячно (Росстат, MoM в процентах)
CPI_MOM = {
    (2023,1):0.84,(2023,2):0.46,(2023,3):0.37,(2023,4):0.38,(2023,5):0.31,(2023,6):0.37,
    (2023,7):0.63,(2023,8):0.28,(2023,9):0.87,(2023,10):0.83,(2023,11):1.11,(2023,12):0.73,
    (2024,1):0.86,(2024,2):0.68,(2024,3):0.39,(2024,4):0.50,(2024,5):0.74,(2024,6):0.64,
    (2024,7):1.14,(2024,8):0.20,(2024,9):0.48,(2024,10):0.75,(2024,11):1.43,(2024,12):1.32,
    (2025,1):1.23,(2025,2):0.81,
}
def cpi_at(y, m): return CPI_MOM.get((y, m), 0.0)""")

md("## Данные")
code("""train = pd.read_csv('train_2.csv')
train['ym'] = train['Год']*12 + train['Месяц'] - 1
base = train['ym'].min()
train['mi'] = train['ym'] - base

piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base)%12 for c in piv.columns])
yr  = np.array([(c+base)//12 for c in piv.columns])
print(n, 'магазинов,', T, 'месяцев истории')""")

code("""# статика и поведенческие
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

BEH = {'promo':'Среднее количество промо товаров в чеке',
       'items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id', columns='mi', values=v).sort_index().values for k,v in BEH.items()}

CATS_ST = ['open_age','area','region']""")

code("""# дней в месяце + per-day РТО
def days_of(mi):
    y, m = (mi+base)//12, (mi+base)%12+1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
PD = M / DAYS[None, :T]""")

md("## Сезонный индекс")
code("""def seasonal(ti):
    S = np.ones(12)
    for m in range(12):
        rr = []
        for y in sorted(set(yr)):
            yc = [j for j in range(T) if yr[j]==y and j<ti]
            if len(yc) < 12: continue
            mc = [j for j in yc if mon[j]==m]
            if not mc: continue
            rr.append(PD[:, mc[0]] / PD[:, yc].mean(axis=1))
        if rr:
            S[m] = np.median(np.concatenate(rr))
    return S / np.exp(np.mean(np.log(S)))""")

md("## Фичи\n\nЦель модели — `log(РТО(t) / base(t))`. База берётся per-day, перевзвешивается на сезонный индекс и число дней. К стандартным признакам добавлены календарные и религиозные.")
code("""def build(ti, S, PDD):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base) % 12
    target_year = (ti + base) // 12
    target_month = mt + 1
    L = lambda k: PDD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan)
    last_pd = PD[:, ti-1]
    base_pred = (last_pd / S[(ti-1+base)%12]) * S[mt] * DAYS[ti]

    f['tr_1_2']  = L(1)/L(2);  f['tr_1_3'] = L(1)/L(3); f['tr_2_3'] = L(2)/L(3)
    f['tr_1_7']  = L(1)/L(7);  f['tr_1_13'] = L(1)/L(13)
    rec3  = np.nanmean(np.c_[L(1), L(2), L(3)], axis=1)
    rec6  = np.nanmean(np.c_[[L(k) for k in range(1,7)]], axis=0)
    rec12 = np.nanmean(np.c_[[L(k) for k in range(1,13)]], axis=0)
    f['last_over_rec3']  = L(1)/rec3
    f['last_over_rec6']  = L(1)/rec6
    f['rec3_over_rec12'] = rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6'] = np.nanstd(np.c_[[L(k) for k in range(1,7)]], axis=0) / rec6
    f['log_level']  = np.log(L(1))
    f['s_mt']       = S[mt]
    f['s_ratio']    = S[mt] / S[(ti-1+base)%12]
    f['days_ratio'] = DAYS[ti] / DAYS[ti-1]

    # Календарь
    f['work_days_target']  = WORKDAYS.get((target_year, target_month), DAYS[ti]*5/7)
    f['work_days_ratio']   = f['work_days_target'] / WORKDAYS.get((target_year if target_month>1 else target_year-1, target_month-1 if target_month>1 else 12), DAYS[ti-1]*5/7)
    f['weekend_days_target'] = DAYS[ti] - f['work_days_target']

    # CPI (только лаговые — без look-ahead)
    py, pm = target_year, target_month - 1
    if pm < 1: py -= 1; pm = 12
    f['cpi_lag1']   = cpi_at(py, pm)
    cpi_sum = 0
    for k in range(12):
        y, m = target_year, target_month - 1 - k
        while m < 1: m += 12; y -= 1
        cpi_sum += cpi_at(y, m)
    f['cpi_yoy']    = cpi_sum

    # Религиозный календарь
    f['lent_days']       = lent_days_overlap(target_year, target_month)
    f['lent_fraction']   = f['lent_days'] / DAYS[ti]
    f['maslenitsa_days'] = maslenitsa_days_overlap(target_year, target_month)
    f['days_to_easter']  = days_to_easter(target_year, target_month)
    f['lent_days_prev']  = lent_days_overlap(py, pm)
    f['masl_days_prev']  = maslenitsa_days_overlap(py, pm)

    for k in BEH:
        b = BP[k]
        b1  = b[:, ti-1]  if ti-1  >= 0 else np.full(n, np.nan)
        b2  = b[:, ti-2]  if ti-2  >= 0 else np.full(n, np.nan)
        b3  = b[:, ti-3]  if ti-3  >= 0 else np.full(n, np.nan)
        b13 = b[:, ti-13] if ti-13 >= 0 else np.full(n, np.nan)
        f[k+'_l1']   = b1
        f[k+'_chg']  = b1 - b2
        f[k+'_chg3'] = b1 - b3
        f[k+'_yoy']  = b1 - b13
    for k in STAT:
        f[k] = stat[k].values
    f['tgt_month'] = pd.Categorical([mt]*n, categories=list(range(12)))

    tgt = M[:, ti] if ti < T else None
    ratio = (tgt / base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio

CATS = ['tgt_month'] + CATS_ST""")

md("## Обучающая выборка и фичи на март-2025")
code("""S = seasonal(26)
PDD = PD / S[mon][None, :]

X_list, y_list = [], []
for ti in range(2, 26):
    f, bp, tg, r = build(ti, S, PDD)
    ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
    X_list.append(f[ok]); y_list.append(np.log(r[ok]))
X = pd.concat(X_list, ignore_index=True)
y = np.concatenate(y_list)
print('train rows:', len(X), 'features:', X.shape[1])

fv, base_pred, _, _ = build(26, S, PDD)
print(f'[{time.time()-t0:.0f}s] фичи готовы')""")

md("## LGB×10")
code("""LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.015,
           feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
           min_child_samples=120, n_estimators=1600, reg_lambda=3.0,
           verbose=-1, n_jobs=-1)

Xl, Xvl = X.copy(), fv.copy()
for c in CATS:
    Xl[c] = Xl[c].astype('category')
    Xvl[c] = Xvl[c].astype('category')

lgb_seeds = [2026, 7, 42, 13, 99, 1, 256, 1000, 314, 42424]
lgb_pred = []
for s in lgb_seeds:
    m = lgb.LGBMRegressor(random_state=s, **LGB)
    m.fit(Xl, y, categorical_feature=CATS)
    lgb_pred.append(m.predict(Xvl))
pred_lgb = base_pred * np.exp(np.mean(lgb_pred, axis=0))
print(f'[{time.time()-t0:.0f}s] LGB×{len(lgb_seeds)}')""")

md("## XGB×2")
code("""XGB = dict(objective='reg:absoluteerror', max_depth=7, learning_rate=0.03,
           n_estimators=1200, reg_lambda=3.0, subsample=0.8,
           colsample_bytree=0.7, verbosity=0, n_jobs=-1)

Xx, Xvx = X.copy(), fv.copy()
for c in CATS:
    Xx[c]  = Xx[c].astype('category').cat.codes
    Xvx[c] = Xvx[c].astype('category').cat.codes

xgb_pred = []
for s in [2026, 42]:
    m = XGBRegressor(random_state=s, tree_method='hist', **XGB)
    m.fit(Xx, y)
    xgb_pred.append(m.predict(Xvx))
pred_xgb = base_pred * np.exp(np.mean(xgb_pred, axis=0))
print(f'[{time.time()-t0:.0f}s] XGB×2')""")

md("## Блендинг и калибровка")
code("""W_LGB, W_XGB, ALPHA = 0.65, 0.35, 0.985

blend = W_LGB * pred_lgb + W_XGB * pred_xgb
forecast = blend * ALPHA

print(f'средний рост к Feb-25: {float(np.mean(forecast / M[:, 25])):.4f}')
print(f'[{time.time()-t0:.0f}s] готово')""")

md("## Посылка")
code("""sub = pd.DataFrame({'new_id': stores, 'rto': forecast}).sort_values('new_id')
sub.to_csv('test.csv', index=False)
print(len(sub), 'строк записано в test.csv')
sub.head()""")

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python', 'version': '3.13.0'}}

out_path = '/home/lexeler/test-next-stage/solution_2/жюри/reproducible_solution.ipynb'
with open(out_path, 'w', encoding='utf-8') as fh:
    nbf.write(nb, fh)
print('notebook written:', out_path, len(cells), 'cells')
