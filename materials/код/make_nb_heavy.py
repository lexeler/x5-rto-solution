"""Generate reproducible_solution.ipynb for the HEAVY ensemble:
LGB×10 seeds + XGB×2 seeds, blended 65/35, ×0.985 calibration.
This reproduces sub_heavy.csv × 0.985 (= LB score 90.79)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t))
def code(t): cells.append(nbf.v4.new_code_cell(t))

md("""# Воспроизводимое решение — Прогноз РТО магазинов на март 2025
**Хакатон HSE × X5, финальный этап. Задача A.**

Ноутбук соответствует трём обязательным критериям воспроизводимости:
1. вывод списка библиотек и их версий (`!pip list`);
2. зафиксированный random seed;
3. при последовательном выполнении ячеек формируется файл `test.csv` с тем же прогнозом, что загружен в систему.

**Подход.** Прогноз = базовая декомпозиция × мультипликативная поправка ансамбля × глобальная калибровка.
Базовая декомпозиция — РТО за февраль в per-day пересчёте, делённая на сезонный индекс февраля и
умноженная на сезонный индекс марта × 31 день. Поправка — взвешенный ансамбль из 10 моделей LightGBM
(разные seed) и 2 моделей XGBoost, обученных на всех 24 переходах месяц-к-месяцу в истории.
Веса блендинга (65% LGB / 35% XGB) подобраны на 4-фолдовом причинном бэктесте.
Глобальная мультипликативная калибровка ×0.985 корректирует систематическое смещение,
вызванное замедлением YoY-роста в 2024-2025 относительно 2023-2024.

**Время выполнения:** ~15–20 минут на современном CPU (~1600s LGB×10 + ~700s XGB×2 + загрузка).""")

md("**Критерий 1.** Список установленных библиотек и их версий.")
code("!pip list")

md("**Критерий 2.** Фиксация random seed для полной воспроизводимости.")
code("""import pandas as pd
import numpy as np
import calendar
import time
import lightgbm as lgb
from xgboost import XGBRegressor

np.random.seed(2026)
SEED = 2026
t0 = time.time()""")

md("### Загрузка данных\nФайл `train_2.csv` должен находиться в той же директории, что и этот ноутбук.")
code("""train = pd.read_csv('train_2.csv')

# единый индекс месяца 0..25 (январь 2023 .. февраль 2025)
train['ym'] = train['Год'] * 12 + (train['Месяц'] - 1)
base = train['ym'].min()
train['mi'] = train['ym'] - base

piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c + base) % 12 for c in piv.columns])
yr  = np.array([(c + base) // 12 for c in piv.columns])
print('магазинов:', n, ' месяцев истории:', T)""")

md("### Статические и поведенческие признаки")
code("""STAT = {'work_hours':'Рабочие часы в день','open_age':'Дата открытия, категориальный',
        'area':'Торговая площадь, категориальный','region':'Регион',
        'population':'Численность населения','households':'Количество домохозяйств',
        'traffic_ped':'Трафик пеший, в час','traffic_auto':'Трафик авто, в час',
        'marketplaces':'Маркетплейсы, доставки, постаматы (100 м)',
        'medical':'Медицинские уч. и аптеки (300 м)','schools':'Школы (300 м)',
        'stops':'Остановки (300 м)','groceries':'Продуктовые магазины (500 м)',
        'pyaterochki':'Пятерочки (500 м)','cash':'Количество касс',
        'alcohol':'Флаг алкогольной лицензии'}
st = train.sort_values('mi').groupby('new_id').last()
stat = pd.DataFrame({k: st[v].values for k, v in STAT.items()}, index=st.index).reindex(piv.index)
CATS_ST = ['open_age', 'area', 'region']

BEH = {'promo':'Среднее количество промо товаров в чеке',
       'items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id', columns='mi', values=v).sort_index().values
      for k, v in BEH.items()}

# число дней в каждом месяце и РТО в пересчёте на день
def days_of(mi):
    y, m = (mi + base) // 12, (mi + base) % 12 + 1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T + 3)])
PD = M / DAYS[None, :T]""")

md("""### Сезонный индекс (per-day, без утечки)
Мультипликативный сезонный индекс по календарному месяцу строится только по полным годам
истории, доступным до прогнозируемого месяца.""")
code("""def seasonal(ti):
    S = np.ones(12)
    for m in range(12):
        rr = []
        for y in sorted(set(yr)):
            yc = [j for j in range(T) if yr[j] == y and j < ti]
            if len(yc) < 12:
                continue
            mc = [j for j in yc if mon[j] == m]
            if not mc:
                continue
            rr.append(PD[:, mc[0]] / PD[:, yc].mean(axis=1))
        if rr:
            S[m] = np.median(np.concatenate(rr))
    return S / np.exp(np.mean(np.log(S)))""")

md("""### Построение признаков
Для прогноза месяца `ti`: базовый прогноз — РТО предыдущего месяца (per-day, десезонная)
× сезонный индекс целевого месяца × число дней. Признаки — масштабонезависимые отношения
(тренд, волатильность), сезонный индекс, статика и поведенческий моментум. Целевая
переменная модели — мультипликативная поправка РТО(ti) / базовый прогноз.""")
code("""def build(ti, S, PDD):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base) % 12
    L = lambda k: PDD[:, ti - k] if ti - k >= 0 else np.full(n, np.nan)
    last_pd = PD[:, ti - 1]
    base_pred = (last_pd / S[(ti - 1 + base) % 12]) * S[mt] * DAYS[ti]

    f['tr_1_2'] = L(1)/L(2); f['tr_1_3'] = L(1)/L(3); f['tr_2_3'] = L(2)/L(3)
    f['tr_1_7'] = L(1)/L(7); f['tr_1_13'] = L(1)/L(13)
    rec3  = np.nanmean(np.c_[L(1), L(2), L(3)], axis=1)
    rec6  = np.nanmean(np.c_[[L(k) for k in range(1, 7)]], axis=0)
    rec12 = np.nanmean(np.c_[[L(k) for k in range(1, 13)]], axis=0)
    f['last_over_rec3'] = L(1)/rec3; f['last_over_rec6'] = L(1)/rec6
    f['rec3_over_rec12'] = rec3/rec12
    with np.errstate(all='ignore'):
        f['cv6'] = np.nanstd(np.c_[[L(k) for k in range(1, 7)]], axis=0) / rec6
    f['log_level'] = np.log(L(1))
    f['s_mt'] = S[mt]; f['s_ratio'] = S[mt] / S[(ti - 1 + base) % 12]
    f['days_ratio'] = DAYS[ti] / DAYS[ti - 1]
    for k in BEH:
        b = BP[k]
        b1  = b[:, ti-1]  if ti-1  >= 0 else np.full(n, np.nan)
        b2  = b[:, ti-2]  if ti-2  >= 0 else np.full(n, np.nan)
        b3  = b[:, ti-3]  if ti-3  >= 0 else np.full(n, np.nan)
        b13 = b[:, ti-13] if ti-13 >= 0 else np.full(n, np.nan)
        f[k + '_l1']   = b1
        f[k + '_chg']  = b1 - b2
        f[k + '_chg3'] = b1 - b3
        f[k + '_yoy']  = b1 - b13
    for k in STAT:
        f[k] = stat[k].values
    f['tgt_month'] = pd.Categorical([mt] * n, categories=list(range(12)))
    tgt = M[:, ti] if ti < T else None
    ratio = (tgt / base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio

CATS = ['tgt_month'] + CATS_ST""")

md("""### Сборка обучающей выборки и подготовка фичей на март 2025
Обучаем на всех 24 переходах истории (`ti` от 2 до 25). Целевая переменная — `log(РТО(ti) / base(ti))`,
отфильтрованная по диапазону [0.5, 2.0] для устойчивости.""")
code("""S = seasonal(26)
PDD = PD / S[mon][None, :]

X_list, y_list = [], []
for ti in range(2, 26):
    f, bp, tg, r = build(ti, S, PDD)
    ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
    X_list.append(f[ok]); y_list.append(np.log(r[ok]))
X = pd.concat(X_list, ignore_index=True)
y = np.concatenate(y_list)
print('обучающих примеров:', len(X))

fv, base_pred, _, _ = build(26, S, PDD)
print(f'[{time.time()-t0:.0f}s] фичи готовы')""")

md("""### Ансамбль LightGBM — 10 сидов
Усреднение 10 моделей с фиксированными seed снижает дисперсию финального прогноза.
Параметры подобраны причинным бэктестом и не переоптимизировались на тест.""")
code("""LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.015,
           feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
           min_child_samples=120, n_estimators=1600, reg_lambda=3.0,
           verbose=-1, n_jobs=-1)

X_lgb = X.copy()
Xv_lgb = fv.copy()
for c in CATS:
    X_lgb[c] = X_lgb[c].astype('category')
    Xv_lgb[c] = Xv_lgb[c].astype('category')

LGB_SEEDS = [2026, 7, 42, 13, 99, 1, 256, 1000, 314, 42424]
lgb_preds = []
for s in LGB_SEEDS:
    m = lgb.LGBMRegressor(random_state=s, **LGB)
    m.fit(X_lgb, y, categorical_feature=CATS)
    lgb_preds.append(m.predict(Xv_lgb))
pred_lgb = base_pred * np.exp(np.mean(lgb_preds, axis=0))
print(f'[{time.time()-t0:.0f}s] LGB×{len(LGB_SEEDS)} готов')""")

md("""### Ансамбль XGBoost — 2 сида
XGB добавляет диверсификацию ансамбля. На причинном бэктесте даёт MAPE на 0.1 п.п. хуже LGB,
но блендинг с LGB снижает суммарную ошибку.""")
code("""XGB = dict(objective='reg:absoluteerror', max_depth=7, learning_rate=0.03,
           n_estimators=1200, reg_lambda=3.0, subsample=0.8,
           colsample_bytree=0.7, verbosity=0, n_jobs=-1)

X_xgb = X.copy()
Xv_xgb = fv.copy()
for c in CATS:
    X_xgb[c] = X_xgb[c].astype('category').cat.codes
    Xv_xgb[c] = Xv_xgb[c].astype('category').cat.codes

XGB_SEEDS = [2026, 42]
xgb_preds = []
for s in XGB_SEEDS:
    m = XGBRegressor(random_state=s, tree_method='hist', **XGB)
    m.fit(X_xgb, y)
    xgb_preds.append(m.predict(Xv_xgb))
pred_xgb = base_pred * np.exp(np.mean(xgb_preds, axis=0))
print(f'[{time.time()-t0:.0f}s] XGB×{len(XGB_SEEDS)} готов')""")

md("""### Блендинг и калибровка
Веса блендинга **65% LGB + 35% XGB** найдены сеточным поиском на 4-фолдовом причинном бэктесте
(Mar-2024, Nov-2024, Dec-2024, Feb-2025). Глобальная калибровка α = 0.985 корректирует
систематическое завышение, вызванное замедлением YoY-роста (с +21% в 2023→2024 до +9.8% в 2024→2025).""")
code("""W_LGB, W_XGB = 0.65, 0.35
ALPHA = 0.985

blend = W_LGB * pred_lgb + W_XGB * pred_xgb
forecast_calibrated = blend * ALPHA

print(f'блендинг: {W_LGB} LGB + {W_XGB} XGB, калибровка ALPHA={ALPHA}')
print(f'средний рост к февралю 2025: {float(np.mean(forecast_calibrated / M[:, 25])):.4f}')""")

md("**Критерий 3.** Формирование файла посылки `test.csv`.")
code("""submission = pd.DataFrame({'new_id': stores, 'rto': forecast_calibrated}).sort_values('new_id')
submission.to_csv('test.csv', index=False)
print('записан test.csv, строк:', len(submission))
print(f'[{time.time()-t0:.0f}s] полное время выполнения')
submission.head()""")

md("Готово. Файл `test.csv` содержит прогноз РТО на март 2025 для всех 18 657 магазинов.")

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python', 'version': '3.13.0'}}

out_path = '/home/lexeler/test-next-stage/reproducible_solution.ipynb'
with open(out_path, 'w', encoding='utf-8') as fh:
    nbf.write(nb, fh)
print('notebook written:', out_path, len(cells), 'cells')
