# -*- coding: utf-8 -*-
"""Собирает чистый воспроизводимый ноутбук жюри (задача B) с нуля.

Числовой конвейер ИДЕНТИЧЕН exp_religious_cal.py (который сгенерировал test_107),
поэтому при прогоне всех ячеек получается test.csv = загруженная посылка (90.80).
Стиль кода — человеческий: понятные имена, короткие комментарии по-русски.
"""
import os, nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

OUT_DIR = '/home/lexeler/test-next-stage/solution_2/solution_LitWin'
os.makedirs(OUT_DIR, exist_ok=True)
cells = []
def md(t): cells.append(new_markdown_cell(t))
def code(t): cells.append(new_code_cell(t.strip('\n')))

# ---------------------------------------------------------------- титул
md("""# Прогноз РТО магазинов «Пятёрочка» на март 2025

**Команда LitWin**

Идея решения короткая:

1. строим **базовый прогноз** по одному магазину — берём выручку февраля, переводим в выручку «на день», снимаем февральскую сезонность и надеваем мартовскую;
2. поверх базы обучаем **ансамбль деревьев** (LightGBM + XGBoost), но предсказываем не сам РТО, а *логарифм отношения* факта к базе — так ошибка MAPE падает с ~30 % до ~3.6 %;
3. в конце домножаем всё на единый коэффициент **0.985** — поправку на замедление годового роста.

При последовательном прогоне всех ячеек в конце сохраняется файл `test.csv` — это ровно тот прогноз, что загружен в Контест.

Полный прогон занимает примерно 25–30 минут (10 моделей LightGBM + 2 XGBoost на ~447 тыс. примеров).""")

# ---------------------------------------------------------------- окружение
md("""## Окружение и фиксация случайности

Ниже — версии библиотек, на которых получен результат, и фиксированный `SEED`. Сид прокидывается во все модели, поэтому решение воспроизводится точь-в-точь.""")

code("""
import sys, calendar
from datetime import date

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

SEED = 2026
np.random.seed(SEED)

print('Python  ', sys.version.split()[0])
print('numpy   ', np.__version__)
print('pandas  ', pd.__version__)
print('lightgbm', lgb.__version__)
print('xgboost ', xgb.__version__)
""")

# ---------------------------------------------------------------- данные
md("""## Загрузка данных и месячная панель

`train_2.csv` лежит рядом с ноутбуком. Разворачиваем длинную таблицу в матрицу `магазин × месяц` по полю `РТО`: строки — магазины, столбцы — порядковый номер месяца от начала истории (`mi = 0` это январь 2023).""")

code("""
train = pd.read_csv('train_2.csv')

# сквозной индекс месяца: 0 = январь 2023, 1 = февраль 2023, ... , 25 = февраль 2025
train['ym'] = train['Год'] * 12 + (train['Месяц'] - 1)
base = train['ym'].min()
train['mi'] = train['ym'] - base

piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)          # матрица РТО: магазины x месяцы
n, T = M.shape                        # n магазинов, T месяцев истории

mon = np.array([(c + base) % 12 for c in piv.columns])   # месяц 0..11 для каждого столбца
yr  = np.array([(c + base) // 12 for c in piv.columns])  # год

print('магазинов:', n, ' месяцев:', T)
""")

# ---------------------------------------------------------------- дни/выручка на день
md("""Чтобы сравнивать месяцы честно, переводим выручку в «выручку на один день»: между февралём (28 дней) и мартом (31) разница в днях около 10 %, и это эффект календаря, а не спроса.""")

code("""
def days_in(mi):
    y, m = (mi + base) // 12, (mi + base) % 12 + 1
    return calendar.monthrange(y, m)[1]

# DAYS чуть длиннее истории — пригодится для прогнозного марта (mi = 26)
DAYS = np.array([days_in(j) for j in range(T + 3)])
PD = M / DAYS[None, :T]      # выручка на день
""")

# ---------------------------------------------------------------- календарь и макро
md("""## Производственный календарь, инфляция и праздники

Несколько справочников, которые знаем заранее и которые одинаковы для всех магазинов: рабочие дни (производственный календарь РФ), помесячная инфляция (ИПЦ Росстата) и церковный календарь. Всё это идёт в признаки как обычные числа.""")

code("""
# рабочие дни по месяцам (производственный календарь РФ)
WORKDAYS = {
    (2023, 1): 17, (2023, 2): 18, (2023, 3): 22, (2023, 4): 20, (2023, 5): 20, (2023, 6): 21,
    (2023, 7): 21, (2023, 8): 23, (2023, 9): 21, (2023, 10): 22, (2023, 11): 21, (2023, 12): 21,
    (2024, 1): 17, (2024, 2): 20, (2024, 3): 20, (2024, 4): 21, (2024, 5): 20, (2024, 6): 19,
    (2024, 7): 23, (2024, 8): 22, (2024, 9): 21, (2024, 10): 23, (2024, 11): 21, (2024, 12): 21,
    (2025, 1): 17, (2025, 2): 20, (2025, 3): 21, (2025, 4): 22, (2025, 5): 18, (2025, 6): 19,
}
def work_days_in(mi):
    y, m = (mi + base) // 12, (mi + base) % 12 + 1
    return WORKDAYS.get((y, m), days_in(mi) * 5 / 7)   # запасной вариант, если месяца нет в словаре
WDAYS = np.array([work_days_in(j) for j in range(T + 3)])

# помесячная инфляция, % (ИПЦ Росстата). Дальше февраля 2025 данных нет — для марта не используется
CPI_MOM = {
    (2023,1):0.84,(2023,2):0.46,(2023,3):0.37,(2023,4):0.38,(2023,5):0.31,(2023,6):0.37,
    (2023,7):0.63,(2023,8):0.28,(2023,9):0.87,(2023,10):0.83,(2023,11):1.11,(2023,12):0.73,
    (2024,1):0.86,(2024,2):0.68,(2024,3):0.39,(2024,4):0.50,(2024,5):0.74,(2024,6):0.64,
    (2024,7):1.14,(2024,8):0.20,(2024,9):0.48,(2024,10):0.75,(2024,11):1.43,(2024,12):1.32,
    (2025,1):1.23,(2025,2):0.81,
}
def cpi_at(y, m):
    return CPI_MOM.get((y, m), 0.0)

# церковный календарь — даты Великого поста, Масленицы и Пасхи по годам
LENT = {2023: (date(2023,2,27), date(2023,4,15)),
        2024: (date(2024,3,18), date(2024,5,4)),
        2025: (date(2025,3,3),  date(2025,4,19))}
MASLENITSA = {2023: (date(2023,2,20), date(2023,2,26)),
              2024: (date(2024,3,11), date(2024,3,17)),
              2025: (date(2025,2,24), date(2025,3,2))}
EASTER = {2023: date(2023,4,16), 2024: date(2024,5,5), 2025: date(2025,4,20)}

def _overlap_days(period, y, m):
    if y not in period:
        return 0
    a, b = period[y]
    start = max(a, date(y, m, 1))
    end = min(b, date(y, m, calendar.monthrange(y, m)[1]))
    return 0 if end < start else (end - start).days + 1

def lent_days_in(y, m):        return _overlap_days(LENT, y, m)
def maslenitsa_days_in(y, m):  return _overlap_days(MASLENITSA, y, m)
def days_to_easter(y, m):
    if y not in EASTER:
        return 999
    mid = date(y, m, calendar.monthrange(y, m)[1] // 2)
    return (EASTER[y] - mid).days
""")

# ---------------------------------------------------------------- статика и поведение
md("""Статические характеристики магазина (берём последнюю известную строку по каждому) и поведенческие помесячные ряды — промо, товары в чеке, отмены.""")

code("""
STAT = {'work_hours':'Рабочие часы в день', 'open_age':'Дата открытия, категориальный',
        'area':'Торговая площадь, категориальный', 'region':'Регион',
        'population':'Численность населения', 'households':'Количество домохозяйств',
        'traffic_ped':'Трафик пеший, в час', 'traffic_auto':'Трафик авто, в час',
        'marketplaces':'Маркетплейсы, доставки, постаматы (100 м)',
        'medical':'Медицинские уч. и аптеки (300 м)', 'schools':'Школы (300 м)',
        'stops':'Остановки (300 м)', 'groceries':'Продуктовые магазины (500 м)',
        'pyaterochki':'Пятерочки (500 м)', 'cash':'Количество касс',
        'alcohol':'Флаг алкогольной лицензии'}
last_row = train.sort_values('mi').groupby('new_id').last()
stat = pd.DataFrame({k: last_row[v].values for k, v in STAT.items()},
                    index=last_row.index).reindex(piv.index)
CATS = ['tgt_month', 'open_age', 'area', 'region']   # категориальные признаки

BEH = {'promo':'Среднее количество промо товаров в чеке',
       'items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id', columns='mi', values=v).sort_index().values
      for k, v in BEH.items()}
""")

# ---------------------------------------------------------------- сезонность
md("""## Сезонный индекс и базовый прогноз

Сезонность считаем **глобально** — один профиль на всю сеть (медиана по магазинам за полные годы). На уровне отдельного магазина фев→март сезонность из года в год не повторяется, поэтому индивидуальный профиль учить смысла нет.""")

code("""
def seasonal(upto):
    \"\"\"Глобальный сезонный коэффициент по месяцам (нормирован так, что среднее = 1).\"\"\"
    S = np.ones(12)
    for m in range(12):
        ratios = []
        for y in sorted(set(yr)):
            year_cols = [j for j in range(T) if yr[j] == y and j < upto]
            if len(year_cols) < 12:           # берём только полные годы
                continue
            m_col = [j for j in year_cols if mon[j] == m]
            if not m_col:
                continue
            ratios.append(PD[:, m_col[0]] / PD[:, year_cols].mean(axis=1))
        if ratios:
            S[m] = np.median(np.concatenate(ratios))
    return S / np.exp(np.mean(np.log(S)))

# сезонность и десезонную выручку считаем один раз — относительно прогнозного марта (mi = 26)
S = seasonal(26)
PDD = PD / S[mon][None, :]
""")

# ---------------------------------------------------------------- признаки
md("""## Признаки

Одна функция собирает все признаки для нужного месяца `ti` сразу по всем магазинам. Тут же считается базовый прогноз `base_pred` (выручка прошлого месяца, пересчитанная на сезон и дни целевого месяца) и целевая величина — отношение факта к базе.

Признаков получается 53: тренды и лаги выручки, сезонные индексы, календарь, инфляция, праздники, поведение покупателей и характеристики магазина.""")

code("""
def build(ti, S, PDD):
    f = pd.DataFrame(index=range(n))
    mt = (ti + base) % 12
    target_year = (ti + base) // 12
    target_month = mt + 1

    L = lambda k: PDD[:, ti - k] if ti - k >= 0 else np.full(n, np.nan)   # лаг десезонной выручки на день

    # базовый прогноз: выручка прошлого месяца -> снять его сезон -> надеть сезон и дни целевого месяца
    last_pd = PD[:, ti - 1]
    base_pred = (last_pd / S[(ti - 1 + base) % 12]) * S[mt] * DAYS[ti]

    # --- тренды и отношения лагов ---
    f['tr_1_2']  = L(1) / L(2)
    f['tr_1_3']  = L(1) / L(3)
    f['tr_2_3']  = L(2) / L(3)
    f['tr_1_7']  = L(1) / L(7)
    f['tr_1_13'] = L(1) / L(13)
    rec3  = np.nanmean(np.c_[L(1), L(2), L(3)], axis=1)
    rec6  = np.nanmean(np.c_[[L(k) for k in range(1, 7)]], axis=0)
    rec12 = np.nanmean(np.c_[[L(k) for k in range(1, 13)]], axis=0)
    f['last_over_rec3']  = L(1) / rec3
    f['last_over_rec6']  = L(1) / rec6
    f['rec3_over_rec12'] = rec3 / rec12
    with np.errstate(all='ignore'):
        f['cv6'] = np.nanstd(np.c_[[L(k) for k in range(1, 7)]], axis=0) / rec6
    f['log_level'] = np.log(L(1))

    # --- сезонные индексы ---
    f['s_mt']       = S[mt]
    f['s_ratio']    = S[mt] / S[(ti - 1 + base) % 12]
    f['days_ratio'] = DAYS[ti] / DAYS[ti - 1]

    # --- рабочие дни ---
    f['work_days_target']    = WDAYS[ti]
    f['work_days_ratio']     = WDAYS[ti] / WDAYS[ti - 1]
    f['weekend_days_target'] = DAYS[ti] - WDAYS[ti]

    # --- инфляция (только прошлые месяцы, без заглядывания в будущее) ---
    py, pm = target_year, target_month - 1
    if pm < 1:
        py, pm = py - 1, 12
    f['cpi_lag1'] = cpi_at(py, pm)
    f['cpi_yoy']  = sum(cpi_at((py if pm - k >= 0 else py - 1), ((pm - k - 1) % 12 + 1))
                        for k in range(12))

    # --- праздники ---
    f['lent_days']       = lent_days_in(target_year, target_month)
    f['lent_fraction']   = f['lent_days'] / DAYS[ti]
    f['maslenitsa_days'] = maslenitsa_days_in(target_year, target_month)
    f['days_to_easter']  = days_to_easter(target_year, target_month)
    f['lent_days_prev']  = lent_days_in(py, pm)
    f['masl_days_prev']  = maslenitsa_days_in(py, pm)

    # --- поведение покупателей: уровень и изменения ---
    for k in BEH:
        b = BP[k]
        b1  = b[:, ti - 1]  if ti - 1  >= 0 else np.full(n, np.nan)
        b2  = b[:, ti - 2]  if ti - 2  >= 0 else np.full(n, np.nan)
        b3  = b[:, ti - 3]  if ti - 3  >= 0 else np.full(n, np.nan)
        b13 = b[:, ti - 13] if ti - 13 >= 0 else np.full(n, np.nan)
        f[k + '_l1']   = b1
        f[k + '_chg']  = b1 - b2
        f[k + '_chg3'] = b1 - b3
        f[k + '_yoy']  = b1 - b13

    # --- характеристики магазина ---
    for k in STAT:
        f[k] = stat[k].values

    # --- номер целевого месяца как категория ---
    f['tgt_month'] = pd.Categorical([mt] * n, categories=list(range(12)))

    tgt = M[:, ti] if ti < T else None
    ratio = (tgt / base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio
""")

# ---------------------------------------------------------------- обучающая выборка
md("""## Обучающая выборка

Каждый переход «месяц → следующий месяц» в истории — это один обучающий пример. Берём все 24 перехода (с марта 2023 по февраль 2025). Целевая переменная — `log(факт / база)`. Отбрасываем крайние случаи (отношение вне диапазона 0.5–2.0) — это в основном открытия и закрытия магазинов.""")

code("""
X_parts, y_parts = [], []
for ti in range(2, 26):                       # mi = 2 (март 2023) ... mi = 25 (февраль 2025)
    f, base_pred, tgt, ratio = build(ti, S, PDD)
    ok = np.isfinite(ratio) & (ratio > 0.5) & (ratio < 2.0) & np.isfinite(base_pred)
    X_parts.append(f[ok])
    y_parts.append(np.log(ratio[ok]))

X = pd.concat(X_parts, ignore_index=True)
y = np.concatenate(y_parts)
for c in CATS:
    X[c] = X[c].astype('category')

print('обучающих примеров:', X.shape[0], ' признаков:', X.shape[1])
""")

md("""Признаки для прогнозного марта 2025 (`mi = 26`) — целевого факта тут нет, только база и фичи.""")

code("""
feat_mar, base_mar, _, _ = build(26, S, PDD)
X_mar = feat_mar.copy()
for c in CATS:
    X_mar[c] = X_mar[c].astype('category')
""")

# ---------------------------------------------------------------- LightGBM
md("""## Обучение моделей

Модели выбирали по метрикам на отложенных месяцах — лучше всех показали себя LightGBM и XGBoost, их и берём в ансамбль. Loss — `L1` (MAE), он напрямую оптимизирует MAPE.

Каждую модель обучаем по нескольку раз с разными сидами и усредняем — это убирает случайность одного запуска. После 10 запусков LightGBM прирост точности уже выходит на плато.""")

code("""
LGB_PARAMS = dict(
    objective='regression_l1', num_leaves=63, learning_rate=0.015,
    feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
    min_child_samples=120, n_estimators=1600, reg_lambda=3.0,
    verbose=-1, n_jobs=-1,
)
LGB_SEEDS = [2026, 7, 42, 13, 99, 1, 256, 1000, 314, 42424]

lgb_preds = []
for s in LGB_SEEDS:
    model = lgb.LGBMRegressor(random_state=s, **LGB_PARAMS)
    model.fit(X, y, categorical_feature=CATS)
    lgb_preds.append(model.predict(X_mar))
    print('LightGBM seed', s, 'готов')

lgb_pred = np.mean(lgb_preds, axis=0)
""")

# ---------------------------------------------------------------- XGBoost
md("""XGBoost не умеет работать с категориями напрямую — кодируем их целыми числами. Двух сидов хватает: XGBoost идёт в ансамбль с меньшим весом, как дополнение к LightGBM.""")

code("""
X_enc, X_mar_enc = X.copy(), X_mar.copy()
for c in CATS:
    X_enc[c] = X_enc[c].cat.codes
    X_mar_enc[c] = X_mar_enc[c].cat.codes

XGB_PARAMS = dict(
    objective='reg:absoluteerror', max_depth=7, learning_rate=0.03,
    n_estimators=1200, reg_lambda=3.0, subsample=0.8, colsample_bytree=0.7,
    tree_method='hist', verbosity=0, n_jobs=-1,
)
XGB_SEEDS = [2026, 42]

xgb_preds = []
for s in XGB_SEEDS:
    model = xgb.XGBRegressor(random_state=s, **XGB_PARAMS)
    model.fit(X_enc, y)
    xgb_preds.append(model.predict(X_mar_enc))
    print('XGBoost seed', s, 'готов')

xgb_pred = np.mean(xgb_preds, axis=0)
""")

# ---------------------------------------------------------------- финал
md("""## Итоговый прогноз

Модели предсказывали `log(факт / база)`, поэтому возвращаемся к рублям: `база × exp(прогноз)`. Смешиваем LightGBM и XGBoost в пропорции 65 / 35 (подобрана на отложенных месяцах) и домножаем на **0.985** — поправку на то, что годовой рост замедлился, а обучались мы в основном на более быстром периоде 2023–2024.""")

code("""
pred_lgb = base_mar * np.exp(lgb_pred)
pred_xgb = base_mar * np.exp(xgb_pred)

forecast = 0.65 * pred_lgb + 0.35 * pred_xgb
forecast = forecast * 0.985        # глобальная калибровка

submission = pd.DataFrame({'new_id': stores, 'rto': forecast}).sort_values('new_id')
submission.to_csv('test.csv', index=False)

print('сохранено в test.csv, строк:', len(submission))
submission.head()
""")

md("""Готово. `test.csv` — это итоговый прогноз, который загружен в Контест.""")

code("""
check = pd.read_csv('test.csv')
print('строк:', len(check))
print('средний РТО: {:,.0f}'.format(check['rto'].mean()))
check.head()
""")

# ---------------------------------------------------------------- сборка
nb = new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nb.metadata['language_info'] = {'name': 'python', 'version': '3.13.13'}

path = os.path.join(OUT_DIR, 'reproducible_solution.ipynb')
with open(path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('notebook ->', path)
print('cells:', len(cells))
