"""SHAP magnitude chart on full training data (446K rows)."""
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False

df = pd.read_csv('/home/lexeler/test-next-stage/solution_2/защита/shap_importance_full.csv')

NAMES_RU = {
    'rec3_over_rec12':'Тренд 3/12','s_mt':'Сезон месяца','tgt_month':'Месяц цели',
    'tr_1_13':'YoY (1/13)','tr_1_2':'Лаг 1/2','region':'Регион',
    'last_over_rec3':'РТО к 3-мес','log_level':'Лог продаж','households':'Домохозяйства',
    'tr_1_7':'Лаг 1/7','cpi_lag1':'Инфляция мес','s_ratio':'Отнош. сезонов',
    'open_age':'Возраст магазина','work_days_target':'Раб. дни','items_l1':'Товары лаг1',
    'items_yoy':'Товары YoY','tr_1_3':'Лаг 1/3','promo_yoy':'Промо YoY',
    'days_to_easter':'До Пасхи','population':'Население','lent_days':'Дни поста',
    'lent_days_prev':'Пост (лаг)','tr_2_3':'Лаг 2/3','last_over_rec6':'РТО к 6-мес',
    'cv6':'Волатильность','promo_chg3':'Промо ∆3м','cancels_l1':'Отмены лаг1',
    'items_chg3':'Товары ∆3м','promo_l1':'Промо лаг1','cpi_yoy':'Инфляция год',
    'days_ratio':'Отнош. дней','area':'Площадь','traffic_ped':'Трафик пеший',
    'traffic_auto':'Трафик авто','cash':'Кассы','alcohol':'Алкоголь',
    'work_hours':'Часы работы','marketplaces':'Маркетплейсы','medical':'Аптеки',
    'schools':'Школы','stops':'Остановки','groceries':'Продуктовые',
    'pyaterochki':'Пятёрочки рядом','lent_fraction':'Доля поста',
    'maslenitsa_days':'Масленица','masl_days_prev':'Масл. (лаг)',
    'cancels_chg':'Отмены ∆м','cancels_chg3':'Отмены ∆3м','cancels_yoy':'Отмены YoY',
    'items_chg':'Товары ∆м','promo_chg':'Промо ∆м',
    'weekend_days_target':'Выходные','work_days_ratio':'Отнош. рабдней',
}

df = df.sort_values('pct_magnitude', ascending=False).head(20).copy()
df['ru'] = df['feature'].map(lambda x: NAMES_RU.get(x, x))
df = df.sort_values('pct_magnitude').reset_index(drop=True)

INK = '#1A1614'
INK_MUTED = '#6C625A'
BAR = '#2C3E50'

fig, ax = plt.subplots(figsize=(13.71, 7.71))
fig.patch.set_facecolor('#F4EFE5')
ax.set_facecolor('#F4EFE5')

y_pos = np.arange(len(df))
bars = ax.barh(y_pos, df['pct_magnitude'], color=BAR, alpha=0.92)

ax.set_yticks(y_pos)
ax.set_yticklabels(df['ru'], fontsize=11.5, color=INK)

for i, (v, ru) in enumerate(zip(df['pct_magnitude'], df['ru'])):
    ax.text(v + 0.015, i, f'{v:.2f}%', va='center', ha='left',
            fontsize=10, color=INK, fontweight='bold')

ax.set_xlim(0, df['pct_magnitude'].max() * 1.18)
xticks = ax.get_xticks()
ax.set_xticks(xticks)
ax.set_xticklabels([f'{x:.2f}%' for x in xticks], fontsize=10, color=INK_MUTED)

ax.set_title('')
fig.text(0.5, 0.95, 'Важность признаков в модели',
         fontsize=16, fontweight='bold', color=INK, ha='center', family='DejaVu Serif')
fig.text(0.5, 0.92, 'SHAP-магнитуда по 446 803 обучающим примерам (все 24 перехода месяц-к-месяцу)',
         fontsize=11, style='italic', color=INK_MUTED, ha='center', family='DejaVu Serif')

fig.text(0.5, 0.04,
         'средний вклад каждого признака в прогноз модели, %',
         ha='center', fontsize=10, color=INK_MUTED, family='DejaVu Sans')

plt.subplots_adjust(left=0.14, right=0.96, top=0.86, bottom=0.13)
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/09_shap_magnitude_full.png',
            dpi=140, facecolor='#F4EFE5')
plt.close()
print('Saved: plots/09_shap_magnitude_full.png')
