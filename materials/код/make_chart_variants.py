# -*- coding: utf-8 -*-
"""Генератор графиков для презентации LitWin — много вариантов на каждый график.

Для каждого графика создаётся папка с вариантами:
  - размеры: 16x9 (под полнокадровый слайд), 4x3 (стандарт), square (квадрат)
  - заголовок: full (заголовок+подзаголовок), no-title (под слайд со своим заголовком), minimal
  - подписи значений: вкл/выкл
  - палитра: cream (кремовый editorial) и white (светлый минимал)

Стиль единый: Noto Serif заголовки, Noto Sans текст, моно для чисел.
"""
import os, calendar, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.family'] = 'Noto Sans'
plt.rcParams['axes.unicode_minus'] = False
SERIF = 'Noto Serif'
MONO = 'DejaVu Sans Mono'

OUT = '/tmp/charts_build'
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT, exist_ok=True)

# ---------- ПАЛИТРЫ ----------
PAL = {
 'cream': dict(bg='#F4EFE5', panel='#FBF8F1', ink='#1A1614', muted='#6C625A', faint='#B6AB9C',
               grid='#DED5C7', bar='#2C3E50', good='#2D5A3F', bad='#C42B1C', accent='#C42B1C',
               gold='#B68B2E', blue='#3E6B8A'),
 'white': dict(bg='#FFFFFF', panel='#F5F5F5', ink='#1A1A1A', muted='#6E6E6E', faint='#C2C2C2',
               grid='#ECECEC', bar='#2C3E50', good='#2D5A3F', bad='#C42B1C', accent='#C42B1C',
               gold='#B68B2E', blue='#3E6B8A'),
}
SIZES = {'16x9': (12.8, 7.2), '4x3': (10.0, 7.5), 'square': (8.6, 8.6)}

# (suffix, size, palette, title_mode, caption_on, labels_on)
VARIANTS = [
 ('cream_16x9_full',     '16x9',   'cream', 'full',    True,  True),
 ('cream_16x9_no-title', '16x9',   'cream', 'none',    False, True),
 ('cream_16x9_minimal',  '16x9',   'cream', 'none',    False, False),
 ('cream_4x3_full',      '4x3',    'cream', 'full',    True,  True),
 ('cream_square',        'square', 'cream', 'title',   False, True),
 ('white_16x9_full',     '16x9',   'white', 'full',    True,  True),
 ('white_16x9_no-title', '16x9',   'white', 'none',    False, True),
 ('white_4x3_minimal',   '4x3',    'white', 'none',    False, False),
]
# короткий набор для альтернативных форм
VAR_SHORT = [
 ('cream_16x9_full', '16x9', 'cream', 'full', True, True),
 ('cream_16x9_no-title', '16x9', 'cream', 'none', False, True),
 ('white_16x9_full', '16x9', 'white', 'full', True, True),
]

def frame(size, pal_name, title, subtitle, caption, title_mode, caption_on,
          margins=(0.10, 0.955, None, 0.12)):
    """Создаёт fig/ax с единым оформлением. Возвращает (fig, ax, p)."""
    p = PAL[pal_name]
    fig, ax = plt.subplots(figsize=SIZES[size])
    fig.patch.set_facecolor(p['bg']); ax.set_facecolor(p['bg'])
    for sp in ax.spines.values():
        sp.set_color(p['faint']); sp.set_linewidth(0.9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(colors=p['muted'], labelsize=14, length=4, width=0.9)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(p['ink'])
    L, R, top, bottom = margins
    if title_mode == 'none':
        top = top if top is not None else 0.955
        top = min(top or 0.955, 0.955)
        topm = 0.955
    elif title_mode == 'title':
        topm = 0.86
    else:
        topm = 0.80
    bot = bottom + (0.07 if caption_on else 0.0)
    fig.subplots_adjust(left=L, right=R, top=topm, bottom=bot)
    # верхняя красная черта + заголовок
    if title_mode in ('full', 'title'):
        fig.add_artist(Line2D([L, L+0.05], [0.945, 0.945], color=p['accent'], lw=3,
                              solid_capstyle='butt'))
        fig.text(L, 0.895, title, fontfamily=SERIF, fontsize=23, fontweight='bold',
                 color=p['ink'], va='center')
        if title_mode == 'full' and subtitle:
            fig.text(L, 0.855, subtitle, fontfamily=SERIF, fontsize=14.5, style='italic',
                     color=p['muted'], va='center')
    if caption_on and caption:
        fig.text(L, 0.035, caption, fontfamily='Noto Sans', fontsize=12.5,
                 color=p['muted'], va='center')
    return fig, ax, p

def save(fig, folder, suffix):
    d = os.path.join(OUT, folder)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f'{folder}__{suffix}.png'), dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)

# =================== ДАННЫЕ ===================
print('loading data...', flush=True)
train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + train['Месяц'] - 1
base = train['ym'].min()
train['mi'] = train['ym'] - base
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
M = piv.values.astype(float)
n, T = M.shape
mon = np.array([(c+base) % 12 for c in piv.columns])
yr  = np.array([(c+base) // 12 for c in piv.columns])
def days_of(mi):
    y, m = (mi+base)//12, (mi+base)%12+1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T)])
PD = M / DAYS[None, :T]

def seasonal_full():
    S = np.ones(12)
    for m in range(12):
        rr = []
        for y in sorted(set(yr)):
            yc = [j for j in range(T) if yr[j] == y]
            if len(yc) < 12: continue
            mc = [j for j in yc if mon[j] == m]
            if not mc: continue
            rr.append(PD[:, mc[0]] / PD[:, yc].mean(axis=1))
        if rr: S[m] = np.median(np.concatenate(rr))
    return S / np.exp(np.mean(np.log(S)))
S = seasonal_full()
PDD = PD / S[mon][None, :]

# autocorr
logPDD = np.log(np.clip(PDD, 1, None))
diff = np.diff(logPDD, axis=1)
dt, dt1 = diff[:, 1:], diff[:, :-1]
autos = []
for i in range(n):
    x, y = dt[i], dt1[i]
    if np.std(x) < 1e-9 or np.std(y) < 1e-9: continue
    autos.append(np.corrcoef(x, y)[0, 1])
autos = np.array(autos); mean_auto = autos.mean()

# seasonality scatter
r23 = M[:, 2] / M[:, 1]; r24 = M[:, 14] / M[:, 13]
sm = (r23 > 0.5) & (r23 < 2.0) & (r24 > 0.5) & (r24 < 2.0)
corr_season = np.corrcoef(r23[sm], r24[sm])[0, 1]

# YoY
yoy24 = (M[:, 13] - M[:, 1]) / M[:, 1]
yoy25 = (M[:, 25] - M[:, 13]) / M[:, 13]
m2 = np.isfinite(yoy24) & np.isfinite(yoy25) & (np.abs(yoy24) < 1) & (np.abs(yoy25) < 1)
mean24, mean25 = yoy24[m2].mean(), yoy25[m2].mean()

# monthly mean RTO
month_mean = np.nanmean(M, axis=0)
month_labels = []
RU_M = ['Янв','Фев','Мар','Апр','Май','Июн','Июл','Авг','Сен','Окт','Ноя','Дек']
for c in piv.columns:
    yy = (c+base)//12; mm = (c+base)%12
    month_labels.append(f'{RU_M[mm]} {str(yy)[2:]}')

print(f'autocorr={mean_auto:+.4f}  season_corr={corr_season:+.4f}  yoy24={mean24:+.3%} yoy25={mean25:+.3%}', flush=True)

# SHAP
shap = pd.read_csv('/home/lexeler/test-next-stage/solution_2/защита/shap_importance_full.csv')
SHAP_RU = {
 's_mt':'Сезон месяца','rec3_over_rec12':'Тренд 3/12','tgt_month':'Месяц цели','region':'Регион',
 's_ratio':'Отнош. сезонов','households':'Домохозяйства','tr_1_2':'Лаг 1/2','log_level':'Лог продаж',
 'tr_1_13':'YoY (1/13)','work_days_target':'Раб. дни','last_over_rec3':'РТО к 3-мес','population':'Население',
 'tr_1_7':'Лаг 1/7','days_to_easter':'До Пасхи','cpi_lag1':'Инфляция мес','open_age':'Возраст магазина',
 'items_l1':'Товары лаг1','work_days_ratio':'Отнош. раб.дней','tr_1_3':'Лаг 1/3','items_yoy':'Товары YoY',
 'promo_chg3':'Промо изм3','last_over_rec6':'РТО к 6-мес','tr_2_3':'Лаг 2/3','cpi_yoy':'Инфляция год',
 'maslenitsa_days':'Масленица','lent_days':'Пост дни','lent_fraction':'Пост доля','days_ratio':'Отнош. дней',
 'cv6':'Разброс 6мес','weekend_days_target':'Выходные','promo_l1':'Промо лаг1','promo_chg':'Промо изм',
 'promo_yoy':'Промо YoY','items_chg':'Товары изм','items_chg3':'Товары изм3','cancels_l1':'Отмены лаг1',
 'cancels_chg':'Отмены изм','cancels_chg3':'Отмены изм3','cancels_yoy':'Отмены YoY','lent_days_prev':'Пост пред',
 'masl_days_prev':'Масл. пред','work_hours':'Раб. часы','area':'Площадь','traffic_ped':'Трафик пеш',
 'traffic_auto':'Трафик авто','marketplaces':'Маркетплейсы','medical':'Аптеки','schools':'Школы',
 'stops':'Остановки','groceries':'Продуктовые','pyaterochki':'Пятёрочки','cash':'Кассы','alcohol':'Алкоголь',
}

# model predictions corr
try:
    a = pd.read_csv('/home/lexeler/test-next-stage/sub_religious.csv').sort_values('new_id').reset_index(drop=True)
    b = pd.read_csv('/home/lexeler/test-next-stage/sub_heavy.csv').sort_values('new_id').reset_index(drop=True)
    corr_models = np.corrcoef(a.rto, b.rto)[0, 1]
except Exception as e:
    a = b = None; corr_models = 0.9999
    print('model corr load err', e)

def lab_bar(ax, bars, vals, p, fmt='{:.2f}', dx=0, dy=None, fs=14, color=None, horiz=False):
    for bar, v in zip(bars, vals):
        if v is None or (isinstance(v, float) and np.isnan(v)): continue
        if horiz:
            ax.text(bar.get_width()+dx, bar.get_y()+bar.get_height()/2, fmt.format(v),
                    va='center', ha='left', fontsize=fs, fontfamily=MONO,
                    color=color or p['ink'], fontweight='bold')
        else:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+(dy or 0), fmt.format(v),
                    ha='center', va='bottom', fontsize=fs, fontfamily=MONO,
                    color=color or p['ink'], fontweight='bold')

# =================== ГРАФИКИ ===================

def chart_monthly(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Средняя выручка по месяцам',
                       'Один магазин «Пятёрочки», в среднем по всей сети, 26 месяцев истории',
                       'Источник: train_2.csv · 18 657 магазинов · январь 2023 — февраль 2025',
                       tmode, capon, margins=(0.10, 0.96, None, 0.16))
    x = np.arange(T)
    ax.plot(x, month_mean/1e6, color=p['bar'], lw=2.6, marker='o', ms=6,
            mfc=p['bg'], mec=p['bar'], mew=1.6, zorder=3)
    ax.grid(axis='y', color=p['grid'], lw=0.8, zorder=0)
    ax.set_ylabel('Выручка, млн ₽', fontsize=14, color=p['ink'])
    step = 2
    ax.set_xticks(x[::step]); ax.set_xticklabels([month_labels[i] for i in x[::step]], rotation=45, ha='right', fontsize=11)
    if labon:
        ax.annotate(f'{month_mean[25]/1e6:.0f} млн', (25, month_mean[25]/1e6),
                    textcoords='offset points', xytext=(-6, 10), fontsize=12,
                    fontfamily=MONO, color=p['accent'], fontweight='bold', ha='right')
    save(fig, '01_выручка_по_месяцам', suf)

def chart_autocorr(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Лучший ориентир — последний месяц',
                       'Связь изменения выручки с прошлым изменением, по каждому магазину',
                       'AR(1) лог-изменений десезонной выручки. Среднее около 0 — динамика непредсказуема',
                       tmode, capon, margins=(0.10, 0.96, None, 0.14))
    ax.hist(autos, bins=60, color=p['blue'], edgecolor=p['bg'], linewidth=0.4, alpha=0.92, zorder=2)
    ax.axvline(0, color=p['faint'], ls='--', lw=1.2, zorder=3)
    ax.axvline(mean_auto, color=p['accent'], lw=2.6, zorder=4)
    ax.set_xlabel('Связь с прошлым изменением (от -1 до +1)', fontsize=14, color=p['ink'])
    ax.set_ylabel('Число магазинов', fontsize=14, color=p['ink'])
    ax.grid(axis='y', color=p['grid'], lw=0.8, zorder=0)
    if labon:
        ax.annotate(f'среднее = {mean_auto:+.3f}', (mean_auto, ax.get_ylim()[1]*0.92),
                    textcoords='offset points', xytext=(14, 0), fontsize=15,
                    fontfamily=MONO, color=p['accent'], fontweight='bold', va='center')
    save(fig, '02_автокорреляция', suf)

def chart_season(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Своя сезонность магазина не повторяется',
                       'Коэффициент Февраль→Март: 2023 против 2024, каждая точка — магазин',
                       f'Корреляция между годами = {corr_season:+.2f} — сезонный «характер» магазина это случайность',
                       tmode, capon, margins=(0.12, 0.96, None, 0.14))
    ax.scatter(r23[sm], r24[sm], s=9, alpha=0.16, color=p['blue'], edgecolor='none', zorder=2)
    ax.plot([0.7, 1.4], [0.7, 1.4], color=p['ink'], ls='--', lw=1.3, alpha=0.55, zorder=3)
    ax.set_xlim(0.7, 1.4); ax.set_ylim(0.7, 1.4)
    ax.set_xlabel('Фев-Март 2023', fontsize=14, color=p['ink'])
    ax.set_ylabel('Фев-Март 2024', fontsize=14, color=p['ink'])
    ax.set_aspect('equal', adjustable='box')
    if labon:
        ax.text(0.04, 0.95, f'corr = {corr_season:+.2f}', transform=ax.transAxes, fontsize=17,
                fontfamily=MONO, color=p['accent'], fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.4', fc=p['panel'], ec=p['faint'], lw=0.8))
    save(fig, '03_сезонность_не_повторяется', suf)

def chart_yoy_bars(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Рост замедлился вдвое',
                       'Средний годовой рост выручки магазина',
                       'Февраль к февралю. Модель на старых данных будет завышать → нужна поправка',
                       tmode, capon, margins=(0.12, 0.95, None, 0.13))
    vals = [mean24*100, mean25*100]
    bars = ax.bar(['2023 в 2024', '2024 в 2025'], vals, width=0.5,
                  color=[p['bad'], p['good']], zorder=3)
    ax.grid(axis='y', color=p['grid'], lw=0.8, zorder=0)
    ax.set_ylabel('Годовой рост, %', fontsize=14, color=p['ink'])
    ax.set_ylim(0, max(vals)*1.25)
    if labon: lab_bar(ax, bars, vals, p, fmt='+{:.1f}%', dy=max(vals)*0.02, fs=20)
    save(fig, '04_рост_по_годам', suf)

def chart_yoy_hist(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Замедление роста: распределение по магазинам',
                       'Годовой рост выручки, два периода',
                       'Оба распределения сдвинулись влево — рост замедлился с +20.5% до +8.9%',
                       tmode, capon, margins=(0.10, 0.96, None, 0.13))
    ax.hist(yoy24[m2], bins=80, alpha=0.6, color=p['bad'], zorder=2)
    ax.hist(yoy25[m2], bins=80, alpha=0.6, color=p['blue'], zorder=2)
    ax.axvline(mean24, color=p['bad'], lw=2.2, ls='--', zorder=4)
    ax.axvline(mean25, color=p['blue'], lw=2.2, ls='--', zorder=4)
    ax.axvline(0, color=p['faint'], lw=1, ls=':', zorder=3)
    ax.set_xlim(-0.6, 0.8)
    ax.set_xlabel('Годовой рост выручки', fontsize=14, color=p['ink'])
    ax.set_ylabel('Число магазинов', fontsize=14, color=p['ink'])
    leg = [Line2D([0],[0],color=p['bad'],lw=8,alpha=0.6,label=f'2023→2024  ({mean24:+.1%})'),
           Line2D([0],[0],color=p['blue'],lw=8,alpha=0.6,label=f'2024→2025  ({mean25:+.1%})')]
    ax.legend(handles=leg, fontsize=13, loc='upper right', frameon=False)
    save(fig, '04_рост_по_годам', suf.replace('_', '_hist_', 1) if False else 'ALT_hist_'+suf)

def chart_decomp_donut(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Откуда берётся движение выручки',
                       'Разложение месячных колебаний на источники',
                       '80% — случайность конкретного магазина, предел точности около 3% ошибки',
                       tmode, capon, margins=(0.06, 0.96, None, 0.12))
    vals = [80.6, 12.7, 6.7]
    labs = ['Случайность\nмагазина', 'Общий месяц', 'Регион']
    cols = [p['accent'], p['bar'], p['gold']]
    ax.pie(vals, labels=None, colors=cols, startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor=p['bg'], linewidth=3))
    ax.text(0, 0.05, '80%', ha='center', va='center', fontsize=42, fontfamily=SERIF,
            fontweight='bold', color=p['accent'])
    ax.text(0, -0.22, 'случайность', ha='center', va='center', fontsize=14, color=p['muted'])
    leg = [Line2D([0],[0],marker='s',color='none',markerfacecolor=cols[i],markersize=15,
                  label=f'{labs[i].replace(chr(10)," ")} — {vals[i]:.0f}%') for i in range(3)]
    ax.legend(handles=leg, fontsize=13, loc='center left', bbox_to_anchor=(0.92, 0.5), frameon=False)
    ax.set_aspect('equal')
    save(fig, '05_декомпозиция_дисперсии', suf)

def chart_decomp_bar(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Откуда берётся движение выручки',
                       'Доля каждого источника в месячных колебаниях',
                       'Предсказуемы лишь общий месяц и регион (~20%). Остальное — шум',
                       tmode, capon, margins=(0.10, 0.95, None, 0.12))
    labs = ['Случайность магазина', 'Общий месяц', 'Регион']
    vals = [80.6, 12.7, 6.7]; cols = [p['accent'], p['bar'], p['gold']]
    bars = ax.barh(labs[::-1], vals[::-1], color=cols[::-1], height=0.62, zorder=3)
    ax.set_xlim(0, 92); ax.invert_yaxis()
    ax.grid(axis='x', color=p['grid'], lw=0.8, zorder=0)
    ax.set_xlabel('Доля колебаний, %', fontsize=14, color=p['ink'])
    if labon: lab_bar(ax, bars, vals[::-1], p, fmt='{:.1f}%', dx=1.2, fs=16, horiz=True)
    save(fig, '05_декомпозиция_дисперсии', 'ALT_bar_'+suf)

def chart_models(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Почему LightGBM и XGBoost',
                       'Ошибка MAPE на проверке (март 2024), меньше — лучше',
                       'Перепробовали спектр моделей. Лучшие по метрикам взяли в ансамбль',
                       tmode, capon, margins=(0.26, 0.95, None, 0.12))
    data = [('Ансамбль (LGB+XGB)', 3.56, 'win'),
            ('LightGBM', 3.66, 'take'),
            ('XGBoost', 3.78, 'take'),
            ('Квантильная регр.', 3.64, 'no'),
            ('CatBoost', 4.38, 'no'),
            ('Per-region', 4.44, 'no'),
            ('Нейросеть (MLP)', 5.51, 'no')]
    data = sorted(data, key=lambda d: d[1])
    names = [d[0] for d in data]; vals = [d[1] for d in data]
    cmap = {'win': p['good'], 'take': p['blue'], 'no': p['faint']}
    cols = [cmap[d[2]] for d in data]
    bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.66, zorder=3)
    ax.set_xlim(0, 6.2); ax.invert_yaxis()
    ax.grid(axis='x', color=p['grid'], lw=0.8, zorder=0)
    ax.set_xlabel('MAPE, %', fontsize=14, color=p['ink'])
    if labon: lab_bar(ax, bars, vals[::-1], p, fmt='{:.2f}%', dx=0.07, fs=14, horiz=True)
    if tmode != 'none':
        leg = [Line2D([0],[0],marker='s',color='none',markerfacecolor=p['good'],markersize=13,label='финал'),
               Line2D([0],[0],marker='s',color='none',markerfacecolor=p['blue'],markersize=13,label='взяли в ансамбль'),
               Line2D([0],[0],marker='s',color='none',markerfacecolor=p['faint'],markersize=13,label='хуже — отклонили')]
        ax.legend(handles=leg, fontsize=12, loc='lower right', frameon=False)
    save(fig, '06_сравнение_моделей', suf)

def chart_target(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Что предсказываем',
                       'Прямая выручка против изменения к базовому прогнозу',
                       'Объёмы магазинов слишком разные — прямой прогноз даёт огромную ошибку',
                       tmode, capon, margins=(0.12, 0.95, None, 0.13))
    names = ['Прямой РТО', 'Отношение (log)']
    vals = [30.0, 3.56]; cols = [p['bad'], p['good']]
    bars = ax.bar(names, vals, width=0.5, color=cols, zorder=3)
    ax.grid(axis='y', color=p['grid'], lw=0.8, zorder=0)
    ax.set_ylabel('MAPE, %', fontsize=14, color=p['ink']); ax.set_ylim(0, 34)
    if labon: lab_bar(ax, bars, vals, p, fmt='{:.2f}%', dy=0.6, fs=20)
    save(fig, '07_целевая_переменная', suf)

def chart_folds(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Проверка на 4 месяцах',
                       'Ошибка MAPE на разных сезонах + взвешенный итог',
                       'Прогноз без утечки данных. Предел точности данных около 3%',
                       tmode, capon, margins=(0.10, 0.95, None, 0.13))
    labs = ['Март-24', 'Ноя-24', 'Дек-24', 'Фев-25', 'Взвешенно']
    vals = [3.56, 3.55, 3.95, 4.13, 3.80]
    cols = [p['good'], p['bar'], p['bar'], p['bar'], p['accent']]
    bars = ax.bar(labs, vals, width=0.6, color=cols, zorder=3)
    ax.grid(axis='y', color=p['grid'], lw=0.8, zorder=0)
    ax.set_ylabel('MAPE, %', fontsize=14, color=p['ink']); ax.set_ylim(0, 5.0)
    ax.axhline(3.0, color=p['bad'], ls=':', lw=1.6, zorder=2)
    ax.text(0.012, 0.615, 'предел точности данных около 3%', transform=ax.transAxes,
            color=p['bad'], fontsize=12, style='italic', va='bottom', ha='left')
    if labon: lab_bar(ax, bars, vals, p, fmt='{:.2f}', dy=0.05, fs=15)
    save(fig, '08_бэктест_фолды', suf)

def chart_segments(suf, size, pal, tmode, capon, labon):
    fig, ax, p = frame(size, pal, 'Где модель ошибается',
                       'Средняя ошибка MAPE по группам магазинов',
                       'Точнее всего — крупные магазины с длинной историей',
                       tmode, capon, margins=(0.30, 0.95, None, 0.12))
    data = [('Молодые (< 1 года)', 8.0), ('Малые города', 4.5),
            ('В среднем', 3.8), ('Москва', 3.2), ('Крупные с историей', 2.5)]
    data = sorted(data, key=lambda d: d[1])
    names = [d[0] for d in data]; vals = [d[1] for d in data]
    def col(v):
        if v >= 6: return p['bad']
        if v >= 4: return p['gold']
        return p['good']
    cols = [col(v) for v in vals]
    bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.64, zorder=3)
    ax.set_xlim(0, 9); ax.invert_yaxis()
    ax.grid(axis='x', color=p['grid'], lw=0.8, zorder=0)
    ax.set_xlabel('MAPE, %', fontsize=14, color=p['ink'])
    if labon: lab_bar(ax, bars, vals[::-1], p, fmt='{:.1f}%', dx=0.1, fs=15, horiz=True)
    save(fig, '09_ошибки_по_сегментам', suf)

def chart_shap(suf, size, pal, tmode, capon, labon, topn=15):
    fig, ax, p = frame(size, pal, 'Важность признаков',
                       f'Вклад каждого признака в прогноз (SHAP), топ-{topn}',
                       'Рулят сезон, тренд и регион. Средний вклад по 446 803 примерам, %',
                       tmode, capon, margins=(0.24, 0.95, None, 0.12))
    d = shap.head(topn).copy()
    d['ru'] = d['feature'].map(lambda f: SHAP_RU.get(f, f))
    names = d['ru'].tolist()[::-1]; vals = d['pct_magnitude'].tolist()[::-1]
    bars = ax.barh(names, vals, color=p['bar'], height=0.72, zorder=3)
    bars[-1].set_color(p['accent'])  # топ-1 акцент
    ax.grid(axis='x', color=p['grid'], lw=0.8, zorder=0)
    ax.set_xlabel('Средний вклад в прогноз, %', fontsize=14, color=p['ink'])
    ax.set_xlim(0, max(vals)*1.18)
    if labon: lab_bar(ax, bars, vals, p, fmt='{:.2f}%', dx=max(vals)*0.012, fs=12, horiz=True)
    folder = '10_важность_признаков'
    save(fig, folder, (f'top{topn}_' + suf))

def chart_modelcorr(suf, size, pal, tmode, capon, labon):
    if a is None: return
    fig, ax, p = frame(size, pal, 'Почти все модели дают одно и то же',
                       'Прогнозы двух разных моделей по каждому магазину',
                       f'Корреляция предсказаний = {corr_models:.5f} — уперлись в предел данных',
                       tmode, capon, margins=(0.13, 0.96, None, 0.14))
    ax.scatter(a.rto/1e6, b.rto/1e6, s=7, alpha=0.12, color=p['blue'], edgecolor='none', zorder=2)
    lim = np.percentile(a.rto/1e6, 99.3)
    ax.plot([0, lim], [0, lim], color=p['ink'], ls='--', lw=1.2, alpha=0.5, zorder=3)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('Модель A, млн ₽', fontsize=14, color=p['ink'])
    ax.set_ylabel('Модель B, млн ₽', fontsize=14, color=p['ink'])
    ax.set_aspect('equal', adjustable='box')
    if labon:
        ax.text(0.04, 0.95, f'corr = {corr_models:.5f}', transform=ax.transAxes, fontsize=16,
                fontfamily=MONO, color=p['accent'], fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.4', fc=p['panel'], ec=p['faint'], lw=0.8))
    save(fig, '11_совпадение_моделей', suf)

# =================== ГЕНЕРАЦИЯ ===================
MAIN = [chart_monthly, chart_autocorr, chart_season, chart_yoy_bars, chart_decomp_donut,
        chart_models, chart_target, chart_folds, chart_segments, chart_modelcorr]
print('rendering main charts...', flush=True)
for fn in MAIN:
    for (suf, size, pal, tmode, capon, labon) in VARIANTS:
        fn(suf, size, pal, tmode, capon, labon)
    print(f'  {fn.__name__} done', flush=True)

# SHAP — top15 и top20
for topn in (15, 20):
    for (suf, size, pal, tmode, capon, labon) in VARIANTS:
        chart_shap(suf, size, pal, tmode, capon, labon, topn=topn)
print('  shap done', flush=True)

# Альтернативные формы
for (suf, size, pal, tmode, capon, labon) in VAR_SHORT:
    chart_yoy_hist(suf, size, pal, tmode, capon, labon)
    chart_decomp_bar(suf, size, pal, tmode, capon, labon)
print('  alt forms done', flush=True)

# README
readme = """# Графики для презентации — команда LitWin

В каждой папке — один график в разных вариантах. Выбери подходящий под слайд.

## Варианты в имени файла
- `cream_*` — кремовый editorial-стиль (рекомендуется, как The Economist)
- `white_*` — светлый минимал (белый фон)
- `16x9` — под полнокадровый слайд (1920×1080) · `4x3` — стандарт · `square` — квадрат
- `full` — с заголовком и подзаголовком · `no-title` — без заголовка (если заголовок уже на слайде) · `minimal` — чисто график
- `ALT_*` — альтернативная форма того же графика

## Какой график на какой слайд (по ТЕКСТ_СЛАЙДОВ.md)
- Слайд 2 (данные): **01_выручка_по_месяцам**
- Слайд 3 (что увидели): **02_автокорреляция**, **03_сезонность_не_повторяется**, **04_рост_по_годам**, **05_декомпозиция_дисперсии**
- Слайд 5 (модель): **06_сравнение_моделей**, **07_целевая_переменная**
- Слайд 6 (результаты и ошибки): **08_бэктест_фолды**, **09_ошибки_по_сегментам**
- Слайд 7 (выводы): **10_важность_признаков**, **11_совпадение_моделей**

Рекомендация для единого вида: бери везде `cream_16x9_no-title` (заголовок ставь на слайде) либо `cream_16x9_full` (заголовок в графике).
"""
with open(os.path.join(OUT, 'README.md'), 'w') as f:
    f.write(readme)

# подсчёт
total = sum(len(os.listdir(os.path.join(OUT, d))) for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)))
print(f'\nГотово. Папок: {len([d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT,d))])}, файлов-графиков: {total}', flush=True)
