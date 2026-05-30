"""Создаём ключевые графики для презентации."""
import pandas as pd, numpy as np, calendar, matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False

import os
os.makedirs('/home/lexeler/test-next-stage/solution_2/защита/plots', exist_ok=True)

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

# Глобальный сезонный индекс
def seasonal_full():
    S = np.ones(12)
    for m in range(12):
        rr = []
        for y in sorted(set(yr)):
            yc = [j for j in range(T) if yr[j]==y]
            if len(yc) < 12: continue
            mc = [j for j in yc if mon[j]==m]
            if not mc: continue
            rr.append(PD[:, mc[0]] / PD[:, yc].mean(axis=1))
        if rr:
            S[m] = np.median(np.concatenate(rr))
    return S / np.exp(np.mean(np.log(S)))
S = seasonal_full()
PDD = PD / S[mon][None, :]

# === Plot 1: Autocorrelation of monthly log-changes of desezon RTO ===
# Δy_t = log(PDD[t]) - log(PDD[t-1])
logPDD = np.log(np.clip(PDD, 1, None))
diff = np.diff(logPDD, axis=1)  # (n, T-1)
# corr per store between diff[t] and diff[t-1]
diff_t = diff[:, 1:]
diff_t_1 = diff[:, :-1]
# autocorrelation for each store, then average
# Use Pearson correlation per store
autos = []
for i in range(n):
    x, y = diff_t[i], diff_t_1[i]
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        continue
    autos.append(np.corrcoef(x, y)[0,1])
autos = np.array(autos)
mean_autocorr = autos.mean()

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(autos, bins=60, color='#4A7C9E', edgecolor='white', alpha=0.85)
ax.axvline(0, color='gray', linestyle='--', linewidth=1)
ax.axvline(mean_autocorr, color='#D62828', linewidth=2.5, label=f'Среднее = {mean_autocorr:+.3f}')
ax.set_title('Автокорреляция месячных лог-изменений\nдесезонной выручки (по всем 18 657 магазинам)', fontsize=12, pad=12)
ax.set_xlabel('Коэффициент автокорреляции AR(1)', fontsize=11)
ax.set_ylabel('Число магазинов', fontsize=11)
ax.legend(fontsize=11, loc='upper right')
ax.text(0.02, 0.95, '≈ 0 ⇒ случайное блуждание\n80% месячного движения = неустранимый шум',
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#FFF7E6', edgecolor='#D4A744'))
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/01_autocorrelation.png', dpi=130, bbox_inches='tight')
plt.close()
print(f'Plot 1 saved. Mean autocorr = {mean_autocorr:.4f}')

# === Plot 2: Per-store Feb-to-Mar ratio: 2023 vs 2024 ===
# mi=0 = Jan 2023, mi=1 = Feb 2023, mi=2 = Mar 2023, ..., mi=25 = Feb 2025
feb_2023_idx = 1
mar_2023_idx = 2
feb_2024_idx = 13
mar_2024_idx = 14

r_2023 = M[:, mar_2023_idx] / M[:, feb_2023_idx]
r_2024 = M[:, mar_2024_idx] / M[:, feb_2024_idx]

# Drop outliers for cleaner plot
mask = (r_2023 > 0.5) & (r_2023 < 2.0) & (r_2024 > 0.5) & (r_2024 < 2.0)
corr_val = np.corrcoef(r_2023[mask], r_2024[mask])[0,1]

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(r_2023[mask], r_2024[mask], alpha=0.18, s=10, color='#4A7C9E', edgecolor='none')
ax.plot([0.7, 1.4], [0.7, 1.4], 'k--', alpha=0.5, label='y = x (perfect persistence)')
ax.set_xlabel('Коэффициент Февраль→Март 2023 (по магазину)', fontsize=11)
ax.set_ylabel('Коэффициент Февраль→Март 2024 (по магазину)', fontsize=11)
ax.set_title(f'Сезонность магазина — НЕ повторяется\ncorr(2023, 2024) = {corr_val:+.3f}', fontsize=12, pad=12)
ax.set_xlim(0.7, 1.4); ax.set_ylim(0.7, 1.4)
ax.legend(fontsize=10, loc='upper right')
ax.text(0.05, 0.95,
        '≈ 0 ⇒ store-specific сезонность\nэто чистый шум',
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#FFF7E6', edgecolor='#D4A744'))
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/02_seasonality_scatter.png', dpi=130, bbox_inches='tight')
plt.close()
print(f'Plot 2 saved. corr_23_24 = {corr_val:.4f}')

# === Plot 3: MAPE by fold + comparison ===
folds = ['Mar-2024', 'Nov-2024', 'Dec-2024', 'Feb-2025', 'Взвешенно']
heavy_mape = [3.66, 3.55, 3.95, 4.13, 3.80]
religious_mape = [3.56, None, None, None, None]  # only Mar-2024 measured
baseline_mape = [3.66, 3.60, 4.85, 4.50, 4.35]

x = np.arange(len(folds))
w = 0.28

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w, baseline_mape, w, label='Декомпозиция (BASE)', color='#B0BEC5')
ax.bar(x, heavy_mape, w, label='Heavy ensemble', color='#4A7C9E')
# Religious only Mar-2024
religious_vals = [3.56, np.nan, np.nan, np.nan, np.nan]
ax.bar(x[0] + w, religious_vals[0], w, label='Heavy + религиозный календарь', color='#2E7D32')

# Add value labels
for i, v in enumerate(baseline_mape):
    ax.text(i - w, v + 0.05, f'{v:.2f}', ha='center', fontsize=9, color='#555')
for i, v in enumerate(heavy_mape):
    ax.text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=9, color='#1F4E79', fontweight='bold')
ax.text(0 + w, religious_mape[0] + 0.05, f'{religious_mape[0]:.2f}', ha='center', fontsize=9, color='#1B5E20', fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(folds)
ax.set_ylabel('MAPE, %', fontsize=11)
ax.set_title('Причинный бэктест по 4 фолдам + взвешенный результат\n(прогноз без утечки данных)', fontsize=12, pad=12)
ax.legend(fontsize=10, loc='upper left')
ax.set_ylim(0, 5.5)
ax.axhline(3.0, color='red', linestyle=':', linewidth=1.5)
ax.text(4.4, 3.05, 'Шумовой пол данных ≈ 3%', fontsize=9, color='red', style='italic')
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/03_backtest_folds.png', dpi=130, bbox_inches='tight')
plt.close()
print('Plot 3 saved')

# === Plot 4: YoY rate by year (slowdown) ===
yoy_2024 = (M[:, feb_2024_idx] - M[:, feb_2023_idx]) / M[:, feb_2023_idx]
feb_2025_idx = 25
yoy_2025 = (M[:, feb_2025_idx] - M[:, feb_2024_idx]) / M[:, feb_2024_idx]
mask2 = np.isfinite(yoy_2024) & np.isfinite(yoy_2025) & (np.abs(yoy_2024) < 1) & (np.abs(yoy_2025) < 1)
mean_24 = yoy_2024[mask2].mean()
mean_25 = yoy_2025[mask2].mean()

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(yoy_2024[mask2], bins=80, alpha=0.55, color='#D62828', label=f'2023→2024 (mean={mean_24:+.1%})')
ax.hist(yoy_2025[mask2], bins=80, alpha=0.55, color='#003049', label=f'2024→2025 (mean={mean_25:+.1%})')
ax.axvline(mean_24, color='#D62828', linewidth=2, linestyle='--')
ax.axvline(mean_25, color='#003049', linewidth=2, linestyle='--')
ax.axvline(0, color='gray', linewidth=1, linestyle=':')
ax.set_xlabel('Годовой рост РТО (per-store)', fontsize=11)
ax.set_ylabel('Число магазинов', fontsize=11)
ax.set_title(f'Замедление YoY: с {mean_24:+.1%} до {mean_25:+.1%}\n(основание для калибровки α = 0.985)', fontsize=12, pad=12)
ax.legend(fontsize=10)
ax.set_xlim(-0.6, 0.8)
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/04_yoy_slowdown.png', dpi=130, bbox_inches='tight')
plt.close()
print(f'Plot 4 saved. YoY 2023-24: {mean_24:+.1%}, 2024-25: {mean_25:+.1%}')

# === Plot 5: Lent days per March year ===
lent_data = {2023: 31, 2024: 14, 2025: 29}
masl_data = {2023: 0, 2024: 7, 2025: 2}
years = list(lent_data.keys())
fig, ax = plt.subplots(figsize=(7, 5))
x = np.arange(len(years))
w = 0.35
ax.bar(x - w/2, [lent_data[y] for y in years], w, color='#2E7D32', label='Великий пост (дней в марте)')
ax.bar(x + w/2, [masl_data[y] for y in years], w, color='#FBC02D', label='Масленица (дней в марте)')
ax.set_xticks(x); ax.set_xticklabels([f'Март {y}' for y in years])
ax.set_ylabel('Дней в месяце', fontsize=11)
ax.set_title('Религиозный календарь: что отличает март 2025\nот тренировочных лет', fontsize=12, pad=12)
ax.legend(fontsize=10)
for i, y in enumerate(years):
    ax.text(i - w/2, lent_data[y] + 0.7, str(lent_data[y]), ha='center', fontsize=10, fontweight='bold')
    ax.text(i + w/2, masl_data[y] + 0.7, str(masl_data[y]), ha='center', fontsize=10, fontweight='bold')
ax.set_ylim(0, 36)
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/05_lent_calendar.png', dpi=130, bbox_inches='tight')
plt.close()
print('Plot 5 saved')

# === Plot 6: Architecture diagram (text-based via matplotlib) ===
fig, ax = plt.subplots(figsize=(11, 6))
ax.axis('off')
def box(x, y, w, h, text, color='#E3F2FD', fontcolor='black', fontsize=11, weight='normal'):
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", linewidth=1.5,
                       facecolor=color, edgecolor='#1F4E79')
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            color=fontcolor, weight=weight, wrap=True)
def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 8)

# Input
box(0.5, 6, 3, 1.2, 'train_2.csv\n18 657 × 26 мес', '#FFF8E1', fontsize=10, weight='bold')
# Decomposition
box(4.5, 6.4, 3, 0.9, 'База:\nPD(Feb-25) × S[Mar] / S[Feb] × 31', '#E3F2FD', fontsize=10)
# Features
box(4.5, 5.0, 3, 1.0, 'Фичи: лаги, тренды,\nстатика, поведенч.,\n+ календарь + пост', '#F3E5F5', fontsize=9)
# LGB and XGB
box(8.5, 6.5, 2.2, 0.9, 'LGB × 10 seeds', '#C8E6C9', fontsize=10, weight='bold')
box(8.5, 5.3, 2.2, 0.9, 'XGB × 2 seeds', '#C8E6C9', fontsize=10, weight='bold')
# Blend
box(11.5, 5.9, 2.0, 1.1, 'Блендинг\n0.65 / 0.35', '#FFCCBC', fontsize=10)
# Calibration
box(11.5, 3.5, 2.0, 1.1, 'α = 0.985\n(YoY corr)', '#FFE0B2', fontsize=10)
# Output
box(7.5, 1.5, 4.0, 1.2, 'test.csv\nпрогноз РТО март-2025', '#C5E1A5', fontsize=11, weight='bold')

arrow(2.0, 6.6, 4.5, 6.85)
arrow(2.0, 6.4, 4.5, 5.5)
arrow(7.5, 6.8, 8.5, 6.9)
arrow(7.5, 5.8, 8.5, 5.7)
arrow(7.5, 5.4, 8.5, 5.7)
arrow(10.7, 6.9, 11.5, 6.5)
arrow(10.7, 5.7, 11.5, 6.0)
arrow(12.5, 5.85, 12.5, 4.6)
arrow(12.5, 3.5, 9.5, 2.7)

ax.text(7, 0.4, 'прогноз = база × (0.65·exp(LGB10) + 0.35·exp(XGB2)) × 0.985',
        ha='center', fontsize=11, weight='bold', color='#1F4E79',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#1F4E79', lw=1.5))
ax.set_title('Архитектура решения', fontsize=14, weight='bold', pad=10)
plt.tight_layout()
plt.savefig('/home/lexeler/test-next-stage/solution_2/защита/plots/06_architecture.png', dpi=130, bbox_inches='tight')
plt.close()
print('Plot 6 saved')

print('\nAll plots saved to solution_2/защита/plots/')
