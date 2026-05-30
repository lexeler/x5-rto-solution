import pandas as pd
import numpy as np

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return 100.0 * np.mean(np.abs((y_pred - y_true) / y_true))

def score(m):
    return 100.0 * ((100.0 - min(m, 100.0)) / 100.0) ** 2

# wide pivot of RTO: index=store, columns="YYYY-MM"
train['ym'] = train['Год'].astype(str) + '-' + train['Месяц'].astype(str).str.zfill(2)
piv = train.pivot(index='new_id', columns='ym', values='РТО').sort_index()
cols = sorted(piv.columns)
print('months available:', cols)
print('stores:', len(piv))
print()

def col(y, m):
    return f'{y}-{m:02d}'

# ---- NAIVE METHODS, backtested on a target month ----
def naive_methods(target_y, target_m):
    """Return dict of method_name -> predicted series, given target month.
    Only uses months strictly before target."""
    res = {}
    prev_m = 12 if target_m == 1 else target_m - 1
    prev_y = target_y - 1 if target_m == 1 else target_y
    # last month
    res['carry_prev_month'] = piv[col(prev_y, prev_m)]
    # same month last year
    if col(target_y - 1, target_m) in piv.columns:
        res['seasonal_naive_LY'] = piv[col(target_y - 1, target_m)]
    # YoY: prev_month * (LY_target / LY_prev)
    if col(target_y - 1, target_m) in piv.columns and col(target_y - 1, prev_m) in piv.columns:
        yoy_seasonal = piv[col(target_y - 1, target_m)] / piv[col(target_y - 1, prev_m)]
        res['prev_month_x_seasonalfactor'] = piv[col(prev_y, prev_m)] * yoy_seasonal
        # LY_target * (prev_month / LY_prev)  -> seasonal naive scaled by YoY trend
        yoy_trend = piv[col(prev_y, prev_m)] / piv[col(target_y - 1, prev_m)]
        res['seasonalLY_x_yoytrend'] = piv[col(target_y - 1, target_m)] * yoy_trend
    # mean last 3 months
    m3 = []
    yy, mm = target_y, target_m
    for _ in range(3):
        mm -= 1
        if mm == 0:
            mm = 12; yy -= 1
        if col(yy, mm) in piv.columns:
            m3.append(piv[col(yy, mm)])
    if len(m3) == 3:
        res['mean_last3'] = sum(m3) / 3
    # mean last 3 months scaled by avg YoY ratio of last 2 known months
    if col(target_y - 1, target_m) in piv.columns and 'mean_last3' in res:
        pass
    return res

for ty, tm in [(2024, 3), (2025, 1), (2025, 2), (2024, 12)]:
    actual = piv[col(ty, tm)]
    methods = naive_methods(ty, tm)
    print(f'=== BACKTEST target {ty}-{tm:02d} ===')
    rows = []
    for name, pred in methods.items():
        ok = actual.notna() & pred.notna() & (actual > 0)
        m = mape(actual[ok], pred[ok])
        rows.append((name, m, score(m)))
    for name, m, s in sorted(rows, key=lambda x: x[1]):
        print(f'  {name:32s} MAPE={m:6.3f}%  score={s:6.2f}')
    print()
