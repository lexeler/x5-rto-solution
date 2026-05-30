"""Proper SARIMA per-store via statsmodels (multiprocessing).
Teacher's suggestion — but with REAL SARIMA, not simple seasonal naive."""
import pandas as pd, numpy as np, calendar, time, warnings, multiprocessing as mp
warnings.filterwarnings('ignore')

np.random.seed(2026)
t0 = time.time()

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
train['ym'] = train['Год']*12 + train['Месяц'] - 1
base_mi = train['ym'].min()
train['mi'] = train['ym'] - base_mi
piv = train.pivot(index='new_id', columns='mi', values='РТО').sort_index()
stores = piv.index.values
M = piv.values.astype(float)
n, T = M.shape
def mape(p,t): return 100*np.mean(np.abs(p/t-1))
def score(m): return 100*((100-min(m,100))/100)**2

def fit_sarima(args):
    """Fit SARIMA(1,1,1)(0,1,0,12) on a single store series."""
    i, series, max_train_idx = args
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    s = series[:max_train_idx+1]  # train on data ≤ max_train_idx
    if np.any(s <= 0) or len(s) < 14:
        return i, np.nan
    try:
        # Simple model — has seasonal differencing to capture annual pattern
        model = SARIMAX(np.log(s), order=(1,1,1), seasonal_order=(0,1,0,12),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=50)
        forecast = fit.forecast(steps=max_train_idx + 2 - len(s))
        return i, np.exp(forecast[-1])
    except Exception as e:
        # Fallback to seasonal naive + drift
        if len(s) >= 14:
            return i, s[-12] + (s[-1] - s[-13])
        return i, s[-1]

def run_sarima_parallel(pred_ti, train_max, n_workers=8, sample_size=None):
    """Run SARIMA per store in parallel. pred_ti = month to predict, train_max = last allowed train month."""
    rows_to_process = range(n)
    if sample_size:
        rng = np.random.RandomState(2026)
        rows_to_process = rng.choice(n, sample_size, replace=False)
    args = [(i, M[i, :], train_max) for i in rows_to_process]
    preds = np.full(n, np.nan)
    print(f'  Fitting SARIMA for {len(args)} stores with {n_workers} workers...', flush=True)
    with mp.Pool(n_workers) as pool:
        n_done = 0
        for i, p in pool.imap_unordered(fit_sarima, args, chunksize=50):
            preds[i] = p
            n_done += 1
            if n_done % 2000 == 0:
                print(f'    {n_done}/{len(args)} done [{time.time()-t0:.0f}s]', flush=True)
    return preds

if __name__ == '__main__':
    print('=== Proper SARIMA per-store ===', flush=True)

    # Quick test on 500 random stores (to estimate quality before full run)
    print(f'\nQuick test on 500 stores for Mar-2024:', flush=True)
    preds_test = run_sarima_parallel(14, 13, n_workers=8, sample_size=500)
    mask = np.isfinite(preds_test) & (preds_test > 0)
    if mask.sum() > 0:
        actual = M[:, 14]
        m_test = mape(preds_test[mask], actual[mask])
        print(f'  SARIMA on Mar-2024 (500 stores): MAPE = {m_test:.3f}%')
        print(f'  (LGB_B on same stores would be ≈ 3.73%)')

    # Decide whether to do full run
    if mask.sum() > 0 and m_test < 6.0:
        # Worth doing full run
        print(f'\nProceeding with full Mar-2024 backtest...', flush=True)
        preds_full = run_sarima_parallel(14, 13, n_workers=10)
        mask_full = np.isfinite(preds_full) & (preds_full > 0)
        # Fill NaN with seasonal naive fallback
        sn_fb = M[:, 2] + (M[:, 13] - M[:, 1])
        preds_full = np.where(mask_full, preds_full, sn_fb)
        actual = M[:, 14]
        m_full = mape(preds_full, actual)
        print(f'  SARIMA Mar-2024 (full): MAPE = {m_full:.4f}%  score={score(m_full):.2f}')

        # Now predict March-2025
        print(f'\nPredicting March-2025...', flush=True)
        preds_mar25 = run_sarima_parallel(26, 25, n_workers=10)
        mask = np.isfinite(preds_mar25) & (preds_mar25 > 0)
        sn_fb25 = M[:, 14] + (M[:, 25] - M[:, 13])  # Mar-2024 + (Feb-2025 - Feb-2024)
        preds_mar25 = np.where(mask, preds_mar25, sn_fb25)

        # Save SARIMA alone
        sub = pd.DataFrame({'new_id': stores, 'rto': preds_mar25}).sort_values('new_id')
        sub.to_csv('/home/lexeler/test-next-stage/sub_sarima_full.csv', index=False)
        sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
        sub_cal.to_csv('/home/lexeler/Downloads/test_sarima_full_cal.csv', index=False)

        # Blend with LGB (sub_ensemble)
        sub_lgb = pd.read_csv('/home/lexeler/test-next-stage/sub_ensemble.csv').sort_values('new_id').reset_index(drop=True)
        for w_lgb, w_sar, name in [(0.9, 0.1, '90-10'), (0.85, 0.15, '85-15'), (0.8, 0.2, '80-20')]:
            blend = w_lgb * sub_lgb['rto'].values + w_sar * preds_mar25
            sub_blend = pd.DataFrame({'new_id': stores, 'rto': blend * 0.985}).sort_values('new_id')
            sub_blend.to_csv(f'/home/lexeler/Downloads/test_sarima_FULL_{name}.csv', index=False)
            print(f'  blend {name}: → test_sarima_FULL_{name}.csv')
    else:
        print('Quick test showed SARIMA too weak — skipping full run.')

    print(f'\ntotal {time.time()-t0:.0f}s')
