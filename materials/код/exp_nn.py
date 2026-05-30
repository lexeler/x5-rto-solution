"""Neural network experiment: sklearn MLPRegressor on same features.
Diverse architecture from trees, may add stacking value even if alone weaker."""
import pandas as pd, numpy as np, calendar, time
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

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
mon = np.array([(c+base_mi) % 12 for c in piv.columns])
yr  = np.array([(c+base_mi) // 12 for c in piv.columns])

STAT_NUM = ['Рабочие часы в день','Численность населения','Количество домохозяйств',
            'Трафик пеший, в час','Трафик авто, в час',
            'Маркетплейсы, доставки, постаматы (100 м)','Медицинские уч. и аптеки (300 м)',
            'Школы (300 м)','Остановки (300 м)','Продуктовые магазины (500 м)',
            'Пятерочки (500 м)','Количество касс','Флаг алкогольной лицензии']
STAT_CAT = ['Дата открытия, категориальный','Торговая площадь, категориальный','Регион']
st = train.sort_values('mi').groupby('new_id').last()
stat_num = pd.DataFrame({c: st[c].values for c in STAT_NUM}, index=st.index).reindex(piv.index)
stat_cat = pd.DataFrame({c: st[c].values for c in STAT_CAT}, index=st.index).reindex(piv.index)
# One-hot encode categoricals
stat_oh = pd.get_dummies(stat_cat, columns=STAT_CAT)
BEH = {'promo':'Среднее количество промо товаров в чеке','items':'Среднее количество товаров в чеке',
       'cancels':'Среднее количество отмен'}
BP = {k: train.pivot(index='new_id',columns='mi',values=v).sort_index().values for k,v in BEH.items()}

def days_of(mi):
    y,m = (mi+base_mi)//12, (mi+base_mi)%12+1
    return calendar.monthrange(y, m)[1]
DAYS = np.array([days_of(j) for j in range(T+3)])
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

def build_features(ti, S, PDD):
    """Build numeric feature matrix for NN. Returns X, base_pred, target_log_ratio."""
    mt = (ti + base_mi) % 12
    L = lambda k: PDD[:, ti-k] if ti-k >= 0 else np.full(n, np.nan)
    last_pd = PD[:, ti-1]
    base_pred = (last_pd / S[(ti-1+base_mi)%12]) * S[mt] * DAYS[ti]

    feats = {}
    for k in [1, 2, 3, 4, 5, 6, 12, 13]:
        feats[f'lag{k}'] = np.log(L(k) + 1e-9)
    feats['tr_1_2'] = L(1) / (L(2) + 1e-9)
    feats['tr_1_13'] = L(1) / (L(13) + 1e-9)
    rec3 = np.nanmean(np.c_[L(1),L(2),L(3)], axis=1)
    rec12= np.nanmean(np.c_[[L(k) for k in range(1,13)]], axis=0)
    feats['last_over_rec3'] = L(1)/(rec3 + 1e-9)
    feats['rec3_over_rec12'] = rec3/(rec12 + 1e-9)
    feats['s_mt'] = np.full(n, S[mt])
    feats['s_ratio'] = np.full(n, S[mt]/S[(ti-1+base_mi)%12])
    feats['sin_mt'] = np.full(n, np.sin(2*np.pi*mt/12))
    feats['cos_mt'] = np.full(n, np.cos(2*np.pi*mt/12))
    feats['days_ratio'] = np.full(n, DAYS[ti]/DAYS[ti-1])
    # Behavioral
    for k in BEH:
        b = BP[k]
        feats[f'{k}_l1'] = b[:, ti-1] if ti-1 >= 0 else np.full(n, np.nan)
        feats[f'{k}_chg'] = (b[:, ti-1] - b[:, ti-2]) if ti-2 >= 0 else np.full(n, np.nan)

    X = pd.DataFrame(feats)
    # Add static numerical
    for c in STAT_NUM:
        X[c] = stat_num[c].values
    # Add static one-hot
    for c in stat_oh.columns:
        X[c] = stat_oh[c].values.astype(float)
    # Fill NaN with median (NN doesn't handle NaN)
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0)

    tgt = M[:, ti] if ti < T else None
    ratio_log = np.log(tgt / base_pred) if tgt is not None else None
    return X.values.astype(np.float32), base_pred, tgt, ratio_log

# === Causal backtest on Mar-2024 ===
print('Building causal training set for Mar-2024 fold...', flush=True)
S14 = seasonal(14); PDD14 = PD / S14[mon][None, :]
Xs, ys = [], []
for ti in range(2, 14):
    X_ti, _, _, y_ti = build_features(ti, S14, PDD14)
    mask = np.isfinite(y_ti) & (np.abs(y_ti) < 1.0)
    Xs.append(X_ti[mask]); ys.append(y_ti[mask])
X_train = np.vstack(Xs); y_train = np.concatenate(ys)
print(f'  Training set: {X_train.shape}', flush=True)

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)

# Build val features
Xv, bv, tv, _ = build_features(14, S14, PDD14)
Xv_s = scaler.transform(Xv)

print(f'Training MLP ({time.time()-t0:.0f}s)...', flush=True)
mlp = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    alpha=0.001,
    batch_size=512,
    learning_rate_init=0.001,
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=2026,
    verbose=False,
)
mlp.fit(X_train_s, y_train)
pred_log_ratio = mlp.predict(Xv_s)
pred_mar24 = bv * np.exp(pred_log_ratio)
mp = mape(pred_mar24, tv)
print(f'\nMLP on Mar-2024: MAPE = {mp:.4f}%  score={score(mp):.2f}  [{time.time()-t0:.0f}s]', flush=True)
print(f'  (LGB_B baseline: 3.73% / 92.68)')

# Train on all data for March-2025 prediction
print('\nTraining on all data for March-2025...', flush=True)
S26 = seasonal(26); PDD26 = PD / S26[mon][None, :]
Xs, ys = [], []
for ti in range(2, 26):
    X_ti, _, _, y_ti = build_features(ti, S26, PDD26)
    mask = np.isfinite(y_ti) & (np.abs(y_ti) < 1.0)
    Xs.append(X_ti[mask]); ys.append(y_ti[mask])
X_train = np.vstack(Xs); y_train = np.concatenate(ys)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)

# Multiple MLP seeds, averaged
preds_log = []
for seed in [2026, 7, 42]:
    mlp = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu', solver='adam', alpha=0.001,
        batch_size=512, learning_rate_init=0.001,
        max_iter=100, early_stopping=True, validation_fraction=0.1,
        random_state=seed,
    )
    mlp.fit(X_train_s, y_train)
    Xv26, bv26, _, _ = build_features(26, S26, PDD26)
    Xv26_s = scaler.transform(Xv26)
    preds_log.append(mlp.predict(Xv26_s))
    print(f'  seed {seed}: done [{time.time()-t0:.0f}s]', flush=True)

mean_log = np.mean(preds_log, axis=0)
pred_mar25 = bv26 * np.exp(mean_log)
sub = pd.DataFrame({'new_id': stores, 'rto': pred_mar25}).sort_values('new_id')
sub.to_csv('/home/lexeler/test-next-stage/sub_nn.csv', index=False)
sub_cal = sub.copy(); sub_cal['rto'] = sub_cal['rto'] * 0.985
sub_cal.to_csv('/home/lexeler/Downloads/test_nn_cal.csv', index=False)
print(f'\nwrote sub_nn.csv, test_nn_cal.csv  mean(pred/Feb25)={pred_mar25.mean()/M[:,25].mean():.4f}')
print(f'total {time.time()-t0:.0f}s')
