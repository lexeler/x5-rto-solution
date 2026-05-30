"""Adversarial validation: train a classifier to distinguish training samples from 'March-2025-like' samples,
use the classifier scores as sample weights for the main LGB. If there's distribution shift between training
months and target, this re-weighting focuses the model on the most relevant rows."""
import pandas as pd, numpy as np, calendar, time
import lightgbm as lgb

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
def build(ti, S, PDD):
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
    tgt = M[:, ti] if ti < T else None
    ratio = (tgt/base_pred) if tgt is not None else None
    return f, base_pred, tgt, ratio
CATS = ['tgt_month'] + CATS_ST

# === Step 1: Build the "test" set features (for March 2025) ===
print('Building March-2025 (target) features for adversarial validation...', flush=True)
S26 = seasonal(26); PDD26 = PD / S26[mon][None, :]
test_features, _, _, _ = build(26, S26, PDD26)
for c in CATS: test_features[c] = test_features[c].astype('category')
print(f'  test features shape: {test_features.shape}', flush=True)

# === Step 2: Build training set features (all transitions ti=2..25) ===
print('Building all training features...', flush=True)
Xs, ys, src_ti = [], [], []
S25 = seasonal(26); PDD25 = PD / S25[mon][None, :]  # use same seasonal for all training rows
for ti in range(2, 26):
    f, bp, tg, r = build(ti, S25, PDD25)
    ok = np.isfinite(r) & (r > 0.5) & (r < 2.0) & np.isfinite(bp)
    Xs.append(f[ok]); ys.append(np.log(r[ok]))
    src_ti.append(np.full(ok.sum(), ti))
X = pd.concat(Xs, ignore_index=True)
y = np.concatenate(ys)
ti_origin = np.concatenate(src_ti)
for c in CATS: X[c] = X[c].astype('category')
print(f'  train features: {X.shape}', flush=True)

# === Step 3: Adversarial classifier — distinguish train (label=0) from test (label=1) ===
print('Training adversarial classifier...', flush=True)
# Combine train + test, label
adv_X = pd.concat([X, test_features], ignore_index=True)
adv_y = np.concatenate([np.zeros(len(X)), np.ones(len(test_features))])
for c in CATS: adv_X[c] = adv_X[c].astype('category')

ADV_LGB = dict(objective='binary', metric='auc', num_leaves=31, learning_rate=0.05,
               feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
               min_child_samples=200, n_estimators=300, verbose=-1, n_jobs=-1, random_state=2026)
adv_m = lgb.LGBMClassifier(**ADV_LGB)
# CV the AUC to see how distinguishable train and test are
from sklearn.model_selection import cross_val_score
adv_auc = cross_val_score(adv_m, adv_X, adv_y, cv=3, scoring='roc_auc', n_jobs=1).mean()
print(f'  Adversarial AUC: {adv_auc:.4f}  (0.5 = identical distributions, 1.0 = perfectly separable)', flush=True)
print(f'  Time: {time.time()-t0:.0f}s')

# Fit on all data and get train scores (probability that train row "looks like" test)
adv_m.fit(adv_X, adv_y, categorical_feature=CATS)
train_scores = adv_m.predict_proba(X)[:, 1]
print(f'  train score (P(looks like test)): min={train_scores.min():.3f} median={np.median(train_scores):.3f} '
      f'max={train_scores.max():.3f} mean={train_scores.mean():.3f}', flush=True)

# Examine: which months in training are most/least like March 2025?
print(f'\nMonth-of-year breakdown of train_scores:')
for ti in range(2, 26):
    mask = ti_origin == ti
    if mask.sum() > 0:
        cal_mon = ((ti + base_mi) % 12) + 1
        cal_year = (ti + base_mi) // 12
        print(f'  ti={ti:2d}  ({cal_year}-{cal_mon:02d})  mean P(test)={train_scores[mask].mean():.3f}')

# === Step 4: Train main LGB with sample weights derived from adv scores ===
# Higher weight for rows that look like test (March 2025)
# Use w_i = p_i / (1 - p_i) — standard importance weighting
MAIN_LGB = dict(objective='regression_l1', num_leaves=63, learning_rate=0.015,
                feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
                min_child_samples=120, n_estimators=1600, reg_lambda=3.0,
                verbose=-1, n_jobs=-1, random_state=2026)

# Try multiple weight schemes
for ALPHA, name in [(0.0, 'uniform'), (1.0, 'standard_IW'), (0.5, 'sqrt_IW')]:
    # Compute weights
    if ALPHA == 0:
        weights = np.ones(len(X))
    else:
        # Importance weights — clipped to avoid extremes
        p = train_scores.clip(0.01, 0.99)
        raw_w = (p / (1 - p)) ** ALPHA
        weights = raw_w / raw_w.mean()  # normalize
        weights = weights.clip(0.1, 10.0)  # safety clip

    print(f'\n=== Main LGB with weights={name} (ALPHA={ALPHA}) ===', flush=True)
    # Train on Mar-2024 causal fold for validation
    # For causal: only use training rows with ti <= 13
    mask_causal = ti_origin <= 13
    X_c = X[mask_causal]
    y_c = y[mask_causal]
    w_c = weights[mask_causal]

    # Build val features for Mar-2024
    S14 = seasonal(14); PDD14 = PD / S14[mon][None, :]
    f14, bv14, tv14, _ = build(14, S14, PDD14)
    Xv14 = f14.copy()
    for c in CATS: Xv14[c] = Xv14[c].astype('category')

    m = lgb.LGBMRegressor(**MAIN_LGB)
    m.fit(X_c, y_c, sample_weight=w_c, categorical_feature=CATS)
    pred = bv14 * np.exp(m.predict(Xv14))
    mp = mape(pred, tv14)
    print(f'  Mar-2024 MAPE: {mp:.4f}%  score={score(mp):.2f}  [{time.time()-t0:.0f}s]', flush=True)

# === Step 5: Generate March-2025 with the best weight scheme (try standard IW with alpha=0.5) ===
print('\n=== Final March-2025 with weighted training ===', flush=True)
for ALPHA, name in [(0.0, 'uniform'), (0.5, 'sqrt_IW'), (1.0, 'standard_IW')]:
    if ALPHA == 0:
        weights = np.ones(len(X))
    else:
        p = train_scores.clip(0.01, 0.99)
        raw_w = (p / (1 - p)) ** ALPHA
        weights = raw_w / raw_w.mean()
        weights = weights.clip(0.1, 10.0)
    m = lgb.LGBMRegressor(**MAIN_LGB)
    m.fit(X, y, sample_weight=weights, categorical_feature=CATS)
    f26, bv26, _, _ = build(26, S26, PDD26)
    Xv26 = f26.copy()
    for c in CATS: Xv26[c] = Xv26[c].astype('category')
    pred26 = bv26 * np.exp(m.predict(Xv26))
    sub = pd.DataFrame({'new_id': stores, 'rto': pred26 * 0.985}).sort_values('new_id')
    fn = f'/home/lexeler/Downloads/test_advval_{name}.csv'
    sub.to_csv(fn, index=False)
    print(f'  {name}: wrote {fn}  mean(pred/Feb25)={pred26.mean()/M[:,25].mean():.4f}')

print(f'\ntotal {time.time()-t0:.0f}s')
