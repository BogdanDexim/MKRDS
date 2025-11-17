import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error


OUT_DIR = "MKR_variant6_output"
os.makedirs(OUT_DIR, exist_ok=True)


co2 = sm.datasets.co2.load_pandas().data['co2']
sun_df = sm.datasets.sunspots.load_pandas().data
sunspots = pd.Series(sun_df['SUNACTIVITY'].values, index=pd.Index(sun_df['YEAR'].astype(int), name='year'))
nile_df = sm.datasets.nile.load_pandas().data
nile = pd.Series(nile_df['volume'].values, index=pd.Index(nile_df['year'].astype(int), name='year'))


co2 = co2.resample('W').mean()
co2.index.name = 'date'
sunspots.index = pd.to_datetime(sunspots.index.astype(str) + "-01-01")
sunspots.index.name = 'date'
nile.index = pd.to_datetime(nile.index.astype(str) + "-01-01")
nile.index.name = 'date'


co2_orig = co2.copy()
sunspots_orig = sunspots.copy()
nile_orig = nile.copy()

rng = np.random.RandomState(42)


def add_random_nan(series, frac=0.10, block_frac=0.02):
    s = series.copy()
    n = len(s)
    idx_single = rng.choice(n, size=max(1,int(n*frac)), replace=False)
    s.iloc[idx_single] = np.nan
    num_blocks = max(1, int(n*block_frac*2))
    for _ in range(num_blocks):
        start = rng.randint(0, n-1)
        block_size = int(n * block_frac)
        if block_size <= 3:
            block_size = 4
        block_len = rng.randint(3, block_size)
        end = min(n, start + block_len)
        s.iloc[start:end] = np.nan
    return s

co2_with_nans = add_random_nan(co2, frac=0.02, block_frac=0.005)
sunspots_with_nans = add_random_nan(sunspots, frac=0.10, block_frac=0.02)
nile_with_nans = add_random_nan(nile, frac=0.12, block_frac=0.03)

def impute_methods(series):
    results = {}
    results['ffill_bfill'] = series.ffill().bfill()
    results['linear_time'] = series.interpolate(method='time').bfill().ffill()
    arr = series.values.reshape(-1,1)
    imputer = KNNImputer(n_neighbors=5)
    try:
        knn_vals = imputer.fit_transform(arr)
        results['knn'] = pd.Series(knn_vals.ravel(), index=series.index)
    except Exception as e:
        results['knn'] = results['linear_time']
    return results

co2_imputed = impute_methods(co2_with_nans)
sun_imputed = impute_methods(sunspots_with_nans)
nile_imputed = impute_methods(nile_with_nans)


def compute_rmse_on_mask(orig, masked, imputed_dict):
    mask = masked.isna()
    scores = {}
    for name, s in imputed_dict.items():
        valid = mask & orig.notna()
        if valid.sum() == 0:
            scores[name] = np.nan
        else:
            scores[name] = float(np.sqrt(mean_squared_error(orig[valid], s[valid])))
    return scores

co2_scores = compute_rmse_on_mask(co2_orig, co2_with_nans, co2_imputed)
sun_scores = compute_rmse_on_mask(sunspots_orig, sunspots_with_nans, sun_imputed)
nile_scores = compute_rmse_on_mask(nile_orig, nile_with_nans, nile_imputed)

methods = list(co2_scores.keys())
scores_df = pd.DataFrame(index=methods, columns=['CO2','Sunspots','Nile'], dtype=float)
for m in methods:
    scores_df.loc[m,'CO2'] = co2_scores.get(m, np.nan)
    scores_df.loc[m,'Sunspots'] = sun_scores.get(m, np.nan)
    scores_df.loc[m,'Nile'] = nile_scores.get(m, np.nan)
scores_df.to_csv(os.path.join(OUT_DIR, "imputation_rmse.csv"))


plt.figure(figsize=(12,4))
plt.plot(co2_orig.index, co2_orig.values)
plt.title("CO2 (оригінал)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"co2_original.png")); plt.close()

plt.figure(figsize=(12,4))
plt.plot(co2_with_nans.index, co2_with_nans.values)
plt.title("CO2 з пропусками")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"co2_with_nans.png")); plt.close()

plt.figure(figsize=(12,4))
plt.plot(sunspots_orig.index, sunspots_orig.values)
plt.title("Sunspots (оригінал)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"sunspots_original.png")); plt.close()

plt.figure(figsize=(12,4))
plt.plot(sunspots_with_nans.index, sunspots_with_nans.values)
plt.title("Sunspots з пропусками")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"sunspots_with_nans.png")); plt.close()

plt.figure(figsize=(12,4))
plt.plot(nile_orig.index, nile_orig.values)
plt.title("Nile (оригінал)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"nile_original.png")); plt.close()

plt.figure(figsize=(12,4))
plt.plot(nile_with_nans.index, nile_with_nans.values)
plt.title("Nile з пропусками")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"nile_with_nans.png")); plt.close()


def plot_imputations(orig, imputed_dict, series_name):
    for name, ser in imputed_dict.items():
        plt.figure(figsize=(12,5))
        plt.plot(orig.index, orig.values, label='original')

        plt.plot(ser.index, ser.values, label=f'imputed: {name}', color='red')
        plt.legend()
        plt.title(f"{series_name}: {name} imputation")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{series_name.lower()}_imputation_{name}.png"))
        plt.close()

plot_imputations(co2_orig, co2_imputed, "CO2")
plot_imputations(sunspots_orig , sun_imputed, "Sunspots")
plot_imputations(nile_orig, nile_imputed, "Nile")


def to_monthly(series):
    return series.resample('ME').mean()

co2_m = to_monthly(co2_imputed['linear_time'])
sun_m = to_monthly(sun_imputed['linear_time'])
nile_m = to_monthly(nile_imputed['linear_time'])

common_index = co2_m.index.intersection(sun_m.index).intersection(nile_m.index)
co2_m = co2_m.reindex(common_index).interpolate(method='time')
sun_m = sun_m.reindex(common_index).interpolate(method='time')
nile_m = nile_m.reindex(common_index).interpolate(method='time')

values = np.vstack([co2_m.values, sun_m.values, nile_m.values])
T = values.shape[1]
time_idx = np.arange(T)

fig = plt.figure(figsize=(14,6))
ax = fig.add_subplot(111, projection='3d')
for i in range(values.shape[0]):
    ax.plot(time_idx, np.full_like(time_idx, i), values[i], label=f'series_{i}')
ax.set_xlabel('time_index'); ax.set_ylabel('series_id (0=CO2,1=Sun,2=Nile)'); ax.set_zlabel('value')
ax.set_title('3D visualization of 3 time series')
ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"3d_three_series.png")); plt.close()

print("\nRMSE scores:")
print(pd.read_csv(os.path.join(OUT_DIR,"imputation_rmse.csv"), index_col=0))
