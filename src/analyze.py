"""Spatial patterns of diabetes across US counties (CDC PLACES 2023 release): Moran's I, local clusters (LISA),
and a regression whose residuals are tested for spatial structure. All spatial statistics from scratch in numpy."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)
d = pd.read_csv("data/places_county.csv", dtype={"fips": str})
d = d[(d.fips.str.len() >= 5) & (d.measure != "SLEEP")]                    # drop the US row and the 2022-only measure
w = d.pivot_table(index=["fips", "county", "state", "lon", "lat"], columns="measure", values="value").reset_index().dropna()
w = w[~w.state.isin(["AK", "HI", "PR", "VI", "GU", "AS", "MP"])].reset_index(drop=True)   # contiguous states only, so neighbours make sense
print(len(w), "counties,", w.state.nunique(), "states incl. DC")

# k nearest neighbours by great-circle distance, row-standardised weights
lat, lon = np.radians(w.lat.values), np.radians(w.lon.values)
def hav(i):
    a = np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
K = 8; n = len(w); nb = np.zeros((n, K), int)
for i in range(n):
    dist = hav(i); dist[i] = np.inf; nb[i] = np.argsort(dist)[:K]
def lagged(z): return z[nb].mean(1)

def moran(z):
    z = z - z.mean(); return (z * lagged(z)).sum() / (z * z).sum()
def moran_perm(z, B=999):
    obs = moran(z); sims = np.array([moran(rng.permutation(z)) for _ in range(B)])
    return obs, (1 + (sims >= obs).sum()) / (B + 1)

rows = []
for m in ["DIABETES", "OBESITY", "LPA", "CSMOKING", "ACCESS2", "BPHIGH", "DEPRESSION", "CHECKUP", "BINGE", "CHD", "COPD"]:
    I, p = moran_perm(w[m].values); rows.append({"measure": m, "morans_I": round(I, 3), "p_value_999_perms": round(p, 3)})
mi = pd.DataFrame(rows).sort_values("morans_I", ascending=False); mi.to_csv("data/morans_I.csv", index=False); print(mi.to_string())

# local Moran (LISA) for diabetes: High-High / Low-Low clusters, p from conditional permutations
z = w.DIABETES.values; zc = (z - z.mean()) / z.std(); lag = lagged(zc); Ii = zc * lag
cnt = np.zeros(n)
for i in range(n):                                              # conditional permutation: keep zc[i], shuffle neighbours
    cand = np.delete(zc, i); sims = zc[i] * cand[rng.integers(0, n - 1, (199, K))].mean(1)
    cnt[i] = (1 + (np.abs(sims) >= abs(Ii[i])).sum()) / 200
cl = np.where(cnt < 0.01, np.where(zc > 0, np.where(lag > 0, "High-High", "High-Low"), np.where(lag < 0, "Low-Low", "Low-High")), "Not significant")
w["cluster"] = cl; w["local_I"] = Ii.round(2)
print(w.cluster.value_counts())
hh = w[w.cluster == "High-High"].groupby("state").size().sort_values(ascending=False)
ll = w[w.cluster == "Low-Low"].groupby("state").size().sort_values(ascending=False)
pd.DataFrame({"high_high_counties": hh, "low_low_counties": ll}).fillna(0).astype(int).sort_values("high_high_counties", ascending=False).to_csv("data/clusters_by_state.csv")
print("HH by state\n", hh.head(8).to_dict(), "\nLL by state\n", ll.head(8).to_dict())
w[["fips", "county", "state", "DIABETES", "cluster"]].to_csv("data/diabetes_clusters.csv", index=False)

# regression: diabetes ~ obesity + inactivity + smoking + uninsured + checkup, standardised; residual autocorrelation
pred = ["OBESITY", "LPA", "CSMOKING", "ACCESS2", "CHECKUP"]
X = np.c_[np.ones(n), ((w[pred] - w[pred].mean()) / w[pred].std()).values]; y = w.DIABETES.values
beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta; r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (res ** 2).sum() / (n - X.shape[1]))
coef = pd.DataFrame({"term": ["intercept"] + pred, "coef_per_sd": beta.round(2), "se": se.round(3)}); coef.to_csv("data/ols_coefficients.csv", index=False); print(coef, "R2", round(r2, 3))
Ir, pr = moran_perm(res); print("Moran's I of residuals:", round(Ir, 3), "p", round(pr, 3))
# spatial lag term added (lag of residual-free predictors) : include neighbour average of diabetes as a regressor (spatial lag model, simple OLS version)
X2 = np.c_[X, lagged(y)]; b2 = np.linalg.lstsq(X2, y, rcond=None)[0]; res2 = y - X2 @ b2
r2b = 1 - (res2 ** 2).sum() / ((y - y.mean()) ** 2).sum(); I2, p2 = moran_perm(res2)
print("with neighbour-average diabetes added: R2", round(r2b, 3), "residual Moran's I", round(I2, 3))
pd.DataFrame([{"model": "OLS on 5 risk factors", "r2": round(r2, 3), "residual_morans_I": round(Ir, 3), "p": round(pr, 3)},
              {"model": "plus neighbour-average diabetes (OLS approximation of spatial lag, biased)", "r2": round(r2b, 3), "residual_morans_I": round(I2, 3), "p": round(p2, 3)}]).to_csv("data/regression_summary.csv", index=False)

# figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
sc = axs[0].scatter(w.lon, w.lat, c=w.DIABETES, s=6, cmap="YlOrRd"); plt.colorbar(sc, ax=axs[0], label="Diagnosed diabetes, age-adjusted (%)"); axs[0].set_title("Diabetes prevalence by county, 2023")
colors = {"High-High": "#b2182b", "Low-Low": "#2166ac", "High-Low": "#ef8a62", "Low-High": "#67a9cf"}
axs[1].scatter(w.lon, w.lat, s=3, c="#dddddd")
for c, col in colors.items():
    s = w[w.cluster == c]; axs[1].scatter(s.lon, s.lat, s=7, c=col, label=f"{c} ({len(s)})")
axs[1].legend(frameon=False, markerscale=2); axs[1].set_title("Local Moran clusters (p < 0.01)")
for a in axs: a.set_aspect(1.25); a.axis("off")
fig.tight_layout(); fig.savefig("figures/diabetes_map.png", dpi=110)
fig, ax = plt.subplots(figsize=(6, 4.2)); m = mi.sort_values("morans_I"); ax.barh(m.measure, m.morans_I, color="#4472c4"); ax.set_xlabel("Moran's I (8 nearest neighbours)")
ax.set_title("How clustered is each measure across counties?"); fig.tight_layout(); fig.savefig("figures/morans_I.png", dpi=150)
