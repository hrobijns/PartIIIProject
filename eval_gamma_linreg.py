"""
eval_gamma_linreg.py — Linear regression of per-galaxy γ vs galaxy properties.

Targets: γ and log(γ), compared via R² and Shapiro-Wilk normality.
Features: non-degenerate set prioritising log_E (feedback efficacy).
Weights: 1 / (σ_γ² + σ_floor²) — floor prevents single-galaxy domination.
Filter: converged MCMC + measured Vflat (valid log_E only).
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

MCMC_CSV    = "outputs/MCMC/SR_v2p_c16.csv"
PARAMS_CSV  = "data/SPARC/galaxy_parameters.csv"
OUT_FIG     = "outputs/gamma_linreg.pdf"
SIGMA_FLOOR = 0.03   # min σ_γ to avoid extreme weights

# ── Load & filter ─────────────────────────────────────────────────────────────
mcmc   = pd.read_csv(MCMC_CSV)
params = pd.read_csv(PARAMS_CSV)

df = mcmc[["galaxy","gamma","gamma_lo","gamma_hi","converged"]].merge(params, on="galaxy")
df = df[df["converged"] & (df["Vflat_source"] == "measured")].copy()
print(f"N = {len(df)}  (converged + measured Vflat)")

# ── Features ──────────────────────────────────────────────────────────────────
df["log_SBeff"] = np.log10(df["SBeff_Lsun_pc2"].clip(lower=1e-2))
df["log_RHI"]   = np.log10(df["RHI_kpc"].clip(lower=1e-2))
df["log_Rdisk"] = np.log10(df["Rdisk_kpc"].clip(lower=1e-2))
df["log_Mb"]    = np.log10(df["M_b_1e9_Msun"].clip(lower=1e-4))
df["log_L36"]   = np.log10(df["L36_1e9_Lsun"].clip(lower=1e-4))
df["log_Vflat"] = np.log10(df["Vflat_kms"].clip(lower=1.0))
df["fgas"]      = (df["M_gas_1e9_Msun"] / df["M_b_1e9_Msun"].clip(lower=1e-6)).clip(0, 1)

# All features (for heatmap + VIF check)
ALL_FEATURES  = ["log_E", "fgas", "log_SBeff", "log_RHI",
                 "log_Mb", "log_L36", "log_Vflat", "log_Rdisk", "T"]
# Non-degenerate core set for regression
CORE_FEATURES = ["log_E", "fgas", "log_SBeff", "log_RHI"]
# Note: 1/E has stronger correlation than log_E (r=-0.385 vs +0.320); used in gamma.py SR run

# ── Targets ───────────────────────────────────────────────────────────────────
gamma_obs = df["gamma"].values
sigma_raw = ((df["gamma_hi"] - df["gamma_lo"]) / 2).values
sigma_g   = np.maximum(sigma_raw, SIGMA_FLOOR)   # floored

log_g_obs = np.log(gamma_obs)
sigma_lg  = sigma_g / gamma_obs                  # delta method

w_g  = 1.0 / sigma_g**2
w_lg = 1.0 / sigma_lg**2

print(f"\nγ    range: [{gamma_obs.min():.3f}, {gamma_obs.max():.3f}]  "
      f"median={np.median(gamma_obs):.3f}")
print(f"σ_γ  range: [{sigma_raw.min():.3f}, {sigma_raw.max():.3f}]  "
      f"(floor={SIGMA_FLOOR})")
print(f"Weight ratio max/median:  γ={w_g.max()/np.median(w_g):.1f}  "
      f"log γ={w_lg.max()/np.median(w_lg):.1f}")

# ── Normality of targets ───────────────────────────────────────────────────────
_, p_g  = stats.shapiro(gamma_obs)
_, p_lg = stats.shapiro(log_g_obs)
print(f"\nShapiro-Wilk: γ p={p_g:.3f}, log γ p={p_lg:.3f}  "
      f"(p<0.05 → non-normal)")

# ── Weighted Pearson helper ───────────────────────────────────────────────────
def wpearson(x, y, w):
    wn  = w / w.sum()
    mx  = np.dot(wn, x)
    my  = np.dot(wn, y)
    num = np.dot(wn, (x - mx) * (y - my))
    den = np.sqrt(np.dot(wn, (x - mx)**2) * np.dot(wn, (y - my)**2))
    return num / (den + 1e-30)

# ── Weighted Pearson correlations (all features) ──────────────────────────────
print(f"\n{'Feature':<14} {'r(γ)':>8} {'r(log γ)':>10}")
for feat in ALL_FEATURES:
    x  = df[feat].values
    r1 = wpearson(x, gamma_obs, w_g)
    r2 = wpearson(x, log_g_obs, w_lg)
    print(f"{feat:<14} {r1:>8.3f} {r2:>10.3f}")

# ── Feature–feature correlation heatmap ──────────────────────────────────────
Xall = df[ALL_FEATURES].values
corr_mat = np.corrcoef(Xall.T)

# ── VIF on core features (include constant column — required by statsmodels) ──
X_core     = df[CORE_FEATURES].values
X_core_c   = sm.add_constant(X_core)   # constant must be present for correct VIF
print(f"\n{'Feature':<14}  VIF")
for i, feat in enumerate(CORE_FEATURES):
    print(f"  {feat:<14} {variance_inflation_factor(X_core_c, i + 1):.2f}")  # skip constant (i+1)

# ── Standardise core features ─────────────────────────────────────────────────
scaler = StandardScaler()
X_std  = scaler.fit_transform(X_core)
X_sm   = sm.add_constant(X_std)

# ── WLS helper ────────────────────────────────────────────────────────────────
def run_wls(y, w, label):
    res = sm.WLS(y, X_sm, weights=w / w.mean()).fit()
    print(f"\n=== WLS target={label} ===")
    print(f"  R²_w = {res.rsquared:.4f}")
    names = ["const"] + CORE_FEATURES
    for name, c, p in zip(names, res.params, res.pvalues):
        star = "*" if p < 0.05 else (" " if p < 0.1 else "")
        print(f"  {name:<14} {c:>+8.4f}  p={p:.3f}{star}")
    return res

res_g  = run_wls(gamma_obs, w_g,  "γ")
res_lg = run_wls(log_g_obs, w_lg, "log γ")

# ── Ridge (confirm importance ranking) ───────────────────────────────────────
sw_g  = w_g  / w_g.sum()  * len(gamma_obs)
ridge = RidgeCV(alphas=np.logspace(-3, 2, 30), fit_intercept=True)
ridge.fit(X_std, gamma_obs, sample_weight=sw_g)
print(f"\n=== Ridge γ  α={ridge.alpha_:.4f} ===")
for feat, c in zip(CORE_FEATURES, ridge.coef_):
    print(f"  {feat:<14} {c:>+8.4f}")

# ── Figures ───────────────────────────────────────────────────────────────────
cmap   = plt.cm.RdYlBu_r
T_vals = df["T"].values
T_norm = (T_vals - T_vals.min()) / (T_vals.max() - T_vals.min() + 1e-10)

fig = plt.figure(figsize=(15, 11))
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)

# Row 0: γ vs each core feature
for j, feat in enumerate(CORE_FEATURES):
    ax = fig.add_subplot(gs[0, j])
    ax.errorbar(df[feat], gamma_obs, yerr=sigma_g,
                fmt="none", ecolor="lightgray", zorder=1, capsize=0)
    sc = ax.scatter(df[feat], gamma_obs, c=T_vals, cmap=cmap,
                    s=22, zorder=2, vmin=T_vals.min(), vmax=T_vals.max())
    r = wpearson(df[feat].values, gamma_obs, w_g)
    ax.set_xlabel(feat, fontsize=8)
    ax.set_ylabel("γ" if j == 0 else "", fontsize=9)
    ax.set_title(f"r_w = {r:.3f}", fontsize=8)
    ax.tick_params(labelsize=7)

# Row 1: predicted vs observed for both targets
def pred_obs_ax(ax, obs, pred, xerr, label, rsq):
    ax.errorbar(obs, pred, xerr=xerr, fmt="none", ecolor="lightgray", zorder=1, capsize=0)
    ax.scatter(obs, pred, c=T_vals, cmap=cmap, s=22, zorder=2,
               vmin=T_vals.min(), vmax=T_vals.max())
    lo = min(obs.min(), pred.min()) * 0.95
    hi = max(obs.max(), pred.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel(f"{label} observed", fontsize=8)
    ax.set_ylabel(f"{label} predicted", fontsize=8)
    ax.set_title(f"R²_w = {rsq:.3f}", fontsize=8)
    ax.tick_params(labelsize=7)

ax1 = fig.add_subplot(gs[1, :2])
pred_obs_ax(ax1, gamma_obs, res_g.fittedvalues, sigma_g, "γ", res_g.rsquared)

ax2 = fig.add_subplot(gs[1, 2:])
pred_obs_ax(ax2, log_g_obs, res_lg.fittedvalues, sigma_lg, "log γ", res_lg.rsquared)

# Row 2: residuals vs core features
resid = gamma_obs - res_g.fittedvalues
for j, feat in enumerate(CORE_FEATURES):
    ax = fig.add_subplot(gs[2, j])
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.scatter(df[feat], resid, c=T_vals, cmap=cmap, s=22,
               vmin=T_vals.min(), vmax=T_vals.max())
    ax.set_xlabel(feat, fontsize=8)
    ax.set_ylabel("residual γ" if j == 0 else "", fontsize=8)
    ax.tick_params(labelsize=7)

# Shared colorbar (morphological type T)
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
sm_cb   = plt.cm.ScalarMappable(cmap=cmap,
          norm=plt.Normalize(vmin=T_vals.min(), vmax=T_vals.max()))
sm_cb.set_array([])
fig.colorbar(sm_cb, cax=cbar_ax, label="T (morphological type)")

fig.suptitle("γ prediction: SR_v2p_c16  (WLS, core features)", fontsize=10, y=0.98)
plt.savefig(OUT_FIG, bbox_inches="tight", dpi=150)
print(f"\nFigure saved → {OUT_FIG}")

# ── Feature–feature correlation heatmap (separate figure) ────────────────────
fig2, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr_mat, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(ALL_FEATURES)))
ax.set_yticks(range(len(ALL_FEATURES)))
ax.set_xticklabels(ALL_FEATURES, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(ALL_FEATURES, fontsize=8)
for i in range(len(ALL_FEATURES)):
    for j in range(len(ALL_FEATURES)):
        ax.text(j, i, f"{corr_mat[i,j]:.2f}", ha="center", va="center",
                fontsize=6, color="k" if abs(corr_mat[i,j]) < 0.7 else "w")
fig2.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Feature–feature correlations", fontsize=9)
heatmap_path = OUT_FIG.replace(".pdf", "_heatmap.pdf")
fig2.savefig(heatmap_path, bbox_inches="tight", dpi=150)
print(f"Heatmap saved → {heatmap_path}")
