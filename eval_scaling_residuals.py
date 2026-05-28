"""
eval_scaling_residuals.py — Correlation analysis of BTFR & RAR residuals vs galaxy properties.

BTFR residual: Δlog(M_bar) = log(M_bar) − (slope·log(V_flat) + intercept)
               Fit via WLS to the SR-A data itself.

RAR residual: per-galaxy mean of Δlog(g_obs) = log(g_obs) − log(g_ref(g_bar))
              where g_ref is the McGaugh+2016 fitting function.

For each residual, compute weighted Pearson r vs each galaxy/fit parameter.
Then: WLS regression on a core non-degenerate feature set.
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datawrangling import produce_SPARC_df

# ---------------------------------------------------------------------------
# Constants (must match plot_btfr_rar_sra.py)
# ---------------------------------------------------------------------------
KPC_TO_M = 3.0857e19
G_CONV   = 1e6 / KPC_TO_M          # (km/s)²/kpc → m/s²
G_DAGGER = 1.2e-10                  # McGaugh+16 acceleration scale [m/s²]
SIG_FLOOR = 0.05                    # min σ_residual to avoid extreme weights (dex)

def rar_ref(g_bar):
    return g_bar / (1.0 - np.exp(-np.sqrt(g_bar / G_DAGGER)))

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
mcmc     = pd.read_csv("outputs/MCMC/thesis/SR-A.csv")
gp       = pd.read_csv("data/SPARC/galaxy_parameters.csv")
sparc_df = produce_SPARC_df("data/SPARC")

mcmc = mcmc[mcmc["converged"]].copy()
df   = mcmc.merge(gp, on="galaxy", how="inner")
print(f"Galaxies: {len(df)}")

# ---------------------------------------------------------------------------
# Compute per-galaxy BTFR and RAR quantities
# ---------------------------------------------------------------------------
rows = []

for _, row in df.iterrows():
    galaxy = row["galaxy"]
    gdf    = sparc_df[sparc_df["galaxy"] == galaxy]
    if gdf.empty:
        continue

    upsd   = float(row["upsilon_disk"])
    upsb   = float(row["upsilon_bulge"]) if row["has_bulge"] else 0.0
    fD     = float(row["fD"])
    i_mcmc = float(row["i_deg"])
    i0     = float(row["Inc_deg_0"])
    sin_r  = np.sin(np.deg2rad(i0)) / np.sin(np.deg2rad(i_mcmc))

    r_kpc  = gdf["Rad_kpc"].values
    sbdisk = gdf["SBdisk_L/pc^2"].values
    sbbul  = gdf["SBbul_L/pc^2"].values
    vobs_t = gdf["Vobs_km/s"].values
    vgas_t = gdf["Vgas_km/s"].values
    vdisk_t= gdf["Vdisk_km/s"].values
    vbul_t = gdf["Vbul_km/s"].values

    # ── BTFR quantities ──────────────────────────────────────────────────────
    L_disk  = (2*np.pi/1000) * np.trapz(sbdisk * r_kpc, r_kpc) * fD**2
    L_bulge = (2*np.pi/1000) * np.trapz(sbbul  * r_kpc, r_kpc) * fD**2
    M_star  = upsd * L_disk + upsb * L_bulge
    M_gas   = float(row["M_gas_1e9_Msun"]) * fD**2
    M_bar   = M_gas + M_star

    vflat_cat = float(row["Vflat_kms"])
    if vflat_cat <= 0:
        vflat_cat = float(gdf["Vobs_km/s"].values[-1]) / np.sin(np.deg2rad(i0))
    V_flat = vflat_cat * np.sin(np.deg2rad(i0)) / np.sin(np.deg2rad(i_mcmc))

    # ── RAR quantities ────────────────────────────────────────────────────────
    r_phys  = r_kpc * fD
    vobs    = vobs_t * sin_r
    vgas2   = np.sign(vgas_t) * vgas_t**2 * fD
    vd2     = vdisk_t**2 * fD
    vb2     = vbul_t**2  * fD
    vbar2   = vgas2 + upsd * vd2 + upsb * vb2

    g_obs   = vobs**2    / r_phys * G_CONV
    g_bar   = vbar2      / r_phys * G_CONV
    mask    = (g_bar > 0) & (g_obs > 0) & (r_phys > 0)

    if mask.sum() < 2 or M_bar <= 0 or V_flat <= 0:
        continue

    rar_resid_pts = np.log10(g_obs[mask]) - np.log10(rar_ref(g_bar[mask]))
    rar_resid_gal = float(np.mean(rar_resid_pts))   # per-galaxy mean
    rar_resid_std = float(np.std(rar_resid_pts))

    rows.append({
        "galaxy":        galaxy,
        "log_Mbar":      np.log10(M_bar * 1e9),    # log M_sun
        "log_Vflat":     np.log10(V_flat),           # log km/s
        "rar_resid":     rar_resid_gal,              # dex
        "rar_resid_std": rar_resid_std,
        "n_rar_pts":     int(mask.sum()),
        # fit params
        "upsilon_disk":  upsd,
        "upsilon_bulge": upsb,
        "gamma":         float(row["gamma"]),
        "b_kpc":         float(row["b_kpc"]),
        "chi2_reduced":  float(row["chi2_reduced"]),
    })

data = pd.DataFrame(rows).merge(gp, on="galaxy", how="left")
print(f"  Valid rows: {len(data)}")

# ---------------------------------------------------------------------------
# BTFR: fit WLS line log(M_bar) = slope*log(V_flat) + intercept
# using uniform weights (expand to error-weighted if needed)
# ---------------------------------------------------------------------------
lM = data["log_Mbar"].values
lV = data["log_Vflat"].values

X_btfr = sm.add_constant(lV)
res_btfr = sm.OLS(lM, X_btfr).fit()
slope_btfr = res_btfr.params[1]
print(f"\nBTFR fit: slope={slope_btfr:.3f}  intercept={res_btfr.params[0]:.3f}"
      f"  R²={res_btfr.rsquared:.3f}")

data["btfr_resid"] = lM - res_btfr.fittedvalues   # dex

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
data["log_L36"]     = np.log10(data["L36_1e9_Lsun"].clip(lower=1e-4))
data["log_Mb"]      = np.log10(data["M_b_1e9_Msun"].clip(lower=1e-4))
data["log_Mstar"]   = np.log10(data["M_star_1e9_Msun"].clip(lower=1e-4))
data["log_Mgas"]    = np.log10(data["M_gas_1e9_Msun"].clip(lower=1e-4))
data["log_SBeff"]   = np.log10(data["SBeff_Lsun_pc2"].clip(lower=1e-2))
data["log_SBdisk"]  = np.log10(data["SBdisk_Lsun_pc2"].clip(lower=1e-2))
data["log_Rdisk"]   = np.log10(data["Rdisk_kpc"].clip(lower=1e-2))
data["log_Reff"]    = np.log10(data["Reff_kpc"].clip(lower=1e-2))
data["log_RHI"]     = np.log10(data["RHI_kpc"].clip(lower=1e-2))
data["fgas"]        = (data["M_gas_1e9_Msun"] /
                       data["M_b_1e9_Msun"].clip(lower=1e-6)).clip(0, 1)
data["log_upsd"]    = np.log(data["upsilon_disk"].clip(lower=1e-3))
data["log_gamma"]   = np.log(data["gamma"].clip(lower=1e-3))
data["log_b_kpc"]   = np.log10(data["b_kpc"].clip(lower=1e-3))
data["log_Vflat_gp"]= np.log10(data["Vflat_kms"].clip(lower=1.0))

# log_E only for galaxies with measured Vflat
data["log_E_valid"] = np.where(
    data["Vflat_source"] == "measured",
    data["log_E"],
    np.nan
)

ALL_FEATURES = [
    "T", "fgas", "log_L36", "log_Mstar", "log_Mgas",
    "log_SBeff", "log_SBdisk", "log_Rdisk", "log_Reff", "log_RHI",
    "log_Vflat_gp", "log_upsd", "log_gamma", "log_b_kpc",
]
# Add log_E where available
ALL_FEATURES_E = ALL_FEATURES + ["log_E_valid"]

CORE_FEATURES = ["log_E_valid", "fgas", "log_SBeff", "log_Rdisk"]

# ---------------------------------------------------------------------------
# Weighted Pearson helper (NaN-safe)
# ---------------------------------------------------------------------------
def wpearson(x, y, w=None):
    mask = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        mask &= np.isfinite(w) & (w > 0)
    if mask.sum() < 5:
        return np.nan
    x, y = x[mask], y[mask]
    w    = w[mask] if w is not None else np.ones(len(x))
    wn   = w / w.sum()
    mx, my = np.dot(wn, x), np.dot(wn, y)
    cov  = np.dot(wn, (x - mx) * (y - my))
    sx   = np.sqrt(np.dot(wn, (x - mx)**2))
    sy   = np.sqrt(np.dot(wn, (y - my)**2))
    return cov / (sx * sy + 1e-30)

# ---------------------------------------------------------------------------
# Summary: Pearson r for both residuals
# ---------------------------------------------------------------------------
print(f"\n{'Feature':<16} {'r(BTFR Δ)':>12} {'r(RAR Δ)':>12}")
print("-" * 42)
r_btfr = {}
r_rar  = {}
for feat in ALL_FEATURES_E:
    x   = data[feat].values.astype(float)
    rb  = wpearson(x, data["btfr_resid"].values)
    rr  = wpearson(x, data["rar_resid"].values)
    r_btfr[feat] = rb
    r_rar[feat]  = rr
    print(f"{feat:<16} {rb:>+12.3f} {rr:>+12.3f}")

# ---------------------------------------------------------------------------
# WLS regression on core features (BTFR)
# ---------------------------------------------------------------------------
def run_wls_core(y_col, label):
    d = data[["btfr_resid","rar_resid"] + CORE_FEATURES].dropna()
    y = d[y_col].values
    X = d[CORE_FEATURES].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    Xsm = sm.add_constant(Xs)
    w = np.ones(len(y))  # uniform weights
    res = sm.WLS(y, Xsm, weights=w).fit()
    print(f"\n=== WLS  target={label}  R²={res.rsquared:.3f} ===")
    for name, c, p in zip(["const"] + CORE_FEATURES, res.params, res.pvalues):
        star = "**" if p < 0.01 else ("*" if p < 0.05 else ("." if p < 0.1 else ""))
        print(f"  {name:<16} {c:>+8.4f}  p={p:.3f} {star}")
    return res

res_b = run_wls_core("btfr_resid", "BTFR Δ")
res_r = run_wls_core("rar_resid",  "RAR Δ")

# ---------------------------------------------------------------------------
# Figure: 2-panel bar chart of |r| for all features
#         + scatter panels for top-3 correlates of each residual
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           9,
    "axes.labelsize":      9,
    "axes.titlesize":      9,
    "xtick.labelsize":     7.5,
    "ytick.labelsize":     7.5,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.0,
    "legend.frameon":      False,
    "legend.fontsize":     8,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

BLUE   = "#1f6ea8"
ORANGE = "#D55E00"
CMAP   = plt.cm.RdYlBu_r
T_vals = data["T"].values
T_norm_kw = dict(c=T_vals, cmap=CMAP, vmin=T_vals.min(), vmax=T_vals.max(),
                 s=16, zorder=2, linewidths=0)

FEAT_LABELS = {
    "T":           r"$T$ (morph. type)",
    "fgas":        r"$f_\mathrm{gas}$",
    "log_L36":     r"$\log L_{3.6}$",
    "log_Mstar":   r"$\log M_\star$",
    "log_Mgas":    r"$\log M_\mathrm{gas}$",
    "log_SBeff":   r"$\log \Sigma_\mathrm{eff}$",
    "log_SBdisk":  r"$\log \Sigma_\mathrm{disk}$",
    "log_Rdisk":   r"$\log R_\mathrm{disk}$",
    "log_Reff":    r"$\log R_\mathrm{eff}$",
    "log_RHI":     r"$\log R_\mathrm{HI}$",
    "log_Vflat_gp":r"$\log V_\mathrm{flat}$",
    "log_upsd":    r"$\log \Upsilon_\mathrm{disk}$",
    "log_gamma":   r"$\log \gamma$",
    "log_b_kpc":   r"$\log b$",
    "log_E_valid": r"$\log \mathcal{E}$",
}

feats       = ALL_FEATURES_E
labels      = [FEAT_LABELS.get(f, f) for f in feats]
r_b_arr     = np.array([r_btfr[f] for f in feats])
r_r_arr     = np.array([r_rar[f]  for f in feats])

# Sort by |r_rar| descending
order = np.argsort(-np.abs(r_r_arr))
feats_s     = [feats[i]  for i in order]
labels_s    = [labels[i] for i in order]
r_b_s       = r_b_arr[order]
r_r_s       = r_r_arr[order]
n_feat      = len(feats_s)
y_pos       = np.arange(n_feat)

# Top-3 correlates for scatter panels (by |r_rar|)
top3_rar  = feats_s[:3]
top3_btfr = sorted(feats, key=lambda f: -abs(r_btfr[f]))[:3]

fig = plt.figure(figsize=(13, 9))
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.40,
                        left=0.06, right=0.96, top=0.94, bottom=0.06)

# ── Panel (a): horizontal bar chart — BTFR r ─────────────────────────────────
ax_b = fig.add_subplot(gs[:, 0])
ax_b.barh(y_pos - 0.18, r_b_s, height=0.33, color=BLUE,   label=r"BTFR $\Delta\log M_\mathrm{bar}$")
ax_b.barh(y_pos + 0.18, r_r_s, height=0.33, color=ORANGE, label=r"RAR $\Delta\log g_\mathrm{obs}$")
ax_b.axvline(0, color="k", lw=0.6)
ax_b.set_yticks(y_pos)
ax_b.set_yticklabels(labels_s, fontsize=7.5)
ax_b.set_xlabel(r"Weighted Pearson $r$")
ax_b.set_xlim(-1, 1)
ax_b.set_title(r"Correlations with residuals")
ax_b.legend(loc="lower right", fontsize=7)
ax_b.text(0.04, 0.99, "(a)", transform=ax_b.transAxes,
          ha="left", va="top", fontsize=8)

# ── Panels (b-d): BTFR residual vs top-3 features ────────────────────────────
for j, feat in enumerate(top3_btfr):
    ax = fig.add_subplot(gs[j, 1])
    x  = data[feat].values.astype(float)
    y  = data["btfr_resid"].values
    ok = np.isfinite(x) & np.isfinite(y)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.scatter(x[ok], y[ok], **{k: (T_vals[ok] if k == "c" else v)
                                 for k, v in T_norm_kw.items()})
    r_val = wpearson(x, y)
    ax.set_xlabel(FEAT_LABELS.get(feat, feat), fontsize=8)
    ax.set_ylabel(r"$\Delta\log M_\mathrm{bar}$ [dex]" if j == 0 else "", fontsize=8)
    ax.set_title(f"$r={r_val:+.3f}$", fontsize=8)
    panel_label = ["(b)", "(c)", "(d)"][j]
    ax.text(0.96, 0.95, panel_label, transform=ax.transAxes,
            ha="right", va="top", fontsize=8)

# ── Panels (e-g): RAR residual vs top-3 features ─────────────────────────────
for j, feat in enumerate(top3_rar):
    ax = fig.add_subplot(gs[j, 2])
    x  = data[feat].values.astype(float)
    y  = data["rar_resid"].values
    ok = np.isfinite(x) & np.isfinite(y)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.scatter(x[ok], y[ok], **{k: (T_vals[ok] if k == "c" else v)
                                 for k, v in T_norm_kw.items()})
    r_val = wpearson(x, y)
    ax.set_xlabel(FEAT_LABELS.get(feat, feat), fontsize=8)
    ax.set_ylabel(r"$\Delta\log g_\mathrm{obs}$ [dex]" if j == 0 else "", fontsize=8)
    ax.set_title(f"$r={r_val:+.3f}$", fontsize=8)
    panel_label = ["(e)", "(f)", "(g)"][j]
    ax.text(0.96, 0.95, panel_label, transform=ax.transAxes,
            ha="right", va="top", fontsize=8)

# ── Panel (h): BTFR residual vs RAR residual ─────────────────────────────────
ax_cross = fig.add_subplot(gs[0, 3])
ok = np.isfinite(data["btfr_resid"]) & np.isfinite(data["rar_resid"])
ax_cross.axhline(0, color="k", lw=0.6, ls="--")
ax_cross.axvline(0, color="k", lw=0.6, ls="--")
ax_cross.scatter(data["rar_resid"].values[ok], data["btfr_resid"].values[ok],
                 **{k: (T_vals[ok] if k == "c" else v)
                    for k, v in T_norm_kw.items()})
r_cross = wpearson(data["rar_resid"].values, data["btfr_resid"].values)
ax_cross.set_xlabel(r"RAR $\Delta\log g_\mathrm{obs}$ [dex]", fontsize=8)
ax_cross.set_ylabel(r"BTFR $\Delta\log M_\mathrm{bar}$ [dex]", fontsize=8)
ax_cross.set_title(f"$r={r_cross:+.3f}$", fontsize=8)
ax_cross.text(0.96, 0.95, "(h)", transform=ax_cross.transAxes,
              ha="right", va="top", fontsize=8)

# ── Panel (i): predicted vs observed BTFR residual from WLS ──────────────────
ax_pred_b = fig.add_subplot(gs[1, 3])
d_wls = data[["btfr_resid"] + CORE_FEATURES].dropna()
y_obs = d_wls["btfr_resid"].values
y_pred = res_b.fittedvalues
ok = np.isfinite(y_obs) & np.isfinite(y_pred)
T_sub = data.set_index("galaxy").loc[d_wls["galaxy"] if "galaxy" in d_wls.columns
                                     else data.index]["T"].values if "galaxy" in d_wls else np.zeros(len(y_obs))
ax_pred_b.axline((0, 0), slope=1, color="k", lw=0.8, ls="--")
ax_pred_b.scatter(y_obs[ok], y_pred[ok], s=16, alpha=0.7, color=BLUE, linewidths=0)
ax_pred_b.set_xlabel(r"BTFR $\Delta$ observed", fontsize=8)
ax_pred_b.set_ylabel(r"BTFR $\Delta$ predicted (WLS)", fontsize=8)
ax_pred_b.set_title(f"$R^2={res_b.rsquared:.3f}$", fontsize=8)
ax_pred_b.text(0.96, 0.95, "(i)", transform=ax_pred_b.transAxes,
               ha="right", va="top", fontsize=8)

# ── Panel (j): predicted vs observed RAR residual from WLS ───────────────────
ax_pred_r = fig.add_subplot(gs[2, 3])
d_wls_r = data[["rar_resid"] + CORE_FEATURES].dropna()
y_obs_r  = d_wls_r["rar_resid"].values
y_pred_r = res_r.fittedvalues
ok_r = np.isfinite(y_obs_r) & np.isfinite(y_pred_r)
ax_pred_r.axline((0, 0), slope=1, color="k", lw=0.8, ls="--")
ax_pred_r.scatter(y_obs_r[ok_r], y_pred_r[ok_r], s=16, alpha=0.7, color=ORANGE, linewidths=0)
ax_pred_r.set_xlabel(r"RAR $\Delta$ observed", fontsize=8)
ax_pred_r.set_ylabel(r"RAR $\Delta$ predicted (WLS)", fontsize=8)
ax_pred_r.set_title(f"$R^2={res_r.rsquared:.3f}$", fontsize=8)
ax_pred_r.text(0.96, 0.95, "(j)", transform=ax_pred_r.transAxes,
               ha="right", va="top", fontsize=8)

# Colorbar (T)
cbar_ax = fig.add_axes([0.97, 0.15, 0.012, 0.7])
sm_cb   = plt.cm.ScalarMappable(cmap=CMAP,
          norm=plt.Normalize(vmin=T_vals.min(), vmax=T_vals.max()))
sm_cb.set_array([])
fig.colorbar(sm_cb, cax=cbar_ax, label=r"$T$ (morphological type)")

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/scaling_residuals_sra.pdf", bbox_inches="tight")
fig.savefig("figures/scaling_residuals_sra.png", dpi=200, bbox_inches="tight")
print("\nSaved figures/scaling_residuals_sra.{pdf,png}")
