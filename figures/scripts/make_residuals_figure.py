"""
make_residuals_figure.py — Residual diagnostics for SR-A.

Two-panel figure (1×2, full-width):
  (a) Histogram of pooled standardised residuals vs. Student-t(ν=3) PDF.
  (b) Binned MAE vs radius.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from profiles import vdm2_SR_A
from datawrangling import produce_SPARC_df

# ---------------------------------------------------------------------------
# Constants (must match mcmc_fit.py)
# ---------------------------------------------------------------------------
_NU        = 3.0
_SIG_FLOOR = 0.5   # km/s

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
BLUE  = "#1f6ea8"
C_BAR = "#cccccc"
E_BAR = "#999999"

import matplotlib as mpl
mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           11,
    "axes.labelsize":      12,
    "axes.titlesize":      12,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.2,
    "legend.frameon":      False,
    "legend.fontsize":     10,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
CSV_PATH  = ROOT / "outputs/MCMC/thesis/SR-A.csv"
GP_PATH   = ROOT / "data/SPARC/galaxy_parameters.csv"
SPARC_DIR = ROOT / "data/SPARC"

fit      = pd.read_csv(CSV_PATH).set_index("galaxy")
gp       = pd.read_csv(GP_PATH).set_index("galaxy")
sparc_df = produce_SPARC_df(str(SPARC_DIR), quality=None)

# ---------------------------------------------------------------------------
# Compute standardised residuals and per-point absolute errors
# ---------------------------------------------------------------------------
all_z       = []
all_abs_err = []
all_r_kpc   = []

for galaxy, row in fit.iterrows():
    gdf = sparc_df[sparc_df["galaxy"] == galaxy]
    if gdf.empty:
        continue

    has_bulge = bool(row["has_bulge"])
    upsd  = float(row["upsilon_disk"])
    upsb  = float(row["upsilon_bulge"]) if has_bulge else 0.0
    a     = float(row["a"])
    b_kpc = float(row["b_kpc"])
    fD    = float(row["fD"])
    i_rad  = np.deg2rad(float(row["i_deg"]))
    i0_rad = np.deg2rad(float(row["Inc_deg_0"]))
    gamma  = float(row["gamma"])

    r_tab     = gdf["Rad_kpc"].values.astype(float)
    vobs_tab  = gdf["Vobs_km/s"].values.astype(float)
    verr_tab  = gdf["errV_km/s"].values.astype(float)
    vgas_tab  = gdf["Vgas_km/s"].values.astype(float)
    vdisk_tab = gdf["Vdisk_km/s"].values.astype(float)
    vbul_tab  = gdf["Vbul_km/s"].values.astype(float)

    sin_ratio = np.sin(i0_rad) / np.sin(i_rad)
    vobs = vobs_tab * sin_ratio
    verr = np.sqrt((verr_tab * sin_ratio) ** 2 + _SIG_FLOOR ** 2)

    r     = r_tab * fD
    vgas2 = np.sign(vgas_tab) * vgas_tab ** 2 * fD
    vd2   = vdisk_tab ** 2 * fD
    vb2   = vbul_tab  ** 2 * fD
    vdm2  = vdm2_SR_A(r, a, b_kpc, gamma)

    vpred = np.sqrt(np.maximum(vgas2 + upsd*vd2 + upsb*vb2 + vdm2, 0.0))

    all_z.append((vobs - vpred) / verr)
    all_abs_err.append(np.abs(vobs - vpred))
    all_r_kpc.append(r)

all_z       = np.concatenate(all_z)
all_abs_err = np.concatenate(all_abs_err)
all_r_kpc   = np.concatenate(all_r_kpc)

print(f"Total data points: {len(all_z)}")
print(f"z  mean={all_z.mean():.3f}  std={all_z.std():.3f}  median={np.median(all_z):.3f}")
print(f"AE median={np.median(all_abs_err):.1f} km/s  max={all_abs_err.max():.1f} km/s")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

# ------------------------------------------------------------------
# Panel (a): residual histogram vs. t(ν=3) PDF
# ------------------------------------------------------------------
ax = axes[0]

clip   = 8.0
z_plot = all_z[np.abs(all_z) < clip]
bins   = np.linspace(-clip, clip, 48)

ax.hist(z_plot, bins=bins, density=True,
        color=C_BAR, edgecolor=E_BAR, linewidth=0.5,
        label="Residuals", zorder=1)

z_grid = np.linspace(-clip, clip, 400)
ax.plot(z_grid, stats.t.pdf(z_grid, df=_NU),
        color=BLUE, lw=1.8, ls=":", label=r"$t(\nu=3)$", zorder=2)

ax.set_xlabel(r"Standardised residual $z$")
ax.set_ylabel(r"Probability density")
ax.set_xlim(-clip, clip)
ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.legend(loc="upper left")
ax.set_title("(a) Standardised residuals", pad=4)

# ------------------------------------------------------------------
# Panel (b): binned MAE vs radius
# ------------------------------------------------------------------
ax = axes[1]

x_clip    = 50.0
bin_edges = np.arange(0, x_clip + 2.5, 2.5)
bin_centres, bin_mae = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (all_r_kpc >= lo) & (all_r_kpc < hi)
    if mask.sum() == 0:
        continue
    bin_centres.append(0.5 * (lo + hi))
    bin_mae.append(all_abs_err[mask].mean())

bin_centres = np.array(bin_centres)
bin_mae     = np.array(bin_mae)

ax.bar(bin_centres, bin_mae, width=2.5, color=BLUE, edgecolor=E_BAR,
       linewidth=0.5, align="center", zorder=1)

ax.set_xlabel(r"Radius $[\mathrm{kpc}]$")
ax.set_ylabel(r"MAE $(\mathrm{km\,s^{-1}})$")
ax.set_xlim(0, x_clip)
ax.set_ylim(bottom=0)
ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.set_title("(b) Mean absolute error vs.~radius", pad=4)

fig.tight_layout(pad=0.4, w_pad=2.5)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "residuals_SR_A.pdf", dpi=300, bbox_inches="tight")
fig.savefig(out / "residuals_SR_A.png", dpi=200, bbox_inches="tight")
print(f"Saved {out}/residuals_SR_A.{{pdf,png}}")
