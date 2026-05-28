"""One-off: NGC4559 rotation curve from SR_velocity_a MCMC run."""

import os, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from profiles import vdm2_SR_A

MCMC_DIR  = Path("outputs/MCMC")
SPARC_DIR = Path("data/SPARC")
GALAXY    = "NGC5055"
CSV_PATH  = MCMC_DIR / "thesis" / "SR-A.csv"

_C_GAS  = "#009E73"
_C_DISK = "#E69F00"
_C_BUL  = "#CC79A7"
_C_DM   = "#0072B2"
_C_TOT  = "#D55E00"

mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           10,
    "axes.labelsize":      11,
    "axes.titlesize":      11,
    "xtick.labelsize":      9,
    "ytick.labelsize":      9,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.0,
    "legend.frameon":      False,
    "legend.fontsize":     9,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})


def main():
    csv = pd.read_csv(CSV_PATH).set_index("galaxy")
    row = csv.loc[GALAXY]

    cols = ["Rad_kpc", "Vobs_km/s", "errV_km/s", "Vgas_km/s",
            "Vdisk_km/s", "Vbul_km/s", "SBdisk_L/pc^2", "SBbul_L/pc^2"]
    gdf = (pd.read_csv(SPARC_DIR / f"{GALAXY}_rotmod.dat",
                       comment="#", sep=r"\s+", names=cols)
           .sort_values("Rad_kpc").reset_index(drop=True))

    has_bulge = bool(row["has_bulge"])
    fD        = float(row["fD"])
    i0_rad    = np.deg2rad(float(row["Inc_deg_0"]))
    i_rad     = np.deg2rad(float(row["i_deg"]))
    upsd      = float(row["upsilon_disk"])
    upsb      = float(row["upsilon_bulge"]) if has_bulge else 0.0
    a         = float(row["a"])
    b         = float(row["b_kpc"])
    gamma     = float(row["gamma"])
    chi2      = float(row["chi2_reduced"])

    sin_ratio = np.sin(i0_rad) / np.sin(i_rad)
    r_data    = gdf["Rad_kpc"].values * fD
    vobs      = gdf["Vobs_km/s"].values * sin_ratio
    verr      = gdf["errV_km/s"].values * sin_ratio

    vgas2 = np.sign(gdf["Vgas_km/s"].values) * gdf["Vgas_km/s"].values**2 * fD
    vd2   = gdf["Vdisk_km/s"].values**2 * fD
    vb2   = gdf["Vbul_km/s"].values**2  * fD

    r_fine     = np.linspace(r_data.min(), r_data.max() * 1.05, 500)
    vdm2_fine  = vdm2_SR_A(r_fine, a, b, gamma)
    vgas2_fine = np.interp(r_fine, r_data, vgas2)
    vd2_fine   = np.interp(r_fine, r_data, vd2)

    v_gas  = np.sign(vgas2_fine) * np.sqrt(np.abs(vgas2_fine))
    v_disk = np.sqrt(np.maximum(upsd * vd2_fine, 0.0))
    v_dm   = np.sqrt(np.maximum(vdm2_fine, 0.0))
    v_tot  = np.sqrt(np.maximum(vgas2_fine + upsd*vd2_fine + vdm2_fine, 0.0))

    fig, ax = plt.subplots(figsize=(6, 3.2))

    lw = 0.9
    ax.errorbar(r_data, vobs, yerr=verr,
                fmt="o", color="k", ms=2.5, capsize=1.5,
                lw=0.5, elinewidth=0.4, capthick=0.4, label="Observed", zorder=5)
    ax.plot(r_fine, v_gas,  color=_C_GAS,  lw=lw,       label="Gas")
    ax.plot(r_fine, v_disk, color=_C_DISK, lw=lw,       label="Disk")
    ax.plot(r_fine, v_dm,   color=_C_DM,   lw=lw + 0.2, label="DM halo")
    ax.plot(r_fine, v_tot,  color=_C_TOT,  lw=lw + 0.4, label="Total (fit)")

    ax.set_xlabel(r"Radius (kpc)")
    ax.set_ylabel(r"Velocity $(\mathrm{km\,s^{-1}})$")
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=min(0.0, v_gas.min()) * 1.15)
    ax.set_title(GALAXY, pad=5)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    leg = ax.legend(loc="lower right", labelspacing=0.3, handlelength=1.2,
                    frameon=True, framealpha=0.85, edgecolor="0.80")
    leg.get_frame().set_linewidth(0.5)

    fig.tight_layout(pad=0.4)
    os.makedirs("figures", exist_ok=True)
    stem = f"figures/{GALAXY}_SR_velocity_a"
    fig.savefig(stem + ".pdf", dpi=300, bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {stem}.{{pdf,png}}")


if __name__ == "__main__":
    main()
