"""
Profile comparison plots in canonical thesis style.

  1. figures/profiles_SR_A.pdf              — SR-A family (varying gamma), 2-panel
  2. figures/profiles_classics_corenfw.pdf  — 1-param velocity + coreNFW log slope, 2-panel
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# ── Wong (2011) colorblind-safe palette ───────────────────────────────────────
BLUE      = "#0072B2"
VERMILLON = "#D55E00"
GREEN     = "#009E73"
ORANGE    = "#E69F00"

mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           9,
    "axes.labelsize":      10,
    "axes.titlesize":      10,
    "xtick.labelsize":     8,
    "ytick.labelsize":     8,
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

# ── pin point ─────────────────────────────────────────────────────────────────
B     = 5.0
R_PIN = 20.0
V_PIN = 100.0

r  = np.linspace(0, 150, 5000)
xr = r / B

def vel_direct(f):
    xc = np.maximum(xr, 1e-12)
    v  = np.sqrt(np.maximum(f(xc), 0.0))
    v[0] = 0.0
    return V_PIN * v / np.interp(R_PIN, r, v)

# ── profile curves ────────────────────────────────────────────────────────────
classics = [
    ("pISO",
     vel_direct(lambda x: 1.0 - np.arctan(x) / x),
     BLUE),
    ("NFW",
     vel_direct(lambda x: (np.log1p(x) - x / (1.0 + x)) / x),
     VERMILLON),
    ("Burkert",
     vel_direct(lambda x: (0.5 * np.log1p(x**2) + np.log1p(x) - np.arctan(x)) / x),
     GREEN),
    ("Lucky13",
     vel_direct(lambda x: (np.log1p(x) + 2.0 / (1 + x) - 0.5 / (1 + x)**2 - 1.5) / x),
     ORANGE),
]

g_c16    = [0.1, 0.3, 0.5, 0.7, 0.9]
colors_c = [cm.Oranges(v) for v in np.linspace(0.90, 0.35, len(g_c16))]
sr_a     = [
    (rf"$\gamma = {g}$",
     vel_direct(lambda x, g=g: x**(-g) * np.arctan(3.0 * np.log1p(np.maximum(x, 1e-12)**(1.0 + 2.0 * g)))),
     col)
    for g, col in zip(g_c16, colors_c)
]

n_vals    = [0.0, 0.5, 1.0]
colors_cn = [cm.Greens(v) for v in np.linspace(0.85, 0.35, len(n_vals))]
corenfw   = [
    (rf"$\gamma = {n}$",
     vel_direct(lambda x, n=n: (np.log1p(np.maximum(x,1e-12)) - np.maximum(x,1e-12)/(1+np.maximum(x,1e-12))) * np.tanh(np.maximum(x,1e-12))**n / np.maximum(x,1e-12)),
     col)
    for n, col in zip(n_vals, colors_cn)
]

# ── SR-A two-panel: pinned velocity (a) + log slope (b) ──────────────────────
with mpl.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11}):
    fig1, (ax_v, ax_s) = plt.subplots(1, 2, figsize=(8.28, 3.2))

    for label, v, col in sr_a:
        ax_v.plot(xr, v, color=col, label=label)
        slope = np.gradient(np.log(np.maximum(v, 1e-30)), np.log(np.maximum(xr, 1e-30)))
        ax_s.plot(xr, slope, color=col, label=label)

    # pISO / NFW asymptotes — inner on left side, outer on right side (x units)
    _c  = "0.25"
    _kw = dict(color=_c, lw=0.9, ls=":", alpha=0.85, zorder=0)
    _tkw = dict(color=_c, alpha=0.85, fontsize=9)
    for y, lbl in [(1.0, r"pISO $(x\!\to\!0)$"), (0.5, r"NFW $(x\!\to\!0)$")]:
        ax_s.plot([0.1, 0.7], [y, y], **_kw)
        ax_s.text(0.75, y, lbl, va="center", ha="left", **_tkw)
    for y, lbl, box in [
        (0.0,  r"pISO $(x\!\to\!\infty)$", True),
        (-0.5, r"NFW $(x\!\to\!\infty)$",  False),
    ]:
        ax_s.plot([3.6, 9.0], [y, y], **_kw)
        kw = dict(**_tkw, va="center", ha="right")
        if box:
            kw["bbox"] = dict(facecolor="white", edgecolor="none",
                              alpha=0.75, boxstyle="square,pad=0.15")
        ax_s.text(3.4, y, lbl, **kw)

    ax_v.set_xlim(0, 9.0)
    ax_v.set_ylim(0, 180)
    ax_v.set_xlabel(r"$x \equiv R/d$")
    ax_v.set_ylabel(r"$V_\mathrm{DM}\ (\mathrm{km\,s^{-1}})$")
    ax_v.set_title("(a) SR-A family", pad=4)
    ax_v.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax_v.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax_v.legend(loc="upper right", labelspacing=0.3, handlelength=1.2)

    ax_s.set_xscale("log")
    ax_s.set_xlim(0.1, 9.0)
    ax_s.set_ylim(-0.72, 1.1)
    ax_s.set_xlabel(r"$x \equiv R/d$")
    ax_s.set_ylabel(r"$\mathrm{d}\ln V_\mathrm{DM}/\mathrm{d}\ln x$", labelpad=-5)
    ax_s.set_title("(b) Logarithmic slope", pad=4)
    ax_s.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax_s.legend(loc="upper right", labelspacing=0.3, handlelength=1.2)

    fig1.tight_layout(pad=0.4, w_pad=2.5)
    stem1 = str(OUT / "profiles_SR_A")
    fig1.savefig(stem1 + ".pdf", bbox_inches="tight")
    fig1.savefig(stem1 + ".png", dpi=150, bbox_inches="tight")
    print(f"Saved -> {stem1}.{{pdf,png}}")

# ── 2-panel: classics velocity (a) + coreNFW log slope (b) ───────────────────
with mpl.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11}):
    fig2, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(8.28, 3.2))

    for label, v, col in classics:
        ax3a.plot(xr, v, color=col, label=label)
    ax3a.set_xlim(0, 9.0)
    ax3a.set_ylim(0, 155)
    ax3a.set_xlabel(r"$x \equiv R/d$")
    ax3a.set_ylabel(r"$V_\mathrm{DM}\ (\mathrm{km\,s^{-1}})$")
    ax3a.set_title("(a) Standard 1-parameter profiles", pad=4)
    ax3a.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax3a.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax3a.legend(loc="lower right", labelspacing=0.3, handlelength=1.2)

    for label, v, col in corenfw:
        slope = np.gradient(np.log(np.maximum(v, 1e-30)),
                            np.log(np.maximum(xr, 1e-30)))
        ax3b.plot(xr, slope, color=col, label=label)
    ax3b.set_xscale("log")
    ax3b.set_xlim(0.05, 25.0)
    ax3b.set_ylim(-0.7, 1.2)
    ax3b.set_xlabel(r"$x \equiv R/d$")
    ax3b.set_ylabel(r"$\mathrm{d}\ln V_\mathrm{DM}/\mathrm{d}\ln x$", labelpad=-5)
    ax3b.set_title("(b) coreNFW logarithmic slope", pad=4)
    ax3b.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax3b.legend(loc="upper right", labelspacing=0.3, handlelength=1.2)

    _c3  = "0.25"
    _kw3 = dict(color=_c3, lw=0.9, ls=":", alpha=0.85, zorder=0)
    _tkw3 = dict(color=_c3, alpha=0.85, fontsize=9)
    for y, lbl in [(1.0, r"pISO $(x\!\to\!0)$"), (0.5, r"NFW $(x\!\to\!0)$")]:
        ax3b.plot([0.05, 0.7], [y, y], **_kw3)
        ax3b.text(0.75, y, lbl, va="center", ha="left", **_tkw3)

    fig2.tight_layout(pad=0.4, w_pad=2.5)
    stem2 = str(OUT / "profiles_classics_corenfw")
    fig2.savefig(stem2 + ".pdf", bbox_inches="tight")
    fig2.savefig(stem2 + ".png", dpi=150, bbox_inches="tight")
    print(f"Saved -> {stem2}.{{pdf,png}}")
