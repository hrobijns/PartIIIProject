# Distilling Dark Matter Halo Profiles: Symbolic Regression on Rotation Curve Data

**Part III Physics Project — University of Cambridge**

This repository contains the accompanying code, data and results for Part III project on discovering dark matter halo velocity profiles using symbolic regression applied to the [SPARC](http://astroweb.cwru.edu/SPARC/) galaxy rotation curve database. 

---

## Quick Start

```bash
git clone https://github.com/hrobijns/PartIIIProject
cd PartIIIProject
pip install -e .
```

---

## Repository Layout

```
PartIIIProject/
│
├── profiles.py              # DM halo velocity profile library (pISO, NFW, SR-A, …)
├── datawrangling.py         # SPARC data ingestion and preprocessing
├── mcmc_fit.py              # MCMC rotation curve fitting (emcee, Li et al. 2020 method)
│
├── models/
│   └── velocity2param.py    # Symbolic regression runner (PySR / SymbolicRegression.jl)
│
├── data/
│   └── SPARC/
│       ├── galaxy_parameters.csv   # Galaxy properties (luminosity, T-type, distances …)
│       └── <GALAXY>_rotmod.dat     # Rotation curve data for 175 galaxies
│
├── outputs/
│   ├── MCMC/thesis/
│   │   ├── SR-A.csv                # Best-fit parameters for all 156 SR-A galaxies
│   │   ├── SR-A_samples.npz        # Full MCMC posterior samples (per galaxy)
│   │   ├── corner_plots_SR-A/      # Per-galaxy corner plots (156 PDFs)
│   │   ├── rotation_curves_SR-A/   # Per-galaxy rotation curve plots (156 PDFs + PNGs)
│   │   ├── {pISO,NFW,Burkert,…}.csv  # Fits for literature profiles
│   │   └── …
│   └── SR/thesis/
│       └── hall_of_fame.csv        # SR Pareto front (complexity vs. loss)
│
├── figures/
│   ├── scripts/                    # All figure-generating scripts (run from anywhere)
│   │   ├── plot_profile_comparisons.py
│   │   ├── plot_profile_density_sra.py
│   │   ├── plot_pareto_front.py
│   │   ├── plot_chi2_cdf.py
│   │   ├── plot_sparc_sample.py
│   │   ├── plot_btfr_rar_sra.py
│   │   ├── make_NGC4100_joint.py
│   │   ├── make_residuals_figure.py
│   │   └── make_all_rotation_curves_SR_A.py
│   └── *.pdf / *.png               # Pre-generated thesis figures
│
├── literature_losses.csv    # Reference losses for literature profiles (Pareto front overlay)
└── pyproject.toml           # Package metadata and pinned dependencies
```

---

## Dependencies

Core dependencies are pinned in `pyproject.toml`. Key notes:

- **PySR** is pinned to commit `1e18b9a` (pre-release 2.0.0a2 with SymbolicRegression.jl v2.0.0-alpha.9). This exact version was used for the production SR run; changing it may alter results!
- **Julia ≥ 1.10** is required for the SR pipeline and is auto-installed by `juliapkg` on first import.
- **LaTeX** must be available for figure rendering.
