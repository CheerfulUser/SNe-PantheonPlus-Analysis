# SNe-PantheonPlus-Analysis

Statistical analysis of the Pantheon+ (Scolnic et al. 2022, [arXiv:2112.03863](https://arxiv.org/abs/2112.03863); Brout et al. 2022, [arXiv:2202.04077](https://arxiv.org/abs/2202.04077)) and JLA (Betoule et al. 2014, [arXiv:1401.4064](https://arxiv.org/abs/1401.4064)) Type Ia supernova catalogues comparing spatially flat $\Lambda$CDM, Milne, and the Timescape cosmological model, building on Dam, Heinesen & Wiltshire (2017, [arXiv:1706.07236](https://arxiv.org/abs/1706.07236)), Lane et al. (2025, [arXiv:2311.01438](https://arxiv.org/abs/2311.01438)), and Seifert et al. (2025, [arXiv:2412.15143](https://arxiv.org/abs/2412.15143)).

## Key Corrections and Performance Improvements

1. **Positive-Definite Pantheon+ SALT2 Covariance (`BuildPP.py`, `BuildPPcsv.py`, `how_to_covariance.ipynb`)**:
   - Propagates heliocentric redshift uncertainties `zHELERR` to the CMB frame (`boostzerr`) and into distance-modulus variance ($\text{mag}^2$) via $\sigma_{\mu,z} = \frac{5}{\ln 10}\frac{1+z}{z(1+z/2)}\sigma_{z_{\mathrm{CMB}}}$.
   - Fixes `CID` duplicate matching in `offdiagduplicates` (stripping both parameter and `IDSURVEY` suffixes) so shared gravitational-lensing and redshift variances in $C_{\mathrm{stat}}$ couple observations of the same physical supernova across surveys.
   - Constructs $C_{\mathrm{dupl}}$ from the positive-semidefinite empirical cross-survey residual outer products $\delta_{\mathrm{SN}}\delta_{\mathrm{SN}}^T$ without the off-diagonal-only $+(0.102\ \mathrm{mag})^2$ term that previously introduced negative eigenvalues on multi-survey blocks, yielding strictly positive-definite $3N \times 3N$ data covariances (`0` negative eigenvalues on both `PP_1690` $5070 \times 5070$ and `PP_1690jla` $1905 \times 1905$).
   - Fixes `PP_1690jla` indexing so `PP_1690jla_COVd.txt` is properly sliced to `subinp.index` ($1905 \times 1905$).
   - Emits `_input.txt`, `_input.csv`, `_COVd.txt`, and compact decomposed Woodbury bundles (`_bundle.npz`) from a single run, supporting `--cal-dir` / `PANTHEON_CAL_DIR` and `.FITRES` or `.FITRES.gz` inputs.

2. **Exact 1D Tripp Variance Propagation & Duplicate Intrinsic-Scatter Coupling (`tripp_woodbury.py`, `bayesian_nongauss.py`, `freq_loop_nongauss.py`, `freq_loop_tripp1d.py`)**:
   - Evaluates the 1D Tripp covariance $C_\mu(\alpha, \beta, V_M) = A(\alpha,\beta)\,C_{\mathrm{data}}\,A(\alpha,\beta)^T + V_M S_{\mathrm{CID}}$ with $A_i = (1, \alpha, -\beta)$ and $N\ln(2\pi)$ normalization (rather than conditioning on $x_1 = c = 0$ via the $3N \times 3N$ $(r_{m_B}, 0, 0)$ Schur complement), and couples intrinsic scatter $V_M$ across repeat survey observations of the same `CID`.
   - Couples the $3 \times 3$ intrinsic-scatter block $\Sigma_{\mathrm{int}}$ across same-`CID` observations in the $3N$ BAHAMAS scripts (`freq_loop.py`, `bayesian_pipe.py`, `freq_loop_marg.py`, `freq_profile.py`), fixes `freq_loop_marg.py` to analytically integrate the likelihood $\mathcal{L}$ (rather than averaging $-2\ln\mathcal{L}$), holds Milne at fixed $(\Omega_{M0}, \Omega_{\Lambda 0}) = (0, 0)$ to avoid the singular $\Omega_{M0}^2 + \Omega_{\Lambda 0}^2 = 0$ SLSQP Jacobian, and records $-2\ln\mathcal{L}$ directly in `freq_profile.py` without float64 underflow.

3. **Woodbury + SVD Multi-$Q$ Acceleration (`tripp_woodbury.py`, `distmod.py`, `spline_pipe.py`)**:
   - Exploits $C_{\mathrm{data}} = D_{\mathrm{CID}} + G G^T$ (per-`CID` blocks of size $\le 4 \times 4$ plus rank-14 `FITOPT` systematics) via the Woodbury matrix identity and matrix determinant lemma (~`0.11 ms` per likelihood call with Numba, ~`1,900x` faster than dense $5070 \times 5070$ Cholesky factorization).
   - Evaluates Bayesian evidences $\ln Z$ across all 21 redshift cuts in seconds on Python 3 without requiring MPI or Fortran `PyMultiNest`, via analytic `erf` marginalization of $M_0$ and SVD-compressed Multi-$Q$ 3D Whitened Gauss–Hermite quadrature (`--sampler gh`, default) or Laplace-preconditioned Student-$t$ importance sampling (`--sampler is`), while retaining `--sampler nautilus` and `--sampler multinest`.

---

## Pipeline Quickstart

### 1. Build Pantheon+ or JLA Inputs and Covariances

Pre-built compact positive-definite Woodbury bundles (`Pantheon/Build/PP_1690_bundle.npz` and `Pantheon/Build/PP_1690jla_bundle.npz`) are included directly in this repository alongside `PP_{1690,1690jla}_input.{txt,csv}`. All 1D Tripp pipelines (`bayesian_nongauss.py`, `freq_loop_nongauss.py`, `freq_loop_tripp1d.py`) run directly from these bundles, and the full dense $3N \times 3N$ `_COVd.txt` files ($5070 \times 5070$ and $1905 \times 1905$, needed by the $3N$ BAHAMAS scripts `freq_loop.py` and `bayesian_pipe.py`) can be materialized without the `.FITRES` archive via:

```bash
python tripp_woodbury.py --export-covd 1690
python tripp_woodbury.py --export-covd 1690jla
```

To rebuild everything from the raw Pantheon+ SALT2 `.FITRES` (or `.FITRES.gz`) calibration files, place them in `Pantheon/calibration_files` (or point `--cal-dir` / `PANTHEON_CAL_DIR` to their directory) and run:

```bash
python BuildPP.py --cal-dir /path/to/calibration_files
```

(`BuildPPcsv.py` accepts the same options and produces identical `_COVd.txt`, `_input.txt`, `_input.csv`, and `_bundle.npz` outputs for `PP_1690` and `PP_1690jla`; pass `--nseeds 50 --subsample-size 580` to generate random subsamples.)

To build the JLA740 and JLA580 (`JLA_comm`) tables from `JLA_data/`:

```bash
python BuildJLA.py
```

### 2. Build Distance-Modulus Interpolation Tables

```bash
python distmod.py 1690
python distmod.py 1690jla
```

This writes `Pantheon/Build/PP_<NAME>_tabledL_{lcdm,ts}.npy`.

### 3. Run Bayesian Analysis

**1D Tripp Bayesian evidence scan across $z_{\min} \in [0, 0.10]$ (`bayesian_nongauss.py`):**

```bash
# Fast deterministic SVD Multi-Q + 3D Whitened Gauss-Hermite quadrature (default, Python 3, ~2 s total):
python bayesian_nongauss.py 1690

# Unbiased 3D Laplace-Student-t Monte Carlo importance sampling with MC error bars:
python bayesian_nongauss.py 1690 --sampler is

# Optional nested samplers (if nautilus or pymultinest is installed):
python bayesian_nongauss.py 1690 --sampler nautilus
python bayesian_nongauss.py 1690 --sampler multinest
```

Outputs MultiNest-compatible `_stats.dat` files under `outputpipe/{Timescape,LCDM}/` and a consolidated table `outputpipe/PP_<NAME>_tripp_bayesian_isigma2.csv`.

**3N BAHAMAS Gaussian-prior MultiNest run (`bayesian_pipe.py`):**

```bash
python bayesian_pipe.py 1 0.033 0 1 2 1000 1e-3 1690 1690/Timescape
python bayesian_pipe.py 2 0.033 0 1 2 1000 1e-3 1690 1690/LCDM
```

### 4. Run Frequentist Redshift-Cut and Profile Scans

- **1D Tripp extended redshift-cut scan ($z_{\min} \in [0, 0.25]$, 201 cuts)**:
  ```bash
  python freq_loop_nongauss.py 1690
  ```
- **1D Tripp standard redshift-cut scan ($z_{\min} \in [0, 0.10]$, 41 cuts)**:
  ```bash
  python freq_loop_tripp1d.py 1690
  ```
- **3N BAHAMAS frequentist redshift-cut scan**:
  ```bash
  python freq_loop.py 1690
  ```
- **3N BAHAMAS zero-point marginalized scan & $\Omega_{M0}$ profile scan**:
  ```bash
  python freq_loop_marg.py 1690jla
  python freq_profile.py 1690 0.075
  ```
