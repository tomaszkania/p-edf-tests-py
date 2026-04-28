# lp-edf-tests-py

Python companion package for the bridge-extrema EDF tests. This repository implements the one-sample EDF family

`T_{n,p} = ((D_n^+)^p + (D_n^-)^p)^(1/p)`, with `p=np.inf` giving the
Kolmogorov--Smirnov statistic and `p=1` giving Kuiper's statistic.


Repository: <http://github.com/tomaszkania/lp-edf-tests-py>

A companion R implementation is kept separately at <http://github.com/tomaszkania/lp-edf-tests-r>.

## Install

```bash
python -m pip install -e .[test,notebooks]
```

## Quick use

```python
import numpy as np
from lptest import lp_test

x = np.random.default_rng(1).normal(size=100)
print(lp_test(x, "norm", p=np.inf))  # KS endpoint
print(lp_test(x, "norm", p=2.0))     # Euclidean aggregation
print(lp_test(x, "norm", p=1.0))     # Kuiper endpoint
```

Finite-sample correction constants from the paper are available on the standard grid:

```python
from lptest import stephens_critical_value
crit = stephens_critical_value(n=50, p=2.0, alpha=0.05)
```

## Notebooks

Install the package in editable mode before running the notebooks:

```bash
python -m pip install -e .[notebooks]
```

To use CRAN `.rda` files directly rather than the notebook fallback, install the optional R-data reader as well:

```bash
python -m pip install -e .[notebooks,rdata]
```

The notebooks also contain a small import-bootstrap cell, so they can be run directly
from the repository root or from the `notebooks/` directory without installation.
The circular-data notebook no longer requires `rdata` merely to run; `rdata` is
used only as a fallback reader for CRAN `.rda` files when R-universe tabular
exports are unavailable.

- `01_synthetic_power.ipynb`: synthetic alternatives, including a case where `p=2` beats both endpoints.
- `02_circular_data.ipynb`: public CRAN/R-universe `circular` data and origin-rotation checks; a small fallback example is used if optional R-data readers are unavailable.
- `03_finance_pit_diagnostics.ipynb`: PIT diagnostics for daily Fama--French factors.
- `04_p2_finite_sample_correction.ipynb`: Stephens-type finite-sample corrections; the manuscript reports a standard grid of `p` values.

Dataset details are summarised in `DATASETS.md`.

## Numerical note

For generic finite `p`, the limiting CDF is evaluated with the spectral
series-integral representation.  The survival probability uses the
reflection-principle tail representation automatically for large scaled
statistics, avoiding the cancellation in `1 - cdf`.  The KS endpoint delegates
to SciPy's `kstwobign.sf`, and the Kuiper endpoint uses its classical
upper-tail theta series.

## Tests

Run `pytest`.  The KS endpoint tests compare the statistic to `scipy.stats.kstest`
and `scipy.stats.ks_1samp`, and compare the asymptotic p-value to
`scipy.stats.kstwobign`.


## Circular data loading note

The circular-data notebook now fetches CRAN `circular` datasets from the R-universe CSV export first. This path requires only `pandas` and does not require the optional `rdata` package. The `.rda` source-tarball route is kept only as a fallback.


## Fitted nulls and adaptive grids

The package includes `parametric_bootstrap_lp_test` for regular composite nulls.
The user supplies three callables: a fitting function, a fitted CDF, and a random
variates function.  The bootstrap re-estimates the parameters in every bootstrap
sample.  The functions `adaptive_grid_threshold` and `adaptive_grid_pvalues`
calibrate selection over a finite grid of p-values, avoiding post hoc p-selection
without size correction.  Weighted variants can be evaluated with
`weighted_lp_statistic` when directional prior information is available.

Additional notebook: `notebooks/05_adaptive_and_composite.ipynb` demonstrates finite-grid p-selection and parametric-bootstrap fitted-null calibration.
