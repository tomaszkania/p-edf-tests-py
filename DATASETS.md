# Public data used by the notebooks

The repository avoids bundling third-party data.  The notebooks download public
sources at run time and keep the examples small enough to be inspected manually.

## Circular data

`notebooks/02_circular_data.ipynb` first tries the public R-universe tabular
exports for the CRAN `circular` package.  If those are unavailable it falls
back to the CRAN source tarball and reads `.rda` files through the optional
`rdata` package.  In a minimal Python environment it uses a small embedded
fallback example so that the tutorial still runs.  Useful public-data names
include:

- `turtles`: directions from which ten displaced green sea turtles approached
  Ascension Island.
- `swallows`: directional data for swallows.
- `wind`, `pigeons`, and the Fisher book examples.

The notebook converts angles in degrees to uniform phases on `[0, 1)` and runs
origin-rotation checks.  The Kuiper endpoint is rotation-invariant; KS is not.

## Finance PIT diagnostics

`notebooks/03_finance_pit_diagnostics.ipynb` downloads daily Fama--French research
factors from Kenneth French's Data Library.  It computes rolling Gaussian PITs for
one factor and applies the `L_p` family to the resulting uniform-scale sample.
When model parameters are estimated from the same data, the simple Brownian-bridge
null law is no longer exact, so the notebook treats the result as a diagnostic and
encourages bootstrap calibration for production use.

## Synthetic simulations

`notebooks/01_synthetic_power.ipynb` reproduces small synthetic examples including
one where `p=2` beats both endpoints at finite sample size.  It is intended to
illustrate that `p` is a design parameter rather than a universally ordered power
improvement.

`notebooks/04_p2_finite_sample_correction.ipynb` fits a quick Stephens-type
finite-sample correction for the Euclidean statistic.


## Circular data loading note

The circular-data notebook now fetches CRAN `circular` datasets from the R-universe CSV export first. This path requires only `pandas` and does not require the optional `rdata` package. The `.rda` source-tarball route is kept only as a fallback.
