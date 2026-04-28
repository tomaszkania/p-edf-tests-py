from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ._asymptotic import lp_pvalue
from ._simulation import monte_carlo_pvalue

ArrayFloat = NDArray[np.float64]


@dataclass(frozen=True)
class LPTestResult:
    """Result returned by :func:`lp_test`.

    Attributes
    ----------
    statistic : float
        Unscaled statistic ``T_{n,p}``.
    pvalue : float
        P-value from the selected calibration method.
    d_plus : float
        Positive one-sided EDF deviation.
    d_minus : float
        Negative one-sided EDF deviation.
    p : float
        Norm index.
    n : int
        Sample size after removing non-finite observations.
    method : str
        Calibration method actually used.
    statistic_scaled : float
        ``sqrt(n) * statistic``.
    """

    statistic: float
    pvalue: float
    d_plus: float
    d_minus: float
    p: float
    n: int
    method: str
    statistic_scaled: float



@dataclass(frozen=True)
class ParametricBootstrapLPTestResult:
    """Result for a fitted-null parametric bootstrap ``L_p`` EDF test.

    Attributes
    ----------
    statistic : float
        Observed unscaled statistic.
    pvalue : float
        Parametric-bootstrap p-value.
    p : float
        Norm index.
    n : int
        Sample size.
    n_boot : int
        Number of bootstrap samples.
    fitted_params : object
        Parameters returned by the user-supplied fitting function.
    statistic_scaled : float
        ``sqrt(n) * statistic``.
    """

    statistic: float
    pvalue: float
    p: float
    n: int
    n_boot: int
    fitted_params: object
    statistic_scaled: float


class FitFunction(Protocol):
    """Callable protocol for fitted-null bootstrap estimators."""

    def __call__(self, sample: ArrayFloat) -> object: ...


class CdfFunction(Protocol):
    """Callable protocol for fitted-null CDFs."""

    def __call__(self, sample: ArrayLike, params: object) -> ArrayLike: ...


class RvsFunction(Protocol):
    """Callable protocol for fitted-null random variate generators."""

    def __call__(self, params: object, size: int, rng: np.random.Generator) -> ArrayLike: ...

def _clean_sample(sample: ArrayLike) -> ArrayFloat:
    x = np.asarray(sample, dtype=float)
    if x.ndim != 1:
        x = np.ravel(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("sample is empty after removing NaN/inf values")
    return x.astype(float, copy=False)


def _cdf_callable(cdf: str | Callable[..., ArrayLike], args: Sequence[object]) -> Callable[[ArrayLike], ArrayFloat]:
    if isinstance(cdf, str):
        distribution = getattr(stats, cdf)
        return lambda x: np.asarray(distribution.cdf(x, *args), dtype=float)
    return lambda x: np.asarray(cdf(x, *args), dtype=float)


def transform_sample(sample: ArrayLike, cdf: str | Callable[..., ArrayLike] = "uniform", args: Sequence[object] = ()) -> ArrayFloat:
    """Transform observations to the uniform scale under the null CDF.

    Parameters
    ----------
    sample : array_like
        Observations.
    cdf : str or callable, optional
        Null CDF. Strings are looked up in ``scipy.stats``.
    args : sequence, optional
        Extra arguments passed to ``cdf``.

    Returns
    -------
    ndarray
        Probability-integral-transform values clipped to ``[0, 1]``.
    """
    x = _clean_sample(sample)
    u = _cdf_callable(cdf, args)(x)
    if np.any(~np.isfinite(u)):
        raise ValueError("cdf returned non-finite values")
    if np.any((u < -1e-12) | (u > 1.0 + 1e-12)):
        raise ValueError("cdf returned values outside [0, 1]")
    return np.clip(u, 0.0, 1.0).astype(float, copy=False)


def edf_deviations_from_uniform(uniform_sample: ArrayLike) -> tuple[float, float]:
    """Compute ``D+`` and ``D-`` from already transformed values."""
    u = _clean_sample(uniform_sample)
    if np.any((u < -1e-12) | (u > 1.0 + 1e-12)):
        raise ValueError("uniform_sample must contain values in [0, 1]")
    u = np.sort(np.clip(u, 0.0, 1.0))
    n = u.size
    i = np.arange(1, n + 1, dtype=float)
    d_plus = np.max(i / n - u)
    d_minus = np.max(u - (i - 1.0) / n)
    return float(d_plus), float(d_minus)


def edf_deviations(sample: ArrayLike, cdf: str | Callable[..., ArrayLike] = "uniform", args: Sequence[object] = ()) -> tuple[float, float]:
    """Compute one-sample EDF deviations ``D+`` and ``D-``."""
    return edf_deviations_from_uniform(transform_sample(sample, cdf=cdf, args=args))


def lp_statistic_from_uniform(uniform_sample: ArrayLike, *, p: float = math.inf) -> tuple[float, float, float]:
    """Compute ``T_{n,p}`` from values on the uniform scale.

    Returns
    -------
    statistic, d_plus, d_minus : tuple of float
        The statistic and its one-sided components.
    """
    d_plus, d_minus = edf_deviations_from_uniform(uniform_sample)
    if p == math.inf or np.isinf(p):
        statistic = max(d_plus, d_minus)
    elif p >= 1:
        statistic = (d_plus**p + d_minus**p) ** (1.0 / p)
    else:
        raise ValueError("p must be >= 1 or np.inf")
    return float(statistic), float(d_plus), float(d_minus)




def weighted_lp_statistic_from_uniform(
    uniform_sample: ArrayLike,
    *,
    p: float = math.inf,
    w_plus: float = 1.0,
    w_minus: float = 1.0,
) -> tuple[float, float, float]:
    """Compute a weighted ``L_p`` statistic from values on the uniform scale.

    Parameters
    ----------
    uniform_sample : array_like
        Values in ``[0, 1]``.
    p : float, optional
        Norm index. ``np.inf`` gives a weighted maximum endpoint.
    w_plus, w_minus : float, optional
        Positive weights applied to ``D+`` and ``D-``.

    Returns
    -------
    statistic, d_plus, d_minus : tuple of float
        Weighted statistic and unweighted one-sided components.
    """
    if w_plus <= 0 or w_minus <= 0:
        raise ValueError("weights must be positive")
    d_plus, d_minus = edf_deviations_from_uniform(uniform_sample)
    if p == math.inf or np.isinf(p):
        statistic = max(w_plus * d_plus, w_minus * d_minus)
    elif p >= 1:
        statistic = (w_plus * d_plus**p + w_minus * d_minus**p) ** (1.0 / p)
    else:
        raise ValueError("p must be >= 1 or np.inf")
    return float(statistic), float(d_plus), float(d_minus)


def weighted_lp_statistic(
    sample: ArrayLike,
    cdf: str | Callable[..., ArrayLike] = "uniform",
    *,
    p: float = math.inf,
    w_plus: float = 1.0,
    w_minus: float = 1.0,
    args: Sequence[object] = (),
) -> tuple[float, float, float]:
    """Compute a weighted ``L_p`` statistic for a sample under a null CDF."""
    return weighted_lp_statistic_from_uniform(
        transform_sample(sample, cdf=cdf, args=args),
        p=p,
        w_plus=w_plus,
        w_minus=w_minus,
    )
def lp_statistic(sample: ArrayLike, cdf: str | Callable[..., ArrayLike] = "uniform", *, p: float = math.inf, args: Sequence[object] = ()) -> tuple[float, float, float]:
    """Compute ``T_{n,p}`` and its one-sided components."""
    return lp_statistic_from_uniform(transform_sample(sample, cdf=cdf, args=args), p=p)


def lp_test(
    sample: ArrayLike,
    cdf: str | Callable[..., ArrayLike] = "uniform",
    *,
    p: float = math.inf,
    args: Sequence[object] = (),
    method: str = "asymp",
    n_mc: int = 200_000,
    random_state: int | np.random.Generator | None = None,
) -> LPTestResult:
    """One-sample ``L_p`` empirical-distribution-function test.

    Parameters
    ----------
    sample : array_like
        Observations.
    cdf : str or callable, optional
        Null CDF. Strings are looked up in ``scipy.stats``.
    p : float, optional
        Norm index. ``np.inf`` is KS and ``1`` is Kuiper.
    args : sequence, optional
        Arguments passed to ``cdf``.
    method : {'asymp', 'monte_carlo'}, optional
        Calibration method.
    n_mc : int, optional
        Number of Monte Carlo replicates when ``method='monte_carlo'``.
    random_state : int or Generator, optional
        Random seed or generator.

    Returns
    -------
    LPTestResult
        Statistic, p-value, one-sided components, and metadata.
    """
    u = transform_sample(sample, cdf=cdf, args=args)
    statistic, d_plus, d_minus = lp_statistic_from_uniform(u, p=p)
    z = math.sqrt(u.size) * statistic
    method_normalised = method.lower().replace("-", "_")
    if method_normalised == "asymp":
        pvalue = lp_pvalue(z, p)
    elif method_normalised in {"mc", "monte_carlo", "simulation"}:
        pvalue = monte_carlo_pvalue(u.size, statistic, p=p, n_mc=n_mc, random_state=random_state)
        method_normalised = "monte_carlo"
    else:
        raise ValueError("method must be 'asymp' or 'monte_carlo'")
    return LPTestResult(float(statistic), float(pvalue), float(d_plus), float(d_minus), float(p), int(u.size), method_normalised, float(z))



def parametric_bootstrap_lp_test(
    sample: ArrayLike,
    fit: FitFunction,
    cdf: CdfFunction,
    rvs: RvsFunction,
    *,
    p: float = math.inf,
    n_boot: int = 999,
    random_state: int | np.random.Generator | None = None,
) -> ParametricBootstrapLPTestResult:
    """Fitted-null parametric-bootstrap ``L_p`` EDF test.

    The statistic is computed after fitting the null parameters to the observed
    sample.  Each bootstrap sample is generated from the fitted model, refitted,
    transformed by its own fitted CDF, and compared with the observed statistic.

    Parameters
    ----------
    sample : array_like
        Observations.
    fit : callable
        Function returning fitted parameters from a one-dimensional sample.
    cdf : callable
        Function ``cdf(x, params)`` returning fitted CDF values.
    rvs : callable
        Function ``rvs(params, size, rng)`` generating a bootstrap sample.
    p : float, optional
        Norm index.
    n_boot : int, optional
        Number of bootstrap samples.
    random_state : int or Generator, optional
        Random seed or generator.

    Returns
    -------
    ParametricBootstrapLPTestResult
        Bootstrap p-value and metadata.
    """
    x = _clean_sample(sample)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    params = fit(x)
    u = np.asarray(cdf(x, params), dtype=float)
    if np.any(~np.isfinite(u)) or np.any((u < -1e-12) | (u > 1.0 + 1e-12)):
        raise ValueError("fitted cdf returned non-finite values or values outside [0, 1]")
    statistic, _, _ = lp_statistic_from_uniform(np.clip(u, 0.0, 1.0), p=p)
    exceed = 0
    for _ in range(int(n_boot)):
        xb = _clean_sample(rvs(params, x.size, rng))
        boot_params = fit(xb)
        ub = np.asarray(cdf(xb, boot_params), dtype=float)
        stat_b, _, _ = lp_statistic_from_uniform(np.clip(ub, 0.0, 1.0), p=p)
        exceed += int(stat_b >= statistic)
    pvalue = (exceed + 1.0) / (int(n_boot) + 1.0)
    return ParametricBootstrapLPTestResult(
        statistic=float(statistic),
        pvalue=float(pvalue),
        p=float(p),
        n=int(x.size),
        n_boot=int(n_boot),
        fitted_params=params,
        statistic_scaled=float(math.sqrt(x.size) * statistic),
    )
