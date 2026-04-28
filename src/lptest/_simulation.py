from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

ArrayFloat = NDArray[np.float64]


def _rng(random_state: int | np.random.Generator | None) -> np.random.Generator:
    return random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)


def lp_from_uniform_matrix(u: ArrayFloat, p: float) -> ArrayFloat:
    """Vectorised ``T_{n,p}`` for rows of uniform samples."""
    x = np.sort(np.asarray(u, dtype=float), axis=1)
    n = x.shape[1]
    i = np.arange(1, n + 1, dtype=float)
    d_plus = np.max(i / n - x, axis=1)
    d_minus = np.max(x - (i - 1.0) / n, axis=1)
    if p == math.inf or np.isinf(p):
        return np.maximum(d_plus, d_minus)
    if p < 1:
        raise ValueError("p must be >= 1 or np.inf")
    return (d_plus**p + d_minus**p) ** (1.0 / p)



def edf_deviations_from_uniform_matrix(u: ArrayFloat) -> tuple[ArrayFloat, ArrayFloat]:
    """Vectorised one-sided EDF deviations for rows of uniform samples.

    Parameters
    ----------
    u : ndarray
        Matrix whose rows are samples on the uniform scale.

    Returns
    -------
    d_plus, d_minus : tuple of ndarray
        Row-wise positive and negative EDF deviations.
    """
    x = np.sort(np.asarray(u, dtype=float), axis=1)
    n = x.shape[1]
    i = np.arange(1, n + 1, dtype=float)
    d_plus = np.max(i / n - x, axis=1)
    d_minus = np.max(x - (i - 1.0) / n, axis=1)
    return d_plus.astype(float, copy=False), d_minus.astype(float, copy=False)


def weighted_lp_from_uniform_matrix(
    u: ArrayFloat,
    p: float,
    *,
    w_plus: float = 1.0,
    w_minus: float = 1.0,
) -> ArrayFloat:
    """Vectorised weighted ``L_p`` EDF statistics for rows of uniform samples.

    Parameters
    ----------
    u : ndarray
        Matrix whose rows are samples on the uniform scale.
    p : float
        Norm index. ``np.inf`` gives a weighted max endpoint.
    w_plus, w_minus : float, optional
        Positive weights applied to ``D+`` and ``D-``.

    Returns
    -------
    ndarray
        Row-wise weighted statistics.
    """
    if w_plus <= 0 or w_minus <= 0:
        raise ValueError("weights must be positive")
    d_plus, d_minus = edf_deviations_from_uniform_matrix(u)
    if p == math.inf or np.isinf(p):
        return np.maximum(w_plus * d_plus, w_minus * d_minus)
    if p < 1:
        raise ValueError("p must be >= 1 or np.inf")
    return (w_plus * d_plus**p + w_minus * d_minus**p) ** (1.0 / p)


def adaptive_grid_threshold(
    n: int,
    p_values: Iterable[float],
    *,
    alpha: float = 0.05,
    n_mc: int = 200_000,
    random_state: int | np.random.Generator | None = None,
) -> tuple[float, dict[float, ArrayFloat]]:
    """Calibrate minimum-p-value selection over a finite ``p`` grid.

    The returned threshold is the lower ``alpha`` quantile of the null
    distribution of ``min_p pvalue_p``.  The empirical p-values are computed
    from the same simulated null arrays by rank; this is adequate for
    calibration experiments and can be replaced by independent null arrays in
    production code when desired.

    Parameters
    ----------
    n : int
        Sample size.
    p_values : iterable of float
        Finite grid of norm indices.
    alpha : float, optional
        Desired level.
    n_mc : int, optional
        Number of null simulations.
    random_state : int or Generator, optional
        Random seed or generator.

    Returns
    -------
    threshold : float
        Critical lower threshold for the minimum individual p-value.
    null_statistics : dict
        Simulated null statistics for each p, useful for subsequent power
        calculations.
    """
    rng = _rng(random_state)
    p_list = [float(p) for p in p_values]
    u = rng.random((int(n_mc), int(n)))
    null_stats = {p: lp_from_uniform_matrix(u, p) for p in p_list}
    min_pvalues = np.ones(int(n_mc), dtype=float)
    for p, vals in null_stats.items():
        sorted_vals = np.sort(vals)
        pvals = (len(sorted_vals) - np.searchsorted(sorted_vals, vals, side="left")) / len(sorted_vals)
        min_pvalues = np.minimum(min_pvalues, pvals)
    threshold = float(np.quantile(min_pvalues, alpha))
    return threshold, null_stats


def adaptive_grid_pvalues(
    u: ArrayFloat,
    null_statistics: dict[float, ArrayFloat],
) -> ArrayFloat:
    """Compute minimum empirical p-values over a calibrated finite ``p`` grid.

    Parameters
    ----------
    u : ndarray
        Matrix whose rows are samples on the uniform scale.
    null_statistics : dict
        Null statistics returned by :func:`adaptive_grid_threshold`.

    Returns
    -------
    ndarray
        Row-wise minimum p-values over the grid.
    """
    out = np.ones(np.asarray(u).shape[0], dtype=float)
    for p, vals in null_statistics.items():
        obs = lp_from_uniform_matrix(u, p)
        sorted_vals = np.sort(vals)
        pvals = (len(sorted_vals) - np.searchsorted(sorted_vals, obs, side="left")) / len(sorted_vals)
        out = np.minimum(out, pvals)
    return out


def exact_null_sample(n: int, *, p: float, n_mc: int = 100_000, random_state: int | np.random.Generator | None = None, block_size: int = 10_000) -> ArrayFloat:
    """Simulate exact finite-sample null ``T_{n,p}`` values.

    Parameters
    ----------
    n : int
        Sample size.
    p : float
        Norm index.
    n_mc : int, optional
        Number of simulations.
    random_state : int or Generator, optional
        Seed or generator.
    block_size : int, optional
        Rows simulated at once.

    Returns
    -------
    ndarray
        Simulated unscaled statistics.
    """
    rng = _rng(random_state)
    out = np.empty(int(n_mc), dtype=float)
    done = 0
    while done < n_mc:
        b = min(int(block_size), int(n_mc) - done)
        out[done:done+b] = lp_from_uniform_matrix(rng.random((b, int(n))), p)
        done += b
    return out


def monte_carlo_critical_value(n: int, *, p: float, alpha: float = 0.05, n_mc: int = 200_000, random_state: int | np.random.Generator | None = None) -> float:
    """Monte Carlo finite-sample critical value for ``T_{n,p}``."""
    return float(np.quantile(exact_null_sample(n, p=p, n_mc=n_mc, random_state=random_state), 1.0 - alpha))


def monte_carlo_pvalue(n: int, statistic: float, *, p: float, n_mc: int = 200_000, random_state: int | np.random.Generator | None = None) -> float:
    """Monte Carlo exact-null p-value for an observed statistic."""
    vals = exact_null_sample(n, p=p, n_mc=n_mc, random_state=random_state)
    return float((np.sum(vals >= statistic) + 1.0) / (vals.size + 1.0))


def simulate_power(sampler: Callable[[np.random.Generator, tuple[int, int]], ArrayFloat], n: int, p_values: Iterable[float], critical_values: dict[float, float], *, n_mc: int = 50_000, random_state: int | np.random.Generator | None = None, block_size: int = 5_000) -> dict[float, float]:
    """Estimate powers for several ``p`` values under an alternative sampler."""
    rng = _rng(random_state)
    p_list = list(p_values)
    counts = {p: 0 for p in p_list}
    done = 0
    while done < n_mc:
        b = min(int(block_size), int(n_mc) - done)
        u = np.asarray(sampler(rng, (b, int(n))), dtype=float)
        for p in p_list:
            counts[p] += int(np.sum(lp_from_uniform_matrix(u, p) > critical_values[p]))
        done += b
    return {p: counts[p] / int(n_mc) for p in p_list}
