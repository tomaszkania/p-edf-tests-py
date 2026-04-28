from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

ArrayFloat = NDArray[np.float64]


def ks_cdf(x: float) -> float:
    """Kolmogorov limiting CDF."""
    return 0.0 if x <= 0 else float(stats.kstwobign.cdf(x))


def ks_sf(x: float) -> float:
    """Kolmogorov limiting survival function."""
    return 1.0 if x <= 0 else float(stats.kstwobign.sf(x))


def kuiper_cdf(x: float, *, tol: float = 1e-13, max_terms: int = 100_000) -> float:
    """Kuiper limiting CDF.

    Parameters
    ----------
    x : float
        Positive argument.
    tol : float, optional
        Truncation tolerance.
    max_terms : int, optional
        Maximum number of terms.

    Returns
    -------
    float
        ``P(M^+ + M^- <= x)`` for a Brownian bridge.
    """
    if x <= 0:
        return 0.0
    x = float(x)
    if x < 0.75:
        const = math.sqrt(2.0 * math.pi) * math.pi**2 / x**3
        total = 0.0
        for m in range(1, max_terms + 1):
            term = m * m * math.exp(-m * m * math.pi**2 / (2.0 * x * x))
            total += term
            if const * abs(term) < tol:
                break
        return min(1.0, max(0.0, const * total))
    total = 0.0
    for k in range(1, max_terms + 1):
        term = (1.0 - 4.0 * k * k * x * x) * math.exp(-2.0 * k * k * x * x)
        total += term
        if abs(2.0 * term) < tol:
            break
    return min(1.0, max(0.0, 1.0 + 2.0 * total))


def kuiper_sf(x: float, *, tol: float = 1e-13, max_terms: int = 100_000) -> float:
    """Kuiper limiting survival function.

    For moderately large ``x`` this evaluates the classical upper-tail
    theta series directly rather than subtracting the CDF from one.
    """
    if x <= 0:
        return 1.0
    x = float(x)
    if x < 0.75:
        return min(1.0, max(0.0, 1.0 - kuiper_cdf(x, tol=tol, max_terms=max_terms)))
    total = 0.0
    for k in range(1, max_terms + 1):
        term = (4.0 * k * k * x * x - 1.0) * math.exp(-2.0 * k * k * x * x)
        total += term
        if abs(2.0 * term) < tol:
            break
    return min(1.0, max(0.0, 2.0 * total))


@lru_cache(maxsize=128)
def _legendre_nodes(n_nodes: int) -> tuple[ArrayFloat, ArrayFloat]:
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    return (0.5 * (nodes + 1.0)).astype(float), (0.5 * weights).astype(float)


def _q_p(r: ArrayFloat, p: float) -> ArrayFloat:
    if p < 64:
        return (r**p + (1.0 - r) ** p) ** (1.0 / p)
    log_r = np.log(r)
    log_s = np.log1p(-r)
    m = np.maximum(log_r, log_s)
    return np.exp(m + np.log1p(np.exp(-p * np.abs(log_r - log_s))) / p)


def _auto_mmax(x: float, p: float, tol: float) -> int:
    q_star = 2.0 ** (1.0 / p - 1.0)
    c = math.pi**2 * q_star**2 / (2.0 * x * x)
    return max(8, int(math.ceil(math.sqrt(max(1.0, -math.log(tol)) / c))) + 10)


def lp_cdf(x: float, p: float, *, tol: float = 1e-11, n_nodes: int = 240, m_max: int | None = None) -> float:
    """Asymptotic CDF of the ``L_p`` statistic.

    Parameters
    ----------
    x : float
        Positive argument, usually ``sqrt(n) * T_{n,p}``.
    p : float
        Norm index. Use ``np.inf`` for KS and ``1`` for Kuiper.
    tol : float, optional
        Heuristic spectral truncation tolerance.
    n_nodes : int, optional
        Number of Gauss--Legendre nodes on ``[0, 1]``.
    m_max : int, optional
        Number of spectral terms.

    Returns
    -------
    float
        Approximation of ``P(T_p <= x)``.
    """
    if x <= 0:
        return 0.0
    if p == math.inf or np.isinf(p):
        return ks_cdf(float(x))
    if p == 1:
        return kuiper_cdf(float(x), tol=tol)
    if not p > 1:
        raise ValueError("p must be >= 1 or np.inf")
    x = float(x)
    p = float(p)
    if m_max is None:
        m_max = _auto_mmax(x, p, tol)
    r, w = _legendre_nodes(int(n_nodes))
    q = _q_p(r, p)
    base = r ** (p - 1.0) * q ** (1.0 - p)
    m = np.arange(1, int(m_max) + 1, dtype=float)[:, None]
    rr = r[None, :]
    qq = q[None, :]
    arg = math.pi * m * rr
    exp_arg = -m * m * math.pi**2 * qq * qq / (2.0 * x * x)
    bracket = ((m * m * math.pi**2 * qq * qq / (x * x)) - 1.0) * np.sin(arg) ** 2
    bracket -= math.pi * m * rr * np.sin(2.0 * arg)
    total = (2.0 * math.sqrt(2.0 * math.pi) / x) * np.sum(w[None, :] * base[None, :] * np.exp(exp_arg) * bracket)
    return min(1.0, max(0.0, float(total)))




def _auto_kmax_reflection(x: float, tol: float) -> int:
    """Heuristic truncation for the reflection-principle tail series."""
    if x <= 0:
        return 8
    return max(6, int(math.ceil(math.sqrt(max(1.0, -math.log(tol)) / (2.0 * x * x)))) + 6)


def lp_sf_reflection(
    x: float,
    p: float,
    *,
    tol: float = 1e-12,
    n_nodes: int = 240,
    k_max: int | None = None,
) -> float:
    """Reflection-principle survival probability for generic finite ``p``.

    This implements the large-``x`` upper-tail representation from the paper.
    It avoids subtracting a CDF value close to one.  For small ``x`` the
    spectral CDF is usually more efficient.

    Parameters
    ----------
    x : float
        Positive argument.
    p : float
        Finite norm index with ``p > 1``.
    tol : float, optional
        Heuristic truncation tolerance.
    n_nodes : int, optional
        Number of Gauss--Legendre nodes on ``[0, 1]``.
    k_max : int, optional
        Reflection-series truncation half-width.

    Returns
    -------
    float
        Approximation of ``P(T_p > x)``.
    """
    if x <= 0:
        return 1.0
    if p == math.inf or np.isinf(p):
        return ks_sf(float(x))
    if p == 1:
        return kuiper_sf(float(x), tol=tol)
    if not p > 1:
        raise ValueError("p must be >= 1 or np.inf")
    x = float(x)
    p = float(p)
    if k_max is None:
        k_max = _auto_kmax_reflection(x, tol)
    r, w = _legendre_nodes(int(n_nodes))
    q = _q_p(r, p)
    k = np.arange(-int(k_max), int(k_max) + 1, dtype=float)[:, None]
    rr = r[None, :]
    qq = q[None, :]
    first = np.sum(k * k * np.exp(-2.0 * x * x * k * k / (qq * qq)), axis=0)
    second_terms = (k + 1.0) * (k + 1.0 - rr) * np.exp(
        -2.0 * x * x * (k + 1.0 - rr) ** 2 / (qq * qq)
    )
    second_terms[k[:, 0] == 0.0, :] = 0.0
    second = np.sum(second_terms, axis=0)
    integrand = 4.0 * x * x * r ** (p - 1.0) * q ** (-p - 2.0) * (first - second)
    tail = math.exp(-2.0 * x * x) + float(np.sum(w * integrand))
    return min(1.0, max(0.0, tail))
def lp_sf(
    x: float,
    p: float,
    *,
    method: str = "auto",
    tail_switch: float = 1.5,
    warn_tail: bool = False,
    **kwargs: object,
) -> float:
    """Asymptotic survival probability.

    Parameters
    ----------
    x : float
        Positive argument.
    p : float
        Norm index. Use ``np.inf`` for KS and ``1`` for Kuiper.
    method : {'auto', 'spectral', 'reflection'}, optional
        Numerical representation.  ``'auto'`` uses the reflection-principle
        tail for generic finite ``p`` when ``x >= tail_switch``.
    tail_switch : float, optional
        Switch point used by ``method='auto'``.
    warn_tail : bool, optional
        Retained for backwards compatibility.  If true and ``method='spectral'``
        returns a CDF close to one, issue a precision warning.
    **kwargs : object
        Passed to :func:`lp_cdf` or :func:`lp_sf_reflection`.

    Returns
    -------
    float
        Approximation of ``P(T_p > x)``.
    """
    if x <= 0:
        return 1.0
    if p == math.inf or np.isinf(p):
        return ks_sf(float(x))
    if p == 1:
        tol = float(kwargs.get("tol", 1e-13))
        max_terms = int(kwargs.get("max_terms", 100_000))
        return kuiper_sf(float(x), tol=tol, max_terms=max_terms)
    method_normalised = method.lower().replace("-", "_")
    if method_normalised == "auto":
        method_normalised = "reflection" if float(x) >= tail_switch else "spectral"
    if method_normalised == "reflection":
        allowed = {"tol", "n_nodes", "k_max"}
        return lp_sf_reflection(x, p, **{k: v for k, v in kwargs.items() if k in allowed})
    if method_normalised != "spectral":
        raise ValueError("method must be 'auto', 'spectral', or 'reflection'")
    cdf = lp_cdf(x, p, **kwargs)
    if warn_tail and cdf > 0.999999:
        warnings.warn(
            "spectral survival probability is computed as 1 - lp_cdf; "
            "use method='reflection' for large x to avoid cancellation.",
            UserWarning,
            stacklevel=2,
        )
    return min(1.0, max(0.0, 1.0 - cdf))


def lp_pvalue(z: float, p: float, **kwargs: object) -> float:
    """Asymptotic p-value for an observed scaled statistic."""
    return lp_sf(z, p, **kwargs)


def lp_isf(alpha: float, p: float, **kwargs: object) -> float:
    """Asymptotic upper critical value."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if p == math.inf or np.isinf(p):
        return float(stats.kstwobign.isf(alpha))
    target = 1.0 - alpha
    def f(x: float) -> float:
        return lp_cdf(x, p, **kwargs) - target
    lo, hi = 1e-8, 1.0
    while f(hi) < 0:
        hi *= 1.5
    return float(optimize.brentq(f, lo, hi, xtol=1e-10, rtol=1e-10))
