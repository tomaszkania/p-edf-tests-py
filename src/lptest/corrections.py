from __future__ import annotations

import math

import numpy as np

from ._asymptotic import lp_isf

# Stephens-type constants fitted on n in {20,30,50,100,200,500}
# using 200,000 exact-null replicates at each design point.
_STEPHENS_CONSTANTS: dict[tuple[float, float], tuple[float, float]] = {
    (1.0, 0.10): (0.229, -0.073),
    (1.0, 0.05): (0.220, -0.020),
    (1.0, 0.01): (0.209, 0.003),
    (1.5, 0.10): (0.203, -0.083),
    (1.5, 0.05): (0.185, 0.001),
    (1.5, 0.01): (0.136, 0.225),
    (2.0, 0.10): (0.185, -0.081),
    (2.0, 0.05): (0.169, -0.028),
    (2.0, 0.01): (0.123, 0.195),
    (3.0, 0.10): (0.169, -0.088),
    (3.0, 0.05): (0.165, -0.083),
    (3.0, 0.01): (0.093, 0.303),
    (4.0, 0.10): (0.170, -0.130),
    (4.0, 0.05): (0.155, -0.059),
    (4.0, 0.01): (0.089, 0.310),
    (math.inf, 0.10): (0.166, -0.130),
    (math.inf, 0.05): (0.157, -0.083),
    (math.inf, 0.01): (0.085, 0.322),
}


def _normalise_p(p: float) -> float:
    return math.inf if np.isinf(p) else float(p)


def stephens_correction(p: float, alpha: float) -> tuple[float, float]:
    """Return fitted Stephens-type constants ``(a, b)``.

    Parameters
    ----------
    p : float
        Norm index. Supported values are ``1, 1.5, 2, 3, 4, np.inf``.
    alpha : float
        Supported levels are ``0.10, 0.05, 0.01``.

    Returns
    -------
    tuple of float
        Constants ``(a, b)`` for the correction
        ``sqrt(n) + a + b / sqrt(n)``.
    """
    key = (_normalise_p(p), float(alpha))
    if key not in _STEPHENS_CONSTANTS:
        raise ValueError("supported p values are 1, 1.5, 2, 3, 4, np.inf and alpha values are 0.10, 0.05, 0.01")
    return _STEPHENS_CONSTANTS[key]


def stephens_critical_value(n: int, p: float, alpha: float) -> float:
    """Finite-sample critical value from the fitted Stephens-type correction."""
    if n <= 0:
        raise ValueError("n must be positive")
    a, b = stephens_correction(p, alpha)
    root_n = math.sqrt(float(n))
    return float(lp_isf(alpha, p) / (root_n + a + b / root_n))


def stephens_reject(statistic: float, n: int, p: float, alpha: float) -> bool:
    """Return whether an observed unscaled statistic exceeds the correction."""
    return float(statistic) > stephens_critical_value(n, p, alpha)
