from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

ArrayFloat = NDArray[np.float64]


def beta_sampler(a: float, b: float):
    """Return a sampler for a Beta alternative on the uniform scale."""
    def sample(rng: np.random.Generator, shape: tuple[int, int]) -> ArrayFloat:
        return rng.beta(a, b, size=shape)
    return sample


def beta_mixture_sampler(weight: float, a1: float, b1: float, a2: float, b2: float):
    """Return a sampler for a two-component Beta mixture."""
    def sample(rng: np.random.Generator, shape: tuple[int, int]) -> ArrayFloat:
        mask = rng.random(shape) < weight
        u = np.empty(shape, dtype=float)
        u[mask] = rng.beta(a1, b1, size=int(mask.sum()))
        u[~mask] = rng.beta(a2, b2, size=int((~mask).sum()))
        return u
    return sample


def piecewise_linear_cdf_sampler(knots: ArrayFloat, cdf_values: ArrayFloat):
    """Return a sampler from a piecewise-linear CDF on ``[0, 1]``."""
    knots = np.asarray(knots, dtype=float)
    cdf_values = np.asarray(cdf_values, dtype=float)
    if np.any(np.diff(knots) <= 0.0) or np.any(np.diff(cdf_values) < -1e-12):
        raise ValueError("invalid knots or cdf_values")
    def sample(rng: np.random.Generator, shape: tuple[int, int]) -> ArrayFloat:
        return np.interp(rng.random(shape), cdf_values, knots)
    return sample


def asymmetric_p2_sampler(strength: float = 0.189154):
    """Alternative designed so that ``p=2`` beats both endpoints at ``n=50``."""
    knots = np.array([0.0, 0.65, 0.90, 1.0], dtype=float)
    h = np.array([0.0, 1.0, -0.02, 0.0], dtype=float)
    return piecewise_linear_cdf_sampler(knots, knots + strength * h)


def normal_pits(x: ArrayFloat, *, fit: bool = True, loc: float | None = None, scale: float | None = None) -> ArrayFloat:
    """Transform observations to PITs under a normal model."""
    x = np.asarray(x, dtype=float)
    if fit:
        loc = float(np.mean(x))
        scale = float(np.std(x, ddof=1))
    if loc is None or scale is None or scale <= 0:
        raise ValueError("valid loc and positive scale are required")
    return stats.norm.cdf(x, loc=loc, scale=scale)
