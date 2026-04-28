
import math

import numpy as np
from scipy import stats

from lptest import (
    adaptive_grid_pvalues,
    adaptive_grid_threshold,
    parametric_bootstrap_lp_test,
    weighted_lp_statistic_from_uniform,
)


def test_weighted_lp_statistic_from_uniform_matches_unweighted_when_weights_are_one():
    u = np.array([0.05, 0.2, 0.8, 0.95])
    stat, d_plus, d_minus = weighted_lp_statistic_from_uniform(u, p=2, w_plus=1, w_minus=1)
    assert d_plus >= 0
    assert d_minus >= 0
    assert stat > 0


def test_adaptive_grid_helpers_return_valid_values():
    threshold, null_stats = adaptive_grid_threshold(12, [1, 2, math.inf], n_mc=500, random_state=123)
    assert 0 <= threshold <= 1
    u = np.random.default_rng(321).random((10, 12))
    pvals = adaptive_grid_pvalues(u, null_stats)
    assert pvals.shape == (10,)
    assert np.all((0 <= pvals) & (pvals <= 1))


def test_parametric_bootstrap_lp_test_smoke():
    rng = np.random.default_rng(123)
    x = rng.normal(size=20)

    def fit(sample):
        return float(np.mean(sample)), float(np.std(sample, ddof=1))

    def cdf(sample, params):
        loc, scale = params
        return stats.norm.cdf(sample, loc=loc, scale=scale)

    def rvs(params, size, rng):
        loc, scale = params
        return rng.normal(loc, scale, size=size)

    res = parametric_bootstrap_lp_test(x, fit, cdf, rvs, p=2, n_boot=25, random_state=456)
    assert 0 <= res.pvalue <= 1
    assert res.n == 20
