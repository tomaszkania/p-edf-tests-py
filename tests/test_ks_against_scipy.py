from __future__ import annotations

import numpy as np
from scipy import stats

from lptest import edf_deviations, lp_test


def test_ks_statistic_matches_scipy_kstest_uniform() -> None:
    sample = np.random.default_rng(12345).random(80)
    ours = lp_test(sample, "uniform", p=np.inf, method="asymp")
    scipy_res = stats.kstest(sample, "uniform", method="asymp")
    assert np.isclose(ours.statistic, scipy_res.statistic, atol=1e-15)


def test_ks_statistic_matches_scipy_ks_1samp_normal() -> None:
    sample = np.random.default_rng(9876).normal(loc=0.2, scale=1.3, size=120)
    ours = lp_test(sample, stats.norm.cdf, p=np.inf, method="asymp")
    scipy_res = stats.ks_1samp(sample, stats.norm.cdf, method="asymp")
    assert np.isclose(ours.statistic, scipy_res.statistic, atol=1e-15)


def test_ks_asymptotic_pvalue_matches_kstwobign() -> None:
    sample = np.random.default_rng(456).random(60)
    ours = lp_test(sample, "uniform", p=np.inf, method="asymp")
    expected = stats.kstwobign.sf(np.sqrt(ours.n) * ours.statistic)
    assert np.isclose(ours.pvalue, expected, rtol=1e-14, atol=1e-14)


def test_one_sided_components_match_scipy_sign_convention() -> None:
    sample = np.random.default_rng(7).random(50)
    d_plus, d_minus = edf_deviations(sample, "uniform")
    greater = stats.kstest(sample, "uniform", alternative="greater", method="asymp")
    less = stats.kstest(sample, "uniform", alternative="less", method="asymp")
    assert np.isclose(d_plus, greater.statistic, atol=1e-15)
    assert np.isclose(d_minus, less.statistic, atol=1e-15)
