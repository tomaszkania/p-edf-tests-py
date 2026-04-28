from __future__ import annotations

import numpy as np

from lptest import kuiper_cdf, lp_cdf, lp_statistic_from_uniform


def test_l1_l2_linf_aggregation() -> None:
    sample = np.array([0.05, 0.25, 0.75, 0.95])
    stat_1, d_plus, d_minus = lp_statistic_from_uniform(sample, p=1)
    stat_2, _, _ = lp_statistic_from_uniform(sample, p=2)
    stat_inf, _, _ = lp_statistic_from_uniform(sample, p=np.inf)
    assert np.isclose(stat_1, d_plus + d_minus)
    assert np.isclose(stat_2, np.hypot(d_plus, d_minus))
    assert np.isclose(stat_inf, max(d_plus, d_minus))


def test_endpoint_cdf_values_are_plausible() -> None:
    assert np.isclose(lp_cdf(1.3581015157406195, np.inf), 0.95, atol=5e-4)
    assert np.isclose(kuiper_cdf(1.7473), 0.95, atol=5e-3)


def test_generic_cdf_is_monotone_near_critical_region() -> None:
    c1 = lp_cdf(1.30, 2.0, n_nodes=96, m_max=32)
    c2 = lp_cdf(1.45, 2.0, n_nodes=96, m_max=32)
    assert 0.0 <= c1 <= c2 <= 1.0


def test_reflection_sf_matches_spectral_in_overlap_region() -> None:
    from lptest import lp_sf, lp_sf_reflection

    sf_ref = lp_sf_reflection(1.5, 2.0, n_nodes=128, k_max=16)
    sf_spec = lp_sf(1.5, 2.0, method="spectral", n_nodes=128, m_max=96)
    assert np.isclose(sf_ref, sf_spec, rtol=1e-6, atol=1e-8)


def test_generic_auto_sf_uses_stable_reflection_tail() -> None:
    from lptest import lp_sf

    sf = lp_sf(3.0, 2.0, n_nodes=128, k_max=16)
    assert 0.0 < sf < 1e-6


def test_kuiper_sf_uses_upper_tail_series() -> None:
    from lptest import kuiper_sf

    sf = kuiper_sf(2.5)
    assert 0.0 < sf < 1e-3

def test_stephens_corrections_grid() -> None:
    from lptest import stephens_correction, stephens_critical_value

    a, b = stephens_correction(2.0, 0.05)
    assert np.isclose(a, 0.169)
    assert np.isclose(b, -0.028)
    assert stephens_critical_value(50, 2.0, 0.05) > 0.0
