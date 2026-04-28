"""SciPy-like implementation of L_p EDF tests."""
from ._asymptotic import ks_cdf, ks_sf, kuiper_cdf, kuiper_sf, lp_cdf, lp_isf, lp_pvalue, lp_sf, lp_sf_reflection
from ._core import LPTestResult, ParametricBootstrapLPTestResult, edf_deviations, edf_deviations_from_uniform, lp_statistic, lp_statistic_from_uniform, lp_test, parametric_bootstrap_lp_test, transform_sample, weighted_lp_statistic, weighted_lp_statistic_from_uniform
from .corrections import stephens_correction, stephens_critical_value, stephens_reject
from ._simulation import adaptive_grid_pvalues, adaptive_grid_threshold, exact_null_sample, monte_carlo_critical_value, monte_carlo_pvalue, simulate_power, weighted_lp_from_uniform_matrix
from .datasets import angles_degrees_from_circular_dataset, circular_uniforms_from_degrees, fetch_circular_dataset

__all__ = [
    "LPTestResult", "ParametricBootstrapLPTestResult", "angles_degrees_from_circular_dataset", "circular_uniforms_from_degrees", "fetch_circular_dataset", "edf_deviations", "edf_deviations_from_uniform", "exact_null_sample",
    "ks_cdf", "ks_sf", "kuiper_cdf", "kuiper_sf", "lp_cdf", "lp_isf", "lp_pvalue",
    "lp_sf", "lp_sf_reflection", "lp_statistic", "parametric_bootstrap_lp_test", "lp_statistic_from_uniform", "lp_test", "monte_carlo_critical_value",
    "monte_carlo_pvalue", "simulate_power", "weighted_lp_statistic", "weighted_lp_statistic_from_uniform", "weighted_lp_from_uniform_matrix", "adaptive_grid_threshold", "adaptive_grid_pvalues", "stephens_correction", "stephens_critical_value", "stephens_reject", "transform_sample",
]
