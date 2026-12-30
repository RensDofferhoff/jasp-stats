"""Shared R-parity frequentist statistical library for NEO JASP Python modules.

Clean layered split across `python/packages/`:
- `jasp-sdk`: wire protocol, options, `@jasp.step` caching, D11 encoding, Arrow IO, tables/nodes.
- `jasp-graphs`: Vega-Lite v6 chart builders, `pretty_breaks`, `histogram_bin_edges`, `gaussian_kde`, BF symbols.
- `jasp-bayes`: shared Bayesian workflows (`jaspbayes_rs` wrappers, BMA, sequential/robustness, HPD).
- `jasp-stats`: pure NumPy/SciPy R-parity frequentist library (ZERO dependency on `polars`,
  `altair`, `pydantic`, or `jasp-sdk`):
  - Eager lightweight core: `quantiles`, `normality`, `inference`, `effect_size`.
  - Lazy Tier 1 & Tier 2 engines (loaded on first access via `__getattr__`):
    `moments`, `nonparametric`, `correlations`, `timeseries`, `prophet`, `design`,
    `glm`, `lmm`, `resampling`, `posthoc`.
"""

from __future__ import annotations

import importlib
from typing import Any

from .effect_size import (
    cohen_d_se_approx,
    hedges_j,
    noncentral_t_ci_for_d,
    rank_biserial_se_and_ci,
)
from .inference import (
    Alternative,
    p_adjust,
    t_ci,
    vovk_sellke_mpr,
    z_ci,
)
from .normality import (
    ad_norm_test,
    composite_ad_test,
    composite_cvm_test,
    cvm_norm_test,
    energy_normality_test,
    lilliefors_test,
    mardia_test,
    multivariate_shapiro,
    royston_test,
    shapiro_francia,
    shapiro_wilk,
    shapiro_wilk_safe,
    simple_ad_test_from_u,
    simple_cvm_test_from_u,
)
from .quantiles import (
    QuantileType,
    bw_nrd0,
    ordinal_quantile,
    ordinal_quantile_type,
    r_quantile,
    r_quantile_scalar,
)

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "moments",
        "nonparametric",
        "correlations",
        "timeseries",
        "prophet",
        "design",
        "glm",
        "lmm",
        "resampling",
        "posthoc",
    }
)

_LAZY_EXPORTS: dict[str, str] = {
    # moments
    "safe_mean": "moments",
    "safe_std": "moments",
    "safe_var": "moments",
    "safe_mean_and_std": "moments",
    "safe_scale_vec": "moments",
    "safe_cov_pair": "moments",
    "cov2cor": "moments",
    # nonparametric
    "hodges_lehmann_one_sample": "nonparametric",
    "hodges_lehmann_two_sample": "nonparametric",
    "wilcoxon_signed_rank_test": "nonparametric",
    "mann_whitney_u_test": "nonparametric",
    "mann_whitney_rank_biserial": "nonparametric",
    "LeveneResult": "nonparametric",
    "levene_test": "nonparametric",
    # correlations
    "CorrelationMethod": "correlations",
    "PartialCorrResult": "correlations",
    "safe_corrcoef_pair": "correlations",
    "safe_corrcoef_matrix": "correlations",
    "concordance_vector": "correlations",
    "spearman_p_value": "correlations",
    "correlation_ci": "correlations",
    "residualize_pair": "correlations",
    "partial_corr_one": "correlations",
    # timeseries
    "loess_eval_weights": "timeseries",
    "loess_1d": "timeseries",
    "fit_smoother_1d": "timeseries",
    "complete_series": "timeseries",
    "compute_sample_acf": "timeseries",
    "compute_sample_pacf": "timeseries",
    "compute_acf_bartlett_bounds": "timeseries",
    "compute_acf_pacf": "timeseries",
    "sample_acf": "timeseries",
    "sample_pacf": "timeseries",
    "acf_bartlett_bounds": "timeseries",
    "na_interpolation": "timeseries",
    "lag_matrix": "timeseries",
    # prophet
    "UNIT_TO_SECONDS": "prophet",
    "UNIT_TO_DAYS": "prophet",
    "make_period_steps": "prophet",
    "make_range_sequence": "prophet",
    "SeasonalityConfig": "prophet",
    "SeasonalitySpec": "prophet",
    "RegressorConfig": "prophet",
    "RegressorSpec": "prophet",
    "ProphetModel": "prophet",
    "auto_seasonalities": "prophet",
    "fourier_series": "prophet",
    "build_feature_matrix": "prophet",
    "changepoint_matrix": "prophet",
    "piecewise_linear": "prophet",
    "piecewise_logistic": "prophet",
    "linear_growth_init": "prophet",
    "logistic_growth_init": "prophet",
    "summarize_mcmc_parameter": "prophet",
    "fit_prophet": "prophet",
    "fit_prophet_map": "prophet",
    "predict_prophet": "prophet",
    "predict_prophet_samples": "prophet",
    "generate_cutoffs": "prophet",
    "cross_validation": "prophet",
    "performance_metrics": "prophet",
    # design
    "ContrastScheme": "design",
    "DesignMatrixResult": "design",
    "sum_contrast_matrix": "design",
    "helmert_contrast_matrix": "design",
    "poly_contrast_matrix": "design",
    "contrast_matrix": "design",
    "build_contrast_matrix": "design",
    "build_design_matrix": "design",
    "qr_independent_cols": "design",
    "parse_custom_contrasts": "design",
    # glm
    "GlmFamily": "glm",
    "GlmLink": "glm",
    "GlmIrlsResult": "glm",
    "PolrResult": "glm",
    "normalize_family": "glm",
    "normalize_link": "glm",
    "default_link": "glm",
    "link_fun": "glm",
    "link_inv": "glm",
    "dmu_deta": "glm",
    "variance_fun": "glm",
    "unit_deviance": "glm",
    "deviance_resid": "glm",
    "fit_glm_irls": "glm",
    "fit_polr": "glm",
    # lmm
    "RandomEffectBlock": "lmm",
    "LmmCrossProducts": "lmm",
    "ProfiledLmmEval": "lmm",
    "LmmFitResult": "lmm",
    "precompute_lmm_cross": "lmm",
    "eval_profiled": "lmm",
    "fit_lmm": "lmm",
    "satterthwaite_contrast": "lmm",
    "satterthwaite_1d_dfs": "lmm",
    "kenward_roger_vcov": "lmm",
    "kenward_roger_contrast": "lmm",
    "kenward_roger_1d_dfs": "lmm",
    # resampling
    "BootstrapMethod": "resampling",
    "BootstrapCiResult": "resampling",
    "boot_norm_inter": "resampling",
    "bca_ci_from_samples": "resampling",
    "bca_bootstrap_pval": "resampling",
    "bootstrap_ci": "resampling",
    # posthoc
    "PairwiseComparison": "posthoc",
    "PostHocResult": "posthoc",
    "tukey_hsd": "posthoc",
    "games_howell": "posthoc",
    "dunnett_two_sided_p_and_crit": "posthoc",
    "dunnett_test": "posthoc",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    submod_name = _LAZY_EXPORTS.get(name)
    if submod_name is not None:
        mod = importlib.import_module(f".{submod_name}", __name__)
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    # Eager core exports
    "Alternative",
    "QuantileType",
    "ad_norm_test",
    "bw_nrd0",
    "cohen_d_se_approx",
    "composite_ad_test",
    "composite_cvm_test",
    "cvm_norm_test",
    "energy_normality_test",
    "hedges_j",
    "lilliefors_test",
    "mardia_test",
    "multivariate_shapiro",
    "noncentral_t_ci_for_d",
    "ordinal_quantile",
    "ordinal_quantile_type",
    "p_adjust",
    "r_quantile",
    "r_quantile_scalar",
    "rank_biserial_se_and_ci",
    "royston_test",
    "shapiro_francia",
    "shapiro_wilk",
    "shapiro_wilk_safe",
    "simple_ad_test_from_u",
    "simple_cvm_test_from_u",
    "t_ci",
    "vovk_sellke_mpr",
    "z_ci",
    # Lazy submodules
    *sorted(_LAZY_SUBMODULES),
    # Lazy engine & helper exports
    *sorted(_LAZY_EXPORTS),
]
