"""Shared R-parity frequentist statistical primitives for NEO JASP Python modules.

Clean layered split across `python/packages/`:
- `jasp-sdk`: wire protocol, options, `@jasp.step` caching, D11 encoding, Arrow IO, tables/nodes.
- `jasp-graphs`: Vega-Lite v6 chart builders, `pretty_breaks`, `histogram_bin_edges`, `gaussian_kde`, BF symbols.
- `jasp-bayes`: shared Bayesian workflows (`jaspbayes_rs` wrappers, BMA, sequential/robustness, HPD).
- `jasp-stats`: pure NumPy/SciPy R-parity frequentist helpers (`r_quantile`, normality tests,
  `vovk_sellke_mpr`, `p_adjust`, `t_ci`/`z_ci`, and effect-size SE/CI helpers).
"""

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
    multivariate_shapiro,
    royston_test,
    shapiro_francia,
    shapiro_wilk,
    shapiro_wilk_safe,
)
from .quantiles import (
    QuantileType,
    bw_nrd0,
    ordinal_quantile,
    ordinal_quantile_type,
    r_quantile,
    r_quantile_scalar,
)

__all__ = [
    "Alternative",
    "QuantileType",
    "bw_nrd0",
    "cohen_d_se_approx",
    "hedges_j",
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
    "t_ci",
    "vovk_sellke_mpr",
    "z_ci",
]
