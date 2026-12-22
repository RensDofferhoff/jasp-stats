# `jasp-stats` — Shared R-Parity Frequentist Statistical Primitives

`jasp-stats` (`python/packages/jasp-stats`) is the lightweight Python-only sibling to `jasp-bayes` for shared R-parity frequentist helpers across NEO JASP Python modules.

## Layered Split (`python/packages/`)

- **`jasp-sdk`**: Wire protocol, options, `@jasp.step` caching, D11 tokens, Arrow IO, tables & nodes.
- **`jasp-graphs`**: Vega-Lite v6 chart builders, `pretty_breaks`, `histogram_bin_edges`, `gaussian_kde`, and BF visual symbols.
- **`jasp-bayes`**: Shared Bayesian workflows (`jaspbayes_rs` wrappers, BMA, sequential/robustness, HPD intervals, Westfall post-hoc).
- **`jasp-stats`**: Pure NumPy/SciPy R-parity frequentist helpers (zero UI/SDK coupling):
  - `quantiles`: `r_quantile` (Hyndman & Fan types 1–9), `r_quantile_scalar`, `ordinal_quantile`, `ordinal_quantile_type`, `bw_nrd0`.
  - `normality`: `shapiro_wilk`, `shapiro_wilk_safe`, `shapiro_francia`, `multivariate_shapiro`, `royston_test`.
  - `inference`: `vovk_sellke_mpr`, `p_adjust` (`none`, `bonferroni`, `holm`, `hochberg`, `hommel`, `bh`/`fdr`), `t_ci`, `z_ci`.
  - `effect_size`: `hedges_j`, `cohen_d_se_approx`, `noncentral_t_ci_for_d`, `rank_biserial_se_and_ci`.

> R NG modules do not need a matching package because R ships `base::pretty()`, `stats::quantile()`, `stats::shapiro.test()`, `stats::p.adjust()`, and `stats::bw.nrd0()` natively.
