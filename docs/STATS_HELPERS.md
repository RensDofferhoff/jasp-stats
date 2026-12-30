# `jasp-stats` — Canonical R-Parity Pure NumPy/SciPy Frequentist Library

`jasp-stats` (`python/packages/jasp-stats`) is NEO JASP's shared pure NumPy/SciPy frequentist statistical library (zero dependency on `polars`, `altair`, `pydantic`, or `jasp-sdk`).

## Layered Split (`python/packages/`)

- **`jasp-sdk`**: Wire protocol, options, `@jasp.step` caching, D11 tokens, Arrow IO, tables & nodes.
- **`jasp-graphs`**: Vega-Lite v6 chart builders, `pretty_breaks`, `histogram_bin_edges`, `gaussian_kde`, and BF visual symbols.
- **`jasp-bayes`**: Shared Bayesian workflows (`jaspbayes_rs` wrappers, BMA, sequential/robustness, HPD intervals, Westfall post-hoc).
- **`jasp-stats`**: Pure NumPy/SciPy R-parity frequentist primitives & modeling engines (zero UI/SDK coupling).

## Cold-Start & Lazy Loading

`import jasp_stats` eagerly exports only the lightweight core (`quantiles`, `normality`, `inference`, `effect_size`) and defers `scipy` imports inside functions. All heavy Tier 1 and Tier 2 submodules (`moments`, `nonparametric`, `correlations`, `timeseries`, `prophet`, `design`, `glm`, `lmm`, `resampling`, `posthoc`) are lazily loaded on first access via PEP 562 `__getattr__`, so both:

```python
import jasp_stats
res = jasp_stats.fit_glm_irls(X, y, family="binomial")
```

and:

```python
from jasp_stats.glm import fit_glm_irls
```

work cleanly with zero startup penalty for unused submodules.

---

## Submodule Reference

### Core Eager Submodules

#### `jasp_stats.quantiles`
- `QuantileType` (`Literal[1..9]`)
- `r_quantile(values, probs, *, qtype=7)` — Hyndman & Fan types 1–9 matching R `stats::quantile`
- `r_quantile_scalar(values, p, *, qtype=7)`
- `ordinal_quantile(ranks, levels, probs, *, qtype=7)` & `ordinal_quantile_type(qtype)`
- `bw_nrd0(values)` — Silverman KDE bandwidth matching R `stats::bw.nrd0`

#### `jasp_stats.normality`
- `shapiro_wilk(values, *, drop_nonfinite=False)` & `shapiro_wilk_safe(values)` — R `stats::shapiro.test`
- `shapiro_francia(values)` — R `nortest::sf.test`
- `lilliefors_test(x)` — R `nortest::lillie.test`
- `cvm_norm_test(x, *, mu_est=None, sd_est=None)` — R `nortest::cvm.test` (`n > 7`) / `goftest::cvm.test` (`n <= 7`)
- `ad_norm_test(x, *, mu_est=None, sd_est=None)` — R `nortest::ad.test` (`n > 7`) / `goftest::ad.test` (`n <= 7`)
- `simple_cvm_test_from_u(u)`, `simple_ad_test_from_u(u)`, `composite_cvm_test(x, cdf_fn, *, seed=1)`, `composite_ad_test(x, cdf_fn, *, seed=1)` — `goftest` simple & Braun (1980) composite tests
- `multivariate_shapiro(mat)` — Villasenor-Alva & Gonzalez-Estrada (2009) `mvShapiroTest`
- `royston_test(mat)` — Royston (1995) `MVN::mvn(..., mvnTest='royston')`
- `mardia_test(mat)` — Mardia multivariate skewness & kurtosis (`skew`, `skew_stat`, `skew_p`, `kurt`, `kurt_stat`, `kurt_p`)
- `energy_normality_test(mat, B=199, *, seed=1, check_cancelled=None)` — Szekely-Rizzo `energy::mvnorm.etest`

#### `jasp_stats.inference`
- `Alternative` (`Literal["two-sided", "greater", "less"]`)
- `vovk_sellke_mpr(p)`
- `p_adjust(pvals, method="holm")` — `none`, `bonferroni`, `holm`, `hochberg`, `hommel`, `bh`/`fdr`
- `t_ci(est, se, df, ci_level, alternative="two-sided")`
- `z_ci(est, se, ci_level, alternative="two-sided")`

#### `jasp_stats.effect_size`
- `hedges_j(df)`
- `cohen_d_se_approx(d, n1, n2=None)`
- `noncentral_t_ci_for_d(t_stat, df, scale_factor, ci_level, alternative="two-sided")`
- `rank_biserial_se_and_ci(r_rb, n1, n2, ci_level, alternative="two-sided")`

---

### Lazy Tier 1 & Tier 2 Submodules

#### `jasp_stats.moments`
Overflow- and underflow-safe sample moments invariant across `1e-200 .. 1e+200`:
- `safe_mean(values)`
- `safe_std(values, ddof=1)`
- `safe_var(values, ddof=1)`
- `safe_mean_and_std(values, ddof=1)`
- `safe_scale_vec(values)`
- `safe_cov_pair(x, y, ddof=1)`
- `cov2cor(cov)`

#### `jasp_stats.nonparametric`
- `hodges_lehmann_one_sample(d, ci_level=0.95, alternative="two-sided", *, exact_ties=False)`
- `hodges_lehmann_two_sample(x, y, ci_level=0.95, alternative="two-sided", *, exact_ties=False)`
- `wilcoxon_signed_rank_test(d, ci_level=0.95, alternative="two-sided", *, effect_size_ci_level=None, mask_degenerate_es_ci=False, exact_ties=False, compute_ci=True)`
- `mann_whitney_u_test(x, y, ci_level=0.95, alternative="two-sided", *, effect_size_ci_level=None, exact_ties=False, compute_ci=True)`
- `mann_whitney_rank_biserial(x, y)`
- `LeveneResult`, `levene_test(*groups, center="median", proportiontocut=0.05)` — Brown-Forsythe (`"median"`), Levene (`"mean"`), and trimmed-mean equality of variances (scale-invariant)

#### `jasp_stats.correlations`
- `CorrelationMethod`, `PartialCorrResult`
- `safe_corrcoef_pair(x, y)` & `safe_corrcoef_matrix(mat)`
- `concordance_vector(x, y, *, check_cancelled=None)`
- `spearman_p_value(rho, n, alternative="two-sided", *, has_ties=False)` — exact DP (`n <= 9`), Best & Roberts AS 89 (`10 <= n <= 1290`), Student-t fallback
- `correlation_ci(r, n, *, x=None, y=None, method="pearson", ci_level=0.95, alternative="two-sided")`
- `residualize_pair(x, y, z_mat)` & `partial_corr_one(x, y, z_mat, method="pearson", alternative="two-sided")`

#### `jasp_stats.timeseries`
- `loess_eval_weights(x, x0, q)`, `loess_1d(x, y, x_eval, *, span=0.75)`
- `fit_smoother_1d(x, y, *, method="loess", ci_level=0.95, n_grid=80, span=0.75)`
- `complete_series(y, missing_values="listwise")`
- `compute_sample_acf(y, max_lag=30)` (alias `sample_acf`), `compute_sample_pacf(y, max_lag=30)` (alias `sample_pacf`)
- `compute_acf_bartlett_bounds(r_pos, n, ci_level=0.95)` (alias `acf_bartlett_bounds`)
- `compute_acf_pacf(y, max_lag=30)`
- `na_interpolation(y, option="linear")` (`"linear"`, `"spline"`, `"stine"` Stineman 1980)
- `lag_matrix(y, n_lags)`

#### `jasp_stats.prophet`
Unified pure NumPy/SciPy Meta Prophet 1.0 (`prophet.stan`) engine:
- `UNIT_TO_SECONDS`, `UNIT_TO_DAYS`, `make_period_steps`, `make_range_sequence`
- `SeasonalityConfig` (alias `SeasonalitySpec`), `RegressorConfig` (alias `RegressorSpec`), `ProphetModel`
- `auto_seasonalities(ds_epochs, *, mode="additive", prior_scale=10.0)`
- `fourier_series`, `build_feature_matrix`, `changepoint_matrix`, `piecewise_linear`, `piecewise_logistic`, `linear_growth_init`, `logistic_growth_init`
- `fit_prophet(...)` (MAP split-variable L-BFGS-B & 4-chain Betancourt NUTS MCMC), `fit_prophet_map(...)`
- `predict_prophet(...)`, `predict_prophet_samples(...)`
- `summarize_mcmc_parameter(chains, ci_level=0.95)` (Vehtari 2021 split-rank R-hat, bulk ESS, tail ESS)
- `generate_cutoffs`, `cross_validation`, `performance_metrics`

#### `jasp_stats.design`
Pure NumPy factor coding & model matrices (zero Polars dependency, preserves explicit `factor_levels`):
- `ContrastScheme`, `DesignMatrixResult`
- `sum_contrast_matrix`, `helmert_contrast_matrix`, `poly_contrast_matrix`
- `contrast_matrix(n_levels, scheme="treatment", ref=0)` (`treatment`, `sum`, `helmert`, `poly`, `cell_means`, `sas`)
- `build_contrast_matrix(levels, contrast_type)` (Classic JASP `deviation`, `simple`, `Helmert`, `repeated`, `difference`, `polynomial`)
- `build_design_matrix(data, terms, *, factors=(), factor_levels=None, contrast="treatment", ref=0, intercept=True, display_names=None, interaction_sep=":")`
- `qr_independent_cols(X, tol=1e-7)`
- `parse_custom_contrasts(raw, eval_fn=None, *, expected_levels=None)`

#### `jasp_stats.glm`
- `GlmFamily`, `GlmLink`, `GlmIrlsResult`, `PolrResult`
- `normalize_family`, `normalize_link`, `default_link`, `link_fun`, `link_inv`, `dmu_deta`, `variance_fun`, `unit_deviance`, `deviance_resid`
- `fit_glm_irls(X, y, family="binomial", link=None, weights=None, offset=None, max_iter=50, tol=1e-10, *, has_intercept=None, check_cancelled=None)` — exact R `stats::glm.fit` parity with complete-separation detection
- `fit_polr(X, y_codes, n_levels, link="logit", weights=None, max_iter=200, *, check_cancelled=None)` — exact `MASS::polr` cumulative-link MLE (`logit`, `probit`, `cloglog`, `cauchit`) + analytic Hessian Newton-Raphson polish

#### `jasp_stats.lmm`
Pure NumPy/SciPy Bates `lme4` profiled REML/ML Cholesky LMM solver:
- `RandomEffectBlock`, `LmmCrossProducts`, `ProfiledLmmEval`, `LmmFitResult`
- `precompute_lmm_cross(X, y, blocks)`
- `eval_profiled(theta, pre, blocks, *, reml=True, need_details=False)`
- `fit_lmm(X, y, blocks, *, col_names=None, reml=True, theta_start=None, compute_satterthwaite=True, ci_level=0.95, check_identifiability=True, polish=True, check_cancelled=None)`
- `satterthwaite_contrast(fit, L)`, `satterthwaite_1d_dfs(fit, contrasts)`
- `kenward_roger_vcov(fit)`, `kenward_roger_contrast(fit, L)`, `kenward_roger_1d_dfs(fit, contrasts)`

#### `jasp_stats.resampling`
- `BootstrapMethod`, `BootstrapCiResult`
- `boot_norm_inter(t_arr, alpha)` — R `boot:::norm.inter`
- `bca_ci_from_samples(theta_hat, boot_vals, jack_vals=None, *, ci_level=0.95, method="bca")`
- `bca_bootstrap_pval(boot_vals, theta_hat, jack_vals=None, *, null_val=0.0)`
- `bootstrap_ci(data, stat_fn, n_boot=1000, ci_level=0.95, method="percentile", seed=42, *, paired=False, return_samples=False, check_cancelled=None)` — supports 1-D arrays, 2-D row matrices, paired tuples, and independent multi-group tuples with exact jackknife BCa acceleration

#### `jasp_stats.posthoc`
- `PairwiseComparison`, `PostHocResult`
- `tukey_hsd(groups, group_names=None, ci_level=0.95)` — exact Tukey-Kramer HSD via `scipy.stats.studentized_range`
- `games_howell(groups, group_names=None, ci_level=0.95)` — exact Welch-Satterthwaite df + studentized range
- `dunnett_two_sided_p_and_crit(t_vals, corr_mat, df, ci_level=0.95)` — deterministic 2D Gauss-Hermite × Gauss-Legendre quadrature
- `dunnett_test(control, treatments, *, control_name="Control", treatment_names=None, alternative="two-sided", ci_level=0.95, rng=42)` — `scipy.stats.dunnett` wrapper with scale-invariance guard and deterministic quadrature fallback

> R NG modules do not need a matching package because R ships `stats`, `MASS`, `lme4`, `nortest`, `boot`, `car`, and `emmeans` natively.
