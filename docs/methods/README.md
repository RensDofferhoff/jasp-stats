# `jasp-stats` — Classical & Frequentist Methods & Formulas Manual

> **Living mathematical specification for the NEO JASP pure-NumPy/SciPy frequentist statistical engine (`jasp-stats`), covering 100 code-grounded numbered equations across 3 Tier 1 engine chapters and linking the complete Tier 2 Classical Methods Card directory across 26 NEO Python module repositories.**

Inspired by the [Minitab Methods and Formulas](https://support.minitab.com/) and [Stan Functions Reference](https://mc-stan.org/docs/functions-reference/) standards — and mirroring the companion Bayesian manual in [`jaspBayesCore/docs/methods/README.md`](../../../../../tmp/jaspbayes-rs/docs/methods/README.md) — every frequentist primitive, estimator, test statistic, optimization routine, and numerical safeguard in `jasp-stats` is documented directly from source code with explicit equations, edge-case fallbacks, and quantified differences relative to reference CRAN R packages (`stats`, `MASS`, `lme4`, `lmerTest`, `pbkrtest`, `nortest`, `goftest`, `mvShapiroTest`, `MVN`, `energy`, `car`, `ppcor`, `emmeans`, `multcomp`, `boot`, `boot.pval`, `imputeTS`, `stinepack`, `prophet`, `rstan`).

---

## Two-Tier Documentation Architecture

To eliminate duplication across analyses while keeping every mathematical formula immediately auditable against source code, JASP documentation is organized into two complementary tiers:

| Tier | Location | Scope | Audience |
|---|---|---|---|
| **Tier 1: Engine Mathematical Reference** | `jasp-stats/docs/methods/` *(this directory, 3 chapters, 100 equations)* | Core frequentist algorithms shared across modules: extreme-scale moments, Hyndman & Fan quantiles, univariate/multivariate normality, inference & effect sizes, exact/asymptotic nonparametric rank tests, correlations & partial correlations, post-hoc tests (Tukey, Games–Howell, Dunnett 2D quadrature), BCa bootstrap resampling, R-parity design matrices, damped IRLS GLMs & `MASS::polr`, Bates `lme4` profiled REML/ML LMMs (Satterthwaite & Kenward–Roger), LOESS / ACF / PACF / Stineman imputation, and Meta Prophet 1.0 (MAP + NUTS). | Statistical reviewers, core engine authors, external auditors. |
| **Tier 2: Module Analysis Cards** | `python/modules/jasp-<module>/docs/methods/<Analysis>.md` *(51 cards across 26 classical & mixed module repos)* | Per-analysis Methods Cards mapping QML options, defaults, preprocessing & missing-value guardrails, factor-level preservation, module-specific estimators, output tables/footnotes, and differences vs. named CRAN R packages and JASP R modules onto Tier 1 equations. | JASP module authors, applied researchers, UI/QA reviewers. |

*For Bayesian model families, priors, marginal likelihoods, quadrature/MCMC algorithms, and Bayesian module cards, see the companion Rust engine manual in [`jaspBayesCore/docs/methods/README.md`](../../../../../tmp/jaspbayes-rs/docs/methods/README.md).*

---

## Automated CI Linting & Coverage Verification

[`check_classical_methods.py`](check_classical_methods.py) enforces two automated CI guarantees across all classical Tier 1 chapters and module Methods Cards:

1. **GitHub Flavored Markdown + MathJax safety & terminology hygiene:**
   Verifies fenced `math` display blocks (no raw double-dollar delimiters), enforces `\mathrm{...}` over MathJax-banned operator macros, prevents GFM-unsafe backslash-punctuation or asterisks inside inline math delimiters, blocks hyphens directly attached to math delimiters, prevents unescaped underscores inside text macros and raw pipes inside table math, and rejects vague legacy labels in favor of exact CRAN R package and JASP R module names.
2. **Complete `MODULE.analyses` coverage (`--check-coverage`):**
   Imports every non-demo module in `python/modules/` (excluding `jasp-data-demo` and `jasp-types-showcase`) and confirms that every registered analysis ID in `MODULE.analyses` is documented in backticks inside at least one `docs/methods/*.md` card in that module.

### Quick Verification Commands

```bash
# 1. Lint only Tier 1 jasp-stats chapters & index
python3 python/packages/jasp-stats/docs/methods/check_classical_methods.py --stats-only

# 2. Lint all Tier 1 jasp-stats chapters + all Tier 2 module Methods Cards
python3 python/packages/jasp-stats/docs/methods/check_classical_methods.py

# 3. Full lint + verify 100% MODULE.analyses coverage across all non-demo modules
python/.venv/bin/python python/packages/jasp-stats/docs/methods/check_classical_methods.py --check-coverage

# 4. Run the jasp-stats unit & R-parity test suite
cd python && .venv/bin/pytest -q packages/jasp-stats/tests
```

---

## Tier 1 — `jasp-stats` Engine Chapters

| Chapter | Submodules Covered | Scope & Key Algorithms | Reference R Packages | Equations | Review Status |
|---|---|---|---|---:|---|
| [01 — Foundations: Moments, Quantiles, Normality, Inference & Effect Sizes](01-foundations-moments-quantiles-normality.md) | `moments.py`, `quantiles.py`, `normality.py`, `inference.py`, `effect_size.py` | Extreme-scale moments ($10^{\pm 200}$), Hyndman & Fan Types 1–9 + ordinal quantiles, Silverman `bw_nrd0`, Shapiro–Wilk, Shapiro–Francia, Lilliefors (Dallal–Wilkinson), Cramér–von Mises & Anderson–Darling (simple, composite normal, Braun 1980), Multivariate Shapiro–Wilk, Royston, Mardia, Székely–Rizzo Energy, Vovk–Sellke MPR, `p_adjust` (Bonferroni/Holm/Hochberg/Hommel/BH), Student $t$ & normal CIs, Hedges' $J$, Cohen's $d$ SE, exact noncentral $t$ CI, rank-biserial SE & Fisher $z$ CI | `stats`, `nortest`, `goftest`, `mvShapiroTest`, `MVN`, `energy`, `jaspTTests`, `jaspDescriptives` | 32 (`(1.1)`–`(1.32)`) | Pending statistical review |
| [02 — Nonparametric Tests, Correlations, Post-Hoc Comparisons & Resampling](02-nonparametric-correlations-posthoc-resampling.md) | `nonparametric.py`, `correlations.py`, `posthoc.py`, `resampling.py` | Exact tie-aware signed-rank & rank-sum DP distributions, Wilcoxon signed-rank & Mann–Whitney $U$ (legacy & R 4.x exact-tie regimes), Hodges–Lehmann 1- & 2-sample estimators/CIs, Brown–Forsythe / Levene / trimmed variance tests, scale-invariant Pearson $r$, Kendall concordance vector, 3-regime Spearman $p$ value (exact DP, AS 89, Student $t$), Fisher $z$ & Kendall concordance CIs, precision-matrix partial correlation & OLS residualization, Tukey–Kramer HSD, Games–Howell, Dunnett 2D Gauss–Hermite × Gauss–Legendre quadrature, `boot:::norm.inter`, percentile & exact single-/multi-sample jackknife BCa bootstrap CIs & $p$ values | `stats`, `car`, `ppcor`, `emmeans`, `multcomp`, `boot`, `boot.pval`, `jaspTTests`, `jaspAnova`, `jaspRegression`, `jaspClassicalTests` | 30 (`(2.1)`–`(2.30)`) | Pending statistical review |
| [03 — Linear Design Matrices, GLMs, Linear Mixed Models, Time Series & Prophet](03-linear-glm-lmm-timeseries.md) | `design.py`, `glm.py`, `lmm.py`, `timeseries.py`, `prophet.py` | R contrast coding (`treatment`, `sas`, `sum`, `helmert`, `poly`, `cell_means`), 6 planned contrast schemes, factor-level-preserving Khatri–Rao design assembly, scale-invariant MGS rank selection, custom contrast parser, 5 GLM families & 9 links, damped IRLS + binary complete-separation detection, `MASS::polr` cumulative-link MLE + observed-Hessian Newton polish, Bates `lme4` profiled REML/ML Cholesky LMMs (3 paths), Nakagawa–Schielzeth $R^2$, Satterthwaite & Kenward–Roger df/covariance, Cleveland LOESS & polynomial smoothers, ACF / Levinson–Durbin PACF / Bartlett bounds, linear / spline / Stineman (1980) NA interpolation, Meta Prophet 1.0 (piecewise linear/logistic + adjoints, Fourier seasonalities, split-variable MAP, 4-chain NUTS, Vehtari 2021 $\hat{R}$/ESS, predictive intervals & CV metrics) | `stats`, `MASS`, `lme4`, `lmerTest`, `pbkrtest`, `imputeTS`, `stinepack`, `prophet`, `rstan`, `jaspAnova`, `jaspRegression`, `jaspMixedModels`, `jaspTimeSeries`, `jaspProphet` | 38 (`(3.1)`–`(3.38)`) | Pending statistical review |

*Total Tier 1 coverage: **3 chapters**, **14 engine submodules**, **100 numbered equations** (`(1.1)`–`(1.32)`, `(2.1)`–`(2.30)`, `(3.1)`–`(3.38)`).*

---

## Tier 2 — Classical & Mixed Module Analysis Cards

Every classical, frequentist, and mixed-paradigm NEO Python module maintains dedicated 1-page Methods Cards in `docs/methods/` linking back to the Tier 1 chapters above:

| Module Repository | Tier 2 Classical Methods Cards (`docs/methods/`) | Linked Tier 1 Chapters |
|---|---|---|
| `RensDofferhoff/jasp-ttests` | `TTestIndependentSamples.md`, `TTestPairedSamples.md`, `TTestOneSample.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-equivalence-ttests` | `EquivalenceTTestClassical.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-anova` | `Anova.md`, `AnovaRepeatedMeasures.md`, `Manova.md` | Chapters 01, 02, 03 |
| `RensDofferhoff/jasp-mixed-models` | `MixedModelsLMM.md`, `MixedModelsGLMM.md` | Chapter 03 |
| `RensDofferhoff/jasp-regression` | `Correlation.md`, `RegressionLinear.md`, `RegressionLogistic.md`, `GeneralizedLinearModel.md` | Chapters 01, 02, 03 |
| `RensDofferhoff/jasp-frequencies` | `BinomialTest.md`, `MultinomialTest.md`, `ContingencyTables.md`, `RegressionLogLinear.md` | Chapters 01, 03 |
| `RensDofferhoff/jasp-classical-tests` | `ClassicalTests.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-summary-statistics` | `SummaryStatsTestStatistics.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-descriptives` | `Descriptives.md` | Chapters 01, 02, 03 |
| `RensDofferhoff/jasp-visual-modeling` | `VisualModeling.md` | Chapter 03 |
| `RensDofferhoff/jasp-factor` | `PrincipalComponentAnalysis.md`, `ExploratoryFactorAnalysis.md`, `ConfirmatoryFactorAnalysis.md`, `LatentClassAnalysis.md` | Chapters 01, 02, 03 |
| `RensDofferhoff/jasp-reliability` | `ReliabilityFrequentist.md`, `RaterAgreementFrequentist.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-robust` | `RobustMethods.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-time-series` | `TimeSeriesClassical.md` | Chapter 03 |
| `RensDofferhoff/jasp-survival` | `NonParametricSurvivalAnalysis.md`, `SemiParametricSurvivalAnalysis.md`, `ParametricSurvivalAnalysis.md`, `RecurrentEventAnalysis.md` | Chapters 01, 03 |
| `RensDofferhoff/jasp-power` | `PowerAndGroupSequential.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-acceptance-sampling` | `ClassicalAcceptanceSampling.md` | Chapter 01 |
| `RensDofferhoff/jasp-audit` | `AuditClassical.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-circular` | `CircularStatistics.md` | Chapter 01 |
| `RensDofferhoff/jasp-quality-control` | `ControlCharts.md`, `ProcessCapability.md`, `MeasurementSystemsAnalysis.md`, `DesignOfExperiments.md` | Chapters 01, 03 |
| `RensDofferhoff/jasp-machine-learning` | `MLClassification.md`, `MLRegression.md`, `MLClustering.md` | Chapters 01, 03 |
| `RensDofferhoff/jasp-distributions` | `DistributionsContinuous.md`, `DistributionsDiscrete.md` | Chapter 01 |
| `RensDofferhoff/jasp-esci` | `EsciEstimation.md`, `EsciMetaAnalysis.md` | Chapters 01, 02 |
| `RensDofferhoff/jasp-learn-stats` | `LearnStats.md` | Chapters 01, 02 |

### Cross-Referenced Hybrid & Bayesian Manuals

| Repository | Methods Documentation | Scope |
|---|---|---|
| `RensDofferhoff/jasp-prophet` | `docs/methods/Prophet.md` | Meta Prophet 1.0 analysis card backed by Chapter 03 Section 5 (`jasp_stats.prophet`) |
| `RensDofferhoff/jasp-predictive-analytics` | `docs/methods/PredictiveAnalytics.md` | Multi-model forecasting & ensemble card backed by Chapter 03 (`jasp_stats.timeseries`, `prophet`) and `jaspBayesCore` Chapters 10 & 12 |
| `jasp-stats/jaspBayesCore` | [`docs/methods/README.md`](../../../../../tmp/jaspbayes-rs/docs/methods/README.md) | 14 Tier 1 Rust Bayesian engine chapters + 32 Bayesian Tier 2 module cards (`BayesFactor`, `BAS`, `rstanarm`, `bsts`, `Bayesrel`, `BART`, `RoBTT`, `BFpack`, etc.) |

---

## Expert Review Protocol

To audit a Tier 1 `jasp-stats` chapter:

1. **Equations vs. source code:** Follow each entry in the chapter's *Master Symbol Traceability Table* to the named function in `python/packages/jasp-stats/src/jasp_stats/` and verify every formula, constant, tie/edge-case branch, and convergence tolerance against the implementation.
2. **Equations vs. primary literature & CRAN R packages:** Verify definitions, plotting positions, finite-sample corrections, and degrees-of-freedom approximations against the cited papers and named R packages.
3. **Numerical & scale-invariance tests:** Run `cd python && .venv/bin/pytest -q packages/jasp-stats/tests` to confirm R-parity accuracy and $10^{\pm 200}$ scale invariance.
4. **Markdown & MathJax lint:** Run `python3 python/packages/jasp-stats/docs/methods/check_classical_methods.py --stats-only` (and `--check-coverage` via `python/.venv/bin/python`) and confirm zero errors.
5. **Sign-off:** Record reviewer initials, date, and verified commit hash in the chapter header table.
