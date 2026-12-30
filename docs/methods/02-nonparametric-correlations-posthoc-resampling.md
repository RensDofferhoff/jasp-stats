# Chapter 02 — Nonparametric Tests, Correlations, Post-Hoc Comparisons & Resampling

| Field | Value |
|---|---|
| **Engine Submodules** | `jasp_stats/{nonparametric,correlations,posthoc,resampling}.py` |
| **Reference R Packages** | `stats`, `car`, `ppcor`, `emmeans`, `multcomp`, `boot`, `boot.pval`, `jaspTTests`, `jaspAnova`, `jaspRegression`, `jaspClassicalTests` |
| **CI Linter** | [`check_classical_methods.py`](check_classical_methods.py) |
| **Tier 2 Analysis Cards** | `jasp-ttests/docs/methods/TTest*.md`, `jasp-anova/docs/methods/Anova*.md`, `jasp-regression/docs/methods/Correlation.md`, `jasp-classical-tests/docs/methods/ClassicalTests.md`, `jasp-robust/docs/methods/RobustMethods.md`, `jasp-esci/docs/methods/Esci*.md` |
| **Statistical Review** | *Code-grounded Tier 1 specification — awaiting statistical sign-off* |

---

## 1. Nonparametric Location, Rank & Equality-of-Variances Tests (`nonparametric.py`)

### 1.1 Exact Discrete Rank-Sum & Signed-Rank Null Distributions — Eq. `(2.1)`–`(2.2)`

To support exact $p$ values and confidence intervals even in the presence of half-integer midranks from ties, `nonparametric.py` scales weights by $f = 1$ if all weights are integers and $f = 2$ otherwise, yielding integer weights $w_i = \mathrm{round}(f r_i)$.

- **Signed-rank subset-sum dynamic program (`_signrank_exact_dist`):** For $n$ weights $w_1, \dots, w_n$ with total $S_{\max} = \sum_{i=1}^n w_i$, the exact PMF $P(V = s / f)$ is computed in $O(n S_{\max})$ via:

```math
P^{(0)}(0) = 1,
\qquad
P^{(i)}(s) = \frac{1}{2} P^{(i-1)}(s) + \frac{1}{2} P^{(i-1)}(s - w_i) \quad (s = 0, \dots, S_{\max}),
\tag{2.1}
```

evaluating $s / f \in \lbrace 0, 1/f, \dots, S_{\max}/f \rbrace$.

- **Rank-sum two-sample dynamic program (`_wilcoxon_ranksum_exact_dist`):** For sorted scaled ranks $w_{(1)} \le \dots \le w_{(N)}$ ($N = n_1 + n_2$), offset $u_0 = f n_1(n_1 + 1)/2$, and maximum partial sum $S_{\max} = \sum_{i=N-n_1+1}^N w_{(i)}$, the exact count table $D[k, s]$ of subsets of size $k$ summing to $s$ updates via:

```math
D^{(i)}[k, s] = D^{(i-1)}[k, s] + D^{(i-1)}[k - 1, s - w_{(i)}],
\qquad
P\!\left(U = \frac{s - u_0}{f}\right) = \frac{D^{(N)}[n_1, s]}{\binom{N}{n_1}}.
\tag{2.2}
```

Both tail evaluators (`_psignrank_dist`, `_pwilcox_dist`) sum probabilities on $s < q + 10^{-8}$ for lower tails, and for upper tails recompute the complement directly over $s \ge q + 10^{-8}$ whenever $\lvert y - 1 \rvert < 1/64$ ($0.015625$) to preserve deep-tail precision.

### 1.2 Wilcoxon Signed-Rank Test (`wilcoxon_signed_rank_test`) — Eq. `(2.3)`–`(2.4)`

`wilcoxon_signed_rank_test` implements both R `stats::wilcox.test` regimes via the `exact_ties` flag (returning `v_stat = 0, p = 1, hl = 0, r_rb = 0` when all differences are zero):

1. **Legacy tie regime (`exact_ties=False`, default; matches R `< 4.4` and `jaspTTests`):** Zero differences are removed to form $d_{\mathrm{nz}}$ of size $n_d$, midranks $r_i = \mathrm{rank}(\lvert d_{\mathrm{nz}, i} \rvert)$ are assigned, and:

```math
V^+ = \sum_{i : d_{\mathrm{nz}, i} > 0} r_i,
\qquad
z = \frac{V^+ - \frac{1}{4} n_d(n_d + 1)}{\sqrt{\frac{1}{24} n_d(n_d + 1)(2 n_d + 1)}},
\qquad
r_{\mathrm{rb}} = \frac{2 V^+}{\frac{1}{2} n_d(n_d + 1)} - 1.
\tag{2.3}
```

Exact $p$ values (`scipy.stats.wilcoxon(..., method="exact")`) are used iff $n_d < 50$ with neither ties nor zeros; otherwise the continuity-corrected asymptotic normal $p$ value (`method="approx", correction=True`) is used.

2. **Exact-with-ties regime (`exact_ties=True` and $n < 50$; matches R `4.x` and `jaspClassicalTests`):** Ranks are assigned across all $\lvert d_i \rvert$ including zeros, non-zero ranks $r_{\mathrm{nz}}$ are retained with $T_{\mathrm{nz}} = \sum_{d_i \neq 0} r_i$, yielding Pratt-type variance and exact DP $p$ value:

```math
V = \sum_{i : d_i > 0} r_i,
\qquad
z = \frac{V - \frac{1}{2} T_{\mathrm{nz}}}{\sqrt{\frac{1}{4}\sum_{d_i \neq 0} r_i^2}},
\qquad
r_{\mathrm{rb}} = \frac{2 V}{T_{\mathrm{nz}}} - 1.
\tag{2.4}
```

The exact null distribution Eq. `(2.1)` is evaluated over weights $r_{\mathrm{nz}}$ (or $1, \dots, n$ when tie- and zero-free), using $V - 0.25$ for upper tails and $\min(2 p_{\mathrm{half}}, 1)$ for two-sided tests. In both regimes, `r_se` and `(ci_r_lo, ci_r_hi)` come from Eq. `(1.32)`, `effect_size_se = tanh(r_se)`, and `mask_degenerate_es_ci=True` replaces equal CI bounds with `(None, None)`.

### 1.3 One-Sample Hodges–Lehmann Pseudomedian & CI (`hodges_lehmann_one_sample`) — Eq. `(2.5)`–`(2.6)`

- **Exact tie-free / zero-free ($n_d < 50$):** Forms the $M = n_d(n_d + 1)/2$ sorted Walsh averages $W_{(1)} \le \dots \le W_{(M)}$ from $\frac{1}{2}(d_i + d_j)$ ($1 \le i \le j \le n_d$):

```math
\hat{\theta}_{\mathrm{HL}} = \mathrm{median}\!\left\lbrace \frac{d_i + d_j}{2} : 1 \le i \le j \le n_d \right\rbrace,
\qquad
\mathrm{CI}_{1-\alpha} = \bigl[W_{(q_{\alpha/2})},\; W_{(M + 1 - q_{\alpha/2})}\bigr],
\tag{2.5}
```

where $q_a$ is the smallest index whose exact signed-rank CDF exceeds $a$ (with one-sided bounds $[W_{(q_\alpha)}, +\infty)$ and $(-\infty, W_{(M + 1 - q_\alpha)}]$). When `exact_ties=True` and ties or zeros are present ($n < 50$), `wilcoxon_signed_rank_test` scans midpoints between adjacent sorted Walsh averages over all $n$ observations via Eq. `(2.1)` and returns the exact achieved confidence `used_conf_level` $= 1 - (\pi_L + \pi_U)$.

- **Asymptotic root-finding (`_hl_one_sample_asymp`, $n_d \ge 50$ or ties/zeros with `exact_ties=False`):** Rescales $x$ by $\max\lvert x_i \rvert$ whenever outside $(10^{-50}, 10^{50})$ for scale invariance. For candidate shift $\delta \in [x_{\min}, x_{\max}]$, letting $x_d = \lbrace x_i - \delta \neq 0 \rbrace$ ($n_x$ entries) with absolute midranks $r_i$ and tie counts $t_k$:

```math
Z_1(\delta; c) = \frac{\displaystyle\sum_{x_{d,i} > 0} r_i - \frac{n_x(n_x + 1)}{4} - c}{\sqrt{\dfrac{n_x(n_x + 1)(2 n_x + 1)}{24} - \dfrac{\sum_k (t_k^3 - t_k)}{48}}}.
\tag{2.6}
```

The point estimate solves $Z_1(\delta; 0) = 0$; confidence limits solve $Z_1(\delta; c_{\mathrm{cc}}) = z_q$ via `_safe_brentq` (`base_tol=1e-4` scaled by span when span $< 1$, with 120-step bisection fallback), where $c_{\mathrm{cc}} = \pm 0.5$ (`greater`/`less`) or $\mathrm{sign}(z_d)\cdot 0.5$ (`two-sided`). If the sample extremes $[x_{\min}, x_{\max}]$ cannot bracket the target $z_q$, $\alpha$ is doubled repeatedly (updating `achieved_conf` when $1 - c_{\mathrm{nom}} < 0.75\alpha$ for nominal confidence level `ci_level` $= c_{\mathrm{nom}}$).

### 1.4 Mann–Whitney $U$ Test & Two-Sample Hodges–Lehmann Estimator (`mann_whitney_u_test`, `mann_whitney_rank_biserial`, `hodges_lehmann_two_sample`) — Eq. `(2.7)`–`(2.9)`

For samples $x = (x_1, \dots, x_{n_1})$ and $y = (y_1, \dots, y_{n_2})$ ($N = n_1 + n_2$), let $R_1, \dots, R_N$ denote pooled midranks of $(x, y)$:

```math
U = \sum_{i=1}^{n_1} R_i - \frac{n_1(n_1 + 1)}{2},
\qquad
r_{\mathrm{rb}} = \frac{2 U}{n_1 n_2} - 1.
\tag{2.7}
```

- **Exact tie-free ($n_1 < 50, n_2 < 50$):** Forms the $M = n_1 n_2$ sorted pairwise differences $\Delta_{(1)} \le \dots \le \Delta_{(M)}$ of $x_i - y_j$:

```math
\hat{\theta}_{\mathrm{HL}} = \mathrm{median}\!\bigl\lbrace x_i - y_j : 1 \le i \le n_1,\; 1 \le j \le n_2 \bigr\rbrace,
\qquad
\mathrm{CI}_{1-\alpha} = \bigl[\Delta_{(q_{\alpha/2})},\; \Delta_{(M + 1 - q_{\alpha/2})}\bigr],
\tag{2.8}
```

with exact $p$ value from `scipy.stats.mannwhitneyu(..., method="exact")` and quantiles $q_a$ from the exact rank-sum DP Eq. `(2.2)`. When `exact_ties=True` with ties ($n_1, n_2 < 50$), exact $p$ values use Eq. `(2.2)` directly and CI endpoints are located by binary search over unique sorted differences $\Delta^{\mathrm{uniq}}_{(k)}$ (accounting for knot multiplicity when `uniq_counts[k] > 1`), returning the achieved confidence `1 - (pi_l + pi_u)`.

- **Asymptotic regime (`_hl_two_sample_asymp`, $n_1 \ge 50$ or $n_2 \ge 50$, or ties with `exact_ties=False`):** Uses continuity-corrected `scipy.stats.mannwhitneyu(..., use_continuity=True, method="asymptotic")` for the $p$ value and solves $Z_2(d; c) = z_q$ on $[x_{\min} - y_{\max}, x_{\max} - y_{\min}]$ (rescaling outside $(10^{-50}, 10^{50})$):

```math
Z_2(d; c) = \frac{U(d) - \frac{1}{2} n_1 n_2 - c}{\sqrt{\dfrac{n_1 n_2}{12}\!\left[(N + 1) - \dfrac{\sum_k (t_k^3 - t_k)}{N(N - 1)}\right]}},
\tag{2.9}
```

where $U(d)$ and tie counts $t_k$ are computed on pooled midranks of $(x - d, y)$, with $c = 0$ for $\hat{\theta}_{\mathrm{HL}}$ and continuity correction $c_{\mathrm{cc}} \in \lbrace 0.5, -0.5, \pm 0.5 \rbrace$ for confidence limits.

### 1.5 Scale-Invariant Levene / Brown–Forsythe Test (`levene_test`) — Eq. `(2.10)`

Matching R `car::leveneTest` across $k \ge 2$ groups of finite observations ($N = \sum_{g=1}^k n_g > k$), `levene_test` shifts and scales all observations uniformly via $\tilde{x}_{gi} = (x_{gi} - \bar{x}) / s_{\max}$ ($\bar{x}$ from `safe_mean` on pooled values, $s_{\max} = \max\lvert x_{\mathrm{all}} - \bar{x} \rvert$) to ensure invariance across $10^{\pm 200}$. Choosing group center $\tilde{c}_g$ as the median (`center="median"`, Brown–Forsythe default), arithmetic mean (`center="mean"`), or symmetric trimmed mean (`center="trimmed"`, `proportiontocut=0.05` via `scipy.stats.trim_mean`), let $z_{gi} = \lvert \tilde{x}_{gi} - \tilde{c}_g \rvert$:

```math
F = \frac{\mathrm{SS}_B / (k - 1)}{\mathrm{SS}_W / (N - k)} \sim F_{k-1,\, N-k},
\qquad
\mathrm{SS}_B = \sum_{g=1}^k n_g (\bar{z}_g - \bar{z})^2,
\qquad
\mathrm{SS}_W = \sum_{g=1}^k \sum_{i=1}^{n_g} (z_{gi} - \bar{z}_g)^2.
\tag{2.10}
```

If $\mathrm{SS}_W = 0$, the routine returns `NaN` when $\mathrm{SS}_B = 0$ and $(+\infty, k-1, N-k, 0)$ when $\mathrm{SS}_B > 0$.

---

## 2. Correlations, Exact Spearman $p$ Values & Partial Correlations (`correlations.py`)

### 2.1 Scale-Invariant Pearson Correlation (`safe_corrcoef_pair`, `safe_corrcoef_matrix`) — Eq. `(2.11)`

Using Eq. `(1.2)` to form centered unit-infinity-norm vectors $u_x, u_y \in [-1, 1]^n$ (returning `NaN` if $n < 2$, any non-finite value, or zero scale $s_d = 0$):

```math
r_{xy} = \mathrm{clip}\!\left(\frac{u_x^\top u_y}{\lVert u_x \rVert_2\, \lVert u_y \rVert_2},\; -1,\; 1\right).
\tag{2.11}
```

`safe_corrcoef_matrix` normalizes each valid column $j$ to $\hat{u}_j = u_j / \lVert u_j \rVert_2$, evaluates $R = \mathrm{clip}(\hat{U}^\top \hat{U}, -1, 1)$ with exact unit diagonal for valid columns, and sets rows/columns of zero-variance or non-finite variables to `NaN`.

### 2.2 Vectorized Kendall Concordance Vector (`concordance_vector`) — Eq. `(2.12)`

Evaluated in cache-friendly blocks of 256 rows (with cancellation checks between blocks):

```math
C_i = \sum_{j = 1}^n \mathrm{sign}(x_i - x_j)\,\mathrm{sign}(y_i - y_j),
\qquad
i = 1, \dots, n.
\tag{2.12}
```

(The $j = i$ term vanishes because $\mathrm{sign}(0) = 0$.)

### 2.3 Three-Regime Spearman $p$ Value (`spearman_p_value`) — Eq. `(2.13)`–`(2.15)`

Matching R `stats::cor.test(..., method="spearman")` for $n \ge 3$ and observed rank correlation $\rho$:

1. **Exact bitmask DP (tie-free, $3 \le n \le 9$):** Evaluates the exact permutation PMF of $S = \sum_{i=1}^n (R_i - i)^2$ over all $2^n$ subsets (`_exact_spearman_s_pmf`, memoized via `lru_cache`), mapping $S_{\mathrm{obs}} = \mathrm{round}\bigl(\frac{n(n^2-1)}{6}(1 - \rho)\bigr)$:

```math
P(S \le S_{\mathrm{obs}}) = \sum_{s = 0}^{S_{\mathrm{obs}}} P(S = s),
\qquad
p_{\text{two-sided}} = \begin{cases}
\min\bigl(1,\, 2 P(S \ge S_{\mathrm{obs}})\bigr) & S_{\mathrm{obs}} > \tfrac{1}{6} n(n^2 - 1), \\
\min\bigl(1,\, 2 P(S \le S_{\mathrm{obs}})\bigr) & S_{\mathrm{obs}} < \tfrac{1}{6} n(n^2 - 1), \\
1 & S_{\mathrm{obs}} = \tfrac{1}{6} n(n^2 - 1),
\end{cases}
\tag{2.13}
```

with directional $p$ values $P(S \le S_{\mathrm{obs}})$ (`greater`) and $P(S \ge S_{\mathrm{obs}})$ (`less`).

2. **Best & Roberts (1975) Algorithm AS 89 (tie-free, $10 \le n \le 1290$):** Let $q = \frac{n(n^2 - 1)}{6}(1 - \rho)$, $b = 1/n$, $x = \frac{6(j_s - 1)}{n(n^2 - 1)} - 1$, $u = x\sqrt{n - 1}$, and $y = u^2$. The Edgeworth upper-tail approximation `_prho_as89_ge(js, n)` for $P(S \ge j_s)$ is:

```math
P(S \ge j_s) \approx \bigl(1 - \Phi(u)\bigr) + u e^{-y/2}\bigl(t_1 + t_2 + t_3 + t_4 + t_5\bigr),
\tag{2.14}
```

where:
- $t_1 = b(0.2274 + b(0.2531 + 0.1745 b))$,
- $t_2 = y b(-0.0758 + b(0.1033 + 0.3932 b))$,
- $t_3 = y^2 b^2(-0.0879 - 0.0151 b)$,
- $t_4 = y^3 b^2(0.0072 - 0.0831 b)$,
- $t_5 = 0.0131 y^4 b^3 - 0.00046 y^5 b^3$,

evaluated at $j_s^{\ge} = \mathrm{round}(q)$ for $p_{\ge}$ and $p_{\le} = 1 - P(S \ge \mathrm{round}(q) + 2)$ (reflecting even integer parity of tie-free $S$).

3. **Student $t$ approximation (ties present or $n > 1290$):**

```math
t = \rho \sqrt{\frac{n - 2}{\max(1 - \rho^2, 10^{-15})}} \sim t_{n - 2}
\tag{2.15}
```

(short-circuiting at $\lvert \rho \rvert \ge 1$ to $p = 0$ or $1$ according to alternative direction).

### 2.4 Correlation Confidence Intervals (`correlation_ci`) — Eq. `(2.16)`–`(2.17)`

Requires finite $r$ and $n \ge 4$. Let $z_{\mathrm{crit}} = \Phi^{-1}(1 - \alpha/2)$ for `"two-sided"` and $\Phi^{-1}(1 - \alpha)$ for one-sided tests.

- **Pearson $r$ and Spearman $\rho$ (Fisher $z$ transform):**

```math
z = \mathrm{arctanh}(r),
\qquad
\mathrm{SE}(z) = \frac{1}{\sqrt{n - 3}},
\qquad
\bigl[r_L, r_U\bigr] = \bigl[\tanh(z - z_{\mathrm{crit}}\,\mathrm{SE}),\; \tanh(z + z_{\mathrm{crit}}\,\mathrm{SE})\bigr],
\tag{2.16}
```

returning $(1, 1)$ or $(-1, -1)$ when $\lvert r \rvert \ge 1$.

- **Kendall $\tau_b$ (concordance variance estimator, Hollander & Wolfe / `jaspRegression`):** Using the sample variance $s_C^2 = \mathrm{Var}(C; \mathrm{ddof}=1)$ of the concordance vector Eq. `(2.12)`:

```math
\hat{\sigma}_\tau^2 = \frac{2}{n(n - 1)}\left[\frac{2(n - 2)}{n(n - 1)}\, s_C^2 + 1 - \tau_b^2\right],
\qquad
\bigl[\tau_L, \tau_U\bigr] = \bigl[\max(-1, \tau_b - z_{\mathrm{crit}}\,\hat{\sigma}_\tau),\; \min(1, \tau_b + z_{\mathrm{crit}}\,\hat{\sigma}_\tau)\bigr].
\tag{2.17}
```

For one-sided alternatives, `"greater"` sets the upper bound to $+1$ and `"less"` sets the lower bound to $-1$.

### 2.5 Partial Correlation & Scale-Safe Residualization (`residualize_pair`, `partial_corr_one`) — Eq. `(2.18)`–`(2.19)`

Matching R `ppcor::pcor.test` given $x, y \in \mathbb{R}^n$ and $g$ conditioning covariates $Z \in \mathbb{R}^{n \times g}$ ($n > g + 2$):

1. Assemble the $(g+2) \times (g+2)$ correlation matrix $R$ of $[x, y, Z]$: Pearson via Eq. `(2.11)`, Spearman via Eq. `(2.11)` on column-wise midranks, or Kendall via pairwise `scipy.stats.kendalltau(..., variant="b")`.
2. Invert $P = R^{-1}$ (falling back to Moore–Penrose pseudoinverse `np.linalg.pinv` on singularity):

```math
r_{xy \cdot Z} = \mathrm{clip}\!\left(\frac{-P_{12}}{\sqrt{P_{11} P_{22}}},\; -1,\; 1\right).
\tag{2.18}
```

3. Evaluate $p$ values, Fisher $z$, and residualized partial covariance (`residualize_pair` regresses unit-scaled $u_x, u_y$ on $[1, u_{Z,1}, \dots, u_{Z,g}]$ dropping zero-variance columns, rescales residuals by $s_{dx}, s_{dy}$, and applies `safe_cov_pair`):

```math
\begin{cases}
t = r_{xy \cdot Z}\sqrt{\dfrac{n - 2 - g}{1 - r_{xy \cdot Z}^2}} \sim t_{n - 2 - g}, \quad \mathrm{SE}(z) = (n - 3 - g)^{-1/2} & \text{Pearson / Spearman}, \\[12pt]
z = \dfrac{r_{xy \cdot Z}}{\sqrt{\dfrac{2(2 n_{\mathrm{eff}} + 5)}{9 n_{\mathrm{eff}}(n_{\mathrm{eff}} - 1)}}} \sim \mathcal{N}(0, 1), \quad n_{\mathrm{eff}} = n - g & \text{Kendall}.
\end{cases}
\tag{2.19}
```

(`fisher_z_se` is populated for Pearson when $n - 3 - g > 0$ and `cov_partial` is computed for Pearson.)

---

## 3. Multiple-Comparison Post-Hoc Procedures (`posthoc.py`)

All three post-hoc routines shift and scale all group observations uniformly via $\tilde{y}_{gi} = (y_{gi} - \bar{y}) / s_{\max}$ prior to variance accumulation, ensuring exact invariance across $10^{-200}$ through $10^{200}$, then rescale differences, SEs, and finite CI bounds by $s_{\max}$.

### 3.1 Tukey–Kramer HSD (`tukey_hsd`) — Eq. `(2.20)`

Matching R `stats::TukeyHSD` and `emmeans` across $k \ge 2$ groups ($N = \sum_{g=1}^k n_g > k$, $\mathrm{df} = N - k$):

```math
\mathrm{MSE} = \frac{1}{N - k}\sum_{g=1}^k \sum_{i=1}^{n_g} (y_{gi} - \bar{y}_g)^2,
\qquad
\mathrm{SE}_{ij} = \sqrt{\mathrm{MSE}\left(\frac{1}{n_i} + \frac{1}{n_j}\right)},
\qquad
q_{ij} = \sqrt{2}\,\frac{\lvert \bar{y}_i - \bar{y}_j \rvert}{\mathrm{SE}_{ij}},
\tag{2.20}
```

with adjusted $p$ value $p_{ij} = 1 - F_{Q_{k, N-k}}(q_{ij})$ via `scipy.stats.studentized_range.sf` and simultaneous confidence interval $(\bar{y}_i - \bar{y}_j) \pm \frac{q_{1-\alpha; k, N-k}}{\sqrt{2}} \mathrm{SE}_{ij}$.

### 3.2 Games–Howell Unequal-Variance Post-Hoc (`games_howell`) — Eq. `(2.21)`

For each pair $(i, j)$ with $n_i \ge 2$ and $n_j \ge 2$, using unpooled sample standard errors $\mathrm{SE}_g = s_g / \sqrt{n_g}$:

```math
\mathrm{SE}_{ij} = \sqrt{\mathrm{SE}_i^2 + \mathrm{SE}_j^2},
\qquad
\nu_{ij} = \left[\frac{(\mathrm{SE}_i / \mathrm{SE}_{ij})^4}{n_i - 1} + \frac{(\mathrm{SE}_j / \mathrm{SE}_{ij})^4}{n_j - 1}\right]^{-1},
\qquad
q_{ij} = \sqrt{2}\,\frac{\lvert \bar{y}_i - \bar{y}_j \rvert}{\mathrm{SE}_{ij}},
\tag{2.21}
```

with $p_{ij} = 1 - F_{Q_{k, \nu_{ij}}}(q_{ij})$ and interval $(\bar{y}_i - \bar{y}_j) \pm \frac{q_{1-\alpha; k, \nu_{ij}}}{\sqrt{2}} \mathrm{SE}_{ij}$.

### 3.3 Dunnett Many-to-One Test & 2D Multivariate $t$ Quadrature (`dunnett_two_sided_p_and_crit`, `dunnett_test`) — Eq. `(2.22)`–`(2.24)`

Comparing $m \ge 1$ treatments against a common control group of size $n_0$ ($\mathrm{df} = \nu = N - (m + 1) > 0$), each treatment-vs.-control statistic is $T_i = (\bar{y}_i - \bar{y}_0) / \sqrt{\mathrm{MSE}(1/n_i + 1/n_0)}$. `dunnett_test` first delegates to `scipy.stats.dunnett` on uniformly scaled groups when $\mathrm{MSE} > 0$, and falls back to exact deterministic 2D Gauss–Hermite × Gauss–Legendre quadrature whenever `scipy.stats.dunnett` is unavailable or raises an exception.

**Rank-1 correlation factorization:** For many-to-one Dunnett contrasts, the correlation matrix $\mathrm{Corr}(T_i, T_j) = \lambda_i \lambda_j$ ($i \neq j$) has exact rank-1 loadings $\lambda_i = \sqrt{n_i / (n_i + n_0)}$. In the general helper `dunnett_two_sided_p_and_crit(t_vals, corr_mat, df, ci_level)`, for $m = 1$ exact univariate $t_\nu$ is used; for $m = 2$, $\lambda_1 = \lambda_2 = \sqrt{\min(\max(\rho_{12}, 0), 0.999)}$; and for $m \ge 3$, positive off-diagonal correlations are fitted via log-linear least squares:

```math
\min_{\eta \in \mathbb{R}^m} \sum_{i < j,\, \rho_{ij} > 10^{-8}} \bigl(\eta_i + \eta_j - \ln\min(\rho_{ij}, 0.9999)\bigr)^2,
\qquad
\lambda_i = \mathrm{clip}\bigl(e^{\eta_i},\, 0,\, 0.999\bigr).
\tag{2.22}
```

**Deterministic 2D quadrature:** Writing $T_i = (\sqrt{1 - \lambda_i^2} Z_i - \lambda_i Z_0) / S$ with independent $Z_0, Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ and $S = \sqrt{V / \nu}$, $V \sim \chi^2_\nu$, conditioning on $Z_0$ and quantile variable $q = F_{\chi^2_\nu}(\nu S^2) \in (0, 1)$ reduces the $m$ dimensional multivariate $t$ probability to a 2D integral evaluated on a $32 \times 32$ tensor product of Gauss–Hermite nodes $(z_{0,r} = \sqrt{2} x_r^{\mathrm{GH}}, w_r^{\mathrm{GH}}/\sqrt{\pi})$ and Gauss–Legendre nodes $(q_l = \frac{1}{2}(x_l^{\mathrm{GL}} + 1), \frac{1}{2} w_l^{\mathrm{GL}})$ with $s(q_l) = \sqrt{F_{\chi^2_\nu}^{-1}(\mathrm{clip}(q_l, 10^{-12}, 1 - 10^{-12})) / \nu}$:

```math
P\!\left(\max_{1 \le i \le m} \lvert T_i \rvert \le c\right)
= \int_0^1 \int_{-\infty}^{\infty}
  \prod_{i=1}^m \left[
    \Phi\!\left(\frac{c\, s(q) + \lambda_i z_0}{\sqrt{1 - \lambda_i^2}}\right)
    - \Phi\!\left(\frac{-c\, s(q) + \lambda_i z_0}{\sqrt{1 - \lambda_i^2}}\right)
  \right] \phi(z_0)\, dz_0\, dq,
\tag{2.23}
```

```math
P\!\left(\max_{1 \le i \le m} T_i \le c\right)
= \int_0^1 \int_{-\infty}^{\infty}
  \prod_{i=1}^m \Phi\!\left(\frac{c\, s(q) + \lambda_i z_0}{\sqrt{1 - \lambda_i^2}}\right)
  \phi(z_0)\, dz_0\, dq.
\tag{2.24}
```

Adjusted $p$ values are $1 - F_{\max}(\lvert T_i \rvert)$ (two-sided) or $1 - F_{\max}^+(s T_i)$ ($s = +1$ for `greater`, $-1$ for `less`), and simultaneous critical values $c_{\mathrm{crit}}$ solve $F_{\max}(c) = 1 - \alpha$ via `scipy.optimize.brentq` (`xtol=1e-7`).

---

## 4. Nonparametric Bootstrap & BCa Resampling (`resampling.py`)

### 4.1 Normal-Scale Order-Statistic Interpolation (`boot_norm_inter`) — Eq. `(2.25)`

Matching R `boot:::norm.inter`, given $R$ sorted finite bootstrap replicates $t_{(1)}^{\ast} \le \dots \le t_{(R)}^{\ast}$ and target probability $\alpha \in (0, 1)$, let $r_k = (R + 1)\alpha$ and $k = \lfloor r_k \rfloor$:

```math
\hat{Q}_{\mathrm{boot}}(\alpha) = \begin{cases}
t_{(1)}^{\ast} & r_k \le 1, \\
t_{(R)}^{\ast} & r_k \ge R, \\
t_{(k)}^{\ast} & r_k = k, \\
t_{(k)}^{\ast} + w\bigl(t_{(k+1)}^{\ast} - t_{(k)}^{\ast}\bigr) & 1 < r_k < R,\; r_k \neq k,
\end{cases}
\qquad
w = \frac{\Phi^{-1}(\alpha) - \Phi^{-1}\!\left(\frac{k}{R + 1}\right)}{\Phi^{-1}\!\left(\frac{k + 1}{R + 1}\right) - \Phi^{-1}\!\left(\frac{k}{R + 1}\right)},
\tag{2.25}
```

falling back to linear weight $r_k - k$ if the normal-quantile denominator has magnitude $\le 10^{-12}$.

### 4.2 Percentile & Exact Jackknife BCa Confidence Intervals (`bca_ci_from_samples`, `bootstrap_ci`) — Eq. `(2.26)`–`(2.29)`

Given point estimate $\hat{\theta}$ and $B$ finite bootstrap replicates $\hat{\theta}_1^{\ast}, \dots, \hat{\theta}_B^{\ast}$ ($B \ge 2$), `bca_ci_from_samples` computes bootstrap mean $\bar{\theta}^{\ast}$, bias $\bar{\theta}^{\ast} - \hat{\theta}$, median, and scale-safe SD `safe_std(..., ddof=1)`. With $\alpha_{\mathrm{half}} = \frac{1}{2}(1 - c_{\mathrm{level}})$ where $c_{\mathrm{level}}$ is `ci_level`:

- **Percentile (`method="percentile"`):** Evaluates Type 7 sample quantiles $[\hat{Q}_7(\alpha_{\mathrm{half}}), \hat{Q}_7(1 - \alpha_{\mathrm{half}})]$ via `r_quantile`.
- **Bias-Corrected and Accelerated (`method="bca"`, Efron 1987):** Computes bias-correction $z_0$ and acceleration $a$ (falling back to Type 7 percentile if $\hat{p}_{<} \in \lbrace 0, 1 \rbrace$):

```math
z_0 = \Phi^{-1}\!\left(\frac{1}{B}\sum_{b=1}^B \mathbf{1}\bigl[\hat{\theta}_b^{\ast} < \hat{\theta}\bigr]\right),
\tag{2.26}
```

```math
a = \frac{\displaystyle\sum_{i=1}^n \bigl(\bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}\bigr)^3}{6\left[\displaystyle\sum_{i=1}^n \bigl(\bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}\bigr)^2\right]^{3/2}},
\qquad
\bar{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(-i)},
\tag{2.27}
```

setting $a = 0$ if jackknife values are omitted or the denominator is $\le 10^{-15}$. With $z_{\mathrm{lo}} = \Phi^{-1}(\alpha_{\mathrm{half}})$ and $z_{\mathrm{hi}} = \Phi^{-1}(1 - \alpha_{\mathrm{half}})$, the adjusted probability levels are:

```math
\alpha_L = \Phi\!\left(z_0 + \frac{z_0 + z_{\mathrm{lo}}}{1 - a(z_0 + z_{\mathrm{lo}})}\right),
\qquad
\alpha_U = \Phi\!\left(z_0 + \frac{z_0 + z_{\mathrm{hi}}}{1 - a(z_0 + z_{\mathrm{hi}})}\right),
\tag{2.28}
```

and endpoints are evaluated via `boot_norm_inter(valid, a_lo)` and `boot_norm_inter(valid, a_hi)` (reverting to `boot_norm_inter` at raw $\alpha_{\mathrm{half}}, 1 - \alpha_{\mathrm{half}}$ if either denominator $\lvert 1 - a(z_0 + z_{\cdot}) \rvert \le 10^{-12}$ or the resulting interval is non-finite or inverted).

- **Multi-sample stratified BCa acceleration (`bootstrap_ci(..., paired=False)`):** For independent groups $g = 1, \dots, G$ of sizes $n_g \ge 2$, bootstrap draws resample within each group independently, and jackknife leave-one-out replicates $\hat{\theta}_{g,(-i)}$ delete one element at a time from group $g$ while holding all other groups fixed, using Efron & Tibshirani's exact multi-sample influence scaling:

```math
U_{gi} = (n_g - 1)\bigl(\bar{\theta}_{g,(\cdot)} - \hat{\theta}_{g,(-i)}\bigr),
\qquad
a = \frac{\displaystyle\sum_{g=1}^G \frac{1}{n_g^3}\sum_{i=1}^{n_g} U_{gi}^3}{6\left(\displaystyle\sum_{g=1}^G \frac{1}{n_g^2}\sum_{i=1}^{n_g} U_{gi}^2\right)^{3/2}}
\tag{2.29}
```

(defaulting to $a = 0$ if the denominator sum is $\le 10^{-30}$). For 1-D arrays, 2-D row matrices, and `paired=True` tuples, resampling and leave-one-out jackknife operate on shared row indices using Eq. `(2.27)`.

### 4.3 BCa Bootstrap $p$ Value Inversion (`bca_bootstrap_pval`) — Eq. `(2.30)`

Matching R `boot.pval` for $B \ge 10$ finite bootstrap replicates and null value $\theta_0$ (default $0.0$), `bca_bootstrap_pval` defines the two-sided BCa interval $[L(\alpha), U(\alpha)]$ via Eq. `(2.26)`–`(2.28)` using `np.quantile` (falling back to percentile quantiles when $z_0$ or $a$ is unavailable or $\lvert 1 - a(z_0 + z_{\cdot}) \rvert \le 10^{-9}$) and finds the inverted two-sided $p$ value by 40-step bisection on $\alpha \in [10^{-10}, 1 - 10^{-10}]$:

```math
p_{\mathrm{BCa}} = \begin{cases}
1 & \theta_0 \in [L(1 - 10^{-10}),\, U(1 - 10^{-10})], \\
\dfrac{1}{B + 1} & \theta_0 \notin [L(10^{-10}),\, U(10^{-10})], \\[8pt]
\max\!\left(\dfrac{1}{B},\; \sup\bigl\lbrace \alpha \in (10^{-10}, 1 - 10^{-10}) : \theta_0 \in [L(\alpha), U(\alpha)] \bigr\rbrace\right) & \text{otherwise}.
\end{cases}
\tag{2.30}
```

---

## 5. Master Symbol Traceability Table

| Eq. | Mathematical Quantity | Python Function | Reference R Package |
|---|---|---|---|
| `(2.1)` | Exact signed-rank DP null distribution (with ties) | `nonparametric._signrank_exact_dist` | `stats::psignrank` / R 4.x `wilcox.test` |
| `(2.2)` | Exact rank-sum DP null distribution (with ties) | `nonparametric._wilcoxon_ranksum_exact_dist` | `stats::pwilcox` / R 4.x `wilcox.test` |
| `(2.3)`–`(2.4)` | Wilcoxon signed-rank test $(V, z, p, r_{\mathrm{rb}})$ | `nonparametric.wilcoxon_signed_rank_test` | `stats::wilcox.test`, `jaspTTests`, `jaspClassicalTests` |
| `(2.5)`–`(2.6)` | One-sample Hodges–Lehmann estimator & CI | `nonparametric.hodges_lehmann_one_sample` | `stats::wilcox.test` |
| `(2.7)` | Mann–Whitney $U$ & Kerby rank-biserial $r_{\mathrm{rb}}$ | `nonparametric.mann_whitney_u_test`, `mann_whitney_rank_biserial` | `stats::wilcox.test`, `jaspTTests` |
| `(2.8)`–`(2.9)` | Two-sample Hodges–Lehmann shift & CI | `nonparametric.hodges_lehmann_two_sample` | `stats::wilcox.test` |
| `(2.10)` | Levene / Brown–Forsythe / trimmed variance test | `nonparametric.levene_test` | `car::leveneTest` |
| `(2.11)` | Scale-invariant Pearson $r$ & correlation matrix | `correlations.safe_corrcoef_pair`, `safe_corrcoef_matrix` | `stats::cor` |
| `(2.12)` | Kendall concordance score vector $C_i$ | `correlations.concordance_vector` | `jaspRegression` |
| `(2.13)`–`(2.15)` | Spearman $p$ value (exact DP, AS 89, Student $t$) | `correlations.spearman_p_value` | `stats::cor.test` |
| `(2.16)`–`(2.17)` | Correlation CIs (Fisher $z$ & Kendall concordance SE) | `correlations.correlation_ci` | `jaspRegression` |
| `(2.18)`–`(2.19)` | Partial correlation & OLS residualization | `correlations.partial_corr_one`, `residualize_pair` | `ppcor::pcor.test` |
| `(2.20)` | Tukey–Kramer HSD pairwise comparisons | `posthoc.tukey_hsd` | `stats::TukeyHSD`, `emmeans` |
| `(2.21)` | Games–Howell unequal-variance comparisons | `posthoc.games_howell` | `jaspAnova` / `rstatix` |
| `(2.22)`–`(2.24)` | Dunnett test & 2D Gauss–Hermite × Gauss–Legendre CDF | `posthoc.dunnett_two_sided_p_and_crit`, `dunnett_test` | `multcomp::glht`, `emmeans` |
| `(2.25)` | Normal-scale bootstrap order-statistic interpolation | `resampling.boot_norm_inter` | `boot:::norm.inter` |
| `(2.26)`–`(2.28)` | Single-sample percentile & BCa bootstrap CI | `resampling.bca_ci_from_samples` | `boot::boot.ci` |
| `(2.29)` | Multi-sample stratified jackknife BCa CI | `resampling.bootstrap_ci` | `boot::boot.ci` |
| `(2.30)` | Two-sided BCa $p$ value inversion | `resampling.bca_bootstrap_pval` | `boot.pval::boot.pval` |

---

## 6. Known Differences vs. Reference R Packages

1. **Deterministic Dunnett 2D quadrature vs. randomized Genz–Bretz (`mvtnorm`):** R `multcomp` / `emmeans` rely on randomized quasi-Monte Carlo (`mvtnorm::pmvt`) whose last digits vary across calls. `dunnett_two_sided_p_and_crit` and the fallback path in `dunnett_test` evaluate the rank-1 multivariate $t$ CDF deterministically via $32 \times 32$ Gauss–Hermite × Gauss–Legendre quadrature, while the primary path in `dunnett_test` uses `scipy.stats.dunnett` seeded reproducibly via `rng=42`.
2. **Dual Wilcoxon tie regimes (`exact_ties`):** R 4.4 changed `stats::wilcox.test` to compute exact distributions in the presence of ties via Streitberg–Röhmel shift algorithms, whereas earlier R versions fell back to the continuity-corrected normal approximation. `jasp_stats.nonparametric` explicitly exposes both behaviors via `exact_ties=False` (for `jaspTTests` parity) and `exact_ties=True` (for R 4.x / `jaspClassicalTests` parity).
3. **Scale invariance across $10^{\pm 200}$:** `_hl_one_sample_asymp`, `_hl_two_sample_asymp`, `levene_test`, `safe_corrcoef_*`, `residualize_pair`, `partial_corr_one`, `tukey_hsd`, `games_howell`, and `dunnett_test` uniformly shift/scale inputs before squaring or root-finding, preventing overflow/underflow that occurs in base R `stats`, `car`, and `ppcor`.
4. **RNG stream for bootstrap resampling:** `bootstrap_ci` draws indices with NumPy PCG64 (`np.random.default_rng(seed)`) rather than R's Mersenne Twister (`boot::boot`), so bootstrap intervals agree up to Monte Carlo sampling error rather than exact draw-by-draw identity.

---

## 7. Primary References

- Best, D. J., & Roberts, D. E. (1975). Algorithm AS 89: The upper tail probabilities of Spearman's rho. *Journal of the Royal Statistical Society: Series C*, 24(3), 377–379.
- Brown, M. B., & Forsythe, A. B. (1974). Robust tests for the equality of variances. *Journal of the American Statistical Association*, 69(346), 364–367.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- Dunnett, C. W. (1955). A multiple comparison procedure for comparing several treatments with a control. *Journal of the American Statistical Association*, 50(272), 1096–1121.
- Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American Statistical Association*, 82(397), 171–185.
- Games, P. A., & Howell, J. F. (1976). Pairwise multiple comparison procedures with unequal $N$'s and/or variances: A Monte Carlo study. *Journal of Educational Statistics*, 1(2), 113–125.
- Hodges, J. L., & Lehmann, E. L. (1963). Estimates of location based on rank tests. *Annals of Mathematical Statistics*, 34(2), 598–611.
- Hollander, M., Wolfe, D. A., & Chicken, E. (2014). *Nonparametric Statistical Methods* (3rd ed.). Wiley.
- Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. *Comprehensive Psychology*, 3, Article 1.
- Kim, S. (2015). `ppcor`: An R package for a fast calculation to semi-partial correlation coefficients. *Communications for Statistical Applications and Methods*, 22(6), 665–674.
- Levene, H. (1960). Robust tests for equality of variances. In I. Olkin (Ed.), *Contributions to Probability and Statistics* (pp. 278–292). Stanford University Press.
- Pratt, J. W. (1959). Remarks on zeros and ties in the Wilcoxon signed rank procedures. *Journal of the American Statistical Association*, 54(287), 655–667.
- Tukey, J. W. (1949). Comparing individual means in the analysis of variance. *Biometrics*, 5(2), 99–114.
