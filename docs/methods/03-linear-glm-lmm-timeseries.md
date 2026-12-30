# Chapter 03 — Linear Design Matrices, GLMs, Linear Mixed Models, Time Series & Prophet

| Field | Value |
|---|---|
| **Engine Submodules** | `jasp_stats/{design,glm,lmm,timeseries,prophet}.py` |
| **Reference R Packages** | `stats`, `MASS`, `lme4`, `lmerTest`, `pbkrtest`, `imputeTS`, `stinepack`, `prophet`, `rstan`, `jaspAnova`, `jaspRegression`, `jaspMixedModels`, `jaspTimeSeries`, `jaspProphet` |
| **CI Linter** | [`check_classical_methods.py`](check_classical_methods.py) |
| **Tier 2 Analysis Cards** | `jasp-anova/docs/methods/*.md`, `jasp-regression/docs/methods/*.md`, `jasp-mixed-models/docs/methods/MixedModels*.md`, `jasp-frequencies/docs/methods/RegressionLogLinear.md`, `jasp-time-series/docs/methods/TimeSeriesClassical.md`, `jasp-prophet/docs/methods/Prophet.md`, `jasp-predictive-analytics/docs/methods/PredictiveAnalytics.md` |
| **Statistical Review** | *Code-grounded Tier 1 specification — awaiting statistical sign-off* |

---

## 1. Contrast Coding & Linear Model Design Matrices (`design.py`)

### 1.1 Factor Coding Matrices (`sum_contrast_matrix`, `helmert_contrast_matrix`, `poly_contrast_matrix`, `contrast_matrix`) — Eq. `(3.1)`–`(3.2)`

For a categorical factor with $k \ge 2$ ordered levels (returning a $1 \times 0$ matrix when $k = 1$ unless `scheme="cell_means"`), `contrast_matrix(k, scheme, ref)` constructs the $k \times (k-1)$ (or $k \times k$ for `"cell_means"`) R-compatible coding matrix $C$:

```math
C^{\mathrm{sum}}_{ij} = \begin{cases}
1 & i = j,\; 1 \le i \le k - 1, \\
-1 & i = k, \\
0 & \text{otherwise},
\end{cases}
\qquad
C^{\mathrm{helmert}}_{ij} = \begin{cases}
-1 & i \le j, \\
j & i = j + 1, \\
0 & i > j + 1,
\end{cases}
\tag{3.1}
```

matching R `contr.sum` and unnormalized `contr.helmert`. Treatment coding (`"treatment"`, reference index $r \in \lbrace 0, \dots, k-1 \rbrace$, supporting negative indexing) drops column $r$ from $I_k$; `"sas"` sets $r = k - 1$ (R `contr.SAS`); `"cell_means"` returns $I_k$.

**Orthogonal polynomial contrasts (`poly_contrast_matrix`, matching R `contr.poly`):** Centering $x_i = i - \frac{k+1}{2}$ ($i = 1, \dots, k$), forming the Vandermonde matrix $V_{i,d} = x_i^d$ ($d = 0, \dots, k-1$), and computing its QR factorization $V = Q R$:

```math
C^{\mathrm{poly}}_{\cdot, d} = \mathrm{sign}\bigl(Q_{k, d}\bigr)\, Q_{\cdot, d},
\qquad
d = 1, \dots, k - 1,
\tag{3.2}
```

ensuring unit-norm mutually orthogonal columns with positive final entry.

### 1.2 Planned Contrast Weight Matrices (`build_contrast_matrix`) — Eq. `(3.3)`

`build_contrast_matrix(levels, contrast_type)` generates the $k \times (k - 1)$ planned-contrast weight matrix $W$ (columns correspond to contrasts) and comparison labels for all six `jaspAnova` contrast schemes:

| `contrast_type` | Column $j \in \lbrace 1, \dots, k-1 \rbrace$ Entries $W_{\cdot, j}$ | Comparison Label |
|---|---|---|
| `"deviation"` | $W_{j+1, j} = (k - 1)/k$, $W_{i, j} = -1/k$ ($i \neq j + 1$) | `level[j+1] - grand` |
| `"simple"` | $W_{1, j} = -1$, $W_{j+1, j} = +1$, else $0$ | `level[j+1] - level[1]` |
| `"helmert"` | Reverse rows & columns of max-normalized $C^{\mathrm{helmert}}$: $W_{j, j} = 1$, $W_{i, j} = -\frac{1}{k - j}$ ($i > j$) | `level[j] - subsequent` |
| `"repeated"` | $W_{j, j} = +1$, $W_{j+1, j} = -1$, else $0$ | `level[j] - level[j+1]` |
| `"difference"` | Max-normalized $C^{\mathrm{helmert}}$: $W_{i, j} = -\frac{1}{j}$ ($i \le j$), $W_{j+1, j} = 1$ | `level[j+1] - preceding` |
| `"polynomial"` | $C^{\mathrm{poly}}_{\cdot, j}$ from Eq. `(3.2)` | `linear`, `quadratic`, `cubic`, ... |

```math
\psi_j = \sum_{i=1}^k W_{i, j}\, \mu_i,
\qquad
\sum_{i=1}^k W_{i, j} = 0 \quad (j = 1, \dots, k - 1).
\tag{3.3}
```

### 1.3 Pure-NumPy Design Assembly & Rank Selection (`build_design_matrix`, `qr_independent_cols`, `parse_custom_contrasts`) — Eq. `(3.4)`–`(3.5)`

`build_design_matrix` preserves explicit `factor_levels` (or order of first appearance — never alphabetically sorting categorical levels). Intercept-free models expand the first main-effect factor to `"cell_means"`; `"sum"`-coded multi-factor interactions expand a factor to `"cell_means"` whenever the complementary lower-order factor subset is absent from the formula (matching R `model.matrix` marginality rules). Repeated numeric terms `[x, x]` emit $x^2$. Interaction blocks combine component matrices $M^{(1)}, M^{(2)}$ via column-wise Khatri–Rao products with the earlier factor varying fastest:

```math
\bigl(M^{(1)} \odot_{\mathrm{R}} M^{(2)}\bigr)_{r,\, (j - 1) p_1 + i} = M^{(1)}_{r, i}\, M^{(2)}_{r, j},
\qquad
1 \le i \le p_1,\; 1 \le j \le p_2.
\tag{3.4}
```

**Scale-invariant column independence (`qr_independent_cols`):** Processes columns $j = 0, \dots, p - 1$ left-to-right via Modified Gram–Schmidt after infinity-norm scaling $v_0 = X_{\cdot j} / \max\lvert X_{\cdot j} \rvert$ (skipping zero/non-finite columns or $\lVert v_0 \rVert_2 \le 10^{-12}$):

```math
v_{\perp} = v_0 - \sum_{q \in \mathcal{Q}} (q^\top v_0)\, q,
\qquad
\text{keep } j \iff \lVert v_{\perp} \rVert_2 > \mathrm{tol} \cdot \lVert v_0 \rVert_2 \quad (\mathrm{tol} = 10^{-7}),
\tag{3.5}
```

appending $v_{\perp} / \lVert v_{\perp} \rVert_2$ to $\mathcal{Q}$ when retained.

**Custom contrast parsing (`parse_custom_contrasts`):** Parses either UI dict rows (`isContrast`, `name`, `values`, optional `levels`) or numeric/string sequences, supporting finite floats and rational fractions `a/b` (or a caller-supplied `eval_fn`), remapping weights to `expected_levels` when row level labels are permuted, and filtering out invalid or all-zero contrast rows.

---

## 2. Generalized Linear Models & Ordinal Cumulative-Link MLE (`glm.py`)

### 2.1 Exponential Dispersion Families & Link Primitives — Eq. `(3.6)`–`(3.7)`

`glm.py` implements all five R `stats::glm` exponential dispersion families (`gaussian`, `binomial`, `poisson`, `gamma`, `inverse_gaussian`) with weighted unit deviances $w_i d(y_i, \mu_i)$ (`unit_deviance`) and signed deviance residuals $r_{D,i} = \mathrm{sign}(y_i - \mu_i)\sqrt{w_i d(y_i, \mu_i)}$ (`deviance_resid`):

| Family | Default Link | Variance $V(\mu)$ | Weighted Unit Deviance $w_i d(y_i, \mu_i)$ |
|---|---|---|---|
| `gaussian` | `identity` | $1$ | $w_i (y_i - \mu_i)^2$ |
| `binomial` | `logit` | $\mu(1 - \mu)$ | $2 w_i \bigl[y_i \ln(y_i/\mu_i) + (1 - y_i)\ln((1 - y_i)/(1 - \mu_i))\bigr]$ |
| `poisson` | `log` | $\mu$ | $2 w_i \bigl[y_i \ln(y_i/\mu_i) - (y_i - \mu_i)\bigr]$ |
| `gamma` | `inverse` | $\mu^2$ | $2 w_i \bigl[-\ln(y_i/\mu_i) + (y_i - \mu_i)/\mu_i\bigr]$ |
| `inverse_gaussian` | `1/mu^2` | $\mu^3$ | $w_i (y_i - \mu_i)^2 / (y_i \mu_i^2)$ |

```math
D(y, \mu; w) = \sum_{i=1}^n w_i\, d(y_i, \mu_i),
\qquad
r_{D, i} = \mathrm{sign}(y_i - \mu_i)\sqrt{\max\bigl(w_i\, d(y_i, \mu_i),\, 0\bigr)}.
\tag{3.6}
```

All nine R link functions (`link_fun`, `link_inv`, `dmu_deta`) apply domain guards (`1e-15` probability/positivity floors and linear-predictor clips) to prevent overflow during IRLS iterations:

| Link | $g(\mu) = \eta$ | $g^{-1}(\eta) = \mu$ | $d\mu / d\eta$ | $\eta$ Clip in `link_inv` |
|---|---|---|---|---|
| `identity` | $\mu$ | $\eta$ | $1$ | none |
| `log` | $\ln\mu$ | $e^\eta$ | $\mu$ | $[-30, 30]$ |
| `sqrt` | $\sqrt{\mu}$ | $\max(\eta, 10^{-8})^2$ | $2\sqrt{\mu}$ | $\ge 10^{-8}$ |
| `inverse` | $1/\mu$ | $1/\eta$ | $-\mu^2$ | $\lvert \eta \rvert \ge 10^{-12}$ |
| `1/mu^2` | $1/\mu^2$ | $1/\sqrt{\eta}$ | $-\frac{1}{2}\mu^3$ | $\ge 10^{-12}$ |
| `logit` | $\ln\bigl(\frac{\mu}{1-\mu}\bigr)$ | $\mathrm{expit}(\eta)$ | $\mu(1 - \mu)$ | $[-35, 35]$ |
| `probit` | $\Phi^{-1}(\mu)$ | $\Phi(\eta)$ | $\phi(\eta)$ | $[-30, 30]$ |
| `cauchit` | $\tan(\pi(\mu - \frac{1}{2}))$ | $\frac{1}{2} + \frac{1}{\pi}\arctan(\eta)$ | $\frac{1}{\pi(1 + \eta^2)}$ | $[-30, 30]$ |
| `cloglog` | $\ln(-\ln(1 - \mu))$ | $1 - \exp(-e^\eta)$ | $(1 - \mu) e^\eta$ | $[-30, 7]$ |

```math
\eta_i = x_i^\top \beta + o_i,
\qquad
\mu_i = g^{-1}(\eta_i),
\qquad
\mathrm{Var}(Y_i) = \frac{\phi}{w_i}\, V(\mu_i).
\tag{3.7}
```

### 2.2 Damped IRLS Solver & Separation Guard (`fit_glm_irls`) — Eq. `(3.8)`–`(3.11)`

Matching R `stats::glm.fit` (given weights $w_i \ge 0$, optional offset $o_i$, `max_iter=50`, `tol=1e-10`):

1. **Preprocessing:** For `gaussian` with `identity` link, rescales $y$ and $o$ by $y_{\mathrm{scale}} = \max\lvert y_i \rvert$ whenever outside $[10^{-4}, 10^4]$. Scales columns of $X$ by $c_j = \max\lvert X_{\cdot j} \rvert$ and selects $r$ linearly independent columns via `qr_independent_cols(Xs * sqrt(w), tol=1e-7)`. Gaussian-identity solves directly in 1 step via reduced QR of $W^{1/2} X_a$.
2. **Initialization:** Matches R `family$initialize`: $\mu^{(0)} = (w y + 0.5)/(w + 1)$ (binomial), $y + 0.1$ (Poisson), $\max(y, 10^{-4})$ (Gamma / Inverse Gaussian), or $y$ guarded for the link domain (Gaussian), falling back to constant $\bar{y}$ if initial $\eta^{(0)}$ or $\mu^{(0)}$ violates domain constraints.
3. **Damped IRLS step:** At iteration $t$, form working weights $W_i$ and adjusted dependent variable $z_i$, solve the weighted least squares normal equations for $\beta_{\mathrm{new}}$, and backtrack along $\beta^{(t)} + \alpha (\beta_{\mathrm{new}} - \beta^{(t)})$ with $\alpha = 2^{-h}$ ($h = 0, \dots, 24$) until `_valid_eta`, `_valid_mu`, and $D(\beta_{\mathrm{cand}}) \le D^{(t)} + 10^{-7}$ (always accepting the first valid step at $t = 0$):

```math
W_i^{(t)} = w_i \max\!\left(\frac{(d\mu_i / d\eta_i)^2}{V(\mu_i)},\, 10^{-14}\right),
\qquad
z_i^{(t)} = (\eta_i^{(t)} - o_i) + \frac{y_i - \mu_i^{(t)}}{d\mu_i / d\eta_i},
\qquad
\beta_{\mathrm{new}} = \arg\min_{\beta} \bigl\lVert (W^{(t)})^{1/2}(X_a \beta - z^{(t)}) \bigr\rVert_2^2.
\tag{3.8}
```

Convergence holds when $\alpha = 1$, $\lvert D^{(t+1)} - D^{(t)} \rvert / (0.1 + \lvert D^{(t+1)} \rvert) < \mathrm{tol}$, and $\lVert \Delta \beta \rVert_\infty < \max(10 \mathrm{tol}, 10^{-8})$.

4. **Complete-separation detection (binary binomial):** On observations with $w_i > 0$ and $y_i \in \lbrace 0, 1 \rbrace$, `separated=True` (forcing `converged=False`) is triggered during iteration whenever every signed margin is strictly positive alongside diverging coefficients or linear predictors (or strictly positive margins at termination):

```math
\min_{i : w_i > 0} (2 y_i - 1)\,\eta_i > 0
\quad \text{and} \quad
\Bigl(\lVert \hat{\beta}_s \rVert_\infty > 15 \;\lor\; \max_{i : w_i > 0} \lvert \eta_i \rvert > 18\Bigr).
\tag{3.9}
```

5. **Dispersion, covariance, null deviance, log-likelihood & IC:** With $n_+ = \sum_i \mathbf{1}[w_i > 0]$ and $\mathrm{df}_{\mathrm{resid}} = \max(n_+ - r, 0)$, dispersion is $\hat{\phi} = 1$ for binomial/Poisson and Pearson $\hat{\phi} = \frac{1}{\mathrm{df}_{\mathrm{resid}}}\sum_i w_i (y_i - \hat{\mu}_i)^2 / V(\hat{\mu}_i)$ otherwise; parameter covariance uses the QR factor $R_f$ of $W^{1/2} X_a$:

```math
\widehat{\mathrm{Cov}}(\hat{\beta}_a) = \hat{\phi}\, D_{\mathrm{sc}}\, (R_f^{-1} R_f^{-\top})\, D_{\mathrm{sc}},
\qquad
(D_{\mathrm{sc}})_{jj} = \frac{y_{\mathrm{scale}}}{c_j},
\tag{3.10}
```

with exact family log-likelihoods matching R `stats::logLik.glm` (`k_ll = r` for binomial/Poisson, `r + 1` for Gaussian/Gamma/Inverse Gaussian):

```math
\ell = \begin{cases}
\tfrac{1}{2}\Bigl[\sum_{w_i > 0}\ln w_i - n_+\bigl(\ln(2\pi) + 1 - \ln n_+ + \ln D\bigr)\Bigr] & \text{Gaussian}, \\[4pt]
\sum_i \Bigl[\ln\binom{m_i}{k_i} + k_i \ln\hat{\mu}_i + (m_i - k_i)\ln(1 - \hat{\mu}_i)\Bigr] & \text{Binomial (integer trials } m_i = w_i \text{)}, \\[4pt]
\sum_i w_i \bigl(y_i \ln\hat{\mu}_i - \hat{\mu}_i - \ln\Gamma(y_i + 1)\bigr) & \text{Poisson}, \\[4pt]
\sum_i w_i \ln f_{\mathrm{Gamma}}\bigl(y_i;\, \text{shape}=\hat{\phi}_{\mathrm{MLE}}^{-1},\, \text{scale}=\hat{\mu}_i \hat{\phi}_{\mathrm{MLE}}\bigr) & \text{Gamma } (\hat{\phi}_{\mathrm{MLE}} = D / \sum w_i), \\[4pt]
-\tfrac{1}{2}\Bigl[(\sum w_i)\bigl(\ln(2\pi D / \sum w_i) + 1\bigr) + 3\sum_i w_i \ln y_i\Bigr] & \text{Inverse Gaussian},
\end{cases}
\tag{3.11}
```

and $\mathrm{AIC} = -2\ell + 2 k_{\mathrm{ll}}$, $\mathrm{BIC} = -2\ell + k_{\mathrm{ll}} \ln n_+$.

### 2.3 Cumulative-Link Ordinal Regression (`fit_polr`, `MASS::polr` Parity) — Eq. `(3.12)`–`(3.14)`

For an ordered outcome $Y_i \in \lbrace 0, 1, \dots, J - 1 \rbrace$ ($q = J - 1$ strictly increasing thresholds $\zeta_0 < \dots < \zeta_{q-1}$) and intercept-free predictors $X \in \mathbb{R}^{n \times k}$ ($n > k + q$), the cumulative-link model is:

```math
P(Y_i \le j \mid x_i) = F(\zeta_j - x_i^\top \beta),
\qquad
p_i(\beta, \zeta) = F(\zeta_{Y_i} - x_i^\top \beta) - F(\zeta_{Y_i - 1} - x_i^\top \beta),
\tag{3.12}
```

with boundary conventions $F(\zeta_{-1} - \eta) = 0$ and $F(\zeta_q - \eta) = 1$, supporting `logit`, `probit`, `cloglog`, and `cauchit` with exact analytic triples $(F, f, f')$ (`_polr_cdf_pdf_dpdf`).

**Two-stage optimization:** Columns of $X$ are normalized by $c_j = \max\lvert X_{\cdot j} \rvert$ (verifying full rank). Empirical cumulative weights initialize $\zeta^{(0)} = g(\hat{F}_{\mathrm{emp}})$, mapped to unconstrained coordinates $u = (\beta_s, \tau_0, \dots, \tau_{q-1})$ via:

```math
\zeta_0 = \tau_0,
\qquad
\zeta_j = \zeta_0 + \sum_{m=1}^j \exp(\tau_m) \quad (j = 1, \dots, q - 1).
\tag{3.13}
```

Stage 1 minimizes the weighted negative log-likelihood $-\sum_i w_i \ln p_i$ via BFGS (`gtol=1e-10`) using exact reverse-cumulative chain-rule gradients. Stage 2 polishes directly in $(\beta_s, \zeta)$ using the exact analytic observed Hessian $H = \nabla^2(-\ell)$ (`_polr_nll_grad_hess`) for up to 35 damped Newton–Raphson iterations (backtracking to maintain $\zeta_{j} - \zeta_{j-1} > 10^{-12}$ and non-increasing NLL) until $\lVert \nabla \rVert_\infty < 10^{-11}$. Covariance and SEs invert the exact observed Hessian rescaled to original units:

```math
\widehat{\mathrm{Cov}}(\hat{\beta}, \hat{\zeta}) = S_{\mathrm{sc}}\, H^{-1}\, S_{\mathrm{sc}},
\qquad
S_{\mathrm{sc}} = \mathrm{diag}(c_1^{-1}, \dots, c_k^{-1}, 1, \dots, 1),
\qquad
\mathrm{AIC} = -2\ell + 2(k + q).
\tag{3.14}
```

---

## 3. Linear Mixed Models: Bates `lme4` Profiled REML/ML, Satterthwaite & Kenward–Roger (`lmm.py`)

### 3.1 Hierarchical Specification & Relative Covariance Factor (`precompute_lmm_cross`, `eval_profiled`) — Eq. `(3.15)`–`(3.17)`

Following Bates, Mächler, Bolker, & Walker (2015), a Linear Mixed Model with $G$ random-effect blocks `(z_rows | group)` (having $J_g$ groups and dimension $q_g$, total $q_{\mathrm{tot}} = \sum_g J_g q_g$) is parameterized via spherical random effects $u$ and block-diagonal lower-triangular relative covariance factor $\Lambda_\theta$:

```math
y = X\beta + Z \Lambda_\theta u + \varepsilon,
\qquad
u \sim \mathcal{N}(0, \sigma^2 I_{q_{\mathrm{tot}}}),
\qquad
\varepsilon \sim \mathcal{N}(0, \sigma^2 I_n),
\qquad
\Lambda_\theta = \mathrm{blockdiag}_{g=1}^G \bigl(I_{J_g} \otimes T_g\bigr),
\tag{3.15}
```

where each $T_g \in \mathbb{R}^{q_g \times q_g}$ is lower-triangular with non-negative diagonal entries stacked into $\theta \in \mathbb{R}^m$ ($b = \Lambda_\theta u$, marginal covariance $\Sigma = \sigma^2(I_n + Z\Lambda_\theta \Lambda_\theta^\top Z^\top)$).

`precompute_lmm_cross` forms sufficient cross-products $(Z^\top Z, Z^\top X, Z^\top y, X^\top X, X^\top y, y^\top y)$ once before optimization (materializing dense $Z^\top Z$ when $q_{\mathrm{tot}} \le 1500$, else sparse CSC). For any $\theta$, `eval_profiled` computes the penalized Cholesky factor $L_\theta$ and fixed-effect Schur complement $R_X$:

```math
L_\theta L_\theta^\top = \Lambda_\theta^\top Z^\top Z \Lambda_\theta + I_{q_{\mathrm{tot}}},
\qquad
L_\theta c_u = \Lambda_\theta^\top Z^\top y,
\qquad
L_\theta R_{ZX} = \Lambda_\theta^\top Z^\top X,
\qquad
R_X^\top R_X = X^\top X - R_{ZX}^\top R_{ZX},
\tag{3.16}
```

dispatching across three algebraic specializations: (i) $O(J)$ diagonal / $O(J q^3)$ block-Cholesky for single-block models, (ii) dense Cholesky for multi-block models with $q_{\mathrm{tot}} \le 1500$, and (iii) sparse `scipy.sparse.linalg.splu` for $q_{\mathrm{tot}} > 1500$ (with jitter/eigenvalue repair via `_safe_cho_factor_upper` if $R_X^\top R_X$ is near-singular). Solving $R_X^\top R_X \hat{\beta}(\theta) = X^\top y - R_{ZX}^\top c_u$, the profiled penalized weighted residual sum of squares $r^2(\theta)$ and profiled deviance / REML criterion are:

```math
r^2(\theta) = \max\!\Bigl(y^\top y - \lVert c_u \rVert_2^2 - \hat{\beta}(\theta)^\top (X^\top y - R_{ZX}^\top c_u),\, 10^{-300}\Bigr),
\qquad
\hat{\sigma}^2(\theta) = \frac{r^2(\theta)}{\mathrm{df}_r},
```

```math
d_{\mathrm{prof}}(\theta) = \begin{cases}
2\ln\lvert L_\theta \rvert + 2\ln\lvert R_X \rvert + (n - p)\!\left[1 + \ln\!\left(\dfrac{2\pi\, r^2(\theta)}{n - p}\right)\right] & \text{REML } (\mathrm{df}_r = n - p), \\[10pt]
2\ln\lvert L_\theta \rvert + n\!\left[1 + \ln\!\left(\dfrac{2\pi\, r^2(\theta)}{n}\right)\right] & \text{ML } (\mathrm{df}_r = n).
\end{cases}
\tag{3.17}
```

Conditional modes satisfy $L_\theta^\top \hat{u} = c_u - R_{ZX}\hat{\beta}$ and unscaled fixed-effect covariance is $(R_X^\top R_X)^{-1}$.

### 3.2 Optimization, Scale Invariance & Nakagawa–Schielzeth $R^2$ (`fit_lmm`) — Eq. `(3.18)`–`(3.19)`

`fit_lmm` checks identifiability ($J_g q_g < n$ per block), extracts linearly independent columns of $X$ via Eq. `(3.5)`, and rescales $y$ (and columns of $X$) whenever magnitudes exceed $10^{30}$ or fall below $10^{-30}$, adding the exact Jacobian shift back to the criterion:

```math
d_{\mathrm{orig}} = d_{\mathrm{work}} + 2\,\mathrm{df}_r \ln y_{\mathrm{scale}} + 2\,\mathbf{1}[\mathrm{REML}]\sum_{j=1}^{p_k} \ln x_{\mathrm{scale}, j},
\qquad
\ell = -\frac{1}{2} d_{\mathrm{orig}},
\qquad
\mathrm{df}_{\mathrm{model}} = p_k + m + 1.
\tag{3.18}
```

`_optimize_theta` selects the best diagonal starting scale from $\lbrace 0.1, 0.5, 1.0, 2.5 \rbrace$, optimizes $\theta$ via L-BFGS-B (`ftol=1e-12, gtol=1e-8, maxiter=300`) with diagonal lower bounds $\ge 0$, and when `polish=True` and $m \le 12$, performs a boundary-clamped Nelder–Mead polish (`xatol=1e-9, fatol=1e-9`). A fit is flagged `is_singular=True` if any random-effect SD $< 10^{-4}$ or any eigenvalue of $G_g = \hat{\sigma}^2 T_g T_g^\top$ is $\le 10^{-8}\max(\max\mathrm{diag}(G_g), 1)$.

**Nakagawa & Schielzeth (2013) $R^2$:** Evaluated in scaled working units with $\sigma_f^2 = \mathrm{Var}(X\hat{\beta}; \mathrm{ddof}=0)$ and $\sigma_r^2 = \sum_g \frac{1}{n}\sum_{i=1}^n z_{gi}^\top G_g z_{gi}$:

```math
R^2_{\mathrm{marginal}} = \frac{\sigma_f^2}{\sigma_f^2 + \sigma_r^2 + \hat{\sigma}^2},
\qquad
R^2_{\mathrm{conditional}} = \frac{\sigma_f^2 + \sigma_r^2}{\sigma_f^2 + \sigma_r^2 + \hat{\sigma}^2}.
\tag{3.19}
```

### 3.3 Satterthwaite Denominator Degrees of Freedom (`satterthwaite_contrast`, `satterthwaite_1d_dfs`) — Eq. `(3.20)`–`(3.21)`

Matching R `lmerTest` (Kuznetsova, Brockhoff, & Christensen, 2017) on the variance-parameter vector $\psi = (\theta^\top, \sigma)^\top \in \mathbb{R}^{m+1}$:

1. Form the unprofiled deviance $d(\psi) = 2\ln\lvert L_\theta \rvert + 2\mathbf{1}[\mathrm{REML}]\ln\lvert R_X \rvert + \mathrm{df}_r \ln(2\pi \sigma^2) + r^2(\theta)/\sigma^2$, compute its symmetric central finite-difference Hessian $H_\psi$ with step $h_i = 10^{-4}\max(1, \lvert \psi_i \rvert)$ (capping $h_{m+1} \le 0.25\max(\sigma, 10^{-8})$), and obtain the asymptotic covariance via truncated eigendecomposition ($\lambda_k > \max(10^{-10}, 10^{-9}\lambda_{\max})$):

```math
\widehat{\mathrm{Cov}}(\hat{\psi}) = 2\, H_\psi^+,
\qquad
\frac{\partial V}{\partial \theta_i} \approx \frac{V(\theta + h_i e_i) - V(\theta - h_i e_i)}{2 h_i},
\qquad
\frac{\partial V}{\partial \sigma} = \frac{2}{\sigma}\, V.
\tag{3.20}
```

2. For a full-row-rank contrast matrix $C \in \mathbb{R}^{r \times p_k}$ (reduced via SVD with relative tolerance $10^{-10}$), eigendecompose $C V C^\top = Q \Lambda Q^\top$ ($\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_r)$, floored at $10^{-15}$), set $C_{\mathrm{orth}} = Q^\top C$ with rows $c_m^\top$, and form $g_m = \bigl(c_m^\top (\partial V / \partial \psi_k) c_m\bigr)_{k=1}^{m+1}$:

```math
F = \frac{1}{r}\sum_{m=1}^r \frac{(c_m^\top \hat{\beta})^2}{\lambda_m},
\qquad
\nu_m = \max\!\left(1,\, \frac{2 \lambda_m^2}{g_m^\top \widehat{\mathrm{Cov}}(\hat{\psi})\, g_m}\right),
\qquad
\mathrm{df}_2 = \begin{cases}
\nu_1 & r = 1, \\
\dfrac{2 E}{E - r} & r > 1,\; \min_m \nu_m > 2,\; E = \sum_{m=1}^r \dfrac{\nu_m}{\nu_m - 2} > r, \\
2 & \text{otherwise},
\end{cases}
\tag{3.21}
```

with fallback $\nu_m = \max(n - p_k, 1)$ when $g_m^\top \widehat{\mathrm{Cov}}(\hat{\psi}) g_m \le 10^{-18}$. `satterthwaite_1d_dfs` applies the $r = 1$ formula directly to each row of a contrast matrix.

### 3.4 Kenward–Roger Adjusted Covariance & $F$ Test (`kenward_roger_vcov`, `kenward_roger_contrast`, `kenward_roger_1d_dfs`) — Eq. `(3.22)`–`(3.23)`

Matching R `pbkrtest::KRmodcomp` (Kenward & Roger, 1997; Halekoh & Højsgaard, 2014). Let $\tilde{Z} = Z \Lambda_\theta$ and apply the Woodbury identity $\Sigma^{-1} M = \sigma^{-2}[M - \tilde{Z}(L_\theta L_\theta^\top)^{-1}\tilde{Z}^\top M]$. Parameterizing $\Sigma(\tau) = \sum_{r=1}^{n_{\mathrm{par}}} \tau_r G_r$ linearly over the unique entries of each random-effect covariance block $G_g$ plus residual variance $G_{\mathrm{resid}} = I_n$, let $\Phi = (X^\top \Sigma^{-1} X)^{-1}$, $P = \Sigma^{-1} - \Sigma^{-1} X \Phi X^\top \Sigma^{-1}$, $P_r = X^\top \Sigma^{-1} G_r \Sigma^{-1} X$, and $Q_{rs} = X^\top \Sigma^{-1} G_r \Sigma^{-1} G_s \Sigma^{-1} X$. The expected REML Fisher information is $(I_E)_{rs} = \frac{1}{2}\mathrm{tr}(P G_r P G_s)$, yielding $W = I_E^+$ (`pinv(..., rcond=1e-11)`) and the small-sample adjusted covariance:

```math
\Phi_A = \Phi + 2\Phi \left[\sum_{r=1}^{n_{\mathrm{par}}}\sum_{s=1}^{n_{\mathrm{par}}} W_{rs}\bigl(Q_{rs} - P_r \Phi P_s\bigr)\right] \Phi.
\tag{3.22}
```

For a contrast $C$ of rank $\ell$, let $F_A = \frac{1}{\ell}(C\hat{\beta})^\top (C \Phi_A C^\top)^{-1} (C\hat{\beta})$, $\Theta = C^\top (C\Phi C^\top)^{-1} C$, $T_r = \Theta \Phi P_r \Phi$, $A_1 = \sum_{r,s} W_{rs} \mathrm{tr}(T_r)\mathrm{tr}(T_s)$, and $A_2 = \sum_{r,s} W_{rs} \mathrm{tr}(T_r T_s)$. For $\ell = 1$, $\mathrm{df}_2 = 2 / A_2$ and $\lambda = 1$ (fallback $\max(n - p_k, 1)$ when $A_2 \le 10^{-14}$). For $\ell > 1$:

```math
B = \frac{A_1 + 6 A_2}{2\ell},
\qquad
g = \frac{(\ell + 1) A_1 - (\ell + 4) A_2}{(\ell + 2) A_2},
\qquad
(c_1, c_2, c_3) = \frac{(g,\; \ell - g,\; \ell + 2 - g)}{3\ell + 2(1 - g)},
```

```math
E^{\ast} = \frac{1}{1 - A_2 / \ell},
\qquad
V^{\ast} = \frac{2}{\ell}\,\frac{1 + c_1 B}{(1 - c_2 B)^2 (1 - c_3 B)},
\qquad
\rho = \frac{V^{\ast}}{2 (E^{\ast})^2 / \ell},
\qquad
\mathrm{df}_2 = 4 + \frac{\ell + 2}{\rho - 1},
\qquad
F_{\mathrm{KR}} = \frac{\mathrm{df}_2}{E^{\ast}(\mathrm{df}_2 - 2)}\, F_A.
\tag{3.23}
```

If $\rho \le 1 + 10^{-12}$, `df2` falls back to $\max(n - p_k, 1)$ and $\lambda = 1$. `kenward_roger_1d_dfs` evaluates $\mathrm{SE}_{\mathrm{KR}, i} = \sqrt{c_i^\top \Phi_A c_i}$ and $\mathrm{df}_{2,i}$ for each 1D contrast row.

---

## 4. Time-Series Primitives, Smoothers & Imputation (`timeseries.py`)

### 4.1 Cleveland LOESS & Polynomial Smoothers (`loess_eval_weights`, `loess_1d`, `fit_smoother_1d`) — Eq. `(3.24)`–`(3.25)`

Both $x$ and $y$ are shifted and scaled to $[-1, 1]$ prior to fitting for extreme-scale invariance. Given `span` (default $0.75$), the neighborhood size is $q = \max(3, \min(n, \lfloor \mathrm{span} \cdot n \rfloor))$. At evaluation point $x_0$, let $\mathcal{N}_q(x_0)$ be the $q$ nearest points with $d_{\max} = \max_{i \in \mathcal{N}_q} \lvert x_i - x_0 \rvert$, normalized offsets $u_i = \lvert x_i - x_0 \rvert / d_{\max}$, and Cleveland's tricube kernel:

```math
w_i(x_0) = (1 - u_i^3)^3\, \mathbf{1}[u_i < 1],
\qquad
l(x_0)^\top = e_1^\top (X_0^\top W_0 X_0)^{-1} X_0^\top W_0,
\tag{3.24}
```

where $X_0$ has columns $[1, (x_i - x_0)/d_{\max}, ((x_i - x_0)/d_{\max})^2]$ (gracefully downgrading polynomial degree $2 \to 1 \to 0$ if fewer than 3 unique points have positive weight or $\kappa(X_0^\top W_0 X_0) \ge 10^{10}$, and inflating $d_{\max}$ by $1.0001$ if fewer than $\min(3, q)$ points receive strictly positive weight).

- **Exact trace degrees of freedom ($n \le 800$):** Stacking row weights into the smoother matrix $L \in \mathbb{R}^{n \times n}$ with $M = (I_n - L)^\top (I_n - L)$:

```math
\delta_1 = \max\bigl(1,\, \mathrm{tr}(M)\bigr),
\qquad
\delta_2 = \max\bigl(1,\, \mathrm{tr}(M^2)\bigr),
\qquad
\mathrm{df}_{\mathrm{eff}} = \max\!\left(1,\, \frac{\delta_1^2}{\delta_2}\right),
\qquad
\mathrm{SE}\bigl(\hat{y}(x_0)\bigr) = \sqrt{\frac{\lVert y - L y \rVert_2^2}{\delta_1}}\,\lVert l(x_0) \rVert_2.
\tag{3.25}
```

- **Large sample local sandwich fallback ($n > 800$):** Sets $\mathrm{df}_{\mathrm{eff}} = \max(1, n - 4)$ and evaluates local regularized variance $s^2 (X_0^\top W_0 X_0 + 10^{-12} I)^{-1} (X_0^\top W_0^2 X_0) (X_0^\top W_0 X_0 + 10^{-12} I)^{-1}$ at entry $(0, 0)$ with local $s^2 = \sum w_i r_i^2 / \max(1, \sum w_i - (d + 1))$.

`fit_smoother_1d` dispatches `"loess"` / `"smooth"` / `"gam"` (downgrading to `"lm"` if $n < 4$ or fewer than 3 unique $x$ values), `"lm"` / `"linear"` / `"regression"` (degree 1), `"quadratic"` (degree 2), and `"cubic"` (degree 3) on an 80-point grid with pointwise $t$ confidence bands $\hat{y} \pm t_{1-\alpha/2, \mathrm{df}} \mathrm{SE}$.

### 4.2 Complete-Series Policy, ACF, PACF, Bartlett Bounds & Lag Matrices — Eq. `(3.26)`–`(3.28)`

- **`complete_series`:** Rejects series containing $\pm\infty$, zero finite values, fewer than 2 retained observations, or zero variation. Retains either all non-`NaN` observations (`missing_values="listwise"`) or the longest contiguous non-`NaN` run (`missing_values="longest"`), returning an explanatory `note` when observations were omitted.
- **Sample ACF (`compute_sample_acf`, matching R `stats::acf`):** Centers and scales $u_t = (y_t - \bar{y}) / \max_s \lvert y_s - \bar{y} \rvert$ ($t = 1, \dots, n$) and evaluates for $k = 0, \dots, L$ where $L = \min(\max(1, L_{\max}), n - 1)$ for requested `max_lag` $= L_{\max}$:

```math
r_k = \frac{\displaystyle\sum_{t=1}^{n-k} u_t\, u_{t+k}}{\displaystyle\sum_{t=1}^n u_t^2},
\qquad
r_0 = 1.
\tag{3.26}
```

- **Durbin–Levinson PACF (`compute_sample_pacf`, matching R `stats::pacf`):** Initializes $\phi_{1,1} = r_1$ and recurses for $k = 2, \dots, L$ (stopping with `NaN` if denominator $\lvert 1 - \sum_{j=1}^{k-1} \phi_{k-1,j} r_j \rvert < 10^{-15}$):

```math
\phi_{k,k} = \frac{r_k - \displaystyle\sum_{j=1}^{k-1} \phi_{k-1, j}\, r_{k-j}}{1 - \displaystyle\sum_{j=1}^{k-1} \phi_{k-1, j}\, r_j},
\qquad
\phi_{k, j} = \phi_{k-1, j} - \phi_{k, k}\,\phi_{k-1, k-j} \quad (1 \le j \le k - 1).
\tag{3.27}
```

- **Bartlett $\mathrm{MA}(k - 1)$ confidence half-widths (`compute_acf_bartlett_bounds`, matching R `plot.acf(ci.type='ma')`):**

```math
b_k = z_{1 - \alpha/2}\sqrt{\frac{1 + 2\displaystyle\sum_{j=1}^{k-1} r_j^2}{n}},
\qquad
k = 1, \dots, L,
\tag{3.28}
```

with empty sum $0$ at $k = 1$. `compute_acf_pacf` filters finite values first and maps constant-series `NaN` values to $r_0 = 1, r_{k \ge 1} = 0, \phi_{k,k} = 0$. `lag_matrix(y, n_lags)` returns an $n \times L$ matrix whose column $k$ shifts $y$ forward by $k$ steps with $k$ leading `NaN`s.

### 4.3 Missing-Value Interpolation (`na_interpolation`) — Eq. `(3.29)`–`(3.30)`

Matching R `imputeTS::na_interpolation` (requiring at least 2 finite observations $(x_1, y_1), \dots, (x_m, y_m)$ at 0-based time indices):

- `"linear"`: Piecewise linear interpolation with constant boundary clamping (`np.interp`).
- `"spline"`: Not-a-knot cubic spline (`scipy.interpolate.CubicSpline(..., bc_type="not-a-knot")`) evaluated on $n$ uniform points spanning $[x_1, x_m]$.
- `"stine"` (Stineman, 1980; exact port of `stinepack::stinterp` with `scale=TRUE`): Scales coordinates to $\tilde{x}_i = x_i / (x_m - x_1)$ and $\tilde{y}_i = y_i / (\max y - \min y)$ ($\Delta \tilde{x}_i = \tilde{x}_{i+1} - \tilde{x}_i$, $\Delta \tilde{y}_i = \tilde{y}_{i+1} - \tilde{y}_i$), computes interior chord-weighted slopes and boundary slopes, then unscales by $(\max y - \min y)/(x_m - x_1)$:

```math
\tilde{y}'_i = \frac{\Delta \tilde{y}_{i-1}(\Delta \tilde{x}_i^2 + \Delta \tilde{y}_i^2) + \Delta \tilde{y}_i(\Delta \tilde{x}_{i-1}^2 + \Delta \tilde{y}_{i-1}^2)}{\Delta \tilde{x}_{i-1}(\Delta \tilde{x}_i^2 + \Delta \tilde{y}_i^2) + \Delta \tilde{x}_i(\Delta \tilde{x}_{i-1}^2 + \Delta \tilde{y}_{i-1}^2)}
\qquad
(2 \le i \le m - 1).
\tag{3.29}
```

On each subinterval $[x_j, x_{j+1}]$ with secant $s_j = (y_{j+1} - y_j)/\Delta x_j$, linear baseline $y_0(x) = y_j + s_j(x - x_j)$, and tangent deviations $\delta_1 = (y'_j - s_j)(x - x_j)$, $\delta_2 = (y'_{j+1} - s_j)(x - x_{j+1})$:

```math
\hat{y}(x) = \begin{cases}
y_0(x) + \dfrac{\delta_1 \delta_2}{\delta_1 + \delta_2} & \delta_1 \delta_2 > 0, \\[10pt]
y_0(x) + \dfrac{\delta_1 \delta_2\, [(x - x_j) + (x - x_{j+1})]}{(\delta_1 - \delta_2)\,\Delta x_j} & \delta_1 \delta_2 < 0, \\[10pt]
y_0(x) & \delta_1 \delta_2 = 0,
\end{cases}
\tag{3.30}
```

with leading/trailing missing values outside $[x_1, x_m]$ filled constantly from the nearest endpoint.

---

## 5. Meta Prophet 1.0 Engine (`prophet.py`)

### 5.1 Scaled Additive / Multiplicative Model, Trends & Adjoints — Eq. `(3.31)`–`(3.34)`

Matching `prophet.stan` (Taylor & Letham, 2018), timestamps are mapped to scaled time $t = (\mathrm{ds} - \mathrm{ds}_0)/T_{\mathrm{scale}} \in [0, 1]$ and responses to $\tilde{y} = (y - f)/y_{\mathrm{scale}}$ where $y_{\mathrm{scale}} = \max\lvert y - f \rvert$ (defaulting to $1$ if constant) and optional floor $f$ applies to logistic growth. The observation model is:

```math
\tilde{y}(t) = g(t)\Bigl(1 + X(t)(s_m \odot \beta)\Bigr) + X(t)(s_a \odot \beta) + \varepsilon_t,
\qquad
\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2),
\tag{3.31}
```

where $s_a, s_m \in \lbrace 0, 1 \rbrace^K$ mask additive and multiplicative seasonality/regressor columns. Automatic changepoint placement selects $S = \min(n_{\mathrm{cp}}, \max(0, \lfloor T \cdot r_{\mathrm{cp}} \rfloor - 1))$ indices uniformly over the first $\lfloor T \cdot r_{\mathrm{cp}} \rfloor$ training points (default $n_{\mathrm{cp}} = 25, r_{\mathrm{cp}} = 0.8$).

- **Piecewise linear trend (`piecewise_linear`):** With changepoint matrix $A_{i,s} = \mathbf{1}[t_i \ge t_{\mathrm{cp}, s}]$ and continuity offsets $\gamma_s = -t_{\mathrm{cp}, s} \delta_s$:

```math
g_{\mathrm{lin}}(t) = \bigl(k + A(t)\delta\bigr)\, t + \bigl(m + A(t)\gamma\bigr) = k t + m + \sum_{s=1}^S \delta_s \max(t - t_{\mathrm{cp}, s},\, 0).
\tag{3.32}
```

- **Piecewise saturating logistic trend (`piecewise_logistic`) & $O(T + S)$ adjoint (`_logistic_backprop`):** With segment rates $k_s = k + \sum_{r=1}^s \delta_r$ (guarded at $\lvert k_s \rvert \ge 10^{-12}$) and continuity offsets $m_s$:

```math
m_0 = m,
\qquad
m_s = m_{s-1} + (t_{\mathrm{cp}, s} - m_{s-1})\!\left(1 - \frac{k_{s-1}}{k_s}\right),
\qquad
g_{\mathrm{log}}(t) = \tilde{C}(t)\,\mathrm{expit}\!\Bigl(k_{s(t)}\bigl(t - m_{s(t)}\bigr)\Bigr).
\tag{3.33}
```

Reverse-mode differentiation propagates $\bar{m}_s$ backward from $s = S$ to $1$ in $O(S)$ time using $\partial m_s / \partial m_{s-1} = k_{s-1}/k_s$, $\partial m_s / \partial k_{s-1} = -(t_{\mathrm{cp}, s} - m_{s-1})/k_s$, $\partial m_s / \partial k_s = (t_{\mathrm{cp}, s} - m_{s-1}) k_{s-1}/k_s^2$, followed by a reverse cumulative sum of $\bar{k}_s$ for $\nabla_k$ and $\nabla_\delta$.

- **Fourier seasonality (`fourier_series`, `auto_seasonalities`) & regressors:** For period $P$ (in days) and order $N_F$:

```math
X_{\mathrm{Fourier}}(t_{\mathrm{days}}) = \Bigl[\sin\!\Bigl(\frac{2\pi j t_{\mathrm{days}}}{P}\Bigr),\; \cos\!\Bigl(\frac{2\pi j t_{\mathrm{days}}}{P}\Bigr)\Bigr]_{j=1}^{N_F}.
\tag{3.34}
```

`auto_seasonalities` activates yearly ($P = 365.25, N_F = 10$ when span $\ge 730$ days), weekly ($P = 7, N_F = 3$ when span $\ge 14$ days and $\min \Delta t < 7$ days), and daily ($P = 1, N_F = 4$ when span $\ge 2$ days and $\min \Delta t < 1$ day). Standardized regressors scale by training mean and sample SD (`ddof=1`).

### 5.2 Split-Variable MAP Optimization & 4-Chain Betancourt NUTS MCMC — Eq. `(3.35)`–`(3.36)`

The `prophet.stan` priors are $k, m \sim \mathcal{N}(0, 5^2)$, $\sigma \sim \mathcal{N}_+(0, 0.5^2)$, $\beta_j \sim \mathcal{N}(0, \sigma_{\mathrm{prior}, j}^2)$, and $\delta_s \sim \mathrm{Laplace}(0, \tau)$.

- **Smooth split-variable MAP (`_fit_map`):** Replaces non-differentiable $\lvert \delta_s \rvert$ by splitting $\delta_s = \delta_s^+ - \delta_s^-$ with box bounds $\delta_s^+, \delta_s^- \ge 0$ and $\sigma \ge 10^{-7}$, minimizing:

```math
\mathcal{L}_{\mathrm{MAP}} = T\ln\sigma + \frac{\lVert \mu - \tilde{y} \rVert_2^2}{2\sigma^2} + \frac{k^2 + m^2}{50} + \frac{\sigma^2}{0.5} + \frac{1}{2}\sum_{j=1}^K \frac{\beta_j^2}{\sigma_{\mathrm{prior}, j}^2} + \frac{1}{\tau}\sum_{s=1}^S (\delta_s^+ + \delta_s^-),
\tag{3.35}
```

initialized from `linear_growth_init` / `logistic_growth_init` with $\sigma^{(0)} = 1$, solved by L-BFGS-B (`ftol=1e-15, gtol=1e-10, maxiter=10000`, with a second `maxcor=40` polish if $\lVert \nabla \rVert_\infty > 10^{-6}$).

- **Multi-chain adaptive NUTS (`_fit_mcmc`, `_nuts_single_chain`):** Transforms $\sigma = e^\eta$ ($\eta \in [-20, 20]$) with Jacobian $+\eta$, giving log-posterior (omitting additive constants):

```math
\ln p(k, m, \eta, \beta, \delta \mid \tilde{y}) = -(T - 1)\eta - \frac{\lVert \mu - \tilde{y} \rVert_2^2}{2 e^{2\eta}} - \frac{k^2 + m^2}{50} - \frac{e^{2\eta}}{0.5} - \frac{1}{2}\sum_{j=1}^K \frac{\beta_j^2}{\sigma_{\mathrm{prior}, j}^2} - \frac{1}{\tau}\sum_{s=1}^S \lvert \delta_s \rvert,
\tag{3.36}
```

using subgradient $-\mathrm{sign}(\delta_s)/\tau$. Four independent chains (`n_chains=4`) start from jittered MAP points with diagonal inverse-mass initialized from the positive-definite Gauss–Newton Hessian diagonal at MAP (`_estimate_initial_inv_mass`, clipped to $[10^{-8}, 25]$). Each chain runs Betancourt multinomial NUTS (`max_treedepth=8`, $\Delta_{\max} = 1000$) with Stan dual-averaging step-size adaptation ($\delta_{\mathrm{target}} = 0.80, \gamma = 0.05, t_0 = 10, \kappa = 0.75$) and Welford diagonal variance adaptation shrunk by $n/(n + 5)$ toward $10^{-3}$.

### 5.3 Vehtari (2021) MCMC Diagnostics, Predictive Intervals & Cross-Validation — Eq. `(3.37)`–`(3.38)`

- **Rank-normalized split $\hat{R}$, Bulk ESS & Tail ESS (`summarize_mcmc_parameter`):** Splits each chain into halves ($M = 2 C$ chains of length $N_{\mathrm{half}}$), applies Blom rank normalization $z = \Phi^{-1}\bigl((r - 3/8)/(S + 1/4)\bigr)$ to raw and folded ($\lvert \theta - \mathrm{median}(\theta) \rvert$) draws, and computes FFT autocorrelations $\hat{\rho}_t = 1 - (W - \bar{\gamma}_t)/\widehat{\mathrm{var}}^+$ summed via Geyer's initial positive monotone sequence:

```math
\hat{R} = \max\bigl(\hat{R}_{\mathrm{split}}(z_{\mathrm{bulk}}),\; \hat{R}_{\mathrm{split}}(z_{\mathrm{folded}})\bigr),
\qquad
\widehat{\mathrm{ESS}} = \frac{M N_{\mathrm{half}}}{\max\bigl((M N_{\mathrm{half}})^{-1},\, -1 + 2\sum_{k=0}^{K_{\mathrm{pos}}} \hat{P}_k\bigr)},
\tag{3.37}
```

reporting $\mathrm{ESS}_{\mathrm{bulk}} = \widehat{\mathrm{ESS}}(z_{\mathrm{bulk}})$ and $\mathrm{ESS}_{\mathrm{tail}} = \min\bigl(\widehat{\mathrm{ESS}}(\mathbf{1}[\theta \le q_{0.05}]), \widehat{\mathrm{ESS}}(\mathbf{1}[\theta \le q_{0.95}])\bigr)$.

- **Posterior predictive simulation & CV metrics (`predict_prophet`, `predict_prophet_samples`, `cross_validation`, `performance_metrics`):** For forecast horizon $T_{\max} > 1$, each simulated path draws future changepoint count $N_{\mathrm{new}} \sim \mathrm{Poisson}(S (T_{\max} - 1))$ at locations $t_{\mathrm{new}} \sim \mathrm{Uniform}(1, T_{\max})$ with rate shifts $\delta_{\mathrm{new}} \sim \mathrm{Laplace}(0, \hat{\lambda})$ where $\hat{\lambda} = \frac{1}{S}\sum_{s=1}^S \lvert \delta_s \rvert + 10^{-8}$, adds observation noise $\varepsilon \sim \mathcal{N}(0, (\sigma y_{\mathrm{scale}})^2)$, and computes Type 7 interval quantiles (`r_quantile`). Simulated historical forecasts (`generate_cutoffs`, `cross_validation`) evaluate rolling-window horizon metrics:

```math
\mathrm{MSE}(h) = \overline{(y - \hat{y})^2}_h,
\qquad
\mathrm{RMSE}(h) = \sqrt{\mathrm{MSE}(h)},
\qquad
\mathrm{MAPE}(h) = \overline{\left\lvert \frac{y - \hat{y}}{y} \right\rvert}_h \quad (\text{when } \min\lvert y \rvert \ge 10^{-8}).
\tag{3.38}
```

---

## 6. Master Symbol Traceability Table

| Eq. | Mathematical Quantity | Python Function | Reference R Package |
|---|---|---|---|
| `(3.1)`–`(3.2)` | Factor contrast coding matrices (`sum`, `helmert`, `poly`, `treatment`, `sas`, `cell_means`) | `design.sum_contrast_matrix`, `helmert_contrast_matrix`, `poly_contrast_matrix`, `contrast_matrix` | `stats::contr.*` |
| `(3.3)` | Planned contrast weight matrices (6 JASP schemes) | `design.build_contrast_matrix` | `jaspAnova` |
| `(3.4)` | Formula design matrix & Khatri–Rao interactions | `design.build_design_matrix` | `stats::model.matrix` |
| `(3.5)` | Scale-invariant column rank selection & custom contrasts | `design.qr_independent_cols`, `parse_custom_contrasts` | `base::qr`, `jaspAnova` |
| `(3.6)`–`(3.7)` | GLM families, links, derivatives, unit & signed deviances | `glm.link_fun`, `link_inv`, `dmu_deta`, `variance_fun`, `unit_deviance`, `deviance_resid` | `stats::family`, `stats::make.link` |
| `(3.8)`–`(3.11)` | Damped IRLS GLM fit, separation check, cov, logLik/AIC/BIC | `glm.fit_glm_irls` | `stats::glm.fit` |
| `(3.12)`–`(3.14)` | Ordinal cumulative-link MLE & observed-Hessian Newton polish | `glm.fit_polr` | `MASS::polr` |
| `(3.15)`–`(3.17)` | Profiled REML/ML Cholesky LMM evaluator | `lmm.precompute_lmm_cross`, `eval_profiled` | `lme4::lmer` |
| `(3.18)`–`(3.19)` | LMM optimization, Jacobian scale shift, Nakagawa $R^2$ | `lmm.fit_lmm` | `lme4::lmer`, `MuMIn` |
| `(3.20)`–`(3.21)` | Satterthwaite contrast & 1D degrees of freedom | `lmm.satterthwaite_contrast`, `satterthwaite_1d_dfs` | `lmerTest` |
| `(3.22)`–`(3.23)` | Kenward–Roger adjusted covariance $\Phi_A$ & $F_{\mathrm{KR}}$ | `lmm.kenward_roger_vcov`, `kenward_roger_contrast`, `kenward_roger_1d_dfs` | `pbkrtest::KRmodcomp` |
| `(3.24)`–`(3.25)` | Cleveland LOESS & polynomial smoothers with trace $\mathrm{df}_{\mathrm{eff}}$ | `timeseries.loess_eval_weights`, `loess_1d`, `fit_smoother_1d` | `stats::loess`, `stats::lm` |
| `(3.26)`–`(3.28)` | Complete series, sample ACF, Levinson–Durbin PACF, Bartlett bounds, lags | `timeseries.complete_series`, `compute_sample_acf`, `compute_sample_pacf`, `compute_acf_bartlett_bounds`, `lag_matrix` | `stats::acf`, `stats::pacf`, `jaspTimeSeries` |
| `(3.29)`–`(3.30)` | Linear, cubic spline & Stineman (1980) NA interpolation | `timeseries.na_interpolation` | `imputeTS::na_interpolation`, `stinepack::stinterp` |
| `(3.31)`–`(3.34)` | Prophet scaled model, piecewise linear/logistic trends & Fourier basis | `prophet.piecewise_linear`, `piecewise_logistic`, `fourier_series`, `auto_seasonalities`, `build_feature_matrix` | `prophet` |
| `(3.35)`–`(3.36)` | Split-variable L-BFGS-B MAP & 4-chain Betancourt NUTS MCMC | `prophet.fit_prophet`, `fit_prophet_map` | `prophet::fit.prophet`, `rstan` |
| `(3.37)` | Vehtari (2021) split-rank $\hat{R}$, bulk ESS & tail ESS | `prophet.summarize_mcmc_parameter` | `rstan::monitor`, `posterior` |
| `(3.38)` | Predictive uncertainty simulation & rolling-window CV metrics | `prophet.predict_prophet`, `predict_prophet_samples`, `generate_cutoffs`, `cross_validation`, `performance_metrics` | `prophet::predict`, `prophet::cross_validation`, `prophet::performance_metrics` |

---

## 7. Known Differences vs. Reference R Packages

1. **GLM complete separation:** R `stats::glm.fit` warns (`fitted probabilities numerically 0 or 1 occurred`) while returning diverging coefficients with `converged=TRUE` in many cases; `fit_glm_irls` explicitly detects strictly positive binary margins with $\lVert \hat{\beta}_s \rVert_\infty > 15$ or $\max\lvert \eta_i \rvert > 18$, setting `separated=True` and `converged=False`.
2. **LMM optimizer & extreme-scale invariance:** `lme4::lmer` defaults to `nloptwrap` (BOBYQA); `fit_lmm` uses multi-start L-BFGS-B plus a Nelder–Mead polish (for $m \le 12$) and applies automatic response/predictor rescaling with exact REML/ML Jacobian correction Eq. `(3.18)` so models remain accurate across $10^{\pm 200}$.
3. **Satterthwaite Hessian step:** `lmerTest` uses `numDeriv::hessian` (Richardson extrapolation); `lmm.py` uses symmetric central finite differences with adaptive step $h_i = 10^{-4}\max(1, \lvert \psi_i \rvert)$, agreeing to 5–7 significant digits on well-conditioned models.
4. **Prophet pure-NumPy MAP & NUTS vs. CmdStan/rstan:** `prophet.py` replaces Stan's L-BFGS (on unsplit $\lvert \delta_s \rvert$) with an exact smooth split-variable box-constrained L-BFGS-B formulation Eq. `(3.35)` (eliminating gradient kinks at $\delta_s = 0$), and runs a pure-NumPy 4-chain Betancourt NUTS sampler with `max_treedepth=8` (vs. Stan's default `max_treedepth=10`) and PCG64 seeding.
5. **LOESS for $n > 800$:** `stats::loess` uses KD-tree interpolation with blending; `loess_1d` computes exact smoother-matrix traces for $n \le 800$ and direct local weighted polynomial fits with sandwich variance for $n > 800$.

---

## 8. Primary References

- Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using `lme4`. *Journal of Statistical Software*, 67(1), 1–48.
- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv:1701.02434*.
- Cleveland, W. S., Grosse, E., & Shyu, W. M. (1992). Local regression models. In J. M. Chambers & T. J. Hastie (Eds.), *Statistical Models in S* (pp. 309–376). Wadsworth & Brooks/Cole.
- Halekoh, U., & Højsgaard, S. (2014). A Kenward–Roger approximation and parametric bootstrap methods for tests in linear mixed models — the R package `pbkrtest`. *Journal of Statistical Software*, 59(9), 1–32.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(47), 1593–1623.
- Kenward, M. G., & Roger, J. H. (1997). Small sample inference for fixed effects from restricted maximum likelihood. *Biometrics*, 53(3), 983–997.
- Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B. (2017). `lmerTest` package: Tests in linear mixed effects models. *Journal of Statistical Software*, 82(13), 1–26.
- McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.). Chapman & Hall.
- Moritz, S., & Bartz-Beielstein, T. (2017). `imputeTS`: Time series missing value imputation in R. *The R Journal*, 9(1), 207–218.
- Nakagawa, S., & Schielzeth, H. (2013). A general and simple method for obtaining $R^2$ from generalized linear mixed-effects models. *Methods in Ecology and Evolution*, 4(2), 133–142.
- Stineman, R. W. (1980). A consistently well-behaved method of interpolation. *Creative Computing*, 6(7), 54–57.
- Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37–45.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\hat{R}$ for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718.
- Venables, W. N., & Ripley, B. D. (2002). *Modern Applied Statistics with S* (4th ed.). Springer.
