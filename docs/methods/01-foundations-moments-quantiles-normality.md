# Chapter 01 — Foundations: Moments, Quantiles, Normality, Inference & Effect Sizes

| Field | Value |
|---|---|
| **Engine Submodules** | `jasp_stats/{moments,quantiles,normality,inference,effect_size}.py` |
| **Reference R Packages** | `stats`, `nortest`, `goftest`, `mvShapiroTest`, `MVN`, `energy`, `jaspTTests`, `jaspDescriptives` |
| **CI Linter** | [`check_classical_methods.py`](check_classical_methods.py) |
| **Tier 2 Analysis Cards** | `jasp-descriptives/docs/methods/Descriptives.md`, `jasp-ttests/docs/methods/TTest*.md`, `jasp-anova/docs/methods/*.md`, `jasp-classical-tests/docs/methods/ClassicalTests.md`, `jasp-distributions/docs/methods/Distributions*.md`, `jasp-esci/docs/methods/Esci*.md` |
| **Statistical Review** | *Code-grounded Tier 1 specification — awaiting statistical sign-off* |

---

## 1. Extreme-Scale-Invariant Sample Moments (`moments.py`)

Standard one-pass or naive two-pass floating-point moment routines overflow to `Inf` when data magnitudes exceed $\approx 10^{154}$ (since $(10^{155})^2 > 1.8 \times 10^{308}$) and underflow to `0` when magnitudes fall below $\approx 10^{-154}$. All routines in `jasp_stats.moments` maintain invariance across $10^{-200}$ through $10^{200}$ (and up to $\approx 10^{\pm 300}$ for centering/scaling) by normalizing by the infinity norm before squaring.

### 1.1 Overflow-Safe Arithmetic Mean (`safe_mean`) — Eq. `(1.1)`

Given a 1-D sample $x = (x_1, \dots, x_n)^\top \in \mathbb{R}^n$, `safe_mean` returns `NaN` if $n = 0$ or any entry is non-finite. Otherwise it evaluates the direct mean $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$; if the direct sum overflows IEEE-754 `float64`, it rescales by $s_{\max} = \max_{1 \le i \le n} \lvert x_i \rvert > 0$:

```math
\bar{x} = \begin{cases}
\dfrac{1}{n}\displaystyle\sum_{i=1}^n x_i & \text{if finite in float64}, \\[10pt]
s_{\max} \cdot \dfrac{1}{n}\displaystyle\sum_{i=1}^n \frac{x_i}{s_{\max}} & \text{otherwise}, \quad s_{\max} = \max_{1 \le i \le n} \lvert x_i \rvert.
\end{cases}
\tag{1.1}
```

### 1.2 Centered Infinity-Norm Scaling (`safe_scale_vec`) — Eq. `(1.2)`

To compute variances, covariances, and correlations without squaring raw deviations, `safe_scale_vec` returns the triple $(u, \bar{x}, s_d)$ where:

```math
d_i = x_i - \bar{x},
\qquad
s_d = \max_{1 \le i \le n} \lvert d_i \rvert,
\qquad
u_i = \begin{cases}
d_i / s_d \in [-1, 1] & s_d > 0, \\
0 & s_d = 0 \text{ or all } x_i = x_1.
\end{cases}
\tag{1.2}
```

Because $\lvert u_i \rvert \le 1$, the inner product $u^\top u \in [0, n]$ never overflows or underflows for any finite $n$. Constant arrays are detected explicitly (`np.all(arr == arr[0])`) and return $(0, x_1, 0)$ without floating-point cancellation noise.

### 1.3 Scale-Invariant Standard Deviation & Variance (`safe_std`, `safe_var`, `safe_mean_and_std`) — Eq. `(1.3)`

For degrees-of-freedom offset $\mathrm{ddof}$ (default $\mathrm{ddof} = 1$), `safe_std` and `safe_mean_and_std` return `NaN` when $n \le \mathrm{ddof}$ or any observation is non-finite (note that `safe_mean_and_std` still returns $(\bar{x}, \mathrm{NaN})$ when $0 < n \le \mathrm{ddof}$), `0.0` when all observations are equal or $s_d = 0$, and otherwise:

```math
s_{\mathrm{ddof}} = s_d \sqrt{\frac{1}{n - \mathrm{ddof}} \sum_{i=1}^n u_i^2},
\qquad
s_{\mathrm{ddof}}^2 = (s_{\mathrm{ddof}})^2.
\tag{1.3}
```

`safe_var` computes $s_{\mathrm{ddof}}^2$ from `safe_std` inside `np.errstate(over="ignore")`, so variance only overflows to $+\infty$ when the mathematical value itself exceeds `float64` range ($\approx 1.8 \times 10^{308}$), rather than prematurely during intermediate squaring.

### 1.4 Scale-Safe Covariance & Covariance-to-Correlation (`safe_cov_pair`, `cov2cor`) — Eq. `(1.4)`

For equal-length finite vectors $x, y \in \mathbb{R}^n$ with $n > \mathrm{ddof}$, `safe_cov_pair` obtains $(u_x, \bar{x}, s_{dx})$ and $(u_y, \bar{y}, s_{dy})$ via Eq. `(1.2)`, returning `0.0` if $s_{dx} = 0$ or $s_{dy} = 0$, and otherwise multiplying sequentially in `float64` to avoid premature overflow of $s_{dx} s_{dy}$:

```math
s_{xy} = \left[\left(\frac{1}{n - \mathrm{ddof}} \sum_{i=1}^n u_{x,i}\, u_{y,i}\right) s_{dx}\right] s_{dy},
\qquad
R_{ij} = \begin{cases}
1 & i = j,\; V_{ii} > 0, \\
\mathrm{NaN} & i = j,\; V_{ii} \le 0, \\
\dfrac{V_{ij}}{d_{i,\mathrm{safe}}\, d_{j,\mathrm{safe}}} & i \neq j,
\end{cases}
\tag{1.4}
```

where `cov2cor` sets $d_i = \sqrt{\max(V_{ii}, 0)}$ and $d_{i,\mathrm{safe}} = d_i$ if $d_i > 0$ else $1$ (raising `ValueError` for non-square inputs).

---

## 2. Sample Quantiles & Silverman KDE Bandwidth (`quantiles.py`)

### 2.1 Hyndman & Fan Sample Quantiles, Types 1–9 (`r_quantile`, `r_quantile_scalar`) — Eq. `(1.5)`–`(1.6)`

`r_quantile` matches R `stats::quantile(..., type = qtype)` across all nine Hyndman & Fan (1996) definitions. It drops `NaN` values while retaining $\pm\infty$ (matching R `na.omit`), sorts the $n$ remaining observations as $x_{(1)} \le \dots \le x_{(n)}$, and handles edge cases directly ($n = 0 \to \mathrm{NaN}$; $n = 1$ or $x_{(1)} = x_{(n)} \to x_{(1)}$; $p = 0 \to x_{(1)}$; $p = 1 \to x_{(n)}$; $p \notin [0, 1]$ or non-finite $\to \mathrm{NaN}$).

**Discontinuous types 1–3:** Let $\tau(m) = 4 \varepsilon_{\mathrm{mach}} \max(1, \lvert m \rvert)$ denote the IEEE-754 floating-point tie fuzz ($\varepsilon_{\mathrm{mach}} = 2^{-52}$) and $\mathrm{clamp}(k) = \max(1, \min(n, k))$. With $j = \lfloor m \rfloor$:

```math
\hat{Q}_t(p) = \begin{cases}
x_{(\mathrm{clamp}(j))} & t = 1,\; m = np,\; \lvert m - j \rvert \le \tau(m), \\
x_{(\mathrm{clamp}(j+1))} & t = 1,\; m = np,\; \lvert m - j \rvert > \tau(m), \\[6pt]
\tfrac{1}{2}\bigl(x_{(\mathrm{clamp}(j))} + x_{(\mathrm{clamp}(j+1))}\bigr) & t = 2,\; m = np,\; \lvert m - j \rvert \le \tau(m), \\
x_{(\mathrm{clamp}(j+1))} & t = 2,\; m = np,\; \lvert m - j \rvert > \tau(m), \\[6pt]
x_{(\mathrm{clamp}(j))} & t = 3,\; m = np - \tfrac{1}{2},\; \lvert m - j \rvert \le \tau(m) \text{ and } j \text{ even}, \\
x_{(\mathrm{clamp}(j+1))} & t = 3,\; m = np - \tfrac{1}{2},\; \text{otherwise}.
\end{cases}
\tag{1.5}
```

In Type 2, when $x_{(\mathrm{clamp}(j))} = x_{(\mathrm{clamp}(j+1))}$ (including equal infinities), the common value is returned directly without averaging.

**Continuous piecewise-linear types 4–9:** Each type is parameterized by plotting-position constants $(a, b)$:

```math
h = a + p(n + 1 - a - b),
\qquad
\hat{Q}_t(p) = \begin{cases}
x_{(1)} & h \le 1, \\
x_{(n)} & h \ge n, \\
(1 - g)\, x_{(j)} + g\, x_{(j+1)} & 1 < h < n,\quad j = \lfloor h \rfloor,\; g = h - j.
\end{cases}
\tag{1.6}
```

When $g = 0$ or $x_{(j)} = x_{(j+1)}$, $x_{(j)}$ is returned directly; when $g = 1$, $x_{(j+1)}$ is returned directly (preventing `0 * inf = NaN`).

| Type $t$ | $(a, b)$ | Index $h(p)$ | Statistical Characterization |
|---:|---|---|---|
| `4` | $(0, 1)$ | $np$ | Linear interpolation of empirical CDF |
| `5` | $(1/2, 1/2)$ | $np + 1/2$ | Piecewise linear midpoint (Hazen / hydrology) |
| `6` | $(0, 0)$ | $p(n + 1)$ | Weibull plotting position ($E[F(X_{(k)})] = k/(n+1)$) |
| `7` | $(1, 1)$ | $1 + p(n - 1)$ | R / S / NumPy default (mode of $F(X_{(k)})$) |
| `8` | $(1/3, 1/3)$ | $p(n + 1/3) + 1/3$ | Approximately median-unbiased (Hyndman & Fan recommendation) |
| `9` | $(3/8, 3/8)$ | $p(n + 1/4) + 3/8$ | Blom normal-score unbiased approximation |

**Ordinal quantiles (`ordinal_quantile_type`, `ordinal_quantile`):** For ordinal variables, `ordinal_quantile_type` maps any requested type other than `1` to `3` (matching `jaspDescriptives`'s `.ordinalQuantileType` rule). `ordinal_quantile` runs `r_quantile` on 1-based integer rank codes using the effective type and maps $\mathrm{clamp}(\mathrm{round}(q) - 1, 0, L - 1)$ back to the ordered level labels (returning `None` for empty inputs or non-finite quantiles).

### 2.2 Silverman Rule-of-Thumb KDE Bandwidth (`bw_nrd0`) — Eq. `(1.7)`

`bw_nrd0` matches R `stats::bw.nrd0` on finite observations (returning `1.0` for $n < 2$). Let $\hat{\sigma}$ be the scale-safe sample standard deviation (`ddof = 1`, computed via `_safe_std_1d`, which rescales by $\max\lvert x_i \rvert$ outside $(10^{-100}, 10^{100})$) and $\mathrm{IQR}_7 = \hat{Q}_7(0.75) - \hat{Q}_7(0.25)$:

```math
\mathrm{lo}_0 = \begin{cases}
\min\!\left(\hat{\sigma},\, \dfrac{\mathrm{IQR}_7}{1.34}\right) & \mathrm{IQR}_7 > 0, \\[8pt]
\hat{\sigma} & \text{otherwise},
\end{cases}
\qquad
\mathrm{lo} = \begin{cases}
\mathrm{lo}_0 & \mathrm{lo}_0 > 0, \\
\hat{\sigma} & \mathrm{lo}_0 \le 0 \text{ and } \hat{\sigma} > 0, \\
\lvert x_1 \rvert & \hat{\sigma} = 0 \text{ and } \lvert x_1 \rvert > 0, \\
1 & \text{otherwise},
\end{cases}
\qquad
h = 0.9 \, \mathrm{lo} \, n^{-1/5}.
\tag{1.7}
```

---

## 3. Univariate & Multivariate Normality Tests (`normality.py`)

Before evaluating univariate EDF tests (`lilliefors_test`, `cvm_norm_test`, `ad_norm_test`), `_center_scale_1d` standardizes observations as $z_i = (x_i - \bar{x}) / s$ via the same infinity-norm rescaling as Eq. `(1.1)`–`(1.3)`. For Shapiro–Wilk, Shapiro–Francia, and Royston tests, raw vectors whose maximum magnitude lies outside $(10^{-100}, 10^{100})$ are rescaled by $\max\lvert x_i \rvert$ before passing to `scipy.stats.shapiro` or `np.corrcoef` (preserving exact affine invariance).

### 3.1 Shapiro–Wilk Test (`shapiro_wilk`, `shapiro_wilk_safe`) — Eq. `(1.8)`

Matching R `stats::shapiro.test`, `shapiro_wilk` enforces $3 \le n \le 5000$ and non-constant data (`drop_nonfinite=False` returns `(NaN, NaN)` on any non-finite element; `shapiro_wilk_safe` filters finite values first). Delegating to Royston's AS R94 algorithm via `scipy.stats.shapiro`:

```math
W = \frac{\left(\displaystyle\sum_{i=1}^n a_i\, x_{(i)}\right)^2}{\displaystyle\sum_{i=1}^n (x_i - \bar{x})^2},
\qquad
a = \frac{m^\top V^{-1}}{\lVert V^{-1} m \rVert_2},
\tag{1.8}
```

where $m$ and $V$ are the expected values and covariance matrix of standard normal order statistics (approximated via Royston's rational/polynomial AS R94 weights and log-normal $p$ value transformation).

### 3.2 Shapiro–Francia Test (`shapiro_francia`) — Eq. `(1.9)`

Matching R `nortest::sf.test` on finite non-constant samples with $5 \le n \le 5000$, `shapiro_francia` uses Blom normal plotting positions $y_i = \Phi^{-1}\bigl((i - 3/8)/(n + 1/4)\bigr)$ and computes the squared Pearson correlation $W' = r^2(x_{(i)}, y_i)$ with Royston's (1993) asymptotic log-normal transformation:

```math
W' = \mathrm{corr}\bigl(x_{(1:n)},\, y_{1:n}\bigr)^2,
\qquad
u = \ln n,
\quad
v = \ln u,
```

```math
\mu = -1.2725 + 1.0521(v - u),
\qquad
\sigma = 1.0308 - 0.26758\!\left(v + \frac{2}{u}\right),
\qquad
p = 1 - \Phi\!\left(\frac{\ln\max(1 - W', 10^{-16}) - \mu}{\sigma}\right),
\tag{1.9}
```

clamped to $[0, 1]$.

### 3.3 Lilliefors (Kolmogorov–Smirnov) Normality Test (`lilliefors_test`) — Eq. `(1.10)`–`(1.11)`

Matching R `nortest::lillie.test` on finite non-constant samples with $n \ge 5$, let $z_{(1)} \le \dots \le z_{(n)}$ be the standardized order statistics and $p_i = \Phi(z_{(i)})$:

```math
D^+ = \max_{1 \le i \le n}\!\left(\frac{i}{n} - p_i\right),
\qquad
D^- = \max_{1 \le i \le n}\!\left(p_i - \frac{i - 1}{n}\right),
\qquad
D = \max(D^+, D^-).
\tag{1.10}
```

For $n > 100$, Dallal & Wilkinson's (1986) large-sample scaling sets $k_D = D (n / 100)^{0.49}$ and $n_D = 100$ (otherwise $k_D = D, n_D = n$), yielding the primary upper-tail approximation:

```math
p_0 = \exp\!\left(-7.01256\, k_D^2 (n_D + 2.78019) + 2.99587\, k_D \sqrt{n_D + 2.78019} - 0.122119 + \frac{0.974598}{\sqrt{n_D}} + \frac{1.67997}{n_D}\right).
\tag{1.11}
```

Whenever $p_0 > 0.1$, the $p$ value is replaced by the `nortest::lillie.test` piecewise quartic spline in $k = (\sqrt{n} - 0.01 + 0.85/\sqrt{n}) D$:

| Region of $k$ | Evaluated $p$ Value (clamped to $[0, 1]$) |
|---|---|
| $k \le 0.302$ | $1$ |
| $0.302 < k \le 0.5$ | $2.76773 - 19.828315 k + 80.709644 k^2 - 138.55152 k^3 + 81.218052 k^4$ |
| $0.5 < k \le 0.9$ | $-4.901232 + 40.662806 k - 97.490286 k^2 + 94.029866 k^3 - 32.355711 k^4$ |
| $0.9 < k \le 1.31$ | $6.198765 - 19.558097 k + 23.186922 k^2 - 12.234627 k^3 + 2.423045 k^4$ |
| $k > 1.31$ | $0$ |

### 3.4 Cramér–von Mises Simple & Composite Normal Tests (`simple_cvm_test_from_u`, `cvm_norm_test`) — Eq. `(1.12)`–`(1.13)`

Given probability integral transforms $u_{(1)} \le \dots \le u_{(n)} \in [0, 1]$ ($n \ge 2$), the Cramér–von Mises statistic is:

```math
W = \frac{1}{12n} + \sum_{i=1}^n \left(u_{(i)} - \frac{2i - 1}{2n}\right)^2.
\tag{1.12}
```

- **Simple null (`simple_cvm_test_from_u`):** Matches `goftest::cvm.test(..., estimated=FALSE)` via `scipy.stats.cramervonmises(u, "uniform")` (clamping $p < 2 \times 10^{-10}$ to `0.0` and $1 - p < 2 \times 10^{-10}$ to `1.0`).
- **Composite normal (`cvm_norm_test`):**
  - For $n > 7$ (matching `nortest::cvm.test`): sets $u_{(i)} = \Phi(z_{(i)})$, computes modified statistic $W^{\ast} = (1 + 0.5/n) W$, and evaluates Stephens's (1986) 5-regime piecewise approximation:

```math
p(W^{\ast}) = \begin{cases}
1 - \exp(-13.953 + 775.5\, W^{\ast} - 12542.61\, (W^{\ast})^2) & W^{\ast} < 0.0275, \\
1 - \exp(-5.903 + 179.546\, W^{\ast} - 1515.29\, (W^{\ast})^2) & 0.0275 \le W^{\ast} < 0.051, \\
\exp(0.886 - 31.62\, W^{\ast} + 10.897\, (W^{\ast})^2) & 0.051 \le W^{\ast} < 0.092, \\
\exp(1.111 - 34.242\, W^{\ast} + 12.832\, (W^{\ast})^2) & 0.092 \le W^{\ast} < 1.1, \\
7.37 \times 10^{-10} & W^{\ast} \ge 1.1.
\end{cases}
\tag{1.13}
```

  - For $2 \le n \le 7$ (matching `goftest::cvm.test`): evaluates $u = \Phi((x - \hat{\mu})/\hat{\sigma})$ (using optional `mu_est` / `sd_est` when provided), returning `simple_cvm_test_from_u` directly when $n \le 4$ and Braun's (1980) composite split (Eq. `(1.17)`) when $5 \le n \le 7$.

### 3.5 Anderson–Darling Simple & Composite Normal Tests (`simple_ad_test_from_u`, `ad_norm_test`) — Eq. `(1.14)`–`(1.16)`

For ordered transforms $u_{(1)} \le \dots \le u_{(n)} \in (0, 1)$ ($n \ge 2$; boundary values $u_{(i)} \le 0$ or $\ge 1$ return $(+\infty, 0.0)$ in `simple_ad_test_from_u`), the Anderson–Darling statistic is:

```math
A^2 = -n - \frac{1}{n}\sum_{i=1}^n (2i - 1)\Bigl[\ln u_{(i)} + \ln\bigl(1 - u_{(n+1-i)}\bigr)\Bigr].
\tag{1.14}
```

For normal standardized data (`ad_norm_test` and `_simple_ad_norm_z`), $\ln u_{(i)}$ and $\ln(1 - u_{(n+1-i)})$ are evaluated directly via `scipy.stats.norm.logcdf` and `scipy.stats.norm.logsf` to prevent tail underflow to $\ln 0$.

- **Simple null (`simple_ad_test_from_u`):** Matches `goftest::ad.test(..., estimated=FALSE)` via Marsaglia & Marsaglia's (2004) asymptotic CDF $F_{\infty}(z)$ (`_ad_inf`) and finite-sample correction $F_n(z) = \mathrm{errfix}(n, F_{\infty}(z))$ (`_ad_errfix`), returning $p = \mathrm{clip}(1 - F_n(A^2), 0, 1)$:

```math
F_{\infty}(z) = \begin{cases}
\dfrac{e^{-1.2337141 / z}}{\sqrt{z}}\bigl(2.00012 + 0.247105 z - 0.0649821 z^2 + 0.0347962 z^3 - 0.0116720 z^4 + 0.00168691 z^5\bigr) & 0 < z < 2, \\[10pt]
\exp\!\Bigl(-\exp\bigl(1.0776 - 2.30695 z + 0.43424 z^2 - 0.082433 z^3 + 0.008056 z^4 - 0.0003146 z^5\bigr)\Bigr) & 2 \le z < 100,
\end{cases}
\tag{1.15}
```

with $F_{\infty}(z) = 0$ for $z \le 0$ and $1$ for $z \ge 100$. Writing $c = 0.01265 + 0.1757/n$ and $x = F_{\infty}(A^2)$, `_ad_errfix` applies the three-piece correction:
  - $x \ge 0.8$: $x + n^{-1}(-130.2137 + 745.2337 x - 1705.091 x^2 + 1950.646 x^3 - 1116.360 x^4 + 255.7844 x^5)$;
  - $x < c$: $x + n^{-1}(0.0037/n^2 + 0.00078/n + 0.00006)\sqrt{t}(1 - t)(49 t - 102)$ with $t = x / c$;
  - $c \le x < 0.8$: $x + n^{-1}(0.04213 + 0.01365/n)(-0.00022633 + 6.54034 t - 14.6538 t^2 + 14.458 t^3 - 8.259 t^4 + 1.91864 t^5)$ with $t = (x - c)/(0.8 - c)$.

- **Composite normal (`ad_norm_test`):**
  - For $n > 7$ (matching `nortest::ad.test`): computes $A^{\ast} = (1 + 0.75/n + 2.25/n^2) A^2$ and Stephens's (1986) 5-regime piecewise $p$ value:

```math
p(A^{\ast}) = \begin{cases}
1 - \exp(-13.436 + 101.14\, A^{\ast} - 223.73\, (A^{\ast})^2) & A^{\ast} < 0.2, \\
1 - \exp(-8.318 + 42.796\, A^{\ast} - 59.938\, (A^{\ast})^2) & 0.2 \le A^{\ast} < 0.34, \\
\exp(0.9177 - 4.279\, A^{\ast} - 1.38\, (A^{\ast})^2) & 0.34 \le A^{\ast} < 0.6, \\
\exp(1.2937 - 5.709\, A^{\ast} + 0.0186\, (A^{\ast})^2) & 0.6 \le A^{\ast} < 10.0, \\
3.7 \times 10^{-24} & A^{\ast} \ge 10.0.
\end{cases}
\tag{1.16}
```

  - For $2 \le n \le 7$ (matching `goftest::ad.test`): uses `_simple_ad_norm_z` directly for $n \le 4$ and Braun's (1980) split for $5 \le n \le 7$.

### 3.6 Braun (1980) Composite EDF Tests (`composite_cvm_test`, `composite_ad_test`) — Eq. `(1.17)`

For general distributions with estimated parameters (`goftest::cvm.test` / `goftest::ad.test` with `estimated=TRUE`), given $u = \mathrm{clip}(\hat{F}(x), 0, 1)$, if $n \le 4$ the simple-null test is returned directly. For $n > 4$, `_braun_split_groups` sets $m = \max(1, \mathrm{round}(\sqrt{n}))$ and assigns observations to $m$ balanced groups via a deterministic permutation (`np.random.default_rng(seed).permutation(np.arange(n) % m)`). Over all $G$ groups with size $n_g \ge 2$, the simple-null statistics $(S_g, p_g)$ are combined via:

```math
S_{\mathrm{comb}} = \max_{1 \le g \le G} S_g,
\qquad
p_{\mathrm{comb}} = 1 - \left(1 - \min_{1 \le g \le G} p_g\right)^G.
\tag{1.17}
```

### 3.7 Generalized Multivariate Shapiro–Wilk Test (`multivariate_shapiro`) — Eq. `(1.18)`

Matching R `mvShapiroTest::mvShapiro.Test` (Villaseñor-Alva & González-Estrada, 2009) on complete rows $X \in \mathbb{R}^{n \times p}$ ($12 \le n \le 5000, p \ge 2$; 1-D or $p = 1$ delegates to `shapiro_wilk_safe`). If column deviation scales differ by a ratio $> 10^6$, columns are pre-normalized to unit infinity norm for covariance conditioning. Let $S = \frac{1}{n-1}(X - \mathbf{1}\bar{x}^\top)^\top (X - \mathbf{1}\bar{x}^\top) = V \Lambda V^\top$ (rejecting singular matrices with any $\lambda_j \le 10^{-12} \lambda_{\max}$) and whiten via $Z = (X - \mathbf{1}\bar{x}^\top) V \Lambda^{-1/2} V^\top$:

```math
W^{\ast} = \frac{1}{p}\sum_{j=1}^p W(Z_{\cdot j}),
\qquad
\sigma^2 = \ln\!\left(\frac{p - 1 + e^{s^2}}{p}\right),
\qquad
\mu_1 = \mu + \frac{1}{2}s^2 - \frac{1}{2}\sigma^2,
```

```math
p = 1 - \Phi\!\left(\frac{\ln\max(1 - W^{\ast}, 10^{-12}) - \mu_1}{\sigma}\right),
\tag{1.18}
```

where $\mu = -1.5861 - 0.31082 \ln n - 0.083751 (\ln n)^2 + 0.0038915 (\ln n)^3$ and $s = \exp(-0.4803 - 0.082676 \ln n + 0.0030302 (\ln n)^2)$.

### 3.8 Royston Multivariate Normality Test (`royston_test`) — Eq. `(1.19)`–`(1.20)`

Matching R `MVN::mvn(..., mvnTest='royston')` (Royston, 1995) on complete rows ($4 \le n \le 2000, p \ge 2$): for each column $j \in \lbrace 1, \dots, p \rbrace$, the univariate Shapiro–Wilk statistic $W_j$ is transformed to an approximately standard normal $Z_j = (y_j - \mu_n)/\sigma_n$:

- For $4 \le n \le 11$: $g = -2.273 + 0.459 n$, $y_j = -\ln\max(g - \ln\max(1 - W_j, 10^{-12}), 10^{-12})$, $\mu_n = 0.5440 - 0.39978 n + 0.025054 n^2 - 0.0006714 n^3$, $\sigma_n = \exp(1.3822 - 0.77857 n + 0.062767 n^2 - 0.0020322 n^3)$.
- For $12 \le n \le 2000$: $y_j = \ln\max(1 - W_j, 10^{-12})$, with the same Royston log-normal $(\mu, s)$ polynomials as Eq. `(1.18)`.

Each normal score maps to a 1-df chi-square component $R_j$:

```math
R_j = \left[\Phi^{-1}\!\left(\frac{\Phi(-Z_j)}{2}\right)\right]^2,
\qquad
c_{ij} = \lvert r_{ij} \rvert^5 \left[1 - \frac{u}{v}\bigl(1 - \lvert r_{ij} \rvert\bigr)^u\right],
\tag{1.19}
```

with $u = 0.715$, $v = 0.21364 + 0.015124 (\ln n)^2 - 0.0018034 (\ln n)^3$, and sample correlations $r_{ij}$. Averaging the off-diagonal correlation corrections $\bar{c} = \frac{1}{p(p-1)}\bigl(\sum_{i,j} c_{ij} - p\bigr)$ yields equivalent degrees of freedom $e$ and the Royston statistic $H$:

```math
e = \frac{p}{1 + (p - 1)\bar{c}},
\qquad
H = \frac{e}{p}\sum_{j=1}^p R_j \sim \chi^2_e,
\qquad
p = 1 - F_{\chi^2_e}(H).
\tag{1.20}
```

### 3.9 Mardia Multivariate Skewness & Kurtosis Tests (`mardia_test`) — Eq. `(1.21)`–`(1.22)`

Matching R `MVN::mvn(..., mvnTest='mardia')` (Mardia, 1970) on complete rows ($n \ge 5, p \ge 2$). Each column is centered and scaled to unit infinity norm ($X_{\mathrm{cs}}$) so Mahalanobis quadratic forms remain invariant across $10^{\pm 200}$. Using the MLE covariance $S_{\mathrm{MLE}} = \frac{n-1}{n}\mathrm{Cov}(X_{\mathrm{cs}})$ and Moore–Penrose pseudoinverse $S_{\mathrm{MLE}}^+$, define $d_{ij} = (X_{\mathrm{cs},i})^\top S_{\mathrm{MLE}}^+ (X_{\mathrm{cs},j})$:

```math
b_{1,p} = \frac{1}{n^2}\sum_{i=1}^n \sum_{j=1}^n d_{ij}^3,
\qquad
b_{2,p} = \frac{1}{n}\sum_{i=1}^n d_{ii}^2.
\tag{1.21}
```

Skewness is tested against $\chi^2_{\mathrm{df}_s}$ with $\mathrm{df}_s = p(p+1)(p+2)/6$ (incorporating Mardia's small-sample multiplier $k$ for $n < 20$), and kurtosis via the two-sided normal statistic $z_{\mathrm{kurt}}$:

```math
\chi^2_{\mathrm{skew}} = \frac{n k}{6}\, b_{1,p},
\quad
k = \begin{cases}
\dfrac{(p+1)(n+1)(n+3)}{n\bigl[(n+1)(p+1) - 6\bigr]} & n < 20, \\[10pt]
1 & n \ge 20,
\end{cases}
\qquad
z_{\mathrm{kurt}} = \frac{b_{2,p} - p(p + 2)}{\sqrt{8 p (p + 2) / n}}.
\tag{1.22}
```

### 3.10 Székely–Rizzo Energy Normality Test (`energy_normality_test`) — Eq. `(1.23)`–`(1.24)`

Matching R `energy::mvnorm.etest` (Székely & Rizzo, 2005) on complete rows $X \in \mathbb{R}^{n \times d}$ ($n \ge 5, d \ge 1$). Observations are column-centered/scaled and whitened via $Z = X_{\mathrm{cs}} S^{-1/2}$ (rejecting matrices with any eigenvalue $\le 10^{-10}$). Letting $c_d = \sqrt{2} \Gamma(\frac{d+1}{2}) / \Gamma(\frac{d}{2})$ and $\mathbb{E}\lVert \tilde{Z} - \tilde{Z}' \rVert_2 = \sqrt{2} c_d$ for independent $\tilde{Z}, \tilde{Z}' \sim \mathcal{N}(0, I_d)$, the closed-form energy statistic uses the confluent hypergeometric function ${}_1F_1$ (`scipy.special.hyp1f1`):

```math
\mathcal{E}_n(Z) = n\left[
  \frac{2 c_d}{n}\sum_{i=1}^n {}_1F_1\!\left(-\frac{1}{2};\, \frac{d}{2};\, -\frac{1}{2}\lVert Z_i \rVert_2^2\right)
  - \sqrt{2}\, c_d
  - \frac{1}{n^2}\sum_{i=1}^n \sum_{j=1}^n \lVert Z_i - Z_j \rVert_2
\right].
\tag{1.23}
```

Null calibration runs $B$ parametric Monte Carlo draws $X^{(b)} \sim \mathcal{N}(0, I_d)^{n}$ (default $B = 199$, seeded by `default_rng(seed)`), re-standardizing each draw identically to $Z^{(b)}$ and computing the Phipson–Smyth $p$ value:

```math
p = \frac{1 + \sum_{b=1}^{B_{\mathrm{valid}}} \mathbf{1}\bigl[\mathcal{E}_n(Z^{(b)}) \ge \mathcal{E}_n(Z)\bigr]}{B_{\mathrm{valid}} + 1}.
\tag{1.24}
```

---

## 4. Frequentist Inference Helpers (`inference.py`)

### 4.1 Vovk–Sellke Maximum $p$ Ratio (`vovk_sellke_mpr`) — Eq. `(1.25)`

The Vovk–Sellke upper bound on the Bayes factor $\mathrm{BF}_{10}$ attainable by any regular calibration of a two-sided $p$ value (Sellke, Bayarri, & Berger, 2001) is:

```math
\mathrm{VS\text{-}MPR}(p) = \begin{cases}
\mathrm{NaN} & p < 0 \text{ or non-finite}, \\
+\infty & p = 0, \\
\dfrac{1}{-e\, p \ln p} & 0 < p < e^{-1}, \\[8pt]
1 & p \ge e^{-1}.
\end{cases}
\tag{1.25}
```

### 4.2 Multiple-Comparison $p$ Value Adjustments (`p_adjust`) — Eq. `(1.26)`–`(1.27)`

Matching R `stats::p.adjust`, `p_adjust` preserves `NaN` entries in place, extracts the $m$ non-`NaN` $p$ values sorted stably via mergesort as $p_{(1)} \le \dots \le p_{(m)}$, adjusts them (returning clipped values immediately when $m \le 1$ or `method="none"`), and maps back to original indices clipped to $[0, 1]$:

```math
\tilde{p}_{(i)} = \begin{cases}
\min(1,\, m\, p_{(i)}) & \text{Bonferroni}, \\[4pt]
\min\!\Bigl(1,\, \max_{1 \le k \le i} (m - k + 1)\, p_{(k)}\Bigr) & \text{Holm (step-down)}, \\[6pt]
\min\!\Bigl(1,\, \min_{i \le k \le m} (m - k + 1)\, p_{(k)}\Bigr) & \text{Hochberg (step-up)}, \\[6pt]
\min\!\Bigl(1,\, \min_{i \le k \le m} \dfrac{m}{k}\, p_{(k)}\Bigr) & \text{BH / FDR (Benjamini–Hochberg)}.
\end{cases}
\tag{1.26}
```

**Hommel (1988) closed-test procedure (`method="hommel"`):** Implements Wright's (1992) exact $O(m^2)$ algorithm matching R `stats::p.adjust(..., method="hommel")`. Initializing $a_i = \min_{1 \le k \le m} (m p_{(k)} / k)$ for all $i = 1, \dots, m$, for $j = m - 1, m - 2, \dots, 2$:

```math
q_1^{(j)} = \min_{m - j + 2 \le k \le m} \frac{j\, p_{(k)}}{k - (m - j)},
\qquad
q_i^{(j)} = \begin{cases}
\min\bigl(j\, p_{(i)},\, q_1^{(j)}\bigr) & 1 \le i \le m - j + 1, \\
q_{m - j + 1}^{(j)} & m - j + 2 \le i \le m,
\end{cases}
\qquad
a_i \leftarrow \max\!\bigl(a_i,\, q_i^{(j)}\bigr),
\tag{1.27}
```

followed by $\tilde{p}_{(i)} = \mathrm{clip}(\max(a_i, p_{(i)}), 0, 1)$.

> **Implementation note:** `jasp_stats.inference.p_adjust` implements `"none"`, `"bonferroni"`, `"holm"`, `"hochberg"`, `"hommel"`, and `"bh"` / `"fdr"`. Benjamini–Yekutieli (`"by"`) is **not** implemented in `p_adjust`; unrecognized method strings fall through to clipping raw $p$ values to $[0, 1]$.

### 4.3 Student $t$ and Normal Confidence Intervals (`t_ci`, `z_ci`) — Eq. `(1.28)`

For estimate $\hat{\theta}$, standard error $\mathrm{SE}$, confidence level $1 - \alpha$, and alternative (`"two-sided"`, `"greater"`, `"less"`), letting $c_q = t_{q,\nu}$ (requiring finite $\nu > 0$ for `t_ci`) or $c_q = \Phi^{-1}(q)$ (`z_ci`):

```math
\mathrm{CI}_{1-\alpha}(\theta) = \begin{cases}
\bigl[\hat{\theta} - c_{1 - \alpha/2}\,\mathrm{SE},\; \hat{\theta} + c_{1 - \alpha/2}\,\mathrm{SE}\bigr] & \text{two-sided}, \\
\bigl[\hat{\theta} - c_{1 - \alpha}\,\mathrm{SE},\; +\infty\bigr) & \text{greater}, \\
\bigl(-\infty,\; \hat{\theta} + c_{1 - \alpha}\,\mathrm{SE}\bigr] & \text{less}.
\end{cases}
\tag{1.28}
```

Non-finite inputs (or $\nu \le 0$ for `t_ci`) return `(None, None)`.

---

## 5. Effect-Size Corrections & Confidence Intervals (`effect_size.py`)

### 5.1 Hedges' $g$ Small-Sample Bias Correction (`hedges_j`) — Eq. `(1.29)`

Hedges' (1981) exact unbiasing factor $J(\nu)$ for standardized mean differences with $\nu$ degrees of freedom is computed in log-gamma space for $1 < \nu \le 300$ and via Hedges's asymptotic formula for $\nu > 300$ (returning `1.0` for non-finite $\nu$ or $\nu \le 1$):

```math
J(\nu) = \begin{cases}
1 & \nu \le 1, \\
\exp\!\left(\ln\Gamma\!\left(\dfrac{\nu}{2}\right) - \dfrac{1}{2}\ln\!\left(\dfrac{\nu}{2}\right) - \ln\Gamma\!\left(\dfrac{\nu - 1}{2}\right)\right) & 1 < \nu \le 300, \\[10pt]
1 - \dfrac{3}{4\nu - 1} & \nu > 300.
\end{cases}
\tag{1.29}
```

### 5.2 Asymptotic Standard Error of Cohen's $d$ (`cohen_d_se_approx`) — Eq. `(1.30)`

Hedges & Olkin's (1985) large-sample standard error for one-sample / paired (`n2 is None`) and independent two-sample designs:

```math
\mathrm{SE}(d) = \begin{cases}
\sqrt{\dfrac{1}{n_1} + \dfrac{d^2}{2 n_1}} & \text{one-sample / paired } (n_2 \text{ omitted}), \\[10pt]
\sqrt{\dfrac{n_1 + n_2}{n_1 n_2} + \dfrac{d^2}{2(n_1 + n_2)}} & \text{two-sample } (n_1, n_2).
\end{cases}
\tag{1.30}
```

### 5.3 Exact Noncentral $t$ Confidence Interval for Standardized Effect Size (`noncentral_t_ci_for_d`) — Eq. `(1.31)`

Given an observed $t$ statistic $t_{\mathrm{obs}}$, degrees of freedom $\nu > 0$, and design scaling constant $c_{\mathrm{scale}} > 0$ such that $d = c_{\mathrm{scale}} t_{\mathrm{obs}}$ (e.g., $c_{\mathrm{scale}} = 1/\sqrt{n}$ for one-sample/paired or $\sqrt{1/n_1 + 1/n_2}$ for equal-variance independent samples), the exact $1 - \alpha$ confidence interval inverts the noncentral $t$ CDF $F_{\mathrm{nct}}(t_{\mathrm{obs}} \mid \nu, \lambda)$ with respect to the noncentrality parameter $\lambda$:

```math
F_{\mathrm{nct}}(t_{\mathrm{obs}} \mid \nu, \lambda_L) = p_L,
\qquad
F_{\mathrm{nct}}(t_{\mathrm{obs}} \mid \nu, \lambda_U) = p_U,
\qquad
\bigl[d_L,\, d_U\bigr] = \bigl[c_{\mathrm{scale}}\, \lambda_L,\, c_{\mathrm{scale}}\, \lambda_U\bigr],
\tag{1.31}
```

where $(p_L, p_U) = (1 - \alpha/2, \alpha/2)$ for `"two-sided"`, $(1 - \alpha, \text{none})$ ($\lambda_U = +\infty$) for `"greater"`, and $(\text{none}, \alpha)$ ($\lambda_L = -\infty$) for `"less"`. Each finite root is found by adaptive exponential bracketing starting at $\lambda = t_{\mathrm{obs}}$ with initial step $\max(0.5, 0.25\lvert t_{\mathrm{obs}} \rvert)$ (up to 48 doublings, halving if `stats.nct.cdf` returns non-finite), followed by Brent's method (`scipy.optimize.brentq`, `xtol=1e-9`, `maxiter=200`).

### 5.4 Rank-Biserial Standard Error & Fisher $z$ Confidence Interval (`rank_biserial_se_and_ci`) — Eq. `(1.32)`

Matching `jaspTTests`, `rank_biserial_se_and_ci` computes the asymptotic standard error on the Fisher $z$ scale and back-transforms confidence limits via $\tanh$:

```math
\mathrm{SE}_z = \begin{cases}
\dfrac{\sqrt{(2 n_1^3 + 3 n_1^2 + n_1)/6}}{n_1(n_1 + 1)/2} & \text{one-sample / paired } (n_2 \text{ omitted}), \\[10pt]
\sqrt{\dfrac{n_1 + n_2 + 1}{3 n_1 n_2}} & \text{two-sample } (n_1, n_2),
\end{cases}
\qquad
z_r = \mathrm{arctanh}(r_{\mathrm{rb}}),
\tag{1.32}
```

setting $z_r = +\infty$ for $r_{\mathrm{rb}} \ge 1$ and $-\infty$ for $r_{\mathrm{rb}} \le -1$. Confidence bounds are $[\tanh(z_r - z_{1-\alpha/2} \mathrm{SE}_z), \tanh(z_r + z_{1-\alpha/2} \mathrm{SE}_z)]$ for `"two-sided"`, $[\tanh(z_r - z_{1-\alpha} \mathrm{SE}_z), +\infty)$ for `"greater"`, and $(-\infty, \tanh(z_r + z_{1-\alpha} \mathrm{SE}_z)]$ for `"less"`.

---

## 6. Master Symbol Traceability Table

| Eq. | Mathematical Quantity | Python Function | Reference R Package |
|---|---|---|---|
| `(1.1)` | Overflow-safe mean $\bar{x}$ | `moments.safe_mean` | `base::mean` |
| `(1.2)` | Centered infinity-norm scaling $(u, \bar{x}, s_d)$ | `moments.safe_scale_vec` | *(scale-invariance primitive)* |
| `(1.3)` | Scale-invariant SD $s_{\mathrm{ddof}}$ & variance $s_{\mathrm{ddof}}^2$ | `moments.safe_std`, `safe_var`, `safe_mean_and_std` | `stats::sd`, `stats::var` |
| `(1.4)` | Scale-safe covariance $s_{xy}$ & correlation matrix $R$ | `moments.safe_cov_pair`, `cov2cor` | `stats::cov`, `stats::cov2cor` |
| `(1.5)` | Discontinuous quantiles (Hyndman & Fan Types 1–3) | `quantiles.r_quantile`, `ordinal_quantile`, `ordinal_quantile_type` | `stats::quantile`, `jaspDescriptives` |
| `(1.6)` | Continuous quantiles (Hyndman & Fan Types 4–9) | `quantiles.r_quantile`, `r_quantile_scalar` | `stats::quantile` |
| `(1.7)` | Silverman KDE bandwidth $h$ | `quantiles.bw_nrd0` | `stats::bw.nrd0` |
| `(1.8)` | Shapiro–Wilk test $(W, p)$ | `normality.shapiro_wilk`, `shapiro_wilk_safe` | `stats::shapiro.test` |
| `(1.9)` | Shapiro–Francia test $(W', p)$ | `normality.shapiro_francia` | `nortest::sf.test` |
| `(1.10)`–`(1.11)` | Lilliefors normality test $(D, p)$ | `normality.lilliefors_test` | `nortest::lillie.test` |
| `(1.12)`–`(1.13)` | Simple & composite normal Cramér–von Mises $(W, p)$ | `normality.simple_cvm_test_from_u`, `cvm_norm_test` | `goftest::cvm.test`, `nortest::cvm.test` |
| `(1.14)`–`(1.16)` | Simple & composite normal Anderson–Darling $(A^2, p)$ | `normality.simple_ad_test_from_u`, `ad_norm_test` | `goftest::ad.test`, `nortest::ad.test` |
| `(1.17)` | Braun (1980) composite EDF partition tests | `normality.composite_cvm_test`, `composite_ad_test` | `goftest::cvm.test`, `goftest::ad.test` |
| `(1.18)` | Generalized multivariate Shapiro–Wilk $(W^{\ast}, p)$ | `normality.multivariate_shapiro` | `mvShapiroTest::mvShapiro.Test` |
| `(1.19)`–`(1.20)` | Royston multivariate normality test $(H, p)$ | `normality.royston_test` | `MVN::mvn(..., mvnTest='royston')` |
| `(1.21)`–`(1.22)` | Mardia multivariate skewness & kurtosis $(b_{1,p}, b_{2,p})$ | `normality.mardia_test` | `MVN::mvn(..., mvnTest='mardia')` |
| `(1.23)`–`(1.24)` | Székely–Rizzo Energy normality test $(\mathcal{E}_n, p)$ | `normality.energy_normality_test` | `energy::mvnorm.etest` |
| `(1.25)` | Vovk–Sellke Maximum $p$ Ratio | `inference.vovk_sellke_mpr` | `jaspTTests` / `jaspBase` |
| `(1.26)`–`(1.27)` | Multiple-comparison $p$ adjustments | `inference.p_adjust` | `stats::p.adjust` |
| `(1.28)` | Student $t$ and normal confidence intervals | `inference.t_ci`, `z_ci` | `stats::qt`, `stats::qnorm` |
| `(1.29)` | Hedges' $g$ bias correction $J(\nu)$ | `effect_size.hedges_j` | `jaspTTests` |
| `(1.30)` | Asymptotic SE of Cohen's $d$ | `effect_size.cohen_d_se_approx` | `jaspTTests` |
| `(1.31)` | Exact noncentral $t$ CI for $d$ | `effect_size.noncentral_t_ci_for_d` | `MBESS::conf.limits.nct` / `jaspTTests` |
| `(1.32)` | Rank-biserial SE & Fisher $z$ CI | `effect_size.rank_biserial_se_and_ci` | `jaspTTests` |

---

## 7. Known Differences vs. Reference R Packages

1. **Extreme-scale invariance ($10^{-200}$ to $10^{200}$):** `moments.py`, `bw_nrd0`, and all normality tests in `normality.py` normalize by infinity norm prior to squaring or covariance assembly. In contrast, base R `stats::sd`, `stats::cov`, `nortest`, and `MVN` overflow to `Inf`/`NaN` above $\approx 10^{154}$ and underflow to `0` below $\approx 10^{-154}$.
2. **Deterministic RNG streams for Braun (1980) and Energy tests:** `composite_cvm_test`, `composite_ad_test`, and `energy_normality_test` use NumPy PCG64 (`np.random.default_rng(seed)`) rather than R's Mersenne Twister (`set.seed`), so Monte Carlo / random-split $p$ values match in distribution rather than bit-for-bit on the same integer seed.
3. **`p_adjust` method subset:** `jasp_stats.inference.p_adjust` supports `"none"`, `"bonferroni"`, `"holm"`, `"hochberg"`, `"hommel"`, and `"bh"`/`"fdr"`, omitting R `stats::p.adjust`'s `"BY"` method.
4. **One-sided rank-biserial CI open endpoints:** `rank_biserial_se_and_ci` returns `float("inf")` / `float("-inf")` on the open side of one-sided intervals (matching `t_ci` / `z_ci`), whereas display layers in modules clamp correlation bounds to $[-1, 1]$ when presenting tables.

---

## 8. Primary References

- Braun, H. (1980). A simple method for testing goodness of fit in the presence of nuisance parameters. *Biometrika*, 67(2), 515–518.
- Dallal, G. E., & Wilkinson, L. (1986). An analytic approximation to the distribution of Lilliefors's test statistic for normality. *The American Statistician*, 40(4), 294–296.
- Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size and related estimators. *Journal of Educational Statistics*, 6(2), 107–128.
- Hedges, L. V., & Olkin, I. (1985). *Statistical Methods for Meta-Analysis*. Academic Press.
- Hommel, G. (1988). A stagewise rejective multiple test procedure based on a modified Bonferroni test. *Biometrika*, 75(2), 383–386.
- Hyndman, R. J., & Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
- Mardia, K. V. (1970). Measures of multivariate skewness and kurtosis with applications. *Biometrika*, 57(3), 519–530.
- Marsaglia, G., & Marsaglia, J. (2004). Evaluating the Anderson–Darling distribution. *Journal of Statistical Software*, 9(2), 1–5.
- Royston, P. (1993). A pocket-calculator algorithm for the Shapiro–Francia test for non-normality: An application to medicine. *Statistics in Medicine*, 12(2), 181–184.
- Royston, P. (1995). Remark AS R94: A remark on Algorithm AS 181: The $W$ test for normality. *Journal of the Royal Statistical Society: Series C*, 44(4), 547–551.
- Sellke, T., Bayarri, M. J., & Berger, J. O. (2001). Calibration of $p$ values for testing precise null hypotheses. *The American Statistician*, 55(1), 62–71.
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman & Hall.
- Stephens, M. A. (1986). Tests based on EDF statistics. In R. B. D'Agostino & M. A. Stephens (Eds.), *Goodness-of-Fit Techniques* (pp. 97–193). Marcel Dekker.
- Székely, G. J., & Rizzo, M. L. (2005). A new test for multivariate normality. *Journal of Multivariate Analysis*, 93(1), 58–80.
- Villaseñor-Alva, J. A., & González-Estrada, E. (2009). A generalization of Shapiro–Wilk's test for multivariate normality. *Communications in Statistics — Theory and Methods*, 38(11), 1870–1883.
- Wright, S. P. (1992). Adjusted $P$ values for simultaneous inference. *Biometrics*, 48(4), 1005–1013.
