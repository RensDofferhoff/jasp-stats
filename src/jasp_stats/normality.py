"""Univariate and multivariate normality tests matching R (`stats`, `nortest`, `goftest`, `mvShapiroTest`, `MVN`, `energy`)."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def _center_scale_1d(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return `(z_standardized, mean, sd)` without overflow or underflow across float64 range."""
    n = len(arr)
    if n < 2:
        return np.empty(0, dtype=np.float64), math.nan, math.nan
    with np.errstate(over="ignore", invalid="ignore"):
        mu = float(np.mean(arr))
    if not math.isfinite(mu):
        scale = float(np.max(np.abs(arr)))
        if scale == 0.0 or not math.isfinite(scale):
            return np.empty(0, dtype=np.float64), math.nan, math.nan
        mu = float(np.mean(arr / scale)) * scale
    d = arr - mu
    d_scale = float(np.max(np.abs(d)))
    if d_scale == 0.0 or not math.isfinite(d_scale):
        return np.empty(0, dtype=np.float64), mu, 0.0
    ds = d / d_scale
    sd_s = math.sqrt(float(np.dot(ds, ds)) / float(n - 1))
    if sd_s <= 0.0 or not math.isfinite(sd_s):
        return np.empty(0, dtype=np.float64), mu, 0.0
    return ds / sd_s, mu, sd_s * d_scale


def shapiro_wilk(
    values: np.ndarray | Sequence[float],
    *,
    drop_nonfinite: bool = False,
) -> tuple[float, float]:
    """Shapiro-Wilk normality test matching R `stats::shapiro.test` domain (`3 <= n <= 5000`, non-constant)."""
    arr = np.asarray(values, dtype=np.float64)
    if drop_nonfinite:
        arr = arr[np.isfinite(arr)]
    elif not bool(np.all(np.isfinite(arr))):
        return (math.nan, math.nan)
    n = len(arr)
    if n < 3 or n > 5000:
        return (math.nan, math.nan)
    if bool(np.all(arr == arr[0])):
        return (math.nan, math.nan)
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return (math.nan, math.nan)
    if scale >= 1e100 or scale <= 1e-100:
        arr = arr / scale
    if float(np.ptp(arr)) == 0.0:
        return (math.nan, math.nan)
    from scipy import stats

    res = stats.shapiro(arr)
    return (float(res.statistic), float(res.pvalue))


def shapiro_wilk_safe(values: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Shapiro-Wilk normality test dropping non-finite observations first (`3 <= n <= 5000`)."""
    return shapiro_wilk(values, drop_nonfinite=True)


def shapiro_francia(values: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Shapiro-Francia normality test matching R `nortest::sf.test` (`5 <= n <= 5000`)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5 or n > 5000 or bool(np.all(arr == arr[0])):
        return (math.nan, math.nan)
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return (math.nan, math.nan)
    if scale >= 1e100 or scale <= 1e-100:
        arr = arr / scale
    if float(np.ptp(arr)) == 0.0:
        return (math.nan, math.nan)
    from scipy import stats

    x_sorted = np.sort(arr)
    probs = (np.arange(1, n + 1, dtype=np.float64) - 0.375) / (n + 0.25)
    y = stats.norm.ppf(probs)
    r = float(np.corrcoef(x_sorted, y)[0, 1])
    w_stat = r * r
    u = math.log(n)
    v = math.log(u)
    mu = -1.2725 + 1.0521 * (v - u)
    sig = 1.0308 - 0.26758 * (v + 2.0 / u)
    z = (math.log(max(1.0 - w_stat, 1e-16)) - mu) / sig
    pval = float(stats.norm.sf(z))
    return (float(w_stat), float(max(0.0, min(1.0, pval))))


def lilliefors_test(x: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Lilliefors (Kolmogorov-Smirnov) normality test matching R `nortest::lillie.test` (`n >= 5`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5 or bool(np.all(arr == arr[0])):
        return (math.nan, math.nan)
    z_std, _, sd = _center_scale_1d(arr)
    if not math.isfinite(sd) or sd <= 0.0 or z_std.size != n:
        return (math.nan, math.nan)

    from scipy import stats

    z = np.sort(z_std)
    p = stats.norm.cdf(z)
    d_plus = float(np.max(np.arange(1, n + 1, dtype=np.float64) / n - p))
    d_minus = float(np.max(p - np.arange(0, n, dtype=np.float64) / n))
    d_stat = max(d_plus, d_minus)

    if n > 100:
        kd = d_stat * ((n / 100.0) ** 0.49)
        nd = 100.0
    else:
        kd = d_stat
        nd = float(n)

    pval = math.exp(
        -7.01256 * (kd**2) * (nd + 2.78019)
        + 2.99587 * kd * math.sqrt(nd + 2.78019)
        - 0.122119
        + 0.974598 / math.sqrt(nd)
        + 1.67997 / nd
    )
    if pval > 0.1:
        kk = (math.sqrt(n) - 0.01 + 0.85 / math.sqrt(n)) * d_stat
        if kk <= 0.302:
            pval = 1.0
        elif kk <= 0.5:
            pval = (
                2.76773
                - 19.828315 * kk
                + 80.709644 * (kk**2)
                - 138.55152 * (kk**3)
                + 81.218052 * (kk**4)
            )
        elif kk <= 0.9:
            pval = (
                -4.901232
                + 40.662806 * kk
                - 97.490286 * (kk**2)
                + 94.029866 * (kk**3)
                - 32.355711 * (kk**4)
            )
        elif kk <= 1.31:
            pval = (
                6.198765
                - 19.558097 * kk
                + 23.186922 * (kk**2)
                - 12.234627 * (kk**3)
                + 2.423045 * (kk**4)
            )
        else:
            pval = 0.0
    return (float(d_stat), float(max(0.0, min(1.0, pval))))


def _ad_inf(z: float) -> float:
    """Asymptotic Anderson-Darling CDF (Marsaglia & Marsaglia, 2004, `adinf`)."""
    if not math.isfinite(z) or z <= 0.0:
        return 0.0
    if z >= 100.0:
        return 1.0
    if z < 2.0:
        return (
            math.exp(-1.2337141 / z)
            / math.sqrt(z)
            * (
                2.00012
                + (
                    0.247105
                    - (0.0649821 - (0.0347962 - (0.0116720 - 0.00168691 * z) * z) * z) * z
                )
                * z
            )
        )
    return math.exp(
        -math.exp(
            1.0776
            - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z) * z
        )
    )


def _ad_errfix(n: int, x: float) -> float:
    """Finite-sample Anderson-Darling CDF correction (Marsaglia & Marsaglia, 2004, `errfix`)."""
    c = 0.01265 + 0.1757 / n
    if x >= 0.8:
        return (
            x
            + (
                -130.2137
                + (745.2337 - (1705.091 - (1950.646 - (1116.360 - 255.7844 * x) * x) * x) * x) * x
            )
            / n
        )
    if x < c:
        t = x / c
        t = math.sqrt(max(0.0, t)) * (1.0 - t) * (49.0 * t - 102.0)
        return x + t * (0.0037 / (n * n) + 0.00078 / n + 0.00006) / n
    t = (x - c) / (0.8 - c)
    t = -0.00022633 + (6.54034 - (14.6538 - (14.458 - (8.259 - 1.91864 * t) * t) * t) * t) * t
    return x + t * (0.04213 + 0.01365 / n) / n


def _braun_split_groups(n: int, seed: int = 1) -> tuple[int, np.ndarray]:
    m = max(1, int(round(math.sqrt(n))))
    rng = np.random.default_rng(seed)
    groups = rng.permutation(np.arange(n, dtype=np.int64) % m)
    return m, groups


def simple_cvm_test_from_u(u: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Simple-null Cramer-von Mises test matching `goftest::cvm.test(..., estimated=FALSE)`."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if len(u_arr) < 2 or not bool(np.all(np.isfinite(u_arr))):
        return (math.nan, math.nan)
    from scipy import stats

    res = stats.cramervonmises(u_arr, "uniform")
    pval = float(res.pvalue)
    if pval < 2e-10:
        pval = 0.0
    elif 1.0 - pval < 2e-10:
        pval = 1.0
    return (float(res.statistic), float(max(0.0, min(1.0, pval))))


def simple_ad_test_from_u(u: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Simple-null Anderson-Darling test matching `goftest::ad.test(..., estimated=FALSE)`."""
    u_arr = np.asarray(u, dtype=np.float64)
    n = len(u_arr)
    if n < 2 or not bool(np.all(np.isfinite(u_arr))):
        return (math.nan, math.nan)
    u_sorted = np.sort(u_arr)
    if np.any(u_sorted <= 0.0) or np.any(u_sorted >= 1.0):
        return (math.inf, 0.0)
    i = np.arange(1, n + 1, dtype=np.float64)
    s = float(np.mean((2.0 * i - 1.0) * (np.log(u_sorted) + np.log1p(-u_sorted[::-1]))))
    a2 = float(-n - s)
    if not math.isfinite(a2):
        return (math.inf, 0.0)
    cdf = _ad_errfix(n, _ad_inf(a2))
    return (a2, float(max(0.0, min(1.0, 1.0 - cdf))))


def _simple_ad_norm_z(z_arr: np.ndarray) -> tuple[float, float]:
    from scipy import stats

    n_g = len(z_arr)
    z_sorted = np.sort(z_arr)
    logp1 = stats.norm.logcdf(z_sorted)
    logp2 = stats.norm.logsf(z_sorted)
    h = (2.0 * np.arange(1, n_g + 1, dtype=np.float64) - 1.0) * (logp1 + logp2[::-1])
    a2 = float(-n_g - float(np.mean(h)))
    cdf = _ad_errfix(n_g, _ad_inf(a2))
    return (a2, float(max(0.0, min(1.0, 1.0 - cdf))))


def composite_cvm_test(
    x: np.ndarray | Sequence[float],
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 1,
) -> tuple[float, float]:
    """Braun (1980) composite Cramer-von Mises test matching `goftest::cvm.test(..., estimated=TRUE)`."""
    u = np.clip(np.asarray(cdf_fn(np.asarray(x, dtype=np.float64)), dtype=np.float64), 0.0, 1.0)
    n = len(u)
    if n < 2 or not bool(np.all(np.isfinite(u))):
        return (math.nan, math.nan)
    if n <= 4:
        return simple_cvm_test_from_u(u)
    m, groups = _braun_split_groups(n, seed=seed)
    sub_stats: list[float] = []
    sub_pvals: list[float] = []
    for g in range(m):
        ug = u[groups == g]
        if len(ug) < 2:
            continue
        sg, pg = simple_cvm_test_from_u(ug)
        sub_stats.append(sg)
        sub_pvals.append(pg)
    if not sub_stats:
        return simple_cvm_test_from_u(u)
    p_comb = 1.0 - (1.0 - min(sub_pvals)) ** len(sub_stats)
    return (float(max(sub_stats)), float(max(0.0, min(1.0, p_comb))))


def composite_ad_test(
    x: np.ndarray | Sequence[float],
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 1,
) -> tuple[float, float]:
    """Braun (1980) composite Anderson-Darling test matching `goftest::ad.test(..., estimated=TRUE)`."""
    u = np.clip(np.asarray(cdf_fn(np.asarray(x, dtype=np.float64)), dtype=np.float64), 0.0, 1.0)
    n = len(u)
    if n < 2 or not bool(np.all(np.isfinite(u))):
        return (math.nan, math.nan)
    if n <= 4:
        return simple_ad_test_from_u(u)
    m, groups = _braun_split_groups(n, seed=seed)
    sub_stats: list[float] = []
    sub_pvals: list[float] = []
    for g in range(m):
        ug = u[groups == g]
        if len(ug) < 2:
            continue
        sg, pg = simple_ad_test_from_u(ug)
        sub_stats.append(sg)
        sub_pvals.append(pg)
    if not sub_stats:
        return simple_ad_test_from_u(u)
    p_comb = 1.0 - (1.0 - min(sub_pvals)) ** len(sub_stats)
    return (float(max(sub_stats)), float(max(0.0, min(1.0, p_comb))))


def cvm_norm_test(
    x: np.ndarray | Sequence[float],
    *,
    mu_est: float | None = None,
    sd_est: float | None = None,
) -> tuple[float, float]:
    """Cramer-von Mises normality test matching R `nortest::cvm.test` (`n > 7`) and `goftest::cvm.test` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2 or bool(np.all(arr == arr[0])):
        return (math.nan, math.nan)
    z_std, mu, sd = _center_scale_1d(arr)
    if not math.isfinite(sd) or sd <= 0.0 or z_std.size != n:
        return (math.nan, math.nan)

    from scipy import stats

    if n <= 7:
        if mu_est is None and (sd_est is None or not (math.isfinite(sd_est) and sd_est > 0.0)):
            u_raw = stats.norm.cdf(z_std)
        else:
            loc = mu_est if mu_est is not None else mu
            scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
            u_raw = stats.norm.cdf((arr - loc) / scale)
        if n <= 4:
            return simple_cvm_test_from_u(u_raw)
        m, groups = _braun_split_groups(n)
        sub_stats: list[float] = []
        sub_pvals: list[float] = []
        for g in range(m):
            ug = u_raw[groups == g]
            if len(ug) < 2:
                continue
            sg, pg = simple_cvm_test_from_u(ug)
            sub_stats.append(sg)
            sub_pvals.append(pg)
        if not sub_stats:
            return simple_cvm_test_from_u(u_raw)
        p_comb = 1.0 - (1.0 - min(sub_pvals)) ** len(sub_stats)
        return (float(max(sub_stats)), float(max(0.0, min(1.0, p_comb))))

    z = np.sort(z_std)
    p = stats.norm.cdf(z)
    w = 1.0 / (12.0 * n) + float(
        np.sum((p - (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) / (2.0 * n)) ** 2)
    )
    ww = (1.0 + 0.5 / n) * w
    if ww < 0.0275:
        pval = 1.0 - math.exp(-13.953 + 775.5 * ww - 12542.61 * (ww**2))
    elif ww < 0.051:
        pval = 1.0 - math.exp(-5.903 + 179.546 * ww - 1515.29 * (ww**2))
    elif ww < 0.092:
        pval = math.exp(0.886 - 31.62 * ww + 10.897 * (ww**2))
    elif ww < 1.1:
        pval = math.exp(1.111 - 34.242 * ww + 12.832 * (ww**2))
    else:
        pval = 7.37e-10
    return (float(w), float(max(0.0, min(1.0, pval))))


def ad_norm_test(
    x: np.ndarray | Sequence[float],
    *,
    mu_est: float | None = None,
    sd_est: float | None = None,
) -> tuple[float, float]:
    """Anderson-Darling normality test matching R `nortest::ad.test` (`n > 7`) and `goftest::ad.test` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2 or bool(np.all(arr == arr[0])):
        return (math.nan, math.nan)
    z_std, mu, sd = _center_scale_1d(arr)
    if not math.isfinite(sd) or sd <= 0.0 or z_std.size != n:
        return (math.nan, math.nan)

    from scipy import stats

    if n <= 7:
        if mu_est is None and (sd_est is None or not (math.isfinite(sd_est) and sd_est > 0.0)):
            z_raw = z_std
        else:
            loc = mu_est if mu_est is not None else mu
            scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
            z_raw = (arr - loc) / scale
        if n <= 4:
            return _simple_ad_norm_z(z_raw)
        m, groups = _braun_split_groups(n)
        sub_stats: list[float] = []
        sub_pvals: list[float] = []
        for g in range(m):
            zg = z_raw[groups == g]
            if len(zg) < 2:
                continue
            sg, pg = _simple_ad_norm_z(zg)
            sub_stats.append(sg)
            sub_pvals.append(pg)
        if not sub_stats:
            return _simple_ad_norm_z(z_raw)
        p_comb = 1.0 - (1.0 - min(sub_pvals)) ** len(sub_stats)
        return (float(max(sub_stats)), float(max(0.0, min(1.0, p_comb))))

    z = np.sort(z_std)
    logp1 = stats.norm.logcdf(z)
    logp2 = stats.norm.logsf(z)
    h = (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) * (logp1 + logp2[::-1])
    a2 = -n - float(np.mean(h))
    aa = (1.0 + 0.75 / n + 2.25 / (n**2)) * a2
    if aa < 0.2:
        pval = 1.0 - math.exp(-13.436 + 101.14 * aa - 223.73 * (aa**2))
    elif aa < 0.34:
        pval = 1.0 - math.exp(-8.318 + 42.796 * aa - 59.938 * (aa**2))
    elif aa < 0.6:
        pval = math.exp(0.9177 - 4.279 * aa - 1.38 * (aa**2))
    elif aa < 10.0:
        pval = math.exp(1.2937 - 5.709 * aa + 0.0186 * (aa**2))
    else:
        pval = 3.7e-24
    return (float(a2), float(max(0.0, min(1.0, pval))))


def multivariate_shapiro(mat: np.ndarray) -> tuple[float, float]:
    """Villasenor-Alva & Gonzalez-Estrada (2009) generalized Shapiro-Wilk test (`mvShapiroTest`)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        return shapiro_wilk_safe(arr)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n, p = arr.shape
    if p == 1:
        return shapiro_wilk_safe(arr[:, 0])
    if n < 12 or n > 5000 or p < 2:
        return (math.nan, math.nan)
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return (math.nan, math.nan)
    if scale >= 1e100 or scale <= 1e-100:
        arr = arr / scale
    # Per-column normalization when column scales differ widely (> 1e6) prevents S conditioning issues
    xc = arr - np.mean(arr, axis=0, keepdims=True)
    col_sc = np.max(np.abs(xc), axis=0)
    if np.any(col_sc <= 0.0) or not bool(np.all(np.isfinite(col_sc))):
        return (math.nan, math.nan)
    if float(np.max(col_sc) / np.min(col_sc)) > 1e6:
        arr = xc / col_sc[None, :]
    s_mat = np.atleast_2d(np.cov(arr, rowvar=False))
    if not bool(np.all(np.isfinite(s_mat))):
        return (math.nan, math.nan)
    try:
        evals, evecs = np.linalg.eigh(s_mat)
        max_ev = float(np.max(evals))
        if not math.isfinite(max_ev) or max_ev <= 0.0 or np.any(evals <= max_ev * 1e-12):
            return (math.nan, math.nan)
        s_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        z_mat = (arr - np.mean(arr, axis=0)) @ s_inv_sqrt
    except np.linalg.LinAlgError:
        return (math.nan, math.nan)
    from scipy import stats

    ws = [float(stats.shapiro(z_mat[:, j]).statistic) for j in range(p)]
    w_star = float(np.mean(ws))
    ln_n = math.log(n)
    mu = -1.5861 - 0.31082 * ln_n - 0.083751 * (ln_n**2) + 0.0038915 * (ln_n**3)
    sd = math.exp(-0.4803 - 0.082676 * ln_n + 0.0030302 * (ln_n**2))
    s2 = sd * sd
    sigma2 = math.log((p - 1.0 + math.exp(s2)) / p)
    mu1 = mu + 0.5 * s2 - 0.5 * sigma2
    p_val = float(
        stats.norm.sf(math.log(max(1.0 - w_star, 1e-12)), loc=mu1, scale=math.sqrt(sigma2))
    )
    return (w_star, p_val)


def royston_test(mat: np.ndarray) -> tuple[float, float]:
    """Royston (1995) multivariate normality test matching R `MVN::mvn(..., mvnTest='royston')`."""
    arr = np.asarray(mat, dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if arr.ndim != 2:
        return (math.nan, math.nan)
    n, p = arr.shape
    if n < 4 or n > 2000 or p < 2:
        return (math.nan, math.nan)
    from scipy import stats

    z = np.zeros(p, dtype=np.float64)
    scaled_arr = np.empty_like(arr)
    for j in range(p):
        col = arr[:, j]
        if bool(np.all(col == col[0])):
            return (math.nan, math.nan)
        c_scale = float(np.max(np.abs(col)))
        if not math.isfinite(c_scale) or c_scale == 0.0:
            return (math.nan, math.nan)
        if c_scale >= 1e100 or c_scale <= 1e-100:
            col = col / c_scale
        scaled_arr[:, j] = col
        if float(np.std(col, ddof=1)) <= 0.0:
            return (math.nan, math.nan)
        w = float(stats.shapiro(col).statistic)
        if n <= 11:
            g = -2.273 + 0.459 * n
            mu = 0.5440 - 0.39978 * n + 0.025054 * (n**2) - 0.0006714 * (n**3)
            sd_w = math.exp(1.3822 - 0.77857 * n + 0.062767 * (n**2) - 0.0020322 * (n**3))
            y = -math.log(max(g - math.log(max(1.0 - w, 1e-12)), 1e-12))
        else:
            ln = math.log(n)
            mu = -1.5861 - 0.31082 * ln - 0.083751 * (ln**2) + 0.0038915 * (ln**3)
            sd_w = math.exp(-0.4803 - 0.082676 * ln + 0.0030302 * (ln**2))
            y = math.log(max(1.0 - w, 1e-12))
        z[j] = (y - mu) / sd_w

    r_val = stats.norm.ppf(stats.norm.cdf(-z) / 2.0) ** 2
    u = 0.715
    ln_n = math.log(n)
    v = 0.21364 + 0.015124 * (ln_n**2) - 0.0018034 * (ln_n**3)
    r_mat = np.abs(np.corrcoef(scaled_arr, rowvar=False))
    nc = (r_mat**5) * (1.0 - (u / v) * (1.0 - r_mat) ** u)
    t_off = (float(np.sum(nc)) - p) / (p**2 - p)
    e_val = p / (1.0 + (p - 1.0) * t_off)
    h_stat = e_val * float(np.sum(r_val)) / p
    return (float(h_stat), float(stats.chi2.sf(h_stat, df=e_val)))


def mardia_test(mat: np.ndarray) -> dict[str, float]:
    """Mardia's multivariate skewness and kurtosis tests matching `MVN::mvn(..., mvnTest='mardia')`."""
    arr = np.asarray(mat, dtype=np.float64)
    nan_res = {
        "skew": math.nan,
        "skew_stat": math.nan,
        "skew_p": math.nan,
        "kurt": math.nan,
        "kurt_stat": math.nan,
        "kurt_p": math.nan,
    }
    if arr.ndim != 2:
        return nan_res
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n, p = arr.shape
    if n < 5 or p < 2:
        return nan_res

    # Scale each column safely before covariance so extreme magnitudes (1e200 / 1e-200) never overflow
    xcs = np.empty_like(arr, dtype=np.float64)
    for j in range(p):
        col = arr[:, j]
        c_max = float(np.max(np.abs(col)))
        if c_max == 0.0 or not math.isfinite(c_max):
            return nan_res
        col_s = col / c_max if (c_max >= 1e100 or c_max <= 1e-100) else col
        d = col_s - float(np.mean(col_s))
        sc = float(np.max(np.abs(d)))
        if sc <= 0.0 or not math.isfinite(sc):
            return nan_res
        xcs[:, j] = d / sc

    s_mat = np.cov(xcs, rowvar=False) * (n - 1.0) / n
    s_inv = np.linalg.pinv(s_mat)
    d_mat = xcs @ s_inv @ xcs.T
    b1p = float(np.sum(d_mat**3)) / (n**2)
    b2p = float(np.sum(np.diag(d_mat) ** 2)) / n
    df_s = p * (p + 1) * (p + 2) / 6.0
    if n < 20:
        k = ((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6.0))
        chi_s = n * k * b1p / 6.0
    else:
        chi_s = n * b1p / 6.0

    from scipy import stats

    p_s = float(stats.chi2.sf(chi_s, df=df_s))
    z_k = (b2p - p * (p + 2.0)) / math.sqrt(8.0 * p * (p + 2.0) / n)
    p_k = float(2.0 * stats.norm.sf(abs(z_k)))
    return {
        "skew": float(b1p),
        "skew_stat": float(chi_s),
        "skew_p": p_s,
        "kurt": float(b2p),
        "kurt_stat": float(z_k),
        "kurt_p": p_k,
    }


def energy_normality_test(
    mat: np.ndarray,
    B: int = 199,
    *,
    seed: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[float, float]:
    """Szekely-Rizzo Energy test for multivariate normality matching `energy::mvnorm.etest`."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        return (math.nan, math.nan)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n, d = arr.shape
    if n < 5 or d < 1:
        return (math.nan, math.nan)

    from scipy import special

    def _standardize(X: np.ndarray) -> np.ndarray | None:
        xcs = np.empty_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            col = X[:, j]
            c_max = float(np.max(np.abs(col)))
            if c_max == 0.0 or not math.isfinite(c_max):
                return None
            col_s = col / c_max if (c_max >= 1e100 or c_max <= 1e-100) else col
            dev = col_s - float(np.mean(col_s))
            sc = float(np.max(np.abs(dev)))
            if sc <= 0.0 or not math.isfinite(sc):
                return None
            xcs[:, j] = dev / sc
        s_mat = np.atleast_2d(np.cov(xcs, rowvar=False))
        evals, evecs = np.linalg.eigh(s_mat)
        if np.any(evals <= 1e-10):
            return None
        inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        return xcs @ inv_sqrt

    z = _standardize(arr)
    if z is None:
        return (math.nan, math.nan)

    c_d = math.sqrt(2.0) * math.exp(math.lgamma(0.5 * (d + 1.0)) - math.lgamma(0.5 * d))
    ez_diff = math.sqrt(2.0) * c_d

    def _stat(Z: np.ndarray) -> float:
        r2 = np.sum(Z**2, axis=1)
        t1 = float(np.mean(c_d * special.hyp1f1(-0.5, 0.5 * d, -0.5 * r2)))
        diffs = Z[:, None, :] - Z[None, :, :]
        t3 = float(np.mean(np.sqrt(np.sum(diffs**2, axis=2))))
        return float(n) * (2.0 * t1 - ez_diff - t3)

    obs = _stat(z)
    rng = np.random.default_rng(int(seed))
    ge_count = 0
    valid_b = 0
    for _ in range(int(B)):
        if check_cancelled is not None:
            check_cancelled()
        z_rep = _standardize(rng.normal(size=(n, d)))
        if z_rep is None:
            continue
        valid_b += 1
        if _stat(z_rep) >= obs:
            ge_count += 1
    p_val = (1.0 + ge_count) / (valid_b + 1.0)
    return (float(obs), float(p_val))
