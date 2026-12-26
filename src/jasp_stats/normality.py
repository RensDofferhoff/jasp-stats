"""Univariate and multivariate normality tests matching R (`stats`, `nortest`, `mvShapiroTest`, `MVN`)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats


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
    # Uniform positive rescaling preserves (X - mean) @ S^{-1/2} identically while preventing S overflow/underflow
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return (math.nan, math.nan)
    if scale >= 1e100 or scale <= 1e-100:
        arr = arr / scale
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
    n, p = arr.shape
    if n < 4 or n > 2000 or p < 2:
        return (math.nan, math.nan)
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
