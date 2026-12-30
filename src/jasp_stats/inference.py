"""Shared frequentist inference helpers: Vovk-Sellke MPR, p-value adjustments, and t/z CIs."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

Alternative = Literal["two-sided", "greater", "less"]


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio upper bound on BF₁₀: `1 / (-e * p * ln(p))` for `p < 1/e`, else `1.0`."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p <= 0.0:
        return float("inf")
    if p >= 1.0 / math.e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def p_adjust(pvals: np.ndarray | Sequence[float], method: str = "holm") -> np.ndarray:
    """Multiple-comparison p-value adjustment matching R `stats::p.adjust`.

    Supports `"none"`, `"bonferroni"`, `"holm"`, `"hochberg"`, `"hommel"`, `"bh"` / `"fdr"`.
    Preserves `NaN` entries in place and adjusts over finite p-values (matching R).
    """
    arr = np.asarray(pvals, dtype=np.float64)
    if arr.ndim == 0:
        return np.clip(arr, 0.0, 1.0)
    out = arr.copy()
    valid = ~np.isnan(arr)
    pv = arr[valid]
    m = len(pv)
    kind = str(method).lower()
    if m <= 1 or kind == "none":
        out[valid] = np.clip(pv, 0.0, 1.0)
        return out

    if kind == "bonferroni":
        out[valid] = np.clip(pv * m, 0.0, 1.0)
        return out

    order = np.argsort(pv, kind="mergesort")
    p_s = pv[order]

    if kind == "holm":
        adj_s = np.maximum.accumulate(p_s * np.arange(m, 0, -1, dtype=np.float64))
        adj = np.empty(m, dtype=np.float64)
        adj[order] = np.clip(adj_s, 0.0, 1.0)
        out[valid] = adj
        return out

    if kind == "hochberg":
        rev = (p_s * np.arange(m, 0, -1, dtype=np.float64))[::-1]
        adj_s = np.minimum.accumulate(rev)[::-1]
        adj = np.empty(m, dtype=np.float64)
        adj[order] = np.clip(adj_s, 0.0, 1.0)
        out[valid] = adj
        return out

    if kind in ("bh", "fdr"):
        ranks = np.arange(1, m + 1, dtype=np.float64)
        rev = (p_s * (m / ranks))[::-1]
        adj_s = np.minimum.accumulate(rev)[::-1]
        adj = np.empty(m, dtype=np.float64)
        adj[order] = np.clip(adj_s, 0.0, 1.0)
        out[valid] = adj
        return out

    if kind == "hommel":
        pa = np.full(m, float(np.min(m * p_s / np.arange(1, m + 1, dtype=np.float64))), dtype=np.float64)
        q = pa.copy()
        for j in range(m - 1, 1, -1):
            ij = np.arange(0, m - j + 1)
            i2 = np.arange(m - j + 1, m)
            q1 = float(np.min(j * p_s[i2] / (2.0 + np.arange(len(i2), dtype=np.float64))))
            q[ij] = np.minimum(j * p_s[ij], q1)
            q[i2] = q[m - j]
            pa = np.maximum(pa, q)
        pa = np.maximum(pa, p_s)
        adj = np.empty(m, dtype=np.float64)
        adj[order] = np.clip(pa, 0.0, 1.0)
        out[valid] = adj
        return out

    out[valid] = np.clip(pv, 0.0, 1.0)
    return out


def t_ci(
    est: float,
    se: float,
    df: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    """Student-t confidence interval for two-sided or one-sided alternatives."""
    if not (math.isfinite(est) and math.isfinite(se) and math.isfinite(df) and df > 0.0):
        return (None, None)
    from scipy import stats

    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (float("-inf"), est + crit * se)
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    return (est - crit * se, est + crit * se)


def z_ci(
    est: float,
    se: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    """Normal (z) confidence interval for two-sided or one-sided alternatives."""
    if not (math.isfinite(est) and math.isfinite(se)):
        return (None, None)
    from scipy import stats

    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (float("-inf"), est + crit * se)
    crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (est - crit * se, est + crit * se)
