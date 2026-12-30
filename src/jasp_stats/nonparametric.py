"""R-parity nonparametric location, rank, and equality-of-variances tests.

Implements:
- `hodges_lehmann_one_sample` and `hodges_lehmann_two_sample` (exact DP + asymptotic root-finding)
- `wilcoxon_signed_rank_test` and `mann_whitney_u_test` (both R < 4.4 legacy tie behavior used by
  Classic `jaspTTests` and R 4.x exact-with-ties behavior used by `jaspClassicalTests`)
- `mann_whitney_rank_biserial`
- `levene_test` (Brown-Forsythe median, Levene mean, and trimmed-mean variants, scale-invariant)
"""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple, Sequence

import numpy as np
from scipy import optimize, stats

from .effect_size import rank_biserial_se_and_ci
from .inference import Alternative
from .moments import safe_mean


def _norm_alt(alternative: str) -> Alternative:
    if alternative == "twoSided":
        return "two-sided"
    if alternative in ("two-sided", "greater", "less"):
        return alternative  # type: ignore[return-value]
    raise ValueError(f"Unsupported alternative '{alternative}'.")


# ── Exact Discrete Null Distributions (Supporting Ties) ──────────────────────


def _signrank_exact_dist(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilcoxon signed-rank probability distribution over `weights` (supports half-integer ties)."""
    if len(weights) == 0:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    f = 1 if np.all(weights == np.floor(weights)) else 2
    iw = np.round(f * weights).astype(np.int64)
    s_max = int(np.sum(iw))
    dp = np.zeros(s_max + 1, dtype=np.float64)
    dp[0] = 1.0
    for w_val in iw.tolist():
        if w_val > 0:
            dp[w_val:] += dp[:-w_val].copy()
        dp *= 0.5
    s = np.arange(s_max + 1, dtype=np.float64) / float(f)
    return s, dp


def _psignrank_dist(q: float, s: np.ndarray, dp: np.ndarray, lower_tail: bool = True) -> float:
    mask_lo = s < q + 1e-8
    y = float(np.sum(dp[mask_lo]))
    if lower_tail:
        return min(y, 1.0)
    if abs(y - 1.0) < 0.015625:
        return min(float(np.sum(dp[~mask_lo])), 1.0)
    return max(0.0, 1.0 - y)


def _wilcoxon_ranksum_exact_dist(ranks: np.ndarray, n1: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Mann-Whitney U probability distribution over `ranks` (supports half-integer ties)."""
    n_tot = len(ranks)
    f = 1 if np.all(ranks == np.floor(ranks)) else 2
    iw_sorted = np.sort(np.round(f * ranks).astype(np.int64))
    u_offset = f * n1 * (n1 + 1) // 2
    s_max = int(np.sum(iw_sorted[-n1:]))
    dp = np.zeros((n1 + 1, s_max + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    cur_max = 0
    for idx_i, w_val in enumerate(iw_sorted.tolist()):
        max_k = min(idx_i + 1, n1)
        new_max = min(s_max, cur_max + w_val)
        if new_max >= w_val:
            dp[1 : max_k + 1, w_val : new_max + 1] += dp[0:max_k, 0 : new_max + 1 - w_val].copy()
        cur_max = new_max
    probs = dp[n1, u_offset:] / float(math.comb(n_tot, n1))
    u_vals = np.arange(s_max - u_offset + 1, dtype=np.float64) / float(f)
    return u_vals, probs


def _pwilcox_dist(q: float, u_vals: np.ndarray, probs: np.ndarray, lower_tail: bool = True) -> float:
    mask_lo = u_vals < q + 1e-8
    y = float(np.sum(probs[mask_lo]))
    if lower_tail:
        return min(y, 1.0)
    if abs(y - 1.0) < 0.015625:
        return min(float(np.sum(probs[~mask_lo])), 1.0)
    return max(0.0, 1.0 - y)


def _safe_brentq(fn: Any, a: float, b: float, base_tol: float = 1e-4) -> float:
    span = abs(b - a)
    xtol = base_tol * span if (0.0 < span < 1.0) else base_tol
    try:
        return float(optimize.brentq(fn, a, b, xtol=xtol, rtol=1e-12, maxiter=1000))
    except (RuntimeError, ValueError):
        lo, hi = a, b
        f_lo = fn(lo)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi or abs(hi - lo) <= xtol:
                return float(mid)
            f_mid = fn(mid)
            if f_mid == 0.0:
                return float(mid)
            if (f_lo > 0.0) == (f_mid > 0.0):
                lo, f_lo = mid, f_mid
            else:
                hi = mid
        return float(0.5 * (lo + hi))


# ── Hodges-Lehmann Estimators & Confidence Intervals ─────────────────────────


def _hl_two_sample_asymp(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative,
    *,
    correct: bool = True,
    tol_root: float = 1e-4,
    compute_ci: bool = True,
) -> tuple[float, float | None, float | None, float]:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return (math.nan, None, None, 0.0)
    scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    if not math.isfinite(scale):
        return (math.nan, None, None, 0.0)
    if scale >= 1e50 or (0.0 < scale <= 1e-50):
        est_s, lo_s, hi_s, used_c = _hl_two_sample_asymp(
            x / scale,
            y / scale,
            ci_level,
            alternative,
            correct=correct,
            tol_root=tol_root,
            compute_ci=compute_ci,
        )
        return (
            est_s * scale,
            None if lo_s is None else (lo_s if math.isinf(lo_s) else lo_s * scale),
            None if hi_s is None else (hi_s if math.isinf(hi_s) else hi_s * scale),
            used_c,
        )

    lo_b = float(np.min(x) - np.max(y))
    hi_b = float(np.max(x) - np.min(y))
    if not (math.isfinite(lo_b) and math.isfinite(hi_b)):
        return (math.nan, None, None, 0.0)
    if lo_b == hi_b:
        if not compute_ci:
            return (lo_b, None, None, ci_level)
        if alternative == "greater":
            return (lo_b, lo_b, float("inf"), ci_level)
        if alternative == "less":
            return (lo_b, float("-inf"), hi_b, ci_level)
        return (lo_b, lo_b, hi_b, ci_level)

    n_tot = float(n1 + n2)
    mu_u = n1 * n2 / 2.0
    offset_u = n1 * (n1 + 1.0) / 2.0

    def _stat_z(d: float, use_corr: bool) -> float:
        ranks = stats.rankdata(np.concatenate([x - d, y]))
        _, counts = np.unique(ranks, return_counts=True)
        dz = float(np.sum(ranks[:n1])) - offset_u - mu_u
        tie_adj = (
            float(np.sum(counts**3 - counts)) / (n_tot * (n_tot - 1.0)) if n_tot > 1.0 else 0.0
        )
        sig2 = (n1 * n2 / 12.0) * max((n_tot + 1.0) - tie_adj, 0.0)
        if sig2 <= 0.0:
            return 0.0
        sigma = math.sqrt(sig2)
        if not use_corr:
            corr = 0.0
        elif alternative == "two-sided":
            corr = math.copysign(0.5, dz) if dz != 0.0 else 0.0
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
        return (dz - corr) / sigma

    def _solve(zq: float, use_corr: bool, f_lo: float, f_hi: float) -> float:
        if f_lo <= zq:
            return lo_b
        if f_hi >= zq:
            return hi_b
        return _safe_brentq(lambda d: _stat_z(d, use_corr) - zq, lo_b, hi_b, tol_root)

    f_lo0, f_hi0 = _stat_z(lo_b, False), _stat_z(hi_b, False)
    est = _solve(0.0, False, f_lo0, f_hi0)
    if not compute_ci:
        return (est, None, None, ci_level)

    f_lo, f_hi = _stat_z(lo_b, correct), _stat_z(hi_b, correct)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        z_crit = float(stats.norm.isf(alpha))
        return (est, _solve(z_crit, correct, f_lo, f_hi), float("inf"), ci_level)
    if alternative == "less":
        z_crit = float(stats.norm.ppf(alpha))
        return (est, float("-inf"), _solve(z_crit, correct, f_lo, f_hi), ci_level)
    z_hi = float(stats.norm.isf(alpha / 2.0))
    z_lo = float(stats.norm.ppf(alpha / 2.0))
    return (est, _solve(z_hi, correct, f_lo, f_hi), _solve(z_lo, correct, f_lo, f_hi), ci_level)


def _hl_one_sample_asymp(
    x: np.ndarray,
    ci_level: float,
    alternative: Alternative,
    *,
    correct: bool = True,
    tol_root: float = 1e-4,
    compute_ci: bool = True,
) -> tuple[float, float | None, float | None, float]:
    n = len(x)
    if n == 0:
        return (math.nan, None, None, 0.0)
    scale = float(np.max(np.abs(x)))
    if not math.isfinite(scale):
        return (math.nan, None, None, 0.0)
    if scale >= 1e50 or (0.0 < scale <= 1e-50):
        est_s, lo_s, hi_s, used_c = _hl_one_sample_asymp(
            x / scale,
            ci_level,
            alternative,
            correct=correct,
            tol_root=tol_root,
            compute_ci=compute_ci,
        )
        return (
            est_s * scale,
            None if lo_s is None else (lo_s if math.isinf(lo_s) else lo_s * scale),
            None if hi_s is None else (hi_s if math.isinf(hi_s) else hi_s * scale),
            used_c,
        )

    lo_b, hi_b = float(np.min(x)), float(np.max(x))
    if not (math.isfinite(lo_b) and math.isfinite(hi_b)):
        return (math.nan, None, None, 0.0)
    if lo_b == hi_b:
        if not compute_ci:
            return (lo_b, None, None, ci_level)
        if alternative == "less":
            return (lo_b, float("-inf"), lo_b, 0.0)
        if alternative == "greater":
            return (lo_b, lo_b, float("inf"), 0.0)
        return (lo_b, lo_b, hi_b, 0.0)

    def _stat_z(delta: float, use_corr: bool) -> float:
        xd = x - delta
        xd = xd[xd != 0.0]
        nx = len(xd)
        if nx == 0:
            return 0.0
        dr = stats.rankdata(np.abs(xd))
        zd = float(np.sum(dr[xd > 0.0])) - nx * (nx + 1.0) / 4.0
        _, counts = np.unique(dr, return_counts=True)
        sig2 = (
            nx * (nx + 1.0) * (2.0 * nx + 1.0) / 24.0
            - float(np.sum(counts**3 - counts)) / 48.0
        )
        if sig2 <= 0.0:
            return math.nan
        sigma = math.sqrt(sig2)
        if not use_corr:
            corr = 0.0
        elif alternative == "two-sided":
            corr = math.copysign(0.5, zd) if zd != 0.0 else 0.0
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
        return (zd - corr) / sigma

    def _root(zq: float, use_corr: bool, f_lo: float, f_hi: float) -> float:
        if f_lo <= zq:
            return lo_b
        if f_hi >= zq:
            return hi_b
        return _safe_brentq(lambda d: _stat_z(d, use_corr) - zq, lo_b, hi_b, tol_root)

    wmin0, wmax0 = _stat_z(lo_b, False), _stat_z(hi_b, False)
    est = (
        _root(0.0, False, wmin0, wmax0)
        if (math.isfinite(wmin0) and math.isfinite(wmax0))
        else float(np.median(x))
    )
    if not compute_ci:
        return (est, None, None, ci_level)

    wmin, wmax = _stat_z(lo_b, correct), _stat_z(hi_b, correct)
    if not (math.isfinite(wmin) and math.isfinite(wmax)):
        mid = 0.5 * (lo_b + hi_b)
        return (
            mid,
            float("-inf") if alternative == "less" else math.nan,
            float("inf") if alternative == "greater" else math.nan,
            0.0,
        )

    alpha = 1.0 - ci_level
    achieved_conf = ci_level
    if alternative == "greater":
        while (wmin - float(stats.norm.isf(alpha))) < 0.0:
            alpha *= 2.0
            if alpha >= 1.0:
                return (est, float(np.median(x)), float("inf"), 0.0)
        if 1.0 - ci_level < alpha * 0.75:
            achieved_conf = 1.0 - alpha
        return (est, _root(float(stats.norm.isf(alpha)), correct, wmin, wmax), float("inf"), achieved_conf)
    if alternative == "less":
        while (wmax - float(stats.norm.ppf(alpha))) > 0.0:
            alpha *= 2.0
            if alpha >= 1.0:
                return (est, float("-inf"), float(np.median(x)), 0.0)
        if 1.0 - ci_level < alpha * 0.75:
            achieved_conf = 1.0 - alpha
        return (est, float("-inf"), _root(float(stats.norm.ppf(alpha)), correct, wmin, wmax), achieved_conf)

    while ((wmin - float(stats.norm.isf(alpha / 2.0))) < 0.0) or (
        (wmax - float(stats.norm.ppf(alpha / 2.0))) > 0.0
    ):
        alpha *= 2.0
        if alpha >= 1.0:
            m = float(np.median(x))
            return (est, m, m, 0.0)
    if 1.0 - ci_level < alpha * 0.75:
        achieved_conf = 1.0 - alpha
    return (
        est,
        _root(float(stats.norm.isf(alpha / 2.0)), correct, wmin, wmax),
        _root(float(stats.norm.ppf(alpha / 2.0)), correct, wmin, wmax),
        achieved_conf,
    )


def hodges_lehmann_two_sample(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    ci_level: float = 0.95,
    alternative: str = "two-sided",
    *,
    exact_ties: bool = False,
) -> tuple[float, float | None, float | None]:
    """Hodges-Lehmann two-sample location shift estimator (median of `x_i - y_j`) and CI matching R `stats::wilcox.test`."""
    alt = _norm_alt(alternative)
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n1, n2 = len(xa), len(ya)
    if n1 == 0 or n2 == 0:
        return (math.nan, None, None)

    if exact_ties:
        res = mann_whitney_u_test(xa, ya, ci_level=ci_level, alternative=alt, exact_ties=True)
        return (res["hl"], res["ci_lo"], res["ci_hi"])

    combined = np.concatenate([xa, ya])
    has_ties = len(np.unique(combined)) < len(combined)
    if n1 >= 50 or n2 >= 50 or has_ties:
        est, lo, hi, _ = _hl_two_sample_asymp(xa, ya, ci_level, alt)
        return (est, lo, hi)

    diffs = np.sort((xa[:, None] - ya[None, :]).ravel())
    hl = float(np.median(diffs))
    m = len(diffs)
    alpha = 1.0 - ci_level

    max_u = n1 * n2
    dp = np.zeros((n1 + 1, max_u + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    for i in range(1, n1 + n2 + 1):
        hi_j = min(i, n1)
        for j in range(hi_j, 0, -1):
            shift = i - j
            if shift <= max_u:
                dp[j, shift:] += dp[j - 1, : max_u + 1 - shift]
    probs = dp[n1] / float(np.sum(dp[n1]))
    cdf = np.cumsum(probs)

    def _ci_idx(p_tail: float) -> tuple[int, int]:
        qu = int(np.searchsorted(cdf, p_tail + 1e-12, side="left"))
        if cdf[min(qu, max_u)] <= p_tail + 10.0 * np.finfo(float).eps:
            qu += 1
        qu = max(qu, 1)
        return qu, max_u - qu

    if alt == "greater":
        qu, _ = _ci_idx(alpha)
        return (hl, float(diffs[min(m - 1, qu - 1)]), float("inf"))
    if alt == "less":
        _, ql = _ci_idx(alpha)
        return (hl, float("-inf"), float(diffs[min(m - 1, ql)]))

    qu, ql = _ci_idx(alpha / 2.0)
    return (hl, float(diffs[min(m - 1, qu - 1)]), float(diffs[min(m - 1, ql)]))


def hodges_lehmann_one_sample(
    d: np.ndarray | Sequence[float],
    ci_level: float = 0.95,
    alternative: str = "two-sided",
    *,
    exact_ties: bool = False,
) -> tuple[float, float | None, float | None]:
    """One-sample / paired Hodges-Lehmann pseudomedian and CI matching R `stats::wilcox.test`."""
    alt = _norm_alt(alternative)
    d_arr = np.asarray(d, dtype=np.float64).ravel()
    if len(d_arr) == 0:
        return (math.nan, None, None)

    if exact_ties:
        res = wilcoxon_signed_rank_test(d_arr, ci_level=ci_level, alternative=alt, exact_ties=True)
        return (res["hl"], res["ci_lo"], res["ci_hi"])

    has_zeros = bool(np.any(d_arr == 0.0))
    d_nz = d_arr[d_arr != 0.0]
    nd = len(d_nz)
    if nd == 0:
        return (0.0, None, None)
    has_ties = len(np.unique(np.abs(d_nz))) < nd

    if nd >= 50 or has_ties or has_zeros:
        est, lo, hi, _ = _hl_one_sample_asymp(d_nz, ci_level, alt)
        return (est, lo, hi)

    iu = np.triu_indices(nd)
    walsh = np.sort(0.5 * (d_nz[iu[0]] + d_nz[iu[1]]))
    hl = float(np.median(walsh))
    m = len(walsh)
    alpha = 1.0 - ci_level

    dp = np.zeros(nd * (nd + 1) // 2 + 1, dtype=np.float64)
    dp[0] = 1.0
    for k in range(1, nd + 1):
        dp[k:] += dp[:-k]
        dp *= 0.5
    cdf = np.cumsum(dp)
    toler = 10.0 * np.finfo(float).eps

    def _qsr(p: float) -> int:
        qu = int(np.searchsorted(cdf, p + 1e-12, side="left"))
        if qu < len(cdf) and cdf[qu] <= p + toler:
            qu += 1
        return max(qu, 1)

    if alt == "greater":
        q = _qsr(alpha)
        return (hl, float(walsh[min(m - 1, q - 1)]), float("inf"))
    if alt == "less":
        q = _qsr(alpha)
        ql = nd * (nd + 1) // 2 - q
        return (hl, float("-inf"), float(walsh[min(m - 1, ql)]))

    q = _qsr(alpha / 2.0)
    ql = nd * (nd + 1) // 2 - q
    return (hl, float(walsh[min(m - 1, q - 1)]), float(walsh[min(m - 1, ql)]))


# ── Wilcoxon Signed-Rank & Mann-Whitney U Tests ──────────────────────────────


def wilcoxon_signed_rank_test(
    d: np.ndarray | Sequence[float],
    ci_level: float = 0.95,
    alternative: str = "two-sided",
    *,
    effect_size_ci_level: float | None = None,
    mask_degenerate_es_ci: bool = False,
    exact_ties: bool = False,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """One-sample / paired Wilcoxon signed-rank test matching R `stats::wilcox.test`.

    - `exact_ties=False` (default): matches R < 4.4 / Classic `jaspTTests` (exact when `nd < 50`
      without ties or zeros; continuity-corrected asymptotic otherwise).
    - `exact_ties=True`: matches R 4.x / `jaspClassicalTests` (exact DP even with ties/zeros
      for `n < 50`, also returning achieved confidence level in `used_conf_level`).
    """
    alt = _norm_alt(alternative)
    es_ci = ci_level if effect_size_ci_level is None else effect_size_ci_level
    d_arr = np.asarray(d, dtype=np.float64).ravel()
    n = len(d_arr)
    has_zeros = bool(np.any(d_arr == 0.0))
    d_nz = d_arr[d_arr != 0.0]
    nd = len(d_nz)
    if n == 0 or nd == 0:
        return {
            "v_stat": 0.0,
            "z_stat": 0.0 if exact_ties else math.nan,
            "p": 1.0,
            "hl": 0.0,
            "ci_lo": None,
            "ci_hi": None,
            "used_conf_level": ci_level,
            "r_rb": 0.0,
            "r_se": math.nan,
            "effect_size_se": math.nan,
            "ci_r_lo": None,
            "ci_r_hi": None,
            "nd": 0,
        }

    if exact_ties and n < 50:
        r_all = stats.rankdata(np.abs(d_arr))
        v_stat = float(np.sum(r_all[d_arr > 0.0]))
        z_ranks = r_all[d_arr != 0.0]
        total_nz = float(np.sum(z_ranks))
        r_rb = (v_stat / total_nz) * 2.0 - 1.0 if total_nz > 0.0 else 0.0
        var_pratt = float(np.sum(z_ranks**2)) / 4.0
        z_stat = (v_stat - 0.5 * total_nz) / math.sqrt(var_pratt) if var_pratt > 0.0 else 0.0

        has_ties = len(np.unique(r_all)) < len(r_all)
        has_tz = has_ties or has_zeros
        weights = z_ranks if has_tz else np.arange(1, n + 1, dtype=np.float64)
        s_grid, dp = _signrank_exact_dist(weights)
        if alt == "greater":
            p_val = _psignrank_dist(v_stat - 0.25, s_grid, dp, lower_tail=False)
        elif alt == "less":
            p_val = _psignrank_dist(v_stat, s_grid, dp, lower_tail=True)
        else:
            m_mean = float(np.sum(weights)) / 2.0
            if v_stat > m_mean:
                p_half = _psignrank_dist(v_stat - 0.25, s_grid, dp, lower_tail=False)
            else:
                p_half = _psignrank_dist(v_stat, s_grid, dp, lower_tail=True)
            p_val = min(2.0 * p_half, 1.0)

        iu = np.triu_indices(n)
        diffs = np.sort(0.5 * (d_arr[iu[0]] + d_arr[iu[1]]))
        hl = float(np.median(diffs))
        ci_lo: float | None = None
        ci_hi: float | None = None
        used_conf = ci_level

        if compute_ci:
            alpha = 1.0 - ci_level
            toler = 1e-12
            n_d = len(diffs)
            if not has_tz:
                cdf = np.cumsum(dp)

                def _exact_qu(a: float) -> int:
                    qu = int(np.searchsorted(cdf, a - toler, side="left"))
                    if qu < len(cdf) and cdf[qu] <= a + toler:
                        qu += 1
                    return qu

                if alt == "two-sided":
                    qu = _exact_qu(alpha / 2.0)
                    if qu == 0 or qu > n_d:
                        ci_lo, ci_hi, used_conf = float("-inf"), float("inf"), 1.0
                    else:
                        used_conf = 1.0 - 2.0 * float(cdf[qu - 1])
                        ci_lo, ci_hi = float(diffs[qu - 1]), float(diffs[n_d - qu])
                elif alt == "greater":
                    qu = _exact_qu(alpha)
                    if qu == 0 or qu > n_d:
                        ci_lo, ci_hi, used_conf = float("-inf"), float("inf"), 1.0
                    else:
                        used_conf = 1.0 - float(cdf[qu - 1])
                        ci_lo, ci_hi = float(diffs[qu - 1]), float("inf")
                else:
                    qu = _exact_qu(alpha)
                    if qu == 0 or qu > n_d:
                        ci_lo, ci_hi, used_conf = float("-inf"), float("inf"), 1.0
                    else:
                        used_conf = 1.0 - float(cdf[qu - 1])
                        ci_lo, ci_hi = float("-inf"), float(diffs[n_d - qu])
            else:
                def _ptail(shift: float, lower: bool) -> float:
                    xd = d_arr - shift
                    zr = stats.rankdata(np.abs(xd))
                    v = float(np.sum(zr[xd > 0.0]))
                    sg, dpp = _signrank_exact_dist(zr)
                    return _psignrank_dist(v, sg, dpp, lower_tail=lower)

                def _lower_bound(a: float) -> tuple[float, float]:
                    a_tol = a + toler
                    pi_last = 0.0
                    if _ptail(float(diffs[0]) - 1.0, False) > a_tol:
                        return (float("-inf"), pi_last)
                    for k in range(n_d - 1):
                        p_mid = _ptail(0.5 * (float(diffs[k]) + float(diffs[k + 1])), False)
                        if p_mid > a_tol:
                            return (float(diffs[k]), pi_last)
                        pi_last = p_mid
                    return (float(diffs[-1]), pi_last)

                def _upper_bound(a: float) -> tuple[float, float]:
                    a_tol = a + toler
                    pi_last = 0.0
                    if _ptail(float(diffs[-1]) + 1.0, True) > a_tol:
                        return (float("inf"), pi_last)
                    for k in range(n_d - 2, -1, -1):
                        p_mid = _ptail(0.5 * (float(diffs[k]) + float(diffs[k + 1])), True)
                        if p_mid > a_tol:
                            return (float(diffs[k + 1]), pi_last)
                        pi_last = p_mid
                    return (float(diffs[0]), pi_last)

                if alt == "two-sided":
                    ci_lo, pi_l = _lower_bound(alpha / 2.0)
                    ci_hi, pi_u = _upper_bound(alpha / 2.0)
                    used_conf = 1.0 - (pi_l + pi_u)
                elif alt == "greater":
                    ci_lo, pi_l = _lower_bound(alpha)
                    ci_hi = float("inf")
                    used_conf = 1.0 - pi_l
                else:
                    ci_lo = float("-inf")
                    ci_hi, pi_u = _upper_bound(alpha)
                    used_conf = 1.0 - pi_u

        r_se, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(r_rb, nd, None, es_ci, alt)
        if mask_degenerate_es_ci and ci_r_lo is not None and ci_r_hi is not None and ci_r_lo == ci_r_hi:
            ci_r_lo = ci_r_hi = None
        return {
            "v_stat": v_stat,
            "z_stat": z_stat,
            "p": p_val,
            "hl": hl,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "used_conf_level": used_conf,
            "r_rb": r_rb,
            "r_se": r_se,
            "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
            "ci_r_lo": ci_r_lo,
            "ci_r_hi": ci_r_hi,
            "nd": int(nd),
        }

    abs_nz = np.abs(d_nz)
    ranks = stats.rankdata(abs_nz)
    v_plus = float(np.sum(ranks[d_nz > 0.0]))
    has_ties = len(np.unique(abs_nz)) < nd
    method = "exact" if (nd < 50 and not has_ties and not has_zeros) else "approx"

    if method == "exact":
        res = stats.wilcoxon(d_nz, alternative=alt, zero_method="wilcox", method="exact")
    else:
        res = stats.wilcoxon(
            d_nz,
            alternative=alt,
            zero_method="wilcox",
            correction=True,
            method="approx",
        )
    p_val = float(res.pvalue)

    mean_v = nd * (nd + 1.0) / 4.0
    w_var_raw = (nd * (nd + 1.0) * (2.0 * nd + 1.0)) / 24.0
    z_stat = (v_plus - mean_v) / math.sqrt(w_var_raw)

    maxw = nd * (nd + 1.0) / 2.0
    r_rb = (v_plus / maxw) * 2.0 - 1.0
    r_se, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(r_rb, nd, None, es_ci, alt)
    if mask_degenerate_es_ci and ci_r_lo is not None and ci_r_hi is not None and ci_r_lo == ci_r_hi:
        ci_r_lo = None
        ci_r_hi = None

    if compute_ci:
        hl, ci_lo, ci_hi = hodges_lehmann_one_sample(d_arr, ci_level, alt, exact_ties=False)
        used_conf = ci_level
    else:
        hl, ci_lo, ci_hi, used_conf = _hl_one_sample_asymp(
            d_nz, ci_level, alt, compute_ci=False
        )

    return {
        "v_stat": v_plus,
        "z_stat": z_stat,
        "p": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "used_conf_level": used_conf,
        "r_rb": r_rb,
        "r_se": r_se,
        "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
        "ci_r_lo": ci_r_lo,
        "ci_r_hi": ci_r_hi,
        "nd": int(nd),
    }


def mann_whitney_u_test(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    ci_level: float = 0.95,
    alternative: str = "two-sided",
    *,
    effect_size_ci_level: float | None = None,
    exact_ties: bool = False,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """Two-sample Mann-Whitney U test matching R `stats::wilcox.test(..., correct=TRUE, conf.int=TRUE)`."""
    alt = _norm_alt(alternative)
    es_ci = ci_level if effect_size_ci_level is None else effect_size_ci_level
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n1, n2 = len(xa), len(ya)
    if n1 == 0 or n2 == 0:
        return {
            "u_stat": math.nan,
            "p": math.nan,
            "hl": math.nan,
            "ci_lo": None,
            "ci_hi": None,
            "used_conf_level": ci_level,
            "r_rb": math.nan,
            "r_se": math.nan,
            "effect_size_se": math.nan,
            "ci_r_lo": None,
            "ci_r_hi": None,
        }

    combined = np.concatenate([xa, ya])
    r_all = stats.rankdata(combined)
    u_stat = float(np.sum(r_all[:n1])) - n1 * (n1 + 1.0) / 2.0
    r_rb = (2.0 * u_stat) / float(n1 * n2) - 1.0
    has_ties = len(np.unique(r_all)) < len(r_all)
    r_se, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(r_rb, n1, n2, es_ci, alt)

    if exact_ties and n1 < 50 and n2 < 50:
        diffs = np.sort((xa[:, None] - ya[None, :]).ravel())
        hl = float(np.median(diffs))
        if not has_ties:
            p_val = float(stats.mannwhitneyu(xa, ya, alternative=alt, method="exact").pvalue)
            if not compute_ci:
                return {
                    "u_stat": u_stat,
                    "p": p_val,
                    "hl": hl,
                    "ci_lo": None,
                    "ci_hi": None,
                    "used_conf_level": ci_level,
                    "r_rb": r_rb,
                    "r_se": r_se,
                    "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
                    "ci_r_lo": ci_r_lo,
                    "ci_r_hi": ci_r_hi,
                }
            _, probs = _wilcoxon_ranksum_exact_dist(
                np.arange(1, n1 + n2 + 1, dtype=np.float64), n1
            )
            cdf = np.cumsum(probs)
            n_d = len(diffs)
            alpha = 1.0 - ci_level
            toler = 1e-12

            def _exact_qu(a: float) -> int:
                qu = int(np.searchsorted(cdf, a - toler, side="left"))
                if qu < len(cdf) and cdf[qu] <= a + toler:
                    qu += 1
                return qu

            if alt == "two-sided":
                qu = _exact_qu(alpha / 2.0)
                if qu == 0 or qu > n_d:
                    ci_lo, ci_hi, achieved = float("-inf"), float("inf"), 0.0
                else:
                    achieved = 2.0 * float(cdf[qu - 1])
                    ci_lo, ci_hi = float(diffs[qu - 1]), float(diffs[n_d - qu])
            elif alt == "greater":
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    ci_lo, ci_hi, achieved = float("-inf"), float("inf"), 0.0
                else:
                    achieved = float(cdf[qu - 1])
                    ci_lo, ci_hi = float(diffs[qu - 1]), float("inf")
            else:
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    ci_lo, ci_hi, achieved = float("-inf"), float("inf"), 0.0
                else:
                    achieved = float(cdf[qu - 1])
                    ci_lo, ci_hi = float("-inf"), float(diffs[n_d - qu])
            return {
                "u_stat": u_stat,
                "p": p_val,
                "hl": hl,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "used_conf_level": 1.0 - achieved,
                "r_rb": r_rb,
                "r_se": r_se,
                "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
                "ci_r_lo": ci_r_lo,
                "ci_r_hi": ci_r_hi,
            }

        u_grid, probs = _wilcoxon_ranksum_exact_dist(r_all, n1)
        if alt == "greater":
            p_val = _pwilcox_dist(u_stat - 0.25, u_grid, probs, lower_tail=False)
        elif alt == "less":
            p_val = _pwilcox_dist(u_stat, u_grid, probs, lower_tail=True)
        else:
            p_lo = _pwilcox_dist(u_stat, u_grid, probs, lower_tail=True)
            p_hi = _pwilcox_dist(u_stat - 0.25, u_grid, probs, lower_tail=False)
            p_val = min(2.0 * p_lo, 2.0 * p_hi, 1.0)

        if not compute_ci:
            return {
                "u_stat": u_stat,
                "p": p_val,
                "hl": hl,
                "ci_lo": None,
                "ci_hi": None,
                "used_conf_level": ci_level,
                "r_rb": r_rb,
                "r_se": r_se,
                "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
                "ci_r_lo": ci_r_lo,
                "ci_r_hi": ci_r_hi,
            }

        alpha = 1.0 - ci_level
        toler = 1e-12
        offset_u = n1 * (n1 + 1.0) / 2.0

        def _ptail2(shift: float, lower: bool) -> float:
            zr = stats.rankdata(np.concatenate([xa - shift, ya]))
            w = float(np.sum(zr[:n1])) - offset_u
            ug, pr = _wilcoxon_ranksum_exact_dist(zr, n1)
            q_val = w if lower else w - 0.25
            return _pwilcox_dist(q_val, ug, pr, lower_tail=lower)

        uniq_diffs, uniq_counts = np.unique(diffs, return_counts=True)
        n_u = len(uniq_diffs)

        def _lower_bound2(a: float) -> tuple[float, float]:
            a_tol = a + toler
            if _ptail2(float(uniq_diffs[0]) - 1.0, False) > a_tol:
                return (float("-inf"), 0.0)
            if n_u <= 1 or _ptail2(float(uniq_diffs[-1]) + 1.0, False) <= a_tol:
                return (float(diffs[-1]), _ptail2(float(uniq_diffs[-1]) + 1.0, False))
            lo_k, hi_k = 0, n_u - 2
            while lo_k < hi_k:
                mid = (lo_k + hi_k) // 2
                pm = _ptail2(0.5 * (float(uniq_diffs[mid]) + float(uniq_diffs[mid + 1])), False)
                if pm > a_tol:
                    hi_k = mid
                else:
                    lo_k = mid + 1
            pi_prev = (
                _ptail2(float(uniq_diffs[0]) - 1.0, False)
                if lo_k == 0
                else _ptail2(0.5 * (float(uniq_diffs[lo_k - 1]) + float(uniq_diffs[lo_k])), False)
            )
            if int(uniq_counts[lo_k]) > 1:
                p_knot = _ptail2(float(uniq_diffs[lo_k]), False)
                if p_knot <= a_tol:
                    pi_prev = p_knot
            return (float(uniq_diffs[lo_k]), pi_prev)

        def _upper_bound2(a: float) -> tuple[float, float]:
            a_tol = a + toler
            if _ptail2(float(uniq_diffs[-1]) + 1.0, True) > a_tol:
                return (float("inf"), 0.0)
            if n_u <= 1 or _ptail2(float(uniq_diffs[0]) - 1.0, True) <= a_tol:
                return (float(diffs[0]), _ptail2(float(uniq_diffs[0]) - 1.0, True))
            lo_k, hi_k = 0, n_u - 2
            while lo_k < hi_k:
                mid = (lo_k + hi_k + 1) // 2
                pm = _ptail2(0.5 * (float(uniq_diffs[mid]) + float(uniq_diffs[mid + 1])), True)
                if pm > a_tol:
                    lo_k = mid
                else:
                    hi_k = mid - 1
            pi_prev = (
                _ptail2(float(uniq_diffs[-1]) + 1.0, True)
                if lo_k == n_u - 2
                else _ptail2(0.5 * (float(uniq_diffs[lo_k + 1]) + float(uniq_diffs[lo_k + 2])), True)
            )
            if int(uniq_counts[lo_k + 1]) > 1:
                p_knot = _ptail2(float(uniq_diffs[lo_k + 1]), True)
                if p_knot <= a_tol:
                    pi_prev = p_knot
            return (float(uniq_diffs[lo_k + 1]), pi_prev)

        if alt == "two-sided":
            ci_lo, pi_l = _lower_bound2(alpha / 2.0)
            ci_hi, pi_u = _upper_bound2(alpha / 2.0)
            achieved = pi_l + pi_u
        elif alt == "greater":
            ci_lo, pi_l = _lower_bound2(alpha)
            ci_hi = float("inf")
            achieved = pi_l
        else:
            ci_lo = float("-inf")
            ci_hi, pi_u = _upper_bound2(alpha)
            achieved = pi_u

        return {
            "u_stat": u_stat,
            "p": p_val,
            "hl": hl,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "used_conf_level": 1.0 - achieved,
            "r_rb": r_rb,
            "r_se": r_se,
            "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
            "ci_r_lo": ci_r_lo,
            "ci_r_hi": ci_r_hi,
        }

    method = "exact" if (n1 < 50 and n2 < 50 and not has_ties) else "asymptotic"
    res = stats.mannwhitneyu(xa, ya, alternative=alt, use_continuity=True, method=method)
    p_val = float(res.pvalue)
    if compute_ci:
        hl, ci_lo, ci_hi = hodges_lehmann_two_sample(xa, ya, ci_level, alt, exact_ties=False)
        used_conf = ci_level
    else:
        hl, ci_lo, ci_hi, used_conf = _hl_two_sample_asymp(
            xa, ya, ci_level, alt, compute_ci=False
        )
    return {
        "u_stat": u_stat,
        "p": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "used_conf_level": used_conf,
        "r_rb": r_rb,
        "r_se": r_se,
        "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else math.nan,
        "ci_r_lo": ci_r_lo,
        "ci_r_hi": ci_r_hi,
    }


def mann_whitney_rank_biserial(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
) -> float:
    """Rank-biserial correlation `2 * U / (n1 * n2) - 1` (Kerby 2014 / Classic JASP)."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n1, n2 = len(xa), len(ya)
    if n1 == 0 or n2 == 0:
        return math.nan
    r_all = stats.rankdata(np.concatenate([xa, ya]))
    u_stat = float(np.sum(r_all[:n1])) - n1 * (n1 + 1.0) / 2.0
    return (2.0 * u_stat) / float(n1 * n2) - 1.0


# ── Levene / Brown-Forsythe Test for Equality of Variances ───────────────────


class LeveneResult(NamedTuple):
    statistic: float
    df1: float
    df2: float
    pvalue: float


def levene_test(
    *groups: np.ndarray | Sequence[float] | Sequence[np.ndarray | Sequence[float]],
    center: Literal["median", "mean", "trimmed"] = "median",
    proportiontocut: float = 0.05,
) -> LeveneResult:
    """Scale-invariant Levene (`center='mean'`), Brown-Forsythe (`center='median'`), or trimmed test.

    Accepts either `levene_test(g1, g2, ...)` or a single sequence `levene_test([g1, g2, ...])`.
    Matches R `car::leveneTest` and `scipy.stats.levene` while remaining invariant across
    extreme scales (`1e-200 .. 1e200`).
    """
    raw_groups: Sequence[Any]
    if len(groups) == 1 and isinstance(groups[0], (list, tuple)):
        first = groups[0]
        if first and isinstance(first[0], (np.ndarray, list, tuple)):
            raw_groups = first
        else:
            raw_groups = groups
    else:
        raw_groups = groups

    arrays: list[np.ndarray] = []
    for g in raw_groups:
        a = np.asarray(g, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        arrays.append(a)

    k = len(arrays)
    if k < 2 or any(len(a) == 0 for a in arrays):
        return LeveneResult(math.nan, math.nan, math.nan, math.nan)
    n_tot = sum(len(a) for a in arrays)
    if n_tot <= k:
        return LeveneResult(math.nan, float(k - 1), float(n_tot - k), math.nan)

    # Shift & scale uniformly across all groups to preserve exact invariance on 1e200 / 1e-200
    all_vals = np.concatenate(arrays)
    shift = safe_mean(all_vals)
    if not math.isfinite(shift):
        return LeveneResult(math.nan, float(k - 1), float(n_tot - k), math.nan)
    shifted_all = all_vals - shift
    scale = float(np.max(np.abs(shifted_all)))
    if not math.isfinite(scale):
        return LeveneResult(math.nan, float(k - 1), float(n_tot - k), math.nan)
    if scale == 0.0:
        return LeveneResult(math.nan, float(k - 1), float(n_tot - k), math.nan)

    z_groups: list[np.ndarray] = []
    for a in arrays:
        a_s = (a - shift) / scale
        if center == "median":
            c = float(np.median(a_s))
        elif center == "mean":
            c = float(np.mean(a_s))
        elif center == "trimmed":
            c = float(stats.trim_mean(a_s, proportiontocut))
        else:
            raise ValueError(f"center must be 'median', 'mean', or 'trimmed' (got {center!r}).")
        z_groups.append(np.abs(a_s - c))

    z_all = np.concatenate(z_groups)
    z_grand = float(np.mean(z_all))
    ss_between = 0.0
    ss_within = 0.0
    for zg in z_groups:
        mg = float(np.mean(zg))
        ss_between += len(zg) * (mg - z_grand) ** 2
        ss_within += float(np.sum((zg - mg) ** 2))

    df1 = float(k - 1)
    df2 = float(n_tot - k)
    if ss_within <= 0.0:
        if ss_between <= 0.0:
            return LeveneResult(math.nan, df1, df2, math.nan)
        return LeveneResult(math.inf, df1, df2, 0.0)

    f_val = (ss_between / df1) / (ss_within / df2)
    p_val = float(stats.f.sf(f_val, df1, df2))
    return LeveneResult(float(f_val), df1, df2, p_val)
