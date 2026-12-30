"""Effect-size corrections, asymptotic SEs, and exact noncentral-t / Fisher-z confidence intervals."""

from __future__ import annotations

import math

from .inference import Alternative


def hedges_j(df: float) -> float:
    """Exact Hedges' g small-sample bias correction factor J(df)."""
    if not math.isfinite(df) or df <= 1.0:
        return 1.0
    if df > 300.0:
        return 1.0 - 3.0 / (4.0 * df - 1.0)
    return math.exp(
        math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0)
    )


def cohen_d_se_approx(d: float, n1: int, n2: int | None = None) -> float:
    """Asymptotic standard error of Cohen's d (Hedges & Olkin 1985)."""
    if not math.isfinite(d):
        return float("nan")
    if n2 is None:
        return math.sqrt(1.0 / n1 + (d * d) / (2.0 * n1))
    return math.sqrt((n1 + n2) / (n1 * n2) + (d * d) / (2.0 * (n1 + n2)))


def noncentral_t_ci_for_d(
    t_stat: float,
    df: float,
    scale_factor: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    """Exact noncentral-t CI for standardized effect size `d = t_stat * scale_factor`."""
    if not (math.isfinite(t_stat) and math.isfinite(df) and df > 0.0 and scale_factor > 0.0):
        return (None, None)
    from scipy import optimize, stats

    alpha = 1.0 - ci_level
    if alternative == "greater":
        p_lo, p_hi = 1.0 - alpha, None
    elif alternative == "less":
        p_lo, p_hi = None, alpha
    else:
        p_lo, p_hi = 1.0 - alpha / 2.0, alpha / 2.0

    def _solve_ncp(target_cdf: float) -> float | None:
        f0 = float(stats.nct.cdf(t_stat, df=df, nc=t_stat)) - target_cdf
        if not math.isfinite(f0):
            return None
        if abs(f0) < 1e-12:
            return float(t_stat)

        direction = 1.0 if f0 > 0.0 else -1.0
        a = float(t_stat)
        fa = f0
        step = max(0.5, 0.25 * abs(t_stat))
        for _ in range(48):
            cand = a + direction * step
            fc = float(stats.nct.cdf(t_stat, df=df, nc=cand)) - target_cdf
            if not math.isfinite(fc):
                step *= 0.5
                if step < 1e-9:
                    return None
                continue
            if fa * fc <= 0.0:
                lo_b, hi_b = (a, cand) if a < cand else (cand, a)
                try:
                    return float(
                        optimize.brentq(
                            lambda nc: float(stats.nct.cdf(t_stat, df=df, nc=nc)) - target_cdf,
                            lo_b,
                            hi_b,
                            xtol=1e-9,
                            maxiter=200,
                        )
                    )
                except ValueError:
                    return None
            a, fa = cand, fc
            step *= 2.0
        return None

    nc_lo = _solve_ncp(p_lo) if p_lo is not None else float("-inf")
    nc_hi = _solve_ncp(p_hi) if p_hi is not None else float("inf")
    d_lo = (nc_lo * scale_factor) if nc_lo is not None else None
    d_hi = (nc_hi * scale_factor) if nc_hi is not None else None
    return (d_lo, d_hi)


def rank_biserial_se_and_ci(
    r_rb: float,
    n1: int,
    n2: int | None,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """SE and Fisher-z CI for rank-biserial correlation (matches Classic JASP `jaspTTests`)."""
    if not math.isfinite(r_rb):
        return (float("nan"), None, None)
    from scipy import stats

    if n2 is None:
        se = math.sqrt((2.0 * n1**3 + 3.0 * n1**2 + n1) / 6.0) / (n1 * (n1 + 1.0) / 2.0)
    else:
        se = math.sqrt((n1 + n2 + 1.0) / (3.0 * n1 * n2))

    if r_rb >= 1.0:
        z_r = float("inf")
    elif r_rb <= -1.0:
        z_r = float("-inf")
    else:
        z_r = math.atanh(r_rb)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, math.tanh(z_r - z_crit * se), float("inf"))
    if alternative == "less":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, float("-inf"), math.tanh(z_r + z_crit * se))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (se, math.tanh(z_r - z_crit * se), math.tanh(z_r + z_crit * se))
