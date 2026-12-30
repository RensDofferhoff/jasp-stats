"""R-parity multiple-comparison post-hoc procedures: Tukey HSD, Games-Howell, and Dunnett."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
from scipy import optimize, special, stats

from .inference import Alternative
from .moments import safe_mean, safe_std


@dataclass(frozen=True)
class PairwiseComparison:
    """Single pairwise or treatment-vs-control post-hoc comparison."""

    group1: str
    group2: str
    diff: float
    se: float
    t_stat: float
    df: float
    pvalue: float
    ci_lower: float
    ci_upper: float


@dataclass
class PostHocResult:
    """Collection of post-hoc comparisons from `tukey_hsd`, `games_howell`, or `dunnett_test`."""

    method: Literal["tukey_hsd", "games_howell", "dunnett"]
    comparisons: list[PairwiseComparison]
    group_names: list[str]
    ci_level: float
    critical_value: float | None = None


def _prepare_groups(
    groups: Sequence[np.ndarray | Sequence[float]],
    group_names: Sequence[str] | None,
) -> tuple[list[np.ndarray], list[str]]:
    cleaned: list[np.ndarray] = []
    for g in groups:
        a = np.asarray(g, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        cleaned.append(a)
    k = len(cleaned)
    if group_names is None:
        names = [f"Group {i + 1}" for i in range(k)]
    else:
        names = [str(nm) for nm in group_names]
        if len(names) != k:
            raise ValueError(f"group_names length ({len(names)}) != number of groups ({k}).")
    return cleaned, names


def tukey_hsd(
    groups: Sequence[np.ndarray | Sequence[float]],
    group_names: Sequence[str] | None = None,
    ci_level: float = 0.95,
) -> PostHocResult:
    """Exact Tukey-Kramer HSD pairwise comparisons matching R `stats::TukeyHSD` / `emmeans`."""
    arrs, names = _prepare_groups(groups, group_names)
    k = len(arrs)
    if k < 2:
        raise ValueError("tukey_hsd requires at least 2 groups.")
    ns = [len(a) for a in arrs]
    if any(n < 1 for n in ns):
        raise ValueError("All groups in tukey_hsd must have at least 1 finite observation.")
    n_tot = sum(ns)
    df = float(n_tot - k)
    if df <= 0.0:
        raise ValueError("tukey_hsd requires total N > number of groups.")

    # Shift & scale uniformly across all groups for exact scale invariance across 1e-200..1e200
    all_vals = np.concatenate(arrs)
    shift = safe_mean(all_vals)
    scale = float(np.max(np.abs(all_vals - shift))) if math.isfinite(shift) else 0.0
    if scale == 0.0 or not math.isfinite(scale):
        scale = 1.0

    means_s = [float(np.mean((a - shift) / scale)) for a in arrs]
    ss_within_s = sum(
        float(np.sum((((a - shift) / scale) - m_s) ** 2)) for a, m_s in zip(arrs, means_s)
    )
    mse_s = ss_within_s / df
    q_crit = float(stats.studentized_range.ppf(ci_level, k, df))
    t_crit = q_crit / math.sqrt(2.0)

    comps: list[PairwiseComparison] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff_s = means_s[i] - means_s[j]
            se_s = math.sqrt(mse_s * (1.0 / ns[i] + 1.0 / ns[j]))
            diff = diff_s * scale
            se = se_s * scale
            if se_s > 0.0:
                t_val = diff_s / se_s
                q_val = abs(t_val) * math.sqrt(2.0)
                pval = float(stats.studentized_range.sf(q_val, k, df))
            else:
                t_val = 0.0 if diff_s == 0.0 else math.copysign(math.inf, diff_s)
                pval = 1.0 if diff_s == 0.0 else 0.0
            half = t_crit * se
            comps.append(
                PairwiseComparison(
                    group1=names[i],
                    group2=names[j],
                    diff=float(diff),
                    se=float(se),
                    t_stat=float(t_val),
                    df=df,
                    pvalue=float(max(0.0, min(1.0, pval))),
                    ci_lower=float(diff - half),
                    ci_upper=float(diff + half),
                )
            )

    return PostHocResult(
        method="tukey_hsd",
        comparisons=comps,
        group_names=names,
        ci_level=float(ci_level),
        critical_value=q_crit,
    )


def games_howell(
    groups: Sequence[np.ndarray | Sequence[float]],
    group_names: Sequence[str] | None = None,
    ci_level: float = 0.95,
) -> PostHocResult:
    """Exact Games-Howell unequal-variance pairwise comparisons (Welch-Satterthwaite df + studentized range)."""
    arrs, names = _prepare_groups(groups, group_names)
    k = len(arrs)
    if k < 2:
        raise ValueError("games_howell requires at least 2 groups.")

    all_vals = np.concatenate([a for a in arrs if a.size > 0])
    shift = safe_mean(all_vals) if all_vals.size > 0 else 0.0
    scale = float(np.max(np.abs(all_vals - shift))) if (all_vals.size > 0 and math.isfinite(shift)) else 1.0
    if scale == 0.0 or not math.isfinite(scale):
        scale = 1.0

    scaled = [(a - shift) / scale for a in arrs]
    comps: list[PairwiseComparison] = []
    for i in range(k):
        for j in range(i + 1, k):
            yi, yj = scaled[i], scaled[j]
            ni, nj = len(yi), len(yj)
            if ni < 2 or nj < 2:
                comps.append(
                    PairwiseComparison(
                        group1=names[i],
                        group2=names[j],
                        diff=math.nan,
                        se=math.nan,
                        t_stat=math.nan,
                        df=math.nan,
                        pvalue=math.nan,
                        ci_lower=math.nan,
                        ci_upper=math.nan,
                    )
                )
                continue

            mi, mj = float(np.mean(yi)), float(np.mean(yj))
            si, sj = safe_std(yi, ddof=1), safe_std(yj, ddof=1)
            sei = si / math.sqrt(ni) if math.isfinite(si) else math.nan
            sej = sj / math.sqrt(nj) if math.isfinite(sj) else math.nan
            se_s = math.hypot(sei, sej) if (math.isfinite(sei) and math.isfinite(sej)) else math.nan
            diff_s = mi - mj
            diff = diff_s * scale
            se = se_s * scale if math.isfinite(se_s) else math.nan

            if math.isfinite(se_s) and se_s > 0.0:
                a_r = sei / se_s
                b_r = sej / se_s
                v_den = (a_r**4) / (ni - 1.0) + (b_r**4) / (nj - 1.0)
                df_ij = 1.0 / v_den if v_den > 0.0 else math.nan
                t_ij = diff_s / se_s
                q_ij = abs(t_ij) * math.sqrt(2.0)
                p_ij = (
                    float(stats.studentized_range.sf(q_ij, k, df_ij))
                    if math.isfinite(df_ij)
                    else math.nan
                )
                q_cr = (
                    float(stats.studentized_range.ppf(ci_level, k, df_ij) / math.sqrt(2.0))
                    if math.isfinite(df_ij)
                    else math.nan
                )
                ci_lo = diff - q_cr * se if math.isfinite(q_cr) else math.nan
                ci_hi = diff + q_cr * se if math.isfinite(q_cr) else math.nan
            else:
                df_ij = math.nan
                t_ij = math.nan
                p_ij = math.nan
                ci_lo = math.nan
                ci_hi = math.nan

            comps.append(
                PairwiseComparison(
                    group1=names[i],
                    group2=names[j],
                    diff=float(diff),
                    se=float(se),
                    t_stat=float(t_ij),
                    df=float(df_ij),
                    pvalue=float(p_ij),
                    ci_lower=float(ci_lo),
                    ci_upper=float(ci_hi),
                )
            )

    return PostHocResult(
        method="games_howell",
        comparisons=comps,
        group_names=names,
        ci_level=float(ci_level),
        critical_value=None,
    )


def dunnett_two_sided_p_and_crit(
    t_vals: np.ndarray | Sequence[float],
    corr_mat: np.ndarray,
    df: float,
    ci_level: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Deterministic two-sided Dunnett p-values and simultaneous CI critical value via 2D Gauss quadrature."""
    tv_arr = np.asarray(t_vals, dtype=np.float64).ravel()
    m = int(len(tv_arr))
    if m <= 0 or not math.isfinite(df) or df <= 0.0:
        return np.full(m, math.nan, dtype=np.float64), math.nan
    if m == 1:
        p = 2.0 * float(stats.t.sf(abs(float(tv_arr[0])), df=df))
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df))
        return np.array([p], dtype=np.float64), crit

    corr = np.asarray(corr_mat, dtype=np.float64)
    off_prod = np.maximum(corr, 0.0)
    if m >= 3:
        rows_a: list[np.ndarray] = []
        rhs_b: list[float] = []
        for i in range(m):
            for j in range(i + 1, m):
                r_ij = float(off_prod[i, j])
                if r_ij > 1e-8:
                    row = np.zeros(m, dtype=np.float64)
                    row[i] = 1.0
                    row[j] = 1.0
                    rows_a.append(row)
                    rhs_b.append(math.log(min(r_ij, 0.9999)))
        if rows_a:
            A = np.vstack(rows_a)
            sol, *_ = np.linalg.lstsq(A, np.array(rhs_b), rcond=None)
            lam = np.clip(np.exp(sol), 0.0, 0.999)
        else:
            lam = np.zeros(m, dtype=np.float64)
    else:
        r01 = max(float(off_prod[0, 1]), 0.0)
        lam = np.full(m, math.sqrt(min(r01, 0.999)), dtype=np.float64)
    denom = np.sqrt(np.maximum(1.0 - lam * lam, 1e-8))

    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    z0_grid = gh_x * math.sqrt(2.0)
    z0_w = gh_w / math.sqrt(math.pi)

    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    q_grid = 0.5 * (gl_x + 1.0)
    q_w = 0.5 * gl_w
    s_grid = np.sqrt(stats.chi2.ppf(np.clip(q_grid, 1e-12, 1.0 - 1e-12), df=df) / df)

    def _cdf_equicord(c: float) -> float:
        if not math.isfinite(c) or c <= 0.0:
            return 0.0
        if c > 50.0:
            return 1.0
        cs = (c * s_grid)[:, None, None]
        lz = lam[None, None, :] * z0_grid[None, :, None]
        hi = (cs + lz) / denom[None, None, :]
        lo = (-cs + lz) / denom[None, None, :]
        prob_z = np.prod(special.ndtr(hi) - special.ndtr(lo), axis=2)
        return float(np.dot(q_w, prob_z @ z0_w))

    p_vals = np.array(
        [max(0.0, min(1.0, 1.0 - _cdf_equicord(abs(float(tv))))) for tv in tv_arr],
        dtype=np.float64,
    )
    crit = float(
        optimize.brentq(
            lambda c: _cdf_equicord(c) - ci_level,
            0.0,
            max(15.0, float(stats.t.ppf(1.0 - (1.0 - ci_level) / (2.0 * m), df=df)) * 1.5),
            xtol=1e-7,
        )
    )
    return p_vals, crit


def dunnett_test(
    control: np.ndarray | Sequence[float],
    treatments: Sequence[np.ndarray | Sequence[float]],
    *,
    control_name: str = "Control",
    treatment_names: Sequence[str] | None = None,
    alternative: Alternative | Literal["twoSided"] = "two-sided",
    ci_level: float = 0.95,
    rng: int | np.random.Generator | None = 42,
) -> PostHocResult:
    """Dunnett's many-to-one test comparing each treatment against a common control.

    Uses `scipy.stats.dunnett` (with scale-invariance guard) and falls back cleanly to
    exact 2D Gauss-Hermite x Gauss-Legendre multivariate-t quadrature when needed.
    """
    alt: Alternative = "two-sided" if alternative == "twoSided" else alternative
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative '{alternative}'.")

    ctrl = np.asarray(control, dtype=np.float64).ravel()
    ctrl = ctrl[np.isfinite(ctrl)]
    trts = [np.asarray(t, dtype=np.float64).ravel() for t in treatments]
    trts = [t[np.isfinite(t)] for t in trts]
    m = len(trts)
    if m < 1:
        raise ValueError("dunnett_test requires at least 1 treatment group.")
    if ctrl.size < 1 or any(t.size < 1 for t in trts):
        raise ValueError("Control and all treatment groups must contain at least 1 finite value.")

    t_names = (
        [f"Treatment {i + 1}" for i in range(m)]
        if treatment_names is None
        else [str(nm) for nm in treatment_names]
    )
    if len(t_names) != m:
        raise ValueError(f"treatment_names length ({len(t_names)}) != number of treatments ({m}).")

    all_groups = [ctrl, *trts]
    ns = [len(g) for g in all_groups]
    n_tot = sum(ns)
    df = float(n_tot - (m + 1))
    if df <= 0.0:
        raise ValueError("dunnett_test requires total N > number of groups.")

    all_vals = np.concatenate(all_groups)
    shift = safe_mean(all_vals)
    scale = float(np.max(np.abs(all_vals - shift))) if math.isfinite(shift) else 0.0
    if scale == 0.0 or not math.isfinite(scale):
        scale = 1.0

    ctrl_s = (ctrl - shift) / scale
    trts_s = [(t - shift) / scale for t in trts]

    m_ctrl = float(np.mean(ctrl_s))
    m_trts = [float(np.mean(t)) for t in trts_s]
    ss_within = float(np.sum((ctrl_s - m_ctrl) ** 2)) + sum(
        float(np.sum((t - mt) ** 2)) for t, mt in zip(trts_s, m_trts)
    )
    mse_s = ss_within / df
    n0 = float(len(ctrl_s))

    diffs_s = np.array([mt - m_ctrl for mt in m_trts], dtype=np.float64)
    ses_s = np.array([math.sqrt(mse_s * (1.0 / len(t) + 1.0 / n0)) for t in trts_s], dtype=np.float64)
    t_stats = np.where(ses_s > 0.0, diffs_s / ses_s, np.where(diffs_s == 0.0, 0.0, np.sign(diffs_s) * math.inf))

    # Try scipy.stats.dunnett first (exact multivariate-t integration in SciPy >= 1.11)
    pvals: np.ndarray | None = None
    ci_los_s: np.ndarray | None = None
    ci_his_s: np.ndarray | None = None
    crit_val: float | None = None

    if hasattr(stats, "dunnett") and mse_s > 0.0:
        try:
            gen = np.random.default_rng(rng) if isinstance(rng, int) else rng
            res_sp = stats.dunnett(*trts_s, control=ctrl_s, alternative=alt, random_state=gen)
            pvals = np.asarray(res_sp.pvalue, dtype=np.float64)
            ci_sp = res_sp.confidence_interval(confidence_level=ci_level)
            ci_los_s = np.asarray(ci_sp.low, dtype=np.float64)
            ci_his_s = np.asarray(ci_sp.high, dtype=np.float64)
            if alt == "two-sided" and ses_s[0] > 0.0:
                crit_val = float((ci_his_s[0] - diffs_s[0]) / ses_s[0])
        except Exception:
            pvals = None

    if pvals is None or ci_los_s is None or ci_his_s is None:
        # Exact deterministic Gauss-Hermite x Gauss-Legendre fallback
        lam = np.array([math.sqrt(len(t) / (len(t) + n0)) for t in trts_s], dtype=np.float64)
        corr_mat = np.outer(lam, lam)
        np.fill_diagonal(corr_mat, 1.0)
        if alt == "two-sided":
            pvals, crit_val = dunnett_two_sided_p_and_crit(t_stats, corr_mat, df, ci_level=ci_level)
            ci_los_s = diffs_s - crit_val * ses_s
            ci_his_s = diffs_s + crit_val * ses_s
        else:
            # One-sided exact rank-1 Gauss-Hermite x Gauss-Legendre CDF: P(max_i T_i <= c)
            denom = np.sqrt(np.maximum(1.0 - lam * lam, 1e-8))
            gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
            z0_grid = gh_x * math.sqrt(2.0)
            z0_w = gh_w / math.sqrt(math.pi)
            gl_x, gl_w = np.polynomial.legendre.leggauss(32)
            q_grid = 0.5 * (gl_x + 1.0)
            q_w = 0.5 * gl_w
            s_grid = np.sqrt(stats.chi2.ppf(np.clip(q_grid, 1e-12, 1.0 - 1e-12), df=df) / df)

            def _one_sided_cdf(c: float) -> float:
                cs = (c * s_grid)[:, None, None]
                lz = lam[None, None, :] * z0_grid[None, :, None]
                prob_z = np.prod(special.ndtr((cs + lz) / denom[None, None, :]), axis=2)
                return float(np.dot(q_w, prob_z @ z0_w))

            signed_t = t_stats if alt == "greater" else -t_stats
            pvals = np.array(
                [max(0.0, min(1.0, 1.0 - _one_sided_cdf(float(tv)))) for tv in signed_t],
                dtype=np.float64,
            )
            hi_b = max(15.0, float(stats.t.ppf(1.0 - (1.0 - ci_level) / m, df=df)) * 1.5)
            crit_val = float(optimize.brentq(lambda c: _one_sided_cdf(c) - ci_level, -10.0, hi_b, xtol=1e-7))
            if alt == "greater":
                ci_los_s = diffs_s - crit_val * ses_s
                ci_his_s = np.full(m, math.inf, dtype=np.float64)
            else:
                ci_los_s = np.full(m, -math.inf, dtype=np.float64)
                ci_his_s = diffs_s + crit_val * ses_s

    comps: list[PairwiseComparison] = []
    for i in range(m):
        diff = float(diffs_s[i] * scale)
        se = float(ses_s[i] * scale)
        lo = float(ci_los_s[i]) if math.isinf(ci_los_s[i]) else float(ci_los_s[i] * scale)
        hi = float(ci_his_s[i]) if math.isinf(ci_his_s[i]) else float(ci_his_s[i] * scale)
        comps.append(
            PairwiseComparison(
                group1=t_names[i],
                group2=str(control_name),
                diff=diff,
                se=se,
                t_stat=float(t_stats[i]),
                df=df,
                pvalue=float(max(0.0, min(1.0, pvals[i]))),
                ci_lower=lo,
                ci_upper=hi,
            )
        )

    return PostHocResult(
        method="dunnett",
        comparisons=comps,
        group_names=[str(control_name), *t_names],
        ci_level=float(ci_level),
        critical_value=crit_val,
    )
