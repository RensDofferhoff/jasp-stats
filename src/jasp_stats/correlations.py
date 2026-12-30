"""R-parity correlation estimators, exact Spearman p-values (DP + AS 89), CIs, and partial correlations."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Callable, Literal, Sequence

import numpy as np
from scipy import stats

from .inference import Alternative
from .moments import safe_cov_pair, safe_scale_vec

CorrelationMethod = Literal["pearson", "spearman", "kendall"]


def _norm_alt(alternative: str) -> Alternative:
    if alternative == "twoSided":
        return "two-sided"
    if alternative in ("two-sided", "greater", "less"):
        return alternative  # type: ignore[return-value]
    raise ValueError(f"Unsupported alternative '{alternative}'.")


def safe_corrcoef_pair(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
) -> float:
    """Scale-invariant Pearson correlation between two equal-length finite arrays."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if ax.size < 2 or ax.size != ay.size:
        return math.nan
    if not (bool(np.all(np.isfinite(ax))) and bool(np.all(np.isfinite(ay)))):
        return math.nan
    ux, _, sx = safe_scale_vec(ax)
    uy, _, sy = safe_scale_vec(ay)
    if sx == 0.0 or sy == 0.0:
        return math.nan
    denom = math.sqrt(float(np.dot(ux, ux)) * float(np.dot(uy, uy)))
    if denom == 0.0 or not math.isfinite(denom):
        return math.nan
    return float(max(-1.0, min(1.0, float(np.dot(ux, uy)) / denom)))


def safe_corrcoef_matrix(mat: np.ndarray) -> np.ndarray:
    """Scale-invariant Pearson correlation matrix for a 2-D `(n, p)` array."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("safe_corrcoef_matrix requires a 2-D array.")
    n, p = arr.shape
    if n < 2 or p == 0:
        return np.full((p, p), math.nan, dtype=np.float64)
    u_mat = np.zeros((n, p), dtype=np.float64)
    valid = np.ones(p, dtype=bool)
    for j in range(p):
        u, _, s = safe_scale_vec(arr[:, j])
        if s <= 0.0:
            valid[j] = False
        else:
            norm = math.sqrt(float(np.dot(u, u)))
            if norm <= 0.0 or not math.isfinite(norm):
                valid[j] = False
            else:
                u_mat[:, j] = u / norm
    r_mat = np.clip(u_mat.T @ u_mat, -1.0, 1.0)
    for j in range(p):
        if not valid[j]:
            r_mat[j, :] = math.nan
            r_mat[:, j] = math.nan
        else:
            r_mat[j, j] = 1.0
    return r_mat


def concordance_vector(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> np.ndarray:
    """Vectorized Kendall concordance vector `C[i] = sum_{j != i} sign((x_i - x_j)(y_i - y_j))`."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    n = ax.size
    if n < 2 or n != ay.size:
        return np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    block = 256
    for s in range(0, n, block):
        if check_cancelled is not None:
            check_cancelled()
        e = min(s + block, n)
        dx = ax[s:e, None] - ax[None, :]
        dy = ay[s:e, None] - ay[None, :]
        out[s:e] = np.sum(np.sign(dx) * np.sign(dy), axis=1)
    return out


@functools.lru_cache(maxsize=16)
def _exact_spearman_s_pmf(n: int) -> np.ndarray:
    """Exact permutation PMF of Spearman's `S = sum (R_i - i)^2` over `0..max_S` for tie-free `n <= 9`."""
    max_s = n * (n * n - 1) // 3
    dp: dict[int, np.ndarray] = {0: np.array([1], dtype=np.int64)}
    for mask in range(1, 1 << n):
        i = mask.bit_count() - 1
        out_len = max_s + 1
        acc = np.zeros(out_len, dtype=np.int64)
        for j in range(n):
            if mask & (1 << j):
                shift = (j - i) * (j - i)
                sub = dp[mask ^ (1 << j)]
                if shift < out_len:
                    take = min(len(sub), out_len - shift)
                    acc[shift : shift + take] += sub[:take]
        dp[mask] = acc
    counts = dp[(1 << n) - 1]
    return counts.astype(np.float64) / float(math.factorial(n))


def _prho_as89_ge(js: int, n: int) -> float:
    """Best & Roberts (1975) Algorithm AS 89 upper-tail `P(S >= js)` for tie-free `10 <= n <= 1290`."""
    n3 = float(n) * (float(n) * float(n) - 1.0)
    if js <= 0:
        return 1.0
    if js > round(n3 / 3.0):
        return 0.0
    b = 1.0 / float(n)
    x = (6.0 * (float(js) - 1.0)) / n3 - 1.0
    u = x * math.sqrt(float(n) - 1.0)
    y = u * u
    t1 = b * (0.2274 + b * (0.2531 + 0.1745 * b))
    t2 = y * b * (-0.0758 + b * (0.1033 + 0.3932 * b))
    t3 = (y**2) * (b**2) * (-0.0879 - 0.0151 * b)
    t4 = (y**3) * (b**2) * (0.0072 - 0.0831 * b)
    t5 = (y**4) * (b**3) * 0.0131 - (y**5) * (b**3) * 0.00046
    p = float(stats.norm.sf(u)) + u * math.exp(-0.5 * y) * (t1 + t2 + t3 + t4 + t5)
    return min(max(p, 0.0), 1.0)


def spearman_p_value(
    rho: float,
    n: int,
    alternative: str = "two-sided",
    *,
    has_ties: bool = False,
) -> float:
    """Spearman p-value matching R `stats::cor.test` (exact DP `n<=9`, AS 89 `10<=n<=1290` tie-free, else `t`)."""
    alt = _norm_alt(alternative)
    if not math.isfinite(rho) or n < 3:
        return math.nan

    if not has_ties and 3 <= n <= 9:
        pmf = _exact_spearman_s_pmf(n)
        n3 = float(n * (n * n - 1))
        s_obs = int(round(n3 * (1.0 - rho) / 6.0))
        s_obs = max(0, min(s_obs, len(pmf) - 1))
        p_le = float(np.sum(pmf[: s_obs + 1]))
        p_ge = float(np.sum(pmf[s_obs:]))
        if alt == "greater":
            return min(1.0, p_le)
        if alt == "less":
            return min(1.0, p_ge)
        half = n3 / 6.0
        if s_obs > half:
            return min(1.0, 2.0 * p_ge)
        if s_obs < half:
            return min(1.0, 2.0 * p_le)
        return 1.0

    if not has_ties and 10 <= n <= 1290:
        n3 = float(n) * (float(n) * float(n) - 1.0)
        q = n3 * (1.0 - rho) / 6.0
        js_le = int(round(q)) + 2
        js_ge = int(round(q))
        p_le = 1.0 - _prho_as89_ge(js_le, n)
        p_ge = _prho_as89_ge(js_ge, n)
        if alt == "greater":
            return min(max(p_le, 0.0), 1.0)
        if alt == "less":
            return min(max(p_ge, 0.0), 1.0)
        p_tail = p_ge if q > n3 / 6.0 else p_le
        return min(max(2.0 * p_tail, 0.0), 1.0)

    if abs(rho) >= 1.0:
        if alt == "two-sided":
            return 0.0
        if (alt == "greater" and rho > 0.0) or (alt == "less" and rho < 0.0):
            return 0.0
        return 1.0

    t_stat = rho * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-15))
    if alt == "greater":
        return float(stats.t.sf(t_stat, df=n - 2))
    if alt == "less":
        return float(stats.t.cdf(t_stat, df=n - 2))
    return float(2.0 * stats.t.sf(abs(t_stat), df=n - 2))


def correlation_ci(
    r: float,
    n: int,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    y: np.ndarray | Sequence[float] | None = None,
    method: CorrelationMethod = "pearson",
    ci_level: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Correlation CI matching Classic JASP (Fisher-z for Pearson/Spearman, concordance SE for Kendall)."""
    alt = _norm_alt(alternative)
    if not math.isfinite(r) or n < 4:
        return (math.nan, math.nan)
    alpha = 1.0 - ci_level
    z_crit = float(
        stats.norm.ppf(1.0 - alpha / 2.0)
        if alt == "two-sided"
        else stats.norm.ppf(1.0 - alpha)
    )
    if method in ("pearson", "spearman"):
        if abs(r) >= 1.0:
            lo = 1.0 if r > 0.0 else -1.0
            up = lo
        else:
            z = math.atanh(r)
            se = 1.0 / math.sqrt(n - 3)
            lo = math.tanh(z - z_crit * se)
            up = math.tanh(z + z_crit * se)
    elif method == "kendall":
        if x is None or y is None:
            raise ValueError("Kendall correlation CI requires raw vectors `x` and `y`.")
        conc = concordance_vector(x, y)
        sigma_sq = (
            2.0 * (n - 2) * float(np.var(conc, ddof=1)) / (n * (n - 1)) + 1.0 - r * r
        ) * 2.0 / (n * (n - 1))
        if not math.isfinite(sigma_sq) or sigma_sq < 0.0:
            return (math.nan, math.nan)
        se = math.sqrt(sigma_sq)
        lo = max(-1.0, r - z_crit * se)
        up = min(1.0, r + z_crit * se)
    else:
        raise ValueError(f"Unsupported correlation method '{method}'.")

    if alt == "greater":
        up = 1.0
    elif alt == "less":
        lo = -1.0
    return (float(lo), float(up))


def residualize_pair(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    z_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-safe OLS residualization of `x` and `y` against `[1, z_mat]`."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z_mat, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    n = ax.size
    z_cols = [np.ones(n, dtype=np.float64)]
    for j in range(z.shape[1]):
        u, _, s = safe_scale_vec(z[:, j])
        if s > 0.0:
            z_cols.append(u)
    x_z = np.column_stack(z_cols)

    ux, _, sx = safe_scale_vec(ax)
    uy, _, sy = safe_scale_vec(ay)
    bx, *_ = np.linalg.lstsq(x_z, ux, rcond=None)
    by, *_ = np.linalg.lstsq(x_z, uy, rcond=None)
    return (ux - x_z @ bx) * sx, (uy - x_z @ by) * sy


@dataclass(frozen=True)
class PartialCorrResult:
    r: float
    pvalue: float
    cov_partial: float
    cov_raw: float
    fisher_z: float
    fisher_z_se: float
    df: float


def partial_corr_one(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    z_mat: np.ndarray,
    method: CorrelationMethod = "pearson",
    alternative: str = "two-sided",
) -> PartialCorrResult:
    """Partial correlation matching R `ppcor::pcor.test` (scale-invariant across float64 range)."""
    alt = _norm_alt(alternative)
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z_mat, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    n = ax.size
    gp = z.shape[1]
    cov_raw = safe_cov_pair(ax, ay, ddof=1) if n >= 2 else math.nan

    nan_out = PartialCorrResult(
        r=math.nan,
        pvalue=math.nan,
        cov_partial=math.nan,
        cov_raw=cov_raw,
        fisher_z=math.nan,
        fisher_z_se=math.nan,
        df=float(n - 2 - gp) if method in ("pearson", "spearman") else math.nan,
    )
    if n <= gp + 2 or ay.size != n or z.shape[0] != n:
        return nan_out

    mat = np.column_stack([ax, ay, z])
    if not bool(np.all(np.isfinite(mat))):
        return nan_out

    if method == "pearson":
        rmat = safe_corrcoef_matrix(mat)
    elif method == "spearman":
        mr = np.column_stack([stats.rankdata(mat[:, j]) for j in range(mat.shape[1])])
        rmat = safe_corrcoef_matrix(mr)
    elif method == "kendall":
        k = mat.shape[1]
        rmat = np.eye(k, dtype=np.float64)
        for a in range(k):
            for b in range(a + 1, k):
                tau, _ = stats.kendalltau(mat[:, a], mat[:, b], variant="b")
                if not math.isfinite(tau):
                    return nan_out
                rmat[a, b] = tau
                rmat[b, a] = tau
    else:
        raise ValueError(f"Unsupported correlation method '{method}'.")

    if not bool(np.all(np.isfinite(rmat))):
        return nan_out
    try:
        pmat = np.linalg.inv(rmat)
    except np.linalg.LinAlgError:
        pmat = np.linalg.pinv(rmat)
    denom = math.sqrt(max(float(pmat[0, 0] * pmat[1, 1]), 0.0))
    if denom <= 0.0 or not math.isfinite(denom):
        return nan_out
    r_val = float(max(-1.0, min(1.0, -pmat[0, 1] / denom)))

    p_val = math.nan
    df_out = math.nan
    if method in ("pearson", "spearman"):
        df_p = n - 2 - gp
        df_out = float(df_p)
        if df_p > 0:
            if abs(r_val) >= 1.0:
                if alt == "two-sided":
                    p_val = 0.0
                elif (alt == "greater" and r_val > 0.0) or (alt == "less" and r_val < 0.0):
                    p_val = 0.0
                else:
                    p_val = 1.0
            else:
                t_stat = r_val * math.sqrt(df_p / (1.0 - r_val * r_val))
                if alt == "greater":
                    p_val = float(stats.t.sf(t_stat, df=df_p))
                elif alt == "less":
                    p_val = float(stats.t.cdf(t_stat, df=df_p))
                else:
                    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_p))
    else:
        n_eff = n - gp
        if n_eff >= 2:
            sd = math.sqrt(2.0 * (2.0 * n_eff + 5.0) / (9.0 * n_eff * (n_eff - 1.0)))
            z_stat = r_val / sd if sd > 0.0 else math.nan
            if math.isfinite(z_stat):
                if alt == "greater":
                    p_val = float(stats.norm.sf(z_stat))
                elif alt == "less":
                    p_val = float(stats.norm.cdf(z_stat))
                else:
                    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    cov_partial = math.nan
    if method == "pearson":
        rx, ry = residualize_pair(ax, ay, z)
        if rx.size >= 2:
            cov_partial = safe_cov_pair(rx, ry, ddof=1)

    fish_z = float(math.atanh(r_val)) if abs(r_val) < 1.0 else math.nan
    fish_z_se = (
        1.0 / math.sqrt(n - 3 - gp)
        if (method == "pearson" and (n - 3 - gp) > 0)
        else math.nan
    )
    return PartialCorrResult(
        r=r_val,
        pvalue=p_val,
        cov_partial=cov_partial,
        cov_raw=cov_raw,
        fisher_z=fish_z,
        fisher_z_se=fish_z_se,
        df=df_out,
    )
