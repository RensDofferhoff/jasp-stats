"""R-parity nonparametric resampling: percentile & exact jackknife BCa bootstrap CIs and p-values."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy import stats

from .moments import safe_std
from .quantiles import r_quantile

BootstrapMethod = Literal["percentile", "bca"]


@dataclass
class BootstrapCiResult:
    """Result of `bootstrap_ci` or `bca_ci_from_samples`."""

    estimate: float
    ci_lower: float
    ci_upper: float
    se: float
    bias: float
    median: float
    method: BootstrapMethod
    n_boot: int
    z0: float | None = None
    acceleration: float | None = None
    boot_samples: np.ndarray | None = None


def boot_norm_inter(t_arr: np.ndarray | Sequence[float], alpha: float) -> float:
    """Normal-scale order-statistic interpolation matching R `boot:::norm.inter`."""
    arr = np.asarray(t_arr, dtype=np.float64).ravel()
    tstar = np.sort(arr[np.isfinite(arr)])
    r_cnt = len(tstar)
    if r_cnt == 0:
        return math.nan
    rk = (r_cnt + 1) * float(alpha)
    if rk <= 1.0:
        return float(tstar[0])
    if rk >= float(r_cnt):
        return float(tstar[-1])
    k = int(math.trunc(rk))
    if float(k) == rk:
        return float(tstar[k - 1])
    z_a = float(stats.norm.ppf(alpha))
    z_k = float(stats.norm.ppf(k / (r_cnt + 1.0)))
    z_k1 = float(stats.norm.ppf((k + 1.0) / (r_cnt + 1.0)))
    span = z_k1 - z_k
    w = (z_a - z_k) / span if abs(span) > 1e-12 else (rk - k)
    return float(tstar[k - 1] + w * (tstar[k] - tstar[k - 1]))


def _bca_z0_and_acc(
    valid: np.ndarray,
    theta_hat: float,
    jack_vals: np.ndarray | None,
) -> tuple[float | None, float | None]:
    prop_lt = float(np.mean(valid < theta_hat))
    if not (0.0 < prop_lt < 1.0):
        return None, None
    z0 = float(stats.norm.ppf(prop_lt))
    acc = 0.0
    if jack_vals is not None:
        jv = np.asarray(jack_vals, dtype=np.float64).ravel()
        jv = jv[np.isfinite(jv)]
        if jv.size >= 2:
            diff = float(np.mean(jv)) - jv
            denom = 6.0 * (float(np.sum(diff * diff)) ** 1.5)
            if denom > 1e-15:
                acc = float(np.sum(diff**3)) / denom
    return z0, acc


def bca_ci_from_samples(
    theta_hat: float,
    boot_vals: np.ndarray | Sequence[float],
    jack_vals: np.ndarray | Sequence[float] | None = None,
    *,
    ci_level: float = 0.95,
    method: BootstrapMethod = "bca",
    acceleration_override: float | None = None,
) -> BootstrapCiResult:
    """Compute percentile or BCa bootstrap CI summary from precomputed bootstrap replicates."""
    b_arr = np.asarray(boot_vals, dtype=np.float64).ravel()
    valid = b_arr[np.isfinite(b_arr)]
    n_valid = int(valid.size)
    if n_valid < 2 or not math.isfinite(theta_hat):
        return BootstrapCiResult(
            estimate=float(theta_hat),
            ci_lower=math.nan,
            ci_upper=math.nan,
            se=math.nan,
            bias=math.nan,
            median=math.nan,
            method=method,
            n_boot=n_valid,
        )

    boot_med = float(np.median(valid))
    boot_mean = float(np.mean(valid))
    bias = boot_mean - float(theta_hat)
    boot_se = safe_std(valid, ddof=1)

    alpha = 0.5 * (1.0 - float(ci_level))
    if bool(np.all(valid == valid[0])):
        val0 = float(valid[0])
        return BootstrapCiResult(
            estimate=float(theta_hat),
            ci_lower=val0,
            ci_upper=val0,
            se=0.0,
            bias=bias,
            median=val0,
            method=method,
            n_boot=n_valid,
        )

    if method == "percentile":
        lo_p, hi_p = r_quantile(valid, [alpha, 1.0 - alpha], qtype=7).tolist()
        return BootstrapCiResult(
            estimate=float(theta_hat),
            ci_lower=float(lo_p),
            ci_upper=float(hi_p),
            se=boot_se,
            bias=bias,
            median=boot_med,
            method="percentile",
            n_boot=n_valid,
        )

    z0, acc = _bca_z0_and_acc(
        valid,
        float(theta_hat),
        None if jack_vals is None else np.asarray(jack_vals, dtype=np.float64),
    )
    if acceleration_override is not None and math.isfinite(acceleration_override):
        acc = float(acceleration_override)
    if z0 is None:
        lo_p, hi_p = r_quantile(valid, [alpha, 1.0 - alpha], qtype=7).tolist()
        return BootstrapCiResult(
            estimate=float(theta_hat),
            ci_lower=float(lo_p),
            ci_upper=float(hi_p),
            se=boot_se,
            bias=bias,
            median=boot_med,
            method="bca",
            n_boot=n_valid,
            z0=None,
            acceleration=acc,
        )

    acc_eff = 0.0 if acc is None else acc
    z_lo = float(stats.norm.ppf(alpha))
    z_hi = float(stats.norm.ppf(1.0 - alpha))
    d_lo = 1.0 - acc_eff * (z0 + z_lo)
    d_hi = 1.0 - acc_eff * (z0 + z_hi)
    if abs(d_lo) > 1e-12 and abs(d_hi) > 1e-12:
        a_lo = float(stats.norm.cdf(z0 + (z0 + z_lo) / d_lo))
        a_hi = float(stats.norm.cdf(z0 + (z0 + z_hi) / d_hi))
        lo = boot_norm_inter(valid, a_lo)
        hi = boot_norm_inter(valid, a_hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            lo = boot_norm_inter(valid, alpha)
            hi = boot_norm_inter(valid, 1.0 - alpha)
    else:
        lo = boot_norm_inter(valid, alpha)
        hi = boot_norm_inter(valid, 1.0 - alpha)

    return BootstrapCiResult(
        estimate=float(theta_hat),
        ci_lower=float(lo),
        ci_upper=float(hi),
        se=boot_se,
        bias=bias,
        median=boot_med,
        method="bca",
        n_boot=n_valid,
        z0=z0,
        acceleration=acc_eff,
    )


def bca_bootstrap_pval(
    boot_vals: np.ndarray | Sequence[float],
    theta_hat: float,
    jack_vals: np.ndarray | Sequence[float] | None = None,
    *,
    null_val: float = 0.0,
) -> float:
    """Two-sided BCa (with percentile fallback) p-value matching R `boot.pval`."""
    arr = np.asarray(boot_vals, dtype=np.float64).ravel()
    valid = np.sort(arr[np.isfinite(arr)])
    B = len(valid)
    if B < 10 or not math.isfinite(theta_hat):
        return math.nan
    z0, acc = _bca_z0_and_acc(
        valid,
        float(theta_hat),
        None if jack_vals is None else np.asarray(jack_vals, dtype=np.float64),
    )

    def _bounds(alpha: float) -> tuple[float, float]:
        q_lo = 0.5 * alpha
        q_hi = 1.0 - 0.5 * alpha
        if z0 is not None and acc is not None:
            za_lo = float(stats.norm.ppf(q_lo))
            za_hi = float(stats.norm.ppf(q_hi))
            d_lo = 1.0 - acc * (z0 + za_lo)
            d_hi = 1.0 - acc * (z0 + za_hi)
            if abs(d_lo) > 1e-9 and abs(d_hi) > 1e-9:
                p_lo = float(stats.norm.cdf(z0 + (z0 + za_lo) / d_lo))
                p_hi = float(stats.norm.cdf(z0 + (z0 + za_hi) / d_hi))
                return (
                    float(np.quantile(valid, min(max(p_lo, 0.0), 1.0))),
                    float(np.quantile(valid, min(max(p_hi, 0.0), 1.0))),
                )
        return float(np.quantile(valid, q_lo)), float(np.quantile(valid, q_hi))

    lo_max, hi_max = _bounds(1.0 - 1e-10)
    if lo_max <= null_val <= hi_max:
        return 1.0
    lo_min, hi_min = _bounds(1e-10)
    if not (lo_min <= null_val <= hi_min):
        return 1.0 / float(B + 1)

    lo_a, hi_a = 1e-10, 1.0 - 1e-10
    for _ in range(40):
        mid = 0.5 * (lo_a + hi_a)
        b_lo, b_hi = _bounds(mid)
        if b_lo <= null_val <= b_hi:
            lo_a = mid
        else:
            hi_a = mid
    return float(max(hi_a, 1.0 / float(B)))


def _is_multi_sample_tuple(data: Any) -> bool:
    if not isinstance(data, tuple):
        return False
    if len(data) == 0:
        return False
    return all(isinstance(elem, (np.ndarray, list, tuple)) for elem in data)


def bootstrap_ci(
    data: np.ndarray | Sequence[float] | tuple[np.ndarray | Sequence[float], ...],
    stat_fn: Callable[..., float],
    n_boot: int = 1000,
    ci_level: float = 0.95,
    method: BootstrapMethod = "percentile",
    seed: int = 42,
    *,
    paired: bool = False,
    return_samples: bool = False,
    check_cancelled: Callable[[], None] | None = None,
) -> BootstrapCiResult:
    """Nonparametric bootstrap confidence interval (`percentile` or exact jackknife `bca`).

    Supported `data` shapes:
    - 1-D array `x`: resamples elements with replacement; calls `stat_fn(x_boot)`.
    - 2-D array `M` of shape `(n, k)`: resamples rows with replacement; calls `stat_fn(M_boot)`.
    - `tuple` of 1-D arrays `(x1, x2, ...)`:
      - `paired=True`: resamples shared row indices across all equal-length arrays; calls
        `stat_fn(x1[idx], x2[idx], ...)`.
      - `paired=False` (default): independent stratified resampling within each group; calls
        `stat_fn(g1_boot, g2_boot, ...)` and uses exact multi-sample jackknife acceleration for BCa.
    """
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca' (got {method!r}).")
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2 (got {n_boot}).")

    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(int(n_boot), dtype=np.float64)

    if _is_multi_sample_tuple(data):
        groups = [np.asarray(g, dtype=np.float64).ravel() for g in data]  # type: ignore[union-attr]
        if any(g.size < 2 for g in groups):
            return BootstrapCiResult(
                estimate=math.nan,
                ci_lower=math.nan,
                ci_upper=math.nan,
                se=math.nan,
                bias=math.nan,
                median=math.nan,
                method=method,
                n_boot=0,
            )

        theta_hat = float(stat_fn(*groups))
        if paired:
            n = groups[0].size
            if any(g.size != n for g in groups):
                raise ValueError("paired=True requires all arrays in data tuple to have equal length.")
            for b in range(int(n_boot)):
                if check_cancelled is not None and (b & 63) == 0:
                    check_cancelled()
                idx = rng.integers(0, n, size=n)
                boot_vals[b] = float(stat_fn(*(g[idx] for g in groups)))

            jack_vals: np.ndarray | None = None
            if method == "bca":
                jack_vals = np.empty(n, dtype=np.float64)
                for i in range(n):
                    if check_cancelled is not None and (i & 63) == 0:
                        check_cancelled()
                    jack_vals[i] = float(stat_fn(*(np.delete(g, i) for g in groups)))
            res = bca_ci_from_samples(theta_hat, boot_vals, jack_vals, ci_level=ci_level, method=method)
        else:
            # Independent multi-group stratified resampling
            for b in range(int(n_boot)):
                if check_cancelled is not None and (b & 63) == 0:
                    check_cancelled()
                sampled = [g[rng.integers(0, g.size, size=g.size)] for g in groups]
                boot_vals[b] = float(stat_fn(*sampled))

            acc_multi: float | None = None
            if method == "bca":
                num_acc = 0.0
                den_acc = 0.0
                for g_idx, grp in enumerate(groups):
                    ng = grp.size
                    j_g = np.empty(ng, dtype=np.float64)
                    for i in range(ng):
                        if check_cancelled is not None and (i & 63) == 0:
                            check_cancelled()
                        mod_groups = [
                            np.delete(grp, i) if k == g_idx else groups[k]
                            for k in range(len(groups))
                        ]
                        j_g[i] = float(stat_fn(*mod_groups))
                    fin_g = j_g[np.isfinite(j_g)]
                    if fin_g.size >= 2:
                        # Exact Efron & Tibshirani / scipy multi-sample influence scaling
                        infl = (ng - 1.0) * (float(np.mean(fin_g)) - fin_g)
                        num_acc += float(np.sum(infl**3)) / (float(ng) ** 3)
                        den_acc += float(np.sum(infl**2)) / (float(ng) ** 2)
                if den_acc > 1e-30:
                    acc_multi = num_acc / (6.0 * (den_acc**1.5))
                else:
                    acc_multi = 0.0
            res = bca_ci_from_samples(
                theta_hat,
                boot_vals,
                None,
                ci_level=ci_level,
                method=method,
                acceleration_override=acc_multi,
            )
    else:
        arr = np.asarray(data, dtype=np.float64)
        n = arr.shape[0]
        if n < 2:
            return BootstrapCiResult(
                estimate=math.nan,
                ci_lower=math.nan,
                ci_upper=math.nan,
                se=math.nan,
                bias=math.nan,
                median=math.nan,
                method=method,
                n_boot=0,
            )
        theta_hat = float(stat_fn(arr))
        for b in range(int(n_boot)):
            if check_cancelled is not None and (b & 63) == 0:
                check_cancelled()
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = float(stat_fn(arr[idx]))

        jack_vals = None
        if method == "bca":
            jack_vals = np.empty(n, dtype=np.float64)
            for i in range(n):
                if check_cancelled is not None and (i & 63) == 0:
                    check_cancelled()
                jack_vals[i] = float(stat_fn(np.delete(arr, i, axis=0)))
        res = bca_ci_from_samples(theta_hat, boot_vals, jack_vals, ci_level=ci_level, method=method)

    if return_samples:
        res.boot_samples = boot_vals
    return res
