"""Pure-NumPy/SciPy implementation of Meta Prophet 1.0 (`prophet.stan`).

Unified engine serving both `jasp-prophet` and `jasp-predictive-analytics` with zero
CmdStan, zero `prophet` PyPI, zero `pandas`, and zero `jasp-sdk` runtime dependencies.

Supports:
- Piecewise linear and saturating logistic growth (`cap` & optional `floor`) with exact
  O(T + S) reverse-mode logistic adjoints
- Automatic and manual changepoints
- Automatic (`auto_seasonalities`) and custom Fourier seasonalities (additive & multiplicative)
- Extra regressors (additive & multiplicative, optional standardization)
- Exact MAP estimation via smooth split-variable L-BFGS-B (`delta = delta_pos - delta_neg`)
- Multi-chain adaptive Betancourt NUTS MCMC with Stan dual-averaging, diagonal mass
  adaptation, and Vehtari et al. (2021) rank-normalized split-R-hat / bulk ESS / tail ESS
- Posterior predictive uncertainty simulation (`predict_prophet` & `predict_prophet_samples`)
- Simulated historical forecasts (`generate_cutoffs`, `cross_validation`, `performance_metrics`)
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
import datetime as dt
import math
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats

from .quantiles import r_quantile

UNIT_TO_SECONDS: dict[str, float] = {
    "secs": 1.0,
    "seconds": 1.0,
    "mins": 60.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 7.0 * 86400.0,
}

UNIT_TO_DAYS: dict[str, float] = {
    "secs": 1.0 / 86400.0,
    "mins": 1.0 / 1440.0,
    "hours": 1.0 / 24.0,
    "days": 1.0,
    "weeks": 7.0,
    "years": 365.0,
}

_UTC_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


def _epoch_to_datetime_utc(epoch: float) -> dt.datetime:
    return _UTC_EPOCH + dt.timedelta(seconds=float(epoch))


def _datetime_utc_to_epoch(d: dt.datetime) -> float:
    return (d - _UTC_EPOCH).total_seconds()


def _add_calendar_years(base: dt.datetime, delta_years: int) -> dt.datetime:
    target_year = base.year + delta_years
    max_day = calendar.monthrange(target_year, base.month)[1]
    return base.replace(year=target_year, day=min(base.day, max_day))


def make_period_steps(
    start_epoch: float,
    n_periods: int,
    unit: str,
    *,
    include_start: bool = False,
) -> np.ndarray:
    """Generate `n_periods` future UTC epoch timestamps starting from `start_epoch` matching R `seq.POSIXt`."""
    if n_periods < 0:
        raise ValueError("Number of periods must be non-negative.")
    if unit == "years":
        base = _epoch_to_datetime_utc(start_epoch)
        start_i = 0 if include_start else 1
        return np.array(
            [_datetime_utc_to_epoch(_add_calendar_years(base, k)) for k in range(start_i, n_periods + 1)],
            dtype=np.float64,
        )
    step = UNIT_TO_SECONDS.get(unit)
    if step is None:
        raise ValueError(f"Unsupported time unit '{unit}'.")
    start_i = 0 if include_start else 1
    return float(start_epoch) + np.arange(start_i, n_periods + 1, dtype=np.float64) * step


def make_range_sequence(start_epoch: float, end_epoch: float, unit: str) -> np.ndarray:
    """Generate UTC epoch timestamps from `start_epoch` to `end_epoch` (inclusive) matching R `seq(start, end, by=unit)`."""
    if end_epoch < start_epoch:
        raise ValueError("'End' must be on or after 'Start'.")
    if unit == "years":
        start_dt = _epoch_to_datetime_utc(start_epoch)
        end_dt = _epoch_to_datetime_utc(end_epoch)
        est_years = max(0, end_dt.year - start_dt.year + 1)
        if est_years > 50_000:
            raise ValueError("Prediction date range exceeds maximum of 50,000 steps.")
        cand = make_period_steps(start_epoch, est_years, "years", include_start=True)
        return cand[cand <= end_epoch + 1e-6]
    step = UNIT_TO_SECONDS.get(unit)
    if step is None:
        raise ValueError(f"Unsupported time unit '{unit}'.")
    n_steps = int(math.floor((end_epoch - start_epoch + 1e-6) / step)) + 1
    if n_steps > 200_000:
        raise ValueError(
            f"Prediction sequence too long ({n_steps} points); choose a coarser unit or shorter range."
        )
    return float(start_epoch) + np.arange(n_steps, dtype=np.float64) * step


# ── Model Specification Dataclasses ──────────────────────────────────────────


@dataclass(frozen=True)
class SeasonalityConfig:
    name: str
    period_days: float
    fourier_order: int
    prior_scale: float = 10.0
    mode: Literal["additive", "multiplicative"] = "additive"
    period_raw: float = 1.0
    unit: str = "days"


@dataclass(frozen=True)
class RegressorConfig:
    name: str
    prior_scale: float = 10.0
    standardize: bool = True
    mode: Literal["additive", "multiplicative"] = "additive"


# Ergonomic aliases for modules migrating from `jasp-predictive-analytics`
SeasonalitySpec = SeasonalityConfig
RegressorSpec = RegressorConfig


@dataclass
class ProphetModel:
    """Fitted Prophet model storing exact scales, design specification, and MAP/MCMC draws."""

    growth: Literal["linear", "logistic"]
    n_changepoints: int
    changepoint_range: float
    changepoint_prior_scale: float
    specified_changepoints: bool
    estimation: Literal["map", "mcmc"]
    mcmc_samples: int
    interval_width: float
    uncertainty_samples: int

    # Scales & training history
    start: float
    t_scale: float
    y_scale: float
    logistic_floor: bool
    history_ds: np.ndarray
    history_t: np.ndarray
    history_y: np.ndarray
    history_y_scaled: np.ndarray
    history_cap: np.ndarray | None
    history_floor: np.ndarray
    history_regressors: dict[str, np.ndarray]

    # Changepoints
    changepoints_ds: np.ndarray
    changepoints_t: np.ndarray
    has_dummy_changepoint: bool

    # Seasonalities & Extra Regressors
    seasonalities: list[SeasonalityConfig]
    regressors: list[RegressorConfig]
    regressor_stats: dict[str, tuple[float, float]]
    feature_names: list[str]
    component_cols: dict[str, np.ndarray]
    additive_components: set[str]
    multiplicative_components: set[str]
    s_a: np.ndarray
    s_m: np.ndarray
    sigmas: np.ndarray

    # Fitted parameters: (n_draws,) for k, m, sigma_obs; (n_draws, S) for delta; (n_draws, K) for beta
    params_k: np.ndarray
    params_m: np.ndarray
    params_sigma_obs: np.ndarray
    params_delta: np.ndarray
    params_beta: np.ndarray

    # Per-chain draws when MCMC: shape (n_chains, n_keep, ...)
    chains_k: np.ndarray | None = None
    chains_m: np.ndarray | None = None
    chains_sigma_obs: np.ndarray | None = None
    chains_delta: np.ndarray | None = None
    chains_beta: np.ndarray | None = None

    # Metadata
    converged: bool = True
    n_divergences: int = 0
    optimizer_message: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def k(self) -> float:
        return float(np.mean(self.params_k))

    @property
    def m(self) -> float:
        return float(np.mean(self.params_m))

    @property
    def sigma_obs(self) -> float:
        return float(np.mean(self.params_sigma_obs))

    @property
    def delta(self) -> np.ndarray:
        return np.mean(self.params_delta, axis=0)

    @property
    def beta(self) -> np.ndarray:
        return np.mean(self.params_beta, axis=0)


# ── Feature & Trend Building Blocks (Exact `prophet.stan` Match) ─────────────


def auto_seasonalities(
    ds_epochs: np.ndarray,
    *,
    mode: Literal["additive", "multiplicative"] = "additive",
    prior_scale: float = 10.0,
) -> list[SeasonalityConfig]:
    """Match `prophet:::set_auto_seasonalities` defaults for yearly, weekly, and daily Fourier blocks."""
    arr = np.asarray(ds_epochs, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return []
    span_days = float(np.max(arr) - np.min(arr)) / 86400.0
    diffs = np.diff(np.sort(arr))
    pos_diffs = diffs[diffs > 0.0]
    min_dt_days = float(np.min(pos_diffs)) / 86400.0 if pos_diffs.size > 0 else span_days

    specs: list[SeasonalityConfig] = []
    if span_days >= 730.0:
        specs.append(
            SeasonalityConfig(
                name="yearly",
                period_days=365.25,
                fourier_order=10,
                prior_scale=prior_scale,
                mode=mode,
                period_raw=365.25,
                unit="days",
            )
        )
    if span_days >= 14.0 and min_dt_days < 7.0:
        specs.append(
            SeasonalityConfig(
                name="weekly",
                period_days=7.0,
                fourier_order=3,
                prior_scale=prior_scale,
                mode=mode,
                period_raw=7.0,
                unit="days",
            )
        )
    if span_days >= 2.0 and min_dt_days < 1.0:
        specs.append(
            SeasonalityConfig(
                name="daily",
                period_days=1.0,
                fourier_order=4,
                prior_scale=prior_scale,
                mode=mode,
                period_raw=1.0,
                unit="days",
            )
        )
    return specs


def fourier_series(ds_epochs: np.ndarray, period_days: float, series_order: int) -> np.ndarray:
    """Exact port of `prophet:::fourier_series` (t in days since 1970-01-01 UTC)."""
    t_days = np.asarray(ds_epochs, dtype=np.float64) / 86400.0
    n = len(t_days)
    features = np.empty((n, 2 * series_order), dtype=np.float64)
    base = (2.0 * math.pi / period_days) * t_days
    for i in range(1, series_order + 1):
        angle = i * base
        features[:, 2 * i - 2] = np.sin(angle)
        features[:, 2 * i - 1] = np.cos(angle)
    return features


def build_feature_matrix(
    ds_epochs: np.ndarray,
    seasonalities: Sequence[SeasonalityConfig],
    regressors: Sequence[RegressorConfig],
    regressor_values: dict[str, np.ndarray],
    regressor_stats: dict[str, tuple[float, float]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    dict[str, np.ndarray],
    set[str],
    set[str],
]:
    """Build design matrix `X`, prior scales `sigmas`, mode masks `s_a`, `s_m`, and component map."""
    n = len(ds_epochs)
    cols: list[np.ndarray] = []
    prior_scales: list[float] = []
    feature_names: list[str] = []
    comp_indices: dict[str, list[int]] = {}
    add_comps: set[str] = {"additive_terms", "extra_regressors_additive"}
    mult_comps: set[str] = {"multiplicative_terms", "extra_regressors_multiplicative"}

    col_idx = 0
    for seas in seasonalities:
        mat = fourier_series(ds_epochs, seas.period_days, seas.fourier_order)
        k_s = mat.shape[1]
        cols.append(mat)
        prior_scales.extend([seas.prior_scale] * k_s)
        idxs = list(range(col_idx, col_idx + k_s))
        comp_indices[seas.name] = idxs
        for j in range(1, k_s + 1):
            feature_names.append(f"{seas.name}_delim_{j}")
        if seas.mode == "additive":
            add_comps.add(seas.name)
            comp_indices.setdefault("additive_terms", []).extend(idxs)
        else:
            mult_comps.add(seas.name)
            comp_indices.setdefault("multiplicative_terms", []).extend(idxs)
        col_idx += k_s

    for reg in regressors:
        raw_x = np.asarray(regressor_values[reg.name], dtype=np.float64)
        mu, std = regressor_stats[reg.name]
        scaled_x = (raw_x - mu) / std
        cols.append(scaled_x.reshape(n, 1))
        prior_scales.append(reg.prior_scale)
        feature_names.append(reg.name)
        comp_indices[reg.name] = [col_idx]
        if reg.mode == "additive":
            add_comps.add(reg.name)
            comp_indices.setdefault("additive_terms", []).append(col_idx)
            comp_indices.setdefault("extra_regressors_additive", []).append(col_idx)
        else:
            mult_comps.add(reg.name)
            comp_indices.setdefault("multiplicative_terms", []).append(col_idx)
            comp_indices.setdefault("extra_regressors_multiplicative", []).append(col_idx)
        col_idx += 1

    if col_idx == 0:
        X = np.zeros((n, 1), dtype=np.float64)
        sigmas = np.array([1.0], dtype=np.float64)
        feature_names = ["zeros"]
        k_total = 1
    else:
        X = np.hstack(cols)
        sigmas = np.asarray(prior_scales, dtype=np.float64)
        k_total = col_idx

    component_cols: dict[str, np.ndarray] = {}
    for cname, idxs in comp_indices.items():
        mask = np.zeros(k_total, dtype=np.float64)
        mask[idxs] = 1.0
        component_cols[cname] = mask
    if "additive_terms" not in component_cols:
        component_cols["additive_terms"] = np.zeros(k_total, dtype=np.float64)
    if "multiplicative_terms" not in component_cols:
        component_cols["multiplicative_terms"] = np.zeros(k_total, dtype=np.float64)

    s_a = component_cols["additive_terms"]
    s_m = component_cols["multiplicative_terms"]
    return X, sigmas, s_a, s_m, feature_names, component_cols, add_comps, mult_comps


def changepoint_matrix(t: np.ndarray, t_change: np.ndarray) -> np.ndarray:
    """Changepoint indicator matrix `A[i, j] = 1` iff `t[i] >= t_change[j]`."""
    return (t[:, None] >= t_change[None, :]).astype(np.float64)


def piecewise_linear(
    t: np.ndarray,
    deltas: np.ndarray,
    k: float,
    m: float,
    t_change: np.ndarray,
) -> np.ndarray:
    """Exact port of `prophet.stan` `linear_trend` / `prophet:::piecewise_linear`."""
    if t_change.size == 0 or deltas.size == 0:
        return k * t + m
    A = changepoint_matrix(t, t_change)
    gammas = -t_change * deltas
    return (k + A @ deltas) * t + (m + A @ gammas)


def piecewise_logistic(
    t: np.ndarray,
    cap: np.ndarray,
    deltas: np.ndarray,
    k: float,
    m: float,
    t_change: np.ndarray,
) -> np.ndarray:
    """Exact port of `prophet.stan` `logistic_trend` / `prophet:::piecewise_logistic`."""
    if t_change.size == 0 or deltas.size == 0:
        return cap * sp_special.expit(k * (t - m))
    S = len(t_change)
    k_s = np.empty(S + 1, dtype=np.float64)
    k_s[0] = k
    k_s[1:] = k + np.cumsum(deltas)
    k_safe = np.where(np.abs(k_s) < 1e-12, np.where(k_s >= 0.0, 1e-12, -1e-12), k_s)

    m_s = np.empty(S + 1, dtype=np.float64)
    m_s[0] = m
    for s in range(S):
        gamma_s = (t_change[s] - m_s[s]) * (1.0 - k_safe[s] / k_safe[s + 1])
        m_s[s + 1] = m_s[s] + gamma_s

    seg = np.searchsorted(t_change, t, side="right")
    z = k_s[seg] * (t - m_s[seg])
    return cap * sp_special.expit(z)


def _logistic_trend_and_adjoint(
    t: np.ndarray,
    cap: np.ndarray,
    deltas: np.ndarray,
    k: float,
    m: float,
    t_change: np.ndarray,
    seg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    S = len(t_change)
    k_s = np.empty(S + 1, dtype=np.float64)
    k_s[0] = k
    k_s[1:] = k + np.cumsum(deltas)
    k_safe = np.where(np.abs(k_s) < 1e-12, np.where(k_s >= 0.0, 1e-12, -1e-12), k_s)

    m_s = np.empty(S + 1, dtype=np.float64)
    m_s[0] = m
    for s in range(S):
        m_s[s + 1] = m_s[s] + (t_change[s] - m_s[s]) * (1.0 - k_safe[s] / k_safe[s + 1])

    z = k_safe[seg] * (t - m_s[seg])
    p = sp_special.expit(z)
    g = cap * p
    return g, p, k_safe, m_s, seg


def _logistic_backprop(
    dg: np.ndarray,
    t: np.ndarray,
    cap: np.ndarray,
    p: np.ndarray,
    k_safe: np.ndarray,
    m_s: np.ndarray,
    t_change: np.ndarray,
    seg: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    S = len(t_change)
    w = dg * cap * p * (1.0 - p)
    k_bar = np.bincount(seg, weights=w * (t - m_s[seg]), minlength=S + 1)
    m_bar = -np.bincount(seg, weights=w * k_safe[seg], minlength=S + 1)

    for s in range(S, 0, -1):
        mb = m_bar[s]
        if mb == 0.0:
            continue
        k_prev = k_safe[s - 1]
        k_cur = k_safe[s]
        diff = t_change[s - 1] - m_s[s - 1]
        ratio = k_prev / k_cur
        m_bar[s - 1] += mb * ratio
        k_bar[s - 1] -= mb * (diff / k_cur)
        k_bar[s] += mb * (diff * ratio / k_cur)

    grad_m = float(m_bar[0])
    rev_cumsum = np.cumsum(k_bar[::-1])[::-1]
    grad_k = float(rev_cumsum[0])
    grad_delta = rev_cumsum[1:]
    return grad_k, grad_m, grad_delta


def linear_growth_init(t: np.ndarray, y_scaled: np.ndarray) -> tuple[float, float]:
    """Exact port of `prophet:::linear_growth_init`."""
    i0 = int(np.argmin(t))
    i1 = int(np.argmax(t))
    dt_span = float(t[i1] - t[i0])
    if dt_span == 0.0:
        return 0.0, float(y_scaled[i0])
    k = float(y_scaled[i1] - y_scaled[i0]) / dt_span
    m = float(y_scaled[i0]) - k * float(t[i0])
    return k, m


def logistic_growth_init(
    t: np.ndarray, y_scaled: np.ndarray, cap_scaled: np.ndarray
) -> tuple[float, float]:
    """Exact port of `prophet:::logistic_growth_init`."""
    i0 = int(np.argmin(t))
    i1 = int(np.argmax(t))
    dt_span = float(t[i1] - t[i0])
    if dt_span == 0.0:
        return 0.0, 0.0
    c0 = float(cap_scaled[i0])
    c1 = float(cap_scaled[i1])
    y0 = max(0.01 * c0, min(0.99 * c0, float(y_scaled[i0])))
    y1 = max(0.01 * c1, min(0.99 * c1, float(y_scaled[i1])))
    r0 = c0 / y0
    r1 = c1 / y1
    if abs(r0 - r1) <= 0.01:
        r0 = 1.05 * r0
    l0 = math.log(r0 - 1.0)
    l1 = math.log(r1 - 1.0)
    m = l0 * dt_span / (l0 - l1)
    k = (l0 - l1) / dt_span
    return k, m


# ── Exact `prophet.stan` MAP Estimation (Split-Variable L-BFGS-B) ────────────


def _fit_map(
    *,
    growth: Literal["linear", "logistic"],
    t: np.ndarray,
    y_scaled: np.ndarray,
    cap_scaled: np.ndarray | None,
    t_change: np.ndarray,
    X: np.ndarray,
    sigmas: np.ndarray,
    tau: float,
    s_a: np.ndarray,
    s_m: np.ndarray,
    fit_deltas: bool,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, float, bool, str]:
    T = len(t)
    S = len(t_change)
    K = X.shape[1]

    if growth == "linear":
        k0, m0 = linear_growth_init(t, y_scaled)
        A = changepoint_matrix(t, t_change)
        B = A * (t[:, None] - t_change[None, :])
        seg = np.empty(0, dtype=np.int64)
        cap_arr = np.zeros(T, dtype=np.float64)
    else:
        assert cap_scaled is not None
        cap_arr = cap_scaled
        k0, m0 = logistic_growth_init(t, y_scaled, cap_arr)
        B = np.empty((0, 0), dtype=np.float64)
        seg = np.searchsorted(t_change, t, side="right")

    Xa = X * s_a[None, :]
    Xm = X * s_m[None, :]
    inv_sigmas2 = 1.0 / (sigmas * sigmas)
    has_add = bool(np.any(s_a != 0.0))
    has_mult = bool(np.any(s_m != 0.0))

    use_delta = fit_deltas and (tau > 0.0) and (S > 0)
    n_delta_vars = 2 * S if use_delta else 0

    idx_beta_start = 3
    idx_beta_end = 3 + K
    idx_dp_start = idx_beta_end
    idx_dp_end = idx_dp_start + (S if use_delta else 0)
    idx_dn_start = idx_dp_end
    idx_dn_end = idx_dn_start + (S if use_delta else 0)
    n_vars = idx_dn_end

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        k = float(theta[0])
        m = float(theta[1])
        sigma = float(theta[2])
        beta = theta[idx_beta_start:idx_beta_end]
        if use_delta:
            dp = theta[idx_dp_start:idx_dp_end]
            dn = theta[idx_dn_start:idx_dn_end]
            delta = dp - dn
        else:
            dp = np.zeros(S, dtype=np.float64)
            dn = np.zeros(S, dtype=np.float64)
            delta = np.zeros(S, dtype=np.float64)

        if growth == "linear":
            g = k * t + m + (B @ delta if use_delta else 0.0)
        else:
            g, p, k_safe, m_s, _ = _logistic_trend_and_adjoint(t, cap_arr, delta, k, m, t_change, seg)

        mult_factor = (1.0 + Xm @ beta) if has_mult else 1.0
        add_term = (Xa @ beta) if has_add else 0.0
        mu = g * mult_factor + add_term
        resid = mu - y_scaled
        inv_sig2 = 1.0 / (sigma * sigma)
        rss = float(np.dot(resid, resid))

        nll = (
            T * math.log(sigma)
            + 0.5 * rss * inv_sig2
            + 0.5 * (k * k + m * m) / 25.0
            + 0.5 * (sigma * sigma) / 0.25
            + 0.5 * float(np.dot(beta * beta, inv_sigmas2))
        )
        if use_delta:
            nll += float(np.sum(dp) + np.sum(dn)) / tau

        dmu = resid * inv_sig2
        dg = dmu * mult_factor

        grad = np.empty(n_vars, dtype=np.float64)
        if growth == "linear":
            grad[0] = float(np.dot(dg, t)) + k / 25.0
            grad[1] = float(np.sum(dg)) + m / 25.0
            grad_delta = (B.T @ dg) if use_delta else np.zeros(S, dtype=np.float64)
        else:
            gk, gm, grad_delta = _logistic_backprop(dg, t, cap_arr, p, k_safe, m_s, t_change, seg)
            grad[0] = gk + k / 25.0
            grad[1] = gm + m / 25.0

        grad[2] = T / sigma - rss / (sigma * sigma * sigma) + sigma / 0.25

        g_beta = beta * inv_sigmas2
        if has_add:
            g_beta = g_beta + Xa.T @ dmu
        if has_mult:
            g_beta = g_beta + Xm.T @ (dmu * g)
        grad[idx_beta_start:idx_beta_end] = g_beta

        if use_delta:
            inv_tau = 1.0 / tau
            grad[idx_dp_start:idx_dp_end] = grad_delta + inv_tau
            grad[idx_dn_start:idx_dn_end] = -grad_delta + inv_tau

        return nll, grad

    bounds: list[tuple[float | None, float | None]] = [
        (None, None),
        (None, None),
        (1e-7, None),
    ]
    bounds.extend([(None, None)] * K)
    bounds.extend([(0.0, None)] * n_delta_vars)

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[0] = k0
    x0[1] = m0
    x0[2] = 1.0

    iter_counter = [0]

    def _cb(_xk: np.ndarray) -> None:
        iter_counter[0] += 1
        if check_cancelled is not None and (iter_counter[0] & 31) == 0:
            check_cancelled()

    res = sp_opt.minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=_cb,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 10_000, "maxfun": 25_000, "maxcor": 25},
    )

    best = res
    if (not best.success) or (float(np.max(np.abs(best.jac))) > 1e-6):
        res2 = sp_opt.minimize(
            obj_and_grad,
            best.x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_cb,
            options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 10_000, "maxfun": 25_000, "maxcor": 40},
        )
        if np.isfinite(res2.fun) and res2.fun <= best.fun:
            best = res2

    th = best.x
    k_hat = float(th[0])
    m_hat = float(th[1])
    sig_hat = float(th[2])
    beta_hat = th[idx_beta_start:idx_beta_end].copy()
    if use_delta:
        delta_hat = (th[idx_dp_start:idx_dp_end] - th[idx_dn_start:idx_dn_end]).copy()
    else:
        delta_hat = np.zeros(S, dtype=np.float64)

    return k_hat, m_hat, delta_hat, beta_hat, sig_hat, bool(best.success), str(best.message)


# ── Exact `prophet.stan` Multi-Chain Adaptive NUTS MCMC Sampler ──────────────


def _logp_and_grad_mcmc(
    q: np.ndarray,
    *,
    growth: Literal["linear", "logistic"],
    t: np.ndarray,
    y_scaled: np.ndarray,
    cap_arr: np.ndarray,
    t_change: np.ndarray,
    B: np.ndarray,
    seg: np.ndarray,
    Xa: np.ndarray,
    Xm: np.ndarray,
    inv_sigmas2: np.ndarray,
    tau: float,
    has_add: bool,
    has_mult: bool,
    S: int,
    K: int,
    fit_deltas: bool,
) -> tuple[float, np.ndarray]:
    T = len(t)
    k = float(q[0])
    m = float(q[1])
    eta = float(q[2])
    if eta < -20.0 or eta > 20.0:
        return -math.inf, np.zeros_like(q)
    sigma = math.exp(eta)
    beta = q[3 : 3 + K]
    delta = q[3 + K : 3 + K + S] if fit_deltas else np.zeros(S, dtype=np.float64)

    if growth == "linear":
        g = k * t + m + (B @ delta if fit_deltas else 0.0)
    else:
        g, p, k_safe, m_s, _ = _logistic_trend_and_adjoint(t, cap_arr, delta, k, m, t_change, seg)

    mult_factor = (1.0 + Xm @ beta) if has_mult else 1.0
    add_term = (Xa @ beta) if has_add else 0.0
    mu = g * mult_factor + add_term
    resid = mu - y_scaled
    inv_sig2 = 1.0 / (sigma * sigma)
    rss = float(np.dot(resid, resid))

    logp = (
        -(T - 1) * eta
        - 0.5 * rss * inv_sig2
        - 0.5 * (k * k + m * m) / 25.0
        - 0.5 * (sigma * sigma) / 0.25
        - 0.5 * float(np.dot(beta * beta, inv_sigmas2))
    )
    if fit_deltas and tau > 0.0:
        logp -= float(np.sum(np.abs(delta))) / tau

    if not math.isfinite(logp):
        return -math.inf, np.zeros_like(q)

    dmu = -resid * inv_sig2
    dg = dmu * mult_factor
    grad = np.empty_like(q)

    if growth == "linear":
        grad[0] = float(np.dot(dg, t)) - k / 25.0
        grad[1] = float(np.sum(dg)) - m / 25.0
        grad_delta = (B.T @ dg) if fit_deltas else np.empty(0, dtype=np.float64)
    else:
        gk, gm, grad_delta_full = _logistic_backprop(dg, t, cap_arr, p, k_safe, m_s, t_change, seg)
        grad[0] = gk - k / 25.0
        grad[1] = gm - m / 25.0
        grad_delta = grad_delta_full if fit_deltas else np.empty(0, dtype=np.float64)

    grad[2] = -(T - 1) + rss * inv_sig2 - (sigma * sigma) / 0.25

    g_beta = -beta * inv_sigmas2
    if has_add:
        g_beta = g_beta + Xa.T @ dmu
    if has_mult:
        g_beta = g_beta + Xm.T @ (dmu * g)
    grad[3 : 3 + K] = g_beta

    if fit_deltas and tau > 0.0:
        grad[3 + K :] = grad_delta - np.where(delta >= 0.0, 1.0, -1.0) / tau

    return logp, grad


def _estimate_initial_inv_mass(
    q_map: np.ndarray,
    *,
    growth: Literal["linear", "logistic"],
    t: np.ndarray,
    cap_arr: np.ndarray,
    t_change: np.ndarray,
    B: np.ndarray,
    seg: np.ndarray,
    Xa: np.ndarray,
    Xm: np.ndarray,
    inv_sigmas2: np.ndarray,
    tau: float,
    S: int,
    K: int,
    fit_deltas: bool,
) -> np.ndarray:
    T = len(t)
    sigma = max(1e-4, math.exp(float(q_map[2])))
    inv_sig2 = 1.0 / (sigma * sigma)
    D = len(q_map)
    h_diag = np.ones(D, dtype=np.float64)

    if growth == "linear":
        h_diag[0] = inv_sig2 * float(np.dot(t, t)) + 1.0 / 25.0
        h_diag[1] = inv_sig2 * float(T) + 1.0 / 25.0
        g_val = float(q_map[0]) * t + float(q_map[1]) + (B @ q_map[3 + K :] if fit_deltas else 0.0)
        if fit_deltas and S > 0:
            prior_h = 1.0 / max(1e-6, 2.0 * tau * tau)
            h_diag[3 + K :] = inv_sig2 * np.sum(B * B, axis=0) + prior_h
    else:
        delta = q_map[3 + K :] if fit_deltas else np.zeros(S, dtype=np.float64)
        g_val, p, _, _, _ = _logistic_trend_and_adjoint(
            t, cap_arr, delta, float(q_map[0]), float(q_map[1]), t_change, seg
        )
        scale_w = cap_arr * p * (1.0 - p)
        h_diag[0] = inv_sig2 * float(np.sum((scale_w * (t - float(q_map[1]))) ** 2)) + 1.0 / 25.0
        h_diag[1] = inv_sig2 * float(np.sum((scale_w * float(q_map[0])) ** 2)) + 1.0 / 25.0
        if fit_deltas and S > 0:
            prior_h = 1.0 / max(1e-6, 2.0 * tau * tau)
            h_diag[3 + K :] = np.full(S, prior_h + 1.0, dtype=np.float64)

    h_diag[2] = 2.0 * T + (sigma * sigma) / 0.25
    if K > 0:
        eff_X = Xa + Xm * g_val[:, None]
        h_diag[3 : 3 + K] = inv_sig2 * np.sum(eff_X * eff_X, axis=0) + inv_sigmas2

    inv_mass = 1.0 / np.maximum(h_diag, 1e-4)
    return np.clip(inv_mass, 1e-8, 25.0)


def _nuts_single_chain(
    q_init: np.ndarray,
    inv_mass_init: np.ndarray,
    logp_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    n_warmup: int,
    n_keep: int,
    rng: np.random.Generator,
    max_treedepth: int = 8,
    target_accept: float = 0.80,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, int]:
    D = len(q_init)
    inv_mass = inv_mass_init.copy()
    sqrt_mass = 1.0 / np.sqrt(inv_mass)

    q = q_init.copy()
    logp, grad = logp_grad_fn(q)
    if not math.isfinite(logp):
        q = np.zeros_like(q_init)
        logp, grad = logp_grad_fn(q)

    def leapfrog(q_cur: np.ndarray, p_cur: np.ndarray, g_cur: np.ndarray, eps: float):
        p_half = p_cur + 0.5 * eps * g_cur
        q_new = q_cur + eps * (inv_mass * p_half)
        lp_new, g_new = logp_grad_fn(q_new)
        if not math.isfinite(lp_new):
            return q_new, p_half, -math.inf, np.zeros_like(g_cur)
        p_new = p_half + 0.5 * eps * g_new
        return q_new, p_new, lp_new, g_new

    def hamiltonian(lp: float, p_vec: np.ndarray) -> float:
        return lp - 0.5 * float(np.dot(p_vec, inv_mass * p_vec))

    eps = 0.1
    p0 = rng.standard_normal(D) * sqrt_mass
    h0 = hamiltonian(logp, p0)
    _, p1, lp1, _ = leapfrog(q, p0, grad, eps)
    h1 = hamiltonian(lp1, p1) if math.isfinite(lp1) else -math.inf
    a_dir = 1.0 if (h1 - h0) > math.log(0.5) else -1.0
    for _ in range(30):
        if a_dir > 0 and (h1 - h0) <= math.log(0.5):
            break
        if a_dir < 0 and (h1 - h0) >= math.log(0.5):
            break
        eps = eps * (2.0 if a_dir > 0 else 0.5)
        if eps < 1e-6 or eps > 10.0:
            eps = max(1e-6, min(10.0, eps))
            break
        _, p1, lp1, _ = leapfrog(q, p0, grad, eps)
        h1 = hamiltonian(lp1, p1) if math.isfinite(lp1) else -math.inf

    mu_da = math.log(10.0 * eps)
    log_eps_bar = math.log(eps)
    h_bar = 0.0
    gamma_da = 0.05
    t0_da = 10.0
    kappa_da = 0.75
    da_step = 0

    init_fast = min(max(10, n_warmup // 5), n_warmup)
    term_fast = min(max(15, n_warmup // 4), max(0, n_warmup - init_fast))
    adapt_end = n_warmup - term_fast

    welford_n = 0
    welford_mean = np.zeros(D, dtype=np.float64)
    welford_m2 = np.zeros(D, dtype=np.float64)
    next_mass_update = init_fast + max(25, (adapt_end - init_fast) // 2)

    samples = np.empty((n_keep, D), dtype=np.float64)
    n_div = 0
    total_iters = n_warmup + n_keep
    delta_max = 1000.0

    def check_uturn(
        q_minus: np.ndarray, q_plus: np.ndarray, p_minus: np.ndarray, p_plus: np.ndarray
    ) -> bool:
        dq = q_plus - q_minus
        v_minus = inv_mass * p_minus
        v_plus = inv_mass * p_plus
        return (float(np.dot(dq, v_minus)) < 0.0) or (float(np.dot(dq, v_plus)) < 0.0)

    def build_tree(
        q_cur: np.ndarray,
        p_cur: np.ndarray,
        g_cur: np.ndarray,
        direction: int,
        depth: int,
        step_size: float,
        h_init: float,
    ):
        if depth == 0:
            q_n, p_n, lp_n, g_n = leapfrog(q_cur, p_cur, g_cur, direction * step_size)
            if not math.isfinite(lp_n):
                return (
                    q_n, p_n, lp_n, g_n,
                    q_n, p_n, lp_n, g_n,
                    q_n, lp_n, g_n,
                    -math.inf, False, True, 0.0, 1,
                )
            h_n = hamiltonian(lp_n, p_n)
            dh = h_n - h_init
            divergent = (not math.isfinite(dh)) or (dh < -delta_max)
            alpha = 1.0 if dh >= 0.0 else (math.exp(dh) if dh > -50.0 else 0.0)
            log_w = dh if not divergent else -math.inf
            return (
                q_n, p_n, lp_n, g_n,
                q_n, p_n, lp_n, g_n,
                q_n, lp_n, g_n,
                log_w, not divergent, divergent, alpha, 1,
            )

        (
            qm, pm, lpm, gm,
            qp, pp, lpp, gp,
            q_prop, lp_prop, g_prop,
            log_w1, valid1, div1, alpha1, n_alpha1,
        ) = build_tree(q_cur, p_cur, g_cur, direction, depth - 1, step_size, h_init)

        if not valid1:
            return (
                qm, pm, lpm, gm,
                qp, pp, lpp, gp,
                q_prop, lp_prop, g_prop,
                log_w1, False, div1, alpha1, n_alpha1,
            )

        if direction == -1:
            (
                qm, pm, lpm, gm,
                _, _, _, _,
                q_prop2, lp_prop2, g_prop2,
                log_w2, valid2, div2, alpha2, n_alpha2,
            ) = build_tree(qm, pm, gm, direction, depth - 1, step_size, h_init)
        else:
            (
                _, _, _, _,
                qp, pp, lpp, gp,
                q_prop2, lp_prop2, g_prop2,
                log_w2, valid2, div2, alpha2, n_alpha2,
            ) = build_tree(qp, pp, gp, direction, depth - 1, step_size, h_init)

        log_w_tot = float(np.logaddexp(log_w1, log_w2))
        if math.isfinite(log_w2) and math.isfinite(log_w_tot):
            if rng.random() < math.exp(min(0.0, log_w2 - log_w_tot)):
                q_prop, lp_prop, g_prop = q_prop2, lp_prop2, g_prop2

        uturn = check_uturn(qm, qp, pm, pp)
        valid = valid2 and (not uturn)
        return (
            qm, pm, lpm, gm,
            qp, pp, lpp, gp,
            q_prop, lp_prop, g_prop,
            log_w_tot, valid, div1 or div2, alpha1 + alpha2, n_alpha1 + n_alpha2,
        )

    for it in range(total_iters):
        if check_cancelled is not None and (it & 15) == 0:
            check_cancelled()

        p_init = rng.standard_normal(D) * sqrt_mass
        h_init = hamiltonian(logp, p_init)

        qm, pm, lpm, gm = q.copy(), p_init.copy(), logp, grad.copy()
        qp, pp, lpp, gp = q.copy(), p_init.copy(), logp, grad.copy()
        q_cur_prop, lp_cur_prop, g_cur_prop = q, logp, grad
        log_w_sum = 0.0
        divergent_iter = False
        alpha_sum = 0.0
        n_alpha_sum = 0

        for depth in range(max_treedepth):
            direction = -1 if rng.random() < 0.5 else 1
            if direction == -1:
                (
                    qm, pm, lpm, gm,
                    _, _, _, _,
                    q_sub, lp_sub, g_sub,
                    log_w_sub, valid_sub, div_sub, a_sub, na_sub,
                ) = build_tree(qm, pm, gm, direction, depth, eps, h_init)
            else:
                (
                    _, _, _, _,
                    qp, pp, lpp, gp,
                    q_sub, lp_sub, g_sub,
                    log_w_sub, valid_sub, div_sub, a_sub, na_sub,
                ) = build_tree(qp, pp, gp, direction, depth, eps, h_init)

            alpha_sum += a_sub
            n_alpha_sum += na_sub
            if div_sub:
                divergent_iter = True

            if valid_sub and math.isfinite(log_w_sub):
                prob = min(1.0, math.exp(min(0.0, log_w_sub - log_w_sum)))
                if rng.random() < prob:
                    q_cur_prop, lp_cur_prop, g_cur_prop = q_sub, lp_sub, g_sub

            log_w_sum = float(np.logaddexp(log_w_sum, log_w_sub))
            if (not valid_sub) or check_uturn(qm, qp, pm, pp):
                break

        q, logp, grad = q_cur_prop, lp_cur_prop, g_cur_prop

        if it < n_warmup:
            da_step += 1
            mean_alpha = alpha_sum / max(1, n_alpha_sum)
            w_da = 1.0 / (da_step + t0_da)
            h_bar = (1.0 - w_da) * h_bar + w_da * (target_accept - mean_alpha)
            log_eps = mu_da - (math.sqrt(da_step) / gamma_da) * h_bar
            log_eps = max(math.log(1e-6), min(math.log(5.0), log_eps))
            eps = math.exp(log_eps)
            eta_da = da_step ** (-kappa_da)
            log_eps_bar = eta_da * log_eps + (1.0 - eta_da) * log_eps_bar

            if init_fast <= it < adapt_end:
                welford_n += 1
                delta_w = q - welford_mean
                welford_mean += delta_w / welford_n
                welford_m2 += delta_w * (q - welford_mean)

                if (it + 1 == next_mass_update or it + 1 == adapt_end) and welford_n >= 10:
                    sample_var = welford_m2 / (welford_n - 1)
                    shrink = welford_n / (welford_n + 5.0)
                    inv_mass = np.clip(shrink * sample_var + (1.0 - shrink) * 1e-3, 1e-8, 25.0)
                    sqrt_mass = 1.0 / np.sqrt(inv_mass)
                    welford_n = 0
                    welford_mean.fill(0.0)
                    welford_m2.fill(0.0)
                    next_mass_update = adapt_end
                    mu_da = math.log(10.0 * eps)
                    h_bar = 0.0
                    da_step = 0

            if it + 1 == n_warmup:
                eps = math.exp(log_eps_bar)
        else:
            samples[it - n_warmup] = q
            if divergent_iter:
                n_div += 1

    return samples, n_div


def _fit_mcmc(
    *,
    growth: Literal["linear", "logistic"],
    t: np.ndarray,
    y_scaled: np.ndarray,
    cap_scaled: np.ndarray | None,
    t_change: np.ndarray,
    X: np.ndarray,
    sigmas: np.ndarray,
    tau: float,
    s_a: np.ndarray,
    s_m: np.ndarray,
    fit_deltas: bool,
    mcmc_samples: int,
    seed: int = 1,
    n_chains: int = 4,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    T = len(t)
    S = len(t_change)
    K = X.shape[1]

    k_map, m_map, delta_map, beta_map, sig_map, _, _ = _fit_map(
        growth=growth,
        t=t,
        y_scaled=y_scaled,
        cap_scaled=cap_scaled,
        t_change=t_change,
        X=X,
        sigmas=sigmas,
        tau=tau,
        s_a=s_a,
        s_m=s_m,
        fit_deltas=fit_deltas,
        check_cancelled=check_cancelled,
    )

    if growth == "linear":
        A = changepoint_matrix(t, t_change)
        B = A * (t[:, None] - t_change[None, :])
        seg = np.empty(0, dtype=np.int64)
        cap_arr = np.zeros(T, dtype=np.float64)
    else:
        assert cap_scaled is not None
        cap_arr = cap_scaled
        B = np.empty((0, 0), dtype=np.float64)
        seg = np.searchsorted(t_change, t, side="right")

    Xa = X * s_a[None, :]
    Xm = X * s_m[None, :]
    inv_sigmas2 = 1.0 / (sigmas * sigmas)
    has_add = bool(np.any(s_a != 0.0))
    has_mult = bool(np.any(s_m != 0.0))
    active_deltas = fit_deltas and (tau > 0.0) and (S > 0)

    q_map_parts = [
        np.array([k_map, m_map, math.log(max(1e-5, sig_map))], dtype=np.float64),
        beta_map,
    ]
    if active_deltas:
        q_map_parts.append(delta_map)
    q_map = np.concatenate(q_map_parts)

    inv_mass_init = _estimate_initial_inv_mass(
        q_map,
        growth=growth,
        t=t,
        cap_arr=cap_arr,
        t_change=t_change,
        B=B,
        seg=seg,
        Xa=Xa,
        Xm=Xm,
        inv_sigmas2=inv_sigmas2,
        tau=tau,
        S=S,
        K=K,
        fit_deltas=active_deltas,
    )

    def lp_fn(q_vec: np.ndarray) -> tuple[float, np.ndarray]:
        return _logp_and_grad_mcmc(
            q_vec,
            growth=growth,
            t=t,
            y_scaled=y_scaled,
            cap_arr=cap_arr,
            t_change=t_change,
            B=B,
            seg=seg,
            Xa=Xa,
            Xm=Xm,
            inv_sigmas2=inv_sigmas2,
            tau=tau,
            has_add=has_add,
            has_mult=has_mult,
            S=S,
            K=K,
            fit_deltas=active_deltas,
        )

    n_iter = max(2, int(mcmc_samples))
    n_warmup = max(1, n_iter // 2)
    n_keep = max(1, n_iter - n_warmup)
    internal_warmup = max(n_warmup, 40) if n_iter < 80 else n_warmup

    D = len(q_map)
    all_chains = np.empty((n_chains, n_keep, D), dtype=np.float64)
    total_div = 0
    jitter_scale = np.minimum(0.25 * np.sqrt(inv_mass_init), 0.1)

    for c in range(n_chains):
        rng_c = np.random.default_rng(int(seed) * 10_007 + c * 997 + 17)
        q_start = q_map + rng_c.standard_normal(D) * jitter_scale
        if not math.isfinite(lp_fn(q_start)[0]):
            q_start = q_map.copy()
        draws_c, div_c = _nuts_single_chain(
            q_start,
            inv_mass_init,
            lp_fn,
            n_warmup=internal_warmup,
            n_keep=n_keep,
            rng=rng_c,
            check_cancelled=check_cancelled,
        )
        all_chains[c] = draws_c
        total_div += div_c

    chains_k = all_chains[:, :, 0]
    chains_m = all_chains[:, :, 1]
    chains_sigma = np.exp(all_chains[:, :, 2])
    chains_beta = all_chains[:, :, 3 : 3 + K]
    if active_deltas:
        chains_delta = all_chains[:, :, 3 + K : 3 + K + S]
    else:
        chains_delta = np.zeros((n_chains, n_keep, S), dtype=np.float64)

    return {
        "chains_k": chains_k,
        "chains_m": chains_m,
        "chains_sigma_obs": chains_sigma,
        "chains_beta": chains_beta,
        "chains_delta": chains_delta,
        "params_k": chains_k.reshape(-1),
        "params_m": chains_m.reshape(-1),
        "params_sigma_obs": chains_sigma.reshape(-1),
        "params_beta": chains_beta.reshape(-1, K),
        "params_delta": chains_delta.reshape(-1, S),
        "n_divergences": total_div,
    }


# ── Exact Vehtari et al. (2021) Split-Rank R-hat, Bulk ESS & Tail ESS ───────


def _split_chains(chains: np.ndarray) -> np.ndarray:
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    _, n = arr.shape
    half = n // 2
    if half < 2:
        return arr
    return np.vstack([arr[:, :half], arr[:, n - half :]])


def _rank_normalize(chains: np.ndarray) -> np.ndarray:
    flat = chains.ravel()
    s = flat.size
    ranks = sp_stats.rankdata(flat, method="average")
    u = (ranks - 0.375) / (s + 0.25)
    return sp_stats.norm.ppf(u).reshape(chains.shape)


def _split_rhat_raw(split: np.ndarray) -> float:
    m, n = split.shape
    if m < 2 or n < 2:
        return 1.0
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))
    if w == 0.0 and b == 0.0:
        return 1.0
    if w == 0.0:
        return math.nan
    var_hat = ((n - 1.0) / n) * w + (1.0 / n) * b
    return math.sqrt(max(1.0, var_hat / w))


def _ess_raw(split: np.ndarray) -> float:
    m, n = split.shape
    total = float(m * n)
    if m < 1 or n < 4:
        return total
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1)) if m > 1 else 0.0
    var_hat = ((n - 1.0) / n) * w + (1.0 / n) * b
    if var_hat <= 0.0 or not math.isfinite(var_hat):
        return total

    n_fft = 1 << (2 * n - 1).bit_length()
    centered = split - chain_means[:, None]
    f = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :n] / n
    mean_acov = np.mean(acov, axis=0)

    rho = 1.0 - (w - mean_acov) / var_hat
    rho[0] = 1.0

    p_sum = 0.0
    k_max = n // 2
    prev_pair = math.inf
    for k in range(k_max):
        pair = float(rho[2 * k] + (rho[2 * k + 1] if 2 * k + 1 < n else 0.0))
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        p_sum += pair

    tau_hat = max(1.0 / total, -1.0 + 2.0 * p_sum)
    ess = total / tau_hat
    return float(max(1.0, min(total, ess)))


def summarize_mcmc_parameter(chains: np.ndarray, ci_level: float = 0.95) -> dict[str, float]:
    """Summarize MCMC draws of shape `(n_chains, n_keep)` matching `rstan::monitor`."""
    arr = np.asarray(chains, dtype=np.float64)
    flat = arr.ravel()
    mean_val = float(np.mean(flat))
    sd_val = float(np.std(flat, ddof=1)) if flat.size > 1 else 0.0
    alpha = 0.5 * (1.0 - ci_level)
    q_lo, q_hi = r_quantile(flat, [alpha, 1.0 - alpha], qtype=7)

    split = _split_chains(arr)
    if float(np.ptp(flat)) == 0.0:
        rhat = 1.0
        bulk_ess = float(flat.size)
        tail_ess = float(flat.size)
    else:
        z_bulk = _rank_normalize(split)
        folded = np.abs(split - float(np.median(flat)))
        z_fold = _rank_normalize(folded)
        rhat = float(max(_split_rhat_raw(z_bulk), _split_rhat_raw(z_fold)))
        bulk_ess = _ess_raw(z_bulk)

        q05, q95 = r_quantile(flat, [0.05, 0.95], qtype=7)
        ind05 = (split <= q05).astype(np.float64)
        ind95 = (split <= q95).astype(np.float64)
        ess05 = _ess_raw(ind05) if float(np.ptp(ind05)) > 0.0 else float(flat.size)
        ess95 = _ess_raw(ind95) if float(np.ptp(ind95)) > 0.0 else float(flat.size)
        tail_ess = float(min(ess05, ess95))

    return {
        "mean": mean_val,
        "sd": sd_val,
        "lower": float(q_lo),
        "upper": float(q_hi),
        "rhat": rhat,
        "bulk_ess": float(round(bulk_ess)),
        "tail_ess": float(round(tail_ess)),
    }


# ── Top-Level Fit, Predict, Samples, Cross-Validation & Performance Metrics ──


def fit_prophet(
    *,
    ds_epochs: np.ndarray,
    y: np.ndarray,
    growth: Literal["linear", "logistic"] = "linear",
    cap: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    manual_changepoints_ds: np.ndarray | None = None,
    n_changepoints: int = 25,
    changepoint_range: float = 0.8,
    changepoint_prior_scale: float = 0.05,
    seasonalities: Sequence[SeasonalityConfig] = (),
    auto_seasonalities_enabled: bool = False,
    seasonality_mode: Literal["additive", "multiplicative"] = "additive",
    regressors: Sequence[RegressorConfig] = (),
    regressor_values: dict[str, np.ndarray] | None = None,
    estimation: Literal["map", "mcmc"] = "map",
    mcmc_samples: int = 1000,
    interval_width: float = 0.80,
    uncertainty_samples: int = 1000,
    seed: int = 1,
    n_chains: int = 4,
    check_cancelled: Callable[[], None] | None = None,
) -> ProphetModel:
    """Fit a Prophet model matching `prophet::fit.prophet`."""
    ds_all = np.asarray(ds_epochs, dtype=np.float64)
    y_all = np.asarray(y, dtype=np.float64)
    reg_vals_in = regressor_values or {}

    if np.any(np.isinf(y_all)):
        raise ValueError("Found infinity in dependent variable.")
    valid = np.isfinite(y_all) & np.isfinite(ds_all)
    if int(np.sum(valid)) < 2:
        raise ValueError("Dataframe has less than 2 non-NA rows.")

    order = np.argsort(ds_all[valid], kind="mergesort")
    valid_idx = np.flatnonzero(valid)[order]

    hist_ds = ds_all[valid_idx]
    hist_y = y_all[valid_idx]
    T = len(hist_ds)

    eff_seasonalities = list(seasonalities)
    if auto_seasonalities_enabled:
        existing_names = {s.name for s in eff_seasonalities}
        for auto_s in auto_seasonalities(hist_ds, mode=seasonality_mode):
            if auto_s.name not in existing_names:
                eff_seasonalities.append(auto_s)

    logistic_floor = False
    if growth == "logistic":
        if cap is None:
            raise ValueError("Carrying capacity must be supplied for logistic growth.")
        hist_cap = np.asarray(cap, dtype=np.float64)[valid_idx]
        if floor is not None:
            logistic_floor = True
            hist_floor = np.asarray(floor, dtype=np.float64)[valid_idx]
        else:
            hist_floor = np.zeros(T, dtype=np.float64)
        if np.any(hist_cap <= hist_floor):
            raise ValueError("'Carrying Capacity' must always be larger than 'Saturating Minimum'.")
    else:
        hist_cap = None
        hist_floor = np.zeros(T, dtype=np.float64)

    y_scale = float(np.max(np.abs(hist_y - hist_floor)))
    if y_scale == 0.0 or not math.isfinite(y_scale):
        y_scale = 1.0
    start = float(hist_ds[0])
    t_scale = float(hist_ds[-1] - start)
    if t_scale == 0.0:
        t_scale = 1.0

    hist_t = (hist_ds - start) / t_scale
    hist_y_scaled = (hist_y - hist_floor) / y_scale
    hist_cap_scaled = (
        ((hist_cap - hist_floor) / y_scale)
        if (growth == "logistic" and hist_cap is not None)
        else None
    )

    hist_reg_vals: dict[str, np.ndarray] = {}
    reg_stats: dict[str, tuple[float, float]] = {}
    for reg in regressors:
        xv = np.asarray(reg_vals_in[reg.name], dtype=np.float64)[valid_idx]
        if np.any(~np.isfinite(xv)):
            raise ValueError(f"Found missing or infinite values in covariate '{reg.name}'.")
        hist_reg_vals[reg.name] = xv
        uniq = np.unique(xv)
        if reg.standardize and (uniq.size >= 2):
            mu = float(np.mean(xv))
            sd = float(np.std(xv, ddof=1))
            if sd == 0.0 or not math.isfinite(sd):
                sd = 1.0
            reg_stats[reg.name] = (mu, sd)
        else:
            reg_stats[reg.name] = (0.0, 1.0)

    X, sigmas, s_a, s_m, feature_names, comp_cols, add_comps, mult_comps = build_feature_matrix(
        hist_ds, eff_seasonalities, regressors, hist_reg_vals, reg_stats
    )

    specified_cp = manual_changepoints_ds is not None
    if manual_changepoints_ds is not None:
        cp_ds = np.sort(np.asarray(manual_changepoints_ds, dtype=np.float64))
        if cp_ds.size > 0 and (cp_ds[0] < hist_ds[0] or cp_ds[-1] > hist_ds[-1]):
            raise ValueError("Changepoints must fall within training data.")
        eff_n_cp = int(cp_ds.size)
    else:
        hist_size = int(math.floor(T * changepoint_range))
        eff_n_cp = int(n_changepoints)
        if eff_n_cp + 1 > hist_size:
            eff_n_cp = max(0, hist_size - 1)
        if eff_n_cp > 0 and hist_size >= 2:
            cp_idx_1based = np.rint(np.linspace(1.0, float(hist_size), eff_n_cp + 1)[1:]).astype(
                np.int64
            )
            cp_idx = np.clip(cp_idx_1based - 1, 0, T - 1)
            cp_ds = hist_ds[cp_idx]
        else:
            cp_ds = np.array([], dtype=np.float64)
            eff_n_cp = 0

    has_dummy_cp = cp_ds.size == 0
    cp_t = np.sort((cp_ds - start) / t_scale) if not has_dummy_cp else np.array([0.0], dtype=np.float64)

    fit_deltas = (not has_dummy_cp) and (changepoint_prior_scale > 0.0)
    warnings_list: list[str] = []
    converged = True
    n_div = 0
    opt_msg = ""

    chains_k = chains_m = chains_sigma = chains_delta = chains_beta = None

    if float(np.min(hist_y)) == float(np.max(hist_y)) and growth == "linear":
        k0, m0 = linear_growth_init(hist_t, hist_y_scaled)
        params_k = np.array([k0], dtype=np.float64)
        params_m = np.array([m0], dtype=np.float64)
        params_sigma = np.array([0.0], dtype=np.float64)
        params_delta = np.zeros((1, len(cp_t)), dtype=np.float64)
        params_beta = np.zeros((1, X.shape[1]), dtype=np.float64)
    elif estimation == "mcmc" and mcmc_samples > 0:
        mc = _fit_mcmc(
            growth=growth,
            t=hist_t,
            y_scaled=hist_y_scaled,
            cap_scaled=hist_cap_scaled,
            t_change=cp_t,
            X=X,
            sigmas=sigmas,
            tau=changepoint_prior_scale,
            s_a=s_a,
            s_m=s_m,
            fit_deltas=fit_deltas,
            mcmc_samples=mcmc_samples,
            seed=seed,
            n_chains=n_chains,
            check_cancelled=check_cancelled,
        )
        params_k = mc["params_k"]
        params_m = mc["params_m"]
        params_sigma = mc["params_sigma_obs"]
        params_delta = mc["params_delta"]
        params_beta = mc["params_beta"]
        chains_k = mc["chains_k"]
        chains_m = mc["chains_m"]
        chains_sigma = mc["chains_sigma_obs"]
        chains_delta = mc["chains_delta"]
        chains_beta = mc["chains_beta"]
        n_div = int(mc["n_divergences"])
        if n_div > 0:
            warnings_list.append(
                f"MCMC encountered {n_div} divergent transition(s); consider increasing MCMC samples."
            )
    else:
        k_hat, m_hat, delta_hat, beta_hat, sig_hat, converged, opt_msg = _fit_map(
            growth=growth,
            t=hist_t,
            y_scaled=hist_y_scaled,
            cap_scaled=hist_cap_scaled,
            t_change=cp_t,
            X=X,
            sigmas=sigmas,
            tau=changepoint_prior_scale,
            s_a=s_a,
            s_m=s_m,
            fit_deltas=fit_deltas,
            check_cancelled=check_cancelled,
        )
        params_k = np.array([k_hat], dtype=np.float64)
        params_m = np.array([m_hat], dtype=np.float64)
        params_sigma = np.array([sig_hat], dtype=np.float64)
        params_delta = delta_hat.reshape(1, -1)
        params_beta = beta_hat.reshape(1, -1)

    if has_dummy_cp:
        params_k = params_k + params_delta[:, 0]
        params_delta = np.zeros_like(params_delta)
        if chains_k is not None and chains_delta is not None:
            chains_k = chains_k + chains_delta[:, :, 0]
            chains_delta = np.zeros_like(chains_delta)

    return ProphetModel(
        growth=growth,
        n_changepoints=eff_n_cp,
        changepoint_range=changepoint_range,
        changepoint_prior_scale=changepoint_prior_scale,
        specified_changepoints=specified_cp,
        estimation=estimation,
        mcmc_samples=mcmc_samples,
        interval_width=interval_width,
        uncertainty_samples=uncertainty_samples,
        start=start,
        t_scale=t_scale,
        y_scale=y_scale,
        logistic_floor=logistic_floor,
        history_ds=hist_ds,
        history_t=hist_t,
        history_y=hist_y,
        history_y_scaled=hist_y_scaled,
        history_cap=hist_cap,
        history_floor=hist_floor,
        history_regressors=hist_reg_vals,
        changepoints_ds=cp_ds,
        changepoints_t=cp_t,
        has_dummy_changepoint=has_dummy_cp,
        seasonalities=eff_seasonalities,
        regressors=list(regressors),
        regressor_stats=reg_stats,
        feature_names=feature_names,
        component_cols=comp_cols,
        additive_components=add_comps,
        multiplicative_components=mult_comps,
        s_a=s_a,
        s_m=s_m,
        sigmas=sigmas,
        params_k=params_k,
        params_m=params_m,
        params_sigma_obs=params_sigma,
        params_delta=params_delta,
        params_beta=params_beta,
        chains_k=chains_k,
        chains_m=chains_m,
        chains_sigma_obs=chains_sigma,
        chains_delta=chains_delta,
        chains_beta=chains_beta,
        converged=converged,
        n_divergences=n_div,
        optimizer_message=opt_msg,
        warnings=warnings_list,
    )


def fit_prophet_map(
    ds_epochs: np.ndarray,
    y: np.ndarray,
    *,
    regressors: Sequence[RegressorConfig] = (),
    regressor_values: dict[str, np.ndarray] | None = None,
    n_changepoints: int = 25,
    changepoint_range: float = 0.8,
    changepoint_prior_scale: float = 0.05,
    auto_seasonalities: bool = True,
    growth: Literal["linear", "logistic"] = "linear",
    cap: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> ProphetModel:
    """Convenience MAP wrapper matching `prophet::fit.prophet` with automatic seasonalities enabled by default."""
    return fit_prophet(
        ds_epochs=ds_epochs,
        y=y,
        growth=growth,
        cap=cap,
        floor=floor,
        n_changepoints=n_changepoints,
        changepoint_range=changepoint_range,
        changepoint_prior_scale=changepoint_prior_scale,
        auto_seasonalities_enabled=auto_seasonalities,
        regressors=regressors,
        regressor_values=regressor_values,
        estimation="map",
        check_cancelled=check_cancelled,
    )


def _sample_posterior_predictive_matrices(
    model: ProphetModel,
    t_pred: np.ndarray,
    X: np.ndarray,
    s_a: np.ndarray,
    s_m: np.ndarray,
    cap_scaled: np.ndarray | None,
    floor_sorted: np.ndarray,
    *,
    n_samples: int,
    seed: int,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(t_pred)
    n_iter = len(model.params_k)
    samp_per_iter = max(1, int(math.ceil(n_samples / n_iter)))
    n_samp = n_iter * samp_per_iter
    sim_trend = np.empty((n, n_samp), dtype=np.float64)
    sim_yhat = np.empty((n, n_samp), dtype=np.float64)

    rng = np.random.default_rng(int(seed) * 31_337 + 101)
    T_max = float(np.max(t_pred))
    S_cp = len(model.changepoints_t)

    Xb_a_all = (X @ (model.params_beta * s_a[None, :]).T) * model.y_scale
    Xb_m_all = X @ (model.params_beta * s_m[None, :]).T

    col_out = 0
    for i in range(n_iter):
        if check_cancelled is not None and (i & 31) == 0:
            check_cancelled()
        k_i = float(model.params_k[i])
        m_i = float(model.params_m[i])
        deltas_i = model.params_delta[i]
        sig_i = float(model.params_sigma_obs[i]) * model.y_scale
        lam_i = float(np.mean(np.abs(deltas_i))) + 1e-8
        xba_i = Xb_a_all[:, i]
        xbm_i = Xb_m_all[:, i]

        base_trend_scaled: np.ndarray | None = None
        if T_max <= 1.0 or model.has_dummy_changepoint:
            if model.growth == "linear":
                base_trend_scaled = piecewise_linear(t_pred, deltas_i, k_i, m_i, model.changepoints_t)
            else:
                assert cap_scaled is not None
                base_trend_scaled = piecewise_logistic(
                    t_pred, cap_scaled, deltas_i, k_i, m_i, model.changepoints_t
                )

        for _ in range(samp_per_iter):
            if T_max > 1.0 and not model.has_dummy_changepoint:
                n_changes = int(rng.poisson(S_cp * (T_max - 1.0)))
            else:
                n_changes = 0

            if n_changes > 0:
                cp_new = np.sort(1.0 + rng.random(n_changes) * (T_max - 1.0))
                deltas_new = rng.laplace(loc=0.0, scale=lam_i, size=n_changes)
                cp_all = np.concatenate([model.changepoints_t, cp_new])
                d_all = np.concatenate([deltas_i, deltas_new])
                if model.growth == "linear":
                    tr_s = piecewise_linear(t_pred, d_all, k_i, m_i, cp_all)
                else:
                    assert cap_scaled is not None
                    tr_s = piecewise_logistic(t_pred, cap_scaled, d_all, k_i, m_i, cp_all)
            elif base_trend_scaled is not None:
                tr_s = base_trend_scaled
            else:
                if model.growth == "linear":
                    tr_s = piecewise_linear(t_pred, deltas_i, k_i, m_i, model.changepoints_t)
                else:
                    assert cap_scaled is not None
                    tr_s = piecewise_logistic(
                        t_pred, cap_scaled, deltas_i, k_i, m_i, model.changepoints_t
                    )

            tr_val = tr_s * model.y_scale + floor_sorted
            noise = rng.normal(0.0, sig_i, size=n) if sig_i > 0.0 else 0.0
            sim_trend[:, col_out] = tr_val
            sim_yhat[:, col_out] = tr_val * (1.0 + xbm_i) + xba_i + noise
            col_out += 1

    return sim_trend, sim_yhat


def predict_prophet(
    model: ProphetModel,
    ds_epochs: np.ndarray,
    *,
    cap: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    regressor_values: dict[str, np.ndarray] | None = None,
    compute_uncertainty: bool = True,
    return_samples: bool = False,
    seed: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Predict trend, components, yhat, and exact Prophet uncertainty intervals."""
    ds_arr = np.asarray(ds_epochs, dtype=np.float64)
    order = np.argsort(ds_arr, kind="mergesort")
    ds_sorted = ds_arr[order]
    n = len(ds_sorted)
    if n == 0:
        raise ValueError("Prediction dataframe has no rows.")

    t_pred = (ds_sorted - model.start) / model.t_scale
    if model.growth == "logistic":
        if cap is None:
            raise ValueError("Carrying capacity must be supplied for logistic growth predictions.")
        cap_sorted = np.asarray(cap, dtype=np.float64)[order]
        if model.logistic_floor:
            if floor is None:
                raise ValueError("Saturating minimum must be supplied for logistic growth predictions.")
            floor_sorted = np.asarray(floor, dtype=np.float64)[order]
        else:
            floor_sorted = np.zeros(n, dtype=np.float64)
        cap_scaled = (cap_sorted - floor_sorted) / model.y_scale
    else:
        cap_sorted = None
        floor_sorted = np.zeros(n, dtype=np.float64)
        cap_scaled = None

    reg_vals_sorted: dict[str, np.ndarray] = {}
    reg_in = regressor_values or {}
    for reg in model.regressors:
        if reg.name not in reg_in:
            raise ValueError(f"Regressor '{reg.name}' missing from prediction dataframe.")
        reg_vals_sorted[reg.name] = np.asarray(reg_in[reg.name], dtype=np.float64)[order]

    X, _, s_a, s_m, _, comp_cols, _, _ = build_feature_matrix(
        ds_sorted, model.seasonalities, model.regressors, reg_vals_sorted, model.regressor_stats
    )

    k_mean = float(np.mean(model.params_k))
    m_mean = float(np.mean(model.params_m))
    delta_mean = np.mean(model.params_delta, axis=0)
    if model.growth == "linear":
        trend_scaled = piecewise_linear(t_pred, delta_mean, k_mean, m_mean, model.changepoints_t)
    else:
        assert cap_scaled is not None
        trend_scaled = piecewise_logistic(
            t_pred, cap_scaled, delta_mean, k_mean, m_mean, model.changepoints_t
        )
    trend = trend_scaled * model.y_scale + floor_sorted

    lower_p = 0.5 * (1.0 - model.interval_width)
    upper_p = 0.5 * (1.0 + model.interval_width)
    do_unc = compute_uncertainty and (model.uncertainty_samples > 0)

    out: dict[str, Any] = {
        "ds": ds_sorted,
        "trend": trend,
    }
    if cap_sorted is not None:
        out["cap"] = cap_sorted
    if model.logistic_floor:
        out["floor"] = floor_sorted

    for cname, mask in comp_cols.items():
        beta_c = model.params_beta.T * mask[:, None]
        comp = X @ beta_c
        if cname in model.additive_components:
            comp = comp * model.y_scale
        out[cname] = np.mean(comp, axis=1)
        if do_unc:
            if comp.shape[1] == 1:
                out[f"{cname}_lower"] = comp[:, 0].copy()
                out[f"{cname}_upper"] = comp[:, 0].copy()
            else:
                q_lo = np.empty(n, dtype=np.float64)
                q_hi = np.empty(n, dtype=np.float64)
                for row_i in range(n):
                    lo_v, hi_v = r_quantile(comp[row_i], [lower_p, upper_p], qtype=7)
                    q_lo[row_i] = lo_v
                    q_hi[row_i] = hi_v
                out[f"{cname}_lower"] = q_lo
                out[f"{cname}_upper"] = q_hi

    add_terms = out.get("additive_terms", np.zeros(n, dtype=np.float64))
    mult_terms = out.get("multiplicative_terms", np.zeros(n, dtype=np.float64))
    out["yhat"] = trend * (1.0 + mult_terms) + add_terms

    if do_unc:
        sim_trend, sim_yhat = _sample_posterior_predictive_matrices(
            model,
            t_pred,
            X,
            s_a,
            s_m,
            cap_scaled,
            floor_sorted,
            n_samples=model.uncertainty_samples,
            seed=seed,
            check_cancelled=check_cancelled,
        )
        yhat_lo = np.empty(n, dtype=np.float64)
        yhat_hi = np.empty(n, dtype=np.float64)
        tr_lo = np.empty(n, dtype=np.float64)
        tr_hi = np.empty(n, dtype=np.float64)
        for row_i in range(n):
            yl, yh = r_quantile(sim_yhat[row_i], [lower_p, upper_p], qtype=7)
            tl, th = r_quantile(sim_trend[row_i], [lower_p, upper_p], qtype=7)
            yhat_lo[row_i], yhat_hi[row_i] = yl, yh
            tr_lo[row_i], tr_hi[row_i] = tl, th
        out["yhat_lower"] = yhat_lo
        out["yhat_upper"] = yhat_hi
        out["trend_lower"] = tr_lo
        out["trend_upper"] = tr_hi
        if return_samples:
            out["yhat_samples"] = sim_yhat
            out["trend_samples"] = sim_trend
    else:
        out["yhat_lower"] = out["yhat"].copy()
        out["yhat_upper"] = out["yhat"].copy()
        out["trend_lower"] = out["trend"].copy()
        out["trend_upper"] = out["trend"].copy()

    if model.changepoints_ds.size > 0:
        cp_set = set(np.rint(model.changepoints_ds).astype(np.int64).tolist())
        out["is_changepoint"] = np.array(
            [int(round(float(x))) in cp_set for x in ds_sorted], dtype=bool
        )
    else:
        out["is_changepoint"] = np.zeros(n, dtype=bool)

    return out


def predict_prophet_samples(
    model: ProphetModel,
    ds_epochs: np.ndarray,
    *,
    cap: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    regressor_values: dict[str, np.ndarray] | None = None,
    n_samples: int = 500,
    seed: int = 42,
    check_cancelled: Callable[[], None] | None = None,
) -> np.ndarray:
    """Simulate posterior predictive draws `yhat` of shape `(horizon, n_samples)` matching `prophet::predictive_samples`."""
    ds_arr = np.asarray(ds_epochs, dtype=np.float64).ravel()
    n = ds_arr.size
    if n == 0:
        return np.empty((0, n_samples), dtype=np.float64)

    t_pred = (ds_arr - model.start) / model.t_scale
    if model.growth == "logistic":
        if cap is None:
            raise ValueError("Carrying capacity must be supplied for logistic growth predictions.")
        cap_arr = np.asarray(cap, dtype=np.float64)
        floor_arr = (
            np.asarray(floor, dtype=np.float64)
            if (model.logistic_floor and floor is not None)
            else np.zeros(n, dtype=np.float64)
        )
        cap_scaled = (cap_arr - floor_arr) / model.y_scale
    else:
        floor_arr = np.zeros(n, dtype=np.float64)
        cap_scaled = None

    reg_in = regressor_values or {}
    X, _, s_a, s_m, _, _, _, _ = build_feature_matrix(
        ds_arr, model.seasonalities, model.regressors, reg_in, model.regressor_stats
    )
    _, sim_yhat = _sample_posterior_predictive_matrices(
        model,
        t_pred,
        X,
        s_a,
        s_m,
        cap_scaled,
        floor_arr,
        n_samples=n_samples,
        seed=seed,
        check_cancelled=check_cancelled,
    )
    return sim_yhat[:, :n_samples]


def generate_cutoffs(
    ds_epochs: np.ndarray,
    horizon_sec: float,
    initial_sec: float,
    period_sec: float,
) -> np.ndarray:
    """Exact port of `prophet:::generate_cutoffs`."""
    ds_min = float(np.min(ds_epochs))
    ds_max = float(np.max(ds_epochs))
    cutoff = ds_max - horizon_sec
    result: list[float] = [cutoff]
    while result[-1] >= ds_min + initial_sec - 1e-6:
        cutoff = cutoff - period_sec
        has_future = bool(np.any((ds_epochs > cutoff) & (ds_epochs <= cutoff + horizon_sec)))
        if not has_future and cutoff > ds_min:
            closest = float(np.max(ds_epochs[ds_epochs <= cutoff]))
            cutoff = closest - horizon_sec
        result.append(cutoff)
    result = result[:-1]
    if not result:
        raise ValueError(
            "Less data than horizon after initial window. Make horizon or initial shorter."
        )
    result.reverse()
    return np.asarray(result, dtype=np.float64)


def cross_validation(
    model: ProphetModel,
    *,
    horizon: float,
    unit: str,
    period: float | None = None,
    initial: float | None = None,
    seed: int = 1,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    """Exact port of `prophet::cross_validation` (simulated historical forecasts)."""
    unit_sec = UNIT_TO_SECONDS.get(unit)
    if unit_sec is None:
        raise ValueError(f"Cross-validation does not support unit '{unit}'.")
    if horizon <= 0:
        raise ValueError("Cross-validation horizon must be positive.")

    horizon_sec = float(horizon) * unit_sec
    period_sec = float(0.5 * horizon if period is None else period) * unit_sec
    if period_sec <= 0:
        raise ValueError("Cross-validation period must be positive.")

    if initial is None:
        max_seas_sec = max((s.period_days * 86400.0 for s in model.seasonalities), default=0.0)
        initial_sec = max(3.0 * horizon_sec, max_seas_sec)
    else:
        initial_sec = float(initial) * unit_sec
    if initial_sec < 0:
        raise ValueError("Cross-validation initial training time must be non-negative.")

    cutoffs = generate_cutoffs(model.history_ds, horizon_sec, initial_sec, period_sec)

    all_ds: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_yhat: list[np.ndarray] = []
    all_cutoff: list[np.ndarray] = []

    for fold_idx, cutoff in enumerate(cutoffs.tolist()):
        if check_cancelled is not None:
            check_cancelled()
        train_mask = model.history_ds <= cutoff
        if int(np.sum(train_mask)) < 2:
            raise ValueError("Less than two datapoints before cutoff. Increase initial window.")
        test_mask = (model.history_ds > cutoff) & (model.history_ds <= cutoff + horizon_sec)
        if not np.any(test_mask):
            continue

        cp_fold: np.ndarray | None = None
        if model.specified_changepoints:
            last_hist = float(np.max(model.history_ds[train_mask]))
            cp_fold = model.changepoints_ds[model.changepoints_ds < last_hist]

        train_regs = {k: v[train_mask] for k, v in model.history_regressors.items()}
        test_regs = {k: v[test_mask] for k, v in model.history_regressors.items()}

        fold_model = fit_prophet(
            ds_epochs=model.history_ds[train_mask],
            y=model.history_y[train_mask],
            growth=model.growth,
            cap=(model.history_cap[train_mask] if model.history_cap is not None else None),
            floor=(model.history_floor[train_mask] if model.logistic_floor else None),
            manual_changepoints_ds=cp_fold,
            n_changepoints=model.n_changepoints,
            changepoint_range=model.changepoint_range,
            changepoint_prior_scale=model.changepoint_prior_scale,
            seasonalities=model.seasonalities,
            regressors=model.regressors,
            regressor_values=train_regs,
            estimation=model.estimation,
            mcmc_samples=model.mcmc_samples,
            interval_width=model.interval_width,
            uncertainty_samples=0,
            seed=seed + fold_idx + 1,
            check_cancelled=check_cancelled,
        )
        fold_pred = predict_prophet(
            fold_model,
            model.history_ds[test_mask],
            cap=(model.history_cap[test_mask] if model.history_cap is not None else None),
            floor=(model.history_floor[test_mask] if model.logistic_floor else None),
            regressor_values=test_regs,
            compute_uncertainty=False,
            seed=seed + fold_idx + 1,
            check_cancelled=check_cancelled,
        )
        all_ds.append(fold_pred["ds"])
        all_y.append(model.history_y[test_mask])
        all_yhat.append(fold_pred["yhat"])
        all_cutoff.append(np.full(len(fold_pred["ds"]), cutoff, dtype=np.float64))

    if not all_ds:
        raise ValueError("Cross-validation produced no evaluation forecasts.")

    return {
        "ds": np.concatenate(all_ds),
        "y": np.concatenate(all_y),
        "yhat": np.concatenate(all_yhat),
        "cutoff": np.concatenate(all_cutoff),
        "cutoffs_unique": cutoffs,
    }


def _rolling_mean_by_h(x: np.ndarray, h: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    uniq_h = np.unique(h)
    means = np.empty(len(uniq_h), dtype=np.float64)
    counts = np.empty(len(uniq_h), dtype=np.int64)
    for idx, hv in enumerate(uniq_h):
        mask = h == hv
        means[idx] = float(np.mean(x[mask]))
        counts[idx] = int(np.sum(mask))

    out_h: list[float] = []
    out_v: list[float] = []
    i = len(uniq_h) - 1
    while i >= 0:
        n_acc = int(counts[i])
        xbar = float(means[i])
        j = i - 1
        while n_acc < w and j >= 0:
            n2 = min(w - n_acc, int(counts[j]))
            xbar = xbar * (n_acc / (n_acc + n2)) + float(means[j]) * (n2 / (n_acc + n2))
            n_acc += n2
            j -= 1
        if n_acc < w:
            break
        out_h.append(float(uniq_h[i]))
        out_v.append(xbar)
        i -= 1

    out_h.reverse()
    out_v.reverse()
    return np.asarray(out_h, dtype=np.float64), np.asarray(out_v, dtype=np.float64)


def performance_metrics(
    cv_res: dict[str, np.ndarray],
    *,
    unit: str,
    rolling_window: float = 0.0,
) -> dict[str, Any]:
    """Exact port of `prophet::performance_metrics` for MSE, RMSE, and MAPE."""
    unit_sec = UNIT_TO_SECONDS[unit]
    horizons_raw = np.round((cv_res["ds"] - cv_res["cutoff"]) / unit_sec, 9)
    order = np.argsort(horizons_raw, kind="mergesort")
    h = horizons_raw[order]
    y = cv_res["y"][order]
    yhat = cv_res["yhat"][order]

    se = (y - yhat) ** 2
    can_mape = float(np.min(np.abs(y))) >= 1e-8
    ape = np.abs((y - yhat) / y) if can_mape else np.full_like(y, math.nan)

    n_rows = len(h)
    w = int(rolling_window * n_rows)
    if w >= 0:
        w = max(1, min(w, n_rows))

    if w < 0:
        return {
            "horizon": h,
            "mse": se,
            "rmse": np.sqrt(se),
            "mape": ape if can_mape else None,
            "can_mape": can_mape,
        }

    h_out, mse_out = _rolling_mean_by_h(se, h, w)
    rmse_out = np.sqrt(mse_out)
    mape_out = _rolling_mean_by_h(ape, h, w)[1] if can_mape else None
    return {
        "horizon": h_out,
        "mse": mse_out,
        "rmse": rmse_out,
        "mape": mape_out,
        "can_mape": can_mape,
    }
