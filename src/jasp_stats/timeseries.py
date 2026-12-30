"""R-parity time-series primitives: LOESS & polynomial smoothers, ACF/PACF/Bartlett, imputation, and series completion."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy import interpolate as sp_interp
from scipy import stats as sp_stats

from .moments import safe_mean


# ── Pure-NumPy / SciPy 1D Smoothers (Cleveland LOESS & OLS Polynomials) ──────


def loess_eval_weights(x: np.ndarray, x0: float, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local tricube polynomial weights `(neighbor_idx, full_row_weights)` at `x0`."""
    n = len(x)
    dist = np.abs(x - x0)
    idx = np.argsort(dist, kind="mergesort")[:q]
    d_max = float(dist[idx[-1]])
    if d_max <= 0.0:
        row = np.zeros(n, dtype=np.float64)
        row[idx] = 1.0 / len(idx)
        return idx, row
    u = dist[idx] / d_max
    w = np.where(u < 1.0, (1.0 - u**3) ** 3, 0.0)
    if int(np.sum(w > 0.0)) < min(3, q):
        u = dist[idx] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
    x_sub = x[idx]
    xw = (x_sub - x0) / d_max
    n_uniq = int(np.unique(x_sub[w > 0.0]).size)
    deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
    while deg >= 1:
        cols = [np.ones(len(idx), dtype=np.float64), xw]
        if deg == 2:
            cols.append(xw * xw)
        X = np.column_stack(cols)
        XtW = X.T * w
        XtWX = XtW @ X
        e0 = np.zeros(deg + 1, dtype=np.float64)
        e0[0] = 1.0
        try:
            cond = float(np.linalg.cond(XtWX))
            if math.isfinite(cond) and cond < 1e10:
                c = np.linalg.solve(XtWX, e0)
                row = np.zeros(n, dtype=np.float64)
                row[idx] = c @ XtW
                return idx, row
        except np.linalg.LinAlgError:
            pass
        deg -= 1
    w_sum = float(np.sum(w))
    row = np.zeros(n, dtype=np.float64)
    row[idx] = w / w_sum if w_sum > 0.0 else (1.0 / len(idx))
    return idx, row


def loess_1d(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    x_eval: np.ndarray | Sequence[float],
    *,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cleveland degree-2 local polynomial regression (LOESS) returning `(y_hat, se_hat, df_eff)`.

    Scale-invariant in both `x` and `y`. Uses exact smoother-matrix trace `df_eff = delta1^2 / delta2`
    when `n <= 800`, and fast local weighted covariance for larger `n`.
    """
    x_raw = np.asarray(x, dtype=np.float64).ravel()
    y_raw = np.asarray(y, dtype=np.float64).ravel()
    xe_raw = np.asarray(x_eval, dtype=np.float64).ravel()
    n = len(x_raw)
    if n == 0 or len(xe_raw) == 0:
        empty = np.full(len(xe_raw), math.nan, dtype=np.float64)
        return empty, np.zeros_like(empty), 1.0

    # Shift & scale x and y to O(1) for extreme-scale stability
    x_mid = 0.5 * (float(np.min(x_raw)) + float(np.max(x_raw)))
    x_sc = float(np.max(np.abs(x_raw - x_mid)))
    y_mid = safe_mean(y_raw)
    y_sc = float(np.max(np.abs(y_raw - y_mid))) if math.isfinite(y_mid) else 0.0

    if x_sc == 0.0 or not math.isfinite(x_sc):
        y_hat = np.full(len(xe_raw), y_mid, dtype=np.float64)
        return y_hat, np.zeros_like(y_hat), 1.0
    if y_sc == 0.0 or not math.isfinite(y_sc):
        y_hat = np.full(len(xe_raw), y_mid, dtype=np.float64)
        return y_hat, np.zeros_like(y_hat), max(1.0, float(n - 1))

    xs = (x_raw - x_mid) / x_sc
    xes = (xe_raw - x_mid) / x_sc
    ys = (y_raw - y_mid) / y_sc

    if n < 3:
        if n == 2 and float(np.ptp(xs)) > 0.0:
            slope, intercept = np.polyfit(xs, ys, 1)
            y_hat_s = intercept + slope * xes
        else:
            y_hat_s = np.full(len(xes), float(np.mean(ys)), dtype=np.float64)
        return y_mid + y_hat_s * y_sc, np.zeros_like(y_hat_s), 1.0

    q = max(3, min(n, int(math.floor(span * n))))
    y_hat_s = np.empty(len(xes), dtype=np.float64)
    se_hat_s = np.empty(len(xes), dtype=np.float64)

    if n <= 800:
        L = np.vstack([loess_eval_weights(xs, float(xi), q)[1] for xi in xs])
        r = ys - (L @ ys)
        i_minus_l = np.eye(n, dtype=np.float64) - L
        m_mat = i_minus_l.T @ i_minus_l
        delta1 = max(1.0, float(np.trace(m_mat)))
        delta2 = max(1.0, float(np.sum(m_mat * m_mat)))
        df_eff = max(1.0, (delta1 * delta1) / delta2)
        s = math.sqrt(max(0.0, float(np.sum(r * r)) / delta1))
        for idx, x0 in enumerate(xes.tolist()):
            _, l0 = loess_eval_weights(xs, float(x0), q)
            y_hat_s[idx] = float(l0 @ ys)
            se_hat_s[idx] = s * math.sqrt(max(0.0, float(np.sum(l0 * l0))))
        return y_mid + y_hat_s * y_sc, se_hat_s * y_sc, df_eff

    df_eff = float(max(1, n - 4))
    for idx, x0 in enumerate(xes.tolist()):
        dist = np.abs(xs - float(x0))
        order = np.argpartition(dist, q - 1)[:q]
        d_max = float(np.max(dist[order]))
        if d_max <= 0.0:
            y_hat_s[idx] = float(np.mean(ys[order]))
            se_hat_s[idx] = float(np.std(ys[order], ddof=1) / math.sqrt(q)) if q > 1 else 0.0
            continue
        u = dist[order] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
        x_sub = xs[order]
        xw = (x_sub - float(x0)) / d_max
        yw = ys[order]
        n_uniq = int(np.unique(x_sub).size)
        deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
        if deg == 0:
            y_hat_s[idx] = float(np.average(yw, weights=w))
            se_hat_s[idx] = 0.0
            continue
        cols = [np.ones(q, dtype=np.float64), xw] + ([xw * xw] if deg == 2 else [])
        X = np.column_stack(cols)
        xtwx = (X.T * w) @ X
        xtw2x = (X.T * (w * w)) @ X
        xtwy = (X.T * w) @ yw
        try:
            reg = xtwx + 1e-12 * np.eye(deg + 1)
            beta = np.linalg.solve(reg, xtwy)
            resid = yw - (X @ beta)
            eff_df = max(1.0, float(np.sum(w)) - (deg + 1))
            s2 = float(np.sum(w * resid * resid)) / eff_df
            inv_xtwx = np.linalg.inv(reg)
            cov = inv_xtwx @ xtw2x @ inv_xtwx
            y_hat_s[idx] = float(beta[0])
            se_hat_s[idx] = math.sqrt(max(0.0, s2 * float(cov[0, 0])))
        except np.linalg.LinAlgError:
            y_hat_s[idx] = float(np.average(yw, weights=w))
            se_hat_s[idx] = 0.0
    return y_mid + y_hat_s * y_sc, se_hat_s * y_sc, df_eff


def fit_smoother_1d(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    *,
    method: str = "loess",
    ci_level: float = 0.95,
    n_grid: int = 80,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit 1D smoother (`loess`, `lm`/`regression`/`linear`, `quadratic`, `cubic`) with pointwise t-CI.

    Returns `(x_grid, y_hat, ci_lo, ci_hi)` or `None` if insufficient distinct points or `method == 'none'`.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        return None
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if x_max <= x_min:
        return None

    m = method.strip().lower()
    if m == "none":
        return None

    x_grid = np.linspace(x_min, x_max, n_grid)
    n_uniq = int(np.unique(x_arr).size)

    if m in ("loess", "smooth", "gam"):
        if n < 4 or n_uniq < 3:
            m = "lm"
        else:
            y_hat, se_hat, df_eff = loess_1d(x_arr, y_arr, x_grid, span=span)
            t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1.0, df_eff)))
            return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)

    deg = 1
    if m == "quadratic":
        deg = min(2, n_uniq - 1)
    elif m == "cubic":
        deg = min(3, n_uniq - 1)

    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    y_mid = 0.5 * (float(np.min(y_arr)) + float(np.max(y_arr)))
    y_scale = float(np.max(np.abs(y_arr - y_mid)))
    ys = (
        (y_arr - y_mid) / y_scale
        if (y_scale > 0.0 and math.isfinite(y_scale))
        else np.zeros_like(y_arr)
    )

    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    y_hat_s = Xg @ beta
    y_hat = y_mid + y_hat_s * y_scale

    if n <= deg + 1:
        return (x_grid, y_hat, y_hat.copy(), y_hat.copy())

    resid = ys - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat_s = np.sqrt(var_pred)
    except np.linalg.LinAlgError:
        se_hat_s = np.zeros_like(y_hat_s)

    se_hat = se_hat_s * y_scale
    t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=df_resid))
    return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)


# ── Complete Series Policy & Exact R ACF / PACF / Bartlett Formulas ──────────


def complete_series(
    y: np.ndarray | Sequence[float],
    missing_values: Literal["listwise", "longest"] = "listwise",
) -> dict[str, Any]:
    """Select complete calculation input matching Classic JASP `.tsCompleteSeries`."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n_total = len(arr)
    if bool(np.any(np.isinf(arr))):
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The series contains infinite values. Resolve these values before calculating this output.",
            "note": None,
        }
    obs_mask = ~np.isnan(arr)
    obs_idx = np.flatnonzero(obs_mask)
    if len(obs_idx) == 0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected series contains no observed values.",
            "note": None,
        }

    if len(obs_idx) == n_total:
        indices = list(range(n_total))
    elif missing_values == "listwise":
        indices = obs_idx.tolist()
    elif missing_values == "longest":
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, ok in enumerate(obs_mask.tolist()):
            if ok:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_len = 0
        indices = list(range(best_start, best_start + best_len))
    else:
        raise ValueError(f"Unsupported missing_values policy '{missing_values}'.")

    if len(indices) < 2:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain fewer than two values. Select a range with more observed values.",
            "note": None,
        }
    vals = arr[indices]
    if bool(np.all(vals == vals[0])) or float(np.ptp(vals)) == 0.0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain no variation. This calculation requires varying observations.",
            "note": None,
        }

    note: str | None = None
    if len(indices) != n_total:
        if missing_values == "listwise":
            note = (
                f"Missing observations were omitted for this calculation ({len(indices)} of {n_total} "
                "observations retained), so the remaining observations are treated as consecutive time steps "
                "and any internal gaps are ignored."
            )
        else:
            note = (
                f"This calculation uses {len(indices)} of {n_total} observation steps: "
                f"steps {indices[0] + 1} to {indices[-1] + 1} in analysis order. "
                "The data and saved values are unchanged."
            )
    return {"y": vals, "indices": indices, "error": None, "note": note}


def compute_sample_acf(
    y: np.ndarray | Sequence[float],
    max_lag: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sample autocorrelation matching R `stats::acf(y, plot=FALSE, lag.max=max_lag)`.

    Scale-invariant. Returns `(lags, r)` where `lags = [0, 1, ..., L]` and `r[0] == 1.0`.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    if n < 2 or not bool(np.all(np.isfinite(arr))):
        eff = max(0, min(int(max_lag), max(n - 1, 0)))
        return (np.arange(eff + 1, dtype=np.int64), np.full(eff + 1, math.nan, dtype=np.float64))
    eff_lag = min(max(1, int(max_lag)), n - 1)
    d = arr - safe_mean(arr)
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, math.nan, dtype=np.float64))
    ds = d / scale
    c0 = float(np.dot(ds, ds))
    if c0 <= 0.0 or not math.isfinite(c0):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, math.nan, dtype=np.float64))
    r = np.empty(eff_lag + 1, dtype=np.float64)
    r[0] = 1.0
    for k in range(1, eff_lag + 1):
        r[k] = float(np.dot(ds[: n - k], ds[k:])) / c0
    return (np.arange(eff_lag + 1, dtype=np.int64), r)


def compute_sample_pacf(
    y: np.ndarray | Sequence[float],
    max_lag: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Yule-Walker / Durbin-Levinson PACF matching R `stats::pacf(y, plot=FALSE, lag.max=max_lag)`.

    Returns `(lags, pacf_vals)` where `lags = [1, 2, ..., L]`.
    """
    _, r_all = compute_sample_acf(y, max_lag)
    eff_lag = len(r_all) - 1
    if eff_lag < 1 or not bool(np.all(np.isfinite(r_all))):
        return (np.arange(1, max(eff_lag, 0) + 1, dtype=np.int64), np.full(max(eff_lag, 0), math.nan, dtype=np.float64))

    r = r_all[1:]
    pacf = np.empty(eff_lag, dtype=np.float64)
    phi_prev = np.zeros(eff_lag, dtype=np.float64)

    for k in range(eff_lag):
        if k == 0:
            pacf[0] = r[0]
            phi_prev[0] = r[0]
        else:
            num = r[k] - float(np.dot(phi_prev[:k], r[k - 1 :: -1]))
            den = 1.0 - float(np.dot(phi_prev[:k], r[:k]))
            if abs(den) < 1e-15:
                pacf[k:] = math.nan
                break
            phi_kk = num / den
            pacf[k] = phi_kk
            phi_new = phi_prev[:k] - phi_kk * phi_prev[k - 1 :: -1]
            phi_prev[:k] = phi_new
            phi_prev[k] = phi_kk
    return (np.arange(1, eff_lag + 1, dtype=np.int64), pacf)


def compute_acf_bartlett_bounds(
    r_pos: np.ndarray | Sequence[float],
    n: int,
    ci_level: float = 0.95,
) -> np.ndarray:
    """Exact Bartlett MA(k-1) half-widths matching R `plot.acf(ci.type='ma')`."""
    r_arr = np.asarray(r_pos, dtype=np.float64).ravel()
    if len(r_arr) == 0:
        return np.array([], dtype=np.float64)
    z = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_level))
    prec_sq = np.concatenate([[0.0], np.cumsum(r_arr[:-1] ** 2)])
    return z * np.sqrt((1.0 + 2.0 * prec_sq) / float(n))


def compute_acf_pacf(
    y: Sequence[float] | np.ndarray,
    max_lag: int = 30,
) -> dict[str, Any]:
    """Compute exact sample ACF (`0..L`) and Levinson-Durbin PACF (`1..L`), omitting non-finite values first."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return {"n_used": int(n), "acf_lags": [], "acf": [], "pacf_lags": [], "pacf": []}

    acf_lags, acf_vals = compute_sample_acf(arr, max_lag)
    pacf_lags, pacf_vals = compute_sample_pacf(arr, max_lag)
    # Match jasp-predictive-analytics constant-series behavior (0 at lag >= 1 instead of NaN)
    if not bool(np.all(np.isfinite(acf_vals))):
        acf_vals = np.zeros_like(acf_vals)
        acf_vals[0] = 1.0
        pacf_vals = np.zeros_like(pacf_vals)
    else:
        pacf_vals = np.where(np.isfinite(pacf_vals), pacf_vals, 0.0)
    return {
        "n_used": int(n),
        "acf_lags": acf_lags.tolist(),
        "acf": acf_vals.tolist(),
        "pacf_lags": pacf_lags.tolist(),
        "pacf": pacf_vals.tolist(),
    }


sample_acf = compute_sample_acf
sample_pacf = compute_sample_pacf
acf_bartlett_bounds = compute_acf_bartlett_bounds


# ── Missing-Value Interpolation (`imputeTS::na_interpolation` parity) ────────


def _stineman_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Stineman (1980) scaled slopes matching `stinepack::stinemanSlopes(..., scale=TRUE)`."""
    m = len(x)
    if m == 2:
        s = (y[1] - y[0]) / (x[1] - x[0])
        return np.array([s, s], dtype=np.float64)

    sx = float(x[-1] - x[0])
    sy = float(np.max(y) - np.min(y))
    if sy <= 0.0:
        sy = 1.0
    xs = x / (sx if sx > 0.0 else 1.0)
    ys = y / sy

    dx = np.diff(xs)
    dy = np.diff(ys)
    slopes = np.empty(m, dtype=np.float64)

    dx2dy2p = dx[1:] ** 2 + dy[1:] ** 2
    dx2dy2m = dx[:-1] ** 2 + dy[:-1] ** 2
    num = dy[:-1] * dx2dy2p + dy[1:] * dx2dy2m
    den = dx[:-1] * dx2dy2p + dx[1:] * dx2dy2m
    slopes[1:-1] = np.where(den != 0.0, num / den, 0.0)

    s0 = float(dy[0] / dx[0])
    if (s0 >= 0.0 and s0 >= slopes[1]) or (s0 <= 0.0 and s0 <= slopes[1]):
        slopes[0] = 2.0 * s0 - slopes[1]
    else:
        slopes[0] = s0 + abs(s0) * (s0 - slopes[1]) / (abs(s0) + abs(s0 - slopes[1]))

    sn = float(dy[-1] / dx[-1])
    if (sn >= 0.0 and sn >= slopes[-2]) or (sn <= 0.0 and sn <= slopes[-2]):
        slopes[-1] = 2.0 * sn - slopes[-2]
    else:
        slopes[-1] = sn + abs(sn) * (sn - slopes[-2]) / (abs(sn) + abs(sn - slopes[-2]))

    return slopes * (sy / (sx if sx > 0.0 else 1.0))


def _stinterp(x: np.ndarray, y: np.ndarray, xo: np.ndarray) -> np.ndarray:
    """Exact port of `stinepack::stinterp` (Stineman 1980 rational monotone interpolation)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xo = np.asarray(xo, dtype=np.float64)
    m = len(x)
    yp = _stineman_slopes(x, y)

    out = np.full(len(xo), math.nan, dtype=np.float64)
    for k, xv in enumerate(xo):
        if xv < x[0] or xv > x[-1]:
            continue
        if xv == x[-1]:
            out[k] = y[-1]
            continue
        j = int(np.searchsorted(x, xv, side="right")) - 1
        j = max(0, min(m - 2, j))
        if xv == x[j]:
            out[k] = y[j]
            continue
        dx = x[j + 1] - x[j]
        s = (y[j + 1] - y[j]) / dx
        dxo1 = xv - x[j]
        dxo2 = xv - x[j + 1]
        y0o = y[j] + s * dxo1
        if m <= 2:
            out[k] = y0o
            continue
        dyo1 = (yp[j] - s) * dxo1
        dyo2 = (yp[j + 1] - s) * dxo2
        prod = dyo1 * dyo2
        if prod > 0.0:
            out[k] = y0o + prod / (dyo1 + dyo2)
        elif prod < 0.0:
            out[k] = y0o + prod * (dxo1 + dxo2) / (dyo1 - dyo2) / dx
        else:
            out[k] = y0o
    return out


def na_interpolation(
    y: Sequence[float] | np.ndarray,
    option: Literal["linear", "spline", "stine"] = "linear",
) -> np.ndarray:
    """Impute missing (`NaN`/non-finite) values matching R `imputeTS::na_interpolation` (`linear`, `spline`, `stine`)."""
    arr = np.asarray(y, dtype=np.float64).ravel().copy()
    miss = ~np.isfinite(arr)
    if not bool(np.any(miss)):
        return arr
    obs_idx = np.flatnonzero(~miss)
    if obs_idx.size < 2:
        raise ValueError(
            "At least 2 non-NA data points required in the time series to apply na_interpolation."
        )

    n = arr.size
    x_obs = obs_idx.astype(np.float64)
    y_obs = arr[obs_idx]
    x_all = np.arange(n, dtype=np.float64)

    if option == "linear":
        interp = np.interp(x_all, x_obs, y_obs)
    elif option == "spline":
        cs = sp_interp.CubicSpline(x_obs, y_obs, bc_type="not-a-knot")
        x_eval = np.linspace(float(x_obs[0]), float(x_obs[-1]), n)
        interp = cs(x_eval)
    elif option == "stine":
        interp = _stinterp(x_obs, y_obs, x_all)
        finite_i = np.flatnonzero(np.isfinite(interp))
        if finite_i.size > 0:
            first_i, last_i = int(finite_i[0]), int(finite_i[-1])
            interp[:first_i] = interp[first_i]
            interp[last_i + 1 :] = interp[last_i]
    else:
        raise ValueError(f"Unsupported interpolation option '{option}'.")

    arr[miss] = interp[miss]
    return arr


def lag_matrix(
    y: np.ndarray | Sequence[float],
    n_lags: int,
) -> tuple[np.ndarray, list[str]]:
    """Build lag matrix `[y_lag1, ..., y_lagL]` with leading NaNs."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = y_arr.size
    if n_lags <= 0:
        return np.empty((n, 0), dtype=np.float64), []
    mat = np.full((n, n_lags), math.nan, dtype=np.float64)
    names: list[str] = []
    for k in range(1, n_lags + 1):
        if k < n:
            mat[k:, k - 1] = y_arr[: n - k]
        names.append(f"y_lag{k}")
    return mat, names
