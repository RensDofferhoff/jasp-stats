"""R-parity Generalized Linear Models (damped IRLS) and Ordinal Cumulative-Link (`MASS::polr`) MLE.

Matches:
- R `stats::glm.fit` for `gaussian`, `binomial`, `poisson`, `gamma`, and `inverse_gaussian`
  with links `identity`, `logit`, `probit`, `cloglog`, `cauchit`, `log`, `inverse`, `sqrt`, `1/mu^2`.
- R `MASS::polr(..., Hess=TRUE)` cumulative-link ordinal regression (`logit`, `probit`, `cloglog`,
  `cauchit`) via unconstrained BFGS + exact analytic Hessian Newton-Raphson polish to `< 1e-11`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence

import numpy as np
from scipy import optimize, special, stats

from .design import qr_independent_cols

GlmFamily = Literal["gaussian", "binomial", "poisson", "gamma", "inverse_gaussian"]
GlmLink = Literal[
    "identity",
    "logit",
    "probit",
    "cloglog",
    "cauchit",
    "log",
    "inverse",
    "sqrt",
    "1/mu^2",
]


# ── Family & Link Primitives ─────────────────────────────────────────────────


def normalize_family(family: str) -> GlmFamily:
    """Normalize family name aliases (`Normal`, `Logistic`, `Bernoulli`, `inverseGaussian`, etc.)."""
    key = str(family).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if key in ("gaussian", "normal"):
        return "gaussian"
    if key in ("binomial", "bernoulli", "logistic"):
        return "binomial"
    if key == "poisson":
        return "poisson"
    if key == "gamma":
        return "gamma"
    if key in ("inversegaussian", "invgaussian", "ig"):
        return "inverse_gaussian"
    raise ValueError(f"Unsupported GLM family '{family}'.")


def normalize_link(link: str) -> GlmLink:
    """Normalize link name strings."""
    key = str(link).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    mapping: dict[str, GlmLink] = {
        "identity": "identity",
        "logit": "logit",
        "logistic": "logit",
        "probit": "probit",
        "cloglog": "cloglog",
        "cauchit": "cauchit",
        "log": "log",
        "inverse": "inverse",
        "sqrt": "sqrt",
        "1/mu^2": "1/mu^2",
        "inversesquared": "1/mu^2",
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unsupported GLM link '{link}'.")


def default_link(family: str) -> GlmLink:
    """Canonical R default link for a GLM exponential-dispersion family."""
    fam = normalize_family(family)
    return {
        "gaussian": "identity",
        "binomial": "logit",
        "poisson": "log",
        "gamma": "inverse",
        "inverse_gaussian": "1/mu^2",
    }[fam]  # type: ignore[return-value]


def link_fun(link: str, mu: np.ndarray | float) -> np.ndarray | float:
    """Evaluate link function `g(mu) = eta`."""
    lk = normalize_link(link)
    is_scalar = np.ndim(mu) == 0
    arr = np.asarray(mu, dtype=np.float64)
    if lk == "identity":
        out = arr.copy()
    elif lk == "log":
        out = np.log(np.maximum(arr, 1e-15))
    elif lk == "sqrt":
        out = np.sqrt(np.maximum(arr, 0.0))
    elif lk == "inverse":
        safe = np.where(np.abs(arr) > 1e-15, arr, np.where(arr >= 0.0, 1e-15, -1e-15))
        out = 1.0 / safe
    elif lk == "1/mu^2":
        safe = np.maximum(arr, 1e-15)
        out = 1.0 / (safe * safe)
    elif lk == "logit":
        mc = np.clip(arr, 1e-15, 1.0 - 1e-15)
        out = np.log(mc / (1.0 - mc))
    elif lk == "probit":
        mc = np.clip(arr, 1e-15, 1.0 - 1e-15)
        out = stats.norm.ppf(mc)
    elif lk == "cauchit":
        mc = np.clip(arr, 1e-15, 1.0 - 1e-15)
        out = stats.cauchy.ppf(mc)
    elif lk == "cloglog":
        mc = np.clip(arr, 1e-15, 1.0 - 1e-15)
        out = np.log(-np.log1p(-mc))
    else:
        raise ValueError(f"Unsupported link '{link}'.")
    return float(out) if is_scalar else out


def link_inv(link: str, eta: np.ndarray | float) -> np.ndarray | float:
    """Evaluate inverse link function `g^{-1}(eta) = mu`."""
    lk = normalize_link(link)
    is_scalar = np.ndim(eta) == 0
    arr = np.asarray(eta, dtype=np.float64)
    if lk == "identity":
        out = arr.copy()
    elif lk == "log":
        out = np.exp(np.clip(arr, -30.0, 30.0))
    elif lk == "sqrt":
        out = np.maximum(arr, 1e-8) ** 2
    elif lk == "inverse":
        safe = np.where(np.abs(arr) > 1e-12, arr, np.where(arr >= 0.0, 1e-12, -1e-12))
        out = 1.0 / safe
    elif lk == "1/mu^2":
        out = 1.0 / np.sqrt(np.maximum(arr, 1e-12))
    elif lk == "logit":
        out = special.expit(np.clip(arr, -35.0, 35.0))
    elif lk == "probit":
        out = np.clip(stats.norm.cdf(np.clip(arr, -30.0, 30.0)), 1e-15, 1.0 - 1e-15)
    elif lk == "cauchit":
        out = np.clip(stats.cauchy.cdf(np.clip(arr, -30.0, 30.0)), 1e-15, 1.0 - 1e-15)
    elif lk == "cloglog":
        out = np.clip(-np.expm1(-np.exp(np.clip(arr, -30.0, 7.0))), 1e-15, 1.0 - 1e-15)
    else:
        raise ValueError(f"Unsupported link '{link}'.")
    return float(out) if is_scalar else out


def dmu_deta(
    link: str,
    eta: np.ndarray | float,
    mu: np.ndarray | float | None = None,
) -> np.ndarray | float:
    """Evaluate derivative `d(mu)/d(eta)` of the inverse link function."""
    lk = normalize_link(link)
    is_scalar = np.ndim(eta) == 0
    eta_arr = np.asarray(eta, dtype=np.float64)
    mu_arr = (
        np.asarray(link_inv(lk, eta_arr), dtype=np.float64)
        if mu is None
        else np.asarray(mu, dtype=np.float64)
    )
    if lk == "identity":
        out = np.ones_like(eta_arr)
    elif lk == "log":
        out = np.maximum(mu_arr, 1e-15)
    elif lk == "sqrt":
        out = 2.0 * np.sqrt(np.maximum(mu_arr, 1e-15))
    elif lk == "inverse":
        out = -(mu_arr * mu_arr)
    elif lk == "1/mu^2":
        out = -0.5 * (mu_arr**3)
    elif lk == "logit":
        out = np.maximum(mu_arr * (1.0 - mu_arr), 1e-15)
    elif lk == "probit":
        out = np.maximum(stats.norm.pdf(np.clip(eta_arr, -30.0, 30.0)), 1e-15)
    elif lk == "cauchit":
        out = np.maximum(stats.cauchy.pdf(np.clip(eta_arr, -30.0, 30.0)), 1e-15)
    elif lk == "cloglog":
        e_eta = np.exp(np.clip(eta_arr, -30.0, 7.0))
        out = np.maximum((1.0 - mu_arr) * e_eta, 1e-15)
    else:
        raise ValueError(f"Unsupported link '{link}'.")
    return float(out) if is_scalar else out


def variance_fun(family: str, mu: np.ndarray | float) -> np.ndarray | float:
    """GLM variance function `V(mu)` for exponential dispersion families."""
    fam = normalize_family(family)
    is_scalar = np.ndim(mu) == 0
    arr = np.asarray(mu, dtype=np.float64)
    if fam == "gaussian":
        out = np.ones_like(arr)
    elif fam == "binomial":
        out = np.maximum(arr * (1.0 - arr), 1e-15)
    elif fam == "poisson":
        out = np.maximum(arr, 1e-15)
    elif fam == "gamma":
        out = np.maximum(arr * arr, 1e-15)
    elif fam == "inverse_gaussian":
        out = np.maximum(arr**3, 1e-15)
    else:
        raise ValueError(f"Unsupported family '{family}'.")
    return float(out) if is_scalar else out


def unit_deviance(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted per-observation deviance contributions `w_i * d(y_i, mu_i) >= 0` (matching R `dev.resids`)."""
    fam = normalize_family(family)
    ya = np.asarray(y, dtype=np.float64)
    ma = np.asarray(mu, dtype=np.float64)
    w = np.ones_like(ya) if weights is None else np.asarray(weights, dtype=np.float64)
    if fam == "gaussian":
        return w * ((ya - ma) ** 2)
    if fam == "binomial":
        mc = np.clip(ma, 1e-15, 1.0 - 1e-15)
        t1 = np.where(ya > 0.0, ya * np.log(np.maximum(ya, 1e-15) / mc), 0.0)
        t0 = np.where(ya < 1.0, (1.0 - ya) * np.log(np.maximum(1.0 - ya, 1e-15) / (1.0 - mc)), 0.0)
        return 2.0 * w * np.maximum(t1 + t0, 0.0)
    if fam == "poisson":
        mc = np.maximum(ma, 1e-15)
        t = np.where(ya > 0.0, ya * np.log(np.maximum(ya, 1e-15) / mc), 0.0)
        return 2.0 * w * np.maximum(t - (ya - mc), 0.0)
    if fam == "gamma":
        mc = np.maximum(ma, 1e-15)
        yc = np.maximum(ya, 1e-15)
        return 2.0 * w * np.maximum(-np.log(yc / mc) + (yc - mc) / mc, 0.0)
    if fam == "inverse_gaussian":
        mc = np.maximum(ma, 1e-15)
        yc = np.maximum(ya, 1e-15)
        return w * ((yc - mc) ** 2) / (yc * (mc * mc))
    raise ValueError(f"Unsupported family '{family}'.")


def deviance_resid(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Signed deviance residuals `sign(y - mu) * sqrt(w_i * d(y_i, mu_i))` matching R `residuals.glm(..., 'deviance')`."""
    ya = np.asarray(y, dtype=np.float64)
    ma = np.asarray(mu, dtype=np.float64)
    dev_i = unit_deviance(family, ya, ma, weights=weights)
    return np.sign(ya - ma) * np.sqrt(np.maximum(dev_i, 0.0))


def _valid_eta(family: GlmFamily, link: GlmLink, eta: np.ndarray) -> bool:
    if not bool(np.all(np.isfinite(eta))):
        return False
    if link in ("1/mu^2", "sqrt"):
        return bool(np.all(eta > 0.0))
    if link == "inverse":
        if family in ("gamma", "inverse_gaussian"):
            return bool(np.all(eta > 0.0))
        return bool(np.all(np.abs(eta) > 1e-12))
    return True


def _valid_mu(family: GlmFamily, mu: np.ndarray) -> bool:
    if not bool(np.all(np.isfinite(mu))):
        return False
    if family == "binomial":
        return bool(np.all((mu > 0.0) & (mu < 1.0)))
    if family in ("poisson", "gamma", "inverse_gaussian"):
        return bool(np.all(mu > 0.0))
    return True


def _glm_loglik_aic_bic(
    family: GlmFamily,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    dev: float,
    rank: int,
    n_obs: int,
    *,
    y_scale: float = 1.0,
) -> tuple[float, float, float]:
    w_sum = float(np.sum(w))
    if family == "gaussian":
        log_dev = math.log(max(dev, 1e-300)) + 2.0 * math.log(y_scale)
        w_pos = w[w > 0.0]
        sum_log_w = float(np.sum(np.log(w_pos))) if w_pos.size > 0 else 0.0
        ll = 0.5 * (sum_log_w - n_obs * (math.log(2.0 * math.pi) + 1.0 - math.log(max(n_obs, 1)) + log_dev))
        k_ll = rank + 1
    elif family == "binomial":
        mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
        is_integer_trials = bool(np.all(np.abs(w - np.round(w)) < 1e-9)) and bool(
            np.all(np.abs(y * w - np.round(y * w)) < 1e-9)
        )
        if is_integer_trials and bool(np.any(w > 1.0)):
            m_trials = np.round(w)
            k_succ = np.round(y * m_trials)
            const = (
                special.gammaln(m_trials + 1.0)
                - special.gammaln(k_succ + 1.0)
                - special.gammaln(m_trials - k_succ + 1.0)
            )
            ll = float(np.sum(const + k_succ * np.log(mc) + (m_trials - k_succ) * np.log(1.0 - mc)))
        else:
            ll = float(np.sum(w * (y * np.log(mc) + (1.0 - y) * np.log(1.0 - mc))))
        k_ll = rank
    elif family == "poisson":
        mc = np.maximum(mu, 1e-15)
        ll = float(np.sum(w * (y * np.log(mc) - mc - special.gammaln(y + 1.0))))
        k_ll = rank
    elif family == "gamma":
        disp_mle = max(dev / max(w_sum, 1e-12), 1e-12)
        a = 1.0 / disp_mle
        ll = float(
            np.sum(w * stats.gamma.logpdf(np.maximum(y, 1e-15), a=a, scale=np.maximum(mu, 1e-15) * disp_mle))
        )
        k_ll = rank + 1
    elif family == "inverse_gaussian":
        neg_2ll = w_sum * (
            math.log(max(dev / max(w_sum, 1e-12), 1e-30) * 2.0 * math.pi) + 1.0
        ) + 3.0 * float(np.sum(w * np.log(np.maximum(y, 1e-15))))
        ll = -0.5 * neg_2ll
        k_ll = rank + 1
    else:
        return (math.nan, math.nan, math.nan)
    aic = -2.0 * ll + 2.0 * k_ll
    bic = -2.0 * ll + math.log(max(n_obs, 1)) * k_ll
    return (float(ll), float(aic), float(bic))


# ── Damped IRLS GLM Solver (`stats::glm.fit` parity) ─────────────────────────


@dataclass
class GlmIrlsResult:
    coef: np.ndarray
    cov: np.ndarray
    se: np.ndarray
    fitted: np.ndarray
    eta: np.ndarray
    deviance: float
    null_deviance: float
    loglik: float
    aic: float
    bic: float
    df_resid: int
    n_iter: int
    converged: bool
    separated: bool
    df_null: int = 0
    dispersion: float = 1.0
    rank: int = 0
    keep_idx: list[int] | None = None
    family: str = "binomial"
    link: str = "logit"


def _detect_intercept(X: np.ndarray) -> bool:
    if X.shape[1] == 0 or X.shape[0] == 0:
        return False
    for j in range(X.shape[1]):
        col = X[:, j]
        if float(np.ptp(col)) == 0.0 and float(col[0]) != 0.0:
            return True
    return False


def fit_glm_irls(
    X: np.ndarray,
    y: np.ndarray | Sequence[float],
    family: str = "binomial",
    link: str | None = None,
    weights: np.ndarray | Sequence[float] | None = None,
    offset: np.ndarray | Sequence[float] | None = None,
    max_iter: int = 50,
    tol: float = 1e-10,
    *,
    has_intercept: bool | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> GlmIrlsResult:
    """Fit a Generalized Linear Model via damped IRLS matching R `stats::glm.fit`."""
    fam = normalize_family(family)
    lk = default_link(fam) if link is None else normalize_link(link)

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n, p = X_arr.shape
    if y_arr.size != n:
        raise ValueError(f"X has {n} rows but y has length {y_arr.size}.")
    if n == 0:
        raise ValueError("Cannot fit GLM on empty data.")

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    off = np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64).ravel()
    if w.size != n or off.size != n:
        raise ValueError("weights and offset must have length n.")
    if bool(np.any(w < 0.0)) or not bool(np.all(np.isfinite(w))):
        raise ValueError("weights must be finite and non-negative.")

    if fam == "binomial" and not bool(np.all((y_arr >= 0.0) & (y_arr <= 1.0))):
        raise ValueError("Binomial GLM requires y values in [0, 1].")
    if fam == "poisson" and not bool(np.all(y_arr >= 0.0)):
        raise ValueError("Poisson GLM requires non-negative y values.")
    if fam in ("gamma", "inverse_gaussian") and not bool(np.all(y_arr > 0.0)):
        raise ValueError(f"{fam} GLM requires strictly positive y values.")

    intercept_flag = _detect_intercept(X_arr) if has_intercept is None else bool(has_intercept)
    w_pos_mask = w > 0.0
    n_pos = int(np.sum(w_pos_mask))

    # Scale Gaussian identity y for extreme-scale safety
    y_scale = 1.0
    if fam == "gaussian" and lk == "identity":
        ymx = float(np.max(np.abs(y_arr)))
        if math.isfinite(ymx) and (ymx > 1e4 or (0.0 < ymx < 1e-4)):
            y_scale = ymx
    y_work = y_arr / y_scale if y_scale != 1.0 else y_arr
    off_work = off / y_scale if y_scale != 1.0 else off

    # Scale-invariant QR column rank selection
    if p > 0:
        col_scales = np.max(np.abs(X_arr), axis=0)
        col_scales = np.where((col_scales > 0.0) & np.isfinite(col_scales), col_scales, 1.0)
        Xs = X_arr / col_scales[None, :]
        keep_idx = qr_independent_cols(Xs * np.sqrt(w)[:, None], tol=1e-7)
    else:
        col_scales = np.empty(0, dtype=np.float64)
        Xs = X_arr
        keep_idx = []

    rank = len(keep_idx)
    cs_act = col_scales[keep_idx] if rank > 0 else np.empty(0, dtype=np.float64)
    Xa = Xs[:, keep_idx] if rank > 0 else np.empty((n, 0), dtype=np.float64)

    # Null deviance (matching R stats::glm.fit)
    w_sum = float(np.sum(w))
    if intercept_flag and w_sum > 0.0:
        if bool(np.all(off_work == 0.0)):
            y_bar = float(np.sum(w * y_work) / w_sum)
            if fam == "binomial":
                y_bar = min(max(y_bar, 1e-15), 1.0 - 1e-15)
            elif fam in ("poisson", "gamma", "inverse_gaussian"):
                y_bar = max(y_bar, 1e-15)
            mu_null = np.full(n, y_bar, dtype=np.float64)
            null_dev_s = float(np.sum(unit_deviance(fam, y_work, mu_null, w)))
        else:
            null_fit = fit_glm_irls(
                np.ones((n, 1), dtype=np.float64),
                y_work,
                family=fam,
                link=lk,
                weights=w,
                offset=off_work,
                max_iter=max_iter,
                tol=tol,
                has_intercept=False,
            )
            null_dev_s = null_fit.deviance
        df_null = max(n_pos - 1, 0)
    else:
        mu_null = np.asarray(link_inv(lk, off_work), dtype=np.float64)
        null_dev_s = float(np.sum(unit_deviance(fam, y_work, mu_null, w)))
        df_null = n_pos

    is_binary_binom = (
        fam == "binomial"
        and bool(np.all((y_work[w_pos_mask] == 0.0) | (y_work[w_pos_mask] == 1.0)))
    )

    separated = False
    n_iter = 0
    converged = False

    if rank == 0:
        eta_s = off_work.copy()
        mu_s = np.asarray(link_inv(lk, eta_s), dtype=np.float64)
        dev_s = float(np.sum(unit_deviance(fam, y_work, mu_s, w)))
        beta_a_s = np.empty(0, dtype=np.float64)
        xtwx_inv_s = np.empty((0, 0), dtype=np.float64)
        converged = True
    elif fam == "gaussian" and lk == "identity":
        sq_w = np.sqrt(w)
        Q_n, R_n = np.linalg.qr(Xa * sq_w[:, None], mode="reduced")
        rhs_y = (y_work - off_work) * sq_w
        beta_a_s = np.linalg.solve(R_n, Q_n.T @ rhs_y)
        eta_s = Xa @ beta_a_s + off_work
        mu_s = eta_s
        dev_s = float(np.sum(w * ((y_work - mu_s) ** 2)))
        try:
            r_inv = np.linalg.inv(R_n)
            xtwx_inv_s = r_inv @ r_inv.T
        except np.linalg.LinAlgError:
            xtwx_inv_s = np.linalg.pinv((Xa.T * w) @ Xa)
        n_iter = 1
        converged = True
    else:
        # Family initialization matching R `family$initialize`
        if fam == "binomial":
            mu_s = (w * y_work + 0.5) / (w + 1.0)
        elif fam == "poisson":
            mu_s = y_work + 0.1
        elif fam in ("gamma", "inverse_gaussian"):
            mu_s = np.maximum(y_work, 1e-4)
        else:
            mu_s = y_work.copy()
            if lk == "log":
                mu_s = np.maximum(mu_s, 1e-4)
            elif lk == "sqrt":
                mu_s = np.maximum(mu_s, 1e-4)
            elif lk in ("inverse", "1/mu^2"):
                mu_s = np.where(np.abs(mu_s) > 1e-4, mu_s, 1e-4)

        eta_s = np.asarray(link_fun(lk, mu_s), dtype=np.float64)
        if not _valid_eta(fam, lk, eta_s) or not _valid_mu(fam, np.asarray(link_inv(lk, eta_s))):
            mu_fb = np.full(n, max(float(np.mean(y_work)), 1e-4), dtype=np.float64)
            if fam == "binomial":
                mu_fb = np.clip(mu_fb, 1e-4, 1.0 - 1e-4)
            eta_s = np.asarray(link_fun(lk, mu_fb), dtype=np.float64)
            mu_s = np.asarray(link_inv(lk, eta_s), dtype=np.float64)

        beta_a_s = np.zeros(rank, dtype=np.float64)
        dev_old = float(np.sum(unit_deviance(fam, y_work, mu_s, w)))

        for it in range(max_iter):
            if check_cancelled is not None:
                check_cancelled()
            n_iter = it + 1
            v_mu = np.asarray(variance_fun(fam, mu_s), dtype=np.float64)
            dmu = np.asarray(dmu_deta(lk, eta_s, mu_s), dtype=np.float64)
            wt = w * np.maximum((dmu * dmu) / v_mu, 1e-14)
            z_resp = (eta_s - off_work) + (y_work - mu_s) / dmu
            sq_w = np.sqrt(wt)
            try:
                beta_new, *_ = np.linalg.lstsq(Xa * sq_w[:, None], z_resp * sq_w, rcond=None)
            except np.linalg.LinAlgError:
                break

            if not bool(np.all(np.isfinite(beta_new))):
                break

            step = beta_new - beta_a_s
            step_scale = 1.0
            accepted = False
            rel = math.inf
            for _halve in range(25):
                cand = beta_a_s + step_scale * step
                eta_c = Xa @ cand + off_work
                if _valid_eta(fam, lk, eta_c):
                    mu_c = np.asarray(link_inv(lk, eta_c), dtype=np.float64)
                    if _valid_mu(fam, mu_c):
                        dev_c = float(np.sum(unit_deviance(fam, y_work, mu_c, w)))
                        if math.isfinite(dev_c) and (
                            it == 0
                            or dev_c <= dev_old + 1e-7
                            or float(np.max(np.abs(step_scale * step))) < tol
                        ):
                            beta_a_s = cand
                            eta_s = eta_c
                            mu_s = mu_c
                            rel = abs(dev_c - dev_old) / (0.1 + abs(dev_c))
                            dev_old = dev_c
                            accepted = True
                            break
                step_scale *= 0.5

            if not accepted:
                break

            if is_binary_binom:
                margin = (2.0 * y_work[w_pos_mask] - 1.0) * eta_s[w_pos_mask]
                if bool(np.all(margin > 0.0)) and (
                    float(np.max(np.abs(beta_a_s))) > 15.0 or float(np.max(np.abs(eta_s[w_pos_mask]))) > 18.0
                ):
                    separated = True
                    break

            if step_scale == 1.0 and rel < tol and float(np.max(np.abs(step))) < max(tol * 10.0, 1e-8):
                converged = True
                break

        eta_s = Xa @ beta_a_s + off_work
        mu_s = np.asarray(link_inv(lk, eta_s), dtype=np.float64)
        dev_s = float(np.sum(unit_deviance(fam, y_work, mu_s, w)))

        if is_binary_binom and not separated:
            margin = (2.0 * y_work[w_pos_mask] - 1.0) * eta_s[w_pos_mask]
            if bool(np.all(margin > 0.0)):
                separated = True

        v_mu = np.asarray(variance_fun(fam, mu_s), dtype=np.float64)
        dmu = np.asarray(dmu_deta(lk, eta_s, mu_s), dtype=np.float64)
        wt = w * np.maximum((dmu * dmu) / v_mu, 1e-14)
        _, R_f = np.linalg.qr(Xa * np.sqrt(wt)[:, None], mode="reduced")
        try:
            r_inv = np.linalg.inv(R_f)
            xtwx_inv_s = r_inv @ r_inv.T
        except np.linalg.LinAlgError:
            xtwx_inv_s = np.linalg.pinv((Xa.T * wt) @ Xa)

    df_resid = max(n_pos - rank, 0)
    if fam in ("binomial", "poisson"):
        dispersion_s = 1.0
    elif df_resid > 0:
        v_mu_f = np.asarray(variance_fun(fam, mu_s), dtype=np.float64)
        pearson_chi2 = float(np.sum(w * ((y_work - mu_s) ** 2) / v_mu_f))
        dispersion_s = pearson_chi2 / float(df_resid)
    else:
        dispersion_s = math.nan

    vcov_a_s = (
        0.5 * (xtwx_inv_s + xtwx_inv_s.T) * dispersion_s
        if (rank > 0 and math.isfinite(dispersion_s))
        else np.full((rank, rank), math.nan, dtype=np.float64)
    )

    # Rescale outputs back to original units
    beta_full = np.full(p, math.nan, dtype=np.float64)
    cov_full = np.full((p, p), math.nan, dtype=np.float64)
    se_full = np.full(p, math.nan, dtype=np.float64)
    if rank > 0:
        scale_vec = y_scale / cs_act
        beta_a = beta_a_s * scale_vec
        cov_a = vcov_a_s * np.outer(scale_vec, scale_vec)
        cov_a = 0.5 * (cov_a + cov_a.T)
        se_a = np.sqrt(np.maximum(np.diag(cov_a), 0.0))
        for a_i, col_i in enumerate(keep_idx):
            beta_full[col_i] = beta_a[a_i]
            se_full[col_i] = se_a[a_i]
            for a_j, col_j in enumerate(keep_idx):
                cov_full[col_i, col_j] = cov_a[a_i, a_j]

    fitted = mu_s * y_scale
    eta_out = eta_s * y_scale if (fam == "gaussian" and lk == "identity") else eta_s
    deviance = dev_s * (y_scale * y_scale)
    null_deviance = null_dev_s * (y_scale * y_scale)
    dispersion = dispersion_s * (y_scale * y_scale)

    loglik, aic, bic = _glm_loglik_aic_bic(
        fam, y_work, mu_s, w, dev_s, rank, n_pos, y_scale=y_scale
    )

    return GlmIrlsResult(
        coef=beta_full,
        cov=cov_full,
        se=se_full,
        fitted=fitted,
        eta=eta_out,
        deviance=float(deviance),
        null_deviance=float(null_deviance),
        loglik=loglik,
        aic=aic,
        bic=bic,
        df_resid=df_resid,
        n_iter=n_iter,
        converged=bool(converged and not separated),
        separated=separated,
        df_null=df_null,
        dispersion=float(dispersion),
        rank=rank,
        keep_idx=keep_idx,
        family=fam,
        link=lk,
    )


# ── Exact Ordinal Cumulative-Link MLE (`MASS::polr` parity) ──────────────────


@dataclass
class PolrResult:
    coef: np.ndarray  # (k,)
    thresholds: np.ndarray  # (n_levels - 1,) strictly increasing
    params: np.ndarray  # [coef, thresholds], length (k + n_levels - 1)
    cov: np.ndarray  # inverse observed Fisher information H^{-1}
    se: np.ndarray  # sqrt(diag(cov))
    loglik: float
    deviance: float
    aic: float
    converged: bool
    link: str = "logit"
    n_iter: int = 0


def _polr_cdf_pdf_dpdf(
    z: np.ndarray,
    link: Literal["logit", "probit", "cloglog", "cauchit"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact `(F(z), f(z), f'(z))` for cumulative-link ordinal regression."""
    if link == "logit":
        s = special.expit(z)
        f = s * (1.0 - s)
        fp = f * (1.0 - 2.0 * s)
        return s, f, fp
    if link == "probit":
        s = stats.norm.cdf(z)
        f = stats.norm.pdf(z)
        fp = -z * f
        return s, f, fp
    if link == "cloglog":
        zc = np.clip(z, -40.0, 30.0)
        ez = np.exp(zc)
        s = -np.expm1(-ez)
        f = np.exp(zc - ez)
        fp = f * (1.0 - ez)
        return s, f, fp
    if link == "cauchit":
        s = 0.5 + np.arctan(z) / math.pi
        inv_d = 1.0 / (1.0 + z * z)
        f = inv_d / math.pi
        fp = -2.0 * z * f * inv_d
        return s, f, fp
    raise ValueError(f"Unsupported polr link '{link}'.")


def _polr_nll_grad_hess(
    x_mat: np.ndarray,
    y_idx: np.ndarray,
    beta: np.ndarray,
    zeta: np.ndarray,
    n_cats: int,
    link: Literal["logit", "probit", "cloglog", "cauchit"],
    w: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact negative log-likelihood, gradient, and observed Hessian for `MASS::polr`."""
    n, k = x_mat.shape
    q = n_cats - 1
    dim = k + q

    eta = x_mat @ beta if k > 0 else np.zeros(n, dtype=np.float64)
    hi_mask = y_idx < q
    lo_mask = y_idx > 0

    f_hi = np.ones(n, dtype=np.float64)
    pdf_hi = np.zeros(n, dtype=np.float64)
    d2_hi = np.zeros(n, dtype=np.float64)
    if bool(np.any(hi_mask)):
        z_hi = zeta[y_idx[hi_mask]] - eta[hi_mask]
        s_hi, p_hi, dp_hi = _polr_cdf_pdf_dpdf(z_hi, link)
        f_hi[hi_mask] = s_hi
        pdf_hi[hi_mask] = p_hi
        d2_hi[hi_mask] = dp_hi

    f_lo = np.zeros(n, dtype=np.float64)
    pdf_lo = np.zeros(n, dtype=np.float64)
    d2_lo = np.zeros(n, dtype=np.float64)
    if bool(np.any(lo_mask)):
        z_lo = zeta[y_idx[lo_mask] - 1] - eta[lo_mask]
        s_lo, p_lo, dp_lo = _polr_cdf_pdf_dpdf(z_lo, link)
        f_lo[lo_mask] = s_lo
        pdf_lo[lo_mask] = p_lo
        d2_lo[lo_mask] = dp_lo

    prob = f_hi - f_lo
    if bool(np.any(prob[w > 0.0] <= 1e-300)):
        return math.inf, np.zeros(dim, dtype=np.float64), np.eye(dim, dtype=np.float64)

    nll = float(-np.sum(w * np.log(prob)))
    inv_p = w / prob
    inv_p2 = w / (prob * prob)

    g_eta = (pdf_hi - pdf_lo) * inv_p
    grad = np.zeros(dim, dtype=np.float64)
    if k > 0:
        grad[:k] = x_mat.T @ g_eta

    g_hi = -pdf_hi * inv_p
    g_lo = pdf_lo * inv_p
    for j in range(q):
        m_hi = y_idx == j
        m_lo = y_idx == (j + 1)
        grad[k + j] = float(np.sum(g_hi[m_hi]) + np.sum(g_lo[m_lo]))

    hess = np.zeros((dim, dim), dtype=np.float64)
    dp_eta = -(pdf_hi - pdf_lo)
    h_eta_eta = dp_eta * dp_eta * inv_p2 - (d2_hi - d2_lo) * inv_p
    if k > 0:
        hess[:k, :k] = x_mat.T @ (x_mat * h_eta_eta[:, None])

    for j in range(q):
        m_hi = y_idx == j
        m_lo = y_idx == (j + 1)

        val_jj = 0.0
        if bool(np.any(m_hi)):
            val_jj += float(np.sum(pdf_hi[m_hi] ** 2 * inv_p2[m_hi] - d2_hi[m_hi] * inv_p[m_hi]))
        if bool(np.any(m_lo)):
            val_jj += float(np.sum(pdf_lo[m_lo] ** 2 * inv_p2[m_lo] + d2_lo[m_lo] * inv_p[m_lo]))
        hess[k + j, k + j] = val_jj

        if j > 0 and bool(np.any(m_hi)):
            val_off = float(np.sum(-pdf_hi[m_hi] * pdf_lo[m_hi] * inv_p2[m_hi]))
            hess[k + j, k + j - 1] = val_off
            hess[k + j - 1, k + j] = val_off

        if k > 0:
            w_bz = np.zeros(n, dtype=np.float64)
            if bool(np.any(m_hi)):
                w_bz[m_hi] = (
                    dp_eta[m_hi] * pdf_hi[m_hi] * inv_p2[m_hi] + d2_hi[m_hi] * inv_p[m_hi]
                )
            if bool(np.any(m_lo)):
                w_bz[m_lo] = (
                    -dp_eta[m_lo] * pdf_lo[m_lo] * inv_p2[m_lo] - d2_lo[m_lo] * inv_p[m_lo]
                )
            bz_vec = x_mat.T @ w_bz
            hess[:k, k + j] = bz_vec
            hess[k + j, :k] = bz_vec

    hess = 0.5 * (hess + hess.T)
    return nll, grad, hess


def fit_polr(
    X: np.ndarray,
    y_codes: np.ndarray | Sequence[int],
    n_levels: int,
    link: str = "logit",
    weights: np.ndarray | Sequence[float] | None = None,
    max_iter: int = 200,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> PolrResult:
    """Fit ordinal cumulative-link regression matching R `MASS::polr(..., Hess=TRUE)` to `< 1e-9`.

    Model: `P(Y <= j | x) = F(zeta_j - x @ beta)` for `j = 0 .. n_levels - 2` (`zeta_0 < ... < zeta_{q-1}`).
    `X` must NOT contain an intercept column (intercepts are parameterized via `thresholds`).
    """
    lk = normalize_link(link)
    if lk not in ("logit", "probit", "cloglog", "cauchit"):
        raise ValueError(f"fit_polr supports link in ('logit', 'probit', 'cloglog', 'cauchit'), got '{link}'.")
    polr_link: Literal["logit", "probit", "cloglog", "cauchit"] = lk  # type: ignore[assignment]

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_idx = np.asarray(y_codes, dtype=np.int64).ravel()
    n, k = X_arr.shape
    n_cats = int(n_levels)
    q = n_cats - 1

    if y_idx.size != n:
        raise ValueError(f"X has {n} rows but y_codes has length {y_idx.size}.")
    if n_cats < 2:
        raise ValueError("Ordinal regression requires at least 2 ordered outcome levels.")
    if bool(np.any((y_idx < 0) | (y_idx >= n_cats))):
        raise ValueError(f"y_codes must contain integers in 0..{n_cats - 1}.")
    if n <= k + q:
        raise ValueError(
            f"Ordered regression requires more observations than parameters (N={n}, K+Q={k + q})."
        )

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w.size != n or bool(np.any(w < 0.0)) or not bool(np.all(np.isfinite(w))):
        raise ValueError("weights must be finite non-negative numbers of length n.")

    if k > 0:
        col_scales = np.max(np.abs(X_arr), axis=0)
        if bool(np.any(col_scales <= 0.0)) or not bool(np.all(np.isfinite(col_scales))):
            raise ValueError("Predictor design matrix contains zero or non-finite column in fit_polr.")
        Xs = X_arr / col_scales[None, :]
        if np.linalg.matrix_rank(Xs) < k:
            raise ValueError("Predictor design matrix is rank-deficient in ordered regression.")
    else:
        col_scales = np.empty(0, dtype=np.float64)
        Xs = X_arr

    # Weighted empirical cumulative probabilities for initialization
    counts = np.bincount(y_idx, weights=w, minlength=n_cats).astype(np.float64)
    if bool(np.any(counts <= 0.0)):
        raise ValueError("All ordered outcome levels must have positive total weight.")
    cum_p = np.cumsum(counts[:-1]) / float(np.sum(counts))
    cum_p = np.clip(cum_p, 1e-4, 1.0 - 1e-4)
    zeta_init = np.asarray(link_fun(polr_link, cum_p), dtype=np.float64)

    tau_init = np.empty(q, dtype=np.float64)
    tau_init[0] = zeta_init[0]
    if q > 1:
        tau_init[1:] = np.log(np.maximum(np.diff(zeta_init), 1e-3))
    u0 = np.concatenate([np.zeros(k, dtype=np.float64), tau_init])

    def _u_to_bz(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = u[:k]
        tau = u[k:]
        z = np.empty(q, dtype=np.float64)
        z[0] = tau[0]
        if q > 1:
            z[1:] = z[0] + np.cumsum(np.exp(np.clip(tau[1:], -30.0, 30.0)))
        return b, z

    def _obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        b, z = _u_to_bz(u)
        nll_v, grad_bz, _ = _polr_nll_grad_hess(Xs, y_idx, b, z, n_cats, polr_link, w)
        if not math.isfinite(nll_v):
            return 1e30, np.zeros_like(u)
        grad_u = np.empty_like(u)
        if k > 0:
            grad_u[:k] = grad_bz[:k]
        g_z = grad_bz[k:]
        rev_cumsum = np.cumsum(g_z[::-1])[::-1]
        grad_u[k] = rev_cumsum[0]
        if q > 1:
            grad_u[k + 1 :] = np.exp(np.clip(u[k + 1 :], -30.0, 30.0)) * rev_cumsum[1:]
        return nll_v, grad_u

    opt = optimize.minimize(
        _obj_and_grad,
        u0,
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": int(max_iter)},
    )
    beta_s, zeta = _u_to_bz(opt.x)
    total_iters = int(getattr(opt, "nit", 0))

    # Exact damped Newton-Raphson polish in (beta_s, zeta) coordinates for < 1e-11 precision
    nll, grad, hess = _polr_nll_grad_hess(Xs, y_idx, beta_s, zeta, n_cats, polr_link, w)
    for _ in range(35):
        if check_cancelled is not None:
            check_cancelled()
        if float(np.max(np.abs(grad))) < 1e-11:
            break
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        total_iters += 1
        alpha = 1.0
        for _ls in range(25):
            cand_b = beta_s - alpha * step[:k]
            cand_z = zeta - alpha * step[k:]
            if q > 1 and bool(np.any(np.diff(cand_z) <= 1e-12)):
                alpha *= 0.5
                continue
            cand_nll, cand_g, cand_h = _polr_nll_grad_hess(
                Xs, y_idx, cand_b, cand_z, n_cats, polr_link, w
            )
            if math.isfinite(cand_nll) and cand_nll <= nll + 1e-12:
                beta_s, zeta = cand_b, cand_z
                nll, grad, hess = cand_nll, cand_g, cand_h
                break
            alpha *= 0.5
        else:
            break

    converged = bool(math.isfinite(nll) and float(np.max(np.abs(grad))) <= 1e-4)

    # Unscale beta and Hessian back to original predictor units
    scale_full = np.concatenate([1.0 / col_scales, np.ones(q, dtype=np.float64)]) if k > 0 else np.ones(q, dtype=np.float64)
    beta = beta_s / col_scales if k > 0 else beta_s

    try:
        cov_s = np.linalg.inv(hess)
        cov = cov_s * np.outer(scale_full, scale_full)
        cov = 0.5 * (cov + cov.T)
        if float(np.min(np.linalg.eigvalsh(cov))) <= 0.0:
            converged = False
    except np.linalg.LinAlgError:
        cov = np.full((k + q, k + q), math.nan, dtype=np.float64)
        converged = False

    se = np.sqrt(np.maximum(np.diag(cov), 0.0)) if bool(np.all(np.isfinite(np.diag(cov)))) else np.full(k + q, math.nan)
    params = np.concatenate([beta, zeta])
    loglik = -float(nll)
    deviance = 2.0 * float(nll)
    aic = deviance + 2.0 * (k + q)

    return PolrResult(
        coef=beta,
        thresholds=zeta,
        params=params,
        cov=cov,
        se=se,
        loglik=loglik,
        deviance=deviance,
        aic=aic,
        converged=converged,
        link=polr_link,
        n_iter=total_iters,
    )
