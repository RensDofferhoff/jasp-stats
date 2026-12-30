"""Unit tests for `jasp_stats.timeseries` and `jasp_stats.prophet`."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

import jasp_stats as js
from jasp_stats import prophet, timeseries


# ── Time Series: Smoothers, ACF/PACF, Interpolation, Complete Series ─────────


def test_loess_and_fit_smoother_1d() -> None:
    rng = np.random.default_rng(123)
    x = np.linspace(0.0, 10.0, 60)
    y = np.sin(0.6 * x) + 0.1 * rng.normal(size=60)

    y_hat, se_hat, df_eff = timeseries.loess_1d(x, y, x, span=0.5)
    assert y_hat.shape == x.shape and se_hat.shape == x.shape
    assert df_eff > 1.0
    assert float(np.sqrt(np.mean((y_hat - np.sin(0.6 * x)) ** 2))) < 0.15

    # Extreme scale invariance in both x and y
    yh_sc, se_sc, df_sc = timeseries.loess_1d(x * 1e120, y * 1e-120, x * 1e120, span=0.5)
    assert yh_sc == pytest.approx(y_hat * 1e-120, rel=1e-10)
    assert se_sc == pytest.approx(se_hat * 1e-120, rel=1e-10)
    assert df_sc == pytest.approx(df_eff, rel=1e-10)

    for method in ("loess", "lm", "quadratic", "cubic"):
        res = timeseries.fit_smoother_1d(x, y, method=method, n_grid=40)
        assert res is not None
        xg, yh, lo, hi = res
        assert len(xg) == 40
        assert bool(np.all(lo <= yh + 1e-12)) and bool(np.all(yh <= hi + 1e-12))
    assert timeseries.fit_smoother_1d(x, y, method="none") is None
    assert timeseries.fit_smoother_1d([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


def test_acf_pacf_bartlett_r_parity() -> None:
    # Exact R stats::acf / stats::pacf reference values
    ts_y = np.array([1.2, 2.3, 1.9, 3.1, 2.8, 4.0, 3.5, 4.8, 5.1, 4.6, 5.9, 6.2])
    r_acf_ref = [1.0, 0.622992028202, 0.479489644674, 0.266704722990, 0.100849256900, -0.143602531747]
    r_pacf_ref = [0.622992028202, 0.149327381478, -0.134455888499, -0.115507875172, -0.271171633490]

    lags, acf_v = timeseries.compute_sample_acf(ts_y, 5)
    p_lags, pacf_v = timeseries.compute_sample_pacf(ts_y, 5)
    assert lags.tolist() == [0, 1, 2, 3, 4, 5]
    assert p_lags.tolist() == [1, 2, 3, 4, 5]
    assert acf_v.tolist() == pytest.approx(r_acf_ref, abs=1e-11)
    assert pacf_v.tolist() == pytest.approx(r_pacf_ref, abs=1e-11)

    # Scale invariance on 1e180 & 1e-180
    _, acf_hi = timeseries.compute_sample_acf(ts_y * 1e180, 5)
    _, pacf_lo = timeseries.compute_sample_pacf(ts_y * 1e-180, 5)
    assert acf_hi.tolist() == pytest.approx(r_acf_ref, abs=1e-11)
    assert pacf_lo.tolist() == pytest.approx(r_pacf_ref, abs=1e-11)

    # Bartlett bounds increase monotonically with lag
    bounds = timeseries.compute_acf_bartlett_bounds(acf_v[1:], len(ts_y), ci_level=0.95)
    assert len(bounds) == 5
    assert bounds[0] == pytest.approx(1.95996398454 / math.sqrt(len(ts_y)), rel=1e-6)
    assert bool(np.all(np.diff(bounds) >= 0.0))

    # Combined dict wrapper
    ap = timeseries.compute_acf_pacf(np.append(ts_y, np.nan), max_lag=5)
    assert ap["n_used"] == len(ts_y)
    assert ap["acf"] == pytest.approx(r_acf_ref, abs=1e-11)
    assert ap["pacf"] == pytest.approx(r_pacf_ref, abs=1e-11)


def test_na_interpolation_complete_series_and_lag_matrix() -> None:
    y = np.array([math.nan, 1.0, math.nan, 3.0, 4.0, math.nan, 9.0, math.nan])
    lin = timeseries.na_interpolation(y, option="linear")
    assert lin[0] == pytest.approx(1.0)  # LOCF/NOCB edge carry
    assert lin[2] == pytest.approx(2.0)
    assert lin[5] == pytest.approx(6.5)
    assert lin[7] == pytest.approx(9.0)

    spl = timeseries.na_interpolation(y, option="spline")
    sti = timeseries.na_interpolation(y, option="stine")
    assert bool(np.all(np.isfinite(spl))) and bool(np.all(np.isfinite(sti)))
    # Stineman preserves monotonicity on monotone data!
    assert bool(np.all(np.diff(sti) >= -1e-12))

    # complete_series policies
    s_in = np.array([1.0, 2.0, math.nan, 4.0, 5.0, 6.0, 7.0])
    c_lw = timeseries.complete_series(s_in, "listwise")
    assert c_lw["error"] is None and c_lw["indices"] == [0, 1, 3, 4, 5, 6] and c_lw["note"] is not None
    c_lg = timeseries.complete_series(s_in, "longest")
    assert c_lg["error"] is None and c_lg["indices"] == [3, 4, 5, 6] and c_lg["note"] is not None
    assert timeseries.complete_series([1.0, math.inf, 2.0])["error"] is not None
    assert timeseries.complete_series([3.0, 3.0, 3.0])["error"] is not None

    # lag_matrix
    mat, names = timeseries.lag_matrix([10.0, 20.0, 30.0, 40.0], 2)
    assert names == ["y_lag1", "y_lag2"]
    assert math.isnan(mat[0, 0]) and mat[1, 0] == 10.0 and mat[2, 1] == 10.0


# ── Unified Prophet Engine ───────────────────────────────────────────────────


def test_prophet_linear_logistic_mcmc_samples_and_cv() -> None:
    # 120 daily points with linear trend + weekly seasonality + regressor
    start_dt = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
    start_ep = (start_dt - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)).total_seconds()
    ds = prophet.make_period_steps(start_ep, 119, "days", include_start=True)
    assert len(ds) == 120

    # Leap-day year stepping works purely via stdlib datetime
    leap_ep = (dt.datetime(2024, 2, 29, tzinfo=dt.timezone.utc) - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)).total_seconds()
    yr_steps = prophet.make_period_steps(leap_ep, 2, "years", include_start=True)
    assert len(yr_steps) == 3 and yr_steps[1] > yr_steps[0]

    rng = np.random.default_rng(2025)
    t_days = np.arange(120, dtype=np.float64)
    reg_x = rng.normal(size=120)
    y = (
        10.0
        + 0.15 * t_days
        + 2.0 * np.sin(2.0 * math.pi * t_days / 7.0)
        + 1.5 * reg_x
        + rng.normal(scale=0.3, size=120)
    )

    # 1. MAP fit with auto_seasonalities + regressor (jasp-predictive-analytics style)
    auto_specs = prophet.auto_seasonalities(ds)
    assert any(s.name == "weekly" for s in auto_specs)
    map_fit = prophet.fit_prophet_map(
        ds,
        y,
        regressors=[prophet.RegressorSpec(name="x1")],
        regressor_values={"x1": reg_x},
        n_changepoints=5,
        auto_seasonalities=True,
    )
    assert map_fit.converged
    future_ds = prophet.make_period_steps(ds[-1], 10, "days")
    future_x = rng.normal(size=10)
    samples = prophet.predict_prophet_samples(
        map_fit, future_ds, regressor_values={"x1": future_x}, n_samples=100, seed=7
    )
    assert samples.shape == (10, 100)
    assert bool(np.all(np.isfinite(samples)))

    # 2. Full Prophet MAP with multiplicative seasonality + uncertainty + CV
    seas_mult = [prophet.SeasonalityConfig(name="weekly", period_days=7.0, fourier_order=3, mode="multiplicative")]
    m_full = prophet.fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        n_changepoints=5,
        seasonalities=seas_mult,
        regressors=[prophet.RegressorConfig(name="x1")],
        regressor_values={"x1": reg_x},
        estimation="map",
        uncertainty_samples=80,
        seed=1,
    )
    pred = prophet.predict_prophet(
        m_full,
        ds,
        regressor_values={"x1": reg_x},
        compute_uncertainty=True,
        return_samples=True,
        seed=1,
    )
    rmse_in = float(np.sqrt(np.mean((pred["yhat"] - y) ** 2)))
    assert rmse_in < 0.6
    assert pred["yhat_samples"].shape[0] == 120
    assert bool(np.all(pred["yhat_lower"] <= pred["yhat_upper"]))

    # Simulated historical forecasts (cross-validation + metrics)
    cv = prophet.cross_validation(m_full, horizon=10, unit="days", period=15, initial=60, seed=1)
    assert len(cv["yhat"]) > 0
    pm = prophet.performance_metrics(cv, unit="days", rolling_window=0.1)
    assert len(pm["rmse"]) > 0 and float(np.mean(pm["rmse"])) < 5.0

    # 3. Logistic growth with cap and floor
    cap = np.full(120, 40.0)
    floor = np.full(120, 2.0)
    y_log = floor + (cap - floor) / (1.0 + np.exp(-0.06 * (t_days - 55.0))) + rng.normal(scale=0.2, size=120)
    m_log = prophet.fit_prophet(
        ds_epochs=ds,
        y=y_log,
        growth="logistic",
        cap=cap,
        floor=floor,
        n_changepoints=3,
        estimation="map",
        uncertainty_samples=30,
    )
    pred_log = prophet.predict_prophet(m_log, ds, cap=cap, floor=floor, compute_uncertainty=True)
    assert float(np.sqrt(np.mean((pred_log["yhat"] - y_log) ** 2))) < 0.5
    assert bool(np.all(pred_log["trend"] >= 2.0)) and bool(np.all(pred_log["trend"] <= 40.0))

    # 4. Short 2-chain Betancourt NUTS MCMC + Vehtari R-hat/ESS diagnostics
    m_mcmc = prophet.fit_prophet(
        ds_epochs=ds[:40],
        y=10.0 + 0.2 * t_days[:40] + rng.normal(scale=0.3, size=40),
        n_changepoints=2,
        estimation="mcmc",
        mcmc_samples=30,
        n_chains=2,
        uncertainty_samples=40,
        seed=3,
    )
    assert m_mcmc.chains_k is not None and m_mcmc.chains_k.shape == (2, 15)
    summ = prophet.summarize_mcmc_parameter(m_mcmc.chains_k)
    assert math.isfinite(summ["mean"]) and summ["rhat"] >= 1.0 and summ["bulk_ess"] >= 1.0

    # Lazy access via top-level `jasp_stats`
    assert js.fit_prophet is prophet.fit_prophet
