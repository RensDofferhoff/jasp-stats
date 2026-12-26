"""Unit tests for the `jasp-stats` shared frequentist R-parity helper package."""

from __future__ import annotations

import math

import numpy as np
import pytest

import jasp_stats as js


def test_r_quantile_types_and_ordinal_and_bw_nrd0() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    # Exact R stats::quantile(1:10, c(0.25, 0.5, 0.75), type=t)
    assert js.r_quantile(x, [0.25, 0.5, 0.75], qtype=1).tolist() == [3.0, 5.0, 8.0]
    assert js.r_quantile(x, [0.25, 0.5, 0.75], qtype=2).tolist() == [3.0, 5.5, 8.0]
    assert js.r_quantile(x, [0.25, 0.5, 0.75], qtype=3).tolist() == [2.0, 5.0, 8.0]
    assert js.r_quantile(x, [0.25, 0.5, 0.75], qtype=6).tolist() == pytest.approx([2.75, 5.5, 8.25])
    assert js.r_quantile(x, [0.25, 0.5, 0.75], qtype=7).tolist() == pytest.approx([3.25, 5.5, 7.75])
    assert js.r_quantile_scalar(x, 0.5, qtype=7) == pytest.approx(5.5)

    # NaN dropped, invalid qtype rejected
    assert js.r_quantile([1.0, math.nan, 3.0], 0.5, qtype=7)[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        js.r_quantile(x, 0.5, qtype=10)

    # Ordinal quantile fallback (type 7 -> type 3, type 1 -> type 1)
    assert js.ordinal_quantile_type(1) == 1
    assert js.ordinal_quantile_type(7) == 3
    assert js.ordinal_quantile(np.array([1, 2, 3, 4]), ["Low", "Med", "High", "Top"], [0.5], qtype=7) == ["Med"]

    # R stats::bw.nrd0(1:10)
    sd = float(np.std(x, ddof=1))
    iqr_scale = (7.75 - 3.25) / 1.34
    expected_bw = 0.9 * min(sd, iqr_scale) * (10.0 ** (-0.2))
    assert js.bw_nrd0(x) == pytest.approx(expected_bw, rel=1e-12)


def test_normality_tests() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, 60)

    w, p = js.shapiro_wilk(x)
    assert 0.9 < w <= 1.0
    assert 0.05 < p <= 1.0

    # Strict rejects NaN, safe drops NaN
    x_nan = np.append(x, np.nan)
    assert math.isnan(js.shapiro_wilk(x_nan)[0])
    ws, ps = js.shapiro_wilk_safe(x_nan)
    assert ws == pytest.approx(w)
    assert ps == pytest.approx(p)

    # Constant or out-of-domain sample sizes -> NaN
    assert math.isnan(js.shapiro_wilk(np.array([2.0, 2.0, 2.0, 2.0]))[0])
    assert math.isnan(js.shapiro_wilk(np.array([1.0, 2.0]))[0])
    assert math.isnan(js.shapiro_wilk(np.arange(5001, dtype=float))[0])

    # Shapiro-Francia
    wf, pf = js.shapiro_francia(x)
    assert 0.9 < wf <= 1.0
    assert 0.05 < pf <= 1.0

    # Multivariate Shapiro & Royston
    mat = rng.normal(0.0, 1.0, size=(50, 3))
    mw, mp = js.multivariate_shapiro(mat)
    assert 0.9 < mw <= 1.0
    assert 0.0 <= mp <= 1.0
    rh, rp = js.royston_test(mat)
    assert rh >= 0.0
    assert 0.0 <= rp <= 1.0


def test_vovk_sellke_p_adjust_and_cis() -> None:
    assert js.vovk_sellke_mpr(0.5) == 1.0
    assert js.vovk_sellke_mpr(0.0) == float("inf")
    assert math.isnan(js.vovk_sellke_mpr(-0.1))
    assert js.vovk_sellke_mpr(0.01) == pytest.approx(1.0 / (-math.e * 0.01 * math.log(0.01)), rel=1e-12)

    pvals = np.array([0.01, 0.04, 0.03, 0.20])
    assert js.p_adjust(pvals, "bonferroni").tolist() == pytest.approx([0.04, 0.16, 0.12, 0.80])
    assert js.p_adjust(pvals, "holm").tolist() == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert js.p_adjust(pvals, "bh").tolist() == pytest.approx([0.04, 0.05333333333333334, 0.05333333333333334, 0.20])
    assert js.p_adjust(pvals, "hochberg").tolist() == pytest.approx([0.04, 0.08, 0.08, 0.20])
    assert js.p_adjust(pvals, "hommel").tolist() == pytest.approx([0.04, 0.08, 0.06, 0.20])

    # NaNs preserved in place
    p_nan = np.array([0.01, math.nan, 0.04])
    adj_nan = js.p_adjust(p_nan, "bonferroni")
    assert adj_nan[0] == pytest.approx(0.02)
    assert math.isnan(adj_nan[1])
    assert adj_nan[2] == pytest.approx(0.08)

    lo, hi = js.t_ci(1.0, 0.5, 20.0, 0.95)
    assert lo is not None and hi is not None and lo < 1.0 < hi
    zlo, zhi = js.z_ci(0.0, 1.0, 0.95)
    assert zlo == pytest.approx(-1.95996398454, rel=1e-6)
    assert zhi == pytest.approx(1.95996398454, rel=1e-6)


def test_effect_size_helpers() -> None:
    assert js.hedges_j(10.0) == pytest.approx(0.9227456, rel=1e-5)
    assert js.hedges_j(500.0) == pytest.approx(1.0 - 3.0 / (4.0 * 500.0 - 1.0), rel=1e-12)
    assert js.cohen_d_se_approx(0.5, 30) == pytest.approx(math.sqrt(1.0 / 30.0 + 0.25 / 60.0))
    assert js.cohen_d_se_approx(0.5, 20, 25) == pytest.approx(math.sqrt(45.0 / 500.0 + 0.25 / 90.0))

    d_lo, d_hi = js.noncentral_t_ci_for_d(2.5, 28.0, math.sqrt(2.0 / 30.0), 0.95)
    assert d_lo is not None and d_hi is not None
    assert d_lo < 2.5 * math.sqrt(2.0 / 30.0) < d_hi

    se, r_lo, r_hi = js.rank_biserial_se_and_ci(0.4, 20, 20, 0.95)
    assert se > 0.0 and r_lo is not None and r_hi is not None and r_lo < 0.4 < r_hi


@pytest.mark.parametrize("scale", [1e99, 1e200, 1e-100, 1e-200])
def test_extreme_scale_invariance_normality_and_bandwidth(scale: float) -> None:
    import warnings

    rng = np.random.default_rng(2026)
    x = rng.normal(size=50)
    mat = rng.normal(size=(50, 3))

    bw_ref = js.bw_nrd0(x)
    sw_ref = js.shapiro_wilk_safe(x)
    sf_ref = js.shapiro_francia(x)
    mv_ref = js.multivariate_shapiro(mat)
    roy_ref = js.royston_test(mat)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        bw = js.bw_nrd0(x * scale)
        sw = js.shapiro_wilk_safe(x * scale)
        sf = js.shapiro_francia(x * scale)
        mv = js.multivariate_shapiro(mat * scale)
        roy = js.royston_test(mat * scale)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert bw == pytest.approx(bw_ref * scale, rel=1e-11, abs=0.0)
    assert sw[0] == pytest.approx(sw_ref[0], rel=1e-11)
    assert sw[1] == pytest.approx(sw_ref[1], rel=1e-11)
    assert sf[0] == pytest.approx(sf_ref[0], rel=1e-11)
    assert sf[1] == pytest.approx(sf_ref[1], rel=1e-11)
    assert mv[0] == pytest.approx(mv_ref[0], rel=1e-11)
    assert mv[1] == pytest.approx(mv_ref[1], rel=1e-11)
    assert roy[0] == pytest.approx(roy_ref[0], rel=1e-11)
    assert roy[1] == pytest.approx(roy_ref[1], rel=1e-11)
