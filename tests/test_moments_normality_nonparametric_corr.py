"""Unit tests for `jasp_stats.moments`, expanded `normality`, `nonparametric`, and `correlations`."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats as sp_stats

import jasp_stats as js
from jasp_stats import correlations, moments, nonparametric, normality


# ── Moments ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scale", [1.0, 1e150, 1e200, 1e-150, 1e-200])
def test_moments_extreme_scale_invariance(scale: float) -> None:
    base = np.array([1.2, 2.7, 3.1, 4.9, 5.4, 6.8, 7.3], dtype=np.float64)
    y_base = np.array([2.1, 1.8, 4.2, 3.9, 6.1, 5.5, 8.0], dtype=np.float64)

    mu_ref = float(np.mean(base))
    sd_ref = float(np.std(base, ddof=1))
    cov_ref = float(np.cov(base, y_base, ddof=1)[0, 1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        mu = moments.safe_mean(base * scale)
        sd = moments.safe_std(base * scale, ddof=1)
        sd_pos = moments.safe_std(base * scale, 1)
        mu2, sd2 = moments.safe_mean_and_std(base * scale, 1)
        var_v = moments.safe_var(base * scale, ddof=1)
        cov_v = moments.safe_cov_pair(base * scale, y_base * scale, ddof=1)
        u, u_mu, u_sc = moments.safe_scale_vec(base * scale)

    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert mu == pytest.approx(mu_ref * scale, rel=1e-12)
    assert sd == pytest.approx(sd_ref * scale, rel=1e-12)
    assert sd_pos == pytest.approx(sd, rel=1e-15)
    assert mu2 == pytest.approx(mu, rel=1e-15)
    assert sd2 == pytest.approx(sd, rel=1e-15)
    assert u_mu == pytest.approx(mu, rel=1e-12)
    assert u_sc > 0.0 and float(np.max(np.abs(u))) == pytest.approx(1.0, rel=1e-12)
    if scale == 1.0:
        assert var_v == pytest.approx(sd_ref**2, rel=1e-12)
        assert cov_v == pytest.approx(cov_ref, rel=1e-12)
    elif scale >= 1e200:
        assert math.isinf(var_v) and var_v > 0.0
    elif scale <= 1e-200:
        assert var_v == 0.0


def test_moments_edge_cases_and_cov2cor() -> None:
    assert math.isnan(moments.safe_mean([]))
    assert math.isnan(moments.safe_mean([1.0, math.nan]))
    assert math.isnan(moments.safe_std([5.0], ddof=1))
    assert moments.safe_std([5.0], ddof=0) == 0.0
    assert moments.safe_std([3.0, 3.0, 3.0]) == 0.0
    assert moments.safe_var([3.0, 3.0, 3.0]) == 0.0
    assert moments.safe_mean_and_std([7.0], ddof=1)[0] == 7.0
    assert math.isnan(moments.safe_mean_and_std([7.0], ddof=1)[1])
    assert moments.safe_cov_pair([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
    assert math.isnan(moments.safe_cov_pair([1.0, 2.0], [1.0, 2.0, 3.0]))

    cov = np.array([[4.0, 3.0, 0.0], [3.0, 9.0, 0.0], [0.0, 0.0, 0.0]])
    cor = moments.cov2cor(cov)
    assert cor[0, 0] == pytest.approx(1.0)
    assert cor[1, 1] == pytest.approx(1.0)
    assert cor[0, 1] == pytest.approx(0.5)
    assert math.isnan(cor[2, 2])


# ── Expanded Normality ───────────────────────────────────────────────────────


def test_expanded_univariate_and_multivariate_normality() -> None:
    rng = np.random.default_rng(7)
    x_norm = rng.normal(5.0, 2.0, size=80)
    x_exp = rng.exponential(1.0, size=80)

    # Lilliefors
    d_n, p_n = normality.lilliefors_test(x_norm)
    d_e, p_e = normality.lilliefors_test(x_exp)
    assert 0.0 < d_n < 1.0 and p_n > 0.05
    assert d_e > d_n and p_e < 0.01
    assert math.isnan(normality.lilliefors_test([1.0, 2.0, 3.0, 4.0])[0])
    assert math.isnan(normality.lilliefors_test([2.0] * 10)[0])

    # CVM & AD across all sample-size branches: n<=4, 5<=n<=7, n>7
    for fn in (normality.cvm_norm_test, normality.ad_norm_test):
        s_large, p_large = fn(x_norm)
        assert s_large > 0.0 and 0.05 < p_large <= 1.0
        s_skew, p_skew = fn(x_exp)
        assert s_skew > s_large and p_skew < 0.01
        s4, p4 = fn(x_norm[:4])
        assert s4 > 0.0 and 0.0 <= p4 <= 1.0
        s6, p6 = fn(x_norm[:6])
        assert s6 > 0.0 and 0.0 <= p6 <= 1.0
        assert math.isnan(fn([1.0])[0])
        assert math.isnan(fn([4.0, 4.0, 4.0, 4.0])[0])

    # Scale invariance for Lilliefors, CVM, AD
    for scale in (1e150, 1e-150):
        assert normality.lilliefors_test(x_norm * scale) == pytest.approx(
            normality.lilliefors_test(x_norm), rel=1e-11
        )
        assert normality.cvm_norm_test(x_norm * scale) == pytest.approx(
            normality.cvm_norm_test(x_norm), rel=1e-11
        )
        assert normality.ad_norm_test(x_norm * scale) == pytest.approx(
            normality.ad_norm_test(x_norm), rel=1e-11
        )

    # Simple & composite PIT tests
    u = sp_stats.norm.cdf((x_norm - 5.0) / 2.0)
    sc, pc = normality.simple_cvm_test_from_u(u)
    sa, pa = normality.simple_ad_test_from_u(u)
    assert sc > 0.0 and 0.05 < pc <= 1.0
    assert sa > 0.0 and 0.05 < pa <= 1.0
    cc_s, cc_p = normality.composite_cvm_test(x_norm, lambda v: sp_stats.norm.cdf(v, 5.0, 2.0))
    ca_s, ca_p = normality.composite_ad_test(x_norm, lambda v: sp_stats.norm.cdf(v, 5.0, 2.0))
    assert cc_s > 0.0 and 0.0 <= cc_p <= 1.0
    assert ca_s > 0.0 and 0.0 <= ca_p <= 1.0

    # Mardia (both n>=20 and small-sample n<20) & Energy test
    mat_norm = rng.normal(size=(60, 3))
    mat_skew = rng.exponential(size=(60, 3))
    m_n = normality.mardia_test(mat_norm)
    m_s = normality.mardia_test(mat_skew)
    assert m_n["skew_p"] > 0.05 and m_n["kurt_p"] > 0.05
    assert m_s["skew_p"] < 0.001
    m_small = normality.mardia_test(mat_norm[:12])
    assert math.isfinite(m_small["skew_stat"]) and 0.0 <= m_small["skew_p"] <= 1.0
    # Extreme-scale invariance on Mardia
    m_scaled = normality.mardia_test(mat_norm * 1e150)
    assert m_scaled["skew"] == pytest.approx(m_n["skew"], rel=1e-10)
    assert m_scaled["kurt"] == pytest.approx(m_n["kurt"], rel=1e-10)

    # Energy test + cancellation callback
    called = [0]
    e_n, ep_n = normality.energy_normality_test(
        mat_norm[:35], B=49, seed=1, check_cancelled=lambda: called.__setitem__(0, called[0] + 1)
    )
    e_s, ep_s = normality.energy_normality_test(mat_skew[:35], B=49, seed=1)
    assert called[0] == 49
    assert e_n >= 0.0 and ep_n > 0.05
    assert e_s > e_n and ep_s < 0.05


# ── Nonparametric ────────────────────────────────────────────────────────────


def test_wilcoxon_mann_whitney_hodges_lehmann_and_levene() -> None:
    x = np.array([1.2, 2.5, 3.1, 4.8, 5.0, 6.2, 7.9, 8.1])
    y = np.array([0.4, 1.1, 1.9, 2.7, 3.3, 4.0, 4.5])
    d = np.array([0.8, 1.4, -0.3, 2.1, 1.7, 0.5, 2.8, 1.2])

    # One-sample Wilcoxon + Hodges-Lehmann (legacy & exact_ties)
    w_leg = nonparametric.wilcoxon_signed_rank_test(d, 0.95, "two-sided")
    w_r4 = nonparametric.wilcoxon_signed_rank_test(d, 0.95, "two-sided", exact_ties=True)
    assert w_leg["v_stat"] == pytest.approx(w_r4["v_stat"])
    assert w_leg["p"] == pytest.approx(w_r4["p"], rel=1e-12)
    assert w_leg["hl"] == pytest.approx(w_r4["hl"], rel=1e-12)
    assert w_leg["ci_lo"] < w_leg["hl"] < w_leg["ci_hi"]
    assert -1.0 <= w_leg["r_rb"] <= 1.0

    # With ties and zeros: both paths work cleanly
    d_ties = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 3.0, -1.0, 4.0])
    wt_leg = nonparametric.wilcoxon_signed_rank_test(d_ties, 0.95)
    wt_r4 = nonparametric.wilcoxon_signed_rank_test(d_ties, 0.95, exact_ties=True)
    assert 0.0 <= wt_leg["p"] <= 1.0 and wt_leg["ci_lo"] <= wt_leg["hl"] <= wt_leg["ci_hi"]
    assert 0.0 <= wt_r4["p"] <= 1.0 and wt_r4["ci_lo"] <= wt_r4["hl"] <= wt_r4["ci_hi"]

    # All-zero degenerate case
    w_zero = nonparametric.wilcoxon_signed_rank_test(np.zeros(5), 0.95)
    assert w_zero["p"] == 1.0 and w_zero["nd"] == 0

    # Two-sample Mann-Whitney + Hodges-Lehmann
    mw_leg = nonparametric.mann_whitney_u_test(x, y, 0.95, "two-sided")
    mw_r4 = nonparametric.mann_whitney_u_test(x, y, 0.95, "two-sided", exact_ties=True)
    assert mw_leg["u_stat"] == pytest.approx(mw_r4["u_stat"])
    assert mw_leg["p"] == pytest.approx(mw_r4["p"], rel=1e-12)
    assert mw_leg["hl"] == pytest.approx(mw_r4["hl"], rel=1e-12)
    assert mw_leg["ci_lo"] < mw_leg["hl"] < mw_leg["ci_hi"]
    assert nonparametric.mann_whitney_rank_biserial(x, y) == pytest.approx(mw_leg["r_rb"])

    # Two-sample ties & large sample asymptotic path
    rng = np.random.default_rng(11)
    x_big = rng.normal(1.5, 1.0, 60)
    y_big = rng.normal(0.0, 1.0, 60)
    hl_big, lo_big, hi_big = nonparametric.hodges_lehmann_two_sample(x_big, y_big, 0.95)
    assert lo_big is not None and hi_big is not None and lo_big < hl_big < hi_big
    # Extreme scale invariance on asymptotic HL
    hl_sc, lo_sc, hi_sc = nonparametric.hodges_lehmann_two_sample(x_big * 1e100, y_big * 1e100, 0.95)
    assert hl_sc == pytest.approx(hl_big * 1e100, rel=1e-3)
    assert lo_sc == pytest.approx(lo_big * 1e100, rel=1e-3)
    assert hi_sc == pytest.approx(hi_big * 1e100, rel=1e-3)

    # Levene / Brown-Forsythe parity with scipy.stats.levene + extreme-scale invariance
    g1 = np.array([1.1, 2.3, 1.9, 2.5, 1.8, 2.0])
    g2 = np.array([1.0, 5.5, 0.2, 6.1, 3.3, 4.9])
    g3 = np.array([2.2, 2.4, 2.1, 2.5, 2.3])
    for ctr in ("median", "mean", "trimmed"):
        res = nonparametric.levene_test(g1, g2, g3, center=ctr)
        ref = sp_stats.levene(g1, g2, g3, center=ctr)
        assert res.statistic == pytest.approx(ref.statistic, rel=1e-11)
        assert res.pvalue == pytest.approx(ref.pvalue, rel=1e-11)
        assert res.df1 == 2.0 and res.df2 == 14.0
        # List-of-groups invocation & tuple unpacking
        f_u, df1_u, df2_u, p_u = nonparametric.levene_test([g1, g2, g3], center=ctr)
        assert f_u == pytest.approx(res.statistic) and p_u == pytest.approx(res.pvalue)
        # Scale invariance on 1e180 & 1e-180
        res_hi = nonparametric.levene_test(g1 * 1e180, g2 * 1e180, g3 * 1e180, center=ctr)
        res_lo = nonparametric.levene_test(g1 * 1e-180, g2 * 1e-180, g3 * 1e-180, center=ctr)
        assert res_hi.statistic == pytest.approx(res.statistic, rel=1e-10)
        assert res_lo.statistic == pytest.approx(res.statistic, rel=1e-10)


# ── Correlations ─────────────────────────────────────────────────────────────


def test_correlations_spearman_ci_and_partial() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(size=40)
    z = rng.normal(size=(40, 2))
    y = 0.7 * x + 0.5 * z[:, 0] - 0.3 * z[:, 1] + rng.normal(scale=0.5, size=40)

    # Scale-invariant pair & matrix correlation
    r_ref = float(np.corrcoef(x, y)[0, 1])
    assert correlations.safe_corrcoef_pair(x * 1e200, y * 1e-200) == pytest.approx(r_ref, rel=1e-12)
    mat = np.column_stack([x * 1e180, y * 1e-180, z[:, 0]])
    rmat = correlations.safe_corrcoef_matrix(mat)
    assert rmat[0, 1] == pytest.approx(r_ref, rel=1e-12)
    assert np.allclose(np.diag(rmat), 1.0)
    assert math.isnan(correlations.safe_corrcoef_pair([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))

    # Spearman p-values across exact DP (n<=9), AS 89 (10<=n<=1290), and t fallback
    # Exact n=5, perfect positive correlation rho=1 -> 1/5! = 1/120 one-sided, 2/120 two-sided
    assert correlations.spearman_p_value(1.0, 5, "greater") == pytest.approx(1.0 / 120.0, rel=1e-12)
    assert correlations.spearman_p_value(1.0, 5, "two-sided") == pytest.approx(2.0 / 120.0, rel=1e-12)
    assert correlations.spearman_p_value(0.5, 25, "twoSided") == pytest.approx(
        correlations.spearman_p_value(0.5, 25, "two-sided"), rel=1e-15
    )
    p_as89 = correlations.spearman_p_value(0.6, 20, "two-sided", has_ties=False)
    p_ties = correlations.spearman_p_value(0.6, 20, "two-sided", has_ties=True)
    assert 0.0 < p_as89 < 0.02 and 0.0 < p_ties < 0.02

    # Correlation CIs (Pearson, Spearman, Kendall)
    lo_p, hi_p = correlations.correlation_ci(r_ref, len(x), method="pearson", ci_level=0.95)
    assert -1.0 < lo_p < r_ref < hi_p < 1.0
    tau, _ = sp_stats.kendalltau(x, y, variant="b")
    lo_k, hi_k = correlations.correlation_ci(float(tau), len(x), x=x, y=y, method="kendall")
    assert -1.0 <= lo_k < tau < hi_k <= 1.0

    # Partial correlation exact identity with residualized Pearson correlation
    pcor = correlations.partial_corr_one(x, y, z, method="pearson")
    rx, ry = correlations.residualize_pair(x, y, z)
    r_resid = correlations.safe_corrcoef_pair(rx, ry)
    assert pcor.r == pytest.approx(r_resid, rel=1e-11)
    assert pcor.df == 40 - 2 - 2
    assert pcor.pvalue < 1e-4
    assert pcor.fisher_z == pytest.approx(math.atanh(pcor.r), rel=1e-12)
    assert pcor.fisher_z_se == pytest.approx(1.0 / math.sqrt(40 - 3 - 2), rel=1e-12)
    # Extreme-scale invariance on partial correlation
    pcor_sc = correlations.partial_corr_one(x * 1e150, y * 1e-150, z * 1e100, method="pearson")
    assert pcor_sc.r == pytest.approx(pcor.r, rel=1e-10)
    assert pcor_sc.pvalue == pytest.approx(pcor.pvalue, rel=1e-10)

    # Spearman and Kendall partial correlations
    pcor_s = correlations.partial_corr_one(x, y, z, method="spearman")
    pcor_k = correlations.partial_corr_one(x, y, z, method="kendall")
    assert 0.3 < pcor_s.r < 1.0 and pcor_s.pvalue < 0.01
    assert 0.2 < pcor_k.r < 1.0 and pcor_k.pvalue < 0.01
    # Top-level lazy access works identically
    assert js.safe_corrcoef_pair(x, y) == pytest.approx(r_ref, rel=1e-12)
