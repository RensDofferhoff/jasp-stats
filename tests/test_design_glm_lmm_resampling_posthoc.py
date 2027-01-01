"""Unit tests for `design`, `glm`, `lmm`, `resampling`, `posthoc`, and cold-start lazy loading."""

from __future__ import annotations

import math
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy import stats as sp_stats

import jasp_stats as js
from jasp_stats import design, glm, lmm, posthoc, resampling


# ── Design Matrices & Contrasts ──────────────────────────────────────────────


def test_contrast_matrices_and_design_matrix_builder() -> None:
    # Treatment with custom ref & SAS
    c_tr = design.contrast_matrix(3, "treatment", ref=0)
    assert c_tr.shape == (3, 2) and np.allclose(c_tr[0], [0.0, 0.0])
    c_sas = design.contrast_matrix(3, "sas")
    assert np.allclose(c_sas[2], [0.0, 0.0])
    # Sum-to-zero
    c_sum = design.contrast_matrix(4, "sum")
    assert c_sum.shape == (4, 3) and np.allclose(c_sum.sum(axis=0), 0.0)
    # Helmert & orthogonal poly
    c_h = design.contrast_matrix(4, "helmert")
    assert np.allclose(c_h.T @ c_h, np.diag(np.diag(c_h.T @ c_h)))
    c_p = design.contrast_matrix(4, "poly")
    assert np.allclose(c_p.T @ c_p, np.eye(3), atol=1e-12)
    assert np.allclose(design.contrast_matrix(3, "cell_means"), np.eye(3))

    # All 6 Classic JASP planned contrast schemes
    lvls = ["Low", "Med", "High", "Top"]
    for ctype in ("deviation", "simple", "Helmert", "repeated", "difference", "polynomial"):
        out = design.build_contrast_matrix(lvls, ctype)
        assert out is not None
        mat, names = out
        assert mat.shape == (4, 3) and len(names) == 3

    # Explicit factor_levels order MUST NOT be sorted alphabetically!
    data = {
        "grp": ["High", "Low", "Med", "High", "Low", "Med"],
        "cov": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    }
    dm = design.build_design_matrix(
        data,
        [["grp"], ["cov"], ["grp", "cov"]],
        factors=["grp"],
        factor_levels={"grp": ["Low", "Med", "High"]},
        contrast="treatment",
        intercept=True,
    )
    assert dm.factor_levels["grp"] == ["Low", "Med", "High"]
    # Reference level is "Low" (index 0), so treatment columns are Med, High
    assert dm.col_names == ["(Intercept)", "grpMed", "grpHigh", "cov", "grpMed:cov", "grpHigh:cov"]
    assert dm.X.shape == (6, 6)
    assert dm.term_slices == [slice(1, 3), slice(3, 4), slice(4, 6)]

    # No-intercept model expands first factor to full cell_means
    dm0 = design.build_design_matrix(
        data, ["grp", "cov"], factors=["grp"], factor_levels={"grp": ["Low", "Med", "High"]}, intercept=False
    )
    assert dm0.col_names == ["grpLow", "grpMed", "grpHigh", "cov"]
    assert np.allclose(dm0.X[:, :3].sum(axis=1), 1.0)

    # Custom contrasts parsing with fractions & custom evaluator & level reordering
    raw_c = [
        {"isContrast": False, "levels": ["High", "Low", "Med"]},
        {"isContrast": True, "name": "C1", "values": ["1", "-1/2", "-1/2"]},
        {"isContrast": True, "name": "Zero", "values": [0, 0, 0]},
    ]
    parsed = design.parse_custom_contrasts(raw_c, expected_levels=["Low", "Med", "High"])
    assert len(parsed) == 1
    assert parsed[0][0] == "C1"
    assert parsed[0][1] == pytest.approx([-0.5, -0.5, 1.0])

    # Rank-deficient column selection
    X_rd = np.column_stack([np.ones(6), data["cov"], 2.0 * data["cov"]])
    assert design.qr_independent_cols(X_rd) == [0, 1]


# ── GLM / IRLS & Ordinal POLR (Exact R Parity) ───────────────────────────────


def test_glm_links_and_r_parity_across_families() -> None:
    # Link round-trip & finite-difference check for dmu_deta
    for lk, mu_test in [
        ("identity", 2.5),
        ("logit", 0.35),
        ("probit", 0.62),
        ("cloglog", 0.4),
        ("cauchit", 0.55),
        ("log", 3.2),
        ("inverse", 2.0),
        ("sqrt", 4.0),
        ("1/mu^2", 1.5),
    ]:
        eta = glm.link_fun(lk, mu_test)
        assert glm.link_inv(lk, eta) == pytest.approx(mu_test, rel=1e-10)
        eps = 1e-6
        fd = (float(glm.link_inv(lk, eta + eps)) - float(glm.link_inv(lk, eta - eps))) / (2.0 * eps)
        assert glm.dmu_deta(lk, eta) == pytest.approx(fd, rel=1e-5)

    # Exact R stats::glm reference dataset
    x1 = np.array([-2.1, -1.5, -1.2, -0.8, -0.5, -0.2, 0.0, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, -0.4, 0.2, 0.9, -1.0, 1.2])
    x2 = np.array([0.5, -0.3, 1.2, -1.1, 0.4, 0.8, -0.9, 0.1, 1.3, -0.5, 0.2, -0.8, 0.9, -0.2, 0.6, -1.4, 1.1, -0.7, 0.3, 0.0])
    X = np.column_stack([np.ones_like(x1), x1, x2])

    # 1. Binomial logit
    yb = np.array([0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1], dtype=float)
    r_bin = glm.fit_glm_irls(X, yb, family="binomial")
    assert r_bin.converged and not r_bin.separated
    assert r_bin.coef.tolist() == pytest.approx([-0.073728074256, 1.816285926210, -0.542108133010], abs=1e-9)
    assert r_bin.se.tolist() == pytest.approx([0.61921878286, 0.79835795602, 0.70521255673], abs=1e-7)
    assert r_bin.deviance == pytest.approx(16.592887875238, abs=1e-9)
    assert r_bin.null_deviance == pytest.approx(27.525552548544, abs=1e-9)
    assert r_bin.loglik == pytest.approx(-8.296443937619, abs=1e-9)
    assert r_bin.aic == pytest.approx(22.592887875238, abs=1e-9)
    assert np.sum(glm.deviance_resid("binomial", yb, r_bin.fitted) ** 2) == pytest.approx(r_bin.deviance, rel=1e-12)

    # 2. Poisson + offset
    yp = np.array([1, 0, 2, 1, 3, 2, 1, 4, 5, 3, 6, 7, 8, 9, 12, 2, 3, 5, 1, 6], dtype=float)
    off = np.tile([0.0, 0.2], 10)
    r_pois = glm.fit_glm_irls(X, yp, family="poisson", offset=off)
    assert r_pois.converged
    assert r_pois.coef.tolist() == pytest.approx([0.832775468648, 0.651458159230, 0.255499020245], abs=1e-9)
    assert r_pois.deviance == pytest.approx(5.357652122659, abs=1e-9)
    assert r_pois.null_deviance == pytest.approx(48.892255350394, abs=1e-9)
    assert r_pois.loglik == pytest.approx(-31.926023738942, abs=1e-9)

    # 3. Gamma log link
    yg = np.array([1.2, 1.5, 1.1, 2.0, 1.8, 2.3, 2.1, 2.9, 3.5, 3.1, 4.2, 4.8, 5.1, 6.2, 7.0, 1.9, 2.6, 4.0, 1.4, 4.5])
    r_gam = glm.fit_glm_irls(X, yg, family="gamma", link="log")
    assert r_gam.converged
    assert r_gam.coef.tolist() == pytest.approx([0.915209982718, 0.439064242343, -0.010712100353], abs=1e-7)
    assert r_gam.se.tolist() == pytest.approx([0.028534415863, 0.023666223069, 0.035844574283], abs=1e-7)
    assert r_gam.deviance == pytest.approx(0.272741436515, abs=1e-9)
    assert r_gam.aic == pytest.approx(19.334456898714, abs=1e-9)

    # 4. Inverse Gaussian & Gaussian identity (with rank-deficient column)
    r_ig = glm.fit_glm_irls(X, yg, family="inverse_gaussian", link="log")
    assert r_ig.converged and r_ig.deviance > 0.0 and math.isfinite(r_ig.aic)

    X_rd = np.column_stack([X, 3.0 * x1])
    r_gauss = glm.fit_glm_irls(X_rd, yg, family="gaussian")
    assert r_gauss.converged and r_gauss.rank == 3 and math.isnan(r_gauss.coef[3])

    # 5. Complete separation detection
    xs_sep = np.column_stack([np.ones(10), np.arange(-5, 5, dtype=float)])
    ys_sep = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)
    r_sep = glm.fit_glm_irls(xs_sep, ys_sep, family="binomial")
    assert r_sep.separated is True and r_sep.converged is False


def test_fit_polr_exact_r_mass_parity() -> None:
    x1 = np.array([-2.1, -1.5, -1.2, -0.8, -0.5, -0.2, 0.0, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, -0.4, 0.2, 0.9, -1.0, 1.2])
    x2 = np.array([0.5, -0.3, 1.2, -1.1, 0.4, 0.8, -0.9, 0.1, 1.3, -0.5, 0.2, -0.8, 0.9, -0.2, 0.6, -1.4, 1.1, -0.7, 0.3, 0.0])
    X_no = np.column_stack([x1, x2])
    yo = np.array([1, 1, 1, 2, 1, 2, 2, 1, 2, 2, 2, 3, 3, 3, 3, 1, 2, 3, 1, 3]) - 1

    # Logit exact parity with MASS::polr(reltol=1e-15)
    p_log = glm.fit_polr(X_no, yo, n_levels=3, link="logit")
    assert p_log.converged
    assert p_log.coef.tolist() == pytest.approx([3.630627080327, -0.534758502482], abs=1e-8)
    assert p_log.thresholds.tolist() == pytest.approx([-1.089315349036, 3.677630366872], abs=1e-8)
    assert p_log.se.tolist() == pytest.approx([1.321003800881, 0.750850343559, 0.845710285854, 1.569946498856], abs=1e-5)
    assert p_log.loglik == pytest.approx(-9.275142959276, abs=1e-10)
    assert p_log.deviance == pytest.approx(18.550285918552, abs=1e-10)

    # Probit exact parity with MASS::polr(method="probit")
    p_prb = glm.fit_polr(X_no, yo, n_levels=3, link="probit")
    assert p_prb.converged
    assert p_prb.coef.tolist() == pytest.approx([2.085433372794, -0.324965867952], abs=1e-8)
    assert p_prb.thresholds.tolist() == pytest.approx([-0.591112542183, 2.094155130322], abs=1e-8)

    # Cloglog & cauchit & weighted polr
    for lk in ("cloglog", "cauchit"):
        p_o = glm.fit_polr(X_no, yo, n_levels=3, link=lk)
        assert p_o.converged and p_o.thresholds[0] < p_o.thresholds[1]
    p_w = glm.fit_polr(X_no, yo, n_levels=3, link="logit", weights=np.full(len(yo), 2.0))
    assert p_w.coef.tolist() == pytest.approx(p_log.coef.tolist(), abs=1e-8)
    assert p_w.loglik == pytest.approx(2.0 * p_log.loglik, abs=1e-9)


# ── Profiled REML/ML LMM ─────────────────────────────────────────────────────


def test_lmm_reml_ml_multiblock_satt_kr_and_extreme_scale() -> None:
    rng = np.random.default_rng(314)
    n_groups = 12
    n_per = 10
    n = n_groups * n_per
    grp_idx = np.repeat(np.arange(n_groups), n_per)
    x = rng.normal(size=n)
    b0 = rng.normal(0.0, 1.5, size=n_groups)
    b1 = rng.normal(0.0, 0.4, size=n_groups)
    y = 3.0 + 1.8 * x + b0[grp_idx] + b1[grp_idx] * x + rng.normal(0.0, 0.7, size=n)

    X = np.column_stack([np.ones(n), x])
    blk_int = lmm.RandomEffectBlock(
        group_name="subject",
        group_levels=[f"S{i}" for i in range(n_groups)],
        group_idx=grp_idx,
        z_rows=np.ones((n, 1)),
        term_names=["(Intercept)"],
    )

    fit_reml = lmm.fit_lmm(X, y, blk_int, col_names=["(Intercept)", "x"], reml=True)
    fit_ml = lmm.fit_lmm(X, y, blk_int, col_names=["(Intercept)", "x"], reml=False)
    assert fit_reml.converged and fit_ml.converged
    assert 2.0 < fit_reml.beta[0] < 4.5
    assert 1.2 < fit_reml.beta[1] < 2.4
    assert 0.0 <= fit_reml.r2_marginal <= fit_reml.r2_conditional <= 1.0
    assert fit_reml.p_val[1] < 1e-4

    # Satterthwaite & Kenward-Roger contrast for slope == 0
    L_slope = np.array([[0.0, 1.0]])
    f_satt, df1_s, df2_s, p_s = lmm.satterthwaite_contrast(fit_reml, L_slope)
    f_kr, df1_kr, df2_kr, p_kr = lmm.kenward_roger_contrast(fit_reml, L_slope)
    assert df1_s == 1.0 and df1_kr == 1.0
    assert f_satt == pytest.approx(fit_reml.t_val[1] ** 2, rel=1e-6)
    assert df2_s == pytest.approx(fit_reml.df_satt[1], rel=1e-6)
    assert p_s < 1e-4 and p_kr < 1e-4 and df2_kr > 1.0
    kr_se, kr_df = lmm.kenward_roger_1d_dfs(fit_reml, np.eye(2))
    assert kr_se.shape == (2,) and kr_df.shape == (2,)

    # Correlated random slope + intercept
    blk_slope = lmm.RandomEffectBlock(
        group_name="subject",
        group_levels=[f"S{i}" for i in range(n_groups)],
        group_idx=grp_idx,
        z_rows=np.column_stack([np.ones(n), x]),
        term_names=["(Intercept)", "x"],
        correlated=True,
    )
    fit_sl = lmm.fit_lmm(X, y, blk_slope, reml=True)
    assert fit_sl.converged and len(fit_sl.theta) == 3

    # Multi-block crossed random effects
    item_idx = np.tile(np.arange(n_per), n_groups)
    blk_item = lmm.RandomEffectBlock(
        group_name="item",
        group_levels=[f"I{j}" for j in range(n_per)],
        group_idx=item_idx,
        z_rows=np.ones((n, 1)),
        term_names=["(Intercept)"],
        parent_spec_idx=1,
    )
    fit_crossed = lmm.fit_lmm(X, y, [blk_int, blk_item], reml=True)
    assert fit_crossed.converged and len(fit_crossed.var_corr) == 2

    # Extreme scale invariance (y * 1e60 and y * 1e-60)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        fit_hi = lmm.fit_lmm(X, y * 1e60, blk_int, reml=True)
        fit_lo = lmm.fit_lmm(X, y * 1e-60, blk_int, reml=True)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert fit_hi.beta == pytest.approx(fit_reml.beta * 1e60, rel=1e-5)
    assert fit_lo.beta == pytest.approx(fit_reml.beta * 1e-60, rel=1e-5)
    assert fit_hi.t_val == pytest.approx(fit_reml.t_val, rel=1e-5)
    assert fit_lo.t_val == pytest.approx(fit_reml.t_val, rel=1e-5)

    # Analytic profiled deviance gradient matches central finite differences (REML & ML, single & crossed)
    for blks in ([blk_int], [blk_slope], [blk_int, blk_item]):
        pre_g = lmm.precompute_lmm_cross(X, y, blks)
        init_g, _, diag_g = lmm._theta_spec(blks)
        th_test = init_g.copy()
        th_test[diag_g] = 0.75
        if len(th_test) > len(diag_g):
            th_test[1] = -0.15
        for reml_flag in (True, False):
            f0, g_an = lmm._eval_profiled_and_grad(th_test, pre_g, blks, reml=reml_flag)
            assert math.isfinite(f0) and np.all(np.isfinite(g_an))
            h = 1e-5
            g_fd = np.array(
                [
                    (
                        lmm.eval_profiled(th_test + h * np.eye(len(th_test))[i], pre_g, blks, reml=reml_flag).crit
                        - lmm.eval_profiled(th_test - h * np.eye(len(th_test))[i], pre_g, blks, reml=reml_flag).crit
                    )
                    / (2.0 * h)
                    for i in range(len(th_test))
                ]
            )
            assert g_an == pytest.approx(g_fd, rel=1e-5, abs=1e-6)

    # Projected-gradient norm zeroes active lower bounds with non-negative gradient only
    assert lmm._projected_grad_inf(np.array([2.5, -0.1, 1e-7]), np.array([0.0, 0.2, 0.0]), [0, 2]) == pytest.approx(0.1)
    assert lmm._projected_grad_inf(np.array([-0.4, 0.0]), np.array([0.0, 0.5]), [0]) == pytest.approx(0.4)
    assert math.isinf(lmm._projected_grad_inf(None, np.array([0.5]), [0]))

    # _optimize_theta skips Nelder-Mead when L-BFGS-B converges cleanly with pg <= 1e-5
    from scipy import optimize as _sp_opt

    pre_c = lmm.precompute_lmm_cross(X, y, [blk_int, blk_item])
    methods_used: list[str] = []
    orig_minimize = _sp_opt.minimize

    def _spy_minimize(*args, **kwargs):
        methods_used.append(str(kwargs.get("method", "")))
        return orig_minimize(*args, **kwargs)

    _sp_opt.minimize = _spy_minimize
    try:
        th_c, ev_c, ok_c, _ = lmm._optimize_theta(pre_c, [blk_int, blk_item], reml=True, polish=True)
    finally:
        _sp_opt.minimize = orig_minimize
    assert ok_c and math.isfinite(ev_c.crit)
    assert "L-BFGS-B" in methods_used
    assert "Nelder-Mead" not in methods_used


# ── Resampling (Percentile & BCa Bootstrap) ──────────────────────────────────


def test_bootstrap_ci_1d_paired_multigroup_and_bca_parity() -> None:
    rng = np.random.default_rng(77)
    x = rng.exponential(2.0, size=35)

    res_pct = resampling.bootstrap_ci(x, np.mean, n_boot=600, ci_level=0.95, method="percentile", seed=42)
    res_bca = resampling.bootstrap_ci(
        x, np.mean, n_boot=600, ci_level=0.95, method="bca", seed=42, return_samples=True
    )
    assert res_pct.ci_lower < res_pct.estimate < res_pct.ci_upper
    assert res_bca.ci_lower < res_bca.estimate < res_bca.ci_upper
    assert res_bca.z0 is not None and res_bca.acceleration is not None
    assert res_bca.acceleration > 0.0  # right-skewed exponential has positive acceleration
    assert res_bca.boot_samples is not None and len(res_bca.boot_samples) == 600

    # Paired bootstrap
    y_paired = x + rng.normal(0.5, 0.4, size=35)
    res_pair = resampling.bootstrap_ci(
        (x, y_paired),
        lambda a, b: float(np.mean(b - a)),
        n_boot=400,
        method="bca",
        paired=True,
        seed=5,
    )
    assert res_pair.ci_lower < res_pair.estimate < res_pair.ci_upper

    # Independent multi-group unequal-size bootstrap (compare acceleration formula to exact analytical skewness/6)
    g1 = rng.exponential(1.0, size=20)
    g2 = rng.exponential(3.0, size=30)
    res_grp = resampling.bootstrap_ci(
        (g1, g2),
        lambda a, b: float(np.mean(a) - np.mean(b)),
        n_boot=400,
        method="bca",
        paired=False,
        seed=9,
    )
    # Exact influence for mean(g1) - mean(g2): L_{1,i} = g1_i - mean(g1), L_{2,j} = -(g2_j - mean(g2))
    l1 = g1 - np.mean(g1)
    l2 = -(g2 - np.mean(g2))
    num = np.sum(l1**3) / (len(g1) ** 3) + np.sum(l2**3) / (len(g2) ** 3)
    den = np.sum(l1**2) / (len(g1) ** 2) + np.sum(l2**2) / (len(g2) ** 2)
    a_exact = float(num / (6.0 * (den**1.5)))
    assert res_grp.acceleration == pytest.approx(a_exact, rel=1e-12)
    assert res_grp.ci_lower < res_grp.estimate < res_grp.ci_upper

    # BCa bootstrap p-value
    p_b = resampling.bca_bootstrap_pval(res_bca.boot_samples, res_bca.estimate, null_val=0.0)
    assert p_b < 0.01


# ── Post-Hoc (Tukey HSD, Games-Howell, Dunnett) ──────────────────────────────


def test_posthoc_tukey_games_howell_and_dunnett() -> None:
    g1 = np.array([5.1, 4.9, 5.3, 5.0, 5.2])
    g2 = np.array([6.2, 6.5, 6.1, 6.4, 6.3, 6.6])
    g3 = np.array([4.2, 4.5, 4.1, 4.3])

    # Exact R TukeyHSD parity
    tk = posthoc.tukey_hsd([g1, g2, g3], ["A", "B", "C"], ci_level=0.95)
    assert len(tk.comparisons) == 3
    ab = tk.comparisons[0]
    assert (ab.group1, ab.group2) == ("A", "B")
    assert ab.diff == pytest.approx(-1.25, rel=1e-12)
    assert ab.ci_lower == pytest.approx(-1.530777774720, rel=1e-7)
    assert ab.ci_upper == pytest.approx(-0.969222225280, rel=1e-7)
    assert ab.pvalue == pytest.approx(1.51892201594e-07, rel=1e-2)

    # Scale invariance on Tukey HSD
    tk_sc = posthoc.tukey_hsd([g1 * 1e150, g2 * 1e150, g3 * 1e150], ["A", "B", "C"])
    assert tk_sc.comparisons[0].pvalue == pytest.approx(ab.pvalue, rel=1e-10)
    assert tk_sc.comparisons[0].diff == pytest.approx(ab.diff * 1e150, rel=1e-10)

    # Games-Howell
    gh = posthoc.games_howell([g1, g2, g3], ["A", "B", "C"])
    assert len(gh.comparisons) == 3
    assert gh.comparisons[0].pvalue < 1e-4
    gh_sc = posthoc.games_howell([g1 * 1e-150, g2 * 1e-150, g3 * 1e-150], ["A", "B", "C"])
    assert gh_sc.comparisons[0].pvalue == pytest.approx(gh.comparisons[0].pvalue, rel=1e-10)
    assert gh_sc.comparisons[0].df == pytest.approx(gh.comparisons[0].df, rel=1e-10)

    # Dunnett two-sided & one-sided parity with scipy.stats.dunnett & quadrature helper
    dn = posthoc.dunnett_test(g1, [g2, g3], control_name="A", treatment_names=["B", "C"])
    assert len(dn.comparisons) == 2
    assert dn.comparisons[0].diff == pytest.approx(1.25, rel=1e-12)
    assert dn.comparisons[1].diff == pytest.approx(-0.825, rel=1e-12)
    assert dn.comparisons[0].pvalue < 1e-4 and dn.comparisons[1].pvalue < 1e-3

    # Verify quadrature helper matches scipy.stats.dunnett closely
    t_vals = np.array([c.t_stat for c in dn.comparisons])
    lam = np.array([math.sqrt(len(g2) / (len(g2) + len(g1))), math.sqrt(len(g3) / (len(g3) + len(g1)))])
    corr = np.outer(lam, lam)
    np.fill_diagonal(corr, 1.0)
    p_quad, crit_quad = posthoc.dunnett_two_sided_p_and_crit(t_vals, corr, df=12.0, ci_level=0.95)
    assert p_quad[0] == pytest.approx(dn.comparisons[0].pvalue, abs=1e-4)
    assert p_quad[1] == pytest.approx(dn.comparisons[1].pvalue, abs=1e-4)
    assert crit_quad > 2.0

    # One-sided Dunnett & extreme scale
    dn_gt = posthoc.dunnett_test(g1, [g2, g3], alternative="greater")
    assert dn_gt.comparisons[0].pvalue < 1e-4 and dn_gt.comparisons[1].pvalue > 0.99
    assert math.isinf(dn_gt.comparisons[0].ci_upper)
    dn_sc = posthoc.dunnett_test(g1 * 1e150, [g2 * 1e150, g3 * 1e150])
    assert dn_sc.comparisons[0].pvalue == pytest.approx(dn.comparisons[0].pvalue, rel=1e-4)


# ── Cold-Import Speed & Lazy-Loading Contract ────────────────────────────────


def test_cold_import_lazy_submodules_and_no_eager_scipy() -> None:
    """Verify `import jasp_stats` does NOT eagerly import any new heavy submodule or `scipy`."""
    code = r"""
import sys, time
import numpy  # pre-load numpy to measure pure jasp_stats package overhead
t0 = time.perf_counter()
import jasp_stats
elapsed_ms = (time.perf_counter() - t0) * 1000.0

lazy_subs = (
    "moments", "nonparametric", "correlations", "timeseries",
    "prophet", "design", "glm", "lmm", "resampling", "posthoc",
)
for sub in lazy_subs:
    assert f"jasp_stats.{sub}" not in sys.modules, f"Eagerly imported jasp_stats.{sub}!"
assert "scipy" not in sys.modules, "Eagerly imported scipy on bare `import jasp_stats`!"
assert elapsed_ms < 50.0, f"jasp_stats import took {elapsed_ms:.2f}ms"

# Accessing a lazy export loads ONLY that submodule
fn = jasp_stats.fit_glm_irls
assert callable(fn)
assert "jasp_stats.glm" in sys.modules
assert "jasp_stats.prophet" not in sys.modules
assert "jasp_stats.lmm" not in sys.modules
print(f"OK:{elapsed_ms:.2f}ms")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip().startswith("OK:")
    # Also verify lazy top-level exports match submodule symbols
    assert js.fit_glm_irls is glm.fit_glm_irls
    assert js.fit_lmm is lmm.fit_lmm
    assert js.bootstrap_ci is resampling.bootstrap_ci
    assert js.tukey_hsd is posthoc.tukey_hsd


def test_all_exports_resolve_and_zero_forbidden_dependencies() -> None:
    """Loading every symbol in `jasp_stats.__all__` must never pull in polars/altair/pydantic/jasp."""
    code = r"""
import sys
import jasp_stats
for sym in jasp_stats.__all__:
    obj = getattr(jasp_stats, sym)
    assert obj is not None, f"Failed to resolve {sym}"
for forbidden in ("polars", "altair", "pydantic", "jasp"):
    assert forbidden not in sys.modules, f"Forbidden dependency loaded: {forbidden}"
print(f"VERIFIED:{len(jasp_stats.__all__)}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip().startswith("VERIFIED:")


def test_additional_edge_cases_polr_lmm_bootstrap_loess_dunnett() -> None:
    # 1. fit_polr with 0 predictors (thresholds-only) & extreme predictor scale
    yo = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    p0 = glm.fit_polr(np.empty((len(yo), 0)), yo, n_levels=3, link="logit")
    assert p0.converged and len(p0.coef) == 0 and p0.thresholds[0] < p0.thresholds[1]
    assert p0.thresholds[0] == pytest.approx(math.log(0.3 / 0.7), abs=1e-9)
    assert p0.thresholds[1] == pytest.approx(math.log(0.7 / 0.3), abs=1e-9)

    x_ord = np.linspace(-2.0, 2.0, 20).reshape(-1, 1)
    y_ord = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 2, 2, 2, 2, 0, 1, 2, 0, 2], dtype=np.int64)
    p_base = glm.fit_polr(x_ord, y_ord, n_levels=3, link="logit")
    p_sc = glm.fit_polr(x_ord * 1e60, y_ord, n_levels=3, link="logit")
    assert p_sc.converged
    assert p_sc.coef[0] == pytest.approx(p_base.coef[0] * 1e-60, rel=1e-6)
    assert p_sc.thresholds == pytest.approx(p_base.thresholds, rel=1e-7)

    # 2. LMM singular boundary fit detection (zero between-group variance)
    rng = np.random.default_rng(55)
    grp_idx = np.repeat(np.arange(8), 10)
    y_flat = 5.0 + rng.normal(0.0, 1.0, size=80)
    # Subtract group means so between-group variance is strictly 0
    for g in range(8):
        y_flat[grp_idx == g] -= float(np.mean(y_flat[grp_idx == g])) - 5.0
    blk = lmm.RandomEffectBlock("g", [str(i) for i in range(8)], grp_idx, np.ones((80, 1)))
    fit_sing = lmm.fit_lmm(np.ones((80, 1)), y_flat, blk, reml=True)
    assert fit_sing.is_singular is True
    assert fit_sing.theta[0] < 1e-3

    # 3. Bootstrap on 2-D row matrix (Pearson correlation)
    mat2 = np.column_stack([rng.normal(size=30), rng.normal(size=30)])
    mat2[:, 1] += 0.8 * mat2[:, 0]
    b_2d = resampling.bootstrap_ci(
        mat2,
        lambda m: float(np.corrcoef(m[:, 0], m[:, 1])[0, 1]),
        n_boot=300,
        method="bca",
        seed=11,
    )
    assert -1.0 < b_2d.ci_lower < b_2d.estimate < b_2d.ci_upper < 1.0

    # 4. Large-n (> 800) LOESS fast path
    from jasp_stats import timeseries

    x_lg = np.linspace(0.0, 10.0, 850)
    y_lg = np.cos(0.5 * x_lg) + 0.05 * rng.normal(size=850)
    xg_lg = np.linspace(0.0, 10.0, 25)
    yh_lg, se_lg, df_lg = timeseries.loess_1d(x_lg, y_lg, xg_lg, span=0.3)
    assert yh_lg.shape == (25,) and df_lg > 100.0
    assert float(np.max(np.abs(yh_lg - np.cos(0.5 * xg_lg)))) < 0.15

    # 5. Dunnett deterministic quadrature fallback path (monkeypatch stats.dunnett absent)
    orig_dunnett = getattr(sp_stats, "dunnett", None)
    try:
        g1 = np.array([5.1, 4.9, 5.3, 5.0, 5.2])
        g2 = np.array([6.2, 6.5, 6.1, 6.4, 6.3, 6.6])
        g3 = np.array([4.2, 4.5, 4.1, 4.3])
        ref_dn = posthoc.dunnett_test(g1, [g2, g3])
        if orig_dunnett is not None:
            delattr(sp_stats, "dunnett")
        fb_dn = posthoc.dunnett_test(g1, [g2, g3])
        assert fb_dn.comparisons[0].pvalue == pytest.approx(ref_dn.comparisons[0].pvalue, abs=1e-4)
        assert fb_dn.comparisons[1].pvalue == pytest.approx(ref_dn.comparisons[1].pvalue, abs=1e-4)
        fb_gt = posthoc.dunnett_test(g1, [g2, g3], alternative="greater")
        assert fb_gt.comparisons[0].pvalue < 1e-4 and fb_gt.comparisons[1].pvalue > 0.99
    finally:
        if orig_dunnett is not None:
            setattr(sp_stats, "dunnett", orig_dunnett)

