"""Pure-NumPy/SciPy Bates `lme4` profiled REML/ML Cholesky Linear Mixed Model solver.

Supports:
- Single and multiple (crossed, nested, uncorrelated, correlated) random-effect blocks
- O(J * q^3) single-block fast path, dense multi-block Cholesky path, and sparse `splu` path
- Exact Satterthwaite (`lmerTest`) and Kenward-Roger (`pbkrtest`) covariance & F/t degrees of freedom
- Nakagawa & Schielzeth (2013) marginal & conditional R^2
- Extreme-scale response & predictor invariance (`1e-200 .. 1e200`)
- Zero Polars / SDK coupling
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import linalg, optimize, sparse, stats

from .design import qr_independent_cols


@dataclass
class RandomEffectBlock:
    """Pure-NumPy specification of one random-effect variance block `(z_rows | group)`."""

    group_name: str
    group_levels: list[str]
    group_idx: np.ndarray  # (n_obs,) int64 in 0..n_groups-1
    z_rows: np.ndarray  # (n_obs, q) float64
    term_names: list[str] = field(default_factory=list)
    correlated: bool = True
    parent_spec_idx: int = 0

    def __post_init__(self) -> None:
        self.group_idx = np.asarray(self.group_idx, dtype=np.int64).ravel()
        self.z_rows = np.asarray(self.z_rows, dtype=np.float64)
        if self.z_rows.ndim == 1:
            self.z_rows = self.z_rows[:, None]
        if not self.term_names:
            self.term_names = [
                "(Intercept)" if j == 0 else f"z{j}" for j in range(self.z_rows.shape[1])
            ]

    @property
    def n_groups(self) -> int:
        return len(self.group_levels)

    @property
    def q(self) -> int:
        return int(self.z_rows.shape[1])


@dataclass
class LmmCrossProducts:
    """Precomputed sufficient cross-products `(Z^T Z, Z^T X, Z^T y, X^T X, X^T y, y^T y)`."""

    n_obs: int
    p: int
    q_tot: int
    Z_csc: sparse.csc_matrix
    G_zz: np.ndarray | None
    G_zx: np.ndarray
    g_zy: np.ndarray
    G_xx: np.ndarray
    g_xy: np.ndarray
    yty: float


@dataclass
class ProfiledLmmEval:
    """Output of one profiled REML/ML criterion evaluation `eval_profiled(theta, ...)`."""

    crit: float
    log_det_L: float
    log_det_Rx: float
    pwrss: float
    sigma: float
    beta: np.ndarray
    u: np.ndarray
    vcov_unscaled: np.ndarray
    L_chol: np.ndarray | None
    R_zx: np.ndarray


@dataclass
class LmmFitResult:
    """Fitted Linear Mixed Model result matching `lme4::lmer` + `lmerTest`."""

    beta: np.ndarray
    se: np.ndarray
    t_val: np.ndarray
    df_satt: np.ndarray
    p_val: np.ndarray
    ci_lo: np.ndarray
    ci_hi: np.ndarray
    vcov: np.ndarray
    vcov_kr: np.ndarray | None
    sigma: float
    sigma2: float
    theta: np.ndarray
    u: np.ndarray
    b: np.ndarray
    fitted: np.ndarray
    fitted_marginal: np.ndarray
    residuals: np.ndarray
    deviance_or_reml: float
    loglik: float
    df_model: int
    aic: float
    bic: float
    reml: bool
    n_obs: int
    keep_cols: np.ndarray
    col_names: list[str]
    var_corr: list[dict[str, Any]]
    ranef: list[dict[str, Any]]
    r2_marginal: float
    r2_conditional: float
    is_singular: bool
    converged: bool
    messages: list[str]
    # Internals retained for Satterthwaite / Kenward-Roger / LRT
    pre: LmmCrossProducts
    blocks: list[RandomEffectBlock]
    X_full: np.ndarray
    y: np.ndarray
    L_chol: np.ndarray | None = None
    satt_cov_psi: np.ndarray | None = None
    kr_cache: dict[str, Any] | None = None
    y_scale: float = 1.0
    x_scales: np.ndarray | None = None
    beta_s: np.ndarray | None = None
    sigma_s: float = 1.0
    vcov_s: np.ndarray | None = None


# ── Sparse Random-Effects Assembly & Sufficient Cross-Products ───────────────


def _build_sparse_Z(
    n_obs: int,
    blocks: Sequence[RandomEffectBlock],
) -> tuple[sparse.csc_matrix, int]:
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    data_l: list[np.ndarray] = []
    offset = 0
    obs_idx = np.arange(n_obs, dtype=np.int64)
    for blk in blocks:
        q = blk.q
        g_idx = blk.group_idx
        for k in range(q):
            rows_l.append(obs_idx)
            cols_l.append(offset + g_idx * q + k)
            data_l.append(blk.z_rows[:, k])
        offset += blk.n_groups * q
    if offset == 0:
        return sparse.csc_matrix((n_obs, 0), dtype=np.float64), 0
    Z = sparse.coo_matrix(
        (np.concatenate(data_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_obs, offset),
    ).tocsc()
    return Z, offset


def precompute_lmm_cross(
    X: np.ndarray,
    y: np.ndarray,
    blocks: Sequence[RandomEffectBlock],
) -> LmmCrossProducts:
    """Precompute `(Z^T Z, Z^T X, Z^T y, X^T X, X^T y, y^T y)` for fast profiled REML/ML."""
    n_obs, p = X.shape
    Z, q_tot = _build_sparse_Z(n_obs, blocks)
    G_zz = (Z.T @ Z).toarray() if q_tot <= 1500 else None
    G_zx = np.asarray(Z.T @ X, dtype=np.float64) if q_tot > 0 else np.empty((0, p), dtype=np.float64)
    g_zy = np.asarray(Z.T @ y, dtype=np.float64) if q_tot > 0 else np.empty(0, dtype=np.float64)
    G_xx = X.T @ X
    g_xy = X.T @ y
    yty = float(np.dot(y, y))
    return LmmCrossProducts(
        n_obs=n_obs,
        p=p,
        q_tot=q_tot,
        Z_csc=Z,
        G_zz=G_zz,
        G_zx=G_zx,
        g_zy=g_zy,
        G_xx=G_xx,
        g_xy=g_xy,
        yty=yty,
    )


def _theta_spec(
    blocks: Sequence[RandomEffectBlock],
) -> tuple[np.ndarray, list[tuple[float | None, float | None]], list[int]]:
    init_list: list[float] = []
    bounds: list[tuple[float | None, float | None]] = []
    diag_indices: list[int] = []
    idx = 0
    for blk in blocks:
        q = blk.q
        for c in range(q):
            for r in range(c, q):
                if r == c:
                    init_list.append(1.0)
                    bounds.append((0.0, None))
                    diag_indices.append(idx)
                else:
                    init_list.append(0.0)
                    bounds.append((None, None))
                idx += 1
    return np.array(init_list, dtype=np.float64), bounds, diag_indices


def _unpack_T_list(theta: np.ndarray, blocks: Sequence[RandomEffectBlock]) -> list[np.ndarray]:
    t_list: list[np.ndarray] = []
    pos = 0
    for blk in blocks:
        q = blk.q
        T = np.zeros((q, q), dtype=np.float64)
        for c in range(q):
            for r in range(c, q):
                T[r, c] = float(theta[pos])
                pos += 1
        t_list.append(T)
    return t_list


def _build_lambda_csc(
    theta: np.ndarray,
    blocks: Sequence[RandomEffectBlock],
) -> sparse.csc_matrix:
    t_list = _unpack_T_list(theta, blocks)
    sub_blocks: list[sparse.csc_matrix] = [
        sparse.kron(sparse.eye(blk.n_groups, format="csc"), sparse.csc_matrix(T), format="csc")
        for blk, T in zip(blocks, t_list)
    ]
    if not sub_blocks:
        return sparse.csc_matrix((0, 0), dtype=np.float64)
    return sparse.block_diag(sub_blocks, format="csc")


def _apply_lambda_right(
    mat: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[RandomEffectBlock],
    *,
    transpose: bool = False,
) -> np.ndarray:
    out = np.empty_like(mat)
    offset = 0
    is_1d = mat.ndim == 1
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        Op = T.T if transpose else T
        sl = slice(offset, offset + span)
        if q == 1:
            out[sl] = Op[0, 0] * mat[sl]
        elif is_1d:
            out[sl] = (mat[sl].reshape(jg, q) @ Op.T).ravel()
        else:
            k = mat.shape[1]
            out[sl] = np.einsum("ab,jbc->jac", Op, mat[sl].reshape(jg, q, k)).reshape(span, k)
        offset += span
    return out


def _apply_lambda_left_right_sym(
    G_zz: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[RandomEffectBlock],
) -> np.ndarray:
    q_tot = G_zz.shape[0]
    C = np.empty((q_tot, q_tot), dtype=np.float64)
    tmp = np.empty_like(G_zz)
    off_r = 0
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        sl = slice(off_r, off_r + span)
        if q == 1:
            tmp[sl, :] = T[0, 0] * G_zz[sl, :]
        else:
            tmp[sl, :] = np.einsum("ba,jbc->jac", T, G_zz[sl, :].reshape(jg, q, q_tot)).reshape(
                span, q_tot
            )
        off_r += span
    off_c = 0
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        sl = slice(off_c, off_c + span)
        if q == 1:
            C[:, sl] = tmp[:, sl] * T[0, 0]
        else:
            C[:, sl] = np.einsum("rjc,ca->rja", tmp[:, sl].reshape(q_tot, jg, q), T).reshape(
                q_tot, span
            )
        off_c += span
    C.flat[:: q_tot + 1] += 1.0
    return C


def _safe_cho_factor_upper(mat: np.ndarray) -> np.ndarray:
    try:
        Rx, _ = linalg.cho_factor(mat, lower=False, check_finite=False)
        return Rx
    except linalg.LinAlgError:
        sym = 0.5 * (mat + mat.T)
        p = sym.shape[0]
        eig_min = float(np.min(np.linalg.eigvalsh(sym)))
        diag_max = float(np.max(np.abs(np.diag(sym)))) if p > 0 else 1.0
        jitter = max(
            1e-12,
            (-eig_min if eig_min < 0.0 else 0.0) + 1e-10 * max(1.0, abs(eig_min), diag_max),
        )
        eye = np.eye(p, dtype=np.float64)
        for _ in range(8):
            try:
                Rx, _ = linalg.cho_factor(sym + jitter * eye, lower=False, check_finite=False)
                return Rx
            except linalg.LinAlgError:
                jitter *= 10.0
        w, v = np.linalg.eigh(sym)
        max_w = float(np.max(np.abs(w))) if len(w) else 1.0
        w = np.maximum(w, max(1e-12, 1e-14 * max_w))
        _, r = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)[:, None]
        return r * signs


# ── Exact Bates `lme4` Profiled REML / ML Evaluator ──────────────────────────


def eval_profiled(
    theta: np.ndarray,
    pre: LmmCrossProducts,
    blocks: Sequence[RandomEffectBlock],
    *,
    reml: bool = True,
    need_details: bool = False,
) -> ProfiledLmmEval:
    """Evaluate exact profiled REML/ML deviance criterion matching `lme4::lmer`."""
    n_obs = pre.n_obs
    p = pre.p
    t_list = _unpack_T_list(theta, blocks)

    if len(blocks) == 0:
        if p > 0:
            Rx = _safe_cho_factor_upper(pre.G_xx)
            log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
            beta = linalg.cho_solve((Rx, False), pre.g_xy, check_finite=False)
            rx_beta_sq = float(np.dot(beta, pre.g_xy))
            vcov_u = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False) if need_details else np.empty((0, 0))
        else:
            log_det_Rx = 0.0
            beta = np.empty(0, dtype=np.float64)
            rx_beta_sq = 0.0
            vcov_u = np.empty((0, 0), dtype=np.float64)
        pwrss = max(pre.yty - rx_beta_sq, 1e-300)
        df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
        sigma = math.sqrt(pwrss / df_r)
        crit = (
            2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
            if reml
            else n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
        )
        return ProfiledLmmEval(
            crit=crit,
            log_det_L=0.0,
            log_det_Rx=log_det_Rx,
            pwrss=pwrss,
            sigma=sigma,
            beta=beta,
            u=np.empty(0, dtype=np.float64),
            vcov_unscaled=vcov_u,
            L_chol=None,
            R_zx=np.empty((0, p), dtype=np.float64),
        )

    if len(blocks) == 1 and pre.G_zz is not None:
        blk = blocks[0]
        q = blk.q
        jg = blk.n_groups
        T = t_list[0]
        if q == 1:
            diag_g = np.diag(pre.G_zz)
            t2 = T[0, 0] * T[0, 0]
            c_diag = t2 * diag_g + 1.0
            l_diag = np.sqrt(c_diag)
            log_det_L = float(np.sum(np.log(l_diag)))
            lt_gzy = T[0, 0] * pre.g_zy
            c_u = lt_gzy / l_diag
            lt_Gzx = T[0, 0] * pre.G_zx
            R_zx = lt_Gzx / l_diag[:, None]
            L_chol = np.diag(l_diag) if need_details else None
        else:
            g_blk = np.zeros((jg, q, q), dtype=np.float64)
            for j in range(jg):
                s = j * q
                g_blk[j] = pre.G_zz[s : s + q, s : s + q]
            c_blk = np.einsum("ki,jkl,lm->jim", T, g_blk, T)
            c_blk[:, np.arange(q), np.arange(q)] += 1.0
            try:
                L_blk = np.linalg.cholesky(c_blk)
            except np.linalg.LinAlgError:
                L_blk = np.zeros_like(c_blk)
                for j in range(jg):
                    sym_j = 0.5 * (c_blk[j] + c_blk[j].T)
                    w, v = np.linalg.eigh(sym_j)
                    max_w = float(np.max(np.abs(w))) if len(w) else 1.0
                    w = np.maximum(w, max(1.0, 1e-14 * max_w))
                    _, r_j = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
                    signs = np.where(np.diag(r_j) >= 0.0, 1.0, -1.0)[:, None]
                    L_blk[j] = (r_j * signs).T
            log_det_L = float(np.sum(np.log(np.diagonal(L_blk, axis1=1, axis2=2))))
            lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
            lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
            c_u = np.linalg.solve(L_blk, lt_gzy.reshape(jg, q, 1)).ravel()
            R_zx = np.linalg.solve(L_blk, lt_Gzx.reshape(jg, q, p)).reshape(pre.q_tot, p)
            L_chol = linalg.block_diag(*L_blk) if need_details else None
    elif pre.G_zz is not None:
        C = _apply_lambda_left_right_sym(pre.G_zz, t_list, blocks)
        try:
            L_chol, _ = linalg.cho_factor(C, lower=True, check_finite=False)
        except linalg.LinAlgError:
            sym_c = 0.5 * (C + C.T)
            w, v = np.linalg.eigh(sym_c)
            max_w = float(np.max(np.abs(w))) if len(w) else 1.0
            w = np.maximum(w, max(1.0, 1e-14 * max_w))
            _, r_c = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
            signs = np.where(np.diag(r_c) >= 0.0, 1.0, -1.0)[:, None]
            L_chol = (r_c * signs).T
        log_det_L = float(np.sum(np.log(np.diag(L_chol))))
        lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
        lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
        c_u = linalg.solve_triangular(L_chol, lt_gzy, lower=True, check_finite=False)
        R_zx = linalg.solve_triangular(L_chol, lt_Gzx, lower=True, check_finite=False)
    else:
        Lam = _build_lambda_csc(theta, blocks)
        C_sp = (Lam.T @ pre.Z_csc.T @ pre.Z_csc @ Lam + sparse.eye(pre.q_tot, format="csc")).tocsc()
        lu = sparse.linalg.splu(C_sp)
        log_det_L = 0.5 * float(np.sum(np.log(np.abs(lu.U.diagonal()))))
        lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
        lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
        u_0 = lu.solve(lt_gzy)
        Cinv_lt_Gzx = lu.solve(lt_Gzx)
        cu_sq = float(np.dot(lt_gzy, u_0))
        xtx_proj = pre.G_xx - lt_Gzx.T @ Cinv_lt_Gzx
        xt_y_proj = pre.g_xy - lt_Gzx.T @ u_0
        if p > 0:
            Rx = _safe_cho_factor_upper(xtx_proj)
            log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
            beta = linalg.cho_solve((Rx, False), xt_y_proj, check_finite=False)
            rx_beta_sq = float(np.dot(beta, xt_y_proj))
        else:
            Rx = np.empty((0, 0), dtype=np.float64)
            log_det_Rx = 0.0
            beta = np.empty(0, dtype=np.float64)
            rx_beta_sq = 0.0
        pwrss = max(pre.yty - cu_sq - rx_beta_sq, 1e-300)
        df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
        sigma = math.sqrt(pwrss / df_r)
        crit = (
            2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
            if reml
            else 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
        )
        u = u_0 - Cinv_lt_Gzx @ beta if need_details else np.empty(0, dtype=np.float64)
        vcov_u = (
            linalg.cho_solve((Rx, False), np.eye(p), check_finite=False)
            if (need_details and p > 0)
            else np.empty((0, 0), dtype=np.float64)
        )
        return ProfiledLmmEval(
            crit=crit,
            log_det_L=log_det_L,
            log_det_Rx=log_det_Rx,
            pwrss=pwrss,
            sigma=sigma,
            beta=beta,
            u=u,
            vcov_unscaled=vcov_u,
            L_chol=None,
            R_zx=np.empty((0, p), dtype=np.float64),
        )

    if p > 0:
        xtx_proj = pre.G_xx - R_zx.T @ R_zx
        Rx = _safe_cho_factor_upper(xtx_proj)
        log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
        rhs = pre.g_xy - R_zx.T @ c_u
        beta = linalg.cho_solve((Rx, False), rhs, check_finite=False)
        rx_beta_sq = float(np.dot(beta, rhs))
    else:
        Rx = np.empty((0, 0), dtype=np.float64)
        log_det_Rx = 0.0
        beta = np.empty(0, dtype=np.float64)
        rx_beta_sq = 0.0

    pwrss = max(pre.yty - float(np.dot(c_u, c_u)) - rx_beta_sq, 1e-300)
    df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
    sigma = math.sqrt(pwrss / df_r)

    crit = (
        2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
        if reml
        else 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
    )

    if need_details:
        rhs_u = c_u - (R_zx @ beta if p > 0 else 0.0)
        assert L_chol is not None
        if len(blocks) == 1 and blocks[0].q == 1:
            u = rhs_u / np.diag(L_chol)
        elif len(blocks) == 1:
            q = blocks[0].q
            jg = blocks[0].n_groups
            u = np.empty_like(rhs_u)
            for j in range(jg):
                s = j * q
                u[s : s + q] = linalg.solve_triangular(
                    L_chol[s : s + q, s : s + q],
                    rhs_u[s : s + q],
                    lower=True,
                    trans="T",
                    check_finite=False,
                )
        else:
            u = linalg.solve_triangular(L_chol, rhs_u, lower=True, trans="T", check_finite=False)
        vcov_u = (
            linalg.cho_solve((Rx, False), np.eye(p), check_finite=False)
            if p > 0
            else np.empty((0, 0), dtype=np.float64)
        )
    else:
        u = np.empty(0, dtype=np.float64)
        vcov_u = np.empty((0, 0), dtype=np.float64)

    return ProfiledLmmEval(
        crit=crit,
        log_det_L=log_det_L,
        log_det_Rx=log_det_Rx,
        pwrss=pwrss,
        sigma=sigma,
        beta=beta,
        u=u,
        vcov_unscaled=vcov_u,
        L_chol=L_chol,
        R_zx=R_zx,
    )


def _eval_profiled_and_grad(
    theta: np.ndarray,
    pre: LmmCrossProducts,
    blocks: Sequence[RandomEffectBlock],
    *,
    reml: bool = True,
) -> tuple[float, np.ndarray]:
    """Evaluate exact profiled REML/ML deviance and its analytic gradient w.r.t. `theta`."""
    ev = eval_profiled(theta, pre, blocks, reml=reml, need_details=True)
    if len(blocks) == 0:
        return ev.crit, np.empty(0, dtype=np.float64)
    if not math.isfinite(ev.crit) or ev.L_chol is None or pre.G_zz is None:
        return 1e30, np.zeros(len(theta), dtype=np.float64)

    t_list = _unpack_T_list(theta, blocks)
    L = ev.L_chol
    p = pre.p
    q_tot = pre.q_tot

    if len(blocks) == 1 and blocks[0].q == 1:
        l_diag = np.diag(L)
        inv_l2 = 1.0 / (l_diag * l_diag)
        t00 = float(t_list[0][0, 0])
        g_diag = np.diag(pre.G_zz)
        m1_sum = float(np.sum(t00 * g_diag * inv_l2))
        if reml and p > 0:
            W = ev.R_zx / l_diag[:, None]
            A_zx = pre.G_zx - (t00 * g_diag)[:, None] * W
            m2_sum = -float(np.sum((A_zx @ ev.vcov_unscaled) * W))
        else:
            m2_sum = 0.0
        r_z = pre.g_zy - (pre.G_zx @ ev.beta if p > 0 else 0.0) - (t00 * g_diag) * ev.u
        inv_s2 = 1.0 / max(ev.sigma * ev.sigma, 1e-300)
        m3_sum = -inv_s2 * float(np.dot(r_z, ev.u))
        g_val = 2.0 * (m1_sum + m2_sum + m3_sum)
        return ev.crit, np.array([g_val if math.isfinite(g_val) else 0.0], dtype=np.float64)

    Linv = linalg.solve_triangular(L, np.eye(q_tot, dtype=np.float64), lower=True, check_finite=False)
    c_inv = Linv.T @ Linv
    Lam_cinv = _apply_lambda_right(c_inv, t_list, blocks, transpose=False)
    Lam_u = _apply_lambda_right(ev.u, t_list, blocks, transpose=False)
    r_z = pre.g_zy - (pre.G_zx @ ev.beta if p > 0 else 0.0) - pre.G_zz @ Lam_u
    inv_s2 = 1.0 / max(ev.sigma * ev.sigma, 1e-300)

    if reml and p > 0:
        W = linalg.solve_triangular(L, ev.R_zx, lower=True, trans="T", check_finite=False)
        Lam_W = _apply_lambda_right(W, t_list, blocks, transpose=False)
        A_zx_Vb = (pre.G_zx - pre.G_zz @ Lam_W) @ ev.vcov_unscaled
    else:
        W = None
        A_zx_Vb = None

    grad = np.empty(len(theta), dtype=np.float64)
    g_pos = 0
    off = 0
    for blk in blocks:
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        sl = slice(off, off + span)
        if q == 1:
            m1_d = np.einsum("ij,ji->i", pre.G_zz[sl, :], Lam_cinv[:, sl])
            m3_d = -inv_s2 * (r_z[sl] * ev.u[sl])
            if A_zx_Vb is not None and W is not None:
                m2_d = -np.sum(A_zx_Vb[sl, :] * W[sl, :], axis=1)
                grad[g_pos] = float(2.0 * np.sum(m1_d + m2_d + m3_d))
            else:
                grad[g_pos] = float(2.0 * np.sum(m1_d + m3_d))
            g_pos += 1
        else:
            G_blk = np.zeros((q, q), dtype=np.float64)
            M1_sl = pre.G_zz[sl, :] @ Lam_cinv[:, sl]
            for j in range(jg):
                s = j * q
                G_blk += M1_sl[s : s + q, s : s + q]
                G_blk -= inv_s2 * np.outer(r_z[off + s : off + s + q], ev.u[off + s : off + s + q])
                if A_zx_Vb is not None and W is not None:
                    G_blk -= A_zx_Vb[off + s : off + s + q, :] @ W[off + s : off + s + q, :].T
            G_blk *= 2.0
            for c in range(q):
                for r in range(c, q):
                    grad[g_pos] = float(G_blk[r, c])
                    g_pos += 1
        off += span

    if not np.all(np.isfinite(grad)):
        grad = np.where(np.isfinite(grad), grad, 0.0)
    return ev.crit, grad


def _projected_grad_inf(
    grad: np.ndarray | None,
    theta: np.ndarray,
    diag_idx: Sequence[int],
) -> float:
    """Box-constrained projected gradient infinity-norm (0 on active lower bounds with grad >= 0)."""
    if grad is None:
        return math.inf
    g = np.asarray(grad, dtype=np.float64)
    if g.shape != theta.shape or not np.all(np.isfinite(g)):
        return math.inf
    pg = np.abs(g)
    for j in diag_idx:
        if theta[j] <= 1e-12 and g[j] >= 0.0:
            pg[j] = 0.0
    return float(np.max(pg)) if len(pg) > 0 else 0.0


def _optimize_theta(
    pre: LmmCrossProducts,
    blocks: Sequence[RandomEffectBlock],
    *,
    reml: bool,
    theta_start: np.ndarray | None = None,
    polish: bool = True,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, ProfiledLmmEval, bool, list[str]]:
    init, bounds, diag_idx = _theta_spec(blocks)
    if len(init) == 0:
        ev = eval_profiled(init, pre, blocks, reml=reml, need_details=True)
        return init, ev, True, []

    use_grad = pre.G_zz is not None and (
        (len(blocks) == 1 and blocks[0].q == 1) or pre.q_tot <= 400
    )

    def _obj(th: np.ndarray) -> float:
        if check_cancelled is not None:
            check_cancelled()
        try:
            ev = eval_profiled(th, pre, blocks, reml=reml, need_details=False)
            return ev.crit if math.isfinite(ev.crit) else 1e30
        except Exception:
            return 1e30

    def _obj_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        if check_cancelled is not None:
            check_cancelled()
        try:
            return _eval_profiled_and_grad(th, pre, blocks, reml=reml)
        except Exception:
            return 1e30, np.zeros(len(init), dtype=np.float64)

    lbfgs_opts = (
        {"ftol": 1e-14 if use_grad else 1e-12, "gtol": 1e-8, "maxiter": 300}
        if polish
        else {"ftol": 1e-9, "gtol": 1e-6, "maxiter": 100}
    )

    def _is_converged(r_obj: optimize.OptimizeResult, pg_val: float) -> bool:
        return (bool(r_obj.success) and pg_val <= 1e-5) or (use_grad and pg_val <= 1e-7)

    def _run_lbfgs(st: np.ndarray) -> tuple[optimize.OptimizeResult, np.ndarray, float, float]:
        r_try = optimize.minimize(
            _obj_grad if use_grad else _obj,
            st,
            method="L-BFGS-B",
            jac=use_grad,
            bounds=bounds,
            options=lbfgs_opts,
        )
        tc = r_try.x.copy()
        tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
        fc = float(r_try.fun) if (np.array_equal(tc, r_try.x) and math.isfinite(float(r_try.fun))) else _obj(tc)
        pg = _projected_grad_inf(r_try.jac, tc, diag_idx)
        return r_try, tc, fc, pg

    if theta_start is not None and len(theta_start) == len(init):
        res, th_best, f_best, pg_best = _run_lbfgs(theta_start.copy())
        need_cold = polish and (
            (not _is_converged(res, pg_best))
            or any(float(th_best[j]) <= 1e-6 for j in diag_idx)
        )
        if need_cold:
            r_cold, tc_cold, fc_cold, pg_cold = _run_lbfgs(init.copy())
            if fc_cold < f_best:
                res, th_best, f_best, pg_best = r_cold, tc_cold, fc_cold, pg_cold
    else:
        best_val = math.inf
        x0 = init.copy()
        for sc in (0.1, 0.5, 1.0, 2.5):
            cand = init.copy()
            cand[diag_idx] = sc
            v = _obj(cand)
            if v < best_val:
                best_val = v
                x0 = cand
        res, th_best, f_best, pg_best = _run_lbfgs(x0)

    if polish and len(init) <= 12 and not _is_converged(res, pg_best):
        def _obj_clamp(th: np.ndarray) -> float:
            tc = th.copy()
            tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
            pen = 1e6 * float(np.sum(np.minimum(0.0, th[diag_idx]) ** 2))
            return _obj(tc) + pen

        res2 = optimize.minimize(
            _obj_clamp,
            th_best,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 300 * len(init)},
        )
        tc2 = res2.x.copy()
        tc2[diag_idx] = np.maximum(0.0, tc2[diag_idx])
        f2 = _obj(tc2)
        if f2 < f_best:
            th_best = tc2
            f_best = f2

    ev_final = eval_profiled(th_best, pre, blocks, reml=reml, need_details=True)
    conv_msgs: list[str] = []
    if not res.success and res.status not in (0, 1):
        conv_msgs.append(str(res.message))
    return th_best, ev_final, bool(res.success or math.isfinite(ev_final.crit)), conv_msgs


def _extract_var_corr_and_ranef(
    theta: np.ndarray,
    sigma: float,
    u: np.ndarray,
    blocks: Sequence[RandomEffectBlock],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, bool]:
    t_list = _unpack_T_list(theta, blocks)
    b_vec = _apply_lambda_right(u, t_list, blocks, transpose=False) if len(blocks) else np.empty(0, dtype=np.float64)

    by_parent: dict[int, list[int]] = {}
    for g, blk in enumerate(blocks):
        by_parent.setdefault(blk.parent_spec_idx, []).append(g)

    var_corr: list[dict[str, Any]] = []
    ranef: list[dict[str, Any]] = []
    is_singular = False
    blk_offsets: list[int] = []
    off = 0
    for blk in blocks:
        blk_offsets.append(off)
        off += blk.n_groups * blk.q

    for _pidx, g_indices in sorted(by_parent.items()):
        first = blocks[g_indices[0]]
        if first.correlated and len(g_indices) == 1:
            g = g_indices[0]
            blk = blocks[g]
            T = t_list[g]
            G_cov = (sigma * sigma) * (T @ T.T)
            variances = np.maximum(np.diag(G_cov), 0.0)
            stds = np.sqrt(variances)
            if bool(np.any(stds < 1e-4)):
                is_singular = True
            q = blk.q
            corr = np.eye(q, dtype=np.float64)
            for i in range(q):
                for j in range(i):
                    denom = stds[i] * stds[j]
                    val = float(np.clip(G_cov[i, j] / denom, -1.0, 1.0)) if denom > 0.0 else 0.0
                    corr[i, j] = val
                    corr[j, i] = val
            if q > 1:
                evals = np.linalg.eigvalsh(G_cov)
                if bool(np.any(evals <= 1e-8 * max(float(np.max(variances)), 1.0))):
                    is_singular = True

            s_off = blk_offsets[g]
            b_mat = b_vec[s_off : s_off + blk.n_groups * q].reshape(blk.n_groups, q)
            var_corr.append(
                {
                    "group_name": blk.group_name,
                    "n_groups": blk.n_groups,
                    "correlated": True,
                    "term_names": list(blk.term_names),
                    "std_devs": stds.tolist(),
                    "variances": variances.tolist(),
                    "correlations": corr.tolist(),
                    "cov_matrix": G_cov.tolist(),
                }
            )
            ranef.append(
                {
                    "group_name": blk.group_name,
                    "group_levels": list(blk.group_levels),
                    "term_names": list(blk.term_names),
                    "estimates": b_mat.tolist(),
                }
            )
        else:
            term_names: list[str] = []
            b_cols: list[np.ndarray] = []
            for g in g_indices:
                blk = blocks[g]
                T = t_list[g]
                sd_val = abs(float(sigma * T[0, 0]))
                if sd_val < 1e-4:
                    is_singular = True
                t_nm = blk.term_names[0]
                term_names.append(t_nm)
                s_off = blk_offsets[g]
                b_cols.append(b_vec[s_off : s_off + blk.n_groups])
                var_corr.append(
                    {
                        "group_name": first.group_name,
                        "n_groups": first.n_groups,
                        "correlated": False,
                        "term_names": [t_nm],
                        "std_devs": [sd_val],
                        "variances": [sd_val * sd_val],
                        "correlations": [[1.0]],
                        "cov_matrix": [[sd_val * sd_val]],
                    }
                )
            b_mat = np.column_stack(b_cols)
            ranef.append(
                {
                    "group_name": first.group_name,
                    "group_levels": list(first.group_levels),
                    "term_names": term_names,
                    "estimates": b_mat.tolist(),
                }
            )

    return var_corr, ranef, b_vec, is_singular


# ── Satterthwaite (`lmerTest`) & Kenward-Roger (`pbkrtest`) Inference ────────


def _unprofiled_reml_dev(
    psi: np.ndarray,
    pre: LmmCrossProducts,
    blocks: Sequence[RandomEffectBlock],
    *,
    reml: bool = True,
) -> float:
    theta = psi[:-1]
    sigma = max(float(psi[-1]), 1e-12)
    ev = eval_profiled(theta, pre, blocks, reml=reml, need_details=False)
    df_r = max(pre.n_obs - pre.p, 1) if reml else max(pre.n_obs, 1)
    return (
        2.0 * ev.log_det_L
        + (2.0 * ev.log_det_Rx if reml else 0.0)
        + df_r * math.log(2.0 * math.pi * sigma * sigma)
        + ev.pwrss / (sigma * sigma)
    )


def _compute_satterthwaite_cov_psi(fit: LmmFitResult) -> np.ndarray:
    if fit.satt_cov_psi is not None:
        return fit.satt_cov_psi
    sigma_u = fit.sigma_s if fit.vcov_s is not None else fit.sigma
    psi = np.concatenate([fit.theta, [sigma_u]])
    k = len(psi)
    h = np.array([1e-4 * max(1.0, abs(float(v))) for v in psi], dtype=np.float64)
    h[-1] = min(h[-1], 0.25 * max(sigma_u, 1e-8))

    reml_flag = fit.reml
    f0 = _unprofiled_reml_dev(psi, fit.pre, fit.blocks, reml=reml_flag)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = h[i]
        fp = _unprofiled_reml_dev(psi + ei, fit.pre, fit.blocks, reml=reml_flag)
        fm = _unprofiled_reml_dev(psi - ei, fit.pre, fit.blocks, reml=reml_flag)
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] * h[i])
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = h[j]
            fpp = _unprofiled_reml_dev(psi + ei + ej, fit.pre, fit.blocks, reml=reml_flag)
            fpm = _unprofiled_reml_dev(psi + ei - ej, fit.pre, fit.blocks, reml=reml_flag)
            fmp = _unprofiled_reml_dev(psi - ei + ej, fit.pre, fit.blocks, reml=reml_flag)
            fmm = _unprofiled_reml_dev(psi - ei - ej, fit.pre, fit.blocks, reml=reml_flag)
            val = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val

    evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
    max_eig = float(np.max(np.abs(evals))) if len(evals) else 1.0
    tol = max(1e-10, 1e-9 * max_eig)
    inv_eigs = np.where(evals > tol, 1.0 / evals, 0.0)
    cov_psi = 2.0 * (evecs @ np.diag(inv_eigs) @ evecs.T)
    fit.satt_cov_psi = cov_psi
    return cov_psi


def _vcov_derivatives_wrt_psi(fit: LmmFitResult) -> list[np.ndarray]:
    m = len(fit.theta)
    sigma_u = fit.sigma_s if fit.vcov_s is not None else fit.sigma
    vcov_u = fit.vcov_s if fit.vcov_s is not None else fit.vcov
    s2 = sigma_u * sigma_u
    reml_flag = fit.reml
    derivs: list[np.ndarray] = []
    for i in range(m):
        h_i = 1e-4 * max(1.0, abs(float(fit.theta[i])))
        ei = np.zeros(m, dtype=np.float64)
        ei[i] = h_i
        vp = s2 * eval_profiled(fit.theta + ei, fit.pre, fit.blocks, reml=reml_flag, need_details=True).vcov_unscaled
        vm = s2 * eval_profiled(fit.theta - ei, fit.pre, fit.blocks, reml=reml_flag, need_details=True).vcov_unscaled
        derivs.append((vp - vm) / (2.0 * h_i))
    derivs.append((2.0 / max(sigma_u, 1e-12)) * vcov_u)
    return derivs


def satterthwaite_contrast(
    fit: LmmFitResult,
    L: np.ndarray,
) -> tuple[float, float, float, float]:
    """Evaluate Satterthwaite F-test `(F, df1, df2, pvalue)` for contrast matrix `L` (`r x p_kept`)."""
    L_mat = np.atleast_2d(np.asarray(L, dtype=np.float64))
    p_kept = len(fit.beta)
    if L_mat.shape[1] != p_kept:
        raise ValueError(f"Contrast width {L_mat.shape[1]} != kept columns {p_kept}")
    x_sc = fit.x_scales if fit.x_scales is not None else np.ones(p_kept, dtype=np.float64)
    L_s = L_mat / x_sc[None, :]
    l_mx = float(np.max(np.abs(L_s))) if L_s.size else 0.0
    if math.isfinite(l_mx) and (l_mx > 1e30 or (0.0 < l_mx < 1e-30)):
        L_s = L_s / l_mx

    _, s, vt = np.linalg.svd(L_s, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * (s[0] if len(s) else 1.0)))
    if rank == 0:
        return math.nan, 0.0, math.nan, math.nan
    C = np.diag(s[:rank]) @ vt[:rank, :] if rank < L_s.shape[0] else L_s

    cov_psi = _compute_satterthwaite_cov_psi(fit)
    dV_list = _vcov_derivatives_wrt_psi(fit)
    vcov_u = fit.vcov_s if fit.vcov_s is not None else fit.vcov
    beta_u = fit.beta_s if fit.beta_s is not None else fit.beta

    Vc = 0.5 * ((C @ vcov_u @ C.T) + (C @ vcov_u @ C.T).T)
    eigvals, eigvecs = np.linalg.eigh(Vc)
    eigvals = np.maximum(eigvals, 1e-15)
    C_orth = eigvecs.T @ C
    est_orth = C_orth @ beta_u
    F_stat = float(np.sum((est_orth**2) / eigvals)) / rank

    nu_list: list[float] = []
    for m_idx in range(rank):
        cm = C_orth[m_idx, :]
        vm = float(eigvals[m_idx])
        g = np.array([float(cm @ dV @ cm) for dV in dV_list], dtype=np.float64)
        denom = float(g @ cov_psi @ g)
        if denom > 1e-18 and vm > 0.0:
            nu_m = (2.0 * vm * vm) / denom
        else:
            nu_m = float(max(fit.n_obs - p_kept, 1))
        nu_list.append(max(nu_m, 1.0))

    if rank == 1:
        df2 = nu_list[0]
    elif any(nu <= 2.0 for nu in nu_list):
        df2 = 2.0
    else:
        E = sum(nu / (nu - 2.0) for nu in nu_list)
        df2 = (2.0 * E / (E - rank)) if E > rank else 2.0

    df2 = max(float(df2), 1.0)
    pval = float(stats.f.sf(max(F_stat, 0.0), dfn=rank, dfd=df2))
    return F_stat, float(rank), df2, pval


def satterthwaite_1d_dfs(fit: LmmFitResult, contrasts: np.ndarray) -> np.ndarray:
    """Compute Satterthwaite denominator df for each row of `contrasts` (`k x p_kept`)."""
    c_mat = np.atleast_2d(np.asarray(contrasts, dtype=np.float64))
    p_kept = len(fit.beta)
    if c_mat.shape[0] == 0 or p_kept == 0:
        return np.empty(0, dtype=np.float64)
    cov_psi = _compute_satterthwaite_cov_psi(fit)
    dV_list = _vcov_derivatives_wrt_psi(fit)
    vcov_u = fit.vcov_s if fit.vcov_s is not None else fit.vcov
    x_sc = fit.x_scales if fit.x_scales is not None else np.ones(p_kept, dtype=np.float64)
    dfs = np.empty(c_mat.shape[0], dtype=np.float64)
    fallback_df = float(max(fit.n_obs - p_kept, 1))
    for i in range(c_mat.shape[0]):
        c_raw = c_mat[i, :] / x_sc
        c_mx = float(np.max(np.abs(c_raw))) if c_raw.size else 0.0
        c = c_raw / c_mx if (math.isfinite(c_mx) and c_mx > 0.0) else c_raw
        v = float(c @ vcov_u @ c)
        g = np.array([float(c @ dV @ c) for dV in dV_list], dtype=np.float64)
        denom = float(g @ cov_psi @ g)
        if denom > 1e-18 and v > 0.0:
            dfs[i] = max((2.0 * v * v) / denom, 1.0)
        else:
            dfs[i] = fallback_df
    return dfs


def _ensure_kr_cache(fit: LmmFitResult) -> dict[str, Any]:
    if fit.kr_cache is not None:
        return fit.kr_cache

    n = fit.pre.n_obs
    p = fit.pre.p
    x_sc = fit.x_scales if fit.x_scales is not None else np.ones(p, dtype=np.float64)
    y_sc = fit.y_scale if fit.vcov_s is not None else 1.0
    X = (fit.X_full[:, fit.keep_cols] / x_sc[None, :]) if p > 0 else np.empty((n, 0), dtype=np.float64)
    blocks = fit.blocks
    sigma_u = fit.sigma_s if fit.vcov_s is not None else fit.sigma
    s2 = sigma_u * sigma_u
    Lam = _build_lambda_csc(fit.theta, blocks)
    Z_tilde = fit.pre.Z_csc @ Lam

    if fit.L_chol is not None:
        L_chol = fit.L_chol

        def _sigma_inv(M: np.ndarray) -> np.ndarray:
            zt_m = np.asarray(Z_tilde.T @ M, dtype=np.float64)
            sol = linalg.cho_solve((L_chol, True), zt_m, check_finite=False)
            return (M - np.asarray(Z_tilde @ sol, dtype=np.float64)) / s2

        zt_dense = Z_tilde.toarray()
        kt = linalg.solve_triangular(L_chol, zt_dense.T, lower=True, check_finite=False)
        ktk = kt @ kt.T
        tr_sigma_inv2 = (n - 2.0 * float(np.trace(ktk)) + float(np.sum(ktk * ktk))) / (s2 * s2)
    else:
        C_sp = (Z_tilde.T @ Z_tilde + sparse.eye(fit.pre.q_tot, format="csc")).tocsc()
        lu = sparse.linalg.splu(C_sp)

        def _sigma_inv(M: np.ndarray) -> np.ndarray:
            zt_m = np.asarray(Z_tilde.T @ M, dtype=np.float64)
            sol = lu.solve(zt_m)
            return (M - np.asarray(Z_tilde @ sol, dtype=np.float64)) / s2

        tr_sigma_inv2 = math.nan

    W_X = _sigma_inv(X) if p > 0 else np.empty((n, 0), dtype=np.float64)
    Sin_W_X = _sigma_inv(W_X) if p > 0 else np.empty((n, 0), dtype=np.float64)
    Phi = fit.vcov_s if fit.vcov_s is not None else fit.vcov

    u_mats: list[list[sparse.csc_matrix]] = []
    w_u_mats: list[list[np.ndarray]] = []
    a_mats: list[list[np.ndarray]] = []
    p_u_mats: list[list[np.ndarray]] = []

    obs_idx = np.arange(n, dtype=np.int64)
    for blk in blocks:
        um_g: list[sparse.csc_matrix] = []
        wum_g: list[np.ndarray] = []
        am_g: list[np.ndarray] = []
        pum_g: list[np.ndarray] = []
        for k in range(blk.q):
            U = sparse.coo_matrix(
                (blk.z_rows[:, k], (obs_idx, blk.group_idx)),
                shape=(n, blk.n_groups),
            ).tocsc()
            u_dense = U.toarray()
            WU = _sigma_inv(u_dense)
            A = W_X.T @ u_dense if p > 0 else np.empty((0, blk.n_groups), dtype=np.float64)
            PU = WU - (W_X @ (Phi @ A) if p > 0 else 0.0)
            um_g.append(U)
            wum_g.append(WU)
            am_g.append(A)
            pum_g.append(PU)
        u_mats.append(um_g)
        w_u_mats.append(wum_g)
        a_mats.append(am_g)
        p_u_mats.append(pum_g)

    param_specs: list[tuple[str, int, list[tuple[int, int]]]] = []
    for g, blk in enumerate(blocks):
        if blk.correlated:
            for a in range(blk.q):
                for b in range(a + 1):
                    pairs = [(a, a)] if a == b else [(a, b), (b, a)]
                    param_specs.append(("block", g, pairs))
        else:
            param_specs.append(("block", g, [(0, 0)]))
    param_specs.append(("resid", -1, []))
    n_par = len(param_specs)

    B_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
    S_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
    for g1, blk1 in enumerate(blocks):
        for a1 in range(blk1.q):
            U1 = u_mats[g1][a1]
            A1 = a_mats[g1][a1]
            for g2, blk2 in enumerate(blocks):
                for a2 in range(blk2.q):
                    B = np.asarray(U1.T @ w_u_mats[g2][a2], dtype=np.float64)
                    B_cache[(g1, a1, g2, a2)] = B
                    A2 = a_mats[g2][a2]
                    S_cache[(g1, a1, g2, a2)] = B - (A1.T @ Phi @ A2 if p > 0 else 0.0)

    P_list: list[np.ndarray] = []
    for kind, g, pairs in param_specs:
        if kind == "resid":
            P_list.append(W_X.T @ W_X if p > 0 else np.empty((0, 0)))
        else:
            Pm = np.zeros((p, p), dtype=np.float64)
            for u, v in pairs:
                Pm += a_mats[g][u] @ a_mats[g][v].T
            P_list.append(Pm)

    Q_mat: list[list[np.ndarray]] = [[np.zeros((p, p)) for _ in range(n_par)] for _ in range(n_par)]
    I_E = np.zeros((n_par, n_par), dtype=np.float64)

    for r in range(n_par):
        kr, gr, pr_pairs = param_specs[r]
        for s in range(r, n_par):
            ks, gs, ps_pairs = param_specs[s]
            if kr == "block" and ks == "block":
                q_rs = np.zeros((p, p), dtype=np.float64)
                tr_val = 0.0
                for u, v in pr_pairs:
                    for w_idx, z_idx in ps_pairs:
                        if p > 0:
                            q_rs += a_mats[gr][u] @ B_cache[(gr, v, gs, w_idx)] @ a_mats[gs][z_idx].T
                        tr_val += float(
                            np.sum(S_cache[(gs, z_idx, gr, u)] * S_cache[(gr, v, gs, w_idx)].T)
                        )
                Q_mat[r][s] = q_rs
                Q_mat[s][r] = q_rs.T
                I_E[r, s] = I_E[s, r] = 0.5 * tr_val
            elif kr == "block" and ks == "resid":
                q_rs = np.zeros((p, p), dtype=np.float64)
                tr_val = 0.0
                for u, v in pr_pairs:
                    if p > 0:
                        u_v_sinwx = np.asarray(u_mats[gr][v].T @ Sin_W_X, dtype=np.float64)
                        q_rs += a_mats[gr][u] @ u_v_sinwx
                    tr_val += float(np.sum(p_u_mats[gr][v] * p_u_mats[gr][u]))
                Q_mat[r][s] = q_rs
                Q_mat[s][r] = q_rs.T
                I_E[r, s] = I_E[s, r] = 0.5 * tr_val
            else:
                Q_mat[r][s] = W_X.T @ Sin_W_X if p > 0 else np.empty((0, 0))
                if not math.isfinite(tr_sigma_inv2):
                    P_full = _sigma_inv(np.eye(n)) - (W_X @ Phi @ W_X.T if p > 0 else 0.0)
                    tr_p2 = float(np.sum(P_full * P_full))
                else:
                    t1 = float(np.trace(Phi @ (W_X.T @ Sin_W_X))) if p > 0 else 0.0
                    M_wx = Phi @ (W_X.T @ W_X) if p > 0 else np.empty((0, 0))
                    t2 = float(np.sum(M_wx * M_wx.T)) if p > 0 else 0.0
                    tr_p2 = tr_sigma_inv2 - 2.0 * t1 + t2
                I_E[r, s] = 0.5 * tr_p2

    W_cov = np.linalg.pinv(0.5 * (I_E + I_E.T), rcond=1e-11)

    inner = np.zeros((p, p), dtype=np.float64)
    for r in range(n_par):
        for s in range(n_par):
            w_rs = W_cov[r, s]
            if w_rs != 0.0:
                inner += w_rs * (Q_mat[r][s] - P_list[r] @ Phi @ P_list[s])
    Phi_A_s = 0.5 * ((Phi + 2.0 * (Phi @ inner @ Phi)) + (Phi + 2.0 * (Phi @ inner @ Phi)).T)
    if y_sc != 1.0 or (p > 0 and bool(np.any(x_sc != 1.0))):
        with np.errstate(over="ignore", invalid="ignore"):
            sv = np.float64(y_sc) / x_sc if p > 0 else np.empty(0, dtype=np.float64)
            Phi_A_orig = (Phi_A_s * sv[:, None]) * sv[None, :] if p > 0 else Phi_A_s
    else:
        Phi_A_orig = Phi_A_s
    fit.vcov_kr = Phi_A_orig

    cache = {"Phi": Phi, "Phi_A": Phi_A_s, "W_cov": W_cov, "P_list": P_list}
    fit.kr_cache = cache
    return cache


def kenward_roger_vcov(fit: LmmFitResult) -> np.ndarray:
    """Compute and return the Kenward-Roger adjusted fixed-effect covariance matrix `Phi_A`."""
    _ensure_kr_cache(fit)
    assert fit.vcov_kr is not None
    return fit.vcov_kr


def kenward_roger_contrast(
    fit: LmmFitResult,
    L: np.ndarray,
) -> tuple[float, float, float, float]:
    """Evaluate Kenward-Roger adjusted F-test `(F_KR, df1, df2, pvalue)` matching `pbkrtest::KRmodcomp`."""
    L_mat = np.atleast_2d(np.asarray(L, dtype=np.float64))
    p_kept = len(fit.beta)
    if L_mat.shape[1] != p_kept:
        raise ValueError(f"Contrast width {L_mat.shape[1]} != kept columns {p_kept}")
    x_sc = fit.x_scales if fit.x_scales is not None else np.ones(p_kept, dtype=np.float64)
    L_s = L_mat / x_sc[None, :]
    l_mx = float(np.max(np.abs(L_s))) if L_s.size else 0.0
    if math.isfinite(l_mx) and (l_mx > 1e30 or (0.0 < l_mx < 1e-30)):
        L_s = L_s / l_mx
    _, s, vt = np.linalg.svd(L_s, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * (s[0] if len(s) else 1.0)))
    if rank == 0:
        return math.nan, 0.0, math.nan, math.nan
    C = np.diag(s[:rank]) @ vt[:rank, :] if rank < L_s.shape[0] else L_s

    cache = _ensure_kr_cache(fit)
    Phi = cache["Phi"]
    Phi_A = cache["Phi_A"]
    W_cov = cache["W_cov"]
    P_list = cache["P_list"]

    beta_u = fit.beta_s if fit.beta_s is not None else fit.beta
    est = C @ beta_u
    VA = C @ Phi_A @ C.T
    F_A = float(est.T @ np.linalg.solve(VA, est)) / rank

    V = C @ Phi @ C.T
    Theta = C.T @ np.linalg.solve(V, C)
    T_mats = [Theta @ Phi @ P_r @ Phi for P_r in P_list]
    tr_T = [float(np.trace(Tm)) for Tm in T_mats]

    n_par = len(P_list)
    A1 = 0.0
    A2 = 0.0
    for r in range(n_par):
        for s_idx in range(n_par):
            w_rs = float(W_cov[r, s_idx])
            if w_rs == 0.0:
                continue
            A1 += w_rs * tr_T[r] * tr_T[s_idx]
            A2 += w_rs * float(np.sum(T_mats[r] * T_mats[s_idx].T))

    ell = float(rank)
    if A2 <= 1e-14:
        df2 = float(max(fit.n_obs - p_kept, 1))
        lam = 1.0
    elif rank == 1:
        df2 = 2.0 / A2
        lam = 1.0
    else:
        B = (A1 + 6.0 * A2) / (2.0 * ell)
        g_kr = ((ell + 1.0) * A1 - (ell + 4.0) * A2) / ((ell + 2.0) * A2)
        denom_c = 3.0 * ell + 2.0 * (1.0 - g_kr)
        c1 = g_kr / denom_c
        c2 = (ell - g_kr) / denom_c
        c3 = (ell + 2.0 - g_kr) / denom_c

        e_star = 1.0 / max(1.0 - A2 / ell, 1e-8)
        v_star = (
            (2.0 / ell)
            * (1.0 + c1 * B)
            / (max(1.0 - c2 * B, 1e-8) ** 2 * max(1.0 - c3 * B, 1e-8))
        )
        rho = v_star / (2.0 * e_star * e_star / ell)
        if rho <= 1.0 + 1e-12:
            df2 = float(max(fit.n_obs - p_kept, 1))
            lam = 1.0
        else:
            df2 = 4.0 + (ell + 2.0) / (rho - 1.0)
            lam = df2 / (e_star * max(df2 - 2.0, 1e-8))

    F_kr = max(0.0, float(lam * F_A))
    df2 = max(float(df2), 1.0)
    pval = float(stats.f.sf(F_kr, dfn=rank, dfd=df2))
    return F_kr, ell, df2, pval


def kenward_roger_1d_dfs(
    fit: LmmFitResult,
    contrasts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute KR adjusted SEs and denominator dfs for 1D contrast rows `(k x p_kept)`."""
    c_mat = np.atleast_2d(np.asarray(contrasts, dtype=np.float64))
    cache = _ensure_kr_cache(fit)
    Phi_A_s = cache["Phi_A"]
    x_sc = fit.x_scales if fit.x_scales is not None else np.ones(len(fit.beta), dtype=np.float64)
    y_sc = fit.y_scale if fit.vcov_s is not None else 1.0
    ses = np.empty(c_mat.shape[0], dtype=np.float64)
    dfs = np.empty(c_mat.shape[0], dtype=np.float64)
    for i in range(c_mat.shape[0]):
        c_raw = c_mat[i : i + 1, :]
        c_s = c_raw / x_sc[None, :]
        c_mx = float(np.max(np.abs(c_s))) if c_s.size else 0.0
        if math.isfinite(c_mx) and c_mx > 0.0:
            c_n = c_s / c_mx
            ses[i] = math.sqrt(max(float((c_n @ Phi_A_s @ c_n.T)[0, 0]), 0.0)) * c_mx * y_sc
        else:
            ses[i] = 0.0
        _, _, df2, _ = kenward_roger_contrast(fit, c_raw)
        dfs[i] = df2
    return ses, dfs


# ── Top-Level Profiled REML/ML LMM Entrypoint ────────────────────────────────


def fit_lmm(
    X: np.ndarray,
    y: np.ndarray | Sequence[float],
    blocks: RandomEffectBlock | Sequence[RandomEffectBlock],
    *,
    col_names: Sequence[str] | None = None,
    reml: bool = True,
    theta_start: np.ndarray | None = None,
    compute_satterthwaite: bool = True,
    ci_level: float = 0.95,
    check_identifiability: bool = True,
    polish: bool = True,
    check_cancelled: Callable[[], None] | None = None,
) -> LmmFitResult:
    """Fit a Linear Mixed Model via Bates `lme4` profiled REML or ML."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n_obs = y_arr.size
    if X_arr.shape[0] != n_obs:
        raise ValueError(f"X has {X_arr.shape[0]} rows but y has length {n_obs}.")

    blk_list: list[RandomEffectBlock] = (
        [blocks] if isinstance(blocks, RandomEffectBlock) else list(blocks)
    )
    names_in = (
        list(col_names)
        if col_names is not None
        else [f"x{j}" for j in range(X_arr.shape[1])]
    )

    if check_identifiability:
        for blk in blk_list:
            n_re_blk = blk.n_groups * blk.q
            if n_re_blk >= n_obs:
                raise ValueError(
                    f"number of observations (={n_obs}) <= number of random effects (={n_re_blk}) "
                    f"for grouping factor '{blk.group_name}'; random-effects parameters and "
                    "residual variance are unidentifiable."
                )

    keep_cols = np.asarray(qr_independent_cols(X_arr, tol=1e-7), dtype=np.int64)
    X_red = np.ascontiguousarray(X_arr[:, keep_cols], dtype=np.float64) if keep_cols.size else np.empty((n_obs, 0), dtype=np.float64)
    kept_names = [names_in[i] for i in keep_cols.tolist()]

    y_mx = float(np.max(np.abs(y_arr))) if n_obs > 0 else 1.0
    y_scale = y_mx if (math.isfinite(y_mx) and (y_mx > 1e30 or (0.0 < y_mx < 1e-30))) else 1.0
    y_work = y_arr / y_scale if y_scale != 1.0 else y_arr

    p_k = X_red.shape[1]
    x_scales = np.ones(p_k, dtype=np.float64)
    if p_k > 0:
        col_mx = np.max(np.abs(X_red), axis=0)
        for j in range(p_k):
            cm = float(col_mx[j])
            if math.isfinite(cm) and (cm > 1e30 or (0.0 < cm < 1e-30)):
                x_scales[j] = cm
    X_work = (
        np.ascontiguousarray(X_red / x_scales[None, :], dtype=np.float64)
        if p_k > 0
        else X_red
    )

    pre = precompute_lmm_cross(X_work, y_work, blk_list)
    theta, ev, converged, conv_msgs = _optimize_theta(
        pre,
        blk_list,
        reml=reml,
        theta_start=theta_start,
        polish=polish,
        check_cancelled=check_cancelled,
    )

    sigma_s = float(ev.sigma)
    sigma_out = sigma_s * y_scale
    var_corr, ranef, b_vec_s, is_singular = _extract_var_corr_and_ranef(
        theta, sigma_s, ev.u, blk_list
    )

    # Nakagawa & Schielzeth (2013) marginal & conditional R^2 (computed in unit y_work scale)
    beta_s = ev.beta.copy()
    fitted_marg_s = X_work @ beta_s if p_k > 0 else np.zeros(n_obs, dtype=np.float64)
    var_f = float(np.var(fitted_marg_s, ddof=0)) if p_k > 0 else 0.0
    t_list = _unpack_T_list(theta, blk_list)
    var_r = 0.0
    for blk, T in zip(blk_list, t_list):
        psi_b = (sigma_s * sigma_s) * (T @ T.T)
        var_r += float(np.mean(np.sum((blk.z_rows @ psi_b) * blk.z_rows, axis=1)))
    denom_r2 = var_f + var_r + (sigma_s * sigma_s)
    r2_marg = var_f / denom_r2 if denom_r2 > 0.0 else 0.0
    r2_cond = (var_f + var_r) / denom_r2 if denom_r2 > 0.0 else 0.0

    if y_scale != 1.0:
        with np.errstate(over="ignore", invalid="ignore"):
            y_sc_sq = np.float64(y_scale) ** 2
            for vc in var_corr:
                vc["std_devs"] = [0.0 if s == 0.0 else float(s) * y_scale for s in vc["std_devs"]]
                vc["variances"] = [0.0 if v == 0.0 else float(np.float64(v) * y_sc_sq) for v in vc["variances"]]
                vc["cov_matrix"] = [
                    [0.0 if c == 0.0 else float(np.float64(c) * y_sc_sq) for c in row]
                    for row in vc["cov_matrix"]
                ]
        for re_b in ranef:
            re_b["estimates"] = [[float(val) * y_scale for val in row] for row in re_b["estimates"]]
        b_vec = b_vec_s * y_scale
    else:
        b_vec = b_vec_s

    beta_out = (beta_s * y_scale) / x_scales if p_k > 0 else beta_s
    fitted_s = fitted_marg_s + (pre.Z_csc @ b_vec_s if pre.q_tot > 0 else 0.0)
    fitted = fitted_s * y_scale
    fitted_marginal = fitted_marg_s * y_scale
    residuals = y_arr - fitted

    vcov_s = (sigma_s * sigma_s) * ev.vcov_unscaled
    with np.errstate(over="ignore", invalid="ignore"):
        sv = np.float64(y_scale) / x_scales if p_k > 0 else np.empty(0, dtype=np.float64)
        vcov = (vcov_s * sv[:, None]) * sv[None, :] if p_k > 0 else vcov_s
    se_s = np.sqrt(np.maximum(np.diag(vcov_s), 0.0)) if p_k > 0 else np.empty(0, dtype=np.float64)
    se = se_s * (y_scale / x_scales) if p_k > 0 else np.empty(0, dtype=np.float64)
    t_val = np.where(se_s > 0.0, beta_s / se_s, math.nan) if p_k > 0 else np.empty(0, dtype=np.float64)

    df_crit = max(n_obs - p_k, 1) if reml else max(n_obs, 1)
    crit_shift = (
        (2.0 * float(df_crit) * math.log(y_scale) if y_scale != 1.0 else 0.0)
        + (2.0 * float(np.sum(np.log(x_scales))) if (reml and p_k > 0) else 0.0)
    )
    crit_orig = float(ev.crit) + crit_shift
    loglik = -0.5 * crit_orig
    df_model = p_k + len(theta) + 1
    aic = crit_orig + 2.0 * df_model
    bic = crit_orig + math.log(max(n_obs, 1)) * df_model

    with np.errstate(over="ignore"):
        sigma2_out = float(np.float64(sigma_out) * np.float64(sigma_out))

    result = LmmFitResult(
        beta=beta_out,
        se=se,
        t_val=t_val,
        df_satt=np.full(p_k, float(max(n_obs - p_k, 1)), dtype=np.float64),
        p_val=np.full(p_k, math.nan, dtype=np.float64),
        ci_lo=np.full(p_k, math.nan, dtype=np.float64),
        ci_hi=np.full(p_k, math.nan, dtype=np.float64),
        vcov=vcov,
        vcov_kr=None,
        sigma=sigma_out,
        sigma2=sigma2_out,
        theta=theta,
        u=ev.u,
        b=b_vec,
        fitted=fitted,
        fitted_marginal=fitted_marginal,
        residuals=residuals,
        deviance_or_reml=crit_orig,
        loglik=loglik,
        df_model=df_model,
        aic=aic,
        bic=bic,
        reml=reml,
        n_obs=n_obs,
        keep_cols=keep_cols,
        col_names=kept_names,
        var_corr=var_corr,
        ranef=ranef,
        r2_marginal=r2_marg,
        r2_conditional=r2_cond,
        is_singular=is_singular,
        converged=converged,
        messages=conv_msgs,
        pre=pre,
        blocks=blk_list,
        X_full=X_arr,
        y=y_arr,
        L_chol=ev.L_chol,
        y_scale=y_scale,
        x_scales=x_scales,
        beta_s=beta_s,
        sigma_s=sigma_s,
        vcov_s=vcov_s,
    )

    if p_k > 0:
        if compute_satterthwaite and len(blk_list) > 0:
            result.df_satt = satterthwaite_1d_dfs(result, np.eye(p_k, dtype=np.float64))
        result.p_val = np.array(
            [
                float(2.0 * stats.t.sf(abs(tv), df=dfv)) if math.isfinite(tv) else math.nan
                for tv, dfv in zip(result.t_val, result.df_satt)
            ],
            dtype=np.float64,
        )
        t_crit = np.array(
            [float(stats.t.ppf(0.5 + 0.5 * ci_level, df=dfv)) for dfv in result.df_satt],
            dtype=np.float64,
        )
        result.ci_lo = result.beta - t_crit * result.se
        result.ci_hi = result.beta + t_crit * result.se

    return result
