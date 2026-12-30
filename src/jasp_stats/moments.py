"""Overflow- and underflow-safe sample moments across the full IEEE-754 float64 dynamic range."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def safe_mean(values: np.ndarray | Sequence[float]) -> float:
    """Overflow-safe arithmetic mean for finite 1-D arrays (returns `nan` if empty or non-finite)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0 or not bool(np.all(np.isfinite(arr))):
        return math.nan
    with np.errstate(over="ignore", invalid="ignore"):
        mu = float(np.mean(arr))
    if math.isfinite(mu):
        return mu
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0 or not math.isfinite(scale):
        return math.nan
    return float(np.mean(arr / scale)) * scale


def safe_scale_vec(values: np.ndarray | Sequence[float]) -> tuple[np.ndarray, float, float]:
    """Return `(centered_scaled, mean, scale)` where `scale = max(|x - mean|)`.

    Safe across `1e-300 .. 1e+300` without squaring overflow or underflow.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return np.zeros_like(arr), math.nan, 0.0
    mu = safe_mean(arr)
    if not math.isfinite(mu):
        return np.zeros_like(arr), math.nan, 0.0
    if bool(np.all(arr == arr[0])):
        return np.zeros_like(arr), float(arr[0]), 0.0
    d = arr - mu
    sc = float(np.max(np.abs(d)))
    if sc == 0.0 or not math.isfinite(sc):
        return np.zeros_like(arr), mu, 0.0
    return d / sc, mu, sc


def safe_std(values: np.ndarray | Sequence[float], ddof: int = 1) -> float:
    """Scale-invariant standard deviation avoiding overflow on `1e200` and underflow on `1e-200`."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n <= ddof or not bool(np.all(np.isfinite(arr))):
        return math.nan
    if bool(np.all(arr == arr[0])):
        return 0.0
    mu = safe_mean(arr)
    if not math.isfinite(mu):
        return math.nan
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return math.nan
    ds = d / scale
    return float(scale * math.sqrt(float(np.dot(ds, ds)) / float(n - ddof)))


def safe_var(values: np.ndarray | Sequence[float], ddof: int = 1) -> float:
    """Scale-safe sample variance (returns `inf` without warning only when `sd^2` overflows float64)."""
    sd = safe_std(values, ddof=ddof)
    if not math.isfinite(sd):
        return math.nan
    with np.errstate(over="ignore"):
        return float(sd * sd)


def safe_mean_and_std(values: np.ndarray | Sequence[float], ddof: int = 1) -> tuple[float, float]:
    """Compute `(mean, std)` simultaneously without squaring overflow or underflow."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0 or not bool(np.all(np.isfinite(arr))):
        return (math.nan, math.nan)
    mu = safe_mean(arr)
    if not math.isfinite(mu):
        return (math.nan, math.nan)
    if n <= ddof:
        return (mu, math.nan)
    if bool(np.all(arr == arr[0])):
        return (mu, 0.0)
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return (mu, 0.0)
    if not math.isfinite(scale):
        return (mu, math.nan)
    ds = d / scale
    sd = float(scale * math.sqrt(float(np.dot(ds, ds)) / float(n - ddof)))
    return (mu, sd)


def safe_cov_pair(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    ddof: int = 1,
) -> float:
    """Scale-safe sample covariance between two equal-length finite arrays."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    n = ax.size
    if n != ay.size or n <= ddof:
        return math.nan
    if not (bool(np.all(np.isfinite(ax))) and bool(np.all(np.isfinite(ay)))):
        return math.nan
    ux, _, sx = safe_scale_vec(ax)
    uy, _, sy = safe_scale_vec(ay)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    sc_cov = float(np.dot(ux, uy)) / float(n - ddof)
    with np.errstate(over="ignore"):
        return float((np.float64(sc_cov) * np.float64(sx)) * np.float64(sy))


def cov2cor(cov: np.ndarray) -> np.ndarray:
    """Convert a square covariance matrix to a correlation matrix safely."""
    v = np.asarray(cov, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] != v.shape[1]:
        raise ValueError("cov2cor requires a square 2-D matrix.")
    d = np.sqrt(np.maximum(np.diag(v), 0.0))
    d_safe = np.where(d > 0.0, d, 1.0)
    r = v / np.outer(d_safe, d_safe)
    np.fill_diagonal(r, np.where(d > 0.0, 1.0, np.nan))
    return r
