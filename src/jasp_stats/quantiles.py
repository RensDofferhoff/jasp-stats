"""R-parity sample quantiles (Hyndman & Fan types 1-9) and Silverman KDE bandwidth (`bw.nrd0`)."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

QuantileType = Literal[1, 2, 3, 4, 5, 6, 7, 8, 9]

_CONTINUOUS_AB: dict[int, tuple[float, float]] = {
    4: (0.0, 1.0),
    5: (0.5, 0.5),
    6: (0.0, 0.0),
    7: (1.0, 1.0),
    8: (1.0 / 3.0, 1.0 / 3.0),
    9: (3.0 / 8.0, 3.0 / 8.0),
}


def ordinal_quantile_type(qtype: int) -> int:
    """Official JASP `.ordinalQuantileType`: ordinal variables support only types 1 and 3 (else 3)."""
    return 1 if int(qtype) == 1 else 3


def r_quantile(
    values: np.ndarray | Sequence[float],
    probs: float | Sequence[float],
    *,
    qtype: int = 7,
) -> np.ndarray:
    """Compute sample quantiles matching R `stats::quantile(..., type=qtype)` for Hyndman & Fan types 1-9.

    Drops NaN (keeping +/-Inf like R `na.omit`) and always returns a 1-D `float64`
    NumPy array of length `len(probs)` (or length 1 for scalar `probs`).
    """
    p_arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.full(p_arr.shape, np.nan, dtype=np.float64)
    if n == 1:
        return np.full(p_arr.shape, float(arr[0]), dtype=np.float64)

    x = np.sort(arr)
    if float(x[0]) == float(x[-1]):
        return np.full(p_arr.shape, float(x[0]), dtype=np.float64)
    qt = int(qtype)
    if qt < 1 or qt > 9:
        raise ValueError(f"quantilesType must be in 1..9 (got {qtype})")

    eps_unit = float(np.finfo(np.float64).eps)
    out = np.empty(len(p_arr), dtype=np.float64)
    for idx, p in enumerate(p_arr.tolist()):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            out[idx] = math.nan
            continue
        if p == 0.0:
            out[idx] = float(x[0])
            continue
        if p == 1.0:
            out[idx] = float(x[-1])
            continue

        if qt == 1:
            nppm = n * p
            j = int(math.floor(nppm))
            if abs(nppm - j) <= 4.0 * eps_unit * max(1.0, abs(nppm)):
                k = max(1, min(n, j))
            else:
                k = max(1, min(n, j + 1))
            out[idx] = float(x[k - 1])
        elif qt == 2:
            nppm = n * p
            j = int(math.floor(nppm))
            if abs(nppm - j) <= 4.0 * eps_unit * max(1.0, abs(nppm)):
                lo = max(1, min(n, j))
                hi = max(1, min(n, j + 1))
                x_lo, x_hi = float(x[lo - 1]), float(x[hi - 1])
                if x_lo == x_hi:
                    out[idx] = x_lo
                else:
                    with np.errstate(invalid="ignore"):
                        out[idx] = 0.5 * (x_lo + x_hi)
            else:
                k = max(1, min(n, j + 1))
                out[idx] = float(x[k - 1])
        elif qt == 3:
            nppm = n * p - 0.5
            j = int(math.floor(nppm))
            exact_tie = abs(nppm - j) <= 4.0 * eps_unit * max(1.0, abs(nppm))
            if exact_tie and (j % 2 == 0):
                k = max(1, min(n, j))
            else:
                k = max(1, min(n, j + 1))
            out[idx] = float(x[k - 1])
        else:
            a, b = _CONTINUOUS_AB[qt]
            h = a + p * (n + 1.0 - a - b)
            if h <= 1.0:
                out[idx] = float(x[0])
            elif h >= n:
                out[idx] = float(x[-1])
            else:
                j = int(math.floor(h))
                g = h - j
                x_lo, x_hi = float(x[j - 1]), float(x[j])
                if g == 0.0 or x_lo == x_hi:
                    out[idx] = x_lo
                elif g == 1.0:
                    out[idx] = x_hi
                else:
                    with np.errstate(invalid="ignore"):
                        out[idx] = (1.0 - g) * x_lo + g * x_hi
    return out


def r_quantile_scalar(values: np.ndarray | Sequence[float], p: float, *, qtype: int = 7) -> float:
    """Scalar convenience wrapper around `r_quantile`."""
    return float(r_quantile(values, [p], qtype=qtype)[0])


def ordinal_quantile(
    ranks: np.ndarray,
    levels: Sequence[str],
    probs: Sequence[float],
    *,
    qtype: int = 7,
) -> list[str | None]:
    """Compute ordinal quantiles using type 1 or 3 (falling back to 3), mapping back to `levels`."""
    if len(ranks) == 0 or len(levels) == 0:
        return [None for _ in probs]
    eff_type = ordinal_quantile_type(qtype)
    qs = r_quantile(ranks.astype(np.float64), probs, qtype=eff_type)
    out: list[str | None] = []
    for q in qs.tolist():
        if not math.isfinite(q):
            out.append(None)
        else:
            idx = max(0, min(len(levels) - 1, int(round(q)) - 1))
            out.append(str(levels[idx]))
    return out


def _safe_std_1d(arr: np.ndarray, ddof: int = 1) -> float:
    n = len(arr)
    if n <= ddof:
        return math.nan
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale):
        return math.nan
    if scale == 0.0:
        return 0.0
    if 1e-100 < scale < 1e100:
        return float(np.std(arr, ddof=ddof))
    scaled = arr / scale
    dev = scaled - float(np.mean(scaled))
    dev_scale = float(np.max(np.abs(dev)))
    if dev_scale == 0.0:
        return 0.0
    return float(np.std(dev / dev_scale, ddof=ddof)) * dev_scale * scale


def bw_nrd0(values: np.ndarray | Sequence[float]) -> float:
    """R `stats::bw.nrd0` Silverman rule-of-thumb Gaussian KDE bandwidth."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1.0
    if bool(np.all(arr == arr[0])):
        hi = 0.0
        iqr_scale = 0.0
    else:
        hi = _safe_std_1d(arr, ddof=1)
        q75, q25 = r_quantile(arr, [0.75, 0.25], qtype=7).tolist()
        iqr_scale = (q75 - q25) / 1.34
    lo = min(hi, iqr_scale) if iqr_scale > 0.0 else hi
    if lo <= 0.0:
        if hi > 0.0:
            lo = hi
        elif abs(float(arr[0])) > 0.0:
            lo = abs(float(arr[0]))
        else:
            lo = 1.0
    return 0.9 * lo * (n ** (-0.2))
