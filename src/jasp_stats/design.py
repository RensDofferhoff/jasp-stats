"""Pure-NumPy R-parity contrast matrices, linear model design matrices, and custom contrast parsing."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import re
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

ContrastScheme = Literal["treatment", "sum", "helmert", "poly", "cell_means", "sas"]


# ── Contrast Matrices (R `contr.*` & Classic JASP Contrasts) ─────────────────


def sum_contrast_matrix(n_levels: int) -> np.ndarray:
    """R `contr.sum(n_levels)` coding matrix of shape `(n_levels, n_levels - 1)`."""
    k = int(n_levels)
    if k < 2:
        return np.zeros((max(k, 0), 0), dtype=np.float64)
    mat = np.zeros((k, k - 1), dtype=np.float64)
    for i in range(k - 1):
        mat[i, i] = 1.0
    mat[k - 1, :] = -1.0
    return mat


def helmert_contrast_matrix(n_levels: int) -> np.ndarray:
    """Unnormalized R `contr.helmert(n_levels)` coding matrix of shape `(n_levels, n_levels - 1)`."""
    k = int(n_levels)
    if k < 2:
        return np.zeros((max(k, 0), 0), dtype=np.float64)
    mat = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(k - 1):
        mat[: j + 1, j] = -1.0
        mat[j + 1, j] = float(j + 1)
    return mat


def poly_contrast_matrix(n_levels: int) -> np.ndarray:
    """Orthogonal polynomial contrast matrix matching R `contr.poly(n_levels)`."""
    k = int(n_levels)
    if k < 2:
        return np.zeros((max(k, 0), 0), dtype=np.float64)
    x = np.arange(1, k + 1, dtype=np.float64)
    x = x - float(np.mean(x))
    V = np.column_stack([x**d for d in range(k)])
    Q, _ = np.linalg.qr(V)
    cols: list[np.ndarray] = []
    for d in range(1, k):
        v = Q[:, d].copy()
        if v[-1] < 0.0:
            v = -v
        cols.append(v)
    return np.column_stack(cols)


def contrast_matrix(
    n_levels: int,
    scheme: ContrastScheme = "treatment",
    ref: int = 0,
) -> np.ndarray:
    """Build an R-compatible factor contrast coding matrix.

    Parameters
    ----------
    n_levels : int
        Number of factor levels `k >= 1`.
    scheme : {"treatment", "sum", "helmert", "poly", "cell_means", "sas"}
        Coding scheme:
        - `"treatment"`: dummy coding dropping reference level `ref` (default 0, R `contr.treatment`)
        - `"sas"`: treatment coding dropping the last level `k - 1` (R `contr.SAS`)
        - `"sum"`: deviation/sum-to-zero coding with last level `-1` (R `contr.sum`)
        - `"helmert"`: unnormalized Helmert coding (R `contr.helmert`)
        - `"poly"`: orthogonal polynomial coding (R `contr.poly`)
        - `"cell_means"`: full `k x k` identity indicator matrix
    ref : int
        Reference level index for `"treatment"` coding (supports negative indexing).
    """
    k = int(n_levels)
    if k < 1:
        raise ValueError(f"n_levels must be >= 1 (got {n_levels}).")
    sc = str(scheme).strip().lower()
    if sc == "cell_means":
        return np.eye(k, dtype=np.float64)
    if k == 1:
        return np.zeros((1, 0), dtype=np.float64)
    if sc == "treatment":
        r = ref + k if ref < 0 else ref
        if r < 0 or r >= k:
            raise ValueError(f"ref={ref} out of range for n_levels={k}.")
        keep = [i for i in range(k) if i != r]
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for col_j, lvl_i in enumerate(keep):
            mat[lvl_i, col_j] = 1.0
        return mat
    if sc == "sas":
        return contrast_matrix(k, scheme="treatment", ref=k - 1)
    if sc == "sum":
        return sum_contrast_matrix(k)
    if sc == "helmert":
        return helmert_contrast_matrix(k)
    if sc in ("poly", "polynomial"):
        return poly_contrast_matrix(k)
    raise ValueError(f"Unsupported contrast scheme '{scheme}'.")


def build_contrast_matrix(
    levels: Sequence[str],
    contrast_type: str,
) -> tuple[np.ndarray, list[str]] | None:
    """Build Classic JASP planned-contrast weight matrix `(k, k-1)` and comparison labels.

    Supports `"deviation"`, `"simple"`, `"Helmert"` / `"helmert"`, `"repeated"`,
    `"difference"`, and `"polynomial"`.
    """
    lvls = [str(lv) for lv in levels]
    k = len(lvls)
    if k < 2:
        return None
    ct = contrast_type.strip().lower()
    if ct == "deviation":
        mat = np.full((k, k - 1), -1.0 / k, dtype=np.float64)
        for i in range(1, k):
            mat[i, i - 1] = (k - 1.0) / k
        grand_lbl = ", ".join(lvls)
        names = [f"{lv} - {grand_lbl}" for lv in lvls[1:]]
    elif ct == "simple":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for i in range(k - 1):
            mat[0, i] = -1.0
            mat[i + 1, i] = 1.0
        names = [f"{lv} - {lvls[0]}" for lv in lvls[1:]]
    elif ct == "helmert":
        h = helmert_contrast_matrix(k)
        h = h / np.max(np.abs(h), axis=0, keepdims=True)
        mat = np.flip(h).copy()
        names = [f"{lvls[i]} - {', '.join(lvls[i + 1:])}" for i in range(k - 1)]
    elif ct == "repeated":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for i in range(k - 1):
            mat[i, i] = 1.0
            mat[i + 1, i] = -1.0
        names = [f"{lvls[i]} - {lvls[i + 1]}" for i in range(k - 1)]
    elif ct == "difference":
        h = helmert_contrast_matrix(k)
        mat = h / np.max(np.abs(h), axis=0, keepdims=True)
        names = [f"{lvls[i + 1]} - {', '.join(lvls[: i + 1])}" for i in range(k - 1)]
    elif ct == "polynomial":
        mat = poly_contrast_matrix(k)
        poly_names = [
            "linear",
            "quadratic",
            "cubic",
            "quartic",
            "quintic",
            "sextic",
            "septic",
            "octic",
        ]
        names = [
            poly_names[i] if i < len(poly_names) else f"degree {i + 1} polynomial"
            for i in range(mat.shape[1])
        ]
    else:
        return None
    return mat, names


# ── Pure-NumPy Design Matrix Builder ─────────────────────────────────────────


def _format_level_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv) and fv.is_integer():
            return str(int(fv))
        return str(fv)
    return str(val)


def _encode_factor_column(
    raw: np.ndarray | Sequence[Any],
    explicit_levels: Sequence[str] | None,
) -> tuple[list[str], np.ndarray]:
    arr = np.asarray(raw)
    if explicit_levels is not None:
        levels = [str(lv) for lv in explicit_levels]
        lvl_to_idx = {lv: i for i, lv in enumerate(levels)}
        str_vals = [_format_level_value(v) for v in arr.tolist()]
        if all(s in lvl_to_idx for s in str_vals):
            codes = np.array([lvl_to_idx[s] for s in str_vals], dtype=np.int64)
            return levels, codes
        # Allow pre-encoded 0-based integer codes when strings don't match level labels
        if np.issubdtype(arr.dtype, np.integer):
            codes = arr.astype(np.int64)
            if codes.size == 0 or (int(np.min(codes)) >= 0 and int(np.max(codes)) < len(levels)):
                return levels, codes
        missing = sorted({s for s in str_vals if s not in lvl_to_idx})
        raise ValueError(f"Observed factor level(s) {missing} not in explicit factor_levels={levels}.")

    # Preserve order of first appearance (never silently sort alphabetically!)
    str_vals = [_format_level_value(v) for v in arr.tolist()]
    levels = list(dict.fromkeys(str_vals))
    lvl_to_idx = {lv: i for i, lv in enumerate(levels)}
    codes = np.array([lvl_to_idx[s] for s in str_vals], dtype=np.int64)
    return levels, codes


def _factor_col_suffixes(levels: list[str], scheme: ContrastScheme, ref: int) -> list[str]:
    k = len(levels)
    if scheme == "cell_means":
        return list(levels)
    if scheme == "treatment":
        r = ref + k if ref < 0 else ref
        return [levels[i] for i in range(k) if i != r]
    if scheme == "sas":
        return list(levels[:-1])
    if scheme == "poly":
        poly_tags = [".L", ".Q", ".C"]
        return [poly_tags[i] if i < 3 else f"^{i + 1}" for i in range(k - 1)]
    return [str(i + 1) for i in range(k - 1)]


@dataclass
class DesignMatrixResult:
    """Result of `build_design_matrix`: pure-NumPy design matrix and term metadata."""

    X: np.ndarray
    col_names: list[str]
    assign: list[int]
    term_slices: list[slice]
    term_col_indices: list[list[int]]
    term_labels: list[str]
    factor_levels: dict[str, list[str]]
    has_intercept: bool


def build_design_matrix(
    data: Mapping[str, np.ndarray | Sequence[Any]],
    terms: Sequence[Sequence[str] | str],
    *,
    factors: Sequence[str] = (),
    factor_levels: Mapping[str, Sequence[str]] | None = None,
    contrast: ContrastScheme | Mapping[str, ContrastScheme] = "treatment",
    ref: int | Mapping[str, int] = 0,
    intercept: bool = True,
    display_names: Mapping[str, str] | None = None,
    interaction_sep: str = ":",
) -> DesignMatrixResult:
    """Construct an R-compatible design matrix from a pure dict of NumPy/Python sequences.

    Zero Polars/SDK dependency. Supports explicit `factor_levels` ordering (never sorts
    categorical levels alphabetically), `treatment`/`sum`/`helmert`/`poly`/`cell_means`/`sas`
    contrasts, numeric covariates, quadratic numeric terms (`[x, x]`), interaction terms,
    and intercept toggle.
    """
    if not data:
        raise ValueError("data mapping cannot be empty.")
    first_val = next(iter(data.values()))
    n = len(first_val)
    for k_name, v_arr in data.items():
        if len(v_arr) != n:
            raise ValueError(f"Column '{k_name}' has length {len(v_arr)} != {n}.")

    # Normalize term list: accept ["A", "B", "A:B"] or [["A"], ["B"], ["A", "B"]]
    parsed_terms: list[list[str]] = []
    for raw_t in terms:
        if isinstance(raw_t, str):
            comps = [c.strip() for c in raw_t.replace("*", ":").split(":") if c.strip()]
        else:
            comps = [str(c) for c in raw_t]
        if comps:
            parsed_terms.append(comps)

    fl_in = factor_levels or {}
    fac_set = set(factors) | set(fl_in.keys())
    # Auto-detect non-numeric columns referenced in terms as factors
    referenced = {c for t in parsed_terms for c in t}
    for col in referenced:
        if col not in data:
            raise KeyError(f"Term references column '{col}' which is not present in data.")
        if col not in fac_set:
            arr_chk = np.asarray(data[col])
            if not (
                np.issubdtype(arr_chk.dtype, np.number) and not np.issubdtype(arr_chk.dtype, np.bool_)
            ):
                fac_set.add(col)

    encoded_levels: dict[str, list[str]] = {}
    encoded_codes: dict[str, np.ndarray] = {}
    num_vecs: dict[str, np.ndarray] = {}

    for col in referenced:
        if col in fac_set:
            lvls, codes = _encode_factor_column(data[col], fl_in.get(col))
            encoded_levels[col] = lvls
            encoded_codes[col] = codes
        else:
            num_vecs[col] = np.asarray(data[col], dtype=np.float64).ravel()

    disp = display_names or {}

    def _scheme_for(col: str) -> ContrastScheme:
        if isinstance(contrast, Mapping):
            return contrast.get(col, "treatment")
        return contrast

    def _ref_for(col: str) -> int:
        if isinstance(ref, Mapping):
            return int(ref.get(col, 0))
        return int(ref)

    present_canon = {tuple(sorted(t)) for t in parsed_terms}
    cols_list: list[np.ndarray] = []
    col_names: list[str] = []
    assign: list[int] = []
    term_slices: list[slice] = []
    term_col_indices: list[list[int]] = []
    term_labels: list[str] = []

    cursor = 0
    if intercept:
        cols_list.append(np.ones((n, 1), dtype=np.float64))
        col_names.append("(Intercept)")
        assign.append(0)
        cursor = 1

    first_no_intercept_factor_expanded = False

    for t_idx, comps in enumerate(parsed_terms, start=1):
        t_lbl = interaction_sep.join(disp.get(c, c) for c in comps)
        term_labels.append(t_lbl)
        start_c = cursor

        # Quadratic numeric term [x, x]
        if len(comps) == 2 and comps[0] == comps[1] and comps[0] not in fac_set:
            v = num_vecs[comps[0]] ** 2
            cols_list.append(v[:, None])
            col_names.append(f"I({disp.get(comps[0], comps[0])}^2)")
            assign.append(t_idx)
            cursor += 1
            term_slices.append(slice(start_c, cursor))
            term_col_indices.append(list(range(start_c, cursor)))
            continue

        fac_in_term = [c for c in comps if c in fac_set]
        comp_mats: list[np.ndarray] = []
        comp_names: list[list[str]] = []

        for c in comps:
            d_name = disp.get(c, c)
            if c not in fac_set:
                comp_mats.append(num_vecs[c][:, None])
                comp_names.append([d_name])
                continue

            lvls = encoded_levels[c]
            codes = encoded_codes[c]
            k = len(lvls)
            sc = _scheme_for(c)
            rf = _ref_for(c)

            use_full = sc == "cell_means"
            if (
                not use_full
                and not intercept
                and not first_no_intercept_factor_expanded
                and len(comps) == 1
            ):
                use_full = True
                first_no_intercept_factor_expanded = True
            elif not use_full and sc == "sum" and len(fac_in_term) > 1:
                other_facs = tuple(sorted(f for f in fac_in_term if f != c))
                if other_facs not in present_canon:
                    use_full = True

            eff_sc: ContrastScheme = "cell_means" if use_full else sc
            cmat = contrast_matrix(k, scheme=eff_sc, ref=rf)
            comp_mats.append(cmat[codes])
            suffixes = _factor_col_suffixes(lvls, eff_sc, rf)
            comp_names.append([f"{d_name}{suf}" for suf in suffixes])

        if not comp_mats or any(m.shape[1] == 0 for m in comp_mats):
            term_slices.append(slice(start_c, start_c))
            term_col_indices.append([])
            continue

        # Khatri-Rao interaction product preserving R column ordering (earlier factor varies fastest)
        cur_mat = comp_mats[0]
        cur_names = comp_names[0]
        for nxt_mat, nxt_names in zip(comp_mats[1:], comp_names[1:]):
            new_cols: list[np.ndarray] = []
            new_names: list[str] = []
            for j in range(nxt_mat.shape[1]):
                for i in range(cur_mat.shape[1]):
                    new_cols.append(cur_mat[:, i] * nxt_mat[:, j])
                    new_names.append(f"{cur_names[i]}{interaction_sep}{nxt_names[j]}")
            cur_mat = np.column_stack(new_cols)
            cur_names = new_names

        w = cur_mat.shape[1]
        cols_list.append(cur_mat)
        col_names.extend(cur_names)
        assign.extend([t_idx] * w)
        cursor += w
        term_slices.append(slice(start_c, cursor))
        term_col_indices.append(list(range(start_c, cursor)))

    X = np.hstack(cols_list) if cols_list else np.empty((n, 0), dtype=np.float64)
    return DesignMatrixResult(
        X=X,
        col_names=col_names,
        assign=assign,
        term_slices=term_slices,
        term_col_indices=term_col_indices,
        term_labels=term_labels,
        factor_levels=encoded_levels,
        has_intercept=intercept,
    )


def qr_independent_cols(X: np.ndarray, tol: float = 1e-7) -> list[int]:
    """Select linearly independent columns left-to-right via scale-invariant Modified Gram-Schmidt."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return []
    q_cols: list[np.ndarray] = []
    keep: list[int] = []
    for j in range(arr.shape[1]):
        v_raw = arr[:, j]
        v_max = float(np.max(np.abs(v_raw))) if v_raw.size else 0.0
        if not math.isfinite(v_max) or v_max <= 0.0:
            continue
        v = v_raw / v_max
        orig_norm = float(np.linalg.norm(v))
        if orig_norm <= 1e-12:
            continue
        for q in q_cols:
            v = v - float(np.dot(q, v)) * q
        rem = float(np.linalg.norm(v))
        if rem > tol * orig_norm:
            q_cols.append(v / rem)
            keep.append(j)
    return keep


# ── Custom Contrast Parser ───────────────────────────────────────────────────

_FRAC_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*/\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$")


def _default_parse_number(expr: str) -> float:
    s = expr.strip()
    if not s:
        return 0.0
    m = _FRAC_RE.match(s)
    if m:
        num = float(m.group(1))
        den = float(m.group(2))
        if den == 0.0:
            raise ValueError(f"Division by zero in contrast weight '{expr}'.")
        return num / den
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite contrast weight '{expr}'.")
    return val


def parse_custom_contrasts(
    raw: Any,
    eval_fn: Callable[[str], float] | None = None,
    *,
    expected_levels: Sequence[str] | None = None,
) -> list[tuple[str, list[float]]]:
    """Parse custom contrast rows into `[(name, weights), ...]`.

    Accepts a sequence of dicts of the form `{"isContrast": True, "name": "...", "values": [...]}`
    (optionally carrying `"levels"` to reorder weights to match `expected_levels`), or plain
    sequences of numeric/string weights. Accepts an optional `eval_fn(expr: str) -> float`
    callback for formula evaluation; defaults to safe numeric / `a/b` fraction parsing.
    """
    if not isinstance(raw, (list, tuple)) or not raw:
        return []

    parse_num = eval_fn if eval_fn is not None else _default_parse_number
    exp_lvls = [str(lv) for lv in expected_levels] if expected_levels is not None else None
    qml_levels: list[str] | None = None
    out: list[tuple[str, list[float]]] = []

    for item in raw:
        if isinstance(item, Mapping):
            if not bool(item.get("isContrast", True)):
                lv = item.get("levels") or item.get("values")
                if isinstance(lv, (list, tuple)) and (exp_lvls is None or len(lv) == len(exp_lvls)):
                    qml_levels = [str(x) for x in lv]
                continue
            vals_raw = item.get("values")
            if not isinstance(vals_raw, (list, tuple)) or not vals_raw:
                continue
            name = str(item.get("name") or f"Contrast {len(out) + 1}")
            item_lv_raw = item.get("levels")
        elif isinstance(item, (list, tuple, np.ndarray)):
            vals_raw = list(item)
            if not vals_raw:
                continue
            name = f"Contrast {len(out) + 1}"
            item_lv_raw = None
        else:
            continue

        weights: list[float] = []
        valid = True
        for x in vals_raw:
            if isinstance(x, (int, float, np.integer, np.floating)):
                fv = float(x)
                if not math.isfinite(fv):
                    valid = False
                    break
                weights.append(fv)
            else:
                s = str(x or "").strip()
                if not s:
                    weights.append(0.0)
                else:
                    try:
                        fv = float(parse_num(s))
                    except (TypeError, ValueError):
                        valid = False
                        break
                    if not math.isfinite(fv):
                        valid = False
                        break
                    weights.append(fv)

        if not valid or all(w == 0.0 for w in weights):
            continue

        if exp_lvls is not None:
            if len(weights) != len(exp_lvls):
                continue
            src_lv = (
                [str(x) for x in item_lv_raw]
                if isinstance(item_lv_raw, (list, tuple)) and len(item_lv_raw) == len(exp_lvls)
                else qml_levels
            )
            if src_lv is not None and src_lv != exp_lvls and set(src_lv) == set(exp_lvls):
                pos = {lv: i for i, lv in enumerate(src_lv)}
                weights = [weights[pos[lv]] for lv in exp_lvls]

        out.append((name, weights))

    return out
