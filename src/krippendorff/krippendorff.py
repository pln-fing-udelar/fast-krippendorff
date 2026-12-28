"""
Fast computation of Krippendorff's alpha inter-rater reliability measure, bootstrap confidence
intervals (`bootstrap_ci`), tabular conversion (`table_to_value_counts`), and specialized distance
metric factories (`circular_metric`, `bipolar_metric`, `polar_metric`, `pairwise_metric`, `distance_matrix`).

For more information, see: https://en.wikipedia.org/wiki/Krippendorff%27s_alpha

The module naming follows the one from the Wikipedia link.
"""

import math
import numbers
import warnings
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any, Generic, Literal, NamedTuple, Protocol, TypeVar, overload

import numpy as np
import numpy.typing as npt

DEFAULT_DTYPE = np.float64

__all__ = [
    "DEFAULT_DTYPE",
    "AlphaResult",
    "BootstrapResult",
    "CodersAxis",
    "DistanceMetric",
    "InsufficientRatingsError",
    "KrippendorffResult",
    "LevelOfMeasurement",
    "MetricResultScalarType",
    "ResultScalarType",
    "ValueScalarType",
    "ZeroDivision",
    "ZeroExpectedDisagreementError",
    "alpha",
    "bipolar_metric",
    "bootstrap_ci",
    "circular_metric",
    "distance_matrix",
    "pairwise_metric",
    "polar_metric",
    "table_to_value_counts",
]


ResultScalarType = TypeVar("ResultScalarType", bound=float | complex | np.inexact)


class AlphaResult(NamedTuple, Generic[ResultScalarType]):
    """Result of Krippendorff's alpha calculation when agreement components are requested.

    Attributes
    ----------
    alpha : float, complex, or np.inexact
        Krippendorff's alpha agreement measure.
    d_o : float, complex, or np.inexact
        Observed disagreement ($D_o$).
    d_e : float, complex, or np.inexact
        Expected disagreement ($D_e$) under chance agreement.
    """

    alpha: ResultScalarType
    d_o: ResultScalarType
    d_e: ResultScalarType

    @property
    def do(self) -> ResultScalarType:
        """Alias for `d_o` (observed disagreement)."""
        return self.d_o

    @property
    def de(self) -> ResultScalarType:
        """Alias for `d_e` (expected disagreement)."""
        return self.d_e


KrippendorffResult = AlphaResult


class BootstrapResult(NamedTuple):
    """Result of Krippendorff's alpha bootstrap confidence interval calculation.

    Attributes
    ----------
    alpha : float
        Observed point estimate of Krippendorff's alpha on the original sample.
    confidence_interval : tuple[float, float]
        Bootstrap confidence interval `(ci_low, ci_high)`.
    standard_error : float
        Bootstrap standard error of alpha (sample standard deviation of bootstrap replicates).
    q_value : float or None
        Krippendorff's q-value: empirical probability that the true reliability falls below
        `alternative_threshold` ($q = P(\\alpha^* < \\alpha_{\\text{min}})$). When degenerate resamples
        occur (omitted with a warning), $q$ is estimated conditionally over all valid resamples:
        $P(\\alpha^* < \\alpha_{\\text{min}} \\mid \\alpha^* \\text{ is defined})$.
        None if `alternative_threshold` was not provided.
    resamples : ndarray or None
        Array of bootstrap estimates of shape `(n_resamples,)` (with `NaN` entries for any
        degenerate resamples) if `return_distribution` is True, otherwise None.
    """

    alpha: float
    confidence_interval: tuple[float, float]
    standard_error: float
    q_value: float | None = None
    resamples: npt.NDArray[np.floating] | None = None

    @property
    def ci_low(self) -> float:
        """Alias for lower confidence interval bound."""
        return self.confidence_interval[0]

    @property
    def ci_high(self) -> float:
        """Alias for upper confidence interval bound."""
        return self.confidence_interval[1]


ValueScalarType = TypeVar("ValueScalarType", bound=np.generic)
MetricResultScalarType = TypeVar("MetricResultScalarType", bound=np.inexact)


class DistanceMetric(Protocol):
    def __call__(
        self,
        v1: npt.NDArray[ValueScalarType],
        v2: npt.NDArray[ValueScalarType],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[MetricResultScalarType],
        dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[MetricResultScalarType]:
        """Computes the distance for two arrays element-wise.

        Parameters
        ----------
        v1 : ndarray
            First array of values.

        v2 : ndarray
            Second array of values. If `v1.shape != v2.shape`, they must be broadcastable to a common shape (which
            becomes the shape of the output).

        i1 : ndarray
            Ordinal indices of the first array (with the same shape).

        i2 : ndarray
            Ordinal indices of the second array (with the same shape).

        n_v : ndarray, with shape (V,)
            Number of pairable elements for each value.

        dtype : data-type
            Result and computation data-type.

        Returns
        -------
        d : ndarray, with shape (A, B)
            Distance between `v1` and `v2`, element-wise.
        """


LevelOfMeasurement = (
    Literal["nominal", "ordinal", "interval", "ratio", "circular", "bipolar", "polar", "jaccard", "masi"]
    | DistanceMetric
)
CodersAxis = Literal[0, 1, "rows", "columns", "row", "col", "cols"]
ZeroDivision = Literal["raise", "nan"] | float | np.floating | np.integer


class InsufficientRatingsError(ValueError):
    """Raised when there are not enough pairable ratings or valid bootstrap resamples to compute alpha."""


class ZeroExpectedDisagreementError(ValueError):
    """Raised when expected disagreement (D_e) is zero, making Krippendorff's alpha undefined."""


def _parse_zero_division(zero_division: ZeroDivision) -> float | None:
    """Validate zero_division and return None for 'raise' or the fallback float value."""
    if zero_division == "raise":
        return None
    if zero_division == "nan":
        return math.nan
    if isinstance(zero_division, (int, float, np.integer, np.floating)) and not isinstance(
        zero_division, (bool, np.bool_)
    ):
        val = float(zero_division)
        if not math.isinf(val):
            return val
    raise ValueError(f"Invalid zero_division {zero_division!r}. Expected 'raise', 'nan', or a finite real number.")


def _zero_de_result(d_o: Any, dtype: np.dtype, zero_val: float | None) -> AlphaResult[Any]:
    """Raise ZeroExpectedDisagreementError or return a fallback AlphaResult when D_e == 0."""
    if zero_val is None:
        raise ZeroExpectedDisagreementError("Expected disagreement is zero, making Krippendorff's alpha undefined.")
    return AlphaResult(alpha=dtype.type(zero_val), d_o=dtype.type(d_o), d_e=dtype.type(0.0))


def _nominal_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[MetricResultScalarType],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for nominal data."""
    return (v1 != v2).astype(dtype)


def _ordinal_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[np.number],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for ordinal data."""
    dt = np.dtype(dtype)
    n_v_typed = n_v.astype(dt, copy=False)
    i1, i2 = np.minimum(i1, i2), np.maximum(i1, i2)

    ranges = np.dstack((i1, i2 + 1))
    padded_n_v = np.concatenate((n_v_typed, np.zeros(1, dtype=dt)))
    sums_between_indices = np.add.reduceat(padded_n_v, ranges.reshape(-1))[::2].reshape(*i1.shape)

    return ((sums_between_indices - np.divide(n_v_typed[i1] + n_v_typed[i2], dt.type(2), dtype=dt)) ** 2).astype(
        dtype, copy=False
    )


def _needs_object_int_arithmetic(v1: npt.NDArray, v2: npt.NDArray, calc_dtype: np.dtype) -> bool:
    """Return True if integer operands cannot be represented losslessly in calc_dtype."""
    if not (np.issubdtype(v1.dtype, np.integer) or np.issubdtype(v2.dtype, np.integer)):
        return False
    if not np.issubdtype(calc_dtype, np.inexact):
        return True
    max_exact = _max_exact_int(calc_dtype)
    for arr in (v1, v2):
        if np.issubdtype(arr.dtype, np.integer) and arr.size > 0:
            if int(np.min(arr)) <= -max_exact or int(np.max(arr)) >= max_exact:
                return True
    return False


def _interval_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[np.number],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for interval data."""
    calc_dtype = np.result_type(v1.dtype, v2.dtype, dtype)
    if _needs_object_int_arithmetic(v1, v2, calc_dtype):
        diff = (v1.astype(object) - v2.astype(object)).astype(calc_dtype)
    else:
        diff = v1.astype(calc_dtype) - v2.astype(calc_dtype)
    return (diff**2).astype(dtype)


def _ratio_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[np.number],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for ratio data."""
    calc_dtype = np.result_type(v1.dtype, v2.dtype, dtype)
    if _needs_object_int_arithmetic(v1, v2, calc_dtype):
        v1_obj = v1.astype(object)
        v2_obj = v2.astype(object)
        diff = (v1_obj - v2_obj).astype(calc_dtype)
        v1_plus_v2 = (v1_obj + v2_obj).astype(calc_dtype)
    else:
        v1_c = v1.astype(calc_dtype)
        v2_c = v2.astype(calc_dtype)
        with np.errstate(over="ignore"):
            diff = v1_c - v2_c
            v1_plus_v2 = v1_c + v2_c
        if (
            np.issubdtype(calc_dtype, np.inexact)
            and np.isfinite(v1_c).all()
            and np.isfinite(v2_c).all()
            and not (np.isfinite(diff).all() and np.isfinite(v1_plus_v2).all())
        ):
            scale = np.maximum(np.abs(v1_c), np.abs(v2_c))
            v1_s = np.divide(v1_c, scale, out=np.zeros(scale.shape, dtype=calc_dtype), where=scale > 0)
            v2_s = np.divide(v2_c, scale, out=np.zeros(scale.shape, dtype=calc_dtype), where=scale > 0)
            diff = v1_s - v2_s
            v1_plus_v2 = v1_s + v2_s
    return (
        np.divide(
            diff,
            v1_plus_v2,
            out=np.zeros(np.broadcast(v1, v2).shape, dtype=calc_dtype),
            where=v1_plus_v2 != 0,
            dtype=calc_dtype,
        )
        ** 2
    ).astype(dtype)


_SET_MATRIX_MAX_ELEMENTS = 5_000_000


def _as_frozenset(val: Any, metric_name: str) -> frozenset[Any]:
    """Validate and normalize a set-valued element for Jaccard/MASI metrics."""
    if not isinstance(val, (set, frozenset)):
        raise ValueError(f"Level of measurement {metric_name!r} requires set-valued ratings (set or frozenset).")
    return _normalize_scalar(val)


def _build_set_indicator_matrix(sets: list[frozenset[Any]], label_to_idx: dict[Any, int]) -> npt.NDArray[np.float64]:
    """Build a binary (len(sets), len(label_to_idx)) indicator matrix for vectorized set intersections."""
    mat = np.zeros((len(sets), len(label_to_idx)), dtype=np.float64)
    for i, s in enumerate(sets):
        if s:
            mat[i, [label_to_idx[elem] for elem in s]] = 1.0
    return mat


def _set_cardinalities_2d_broadcast(
    flat1: list[frozenset[Any]],
    flat2: list[frozenset[Any]],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Compute pairwise (inter, sizes1, sizes2) for (V1, 1) vs (1, V2) set arrays."""
    sizes1 = np.array([len(s) for s in flat1], dtype=np.int64)[:, np.newaxis]
    sizes2 = np.array([len(s) for s in flat2], dtype=np.int64)[np.newaxis, :]
    same_operands = len(flat1) == len(flat2) and flat1 == flat2
    label_to_idx: dict[Any, int] = {}
    for s in flat1 if same_operands else (*flat1, *flat2):
        for elem in s:
            if elem not in label_to_idx:
                label_to_idx[elem] = len(label_to_idx)
    n_labels = len(label_to_idx)
    if n_labels == 0:
        return np.zeros((len(flat1), len(flat2)), dtype=np.int64), sizes1, sizes2
    if (len(flat1) + len(flat2)) * n_labels <= _SET_MATRIX_MAX_ELEMENTS:
        m1 = _build_set_indicator_matrix(flat1, label_to_idx)
        m2 = m1 if same_operands else _build_set_indicator_matrix(flat2, label_to_idx)
        inter = np.rint(m1 @ m2.T).astype(np.int64)
        return inter, sizes1, sizes2
    inter = np.empty((len(flat1), len(flat2)), dtype=np.int64)
    for i, s1 in enumerate(flat1):
        for j, s2 in enumerate(flat2):
            inter[i, j] = len(s1 & s2)
    return inter, sizes1, sizes2


def _set_cardinalities(
    v1: npt.NDArray[Any],
    v2: npt.NDArray[Any],
    metric_name: str,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Compute pairwise (inter, sizes1, sizes2) integer arrays for set-valued operands."""
    flat1 = [_as_frozenset(x, metric_name) for x in v1.flat]
    flat2 = [_as_frozenset(x, metric_name) for x in v2.flat]
    if v1.ndim == 2 and v2.ndim == 2 and v1.shape[1] == 1 and v2.shape[0] == 1:
        return _set_cardinalities_2d_broadcast(flat1, flat2)

    arr1 = np.empty(v1.shape, dtype=object)
    arr1.flat[:] = flat1
    arr2 = np.empty(v2.shape, dtype=object)
    arr2.flat[:] = flat2
    b1, b2 = np.broadcast_arrays(arr1, arr2)
    inter = np.empty(b1.shape, dtype=np.int64)
    sizes1 = np.empty(b1.shape, dtype=np.int64)
    sizes2 = np.empty(b1.shape, dtype=np.int64)
    for idx in np.ndindex(b1.shape):
        s1 = b1[idx]
        s2 = b2[idx]
        sizes1[idx] = len(s1)
        sizes2[idx] = len(s2)
        inter[idx] = len(s1 & s2)
    return inter, sizes1, sizes2


def _jaccard_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[np.number],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for set-valued (multi-label) data using Jaccard distance."""
    inter, sizes1, sizes2 = _set_cardinalities(v1, v2, "jaccard")
    union = sizes1 + sizes2 - inter
    real_dtype = np.empty((), dtype=dtype).real.dtype
    calc_dtype = np.float64 if np.issubdtype(real_dtype, np.floating) and real_dtype.itemsize < 8 else real_dtype
    res = np.divide(
        (union - inter).astype(calc_dtype),
        union.astype(calc_dtype),
        out=np.zeros(union.shape, dtype=calc_dtype),
        where=union > 0,
    )
    return res.astype(dtype)


def _masi_metric(
    v1: npt.NDArray[ValueScalarType],
    v2: npt.NDArray[ValueScalarType],
    i1: npt.NDArray[np.int_],
    i2: npt.NDArray[np.int_],
    n_v: npt.NDArray[np.number],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Metric for set-valued (multi-label) data using Passonneau's (2006) MASI distance."""
    inter, sizes1, sizes2 = _set_cardinalities(v1, v2, "masi")
    union = sizes1 + sizes2 - inter
    # Monotonicity numerator m_num in {0, 1, 2, 3} representing M = m_num / 3:
    #   0 (disjoint), 1 (partial overlap), 2 (strict subset/superset), 3 (identical).
    m_num = np.where(inter > 0, 1 + (inter == sizes1).astype(np.int64) + (inter == sizes2).astype(np.int64), 0)
    real_dtype = np.empty((), dtype=dtype).real.dtype
    calc_dtype = np.float64 if np.issubdtype(real_dtype, np.floating) and real_dtype.itemsize < 8 else real_dtype
    res = np.divide(
        (3 * union - m_num * inter).astype(calc_dtype),
        (3 * union).astype(calc_dtype),
        out=np.zeros(union.shape, dtype=calc_dtype),
        where=union > 0,
    )
    return res.astype(dtype)


setattr(_nominal_metric, "marginal_dependent", False)  # noqa: B010
setattr(_ordinal_metric, "marginal_dependent", True)  # noqa: B010
setattr(_interval_metric, "marginal_dependent", False)  # noqa: B010
setattr(_ratio_metric, "marginal_dependent", False)  # noqa: B010
setattr(_jaccard_metric, "marginal_dependent", False)  # noqa: B010
setattr(_masi_metric, "marginal_dependent", False)  # noqa: B010


def _has_complex(arr: npt.NDArray) -> bool:
    """Check if an array has complex dtype or contains complex elements in object dtype."""
    return np.iscomplexobj(arr) or any(isinstance(x, (complex, np.complexfloating)) for x in arr.flat)


def _is_finite_array(arr: npt.NDArray) -> bool:
    """Check if an array contains exclusively finite real numeric values."""
    if np.issubdtype(arr.dtype, np.number):
        return bool(np.isfinite(arr).all())
    for x in arr.flat:
        if isinstance(x, (int, np.integer)):
            continue
        if not isinstance(x, (numbers.Real, np.floating)):
            return False
        if isinstance(x, np.floating):
            if not np.isfinite(x):
                return False
        elif not math.isfinite(x):
            return False
    return True


def _is_all_pure_integer(arr: npt.NDArray) -> bool:
    """Check if array has integer dtype or is an object array containing pure integers."""
    if np.issubdtype(arr.dtype, np.integer):
        return True
    if arr.dtype == object:
        return all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in arr.flat)
    return False


def _is_integral_scalar(x: Any) -> bool:
    """Check if scalar x represents an exact integer without precision loss."""
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, np.integer)):
        return True
    if isinstance(x, (float, np.floating)):
        return bool(np.isfinite(x) and x.is_integer())
    if isinstance(x, numbers.Real):
        try:
            return bool(int(x) == x)
        except (OverflowError, ValueError):
            return False
    return False


def _is_all_integer(arr: npt.NDArray) -> bool:
    """Check if all elements of an array represent integer values."""
    if _is_all_pure_integer(arr):
        return True
    return all(_is_integral_scalar(x) for x in arr.flat)


def _to_pure_integer_if_all_integral(arr: npt.NDArray) -> npt.NDArray:
    """Normalize object array containing integral values to pure integer object array."""
    if np.issubdtype(arr.dtype, np.integer):
        return arr
    if arr.dtype == object:
        if not all(_is_integral_scalar(x) for x in arr.flat):
            return arr
        normalized = np.empty(arr.shape, dtype=object)
        for i, x in enumerate(arr.flat):
            normalized.flat[i] = int(x)
        return normalized
    return arr


def _to_object_int(x: Any) -> Any:
    """Convert an integer scalar or array to Python int objects to avoid NumPy overflow."""
    x_arr = np.asarray(x)
    if x_arr.ndim == 0:
        return int(x_arr.item())
    return np.array([int(item) for item in x_arr.flat], dtype=object).reshape(x_arr.shape)


def _to_int_if_integral(x: Any) -> Any:
    """Convert an integral scalar to Python int if it represents an integer value."""
    if _is_integral_scalar(x):
        return int(x)
    return x


def _normalize_object_integers(x: Any) -> Any:
    """Convert NumPy integer scalars (standalone or inside object arrays) to Python ints."""
    if isinstance(x, np.integer):
        return int(x)
    x_arr = np.asarray(x)
    if np.issubdtype(x_arr.dtype, np.integer):
        return _to_object_int(x_arr)
    if x_arr.dtype == object:
        out = np.empty(x_arr.shape, dtype=object)
        for i, val in enumerate(x_arr.flat):
            out.flat[i] = int(val) if isinstance(val, np.integer) else val
        return out
    return x


def _safe_diff(a: Any, b: Any) -> Any:
    """Compute difference safely, avoiding integer underflow/overflow and precision loss."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if np.issubdtype(a_arr.dtype, np.integer) and np.issubdtype(b_arr.dtype, np.integer):
        if a_arr.dtype in (np.int64, np.uint64) or b_arr.dtype in (np.int64, np.uint64):
            return _to_object_int(a) - _to_object_int(b)
        return np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)
    return _normalize_object_integers(a) - _normalize_object_integers(b)


def _scale_val(val: Any, u: int) -> float:
    """Scale a single scalar val by huge circumference u."""
    if isinstance(val, (int, np.integer)):
        val_int = int(val)
        if val_int == 0:
            return 0.0
        shift = u.bit_length() - 53
        u_mantissa = float(u >> shift)
        abs_v = abs(val_int)
        v_bits = abs_v.bit_length()
        sign = -1.0 if val_int < 0 else 1.0
        if v_bits > 53:
            v_shift = v_bits - 53
            v_m = sign * float(abs_v >> v_shift)
            return math.ldexp(v_m / u_mantissa, v_shift - shift)
        return math.ldexp(sign * float(abs_v) / u_mantissa, -shift)
    shift = u.bit_length() - 53
    u_mantissa = float(u >> shift)
    return math.ldexp(float(val), -shift) / u_mantissa


def _scale_operand_by_u(arr: Any, u: int, dtype: np.dtype) -> npt.NDArray:
    """Scale an array by a huge integer circumference u without overflow."""
    shift = u.bit_length() - 53
    u_mantissa = float(u >> shift)
    arr_np = np.asarray(arr)
    if np.issubdtype(arr_np.dtype, np.floating):
        return np.asarray(np.ldexp(arr_np, -shift) / u_mantissa, dtype=dtype)
    out = np.zeros(arr_np.shape, dtype=dtype)
    for i, val in enumerate(arr_np.flat):
        out.flat[i] = _scale_val(val, u)
    return out


def _circular_residue(x: Any, u: Any) -> float:
    """Return x mod u in [0, u) as a float, reducing integers exactly before any float conversion."""
    if isinstance(x, (int, np.integer)):
        if isinstance(u, (int, np.integer)):
            return float(int(x) % int(u))
        return float(Fraction(int(x)) % Fraction(float(u)))
    return float(x) % float(u)


def _circular_scaled_diff_scalar(a: Any, b: Any, u: Any) -> float:
    """Compute normalized shortest circular difference for a single pair of (possibly mixed-type) values."""
    huge_u = isinstance(u, (int, np.integer)) and int(u).bit_length() >= 1024
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        diff = int(a) - int(b)
        if huge_u:
            u_int = int(u)
            diff_mod = diff % u_int
            return _scale_val(min(diff_mod, u_int - diff_mod), u_int)
        u_f = float(u)
        r = _circular_residue(diff, u)
        return min(r, u_f - r) / u_f
    if huge_u:
        u_int = int(u)
        a_red = int(a) % u_int if isinstance(a, (int, np.integer)) else a
        b_red = int(b) % u_int if isinstance(b, (int, np.integer)) else b
        diff_mod = abs(_scale_val(a_red, u_int) - _scale_val(b_red, u_int)) % 1.0
        return min(diff_mod, 1.0 - diff_mod)
    u_f = float(u)
    diff_mod = (_circular_residue(a, u) - _circular_residue(b, u)) % u_f
    return min(diff_mod, u_f - diff_mod) / u_f


def _circular_scaled_diff(
    v1: npt.NDArray,
    v2: npt.NDArray,
    u: Any,
    real_dtype: np.dtype,
) -> npt.NDArray:
    """Compute normalized shortest circular difference |v1 - v2|_circ / u in [0, 0.5]."""
    is_pure_int = _is_all_pure_integer(v1) and _is_all_pure_integer(v2)
    if is_pure_int:
        diff = _safe_diff(v1, v2)
        if isinstance(u, (int, np.integer)):
            u_int = int(u)
            if u_int >= (1 << 63) and np.asarray(diff).dtype != object:
                diff = _to_object_int(diff)
            diff_mod = np.remainder(diff, u_int)
            diff_short = np.where(diff_mod < u_int - diff_mod, diff_mod, u_int - diff_mod)
            if u_int.bit_length() >= 1024:
                return _scale_operand_by_u(diff_short, u_int, real_dtype)
            return np.asarray(diff_short / u_int, dtype=real_dtype)
        u_f = float(u)
        diff_arr = np.asarray(diff)
        out = np.zeros(diff_arr.shape, dtype=real_dtype)
        for i, d in enumerate(diff_arr.flat):
            r = _circular_residue(d, u_f)
            out.flat[i] = min(r, u_f - r) / u_f
        return out

    is_pure_float = np.issubdtype(v1.dtype, np.floating) and np.issubdtype(v2.dtype, np.floating)
    if is_pure_float:
        if isinstance(u, (int, np.integer)) and int(u).bit_length() >= 1024:
            u_int = int(u)
            s1 = _scale_operand_by_u(v1, u_int, real_dtype)
            s2 = _scale_operand_by_u(v2, u_int, real_dtype)
            diff_mod = np.abs(s1 - s2) % 1.0
            return np.where(diff_mod < 1.0 - diff_mod, diff_mod, 1.0 - diff_mod)
        calc_dtype = np.float64 if np.issubdtype(real_dtype, np.floating) and real_dtype.itemsize < 8 else real_dtype
        u_f = float(u)
        diff = np.remainder(np.asarray(v1, dtype=calc_dtype), u_f) - np.remainder(np.asarray(v2, dtype=calc_dtype), u_f)
        diff_mod = np.remainder(diff, u_f)
        diff_short = np.where(diff_mod < u_f - diff_mod, diff_mod, u_f - diff_mod)
        return np.asarray(diff_short / u_f, dtype=real_dtype)

    out_shape = np.broadcast(v1, v2).shape
    out = np.zeros(out_shape, dtype=real_dtype)
    b_v1, b_v2 = np.broadcast_arrays(v1, v2)
    for idx in np.ndindex(out_shape):
        out[idx] = _circular_scaled_diff_scalar(b_v1[idx], b_v2[idx], u)
    return out


def _is_finite_real_scalar(val: Any) -> bool:
    """Return True if val is a finite real scalar (excluding booleans)."""
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, np.integer, Fraction)):
        return True
    if isinstance(val, np.floating):
        return bool(np.isfinite(val))
    if isinstance(val, numbers.Real):
        return math.isfinite(val)
    return False


def _normalize_circumference(circumference: float | np.floating | np.integer | Fraction | None) -> Any:
    """Validate and normalize circumference parameter."""
    if circumference is None:
        return None
    if not _is_finite_real_scalar(circumference) or circumference <= 0:
        raise ValueError("Circumference must be a finite, positive number.")
    return _to_int_if_integral(circumference)


def circular_metric(
    circumference: float | np.floating | np.integer | Fraction | None = None,
) -> DistanceMetric:
    """Distance metric factory for circular data.

    Parameters
    ----------
    circumference : float, int, or Fraction, optional
        Circumference U of the circular scale (period before values repeat).
        If None, U is calculated as `max(values) - min(values) + 1` for discrete integer categories.

    Returns
    -------
    metric : DistanceMetric
        Callable that computes circular distance between two arrays element-wise.
    """
    circumference = _normalize_circumference(circumference)

    def _metric(
        v1: npt.NDArray[ValueScalarType],
        v2: npt.NDArray[ValueScalarType],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[MetricResultScalarType],
        dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[MetricResultScalarType]:
        if _has_complex(v1) or _has_complex(v2):
            raise ValueError("Circular metric does not support complex values.")
        if not _is_finite_array(v1) or not _is_finite_array(v2):
            raise ValueError("Circular metric requires finite values.")
        v1 = _to_pure_integer_if_all_integral(v1)
        v2 = _to_pure_integer_if_all_integral(v2)
        if circumference is None:
            if not (_is_all_integer(v1) and _is_all_integer(v2)):
                raise ValueError("An explicit circumference must be provided for non-integer circular data.")
            v_min = int(min(np.min(v1), np.min(v2)))
            v_max = int(max(np.max(v1), np.max(v2)))
            u = v_max - v_min + 1
            if u >= (1 << 53):
                if np.issubdtype(v1.dtype, np.floating):
                    v1 = _to_object_int(v1)
                if np.issubdtype(v2.dtype, np.floating):
                    v2 = _to_object_int(v2)
        else:
            u = circumference
        u = _to_int_if_integral(u)
        real_dtype = np.empty((), dtype=dtype).real.dtype
        diff_scaled = _circular_scaled_diff(v1, v2, u, real_dtype)
        return (np.sin(np.pi * diff_scaled) ** 2).astype(dtype)

    setattr(_metric, "marginal_dependent", False)  # noqa: B010
    setattr(_metric, "_circular_circumference", circumference)  # noqa: B010
    return _metric


def _frexp_val(val: Any) -> tuple[Any, int]:
    """Return (mantissa, exponent) such that val == mantissa * 2**exponent."""
    if isinstance(val, (int, np.integer)):
        val_int = int(val)
        if val_int == 0:
            return 0.0, 0
        bits = val_int.bit_length()
        if bits >= 1024:
            shift = max(0, bits - 113)
            chunk = abs(val_int) >> shift
            ld = np.longdouble(chunk)
            if val_int < 0:
                ld = -ld
            return np.ldexp(ld, -(bits - shift)), bits
    if isinstance(val, Fraction):
        if val == 0:
            return 0.0, 0
        sign = -1.0 if val < 0 else 1.0
        abs_val = abs(val)
        num_m, num_e = _frexp_val(abs_val.numerator)
        den_m, den_e = _frexp_val(abs_val.denominator)
        m = (num_m / den_m) * sign
        e = num_e - den_e
        if isinstance(m, np.floating):
            norm_m, norm_e = np.frexp(m)
        else:
            norm_m, norm_e = math.frexp(float(m))
        return norm_m, e + int(norm_e)
    if isinstance(val, np.floating):
        m, e = np.frexp(val)
        return m, int(e)
    val_f = float(val)
    return math.frexp(val_f)


def _scale_val_by_exp(val: Any, exp: int, dtype: npt.DTypeLike = DEFAULT_DTYPE) -> Any:
    """Scale a scalar val by 2**(-exp)."""
    m, e = _frexp_val(val)
    dtype_obj = np.dtype(dtype)
    return np.ldexp(dtype_obj.type(m), e - exp)


def _scale_bipolar_array(arr: Any, exp: int, dtype: np.dtype) -> npt.NDArray:
    """Scale an array by 2**(-exp) without overflow."""
    arr_np = np.asarray(arr)
    if np.issubdtype(arr_np.dtype, np.floating) or np.issubdtype(arr_np.dtype, np.integer):
        return np.asarray(np.ldexp(arr_np.astype(dtype), -exp), dtype=dtype)
    out = np.zeros(arr_np.shape, dtype=dtype)
    for i, val in enumerate(arr_np.flat):
        out.flat[i] = _scale_val_by_exp(val, exp, dtype)
    return out


def _max_exp_arr(arr: npt.NDArray) -> int:
    """Compute maximum binary exponent across array elements."""
    arr_np = np.asarray(arr)
    if np.issubdtype(arr_np.dtype, np.floating):
        if arr_np.size == 0:
            return 0
        max_v = np.max(np.abs(arr_np))
        if max_v > 0:
            return int(np.frexp(max_v)[1])
        return 0
    return max((_frexp_val(x)[1] for x in arr_np.flat), default=0)


def _to_exact(x: Any) -> Any:
    """Convert scalar to int or Fraction for exact arithmetic."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, Fraction):
        return x
    return Fraction(float(x))


def _exact_sub(a: Any, b: Any) -> Any:
    """Subtract two scalars preserving exact precision when integers/fractions are involved."""
    res = _to_exact(a) - _to_exact(b)
    return res.numerator if getattr(res, "denominator", 1) == 1 else res


def _exact_add(a: Any, b: Any) -> Any:
    """Add two scalars preserving exact precision when integers/fractions are involved."""
    res = _to_exact(a) + _to_exact(b)
    return res.numerator if getattr(res, "denominator", 1) == 1 else res


def _safe_endpoint_gap(a: Any, b: Any) -> Any:
    """Compute a - b preserving exact precision for integer and mixed operands."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if np.issubdtype(a_arr.dtype, np.integer) and np.issubdtype(b_arr.dtype, np.integer):
        return _safe_diff(a_arr, b_arr)
    out_shape = np.broadcast(a_arr, b_arr).shape
    out = np.empty(out_shape, dtype=object)
    b_a, b_b = np.broadcast_arrays(a_arr, b_arr)
    for idx in np.ndindex(out_shape):
        out[idx] = _exact_sub(b_a[idx], b_b[idx])
    return out


def _safe_endpoint_sum(a: Any, b: Any) -> Any:
    """Compute a + b preserving exact precision for integer and mixed operands."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if np.issubdtype(a_arr.dtype, np.integer) and np.issubdtype(b_arr.dtype, np.integer):
        return a_arr + b_arr
    out_shape = np.broadcast(a_arr, b_arr).shape
    out = np.empty(out_shape, dtype=object)
    b_a, b_b = np.broadcast_arrays(a_arr, b_arr)
    for idx in np.ndindex(out_shape):
        out[idx] = _exact_add(b_a[idx], b_b[idx])
    return out


def _bipolar_terms(
    v1: npt.NDArray,
    v2: npt.NDArray,
    v_min: Any,
    v_max: Any,
    calc_dtype: npt.DTypeLike,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Compute bounded ratios for bipolar metric without overflow."""
    v1 = _to_pure_integer_if_all_integral(v1)
    v2 = _to_pure_integer_if_all_integral(v2)
    v_min_norm = _to_int_if_integral(v_min)
    v_max_norm = _to_int_if_integral(v_max)
    nonzero = v1 != v2
    out_shape = np.broadcast(v1, v2).shape

    is_pure_float = np.issubdtype(np.asarray(v1).dtype, np.floating) and np.issubdtype(
        np.asarray(v2).dtype, np.floating
    )

    if is_pure_float:
        min_m, min_exp = _frexp_val(v_min)
        max_m, max_exp = _frexp_val(v_max)
        calc_dt = np.dtype(calc_dtype)
        max_v_exp = max(_max_exp_arr(v1), _max_exp_arr(v2))

        exp1 = max(min_exp, max_v_exp)
        v1_1 = _scale_bipolar_array(v1, exp1, calc_dt)
        v2_1 = _scale_bipolar_array(v2, exp1, calc_dt)
        min_1 = np.ldexp(calc_dt.type(min_m), min_exp - exp1)
        term1_f = (v1_1 - min_1) + (v2_1 - min_1)

        exp2 = max(max_exp, max_v_exp)
        v1_2 = _scale_bipolar_array(v1, exp2, calc_dt)
        v2_2 = _scale_bipolar_array(v2, exp2, calc_dt)
        max_2 = np.ldexp(calc_dt.type(max_m), max_exp - exp2)
        term2_f = (max_2 - v1_2) + (max_2 - v2_2)

        diff_1 = v1_1 - v2_1
        diff_2 = v1_2 - v2_2
    else:
        calc_dt = np.dtype(calc_dtype)
        gap1_1 = _safe_endpoint_gap(v1, v_min_norm)
        gap1_2 = _safe_endpoint_gap(v2, v_min_norm)
        term1 = _safe_endpoint_sum(gap1_1, gap1_2)

        gap2_1 = _safe_endpoint_gap(v_max_norm, v1)
        gap2_2 = _safe_endpoint_gap(v_max_norm, v2)
        term2 = _safe_endpoint_sum(gap2_1, gap2_2)

        diff = _safe_endpoint_gap(v1, v2)

        exp1 = max(_max_exp_arr(diff), _max_exp_arr(term1))
        diff_1 = _scale_bipolar_array(diff, exp1, calc_dt)
        term1_f = _scale_bipolar_array(term1, exp1, calc_dt)

        exp2 = max(_max_exp_arr(diff), _max_exp_arr(term2))
        diff_2 = _scale_bipolar_array(diff, exp2, calc_dt)
        term2_f = _scale_bipolar_array(term2, exp2, calc_dt)

    ratio1 = np.divide(
        diff_1,
        term1_f,
        out=np.zeros(out_shape, dtype=calc_dtype),
        where=nonzero & (term1_f != 0),
    )
    ratio2 = np.divide(
        diff_2,
        term2_f,
        out=np.zeros(out_shape, dtype=calc_dtype),
        where=nonzero & (term2_f != 0),
    )
    return ratio1, ratio2


def _normalize_endpoint(val: Any, name: str) -> Any:
    """Validate and normalize a scale endpoint."""
    if val is None:
        return None
    if not _is_finite_real_scalar(val):
        raise ValueError(f"{name} must be a finite number.")
    return _to_int_if_integral(val)


def _scalar_less_than(x: Any, b: Any) -> bool:
    """Compare scalar x < b preserving arbitrary-precision integer comparisons."""
    if isinstance(x, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(x) < int(b)
    try:
        return bool(x < b)
    except (OverflowError, TypeError):
        return bool(float(x) < b)


def _scalar_greater_than(x: Any, b: Any) -> bool:
    """Compare scalar x > b preserving arbitrary-precision integer comparisons."""
    if isinstance(x, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(x) > int(b)
    try:
        return bool(x > b)
    except (OverflowError, TypeError):
        return bool(float(x) > b)


def _val_less_than(arr: npt.NDArray, bound: Any) -> bool:
    """Check if any element in arr is strictly less than bound, avoiding OverflowError."""
    if isinstance(bound, (int, np.integer)) and int(bound).bit_length() >= 1024:
        return any(_scalar_less_than(x, bound) for x in arr.flat)
    try:
        return bool((arr < bound).any())
    except (OverflowError, TypeError):
        return any(_scalar_less_than(x, bound) for x in arr.flat)


def _val_greater_than(arr: npt.NDArray, bound: Any) -> bool:
    """Check if any element in arr is strictly greater than bound, avoiding OverflowError."""
    if isinstance(bound, (int, np.integer)) and int(bound).bit_length() >= 1024:
        return any(_scalar_greater_than(x, bound) for x in arr.flat)
    try:
        return bool((arr > bound).any())
    except (OverflowError, TypeError):
        return any(_scalar_greater_than(x, bound) for x in arr.flat)


def bipolar_metric(
    low: float | np.floating | np.integer | Fraction | None = None,
    high: float | np.floating | np.integer | Fraction | None = None,
) -> DistanceMetric:
    """Distance metric factory for bipolar data.

    Parameters
    ----------
    low : float, int, or Fraction, optional
        The lowest possible value on the bipolar scale. If None, defaults to `min(values)`.
    high : float, int, or Fraction, optional
        The highest possible value on the bipolar scale. If None, defaults to `max(values)`.

    Returns
    -------
    metric : DistanceMetric
        Callable that computes bipolar distance between two arrays element-wise.
    """
    low = _normalize_endpoint(low, "low")
    high = _normalize_endpoint(high, "high")
    if low is not None and high is not None and low >= high:
        raise ValueError("low must be strictly less than high.")

    def _metric(
        v1: npt.NDArray[ValueScalarType],
        v2: npt.NDArray[ValueScalarType],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[MetricResultScalarType],
        dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[MetricResultScalarType]:
        if _has_complex(v1) or _has_complex(v2):
            raise ValueError("Bipolar metric does not support complex values.")
        if not _is_finite_array(v1) or not _is_finite_array(v2):
            raise ValueError("Bipolar metric requires finite values.")
        v1 = _to_pure_integer_if_all_integral(v1)
        v2 = _to_pure_integer_if_all_integral(v2)
        v_min = low if low is not None else min(np.min(v1), np.min(v2))
        v_max = high if high is not None else max(np.max(v1), np.max(v2))
        v_min = _to_int_if_integral(v_min)
        v_max = _to_int_if_integral(v_max)
        if v_min >= v_max:
            raise ValueError("low must be strictly less than high.")
        if (
            _val_less_than(v1, v_min)
            or _val_greater_than(v1, v_max)
            or _val_less_than(v2, v_min)
            or _val_greater_than(v2, v_max)
        ):
            raise ValueError("The data contains out-of-bounds values for the specified bipolar endpoints.")

        real_dtype = np.empty((), dtype=dtype).real.dtype
        calc_dtype = np.float64 if np.issubdtype(real_dtype, np.floating) and real_dtype.itemsize < 8 else real_dtype
        ratio1, ratio2 = _bipolar_terms(v1, v2, v_min, v_max, calc_dtype)
        return (ratio1 * ratio2).astype(dtype)

    setattr(_metric, "marginal_dependent", False)  # noqa: B010
    return _metric


_circular_metric = circular_metric()
_bipolar_metric = bipolar_metric()
polar_metric = bipolar_metric


def _to_scalar_list(arr: npt.NDArray) -> list[Any]:
    """Extract elements of an ndarray as Python scalars (preserving objects/frozensets)."""
    return list(arr.flat) if arr.dtype == object else arr.ravel().tolist()


def _is_self_grid(v1: npt.NDArray, v2: npt.NDArray, i1: npt.NDArray[np.int_], i2: npt.NDArray[np.int_]) -> bool:
    """Return True when (v1, v2) is a (V, 1) x (1, V) self-comparison grid of identical domain values."""
    return (
        v1.ndim == 2
        and v2.ndim == 2
        and v1.shape[1] == 1
        and v2.shape[0] == 1
        and v1.shape[0] == v2.shape[1]
        and i1.shape == v1.shape
        and i2.shape == v2.shape
        and bool(np.array_equal(i1[:, 0], i2[0, :]))
        and _to_scalar_list(v1[:, 0]) == _to_scalar_list(v2[0, :])
    )


def pairwise_metric(
    fn: Callable[[Any, Any], Any],
    *,
    symmetric: bool = True,
    vectorized: bool = False,
) -> DistanceMetric:
    """Wrap a 2-argument distance callable `fn(a, b)` into a `DistanceMetric`.

    The returned metric does not depend on marginal counts (`marginal_dependent = False`) or on
    `value_domain` ordering, so it works directly with unordered string/object domains and uses
    the fast vectorized `bootstrap_ci()` path.

    Parameters
    ----------
    fn : callable
        Distance function taking two values `(a, b)` and returning a numeric distance (or, when
        `vectorized=True`, taking two broadcastable NumPy arrays `(v1, v2)` and returning an
        array of distances).
    symmetric : bool, default True
        When True (and `vectorized=False`), computes only the upper triangle and diagonal for
        `(V, 1) x (1, V)` domain grids and mirrors the lower triangle, halving calls to `fn`.
    vectorized : bool, default False
        When True, calls `fn(v1, v2)` directly on the broadcasted NumPy arrays.

    Returns
    -------
    metric : DistanceMetric
        Distance metric callable compatible with `alpha()` and `bootstrap_ci()`.

    Examples
    --------
    >>> import krippendorff
    >>> data = [["cat", "dog", "cat"], ["cat", "cat", "cat"]]
    >>> metric = krippendorff.pairwise_metric(lambda a, b: 0.0 if a == b else 1.0)
    >>> print(round(krippendorff.alpha(data, level_of_measurement=metric), 3))
    0.0
    """
    if not callable(fn):
        raise TypeError("fn must be callable.")

    def _metric(
        v1: npt.NDArray[ValueScalarType],
        v2: npt.NDArray[ValueScalarType],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[MetricResultScalarType],
        dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[MetricResultScalarType]:
        out_shape = np.broadcast_shapes(v1.shape, v2.shape)
        if vectorized:
            res = np.asarray(fn(v1, v2), dtype=dtype)
            return np.broadcast_to(res, out_shape).astype(dtype, copy=False)
        if symmetric and _is_self_grid(v1, v2, i1, i2):
            vals = _to_scalar_list(v1[:, 0])
            n = len(vals)
            out = np.empty((n, n), dtype=dtype)
            for r in range(n):
                vr = vals[r]
                out[r, r] = fn(vr, vr)
                for c in range(r + 1, n):
                    val = fn(vr, vals[c])
                    out[r, c] = val
                    out[c, r] = val
            return out
        v1_b, v2_b = np.broadcast_arrays(v1, v2)
        items1 = _to_scalar_list(v1_b)
        items2 = _to_scalar_list(v2_b)
        return np.array([fn(a, b) for a, b in zip(items1, items2, strict=True)], dtype=dtype).reshape(out_shape)

    setattr(_metric, "marginal_dependent", False)  # noqa: B010
    setattr(_metric, "order_independent", True)  # noqa: B010
    return _metric


def _lookup_label_indices(arr: npt.NDArray, label_to_idx: dict[Any, int]) -> npt.NDArray[np.intp]:
    """Map array values to distance_matrix indices using normalized scalar lookup."""
    items = _to_scalar_list(arr)
    try:
        return np.array([label_to_idx[_normalize_scalar(v)] for v in items], dtype=np.intp).reshape(arr.shape)
    except KeyError as exc:
        raise ValueError(f"Value {exc.args[0]!r} is not present in distance_matrix labels.") from exc


def _validate_distance_matrix(matrix: Any) -> npt.NDArray[np.float64]:
    """Validate and copy a precomputed square symmetric zero-diagonal distance matrix."""
    mat_raw = _to_numpy_array(matrix)
    if mat_raw.ndim != 2 or mat_raw.shape[0] != mat_raw.shape[1] or mat_raw.shape[0] == 0:
        raise ValueError(f"distance_matrix must be a non-empty square 2D array, got shape {mat_raw.shape}.")
    has_bad_obj = mat_raw.dtype == object and any(
        isinstance(v, (bool, np.bool_, complex, np.complexfloating)) for v in mat_raw.flat
    )
    if mat_raw.dtype == np.bool_ or np.iscomplexobj(mat_raw) or has_bad_obj:
        raise ValueError("distance_matrix must contain finite real numbers.")
    try:
        mat = np.asarray(mat_raw, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError("distance_matrix must contain finite real numbers.") from exc
    if not np.isfinite(mat).all() or (mat < 0.0).any():
        raise ValueError("distance_matrix must be finite and non-negative.")
    if not np.allclose(mat, mat.T):
        raise ValueError("distance_matrix must be symmetric.")
    if not np.allclose(np.diag(mat), 0.0):
        raise ValueError(
            "distance_matrix must have zeros on the diagonal "
            "(if you have a similarity matrix, convert it to distances first)."
        )
    return mat


def distance_matrix(
    matrix: Any,
    *,
    labels: Any = None,
) -> DistanceMetric:
    """Create a `DistanceMetric` from a precomputed symmetric `(V, V)` distance matrix.

    Parameters
    ----------
    matrix : array_like
        Square 2D finite, non-negative, symmetric matrix with zeros on the diagonal (accepts
        NumPy arrays, lists, Pandas/Polars DataFrames, PyTorch/JAX/CuPy tensors, or Array-API
        arrays).
    labels : array_like, optional
        1D sequence of `V` unique category labels corresponding to the rows and columns of
        `matrix`. When provided, distances are looked up by label value regardless of domain
        ordering (and datasets containing a subset of `labels` work automatically without passing
        `value_domain`). When omitted, rows/columns correspond positionally to `value_domain`.

    Returns
    -------
    metric : DistanceMetric
        Distance metric callable compatible with `alpha()` and `bootstrap_ci()`.

    Examples
    --------
    >>> import krippendorff
    >>> d = [[0.0, 0.25, 1.0], [0.25, 0.0, 0.5], [1.0, 0.5, 0.0]]
    >>> metric = krippendorff.distance_matrix(d, labels=["low", "med", "high"])
    >>> data = [["low", "med", "high"], ["low", "high", "high"]]
    >>> print(round(krippendorff.alpha(data, level_of_measurement=metric), 4))
    0.6875
    """
    mat = _validate_distance_matrix(matrix)

    label_to_idx: dict[Any, int] | None = None
    if labels is not None:
        label_arr = _to_domain_array(labels, allow_duplicates=False)
        if len(label_arr) != mat.shape[0]:
            raise ValueError(f"labels length ({len(label_arr)}) must match distance_matrix size ({mat.shape[0]}).")
        label_to_idx = {_normalize_scalar(v): i for i, v in enumerate(_to_scalar_list(label_arr))}

    def _metric(
        v1: npt.NDArray[ValueScalarType],
        v2: npt.NDArray[ValueScalarType],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[MetricResultScalarType],
        dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[MetricResultScalarType]:
        if label_to_idx is not None:
            idx1 = _lookup_label_indices(v1, label_to_idx)
            idx2 = _lookup_label_indices(v2, label_to_idx)
            return mat[idx1, idx2].astype(dtype, copy=False)
        if len(n_v) != mat.shape[0]:
            raise ValueError(f"distance_matrix shape {mat.shape} must match value_domain length {len(n_v)}.")
        return mat[i1, i2].astype(dtype, copy=False)

    setattr(_metric, "marginal_dependent", False)  # noqa: B010
    if label_to_idx is not None:
        setattr(_metric, "order_independent", True)  # noqa: B010
    return _metric


def _max_exact_int(dtype: np.dtype) -> int:
    """Return the largest integer up to which all non-negative integers are exact in dtype."""
    return min(1 << (int(np.finfo(dtype).nmant) + 1), 1 << 62)


def _bounded_lcm(values: npt.NDArray[np.integer], limit: int) -> int | None:
    """Return the least common multiple of positive integers in values if <= limit, else None."""
    lcm_val = 1
    for v in np.unique(values):
        lcm_val = math.lcm(lcm_val, int(v))
        if lcm_val > limit:
            return None
    return lcm_val


def _coincidences(
    value_counts: npt.NDArray[np.int_],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Coincidence matrix.

    Parameters
    ----------
    value_counts : ndarray, with shape (N, V)
        Number of coders that assigned a certain value to a determined unit, where N is the number of units
        and V is the value count.

    dtype : data-type
        Result and computation data-type.

    Returns
    -------
    o : ndarray, with shape (V, V)
        Coincidence matrix.
    """
    pairable = np.maximum(value_counts.sum(axis=1), 2)
    weights = np.divide(value_counts, (pairable - 1)[:, np.newaxis], dtype=dtype)
    value_counts_float = value_counts.astype(dtype, copy=False)
    coincidences = np.dot(value_counts_float.T, weights)
    diagonal = np.sum((value_counts_float - 1) * weights, axis=0, dtype=dtype)
    np.fill_diagonal(coincidences, diagonal)
    return coincidences


def _scaled_coincidences(
    value_counts: npt.NDArray[np.int_],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> tuple[npt.NDArray[MetricResultScalarType], int]:
    """Compute coincidence matrix scaled by a common integer factor L when exact in dtype."""
    pairable = value_counts.sum(axis=1)
    valid = pairable >= 2
    max_exact = _max_exact_int(dtype)
    total_pairable = int(pairable[valid].sum())
    scale_l = _bounded_lcm(pairable[valid] - 1, max_exact)
    if scale_l is not None and scale_l * total_pairable <= max_exact:
        scale = np.where(valid, scale_l // np.maximum(pairable - 1, 1), 0).astype(dtype, copy=False)
        vc_float = value_counts.astype(dtype, copy=False)
        vc_scaled = vc_float * scale[:, np.newaxis]
        coincidences = np.dot(vc_float.T, vc_scaled)
        diagonal = np.sum((vc_float - 1) * vc_scaled, axis=0, dtype=dtype)
        np.fill_diagonal(coincidences, diagonal)
        return coincidences, scale_l
    return _coincidences(value_counts, dtype=dtype), 1


def _random_coincidences(
    n_v: npt.NDArray[MetricResultScalarType],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Random coincidence matrix.

    Parameters
    ----------
    n_v : ndarray, with shape (V,)
        Number of pairable elements for each value.

    dtype : data-type
        Result and computation data-type.

    Returns
    -------
    e : ndarray, with shape (V, V)
        Random coincidence matrix.
    """
    dt = np.dtype(dtype)
    calc_dtype = np.result_type(dt, np.float64)
    n_v_calc = n_v.astype(calc_dtype, copy=False)
    e_calc = np.divide(np.outer(n_v_calc, n_v_calc) - np.diagflat(n_v_calc), n_v_calc.sum() - 1, dtype=calc_dtype)
    return e_calc.astype(dt, copy=False)


def _distances(
    value_domain: npt.NDArray[ValueScalarType],
    distance_metric: DistanceMetric,
    n_v: npt.NDArray[MetricResultScalarType],
    dtype: np.dtype[MetricResultScalarType] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
) -> npt.NDArray[MetricResultScalarType]:
    """Distances of the different possible values.

    Parameters
    ----------
    value_domain : ndarray, with shape (V,)
        Possible values V the units can take.
        If the level of measurement is not nominal, it must be ordered.

    distance_metric : callable
        Callable that returns the distance of two given values.

    n_v : ndarray, with shape (V,)
        Number of pairable elements for each value.

    dtype : data-type
        Result and computation data-type.

    Returns
    -------
    d : ndarray, with shape (V, V)
        Distance matrix for each value pair.
    """
    indices = np.arange(len(value_domain))
    return distance_metric(
        value_domain[:, np.newaxis],
        value_domain[np.newaxis, :],
        i1=indices[:, np.newaxis],
        i2=indices[np.newaxis, :],
        n_v=n_v,
        dtype=dtype,
    )


def _distance_metric(level_of_measurement: LevelOfMeasurement) -> DistanceMetric:
    """Distance metric callable of the level of measurement.

    Parameters
    ----------
    level_of_measurement : string or callable
        Steven's level of measurement of the variable.
        It must be one of "nominal", "ordinal", "interval", "ratio", "circular", "bipolar", "polar",
        "jaccard", "masi", or a callable.

    Returns
    -------
    metric : callable
        Distance callable.
    """
    metrics: dict[str, Any] = {
        "nominal": _nominal_metric,
        "ordinal": _ordinal_metric,
        "interval": _interval_metric,
        "ratio": _ratio_metric,
        "circular": _circular_metric,
        "bipolar": _bipolar_metric,
        "polar": _bipolar_metric,
        "jaccard": _jaccard_metric,
        "masi": _masi_metric,
    }
    if isinstance(level_of_measurement, str):
        try:
            return metrics[level_of_measurement]
        except KeyError as exc:
            valid = ", ".join(repr(k) for k in metrics)
            raise ValueError(
                f"Unknown level_of_measurement {level_of_measurement!r}. Expected one of {valid}, or a callable."
            ) from exc
    return level_of_measurement


class _SparseRatings(NamedTuple):
    """Sparse representation of non-missing ratings avoiding dense (N, V) and (V, V) allocations."""

    unit_ids: npt.NDArray[np.intp]
    val_codes: npt.NDArray[np.intp]
    n_units: int
    domain: npt.NDArray
    counts: npt.NDArray[np.int_] | None = None
    unit_keys: tuple[Any, ...] | None = None


def _needs_object_comparison(a: npt.NDArray, b: npt.NDArray) -> bool:
    """Return True if comparing a and b via NumPy common dtype could lose integer precision."""
    a_is_int = np.issubdtype(a.dtype, np.integer)
    b_is_int = np.issubdtype(b.dtype, np.integer)
    if not (a_is_int or b_is_int):
        return False
    common_dtype = np.result_type(a.dtype, b.dtype)
    if not np.issubdtype(common_dtype, np.floating):
        return False
    return _needs_object_int_arithmetic(a, b, common_dtype)


def _extract_non_missing(arr: npt.NDArray) -> tuple[npt.NDArray[np.intp], Any]:
    """Extract (unit_ids, valid_values) for all non-missing entries of a 2D (coders, units) array."""
    kind = arr.dtype.kind
    if kind in {"i", "u", "b"}:
        n_coders, n_units = arr.shape
        unit_ids = np.tile(np.arange(n_units, dtype=np.intp), n_coders)
        return unit_ids, arr.ravel()
    if kind == "O":
        n_coders, n_units = arr.shape
        u_list: list[int] = []
        v_list: list[Any] = []
        for r in range(n_coders):
            row = arr[r]
            for c in range(n_units):
                val = row[c]
                if not _is_missing(val):
                    u_list.append(c)
                    v_list.append(_normalize_scalar(val))
        return np.array(u_list, dtype=np.intp), v_list
    if kind == "f":
        valid = ~np.isnan(arr)
    elif kind == "U":
        valid = arr != "nan"
    elif kind == "S":
        valid = arr != b"nan"
    elif kind == "c":
        valid = ~(np.isnan(arr.real) | np.isnan(arr.imag))
    else:
        valid = ~np.isnat(arr)
    _, unit_ids = np.nonzero(valid)
    return unit_ids.astype(np.intp, copy=False), arr[valid]


def _map_array_to_codes(
    arr: npt.NDArray,
    domain: npt.NDArray,
    *,
    require_in_domain: bool = True,
    out_of_domain_msg: str = "The reliability data contains out-of-domain values.",
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Map non-missing entries of 2D array `arr` into domain indices without allocating an (N, M, V) tensor."""
    unit_ids, valid_vals = _extract_non_missing(arr)
    if len(unit_ids) == 0:
        return unit_ids, np.empty(0, dtype=np.intp)

    arr_kind = arr.dtype.kind
    dom_kind = domain.dtype.kind
    compatible_native = (
        isinstance(valid_vals, np.ndarray)
        and domain.dtype != object
        and (arr_kind == dom_kind or (arr_kind in {"i", "u", "f", "b"} and dom_kind in {"i", "u", "f", "b"}))
        and not _needs_object_comparison(arr, domain)
    )
    if compatible_native:
        is_sorted = len(domain) <= 1 or bool((domain[:-1] <= domain[1:]).all())
        order = None if is_sorted else np.argsort(domain)
        sorted_dom = domain if order is None else domain[order]
        pos = np.searchsorted(sorted_dom, valid_vals)
        in_bounds = pos < len(sorted_dom)
        matched = np.zeros(len(valid_vals), dtype=bool)
        matched[in_bounds] = sorted_dom[pos[in_bounds]] == valid_vals[in_bounds]
        if not matched.all():
            if require_in_domain:
                raise ValueError(out_of_domain_msg)
            unit_ids = unit_ids[matched]
            pos = pos[matched]
        val_codes = pos.astype(np.intp, copy=False) if order is None else order[pos].astype(np.intp, copy=False)
        return unit_ids, val_codes

    dom_items = domain if domain.dtype == object else domain.tolist()
    val_to_idx = {_normalize_scalar(v): i for i, v in enumerate(dom_items)}
    obs_items = valid_vals if isinstance(valid_vals, list) else valid_vals.tolist()
    if require_in_domain:
        try:
            codes_list = [val_to_idx[_normalize_scalar(v)] for v in obs_items]
        except KeyError as exc:
            raise ValueError(out_of_domain_msg) from exc
        return unit_ids, np.array(codes_list, dtype=np.intp)
    keep_u: list[int] = []
    keep_v: list[int] = []
    for u_i, v in zip(unit_ids.tolist(), obs_items, strict=True):
        idx = val_to_idx.get(_normalize_scalar(v))
        if idx is not None:
            keep_u.append(u_i)
            keep_v.append(idx)
    return np.array(keep_u, dtype=np.intp), np.array(keep_v, dtype=np.intp)


def _sparse_to_value_counts(sr: _SparseRatings) -> npt.NDArray[np.int_]:
    """Materialize a dense (N, V) value_counts matrix from _SparseRatings."""
    vc = np.zeros((sr.n_units, len(sr.domain)), dtype=np.int_)
    if len(sr.unit_ids) > 0:
        np.add.at(vc, (sr.unit_ids, sr.val_codes), 1 if sr.counts is None else sr.counts)
    return vc


def _sparse_from_value_counts(vc: npt.NDArray[np.int_], domain: npt.NDArray) -> _SparseRatings:
    """Build a _SparseRatings view from a validated 2D (N, V) value_counts matrix."""
    u_idx, v_idx = np.nonzero(vc)
    return _SparseRatings(
        unit_ids=u_idx.astype(np.intp, copy=False),
        val_codes=v_idx.astype(np.intp, copy=False),
        n_units=vc.shape[0],
        domain=domain,
        counts=vc[u_idx, v_idx],
    )


def _reliability_data_to_value_counts(
    reliability_data: npt.NDArray[ValueScalarType], value_domain: npt.NDArray[ValueScalarType]
) -> npt.NDArray[np.int_]:
    """Return the value counts given the reliability data.

    Parameters
    ----------
    reliability_data : ndarray, with shape (M, N)
        Reliability data matrix which has the rate the i coder gave to the j unit, where M is the number of raters
        and N is the unit count.
        Missing rates are represented with `np.nan`.

    value_domain : ndarray, with shape (V,)
        Possible values the units can take.

    Returns
    -------
    value_counts : ndarray, with shape (N, V)
        Number of coders that assigned a certain value to a determined unit, where N is the number of units
        and V is the value count.
    """
    u_ids, v_codes = _map_array_to_codes(reliability_data, value_domain, require_in_domain=False)
    return _sparse_to_value_counts(_SparseRatings(u_ids, v_codes, reliability_data.shape[1], value_domain))


def _is_column_mapping(data: Any) -> bool:
    """Return True if data is a non-empty column-oriented mapping of ordered sequences/iterables."""
    return (
        isinstance(data, Mapping)
        and len(data) > 0
        and all(
            (
                isinstance(v, (list, tuple, np.ndarray))
                or (hasattr(v, "__iter__") and not isinstance(v, (str, bytes, set, frozenset)))
            )
            and not isinstance(v, Mapping)
            for v in data.values()
        )
    )


def _is_dict_reliability_data(data: Any) -> bool:
    """Check if the data is structured as dictionary/mapping annotations."""
    if hasattr(data, "columns") or hasattr(data, "to_numpy"):
        return False
    if isinstance(data, Mapping):
        return not _is_column_mapping(data)
    if (
        isinstance(data, Sequence)
        and not isinstance(data, (str, bytes))
        and len(data) > 0
        and any(isinstance(x, Mapping) for x in data)
    ):
        return True
    return False


def _is_missing(val: Any) -> bool:
    """Check if a value represents a missing annotation."""
    if val is None:
        return True
    if type(val).__name__ in ("NAType", "NA", "NaTType"):
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    if isinstance(val, (complex, np.complexfloating)) and (np.isnan(val.real) or np.isnan(val.imag)):
        return True
    if isinstance(val, (np.datetime64, np.timedelta64)) and np.isnat(val):
        return True
    return False


_DEFAULT_COL: Any = object()
_FLOAT_SAFE_DF_DTYPES = frozenset({"Float32", "Float64", "Int8", "Int16", "Int32", "UInt8", "UInt16", "UInt32"})


def _int_columns_within_float64_exact(data: Any, dtypes_list: list[Any]) -> bool:
    """Check if all 64-bit integer columns in a DataFrame fit strictly within float64's exact integer range."""
    cols = list(data.columns) if hasattr(data, "columns") else []
    has_iloc = hasattr(data, "iloc")
    for i, dt in enumerate(dtypes_list):
        if isinstance(dt, np.dtype) and dt.kind in ("i", "u") and dt.itemsize >= 8:
            col = data.iloc[:, i] if has_iloc else data[cols[i]]
            if len(col) == 0:
                continue
            if int(np.min(col)) <= -(1 << 53) or int(np.max(col)) >= (1 << 53):
                return False
    return True


def _is_homogeneous_native_numeric_df(data: Any) -> bool:
    """Check if DataFrame columns can safely use fast `.to_numpy()` extraction without precision loss."""
    try:
        if not hasattr(data, "dtypes"):
            return False
        dtypes_list = list(data.dtypes)
        if not dtypes_list:
            return False
        if all(isinstance(dt, np.dtype) for dt in dtypes_list):
            if all(dt.kind in ("f", "c") for dt in dtypes_list):
                return True
            if all(dt.kind == "b" for dt in dtypes_list):
                return True
            if all(dt.kind in ("i", "u") for dt in dtypes_list):
                return bool(np.issubdtype(np.result_type(*dtypes_list), np.integer))
            if all(dt.kind in ("i", "u", "f") for dt in dtypes_list):
                return _int_columns_within_float64_exact(data, dtypes_list)
            return False
        if all(type(dt).__name__ in _FLOAT_SAFE_DF_DTYPES or str(dt) in _FLOAT_SAFE_DF_DTYPES for dt in dtypes_list):
            return True
    except Exception:
        return False
    return False


def _normalize_scalar(val: Any) -> Any:
    """Normalize numeric, boolean, and set-valued scalars to standard Python types for exact comparison."""
    if _is_missing(val):
        return np.nan
    if isinstance(val, (set, frozenset)):
        if any(_is_missing(elem) for elem in val):
            raise ValueError("Set-valued ratings cannot contain missing values.")
        return frozenset(_normalize_scalar(elem) for elem in val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if hasattr(val, "is_integer") and val.is_integer():
            return int(val)
        return val
    return val


def _columns_to_2d_object_array(cols_data: list[list[Any]]) -> npt.NDArray:
    """Build a 2D (rows, cols) object array from column lists without expanding sequence cells."""
    if len(cols_data) == 0:
        return np.empty((0, 0), dtype=object)
    n_rows = len(cols_data[0])
    if any(len(col) != n_rows for col in cols_data):
        raise ValueError("All columns must have the same length.")
    arr = np.empty((n_rows, len(cols_data)), dtype=object)
    for j, col in enumerate(cols_data):
        for i, val in enumerate(col):
            arr[i, j] = val
    return arr


def _to_numpy_array(data: Any, dtype: Any = None) -> npt.NDArray:  # noqa: C901
    """Convert array-like, tensor, or dataframe to a numpy ndarray without forcing framework imports."""
    if hasattr(data, "detach") and callable(data.detach):
        data = data.detach()
    if hasattr(data, "cpu") and callable(data.cpu):
        data = data.cpu()
    if hasattr(data, "columns") and not callable(data.columns):
        if _is_homogeneous_native_numeric_df(data):
            if hasattr(data, "to_numpy") and callable(data.to_numpy):
                data = data.to_numpy()
                return np.asarray(data, dtype=dtype) if dtype is not None else data
            elif hasattr(data, "values") and not callable(data.values):
                data = np.asarray(data.values)
                return np.asarray(data, dtype=dtype) if dtype is not None else data
        try:
            if hasattr(data, "iloc"):
                cols_data = [list(data.iloc[:, i]) for i in range(data.shape[1])]
            elif hasattr(data, "__getitem__"):
                cols_data = [list(data[c]) for c in list(data.columns)]
            else:
                cols_data = None
            if cols_data is not None:
                extracted = _columns_to_2d_object_array(cols_data)
                return np.asarray(extracted, dtype=dtype) if dtype is not None else extracted
        except Exception:
            pass
    if hasattr(data, "to_numpy") and callable(data.to_numpy):
        data = data.to_numpy()
    elif hasattr(data, "numpy") and callable(data.numpy):
        data = data.numpy()
    elif (
        not isinstance(data, Mapping)
        and getattr(data, "__cuda_array_interface__", None) is not None
        and callable(getattr(data, "get", None))
    ):
        data = data.get()
    elif callable(getattr(data, "__array__", None)) or getattr(data, "__array_interface__", None) is not None:
        data = np.asarray(data)
    elif callable(getattr(data, "__dlpack__", None)):
        data = np.from_dlpack(data)
    elif hasattr(data, "values") and not callable(data.values):
        data = np.asarray(data.values)
    elif _is_column_mapping(data):
        data = _columns_to_2d_object_array([list(v) for v in data.values()])
    else:
        data = np.asarray(data)
    return np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)


def _can_safely_cast_to_float(vals: Sequence[Any]) -> bool:
    """Check if all numeric values can be converted to float without losing precision or distinctness."""
    for v in vals:
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            if abs(v) >= (1 << 53) or int(float(v)) != v:
                return False
        elif isinstance(v, (float, np.floating)):
            if not np.isnan(v) and float(v) != v:
                return False
    return True


def _clean_object_array(arr: npt.NDArray, extra_vals: Sequence[Any] | None = None) -> npt.NDArray:  # noqa: C901
    """Normalize object ndarray by replacing missing sentinels with NaN and downcasting numeric arrays when safe."""
    if arr.dtype != object:
        return arr
    out = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        out[idx] = _normalize_scalar(val)
    non_nan = [v for v in out.flat if not (isinstance(v, float) and np.isnan(v))]
    vals_to_check = (
        non_nan if extra_vals is None else non_nan + [_normalize_scalar(v) for v in extra_vals if not _is_missing(v)]
    )
    if len(non_nan) > 0:
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in non_nan):
            # Only downcast to integer or float if every value (including domain and reference data in vals_to_check)
            # can be safely represented without loss of precision or float promotion collisions (e.g. abs(v) < 2**53).
            if _can_safely_cast_to_float(vals_to_check):
                if not any(isinstance(v, float) and np.isnan(v) for v in out.flat):
                    int_arr = out.astype(int)
                    if all(int_arr[idx] == out[idx] for idx, _ in np.ndenumerate(out)):
                        return int_arr
                return out.astype(float)
            return out
        elif all(_is_numeric_scalar(v) for v in non_nan):
            if _can_safely_cast_to_float(vals_to_check):
                return out.astype(float)
            return out
        elif all(isinstance(v, bool) for v in non_nan):
            if not any(isinstance(v, float) and np.isnan(v) for v in out.flat):
                return out.astype(bool)
    # Retain object dtype for strings (avoids fixed-width Unicode blowup) and other/mixed types
    return out


def _is_numeric_scalar(val: Any) -> bool:
    """Check if a value is a real numeric scalar type."""
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool)


def _unwrap_framework_array(data: Any) -> Any:
    """Unwrap framework tensors, Series, and Array-API/DLPack/CuPy objects into a NumPy ndarray."""
    if isinstance(data, np.ndarray):
        return data
    if hasattr(data, "detach") and callable(data.detach):
        data = data.detach()
    if hasattr(data, "cpu") and callable(data.cpu):
        data = data.cpu()
    if hasattr(data, "to_numpy") and callable(data.to_numpy):
        return np.asarray(data.to_numpy())
    if hasattr(data, "numpy") and callable(data.numpy):
        return np.asarray(data.numpy())
    if (
        not isinstance(data, Mapping)
        and getattr(data, "__cuda_array_interface__", None) is not None
        and callable(getattr(data, "get", None))
    ):
        return np.asarray(data.get())
    if callable(getattr(data, "__array__", None)) or getattr(data, "__array_interface__", None) is not None:
        return np.asarray(data)
    if callable(getattr(data, "__dlpack__", None)):
        return np.from_dlpack(data)
    return data


def _to_domain_array(domain_values: Any, *, allow_duplicates: bool = False) -> npt.NDArray:  # noqa: C901
    """Convert domain values to a validated 1-D ndarray with no missing (or duplicate) entries."""
    domain_values = _unwrap_framework_array(domain_values)
    if isinstance(domain_values, np.ndarray):
        if domain_values.ndim != 1:
            raise ValueError("The value_domain must be a 1D array.")
        if domain_values.dtype != object:
            kind = domain_values.dtype.kind
            if (
                (kind == "f" and np.isnan(domain_values).any())
                or (kind == "c" and (np.isnan(domain_values.real) | np.isnan(domain_values.imag)).any())
                or (kind in {"M", "m"} and np.isnat(domain_values).any())
            ):
                raise ValueError("The value_domain cannot contain missing values.")
            if not allow_duplicates and len(np.unique(domain_values)) != len(domain_values):
                raise ValueError("The value_domain must not contain duplicate values.")
            return domain_values
        domain_list = list(domain_values)
    else:
        if isinstance(domain_values, (str, bytes)) or not hasattr(domain_values, "__iter__"):
            raise ValueError("The value_domain must be a 1D array.")
        domain_list = list(domain_values)

    if any(isinstance(v, (list, np.ndarray)) for v in domain_list):
        raise ValueError("The value_domain must be a 1D array.")
    if any(_is_missing(v) for v in domain_list):
        raise ValueError("The value_domain cannot contain missing values.")

    norm_list = [_normalize_scalar(v) for v in domain_list]
    if not allow_duplicates:
        try:
            has_duplicates = len(set(norm_list)) != len(norm_list)
        except TypeError as exc:
            raise ValueError("The value_domain must contain hashable values.") from exc
        if has_duplicates:
            raise ValueError("The value_domain must not contain duplicate values.")

    if all(isinstance(v, (float, np.floating)) for v in domain_list):
        return np.asarray(domain_list)
    if all(isinstance(v, bool) for v in norm_list):
        return np.asarray(norm_list, dtype=bool)
    if all(isinstance(v, str) for v in norm_list):
        return np.asarray(norm_list)
    if all(isinstance(v, bytes) for v in norm_list):
        return np.asarray(norm_list)
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in norm_list):
        as_arr = np.asarray(norm_list)
        if np.issubdtype(as_arr.dtype, np.integer):
            return as_arr
        arr = np.empty(len(norm_list), dtype=object)
        for i, v in enumerate(norm_list):
            arr[i] = v
        return arr
    if all(_is_numeric_scalar(v) for v in norm_list):
        as_arr = np.asarray(norm_list)
        if (
            as_arr.dtype != object
            and as_arr.ndim == 1
            and len(as_arr) == len(norm_list)
            and len(set(as_arr.tolist())) == len(set(norm_list))
            and all(v == arr_v.item() for v, arr_v in zip(norm_list, as_arr, strict=True))
        ):
            return as_arr
    arr = np.empty(len(norm_list), dtype=object)
    for i, v in enumerate(norm_list):
        arr[i] = v
    return _to_pure_integer_if_all_integral(arr)


def _extract_coder_dicts(
    data: Mapping[Any, Mapping[Any, Any]] | Sequence[Mapping[Any, Any]],
) -> list[Mapping[Any, Any]]:
    """Extract and validate coder mapping annotations."""
    if isinstance(data, Mapping):
        for coder, coder_dict in data.items():
            if not isinstance(coder_dict, Mapping):
                raise ValueError(
                    f"Expected a mapping of coders to unit annotations, but coder {coder!r} "
                    f"has non-mapping annotations of type {type(coder_dict).__name__}."
                )
        return list(data.values())
    for i, coder_dict in enumerate(data):
        if not isinstance(coder_dict, Mapping):
            raise ValueError(
                f"Expected a sequence of mappings for coder annotations, but element {i} "
                f"has non-mapping annotations of type {type(coder_dict).__name__}."
            )
    return list(data)


def _validate_metric_domain(domain_arr: npt.NDArray, level_of_measurement: LevelOfMeasurement) -> None:
    """Validate that domain element types are compatible with the chosen level_of_measurement."""
    if level_of_measurement in ("interval", "ratio", "circular", "bipolar", "polar"):
        if np.iscomplexobj(domain_arr) or any(isinstance(v, (complex, np.complexfloating)) for v in domain_arr):
            raise ValueError(f"Level of measurement {level_of_measurement!r} does not support complex values.")
        if any(isinstance(v, (set, frozenset)) for v in domain_arr):
            raise ValueError(f"Level of measurement {level_of_measurement!r} does not support set-valued ratings.")
    elif level_of_measurement in ("jaccard", "masi"):
        if not all(isinstance(v, (set, frozenset)) for v in domain_arr):
            raise ValueError(
                f"Level of measurement {level_of_measurement!r} requires set-valued ratings (set or frozenset)."
            )


def _validate_inferred_domain(domain_arr: npt.NDArray, level_of_measurement: LevelOfMeasurement) -> None:
    """Validate that an inferred (unordered) domain is permitted for the given level_of_measurement."""
    if level_of_measurement in ("jaccard", "masi") and not all(isinstance(v, (set, frozenset)) for v in domain_arr):
        raise ValueError(
            f"Level of measurement {level_of_measurement!r} requires set-valued ratings (set or frozenset)."
        )
    if (
        len(domain_arr) == 0
        or level_of_measurement == "nominal"
        or getattr(level_of_measurement, "order_independent", False)
    ):
        return
    all_numeric = all(_is_numeric_scalar(v) for v in domain_arr)
    all_str = all(isinstance(v, (str, bytes)) for v in domain_arr)
    all_bool = all(isinstance(v, (bool, np.bool_)) for v in domain_arr)
    all_set = all(isinstance(v, frozenset) for v in domain_arr)
    if all_str:
        raise ValueError(
            "When using strings, an ordered value_domain is required for level_of_measurement other than 'nominal'."
        )
    if all_bool:
        raise ValueError(
            "When using booleans, an ordered value_domain is required for level_of_measurement other than 'nominal'."
        )
    if all_set:
        if level_of_measurement in ("interval", "ratio", "circular", "bipolar", "polar"):
            raise ValueError(f"Level of measurement {level_of_measurement!r} does not support set-valued ratings.")
        if level_of_measurement not in ("nominal", "jaccard", "masi"):
            raise ValueError(
                "When using sets, an ordered value_domain is required"
                " for level_of_measurement other than 'nominal', 'jaccard', or 'masi'."
            )
        return
    if not all_numeric:
        raise ValueError(
            "When using mixed types, an ordered value_domain is required for level_of_measurement other than 'nominal'."
        )


def _domain_from_raw_values(
    distinct_values: Sequence[Any],
    value_domain: Any,
    level_of_measurement: LevelOfMeasurement,
) -> npt.NDArray:
    """Compute and validate the value domain from extracted mapping values."""
    unique_vals = list(dict.fromkeys(_normalize_scalar(v) for v in distinct_values))
    if not any(isinstance(v, frozenset) for v in unique_vals):
        try:
            unique_vals = sorted(unique_vals)
        except TypeError:
            pass

    computed_domain = _to_domain_array(unique_vals)

    if value_domain is None:
        _validate_inferred_domain(computed_domain, level_of_measurement)
        return computed_domain

    domain_arr = _to_domain_array(value_domain)
    domain_set = set(domain_arr)
    if any(v not in domain_set for v in unique_vals):
        raise ValueError("The reliability data contains out-of-domain values.")
    _validate_metric_domain(domain_arr, level_of_measurement)
    return domain_arr


def _dict_reliability_data_to_sparse(
    data: Mapping[Any, Mapping[Any, Any]] | Sequence[Mapping[Any, Any]],
    value_domain: Any,
    level_of_measurement: LevelOfMeasurement,
) -> _SparseRatings:
    """Convert dictionary-based reliability data into sparse ratings without allocating (N, V)."""
    coder_dicts = _extract_coder_dicts(data)

    units = list(dict.fromkeys(u for d in coder_dicts for u in d.keys()))
    distinct_values = list(
        dict.fromkeys(_normalize_scalar(v) for d in coder_dicts for v in d.values() if not _is_missing(v))
    )
    domain_arr = _domain_from_raw_values(distinct_values, value_domain, level_of_measurement)

    unit_to_idx = {u: i for i, u in enumerate(units)}
    dom_items = domain_arr if domain_arr.dtype == object else domain_arr.tolist()
    val_to_idx = {_normalize_scalar(v): i for i, v in enumerate(dom_items)}

    u_ids: list[int] = []
    v_codes: list[int] = []
    for d in coder_dicts:
        for u, v in d.items():
            if not _is_missing(v):
                u_ids.append(unit_to_idx[u])
                v_codes.append(val_to_idx[_normalize_scalar(v)])

    return _SparseRatings(
        unit_ids=np.array(u_ids, dtype=np.intp),
        val_codes=np.array(v_codes, dtype=np.intp),
        n_units=len(units),
        domain=domain_arr,
        unit_keys=tuple(units),
    )


def _domain_from_reliability_data(
    reliability_data: npt.NDArray, *, allow_arbitrary_objects: bool = False
) -> npt.NDArray:
    """Extract unique non-missing values from reliability data."""
    kind = reliability_data.dtype.kind
    if kind in {"i", "u", "b"}:
        return np.unique(reliability_data)
    elif kind == "f":
        return np.unique(reliability_data[~np.isnan(reliability_data)])
    elif kind == "U":
        return np.unique(reliability_data[reliability_data != "nan"])
    elif kind == "S":
        return np.unique(reliability_data[reliability_data != b"nan"])
    elif kind == "O":
        unique_vals = list(dict.fromkeys(_normalize_scalar(v) for v in reliability_data.flat if not _is_missing(v)))
        if len(unique_vals) == 0:
            return np.empty(0, dtype=object)
        if allow_arbitrary_objects or all(
            _is_numeric_scalar(v) or isinstance(v, (str, bytes, bool, frozenset)) for v in unique_vals
        ):
            if not any(isinstance(v, frozenset) for v in unique_vals):
                try:
                    unique_vals = sorted(unique_vals)
                except TypeError:
                    pass
            return _to_domain_array(unique_vals)
    raise ValueError(f"Don't know how to construct value domain for dtype kind {kind}.")


def _extract_table_columns(
    table: Any, coder_col: Any, unit_col: Any, value_col: Any
) -> tuple[list[Any], list[Any], list[Any]]:
    """Extract coder, unit, and value columns from tabular data."""
    is_column_accessible = (
        isinstance(table, Mapping)
        or hasattr(table, "columns")
        or (hasattr(table, "dtype") and getattr(table.dtype, "names", None) is not None)
    )
    if is_column_accessible:
        cols_cache: dict[Any, list[Any]] = {}
        for col in (coder_col, unit_col, value_col):
            try:
                if col not in cols_cache:
                    cols_cache[col] = list(table[col])
            except TypeError:
                pass

        def _get_col(col: Any) -> list[Any]:
            try:
                if col in cols_cache:
                    return list(cols_cache[col])
            except TypeError:
                pass
            return list(table[col])

        return _get_col(coder_col), _get_col(unit_col), _get_col(value_col)
    c_list: list[Any] = []
    u_list: list[Any] = []
    v_list: list[Any] = []
    for row in table:
        c_list.append(row[coder_col])
        u_list.append(row[unit_col])
        v_list.append(row[value_col])
    return c_list, u_list, v_list


def _columns_to_sparse(  # noqa: C901
    c_list: list[Any],
    u_list: list[Any],
    v_list: list[Any],
    value_domain: Any = None,
    *,
    level_of_measurement: LevelOfMeasurement = "nominal",
) -> _SparseRatings:
    """Convert extracted (coder, unit, value) column lists into _SparseRatings."""
    if not (len(c_list) == len(u_list) == len(v_list)):
        raise ValueError("Columns coder_col, unit_col, and value_col must all have the same length.")
    if len(c_list) == 0:
        raise ValueError("The provided table is empty.")

    # Register each non-missing unit first so units with all-missing ratings are retained
    unit_map: dict[Any, int] = {}
    for u in u_list:
        if not _is_missing(u) and u not in unit_map:
            unit_map[u] = len(unit_map)

    if len(unit_map) == 0:
        raise InsufficientRatingsError("No valid units found in the table.")

    # Check duplicate ratings per (coder, unit) pair and collect valid non-missing ratings
    seen_pairs: set[tuple[Any, Any]] = set()
    valid_u_indices: list[int] = []
    valid_v: list[Any] = []
    for c, u, v in zip(c_list, u_list, v_list, strict=True):
        if _is_missing(c) or _is_missing(u):
            continue
        pair = (c, u)
        if pair in seen_pairs:
            raise ValueError(f"Coder {c!r} has duplicate ratings for unit {u!r}.")
        seen_pairs.add(pair)
        if not _is_missing(v):
            valid_u_indices.append(unit_map[u])
            valid_v.append(_normalize_scalar(v))

    if len(valid_v) == 0:
        raise InsufficientRatingsError("No valid non-missing ratings found in the table.")

    if value_domain is not None:
        domain_arr = _to_domain_array(value_domain)
    else:
        distinct_v = list(dict.fromkeys(valid_v))
        domain_arr = _domain_from_raw_values(distinct_v, value_domain=None, level_of_measurement=level_of_measurement)

    dom_items = domain_arr if domain_arr.dtype == object else domain_arr.tolist()
    val_map = {_normalize_scalar(val): i for i, val in enumerate(dom_items)}
    if value_domain is not None:
        if any(v not in val_map for v in valid_v):
            raise ValueError("The reliability data contains out-of-domain values.")
        _validate_metric_domain(domain_arr, level_of_measurement)

    return _SparseRatings(
        unit_ids=np.array(valid_u_indices, dtype=np.intp),
        val_codes=np.array([val_map[v] for v in valid_v], dtype=np.intp),
        n_units=len(unit_map),
        domain=domain_arr,
        unit_keys=tuple(unit_map.keys()),
    )


def _columns_to_value_counts(
    c_list: list[Any],
    u_list: list[Any],
    v_list: list[Any],
    value_domain: Any = None,
    *,
    level_of_measurement: LevelOfMeasurement = "nominal",
) -> tuple[npt.NDArray[np.int_], npt.NDArray]:
    """Convert extracted (coder, unit, value) column lists into (value_counts, value_domain)."""
    sr = _columns_to_sparse(
        c_list, u_list, v_list, value_domain=value_domain, level_of_measurement=level_of_measurement
    )
    return _sparse_to_value_counts(sr), sr.domain


def table_to_value_counts(
    table: Any,
    coder_col: Any,
    unit_col: Any,
    value_col: Any,
    value_domain: Any = None,
    *,
    level_of_measurement: LevelOfMeasurement = "nominal",
) -> tuple[npt.NDArray[np.int_], npt.NDArray]:
    """Convert a long/tidy tabular dataset into a (value_counts, value_domain) pair.

    Parameters
    ----------
    table : DataFrame, mapping of columns, or sequence of records
        Tabular reliability data where each row/record represents a single rating assigned
        by a coder to a unit.
    coder_col : hashable
        Name or index of the column containing coder identifiers.
    unit_col : hashable
        Name or index of the column containing unit identifiers.
    value_col : hashable
        Name or index of the column containing assigned values/ratings.
    value_domain : array_like, optional
        Explicit domain of possible values. If not provided, it is inferred from unique
        non-missing values observed in `value_col`.
    level_of_measurement : string or callable, default "nominal"
        Level of measurement used to validate the explicit or inferred value domain.

    Returns
    -------
    value_counts : ndarray, shape (N, V)
        Number of coders that assigned each value in `value_domain` to each unit.
    value_domain : ndarray, shape (V,)
        The ordered domain of values corresponding to the columns of `value_counts`.
    """
    c_list, u_list, v_list = _extract_table_columns(table, coder_col, unit_col, value_col)
    return _columns_to_value_counts(
        c_list, u_list, v_list, value_domain=value_domain, level_of_measurement=level_of_measurement
    )


def _validate_value_counts_array(raw_counts: Any, name: str) -> npt.NDArray[np.int_]:
    """Convert and validate a 2D array of finite, non-negative integer value counts."""
    counts = _to_numpy_array(raw_counts)
    if counts.dtype == object:
        counts = _clean_object_array(counts)
    if counts.ndim != 2:
        raise ValueError(f"The {name} must be a 2D array.")
    is_int = np.issubdtype(counts.dtype, np.integer)
    is_float = np.issubdtype(counts.dtype, np.floating)
    int_max = np.iinfo(np.int_).max
    if (
        not (is_int or is_float)
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (is_int and counts.size > 0 and int(np.max(counts)) > int_max)
        or (is_float and not ((counts % 1 == 0).all() and (counts < float(int_max + 1)).all()))
    ):
        raise ValueError(f"The {name} must contain finite, non-negative integer counts.")
    counts_int = counts.astype(np.int_, copy=False)
    if counts_int.size > 0 and counts_int.shape[1] > 1 and int(np.max(counts_int)) > int_max // counts_int.shape[1]:
        if any(sum(int(x) for x in row) > int_max for row in counts_int):
            raise ValueError(f"Row sums of {name} exceed the maximum supported integer size.")
    return counts_int


def _has_pairable_unit(sr: _SparseRatings) -> bool:
    """Return True if at least one unit in sr has >= 2 ratings."""
    if len(sr.unit_ids) == 0:
        return False
    if sr.counts is None:
        m_u = np.bincount(sr.unit_ids, minlength=sr.n_units)
    else:
        m_u = np.zeros(sr.n_units, dtype=np.int_)
        np.add.at(m_u, sr.unit_ids, sr.counts)
    return bool((m_u >= 2).any())


def _validate_sparse_domain_and_pairable(obs_sparse: _SparseRatings, *, allow_single_value_domain: bool) -> None:
    """Validate that obs_sparse has pairable ratings and (unless allowed) more than one domain value."""
    if len(obs_sparse.domain) == 0:
        raise InsufficientRatingsError("There has to be more than one value in the domain.")
    has_pairable = _has_pairable_unit(obs_sparse)
    if len(obs_sparse.domain) == 1:
        if not has_pairable:
            raise InsufficientRatingsError(
                "There has to be at least one unit with values assigned by at least two coders."
            )
        if not allow_single_value_domain:
            raise ZeroExpectedDisagreementError("There has to be more than one value in the domain.")
    elif not has_pairable:
        raise InsufficientRatingsError("There has to be at least one unit with values assigned by at least two coders.")


def _prepare_sparse_data_and_domain(  # noqa: C901
    reliability_data: Any = None,
    value_counts: Any = None,
    value_domain: Any = None,
    level_of_measurement: LevelOfMeasurement = "interval",
    all_reliability_data: Any = None,
    all_value_counts: Any = None,
    random_coincidences: Any = None,
    coders_axis: CodersAxis = "rows",
    coder_col: Any = _DEFAULT_COL,
    unit_col: Any = _DEFAULT_COL,
    value_col: Any = _DEFAULT_COL,
    *,
    allow_single_value_domain: bool = False,
) -> tuple[_SparseRatings, npt.NDArray | None, npt.NDArray[np.int_] | None]:
    """Validate and prepare sparse ratings and value_domain without materializing (N, V) for reliability_data."""
    if coders_axis not in (0, 1, "rows", "row", "columns", "col", "cols"):
        raise ValueError(f"Invalid coders_axis {coders_axis!r}. Expected 0, 1, 'rows', or 'columns'.")
    transpose_coders = coders_axis in (1, "columns", "col", "cols")

    subsample_params = [
        all_reliability_data is not None,
        all_value_counts is not None,
        random_coincidences is not None,
    ]
    if sum(subsample_params) > 1:
        raise ValueError(
            "At most one of all_reliability_data, all_value_counts, or random_coincidences can be provided."
        )

    all_rel_arr: npt.NDArray | None = None
    if all_reliability_data is not None:
        if _is_dict_reliability_data(all_reliability_data):
            raise ValueError("Subsample with dict all_reliability_data is not supported.")
        all_rel_arr = _to_numpy_array(all_reliability_data)
        if all_rel_arr.ndim != 2:
            raise ValueError("The all_reliability_data must be a 2D array.")
        if transpose_coders:
            all_rel_arr = all_rel_arr.T
        if all_rel_arr.dtype == object:
            extra_domain_vals = list(_to_domain_array(value_domain)) if value_domain is not None else None
            all_rel_arr = _clean_object_array(all_rel_arr, extra_vals=extra_domain_vals)

    if coder_col is not _DEFAULT_COL or unit_col is not _DEFAULT_COL or value_col is not _DEFAULT_COL:
        if coder_col is _DEFAULT_COL or unit_col is _DEFAULT_COL or value_col is _DEFAULT_COL:
            raise ValueError("All three of coder_col, unit_col, and value_col must be specified together.")
        if reliability_data is None:
            raise ValueError("A tabular dataset must be provided as reliability_data when specifying column names.")
        if value_counts is not None:
            raise ValueError("Cannot provide value_counts when coder_col, unit_col, and value_col are specified.")
        if transpose_coders and all_reliability_data is None:
            raise ValueError(
                "coders_axis='columns' is not supported for tabular reliability_data without all_reliability_data."
            )

        c_list, u_list, v_list = _extract_table_columns(reliability_data, coder_col, unit_col, value_col)
        if not (len(c_list) == len(u_list) == len(v_list)):
            raise ValueError("Columns coder_col, unit_col, and value_col must all have the same length.")
        if len(c_list) == 0:
            raise ValueError("The provided table is empty.")

        effective_domain: Any = value_domain
        if all_rel_arr is not None:
            all_computed_domain = _domain_from_reliability_data(
                all_rel_arr, allow_arbitrary_objects=value_domain is not None
            )
            if value_domain is not None:
                effective_domain = _to_domain_array(value_domain)
                if not set(all_computed_domain).issubset(set(effective_domain)):
                    raise ValueError("The reference reliability data contains out-of-domain values.")
            else:
                table_valid_v = [
                    _normalize_scalar(v)
                    for c, u, v in zip(c_list, u_list, v_list, strict=True)
                    if not _is_missing(c) and not _is_missing(u) and not _is_missing(v)
                ]
                if len(table_valid_v) == 0:
                    raise InsufficientRatingsError("No valid non-missing ratings found in the table.")
                combined_vals = list(dict.fromkeys(table_valid_v + list(all_computed_domain)))
                effective_domain = _domain_from_raw_values(
                    combined_vals, value_domain=None, level_of_measurement=level_of_measurement
                )

        obs_sparse = _columns_to_sparse(
            c_list,
            u_list,
            v_list,
            value_domain=effective_domain,
            level_of_measurement=level_of_measurement,
        )
        _validate_sparse_domain_and_pairable(obs_sparse, allow_single_value_domain=allow_single_value_domain)
        return obs_sparse, all_rel_arr, None

    if (reliability_data is None) == (value_counts is None):
        raise ValueError("Either reliability_data or value_counts must be provided, but not both.")

    raw_vc: npt.NDArray[np.int_] | None = None
    if reliability_data is not None:
        if _is_dict_reliability_data(reliability_data):
            if transpose_coders:
                raise ValueError("coders_axis='columns' is not supported for dict reliability_data.")
            if all_reliability_data is not None:
                raise ValueError("Subsample with dict reliability_data is not supported.")
            obs_sparse = _dict_reliability_data_to_sparse(
                reliability_data,
                value_domain,
                level_of_measurement,
            )
        else:
            rel_arr = _to_numpy_array(reliability_data)
            if rel_arr.ndim != 2:
                raise ValueError("reliability_data must be a 2D array with shape (coders, units).")
            if transpose_coders:
                rel_arr = rel_arr.T
            if all_rel_arr is None and rel_arr.dtype.kind in {"i", "u", "b", "f", "U", "S"}:
                if value_domain is None:
                    u_ids, valid_vals = _extract_non_missing(rel_arr)
                    res_domain, val_codes = np.unique(valid_vals, return_inverse=True)
                    if rel_arr.dtype.kind in {"U", "S", "b"}:
                        _validate_inferred_domain(res_domain, level_of_measurement)
                    obs_sparse = _SparseRatings(
                        u_ids, val_codes.astype(np.intp, copy=False), rel_arr.shape[1], res_domain
                    )
                else:
                    res_domain = _to_domain_array(value_domain)
                    u_ids, val_codes = _map_array_to_codes(rel_arr, res_domain, require_in_domain=True)
                    obs_sparse = _SparseRatings(u_ids, val_codes, rel_arr.shape[1], res_domain)
            else:
                if all_reliability_data is not None:
                    assert all_rel_arr is not None
                    all_computed_domain = _domain_from_reliability_data(
                        all_rel_arr, allow_arbitrary_objects=value_domain is not None
                    )
                else:
                    all_computed_domain = None

                if rel_arr.dtype == object:
                    extra_vals: list[Any] = list(_to_domain_array(value_domain)) if value_domain is not None else []
                    if all_computed_domain is not None:
                        extra_vals = extra_vals + list(all_computed_domain)
                    rel_arr = _clean_object_array(rel_arr, extra_vals=extra_vals if extra_vals else None)
                computed_value_domain = _domain_from_reliability_data(
                    rel_arr, allow_arbitrary_objects=value_domain is not None
                )

                if all_computed_domain is not None:
                    combined_vals = list(dict.fromkeys(list(computed_value_domain) + list(all_computed_domain)))
                    if not any(isinstance(v, frozenset) for v in combined_vals):
                        try:
                            combined_vals = sorted(combined_vals)
                        except TypeError:
                            pass
                    combined_computed_domain = _to_domain_array(combined_vals)
                else:
                    combined_computed_domain = computed_value_domain

                if value_domain is None:
                    kind = rel_arr.dtype.kind
                    all_kind = all_rel_arr.dtype.kind if all_rel_arr is not None else None
                    if kind in {"U", "S", "O", "b"} or all_kind in {"U", "S", "O", "b"}:
                        _validate_inferred_domain(combined_computed_domain, level_of_measurement)
                    res_domain = combined_computed_domain
                else:
                    res_domain = _to_domain_array(value_domain)

                u_ids, val_codes = _map_array_to_codes(rel_arr, res_domain, require_in_domain=True)
                if value_domain is not None and all_computed_domain is not None:
                    res_domain_set = set(res_domain if res_domain.dtype == object else res_domain.tolist())
                    all_comp_items = (
                        all_computed_domain if all_computed_domain.dtype == object else all_computed_domain.tolist()
                    )
                    if not set(all_comp_items).issubset(res_domain_set):
                        raise ValueError("The reference reliability data contains out-of-domain values.")
                obs_sparse = _SparseRatings(u_ids, val_codes, rel_arr.shape[1], res_domain)
    else:
        if transpose_coders and all_reliability_data is None:
            raise ValueError("coders_axis='columns' is not supported for value_counts without all_reliability_data.")
        raw_vc = _validate_value_counts_array(value_counts, "value_counts")

        if value_domain is None:
            res_domain = np.arange(raw_vc.shape[1])
        else:
            res_domain = _to_domain_array(value_domain, allow_duplicates=all_rel_arr is None)

        if raw_vc.shape[1] != len(res_domain):
            raise ValueError("The value domain should be equal to the number of columns of value_counts.")
        obs_sparse = _sparse_from_value_counts(raw_vc, res_domain)

    _validate_sparse_domain_and_pairable(obs_sparse, allow_single_value_domain=allow_single_value_domain)

    return obs_sparse, all_rel_arr, raw_vc


def _compute_expected_coincidences(
    value_domain: npt.NDArray,
    n_v: npt.NDArray,
    dtype: np.dtype,
    all_rel_arr: npt.NDArray | None,
    all_value_counts: Any,
    random_coincidences: Any,
) -> tuple[npt.NDArray | None, npt.NDArray, bool]:
    """Compute optional precomputed coincidence matrix e, marginal counts dist_n_v, and reference flag."""
    if all_rel_arr is not None or all_value_counts is not None:
        if all_rel_arr is not None:
            all_computed_domain = _domain_from_reliability_data(all_rel_arr, allow_arbitrary_objects=True)
            if not set(all_computed_domain).issubset(set(value_domain)):
                raise ValueError("The reference reliability data contains out-of-domain values.")
            all_counts = _reliability_data_to_value_counts(all_rel_arr, value_domain)
            source_name = "all_reliability_data"
        else:
            all_counts = _validate_value_counts_array(all_value_counts, "all_value_counts")
            if all_counts.shape[1] != len(value_domain):
                raise ValueError(
                    "The number of columns of all_value_counts should be equal to the value domain length."
                )
            source_name = "all_value_counts"
        all_pairable = all_counts.sum(axis=-1)
        if (all_pairable <= 1).all():
            raise InsufficientRatingsError(
                f"There has to be at least one unit in {source_name} with values assigned by at least two coders."
            )
        all_n_v = (
            all_counts[all_pairable >= 2].sum(axis=0, dtype=np.result_type(dtype, np.float64)).astype(dtype, copy=False)
        )
        return None, all_n_v, True
    elif random_coincidences is not None:
        e = _to_numpy_array(random_coincidences, dtype=dtype)
        if e.shape != (len(value_domain), len(value_domain)):
            raise ValueError(
                f"The random_coincidences shape {e.shape} must be equal to {(len(value_domain), len(value_domain))}."
            )
        if not np.isfinite(e).all() or (e < 0).any() or e.sum() <= 0:
            raise ValueError("The random_coincidences matrix must be non-negative, finite, and have a positive sum.")
        if not np.allclose(e, e.T):
            raise ValueError("The random_coincidences matrix must be symmetric.")
        return e, e.sum(axis=0), True
    else:
        return None, n_v, False


_NO_CIRCULAR = object()


def _matrix_free_metric_kind(level_of_measurement: LevelOfMeasurement) -> tuple[str, Any] | None:
    """Return (kind, param) if level_of_measurement has an exact matrix-free O(N*M) formulation."""
    if isinstance(level_of_measurement, str):
        if level_of_measurement in ("nominal", "ordinal", "interval", "circular"):
            return level_of_measurement, None
        return None
    circ = getattr(level_of_measurement, "_circular_circumference", _NO_CIRCULAR)
    if circ is not _NO_CIRCULAR:
        return "circular", circ
    return None


def _domain_has_duplicates(domain: npt.NDArray) -> bool:
    """Return True if domain contains any duplicate labels (possible for value_counts-only inputs)."""
    if domain.dtype != object:
        return len(np.unique(domain)) != len(domain)
    return len(set(domain)) != len(domain)


def _sparse_pairable(
    sr: _SparseRatings,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.int_] | None, npt.NDArray[np.int_], int]:
    """Filter sparse ratings to units with >= 2 ratings, remapped to dense 0..n_pairable-1."""
    if sr.counts is None:
        m_u = np.bincount(sr.unit_ids, minlength=sr.n_units).astype(np.int_, copy=False)
    else:
        m_u = np.zeros(sr.n_units, dtype=np.int_)
        np.add.at(m_u, sr.unit_ids, sr.counts)
    valid_units = m_u >= 2
    n_pairable = int(np.count_nonzero(valid_units))
    unit_remap = np.full(sr.n_units, -1, dtype=np.intp)
    unit_remap[valid_units] = np.arange(n_pairable, dtype=np.intp)
    mask = valid_units[sr.unit_ids]
    u = unit_remap[sr.unit_ids[mask]]
    v = sr.val_codes[mask]
    c = sr.counts[mask] if sr.counts is not None else None
    return u, v, c, m_u[valid_units], n_pairable


def _sparse_marginals(
    v: npt.NDArray[np.intp],
    c: npt.NDArray[np.int_] | None,
    n_values: int,
    m_u: npt.NDArray[np.int_],
) -> tuple[npt.NDArray[np.int_] | None, npt.NDArray[np.float64], int, float]:
    """Compute per-value marginal counts and total pairable ratings safely without int64 overflow."""
    if c is None:
        n_v_int = np.bincount(v, minlength=n_values).astype(np.int_, copy=False)
        n_total_int = len(v)
        return n_v_int, n_v_int.astype(np.float64), n_total_int, float(n_total_int)
    int_max = np.iinfo(np.int_).max
    if len(m_u) > 0 and int(np.max(m_u)) > int_max // len(m_u):
        n_total_int = sum(int(x) for x in m_u)
    else:
        n_total_int = int(np.sum(m_u))
    if n_total_int <= int_max:
        n_v_int = np.zeros(n_values, dtype=np.int_)
        np.add.at(n_v_int, v, c)
        return n_v_int, n_v_int.astype(np.float64), n_total_int, float(n_total_int)
    n_v_f64 = np.asarray(np.bincount(v, weights=c.astype(np.float64), minlength=n_values), dtype=np.float64)
    return None, n_v_f64, n_total_int, float(n_total_int)


def _sparse_1d_variance(
    u_o: npt.NDArray[np.intp],
    v_o: npt.NDArray[np.intp],
    c_o: npt.NDArray[np.int_] | None,
    m_o: npt.NDArray[np.int_],
    n_pair_o: int,
    n_o_f64: float,
    n_v_e_f64: npt.NDArray[np.float64],
    n_e_f64: float,
    val_dom: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """Compute (do_var, de_var) for 1D scalar values val_dom using shifted-mean sum of squares."""
    m_o_f = m_o.astype(np.float64)
    y_obs = val_dom[v_o]
    if c_o is None:
        sum_u = np.bincount(u_o, weights=y_obs, minlength=n_pair_o)
        mean_u = sum_u / m_o_f
        diff_u = y_obs - mean_u[u_o]
        ss_u = np.bincount(u_o, weights=diff_u * diff_u, minlength=n_pair_o)
    else:
        c_o_f = c_o.astype(np.float64)
        sum_u = np.bincount(u_o, weights=c_o_f * y_obs, minlength=n_pair_o)
        mean_u = sum_u / m_o_f
        diff_u = y_obs - mean_u[u_o]
        ss_u = np.bincount(u_o, weights=c_o_f * (diff_u * diff_u), minlength=n_pair_o)
    do_var = float(np.sum((m_o_f / (m_o_f - 1.0)) * ss_u)) / n_o_f64

    mean_e = float(np.sum(n_v_e_f64 * val_dom)) / n_e_f64
    diff_e = val_dom - mean_e
    de_var = float(np.sum(n_v_e_f64 * (diff_e * diff_e))) / (n_e_f64 - 1.0)
    return do_var, de_var


def _alpha_nominal_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    dtype: np.dtype,
    zero_val: float | None = None,
) -> AlphaResult[Any]:
    """Compute nominal Krippendorff's alpha in O(N*M) memory without building a V x V matrix."""
    n_values = len(obs.domain)
    u_o, v_o, c_o, m_o, n_pair_o = _sparse_pairable(obs)
    n_v_o_int, n_v_o_f64, n_o_int, n_o_f64 = _sparse_marginals(v_o, c_o, n_values, m_o)
    if ref is None:
        n_v_e_int, n_v_e_f64, n_e_int, n_e_f64 = n_v_o_int, n_v_o_f64, n_o_int, n_o_f64
    else:
        _, v_r, c_r, m_r, _ = _sparse_pairable(ref)
        n_v_e_int, n_v_e_f64, n_e_int, n_e_f64 = _sparse_marginals(v_r, c_r, n_values, m_r)

    if c_o is not None:
        grp_u, grp_c = u_o, c_o
    else:
        keys = u_o.astype(np.int64) * np.int64(n_values) + v_o.astype(np.int64)
        uniq_keys, grp_c = np.unique(keys, return_counts=True)
        grp_u = (uniq_keys // np.int64(n_values)).astype(np.intp, copy=False)

    max_exact = _max_exact_int(dtype)
    if n_v_e_int is not None and int(np.max(m_o)) <= (1 << 30):
        scale_l = _bounded_lcm(m_o - 1, max_exact)
        if scale_l is not None and scale_l * n_o_int <= max_exact and n_e_int * n_e_int <= max_exact:
            unit_dis_int = np.zeros(n_pair_o, dtype=np.int64)
            np.add.at(unit_dis_int, grp_u, grp_c * (m_o[grp_u] - grp_c))
            o_num_scaled = int(np.sum(unit_dis_int * (scale_l // (m_o - 1))))
            e_num = int(np.sum(n_v_e_int * (n_e_int - n_v_e_int)))
            if e_num == 0:
                do_zero = dtype.type(o_num_scaled) / (dtype.type(n_o_int) * dtype.type(scale_l))
                return _zero_de_result(do_zero, dtype, zero_val)
            do = dtype.type(o_num_scaled) / (dtype.type(n_o_int) * dtype.type(scale_l))
            de = dtype.type(e_num) / (dtype.type(n_e_int) * dtype.type(n_e_int - 1))
            if ref is None and o_num_scaled * (n_e_int - 1) <= max_exact and e_num * scale_l <= max_exact:
                alpha_val = dtype.type(1) - dtype.type(o_num_scaled * (n_e_int - 1)) / dtype.type(e_num * scale_l)
            else:
                alpha_val = dtype.type(1) - do / de
            return AlphaResult(alpha=alpha_val, d_o=do, d_e=de)

    grp_c_f = grp_c.astype(np.float64)
    m_o_f = m_o.astype(np.float64)
    unit_dis_f = np.bincount(grp_u, weights=grp_c_f * (m_o_f[grp_u] - grp_c_f), minlength=n_pair_o)
    do_calc = float(np.sum(unit_dis_f / (m_o_f - 1.0))) / n_o_f64
    de_calc = float(np.sum((n_v_e_f64 / n_e_f64) * ((n_e_f64 - n_v_e_f64) / (n_e_f64 - 1.0))))
    if de_calc == 0.0:
        return _zero_de_result(do_calc, dtype, zero_val)
    return AlphaResult(
        alpha=dtype.type(1) - dtype.type(do_calc / de_calc),
        d_o=dtype.type(do_calc),
        d_e=dtype.type(de_calc),
    )


def _alpha_1d_squared_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    y_domain: npt.NDArray[np.float64],
    dtype: np.dtype,
    *,
    d_mult: int = 1,
    exact_int_z: npt.NDArray[np.int64] | None = None,
    zero_val: float | None = None,
) -> AlphaResult[Any]:
    """Compute Krippendorff's alpha for any 1D squared metric (interval or ordinal mid-ranks) in O(N*M)."""
    n_values = len(obs.domain)
    u_o, v_o, c_o, m_o, n_pair_o = _sparse_pairable(obs)
    n_v_o_int, n_v_o_f64, n_o_int, n_o_f64 = _sparse_marginals(v_o, c_o, n_values, m_o)
    if ref is None:
        n_v_e_int, n_v_e_f64, n_e_int, n_e_f64 = n_v_o_int, n_v_o_f64, n_o_int, n_o_f64
    else:
        _, v_r, c_r, m_r, _ = _sparse_pairable(ref)
        n_v_e_int, n_v_e_f64, n_e_int, n_e_f64 = _sparse_marginals(v_r, c_r, n_values, m_r)

    if exact_int_z is not None and n_v_e_int is not None:
        z = exact_int_z - np.min(exact_int_z)
        z_max = int(np.max(z))
        max_exact = _max_exact_int(dtype)
        d_scale = d_mult * d_mult
        scale_l = _bounded_lcm(m_o - 1, max_exact)
        max_m = int(np.max(m_o))
        if (
            scale_l is not None
            and 2 * n_e_int * n_e_int * z_max * z_max <= max_exact
            and 2 * max_m * max_m * z_max * z_max <= (1 << 62)
            and scale_l * 2 * n_o_int * max_m * z_max * z_max <= max_exact
            and scale_l * d_scale * n_o_int <= max_exact
            and d_scale * n_e_int * (n_e_int - 1) <= max_exact
        ):
            z_obs = z[v_o]
            s1_u = np.zeros(n_pair_o, dtype=np.int64)
            s2_u = np.zeros(n_pair_o, dtype=np.int64)
            if c_o is None:
                np.add.at(s1_u, u_o, z_obs)
                np.add.at(s2_u, u_o, z_obs * z_obs)
            else:
                np.add.at(s1_u, u_o, c_o * z_obs)
                np.add.at(s2_u, u_o, c_o * z_obs * z_obs)
            unit_pair_sum = 2 * (m_o * s2_u - s1_u * s1_u)
            o_num_scaled = int(np.sum(unit_pair_sum * (scale_l // (m_o - 1))))
            e_s1 = int(np.sum(n_v_e_int * z))
            e_s2 = int(np.sum(n_v_e_int * z * z))
            e_num = 2 * (n_e_int * e_s2 - e_s1 * e_s1)
            if e_num == 0:
                do_zero = dtype.type(o_num_scaled) / (dtype.type(n_o_int) * dtype.type(scale_l * d_scale))
                return _zero_de_result(do_zero, dtype, zero_val)
            do = dtype.type(o_num_scaled) / (dtype.type(n_o_int) * dtype.type(scale_l * d_scale))
            de = dtype.type(e_num) / (dtype.type(n_e_int * (n_e_int - 1)) * dtype.type(d_scale))
            if ref is None and o_num_scaled * (n_e_int - 1) <= max_exact and e_num * scale_l <= max_exact:
                alpha_val = dtype.type(1) - dtype.type(o_num_scaled * (n_e_int - 1)) / dtype.type(e_num * scale_l)
            else:
                alpha_val = dtype.type(1) - do / de
            return AlphaResult(alpha=alpha_val, d_o=do, d_e=de)

    y_shift = y_domain - y_domain[v_o[0]]
    max_abs = float(np.max(np.abs(y_shift)))
    scale = max_abs if max_abs > 1e140 else 1.0
    ys = y_shift / scale

    do_var, de_var = _sparse_1d_variance(u_o, v_o, c_o, m_o, n_pair_o, n_o_f64, n_v_e_f64, n_e_f64, ys)
    do_scaled = 2.0 * do_var
    de_scaled = 2.0 * de_var
    if de_scaled == 0.0:
        do_zero_f = dtype.type(0.0) if do_scaled == 0.0 else dtype.type(do_scaled * (scale * scale))
        return _zero_de_result(do_zero_f, dtype, zero_val)
    alpha_val = dtype.type(1) - dtype.type(do_scaled / de_scaled)
    if scale == 1.0:
        return AlphaResult(alpha=alpha_val, d_o=dtype.type(do_scaled), d_e=dtype.type(de_scaled))
    scale_sq = scale * scale
    do_out = dtype.type(0.0) if do_scaled == 0.0 else dtype.type(do_scaled * scale_sq)
    return AlphaResult(alpha=alpha_val, d_o=do_out, d_e=dtype.type(de_scaled * scale_sq))


def _alpha_ordinal_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    dtype: np.dtype,
    zero_val: float | None = None,
) -> AlphaResult[Any]:
    """Compute ordinal Krippendorff's alpha via exact 1D mid-rank reduction in O(N*M + V)."""
    n_values = len(obs.domain)
    ref_src = obs if ref is None else ref
    _, v_r, c_r, m_r, _ = _sparse_pairable(ref_src)
    n_v_e_int, n_v_e_f64, _, _ = _sparse_marginals(v_r, c_r, n_values, m_r)
    y_domain = np.cumsum(n_v_e_f64) - 0.5 * n_v_e_f64
    exact_two_r = (2 * np.cumsum(n_v_e_int) - n_v_e_int).astype(np.int64) if n_v_e_int is not None else None
    return _alpha_1d_squared_sparse(obs, ref, y_domain, dtype, d_mult=2, exact_int_z=exact_two_r, zero_val=zero_val)


def _alpha_interval_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    dtype: np.dtype,
    zero_val: float | None = None,
) -> AlphaResult[Any]:
    """Compute interval Krippendorff's alpha in O(N*M) memory without building a V x V matrix."""
    domain = obs.domain
    max_exact = _max_exact_int(dtype)
    exact_int_z: npt.NDArray[np.int64] | None = None
    d_mult = 1
    if np.issubdtype(domain.dtype, np.integer):
        dom_min = np.min(domain)
        shifted_int = (domain - dom_min).astype(np.int64)
        y_domain = shifted_int.astype(np.float64)
        exact_int_z = shifted_int
    else:
        y_domain = domain.astype(np.float64, copy=False)
        dom_shift = y_domain - np.min(y_domain)
        span = float(np.max(dom_shift))
        if span <= max_exact:
            if np.all(dom_shift == np.floor(dom_shift)):
                exact_int_z = np.rint(dom_shift).astype(np.int64)
            else:
                doubled = dom_shift * 2.0
                if np.all(doubled == np.floor(doubled)):
                    d_mult = 2
                    exact_int_z = np.rint(doubled).astype(np.int64)
    return _alpha_1d_squared_sparse(
        obs, ref, y_domain, dtype, d_mult=d_mult, exact_int_z=exact_int_z, zero_val=zero_val
    )


def _alpha_circular_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    u_f: float,
    dtype: np.dtype,
    *,
    u_int: int | None = None,
    zero_val: float | None = None,
) -> AlphaResult[Any]:
    """Compute circular Krippendorff's alpha via exact 2D unit-circle variance in O(N*M)."""
    n_values = len(obs.domain)
    u_o, v_o, c_o, m_o, n_pair_o = _sparse_pairable(obs)
    _, n_v_o_f64, _, n_o_f64 = _sparse_marginals(v_o, c_o, n_values, m_o)
    if ref is None:
        n_v_e_f64, n_e_f64 = n_v_o_f64, n_o_f64
    else:
        _, v_r, c_r, m_r, _ = _sparse_pairable(ref)
        _, n_v_e_f64, _, n_e_f64 = _sparse_marginals(v_r, c_r, n_values, m_r)

    if u_int is not None and np.issubdtype(obs.domain.dtype, np.integer):
        rem = np.remainder(obs.domain, u_int).astype(np.float64)
    else:
        dom_f = obs.domain.astype(np.float64, copy=False)
        rem = np.remainder(dom_f, u_f)
    theta = (2.0 * np.pi / u_f) * np.remainder(rem - rem[0], u_f)
    p_dom = np.cos(theta)
    q_dom = np.sin(theta)

    do_p, de_p = _sparse_1d_variance(u_o, v_o, c_o, m_o, n_pair_o, n_o_f64, n_v_e_f64, n_e_f64, p_dom)
    do_q, de_q = _sparse_1d_variance(u_o, v_o, c_o, m_o, n_pair_o, n_o_f64, n_v_e_f64, n_e_f64, q_dom)
    do_calc = 0.5 * (do_p + do_q)
    de_calc = 0.5 * (de_p + de_q)
    if de_calc == 0.0:
        return _zero_de_result(do_calc, dtype, zero_val)
    return AlphaResult(
        alpha=dtype.type(1) - dtype.type(do_calc / de_calc),
        d_o=dtype.type(do_calc),
        d_e=dtype.type(de_calc),
    )


def _prepare_reference_sparse(
    domain: npt.NDArray,
    all_rel_arr: npt.NDArray | None,
    all_value_counts: Any,
) -> _SparseRatings | None:
    """Build sparse reference ratings for matrix-free subsample alpha computation."""
    if all_rel_arr is not None:
        if all_rel_arr.dtype.kind not in {"i", "u", "b", "f", "U", "S", "O"}:
            _domain_from_reliability_data(all_rel_arr, allow_arbitrary_objects=True)
        ref_u, ref_v = _map_array_to_codes(
            all_rel_arr,
            domain,
            require_in_domain=True,
            out_of_domain_msg="The reference reliability data contains out-of-domain values.",
        )
        ref_sparse = _SparseRatings(ref_u, ref_v, all_rel_arr.shape[1], domain)
        source_name = "all_reliability_data"
    elif all_value_counts is not None:
        all_vc = _validate_value_counts_array(all_value_counts, "all_value_counts")
        if all_vc.shape[1] != len(domain):
            raise ValueError("The number of columns of all_value_counts should be equal to the value domain length.")
        ref_sparse = _sparse_from_value_counts(all_vc, domain)
        source_name = "all_value_counts"
    else:
        return None
    if not _has_pairable_unit(ref_sparse):
        raise InsufficientRatingsError(
            f"There has to be at least one unit in {source_name} with values assigned by at least two coders."
        )
    return ref_sparse


def _resolve_circular_fast_u(domain: npt.NDArray, param: Any) -> tuple[float, int | None] | None:
    """Return (u_float, u_int_or_None) eligible for matrix-free circular alpha, else None."""
    if not _is_native_finite_numeric_domain(domain):
        return None
    if param is None:
        if not _is_all_integer(domain):
            return None
        u_int = int(np.max(domain)) - int(np.min(domain)) + 1
        return (float(u_int), u_int) if u_int < (1 << 53) else None
    if isinstance(param, Fraction) or float(param) >= float(1 << 53):
        return None
    u_int = int(param) if isinstance(param, (int, np.integer)) else None
    if (
        u_int is None
        and np.issubdtype(domain.dtype, np.integer)
        and (int(np.min(domain)) <= -(1 << 53) or int(np.max(domain)) >= (1 << 53))
    ):
        return None
    return float(param), u_int


def _is_native_finite_numeric_domain(domain: npt.NDArray) -> bool:
    """Return True if domain is a native <=64-bit finite real numeric ndarray."""
    return (
        domain.dtype != object
        and np.issubdtype(domain.dtype, np.number)
        and not np.iscomplexobj(domain)
        and domain.dtype.itemsize <= 8
        and bool(np.isfinite(domain).all())
    )


def _is_matrix_free_interval_domain(domain: npt.NDArray) -> bool:
    """Return True if domain is eligible for matrix-free interval evaluation."""
    return _is_native_finite_numeric_domain(domain) and not (
        np.issubdtype(domain.dtype, np.integer) and int(np.max(domain)) - int(np.min(domain)) >= (1 << 53)
    )


def _try_alpha_matrix_free(
    obs_sparse: _SparseRatings,
    raw_vc: npt.NDArray[np.int_] | None,
    level_of_measurement: LevelOfMeasurement,
    dtype: np.dtype,
    all_rel_arr: npt.NDArray | None,
    all_value_counts: Any,
    random_coincidences: Any,
    zero_val: float | None = None,
) -> AlphaResult[Any] | None:
    """Compute alpha via exact O(N*M) matrix-free formulas when eligible, else return None."""
    if random_coincidences is not None:
        return None
    domain = obs_sparse.domain
    if len(domain) == 1:
        _distance_metric(level_of_measurement)
        _prepare_reference_sparse(domain, all_rel_arr, all_value_counts)
        return _zero_de_result(0.0, dtype, zero_val)
    metric_info = _matrix_free_metric_kind(level_of_measurement)
    if metric_info is None or np.empty((), dtype=dtype).real.dtype.itemsize > 8:
        return None

    kind, param = metric_info
    if kind == "nominal":
        if raw_vc is not None and _domain_has_duplicates(domain):
            return None
        ref_sparse = _prepare_reference_sparse(domain, all_rel_arr, all_value_counts)
        return _alpha_nominal_sparse(obs_sparse, ref_sparse, dtype, zero_val=zero_val)
    if kind == "ordinal":
        ref_sparse = _prepare_reference_sparse(domain, all_rel_arr, all_value_counts)
        return _alpha_ordinal_sparse(obs_sparse, ref_sparse, dtype, zero_val=zero_val)
    if kind == "interval":
        if not _is_matrix_free_interval_domain(domain):
            return None
        ref_sparse = _prepare_reference_sparse(domain, all_rel_arr, all_value_counts)
        return _alpha_interval_sparse(obs_sparse, ref_sparse, dtype, zero_val=zero_val)

    resolved_u = _resolve_circular_fast_u(domain, param)
    if resolved_u is None:
        return None
    u_f, u_int = resolved_u
    ref_sparse = _prepare_reference_sparse(domain, all_rel_arr, all_value_counts)
    return _alpha_circular_sparse(obs_sparse, ref_sparse, u_f, dtype, u_int=u_int, zero_val=zero_val)


@overload
def alpha(
    reliability_data: Any = ...,
    value_counts: Any = ...,
    value_domain: Any = ...,
    level_of_measurement: LevelOfMeasurement = ...,
    dtype: type[float] | np.dtype[np.floating] = ...,
    *,
    coders_axis: CodersAxis = ...,
    coder_col: Any = ...,
    unit_col: Any = ...,
    value_col: Any = ...,
    all_reliability_data: Any = ...,
    all_value_counts: Any = ...,
    random_coincidences: Any = ...,
    return_components: Literal[False] = ...,
    zero_division: ZeroDivision = ...,
) -> float: ...


@overload
def alpha(
    reliability_data: Any = ...,
    value_counts: Any = ...,
    value_domain: Any = ...,
    level_of_measurement: LevelOfMeasurement = ...,
    dtype: npt.DTypeLike = ...,
    *,
    coders_axis: CodersAxis = ...,
    coder_col: Any = ...,
    unit_col: Any = ...,
    value_col: Any = ...,
    all_reliability_data: Any = ...,
    all_value_counts: Any = ...,
    random_coincidences: Any = ...,
    return_components: Literal[False] = ...,
    zero_division: ZeroDivision = ...,
) -> float | complex | np.inexact: ...


@overload
def alpha(
    reliability_data: Any = ...,
    value_counts: Any = ...,
    value_domain: Any = ...,
    level_of_measurement: LevelOfMeasurement = ...,
    dtype: npt.DTypeLike = ...,
    *,
    coders_axis: CodersAxis = ...,
    coder_col: Any = ...,
    unit_col: Any = ...,
    value_col: Any = ...,
    all_reliability_data: Any = ...,
    all_value_counts: Any = ...,
    random_coincidences: Any = ...,
    return_components: Literal[True],
    zero_division: ZeroDivision = ...,
) -> AlphaResult[Any]: ...


@overload
def alpha(
    reliability_data: Any = ...,
    value_counts: Any = ...,
    value_domain: Any = ...,
    level_of_measurement: LevelOfMeasurement = ...,
    dtype: npt.DTypeLike = ...,
    *,
    coders_axis: CodersAxis = ...,
    coder_col: Any = ...,
    unit_col: Any = ...,
    value_col: Any = ...,
    all_reliability_data: Any = ...,
    all_value_counts: Any = ...,
    random_coincidences: Any = ...,
    return_components: bool,
    zero_division: ZeroDivision = ...,
) -> float | complex | np.inexact | AlphaResult[Any]: ...


def alpha(
    reliability_data: Any = None,
    value_counts: Any = None,
    value_domain: Any = None,
    level_of_measurement: LevelOfMeasurement = "interval",
    dtype: npt.DTypeLike = DEFAULT_DTYPE,
    *,
    coders_axis: CodersAxis = "rows",
    coder_col: Any = _DEFAULT_COL,
    unit_col: Any = _DEFAULT_COL,
    value_col: Any = _DEFAULT_COL,
    all_reliability_data: Any = None,
    all_value_counts: Any = None,
    random_coincidences: Any = None,
    return_components: bool = False,
    zero_division: ZeroDivision = "raise",
) -> Any:
    """Compute Krippendorff's alpha.

    See https://en.wikipedia.org/wiki/Krippendorff%27s_alpha for more information.

    Parameters
    ----------
    reliability_data : array_like, DataFrame, tensor, mapping, or tidy table, optional
        Reliability data containing the ratings assigned by coders to units.
        Can be:
        - A 2D array_like, DataFrame (Pandas/Polars), tensor (PyTorch/JAX/CuPy), or Array-API
          (`__dlpack__`) array of shape `(M, N)` (or `(N, M)` when `coders_axis="columns"`), where
          `M` is the number of coders and `N` is the unit count. Missing rates are represented with
          `np.nan`, `None`, or `pd.NA`.
        - A column-oriented mapping of equal-length sequences `{col: [v1, v2, ...]}`, treated
          like a DataFrame (keys are columns; pass `coders_axis="columns"` when keys are coders).
        - A sequence of dicts where each dict represents a coder mapping units to values:
          `[{unit1: val, unit2: val}, {unit1: val, ...}]`.
        - A dict of dicts where outer keys represent coders and inner dicts map units to values:
          `{coder1: {unit1: val, ...}, coder2: {unit1: val, ...}}`.
        - A long/tidy tabular dataset (DataFrame, mapping of columns, or sequence of records)
          when `coder_col`, `unit_col`, and `value_col` are all specified.
        If it's provided then `value_counts` must not be provided.

    value_counts : array_like, with shape (N, V)
        Number of coders that assigned a certain value to a determined unit, where N is the number of units
        and V is the value count. Must contain finite, non-negative integer counts.
        If it's provided then `reliability_data` must not be provided.

    value_domain : array_like, with shape (V,)
        Possible values the units can take.
        If the level of measurement is not nominal, it must be ordered.
        If `reliability_data` is provided, then the default value is the ordered list of unique rates that appear.
        Else, the default value is `list(range(V))`.

    level_of_measurement : string or callable
        Steven's level of measurement of the variable.
        It must be one of "nominal", "ordinal", "interval", "ratio", "circular", "bipolar", "polar",
        "jaccard", "masi", or a callable. Use "jaccard" or "masi" for multi-label / set-valued ratings.

    dtype : data-type
        Result and computation data-type.

    coders_axis : {0, 1, "rows", "columns", "row", "col", "cols"}, default="rows"
        Axis representing coders in 2D array/DataFrame inputs (`reliability_data` and
        `all_reliability_data`). Use `"columns"` or `1` for wide DataFrames where rows are units
        and columns are coders.

    coder_col : hashable, optional
        Column name or index identifying coders in a long/tidy tabular `reliability_data`.
        Must be specified together with `unit_col` and `value_col`.

    unit_col : hashable, optional
        Column name or index identifying units in a long/tidy tabular `reliability_data`.
        Must be specified together with `coder_col` and `value_col`.

    value_col : hashable, optional
        Column name or index identifying assigned ratings in a long/tidy tabular `reliability_data`.
        Must be specified together with `coder_col` and `unit_col`.
    clusters : array_like or Mapping, optional
        Cluster assignments for cluster-robust (block) bootstrapping. When provided, whole
        clusters of units are resampled with replacement (and BCa uses leave-one-cluster-out
        jackknife). Accepts a 1D sequence of length `N` (one cluster label per unit) for 2D
        arrays, DataFrames, tensors, or `value_counts`, or a `{unit_id: cluster_id}` mapping for
        dict-of-dicts / tidy tables (or integer-indexed units). Must contain at least 2 distinct
        non-missing clusters. Cannot be combined with `cluster_col`.
    cluster_col : hashable, optional
        Column name or index identifying each unit's cluster in a long/tidy tabular
        `reliability_data`. Must be specified together with `coder_col`, `unit_col`, and
        `value_col`. Every row for the same unit must share the same non-missing cluster label.
        Cannot be combined with `clusters`.

    all_reliability_data : array_like, with shape (M, N_all), optional
        Reference reliability data matrix representing the full population or reference dataset,
        used to compute expected random coincidences (and distances for ordinal measurement)
        when computing alpha for subsamples.
        At most one of `all_reliability_data`, `all_value_counts`, or `random_coincidences` can be provided.

    all_value_counts : array_like, with shape (N_all, V), optional
        Reference value counts representing the full population or reference dataset,
        used to compute expected random coincidences (and distances for ordinal measurement)
        when computing alpha for subsamples.
        At most one of `all_reliability_data`, `all_value_counts`, or `random_coincidences` can be provided.

    random_coincidences : array_like, with shape (V, V), optional
        Precomputed random coincidences matrix representing expected chance agreement.
        It must be symmetric, non-negative, finite, and have a positive sum.
        Note that if a custom distance metric callable depends on unnormalized pairable counts
        `n_v`, `random_coincidences` should provide unnormalized counts rather than proportions.
        At most one of `all_reliability_data`, `all_value_counts`, or `random_coincidences` can be provided.

    return_components : bool, default=False
        If True, return an `AlphaResult` named tuple containing `(alpha, d_o, d_e)`
        (which also provides `.do` and `.de` attributes), where `d_o` is observed disagreement
        and `d_e` is expected disagreement.

    zero_division : {"raise", "nan"} or float, default="raise"
        Behavior when expected disagreement `d_e` is zero (e.g., unanimous ratings where every
        pairable rating has the same value).
        - `"raise"`: raise `ZeroExpectedDisagreementError` (a `ValueError` subclass).
        - `"nan"` (or `np.nan`): return `NaN` cast to `dtype`.
        - A finite real number (e.g., `1.0`): return that fallback value cast to `dtype`.
        Insufficient pairable ratings still raise `InsufficientRatingsError`.

    Returns
    -------
    alpha : float, complex, np.inexact, or AlphaResult
        Scalar value of Krippendorff's alpha of type `dtype`, or an `AlphaResult` named tuple
        containing `(alpha, d_o, d_e)` if `return_components=True`.

    Examples
    --------
    >>> reliability_data = [[np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
    ...                     [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ...                     [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4]]
    >>> print(round(alpha(reliability_data=reliability_data, level_of_measurement="nominal"), 6))
    0.691358
    >>> print(round(alpha(reliability_data=reliability_data, level_of_measurement="interval"), 6))
    0.810845
    >>> value_counts = np.array([[1, 0, 0, 0],
    ...                          [0, 0, 0, 0],
    ...                          [0, 2, 0, 0],
    ...                          [2, 0, 0, 0],
    ...                          [0, 0, 2, 0],
    ...                          [0, 0, 2, 1],
    ...                          [0, 0, 0, 3],
    ...                          [1, 0, 1, 0],
    ...                          [0, 2, 0, 0],
    ...                          [2, 0, 0, 0],
    ...                          [2, 0, 0, 0],
    ...                          [0, 0, 2, 0],
    ...                          [0, 0, 2, 0],
    ...                          [0, 0, 0, 0],
    ...                          [0, 0, 1, 1]])
    >>> print(round(alpha(value_counts=value_counts, level_of_measurement="nominal"), 6))
    0.691358
    >>> # The following examples were extracted from
    >>> # https://www.statisticshowto.datasciencecentral.com/wp-content/uploads/2016/07/fulltext.pdf, page 8.
    >>> reliability_data = [[1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
    ...                     [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
    ...                     [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
    ...                     [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan]]
    >>> print(round(alpha(reliability_data, level_of_measurement="ordinal"), 3))
    0.815
    >>> print(round(alpha(reliability_data, value_domain=[1,2,3,4,5], level_of_measurement="ordinal"), 3))
    0.815
    >>> print(round(alpha(reliability_data, level_of_measurement="ratio"), 3))
    0.797
    >>> reliability_data = [["very low", "low", "mid", "mid", "low", "very low", "high", "very low", "low", np.nan,
    ...                      np.nan, np.nan],
    ...                     ["very low", "low", "mid", "mid", "low", "low", "high", "very low", "low", "very high",
    ...                      np.nan, "mid"],
    ...                     [np.nan, "mid", "mid", "mid", "low", "mid", "high", "low", "low", "very high", "very low",
    ...                      np.nan],
    ...                     ["very low", "low", "mid", "mid", "low", "high", "high", "very low", "low", "very high",
    ...                      "very low", np.nan]]
    >>> print(round(alpha(reliability_data, level_of_measurement="ordinal",
    ...                   value_domain=["very low", "low", "mid", "high", "very high"]), 3))
    0.815
    >>> # Note that without an ordered value_domain, we can only calculate nominal distances on strings.
    >>> print(round(alpha(reliability_data, level_of_measurement="nominal"), 3))
    0.743
    >>> # Sequence of dicts example:
    >>> data_dicts = [
    ...     {"u1": 1, "u2": 2, "u3": 3},
    ...     {"u1": 1, "u2": 2, "u3": 4},
    ...     {"u2": 2, "u3": 3},
    ... ]
    >>> print(round(alpha(reliability_data=data_dicts, level_of_measurement="interval"), 3))
    0.883
    >>> # Subsample alpha calculation using all_reliability_data:
    >>> subsample = [row[:6] for row in reliability_data]
    >>> print(round(alpha(subsample, level_of_measurement="ordinal",
    ...                   value_domain=["very low", "low", "mid", "high", "very high"],
    ...                   all_reliability_data=reliability_data), 3))
    0.72
    >>> # Circular metric example (e.g. cyclic scale 0..3):
    >>> circ_data = [[0, 1, 2, 3], [0, 2, 2, 0]]
    >>> print(round(alpha(circ_data, level_of_measurement="circular"), 4))
    0.5625
    >>> # Bipolar metric example (scale from -1 to 1):
    >>> bip_data = [[-1, 0, 1], [-1, 1, 1]]
    >>> print(round(alpha(bip_data, level_of_measurement="bipolar"), 4))
    0.7826
    """
    zero_val = _parse_zero_division(zero_division)
    obs_sparse, all_rel_arr, raw_vc = _prepare_sparse_data_and_domain(
        reliability_data=reliability_data,
        value_counts=value_counts,
        value_domain=value_domain,
        level_of_measurement=level_of_measurement,
        all_reliability_data=all_reliability_data,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
        coders_axis=coders_axis,
        coder_col=coder_col,
        unit_col=unit_col,
        value_col=value_col,
        allow_single_value_domain=zero_val is not None,
    )
    value_domain = obs_sparse.domain

    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.inexact):
        raise ValueError("`dtype` must be an inexact type.")

    _validate_metric_domain(value_domain, level_of_measurement)

    fast_res = _try_alpha_matrix_free(
        obs_sparse=obs_sparse,
        raw_vc=raw_vc,
        level_of_measurement=level_of_measurement,
        dtype=dtype,
        all_rel_arr=all_rel_arr,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
        zero_val=zero_val,
    )
    if fast_res is not None:
        return fast_res if return_components else fast_res.alpha

    value_counts = raw_vc if raw_vc is not None else _sparse_to_value_counts(obs_sparse)
    distance_metric = _distance_metric(level_of_measurement)

    o_scaled, scale_l = _scaled_coincidences(value_counts, dtype=dtype)
    pairable = value_counts.sum(axis=1)
    n_v = value_counts[pairable >= 2].sum(axis=0, dtype=np.result_type(dtype, np.float64)).astype(dtype, copy=False)

    e, dist_n_v, has_ref = _compute_expected_coincidences(
        value_domain=value_domain,
        n_v=n_v,
        dtype=dtype,
        all_rel_arr=all_rel_arr,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
    )

    d = _distances(value_domain, distance_metric, dist_n_v, dtype=dtype)

    o_num = (o_scaled * d).sum()
    n_o = n_v.sum()
    do = o_num / (n_o * dtype.type(scale_l))

    e_num: Any = None
    n_e = dist_n_v.sum()
    if e is not None:
        de = (e * d).sum() / e.sum()
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            e_unscaled = np.outer(dist_n_v, dist_n_v) - np.diagflat(dist_n_v)
            cand_e_num = (e_unscaled * d).sum()
            de_denom = n_e * (n_e - 1)
        if np.isfinite(cand_e_num) and np.isfinite(de_denom):
            e_num = cand_e_num
            de = e_num / de_denom
        else:
            e = _random_coincidences(dist_n_v, dtype=dtype)
            de = (e * d).sum() / e.sum()

    if de == 0:
        res_zero = _zero_de_result(do, dtype, zero_val)
        return res_zero if return_components else res_zero.alpha

    alpha_val: Any = None
    if not has_ref and e_num is not None:
        with np.errstate(over="ignore"):
            ratio_num = o_num * (n_e - 1)
            ratio_den = e_num * dtype.type(scale_l)
        if np.isfinite(ratio_num) and np.isfinite(ratio_den):
            alpha_val = dtype.type(1) - ratio_num / ratio_den
    if alpha_val is None:
        alpha_val = dtype.type(1) - do / de
    if return_components:
        return AlphaResult(alpha=alpha_val, d_o=do, d_e=de)
    return alpha_val


def _norm_cdf(x: float) -> float:
    """Cumulative distribution function of standard normal distribution."""
    if x < 0.0:
        return 0.5 * math.erfc(-x / math.sqrt(2.0))
    return 1.0 - 0.5 * math.erfc(x / math.sqrt(2.0))


def _norm_ppf(p: float, *, lower_tail: bool = True) -> float:
    """Quantile function (inverse CDF) of standard normal distribution.

    Uses Acklam's rational approximation refined with Halley's method via erfc,
    achieving full machine precision across extreme tails.
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0, 1).")

    if not lower_tail:
        return -_norm_ppf(p, lower_tail=True)
    if p > 0.5:
        return -_norm_ppf(1.0 - p, lower_tail=True)

    # Acklam's rational approximation coefficients for lower tail (p <= 0.5)
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )

    # Halley's method refinement steps using erfc for extreme tail numerical stability
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = 0.5 * math.erfc(-x / math.sqrt(2.0)) - p
        pdf = inv_sqrt2pi * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        delta = err / pdf
        x = x - delta / (1.0 + 0.5 * x * delta)

    return x


def _get_rng(random_state: int | np.random.Generator | np.random.RandomState | None) -> np.random.Generator:
    """Convert seed, Generator, or RandomState into a Generator."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, (int, np.integer)):
        return np.random.default_rng(int(random_state))
    if isinstance(random_state, np.random.RandomState):
        seed = int(random_state.randint(0, 2**31 - 1))
        return np.random.default_rng(seed)
    if random_state is None:
        return np.random.default_rng()
    raise ValueError(f"Invalid random_state: {random_state!r}. Expected int, Generator, RandomState, or None.")


def _is_metric_marginal_dependent(metric_spec: LevelOfMeasurement) -> bool:
    """Check whether the distance metric depends on marginal counts n_v."""
    if isinstance(metric_spec, str):
        return metric_spec == "ordinal"
    # If the callable explicitly declares independence, honor it
    if getattr(metric_spec, "marginal_dependent", None) is False:
        return False
    # Treat custom callables as marginal-dependent by default because n_v is in the metric protocol
    return True


def _extract_table_cluster_map(
    table: Any,
    coder_col: Any,
    unit_col: Any,
    value_col: Any,
    cluster_col: Any,
) -> tuple[dict[str, list[Any]], dict[Any, Any]]:
    """Extract (coder, unit, value, cluster) columns in a single pass and map each unit to its cluster."""
    is_column_accessible = (
        isinstance(table, Mapping)
        or hasattr(table, "columns")
        or (hasattr(table, "dtype") and getattr(table.dtype, "names", None) is not None)
    )
    if is_column_accessible:
        c_list = list(table[coder_col])
        u_list = list(table[unit_col])
        v_list = list(table[value_col])
        cl_list = list(table[cluster_col])
    else:
        c_list, u_list, v_list, cl_list = [], [], [], []
        for row in table:
            c_list.append(row[coder_col])
            u_list.append(row[unit_col])
            v_list.append(row[value_col])
            cl_list.append(row[cluster_col])

    if not (len(c_list) == len(u_list) == len(v_list) == len(cl_list)):
        raise ValueError("Columns coder_col, unit_col, value_col, and cluster_col must all have the same length.")

    unit_to_cluster: dict[Any, Any] = {}
    for u, cl in zip(u_list, cl_list, strict=True):
        if _is_missing(u):
            continue
        if _is_missing(cl):
            raise ValueError("clusters cannot contain missing values.")
        cl_norm = _normalize_scalar(cl)
        prev = unit_to_cluster.get(u, _DEFAULT_COL)
        if prev is _DEFAULT_COL:
            unit_to_cluster[u] = cl_norm
        elif prev != cl_norm:
            raise ValueError(f"Unit {u!r} is assigned to multiple clusters ({prev!r} and {cl_norm!r}).")

    return {"__coder": c_list, "__unit": u_list, "__value": v_list}, unit_to_cluster


def _resolve_cluster_ids(
    n_units: int,
    unit_keys: tuple[Any, ...] | None,
    clusters: Any,
) -> tuple[npt.NDArray[np.intp], int] | None:
    """Validate clusters and return (cluster_ids of shape (N,), n_clusters) or None."""
    if clusters is None:
        return None
    if isinstance(clusters, Mapping):
        keys = unit_keys if unit_keys is not None else tuple(range(n_units))
        raw_labels: list[Any] = []
        for key in keys:
            if key not in clusters:
                raise ValueError(f"Unit {key!r} is missing from clusters mapping.")
            raw_labels.append(clusters[key])
    else:
        arr = _to_numpy_array(clusters)
        if arr.ndim != 1 or len(arr) != n_units:
            raise ValueError(f"clusters must be a 1D sequence of length {n_units}, got shape {arr.shape}.")
        raw_labels = _to_scalar_list(arr)

    if any(_is_missing(lbl) for lbl in raw_labels):
        raise ValueError("clusters cannot contain missing values.")

    label_map: dict[Any, int] = {}
    ids = np.empty(n_units, dtype=np.intp)
    for i, lbl in enumerate(raw_labels):
        norm = _normalize_scalar(lbl)
        idx = label_map.get(norm)
        if idx is None:
            idx = len(label_map)
            label_map[norm] = idx
        ids[i] = idx
    if len(label_map) < 2:
        raise ValueError("clusters must contain at least 2 distinct clusters.")
    return ids, len(label_map)


def _aggregate_by_clusters(
    arr: npt.NDArray,
    cluster_ids: npt.NDArray[np.intp],
    n_clusters: int,
) -> npt.NDArray:
    """Sum rows of a 1D or 2D unit-level array into cluster rows."""
    out = np.zeros((n_clusters, *arr.shape[1:]), dtype=arr.dtype)
    np.add.at(out, cluster_ids, arr)
    return out


def _compute_dense_jackknife(
    num_u: npt.NDArray | None,
    den_u: npt.NDArray,
    nv_matrix: npt.NDArray | None,
    d: npt.NDArray | None,
    de_fixed: float | np.floating | None,
    domain: npt.NDArray | None,
    distance_metric: DistanceMetric | None,
    counts: npt.NDArray | None,
    weights: npt.NDArray | None,
    dtype: np.dtype,
    is_marginal_dependent: bool,
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray:
    """Compute leave-one-out jackknife alpha estimates for the dense bootstrap path."""
    n_groups = len(den_u)
    total_den = float(np.sum(den_u))
    n_j = total_den - den_u
    valid_j = n_j > 1
    safe_nj = np.maximum(n_j, 2)

    if is_marginal_dependent:
        assert (
            counts is not None
            and weights is not None
            and domain is not None
            and distance_metric is not None
            and nv_matrix is not None
        )
        v_len = counts.shape[1]
        diag_idx = np.arange(v_len)
        o_total = counts.T @ weights
        o_total[diag_idx, diag_idx] -= weights.sum(axis=0)
        total_nv = np.sum(nv_matrix, axis=0)
        alpha_jack = np.empty(n_groups, dtype=dtype)
        for g in range(n_groups):
            nu = n_j[g]
            if nu <= 1:
                alpha_jack[g] = np.nan
                continue
            nv_u = total_nv - nv_matrix[g]
            if cluster_ids is None:
                cu = counts[g]
                wu = weights[g]
                ou_drop = np.outer(cu, wu)
                ou_drop[diag_idx, diag_idx] -= wu
            else:
                mask_g = cluster_ids == g
                cg = counts[mask_g]
                wg = weights[mask_g]
                ou_drop = cg.T @ wg
                ou_drop[diag_idx, diag_idx] -= wg.sum(axis=0)
            ou = o_total - ou_drop
            eu = _random_coincidences(nv_u, dtype=dtype)
            du = _distances(domain, distance_metric, nv_u, dtype=dtype)
            deu = (eu * du).sum() / nu
            if deu == 0.0:
                alpha_jack[g] = np.nan
                continue
            dou = (ou * du).sum() / nu
            alpha_jack[g] = 1.0 - dou / deu
        return alpha_jack
    if de_fixed is not None:
        assert num_u is not None
        total_num = float(np.sum(num_u))
        num_j = total_num - num_u
        do_j = np.where(valid_j, num_j / safe_nj, np.nan)
        return np.where(valid_j, 1.0 - do_j / de_fixed, np.nan)

    assert num_u is not None and d is not None and nv_matrix is not None
    total_num = float(np.sum(num_u))
    num_j = total_num - num_u
    total_nv = np.sum(nv_matrix, axis=0)
    nv_j = total_nv - nv_matrix
    do_j = np.where(valid_j, num_j / safe_nj, np.nan)
    calc_dt = np.result_type(dtype, np.float64)
    nv_j_calc = nv_j.astype(calc_dt, copy=False)
    d_calc = d.astype(calc_dt, copy=False)
    safe_nj_calc = safe_nj.astype(calc_dt, copy=False)
    quad_j = np.sum((nv_j_calc @ d_calc) * nv_j_calc, axis=1)
    diag_j = nv_j_calc @ np.diag(d_calc)
    de_j = np.where(valid_j, (quad_j - diag_j) / (safe_nj_calc * (safe_nj_calc - 1)), 0.0)
    valid_mask_j = valid_j & (de_j > 0.0)
    safe_de_min = float(np.finfo(dtype).tiny)
    return np.where(valid_mask_j, 1.0 - do_j / np.maximum(de_j, safe_de_min), np.nan)


def _compute_bca_interval(
    valid_alphas: npt.NDArray[np.floating],
    n_below: int,
    confidence_level: float,
    num_u: npt.NDArray | None,
    den_u: npt.NDArray,
    nv_matrix: npt.NDArray | None,
    d: npt.NDArray | None,
    de_fixed: float | np.floating | None,
    fallback_pct: tuple[float, float],
    domain: npt.NDArray | None = None,
    distance_metric: DistanceMetric | None = None,
    counts: npt.NDArray | None = None,
    weights: npt.NDArray | None = None,
    dtype: np.dtype = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    is_marginal_dependent: bool = False,
    alpha_jack: npt.NDArray | None = None,
    warn_stacklevel: int = 3,
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> tuple[float, float]:
    """Compute Bias-Corrected and Accelerated (BCa) bootstrap confidence interval."""
    n_units = len(den_u)
    if n_units < 3 or len(valid_alphas) < 3:
        warnings.warn(
            "BCa bootstrap interval requires at least 3 units and 3 valid replicates; "
            "falling back to percentile interval.",
            UserWarning,
            stacklevel=warn_stacklevel,
        )
        return float(np.percentile(valid_alphas, fallback_pct[0])), float(np.percentile(valid_alphas, fallback_pct[1]))

    n_boot = len(valid_alphas)
    prop = n_below / n_boot
    prop = min(max(prop, 1.0 / (2.0 * n_boot)), 1.0 - 1.0 / (2.0 * n_boot))
    z0 = _norm_ppf(prop)

    if alpha_jack is None:
        alpha_jack = _compute_dense_jackknife(
            num_u=num_u,
            den_u=den_u,
            nv_matrix=nv_matrix,
            d=d,
            de_fixed=de_fixed,
            domain=domain,
            distance_metric=distance_metric,
            counts=counts,
            weights=weights,
            dtype=dtype,
            is_marginal_dependent=is_marginal_dependent,
            cluster_ids=cluster_ids,
        )

    if not np.all(np.isfinite(alpha_jack)):
        warnings.warn(
            "BCa jackknife acceleration could not be computed (one or more leave-one-out estimates were undefined); "
            "falling back to percentile interval.",
            UserWarning,
            stacklevel=warn_stacklevel,
        )
        return float(np.percentile(valid_alphas, fallback_pct[0])), float(np.percentile(valid_alphas, fallback_pct[1]))

    mean_j = float(np.mean(alpha_jack))
    diff_j = mean_j - alpha_jack
    denom_a = 6.0 * (float(np.sum(diff_j**2)) ** 1.5)
    a = float(np.sum(diff_j**3) / denom_a) if denom_a > 0.0 else 0.0

    alpha_tail = (1.0 - confidence_level) / 2.0
    z_low = _norm_ppf(alpha_tail)
    z_high = -z_low

    denom_low = 1.0 - a * (z0 + z_low)
    denom_high = 1.0 - a * (z0 + z_high)

    if denom_low == 0.0 or denom_high == 0.0:
        warnings.warn(
            "BCa acceleration denominator was zero; falling back to percentile interval.",
            UserWarning,
            stacklevel=warn_stacklevel,
        )
        return float(np.percentile(valid_alphas, fallback_pct[0])), float(np.percentile(valid_alphas, fallback_pct[1]))

    p_low = _norm_cdf(z0 + (z0 + z_low) / denom_low)
    p_high = _norm_cdf(z0 + (z0 + z_high) / denom_high)

    p_low = min(max(p_low, 0.0), 1.0)
    p_high = min(max(p_high, 0.0), 1.0)

    if p_low >= p_high:
        warnings.warn(
            "BCa adjusted quantiles were degenerate; falling back to percentile interval.",
            UserWarning,
            stacklevel=warn_stacklevel,
        )
        return float(np.percentile(valid_alphas, fallback_pct[0])), float(np.percentile(valid_alphas, fallback_pct[1]))

    return float(np.percentile(valid_alphas, 100.0 * p_low)), float(np.percentile(valid_alphas, 100.0 * p_high))


class _ExactBootstrapSpec(NamedTuple):
    """Precomputed exact integer-scaled terms for tie-safe bootstrap ratios."""

    dtype: np.dtype
    scale_l: int
    d_scale: int
    constant_n: bool
    num_u_scaled: npt.NDArray
    nv_matrix: npt.NDArray
    den_u: npt.NDArray
    d_int: npt.NDArray
    diag_d_int: npt.NDArray
    obs_numer_int: int
    obs_denom_int: int
    obs_ratio: Any
    exact_refine: bool
    alpha_exact: bool


def _prepare_exact_bootstrap_spec(  # noqa: C901
    counts: npt.NDArray[np.int_],
    pairable: npt.NDArray[np.int_],
    valid_units: npt.NDArray[np.bool_],
    d: npt.NDArray,
    has_ref: bool,
    dtype: np.dtype,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> _ExactBootstrapSpec | None:
    """Build exact integer-scaled bootstrap terms if worst-case resamples stay exact in dtype."""
    if not (np.all(np.isfinite(d)) and np.all(d >= 0)):
        return None
    max_exact = _max_exact_int(dtype)
    if np.max(d) > dtype.type(max_exact):
        return None
    if np.all(d == np.floor(d)):
        d_scale = 1
        d_int = d
    else:
        d_quad = d * dtype.type(4.0)
        if np.all(d_quad == np.floor(d_quad)):
            d_scale = 4
            d_int = d_quad
        else:
            return None

    max_d = int(np.max(d_int))
    if max_d > max_exact:
        return None
    scale_l = _bounded_lcm(pairable[valid_units] - 1, max_exact)
    if scale_l is None:
        return None

    n_units = counts.shape[0]
    n_groups = n_clusters if n_clusters is not None else n_units
    den_u_int = np.where(valid_units, pairable, 0).astype(np.int64, copy=False)
    den_g_int = _aggregate_by_clusters(den_u_int, cluster_ids, n_groups) if cluster_ids is not None else den_u_int
    max_m = int(np.max(pairable[valid_units]))
    max_n = n_groups * int(np.max(den_g_int))
    max_denom_e = max_n * max_n * max_d
    if max_n > max_exact or max_m * max_m * max_d > max_exact or (not has_ref and max_denom_e > max_exact):
        return None

    c_fl = counts.astype(dtype, copy=False)
    diag_d_int = np.diag(d_int)
    num_u_raw = np.sum(c_fl * (c_fl @ d_int.T), axis=1) - np.sum(c_fl * diag_d_int, axis=1)
    valid_idx = np.flatnonzero(valid_units)
    scale_arr_int = np.zeros(n_units, dtype=np.int64)
    scale_arr_int[valid_idx] = scale_l // (pairable[valid_idx] - 1)
    num_u_l_py = [int(num_u_raw[u]) * int(scale_arr_int[u]) if valid_units[u] else 0 for u in range(n_units)]
    if cluster_ids is not None:
        num_g_l_py = [0] * n_groups
        for u, g in enumerate(cluster_ids.tolist()):
            num_g_l_py[g] += num_u_l_py[u]
    else:
        num_g_l_py = num_u_l_py
    max_num_l = n_groups * max(num_g_l_py)

    constant_n = bool(np.all(den_g_int == den_g_int[0]))
    if has_ref:
        max_ratio_num = max_num_l
        max_ratio_den = max_n
    elif constant_n:
        max_ratio_num = max_num_l
        max_ratio_den = max_denom_e
    else:
        max_ratio_num = max_num_l * (max_n - 1)
        max_ratio_den = max_denom_e

    if max_ratio_num > max_exact or max_ratio_den > max_exact:
        return None

    num_u_scaled = np.array(num_g_l_py, dtype=dtype)
    den_u = den_g_int.astype(dtype, copy=False)
    nv_u = np.where(valid_units[:, np.newaxis], c_fl, dtype.type(0.0))
    nv_matrix = _aggregate_by_clusters(nv_u, cluster_ids, n_groups) if cluster_ids is not None else nv_u

    obs_num_l = int(num_u_scaled.sum())
    obs_n = int(den_u.sum())
    if has_ref:
        obs_numer_int = obs_num_l
        obs_denom_int = obs_n
    else:
        obs_nv = nv_matrix.sum(axis=0)
        obs_denom_int = int(np.sum((obs_nv @ d_int) * obs_nv)) - int(obs_nv @ diag_d_int)
        obs_numer_int = obs_num_l if constant_n else obs_num_l * (obs_n - 1)

    obs_ratio = dtype.type(obs_numer_int) / dtype.type(obs_denom_int)
    exact_refine = max_ratio_num * obs_denom_int >= max_exact // 2 or obs_numer_int * max_ratio_den >= max_exact // 2
    alpha_exact = (
        scale_l * d_scale * max_n <= max_exact
        if has_ref
        else (max_num_l * (max_n - 1) <= max_exact and scale_l * max_denom_e <= max_exact)
    )
    return _ExactBootstrapSpec(
        dtype=dtype,
        scale_l=scale_l,
        d_scale=d_scale,
        constant_n=constant_n,
        num_u_scaled=num_u_scaled,
        nv_matrix=nv_matrix,
        den_u=den_u,
        d_int=d_int,
        diag_d_int=diag_d_int,
        obs_numer_int=obs_numer_int,
        obs_denom_int=obs_denom_int,
        obs_ratio=obs_ratio,
        exact_refine=exact_refine,
        alpha_exact=alpha_exact,
    )


def _eval_non_marginal_batch(
    w_batch_fl: npt.NDArray,
    num_u: npt.NDArray,
    den_u: npt.NDArray,
    nv_matrix: npt.NDArray,
    d: npt.NDArray,
    diag_d: npt.NDArray,
    de_fixed: float | np.floating | None,
    alpha_spec: _ExactBootstrapSpec | None,
    dtype_dt: np.dtype,
    safe_de_min: Any,
) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray, npt.NDArray | None]:
    """Evaluate a batch of non-marginal-dependent bootstrap resamples."""
    n_star = w_batch_fl @ den_u
    valid_n = n_star > 1
    safe_n = np.maximum(n_star, 2)
    use_exact = alpha_spec is not None and alpha_spec.alpha_exact

    if use_exact:
        assert alpha_spec is not None
        num_star_l: npt.NDArray | None = w_batch_fl @ alpha_spec.num_u_scaled
        assert num_star_l is not None
        if de_fixed is not None:
            denom_scale = dtype_dt.type(alpha_spec.scale_l * alpha_spec.d_scale)
            do_star = np.where(valid_n, num_star_l / (safe_n * denom_scale), np.nan)
            alpha_batch = np.where(valid_n, dtype_dt.type(1.0) - do_star / de_fixed, np.nan)
            return alpha_batch, num_star_l, n_star, None
        nv_star = w_batch_fl @ alpha_spec.nv_matrix
        e_denom: npt.NDArray | None = (
            np.sum((nv_star @ alpha_spec.d_int) * nv_star, axis=1) - nv_star @ alpha_spec.diag_d_int
        )
        assert e_denom is not None
        ratio_num = num_star_l * (safe_n - 1)
        ratio_den = e_denom * dtype_dt.type(alpha_spec.scale_l)
        valid_mask = valid_n & (ratio_den > 0.0)
        alpha_batch = np.where(valid_mask, dtype_dt.type(1.0) - ratio_num / np.maximum(ratio_den, safe_de_min), np.nan)
        return alpha_batch, num_star_l, n_star, e_denom

    num_star = w_batch_fl @ num_u
    do_star = np.where(valid_n, num_star / safe_n, np.nan)
    if de_fixed is not None:
        alpha_batch = np.where(valid_n, dtype_dt.type(1.0) - do_star / de_fixed, np.nan)
        return alpha_batch, None, n_star, None

    calc_dt = np.result_type(dtype_dt, np.float64)
    nv_star = w_batch_fl @ nv_matrix
    nv_calc = nv_star.astype(calc_dt, copy=False)
    d_calc = d.astype(calc_dt, copy=False)
    diag_d_calc = diag_d.astype(calc_dt, copy=False)
    safe_n_calc = safe_n.astype(calc_dt, copy=False)
    e_denom_std = np.sum((nv_calc @ d_calc) * nv_calc, axis=1) - nv_calc @ diag_d_calc
    de_star = np.where(valid_n, e_denom_std / (safe_n_calc * (safe_n_calc - 1)), 0.0).astype(dtype_dt, copy=False)
    valid_mask = valid_n & (de_star > 0.0)
    alpha_batch = np.where(valid_mask, dtype_dt.type(1.0) - do_star / np.maximum(de_star, safe_de_min), np.nan)
    return alpha_batch, None, n_star, e_denom_std


def _count_exact_below(
    w_batch: npt.NDArray,
    w_batch_fl: npt.NDArray,
    valid_batch: npt.NDArray[np.bool_],
    num_star_l: npt.NDArray | None,
    n_star: npt.NDArray,
    e_denom: npt.NDArray | None,
    has_ref: bool,
    rank_spec: _ExactBootstrapSpec,
    dtype_dt: np.dtype,
) -> int:
    """Count valid resamples in a batch whose exact rational alpha is strictly below observed alpha."""
    if rank_spec.dtype == dtype_dt:
        r_num_l = num_star_l if num_star_l is not None else w_batch_fl @ rank_spec.num_u_scaled
        r_n = n_star
        if has_ref:
            r_e_denom = None
        else:
            assert e_denom is not None
            r_e_denom = e_denom if num_star_l is not None else e_denom * rank_spec.dtype.type(rank_spec.d_scale)
    else:
        w_rank = w_batch.astype(rank_spec.dtype, copy=False)
        r_num_l = w_rank @ rank_spec.num_u_scaled
        r_n = w_rank @ rank_spec.den_u
        if has_ref:
            r_e_denom = None
        else:
            nv_rank = w_rank @ rank_spec.nv_matrix
            r_e_denom = np.sum((nv_rank @ rank_spec.d_int) * nv_rank, axis=1) - nv_rank @ rank_spec.diag_d_int

    if has_ref:
        numer = r_num_l
        denom = r_n
    else:
        assert r_e_denom is not None
        numer = r_num_l if rank_spec.constant_n else r_num_l * (r_n - 1)
        denom = r_e_denom

    ratios = np.divide(numer, denom, out=np.zeros_like(denom), where=denom > 0)
    count = int(np.count_nonzero(valid_batch & (ratios > rank_spec.obs_ratio)))
    if rank_spec.exact_refine:
        for idx in np.flatnonzero(valid_batch & (denom > 0) & (ratios == rank_spec.obs_ratio)):
            if int(numer[idx]) * rank_spec.obs_denom_int > rank_spec.obs_numer_int * int(denom[idx]):
                count += 1
    return count


def _eval_marginal_dep_resample(
    w_i: npt.NDArray,
    counts_float: npt.NDArray,
    weights_md: npt.NDArray,
    nv_matrix: npt.NDArray,
    den_u: npt.NDArray,
    domain: npt.NDArray,
    distance_metric: DistanceMetric,
    diag_idx: npt.NDArray[np.int_],
    unit_chunk_size: int,
    scale_l: int,
    dtype_dt: np.dtype,
) -> tuple[Any, Any]:
    """Evaluate (alpha_val, disagreement_ratio) for a single marginal-dependent resample."""
    nb = w_i @ den_u
    if nb <= 1.0:
        return np.nan, np.nan

    v_domain_len = counts_float.shape[1]
    nz = np.flatnonzero(w_i)
    o_b = np.zeros((v_domain_len, v_domain_len), dtype=dtype_dt)
    diag_sub = np.zeros(v_domain_len, dtype=dtype_dt)
    for chunk_start in range(0, len(nz), unit_chunk_size):
        chunk_nz = nz[chunk_start : chunk_start + unit_chunk_size]
        w_chunk = w_i[chunk_nz]
        c_chunk = counts_float[chunk_nz]
        wgt_chunk = weights_md[chunk_nz]
        c_w_chunk = w_chunk[:, np.newaxis] * c_chunk
        o_b += c_w_chunk.T @ wgt_chunk
        diag_sub += w_chunk @ wgt_chunk

    o_b[diag_idx, diag_idx] -= diag_sub

    nv_b = w_i @ nv_matrix
    d_b = _distances(domain, distance_metric, nv_b, dtype=dtype_dt)
    with np.errstate(over="ignore", invalid="ignore"):
        e_unscaled = np.outer(nv_b, nv_b) - np.diagflat(nv_b)
        e_num = (e_unscaled * d_b).sum()
        if e_num == 0.0:
            return np.nan, np.nan
        o_num = (o_b * d_b).sum()
        ratio_num = o_num * (nb - dtype_dt.type(1.0))
        ratio_den = e_num * dtype_dt.type(scale_l)
    if np.isfinite(ratio_num) and np.isfinite(ratio_den):
        ratio = ratio_num / ratio_den
        return dtype_dt.type(1.0) - ratio, ratio

    e_b = _random_coincidences(nv_b, dtype=dtype_dt)
    deb = (e_b * d_b).sum() / nb
    dob = (o_num / nb) / dtype_dt.type(scale_l)
    ratio = dob / deb
    return dtype_dt.type(1.0) - ratio, ratio


def _finalize_bootstrap_result(
    observed_alpha: float | np.floating,
    alpha_star: npt.NDArray,
    n_below: int,
    confidence_level: float,
    method: Literal["percentile", "bca", "basic", "normal"],
    alternative_threshold: float | np.floating | np.integer | None,
    return_distribution: bool,
    den_u: npt.NDArray,
    *,
    alpha_jack: npt.NDArray | None = None,
    num_u: npt.NDArray | None = None,
    nv_matrix: npt.NDArray | None = None,
    d: npt.NDArray | None = None,
    de_fixed: float | np.floating | None = None,
    domain: npt.NDArray | None = None,
    distance_metric: DistanceMetric | None = None,
    counts: npt.NDArray | None = None,
    weights: npt.NDArray | None = None,
    dtype_dt: np.dtype = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    is_marginal_dep: bool = False,
    warn_stacklevel: int = 3,
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> BootstrapResult:
    """Validate bootstrap replicates and assemble the final BootstrapResult."""
    n_resamples = len(alpha_star)
    valid_alphas = alpha_star[np.isfinite(alpha_star)]
    n_invalid = n_resamples - len(valid_alphas)
    if len(valid_alphas) < 2:
        raise InsufficientRatingsError(
            "Fewer than 2 valid bootstrap resamples could be estimated "
            "(resamples had zero expected disagreement or fewer than 2 pairable ratings)."
        )
    if n_invalid > 0:
        warnings.warn(
            f"{n_invalid} of {n_resamples} bootstrap resamples had zero expected disagreement "
            "or fewer than 2 pairable ratings, and were omitted from confidence interval estimation.",
            UserWarning,
            stacklevel=warn_stacklevel,
        )

    se = float(np.std(valid_alphas, ddof=1))
    alpha_low_pct = 100.0 * (1.0 - confidence_level) / 2.0
    alpha_high_pct = 100.0 - alpha_low_pct

    if method == "percentile":
        ci_low = float(np.percentile(valid_alphas, alpha_low_pct))
        ci_high = float(np.percentile(valid_alphas, alpha_high_pct))
    elif method == "basic":
        ci_low = float(2.0 * observed_alpha - np.percentile(valid_alphas, alpha_high_pct))
        ci_high = float(2.0 * observed_alpha - np.percentile(valid_alphas, alpha_low_pct))
    elif method == "normal":
        z = -_norm_ppf((1.0 - confidence_level) / 2.0)
        ci_low = float(observed_alpha - z * se)
        ci_high = float(observed_alpha + z * se)
    else:
        ci_low, ci_high = _compute_bca_interval(
            valid_alphas=valid_alphas,
            n_below=n_below,
            confidence_level=confidence_level,
            num_u=num_u,
            den_u=den_u,
            nv_matrix=nv_matrix,
            d=d,
            de_fixed=de_fixed,
            fallback_pct=(alpha_low_pct, alpha_high_pct),
            domain=domain,
            distance_metric=distance_metric,
            counts=counts,
            weights=weights,
            dtype=dtype_dt,
            is_marginal_dependent=is_marginal_dep,
            alpha_jack=alpha_jack,
            warn_stacklevel=warn_stacklevel + 1,
            cluster_ids=cluster_ids,
        )

    q_val = float(np.mean(valid_alphas < alternative_threshold)) if alternative_threshold is not None else None
    return BootstrapResult(
        alpha=float(observed_alpha),
        confidence_interval=(ci_low, ci_high),
        standard_error=se,
        q_value=q_val,
        resamples=alpha_star if return_distribution else None,
    )


def _sparse_unit_entries(
    obs: _SparseRatings,
) -> tuple[
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    npt.NDArray[np.int_] | None,
    npt.NDArray[np.int_],
    npt.NDArray[np.bool_],
]:
    """Return pairable sparse entries indexed by original unit IDs 0..N-1 alongside per-unit totals."""
    if obs.counts is None:
        m_u = np.bincount(obs.unit_ids, minlength=obs.n_units).astype(np.int_, copy=False)
    else:
        m_u = np.zeros(obs.n_units, dtype=np.int_)
        np.add.at(m_u, obs.unit_ids, obs.counts)
    valid_u = m_u >= 2
    mask = valid_u[obs.unit_ids]
    u_p = obs.unit_ids[mask]
    v_p = obs.val_codes[mask]
    c_p = obs.counts[mask] if obs.counts is not None else None
    return u_p, v_p, c_p, m_u, valid_u


def _sparse_unit_minmax(
    u_p: npt.NDArray[np.intp],
    v_p: npt.NDArray[np.intp],
    val_dom: npt.NDArray[np.float64],
    n_units: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute per-unit (min, max) of val_dom[v_p] in O(nnz) time and O(N) memory."""
    vals = val_dom[v_p]
    u_min = np.full(n_units, np.inf, dtype=np.float64)
    u_max = np.full(n_units, -np.inf, dtype=np.float64)
    np.minimum.at(u_min, u_p, vals)
    np.maximum.at(u_max, u_p, vals)
    return u_min, u_max


class _Exact1DBootstrapSpec(NamedTuple):
    """Precomputed exact integer-scaled rank-2 unit statistics for matrix-free 1D bootstrap."""

    dtype: np.dtype
    scale_l: int
    d_scale: int
    constant_n: bool
    unit_mat: npt.NDArray
    obs_numer_int: int
    obs_denom_int: int
    obs_ratio: Any
    exact_refine: bool
    alpha_exact: bool


def _prepare_exact_1d_bootstrap_spec(  # noqa: C901
    u_p: npt.NDArray[np.intp],
    v_p: npt.NDArray[np.intp],
    c_p: npt.NDArray[np.int_] | None,
    m_u: npt.NDArray[np.int_],
    valid_u: npt.NDArray[np.bool_],
    exact_int_z: npt.NDArray[np.int64],
    d_mult: int,
    has_ref: bool,
    spec_dt: np.dtype,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> _Exact1DBootstrapSpec | None:
    """Build exact integer-scaled rank-2 bootstrap terms if worst-case resamples stay exact in spec_dt."""
    n_units = len(m_u)
    n_groups = n_clusters if n_clusters is not None else n_units
    z = exact_int_z - np.min(exact_int_z)
    z_max = int(np.max(z))
    valid_idx = np.flatnonzero(valid_u)
    den_u_int = np.where(valid_u, m_u, 0).astype(np.int64, copy=False)
    den_g_int = _aggregate_by_clusters(den_u_int, cluster_ids, n_groups) if cluster_ids is not None else den_u_int
    max_m = int(np.max(m_u[valid_idx]))
    max_n = n_groups * int(np.max(den_g_int))
    max_exact = _max_exact_int(spec_dt)
    d_scale = d_mult * d_mult

    if (
        max_n > max_exact
        or max_m * z_max * z_max > (1 << 60)
        or 2 * max_m * max_m * z_max * z_max > (1 << 62)
        or max_n * z_max * z_max > max_exact
    ):
        return None
    max_denom_e = 2 * max_n * max_n * z_max * z_max
    if not has_ref and max_denom_e > max_exact:
        return None
    scale_l = _bounded_lcm(m_u[valid_idx] - 1, max_exact)
    if scale_l is None:
        return None

    z_obs = z[v_p]
    s1_u_int = np.zeros(n_units, dtype=np.int64)
    s2_u_int = np.zeros(n_units, dtype=np.int64)
    if c_p is None:
        np.add.at(s1_u_int, u_p, z_obs)
        np.add.at(s2_u_int, u_p, z_obs * z_obs)
    else:
        np.add.at(s1_u_int, u_p, c_p * z_obs)
        np.add.at(s2_u_int, u_p, c_p * z_obs * z_obs)

    num_u_raw_int = 2 * (den_u_int * s2_u_int - s1_u_int * s1_u_int)
    scale_arr_int = np.zeros(n_units, dtype=np.int64)
    scale_arr_int[valid_idx] = scale_l // (m_u[valid_idx] - 1)
    num_u_l_py = [int(num_u_raw_int[u]) * int(scale_arr_int[u]) if valid_u[u] else 0 for u in range(n_units)]
    if cluster_ids is not None:
        num_g_l_py = [0] * n_groups
        for u, g in enumerate(cluster_ids.tolist()):
            num_g_l_py[g] += num_u_l_py[u]
        s1_g_int = _aggregate_by_clusters(s1_u_int, cluster_ids, n_groups)
        s2_g_int = _aggregate_by_clusters(s2_u_int, cluster_ids, n_groups)
    else:
        num_g_l_py = num_u_l_py
        s1_g_int = s1_u_int
        s2_g_int = s2_u_int
    max_num_l = n_groups * max(num_g_l_py)

    constant_n = bool(np.all(den_g_int == den_g_int[0]))
    if has_ref:
        max_ratio_num = max_num_l
        max_ratio_den = max_n
    elif constant_n:
        max_ratio_num = max_num_l
        max_ratio_den = max_denom_e
    else:
        max_ratio_num = max_num_l * (max_n - 1)
        max_ratio_den = max_denom_e

    if max_ratio_num > max_exact or max_ratio_den > max_exact:
        return None

    num_g_scaled = np.array(num_g_l_py, dtype=spec_dt)
    unit_mat = np.column_stack(
        [den_g_int.astype(spec_dt), num_g_scaled, s1_g_int.astype(spec_dt), s2_g_int.astype(spec_dt)]
    )

    obs_num_l = sum(num_g_l_py)
    obs_n = int(np.sum(den_g_int))
    if has_ref:
        obs_numer_int = obs_num_l
        obs_denom_int = obs_n
    else:
        obs_s1 = int(np.sum(s1_g_int))
        obs_s2 = int(np.sum(s2_g_int))
        obs_denom_int = 2 * (obs_n * obs_s2 - obs_s1 * obs_s1)
        obs_numer_int = obs_num_l if constant_n else obs_num_l * (obs_n - 1)

    obs_ratio = spec_dt.type(obs_numer_int) / spec_dt.type(obs_denom_int)
    exact_refine = max_ratio_num * obs_denom_int >= max_exact // 2 or obs_numer_int * max_ratio_den >= max_exact // 2
    alpha_exact = (
        scale_l * d_scale * max_n <= max_exact
        if has_ref
        else (max_num_l * (max_n - 1) <= max_exact and scale_l * max_denom_e <= max_exact)
    )
    return _Exact1DBootstrapSpec(
        dtype=spec_dt,
        scale_l=scale_l,
        d_scale=d_scale,
        constant_n=constant_n,
        unit_mat=unit_mat,
        obs_numer_int=obs_numer_int,
        obs_denom_int=obs_denom_int,
        obs_ratio=obs_ratio,
        exact_refine=exact_refine,
        alpha_exact=alpha_exact,
    )


def _eval_exact_1d_stats(
    stats: npt.NDArray,
    spec: _Exact1DBootstrapSpec,
    de_fixed: float | np.floating | None,
    safe_de_min: Any,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray | None]:
    """Evaluate exact integer 1D bootstrap alphas from stats = W @ spec.unit_mat."""
    dt = spec.dtype
    n_star = stats[:, 0]
    num_star_l = stats[:, 1]
    valid_n = n_star > 1
    safe_n = np.maximum(n_star, 2)
    if de_fixed is not None:
        denom_scale = dt.type(spec.scale_l * spec.d_scale)
        do_star = np.where(valid_n, num_star_l / (safe_n * denom_scale), np.nan)
        alpha_batch = np.where(valid_n, dt.type(1.0) - do_star / de_fixed, np.nan)
        return alpha_batch, num_star_l, n_star, None
    s1_star = stats[:, 2]
    s2_star = stats[:, 3]
    e_denom = dt.type(2.0) * (n_star * s2_star - s1_star * s1_star)
    ratio_num = num_star_l * (safe_n - 1)
    ratio_den = e_denom * dt.type(spec.scale_l)
    valid_mask = valid_n & (ratio_den > 0.0)
    alpha_batch = np.where(valid_mask, dt.type(1.0) - ratio_num / np.maximum(ratio_den, safe_de_min), np.nan)
    return alpha_batch, num_star_l, n_star, e_denom


def _count_exact_1d_below(
    w_batch: npt.NDArray,
    valid_batch: npt.NDArray[np.bool_],
    num_star_l: npt.NDArray | None,
    n_star: npt.NDArray | None,
    e_denom: npt.NDArray | None,
    has_ref: bool,
    rank_spec: _Exact1DBootstrapSpec,
) -> int:
    """Count valid resamples whose exact rational 1D alpha is strictly below observed alpha."""
    if num_star_l is None or n_star is None:
        stats = w_batch.astype(rank_spec.dtype, copy=False) @ rank_spec.unit_mat
        r_n = stats[:, 0]
        r_num_l = stats[:, 1]
        r_e_denom = None if has_ref else rank_spec.dtype.type(2.0) * (r_n * stats[:, 3] - stats[:, 2] * stats[:, 2])
    else:
        r_n = n_star
        r_num_l = num_star_l
        r_e_denom = e_denom

    if has_ref:
        numer = r_num_l
        denom = r_n
    else:
        assert r_e_denom is not None
        numer = r_num_l if rank_spec.constant_n else r_num_l * (r_n - 1)
        denom = r_e_denom

    ratios = np.divide(numer, denom, out=np.zeros_like(denom), where=denom > 0)
    count = int(np.count_nonzero(valid_batch & (ratios > rank_spec.obs_ratio)))
    if rank_spec.exact_refine:
        for idx in np.flatnonzero(valid_batch & (denom > 0) & (ratios == rank_spec.obs_ratio)):
            if int(numer[idx]) * rank_spec.obs_denom_int > rank_spec.obs_numer_int * int(denom[idx]):
                count += 1
    return count


def _active_units_and_weights(
    idx: int,
    w_batch: npt.NDArray | None,
    valid_u: npt.NDArray[np.bool_],
    cluster_ids: npt.NDArray[np.intp] | None,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Return active pairable unit mask and float64 weights for resample/jackknife entry idx."""
    if w_batch is None:
        if cluster_ids is not None:
            active = valid_u & (cluster_ids != idx)
        else:
            active = valid_u.copy()
            active[idx] = False
        return active, np.ones(int(np.count_nonzero(active)), dtype=np.float64)
    w_row = w_batch[idx] if cluster_ids is None else w_batch[idx][cluster_ids]
    active = (w_row > 0) & valid_u
    return active, w_row[active].astype(np.float64, copy=False)


def _refine_1d_ss_e(
    ss_e: npt.NDArray[np.float64],
    s2_star: npt.NDArray[np.float64],
    num_star: npt.NDArray[np.float64],
    valid_n: npt.NDArray[np.bool_],
    w_batch: npt.NDArray | None,
    valid_u: npt.NDArray[np.bool_],
    m_u_f: npt.NDArray[np.float64],
    mean_u: npt.NDArray[np.float64],
    ss_u: npt.NDArray[np.float64],
    u_min: npt.NDArray[np.float64],
    u_max: npt.NDArray[np.float64],
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> None:
    """Resolve constant resamples and cancellation in 1D ss_e via parallel-axis decomposition."""
    suspect = np.flatnonzero(valid_n & ((num_star == 0.0) | (ss_e <= 1e-12 * s2_star)))
    for idx in suspect:
        active, w_act = _active_units_and_weights(int(idx), w_batch, valid_u, cluster_ids)
        if float(np.min(u_min[active])) == float(np.max(u_max[active])):
            ss_e[idx] = 0.0
        else:
            w_m = w_act * m_u_f[active]
            d_u = mean_u[active] - mean_u[active][0]
            d_bar = float(np.sum(w_m * d_u)) / float(np.sum(w_m))
            ss_e[idx] = float(np.sum(w_act * ss_u[active]) + np.sum(w_m * (d_u - d_bar) ** 2))


def _refine_2d_ss_e(
    ss_e: npt.NDArray[np.float64],
    r2_star: npt.NDArray[np.float64],
    num_star: npt.NDArray[np.float64],
    valid_n: npt.NDArray[np.bool_],
    w_batch: npt.NDArray | None,
    valid_u: npt.NDArray[np.bool_],
    m_u_f: npt.NDArray[np.float64],
    mean_p_u: npt.NDArray[np.float64],
    mean_q_u: npt.NDArray[np.float64],
    ss_pq_u: npt.NDArray[np.float64],
    u_rem_min: npt.NDArray[np.float64],
    u_rem_max: npt.NDArray[np.float64],
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> None:
    """Resolve constant-mod-U resamples and cancellation in 2D circular ss_e via parallel-axis decomposition."""
    suspect = np.flatnonzero(valid_n & ((num_star == 0.0) | (ss_e <= 1e-12 * r2_star)))
    for idx in suspect:
        active, w_act = _active_units_and_weights(int(idx), w_batch, valid_u, cluster_ids)
        if float(np.min(u_rem_min[active])) == float(np.max(u_rem_max[active])):
            ss_e[idx] = 0.0
        else:
            w_m = w_act * m_u_f[active]
            n_act = float(np.sum(w_m))
            dp = mean_p_u[active] - mean_p_u[active][0]
            dq = mean_q_u[active] - mean_q_u[active][0]
            dp_bar = float(np.sum(w_m * dp)) / n_act
            dq_bar = float(np.sum(w_m * dq)) / n_act
            ss_e[idx] = float(np.sum(w_act * ss_pq_u[active]) + np.sum(w_m * ((dp - dp_bar) ** 2 + (dq - dq_bar) ** 2)))


def _eval_float_1d_stats(
    stats: npt.NDArray[np.float64],
    w_batch: npt.NDArray | None,
    de_fixed_scaled: float | None,
    valid_u: npt.NDArray[np.bool_],
    m_u_f: npt.NDArray[np.float64],
    mean_u: npt.NDArray[np.float64],
    ss_u: npt.NDArray[np.float64],
    u_min: npt.NDArray[np.float64],
    u_max: npt.NDArray[np.float64],
    out_dtype: np.dtype,
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray:
    """Evaluate float64 1D squared bootstrap/jackknife alphas from stats = W @ U."""
    n_star = stats[:, 0]
    num_star = stats[:, 1]
    valid_n = n_star > 1.0
    safe_n = np.maximum(n_star, 2.0)
    do_star = np.where(valid_n, num_star / safe_n, np.nan)
    if de_fixed_scaled is not None:
        return np.where(valid_n, out_dtype.type(1.0) - (do_star / de_fixed_scaled).astype(out_dtype), np.nan)
    s1_star = stats[:, 2]
    s2_star = stats[:, 3]
    ss_e = np.where(valid_n, s2_star - (s1_star * s1_star) / safe_n, 0.0)
    _refine_1d_ss_e(ss_e, s2_star, num_star, valid_n, w_batch, valid_u, m_u_f, mean_u, ss_u, u_min, u_max, cluster_ids)
    de_star = np.where(valid_n, (2.0 * ss_e) / (safe_n - 1.0), 0.0)
    valid_mask = valid_n & (de_star > 0.0)
    tiny = float(np.finfo(np.float64).tiny)
    ratios = np.where(valid_mask, do_star / np.maximum(de_star, tiny), np.nan)
    return np.where(valid_mask, out_dtype.type(1.0) - ratios.astype(out_dtype), np.nan)


def _run_exact_1d_bootstrap(
    alpha_spec: _Exact1DBootstrapSpec,
    rank_spec: _Exact1DBootstrapSpec | None,
    de_fixed: float | np.floating | None,
    dtype_dt: np.dtype,
    n_units: int,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
) -> tuple[npt.NDArray, int, npt.NDArray | None, npt.NDArray]:
    """Run exact integer-scaled rank-2 1D bootstrap resamples and optional BCa jackknife."""
    has_ref = de_fixed is not None
    safe_de_min = dtype_dt.type(np.finfo(dtype_dt).tiny)
    p_units = [1.0 / n_units] * n_units
    batch_size = min(n_resamples, max(1, 1_000_000 // max(n_units, 1)))
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    n_below = 0

    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch = rng.multinomial(n_units, p_units, size=end - start)
        stats = w_batch.astype(dtype_dt, copy=False) @ alpha_spec.unit_mat
        alpha_batch, num_l, n_s, e_d = _eval_exact_1d_stats(stats, alpha_spec, de_fixed, safe_de_min)
        alpha_star[start:end] = alpha_batch
        if rank_spec is not None:
            same_dt = rank_spec.dtype == dtype_dt
            n_below += _count_exact_1d_below(
                w_batch,
                np.isfinite(alpha_batch),
                num_l if same_dt else None,
                n_s if same_dt else None,
                e_d if same_dt else None,
                has_ref,
                rank_spec,
            )
    alpha_jack: npt.NDArray | None = None
    if method == "bca":
        j_stats = np.sum(alpha_spec.unit_mat, axis=0) - alpha_spec.unit_mat
        alpha_jack, _, _, _ = _eval_exact_1d_stats(j_stats, alpha_spec, de_fixed, safe_de_min)
    return alpha_star, n_below, alpha_jack, alpha_spec.unit_mat[:, 0]


def _bootstrap_1d_squared_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    y_domain: npt.NDArray[np.float64],
    d_mult: int,
    exact_int_z: npt.NDArray[np.int64] | None,
    obs_res: AlphaResult[Any],
    dtype_dt: np.dtype,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> tuple[npt.NDArray, int, npt.NDArray | None, npt.NDArray]:
    """Matrix-free O(B*N) bootstrap engine for 1D squared metrics (interval & fixed-ref ordinal)."""
    n_units = obs.n_units
    n_groups = n_clusters if n_clusters is not None else n_units
    n_values = len(obs.domain)
    u_p, v_p, c_p, m_u, valid_u = _sparse_unit_entries(obs)
    has_ref = ref is not None
    de_fixed = obs_res.d_e if has_ref else None

    alpha_spec: _Exact1DBootstrapSpec | None = None
    rank_spec: _Exact1DBootstrapSpec | None = None
    if exact_int_z is not None:
        alpha_spec = _prepare_exact_1d_bootstrap_spec(
            u_p, v_p, c_p, m_u, valid_u, exact_int_z, d_mult, has_ref, dtype_dt, cluster_ids, n_clusters
        )
        if method == "bca":
            rank_dt = np.result_type(dtype_dt, np.float64)
            rank_spec = (
                alpha_spec
                if rank_dt == dtype_dt
                else _prepare_exact_1d_bootstrap_spec(
                    u_p, v_p, c_p, m_u, valid_u, exact_int_z, d_mult, has_ref, rank_dt, cluster_ids, n_clusters
                )
            )

    if alpha_spec is not None and alpha_spec.alpha_exact:
        return _run_exact_1d_bootstrap(alpha_spec, rank_spec, de_fixed, dtype_dt, n_groups, n_resamples, method, rng)

    p_groups = [1.0 / n_groups] * n_groups
    batch_size = min(n_resamples, max(1, 1_000_000 // max(n_groups, 1)))
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    n_below = 0

    # Mean-shifted, overflow-scaled float64 rank-2 path
    y_shift0 = y_domain - y_domain[v_p[0]]
    max_abs = float(np.max(np.abs(y_shift0)))
    scale = max_abs if max_abs > 1e140 else 1.0
    ys0 = y_shift0 / scale

    _, n_v_o_f64, _, n_o_f64 = _sparse_marginals(v_p, c_p, n_values, m_u[valid_u])
    ys = ys0 - float(np.sum(n_v_o_f64 * ys0)) / n_o_f64

    de_fixed_scaled: float | None = None
    if ref is not None:
        _, v_r, c_r, m_r, _ = _sparse_pairable(ref)
        _, n_v_e_f64, _, n_e_f64 = _sparse_marginals(v_r, c_r, n_values, m_r)
        mean_e = float(np.sum(n_v_e_f64 * ys)) / n_e_f64
        diff_e = ys - mean_e
        de_fixed_scaled = 2.0 * float(np.sum(n_v_e_f64 * (diff_e * diff_e))) / (n_e_f64 - 1.0)

    m_u_f = np.where(valid_u, m_u, 0).astype(np.float64)
    safe_m_u = np.where(valid_u, m_u_f, 1.0)
    y_obs = ys[v_p]
    if c_p is None:
        s1_u = np.asarray(np.bincount(u_p, weights=y_obs, minlength=n_units), dtype=np.float64)
        mean_u = np.where(valid_u, s1_u / safe_m_u, 0.0)
        diff_u = y_obs - mean_u[u_p]
        ss_u = np.asarray(np.bincount(u_p, weights=diff_u * diff_u, minlength=n_units), dtype=np.float64)
    else:
        c_p_f = c_p.astype(np.float64)
        s1_u = np.asarray(np.bincount(u_p, weights=c_p_f * y_obs, minlength=n_units), dtype=np.float64)
        mean_u = np.where(valid_u, s1_u / safe_m_u, 0.0)
        diff_u = y_obs - mean_u[u_p]
        ss_u = np.asarray(np.bincount(u_p, weights=c_p_f * (diff_u * diff_u), minlength=n_units), dtype=np.float64)

    num_u = np.where(valid_u, 2.0 * (m_u_f / np.maximum(m_u_f - 1.0, 1.0)) * ss_u, 0.0)
    s2_u = ss_u + m_u_f * (mean_u * mean_u)
    unit_mat = np.column_stack([m_u_f, num_u, s1_u, s2_u])
    group_mat = _aggregate_by_clusters(unit_mat, cluster_ids, n_groups) if cluster_ids is not None else unit_mat
    u_min, u_max = _sparse_unit_minmax(u_p, v_p, ys, n_units)

    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch = rng.multinomial(n_groups, p_groups, size=end - start)
        stats = w_batch.astype(np.float64, copy=False) @ group_mat
        alpha_batch = _eval_float_1d_stats(
            stats, w_batch, de_fixed_scaled, valid_u, m_u_f, mean_u, ss_u, u_min, u_max, dtype_dt, cluster_ids
        )
        alpha_star[start:end] = alpha_batch
        if rank_spec is not None:
            n_below += _count_exact_1d_below(w_batch, np.isfinite(alpha_batch), None, None, None, has_ref, rank_spec)

    alpha_jack = None
    if method == "bca":
        if rank_spec is None:
            obs_arr = _eval_float_1d_stats(
                np.sum(group_mat, axis=0, keepdims=True),
                np.ones((1, n_groups), dtype=np.int_),
                de_fixed_scaled,
                valid_u,
                m_u_f,
                mean_u,
                ss_u,
                u_min,
                u_max,
                dtype_dt,
                cluster_ids,
            )
            obs_ref = obs_arr[0] if np.isfinite(obs_arr[0]) else obs_res.alpha
            valid_alphas = alpha_star[np.isfinite(alpha_star)]
            n_below = int(np.count_nonzero(valid_alphas < obs_ref))
        j_stats = np.sum(group_mat, axis=0) - group_mat
        alpha_jack = _eval_float_1d_stats(
            j_stats,
            None,
            de_fixed_scaled,
            valid_u,
            m_u_f,
            mean_u,
            ss_u,
            u_min,
            u_max,
            np.dtype(np.float64),
            cluster_ids,
        )
    return alpha_star, n_below, alpha_jack, group_mat[:, 0]


def _eval_float_2d_circular_stats(
    stats: npt.NDArray[np.float64],
    w_batch: npt.NDArray | None,
    de_fixed: float | None,
    valid_u: npt.NDArray[np.bool_],
    m_u_f: npt.NDArray[np.float64],
    mean_p_u: npt.NDArray[np.float64],
    mean_q_u: npt.NDArray[np.float64],
    ss_pq_u: npt.NDArray[np.float64],
    u_rem_min: npt.NDArray[np.float64],
    u_rem_max: npt.NDArray[np.float64],
    out_dtype: np.dtype,
    cluster_ids: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray:
    """Evaluate float64 2D unit-circle bootstrap/jackknife alphas from stats = W @ U."""
    n_star = stats[:, 0]
    num_star = stats[:, 1]
    valid_n = n_star > 1.0
    safe_n = np.maximum(n_star, 2.0)
    do_star = np.where(valid_n, num_star / safe_n, np.nan)
    if de_fixed is not None:
        return np.where(valid_n, out_dtype.type(1.0) - (do_star / de_fixed).astype(out_dtype), np.nan)
    p1_star = stats[:, 2]
    q1_star = stats[:, 3]
    r2_star = stats[:, 4]
    ss_e = np.where(valid_n, r2_star - (p1_star * p1_star + q1_star * q1_star) / safe_n, 0.0)
    _refine_2d_ss_e(
        ss_e,
        r2_star,
        num_star,
        valid_n,
        w_batch,
        valid_u,
        m_u_f,
        mean_p_u,
        mean_q_u,
        ss_pq_u,
        u_rem_min,
        u_rem_max,
        cluster_ids,
    )
    de_star = np.where(valid_n, 0.5 * ss_e / (safe_n - 1.0), 0.0)
    valid_mask = valid_n & (de_star > 0.0)
    tiny = float(np.finfo(np.float64).tiny)
    ratios = np.where(valid_mask, do_star / np.maximum(de_star, tiny), np.nan)
    return np.where(valid_mask, out_dtype.type(1.0) - ratios.astype(out_dtype), np.nan)


def _bootstrap_circular_sparse(
    obs: _SparseRatings,
    ref: _SparseRatings | None,
    u_f: float,
    u_int: int | None,
    obs_res: AlphaResult[Any],
    dtype_dt: np.dtype,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> tuple[npt.NDArray, int, npt.NDArray | None, npt.NDArray]:
    """Matrix-free O(B*N) bootstrap engine for circular metric via 2D unit-circle variance."""
    n_units = obs.n_units
    n_groups = n_clusters if n_clusters is not None else n_units
    n_values = len(obs.domain)
    u_p, v_p, c_p, m_u, valid_u = _sparse_unit_entries(obs)

    if u_int is not None and np.issubdtype(obs.domain.dtype, np.integer):
        rem = np.remainder(obs.domain, u_int).astype(np.float64)
    else:
        rem = np.remainder(obs.domain.astype(np.float64, copy=False), u_f)
    rem_rel = np.remainder(rem - rem[0], u_f)
    theta = (2.0 * np.pi / u_f) * rem_rel
    p0 = np.cos(theta)
    q0 = np.sin(theta)

    _, n_v_o_f64, _, n_o_f64 = _sparse_marginals(v_p, c_p, n_values, m_u[valid_u])
    p_dom = p0 - float(np.sum(n_v_o_f64 * p0)) / n_o_f64
    q_dom = q0 - float(np.sum(n_v_o_f64 * q0)) / n_o_f64

    m_u_f = np.where(valid_u, m_u, 0).astype(np.float64)
    safe_m_u = np.where(valid_u, m_u_f, 1.0)
    p_obs = p_dom[v_p]
    q_obs = q_dom[v_p]
    if c_p is None:
        p1_u = np.asarray(np.bincount(u_p, weights=p_obs, minlength=n_units), dtype=np.float64)
        q1_u = np.asarray(np.bincount(u_p, weights=q_obs, minlength=n_units), dtype=np.float64)
        mean_p_u = np.where(valid_u, p1_u / safe_m_u, 0.0)
        mean_q_u = np.where(valid_u, q1_u / safe_m_u, 0.0)
        dp_u = p_obs - mean_p_u[u_p]
        dq_u = q_obs - mean_q_u[u_p]
        ss_pq_u = np.asarray(np.bincount(u_p, weights=dp_u * dp_u + dq_u * dq_u, minlength=n_units), dtype=np.float64)
    else:
        c_p_f = c_p.astype(np.float64)
        p1_u = np.asarray(np.bincount(u_p, weights=c_p_f * p_obs, minlength=n_units), dtype=np.float64)
        q1_u = np.asarray(np.bincount(u_p, weights=c_p_f * q_obs, minlength=n_units), dtype=np.float64)
        mean_p_u = np.where(valid_u, p1_u / safe_m_u, 0.0)
        mean_q_u = np.where(valid_u, q1_u / safe_m_u, 0.0)
        dp_u = p_obs - mean_p_u[u_p]
        dq_u = q_obs - mean_q_u[u_p]
        ss_pq_u = np.asarray(
            np.bincount(u_p, weights=c_p_f * (dp_u * dp_u + dq_u * dq_u), minlength=n_units), dtype=np.float64
        )

    num_u = np.where(valid_u, 0.5 * (m_u_f / np.maximum(m_u_f - 1.0, 1.0)) * ss_pq_u, 0.0)
    r2_u = ss_pq_u + m_u_f * (mean_p_u * mean_p_u + mean_q_u * mean_q_u)
    unit_mat = np.column_stack([m_u_f, num_u, p1_u, q1_u, r2_u])
    group_mat = _aggregate_by_clusters(unit_mat, cluster_ids, n_groups) if cluster_ids is not None else unit_mat
    u_rem_min, u_rem_max = _sparse_unit_minmax(u_p, v_p, rem_rel, n_units)
    de_fixed = float(obs_res.d_e) if ref is not None else None

    p_groups = [1.0 / n_groups] * n_groups
    batch_size = min(n_resamples, max(1, 1_000_000 // max(n_groups, 1)))
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch = rng.multinomial(n_groups, p_groups, size=end - start)
        stats = w_batch.astype(np.float64, copy=False) @ group_mat
        alpha_star[start:end] = _eval_float_2d_circular_stats(
            stats,
            w_batch,
            de_fixed,
            valid_u,
            m_u_f,
            mean_p_u,
            mean_q_u,
            ss_pq_u,
            u_rem_min,
            u_rem_max,
            dtype_dt,
            cluster_ids,
        )

    n_below = 0
    alpha_jack: npt.NDArray | None = None
    if method == "bca":
        obs_arr = _eval_float_2d_circular_stats(
            np.sum(group_mat, axis=0, keepdims=True),
            np.ones((1, n_groups), dtype=np.int_),
            de_fixed,
            valid_u,
            m_u_f,
            mean_p_u,
            mean_q_u,
            ss_pq_u,
            u_rem_min,
            u_rem_max,
            dtype_dt,
            cluster_ids,
        )
        obs_ref = obs_arr[0] if np.isfinite(obs_arr[0]) else obs_res.alpha
        valid_alphas = alpha_star[np.isfinite(alpha_star)]
        n_below = int(np.count_nonzero(valid_alphas < obs_ref))
        j_stats = np.sum(group_mat, axis=0) - group_mat
        alpha_jack = _eval_float_2d_circular_stats(
            j_stats,
            None,
            de_fixed,
            valid_u,
            m_u_f,
            mean_p_u,
            mean_q_u,
            ss_pq_u,
            u_rem_min,
            u_rem_max,
            np.dtype(np.float64),
            cluster_ids,
        )
    return alpha_star, n_below, alpha_jack, group_mat[:, 0]


def _interval_y_and_exact_z(
    domain: npt.NDArray,
    dtype_dt: np.dtype,
) -> tuple[npt.NDArray[np.float64], int, npt.NDArray[np.int64] | None]:
    """Return (y_domain, d_mult, exact_int_z) for interval metric domain."""
    max_exact = _max_exact_int(np.result_type(dtype_dt, np.float64))
    exact_int_z: npt.NDArray[np.int64] | None = None
    d_mult = 1
    if np.issubdtype(domain.dtype, np.integer):
        shifted_int = (domain - np.min(domain)).astype(np.int64)
        return shifted_int.astype(np.float64), 1, shifted_int
    y_domain = domain.astype(np.float64, copy=False)
    dom_shift = y_domain - np.min(y_domain)
    if float(np.max(dom_shift)) <= max_exact:
        if np.all(dom_shift == np.floor(dom_shift)):
            exact_int_z = np.rint(dom_shift).astype(np.int64)
        else:
            doubled = dom_shift * 2.0
            if np.all(doubled == np.floor(doubled)):
                d_mult = 2
                exact_int_z = np.rint(doubled).astype(np.int64)
    return y_domain, d_mult, exact_int_z


class _NominalPartition(NamedTuple):
    """Category partition separating singleton-unit from multi-unit categories for matrix-free nominal bootstrap."""

    n_shared: int
    q_uniq_f: npt.NDArray[np.float64]
    nv_shared_f: npt.NDArray[np.float64] | None
    u_sh: npt.NDArray[np.intp]
    v_sh: npt.NDArray[np.intp]
    c_sh_f: npt.NDArray[np.float64]
    u_v_min: npt.NDArray[np.intp]
    u_v_max: npt.NDArray[np.intp]


def _partition_nominal_categories(
    grp_u: npt.NDArray[np.intp],
    grp_v: npt.NDArray[np.intp],
    grp_c_f: npt.NDArray[np.float64],
    n_units: int,
    n_values: int,
) -> _NominalPartition:
    """Partition nominal categories into singleton-unit (O(N)) and shared-unit structures."""
    cat_deg = np.bincount(grp_v, minlength=n_values)
    is_shared = cat_deg >= 2
    is_single_entry = ~is_shared[grp_v]
    q_uniq_f = np.asarray(
        np.bincount(grp_u[is_single_entry], weights=grp_c_f[is_single_entry] ** 2, minlength=n_units),
        dtype=np.float64,
    )

    n_shared = int(np.count_nonzero(is_shared))
    shared_mask = is_shared[grp_v]
    u_sh = grp_u[shared_mask]
    c_sh_f = grp_c_f[shared_mask]
    v_remap = np.full(n_values, -1, dtype=np.intp)
    v_remap[is_shared] = np.arange(n_shared, dtype=np.intp)
    v_sh = v_remap[grp_v[shared_mask]]

    nv_shared_f: npt.NDArray[np.float64] | None = None
    if n_shared > 0 and n_units * n_shared <= 1_000_000:
        nv_shared_f = np.zeros((n_units, n_shared), dtype=np.float64)
        nv_shared_f[u_sh, v_sh] = c_sh_f

    u_v_min = np.full(n_units, n_values, dtype=np.intp)
    u_v_max = np.full(n_units, -1, dtype=np.intp)
    np.minimum.at(u_v_min, grp_u, grp_v)
    np.maximum.at(u_v_max, grp_u, grp_v)
    return _NominalPartition(n_shared, q_uniq_f, nv_shared_f, u_sh, v_sh, c_sh_f, u_v_min, u_v_max)


def _nominal_batch_sum_nv_sq(
    w_batch: npt.NDArray,
    part: _NominalPartition,
    out_dt: np.dtype,
) -> npt.NDArray:
    """Compute sum_v (n_v*)^2 for each resample row in w_batch without (V, V) matrices."""
    w_dt = w_batch.astype(out_dt, copy=False)
    res = (w_dt * w_dt) @ part.q_uniq_f.astype(out_dt, copy=False)
    if part.nv_shared_f is not None:
        nv_sh = w_dt @ part.nv_shared_f.astype(out_dt, copy=False)
        return res + np.sum(nv_sh * nv_sh, axis=1)
    if part.n_shared > 0:
        w_f64 = w_batch.astype(np.float64, copy=False)
        shared_sq = np.empty(len(w_batch), dtype=np.float64)
        for i in range(len(w_batch)):
            nv_i = np.asarray(
                np.bincount(part.v_sh, weights=w_f64[i, part.u_sh] * part.c_sh_f, minlength=part.n_shared),
                dtype=np.float64,
            )
            shared_sq[i] = float(np.sum(nv_i * nv_i))
        return res + shared_sq.astype(out_dt, copy=False)
    return res


class _ExactNominalBootstrapSpec(NamedTuple):
    """Precomputed exact integer-scaled terms for tie-safe matrix-free nominal bootstrap."""

    dtype: np.dtype
    scale_l: int
    constant_n: bool
    den_u: npt.NDArray
    num_u_scaled: npt.NDArray
    obs_numer_int: int
    obs_denom_int: int
    obs_ratio: Any
    exact_refine: bool
    alpha_exact: bool


def _prepare_exact_nominal_spec(
    grp_u: npt.NDArray[np.intp],
    grp_v: npt.NDArray[np.intp],
    grp_c: npt.NDArray[np.int_],
    m_u: npt.NDArray[np.int_],
    valid_u: npt.NDArray[np.bool_],
    n_values: int,
    has_ref: bool,
    spec_dt: np.dtype,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> _ExactNominalBootstrapSpec | None:
    """Build exact integer-scaled nominal bootstrap terms if worst-case resamples stay exact in spec_dt."""
    n_units = len(m_u)
    n_groups = n_clusters if n_clusters is not None else n_units
    valid_idx = np.flatnonzero(valid_u)
    den_u_int = np.where(valid_u, m_u, 0).astype(np.int64, copy=False)
    den_g_int = _aggregate_by_clusters(den_u_int, cluster_ids, n_groups) if cluster_ids is not None else den_u_int
    max_m = int(np.max(m_u[valid_idx]))
    max_n = n_groups * int(np.max(den_g_int))
    max_exact = _max_exact_int(spec_dt)
    if max_m > (1 << 30) or max_n > max_exact or (not has_ref and max_n * max_n > max_exact):
        return None
    scale_l = _bounded_lcm(m_u[valid_idx] - 1, max_exact)
    if scale_l is None:
        return None

    unit_dis_int = np.zeros(n_units, dtype=np.int64)
    np.add.at(unit_dis_int, grp_u, grp_c * (m_u[grp_u] - grp_c))
    scale_arr_int = np.zeros(n_units, dtype=np.int64)
    scale_arr_int[valid_idx] = scale_l // (m_u[valid_idx] - 1)
    num_u_l_py = [int(unit_dis_int[u]) * int(scale_arr_int[u]) if valid_u[u] else 0 for u in range(n_units)]
    if cluster_ids is not None:
        num_g_l_py = [0] * n_groups
        for u, g in enumerate(cluster_ids.tolist()):
            num_g_l_py[g] += num_u_l_py[u]
    else:
        num_g_l_py = num_u_l_py
    max_num_l = n_groups * max(num_g_l_py)

    constant_n = bool(np.all(den_g_int == den_g_int[0]))
    if has_ref:
        max_ratio_num = max_num_l
        max_ratio_den = max_n
    elif constant_n:
        max_ratio_num = max_num_l
        max_ratio_den = max_n * max_n
    else:
        max_ratio_num = max_num_l * (max_n - 1)
        max_ratio_den = max_n * max_n

    if max_ratio_num > max_exact or max_ratio_den > max_exact:
        return None

    num_g_scaled = np.array(num_g_l_py, dtype=spec_dt)
    obs_num_l = sum(num_g_l_py)
    obs_n = int(np.sum(den_g_int))
    if has_ref:
        obs_numer_int = obs_num_l
        obs_denom_int = obs_n
    else:
        n_v_int = np.zeros(n_values, dtype=np.int64)
        np.add.at(n_v_int, grp_v, grp_c)
        obs_denom_int = int(np.sum(n_v_int * (obs_n - n_v_int)))
        obs_numer_int = obs_num_l if constant_n else obs_num_l * (obs_n - 1)

    obs_ratio = spec_dt.type(obs_numer_int) / spec_dt.type(obs_denom_int)
    exact_refine = max_ratio_num * obs_denom_int >= max_exact // 2 or obs_numer_int * max_ratio_den >= max_exact // 2
    alpha_exact = (
        scale_l * max_n <= max_exact
        if has_ref
        else (max_num_l * (max_n - 1) <= max_exact and scale_l * max_n * max_n <= max_exact)
    )
    return _ExactNominalBootstrapSpec(
        dtype=spec_dt,
        scale_l=scale_l,
        constant_n=constant_n,
        den_u=den_g_int.astype(spec_dt),
        num_u_scaled=num_g_scaled,
        obs_numer_int=obs_numer_int,
        obs_denom_int=obs_denom_int,
        obs_ratio=obs_ratio,
        exact_refine=exact_refine,
        alpha_exact=alpha_exact,
    )


def _count_exact_nominal_below(
    w_batch: npt.NDArray,
    valid_batch: npt.NDArray[np.bool_],
    num_star_l: npt.NDArray | None,
    n_star: npt.NDArray | None,
    e_denom: npt.NDArray | None,
    part: _NominalPartition,
    has_ref: bool,
    rank_spec: _ExactNominalBootstrapSpec,
) -> int:
    """Count valid resamples whose exact rational nominal alpha is strictly below observed alpha."""
    if num_star_l is None or n_star is None:
        w_dt = w_batch.astype(rank_spec.dtype, copy=False)
        r_n = w_dt @ rank_spec.den_u
        r_num_l = w_dt @ rank_spec.num_u_scaled
        r_e_denom = None if has_ref else r_n * r_n - _nominal_batch_sum_nv_sq(w_batch, part, rank_spec.dtype)
    else:
        r_n = n_star
        r_num_l = num_star_l
        r_e_denom = e_denom

    if has_ref:
        numer = r_num_l
        denom = r_n
    else:
        assert r_e_denom is not None
        numer = r_num_l if rank_spec.constant_n else r_num_l * (r_n - 1)
        denom = r_e_denom

    ratios = np.divide(numer, denom, out=np.zeros_like(denom), where=denom > 0)
    count = int(np.count_nonzero(valid_batch & (ratios > rank_spec.obs_ratio)))
    if rank_spec.exact_refine:
        for idx in np.flatnonzero(valid_batch & (denom > 0) & (ratios == rank_spec.obs_ratio)):
            if int(numer[idx]) * rank_spec.obs_denom_int > rank_spec.obs_numer_int * int(denom[idx]):
                count += 1
    return count


def _nominal_jackknife(
    grp_u: npt.NDArray[np.intp],
    grp_v: npt.NDArray[np.intp],
    grp_c_f: npt.NDArray[np.float64],
    m_u_f: npt.NDArray[np.float64],
    num_u_f: npt.NDArray[np.float64],
    valid_u: npt.NDArray[np.bool_],
    part: _NominalPartition,
    de_fixed: float | None,
    n_values: int,
) -> npt.NDArray[np.float64]:
    """Compute nominal BCa leave-one-out jackknife estimates in O(nnz + N + V)."""
    n_j = float(np.sum(m_u_f)) - m_u_f
    num_j = float(np.sum(num_u_f)) - num_u_f
    valid_j = n_j > 1.0
    safe_nj = np.maximum(n_j, 2.0)
    do_j = np.where(valid_j, num_j / safe_nj, np.nan)
    if de_fixed is not None:
        return np.where(valid_j, 1.0 - do_j / de_fixed, np.nan)

    n_v = np.asarray(np.bincount(grp_v, weights=grp_c_f, minlength=n_values), dtype=np.float64)
    total_nv2 = float(np.sum(n_v * n_v))
    dot_u = np.asarray(np.bincount(grp_u, weights=n_v[grp_v] * grp_c_f, minlength=len(m_u_f)), dtype=np.float64)
    c2_u = np.asarray(np.bincount(grp_u, weights=grp_c_f * grp_c_f, minlength=len(m_u_f)), dtype=np.float64)
    e_denom_j = np.where(valid_j, n_j * n_j - (total_nv2 - 2.0 * dot_u + c2_u), 0.0)
    for idx in np.flatnonzero(valid_j & (e_denom_j <= 1e-12 * n_j * n_j)):
        active = valid_u.copy()
        active[idx] = False
        if int(np.min(part.u_v_min[active])) == int(np.max(part.u_v_max[active])):
            e_denom_j[idx] = 0.0
    de_j = np.where(valid_j, e_denom_j / (safe_nj * (safe_nj - 1.0)), 0.0)
    valid_m = valid_j & (de_j > 0.0)
    return np.where(valid_m, 1.0 - do_j / np.maximum(de_j, float(np.finfo(np.float64).tiny)), np.nan)


def _eval_exact_nominal_batch(
    w_batch: npt.NDArray,
    spec: _ExactNominalBootstrapSpec,
    part: _NominalPartition,
    de_fixed: float | np.floating | None,
    safe_de_min: Any,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray | None]:
    """Evaluate exact integer nominal bootstrap alphas for one batch."""
    dt = spec.dtype
    w_dt = w_batch.astype(dt, copy=False)
    n_star = w_dt @ spec.den_u
    num_star_l = w_dt @ spec.num_u_scaled
    valid_n = n_star > 1
    safe_n = np.maximum(n_star, 2)
    if de_fixed is not None:
        do_star = np.where(valid_n, num_star_l / (safe_n * dt.type(spec.scale_l)), np.nan)
        alpha_batch = np.where(valid_n, dt.type(1.0) - do_star / de_fixed, np.nan)
        return alpha_batch, num_star_l, n_star, None
    e_denom = n_star * n_star - _nominal_batch_sum_nv_sq(w_batch, part, dt)
    ratio_num = num_star_l * (safe_n - 1)
    ratio_den = e_denom * dt.type(spec.scale_l)
    valid_mask = valid_n & (ratio_den > 0.0)
    alpha_batch = np.where(valid_mask, dt.type(1.0) - ratio_num / np.maximum(ratio_den, safe_de_min), np.nan)
    return alpha_batch, num_star_l, n_star, e_denom


def _eval_float_nominal_batch(
    w_batch: npt.NDArray,
    m_u_f: npt.NDArray[np.float64],
    num_u_f: npt.NDArray[np.float64],
    valid_u: npt.NDArray[np.bool_],
    part: _NominalPartition,
    de_fixed: float | None,
    dtype_dt: np.dtype,
) -> npt.NDArray:
    """Evaluate float64 nominal bootstrap alphas for one batch."""
    w_f64 = w_batch.astype(np.float64, copy=False)
    n_star = w_f64 @ m_u_f
    num_star = w_f64 @ num_u_f
    valid_n = n_star > 1.0
    safe_n = np.maximum(n_star, 2.0)
    do_star = np.where(valid_n, num_star / safe_n, np.nan)
    if de_fixed is not None:
        return np.where(valid_n, dtype_dt.type(1.0) - (do_star / de_fixed).astype(dtype_dt), np.nan)
    e_denom = np.where(valid_n, n_star * n_star - _nominal_batch_sum_nv_sq(w_batch, part, np.dtype(np.float64)), 0.0)
    for idx in np.flatnonzero(valid_n & (e_denom <= 1e-12 * n_star * n_star)):
        active = (w_batch[idx] > 0) & valid_u
        if int(np.min(part.u_v_min[active])) == int(np.max(part.u_v_max[active])):
            e_denom[idx] = 0.0
    de_star = np.where(valid_n, e_denom / (safe_n * (safe_n - 1.0)), 0.0)
    valid_mask = valid_n & (de_star > 0.0)
    ratios = np.where(valid_mask, do_star / np.maximum(de_star, float(np.finfo(np.float64).tiny)), np.nan)
    return np.where(valid_mask, dtype_dt.type(1.0) - ratios.astype(dtype_dt), np.nan)


def _aggregate_nominal_entries_by_clusters(
    grp_u: npt.NDArray[np.intp],
    grp_v: npt.NDArray[np.intp],
    grp_c_f: npt.NDArray[np.float64],
    cluster_ids: npt.NDArray[np.intp],
    n_values: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Sum sparse (unit, category, count) entries into unique (cluster, category, count) entries."""
    g_raw = cluster_ids[grp_u]
    keys = g_raw.astype(np.int64) * np.int64(n_values) + grp_v.astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    c_agg = np.asarray(np.bincount(inv, weights=grp_c_f, minlength=len(uniq_keys)), dtype=np.float64)
    g_out = (uniq_keys // np.int64(n_values)).astype(np.intp, copy=False)
    v_out = (uniq_keys % np.int64(n_values)).astype(np.intp, copy=False)
    return g_out, v_out, c_agg


def _bootstrap_nominal_sparse(
    obs: _SparseRatings,
    has_ref: bool,
    obs_res: AlphaResult[Any],
    dtype_dt: np.dtype,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> tuple[npt.NDArray, int, npt.NDArray | None, npt.NDArray]:
    """Matrix-free bootstrap engine for nominal metric using singleton-unit + shared-category decomposition."""
    n_units = obs.n_units
    n_groups = n_clusters if n_clusters is not None else n_units
    n_values = len(obs.domain)
    u_p, v_p, c_p, m_u, valid_u = _sparse_unit_entries(obs)
    if c_p is not None:
        grp_u, grp_v, grp_c = u_p, v_p, c_p
    else:
        keys = u_p.astype(np.int64) * np.int64(n_values) + v_p.astype(np.int64)
        uniq_keys, grp_c = np.unique(keys, return_counts=True)
        grp_u = (uniq_keys // np.int64(n_values)).astype(np.intp, copy=False)
        grp_v = (uniq_keys % np.int64(n_values)).astype(np.intp, copy=False)

    m_u_f = np.where(valid_u, m_u, 0).astype(np.float64)
    grp_c_f = grp_c.astype(np.float64)
    unit_dis_f = np.asarray(
        np.bincount(grp_u, weights=grp_c_f * (m_u_f[grp_u] - grp_c_f), minlength=n_units), dtype=np.float64
    )
    num_u_f = np.where(valid_u, unit_dis_f / np.maximum(m_u_f - 1.0, 1.0), 0.0)

    if cluster_ids is not None:
        m_g_f = _aggregate_by_clusters(m_u_f, cluster_ids, n_groups)
        num_g_f = _aggregate_by_clusters(num_u_f, cluster_ids, n_groups)
        valid_g = m_g_f > 0.0
        grp_g, grp_v_g, grp_c_g_f = _aggregate_nominal_entries_by_clusters(grp_u, grp_v, grp_c_f, cluster_ids, n_values)
    else:
        m_g_f, num_g_f, valid_g = m_u_f, num_u_f, valid_u
        grp_g, grp_v_g, grp_c_g_f = grp_u, grp_v, grp_c_f

    part = _partition_nominal_categories(grp_g, grp_v_g, grp_c_g_f, n_groups, n_values)
    de_fixed_dt = obs_res.d_e if has_ref else None
    de_fixed_f = float(obs_res.d_e) if has_ref else None

    alpha_spec = _prepare_exact_nominal_spec(
        grp_u, grp_v, grp_c, m_u, valid_u, n_values, has_ref, dtype_dt, cluster_ids, n_clusters
    )
    rank_spec: _ExactNominalBootstrapSpec | None = None
    if method == "bca":
        rank_dt = np.result_type(dtype_dt, np.float64)
        rank_spec = (
            alpha_spec
            if rank_dt == dtype_dt
            else _prepare_exact_nominal_spec(
                grp_u, grp_v, grp_c, m_u, valid_u, n_values, has_ref, rank_dt, cluster_ids, n_clusters
            )
        )

    use_exact = alpha_spec is not None and alpha_spec.alpha_exact
    per_resample = n_groups + (part.n_shared if part.nv_shared_f is not None else 0)
    batch_size = min(n_resamples, max(1, 1_000_000 // max(per_resample, 1)))
    p_groups = [1.0 / n_groups] * n_groups
    safe_de_min = dtype_dt.type(np.finfo(dtype_dt).tiny)
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    n_below = 0

    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch = rng.multinomial(n_groups, p_groups, size=end - start)
        if use_exact:
            assert alpha_spec is not None
            alpha_batch, num_l, n_s, e_d = _eval_exact_nominal_batch(
                w_batch, alpha_spec, part, de_fixed_dt, safe_de_min
            )
        else:
            alpha_batch = _eval_float_nominal_batch(w_batch, m_g_f, num_g_f, valid_g, part, de_fixed_f, dtype_dt)
            num_l = n_s = e_d = None
        alpha_star[start:end] = alpha_batch
        if rank_spec is not None:
            same_dt = use_exact and rank_spec.dtype == dtype_dt
            n_below += _count_exact_nominal_below(
                w_batch,
                np.isfinite(alpha_batch),
                num_l if same_dt else None,
                n_s if same_dt else None,
                e_d if same_dt else None,
                part,
                has_ref,
                rank_spec,
            )

    alpha_jack: npt.NDArray | None = None
    if method == "bca":
        if rank_spec is None:
            obs_arr = _eval_float_nominal_batch(
                np.ones((1, n_groups), dtype=np.int_), m_g_f, num_g_f, valid_g, part, de_fixed_f, dtype_dt
            )
            obs_ref = obs_arr[0] if np.isfinite(obs_arr[0]) else obs_res.alpha
            n_below = int(np.count_nonzero(alpha_star[np.isfinite(alpha_star)] < obs_ref))
        alpha_jack = _nominal_jackknife(grp_g, grp_v_g, grp_c_g_f, m_g_f, num_g_f, valid_g, part, de_fixed_f, n_values)
    return alpha_star, n_below, alpha_jack, m_g_f


def _eval_ordinal_exact_resample(
    w_int: npt.NDArray[np.int64],
    u_p: npt.NDArray[np.intp],
    v_p: npt.NDArray[np.intp],
    c_p: npt.NDArray[np.int_] | None,
    m_u_valid_int: npt.NDArray[np.int64],
    scale_arr_int: npt.NDArray[np.int64],
    scale_l: int,
    n_units: int,
    n_values: int,
    dtype_dt: np.dtype,
    max_exact: int,
) -> tuple[Any, int, int]:
    """Evaluate one exact integer ordinal resample via centered doubled mid-ranks."""
    nb = int(np.sum(w_int * m_u_valid_int))
    if nb <= 1:
        return np.nan, 0, 0
    w_v = w_int[u_p] if c_p is None else w_int[u_p] * c_p
    nv_b = np.asarray(np.bincount(v_p, weights=w_v.astype(np.float64), minlength=n_values), dtype=np.int64)
    two_z = 2 * np.cumsum(nv_b) - nv_b - nb
    e_num_4 = int(np.sum(nv_b * two_z * two_z))
    if e_num_4 == 0:
        return np.nan, 0, 0
    tz_obs = two_z[v_p]
    if c_p is None:
        s1_u = np.asarray(np.bincount(u_p, weights=tz_obs.astype(np.float64), minlength=n_units), dtype=np.int64)
        s2_u = np.asarray(
            np.bincount(u_p, weights=(tz_obs * tz_obs).astype(np.float64), minlength=n_units), dtype=np.int64
        )
    else:
        c_p_f = c_p.astype(np.float64)
        s1_u = np.asarray(
            np.bincount(u_p, weights=c_p_f * tz_obs.astype(np.float64), minlength=n_units), dtype=np.int64
        )
        s2_u = np.asarray(
            np.bincount(u_p, weights=c_p_f * (tz_obs * tz_obs).astype(np.float64), minlength=n_units), dtype=np.int64
        )
    unit_pair_4 = 2 * (m_u_valid_int * s2_u - s1_u * s1_u)
    o_num_4_scaled = int(np.sum(w_int * unit_pair_4 * scale_arr_int))
    ratio_num = o_num_4_scaled * (nb - 1)
    ratio_den = 2 * nb * scale_l * e_num_4
    if ratio_num <= max_exact and ratio_den <= max_exact:
        alpha_val = dtype_dt.type(1.0) - dtype_dt.type(ratio_num) / dtype_dt.type(ratio_den)
    else:
        alpha_val = dtype_dt.type(1.0) - dtype_dt.type(ratio_num / ratio_den)
    return alpha_val, ratio_num, ratio_den


def _eval_ordinal_float_resample(
    w_f: npt.NDArray[np.float64],
    u_p: npt.NDArray[np.intp],
    v_p: npt.NDArray[np.intp],
    c_p_f: npt.NDArray[np.float64] | None,
    m_u_f: npt.NDArray[np.float64],
    safe_m_u: npt.NDArray[np.float64],
    m_scale: npt.NDArray[np.float64],
    valid_u: npt.NDArray[np.bool_],
    n_units: int,
    n_values: int,
    dtype_dt: np.dtype,
) -> tuple[Any, float]:
    """Evaluate one float64 ordinal resample via centered mid-ranks in O(nnz + V)."""
    nb = float(np.sum(w_f * m_u_f))
    if nb <= 1.0:
        return np.nan, np.nan
    w_v = w_f[u_p] if c_p_f is None else w_f[u_p] * c_p_f
    nv_b = np.asarray(np.bincount(v_p, weights=w_v, minlength=n_values), dtype=np.float64)
    z = np.cumsum(nv_b) - 0.5 * nv_b - 0.5 * nb
    de = 2.0 * float(np.sum(nv_b * z * z)) / (nb - 1.0)
    if de <= 0.0:
        return np.nan, np.nan
    z_obs = z[v_p]
    sum_u = np.asarray(
        np.bincount(u_p, weights=z_obs if c_p_f is None else c_p_f * z_obs, minlength=n_units), dtype=np.float64
    )
    mean_u = np.where(valid_u, sum_u / safe_m_u, 0.0)
    diff_u = z_obs - mean_u[u_p]
    ss_u = np.asarray(
        np.bincount(u_p, weights=diff_u * diff_u if c_p_f is None else c_p_f * (diff_u * diff_u), minlength=n_units),
        dtype=np.float64,
    )
    do = 2.0 * float(np.sum(w_f * m_scale * ss_u)) / nb
    ratio = do / de
    return dtype_dt.type(1.0) - dtype_dt.type(ratio), ratio


def _run_ordinal_exact_bootstrap(
    u_p: npt.NDArray[np.intp],
    v_p: npt.NDArray[np.intp],
    c_p: npt.NDArray[np.int_] | None,
    m_u: npt.NDArray[np.int_],
    valid_u: npt.NDArray[np.bool_],
    valid_idx: npt.NDArray[np.intp],
    scale_l: int,
    n_units: int,
    n_values: int,
    dtype_dt: np.dtype,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> tuple[npt.NDArray, int, npt.NDArray | None]:
    """Run exact integer ordinal bootstrap resamples and optional BCa jackknife."""
    n_groups = n_clusters if n_clusters is not None else n_units
    m_u_valid_int = np.where(valid_u, m_u, 0).astype(np.int64, copy=False)
    scale_arr_int = np.zeros(n_units, dtype=np.int64)
    scale_arr_int[valid_idx] = scale_l // (m_u[valid_idx] - 1)
    max_exact = _max_exact_int(dtype_dt)
    p_groups = [1.0 / n_groups] * n_groups
    batch_size = min(n_resamples, max(1, 1_000_000 // max(n_groups, 1)))
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    n_below = 0

    obs_num = obs_den = 0
    if method == "bca":
        _, obs_num, obs_den = _eval_ordinal_exact_resample(
            np.ones(n_units, dtype=np.int64),
            u_p,
            v_p,
            c_p,
            m_u_valid_int,
            scale_arr_int,
            scale_l,
            n_units,
            n_values,
            dtype_dt,
            max_exact,
        )
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch = rng.multinomial(n_groups, p_groups, size=end - start).astype(np.int64, copy=False)
        for i in range(end - start):
            w_u = w_batch[i] if cluster_ids is None else w_batch[i][cluster_ids]
            a_val, r_num, r_den = _eval_ordinal_exact_resample(
                w_u,
                u_p,
                v_p,
                c_p,
                m_u_valid_int,
                scale_arr_int,
                scale_l,
                n_units,
                n_values,
                dtype_dt,
                max_exact,
            )
            alpha_star[start + i] = a_val
            if method == "bca" and r_den > 0 and r_num * obs_den > obs_num * r_den:
                n_below += 1

    alpha_jack: npt.NDArray | None = None
    if method == "bca":
        alpha_jack = np.empty(n_groups, dtype=np.float64)
        w_j = np.ones(n_units, dtype=np.int64)
        f64_dt = np.dtype(np.float64)
        f64_max = _max_exact_int(f64_dt)
        for g in range(n_groups):
            w_drop = (cluster_ids != g).astype(np.int64) if cluster_ids is not None else w_j
            if cluster_ids is None:
                w_j[g] = 0
            alpha_jack[g], _, _ = _eval_ordinal_exact_resample(
                w_drop, u_p, v_p, c_p, m_u_valid_int, scale_arr_int, scale_l, n_units, n_values, f64_dt, f64_max
            )
            if cluster_ids is None:
                w_j[g] = 1
    return alpha_star, n_below, alpha_jack


def _bootstrap_ordinal_sparse(
    obs: _SparseRatings,
    dtype_dt: np.dtype,
    n_resamples: int,
    method: Literal["percentile", "bca", "basic", "normal"],
    rng: np.random.Generator,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> tuple[npt.NDArray, int, npt.NDArray | None, npt.NDArray]:
    """Matrix-free O(B*(nnz + V)) bootstrap engine for marginal-dependent ordinal metric."""
    n_units = obs.n_units
    n_groups = n_clusters if n_clusters is not None else n_units
    n_values = len(obs.domain)
    u_p, v_p, c_p, m_u, valid_u = _sparse_unit_entries(obs)
    valid_idx = np.flatnonzero(valid_u)
    m_u_f = np.where(valid_u, m_u, 0).astype(np.float64)
    den_g_f = _aggregate_by_clusters(m_u_f, cluster_ids, n_groups) if cluster_ids is not None else m_u_f
    safe_m_u = np.where(valid_u, m_u_f, 1.0)
    m_scale = np.where(valid_u, m_u_f / np.maximum(m_u_f - 1.0, 1.0), 0.0)
    c_p_f = c_p.astype(np.float64) if c_p is not None else None

    den_u_int = np.where(valid_u, m_u, 0).astype(np.int64, copy=False)
    den_g_int = _aggregate_by_clusters(den_u_int, cluster_ids, n_groups) if cluster_ids is not None else den_u_int
    max_m = int(np.max(m_u[valid_idx]))
    max_n = n_groups * int(np.max(den_g_int))
    scale_l = _bounded_lcm(m_u[valid_idx] - 1, _max_exact_int(np.result_type(dtype_dt, np.float64)))
    use_exact = (
        scale_l is not None
        and max_m * max_n * max_n <= (1 << 50)
        and 2 * max_m * max_m * max_n * max_n <= (1 << 60)
        and scale_l * 2 * max_n * max_m * max_n * max_n <= (1 << 62)
    )

    if use_exact:
        assert scale_l is not None
        alpha_star, n_below, alpha_jack = _run_ordinal_exact_bootstrap(
            u_p,
            v_p,
            c_p,
            m_u,
            valid_u,
            valid_idx,
            scale_l,
            n_units,
            n_values,
            dtype_dt,
            n_resamples,
            method,
            rng,
            cluster_ids,
            n_clusters,
        )
        return alpha_star, n_below, alpha_jack, den_g_f

    p_groups = [1.0 / n_groups] * n_groups
    batch_size = min(n_resamples, max(1, 1_000_000 // max(n_groups, 1)))
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    n_below = 0
    obs_ratio_f = np.nan
    if method == "bca":
        _, obs_ratio_f = _eval_ordinal_float_resample(
            np.ones(n_units, dtype=np.float64),
            u_p,
            v_p,
            c_p_f,
            m_u_f,
            safe_m_u,
            m_scale,
            valid_u,
            n_units,
            n_values,
            dtype_dt,
        )
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        w_batch_f = rng.multinomial(n_groups, p_groups, size=end - start).astype(np.float64, copy=False)
        for i in range(end - start):
            w_u_f = w_batch_f[i] if cluster_ids is None else w_batch_f[i][cluster_ids]
            a_val, r_val = _eval_ordinal_float_resample(
                w_u_f, u_p, v_p, c_p_f, m_u_f, safe_m_u, m_scale, valid_u, n_units, n_values, dtype_dt
            )
            alpha_star[start + i] = a_val
            if method == "bca" and np.isfinite(a_val) and r_val > obs_ratio_f:
                n_below += 1
    alpha_jack = None
    if method == "bca":
        alpha_jack = np.empty(n_groups, dtype=np.float64)
        w_jf = np.ones(n_units, dtype=np.float64)
        f64_dt = np.dtype(np.float64)
        for g in range(n_groups):
            w_drop_f = (cluster_ids != g).astype(np.float64) if cluster_ids is not None else w_jf
            if cluster_ids is None:
                w_jf[g] = 0.0
            alpha_jack[g], _ = _eval_ordinal_float_resample(
                w_drop_f, u_p, v_p, c_p_f, m_u_f, safe_m_u, m_scale, valid_u, n_units, n_values, f64_dt
            )
            if cluster_ids is None:
                w_jf[g] = 1.0
    return alpha_star, n_below, alpha_jack, den_g_f


def _resolve_matrix_free_bootstrap_kind(
    domain: npt.NDArray,
    raw_vc: npt.NDArray[np.int_] | None,
    level_of_measurement: LevelOfMeasurement,
    dtype_dt: np.dtype,
    random_coincidences: Any,
) -> tuple[str, tuple[float, int | None] | None] | None:
    """Return (kind, circ_u) if eligible for matrix-free bootstrap_ci, else None."""
    if random_coincidences is not None or dtype_dt == np.longdouble:
        return None
    kind_info = _matrix_free_metric_kind(level_of_measurement)
    if kind_info is None:
        return None
    kind, param = kind_info
    if raw_vc is not None and _domain_has_duplicates(domain):
        return None
    if kind == "interval":
        if not _is_native_finite_numeric_domain(domain):
            return None
        if np.issubdtype(domain.dtype, np.integer) and int(np.max(domain)) - int(np.min(domain)) >= (1 << 53):
            return None
        return kind, None
    if kind == "circular":
        if not _is_native_finite_numeric_domain(domain):
            return None
        circ_u = _resolve_circular_fast_u(domain, param)
        return (kind, circ_u) if circ_u is not None else None
    return kind, None


def _try_bootstrap_ci_matrix_free(
    obs_sparse: _SparseRatings,
    raw_vc: npt.NDArray[np.int_] | None,
    level_of_measurement: LevelOfMeasurement,
    dtype_dt: np.dtype,
    confidence_level: float,
    n_resamples: int,
    alternative_threshold: float | np.floating | np.integer | None,
    method: Literal["percentile", "bca", "basic", "normal"],
    random_state: int | np.random.Generator | np.random.RandomState | None,
    all_rel_arr: npt.NDArray | None,
    all_value_counts: Any,
    random_coincidences: Any,
    return_distribution: bool,
    cluster_ids: npt.NDArray[np.intp] | None = None,
    n_clusters: int | None = None,
) -> BootstrapResult | None:
    """Compute bootstrap_ci without (N, V) or (V, V) matrices for eligible metrics, or return None."""
    has_ref = all_rel_arr is not None or all_value_counts is not None
    domain = obs_sparse.domain
    resolved = _resolve_matrix_free_bootstrap_kind(domain, raw_vc, level_of_measurement, dtype_dt, random_coincidences)
    if resolved is None:
        return None
    kind, circ_u = resolved

    obs_res = _try_alpha_matrix_free(
        obs_sparse=obs_sparse,
        raw_vc=raw_vc,
        level_of_measurement=level_of_measurement,
        dtype=dtype_dt,
        all_rel_arr=all_rel_arr,
        all_value_counts=all_value_counts,
        random_coincidences=None,
    )
    assert obs_res is not None
    ref_sparse = _prepare_reference_sparse(domain, all_rel_arr, all_value_counts) if has_ref else None
    rng = _get_rng(random_state)

    if kind == "nominal":
        alpha_star, n_below, alpha_jack, den_u = _bootstrap_nominal_sparse(
            obs_sparse, has_ref, obs_res, dtype_dt, n_resamples, method, rng, cluster_ids, n_clusters
        )
    elif kind == "interval":
        y_domain, d_mult, exact_int_z = _interval_y_and_exact_z(domain, dtype_dt)
        alpha_star, n_below, alpha_jack, den_u = _bootstrap_1d_squared_sparse(
            obs_sparse,
            ref_sparse,
            y_domain,
            d_mult,
            exact_int_z,
            obs_res,
            dtype_dt,
            n_resamples,
            method,
            rng,
            cluster_ids,
            n_clusters,
        )
    elif kind == "ordinal":
        if ref_sparse is not None:
            _, v_r, c_r, m_r, _ = _sparse_pairable(ref_sparse)
            n_v_e_int, n_v_e_f64, _, _ = _sparse_marginals(v_r, c_r, len(domain), m_r)
            y_domain = np.cumsum(n_v_e_f64) - 0.5 * n_v_e_f64
            exact_two_r = (2 * np.cumsum(n_v_e_int) - n_v_e_int).astype(np.int64) if n_v_e_int is not None else None
            alpha_star, n_below, alpha_jack, den_u = _bootstrap_1d_squared_sparse(
                obs_sparse,
                ref_sparse,
                y_domain,
                2,
                exact_two_r,
                obs_res,
                dtype_dt,
                n_resamples,
                method,
                rng,
                cluster_ids,
                n_clusters,
            )
        else:
            alpha_star, n_below, alpha_jack, den_u = _bootstrap_ordinal_sparse(
                obs_sparse, dtype_dt, n_resamples, method, rng, cluster_ids, n_clusters
            )
    else:
        assert circ_u is not None
        u_f, u_int = circ_u
        alpha_star, n_below, alpha_jack, den_u = _bootstrap_circular_sparse(
            obs_sparse, ref_sparse, u_f, u_int, obs_res, dtype_dt, n_resamples, method, rng, cluster_ids, n_clusters
        )

    return _finalize_bootstrap_result(
        observed_alpha=obs_res.alpha,
        alpha_star=alpha_star,
        n_below=n_below,
        confidence_level=confidence_level,
        method=method,
        alternative_threshold=alternative_threshold,
        return_distribution=return_distribution,
        den_u=den_u,
        alpha_jack=alpha_jack,
        dtype_dt=dtype_dt,
        warn_stacklevel=4,
    )


def bootstrap_ci(  # noqa: C901
    reliability_data: Any = None,
    value_counts: Any = None,
    value_domain: Any = None,
    level_of_measurement: LevelOfMeasurement = "interval",
    dtype: npt.DTypeLike = DEFAULT_DTYPE,
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 2000,
    alternative_threshold: float | np.floating | np.integer | None = None,
    method: Literal["percentile", "bca", "basic", "normal"] = "percentile",
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    all_reliability_data: Any = None,
    all_value_counts: Any = None,
    random_coincidences: Any = None,
    return_distribution: bool = False,
    coders_axis: CodersAxis = "rows",
    coder_col: Any = _DEFAULT_COL,
    unit_col: Any = _DEFAULT_COL,
    value_col: Any = _DEFAULT_COL,
    clusters: Any = None,
    cluster_col: Any = _DEFAULT_COL,
) -> BootstrapResult:
    """Compute bootstrap confidence intervals and statistical significance test for Krippendorff's alpha.

    This function resamples units with replacement using a vectorized decomposition of observed coincidences,
    achieving extreme performance (thousands of resamples in milliseconds).

    Parameters
    ----------
    reliability_data : array_like, DataFrame, tensor, mapping, or tidy table, optional
        Reliability data in any format accepted by `alpha`: a 2D array_like, DataFrame
        (Pandas/Polars), tensor (PyTorch/JAX/CuPy), or Array-API (`__dlpack__`) array of shape
        `(M, N)` (or `(N, M)` when `coders_axis="columns"`), a column-oriented mapping, a dict or
        sequence of dicts, or a long/tidy tabular dataset (with `coder_col`, `unit_col`, and
        `value_col`). Missing values are represented by `np.nan`, `None`, or `pd.NA`.
        Either `reliability_data` or `value_counts` must be provided, but not both.
    value_counts : array_like, with shape (N, V), optional
        Number of coders that assigned a certain value to a determined unit, where N is the number of units
        and V is the value domain length.
    value_domain : array_like, with shape (V,), optional
        Possible values the units can take. If None, it is inferred from data.
    level_of_measurement : string or callable, default "interval"
        Metric for difference measurement. One of "nominal", "ordinal", "interval", "ratio", "circular",
        "bipolar", "polar", "jaccard", "masi", or a custom DistanceMetric callable. For custom callable metrics,
        distances are recomputed per bootstrap resample by default (since DistanceMetric accepts marginal counts n_v).
        If a custom metric does not depend on marginals, setting `metric.marginal_dependent = False` enables
        the faster vectorized bootstrap path.
    dtype : data-type, default np.float64
        Computation data type (must be an inexact, non-complex float type).
    confidence_level : float, default 0.95
        Confidence level for the bootstrap confidence interval (strictly between 0 and 1).
    n_resamples : int, default 2000
        Number of bootstrap resamples to draw.
    alternative_threshold : float, optional
        Acceptable reliability benchmark $\\alpha_{\\text{min}}$ (e.g. 0.800 or 0.667).
        When specified, calculates Krippendorff's $q$-value: the empirical probability
        $q = P(\\alpha^* < \\alpha_{\\text{min}})$ that true reliability fails to reach the threshold.
        When degenerate resamples occur (omitted with a warning), $q$ is estimated conditionally
        over all valid resamples: $P(\\alpha^* < \\alpha_{\\text{min}} \\mid \\alpha^* \\text{ is defined})$.
    method : {"percentile", "bca", "basic", "normal"}, default "percentile"
        Bootstrap confidence interval method:
        - "percentile": Empirical percentiles of bootstrap distribution (standard in Krippendorff literature).
        - "bca": Bias-corrected and accelerated bootstrap interval.
        - "basic": Empirical pivotal bootstrap interval ($2\\hat{\\alpha} - \\alpha^*_{(1-p/2)}, 2\\hat{\\alpha} -
          \\alpha^*_{(p/2)}$).
        - "normal": Normal approximation interval using bootstrap standard error ($\\hat{\\alpha} \\pm z \\cdot
          \\text{SE}$).
    random_state : int, Generator, RandomState, or None, optional
        Seed or random number generator for reproducible bootstrap draws.
    all_reliability_data : array_like, optional
        Reference population reliability data for subsample bootstrapping.
    all_value_counts : array_like, optional
        Reference population value counts for subsample bootstrapping.
    random_coincidences : array_like, optional
        Precomputed expected coincidences matrix.
    return_distribution : bool, default False
        If True, the resulting `BootstrapResult.resamples` contains the array of all $B$ bootstrap estimates.
    coders_axis : {0, 1, "rows", "columns", "row", "col", "cols"}, default "rows"
        Axis representing coders in 2D array/DataFrame inputs (`reliability_data` and `all_reliability_data`).
        Use `"columns"` or `1` when rows are units and columns are coders.
    coder_col : hashable, optional
        Column name or index identifying coders in a long/tidy tabular `reliability_data`.
        Must be specified together with `unit_col` and `value_col`.
    unit_col : hashable, optional
        Column name or index identifying units in a long/tidy tabular `reliability_data`.
        Must be specified together with `coder_col` and `value_col`.
    value_col : hashable, optional
        Column name or index identifying assigned ratings in a long/tidy tabular `reliability_data`.
        Must be specified together with `coder_col` and `unit_col`.
    clusters : array_like or Mapping, optional
        Cluster assignments for cluster-robust (block) bootstrapping. When provided, whole
        clusters of units are resampled with replacement (and BCa uses leave-one-cluster-out
        jackknife). Accepts a 1D sequence of length `N` (one cluster label per unit) for 2D
        arrays, DataFrames, tensors, or `value_counts`, or a `{unit_id: cluster_id}` mapping for
        dict-of-dicts / tidy tables (or integer-indexed units). Must contain at least 2 distinct
        non-missing clusters. Cannot be combined with `cluster_col`.
    cluster_col : hashable, optional
        Column name or index identifying each unit's cluster in a long/tidy tabular
        `reliability_data`. Must be specified together with `coder_col`, `unit_col`, and
        `value_col`. Every row for the same unit must share the same non-missing cluster label.
        Cannot be combined with `clusters`.

    Returns
    -------
    result : BootstrapResult
        Named tuple containing:
        - `alpha`: observed point estimate.
        - `confidence_interval`: `(ci_low, ci_high)` tuple.
        - `standard_error`: estimated bootstrap standard error.
        - `q_value`: Krippendorff $q$-value if `alternative_threshold` is provided, else None.
        - `resamples`: array of shape `(n_resamples,)` (with `NaN` for any degenerate resamples)
          if `return_distribution` is True, else None.

    Examples
    --------
    >>> import numpy as np
    >>> data = [
    ...     [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
    ...     [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ...     [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
    ... ]
    >>> res = bootstrap_ci(data, level_of_measurement="nominal", random_state=42)
    >>> round(res.alpha, 3)
    0.691
    >>> round(res.ci_low, 3) <= round(res.alpha, 3) <= round(res.ci_high, 3)
    True
    """
    if not (isinstance(confidence_level, (float, np.floating)) and 0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1.")

    if not (isinstance(n_resamples, (int, np.integer)) and n_resamples >= 2):
        raise ValueError("n_resamples must be an integer >= 2.")

    if method not in ("percentile", "bca", "basic", "normal"):
        raise ValueError(f"Invalid method {method!r}. Expected one of 'percentile', 'bca', 'basic', 'normal'.")

    if alternative_threshold is not None:
        if not (
            isinstance(alternative_threshold, (int, float, np.integer, np.floating))
            and not isinstance(alternative_threshold, (bool, np.bool_))
            and np.isfinite(alternative_threshold)
        ):
            raise ValueError("alternative_threshold must be a finite real number.")

    dtype_dt = np.dtype(dtype)
    if not np.issubdtype(dtype_dt, np.inexact):
        raise ValueError("`dtype` must be an inexact type.")
    if np.issubdtype(dtype_dt, np.complexfloating):
        raise ValueError("bootstrap_ci does not support complex dtypes.")

    if cluster_col is not _DEFAULT_COL:
        if clusters is not None:
            raise ValueError("Cannot provide both clusters and cluster_col.")
        if coder_col is _DEFAULT_COL or unit_col is _DEFAULT_COL or value_col is _DEFAULT_COL:
            raise ValueError("cluster_col can only be used together with coder_col, unit_col, and value_col.")
        if reliability_data is None:
            raise ValueError("A tabular dataset must be provided as reliability_data when specifying column names.")
        reliability_data, clusters = _extract_table_cluster_map(
            reliability_data, coder_col, unit_col, value_col, cluster_col
        )
        coder_col, unit_col, value_col = "__coder", "__unit", "__value"

    obs_sparse, all_rel_arr, raw_vc = _prepare_sparse_data_and_domain(
        reliability_data=reliability_data,
        value_counts=value_counts,
        value_domain=value_domain,
        level_of_measurement=level_of_measurement,
        all_reliability_data=all_reliability_data,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
        coders_axis=coders_axis,
        coder_col=coder_col,
        unit_col=unit_col,
        value_col=value_col,
    )
    domain = obs_sparse.domain

    _validate_metric_domain(domain, level_of_measurement)

    cluster_info = _resolve_cluster_ids(obs_sparse.n_units, obs_sparse.unit_keys, clusters)
    cluster_ids = cluster_info[0] if cluster_info is not None else None
    n_clusters = cluster_info[1] if cluster_info is not None else None

    if all_value_counts is not None:
        all_value_counts = _validate_value_counts_array(all_value_counts, "all_value_counts")

    if random_coincidences is not None:
        random_coincidences = _to_numpy_array(random_coincidences, dtype=dtype)

    fast_boot = _try_bootstrap_ci_matrix_free(
        obs_sparse=obs_sparse,
        raw_vc=raw_vc,
        level_of_measurement=level_of_measurement,
        dtype_dt=dtype_dt,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        alternative_threshold=alternative_threshold,
        method=method,
        random_state=random_state,
        all_rel_arr=all_rel_arr,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
        return_distribution=return_distribution,
        cluster_ids=cluster_ids,
        n_clusters=n_clusters,
    )
    if fast_boot is not None:
        return fast_boot

    counts = raw_vc if raw_vc is not None else _sparse_to_value_counts(obs_sparse)

    obs_res = alpha(
        value_counts=counts,
        value_domain=domain,
        level_of_measurement=level_of_measurement,
        dtype=dtype,
        all_reliability_data=all_rel_arr,
        all_value_counts=all_value_counts,
        random_coincidences=random_coincidences,
        coders_axis="rows",
        return_components=True,
    )
    observed_alpha = obs_res.alpha

    has_ref = all_reliability_data is not None or all_value_counts is not None or random_coincidences is not None
    de_fixed = obs_res.d_e if has_ref else None

    distance_metric = _distance_metric(level_of_measurement)

    n_units, v_domain_len = counts.shape
    n_groups = n_clusters if n_clusters is not None else n_units
    counts_float = counts.astype(dtype_dt, copy=False)
    pairable = counts.sum(axis=1)
    valid_units = pairable >= 2
    safe_denom = np.maximum(pairable - 1, 1)[:, np.newaxis].astype(dtype_dt, copy=False)
    weights = np.where(
        valid_units[:, np.newaxis],
        np.divide(counts_float, safe_denom, dtype=dtype_dt),
        dtype_dt.type(0.0),
    )
    den_u = np.where(valid_units, pairable, 0).astype(dtype_dt, copy=False)
    nv_matrix = np.where(valid_units[:, np.newaxis], counts_float, dtype_dt.type(0.0))
    den_g = _aggregate_by_clusters(den_u, cluster_ids, n_groups) if cluster_ids is not None else den_u
    nv_g = _aggregate_by_clusters(nv_matrix, cluster_ids, n_groups) if cluster_ids is not None else nv_matrix

    is_marginal_dep = de_fixed is None and _is_metric_marginal_dependent(level_of_measurement)

    if not is_marginal_dep:
        n_v = counts[valid_units].sum(axis=0, dtype=np.result_type(dtype_dt, np.float64)).astype(dtype_dt, copy=False)
        _, dist_n_v, _ = _compute_expected_coincidences(
            value_domain=domain,
            n_v=n_v,
            dtype=dtype_dt,
            all_rel_arr=all_rel_arr,
            all_value_counts=all_value_counts,
            random_coincidences=random_coincidences,
        )
        d: npt.NDArray | None = _distances(domain, distance_metric, dist_n_v, dtype=dtype_dt)
        diag_d: npt.NDArray | None = np.diag(d)
        wd = weights @ d.T
        num_u_raw_fl: npt.NDArray = np.sum(counts_float * wd, axis=1) - np.sum(weights * diag_d, axis=1)
        num_g: npt.NDArray | None = (
            _aggregate_by_clusters(num_u_raw_fl, cluster_ids, n_groups) if cluster_ids is not None else num_u_raw_fl
        )
        alpha_spec = _prepare_exact_bootstrap_spec(
            counts, pairable, valid_units, d, has_ref, dtype_dt, cluster_ids, n_clusters
        )
    else:
        d = None
        diag_d = None
        num_g = None
        alpha_spec = None

    rng = _get_rng(random_state)
    p_groups = [1.0 / n_groups] * n_groups
    per_resample = n_groups + (v_domain_len * v_domain_len if is_marginal_dep else v_domain_len)
    batch_size = min(n_resamples, max(1, 1_000_000 // max(per_resample, 1)))

    diag_idx = np.arange(v_domain_len) if is_marginal_dep else None
    unit_chunk_size = max(1, 100_000 // max(v_domain_len, 1)) if is_marginal_dep else 1
    safe_de_min = dtype_dt.type(np.finfo(dtype_dt).tiny)

    weights_md = weights
    scale_l_md = 1
    obs_ratio_md: Any = None
    if is_marginal_dep:
        assert diag_idx is not None
        max_exact_dt = _max_exact_int(dtype_dt)
        den_u_int = np.where(valid_units, pairable, 0).astype(np.int64, copy=False)
        den_g_int = _aggregate_by_clusters(den_u_int, cluster_ids, n_groups) if cluster_ids is not None else den_u_int
        max_n_md = n_groups * int(np.max(den_g_int))
        cand_l_md = _bounded_lcm(pairable[valid_units] - 1, max_exact_dt)
        if cand_l_md is not None and cand_l_md * max_n_md <= max_exact_dt:
            scale_md = np.where(valid_units, cand_l_md // np.maximum(pairable - 1, 1), 0).astype(dtype_dt, copy=False)
            weights_md = counts_float * scale_md[:, np.newaxis]
            scale_l_md = cand_l_md
        if method == "bca":
            _, obs_ratio_md = _eval_marginal_dep_resample(
                np.ones(n_units, dtype=dtype_dt),
                counts_float,
                weights_md,
                nv_matrix,
                den_u,
                domain,
                distance_metric,
                diag_idx,
                unit_chunk_size,
                scale_l_md,
                dtype_dt,
            )

    rank_spec: _ExactBootstrapSpec | None = None
    if method == "bca" and not is_marginal_dep:
        assert d is not None
        rank_dtype = np.result_type(dtype_dt, np.float64)
        if rank_dtype == dtype_dt:
            rank_spec = alpha_spec
        else:
            n_v_rank = counts[valid_units].sum(axis=0, dtype=rank_dtype)
            _, dist_n_v_rank, _ = _compute_expected_coincidences(
                value_domain=domain,
                n_v=n_v_rank,
                dtype=rank_dtype,
                all_rel_arr=all_rel_arr,
                all_value_counts=all_value_counts,
                random_coincidences=random_coincidences,
            )
            d_rank = _distances(domain, distance_metric, dist_n_v_rank, dtype=rank_dtype)
            rank_spec = _prepare_exact_bootstrap_spec(
                counts, pairable, valid_units, d_rank, has_ref, rank_dtype, cluster_ids, n_clusters
            )

    n_below = 0
    alpha_star = np.empty(n_resamples, dtype=dtype_dt)
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        b_count = end - start
        w_batch = rng.multinomial(n_groups, p_groups, size=b_count)

        if is_marginal_dep:
            assert diag_idx is not None
            for i in range(b_count):
                w_row = w_batch[i] if cluster_ids is None else w_batch[i][cluster_ids]
                w_i = w_row.astype(dtype_dt, copy=False)
                a_val, ratio_val = _eval_marginal_dep_resample(
                    w_i,
                    counts_float,
                    weights_md,
                    nv_matrix,
                    den_u,
                    domain,
                    distance_metric,
                    diag_idx,
                    unit_chunk_size,
                    scale_l_md,
                    dtype_dt,
                )
                alpha_star[start + i] = a_val
                if obs_ratio_md is not None and np.isfinite(a_val) and ratio_val > obs_ratio_md:
                    n_below += 1
        else:
            w_batch_fl = w_batch.astype(dtype_dt, copy=False)
            assert num_g is not None and d is not None and diag_d is not None
            alpha_batch, num_star_l, n_star, e_denom = _eval_non_marginal_batch(
                w_batch_fl,
                num_g,
                den_g,
                nv_g,
                d,
                diag_d,
                de_fixed,
                alpha_spec,
                dtype_dt,
                safe_de_min,
            )
            alpha_star[start:end] = alpha_batch

            if rank_spec is not None:
                n_below += _count_exact_below(
                    w_batch,
                    w_batch_fl,
                    np.isfinite(alpha_batch),
                    num_star_l,
                    n_star,
                    e_denom,
                    has_ref,
                    rank_spec,
                    dtype_dt,
                )

    if method == "bca" and not is_marginal_dep and rank_spec is None:
        assert num_g is not None and d is not None and diag_d is not None
        obs_boot_arr, _, _, _ = _eval_non_marginal_batch(
            np.ones((1, n_groups), dtype=dtype_dt),
            num_g,
            den_g,
            nv_g,
            d,
            diag_d,
            de_fixed,
            alpha_spec,
            dtype_dt,
            safe_de_min,
        )
        obs_ref = obs_boot_arr[0] if np.isfinite(obs_boot_arr[0]) else observed_alpha
        n_below = int(np.count_nonzero(alpha_star[np.isfinite(alpha_star)] < obs_ref))

    return _finalize_bootstrap_result(
        observed_alpha=observed_alpha,
        alpha_star=alpha_star,
        n_below=n_below,
        confidence_level=confidence_level,
        method=method,
        alternative_threshold=alternative_threshold,
        return_distribution=return_distribution,
        den_u=den_g,
        num_u=num_g,
        nv_matrix=nv_g,
        d=d,
        de_fixed=de_fixed,
        domain=domain,
        distance_metric=distance_metric,
        counts=counts_float,
        weights=weights,
        dtype_dt=dtype_dt,
        is_marginal_dep=is_marginal_dep,
        cluster_ids=cluster_ids,
    )
