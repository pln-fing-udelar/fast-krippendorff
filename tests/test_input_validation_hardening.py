"""Tests for input, value_domain, count, and metric parameter validation hardening."""

from __future__ import annotations

from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bipolar_metric, bootstrap_ci, circular_metric, table_to_value_counts

# ---------------------------------------------------------------------------
# Minimal framework mock objects for value_domain & DataFrame unwrapping
# ---------------------------------------------------------------------------


class _MockTorchTensor:
    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)

    def detach(self) -> _MockTorchTensor:
        return self

    def cpu(self) -> _MockTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _MockSeries:
    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)

    def to_numpy(self) -> np.ndarray:
        return self._arr


class _MockCuPyArray:
    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)
        self.__cuda_array_interface__ = {
            "shape": self._arr.shape,
            "typestr": self._arr.dtype.str,
            "data": (0, False),
            "version": 3,
        }

    def get(self) -> np.ndarray:
        return self._arr.copy()


class _MockArrayInterface:
    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)
        self.__array_interface__ = self._arr.__array_interface__


class _MockDLPackArray:
    __array__ = None

    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self._arr.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._arr.__dlpack_device__()


class _MockObjectDataFrame:
    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, key: str) -> list[Any]:
        return self._data[key]


class _Color(Enum):
    RED = "r"
    BLUE = "b"
    GREEN = "g"


# ---------------------------------------------------------------------------
# 1. Float/int precision in _reliability_data_to_value_counts
# ---------------------------------------------------------------------------


def test_float_reliability_data_with_large_int64_and_uint64_domain() -> None:
    b = 2**53
    data_f64 = np.array([[0.0, float(b)], [0.0, float(b)]], dtype=np.float64)
    domain_i64 = np.array([0, b, b + 1], dtype=np.int64)
    domain_u64 = np.array([0, b, b + 1], dtype=np.uint64)

    assert alpha(data_f64, value_domain=domain_i64, level_of_measurement="nominal") == 1.0
    assert alpha(data_f64, value_domain=domain_u64, level_of_measurement="nominal") == 1.0

    # Reverse direction: int64 data with float64 domain
    data_i64 = np.array([[0, b], [0, b]], dtype=np.int64)
    domain_f64 = np.array([0.0, float(b)], dtype=np.float64)
    assert alpha(data_i64, value_domain=domain_f64, level_of_measurement="nominal") == 1.0

    # Large int64 value (2**53 + 1) must not silently match float(2**53)
    data_out = np.array([[0, b + 1], [0, b + 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="out-of-domain"):
        alpha(data_out, value_domain=domain_f64, level_of_measurement="nominal")


# ---------------------------------------------------------------------------
# 2. value_domain validation and framework unwrapping
# ---------------------------------------------------------------------------


def test_value_domain_unwraps_framework_objects() -> None:
    data = [[1, 2, 3], [1, 2, 3]]
    for wrapper in (_MockTorchTensor, _MockSeries, _MockCuPyArray, _MockArrayInterface, _MockDLPackArray):
        dom = wrapper([1, 2, 3])
        assert alpha(data, value_domain=dom, level_of_measurement="ordinal") == 1.0

    # Also verify table_to_value_counts and bootstrap_ci accept framework value_domain
    table = [
        {"c": "A", "u": 1, "v": 1},
        {"c": "B", "u": 1, "v": 1},
        {"c": "A", "u": 2, "v": 2},
        {"c": "B", "u": 2, "v": 2},
    ]
    vc, dom_arr = table_to_value_counts(
        table, coder_col="c", unit_col="u", value_col="v", value_domain=_MockDLPackArray([1, 2])
    )
    assert vc.shape == (2, 2)
    assert np.array_equal(dom_arr, np.array([1, 2]))

    res = bootstrap_ci(data, value_domain=_MockTorchTensor([1, 2, 3]), n_resamples=10, random_state=0)
    assert res.alpha == 1.0


@pytest.mark.parametrize(
    "bad_domain",
    [
        np.array(1),
        np.array([[1, 2], [3, 4]]),
        np.array([[1, 2], [3, 4]], dtype=object),
        [[1, 2], [3, 4]],
        [np.array([1, 2]), np.array([3, 4])],
        5,
        "ab",
        b"ab",
        _MockTorchTensor([[1, 2], [3, 4]]),
        _MockDLPackArray(np.array(1)),
    ],
)
def test_value_domain_rejects_non_1d(bad_domain: Any) -> None:
    data = [[1, 2], [1, 2]]
    with pytest.raises(ValueError, match="value_domain must be a 1D array"):
        alpha(data, value_domain=bad_domain, level_of_measurement="nominal")


@pytest.mark.parametrize(
    "bad_domain",
    [
        [1, np.nan, 2],
        np.array([1.0, np.nan, 2.0]),
        np.array([1 + 0j, complex(np.nan, 0.0)]),
        np.array([np.datetime64("2020-01-01"), np.datetime64("NaT")]),
        [1, None, 2],
        np.array([1, None, 2], dtype=object),
    ],
)
def test_value_domain_rejects_missing_values(bad_domain: Any) -> None:
    data = [[1, 2], [1, 2]]
    with pytest.raises(ValueError, match="value_domain cannot contain missing values"):
        alpha(data, value_domain=bad_domain, level_of_measurement="nominal")


@pytest.mark.parametrize(
    "bad_domain",
    [
        [1, 1, 2],
        np.array([1, 1, 2]),
        [1, 1.0, 2],
        [1.0, 1.0, 2.0],
        np.array([1.0, -0.0, 0.0]),
        ["a", "a", "b"],
        [{"a", "b"}, {"b", "a"}],
        [1, True],
    ],
)
def test_value_domain_rejects_duplicates_for_reliability_data(bad_domain: Any) -> None:
    data = [[1, 2], [1, 2]]
    with pytest.raises(ValueError, match="value_domain must not contain duplicate values"):
        alpha(data, value_domain=bad_domain, level_of_measurement="nominal")
    # Also rejected when value_counts is combined with all_reliability_data
    with pytest.raises(ValueError, match="value_domain must not contain duplicate values"):
        alpha(
            value_counts=[[2, 0, 0], [0, 2, 0]],
            value_domain=bad_domain,
            all_reliability_data=data,
            level_of_measurement="nominal",
        )


def test_value_domain_rejects_unhashable_values() -> None:
    with pytest.raises(ValueError, match="value_domain must contain hashable values"):
        alpha([[1, 2], [1, 2]], value_domain=[{"a": 1}, {"b": 2}], level_of_measurement="nominal")


# ---------------------------------------------------------------------------
# 3. value_counts uint64 and row-sum overflow validation
# ---------------------------------------------------------------------------


def test_value_counts_rejects_uint64_overflow() -> None:
    huge = np.array([[2**63, 0], [0, 2]], dtype=np.uint64)
    sample = [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="must contain finite, non-negative integer counts"):
        alpha(value_counts=huge, level_of_measurement="nominal")
    with pytest.raises(ValueError, match="must contain finite, non-negative integer counts"):
        alpha(sample, all_value_counts=huge, level_of_measurement="nominal")


def test_value_counts_rejects_row_sum_overflow_and_allows_safe_large_counts() -> None:
    overflow_rows = np.array([[2**62, 2**62], [1, 1]], dtype=np.int64)
    sample = [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="Row sums of value_counts exceed the maximum supported integer size"):
        alpha(value_counts=overflow_rows, level_of_measurement="nominal")
    with pytest.raises(ValueError, match="Row sums of all_value_counts exceed the maximum supported integer size"):
        alpha(sample, all_value_counts=overflow_rows, level_of_measurement="nominal")

    # Individual entry > int_max // 2, but each row sum <= int_max: must succeed!
    safe_large = np.array([[2**62, 0], [0, 2**62]], dtype=np.int64)
    assert alpha(value_counts=safe_large, level_of_measurement="nominal") == 1.0


# ---------------------------------------------------------------------------
# 4. Dict of sets excluded from column mappings; tuple cells stay 2D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"c1": {"a", "b"}, "c2": {"a", "c"}},
        {"c1": frozenset({"a", "b"}), "c2": frozenset({"a", "c"})},
    ],
)
def test_dict_of_sets_rejected_instead_of_column_matrix(bad_mapping: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Expected a mapping of coders to unit annotations"):
        alpha(bad_mapping, level_of_measurement="nominal")


def test_tuple_cells_in_column_mapping_and_dataframe_stay_2d() -> None:
    domain = [(1, 2), (3, 4)]
    col_map = {"c1": [(1, 2), (3, 4)], "c2": [(1, 2), (3, 4)]}
    assert alpha(col_map, coders_axis="columns", value_domain=domain, level_of_measurement="nominal") == 1.0

    mock_df = _MockObjectDataFrame(col_map)
    assert alpha(mock_df, coders_axis="columns", value_domain=domain, level_of_measurement="nominal") == 1.0

    # Empty DataFrame produces empty 2D array and raises domain error
    empty_df = _MockObjectDataFrame({})
    with pytest.raises(ValueError, match="more than one value in the domain"):
        alpha(empty_df, level_of_measurement="nominal")

    # Ragged column mapping raises explicit length mismatch error
    with pytest.raises(ValueError, match="All columns must have the same length"):
        alpha({"c1": [1, 2], "c2": [1, 2, 3]}, coders_axis="columns", level_of_measurement="nominal")


# ---------------------------------------------------------------------------
# 5. All-missing object arrays and custom Enum labels with explicit domain
# ---------------------------------------------------------------------------


def test_all_missing_object_array_error_messages() -> None:
    all_none = np.array([[None, None], [None, None]], dtype=object)
    with pytest.raises(ValueError, match="There has to be more than one value in the domain"):
        alpha(all_none, level_of_measurement="nominal")
    with pytest.raises(ValueError, match="at least one unit with values assigned by at least two coders"):
        alpha(all_none, value_domain=["a", "b"], level_of_measurement="nominal")


def test_custom_enum_labels_with_explicit_value_domain() -> None:
    data = [[_Color.RED, _Color.BLUE, _Color.GREEN], [_Color.RED, _Color.BLUE, _Color.GREEN]]
    domain = [_Color.RED, _Color.BLUE, _Color.GREEN]
    assert alpha(data, value_domain=domain, level_of_measurement="nominal") == 1.0
    assert alpha(data, value_domain=domain, level_of_measurement="ordinal") == 1.0

    sub = [[_Color.RED, _Color.BLUE], [_Color.RED, _Color.BLUE]]
    assert alpha(sub, value_domain=domain, all_reliability_data=data, level_of_measurement="nominal") == 1.0

    tidy = [
        {"c": "A", "u": 1, "v": _Color.RED},
        {"c": "B", "u": 1, "v": _Color.RED},
        {"c": "A", "u": 2, "v": _Color.BLUE},
        {"c": "B", "u": 2, "v": _Color.BLUE},
    ]
    assert (
        alpha(
            tidy,
            coder_col="c",
            unit_col="u",
            value_col="v",
            value_domain=domain,
            all_reliability_data=data,
            level_of_measurement="nominal",
        )
        == 1.0
    )

    ci = bootstrap_ci(data, value_domain=domain, level_of_measurement="nominal", n_resamples=10, random_state=0)
    assert ci.alpha == 1.0

    # Without explicit value_domain, arbitrary objects still fail domain construction
    with pytest.raises(ValueError, match="Don't know how to construct value domain for dtype kind O"):
        alpha(data, level_of_measurement="nominal")


# ---------------------------------------------------------------------------
# 6. Unknown level_of_measurement, Fraction/bool/np.integer validation, bytes b"nan"
# ---------------------------------------------------------------------------


def test_unknown_level_of_measurement_raises_value_error() -> None:
    data = [[1, 2], [1, 2]]
    unknown: Any = "unknown"
    with pytest.raises(ValueError, match="Unknown level_of_measurement 'unknown'"):
        alpha(data, level_of_measurement=unknown)
    with pytest.raises(ValueError, match="Unknown level_of_measurement 'unknown'"):
        bootstrap_ci(data, level_of_measurement=unknown, n_resamples=5, random_state=0)


def test_bootstrap_alternative_threshold_np_integer_and_bool_rejection() -> None:
    data = [[1, 2, 3, 1, 2], [1, 2, 3, 2, 2]]
    res = bootstrap_ci(
        data,
        level_of_measurement="nominal",
        n_resamples=20,
        alternative_threshold=np.int64(1),
        random_state=42,
    )
    assert res.q_value is not None and 0.0 <= res.q_value <= 1.0

    bad_thresholds: list[Any] = [True, False, np.bool_(True), np.bool_(False)]
    for bad_threshold in bad_thresholds:
        with pytest.raises(ValueError, match="alternative_threshold must be a finite real number"):
            bootstrap_ci(
                data,
                level_of_measurement="nominal",
                n_resamples=10,
                alternative_threshold=bad_threshold,
                random_state=42,
            )


def test_circular_and_bipolar_parameter_validation_bool_fraction_and_np_integer() -> None:
    data = [[0, 1, 2], [0, 1, 2]]

    # Booleans must be rejected
    bad_bools: list[Any] = [True, False, np.bool_(True), np.bool_(False)]
    for bad_bool in bad_bools:
        with pytest.raises(ValueError, match="Circumference must be a finite, positive number"):
            circular_metric(bad_bool)
        with pytest.raises(ValueError, match="low must be a finite number"):
            bipolar_metric(low=bad_bool, high=2)
        with pytest.raises(ValueError, match="high must be a finite number"):
            bipolar_metric(low=0, high=bad_bool)

    # Non-numeric / non-finite / non-positive rejected
    bad_u_vals: list[Any] = ["bad", np.float64(np.nan), float("inf"), Fraction(0, 1), Fraction(-3, 2)]
    for bad_u in bad_u_vals:
        with pytest.raises(ValueError, match="Circumference must be a finite, positive number"):
            circular_metric(bad_u)
    bad_low: Any = "bad"
    with pytest.raises(ValueError, match="low must be a finite number"):
        bipolar_metric(low=bad_low, high=2)

    # Fraction and np.integer accepted
    assert alpha(data, level_of_measurement=circular_metric(Fraction(5, 2))) == 1.0
    assert alpha(data, level_of_measurement=circular_metric(np.int64(4))) == 1.0
    assert alpha(data, level_of_measurement=bipolar_metric(low=Fraction(-1, 2), high=Fraction(5, 2))) == 1.0
    assert alpha(data, level_of_measurement=bipolar_metric(low=np.int64(-1), high=np.int64(3))) == 1.0


def test_bytes_array_filters_bnan_sentinel() -> None:
    arr = np.array([[b"a", b"b", b"nan"], [b"a", b"b", b"b"]], dtype="|S3")
    domain = krippendorff.krippendorff._domain_from_reliability_data(arr)
    assert np.array_equal(domain, np.array([b"a", b"b"], dtype="|S3"))
    assert alpha(arr, level_of_measurement="nominal") == 1.0
