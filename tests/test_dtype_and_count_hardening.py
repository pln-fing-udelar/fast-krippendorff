from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bootstrap_ci


class NA:
    """Simulates a generic NA sentinel."""

    def __repr__(self) -> str:
        return "<NA>"


class NAType:
    """Simulates pd.NA type."""

    def __repr__(self) -> str:
        return "<NAType>"


class NaTType:
    """Simulates pd.NaT type."""

    def __repr__(self) -> str:
        return "<NaTType>"


# ---------------------------------------------------------------------------
# Missing Value Sentinels & Object Array Cleaning
# ---------------------------------------------------------------------------


def test_missing_value_sentinels_numeric() -> None:
    data_with_na = np.array(
        [
            [1, 2, NA()],
            [1, None, 2],
            [NAType(), 2, 2],
            [np.datetime64("NaT", "ns"), np.timedelta64("NaT", "ns"), 2],
        ],
        dtype=object,
    )
    data_equivalent = [
        [1.0, 2.0, np.nan],
        [1.0, np.nan, 2.0],
        [np.nan, 2.0, 2.0],
        [np.nan, np.nan, 2.0],
    ]
    assert np.isclose(
        alpha(data_with_na, level_of_measurement="interval"), alpha(data_equivalent, level_of_measurement="interval")
    )


def test_missing_value_sentinels_string() -> None:
    data_with_na = np.array(
        [
            ["yes", "no", NA()],
            ["yes", None, "no"],
            [NaTType(), "no", "no"],
        ],
        dtype=object,
    )
    data_equivalent = [
        ["yes", "no", "nan"],
        ["yes", "nan", "no"],
        ["nan", "no", "no"],
    ]
    assert np.isclose(
        alpha(data_with_na, level_of_measurement="nominal"), alpha(data_equivalent, level_of_measurement="nominal")
    )


def test_preserve_exact_integer_labels_in_object_array() -> None:
    data = np.array([[0, 2**53, 2**53 + 1], [0, 2**53 + 1, 2**53]], dtype=object)

    assert np.isclose(alpha(data, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(bootstrap_ci(data, level_of_measurement="nominal", random_state=42).alpha, 1.0 / 6.0)

    # With missing values / None
    data_with_none = np.array([[0, 2**53, 2**53 + 1], [0, None, 2**53]], dtype=object)
    res_alpha_none = alpha(data_with_none, level_of_measurement="nominal")
    res_ci_none = bootstrap_ci(data_with_none, level_of_measurement="nominal", random_state=42)
    assert np.isclose(res_alpha_none, res_ci_none.alpha)

    # Arbitrarily large integers (> 2**64 and > 2**1024 float overflow)
    data_huge = np.array([[0, 2**100, 2**100 + 1], [0, 2**100 + 1, 2**100]], dtype=object)
    assert np.isclose(alpha(data_huge, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(bootstrap_ci(data_huge, level_of_measurement="nominal", random_state=42).alpha, 1.0 / 6.0)

    data_overflow = np.array([[0, 2**2000, 2**2000 + 1], [0, 2**2000 + 1, 2**2000]], dtype=object)
    assert np.isclose(alpha(data_overflow, level_of_measurement="nominal"), 1.0 / 6.0)

    # Object array with strings and None
    data_str_obj = np.array([["a", None, "b"], ["a", "b", "b"]], dtype=object)
    assert np.isclose(alpha(data_str_obj, level_of_measurement="nominal"), 1.0)


def test_preserve_missing_sentinels_with_string_nan_category() -> None:
    data = np.array([["nan", "yes", None], ["nan", "no", "no"]], dtype=object)
    domain = ["nan", "yes", "no"]

    assert np.isclose(alpha(data, value_domain=domain, level_of_measurement="nominal"), 0.4)
    assert np.isclose(
        bootstrap_ci(data, value_domain=domain, level_of_measurement="nominal", random_state=42).alpha, 0.4
    )


def test_preserve_literal_nan_string_inferred_domain_object_array() -> None:
    data = np.array([["nan", "yes"], ["nan", "no"]], dtype=object)

    assert np.isclose(alpha(data, level_of_measurement="nominal"), 0.4)
    assert np.isclose(bootstrap_ci(data, level_of_measurement="nominal", random_state=42).alpha, 0.4)

    # Adding an all-missing unit to the object array must not change the alpha of valid units
    data_with_missing_unit = np.array([["nan", "yes", None], ["nan", "no", None]], dtype=object)
    assert np.isclose(alpha(data_with_missing_unit, level_of_measurement="nominal"), 0.4)
    assert np.isclose(bootstrap_ci(data_with_missing_unit, level_of_measurement="nominal", random_state=42).alpha, 0.4)


def test_preserve_extended_precision_floats_object_array() -> None:
    if np.finfo(np.longdouble).precision <= np.finfo(np.float64).precision:
        pytest.skip("Platform does not support extended precision longdouble.")

    a = np.longdouble(1)
    eps = np.finfo(np.longdouble).eps
    b = a + eps
    data = np.array([[0, a, b], [0, b, a]], dtype=object)

    assert np.isclose(alpha(data, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(bootstrap_ci(data, level_of_measurement="nominal", random_state=42).alpha, 1.0 / 6.0)


def test_prevent_float64_coercion_merging_large_integer_domain_values() -> None:
    b_val = 2**53
    data = np.array([[0, b_val, None], [0, b_val, None]], dtype=object)
    domain = [0, b_val, b_val + 1]

    assert np.isclose(alpha(data, value_domain=domain, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(data, value_domain=domain, level_of_measurement="nominal", random_state=42).alpha, 1.0
    )


def test_integer_downcast_preserves_precision_with_large_domain() -> None:
    b_val = 2**53
    ratings = np.array([[0, b_val], [0, b_val]], dtype=object)
    domain = np.array([0, b_val, b_val + 1], dtype=np.uint64)

    assert np.isclose(alpha(ratings, value_domain=domain, level_of_measurement="nominal"), 1.0)
    res_ci = bootstrap_ci(ratings, value_domain=domain, level_of_measurement="nominal", random_state=42)
    assert np.isclose(res_ci.alpha, 1.0)
    assert np.isclose(res_ci.confidence_interval[0], 1.0)
    assert np.isclose(res_ci.confidence_interval[1], 1.0)

    # Subsample reference data with large integers
    all_ratings = np.array([[0, b_val, b_val + 1], [0, b_val, b_val + 1]], dtype=np.uint64)
    assert np.isclose(alpha(ratings, all_reliability_data=all_ratings, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(ratings, all_reliability_data=all_ratings, level_of_measurement="nominal", random_state=42).alpha,
        1.0,
    )

    # Direct signed int64 ratings against uint64 domain
    ratings_i64 = np.array([[0, b_val], [0, b_val]], dtype=np.int64)
    assert np.isclose(alpha(ratings_i64, value_domain=domain, level_of_measurement="nominal"), 1.0)


def test_string_object_array_retains_object_dtype_avoiding_unicode_blowup() -> None:
    long_label = "x" * 1000
    ratings = np.array([[long_label, "short"], [long_label, "short"]], dtype=object)

    cleaned = krippendorff.krippendorff._clean_object_array(ratings)
    assert cleaned.dtype == object
    assert np.isclose(alpha(ratings, level_of_measurement="nominal"), 1.0)
    assert np.isclose(bootstrap_ci(ratings, level_of_measurement="nominal", random_state=42).alpha, 1.0)


def test_normalize_integral_scalars_prevents_duplicate_label_counting() -> None:
    b = 2**53
    ratings = np.array([[0, np.float64(b), b + 1], [0, b + 1, np.float64(b)]], dtype=object)

    domain = np.array([0, b, b + 1])
    counts = krippendorff.krippendorff._reliability_data_to_value_counts(ratings, domain)
    np.testing.assert_array_equal(counts, np.array([[2, 0, 0], [0, 1, 1], [0, 1, 1]]))

    assert np.isclose(alpha(ratings, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(
        bootstrap_ci(ratings, level_of_measurement="nominal", n_resamples=20, random_state=42).alpha, 1.0 / 6.0
    )


def test_object_array_domains_pass_through_normalization() -> None:
    b = 2**53
    ratings = [[0, b, b + 1], [0, b + 1, b]]
    domain = np.array([0, np.float64(b), b + 1], dtype=object)

    assert np.isclose(alpha(ratings, value_domain=domain, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(
        bootstrap_ci(
            ratings, value_domain=domain, level_of_measurement="nominal", n_resamples=5, random_state=42
        ).alpha,
        1.0 / 6.0,
    )


def test_clean_object_array_and_domain_edge_cases() -> None:
    # _clean_object_array branches
    non_obj = np.array([1, 2, 3])
    assert krippendorff.krippendorff._clean_object_array(non_obj) is non_obj

    int_with_nan = krippendorff.krippendorff._clean_object_array(np.array([1, 2, np.nan], dtype=object))
    assert int_with_nan.dtype == float

    mixed_int_float = krippendorff.krippendorff._clean_object_array(np.array([1, 2.5], dtype=object))
    assert mixed_int_float.dtype == float

    bool_obj = krippendorff.krippendorff._clean_object_array(np.array([True, False], dtype=object))
    assert bool_obj.dtype == bool

    bool_with_nan = krippendorff.krippendorff._clean_object_array(np.array([True, False, np.nan], dtype=object))
    assert bool_with_nan.dtype == object

    # _to_domain_array branches
    arr_b = krippendorff.krippendorff._to_domain_array([b"x", b"y"])
    assert arr_b.dtype.kind in {"S", "V"}

    arr_f = krippendorff.krippendorff._to_domain_array([1.5, 2.5])
    assert arr_f.dtype == float

    dom_bool = krippendorff.krippendorff._to_domain_array([True, False])
    assert dom_bool.dtype == bool

    dom_huge_int = krippendorff.krippendorff._to_domain_array([2**65, 2**65 + 1])
    assert dom_huge_int.dtype == object

    dom_mixed = krippendorff.krippendorff._to_domain_array([1.5, 2**65])
    assert dom_mixed.dtype == object


def test_to_domain_array_sets_generators_and_dict_keys() -> None:
    for dom in ({"a", "b"}, (x for x in ["a", "b"]), {"a": 1, "b": 2}.keys()):
        arr = krippendorff.krippendorff._to_domain_array(dom)
        assert arr.ndim == 1
        assert set(arr.tolist()) == {"a", "b"}

    for dom_b in ({b"x", b"y"}, (x for x in [b"x", b"y"]), {b"x": 1, b"y": 2}.keys()):
        arr_b = krippendorff.krippendorff._to_domain_array(dom_b)
        assert arr_b.ndim == 1
        assert set(arr_b.tolist()) == {b"x", b"y"}

    assert np.isclose(alpha([["a", "b"], ["a", "b"]], value_domain={"a", "b"}, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        alpha([["a", "b"], ["a", "b"]], value_domain=(x for x in ["a", "b"]), level_of_measurement="nominal"), 1.0
    )
    assert np.isclose(
        alpha([[b"x", b"y"], [b"x", b"y"]], value_domain={b"x": 1, b"y": 2}.keys(), level_of_measurement="nominal"),
        1.0,
    )


# ---------------------------------------------------------------------------
# Mixed Types, Booleans, Subsamples, and Dict Validation
# ---------------------------------------------------------------------------


def test_mixed_numeric_and_string_labels_nominal() -> None:
    arr = np.array([[1, "a"], [1, "a"]], dtype=object)
    assert np.isclose(alpha(arr, level_of_measurement="nominal"), 1.0)
    assert np.isclose(bootstrap_ci(arr, level_of_measurement="nominal", random_state=42).alpha, 1.0)

    with pytest.raises(ValueError, match=re.escape("When using mixed types, an ordered value_domain is required")):
        alpha(arr, level_of_measurement="ordinal")


def test_boolean_ratings_nominal_measurement() -> None:
    arr_bool = np.array([[True, False, True], [True, False, True]], dtype=bool)
    assert np.isclose(alpha(arr_bool, level_of_measurement="nominal"), 1.0)

    with pytest.raises(
        ValueError, match="ordered value_domain is required for level_of_measurement other than 'nominal'"
    ):
        alpha(arr_bool, level_of_measurement="interval")

    with pytest.raises(
        ValueError, match="ordered value_domain is required for level_of_measurement other than 'nominal'"
    ):
        alpha({0: {0: True, 1: False}, 1: {0: True, 1: False}}, level_of_measurement="interval")


def test_reference_data_and_dict_validation() -> None:
    # 1D and 3D array validation
    with pytest.raises(ValueError, match="reliability_data must be a 2D array"):
        alpha([1, 2, 3])
    with pytest.raises(ValueError, match="reliability_data must be a 2D array"):
        alpha([[[1], [2]], [[3], [4]]])
    with pytest.raises(ValueError, match=re.escape("The all_reliability_data must be a 2D array.")):
        alpha([[1, 2], [1, 2]], all_reliability_data=[1, 2, 3])

    # Out-of-domain reference data & dict data
    with pytest.raises(ValueError, match=re.escape("The reference reliability data contains out-of-domain values.")):
        alpha([[1, 2], [1, 2]], all_reliability_data=[[1, 99], [1, 99]], value_domain=[1, 2])
    with pytest.raises(ValueError, match=re.escape("The reliability data contains out-of-domain values.")):
        alpha([{"u1": 1, "u2": 2}, {"u1": 1, "u2": 99}], value_domain=[1, 2])

    # Dict reliability_data or dict all_reliability_data in subsample mode
    with pytest.raises(ValueError, match=re.escape("Subsample with dict reliability_data is not supported.")):
        alpha(reliability_data=[{"u1": 1}, {"u1": 2}], all_reliability_data=[[1, 2], [1, 2]])

    ref_dict: Any = {"c1": {1: 0, 2: 1}, "c2": {1: 0, 2: 0}}
    with pytest.raises(ValueError, match=re.escape("Subsample with dict all_reliability_data is not supported.")):
        alpha([[0, 1], [0, 0]], all_reliability_data=ref_dict, level_of_measurement="nominal")
    with pytest.raises(ValueError, match=re.escape("Subsample with dict all_reliability_data is not supported.")):
        bootstrap_ci([[0, 1], [0, 0]], all_reliability_data=ref_dict, level_of_measurement="nominal", random_state=42)

    # Object-array reference data and object sample against large numeric reference
    all_obj = np.array([["1", "2"], ["1", "2"]], dtype=object)
    assert np.isclose(
        alpha([["1", "2"], ["1", "2"]], all_reliability_data=all_obj, level_of_measurement="nominal"), 1.0
    )

    rng = np.random.default_rng(42)
    large_ref = rng.choice([1, 2, 3, 4, 5], size=(2, 5000))
    sample_obj = np.array([["1", "2"], ["1", "2"]], dtype=object)
    res = alpha(sample_obj, all_reliability_data=large_ref, level_of_measurement="nominal")
    assert isinstance(res, float) and not np.isnan(res)

    # Ordinary numeric subsample
    sample_num = np.array([[1.0, 2.0], [1.0, 2.0]])
    ref_num = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert np.isclose(alpha(sample_num, all_reliability_data=ref_num, level_of_measurement="interval"), 1.0)

    # Large coder mapping streams normalization into dict.fromkeys
    c1 = {f"u_{i}": 1 if i % 2 == 0 else 2 for i in range(2000)}
    c2 = {f"u_{i}": 1 if i % 2 == 0 else 2 for i in range(2000)}
    assert np.isclose(alpha([c1, c2], level_of_measurement="nominal"), 1.0)


# ---------------------------------------------------------------------------
# Metric Overflow / Precision Hardening
# ---------------------------------------------------------------------------


def test_prevent_overflow_when_normalizing_integral_floating_point_domains() -> None:
    ratings_signed_f = [[-5e18, 0.0, 5e18], [-5e18, 5e18, 0.0]]
    domain_signed_f = [-5e18, 0.0, 5e18]
    assert np.isclose(
        alpha(ratings_signed_f, value_domain=domain_signed_f, level_of_measurement="interval"), 7.0 / 12.0
    )
    assert np.isclose(
        bootstrap_ci(
            ratings_signed_f,
            value_domain=domain_signed_f,
            level_of_measurement="interval",
            n_resamples=10,
            random_state=42,
        ).alpha,
        7.0 / 12.0,
    )

    domain_i64 = np.array([-5_000_000_000_000_000_000, 0, 5_000_000_000_000_000_000], dtype=np.int64)
    ratings_i64 = np.array(
        [
            [-5_000_000_000_000_000_000, 0, 5_000_000_000_000_000_000],
            [-5_000_000_000_000_000_000, 5_000_000_000_000_000_000, 0],
        ],
        dtype=np.int64,
    )
    assert np.isclose(alpha(ratings_i64, value_domain=domain_i64, level_of_measurement="interval"), 7.0 / 12.0)

    ratings_unsigned_f = [[1e19, 1.25e19, 1.5e19], [1e19, 1.5e19, 1.25e19]]
    domain_unsigned_f = [1e19, 1.25e19, 1.5e19]
    assert np.isclose(
        alpha(ratings_unsigned_f, value_domain=domain_unsigned_f, level_of_measurement="interval"), 7.0 / 12.0
    )
    assert np.isclose(
        bootstrap_ci(
            ratings_unsigned_f,
            value_domain=domain_unsigned_f,
            level_of_measurement="interval",
            n_resamples=10,
            random_state=42,
        ).alpha,
        7.0 / 12.0,
    )

    domain_u64 = np.array(
        [10_000_000_000_000_000_000, 12_500_000_000_000_000_000, 15_000_000_000_000_000_000], dtype=np.uint64
    )
    ratings_u64 = np.array(
        [
            [10_000_000_000_000_000_000, 12_500_000_000_000_000_000, 15_000_000_000_000_000_000],
            [10_000_000_000_000_000_000, 15_000_000_000_000_000_000, 12_500_000_000_000_000_000],
        ],
        dtype=np.uint64,
    )
    assert np.isclose(alpha(ratings_u64, value_domain=domain_u64, level_of_measurement="interval"), 7.0 / 12.0)


def test_preserve_input_precision_interval_and_ratio_metrics() -> None:
    a = 1.0
    b = 1.0 + 2**-30
    ratings = [[a, b], [a, b]]

    assert np.isclose(alpha(ratings, level_of_measurement="interval", dtype=np.complex64), 1.0)
    assert np.isclose(alpha(ratings, level_of_measurement="ratio", dtype=np.complex64), 1.0)

    if np.finfo(np.longdouble).precision > np.finfo(np.float64).precision:
        a_ld = np.longdouble(1.0)
        eps = np.finfo(np.longdouble).eps
        b_ld = a_ld + eps
        ratings_ld = np.array([[a_ld, b_ld], [a_ld, b_ld]])

        assert np.isclose(alpha(ratings_ld, level_of_measurement="interval", dtype=np.float64), 1.0)
        assert np.isclose(alpha(ratings_ld, level_of_measurement="ratio", dtype=np.float64), 1.0)


def test_needs_object_int_arithmetic_and_large_int_ratio_metric() -> None:
    needs_obj = krippendorff.krippendorff._needs_object_int_arithmetic

    small = np.array([1, 2, 3], dtype=np.int64)
    assert not needs_obj(small, small, np.dtype(np.float64))
    assert not needs_obj(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.dtype(np.float64))

    assert needs_obj(small, small, np.dtype(object))
    assert needs_obj(small, small, np.dtype(np.int64))

    large_pos = np.array([2**60, 2**60 + 1, 2**60 + 2], dtype=np.int64)
    large_neg = np.array([-(2**60), -(2**60) - 1], dtype=np.int64)
    assert needs_obj(large_pos, large_pos, np.dtype(np.float64))
    assert needs_obj(large_neg, large_neg, np.dtype(np.float64))

    ratings_large = np.array([[2**60, 2**60 + 1, 2**60 + 2], [2**60, 2**60 + 2, 2**60 + 1]], dtype=np.int64)
    assert np.isclose(alpha(ratings_large, level_of_measurement="interval"), 7.0 / 12.0)
    assert np.isclose(alpha(ratings_large, level_of_measurement="ratio"), 7.0 / 12.0)


# ---------------------------------------------------------------------------
# Value Counts Validation
# ---------------------------------------------------------------------------


def test_value_counts_validation_and_integer_floats() -> None:
    with pytest.raises(ValueError, match=re.escape("The value_counts must be a 2D array.")):
        alpha(value_counts=[1, 2, 3])

    vc_float = np.array([[2.0, 0.0], [0.0, 2.0]])
    assert np.isclose(alpha(value_counts=vc_float, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(value_counts=vc_float, level_of_measurement="nominal", n_resamples=10, random_state=42).alpha,
        1.0,
    )

    sample = [[0, 1], [0, 1]]
    assert np.isclose(alpha(sample, all_value_counts=vc_float, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(
            sample, all_value_counts=vc_float, level_of_measurement="nominal", n_resamples=10, random_state=42
        ).alpha,
        1.0,
    )

    # Object-backed integer counts
    vc_obj = np.array([[2, 0], [0, 2]], dtype=object)
    assert np.isclose(alpha(value_counts=vc_obj, level_of_measurement="nominal"), 1.0)
    assert np.isclose(alpha(sample, all_value_counts=vc_obj, level_of_measurement="nominal"), 1.0)

    invalid_counts_cases: list[Any] = [
        [[1.5, 0.5], [0.5, 1.5]],
        [[-1, 3], [0, 2]],
        [[2.0, np.nan], [0.0, 2.0]],
        [[2.0, np.inf], [0.0, 2.0]],
        [[1e30, 0.0], [0.0, 1e30]],
        np.array([[None, 2], [0, 2]], dtype=object),
        np.array([[None, None], [None, None]], dtype=object),
        [[True, False], [False, True]],
        [["a", "b"], ["c", "d"]],
    ]
    for bad in invalid_counts_cases:
        with pytest.raises(ValueError, match="must contain finite, non-negative integer counts"):
            alpha(value_counts=bad, level_of_measurement="nominal")
        with pytest.raises(ValueError, match="must contain finite, non-negative integer counts"):
            alpha(sample, all_value_counts=bad, level_of_measurement="nominal")
        with pytest.raises(ValueError, match="must contain finite, non-negative integer counts"):
            bootstrap_ci(sample, all_value_counts=bad, level_of_measurement="nominal", n_resamples=5, random_state=42)
