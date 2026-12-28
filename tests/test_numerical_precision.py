"""Tests for numerical precision, narrow dtype preservation, and overflow hardening."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bootstrap_ci, circular_metric

# ---------------------------------------------------------------------------
# 1. _ordinal_metric narrow dtype preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128])
def test_ordinal_metric_preserves_requested_dtype(dtype: Any) -> None:
    v = np.array([1, 2, 3])
    idx = np.arange(len(v))
    n_v = np.array([4, 6, 2], dtype=dtype)
    d = krippendorff.krippendorff._ordinal_metric(
        v[:, np.newaxis],
        v[np.newaxis, :],
        idx[:, np.newaxis],
        idx[np.newaxis, :],
        n_v,
        dtype=np.dtype(dtype),
    )
    assert d.dtype == np.dtype(dtype)

    data = [[1, 2, 3, 1, 2], [1, 2, 3, 2, 3]]
    res = alpha(data, level_of_measurement="ordinal", dtype=dtype)
    assert np.asarray(res).dtype == np.dtype(dtype)
    expected = alpha(data, level_of_measurement="ordinal", dtype=np.float64)
    assert np.isclose(np.real(res), expected, atol=1e-2 if dtype is np.float16 else 1e-6)


# ---------------------------------------------------------------------------
# 2. _ratio_metric extreme finite float scaling (no overflow to inf/NaN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scale", "dtype"),
    [
        (1e308, np.float64),
        (2e38, np.float32),
        (3e4, np.float16),
    ],
)
def test_ratio_metric_extreme_finite_values_avoid_overflow(scale: float, dtype: Any) -> None:
    base_data = np.array([[1.0, 1.5, 1.0, 0.0], [1.0, 1.0, 1.5, 0.0]], dtype=dtype)
    scaled_data = np.array(
        [[1.0 * scale, 1.5 * scale, 1.0 * scale, 0.0], [1.0 * scale, 1.0 * scale, 1.5 * scale, 0.0]],
        dtype=dtype,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_scaled = alpha(scaled_data, level_of_measurement="ratio", dtype=dtype)
        res_base = alpha(base_data, level_of_measurement="ratio", dtype=dtype)
    assert np.isfinite(res_scaled)
    assert np.isclose(res_scaled, res_base, atol=1e-2 if dtype is np.float16 else 1e-6)


def test_ratio_metric_extreme_opposite_sign_values() -> None:
    data_asym = np.array([[-1e308, 1.5e308, 1.5e308], [-1e308, 1.5e308, -1e308]], dtype=np.float64)
    base_asym = np.array([[-1.0, 1.5, 1.5], [-1.0, 1.5, -1.0]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert np.isclose(
            alpha(data_asym, level_of_measurement="ratio"), alpha(base_asym, level_of_measurement="ratio")
        )


# ---------------------------------------------------------------------------
# 3. circular_metric <=32-bit int with u >= 2**63 and extreme integral floats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int_dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32])
@pytest.mark.parametrize("u", [2**63, 2**64, 2**100])
def test_circular_metric_narrow_integer_arrays_with_large_circumference(int_dtype: Any, u: int) -> None:
    data = np.array([[0, 1, 2, 0], [0, 1, 2, 1]], dtype=int_dtype)
    expected = alpha(data.astype(np.int64), level_of_measurement=circular_metric(u))
    res = alpha(data, level_of_measurement=circular_metric(u))
    assert np.isfinite(res)
    assert np.isclose(res, expected)


@pytest.mark.parametrize("int_dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32])
def test_circular_metric_narrow_integer_arrays_with_huge_circumference(int_dtype: Any) -> None:
    metric = circular_metric(2**1200)
    v = np.array([0, 1, 2], dtype=int_dtype)
    idx = np.arange(len(v))
    d = metric(v[:, np.newaxis], v[np.newaxis, :], idx[:, np.newaxis], idx[np.newaxis, :], np.array([2.0, 2.0, 2.0]))
    assert d.shape == (3, 3)
    assert np.all(np.isfinite(d))


def test_circular_metric_inferred_circumference_extreme_integral_floats() -> None:
    # [-1e308, 0.0, 1e308] are all integral floats whose span exceeds float64 max (2e308 + 1)
    data_308 = np.array([[-1e308, 0.0, 1e308], [-1e308, 0.0, 1e308]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert alpha(data_308, level_of_measurement="circular") == 1.0

    # [-1e50, 1e50] has exact circumference u = 2*10**50 + 1; converting integral floats to Python ints
    # preserves the +1 so distance between -1e50 and 1e50 is sin(pi / (2e50 + 1))**2 > 0 instead of 0.
    data_50 = np.array([[-1e50, 1e50], [-1e50, 1e50]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert alpha(data_50, level_of_measurement="circular") == 1.0

    # When only [-1e308, 1e308] appear, sin(pi / (2e308 + 1))**2 genuinely underflows float64 to 0 -> ValueError
    data_pair = np.array([[-1e308, 1e308], [-1e308, 1e308]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="Expected disagreement is zero"):
            alpha(data_pair, level_of_measurement="circular")


# ---------------------------------------------------------------------------
# 4. float16 overflow hardening in _random_coincidences, alpha, and bootstrap_ci
# ---------------------------------------------------------------------------


def test_random_coincidences_and_alpha_float16_large_counts() -> None:
    n_v = np.array([300, 300], dtype=np.float16)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        e_f16 = krippendorff.krippendorff._random_coincidences(n_v, dtype=np.dtype(np.float16))
    assert e_f16.dtype == np.float16
    assert np.all(np.isfinite(e_f16))
    e_f64 = krippendorff.krippendorff._random_coincidences(n_v.astype(np.float64), dtype=np.dtype(np.float64))
    np.testing.assert_allclose(e_f16, e_f64, rtol=1e-2)

    vc300 = np.array([[1, 1]] * 150 + [[2, 0]] * 75 + [[0, 2]] * 75, dtype=np.int_)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_f16 = alpha(value_counts=vc300, level_of_measurement="nominal", dtype=np.float16)
    res_f64 = alpha(value_counts=vc300, level_of_measurement="nominal", dtype=np.float64)
    assert np.isfinite(res_f16)
    assert np.isclose(res_f16, res_f64, atol=1e-2)


def test_bootstrap_ci_float16_large_unit_count_percentile_bca_and_ordinal() -> None:
    vc200 = np.array([[1, 1]] * 60 + [[2, 0]] * 70 + [[0, 2]] * 70, dtype=np.int_)
    expected = alpha(value_counts=vc200, level_of_measurement="nominal", dtype=np.float64)

    for method in ("percentile", "bca"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = bootstrap_ci(
                value_counts=vc200,
                level_of_measurement="nominal",
                method=method,
                dtype=np.float16,
                n_resamples=40,
                random_state=42,
            )
        assert np.isfinite(res.alpha)
        assert np.isclose(res.alpha, expected, atol=1e-2)
        assert np.isfinite(res.ci_low) and np.isfinite(res.ci_high)
        assert res.ci_low <= res.ci_high

    # Marginal-dependent float16 bootstrap with n > 256 (triggers _random_coincidences fallback without warnings)
    def custom_md_nominal(
        v1: np.ndarray,
        v2: np.ndarray,
        i1: np.ndarray,
        i2: np.ndarray,
        n_v: np.ndarray,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        return (v1 != v2).astype(dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_md = bootstrap_ci(
            value_counts=vc200,
            level_of_measurement=custom_md_nominal,
            dtype=np.float16,
            n_resamples=20,
            random_state=42,
        )
    assert np.isfinite(res_md.alpha)
    assert np.isclose(res_md.alpha, expected, atol=1e-2)
    assert np.isfinite(res_md.ci_low) and np.isfinite(res_md.ci_high)
