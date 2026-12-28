"""Tests for exact O(N*M) matrix-free fast paths in alpha()."""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import AlphaResult, LevelOfMeasurement, alpha, circular_metric


def _make_dense_wrapper(metric: Any) -> Any:
    """Wrap a built-in metric callable so alpha() exercises the dense (V, V) reference path."""

    def _wrapped(
        v1: np.ndarray,
        v2: np.ndarray,
        i1: np.ndarray,
        i2: np.ndarray,
        n_v: np.ndarray,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        return metric(v1, v2, i1, i2, n_v, dtype=dtype)

    return _wrapped


# ---------------------------------------------------------------------------
# 1. Exact equivalence against dense (V, V) reference across metrics & inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("level", "dense_metric"),
    [
        ("nominal", krippendorff.krippendorff._nominal_metric),
        ("ordinal", krippendorff.krippendorff._ordinal_metric),
        ("interval", krippendorff.krippendorff._interval_metric),
        ("circular", krippendorff.krippendorff._circular_metric),
        (circular_metric(24), circular_metric(24)),
        (circular_metric(360.0), circular_metric(360.0)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64, np.complex128, np.longdouble])
def test_matrix_free_matches_dense_reference_across_metrics_and_dtypes(
    level: Any, dense_metric: Any, dtype: Any
) -> None:
    rng = np.random.default_rng(123)
    # Keep float16 small enough that the dense (V, V) reference doesn't overflow float16's 65504 max.
    n_units = 10 if dtype is np.float16 else 25
    data = rng.integers(0, 6, size=(4, n_units)).astype(np.float64)
    data[rng.random(data.shape) < 0.2] = np.nan
    # Make one unit unpairable and one unit all-missing
    data[1:, 0] = np.nan
    data[:, 1] = np.nan

    res_fast = alpha(data, level_of_measurement=level, dtype=dtype, return_components=True)
    res_dense = alpha(data, level_of_measurement=_make_dense_wrapper(dense_metric), dtype=dtype, return_components=True)

    assert isinstance(res_fast, AlphaResult)
    assert np.asarray(res_fast.alpha).dtype == np.dtype(dtype)
    assert np.asarray(res_fast.d_o).dtype == np.dtype(dtype)
    assert np.asarray(res_fast.d_e).dtype == np.dtype(dtype)

    rtol = 2e-2 if dtype is np.float16 else (1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
    atol = 2e-2 if dtype is np.float16 else (1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
    assert np.isclose(res_fast.alpha, res_dense.alpha, rtol=rtol, atol=atol)
    assert np.isclose(res_fast.d_o, res_dense.d_o, rtol=rtol, atol=atol)
    assert np.isclose(res_fast.d_e, res_dense.d_e, rtol=rtol, atol=atol)


def test_matrix_free_matches_dense_for_continuous_float_and_circular_degrees() -> None:
    rng = np.random.default_rng(7)
    # Continuous float ratings (100 unique values)
    data = rng.uniform(0.0, 360.0, size=(3, 40))
    data[0, 0] = np.nan
    data[1:, 1] = np.nan

    cases: list[tuple[LevelOfMeasurement, Any]] = [
        ("nominal", krippendorff.krippendorff._nominal_metric),
        ("ordinal", krippendorff.krippendorff._ordinal_metric),
        ("interval", krippendorff.krippendorff._interval_metric),
        (circular_metric(360.0), circular_metric(360.0)),
    ]
    for level, dense_metric in cases:
        res_fast = alpha(data, level_of_measurement=level, return_components=True)
        res_dense = alpha(data, level_of_measurement=_make_dense_wrapper(dense_metric), return_components=True)
        assert np.isclose(res_fast.alpha, res_dense.alpha, rtol=1e-12, atol=1e-12)
        assert np.isclose(res_fast.d_o, res_dense.d_o, rtol=1e-12, atol=1e-12)
        assert np.isclose(res_fast.d_e, res_dense.d_e, rtol=1e-12, atol=1e-12)


def test_matrix_free_subsamples_and_all_input_formats() -> None:
    full = np.array(
        [
            [1.0, 2.5, 3.0, 4.5, 2.5, 1.0, np.nan, 4.5],
            [1.0, 3.0, 3.0, 4.5, 2.5, 2.5, 1.0, 3.0],
            [np.nan, 2.5, 4.5, 4.5, 1.0, 1.0, np.nan, 4.5],
        ]
    )
    sub = full[:, :5]

    cases: list[tuple[LevelOfMeasurement, Any]] = [
        ("nominal", krippendorff.krippendorff._nominal_metric),
        ("ordinal", krippendorff.krippendorff._ordinal_metric),
        ("interval", krippendorff.krippendorff._interval_metric),
        (circular_metric(6.0), circular_metric(6.0)),
    ]
    for level, dense_metric in cases:
        # Subsample with all_reliability_data
        fast_sub = alpha(sub, all_reliability_data=full, level_of_measurement=level, return_components=True)
        dense_sub = alpha(
            sub,
            all_reliability_data=full,
            level_of_measurement=_make_dense_wrapper(dense_metric),
            return_components=True,
        )
        assert np.isclose(fast_sub.alpha, dense_sub.alpha, rtol=1e-12, atol=1e-12)
        assert np.isclose(fast_sub.d_o, dense_sub.d_o, rtol=1e-12, atol=1e-12)
        assert np.isclose(fast_sub.d_e, dense_sub.d_e, rtol=1e-12, atol=1e-12)

        # Subsample with value_counts + all_value_counts
        dom = np.array([1.0, 2.5, 3.0, 4.5])
        vc_sub = krippendorff.krippendorff._reliability_data_to_value_counts(sub, dom)
        vc_full = krippendorff.krippendorff._reliability_data_to_value_counts(full, dom)
        fast_vc = alpha(
            value_counts=vc_sub,
            value_domain=dom,
            all_value_counts=vc_full,
            level_of_measurement=level,
            return_components=True,
        )
        assert np.isclose(fast_vc.alpha, dense_sub.alpha, rtol=1e-12, atol=1e-12)
        assert np.isclose(fast_vc.d_o, dense_sub.d_o, rtol=1e-12, atol=1e-12)
        assert np.isclose(fast_vc.d_e, dense_sub.d_e, rtol=1e-12, atol=1e-12)

    # Dict-of-dicts and tidy table produce identical results
    dict_data = {
        f"c{r}": {f"u{c}": float(full[r, c]) for c in range(full.shape[1]) if not np.isnan(full[r, c])}
        for r in range(full.shape[0])
    }
    tidy_data = [
        {"coder": f"c{r}", "unit": f"u{c}", "val": float(full[r, c])}
        for r in range(full.shape[0])
        for c in range(full.shape[1])
        if not np.isnan(full[r, c])
    ]
    for level in ("nominal", "ordinal", "interval", circular_metric(6.0)):
        ref = alpha(full, level_of_measurement=level)
        assert np.isclose(alpha(dict_data, level_of_measurement=level), ref, rtol=1e-12, atol=1e-12)
        assert np.isclose(
            alpha(tidy_data, coder_col="coder", unit_col="unit", value_col="val", level_of_measurement=level),
            ref,
            rtol=1e-12,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 2. High-cardinality / continuous O(N*M) memory scaling tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["interval", "ordinal", "nominal", circular_metric(360.0)])
def test_matrix_free_high_cardinality_continuous_peak_memory(level: Any) -> None:
    """5,000 continuous items (~10,000 unique floats) must avoid V x V allocation (< 25 MB peak)."""
    rng = np.random.default_rng(42)
    base = rng.uniform(0.0, 360.0, size=5000)
    data = np.vstack([base, (base + rng.normal(0.0, 5.0, size=5000)) % 360.0])

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        res = alpha(data, level_of_measurement=level)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert np.isfinite(res)
    if level != "nominal":
        assert res > 0.85
    # A dense V x V matrix for V=10,000 requires ~800 MB (plus N x V ~400 MB).
    assert peak < 25 * 1024 * 1024


def test_matrix_free_high_cardinality_dict_and_tidy_table_memory() -> None:
    rng = np.random.default_rng(99)
    n_units = 1500
    base = rng.normal(size=n_units)
    c1 = base + rng.normal(scale=0.1, size=n_units)
    c2 = base + rng.normal(scale=0.1, size=n_units)

    dict_data = {
        "a": {i: float(c1[i]) for i in range(n_units)},
        "b": {i: float(c2[i]) for i in range(n_units)},
    }
    tidy = {
        "coder": ["a"] * n_units + ["b"] * n_units,
        "unit": list(range(n_units)) * 2,
        "score": list(c1) + list(c2),
    }

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        a_dict = alpha(dict_data, level_of_measurement="interval")
        a_tidy = alpha(tidy, coder_col="coder", unit_col="unit", value_col="score", level_of_measurement="interval")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert np.isclose(a_dict, a_tidy, rtol=1e-12, atol=1e-12)
    assert a_dict > 0.95
    assert peak < 25 * 1024 * 1024


# ---------------------------------------------------------------------------
# 3. Numerical stability, extreme scales, and edge-case coverage
# ---------------------------------------------------------------------------


def test_interval_offset_invariance_at_large_origin() -> None:
    """Common origin shifts up to 1e16 must not alter interval Krippendorff's alpha."""
    expected = 6.0 / 11.0
    for offset in (0.0, 1e12, 1e15, 1e16):
        data = np.array([[offset + x for x in pair] for pair in [(0, 2), (2, 4), (4, 6)]], dtype=np.float64).T
        res = alpha(data, level_of_measurement="interval")
        assert np.isclose(res, expected, rtol=1e-12, atol=1e-12)


def test_interval_extreme_magnitude_avoids_squaring_overflow() -> None:
    """Values around 1e200 whose square overflows float64 must still yield exact alpha."""
    perfect = np.array([[0.0, 1e200], [0.0, 1e200]], dtype=np.float64)
    res_perf = alpha(perfect, level_of_measurement="interval", return_components=True)
    assert res_perf.alpha == 1.0
    assert res_perf.d_o == 0.0

    imperfect = np.array([[0.0, 1e200, 1e200], [0.0, 0.0, 1e200]], dtype=np.float64)
    base = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    res_imp = alpha(imperfect, level_of_measurement="interval", return_components=True)
    assert np.isclose(res_imp.alpha, alpha(base, level_of_measurement="interval"), rtol=1e-12)


def test_huge_int64_value_counts_column_sum_overflow_safe() -> None:
    """Total counts > int64.max across rows must not overflow in nominal or ordinal matrix-free paths."""
    vc = np.array([[2**62, 0], [2**62, 0], [0, 2**62]], dtype=np.int64)
    assert alpha(value_counts=vc, level_of_measurement="nominal") == 1.0
    assert alpha(value_counts=vc, level_of_measurement="ordinal") == 1.0


def test_matrix_free_zero_expected_disagreement_errors() -> None:
    # Nominal float64 path (counts > int64.max across rows, all in one column)
    vc_huge_const = np.array([[2**62, 0], [2**62, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="Expected disagreement is zero"):
        alpha(value_counts=vc_huge_const, level_of_measurement="nominal")

    # 1D squared exact integer path (interval & ordinal)
    vc_const = np.array([[2, 0], [2, 0]], dtype=np.int_)
    with pytest.raises(ValueError, match="Expected disagreement is zero"):
        alpha(value_counts=vc_const, level_of_measurement="interval")
    with pytest.raises(ValueError, match="Expected disagreement is zero"):
        alpha(value_counts=vc_const, level_of_measurement="ordinal")

    # 1D squared float64 path (continuous non-half-integer domain)
    with pytest.raises(ValueError, match="Expected disagreement is zero"):
        alpha([[0.1, 0.1], [0.1, 0.1]], value_domain=[0.1, 1.3], level_of_measurement="interval")

    # Circular sparse path (0 and 360 coincide modulo 360)
    with pytest.raises(ValueError, match="Expected disagreement is zero"):
        alpha([[0.0, 360.0], [0.0, 360.0]], level_of_measurement=circular_metric(360.0))


def test_circular_fractional_circumference_large_int64_fallback() -> None:
    """Fractional circumference with int64 >= 2**53 falls back cleanly to exact Fraction reduction."""
    data = np.array([[2**53, 2**53 + 1], [2**53, 2**53]], dtype=np.int64)
    res = alpha(data, level_of_measurement=circular_metric(2.5))
    expected = alpha(data, level_of_measurement=_make_dense_wrapper(circular_metric(2.5)))
    assert np.isclose(res, expected, rtol=1e-12, atol=1e-12)


def test_reference_validation_edge_cases() -> None:
    # Dict-path out-of-domain reference error with value_counts + large int64 all_reliability_data
    b = 2**53
    with pytest.raises(ValueError, match="reference reliability data contains out-of-domain values"):
        alpha(
            value_counts=[[2, 0], [0, 2]],
            value_domain=np.array([0.0, float(b)], dtype=np.float64),
            all_reliability_data=np.array([[0, b + 1], [0, b + 1]], dtype=np.int64),
            level_of_measurement="nominal",
        )

    # Unsupported dtype kind in all_reliability_data with value_counts
    with pytest.raises(ValueError, match="Don't know how to construct value domain for dtype kind c"):
        alpha(
            value_counts=[[2, 0], [0, 2]],
            value_domain=[0, 1],
            all_reliability_data=np.array([[1 + 2j, 3 + 4j], [1 + 2j, 3 + 4j]]),
            level_of_measurement="nominal",
        )

    # Dense path (_compute_expected_coincidences) reference validation via ratio metric
    with pytest.raises(ValueError, match="reference reliability data contains out-of-domain values"):
        alpha(
            value_counts=[[2, 0], [0, 2]],
            value_domain=[1, 2],
            all_reliability_data=[[1, 3], [1, 3]],
            level_of_measurement="ratio",
        )
    with pytest.raises(ValueError, match="number of columns of all_value_counts should be equal"):
        alpha(
            value_counts=[[2, 0], [0, 2]],
            value_domain=[1, 2],
            all_value_counts=[[2, 0, 0], [0, 2, 0]],
            level_of_measurement="ratio",
        )
    with pytest.raises(ValueError, match="at least one unit in all_value_counts"):
        alpha(
            value_counts=[[2, 0], [0, 2]],
            value_domain=[1, 2],
            all_value_counts=[[1, 0], [0, 1]],
            level_of_measurement="ratio",
        )
