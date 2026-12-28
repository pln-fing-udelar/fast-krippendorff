"""Tests for exact matrix-free fast paths in bootstrap_ci()."""

from __future__ import annotations

import tracemalloc
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import pytest

import krippendorff
from krippendorff import LevelOfMeasurement, bootstrap_ci, circular_metric


def _make_dense_wrapper(metric: Any, *, marginal_dependent: bool = False) -> Any:
    """Wrap a built-in metric callable so bootstrap_ci() uses the dense (V, V) reference path."""

    def _wrapped(
        v1: np.ndarray,
        v2: np.ndarray,
        i1: np.ndarray,
        i2: np.ndarray,
        n_v: np.ndarray,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        return metric(v1, v2, i1, i2, n_v, dtype=dtype)

    setattr(_wrapped, "marginal_dependent", marginal_dependent)  # noqa: B010
    return _wrapped


# ---------------------------------------------------------------------------
# 1. Exact equivalence against dense (V, V) reference across metrics & methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("level", "dense_metric"),
    [
        ("interval", krippendorff.krippendorff._interval_metric),
        ("circular", krippendorff.krippendorff._circular_metric),
        (circular_metric(24), circular_metric(24)),
        (circular_metric(360.0), circular_metric(360.0)),
    ],
)
@pytest.mark.parametrize("method", ["percentile", "basic", "normal", "bca"])
def test_matrix_free_bootstrap_matches_dense_across_methods(
    level: LevelOfMeasurement,
    dense_metric: Any,
    method: Literal["percentile", "basic", "normal", "bca"],
) -> None:
    rng = np.random.default_rng(123)
    data = rng.integers(0, 6, size=(4, 20)).astype(np.float64)
    data[rng.random(data.shape) < 0.15] = np.nan
    data[1:, 0] = np.nan  # unpairable unit
    data[:, 1] = np.nan  # all-missing unit

    res_fast = bootstrap_ci(
        data,
        level_of_measurement=level,
        method=method,
        n_resamples=300,
        alternative_threshold=0.5,
        random_state=42,
        return_distribution=True,
    )
    res_dense = bootstrap_ci(
        data,
        level_of_measurement=_make_dense_wrapper(dense_metric),
        method=method,
        n_resamples=300,
        alternative_threshold=0.5,
        random_state=42,
        return_distribution=True,
    )

    assert np.isclose(res_fast.alpha, res_dense.alpha, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_fast.ci_low, res_dense.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_fast.ci_high, res_dense.ci_high, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_fast.standard_error, res_dense.standard_error, rtol=1e-12, atol=1e-12)
    assert res_fast.q_value == pytest.approx(res_dense.q_value, rel=1e-12, abs=1e-12)
    assert res_fast.resamples is not None and res_dense.resamples is not None
    np.testing.assert_allclose(res_fast.resamples, res_dense.resamples, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_matrix_free_bootstrap_continuous_float_and_subsamples() -> None:
    rng = np.random.default_rng(7)
    full = rng.uniform(0.0, 360.0, size=(3, 30))
    full[0, 0] = np.nan
    full[1:, 1] = np.nan
    sub = full[:, :20]

    cases: list[tuple[LevelOfMeasurement, Any, bool]] = [
        ("interval", krippendorff.krippendorff._interval_metric, False),
        (circular_metric(360.0), circular_metric(360.0), False),
    ]
    for level, dense_metric, _ in cases:
        for method in ("percentile", "bca"):
            m: Literal["percentile", "bca"] = method
            # Full continuous dataset
            fast_full = bootstrap_ci(
                full,
                level_of_measurement=level,
                method=m,
                n_resamples=200,
                random_state=17,
                return_distribution=True,
            )
            dense_full = bootstrap_ci(
                full,
                level_of_measurement=_make_dense_wrapper(dense_metric),
                method=m,
                n_resamples=200,
                random_state=17,
                return_distribution=True,
            )
            assert np.isclose(fast_full.ci_low, dense_full.ci_low, rtol=1e-12, atol=1e-12)
            assert np.isclose(fast_full.ci_high, dense_full.ci_high, rtol=1e-12, atol=1e-12)

            # Subsample with fixed reference (all_reliability_data)
            fast_sub = bootstrap_ci(
                sub,
                all_reliability_data=full,
                level_of_measurement=level,
                method=m,
                n_resamples=200,
                random_state=17,
            )
            dense_sub = bootstrap_ci(
                sub,
                all_reliability_data=full,
                level_of_measurement=_make_dense_wrapper(dense_metric),
                method=m,
                n_resamples=200,
                random_state=17,
            )
            assert np.isclose(fast_sub.alpha, dense_sub.alpha, rtol=1e-12, atol=1e-12)
            assert np.isclose(fast_sub.ci_low, dense_sub.ci_low, rtol=1e-12, atol=1e-12)
            assert np.isclose(fast_sub.ci_high, dense_sub.ci_high, rtol=1e-12, atol=1e-12)

    # Fixed-reference ordinal subsample (uses 1D squared mid-rank fast path)
    fast_ord_sub = bootstrap_ci(
        sub,
        all_reliability_data=full,
        level_of_measurement="ordinal",
        method="bca",
        n_resamples=200,
        random_state=17,
    )
    dense_ord_sub = bootstrap_ci(
        sub,
        all_reliability_data=full,
        level_of_measurement=_make_dense_wrapper(krippendorff.krippendorff._ordinal_metric),
        method="bca",
        n_resamples=200,
        random_state=17,
    )
    assert np.isclose(fast_ord_sub.alpha, dense_ord_sub.alpha, rtol=1e-12, atol=1e-12)
    assert np.isclose(fast_ord_sub.ci_low, dense_ord_sub.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(fast_ord_sub.ci_high, dense_ord_sub.ci_high, rtol=1e-12, atol=1e-12)


def test_matrix_free_bootstrap_value_counts_float_and_circular() -> None:
    """Exercise weighted (c_p is not None) float64 1D and circular bootstrap paths."""
    vc = np.array(
        [
            [2, 1, 0, 0],
            [0, 2, 1, 0],
            [0, 0, 2, 1],
            [1, 0, 0, 2],
            [0, 3, 0, 0],
            [0, 0, 3, 0],
        ],
        dtype=np.int_,
    )
    dom = np.array([0.1, 1.3, 2.7, 4.9], dtype=np.float64)

    for level, dense_metric in (
        ("interval", krippendorff.krippendorff._interval_metric),
        (circular_metric(6.0), circular_metric(6.0)),
    ):
        lvl: LevelOfMeasurement = level
        fast = bootstrap_ci(
            value_counts=vc,
            value_domain=dom,
            level_of_measurement=lvl,
            method="bca",
            n_resamples=200,
            random_state=9,
        )
        dense = bootstrap_ci(
            value_counts=vc,
            value_domain=dom,
            level_of_measurement=_make_dense_wrapper(dense_metric),
            method="bca",
            n_resamples=200,
            random_state=9,
        )
        assert np.isclose(fast.ci_low, dense.ci_low, rtol=1e-12, atol=1e-12)
        assert np.isclose(fast.ci_high, dense.ci_high, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. High-cardinality / continuous O(B*N) memory scaling tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["interval", circular_metric(360.0)])
@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_matrix_free_bootstrap_high_cardinality_peak_memory(
    level: LevelOfMeasurement,
    method: Literal["percentile", "bca"],
) -> None:
    """2,000 continuous items (V=4,000, B=500) must avoid N x V and V x V allocation (< 25 MB peak)."""
    rng = np.random.default_rng(42)
    base = rng.uniform(0.0, 360.0, size=2000)
    data = np.vstack([base, (base + rng.normal(0.0, 5.0, size=2000)) % 360.0])

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        res = bootstrap_ci(data, level_of_measurement=level, method=method, n_resamples=500, random_state=42)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.alpha > 0.85
    assert res.ci_low <= res.alpha <= res.ci_high
    # Dense N x V + V x V for V=4,000 would exceed 190 MB.
    assert peak < 25 * 1024 * 1024


# ---------------------------------------------------------------------------
# 3. Numerical stability, exact tie-breaking, constant-resample & fallback coverage
# ---------------------------------------------------------------------------


def test_interval_bootstrap_offset_invariance_and_extreme_scale() -> None:
    base = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.5, 3.0, 3.5, 5.0]], dtype=np.float64)
    ref = bootstrap_ci(base, level_of_measurement="interval", method="bca", n_resamples=200, random_state=5)

    shifted = base + 1e15
    res_shift = bootstrap_ci(shifted, level_of_measurement="interval", method="bca", n_resamples=200, random_state=5)
    assert np.isclose(res_shift.alpha, ref.alpha, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_shift.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_shift.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)

    huge = base * 1e200
    res_huge = bootstrap_ci(huge, level_of_measurement="interval", method="bca", n_resamples=200, random_state=5)
    assert np.isclose(res_huge.alpha, ref.alpha, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_huge.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_huge.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)


def test_matrix_free_bootstrap_constant_and_near_constant_refinement() -> None:
    """Exercise constant-resample, constant-jackknife, and parallel-axis cancellation refinement."""
    # Non-binary float64 interval where dropping unit 2 leaves constant [0.1, 0.1] -> jackknife fallback
    data_1d_const = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.3]], dtype=np.float64)
    with pytest.warns(UserWarning, match="BCa jackknife acceleration could not be computed"):
        res_1d = bootstrap_ci(
            data_1d_const, level_of_measurement="interval", method="bca", n_resamples=300, random_state=42
        )
    assert res_1d.ci_low <= res_1d.alpha + 1e-12
    assert res_1d.alpha <= res_1d.ci_high + 1e-12

    # Extreme outlier + near-constant pair triggers parallel-axis ss_e recomputation (num_star == 0, non-constant)
    data_1d_outlier = np.array(
        [[0.0, 1e8, 1e8 + 1e-3, 1e8, 1e8 + 1e-3], [0.0, 1e8, 1e8 + 1e-3, 1e8, 1e8 + 1e-3]],
        dtype=np.float64,
    )
    res_out = bootstrap_ci(
        data_1d_outlier,
        level_of_measurement="interval",
        method="bca",
        n_resamples=300,
        random_state=11,
        return_distribution=True,
    )
    dense_out = bootstrap_ci(
        data_1d_outlier,
        level_of_measurement=_make_dense_wrapper(krippendorff.krippendorff._interval_metric),
        method="bca",
        n_resamples=300,
        random_state=11,
        return_distribution=True,
    )
    assert res_out.resamples is not None and dense_out.resamples is not None
    np.testing.assert_allclose(res_out.resamples, dense_out.resamples, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Circular where dropping unit 2 leaves constant [0.0, 360.0] mod 360 -> jackknife fallback
    data_circ_const = np.array([[0.0, 360.0, 0.0], [360.0, 0.0, 90.0]], dtype=np.float64)
    with pytest.warns(UserWarning, match="BCa jackknife acceleration could not be computed"):
        res_circ = bootstrap_ci(
            data_circ_const,
            level_of_measurement=circular_metric(360.0),
            method="bca",
            n_resamples=300,
            random_state=42,
        )
    assert res_circ.ci_low <= res_circ.alpha <= res_circ.ci_high

    # Circular with unanimous units at distinct angles (num_star == 0 on non-constant resamples)
    data_circ_unanimous = np.array([[0.0, 10.0, 20.0, 30.0], [0.0, 10.0, 20.0, 30.0]], dtype=np.float64)
    res_cu = bootstrap_ci(
        data_circ_unanimous,
        level_of_measurement=circular_metric(360.0),
        method="bca",
        n_resamples=100,
        random_state=7,
    )
    assert res_cu.alpha == pytest.approx(1.0)


def test_matrix_free_bootstrap_exact_1d_rank_promotion_refine_and_guards() -> None:
    """Exercise float32 rank_spec promotion, float64 exact_refine collision, and exact spec guards."""
    # 1. Float32 BCa on interval where float32 alpha_spec fails (max_denom_e > 2**24) but float64 rank_spec succeeds
    counts_f32 = np.array([[10, 20, 0], [5, 15, 10], [0, 10, 20], [15, 10, 5]], dtype=np.int_)
    res_f32 = bootstrap_ci(
        value_counts=counts_f32,
        level_of_measurement="interval",
        method="bca",
        dtype=np.float32,
        n_resamples=200,
        random_state=11,
    )
    dense_f32 = bootstrap_ci(
        value_counts=counts_f32,
        level_of_measurement=_make_dense_wrapper(krippendorff.krippendorff._interval_metric),
        method="bca",
        dtype=np.float32,
        n_resamples=200,
        random_state=11,
    )
    assert np.isclose(res_f32.ci_low, dense_f32.ci_low, rtol=1e-5, atol=1e-5)
    assert np.isclose(res_f32.ci_high, dense_f32.ci_high, rtol=1e-5, atol=1e-5)

    # 2. Float64 collision refinement (exact_refine == True) on interval [0, 1] with M=20_000_000
    counts_col = np.array([[10_000_000, 10_000_000], [10_000_001, 9_999_999], [10_000_001, 9_999_999]], dtype=np.int64)
    res_col = bootstrap_ci(
        value_counts=counts_col, level_of_measurement="interval", method="bca", n_resamples=100, random_state=7
    )
    dense_col = bootstrap_ci(
        value_counts=counts_col,
        level_of_measurement=_make_dense_wrapper(krippendorff.krippendorff._interval_metric),
        method="bca",
        n_resamples=100,
        random_state=7,
    )
    assert np.isclose(res_col.ci_low, dense_col.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_col.ci_high, dense_col.ci_high, rtol=1e-12, atol=1e-12)

    # 3. Exact 1D spec guards: huge counts, huge max_denom_e, huge LCM, huge max_ratio_num
    counts_huge_n = np.array([[1 << 54, 0], [0, 1 << 54], [1 << 53, 1 << 53]], dtype=np.int64)
    assert np.isfinite(
        bootstrap_ci(
            value_counts=counts_huge_n, level_of_measurement="interval", n_resamples=20, random_state=1
        ).standard_error
    )

    counts_huge_de = np.array(
        [[100_000_000, 100_000_000], [150_000_000, 50_000_000], [50_000_000, 150_000_000]], dtype=np.int64
    )
    assert np.isfinite(
        bootstrap_ci(
            value_counts=counts_huge_de, level_of_measurement="interval", n_resamples=20, random_state=1
        ).standard_error
    )

    counts_many_m = np.array([[m, m] for m in range(1, 35)], dtype=np.int64)
    assert np.isfinite(
        bootstrap_ci(
            value_counts=counts_many_m, level_of_measurement="interval", n_resamples=20, random_state=1
        ).standard_error
    )

    counts_unequal_big = np.array(
        [[100, 100], [100, 101], [100, 102], [100, 104], [100, 106], [100, 108], [100, 110]], dtype=np.int64
    )
    assert np.isfinite(
        bootstrap_ci(
            value_counts=counts_unequal_big, level_of_measurement="interval", n_resamples=20, random_state=1
        ).standard_error
    )


def test_matrix_free_bootstrap_fallback_guards() -> None:
    """Verify non-eligible domains fall back cleanly to the dense bootstrap_ci path."""
    # Duplicate value_domain on value_counts
    vc_dup = np.array([[2, 0, 1], [0, 2, 1], [1, 1, 1], [0, 1, 2]], dtype=np.int_)
    res_dup = bootstrap_ci(
        value_counts=vc_dup, value_domain=[1, 1, 2], level_of_measurement="interval", n_resamples=30, random_state=42
    )
    assert np.isfinite(res_dup.alpha)

    # Object arbitrary-precision integers (interval & circular)
    big_obj = np.array([[10**30, 10**30 + 1, 10**30 + 2], [10**30, 10**30 + 2, 10**30 + 2]], dtype=object)
    assert np.isfinite(bootstrap_ci(big_obj, level_of_measurement="interval", n_resamples=30, random_state=42).alpha)
    assert np.isfinite(
        bootstrap_ci(
            big_obj, level_of_measurement=circular_metric(Fraction(5, 1)), n_resamples=30, random_state=42
        ).alpha
    )

    # int64 domain with span >= 2**53 (interval)
    huge_int = np.array([[0, 1 << 54, 1 << 54], [0, 0, 1 << 54]], dtype=np.int64)
    assert np.isfinite(bootstrap_ci(huge_int, level_of_measurement="interval", n_resamples=30, random_state=42).alpha)
